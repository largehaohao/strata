// Dual-GPU tensor-parallel execution engine for Muse-Glimmer-1.5-30B (+ DFlash-2 speculative decoding).
#include "gl_engine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <new>
#include <numeric>
#include <stdexcept>

#include "gl_kernels.cuh"
#if defined(FNX_HIP)
#include "gl_fast.cuh"
#include "../../prefill/wmma_gemm.h"
#include "peer.h"
#endif

namespace fnx::gl {

namespace {

inline void gl_ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw GpuError(std::string("strata-split-glimmer: ") + what + ": " +
                       cudaGetErrorString(err));
    }
}

inline bool is_qdot_type(uint32_t t) {
    switch (t) {
        case fnx::T_Q4_0:
        case fnx::T_Q5_0:
        case fnx::T_Q5_1:
        case fnx::T_Q8_0:
        case fnx::T_Q4_K:
        case fnx::T_Q5_K:
        case fnx::T_Q6_K:
        case fnx::T_IQ2_XXS:
        case fnx::T_IQ2_S:
        case fnx::T_IQ3_XXS:
        case fnx::T_IQ3_S:
        case fnx::T_IQ4_NL:
        case fnx::T_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// Rows from which a projection runs as an FP16 matrix product on unpacked weights instead of quantized dot products.
constexpr int DENSE_MIN_ROWS = 320;   // measured crossover on 2 x RX 7900 XTX
constexpr int TILED_ROWS     = 64;    // rows per launch of the kernels that read the tiled weights directly
// Rows from which a prompt chunk runs in parts that take turns between computing and the AllReduce.
constexpr int PIPE_MIN_ROWS  = TILED_ROWS + 1;
// Parts of a long chunk (PREFILL_CHUNK rows at most)
constexpr int MAX_PARTS      = 4;
// Work groups of an AllReduce that runs next to the matrix kernels: this many for a part of up to 512 rows, twice as many for a
// longer one. Measured on 2 x RX 7900 XTX with Q8_0: 2048 tokens took 704 ms with 2, 672 with 4 and 678 with 8, whose writes the
// other kernels' memory accesses wait behind; 256 tokens took 124 ms with 2 and 125 with 4.
constexpr int P2P_BUS_BLKS   = 2;
// Attention of a decode step: tiles of 16 keys up to which one block per head does it. Beyond, 3 blocks for each of the 16 heads fill
// the 48 work group processors of a RX 7900 XTX.
constexpr int ATTN_BLOCK_TILES = 512;
constexpr int ATTN_BLOCK_WAVES = 16;
constexpr int ATTN_LONG_BLOCKS = 3;
// Unpacked weights of one stage: the FFN's three matrices, or the drafter's tap projection.
constexpr size_t W_F16_ELEMS = std::max((size_t) 3 * FF_CARD * N, (size_t) DF_N * DF_TAP_CARD);
// The same of an attention stage. It has a place of its own, so that the next stage's weights can be unpacked while this one runs.
constexpr size_t W_ATTN_ELEMS = (size_t) (3 * Q_DIM_CARD + 2 * KV_DIM_CARD) * N;
constexpr int FFN_SLOT = 0, ATTN_SLOT = 1;
constexpr auto SPIN_JOB  = std::chrono::milliseconds(2);
constexpr auto SPIN_DONE = std::chrono::milliseconds(2);

inline void cpu_relax() {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    __builtin_ia32_pause();
#endif
}

template <class Ready>
bool spin_until(Ready ready, std::chrono::steady_clock::duration limit) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        for (int i = 0; i < 64; ++i) {
            if (ready()) return true;
            cpu_relax();
        }
        if (std::chrono::steady_clock::now() - t0 > limit) return ready();
    }
}

inline bool wmma_card() {
#if defined(FNX_HIP)
    return strata_wmma_gfx11_device();
#else
    return false;
#endif
}

}  // namespace

void GlEngine::Barrier::wait(int n) {
    const int p = phase.load(std::memory_order_acquire);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
        arrived.store(0, std::memory_order_relaxed);
        phase.store(p + 1, std::memory_order_release);
    } else {
        while (phase.load(std::memory_order_acquire) == p && !aborted.load(std::memory_order_acquire)) cpu_relax();
    }
    if (aborted.load(std::memory_order_acquire)) throw std::runtime_error("strata-split-glimmer: the other card's worker stopped");
}

struct GlEngine::CardState {
    int dev = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t bus    = nullptr;      // runs the AllReduce of one part of a prompt chunk while `stream` computes another
    cudaStream_t prep   = nullptr;      // unpacks the weights of the next stage next to the matrix products of this one
    cudaEvent_t  computed[MAX_PARTS] = {};      // per part: its branch is ready to be reduced
    cudaEvent_t  reduced[MAX_PARTS]  = {};      // per part: its branch holds the sum
    bool wmma = false;                  // the card runs the matrix (WMMA) kernels

    // Peer AllReduce: receive slots and flags in this card's memory, the peer's, the call counter and the timeout word
    char*     p2p_buf    = nullptr;
    char*     p2p_peer   = nullptr;
    uint64_t* p2p_flag   = nullptr;
    uint64_t* p2p_pflag  = nullptr;
    uint64_t  ar_tag     = 0;
    uint32_t* d_err      = nullptr;     // fine-grained ErrWord on HIP

    // project(): what q8_1 / x_f16 currently hold
    const float* q8_src = nullptr;
    const float* f16_src = nullptr;

    // Target KV cache: 39 sliding layers (always FP16, shiftable window of swa_kv_rows)
    // + 13 full layers (FP16 when KvMode::Fp16, or Q8+fp16 scales when KvMode::Q8Full, full kv_rows)
    __half* cache_k[NL]    = {};
    __half* cache_v[NL]    = {};
    int8_t* cache_k_q8[NL] = {};
    __half* cache_k_s[NL]  = {};
    int8_t* cache_v_q8[NL] = {};
    __half* cache_v_s[NL]  = {};
    // Contiguous group pointers for fast row compaction on branched verify commit
    __half* swa_k0              = nullptr;
    __half* swa_v0              = nullptr;
    size_t  swa_stride          = 0;
    __half* full_k0             = nullptr;
    __half* full_v0             = nullptr;
    size_t  full_stride         = 0;
    char*   full_q8_base        = nullptr;
    size_t  full_q8_ks_off      = 0;
    size_t  full_q8_v_off       = 0;
    size_t  full_q8_vs_off      = 0;
    size_t  full_q8_layer_bytes = 0;
    void*   kv_pool             = nullptr;
    size_t  kv_pool_b           = 0;

    // DFlash-2 KV cache: 5 sliding layers (DF_N_KV_CARD=4)
    __half* df_cache_k[DF_NL] = {};
    __half* df_cache_v[DF_NL] = {};
    void*   df_kv_pool        = nullptr;
    size_t  df_kv_pool_b      = 0;

    // Scratch activation buffers (all in one contiguous pool)
    void*       ws_pool     = nullptr;
    size_t      ws_pool_b   = 0;
    float*      res         = nullptr;  // [PREFILL_CHUNK, N]
    float*      x_norm      = nullptr;  // [PREFILL_MAX_B, N]
    float*      branch      = nullptr;  // [PREFILL_CHUNK, N]
    float*      q           = nullptr;  // [PREFILL_MAX_B, max(Q_DIM_CARD, DF_Q_DIM_CARD)]
    float*      k           = nullptr;  // [PREFILL_MAX_B, max(KV_DIM_CARD, DF_KV_DIM_CARD)]
    float*      v           = nullptr;  // [PREFILL_MAX_B, max(KV_DIM_CARD, DF_KV_DIM_CARD)]
    float*      attn_gate   = nullptr;  // [PREFILL_MAX_B, Q_DIM_CARD]
    float*      attn_out    = nullptr;  // [PREFILL_MAX_B, Q_DIM_CARD]
    float*      ffn_g       = nullptr;  // [PREFILL_MAX_B, FF_CARD]
    float*      ffn_u       = nullptr;  // [PREFILL_MAX_B, FF_CARD]
    float*      logits      = nullptr;  // [MAX_VERIFY_B, VOCAB_CARD]
    __half*     ar_f16      = nullptr;  // [PREFILL_MAX_B, N] (host AllReduce)
    __half*     x_f16       = nullptr;  // [PREFILL_MAX_B, max(N, FF_CARD, DF_TAP_CARD)] dense projection input
    struct Unpacked { const GlMatrix* m; const __half* w; };
    struct WeightSlot {                 // unpacked weights: the matrices of one stage
        __half*     w        = nullptr;
        size_t      cap      = 0, used = 0;
        std::vector<Unpacked> have;
        cudaEvent_t ready    = nullptr; // on `prep`: the weights are there
        cudaEvent_t released = nullptr; // on `stream`: nothing launched so far reads or writes them any more
        bool        pending  = false;   // `stream` has not waited for `ready` yet
    } slot[2];
    int         cur_slot    = FFN_SLOT;
    block_q8_1* q8_1        = nullptr;  // [PREFILL_MAX_B, max(N, FF_CARD, DF_TAP_CARD)/32]

    // DFlash-2 scratch buffers
    float*              taps          = nullptr; // [PREFILL_CHUNK, DF_TAP_CARD] this card's columns of the 5 concatenated taps
    float*              df_ctx        = nullptr; // [PREFILL_MAX_B, DF_N]
    float*              df_x          = nullptr; // [DF_BLOCK_SIZE, DF_N]
    float*              df_norm       = nullptr; // [DF_BLOCK_SIZE, DF_N]
    float*              df_delta      = nullptr; // [DF_BLOCK_SIZE, DF_CONV_PROJ]
    float*              df_prep       = nullptr; // [DF_BLOCK_SIZE, DF_N]
    float*              df_gate       = nullptr; // [DF_DRAFT_K, DF_SEL_RANK]
    kernels::DraftCand* df_merged_dev = nullptr; // [DF_DRAFT_K, DF_SEL_TOPK] card 0 VRAM staging for k_dflash_pairs
    float*              gqa_split     = nullptr; // [GQA_SPLIT_FLOATS]
};

GlEngine::GlEngine(GlModel& model, int max_ctx, KvMode kv_mode)
    : model_(model), max_ctx_(std::max(max_ctx, 256)), kv_mode_(kv_mode) {
    try {
#if defined(FNX_HIP)
    if (NCARD == 2) {
        const std::vector<int> devs{model_.card(0).dev, model_.card(1).dev};
        const PeerDecision pd = peer_decide(std::getenv("FNX_PEER"), PEER_DEFAULT_ON, [&](std::string& why) { return peer_enable_and_probe(devs, why); });
        peer_on_ = pd.use;
        if (!pd.line.empty()) std::fprintf(stderr, "[glimmer] %s\n", pd.line.c_str());
    }
#endif
    if (!peer_on_) {
        for (int c = 0; c < NCARD; ++c) {
            gl_ck(cudaHostAlloc(&ar_in_f16_[c], (size_t) AR_MAX_ELEMS * sizeof(uint16_t), cudaHostAllocDefault), "cudaHostAlloc(ar_in_f16)");
            gl_ck(cudaHostAlloc(&ar_in_f32_[c], (size_t) AR_F32_THRESHOLD * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc(ar_in_f32)");
        }
        gl_ck(cudaHostAlloc(&ar_out_f16_, (size_t) AR_MAX_ELEMS * sizeof(uint16_t), cudaHostAllocDefault), "cudaHostAlloc(ar_out_f16)");
        gl_ck(cudaHostAlloc(&ar_out_f32_, (size_t) AR_F32_THRESHOLD * sizeof(float), cudaHostAllocDefault), "cudaHostAlloc(ar_out_f32)");
    }
    gl_ck(cudaHostAlloc(&host_emb_, (size_t) PREFILL_CHUNK * N * sizeof(float), cudaHostAllocDefault),
          "cudaHostAlloc(host_emb)");
    gl_ck(cudaHostAlloc(&host_logits_, (size_t) VOCAB * sizeof(float), cudaHostAllocDefault),
          "cudaHostAlloc(host_logits)");
    gl_ck(cudaHostAlloc(&host_verify_logits_, (size_t) MAX_VERIFY_B * VOCAB * sizeof(float), cudaHostAllocDefault),
          "cudaHostAlloc(host_verify_logits)");
    gl_ck(cudaHostAlloc(&host_pen_ids_, (size_t) kernels::PEN_MAX_HIST * sizeof(int32_t), cudaHostAllocDefault),
          "cudaHostAlloc(host_pen_ids)");
    sample_buf_.resize(VOCAB);
    pen_counts_.assign(VOCAB, 0);

    const auto& arch = model_.arch();
    const bool has_df = model_.has_dflash();
    const int swa_cap  = swa_kv_rows(arch.sliding_window, max_ctx_);
    const int full_cap = kv_rows(max_ctx_);
    swa_kv_.rows = swa_cap;
    swa_kv_.base = 0;

    for (int c = 0; c < NCARD; ++c) {
        cs_[c] = std::make_unique<CardState>();
        auto& s = *cs_[c];
        s.dev = model_.card(c).dev;
        gl_ck(cudaSetDevice(s.dev), "cudaSetDevice(init)");
        gl_ck(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "cudaStreamCreate");
        gl_ck(cudaStreamCreateWithFlags(&s.bus, cudaStreamNonBlocking), "cudaStreamCreate(bus)");
        gl_ck(cudaStreamCreateWithFlags(&s.prep, cudaStreamNonBlocking), "cudaStreamCreate(prep)");
        for (auto& w : s.slot) {
            gl_ck(cudaEventCreateWithFlags(&w.ready, cudaEventDisableTiming), "cudaEventCreate");
            gl_ck(cudaEventCreateWithFlags(&w.released, cudaEventDisableTiming), "cudaEventCreate");
        }
        for (int h = 0; h < MAX_PARTS; ++h) {
            gl_ck(cudaEventCreateWithFlags(&s.computed[h], cudaEventDisableTiming), "cudaEventCreate");
            gl_ck(cudaEventCreateWithFlags(&s.reduced[h], cudaEventDisableTiming), "cudaEventCreate");
        }

        s.wmma = wmma_card();

        // Lay out SWA layers contiguously first (shiftable window), then Full layers contiguously (full context).
        size_t kv_off = 0;
        auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        size_t k_offs[NL]{}, v_offs[NL]{}, ks_offs[NL]{}, vs_offs[NL]{};
        const size_t swa_bytes = (size_t) swa_cap * N_KV_CARD * HD * sizeof(__half);
        const size_t swa_a     = align256(swa_bytes);
        size_t swa_base_off = 0;
        bool has_swa_base = false;
        for (int l = 0; l < NL; ++l) {
            if (!arch.sw_pattern[l]) continue;
            if (!has_swa_base) { swa_base_off = kv_off; has_swa_base = true; }
            k_offs[l] = kv_off; kv_off += swa_a;
            v_offs[l] = kv_off; kv_off += swa_a;
        }
        const size_t full_base_off = kv_off;
        const size_t full_f16_a    = align256((size_t) full_cap * N_KV_CARD * HD * sizeof(__half));
        const size_t full_q8_a     = align256((size_t) full_cap * N_KV_CARD * HD * sizeof(int8_t));
        const size_t full_s_a      = align256((size_t) full_cap * N_KV_CARD * 4 * sizeof(__half));
        for (int l = 0; l < NL; ++l) {
            if (arch.sw_pattern[l]) continue;
            if (kv_mode_ == KvMode::Q8Full) {
                k_offs[l]  = kv_off; kv_off += full_q8_a;
                ks_offs[l] = kv_off; kv_off += full_s_a;
                v_offs[l]  = kv_off; kv_off += full_q8_a;
                vs_offs[l] = kv_off; kv_off += full_s_a;
            } else {
                k_offs[l] = kv_off; kv_off += full_f16_a;
                v_offs[l] = kv_off; kv_off += full_f16_a;
            }
        }
        s.kv_pool_b = kv_off;
        gl_ck(cudaMalloc(&s.kv_pool, s.kv_pool_b), "cudaMalloc(kv_pool)");
        gl_ck(cudaMemset(s.kv_pool, 0, s.kv_pool_b), "cudaMemset(kv_pool)");
        char* kbase = static_cast<char*>(s.kv_pool);
        if (arch.n_sw_layers > 0) {
            s.swa_k0     = reinterpret_cast<__half*>(kbase + swa_base_off);
            s.swa_v0     = reinterpret_cast<__half*>(kbase + swa_base_off + swa_a);
            s.swa_stride = (2 * swa_a) / sizeof(__half);
        }
        if (arch.n_full_layers > 0) {
            if (kv_mode_ == KvMode::Q8Full) {
                s.full_q8_base        = kbase + full_base_off;
                s.full_q8_ks_off      = full_q8_a;
                s.full_q8_v_off       = full_q8_a + full_s_a;
                s.full_q8_vs_off      = 2 * full_q8_a + full_s_a;
                s.full_q8_layer_bytes = 2 * full_q8_a + 2 * full_s_a;
            } else {
                s.full_k0     = reinterpret_cast<__half*>(kbase + full_base_off);
                s.full_v0     = reinterpret_cast<__half*>(kbase + full_base_off + full_f16_a);
                s.full_stride = (2 * full_f16_a) / sizeof(__half);
            }
        }
        for (int l = 0; l < NL; ++l) {
            const bool use_q8 = (kv_mode_ == KvMode::Q8Full && arch.sw_pattern[l] == 0);
            if (use_q8) {
                s.cache_k_q8[l] = reinterpret_cast<int8_t*>(kbase + k_offs[l]);
                s.cache_k_s[l]  = reinterpret_cast<__half*>(kbase + ks_offs[l]);
                s.cache_v_q8[l] = reinterpret_cast<int8_t*>(kbase + v_offs[l]);
                s.cache_v_s[l]  = reinterpret_cast<__half*>(kbase + vs_offs[l]);
            } else {
                s.cache_k[l] = reinterpret_cast<__half*>(kbase + k_offs[l]);
                s.cache_v[l] = reinterpret_cast<__half*>(kbase + v_offs[l]);
            }
        }

        if (has_df) {
            const int dcap = df_kv_rows(model_.df_arch().sliding_window, max_ctx_);
            df_kv_.rows = dcap;
            size_t df_off = 0;
            size_t dk_off[DF_NL], dv_off[DF_NL];
            for (int l = 0; l < DF_NL; ++l) {
                const size_t bytes = (size_t) dcap * DF_N_KV_CARD * DF_HD * sizeof(__half);
                dk_off[l] = df_off; df_off = align256(df_off + bytes);
                dv_off[l] = df_off; df_off = align256(df_off + bytes);
            }
            s.df_kv_pool_b = df_off;
            gl_ck(cudaMalloc(&s.df_kv_pool, s.df_kv_pool_b), "cudaMalloc(df_kv_pool)");
            gl_ck(cudaMemset(s.df_kv_pool, 0, s.df_kv_pool_b), "cudaMemset(df_kv_pool)");
            char* dbase = static_cast<char*>(s.df_kv_pool);
            for (int l = 0; l < DF_NL; ++l) {
                s.df_cache_k[l] = reinterpret_cast<__half*>(dbase + dk_off[l]);
                s.df_cache_v[l] = reinterpret_cast<__half*>(dbase + dv_off[l]);
            }
        }

        size_t wo = 0;
        auto alloc_off = [&](size_t bytes) {
            const size_t o = wo;
            wo = align256(wo + bytes);
            return o;
        };
        const int max_q_dim  = std::max(Q_DIM_CARD, DF_Q_DIM_CARD);
        const int max_kv_dim = std::max(KV_DIM_CARD, DF_KV_DIM_CARD);
        const int max_q8_in  = std::max({N, FF_CARD, DF_TAP_CARD});

        const size_t o_res      = alloc_off((size_t) PREFILL_CHUNK * N * sizeof(float));
        const size_t o_xnorm    = alloc_off((size_t) PREFILL_MAX_B * N * sizeof(float));
        const size_t o_branch   = alloc_off((size_t) PREFILL_CHUNK * N * sizeof(float));
        const size_t o_q        = alloc_off((size_t) PREFILL_MAX_B * max_q_dim * sizeof(float));
        const size_t o_k        = alloc_off((size_t) PREFILL_MAX_B * max_kv_dim * sizeof(float));
        const size_t o_v        = alloc_off((size_t) PREFILL_MAX_B * max_kv_dim * sizeof(float));
        const size_t o_agate    = alloc_off((size_t) PREFILL_MAX_B * Q_DIM_CARD * sizeof(float));
        const size_t o_aout     = alloc_off((size_t) PREFILL_MAX_B * max_q_dim * sizeof(float));
        const size_t o_ffng     = alloc_off((size_t) PREFILL_MAX_B * FF_CARD * sizeof(float));
        const size_t o_ffnu     = alloc_off((size_t) PREFILL_MAX_B * FF_CARD * sizeof(float));
        const size_t o_logits   = alloc_off((size_t) MAX_VERIFY_B * VOCAB_CARD * sizeof(float));
        const size_t o_arf16    = alloc_off(peer_on_ ? 0 : (size_t) PREFILL_MAX_B * N * sizeof(__half));
        const size_t o_xf16     = alloc_off(s.wmma ? (size_t) PREFILL_MAX_B * max_q8_in * sizeof(__half) : 0);
        const size_t o_wf16     = alloc_off(s.wmma ? W_F16_ELEMS * sizeof(__half) : 0);
        const size_t o_wattn    = alloc_off(s.wmma ? W_ATTN_ELEMS * sizeof(__half) : 0);
        const size_t o_q8       = alloc_off((size_t) PREFILL_MAX_B * (max_q8_in / 32) * sizeof(block_q8_1));
        const size_t o_gqasplit = alloc_off((size_t) kernels::GQA_SPLIT_FLOATS * sizeof(float));

        size_t o_taps = 0, o_df_ctx = 0, o_df_x = 0, o_df_norm = 0, o_df_delta = 0, o_df_prep = 0;
        size_t o_df_gate = 0, o_df_merged = 0;
        if (has_df) {
            o_taps      = alloc_off((size_t) PREFILL_CHUNK * DF_TAP_CARD * sizeof(float));
            o_df_ctx    = alloc_off((size_t) PREFILL_MAX_B * DF_N * sizeof(float));
            o_df_x      = alloc_off((size_t) DF_BLOCK_SIZE * DF_N * sizeof(float));
            o_df_norm   = alloc_off((size_t) DF_BLOCK_SIZE * DF_N * sizeof(float));
            o_df_delta  = alloc_off((size_t) DF_BLOCK_SIZE * DF_CONV_PROJ * sizeof(float));
            o_df_prep   = alloc_off((size_t) DF_BLOCK_SIZE * DF_N * sizeof(float));
            o_df_gate   = alloc_off((size_t) DF_DRAFT_K * DF_SEL_RANK * sizeof(float));
            o_df_merged = alloc_off((size_t) DF_DRAFT_K * DF_SEL_TOPK * sizeof(kernels::DraftCand));
        }

        s.ws_pool_b = wo;
        gl_ck(cudaMalloc(&s.ws_pool, s.ws_pool_b), "cudaMalloc(ws_pool)");
        char* wb = static_cast<char*>(s.ws_pool);
        s.x_f16 = reinterpret_cast<__half*>(wb + o_xf16);
        s.slot[FFN_SLOT].w    = reinterpret_cast<__half*>(wb + o_wf16);
        s.slot[FFN_SLOT].cap  = W_F16_ELEMS;
        s.slot[ATTN_SLOT].w   = reinterpret_cast<__half*>(wb + o_wattn);
        s.slot[ATTN_SLOT].cap = W_ATTN_ELEMS;
        gl_ck(cudaHostAlloc(&host_out_[c], sizeof(HostOut), cudaHostAllocDefault), "cudaHostAlloc(host_out)");
        *host_out_[c] = {};
#if defined(FNX_HIP)
        gl_ck(hipExtMallocWithFlags((void**) &s.d_err, sizeof(kernels::ErrWord), hipDeviceMallocFinegrained), "err word");
        const kernels::ErrWord err_word{0, &host_out_[c]->err};
        gl_ck(cudaMemcpy(s.d_err, &err_word, sizeof(err_word), cudaMemcpyHostToDevice), "cudaMemcpy(err)");
        if (peer_on_) {
            const size_t fl = (size_t) 2 * kernels::P2P_BLKS * sizeof(uint64_t);
            gl_ck(hipExtMallocWithFlags((void**) &s.p2p_buf, 2 * P2P_SLOT_BYTES, hipDeviceMallocFinegrained), "peer buffer");
            gl_ck(hipExtMallocWithFlags((void**) &s.p2p_flag, fl, hipDeviceMallocFinegrained), "peer flags");
            gl_ck(cudaMemset(s.p2p_flag, 0, fl), "cudaMemset(peer flags)");
        }
#endif
        s.res       = reinterpret_cast<float*>(wb + o_res);
        s.x_norm    = reinterpret_cast<float*>(wb + o_xnorm);
        s.branch    = reinterpret_cast<float*>(wb + o_branch);
        s.q         = reinterpret_cast<float*>(wb + o_q);
        s.k         = reinterpret_cast<float*>(wb + o_k);
        s.v         = reinterpret_cast<float*>(wb + o_v);
        s.attn_gate = reinterpret_cast<float*>(wb + o_agate);
        s.attn_out  = reinterpret_cast<float*>(wb + o_aout);
        s.ffn_g     = reinterpret_cast<float*>(wb + o_ffng);
        s.ffn_u     = reinterpret_cast<float*>(wb + o_ffnu);
        s.logits    = reinterpret_cast<float*>(wb + o_logits);
        s.ar_f16    = reinterpret_cast<__half*>(wb + o_arf16);
        s.q8_1      = reinterpret_cast<block_q8_1*>(wb + o_q8);
        s.gqa_split = reinterpret_cast<float*>(wb + o_gqasplit);
        if (has_df) {
            s.taps          = reinterpret_cast<float*>(wb + o_taps);
            s.df_ctx        = reinterpret_cast<float*>(wb + o_df_ctx);
            s.df_x          = reinterpret_cast<float*>(wb + o_df_x);
            s.df_norm       = reinterpret_cast<float*>(wb + o_df_norm);
            s.df_delta      = reinterpret_cast<float*>(wb + o_df_delta);
            s.df_prep       = reinterpret_cast<float*>(wb + o_df_prep);
            s.df_gate       = reinterpret_cast<float*>(wb + o_df_gate);
            s.df_merged_dev = reinterpret_cast<kernels::DraftCand*>(wb + o_df_merged);
        }

        if (s.wmma) tile_weights(c);    // overwrites ws_pool

        std::fprintf(stderr, "[glimmer] card %d: kv=%.1f MiB (%s, swa_win=%d), df_kv=%.1f MiB, ws=%.1f MiB\n",
                     c, s.kv_pool_b / 1048576.0,
                     (kv_mode_ == KvMode::Q8Full ? "hybrid-q8" : "fp16"), swa_cap,
                     s.df_kv_pool_b / 1048576.0, s.ws_pool_b / 1048576.0);
    }

    if (peer_on_) {
        for (int c = 0; c < NCARD; ++c) {
            cs_[c]->p2p_peer  = cs_[NCARD - 1 - c]->p2p_buf;
            cs_[c]->p2p_pflag = cs_[NCARD - 1 - c]->p2p_flag;
        }
    }

    for (int c = 0; c < NCARD; ++c) {
        workers_[c] = std::thread(&GlEngine::worker_loop, this, c);
    }
    } catch (...) {
        cleanup();
        throw;
    }
}

void GlEngine::cleanup() noexcept {
    {
        std::lock_guard<std::mutex> lk(job_mtx_);
        job_kind_ = JobKind::Quit;
        job_seq_.fetch_add(1, std::memory_order_release);
    }
    job_cv_.notify_all();
    for (auto& w : workers_) if (w.joinable()) w.join();
    for (int c = 0; c < NCARD; ++c) {
        if (cs_[c]) {
            cudaSetDevice(cs_[c]->dev);
            for (cudaStream_t st : {cs_[c]->bus, cs_[c]->prep, cs_[c]->stream}) if (st) cudaStreamSynchronize(st);   // the last job may still run
            if (cs_[c]->stream)     { cudaStreamDestroy(cs_[c]->stream); cs_[c]->stream = nullptr; }
            if (cs_[c]->bus)        { cudaStreamDestroy(cs_[c]->bus);    cs_[c]->bus = nullptr; }
            if (cs_[c]->prep)       { cudaStreamDestroy(cs_[c]->prep);   cs_[c]->prep = nullptr; }
            for (auto& w : cs_[c]->slot) {
                if (w.ready)    { cudaEventDestroy(w.ready);    w.ready = nullptr; }
                if (w.released) { cudaEventDestroy(w.released); w.released = nullptr; }
            }
            for (int h = 0; h < MAX_PARTS; ++h) {
                if (cs_[c]->computed[h]) { cudaEventDestroy(cs_[c]->computed[h]); cs_[c]->computed[h] = nullptr; }
                if (cs_[c]->reduced[h])  { cudaEventDestroy(cs_[c]->reduced[h]);  cs_[c]->reduced[h] = nullptr; }
            }
            if (cs_[c]->d_err)      { cudaFree(cs_[c]->d_err);           cs_[c]->d_err = nullptr; }
            if (cs_[c]->p2p_buf)    { cudaFree(cs_[c]->p2p_buf);         cs_[c]->p2p_buf = nullptr; }
            if (cs_[c]->p2p_flag)   { cudaFree(cs_[c]->p2p_flag);        cs_[c]->p2p_flag = nullptr; }
            if (cs_[c]->ws_pool)    { cudaFree(cs_[c]->ws_pool);         cs_[c]->ws_pool = nullptr; }
            if (cs_[c]->df_kv_pool) { cudaFree(cs_[c]->df_kv_pool);      cs_[c]->df_kv_pool = nullptr; }
            if (cs_[c]->kv_pool)    { cudaFree(cs_[c]->kv_pool);         cs_[c]->kv_pool = nullptr; }
        }
        if (ar_in_f16_[c]) { cudaFreeHost(ar_in_f16_[c]); ar_in_f16_[c] = nullptr; }
        if (ar_in_f32_[c]) { cudaFreeHost(ar_in_f32_[c]); ar_in_f32_[c] = nullptr; }
    }
    if (ar_out_f16_)         { cudaFreeHost(ar_out_f16_);         ar_out_f16_ = nullptr; }
    if (ar_out_f32_)         { cudaFreeHost(ar_out_f32_);         ar_out_f32_ = nullptr; }
    for (HostOut*& h : host_out_) if (h) { cudaFreeHost(h); h = nullptr; }
    if (host_emb_)           { cudaFreeHost(host_emb_);           host_emb_ = nullptr; }
    if (host_logits_)        { cudaFreeHost(host_logits_);        host_logits_ = nullptr; }
    if (host_verify_logits_) { cudaFreeHost(host_verify_logits_); host_verify_logits_ = nullptr; }
    if (host_pen_ids_)       { cudaFreeHost(host_pen_ids_);       host_pen_ids_ = nullptr; }
}

GlEngine::~GlEngine() { cleanup(); }

void GlEngine::reset() {
    pos_ = 0;
    df_pos_ = 0;
    swa_kv_.base = 0;
    df_kv_.base = 0;
    history_.clear();
    store_.cut(0);
    job_branched_ = job_move_ = job_pen_gpu_ = verify_pen_gpu_ = false;      // a job that failed has left them set
}

void GlEngine::check_peer_err() const {
    for (int c = 0; c < NCARD; ++c) {
        if (host_out_[c] && *static_cast<const volatile uint32_t*>(&host_out_[c]->err)) {
            throw GpuError("strata-split-glimmer: card " + std::to_string(c) + " waited 10 s for the other card");
        }
    }
}

void GlEngine::sync() {
    for (int c = 0; c < NCARD; ++c) {
        if (!cs_[c]) continue;
        gl_ck(cudaSetDevice(cs_[c]->dev), "cudaSetDevice(sync)");
        gl_ck(cudaGetLastError(), "kernel launch");
        gl_ck(cudaStreamSynchronize(cs_[c]->stream), "sync");
    }
    check_peer_err();
}

void GlEngine::worker_loop(int c) {
    const cudaError_t dev_err = cudaSetDevice(cs_[c]->dev);
    uint64_t seen = 0;
    for (;;) {
        auto next = [&] { return job_seq_.load(std::memory_order_acquire) != seen; };
        if (!spin_until(next, SPIN_JOB)) {
            std::unique_lock<std::mutex> lk(job_mtx_);
            job_cv_.wait(lk, next);
        }
        ++seen;
        if (job_kind_ == JobKind::Quit) return;
        try {
            gl_ck(dev_err, "cudaSetDevice(worker)");
            cs_[c]->q8_src = cs_[c]->f16_src = nullptr;
            forget_unpacked(c);
            switch (job_kind_) {
                case JobKind::TargetForward:   run_target_forward(c); break;
                case JobKind::DraftIngestTaps: run_draft_ingest_taps(c); break;
                case JobKind::DraftPropose:    run_draft_propose(c); break;
                default: break;
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(job_mtx_);
                if (!worker_err_) worker_err_ = std::current_exception();
            }
            ar_bar_.abort();
        }
        if (job_done_.fetch_add(1, std::memory_order_acq_rel) == NCARD - 1) {
            { std::lock_guard<std::mutex> lk(job_mtx_); }
            done_cv_.notify_one();
        }
    }
}

void GlEngine::dispatch_job(JobKind kind) {
    check_peer_err();
    ar_bar_.rearm();
    worker_err_ = nullptr;
    job_kind_ = kind;
    job_done_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(job_mtx_);
        job_seq_.fetch_add(1, std::memory_order_release);
    }
    job_cv_.notify_all();
    auto done = [&] { return job_done_.load(std::memory_order_acquire) == NCARD; };
    if (!spin_until(done, SPIN_DONE)) {
        std::unique_lock<std::mutex> lk(job_mtx_);
        done_cv_.wait(lk, done);
    }
    if (worker_err_) {
        const std::exception_ptr e = worker_err_;
        recover();
        std::rethrow_exception(e);
    }
    if (kind == JobKind::TargetForward && job_logits_) require_finite(job_all_logits_ ? job_B_ : 1);
}

// Every logit of a row is NaN once its hidden state holds one. The KV caches hold it too then. Forgetting the tokens is not enough:
// attention reads whole tiles of keys, and a NaN in a masked row still reaches the sum. So the caches are cleared.
void GlEngine::require_finite(int rows) {
    bool finite = true;
    for (const HostOut* h : host_out_)
        for (int r = 0; r < rows; ++r) finite = finite && h->argmax[r].score > NO_LOGIT;
    if (finite) return;
    for (auto& s : cs_) {
        gl_ck(cudaSetDevice(s->dev), "cudaSetDevice");
        gl_ck(cudaMemsetAsync(s->kv_pool, 0, s->kv_pool_b, s->stream), "clear KV");
        if (s->df_kv_pool) gl_ck(cudaMemsetAsync(s->df_kv_pool, 0, s->df_kv_pool_b, s->stream), "clear drafter KV");
    }
    reset();
    store_.clear();      // the NaN may have come from there
    throw NonFiniteError("strata-split-glimmer: the logits are not finite");
}

// Calls f(array, bytes per position) for the KV arrays of `part` on card c.
template <class F> void GlEngine::each_kv_array(int c, KvPart part, F&& f) const {
    const auto& s = *cs_[c];
    const auto each = [&](auto* a, size_t row_elems) { f(reinterpret_cast<char*>(a), row_elems * sizeof(*a)); };
    if (part == KvPart::Draft) {
        for (int l = 0; l < DF_NL; ++l)
            for (__half* a : {s.df_cache_k[l], s.df_cache_v[l]}) each(a, (size_t) DF_N_KV_CARD * DF_HD);
        return;
    }
    for (int l = 0; l < NL; ++l) {
        if ((model_.arch().sw_pattern[l] != 0) != (part == KvPart::Swa)) continue;
        if (s.cache_k_q8[l]) {
            for (int8_t* a : {s.cache_k_q8[l], s.cache_v_q8[l]}) each(a, (size_t) N_KV_CARD * HD);
            for (__half* a : {s.cache_k_s[l], s.cache_v_s[l]})   each(a, (size_t) N_KV_CARD * 4);
        } else {
            for (__half* a : {s.cache_k[l], s.cache_v[l]}) each(a, (size_t) N_KV_CARD * HD);
        }
    }
}

size_t GlEngine::kv_bytes(KvPart part, int rows) const {
    size_t n = 0;
    for (int c = 0; c < NCARD; ++c) each_kv_array(c, part, [&](char*, size_t row) { n += row * (size_t) rows; });
    return n;
}

// Copies the first `rows` positions of `host` from or to the caches' rows from `row` on, both multiples of 16 (K and V keep 16 rows
// together). No job is running. Returns when the copy is done.
void GlEngine::copy_kv(KvPart part, int row, int rows, const KvSpan& host, bool to_host) {
    if (rows <= 0) return;
    const auto card = [&](int c) {
        gl_ck(cudaSetDevice(cs_[c]->dev), "cudaSetDevice");
        char* h = host.card[c].data();
        each_kv_array(c, part, [&](char* a, size_t bytes) {
            char* d = a + (size_t) row * bytes;
            const size_t n = (size_t) rows * bytes;
            if (to_host) gl_ck(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, cs_[c]->stream), "save KV");
            else         gl_ck(cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, cs_[c]->stream), "load KV");
            h += (size_t) (host.end - host.first) * bytes;
        });
        gl_ck(cudaStreamSynchronize(cs_[c]->stream), "KV copy");
    };
    static_assert(NCARD == 2);
    auto other = std::async(std::launch::async, card, 1);
    card(0);
    other.get();
}

KvSpan GlEngine::save_kv(KvPart part, int first, int end) {
    KvSpan s;
    s.first = first;
    s.end   = end;
    for (int c = 0; c < NCARD; ++c) {
        size_t row = 0;
        each_kv_array(c, part, [&](char*, size_t bytes) { row += bytes; });
        s.card[c] = HostBytes(row * (size_t) (end - first));
    }
    const int base = part == KvPart::Swa ? swa_kv_.base : part == KvPart::Draft ? df_kv_.base : 0;
    copy_kv(part, first - base, end - first, s, true);
    return s;
}

// The SWA rows in front of `new_base` are about to go: saves the checkpoints that need them.
void GlEngine::save_checkpoints(int new_base) {
    if (!store_.on()) return;
    const int window = (model_.arch().sliding_window + 15) & ~15;
    for (int at = (swa_kv_.base + window + CHECKPOINT_EVERY - 1) / CHECKPOINT_EVERY * CHECKPOINT_EVERY; at - window < new_base && at <= pos_; at += CHECKPOINT_EVERY) {
        if (store_.has_checkpoint(at)) continue;
        try {
            store_.add_checkpoint(std::make_shared<const KvSpan>(save_kv(KvPart::Swa, at - window, at)));
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "[glimmer] no memory for a KV checkpoint at %d\n", at);
            return;
        }
    }
}

// Copies the conversation on the cards to host memory. It stays on the cards.
void GlEngine::park_live() {
    const auto t0 = std::chrono::steady_clock::now();
    const int end        = (pos_ + 15) & ~15;
    const int swa_from   = std::max(swa_kv_.base, swa_first(pos_, model_.arch().sliding_window + PARK_SWA_SPARE));
    const int draft_from = model_.has_dflash() ? std::max(df_kv_.base, swa_first(pos_, model_.df_arch().sliding_window)) : end;
    store_.drop_older(history_, park_min_);
    Parked p;
    p.tokens = history_;
    p.swa    = store_.checkpoints();
    const size_t bytes = p.bytes() + kv_bytes(KvPart::Full, end) + kv_bytes(KvPart::Swa, end - swa_from) + kv_bytes(KvPart::Draft, end - draft_from);
    if (!store_.make_room(bytes)) {
        std::fprintf(stderr, "strata serve: conversation cache: skip parking (%d tokens need %zu MiB, which exceeds available budget)\n", pos_, bytes >> 20);
        return;
    }
    try {
        p.full = save_kv(KvPart::Full, 0, end);
        p.swa.push_back(std::make_shared<const KvSpan>(save_kv(KvPart::Swa, swa_from, end)));
        if (model_.has_dflash()) p.draft = save_kv(KvPart::Draft, draft_from, end);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking\n");
        return;
    }
    store_.park(std::move(p));
    std::fprintf(stderr, "strata serve: conversation cache: parked %d tokens in %.0f ms; parked=%zu bytes=%zu evictions=%d\n", pos_,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), store_.parked(), store_.parked_bytes(), store_.evictions());
}

// Finds the place among the first `limit` tokens where the prompt can go on, and brings the caches there. Returns it.
int GlEngine::resume_prompt(const std::vector<int>& tokens, int limit) {
    const int window = model_.arch().sliding_window;
    const int shared = shared_prefix(history_, tokens, limit);
    Resume live;
    if (swa_kv_.holds(shared, window)) live.at = shared;
    else live = resume_from(store_.checkpoints(), shared, window);

    KvStore::Hit hit = store_.take(tokens, limit, window, live.at + SWITCH_MIN);
    const bool other = !hit.conversation.tokens.empty();
    if (store_.on() && worth_keeping(pos_, other ? 0 : live.at, park_min_)) park_live();

    int at = other ? hit.resume.at : live.at;
    const Resume& from = other ? hit.resume : live;
    const int rows = (at + 15) & ~15;
    history_.clear();      // until the caches are whole again
    if (other) {
        const auto t0 = std::chrono::steady_clock::now();
        const Parked& p = hit.conversation;
        copy_kv(KvPart::Full, 0, rows, p.full, false);
        if (model_.has_dflash()) {
            const bool have = p.draft.first < at;
            df_kv_.base = have ? p.draft.first : at & ~15;
            if (have) copy_kv(KvPart::Draft, 0, rows - p.draft.first, p.draft, false);
        }
        store_.set_checkpoints(p.swa);
        std::fprintf(stderr, "strata serve: conversation cache: restored %d tokens in %.0f ms; ", at,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (from.swa) {
        swa_kv_.base = from.swa->first;
        copy_kv(KvPart::Swa, 0, std::min(rows, from.swa->end) - from.swa->first, *from.swa, false);
    }
    if (other) {
        // The rest of a conversation that only begins like this one is still wanted; else the cards have all of it now.
        if (worth_keeping((int) hit.conversation.tokens.size(), at, park_min_)) store_.park(std::move(hit.conversation));
        std::fprintf(stderr, "parked=%zu bytes=%zu\n", store_.parked(), store_.parked_bytes());
    }
    if (model_.has_dflash()) at = df_kv_.resume(at);
    if (at == 0) swa_kv_.base = df_kv_.base = 0;
    store_.cut(at);
    history_.assign(tokens.begin(), tokens.begin() + at);
    return pos_ = df_pos_ = at;
}

// Makes the target's 39 SWA KV caches take `rows` more rows behind pos_. No job is running. K and V both keep 16 rows together,
// so whole tiles move. Pieces of `shift` rows do not overlap their target.
void GlEngine::make_swa_room(int rows) {
    const int shift = swa_kv_.shift_for(pos_, rows);
    if (shift == 0) return;
    save_checkpoints(swa_kv_.base + shift);
    constexpr size_t ROW = (size_t) N_KV_CARD * HD;
    const int used = (pos_ - swa_kv_.base + 15) & ~15;
    const auto& arch = model_.arch();
    for (auto& s : cs_) {
        gl_ck(cudaSetDevice(s->dev), "cudaSetDevice");
        for (int l = 0; l < NL; ++l) {
            if (!arch.sw_pattern[l]) continue;
            for (__half* a : {s->cache_k[l], s->cache_v[l]})
                for (int at = shift; at < used; at += shift)
                    gl_ck(cudaMemcpyAsync(a + (size_t) (at - shift) * ROW, a + (size_t) at * ROW,
                                          (size_t) std::min(shift, used - at) * ROW * sizeof(__half),
                                          cudaMemcpyDeviceToDevice, s->stream), "move SWA KV");
        }
    }
    swa_kv_.base += shift;
}

// Makes the drafter's KV caches take `rows` more rows behind df_pos_. No job is running. K and V both keep 16 rows together, so whole
// tiles move. Pieces of `shift` rows do not overlap their target.
void GlEngine::make_draft_room(int rows) {
    const int shift = df_kv_.shift_for(df_pos_, rows);
    if (shift == 0) return;
    constexpr size_t ROW = (size_t) DF_N_KV_CARD * DF_HD;
    const int used = (df_pos_ - df_kv_.base + 15) & ~15;
    for (auto& s : cs_) {
        gl_ck(cudaSetDevice(s->dev), "cudaSetDevice");
        for (int l = 0; l < DF_NL; ++l)
            for (__half* a : {s->df_cache_k[l], s->df_cache_v[l]})
                for (int at = shift; at < used; at += shift)
                    gl_ck(cudaMemcpyAsync(a + (size_t) (at - shift) * ROW, a + (size_t) at * ROW, (size_t) std::min(shift, used - at) * ROW * sizeof(__half),
                                          cudaMemcpyDeviceToDevice, s->stream), "move drafter KV");
    }
    df_kv_.base += shift;
}

// After a failed job: let both cards run dry, realign the AllReduce counters and forget the cached tokens (a layer may hold
// half-written keys), so the next request starts clean.
void GlEngine::recover() {
    uint64_t tag = 0;
    for (auto& s : cs_) tag = std::max(tag, s->ar_tag);
    for (auto& s : cs_) {
        (void) cudaSetDevice(s->dev);
        (void) cudaStreamSynchronize(s->bus);
        (void) cudaStreamSynchronize(s->prep);
        (void) cudaStreamSynchronize(s->stream);
        if (s->d_err)    (void) cudaMemset(s->d_err, 0, sizeof(uint32_t));
        s->ar_tag = tag;
    }
    for (HostOut* h : host_out_) if (h) h->err = 0;
    reset();
}

// Every job whose results the CPU reads ends here.
void GlEngine::finish_job(int c) {
    gl_ck(cudaGetLastError(), "kernel launch");
    gl_ck(cudaStreamSynchronize(cs_[c]->stream), "sync");
    if (*static_cast<volatile uint32_t*>(&host_out_[c]->err)) throw GpuError("strata-split-glimmer: card " + std::to_string(c) + " waited 10 s for the other card");
}

void GlEngine::allreduce(int c, float* d_buf, int n_elems) { allreduce_on(c, cs_[c]->stream, d_buf, n_elems); }

// half: d_buf holds FP16 (peer access only)
void GlEngine::allreduce_on(int c, cudaStream_t stream, float* d_buf, int n_elems, bool half) {
#if defined(FNX_HIP)
    if (peer_on_) {
        auto& s = *cs_[c];
        const uint64_t tag = ++s.ar_tag;
        // Next to a computing stream a few groups fill the link as well; more of them stall every other kernel's memory traffic.
        const int blocks = stream == s.bus ? P2P_BUS_BLKS * (n_elems > 512 * N ? 2 : 1) : std::clamp(n_elems / 2048, 1, kernels::P2P_BLKS);
        if (half) {
            kernels::k_p2p_allreduce<true><<<blocks, 256, 0, stream>>>(reinterpret_cast<__half*>(d_buf), n_elems, s.p2p_buf, s.p2p_peer, s.p2p_flag, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err);
        } else if (n_elems <= N) {
            kernels::k_p2p_allreduce<false><<<blocks, 256, 0, stream>>>(d_buf, n_elems, s.p2p_buf, s.p2p_peer, s.p2p_flag, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err);
        } else {
            kernels::k_p2p_allreduce<true><<<blocks, 256, 0, stream>>>(d_buf, n_elems, s.p2p_buf, s.p2p_peer, s.p2p_flag, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err);
        }
        return;
    }
#endif
    if (half) throw std::runtime_error("strata-split-glimmer: the AllReduce through host memory takes floats");
    (void) stream;   // the host path blocks until the card is done and has no second stream
    host_allreduce(c, d_buf, n_elems);
}

// Quantizations the matrix kernels read directly (the codecs of gl_fast.cuh).
inline bool has_codec(uint32_t t) {
    return t == fnx::T_Q4_K || t == fnx::T_Q5_K || t == fnx::T_Q6_K || t == fnx::T_Q4_0 || t == fnx::T_Q8_0 || t == fnx::T_IQ4_XS;
}
#if defined(FNX_HIP)
// f(codec) for a tiled matrix of type t
template <class F>
void with_codec(uint32_t t, F&& f) {
    switch (t) {
        case fnx::T_Q4_K:   return f(kernels::Q4K{});
        case fnx::T_Q5_K:   return f(kernels::Q5K{});
        case fnx::T_Q6_K:   return f(kernels::Q6K{});
        case fnx::T_Q4_0:   return f(kernels::Q40{});
        case fnx::T_Q8_0:   return f(kernels::Q80{});
        case fnx::T_IQ4_XS: return f(kernels::IQ4XS{});
        default:            return f(kernels::F16{});
    }
}
#endif

// Rearrange this card's matrices for the matrix kernels, through the work buffers, which hold nothing yet.
void GlEngine::tile_weights(int c) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    // Matrices projected together are tiled together: one without a codec keeps its group in GGUF order.
    std::vector<const GlMatrix*> mixed;
    auto group = [&](std::initializer_list<const GlMatrix*> g) {
        for (const GlMatrix* m : g) if (!has_codec(m->ggml_type)) { mixed.insert(mixed.end(), g); return; }
    };
    const GlCardW& cw = model_.card(c);
    for (const GlLayerW& l : cw.layers) { group({&l.wq, &l.wk, &l.wv, &l.wgate}); group({&l.wffn_gate, &l.wffn_up}); }
    for (const DfLayerW& l : cw.df_layers) { group({&l.wq, &l.wk, &l.wv}); group({&l.wffn_gate, &l.wffn_up}); }
    size_t biggest = 0;
    for (const GlMatrix* m : model_.matrices(c)) biggest = std::max(biggest, m->bytes);
    struct DevBuf {
        void* p = nullptr;
        ~DevBuf() noexcept { if (p) (void) cudaFree(p); }
    } own;
    if (biggest > s.ws_pool_b) gl_ck(cudaMalloc(&own.p, biggest), "cudaMalloc(tile scratch)");
    void* tmp = own.p ? own.p : s.ws_pool;
    for (GlMatrix* m : model_.matrices(c)) {
        const bool quant = has_codec(m->ggml_type), bf16 = m->ggml_type == fnx::T_BF16, f16 = m->ggml_type == fnx::T_F16;
        if (m->tiled || std::find(mixed.begin(), mixed.end(), m) != mixed.end() || !(quant || bf16 || f16) || m->n_out % 16 != 0 || m->n_in % 256 != 0) continue;
        gl_ck(cudaMemcpyAsync(tmp, m->d_ptr, m->bytes, cudaMemcpyDeviceToDevice, s.stream), "tile copy");
        if (quant) {
            with_codec(m->ggml_type, [&](auto codec) {
                using C = decltype(codec);
                if constexpr (!std::is_same_v<C, kernels::F16>)
                    kernels::k_tile<C><<<2048, 256, 0, s.stream>>>(static_cast<const uint8_t*>(tmp), static_cast<uint4*>(m->d_ptr), m->n_out, m->n_in / 256);
            });
        }
        else if (bf16) kernels::k_tile_16bit<true><<<2048, 256, 0, s.stream>>>(static_cast<const uint16_t*>(tmp), static_cast<__half*>(m->d_ptr), m->n_out, m->n_in);
        else           kernels::k_tile_16bit<false><<<2048, 256, 0, s.stream>>>(static_cast<const uint16_t*>(tmp), static_cast<__half*>(m->d_ptr), m->n_out, m->n_in);
        m->tiled = true;
    }
    gl_ck(cudaStreamSynchronize(s.stream), "tile sync");
#else
    (void) c;
#endif
}

// out = m x for `rows` rows, for up to 4 matrices with the same input. same_x: x is unchanged since the last call, so its
// quantized / FP16 copy is reused.
void GlEngine::project(int c, const float* x, int rows, bool same_x, std::initializer_list<Proj> ps) {
    auto& s = *cs_[c];
    if (!same_x) s.q8_src = s.f16_src = nullptr;
    const int n_in = ps.begin()->m->n_in;
    if (ps.begin()->m->tiled) {
        if (s.f16_src != x) {
            kernels::k_f32_to_f16<<<(rows * (n_in / 2) + 255) / 256, 256, 0, s.stream>>>(x, s.x_f16, rows * n_in);
            s.f16_src = x;
        }
        project_f16(c, s.x_f16, n_in, rows, ps);
        return;
    }
    for (const Proj& p : ps) {
        if (is_qdot_type(p.m->ggml_type) && s.q8_src != x) {
            kernels::k_quantize_q8_1<<<(rows * (n_in >> 5) + 7) / 8, 256, 0, s.stream>>>(x, s.q8_1, rows, n_in);
            s.q8_src = x;
        }
        kernels::launch_gemm(p.m->d_ptr, p.m->ggml_type, x, s.q8_1, p.out, p.m->n_out, n_in, rows, s.stream);
    }
}

// Where the matrix kernel of `m` may write its rows on the other card for the next AllReduce; nullptr when it cannot. That slot is
// free: the other card has finished the AllReduce before the last one, or it could not have taken part in the last.
void* GlEngine::peer_slot(int c, const GlMatrix& m) const {
    const auto& s = *cs_[c];
    if (!peer_on_ || !m.tiled || !has_codec(m.ggml_type)) return nullptr;
    return static_cast<char*>(s.p2p_peer) + ((s.ar_tag + 1) & 1) * P2P_SLOT_BYTES;
}

// The same for tiled matrices, on an FP16 input with ldx values per row. With `peer` (a peer_slot, one
// matrix, up to 32 rows) the rows also go to the other card.
void GlEngine::project_f16(int c, const __half* x, int ldx, int rows, std::initializer_list<Proj> ps, void* peer, bool half_out) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    const int  n_in = ps.begin()->m->n_in;
    if (has_codec(ps.begin()->m->ggml_type) && rows >= DENSE_MIN_ROWS) {
        if (const __half* w = unpacked_set(c, ps)) {
            kernels::TiledSet set{};
            int i = 0, n = 0;
            for (const Proj& p : ps) {
                set.out[i]     = p.out;
                set.n_out[i]   = p.m->n_out;
                set.tiles[i++] = n += p.m->n_out;
            }
            const int blocks = (rows + kernels::PT_ROWS - 1) / kernels::PT_ROWS * ((n + kernels::PT_COLS - 1) / kernels::PT_COLS);
            if (half_out) kernels::k_prompt_gemm<__half><<<blocks, 128, 0, s.stream>>>(set, x, w, rows, n, n_in, ldx);
            else          kernels::k_prompt_gemm<float><<<blocks, 128, 0, s.stream>>>(set, x, w, rows, n, n_in, ldx);
            return;
        }
        if (half_out) throw std::runtime_error("strata-split-glimmer: no room to unpack a stage's weights");
        for (const Proj& p : ps) dense_project(c, *p.m, x, ldx, p.out, rows);
        return;
    }
    if (ldx != n_in) throw std::runtime_error("strata-split-glimmer: strided input for a small batch");
    // One launch per type, but IQ4_XS takes Q5_K along: llama.cpp's IQ4_XS files keep attn_v in it.
    const bool has_iq4 = std::any_of(ps.begin(), ps.end(), [](const Proj& p) { return p.m->ggml_type == fnx::T_IQ4_XS; });
    const auto launch_type = [&](const Proj& p) -> uint32_t { return has_iq4 && p.m->ggml_type == fnx::T_Q5_K ? fnx::T_IQ4_XS : p.m->ggml_type; };
    for (auto first = ps.begin(); first != ps.end(); ++first) {
        const uint32_t type = launch_type(*first);
        if (std::any_of(ps.begin(), first, [&](const Proj& p) { return launch_type(p) == type; })) continue;
        for (int r = 0; r < rows; r += TILED_ROWS) {
            kernels::TiledSet set{};
            int i = 0, tiles = 0;
            bool pairs = true, mixed = false;
            for (const Proj& p : ps) {
                if (launch_type(p) != type) continue;
                set.other[i]   = p.m->ggml_type != type;
                mixed          = mixed || set.other[i];
                pairs          = pairs && p.m->n_out % 32 == 0;
                set.w[i]       = static_cast<const uint4*>(p.m->d_ptr);
                set.out[i]     = p.out + (size_t) r * p.m->n_out;
                set.n_out[i]   = p.m->n_out;
                set.tiles[i++] = tiles += p.m->n_out / 16;
            }
            const int T = std::min(TILED_ROWS, rows - r);
            const auto launch = [&](auto tt, auto nt) {
                constexpr int TT = decltype(tt)::value, NT = decltype(nt)::value;
                const __half* xr = x + (size_t) r * n_in;
                if (mixed) {
                    kernels::k_tiled_wmma<kernels::IQ4XS, TT, NT, false, kernels::Q5K><<<tiles / NT, 256, 0, s.stream>>>(set, xr, n_in, T, nullptr);
                    return;
                }
                with_codec(type, [&](auto codec) {
                    kernels::k_tiled_wmma<decltype(codec), TT, NT><<<tiles / NT, 32 * kernels::column_waves<decltype(codec), TT>, 0, s.stream>>>(set, xr, n_in, T, nullptr);
                });
            };
            const auto by_rows = [&](auto nt) {
                if (T <= 32)      launch(std::integral_constant<int, 2>{}, nt);
                else if (T <= 48) launch(std::integral_constant<int, 3>{}, nt);
                else              launch(std::integral_constant<int, 4>{}, nt);
            };
            if (peer) {
                const auto send = [&](auto tt) {
                    constexpr int TT = decltype(tt)::value;
                    with_codec(type, [&](auto codec) {
                        kernels::k_tiled_wmma<decltype(codec), TT, 1, true><<<tiles, 32 * kernels::column_waves<decltype(codec), TT, true>, 0, s.stream>>>(
                            set, x, n_in, T, static_cast<uint4*>(peer));
                    });
                };
                if (T <= 16) send(std::integral_constant<int, 1>{});
                else         send(std::integral_constant<int, 2>{});
            } else if (T <= 16) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            else if (pairs) by_rows(std::integral_constant<int, 2>{});
            else            by_rows(std::integral_constant<int, 1>{});
        }
    }
#else
    (void) c; (void) x; (void) ldx; (void) rows; (void) ps; (void) peer; (void) half_out;
#endif
}

// In a decode step the memory idles between the attention's input products and the FFN. This reads the first part of the FFN's gate
// and up weights into the memory-side cache meanwhile, next to `stream`, which never waits for it. For Q8_0 only: measured on
// 2 x RX 7900 XTX, a verify pass of 16 rows went from 20.5 to 19.6 ms, while Q4_K got slower. With more groups or bytes the
// kernels beside it lose more than the FFN gains.
template <typename Layer>
void GlEngine::prefetch_ffn(int c, const Layer& l, bool wide) {
#if defined(FNX_HIP)
    // Behind the long attention of a layer that sees the whole context there is time for more, and fewer groups disturb it less.
    const int    GROUPS = wide ? 12 : 20;
    const size_t BYTES  = wide ? 30'000'000 : 20'000'000;      // of each matrix
    if (!can_fuse_ffn(l) || l.wffn_gate.ggml_type != fnx::T_Q8_0) return;
    auto& s = *cs_[c];
    gl_ck(cudaEventRecord(s.computed[0], s.stream), "event(prefetch)");
    gl_ck(cudaStreamWaitEvent(s.prep, s.computed[0], 0), "wait(prefetch)");
    for (const GlMatrix* m : {&l.wffn_gate, &l.wffn_up})
        kernels::k_prefetch<<<GROUPS, 128, 0, s.prep>>>(static_cast<const uint32_t*>(m->d_ptr), std::min(m->bytes, BYTES) / 128);
#else
    (void) c; (void) l; (void) wide;
#endif
}

// The FFN of up to 32 rows from x_f16 in two launches.
template <typename Layer>
bool GlEngine::can_fuse_ffn(const Layer& l) const {
    return cs_[0]->wmma && l.wffn_gate.tiled && l.wffn_up.tiled && l.wffn_down.tiled &&
           has_codec(l.wffn_gate.ggml_type) && l.wffn_up.ggml_type == l.wffn_gate.ggml_type;
}
template <typename Layer>
void GlEngine::fused_ffn(int c, const Layer& l, int n, int n_ff, int rows, float* out, void* peer) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    __half* h = reinterpret_cast<__half*>(s.ffn_g);
    with_codec(l.wffn_gate.ggml_type, [&](auto codec) {
        const auto launch = [&](auto tt) {
            constexpr int TT = decltype(tt)::value;
            kernels::k_tiled_swiglu<decltype(codec), TT><<<n_ff / 16, 32 * kernels::column_waves<decltype(codec), TT>, 0, s.stream>>>(
                static_cast<const uint4*>(l.wffn_gate.d_ptr), static_cast<const uint4*>(l.wffn_up.d_ptr), s.x_f16, h, n_ff, n, rows);
        };
        if (rows <= 16) launch(std::integral_constant<int, 1>{});
        else            launch(std::integral_constant<int, 2>{});
    });
    project_f16(c, h, n_ff, rows, {{&l.wffn_down, out}}, peer);
#else
    (void) c; (void) l; (void) n; (void) n_ff; (void) rows; (void) out; (void) peer;
#endif
}

// The FP16 copy of a tiled quantized matrix in the current slot. It stays valid until forget_unpacked(), so all parts of a chunk
// share it. Everything that reads a slot runs on `stream` in launch order, so the space may be handed out again without waiting.
const __half* GlEngine::unpacked(int c, const GlMatrix& m) {
    auto& s = *cs_[c];
    auto& at = s.slot[s.cur_slot];
    for (const auto& u : at.have) if (u.m == &m) return u.w;
    const size_t n = (size_t) m.n_out * m.n_in;
    if (at.used + n > at.cap) forget_unpacked(c);
    if (n > at.cap) throw std::runtime_error("strata-split-glimmer: matrix too large to unpack");
    return unpack_to(c, s.cur_slot, m, s.stream);
}

const __half* GlEngine::unpack_to(int c, int slot, const GlMatrix& m, cudaStream_t stream) {
    auto& at = cs_[c]->slot[slot];
    __half* w = at.w + at.used;
#if defined(FNX_HIP)
    const int n_sb = m.n_in / 256;
    const int blocks = (m.n_out / 16 * n_sb + 1) / 2;
    const auto* src = static_cast<const uint4*>(m.d_ptr);
    with_codec(m.ggml_type, [&](auto codec) {
        if constexpr (std::is_same_v<decltype(codec), kernels::Q4K>) kernels::k_unpack_q4k_f16<<<blocks, 256, 0, stream>>>(src, w, m.n_out, n_sb);
        else kernels::k_unpack_f16<decltype(codec)><<<blocks, 256, 0, stream>>>(src, w, m.n_out, n_sb);
    });
#else
    (void) stream;
#endif
    at.used += (size_t) m.n_out * m.n_in;
    at.have.push_back({&m, w});
    return w;
}

// Unpacks a stage's weights into `slot` on `prep`, once the stage that used the slot before has released it.
void GlEngine::prefetch_weights(int c, int slot, std::initializer_list<const GlMatrix*> ms) {
    auto& s = *cs_[c];
    auto& at = s.slot[slot];
    at.have.clear();
    at.used = 0;
    gl_ck(cudaStreamWaitEvent(s.prep, at.released, 0), "wait(released)");
    for (const GlMatrix* m : ms) unpack_to(c, slot, *m, s.prep);
    gl_ck(cudaEventRecord(at.ready, s.prep), "event(ready)");
    at.pending = true;
}

// Makes `slot` the current one. Without a prefetch it starts out empty.
void GlEngine::use_weights(int c, int slot) {
    auto& s = *cs_[c];
    auto& at = s.slot[s.cur_slot = slot];
    if (at.pending) gl_ck(cudaStreamWaitEvent(s.stream, at.ready, 0), "wait(ready)");
    else            forget_unpacked(c);
    at.pending = false;
}

void GlEngine::release_weights(int c) {
    auto& s = *cs_[c];
    gl_ck(cudaEventRecord(s.slot[s.cur_slot].released, s.stream), "event(released)");
}

// The same for up to 4 matrices with the same input, whose rows then follow each other; nullptr when they do not fit together.
const __half* GlEngine::unpacked_set(int c, std::initializer_list<Proj> ps) {
    auto& s = *cs_[c];
    auto& at_slot = s.slot[s.cur_slot];
    size_t total = 0;
    for (const Proj& p : ps) {
        if (!p.m->tiled || !has_codec(p.m->ggml_type)) return nullptr;
        total += (size_t) p.m->n_out * p.m->n_in;
    }
    if (total > at_slot.cap) return nullptr;
    const bool have = std::any_of(at_slot.have.begin(), at_slot.have.end(), [&](const auto& u) { return u.m == ps.begin()->m; });
    if (!have && at_slot.used + total > at_slot.cap) forget_unpacked(c);
    const __half* first = nullptr;
    size_t at = 0;
    for (const Proj& p : ps) {
        const __half* w = unpacked(c, *p.m);
        if (!first) first = w;
        if (w != first + at) return nullptr;
        at += (size_t) p.m->n_out * p.m->n_in;
    }
    return first;
}

void GlEngine::forget_unpacked(int c) {
    auto& at = cs_[c]->slot[cs_[c]->cur_slot];
    at.have.clear();
    at.used = 0;
}

void GlEngine::dense_project(int c, const GlMatrix& m, const __half* x, int ldx, float* out, int rows) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    const auto* xb = reinterpret_cast<const uint16_t*>(x);
    const auto* wb = reinterpret_cast<const uint16_t*>(unpacked(c, m));
    if (strata_pf_gemm96_f16_ld(xb, ldx, wb, m.n_in, out, rows, m.n_out, m.n_in, m.n_out, s.stream)) return;
    if (strata_pf_gemm_f16_ld(xb, ldx, wb, m.n_in, out, rows, m.n_out, m.n_in, m.n_out, 0.0f, s.stream)) return;
    if (ldx == m.n_in && strata_wmma_gemm_f16(xb, wb, out, rows, m.n_out, m.n_in, m.n_out, 0.0f, s.stream)) return;
    throw std::runtime_error("strata-split-glimmer: no FP16 matrix kernel for this shape");
#else
    (void) c; (void) m; (void) x; (void) ldx; (void) out; (void) rows;
#endif
}

void GlEngine::attend(int c, const __half* ck, const __half* cv, int pos0, int T, int kv_len,
                      int n_head, int n_kv, int sw_win, bool causal, const kernels::RowMap& map) {
    auto& s = *cs_[c];
    const float scale  = 1.0f / std::sqrt((float) HD);
    const int   seen   = sw_win > 0 ? std::min(kv_len, sw_win) : kv_len;
    const int   splits = kernels::choose_gqa_splits(seen, T, n_head, s.wmma ? 16 : 1);
#if defined(FNX_HIP)
    if (s.wmma) {
        kernels::k_attention_wmma<1><<<dim3(n_head, (T + 15) / 16, splits), 32, 0, s.stream>>>(
            s.q, ck, cv, s.attn_out, s.gqa_split, pos0, T, kv_len, n_head, n_kv, sw_win, causal, scale, splits, nullptr, nullptr, map);
    } else
#endif
    {
        (void) map;
        kernels::k_gqa_attention_fp16_w32<<<dim3(n_head, T, splits), 32, 0, s.stream>>>(
            s.q, ck, cv, s.attn_out, s.gqa_split, pos0, kv_len, n_head, n_kv, sw_win, causal, scale, splits);
    }
    if (splits > 1) kernels::k_gqa_split_reduce<<<dim3(n_head, T), HD, 0, s.stream>>>(s.gqa_split, s.attn_out, n_head, splits, nullptr);
}

// The attention of a decode step, with the output gate if there is one, into x_f16. False, with nothing launched, where the matrix
// kernel cannot do it.
bool GlEngine::attend_block(int c, const __half* ck, const __half* cv, int pos0, int T, int kv_len, int n_head, int n_kv, int sw_win,
                            bool causal, const float* gate, const kernels::RowMap& map) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    if (!s.wmma || T > MAX_VERIFY_B) return false;
    const int seen   = sw_win > 0 ? std::min(kv_len, sw_win) : kv_len;
    const int blocks = (seen + 15) / 16 > ATTN_BLOCK_TILES ? ATTN_LONG_BLOCKS : 1;
    kernels::k_attention_wmma<ATTN_BLOCK_WAVES><<<dim3(n_head, (T + 15) / 16, blocks), 32 * ATTN_BLOCK_WAVES, 0, s.stream>>>(
        s.q, ck, cv, nullptr, s.gqa_split, pos0, T, kv_len, n_head, n_kv, sw_win, causal, 1.0f / std::sqrt((float) HD), blocks * ATTN_BLOCK_WAVES,
        gate, s.x_f16, map);
    if (blocks > 1) kernels::k_gqa_split_reduce<<<dim3(n_head, T), HD, 0, s.stream>>>(s.gqa_split, s.x_f16, n_head, blocks, gate);
    return true;
#else
    (void) c; (void) ck; (void) cv; (void) pos0; (void) T; (void) kv_len; (void) n_head; (void) n_kv; (void) sw_win; (void) causal; (void) gate; (void) map;
    return false;
#endif
}

void GlEngine::attend_q8(int c, const int8_t* ck, const __half* cks, const int8_t* cv, const __half* cvs,
                         int pos0, int T, int kv_len, int n_head, int n_kv, bool causal, const kernels::RowMap& map) {
    auto& s = *cs_[c];
    const float scale  = 1.0f / std::sqrt((float) HD);
    const int   splits = kernels::choose_gqa_splits(kv_len, T, n_head, s.wmma ? 16 : 1);
#if defined(FNX_HIP)
    if (s.wmma) {
        kernels::k_attention_wmma_q8<1><<<dim3(n_head, (T + 15) / 16, splits), 32, 0, s.stream>>>(
            s.q, ck, cks, cv, cvs, s.attn_out, s.gqa_split, pos0, T, kv_len, n_head, n_kv, causal, scale, splits, nullptr, nullptr, map);
    } else
#endif
    {
        (void) map;
        kernels::k_gqa_attention_q8_w32<<<dim3(n_head, T, splits), 32, 0, s.stream>>>(
            s.q, ck, cks, cv, cvs, s.attn_out, s.gqa_split, pos0, kv_len, n_head, n_kv, causal, scale, splits);
    }
    if (splits > 1) kernels::k_gqa_split_reduce<<<dim3(n_head, T), HD, 0, s.stream>>>(s.gqa_split, s.attn_out, n_head, splits, nullptr);
}

bool GlEngine::attend_block_q8(int c, const int8_t* ck, const __half* cks, const int8_t* cv, const __half* cvs,
                               int pos0, int T, int kv_len, int n_head, int n_kv, bool causal, const float* gate, const kernels::RowMap& map) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    if (!s.wmma || T > MAX_VERIFY_B) return false;
    const int blocks = (kv_len + 15) / 16 > ATTN_BLOCK_TILES ? ATTN_LONG_BLOCKS : 1;
    kernels::k_attention_wmma_q8<ATTN_BLOCK_WAVES><<<dim3(n_head, (T + 15) / 16, blocks), 32 * ATTN_BLOCK_WAVES, 0, s.stream>>>(
        s.q, ck, cks, cv, cvs, nullptr, s.gqa_split, pos0, T, kv_len, n_head, n_kv, causal, 1.0f / std::sqrt((float) HD), blocks * ATTN_BLOCK_WAVES,
        gate, s.x_f16, map);
    if (blocks > 1) kernels::k_gqa_split_reduce<<<dim3(n_head, T), HD, 0, s.stream>>>(s.gqa_split, s.x_f16, n_head, blocks, gate);
    return true;
#else
    (void) c; (void) ck; (void) cks; (void) cv; (void) cvs; (void) pos0; (void) T; (void) kv_len; (void) n_head; (void) n_kv; (void) causal; (void) gate; (void) map;
    return false;
#endif
}

// AllReduce through host memory, without peer access:
//   - Direct FP32 when n_elems <= AR_F32_THRESHOLD (decode B=1..2: skips 2 GPU conv kernels & FP16 loss)
//   - Vectorized FP16 when n_elems > AR_F32_THRESHOLD (prefill/verify: halves PCIe traffic)
void GlEngine::host_allreduce(int c, float* d_buf, int n_elems) {
    auto& s = *cs_[c];
    if (n_elems <= AR_F32_THRESHOLD) {
        gl_ck(cudaMemcpyAsync(ar_in_f32_[c], d_buf, (size_t) n_elems * sizeof(float),
                              cudaMemcpyDeviceToHost, s.stream), "ar32 D2H");
        gl_ck(cudaStreamSynchronize(s.stream), "ar32 sync D2H");

        ar_bar_.wait(NCARD);

        const int chunk = (n_elems + NCARD - 1) / NCARD;
        const int i0 = c * chunk;
        const int i1 = std::min(n_elems, i0 + chunk);
        if constexpr (NCARD == 2) {
            const float* a = ar_in_f32_[0];
            const float* b = ar_in_f32_[1];
            float* out = ar_out_f32_;
            for (int i = i0; i < i1; ++i) out[i] = a[i] + b[i];
        } else {
            for (int i = i0; i < i1; ++i) {
                float sum = 0.0f;
                for (int k = 0; k < NCARD; ++k) sum += ar_in_f32_[k][i];
                ar_out_f32_[i] = sum;
            }
        }

        ar_bar_.wait(NCARD);

        gl_ck(cudaMemcpyAsync(d_buf, ar_out_f32_, (size_t) n_elems * sizeof(float),
                              cudaMemcpyHostToDevice, s.stream), "ar32 H2D");
        return;
    }

    const int n_vec2 = (n_elems + 1) >> 1;
    const int blocks = (n_vec2 + 255) / 256;
    kernels::k_f32_to_f16<<<blocks, 256, 0, s.stream>>>(d_buf, s.ar_f16, n_elems);
    gl_ck(cudaMemcpyAsync(ar_in_f16_[c], s.ar_f16, (size_t) n_elems * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, s.stream), "ar D2H");
    gl_ck(cudaStreamSynchronize(s.stream), "ar sync D2H");

    ar_bar_.wait(NCARD);

    const int chunk = (n_elems + NCARD - 1) / NCARD;
    const int i0 = c * chunk;
    const int i1 = std::min(n_elems, i0 + chunk);
    for (int i = i0; i < i1; ++i) {
        float sum = 0.0f;
        for (int k = 0; k < NCARD; ++k) sum += fp16_to_f32(ar_in_f16_[k][i]);
        ar_out_f16_[i] = f32_to_fp16(sum);
    }

    ar_bar_.wait(NCARD);

    gl_ck(cudaMemcpyAsync(s.ar_f16, ar_out_f16_, (size_t) n_elems * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, s.stream), "ar H2D");
    kernels::k_f16_to_f32<<<blocks, 256, 0, s.stream>>>(s.ar_f16, d_buf, n_elems);
}

void GlEngine::run_target_forward(int c) {
    auto& s = *cs_[c];
    const auto& cw   = model_.card(c);
    const auto& arch = model_.arch();
    const auto& df   = model_.df_arch();
    const int T      = job_B_;

    if (job_raw_emb_) {      // through `branch`, which nothing uses yet
        uint8_t* rows = reinterpret_cast<uint8_t*>(s.branch);
        if (T <= MAX_VERIFY_B) rows = reinterpret_cast<uint8_t*>(host_emb_);      // a few rows cost less than a copy command
        else gl_ck(cudaMemcpyAsync(rows, host_emb_, (size_t) T * kernels::Q8_0_ROW, cudaMemcpyHostToDevice, s.stream), "emb H2D");
        kernels::k_embed_q8_0<<<T, 256, 0, s.stream>>>(rows, s.res, arch.rms_eps);
    } else {
        gl_ck(cudaMemcpyAsync(s.res, host_emb_, (size_t) T * N * sizeof(float), cudaMemcpyHostToDevice, s.stream), "emb H2D");
    }

    // A long chunk runs in parts. All pass every stage in turn on `stream`; the AllReduce of one runs on `bus` meanwhile.
    // Without peer access nothing overlaps, so only a chunk too long for one launch is split.
    struct Part { int id, row, rows; bool half = false; };   // half: its branch is FP16
    Part parts[MAX_PARTS] = {{0, 0, T}};
    int  n_parts = 1;
    if (T >= (peer_on_ ? PIPE_MIN_ROWS : PREFILL_MAX_B + 1)) {
        const int want = std::max(2, (T + PREFILL_MAX_B - 1) / PREFILL_MAX_B);
        const int tile = T / want >= DENSE_MIN_ROWS ? 128 : TILED_ROWS;   // rows the matrix kernels take at a time
        const int each = std::min(((T + want - 1) / want + tile - 1) / tile * tile, PREFILL_MAX_B);   // at most `want` parts
        n_parts = 0;
        for (int r = 0; r < T; r += each, ++n_parts) parts[n_parts] = {n_parts, r, std::min(each, T - r)};
    }
    const bool pipelined = n_parts > 1 && peer_on_;
    const auto unpacks = [&](const GlMatrix& m) { return m.tiled && has_codec(m.ggml_type); };
    const bool ahead = s.wmma && pipelined && parts[0].rows >= DENSE_MIN_ROWS &&      // the weights of a stage are unpacked before it starts
                       std::all_of(std::begin(cw.layers), std::end(cw.layers), [&](const GlLayerW& w) {
                           return unpacks(w.wq) && unpacks(w.wk) && unpacks(w.wv) && unpacks(w.wgate) && unpacks(w.wo) &&
                                  unpacks(w.wffn_gate) && unpacks(w.wffn_up) && unpacks(w.wffn_down);
                       });
    for (Part& p : parts) p.half = ahead && p.rows >= DENSE_MIN_ROWS;
    const bool fused     = T <= MAX_VERIFY_B && peer_on_;   // a decode step: the AllReduce runs inside the norm that follows it

    kernels::RowMap map;
    if (job_branched_) {
        map.identity = false;
        std::copy(plan_.at, plan_.at + T, map.at);
        std::copy(plan_.path, plan_.path + T, map.path);
    }

    // Whether the matrix kernel in front of the coming fused AllReduce has sent the rows; if not, the AllReduce does.
    bool sent = false;
    const auto send_to = [&](const GlMatrix& m, int rows) {
        void* peer = fused && rows > 1 ? peer_slot(c, m) : nullptr;
        sent = peer != nullptr;
        return peer;
    };
    const auto reduce = [&](const Part& h) {
        float* branch = s.branch + (size_t) h.row * N;
        if (fused) return;
        if (!pipelined) return allreduce(c, branch, h.rows * N);
        gl_ck(cudaEventRecord(s.computed[h.id], s.stream), "event(computed)");
        gl_ck(cudaStreamWaitEvent(s.bus, s.computed[h.id], 0), "wait(computed)");
        allreduce_on(c, s.bus, branch, h.rows * N, h.half);
        gl_ck(cudaEventRecord(s.reduced[h.id], s.bus), "event(reduced)");
    };
    // Build an inline TapSlice for the residual after layer `l` (fused into add_and_norm, avoiding cudaMemcpy2DAsync).
    const auto make_tap = [&](const Part& h, int l) -> kernels::TapSlice {
        kernels::TapSlice ts{};
        if (!job_taps_ || !df.enabled) return ts;
        for (int i = 0; i < DF_N_TAPS; ++i) {
            if (df.target_layers[i] != l + 1) continue;
            const int lo = std::max(i * N, c * DF_TAP_CARD), hi = std::min((i + 1) * N, (c + 1) * DF_TAP_CARD);
            if (lo >= hi) continue;
            ts.dst      = s.taps + (size_t) h.row * DF_TAP_CARD;
            ts.res_i0   = (lo - i * N) >> 2;
            ts.res_i1   = (hi - i * N) >> 2;
            ts.dst_off4 = (lo - c * DF_TAP_CARD) >> 2;
            return ts;
        }
        return ts;
    };
    // Fallback only if a GGUF lists the same layer more than once in target_layers (not the case for Muse-Glimmer).
    const auto extra_tap = [&](const Part& h, int l) {
        if (!job_taps_ || !df.enabled) return;
        bool seen_one = false;
        for (int i = 0; i < DF_N_TAPS; ++i) {
            if (df.target_layers[i] != l + 1) continue;
            const int lo = std::max(i * N, c * DF_TAP_CARD), hi = std::min((i + 1) * N, (c + 1) * DF_TAP_CARD);
            if (lo >= hi) continue;
            if (!seen_one) { seen_one = true; continue; }
            gl_ck(cudaMemcpy2DAsync(s.taps + (size_t) h.row * DF_TAP_CARD + (lo - c * DF_TAP_CARD), (size_t) DF_TAP_CARD * sizeof(float),
                                    s.res + (size_t) h.row * N + (lo - i * N), (size_t) N * sizeof(float),
                                    (size_t) (hi - lo) * sizeof(float), (size_t) h.rows, cudaMemcpyDeviceToDevice, s.stream), "tap D2D");
        }
    };
    // Waits for the part's reduced branch, adds it to the residual and leaves the next stage's input in x_f16 (tiled weights)
    // or x_norm.
    const auto add_and_norm = [&](const Part& h, const float* post_w, const float* next_w, bool f16, kernels::TapSlice tap = {}) {
        float* res          = s.res + (size_t) h.row * N;
        const float* branch = s.branch + (size_t) h.row * N;
#if defined(FNX_HIP)
        if (fused) {
            const uint64_t tag = ++s.ar_tag;
            const auto launch = [&](auto half, auto pushed, auto* out) {
                kernels::k_p2p_reduce_norm<decltype(half)::value, decltype(pushed)::value><<<h.rows, 256, 0, s.stream>>>(branch, res, post_w, next_w, out,
                    POST_NORM_EPS, arch.rms_eps, s.p2p_buf, s.p2p_peer, s.p2p_flag, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err, tap);
            };
            const auto by_mode = [&](auto* out) {
                if (h.rows == 1)       launch(std::false_type{}, std::integral_constant<int, 0>{}, out);
                else if (!sent)        launch(std::true_type{}, std::integral_constant<int, 0>{}, out);
                else if (h.rows <= 16) launch(std::true_type{}, std::integral_constant<int, 1>{}, out);
                else                   launch(std::true_type{}, std::integral_constant<int, 2>{}, out);
            };
            if (f16) by_mode(s.x_f16);
            else     by_mode(s.x_norm);
            sent = false;
            return;
        }
#endif
        if (pipelined) gl_ck(cudaStreamWaitEvent(s.stream, s.reduced[h.id], 0), "wait(reduced)");
        const auto launch = [&](auto* b, auto* out) {
            kernels::k_residual_post_rmsnorm<<<h.rows, 256, 0, s.stream>>>(res, b, post_w, next_w, out, N, POST_NORM_EPS, arch.rms_eps, tap);
        };
        const auto from = [&](auto* b) { f16 ? launch(b, s.x_f16) : launch(b, s.x_norm); };
        h.half ? from(reinterpret_cast<const __half*>(branch)) : from(branch);
    };
    const auto project_next = [&](const Part& h, const float* x, bool in_x_f16, std::initializer_list<Proj> ps) {
        const GlMatrix& m = *ps.begin()->m;
        if (in_x_f16 && m.tiled) project_f16(c, s.x_f16, m.n_in, h.rows, ps);
        else                     project(c, x, h.rows, false, ps);
    };
    // The stage's last product, into the part's branch. The input is in x, and in x_f16 as well if the weights are tiled.
    const auto project_out = [&](const Part& h, const GlMatrix& m, const float* x) {
        float* branch = s.branch + (size_t) h.row * N;
        if (h.half) project_f16(c, s.x_f16, m.n_in, h.rows, {{&m, branch}}, nullptr, true);
        else        project_next(h, x, true, {{&m, branch}});
    };

    const auto store_kv = [&](const Part& h, int l) {      // the keys and values alone, from x_f16
        const auto& lw    = cw.layers[l];
        const bool is_sw  = (arch.sw_pattern[l] != 0);
        const int  pos0   = job_pos0_ + h.row;
        project_f16(c, s.x_f16, N, h.rows, {{&lw.wk, s.k}, {&lw.wv, s.v}});
        if (kv_mode_ == KvMode::Q8Full && !is_sw) {
            kernels::k_qk_norm_nope_kv_q8<<<dim3(N_KV_CARD, h.rows), HD, 0, s.stream>>>(
                nullptr, s.k, s.v, lw.q_norm, lw.k_norm,
                s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l],
                pos0, N_HEAD_CARD, N_KV_CARD, arch.rms_eps);
        } else {
            const int slot0 = is_sw ? (pos0 - swa_kv_.base) : pos0;
            kernels::k_qk_norm_rope_kv<<<dim3(N_KV_CARD, h.rows), HD / 2, 0, s.stream>>>(
                nullptr, s.k, s.v, lw.q_norm, lw.k_norm, s.cache_k[l], s.cache_v[l], pos0, slot0,
                N_HEAD_CARD, N_KV_CARD, HD, arch.rms_eps, arch.rope_base, is_sw, true, map);
        }
    };
    // With `normed`, x_f16 holds the stage's input already.
    const auto attention_stage = [&](const Part& h, int l, bool normed = false) {
        const auto& lw = cw.layers[l];
        const bool is_sw  = (arch.sw_pattern[l] != 0);
        const int  sw_win = is_sw ? arch.sliding_window : 0;
        const int  pos0   = job_pos0_ + h.row;
        const int  R      = h.rows;

        if (normed) {
        } else if (l == 0) {
            if (lw.wq.tiled) kernels::k_rmsnorm<__half><<<R, 256, 0, s.stream>>>(s.res + (size_t) h.row * N, lw.attn_norm, s.x_f16, N, arch.rms_eps);
            else             kernels::k_rmsnorm<<<R, 256, 0, s.stream>>>(s.res + (size_t) h.row * N, lw.attn_norm, s.x_norm, N, arch.rms_eps);
        } else {
            add_and_norm(h, cw.layers[l - 1].post_ffw_norm, lw.attn_norm, lw.wq.tiled, make_tap(h, l - 1));
            extra_tap(h, l - 1);
        }
        project_next(h, s.x_norm, true, {{&lw.wq, s.q}, {&lw.wk, s.k}, {&lw.wv, s.v}, {&lw.wgate, s.attn_gate}});
        if (fused) prefetch_ffn(c, lw, !is_sw && pos0 > 8192);

        if (kv_mode_ == KvMode::Q8Full && !is_sw) {
            kernels::k_qk_norm_nope_kv_q8<<<dim3(N_HEAD_CARD + N_KV_CARD, R), HD, 0, s.stream>>>(
                s.q, s.k, s.v, lw.q_norm, lw.k_norm,
                s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l],
                pos0, N_HEAD_CARD, N_KV_CARD, arch.rms_eps);
            if (lw.wo.tiled && R <= MAX_VERIFY_B && attend_block_q8(c, s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l], pos0, R, pos0 + R, N_HEAD_CARD, N_KV_CARD, true, s.attn_gate, map)) {
                project_f16(c, s.x_f16, lw.wo.n_in, R, {{&lw.wo, s.branch + (size_t) h.row * N}}, send_to(lw.wo, R));
                reduce(h);
                return;
            }
            attend_q8(c, s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l], pos0, R, pos0 + R, N_HEAD_CARD, N_KV_CARD, true, map);
        } else {
            const int slot0 = is_sw ? (pos0 - swa_kv_.base) : pos0;
            kernels::k_qk_norm_rope_kv<<<dim3(N_HEAD_CARD + N_KV_CARD, R), HD / 2, 0, s.stream>>>(
                s.q, s.k, s.v, lw.q_norm, lw.k_norm, s.cache_k[l], s.cache_v[l], pos0, slot0,
                N_HEAD_CARD, N_KV_CARD, HD, arch.rms_eps, arch.rope_base, is_sw, true, map);
            if (lw.wo.tiled && R <= MAX_VERIFY_B && attend_block(c, s.cache_k[l], s.cache_v[l], slot0, R, slot0 + R, N_HEAD_CARD, N_KV_CARD, sw_win, true, s.attn_gate, map)) {
                project_f16(c, s.x_f16, lw.wo.n_in, R, {{&lw.wo, s.branch + (size_t) h.row * N}}, send_to(lw.wo, R));
                reduce(h);
                return;
            }
            attend(c, s.cache_k[l], s.cache_v[l], slot0, R, slot0 + R, N_HEAD_CARD, N_KV_CARD, sw_win, true, map);
        }

        const int gate_blocks = (R * Q_DIM_CARD / 4 + 255) / 256;
        if (lw.wo.tiled) kernels::k_attn_gate<<<gate_blocks, 256, 0, s.stream>>>(s.attn_out, s.attn_gate, s.x_f16, R * Q_DIM_CARD);
        else             kernels::k_attn_gate<<<gate_blocks, 256, 0, s.stream>>>(s.attn_out, s.attn_gate, s.attn_out, R * Q_DIM_CARD);
        project_out(h, lw.wo, s.attn_out);
        reduce(h);
    };
    const auto ffn_stage = [&](const Part& h, int l) {
        const auto& lw = cw.layers[l];
        add_and_norm(h, lw.post_attn_norm, lw.ffn_norm, lw.wffn_gate.tiled);
#if defined(FNX_HIP)
        if (h.rows <= MAX_VERIFY_B && can_fuse_ffn(lw)) {
            fused_ffn(c, lw, N, FF_CARD, h.rows, s.branch + (size_t) h.row * N, send_to(lw.wffn_down, h.rows));
            reduce(h);
            return;
        }
#endif
#if defined(FNX_HIP)
        if (h.rows >= DENSE_MIN_ROWS && can_fuse_ffn(lw)) {
            if (const __half* w = unpacked_set(c, {{&lw.wffn_gate, nullptr}, {&lw.wffn_up, nullptr}})) {
                static_assert(FF_CARD % 48 == 0);
                __half* out = reinterpret_cast<__half*>(s.ffn_g);
                kernels::k_prompt_swiglu<<<(h.rows + kernels::PT_ROWS - 1) / kernels::PT_ROWS * (FF_CARD / 48), 128, 0, s.stream>>>(s.x_f16, w, out, h.rows, FF_CARD, N, N);
                project_f16(c, out, FF_CARD, h.rows, {{&lw.wffn_down, s.branch + (size_t) h.row * N}}, nullptr, h.half);
                reduce(h);
                return;
            }
        }
#endif
        project_next(h, s.x_norm, true, {{&lw.wffn_gate, s.ffn_g}, {&lw.wffn_up, s.ffn_u}});
        const int glu_blocks = (h.rows * FF_CARD / 4 + 255) / 256;
        if (lw.wffn_down.tiled) kernels::k_swiglu<<<glu_blocks, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, s.x_f16, h.rows * FF_CARD);
        else                    kernels::k_swiglu<<<glu_blocks, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, s.ffn_g, h.rows * FF_CARD);
        project_out(h, lw.wffn_down, s.ffn_g);
        reduce(h);
    };

    // Of a prompt's last layer only the last row is read, and only where the prompt ends; the other rows leave their keys and values.
    const GlLayerW& top = cw.layers[NL - 1];
    const bool trim = T >= 2 && !job_all_logits_ && top.wq.tiled && top.wk.tiled && top.wv.tiled && top.wgate.tiled &&
                      !(job_taps_ && df.enabled && std::find(std::begin(df.target_layers), std::end(df.target_layers), NL) != std::end(df.target_layers));
    const auto fetch = [&](int slot, int l) {
        if (!ahead || l >= NL) return;
        const GlLayerW& w = cw.layers[l];
        if (l == NL - 1 && trim) { if (slot == ATTN_SLOT) prefetch_weights(c, slot, {&w.wk, &w.wv}); }
        else if (slot == ATTN_SLOT) prefetch_weights(c, slot, {&w.wq, &w.wk, &w.wv, &w.wgate, &w.wo});
        else                        prefetch_weights(c, slot, {&w.wffn_gate, &w.wffn_up, &w.wffn_down});
    };
    for (auto& w : s.slot) w.pending = false;
    fetch(ATTN_SLOT, 0);
    fetch(FFN_SLOT, 0);
    for (int l = 0; l < NL - (trim ? 1 : 0); ++l) {
        use_weights(c, ATTN_SLOT);
        for (int i = 0; i < n_parts; ++i) attention_stage(parts[i], l);
        if (ahead) release_weights(c);
        fetch(ATTN_SLOT, l + 1);
        use_weights(c, FFN_SLOT);
        for (int i = 0; i < n_parts; ++i) ffn_stage(parts[i], l);
        if (ahead) release_weights(c);
        fetch(FFN_SLOT, l + 1);
    }
    if (trim) {
        use_weights(c, ATTN_SLOT);
        for (int i = 0; i < n_parts; ++i) {
            add_and_norm(parts[i], cw.layers[NL - 2].post_ffw_norm, top.attn_norm, true, make_tap(parts[i], NL - 2));
            extra_tap(parts[i], NL - 2);
            store_kv(parts[i], NL - 1);
        }
        if (job_logits_) {
            const int last = parts[n_parts - 1].rows - 1;
            if (last > 0) gl_ck(cudaMemcpyAsync(s.x_f16, s.x_f16 + (size_t) last * N, (size_t) N * sizeof(__half), cudaMemcpyDeviceToDevice, s.stream), "last row");
            parts[0] = {0, T - 1, 1};
            n_parts  = 1;
            attention_stage(parts[0], NL - 1, true);
            ffn_stage(parts[0], NL - 1);
        }
        if (ahead) release_weights(c);
    }
    s.cur_slot = FFN_SLOT;
    if (!trim || job_logits_) {
        for (int i = 0; i < n_parts; ++i) {   // the output head reads the last part's rows from x_norm
            add_and_norm(parts[i], top.post_ffw_norm, cw.output_norm, false, make_tap(parts[i], NL - 1));
            extra_tap(parts[i], NL - 1);
        }
    }

    if (job_logits_) {
        const int logit_rows = job_all_logits_ ? T : 1;
        const float* logit_x = job_all_logits_ ? s.x_norm : (s.x_norm + (size_t) (parts[n_parts - 1].rows - 1) * N);
        project(c, logit_x, logit_rows, false, {{&cw.output_weight, s.logits}});
        kernels::k_softcap_scale<<<(((logit_rows * VOCAB_CARD + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(
            s.logits, logit_rows * VOCAB_CARD, arch.logit_scale, arch.logit_softcap);

        if (job_pen_gpu_) {
            kernels::PenPlan pp{};
            for (int r = 0; r < T; ++r) {
                pp.token[r]  = plan_.token[r];
                pp.parent[r] = plan_.parent[r];
                pp.at[r]     = plan_.at[r];
            }
            kernels::k_apply_penalties<<<logit_rows, 256, 0, s.stream>>>(
                s.logits, host_pen_ids_, job_pen_len_, pp, job_pen_sp_.repeat_last_n,
                job_pen_sp_.repeat_penalty, job_pen_sp_.presence_penalty, job_pen_sp_.frequency_penalty,
                VOCAB_CARD, c * VOCAB_CARD);
        }

        kernels::k_argmax_local<<<logit_rows, 256, 0, s.stream>>>(
            s.logits, reinterpret_cast<kernels::DraftCand*>(host_out_[c]->argmax), VOCAB_CARD, c * VOCAB_CARD);

        if (job_need_ == Logits::Candidates) {
            kernels::k_sample_candidates<<<logit_rows, 256, 0, s.stream>>>(
                s.logits, reinterpret_cast<kernels::DraftCand*>(host_out_[c]->cands), VOCAB_CARD, c * VOCAB_CARD);
        }
        if (job_need_ == Logits::All) {
            float* h_dst = job_all_logits_ ? host_verify_logits_ : host_logits_;
            for (int r = 0; r < logit_rows; ++r) {
                gl_ck(cudaMemcpyAsync(h_dst + (size_t) r * VOCAB + c * VOCAB_CARD,
                                      s.logits + (size_t) r * VOCAB_CARD,
                                      (size_t) VOCAB_CARD * sizeof(float),
                                      cudaMemcpyDeviceToHost, s.stream), "logits D2H");
            }
        }
    }
    finish_job(c);
}

// The CPU reads nothing of this, so the job ends once everything is launched; the next one on `stream` comes behind it. What
// reaches the unpacked weights from `prep` has to wait for the release at the end.
void GlEngine::run_draft_ingest_taps(int c) {
    auto& s = *cs_[c];
    const auto& cw = model_.card(c);
    const auto& df = model_.df_arch();
    const int T       = job_B_;
    const int df_pos  = job_pos0_;
    const int slot0   = df_pos - df_kv_.base;
    if (job_move_) {
        kernels::RowMoves m;
        for (int r = commit_row_; m.n < T; r = plan_.parent[r]) m.from[T - 1 - m.n++] = (int8_t) r;
        const auto& arch = model_.arch();
        if (arch.n_sw_layers > 0) {
            kernels::k_move_kv_rows<<<arch.n_sw_layers * N_KV_CARD, HD, 0, s.stream>>>(
                s.swa_k0, s.swa_v0, s.swa_stride, N_KV_CARD, df_pos - swa_kv_.base, m);
        }
        if (arch.n_full_layers > 0) {
            if (kv_mode_ == KvMode::Q8Full) {
                kernels::k_move_kv_rows_q8<<<arch.n_full_layers * N_KV_CARD, HD, 0, s.stream>>>(
                    s.full_q8_base, s.full_q8_ks_off, s.full_q8_v_off, s.full_q8_vs_off,
                    s.full_q8_layer_bytes, N_KV_CARD, df_pos, m);
            } else {
                kernels::k_move_kv_rows<<<arch.n_full_layers * N_KV_CARD, HD, 0, s.stream>>>(
                    s.full_k0, s.full_v0, s.full_stride, N_KV_CARD, df_pos, m);
            }
        }
        if (!model_.has_dflash()) {
            gl_ck(cudaGetLastError(), "ingest move kernel launch");
            return;
        }
        kernels::k_move_rows<<<(DF_TAP_CARD / 4 + 255) / 256, 256, 0, s.stream>>>(s.taps, DF_TAP_CARD, m);
    }
    const auto project_taps = [&](int row, int rows, float* ctx) {
        project(c, s.taps + (size_t) row * DF_TAP_CARD, rows, false, {{&cw.df_fc, ctx}});
    };
    const auto store_kv = [&](int row, int rows, float* ctx) {
        kernels::k_rmsnorm<<<rows, 256, 0, s.stream>>>(ctx, cw.df_enc_norm, ctx, DF_N, df.rms_eps);
        for (int l = 0; l < DF_NL; ++l) {
            const auto& dl = cw.df_layers[l];
            project(c, ctx, rows, l > 0, {{&dl.wk, s.k}, {&dl.wv, s.v}});
            kernels::k_qk_norm_rope_kv<<<dim3(DF_N_KV_CARD, rows), DF_HD / 2, 0, s.stream>>>(
                nullptr, s.k, s.v, dl.q_norm, dl.k_norm,
                s.df_cache_k[l], s.df_cache_v[l], df_pos + row, slot0 + row,
                DF_N_HEAD_CARD, DF_N_KV_CARD, DF_HD, df.rms_eps, df.rope_base,
                true, false, {});
        }
    };
    if (T <= PREFILL_MAX_B || !peer_on_) {
        for (int row = 0; row < T; row += PREFILL_MAX_B) {
            const int rows = std::min(PREFILL_MAX_B, T - row);
            project_taps(row, rows, s.df_ctx);
            allreduce(c, s.df_ctx, rows * DF_N);
            store_kv(row, rows, s.df_ctx);
        }
        if (!s.slot[s.cur_slot].have.empty()) release_weights(c);
        gl_ck(cudaGetLastError(), "ingest kernel launch");
        return;
    }
    // A long chunk: while the AllReduce of one part runs on `bus`, the next one is projected. The contexts lie in `branch`.
    static_assert(DF_N == N);
    const auto finish_part = [&](int i) {
        const int row = i * PREFILL_MAX_B;
        gl_ck(cudaStreamWaitEvent(s.stream, s.reduced[i], 0), "wait(reduced)");
        store_kv(row, std::min(PREFILL_MAX_B, T - row), s.branch + (size_t) row * N);
    };
    const int n_parts = (T + PREFILL_MAX_B - 1) / PREFILL_MAX_B;
    for (int i = 0; i < n_parts; ++i) {
        const int row = i * PREFILL_MAX_B, rows = std::min(PREFILL_MAX_B, T - row);
        float* ctx = s.branch + (size_t) row * N;
        project_taps(row, rows, ctx);
        gl_ck(cudaEventRecord(s.computed[i], s.stream), "event(computed)");
        gl_ck(cudaStreamWaitEvent(s.bus, s.computed[i], 0), "wait(computed)");
        allreduce_on(c, s.bus, ctx, rows * DF_N);
        gl_ck(cudaEventRecord(s.reduced[i], s.bus), "event(reduced)");
        if (i > 0) finish_part(i - 1);
    }
    finish_part(n_parts - 1);
    if (!s.slot[s.cur_slot].have.empty()) release_weights(c);
    gl_ck(cudaGetLastError(), "ingest kernel launch");
}

void GlEngine::run_draft_propose(int c) {
    auto& s = *cs_[c];
    const auto& cw = model_.card(c);
    const auto& df = model_.df_arch();
    const int M      = DF_BLOCK_SIZE;
    const int H      = DF_N;
    const int df_pos = job_pos0_;
    const int slot0  = df_pos - df_kv_.base;      // attention sees distances only, so it takes the row for the position

    gl_ck(cudaMemcpyAsync(s.df_x, host_emb_, (size_t) H * sizeof(float),
                          cudaMemcpyHostToDevice, s.stream), "df anchor H2D");
    kernels::k_fill_mask_rows<<<(H + 255) / 256, 256, 0, s.stream>>>(s.df_x, cw.df_mask_emb, M, H);

    // Fused: one kernel takes the summed branch through the convolution and the residual to the next norm, whose result it leaves
    // in df_norm and, for the projection that follows, in x_f16. Every input of a projection then goes straight into x_f16.
    // Both cards must decide alike; the selector's matrix is on card 0 only.
    const GlMatrix& head = cw.df_head.d_ptr ? cw.df_head : cw.output_weight;
    const bool fused = peer_on_ && s.wmma && head.tiled && model_.card(0).df_sel_hidden.tiled &&
                       std::all_of(std::begin(cw.df_layers), std::end(cw.df_layers), [&](const DfLayerW& l) {
                           return l.attn_conv_proj.tiled && l.ffn_conv_proj.tiled && l.wq.tiled && l.wo.tiled && can_fuse_ffn(l);
                       });
    const dim3 conv_grid((H + 255) / 256, M);
    // df_norm through the first convolution, into the input of `next`.
    const auto conv_in = [&](const GlMatrix& conv, const float* base, bool in_x_f16, std::initializer_list<Proj> next) {
        if (in_x_f16) project_f16(c, s.x_f16, H, M, {{&conv, s.df_delta}});
        else          project(c, s.df_norm, M, false, {{&conv, s.df_delta}});
        if (fused) {
            kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(s.df_norm, s.df_delta, base, s.x_f16, M, H, 0);
            if (next.size()) project_f16(c, s.x_f16, H, M, next);
        } else {
            kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(s.df_norm, s.df_delta, base, s.df_prep, M, H, 0);
            if (next.size()) project(c, s.df_prep, M, false, next);
        }
    };
    // The branch through the AllReduce (`sent`: the matrix kernel in front has sent it) and the second convolution into the
    // residual, then the next stage's norm.
    const auto conv_out = [&](bool sent, const float* base, const float* next_norm) {
#if defined(FNX_HIP)
        if (fused) {
            const uint64_t tag = ++s.ar_tag;
            const auto launch = [&](auto pushed) {
                kernels::k_p2p_reduce_conv_norm<decltype(pushed)::value><<<M, 256, 0, s.stream>>>(s.branch, s.df_delta, base, s.df_x, next_norm, s.df_norm, s.x_f16,
                    df.rms_eps, s.p2p_buf, s.p2p_peer, s.p2p_flag, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err);
            };
            if (sent) launch(std::true_type{});
            else      launch(std::false_type{});
            return;
        }
#endif
        allreduce(c, s.branch, M * H);
        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(s.branch, s.df_delta, base, s.df_prep, M, H, 1);
        kernels::k_add<<<(((M * H + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(s.df_x, s.df_prep, M * H);
        kernels::k_rmsnorm<<<M, 256, 0, s.stream>>>(s.df_x, next_norm, s.df_norm, H, df.rms_eps);
    };

    if (fused) kernels::k_rmsnorm_dual<<<M, 256, 0, s.stream>>>(s.df_x, cw.df_layers[0].attn_norm, s.df_norm, s.x_f16, H, df.rms_eps);
    else       kernels::k_rmsnorm<<<M, 256, 0, s.stream>>>(s.df_x, cw.df_layers[0].attn_norm, s.df_norm, H, df.rms_eps);
    for (int l = 0; l < DF_NL; ++l) {
        const auto& dl = cw.df_layers[l];
        conv_in(dl.attn_conv_proj, dl.attn_conv_base, fused, {{&dl.wq, s.q}, {&dl.wk, s.k}, {&dl.wv, s.v}});

        void* peer = nullptr;
        kernels::k_qk_norm_rope_kv<<<dim3(DF_N_HEAD_CARD + DF_N_KV_CARD, M), DF_HD / 2, 0, s.stream>>>(
            s.q, s.k, s.v, dl.q_norm, dl.k_norm,
            s.df_cache_k[l], s.df_cache_v[l], df_pos, slot0,
            DF_N_HEAD_CARD, DF_N_KV_CARD, DF_HD, df.rms_eps, df.rope_base,
            true, false, {});
        if (fused) prefetch_ffn(c, dl, false);
        if (fused && attend_block(c, s.df_cache_k[l], s.df_cache_v[l], slot0, M, slot0 + M, DF_N_HEAD_CARD, DF_N_KV_CARD, df.sliding_window, false, nullptr, {})) {
            peer = peer_slot(c, dl.wo);
            project_f16(c, s.x_f16, DF_Q_DIM_CARD, M, {{&dl.wo, s.branch}}, peer);
        } else {
            attend(c, s.df_cache_k[l], s.df_cache_v[l], slot0, M, slot0 + M, DF_N_HEAD_CARD, DF_N_KV_CARD, df.sliding_window, false, {});
            project(c, s.attn_out, M, false, {{&dl.wo, s.branch}});
        }
        conv_out(peer != nullptr, dl.attn_conv_base, dl.ffn_norm);

        peer = fused ? peer_slot(c, dl.wffn_down) : nullptr;
        if (fused) {
            conv_in(dl.ffn_conv_proj, dl.ffn_conv_base, true, {});
            fused_ffn(c, dl, H, DF_FF_CARD, M, s.branch, peer);
        } else {
            conv_in(dl.ffn_conv_proj, dl.ffn_conv_base, false, {{&dl.wffn_gate, s.ffn_g}, {&dl.wffn_up, s.ffn_u}});
            kernels::k_swiglu<<<(M * DF_FF_CARD / 4 + 255) / 256, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, s.ffn_g, M * DF_FF_CARD);
            project(c, s.ffn_g, M, false, {{&dl.wffn_down, s.branch}});
        }
        conv_out(peer != nullptr, dl.ffn_conv_base, l + 1 < DF_NL ? cw.df_layers[l + 1].attn_norm : cw.df_output_norm);
    }

    // Row 0 is the anchor; the drafts are the rows behind it.
    const auto project_drafts = [&](bool same_x, const GlMatrix& m, float* out) {
        if (fused) project_f16(c, s.x_f16 + H, H, DF_DRAFT_K, {{&m, out}});
        else       project(c, s.df_norm + H, DF_DRAFT_K, same_x, {{&m, out}});
    };
    project_drafts(false, head, s.logits);
    const int width = head.n_out;      // logits per card
    if (df.logit_softcap > 0.0f || df.logit_scale != 1.0f) {
        kernels::k_softcap_scale<<<(((DF_DRAFT_K * width + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(
            s.logits, DF_DRAFT_K * width, df.logit_scale, df.logit_softcap);
    }

    const float noise_weight = DRAFT_NOISE * job_draw_.temperature;
    if (job_draw_.noise)
        kernels::k_add_noise<<<dim3((width + 255) / 256, DF_DRAFT_K), 256, 0, s.stream>>>(s.logits, cw.df_head_ids, *job_draw_.noise, job_draw_.pos, noise_weight, width, c * width);

#if defined(FNX_HIP)
    if (peer_on_ && NCARD == 2) {
        // GPU-side P2P merge + selector in a single stream sync: eliminates the GPU -> CPU -> GPU roundtrip.
        // s.df_prep is dead after the 5-layer loop and holds local top-16 candidates in VRAM (no host-pinned GPU reads).
        kernels::DraftCand* local_topk = reinterpret_cast<kernels::DraftCand*>(s.df_prep);
        kernels::k_topk16_local<<<DF_DRAFT_K, 256, 0, s.stream>>>(s.logits, local_topk, width, c * width);
        const uint64_t tag = ++s.ar_tag;
        if (c == 1) {
            kernels::k_p2p_push_df_topk<<<1, 256, 0, s.stream>>>(
                local_topk, s.p2p_peer, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err);
            finish_job(c);
            return;
        }
        project_drafts(true, cw.df_sel_hidden, s.df_gate);
        const TokenNoise noise = job_draw_.noise ? *job_draw_.noise : TokenNoise{};
        kernels::k_dflash_merge_p2p<<<DF_DRAFT_K, 32, 0, s.stream>>>(
            local_topk, s.p2p_buf, cw.df_head_ids_all, s.df_merged_dev,
            &host_out_[0]->draft.id[0][0], job_draw_.noise != nullptr, noise, job_draw_.pos, noise_weight,
            s.p2p_flag, P2P_SLOT_BYTES, tag, s.d_err);
        kernels::k_dflash_pairs<<<DF_DRAFT_K, 32 * DF_SEL_TOPK, 0, s.stream>>>(
            cw.df_sel_pred, cw.df_sel_succ, s.df_merged_dev, s.df_gate, &host_out_[0]->draft.score[0][0][0], job_anchor_);
        finish_job(c);
        return;
    }
#endif

    kernels::k_topk16_local<<<DF_DRAFT_K, 256, 0, s.stream>>>(
        s.logits, reinterpret_cast<kernels::DraftCand*>(host_out_[c]->df_topk), width, c * width);

    if (c == 0) {
        project_drafts(true, cw.df_sel_hidden, s.df_gate);
    }
    finish_job(c);

    ar_bar_.wait(NCARD);

    if (c == 0) {
        HostOut& out = *host_out_[0];
        HostCand buf[NCARD * DF_SEL_TOPK];
        for (int r = 0; r < DF_DRAFT_K; ++r) {
            int n = 0;
            for (int k = 0; k < NCARD; ++k) {
                for (int j = 0; j < DF_SEL_TOPK; ++j) {
                    HostCand& cand = buf[n++] = host_out_[k]->df_topk[r * DF_SEL_TOPK + j];
                    if (cand.id >= 0 && !df.head_ids.empty()) cand.id = df.head_ids[(size_t) cand.id];      // a row of the head
                }
            }
            std::partial_sort(buf, buf + DF_SEL_TOPK, buf + n, [](const HostCand& a, const HostCand& b) {
                return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
            });
            for (int j = 0; j < DF_SEL_TOPK; ++j) {
                out.df_merged[r * DF_SEL_TOPK + j] = buf[j];
                out.draft.id[r][j]                 = buf[j].id;
                if (job_draw_.noise && buf[j].id >= 0) out.df_merged[r * DF_SEL_TOPK + j].score -= noise_weight * (*job_draw_.noise)(job_draw_.pos + (size_t) r, buf[j].id);
            }
        }
        kernels::k_dflash_pairs<<<DF_DRAFT_K, 32 * DF_SEL_TOPK, 0, s.stream>>>(
            cw.df_sel_pred, cw.df_sel_succ, reinterpret_cast<const kernels::DraftCand*>(out.df_merged), s.df_gate, &out.draft.score[0][0][0], job_anchor_);
        gl_ck(cudaGetLastError(), "df selector launch");
        gl_ck(cudaStreamSynchronize(s.stream), "df selector sync");
    }
}

// The next target job's input rows, into host_emb_. Their first position is pos_, which places them among the pictures.
void GlEngine::load_embeddings(const int32_t* tokens, int rows, const std::vector<ImageRows>& images) {
    const auto shown = [&](const ImageRows& im) { return im.at < pos_ + rows && im.at + im.n > pos_; };
    const bool text = std::none_of(images.begin(), images.end(), shown);
    job_raw_emb_ = text && model_.gather_q8_embeddings(tokens, rows, reinterpret_cast<uint8_t*>(host_emb_));
    if (job_raw_emb_) return;
    if (text) {
        model_.lookup_embeddings(tokens, rows, host_emb_);
        return;
    }
    // im.rows() is valid until the next picture's, so each picture's rows are copied before the next one is asked for.
    std::vector<char> is_picture((size_t) rows, 0);
    for (const ImageRows& im : images) {
        if (!shown(im)) continue;
        const int from = std::max(im.at, pos_), to = std::min(im.at + im.n, pos_ + rows);
        const float* rows_of = im.rows();
        std::copy(rows_of + (size_t) (from - im.at) * N, rows_of + (size_t) (to - im.at) * N, host_emb_ + (size_t) (from - pos_) * N);
        std::fill(is_picture.begin() + (from - pos_), is_picture.begin() + (to - pos_), char{1});
    }
    const int workers = std::clamp((int) std::thread::hardware_concurrency() / 2, 1, 8);
    std::vector<std::thread> pool;
    const auto fill = [&](int w) {
        for (int r = (int) ((int64_t) rows * w / workers); r < (int) ((int64_t) rows * (w + 1) / workers); ++r) {
            float* row = host_emb_ + (size_t) r * N;
            if (is_picture[(size_t) r]) apply_rms_norm_unit(row, N, model_.arch().rms_eps);
            else model_.lookup_embeddings(tokens + r, 1, row);
        }
    };
    for (int w = 1; w < workers; ++w) pool.emplace_back(fill, w);
    fill(0);
    for (std::thread& t : pool) t.join();
}

int GlEngine::eval_prompt(const std::vector<int>& tokens,
                          const std::atomic<bool>& cancel_flag,
                          const std::function<void(int, int)>& on_progress,
                          int* out_processed,
                          const PromptOptions& options) {
    const bool compute_logits = options.logits;
    const int total = (int) tokens.size();
    if (total == 0) {
        if (out_processed) *out_processed = 0;
        return 0;
    }
    if (total > max_ctx_) {
        throw std::runtime_error("eval_prompt: prompt exceeds max_ctx");
    }

    const int reused = resume_prompt(tokens, !options.reuse ? 0 : compute_logits ? total - 1 : total);

    int done = reused;
    if (on_progress) on_progress(done, total);

    while (done < total) {
        if (cancel_flag.load(std::memory_order_acquire)) break;
        const int chunk = std::min(PREFILL_CHUNK, total - done);
        const bool is_last = (done + chunk == total);

        make_swa_room(chunk);
        load_embeddings(tokens.data() + done, chunk, options.images);
        job_B_          = chunk;
        job_pos0_       = pos_;
        job_logits_     = is_last && compute_logits;
        job_all_logits_ = false;
        job_need_       = (is_last && compute_logits) ? Logits::All : Logits::Best;
        job_taps_       = model_.has_dflash();
        job_pen_gpu_    = false;
        dispatch_job(JobKind::TargetForward);

        if (cancel_flag.load(std::memory_order_acquire)) break;

        if (model_.has_dflash()) {
            make_draft_room(chunk);
            job_pos0_ = df_pos_;
            dispatch_job(JobKind::DraftIngestTaps);
            df_pos_ += chunk;
        }

        for (int i = 0; i < chunk; ++i) history_.push_back(tokens[done + i]);
        pos_  += chunk;
        done  += chunk;
        if (on_progress) on_progress(done, total);
    }

    if (!compute_logits) sync();
    if (out_processed) *out_processed = done;
    return reused;
}

const float* GlEngine::forward_one(int token_id, bool compute_logits) {
    if (pos_ >= max_ctx_) throw std::runtime_error("forward_one: context full");
    make_swa_room(1);
    load_embeddings(&token_id, 1);
    job_B_          = 1;
    job_pos0_       = pos_;
    job_logits_     = compute_logits;
    job_all_logits_ = false;
    job_need_       = compute_logits ? Logits::All : Logits::Best;
    job_taps_       = model_.has_dflash();
    job_pen_gpu_    = false;
    dispatch_job(JobKind::TargetForward);

    if (model_.has_dflash()) {
        make_draft_room(1);
        job_B_       = 1;
        job_pos0_    = df_pos_;
        dispatch_job(JobKind::DraftIngestTaps);
        df_pos_ += 1;
    }

    history_.push_back(token_id);
    pos_ += 1;
    return compute_logits ? host_logits_ : nullptr;
}

const DraftTable& GlEngine::draft_propose(int32_t anchor_tok, const Draw& draw) {
    if (!model_.has_dflash()) {
        throw std::runtime_error("draft_propose called without DFlash-2 model");
    }
    int a = anchor_tok;
    model_.lookup_embeddings(&a, 1, host_emb_, /*normalized=*/false);
    make_draft_room(DF_BLOCK_SIZE);
    job_B_      = DF_BLOCK_SIZE;
    job_pos0_   = df_pos_;
    job_anchor_ = anchor_tok;
    job_draw_   = draw;
    dispatch_job(JobKind::DraftPropose);
    return host_out_[0]->draft;
}

bool GlEngine::can_verify_alternatives() const { return cs_[0]->wmma; }

void GlEngine::verify_batch(const int32_t* token_ids, int B, Logits need) {
    if (B <= 0 || B > MAX_VERIFY_B) throw std::runtime_error("verify_batch: invalid B");
    VerifyPlan p;
    for (int r = 0; r < B; ++r) p.add(r - 1, token_ids[r]);
    verify(p, need);
}

void GlEngine::verify(const VerifyPlan& plan, Logits need) {
    const int B = plan.rows;
    if (B <= 0 || B > MAX_VERIFY_B) throw std::runtime_error("verify: invalid plan");
    if (pos_ + *std::max_element(plan.at, plan.at + B) + 1 > max_ctx_) throw std::runtime_error("verify: context full");
    if (!plan.chain() && !can_verify_alternatives()) throw std::runtime_error("verify: alternatives are not supported here");

    plan_ = plan;
    make_swa_room(B);
    load_embeddings(plan.token, B);
    job_B_          = B;
    job_pos0_       = pos_;
    job_logits_     = true;
    job_all_logits_ = true;
    job_need_       = need;
    job_taps_       = model_.has_dflash();
    job_branched_   = !plan.chain();
    job_pen_gpu_    = false;
    verify_pen_gpu_ = false;
    dispatch_job(JobKind::TargetForward);
    job_branched_   = false;

    for (int r = 0; r < B; ++r) {
        HostCand best = host_out_[0]->argmax[r];
        for (int c = 1; c < NCARD; ++c) {
            const HostCand cand = host_out_[c]->argmax[r];
            if (cand.score > best.score || (cand.score == best.score && cand.id < best.id)) {
                best = cand;
            }
        }
        verify_argmax_id_[r] = best.id;
    }
}

void GlEngine::verify_for(const VerifyPlan& plan, const SampleParams& sp, const int* prefix_ids, int n_prefix) {
    const bool penalties = sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f;
    const bool can_gpu_pen = penalties && sp.repeat_last_n >= 0 && sp.repeat_last_n <= kernels::PEN_MAX_HIST &&
                             (sp.temperature <= 0.0f || (sp.top_k > 0 && sp.top_k <= SAMPLE_TOPK));
    if (!can_gpu_pen) {
        verify(plan, verify_logits_for(sp));
        return;
    }
    const int B = plan.rows;
    if (B <= 0 || B > MAX_VERIFY_B) throw std::runtime_error("verify: invalid plan");
    if (pos_ + *std::max_element(plan.at, plan.at + B) + 1 > max_ctx_) throw std::runtime_error("verify: context full");
    if (!plan.chain() && !can_verify_alternatives()) throw std::runtime_error("verify: alternatives are not supported here");

    const int n_copy = (prefix_ids && n_prefix > 0 && sp.repeat_last_n > 0)
                           ? std::min(n_prefix, sp.repeat_last_n)
                           : 0;
    if (n_copy > 0) {
        std::memcpy(host_pen_ids_, prefix_ids + (n_prefix - n_copy), (size_t) n_copy * sizeof(int32_t));
    }
    plan_ = plan;
    make_swa_room(B);
    load_embeddings(plan.token, B);
    job_B_          = B;
    job_pos0_       = pos_;
    job_logits_     = true;
    job_all_logits_ = true;
    job_need_       = Logits::Candidates;
    job_taps_       = model_.has_dflash();
    job_branched_   = !plan.chain();
    job_pen_gpu_    = true;
    job_pen_len_    = n_copy;
    job_pen_sp_     = sp;
    dispatch_job(JobKind::TargetForward);
    job_branched_   = false;
    job_pen_gpu_    = false;
    verify_pen_gpu_ = true;

    for (int r = 0; r < B; ++r) {
        HostCand best = host_out_[0]->argmax[r];
        for (int c = 1; c < NCARD; ++c) {
            const HostCand cand = host_out_[c]->argmax[r];
            if (cand.score > best.score || (cand.score == best.score && cand.id < best.id)) {
                best = cand;
            }
        }
        verify_argmax_id_[r] = best.id;
    }
}

int GlEngine::commit_verify(int last) {
    if (last < 0 || last >= plan_.rows) throw std::runtime_error("commit_verify: invalid row");
    const int n_keep = plan_.at[last] + 1;
    job_B_         = n_keep;
    job_pos0_      = pos_;
    commit_row_    = last;
    job_move_      = last + 1 != n_keep;     // rows off the path lie between those on it
    if (model_.has_dflash()) make_draft_room(n_keep);
    if (model_.has_dflash() || job_move_) dispatch_job(JobKind::DraftIngestTaps);
    job_move_      = false;
    history_.resize(history_.size() + n_keep);
    for (int r = last, i = 1; i <= n_keep; r = plan_.parent[r], ++i) history_[history_.size() - i] = plan_.token[r];
    if (model_.has_dflash()) df_pos_ += n_keep;
    pos_ += n_keep;
    return n_keep;
}

namespace {

// The K largest of the VOCAB values that are at least (the largest - span), largest first.
std::vector<std::pair<float, int>> top_candidates(const float* v, int K, float span) {
    constexpr int BLOCK = 64, LANES = 16, BLOCKS = VOCAB / BLOCK;
    static_assert(VOCAB % BLOCK == 0);
    static thread_local std::vector<float> top(BLOCKS), order(BLOCKS);
    for (int b = 0; b < BLOCKS; ++b) {
        const float* p = v + b * BLOCK;
        float m[LANES];
        std::copy(p, p + LANES, m);
        for (int i = LANES; i < BLOCK; i += LANES)
            for (int j = 0; j < LANES; ++j) m[j] = p[i + j] > m[j] ? p[i + j] : m[j];
        top[(size_t) b] = *std::max_element(m, m + LANES);
    }
    float cutoff = *std::max_element(top.begin(), top.end()) - span;
    if (K <= BLOCKS) {      // K blocks reach the K-th largest block maximum, so the K-th largest value is no smaller
        order = top;
        std::nth_element(order.begin(), order.begin() + (K - 1), order.end(), std::greater<float>());
        cutoff = std::max(cutoff, order[(size_t) (K - 1)]);
    }
    std::vector<std::pair<float, int>> c;
    for (int b = 0; b < BLOCKS; ++b) {
        if (!(top[(size_t) b] >= cutoff)) continue;
        for (int i = b * BLOCK; i < (b + 1) * BLOCK; ++i) if (v[i] >= cutoff) c.emplace_back(v[i], i);
    }
    const auto larger = [](const auto& a, const auto& b) { return a.first > b.first; };
    if ((int) c.size() > K) {
        std::nth_element(c.begin(), c.begin() + K, c.end(), larger);
        c.resize((size_t) K);
    }
    std::sort(c.begin(), c.end(), larger);
    return c;
}

// Samples from candidates, best first: the top_k best tokens, or fewer where the others are out of reach at this temperature.
int sample_from_candidates(const std::vector<std::pair<float, int>>& cands, const SampleParams& sp, const TokenNoise& noise, size_t pos) {
    const float inv_t = 1.0f / sp.temperature;
    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double) (cands[i].first - cands[0].first) * inv_t);
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;

    size_t keep = probs.size();
    if (sp.min_p > 0.0f) {
        const double thresh = probs[0] * sp.min_p;
        while (keep > 1 && probs[keep - 1] < thresh) --keep;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        size_t p_keep = 0;
        for (size_t i = 0; i < keep; ++i) {
            cum += probs[i];
            p_keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        keep = std::max<size_t>(1, p_keep);
    }

    size_t best = 0;
    double top  = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const double v = (double) (cands[i].first - cands[0].first) * inv_t + noise(pos, cands[i].second);
        if (i == 0 || v > top) { top = v; best = i; }
    }
    return cands[best].second;
}

int sample_from_logits(const float* logits, std::vector<float>& buf, std::vector<int32_t>& pen_counts,
                       const SampleParams& sp, const std::vector<int>& history,
                       const TokenNoise& noise) {
    const bool has_pen = (sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.0f ||
                          sp.frequency_penalty != 0.0f);
    if (has_pen && !history.empty() && sp.repeat_last_n > 0) {
        std::memcpy(buf.data(), logits, (size_t) VOCAB * sizeof(float));
        logits = buf.data();
        const int start = std::max(0, (int) history.size() - sp.repeat_last_n);
        std::vector<int> seen;
        seen.reserve((size_t) ((int) history.size() - start));
        for (int i = start; i < (int) history.size(); ++i) {
            const int id = history[i];
            if (id < 0 || id >= VOCAB) continue;
            if (pen_counts[(size_t) id]++ == 0) seen.push_back(id);
        }
        for (int id : seen) {
            const int cnt = pen_counts[(size_t) id];
            pen_counts[(size_t) id] = 0;
            float v = buf[(size_t) id];
            if (sp.repeat_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
            v -= sp.presence_penalty + sp.frequency_penalty * (float) cnt;
            buf[(size_t) id] = v;
        }
    }

    if (sp.temperature <= 0.0f) {
        return (int) (std::max_element(logits, logits + VOCAB) - logits);
    }

    const int K = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;
    return sample_from_candidates(top_candidates(logits, K, 20.0f * sp.temperature), sp, noise, history.size());
}

}  // namespace

int GlEngine::sample(const SampleParams& sp, const std::vector<int>& history,
                     const TokenNoise& noise) const {
    return sample_from_logits(host_logits_, sample_buf_, pen_counts_, sp, history, noise);
}

int GlEngine::verify_sample(int row, const SampleParams& sp, const std::vector<int>& history, const TokenNoise& noise) const {
    SampleParams eff = sp;
    if (verify_pen_gpu_) {
        eff.repeat_penalty = 1.0f;
        eff.presence_penalty = 0.0f;
        eff.frequency_penalty = 0.0f;
    }
    const bool pure_greedy = (eff.temperature <= 0.0f && eff.repeat_penalty == 1.0f &&
                              eff.presence_penalty == 0.0f && eff.frequency_penalty == 0.0f);
    if (pure_greedy) return verify_argmax_id_[row];
    if (logits_for(eff) == Logits::Candidates) {
        std::vector<std::pair<float, int>> c;
        c.reserve((size_t) NCARD * SAMPLE_TOPK);
        bool complete = true;
        for (int k = 0; k < NCARD; ++k) {
            const HostCand* from = host_out_[k]->cands + (size_t) row * SAMPLE_TOPK;
            complete = complete && from[0].id >= 0;
            for (int i = 0; i < SAMPLE_TOPK; ++i) c.emplace_back(from[i].score, from[i].id);
        }
        if (complete) {
            std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            size_t keep = std::min(c.size(), (size_t) eff.top_k);
            while (keep > 1 && c[keep - 1].first < c[0].first - 20.0f * eff.temperature) --keep;
            c.resize(keep);
            return sample_from_candidates(c, eff, noise, history.size());
        }
        for (int k = 0; k < NCARD; ++k) {       // the pass has left its logits on the cards
            gl_ck(cudaSetDevice(cs_[k]->dev), "cudaSetDevice");
            gl_ck(cudaMemcpy(host_verify_logits_ + (size_t) row * VOCAB + (size_t) k * VOCAB_CARD, cs_[k]->logits + (size_t) row * VOCAB_CARD,
                             (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost), "logits row");
        }
    }
    return sample_from_logits(verify_logits(row), sample_buf_, pen_counts_, eff, history, noise);
}

RowBest GlEngine::verify_best(int row, float temperature) const {
    RowBest out;
    if (job_need_ != Logits::Candidates) return out;
    const HostCand* from[NCARD];
    float top = -1e30f;
    for (int c = 0; c < NCARD; ++c) {
        from[c] = host_out_[c]->cands + (size_t) row * SAMPLE_TOPK;
        if (from[c]->id < 0) return out;
        top = std::max(top, from[c]->score);
    }
    float sum = 0.0f;
    for (int c = 0; c < NCARD; ++c)
        for (int i = 0; i < SAMPLE_TOPK; ++i) {
            const float p = std::exp((from[c][i].score - top) / temperature);
            if (p < 1e-5f) break;      // best first
            sum += p;
        }
    for (int k = 0; k < RowBest::K; ++k) {
        int c = 0;
        for (int o = 1; o < NCARD; ++o) if (from[o]->score > from[c]->score) c = o;
        out.id[k] = from[c]->id;
        out.p[k]  = std::exp((from[c]->score - top) / temperature) / sum;
        ++from[c];
    }
    static_assert(RowBest::K < SAMPLE_TOPK);
    return out;
}

std::vector<VramCardInfo> GlEngine::vram_info() const {
    std::vector<VramCardInfo> out(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        out[c].dev = cs_[c]->dev;
        out[c].static_vram_b = model_.card(c).vram_pool_bytes;
        cudaSetDevice(cs_[c]->dev);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            out[c].free_b  = free_b;
            out[c].total_b = total_b;
            out[c].used_b  = total_b - free_b;
        }
    }
    return out;
}

}  // namespace fnx::gl
