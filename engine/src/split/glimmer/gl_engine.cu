// Dual-GPU tensor-parallel execution engine for Muse-Glimmer-1.5-30B (+ DFlash-2 speculative decoding).
#include "gl_engine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
        throw std::runtime_error(std::string("strata-split-glimmer: ") + what + ": " +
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
constexpr auto SPIN_JOB  = std::chrono::milliseconds(2);
constexpr auto SPIN_DONE = std::chrono::milliseconds(30);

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
    bool wmma = false;                  // the card runs the matrix (WMMA) kernels

    // Peer AllReduce: receive slots and flags in this card's memory, the peer's, the call counter and the timeout word
    char*     p2p_buf    = nullptr;
    char*     p2p_peer   = nullptr;
    uint64_t* p2p_flag   = nullptr;
    uint64_t* p2p_pflag  = nullptr;
    uint64_t  ar_tag     = 0;
    uint32_t* d_err      = nullptr;
    uint32_t  h_err      = 0;

    // project(): what q8_1 / x_f16 currently hold
    const float* q8_src = nullptr;
    const float* f16_src = nullptr;

    // Target KV cache: 39 sliding layers (always FP16)
    // + 13 full layers (FP16 when KvMode::Fp16, or Q8+fp16 scales when KvMode::Q8Full)
    __half* cache_k[NL]    = {};
    __half* cache_v[NL]    = {};
    int8_t* cache_k_q8[NL] = {};
    __half* cache_k_s[NL]  = {};
    int8_t* cache_v_q8[NL] = {};
    __half* cache_v_s[NL]  = {};
    void*   kv_pool        = nullptr;
    size_t  kv_pool_b      = 0;

    // DFlash-2 KV cache: 5 sliding layers (DF_N_KV_CARD=4)
    __half* df_cache_k[DF_NL] = {};
    __half* df_cache_v[DF_NL] = {};
    void*   df_kv_pool        = nullptr;
    size_t  df_kv_pool_b      = 0;

    // Scratch activation buffers (all in one contiguous pool)
    void*       ws_pool     = nullptr;
    size_t      ws_pool_b   = 0;
    float*      res         = nullptr;  // [PREFILL_MAX_B, N]
    float*      x_norm      = nullptr;  // [PREFILL_MAX_B, N]
    float*      branch      = nullptr;  // [PREFILL_MAX_B, N]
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
    __half*     w_f16       = nullptr;  // one unpacked weight matrix
    block_q8_1* q8_1        = nullptr;  // [PREFILL_MAX_B, max(N, FF_CARD, DF_TAP_CARD)/32]

    // DFlash-2 scratch buffers
    float*      taps         = nullptr; // [PREFILL_MAX_B, DF_TAP_DIM]
    float*      df_tap_slice = nullptr; // [PREFILL_MAX_B, DF_TAP_CARD] (for dense df_fc)
    float*      df_ctx       = nullptr; // [PREFILL_MAX_B, DF_N]
    float*      df_x        = nullptr;  // [DF_BLOCK_SIZE, DF_N]
    float*      df_norm     = nullptr;  // [DF_BLOCK_SIZE, DF_N]
    float*      df_delta    = nullptr;  // [DF_BLOCK_SIZE, DF_CONV_PROJ]
    float*      df_prep     = nullptr;  // [DF_BLOCK_SIZE, DF_N]
    float*      df_gate     = nullptr;  // [DF_DRAFT_K, DF_SEL_RANK]
    float*              gqa_split  = nullptr; // [GQA_SPLIT_FLOATS]
    kernels::DraftCand* d_argmax   = nullptr; // [MAX_VERIFY_B]
    kernels::DraftCand* d_df_topk  = nullptr; // [DF_DRAFT_K * DF_SEL_TOPK]
    int32_t*            d_df_ids   = nullptr; // [DF_BLOCK_SIZE]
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
    gl_ck(cudaHostAlloc(&host_emb_, (size_t) PREFILL_MAX_B * N * sizeof(float), cudaHostAllocDefault),
          "cudaHostAlloc(host_emb)");
    gl_ck(cudaHostAlloc(&host_logits_, (size_t) VOCAB * sizeof(float), cudaHostAllocDefault),
          "cudaHostAlloc(host_logits)");
    gl_ck(cudaHostAlloc(&host_verify_logits_, (size_t) MAX_VERIFY_B * VOCAB * sizeof(float), cudaHostAllocDefault),
          "cudaHostAlloc(host_verify_logits)");
    sample_buf_.resize(VOCAB);

    const auto& arch = model_.arch();
    const bool has_df = model_.has_dflash();

    for (int c = 0; c < NCARD; ++c) {
        cs_[c] = std::make_unique<CardState>();
        auto& s = *cs_[c];
        s.dev = model_.card(c).dev;
        gl_ck(cudaSetDevice(s.dev), "cudaSetDevice(init)");
        gl_ck(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "cudaStreamCreate");

        s.wmma = wmma_card();

        size_t kv_off = 0;
        auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        size_t k_offs[NL]{}, v_offs[NL]{}, ks_offs[NL]{}, vs_offs[NL]{};
        for (int l = 0; l < NL; ++l) {
            const int cap = kv_rows(max_ctx_);
            const bool use_q8 = (kv_mode_ == KvMode::Q8Full && arch.sw_pattern[l] == 0);
            if (use_q8) {
                const size_t q_bytes = (size_t) cap * N_KV_CARD * HD * sizeof(int8_t);
                const size_t s_bytes = (size_t) cap * N_KV_CARD * 4 * sizeof(__half);
                k_offs[l]  = kv_off; kv_off = align256(kv_off + q_bytes);
                ks_offs[l] = kv_off; kv_off = align256(kv_off + s_bytes);
                v_offs[l]  = kv_off; kv_off = align256(kv_off + q_bytes);
                vs_offs[l] = kv_off; kv_off = align256(kv_off + s_bytes);
            } else {
                const size_t bytes = (size_t) cap * N_KV_CARD * HD * sizeof(__half);
                k_offs[l] = kv_off; kv_off = align256(kv_off + bytes);
                v_offs[l] = kv_off; kv_off = align256(kv_off + bytes);
            }
        }
        s.kv_pool_b = kv_off;
        gl_ck(cudaMalloc(&s.kv_pool, s.kv_pool_b), "cudaMalloc(kv_pool)");
        gl_ck(cudaMemset(s.kv_pool, 0, s.kv_pool_b), "cudaMemset(kv_pool)");
        char* kbase = static_cast<char*>(s.kv_pool);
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
            const int dcap = kv_rows(max_ctx_);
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

        const size_t o_res      = alloc_off((size_t) PREFILL_MAX_B * N * sizeof(float));
        const size_t o_xnorm    = alloc_off((size_t) PREFILL_MAX_B * N * sizeof(float));
        const size_t o_branch   = alloc_off((size_t) PREFILL_MAX_B * N * sizeof(float));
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
        const size_t o_wf16     = alloc_off(s.wmma ? (size_t) std::max(FF_CARD * N, has_df ? DF_N * DF_TAP_CARD : 0) * sizeof(__half) : 0);
        const size_t o_err      = alloc_off(sizeof(uint32_t));
        const size_t o_q8       = alloc_off((size_t) PREFILL_MAX_B * (max_q8_in / 32) * sizeof(block_q8_1));
        const size_t o_gqasplit = alloc_off((size_t) kernels::GQA_SPLIT_FLOATS * sizeof(float));
        const size_t o_argmax   = alloc_off((size_t) MAX_VERIFY_B * sizeof(kernels::DraftCand));

        size_t o_taps = 0, o_df_tap_slice = 0, o_df_ctx = 0, o_df_x = 0, o_df_norm = 0, o_df_delta = 0, o_df_prep = 0;
        size_t o_df_gate = 0, o_df_topk = 0, o_df_ids = 0;
        if (has_df) {
            o_taps         = alloc_off((size_t) PREFILL_MAX_B * DF_TAP_DIM * sizeof(float));
            o_df_tap_slice = alloc_off((size_t) PREFILL_MAX_B * DF_TAP_CARD * sizeof(float));
            o_df_ctx   = alloc_off((size_t) PREFILL_MAX_B * DF_N * sizeof(float));
            o_df_x     = alloc_off((size_t) DF_BLOCK_SIZE * DF_N * sizeof(float));
            o_df_norm  = alloc_off((size_t) DF_BLOCK_SIZE * DF_N * sizeof(float));
            o_df_delta = alloc_off((size_t) DF_BLOCK_SIZE * DF_CONV_PROJ * sizeof(float));
            o_df_prep  = alloc_off((size_t) DF_BLOCK_SIZE * DF_N * sizeof(float));
            o_df_gate  = alloc_off((size_t) DF_DRAFT_K * DF_SEL_RANK * sizeof(float));
            o_df_topk  = alloc_off((size_t) DF_DRAFT_K * DF_SEL_TOPK * sizeof(kernels::DraftCand));
            o_df_ids   = alloc_off((size_t) DF_BLOCK_SIZE * sizeof(int32_t));
        }

        s.ws_pool_b = wo;
        gl_ck(cudaMalloc(&s.ws_pool, s.ws_pool_b), "cudaMalloc(ws_pool)");
        char* wb = static_cast<char*>(s.ws_pool);
        s.x_f16 = reinterpret_cast<__half*>(wb + o_xf16);
        s.w_f16 = reinterpret_cast<__half*>(wb + o_wf16);
        s.d_err = reinterpret_cast<uint32_t*>(wb + o_err);
        gl_ck(cudaMemset(s.d_err, 0, sizeof(uint32_t)), "cudaMemset(err)");
#if defined(FNX_HIP)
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
        s.d_argmax  = reinterpret_cast<kernels::DraftCand*>(wb + o_argmax);
        if (has_df) {
            s.taps         = reinterpret_cast<float*>(wb + o_taps);
            s.df_tap_slice = reinterpret_cast<float*>(wb + o_df_tap_slice);
            s.df_ctx    = reinterpret_cast<float*>(wb + o_df_ctx);
            s.df_x      = reinterpret_cast<float*>(wb + o_df_x);
            s.df_norm   = reinterpret_cast<float*>(wb + o_df_norm);
            s.df_delta  = reinterpret_cast<float*>(wb + o_df_delta);
            s.df_prep   = reinterpret_cast<float*>(wb + o_df_prep);
            s.df_gate   = reinterpret_cast<float*>(wb + o_df_gate);
            s.d_df_topk = reinterpret_cast<kernels::DraftCand*>(wb + o_df_topk);
            s.d_df_ids  = reinterpret_cast<int32_t*>(wb + o_df_ids);
        }

        if (s.wmma) tile_weights(c);

        std::fprintf(stderr, "[glimmer] card %d: kv=%.1f MiB (%s), df_kv=%.1f MiB, ws=%.1f MiB\n",
                     c, s.kv_pool_b / 1048576.0,
                     (kv_mode_ == KvMode::Q8Full ? "hybrid-q8" : "fp16"),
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
            if (cs_[c]->stream)     { cudaStreamDestroy(cs_[c]->stream); cs_[c]->stream = nullptr; }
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
    if (host_emb_)           { cudaFreeHost(host_emb_);           host_emb_ = nullptr; }
    if (host_logits_)        { cudaFreeHost(host_logits_);        host_logits_ = nullptr; }
    if (host_verify_logits_) { cudaFreeHost(host_verify_logits_); host_verify_logits_ = nullptr; }
}

GlEngine::~GlEngine() { cleanup(); }

void GlEngine::reset() {
    pos_ = 0;
    df_pos_ = 0;
    history_.clear();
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
}

// After a failed job: let both cards run dry, realign the AllReduce counters and forget the cached tokens (a layer may hold
// half-written keys), so the next request starts clean.
void GlEngine::recover() {
    uint64_t tag = 0;
    for (auto& s : cs_) tag = std::max(tag, s->ar_tag);
    for (auto& s : cs_) {
        (void) cudaSetDevice(s->dev);
        (void) cudaStreamSynchronize(s->stream);
        (void) cudaMemset(s->d_err, 0, sizeof(uint32_t));
        s->ar_tag = tag;
        s->h_err  = 0;
    }
    reset();
}

// Every job ends here: fetch the AllReduce timeout word and wait for the card.
void GlEngine::finish_job(int c) {
    auto& s = *cs_[c];
    if (peer_on_) gl_ck(cudaMemcpyAsync(&s.h_err, s.d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, s.stream), "err D2H");
    gl_ck(cudaStreamSynchronize(s.stream), "sync");
    if (s.h_err) throw std::runtime_error("strata-split-glimmer: card " + std::to_string(c) + " waited 10 s for the other card");
}

void GlEngine::allreduce(int c, float* d_buf, int n_elems) {
#if defined(FNX_HIP)
    if (peer_on_) {
        auto& s = *cs_[c];
        const uint64_t tag = ++s.ar_tag;
        const int blocks = std::clamp(n_elems / 2048, 1, kernels::P2P_BLKS);
        if (n_elems <= N) {
            kernels::k_p2p_allreduce<false><<<blocks, 256, 0, s.stream>>>(d_buf, n_elems, s.p2p_buf, s.p2p_peer, s.p2p_flag, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err);
        } else {
            kernels::k_p2p_allreduce<true><<<blocks, 256, 0, s.stream>>>(d_buf, n_elems, s.p2p_buf, s.p2p_peer, s.p2p_flag, s.p2p_pflag, P2P_SLOT_BYTES, tag, s.d_err);
        }
        return;
    }
#endif
    host_allreduce(c, d_buf, n_elems);
}

// Rearrange this card's Q4_K and 16-bit matrices for the matrix kernels, through a scratch buffer on the card.
void GlEngine::tile_weights(int c) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    // Matrices that share one launch must share one type; a group that does not (another quantization) stays in GGUF order.
    std::vector<const GlMatrix*> mixed;
    auto group = [&](std::initializer_list<const GlMatrix*> g) {
        for (const GlMatrix* m : g) if (m->ggml_type != fnx::T_Q4_K) { mixed.insert(mixed.end(), g); return; }
    };
    const GlCardW& cw = model_.card(c);
    for (const GlLayerW& l : cw.layers) { group({&l.wq, &l.wk, &l.wv, &l.wgate}); group({&l.wffn_gate, &l.wffn_up}); }
    for (const DfLayerW& l : cw.df_layers) { group({&l.wq, &l.wk, &l.wv}); group({&l.wffn_gate, &l.wffn_up}); }
    size_t biggest = 0;
    for (const GlMatrix* m : model_.matrices(c)) biggest = std::max(biggest, m->bytes);
    void* tmp = nullptr;
    gl_ck(cudaMalloc(&tmp, biggest), "cudaMalloc(tile scratch)");
    for (GlMatrix* m : model_.matrices(c)) {
        const bool q4k = m->ggml_type == fnx::T_Q4_K, bf16 = m->ggml_type == fnx::T_BF16, f16 = m->ggml_type == fnx::T_F16;
        if (m->tiled || std::find(mixed.begin(), mixed.end(), m) != mixed.end() || !(q4k || bf16 || f16) || m->n_out % 16 != 0 || m->n_in % 256 != 0) continue;
        gl_ck(cudaMemcpyAsync(tmp, m->d_ptr, m->bytes, cudaMemcpyDeviceToDevice, s.stream), "tile copy");
        if (q4k)       kernels::k_tile_q4k<<<2048, 256, 0, s.stream>>>(static_cast<const uint4*>(tmp), static_cast<uint4*>(m->d_ptr), m->n_out, m->n_in / 256);
        else if (bf16) kernels::k_tile_16bit<true><<<2048, 256, 0, s.stream>>>(static_cast<const uint16_t*>(tmp), static_cast<__half*>(m->d_ptr), m->n_out, m->n_in);
        else           kernels::k_tile_16bit<false><<<2048, 256, 0, s.stream>>>(static_cast<const uint16_t*>(tmp), static_cast<__half*>(m->d_ptr), m->n_out, m->n_in);
        m->tiled = true;
    }
    gl_ck(cudaStreamSynchronize(s.stream), "tile sync");
    gl_ck(cudaFree(tmp), "cudaFree(tile scratch)");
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

// The same for tiled matrices, all Q4_K or all 16-bit, on an FP16 input with ldx values per row.
void GlEngine::project_f16(int c, const __half* x, int ldx, int rows, std::initializer_list<Proj> ps) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    const int  n_in = ps.begin()->m->n_in;
    const bool q4k  = ps.begin()->m->ggml_type == fnx::T_Q4_K;
    if (q4k && rows >= DENSE_MIN_ROWS) {
        for (const Proj& p : ps) dense_project(c, *p.m, x, ldx, p.out, rows);
        return;
    }
    if (ldx != n_in) throw std::runtime_error("strata-split-glimmer: strided input for a small batch");
    const int step = rows <= 16 ? 16 : 64;
    for (int r = 0; r < rows; r += step) {
        kernels::TiledSet set{};
        int i = 0, tiles = 0;
        for (const Proj& p : ps) {
            set.w[i]       = static_cast<const uint4*>(p.m->d_ptr);
            set.out[i]     = p.out + (size_t) r * p.m->n_out;
            set.n_out[i]   = p.m->n_out;
            set.tiles[i++] = tiles += p.m->n_out / 16;
        }
        const __half* xr = x + (size_t) r * n_in;
        const int T = std::min(step, rows - r);
        if (q4k && step == 16) kernels::k_tiled_wmma<true, 1><<<tiles, 256, 0, s.stream>>>(set, xr, n_in, T);
        else if (q4k)          kernels::k_tiled_wmma<true, 4><<<tiles, 256, 0, s.stream>>>(set, xr, n_in, T);
        else if (step == 16)   kernels::k_tiled_wmma<false, 1><<<tiles, 256, 0, s.stream>>>(set, xr, n_in, T);
        else                   kernels::k_tiled_wmma<false, 4><<<tiles, 256, 0, s.stream>>>(set, xr, n_in, T);
    }
#else
    (void) c; (void) x; (void) ldx; (void) rows; (void) ps;
#endif
}

void GlEngine::dense_project(int c, const GlMatrix& m, const __half* x, int ldx, float* out, int rows) {
#if defined(FNX_HIP)
    auto& s = *cs_[c];
    const int n_sb = m.n_in / 256;
    kernels::k_unpack_q4k_f16<<<(m.n_out / 16 * n_sb + 1) / 2, 256, 0, s.stream>>>(static_cast<const uint4*>(m.d_ptr), s.w_f16, m.n_out, n_sb);
    const auto* xb = reinterpret_cast<const uint16_t*>(x);
    const auto* wb = reinterpret_cast<const uint16_t*>(s.w_f16);
    if (strata_pf_gemm_f16_ld(xb, ldx, wb, m.n_in, out, rows, m.n_out, m.n_in, m.n_out, 0.0f, s.stream)) return;
    if (ldx == m.n_in && strata_wmma_gemm_f16(xb, wb, out, rows, m.n_out, m.n_in, m.n_out, 0.0f, s.stream)) return;
    throw std::runtime_error("strata-split-glimmer: no FP16 matrix kernel for this shape");
#else
    (void) c; (void) m; (void) x; (void) ldx; (void) out; (void) rows;
#endif
}

void GlEngine::attend(int c, const __half* ck, const __half* cv, int pos0, int T, int kv_len,
                      int n_head, int n_kv, int sw_win, bool causal) {
    auto& s = *cs_[c];
    const float scale  = 1.0f / std::sqrt((float) HD);
    const int   seen   = sw_win > 0 ? std::min(kv_len, sw_win) : kv_len;
    const int   splits = kernels::choose_gqa_splits(seen, T, n_head, s.wmma ? 16 : 1);
#if defined(FNX_HIP)
    if (s.wmma) {
        kernels::k_attention_wmma<<<dim3(n_head, (T + 15) / 16, splits), 32, 0, s.stream>>>(
            s.q, ck, cv, s.attn_out, s.gqa_split, pos0, T, kv_len, n_head, n_kv, sw_win, causal, scale, splits);
    } else
#endif
    {
        kernels::k_gqa_attention_fp16_w32<<<dim3(n_head, T, splits), 32, 0, s.stream>>>(
            s.q, ck, cv, s.attn_out, s.gqa_split, pos0, kv_len, n_head, n_kv, sw_win, causal, scale, splits);
    }
    if (splits > 1) kernels::k_gqa_split_reduce<<<dim3(n_head, T), HD, 0, s.stream>>>(s.gqa_split, s.attn_out, n_head, splits);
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
    const int pos0   = job_pos0_;

    gl_ck(cudaMemcpyAsync(s.res, host_emb_, (size_t) T * N * sizeof(float),
                          cudaMemcpyHostToDevice, s.stream), "emb H2D");
    kernels::k_rmsnorm<<<T, 256, 0, s.stream>>>(s.res, cw.layers[0].attn_norm, s.x_norm, N, arch.rms_eps);

    // On tiled weights each producer writes the next projection's input as FP16 straight into x_f16.
    const auto project_next = [&](const float* x, bool in_x_f16, std::initializer_list<Proj> ps) {
        const GlMatrix& m = *ps.begin()->m;
        if (in_x_f16 && m.tiled) project_f16(c, s.x_f16, m.n_in, T, ps);
        else                     project(c, x, T, false, ps);
    };

    int tap_idx = 0;
    for (int l = 0; l < NL; ++l) {
        const auto& lw = cw.layers[l];
        const bool is_sw  = (arch.sw_pattern[l] != 0);
        const int  sw_win = is_sw ? arch.sliding_window : 0;

        project_next(s.x_norm, l > 0, {{&lw.wq, s.q}, {&lw.wk, s.k}, {&lw.wv, s.v}, {&lw.wgate, s.attn_gate}});

        const bool use_q8 = (kv_mode_ == KvMode::Q8Full && !is_sw);
        if (use_q8) {
            const int splits = kernels::choose_gqa_splits(pos0 + T, T, N_HEAD_CARD, 1);
            kernels::k_qk_norm_nope_kv_q8<<<dim3(N_HEAD_CARD + N_KV_CARD, T), HD, 0, s.stream>>>(
                s.q, s.k, s.v, lw.q_norm, lw.k_norm,
                s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l],
                pos0, N_HEAD_CARD, N_KV_CARD, arch.rms_eps);
            kernels::k_gqa_attention_q8_w32<<<dim3(N_HEAD_CARD, T, splits), 32, 0, s.stream>>>(
                s.q, s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l],
                s.attn_out, s.gqa_split, pos0, pos0 + T,
                N_HEAD_CARD, N_KV_CARD, true, 1.0f / std::sqrt((float) HD), splits);
            if (splits > 1) kernels::k_gqa_split_reduce<<<dim3(N_HEAD_CARD, T), HD, 0, s.stream>>>(s.gqa_split, s.attn_out, N_HEAD_CARD, splits);
        } else {
            kernels::k_qk_norm_rope_kv<<<dim3(N_HEAD_CARD + N_KV_CARD, T), HD / 2, 0, s.stream>>>(
                s.q, s.k, s.v, lw.q_norm, lw.k_norm, s.cache_k[l], s.cache_v[l], pos0,
                N_HEAD_CARD, N_KV_CARD, HD, arch.rms_eps, arch.rope_base, is_sw, true);
            attend(c, s.cache_k[l], s.cache_v[l], pos0, T, pos0 + T, N_HEAD_CARD, N_KV_CARD, sw_win, true);
        }

        const int gate_blocks = (T * Q_DIM_CARD / 4 + 255) / 256;
        if (lw.wo.tiled) kernels::k_attn_gate<<<gate_blocks, 256, 0, s.stream>>>(s.attn_out, s.attn_gate, s.x_f16, T * Q_DIM_CARD);
        else             kernels::k_attn_gate<<<gate_blocks, 256, 0, s.stream>>>(s.attn_out, s.attn_gate, s.attn_out, T * Q_DIM_CARD);
        project_next(s.attn_out, true, {{&lw.wo, s.branch}});
        allreduce(c, s.branch, T * N);

        auto add_and_norm = [&](const float* post_w, const float* next_w, bool f16) {
            if (f16) kernels::k_residual_post_rmsnorm<<<T, 256, 0, s.stream>>>(s.res, s.branch, post_w, next_w, s.x_f16, N, POST_NORM_EPS, arch.rms_eps);
            else     kernels::k_residual_post_rmsnorm<<<T, 256, 0, s.stream>>>(s.res, s.branch, post_w, next_w, s.x_norm, N, POST_NORM_EPS, arch.rms_eps);
        };
        add_and_norm(lw.post_attn_norm, lw.ffn_norm, lw.wffn_gate.tiled);

        project_next(s.x_norm, true, {{&lw.wffn_gate, s.ffn_g}, {&lw.wffn_up, s.ffn_u}});
        const int glu_blocks = (T * FF_CARD / 4 + 255) / 256;
        if (lw.wffn_down.tiled) kernels::k_swiglu<<<glu_blocks, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, s.x_f16, T * FF_CARD);
        else                    kernels::k_swiglu<<<glu_blocks, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, s.ffn_g, T * FF_CARD);
        project_next(s.ffn_g, true, {{&lw.wffn_down, s.branch}});
        allreduce(c, s.branch, T * N);

        const bool last = l + 1 == NL;   // the output head reads its rows from x_norm
        add_and_norm(lw.post_ffw_norm, last ? cw.output_norm : cw.layers[l + 1].attn_norm, !last && cw.layers[l + 1].wq.tiled);

        if (job_taps_ && df.enabled && tap_idx < DF_N_TAPS && (l + 1) == df.target_layers[tap_idx]) {
            gl_ck(cudaMemcpy2DAsync(
                s.taps + (size_t) tap_idx * N, (size_t) DF_TAP_DIM * sizeof(float),
                s.res, (size_t) N * sizeof(float),
                (size_t) N * sizeof(float), (size_t) T,
                cudaMemcpyDeviceToDevice, s.stream), "tap D2D");
            ++tap_idx;
        }
    }

    if (job_logits_) {
        const int logit_rows = job_all_logits_ ? T : 1;
        const float* logit_x = job_all_logits_ ? s.x_norm : (s.x_norm + (size_t) (T - 1) * N);
        project(c, logit_x, logit_rows, false, {{&cw.output_weight, s.logits}});
        kernels::k_softcap_scale<<<(((logit_rows * VOCAB_CARD + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(
            s.logits, logit_rows * VOCAB_CARD, arch.logit_scale, arch.logit_softcap);

        kernels::k_argmax_local<<<logit_rows, 256, 0, s.stream>>>(
            s.logits, s.d_argmax, VOCAB_CARD, c * VOCAB_CARD);
        gl_ck(cudaMemcpyAsync(&host_argmax_[c][0], s.d_argmax,
                              (size_t) logit_rows * sizeof(kernels::DraftCand),
                              cudaMemcpyDeviceToHost, s.stream), "argmax D2H");

        if (job_full_copy_) {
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

void GlEngine::run_draft_ingest_taps(int c) {
    auto& s = *cs_[c];
    const auto& cw = model_.card(c);
    const auto& df = model_.df_arch();
    const int T       = job_B_;
    const int df_pos  = job_pos0_;
    const int tap_off = job_tap_off_;
    const float* tap_base = s.taps + (size_t) tap_off * DF_TAP_DIM;
    kernels::k_pack_slice_f32<<<(T * DF_TAP_CARD + 255) / 256, 256, 0, s.stream>>>(
        tap_base, s.df_tap_slice, T, DF_TAP_CARD, DF_TAP_DIM, c * DF_TAP_CARD);
    project(c, s.df_tap_slice, T, false, {{&cw.df_fc, s.df_ctx}});
    allreduce(c, s.df_ctx, T * DF_N);

    kernels::k_rmsnorm<<<T, 256, 0, s.stream>>>(s.df_ctx, cw.df_enc_norm, s.df_ctx, DF_N, df.rms_eps);

    for (int l = 0; l < DF_NL; ++l) {
        const auto& dl = cw.df_layers[l];
        project(c, s.df_ctx, T, l > 0, {{&dl.wk, s.k}, {&dl.wv, s.v}});
        kernels::k_qk_norm_rope_kv<<<dim3(DF_N_KV_CARD, T), DF_HD / 2, 0, s.stream>>>(
            nullptr, s.k, s.v, dl.q_norm, dl.k_norm,
            s.df_cache_k[l], s.df_cache_v[l], df_pos,
            DF_N_HEAD_CARD, DF_N_KV_CARD, DF_HD, df.rms_eps, df.rope_base,
            true, false);
    }
    finish_job(c);
}

void GlEngine::run_draft_propose(int c) {
    auto& s = *cs_[c];
    const auto& cw = model_.card(c);
    const auto& df = model_.df_arch();
    const int M      = DF_BLOCK_SIZE;
    const int H      = DF_N;
    const int df_pos = job_pos0_;

    gl_ck(cudaMemcpyAsync(s.df_x, host_emb_, (size_t) H * sizeof(float),
                          cudaMemcpyHostToDevice, s.stream), "df anchor H2D");
    kernels::k_fill_mask_rows<<<(H + 255) / 256, 256, 0, s.stream>>>(s.df_x, cw.df_mask_emb, M, H);

    const dim3 conv_grid((H + 255) / 256, M);
    for (int l = 0; l < DF_NL; ++l) {
        const auto& dl = cw.df_layers[l];

        kernels::k_rmsnorm<<<M, 256, 0, s.stream>>>(s.df_x, dl.attn_norm, s.df_norm, H, df.rms_eps);
        project(c, s.df_norm, M, false, {{&dl.attn_conv_proj, s.df_delta}});
        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.df_norm, s.df_delta, dl.attn_conv_base, s.df_prep, M, H, 0);

        project(c, s.df_prep, M, false, {{&dl.wq, s.q}, {&dl.wk, s.k}, {&dl.wv, s.v}});

        kernels::k_qk_norm_rope_kv<<<dim3(DF_N_HEAD_CARD + DF_N_KV_CARD, M), DF_HD / 2, 0, s.stream>>>(
            s.q, s.k, s.v, dl.q_norm, dl.k_norm,
            s.df_cache_k[l], s.df_cache_v[l], df_pos,
            DF_N_HEAD_CARD, DF_N_KV_CARD, DF_HD, df.rms_eps, df.rope_base,
            true, false);

        attend(c, s.df_cache_k[l], s.df_cache_v[l], df_pos, M, df_pos + M, DF_N_HEAD_CARD, DF_N_KV_CARD, df.sliding_window, false);

        project(c, s.attn_out, M, false, {{&dl.wo, s.branch}});
        allreduce(c, s.branch, M * H);

        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.branch, s.df_delta, dl.attn_conv_base, s.df_prep, M, H, 1);
        kernels::k_add<<<(((M * H + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(s.df_x, s.df_prep, M * H);

        kernels::k_rmsnorm<<<M, 256, 0, s.stream>>>(s.df_x, dl.ffn_norm, s.df_norm, H, df.rms_eps);
        project(c, s.df_norm, M, false, {{&dl.ffn_conv_proj, s.df_delta}});
        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.df_norm, s.df_delta, dl.ffn_conv_base, s.df_prep, M, H, 0);

        project(c, s.df_prep, M, false, {{&dl.wffn_gate, s.ffn_g}, {&dl.wffn_up, s.ffn_u}});
        kernels::k_swiglu<<<(M * DF_FF_CARD / 4 + 255) / 256, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, s.ffn_g, M * DF_FF_CARD);
        project(c, s.ffn_g, M, false, {{&dl.wffn_down, s.branch}});
        allreduce(c, s.branch, M * H);

        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.branch, s.df_delta, dl.ffn_conv_base, s.df_prep, M, H, 1);
        kernels::k_add<<<(((M * H + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(s.df_x, s.df_prep, M * H);
    }

    kernels::k_rmsnorm<<<DF_DRAFT_K, 256, 0, s.stream>>>(
        s.df_x + H, cw.df_output_norm, s.df_norm, H, df.rms_eps);
    project(c, s.df_norm, DF_DRAFT_K, false, {{&cw.output_weight, s.logits}});
    if (df.logit_softcap > 0.0f || df.logit_scale != 1.0f) {
        kernels::k_softcap_scale<<<(((DF_DRAFT_K * VOCAB_CARD + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(
            s.logits, DF_DRAFT_K * VOCAB_CARD, df.logit_scale, df.logit_softcap);
    }

    kernels::k_topk16_local<<<DF_DRAFT_K, 256, 0, s.stream>>>(
        s.logits, s.d_df_topk, VOCAB_CARD, c * VOCAB_CARD);
    gl_ck(cudaMemcpyAsync(host_df_topk_[c], s.d_df_topk,
                          (size_t) DF_DRAFT_K * DF_SEL_TOPK * sizeof(kernels::DraftCand),
                          cudaMemcpyDeviceToHost, s.stream), "df topk D2H");

    if (c == 0) {
        project(c, s.df_norm, DF_DRAFT_K, true, {{&cw.df_sel_hidden, s.df_gate}});
    }
    finish_job(c);

    ar_bar_.wait(NCARD);

    if (c == 0) {
        HostCand buf[NCARD * DF_SEL_TOPK];
        for (int r = 0; r < DF_DRAFT_K; ++r) {
            int n = 0;
            for (int k = 0; k < NCARD; ++k) {
                for (int j = 0; j < DF_SEL_TOPK; ++j) {
                    buf[n++] = host_df_topk_[k][r * DF_SEL_TOPK + j];
                }
            }
            std::partial_sort(buf, buf + DF_SEL_TOPK, buf + n, [](const HostCand& a, const HostCand& b) {
                return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
            });
            for (int j = 0; j < DF_SEL_TOPK; ++j) {
                host_df_merged_[r * DF_SEL_TOPK + j] = buf[j];
            }
        }
        gl_ck(cudaMemcpyAsync(s.d_df_topk, host_df_merged_,
                              (size_t) DF_DRAFT_K * DF_SEL_TOPK * sizeof(kernels::DraftCand),
                              cudaMemcpyHostToDevice, s.stream), "df merged H2D");
        kernels::k_dflash_selector_chain15<<<1, 512, 0, s.stream>>>(
            cw.df_sel_pred, cw.df_sel_succ, s.d_df_topk, s.df_gate,
            s.d_df_ids, job_anchor_, DF_SEL_RANK, VOCAB);
        gl_ck(cudaMemcpyAsync(host_df_out_ids_, s.d_df_ids,
                              (size_t) DF_BLOCK_SIZE * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, s.stream), "df ids D2H");
        gl_ck(cudaStreamSynchronize(s.stream), "df selector sync");
    }
}

int GlEngine::eval_prompt(const std::vector<int>& tokens,
                          const std::atomic<bool>& cancel_flag,
                          const std::function<void(int, int)>& on_progress,
                          int* out_processed) {
    const int total = (int) tokens.size();
    if (total == 0) {
        if (out_processed) *out_processed = 0;
        return 0;
    }
    if (total > max_ctx_) {
        throw std::runtime_error("eval_prompt: prompt exceeds max_ctx");
    }

    int reused = 0;
    const int max_common = std::min((int) history_.size(), total - 1);
    while (reused < max_common && history_[reused] == tokens[reused]) ++reused;

    pos_    = reused;
    df_pos_ = reused;
    history_.resize(reused);

    int done = reused;
    if (on_progress) on_progress(done, total);

    while (done < total) {
        if (cancel_flag.load(std::memory_order_acquire)) break;
        const int chunk = std::min(PREFILL_MAX_B, total - done);
        const bool is_last = (done + chunk == total);

        model_.lookup_embeddings(tokens.data() + done, chunk, host_emb_);
        job_B_          = chunk;
        job_pos0_       = pos_;
        job_logits_     = is_last;
        job_all_logits_ = false;
        job_full_copy_  = is_last;
        job_taps_       = model_.has_dflash();
        dispatch_job(JobKind::TargetForward);

        if (model_.has_dflash()) {
            job_B_       = chunk;
            job_pos0_    = df_pos_;
            job_tap_off_ = 0;
            dispatch_job(JobKind::DraftIngestTaps);
            df_pos_ += chunk;
        }

        for (int i = 0; i < chunk; ++i) history_.push_back(tokens[done + i]);
        pos_  += chunk;
        done  += chunk;
        if (on_progress) on_progress(done, total);
    }

    if (out_processed) *out_processed = done;
    return reused;
}

const float* GlEngine::forward_one(int token_id, bool compute_logits) {
    if (pos_ >= max_ctx_) throw std::runtime_error("forward_one: context full");
    model_.lookup_embeddings(&token_id, 1, host_emb_);
    job_B_          = 1;
    job_pos0_       = pos_;
    job_logits_     = compute_logits;
    job_all_logits_ = false;
    job_full_copy_  = compute_logits;
    job_taps_       = model_.has_dflash();
    dispatch_job(JobKind::TargetForward);

    if (model_.has_dflash()) {
        job_B_       = 1;
        job_pos0_    = df_pos_;
        job_tap_off_ = 0;
        dispatch_job(JobKind::DraftIngestTaps);
        df_pos_ += 1;
    }

    history_.push_back(token_id);
    pos_ += 1;
    return compute_logits ? host_logits_ : nullptr;
}

std::vector<int32_t> GlEngine::draft_propose(int32_t anchor_tok) {
    if (!model_.has_dflash()) {
        throw std::runtime_error("draft_propose called without DFlash-2 model");
    }
    int a = anchor_tok;
    model_.lookup_embeddings(&a, 1, host_emb_, /*normalized=*/false);
    job_B_      = DF_BLOCK_SIZE;
    job_pos0_   = df_pos_;
    job_anchor_ = anchor_tok;
    dispatch_job(JobKind::DraftPropose);
    return std::vector<int32_t>(host_df_out_ids_, host_df_out_ids_ + DF_BLOCK_SIZE);
}

void GlEngine::verify_batch(const int32_t* token_ids, int B, bool need_full_logits) {
    if (B <= 0 || B > MAX_VERIFY_B) throw std::runtime_error("verify_batch: invalid B");
    if (pos_ + B > max_ctx_) throw std::runtime_error("verify_batch: context full");

    model_.lookup_embeddings(token_ids, B, host_emb_);
    job_B_          = B;
    job_pos0_       = pos_;
    job_logits_     = true;
    job_all_logits_ = true;
    job_full_copy_  = need_full_logits;
    job_taps_       = model_.has_dflash();
    dispatch_job(JobKind::TargetForward);

    for (int r = 0; r < B; ++r) {
        HostCand best = host_argmax_[0][r];
        for (int c = 1; c < NCARD; ++c) {
            const HostCand cand = host_argmax_[c][r];
            if (cand.score > best.score || (cand.score == best.score && cand.id < best.id)) {
                best = cand;
            }
        }
        verify_argmax_id_[r] = best.id;
    }
}

void GlEngine::commit_verify(const int32_t* committed_toks, int n_keep) {
    if (n_keep <= 0 || n_keep > MAX_VERIFY_B) return;
    if (committed_toks) {
        for (int i = 0; i < n_keep; ++i) history_.push_back(committed_toks[i]);
    }
    if (model_.has_dflash()) {
        job_B_       = n_keep;
        job_pos0_    = df_pos_;
        job_tap_off_ = 0;
        dispatch_job(JobKind::DraftIngestTaps);
        df_pos_ += n_keep;
    }
    pos_ += n_keep;
}

namespace {

int sample_from_logits(const float* logits, std::vector<float>& buf,
                       const SampleParams& sp, const std::vector<int>& history,
                       std::mt19937_64& rng) {
    std::memcpy(buf.data(), logits, (size_t) VOCAB * sizeof(float));

    const bool has_pen = (sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.0f ||
                          sp.frequency_penalty != 0.0f);
    if (has_pen && !history.empty()) {
        const int start = std::max(0, (int) history.size() - sp.repeat_last_n);
        std::vector<int> counts;
        std::vector<int> seen;
        seen.reserve(history.size() - start);
        for (int i = start; i < (int) history.size(); ++i) {
            const int id = history[i];
            if (id < 0 || id >= VOCAB) continue;
            auto it = std::find(seen.begin(), seen.end(), id);
            if (it == seen.end()) {
                seen.push_back(id);
                counts.push_back(1);
            } else {
                counts[it - seen.begin()]++;
            }
        }
        for (size_t i = 0; i < seen.size(); ++i) {
            const int id = seen[i];
            float v = buf[id];
            if (sp.repeat_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
            v -= sp.presence_penalty + sp.frequency_penalty * (float) counts[i];
            buf[id] = v;
        }
    }

    if (sp.temperature <= 0.0f) {
        return (int) (std::max_element(buf.begin(), buf.end()) - buf.begin());
    }

    const float inv_t = 1.0f / sp.temperature;
    const int K = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : VOCAB;
    std::vector<std::pair<float, int>> cands;
    cands.reserve(VOCAB);
    float max_v = -1e30f;
    for (int i = 0; i < VOCAB; ++i) {
        if (buf[i] > max_v) max_v = buf[i];
    }
    const float cutoff = max_v - 20.0f * sp.temperature;
    for (int i = 0; i < VOCAB; ++i) {
        if (buf[i] >= cutoff) cands.emplace_back(buf[i], i);
    }
    if ((int) cands.size() > K) {
        std::nth_element(cands.begin(), cands.begin() + K, cands.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(K);
    }
    std::sort(cands.begin(), cands.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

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

    double keep_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];
    std::uniform_real_distribution<double> u01(0.0, keep_sum);
    double r = u01(rng);
    for (size_t i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0) return cands[i].second;
    }
    return cands[keep - 1].second;
}

}  // namespace

int GlEngine::sample(const SampleParams& sp, const std::vector<int>& history,
                     std::mt19937_64& rng) const {
    return sample_from_logits(host_logits_, sample_buf_, sp, history, rng);
}

int GlEngine::verify_sample_step(int row, int draft_tok, const SampleParams& sp,
                                 const std::vector<int>& history,
                                 std::mt19937_64& rng, bool& accepted_draft) const {
    const bool pure_greedy = (sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f &&
                              sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f);
    if (pure_greedy) {
        const int tok = verify_argmax_id_[row];
        accepted_draft = (draft_tok >= 0 && tok == draft_tok);
        return tok;
    }
    const int tok = sample_from_logits(verify_logits(row), sample_buf_, sp, history, rng);
    accepted_draft = (draft_tok >= 0 && tok == draft_tok);
    return tok;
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
