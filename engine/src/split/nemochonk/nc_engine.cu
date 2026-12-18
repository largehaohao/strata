// Dual-GPU execution engine for NemoChonk-Nano-95B-A7B MXFP4_MOE.
#include "nc_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include <cuda_runtime.h>
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
#include <hipblas/hipblas.h>
#include "hip/peer.h"
#include "wmma_gemm.h"
#else
#include <cublas_v2.h>
#endif
#include "nc_kernels.cuh"

namespace fnx::nc {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
    }
}

inline int grid_gemv(int n_out) { return (n_out + 3) / 4; }
inline dim3 grid_gemm(int n_out, int B) { return dim3((unsigned) ((n_out + 3) / 4), (unsigned) ((B + 3) / 4)); }
inline int grid_256(int n) { return (n + 255) / 256; }

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

int env_int_clamped(const char* name, int def, int lo, int hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    const long parsed = std::strtol(v, nullptr, 10);
    if (parsed < lo) return lo;
    if (parsed > hi) return hi;
    return (int) parsed;
}

}  // namespace

struct NcEngine::CardState {
    int dev = 0;
    cudaStream_t stream = nullptr;

    // Input token staging
    int32_t* d_tokens = nullptr;  // [PREFILL_MAX_B]
    int32_t* h_tokens = nullptr;  // pinned [PREFILL_MAX_B]
    int32_t* d_pos    = nullptr;  // [1] device pos scalar for HIP Graph decode
    int32_t* h_pos    = nullptr;  // pinned [1] host pos scalar
    int32_t* h_dec_args = nullptr;  // mapped [2]: [0]=token, [1]=pos for zero-copy graph decode
    int32_t* d_dec_args = nullptr;  // device pointer to h_dec_args

    // Residual streams & activations
    float* streams    = nullptr;  // [PREFILL_MAX_B, HC, N]
    float* cur        = nullptr;  // [PREFILL_MAX_B, N]
    float* shortcut   = nullptr;  // [PREFILL_MAX_B, N]
    float* upd        = nullptr;  // [PREFILL_MAX_B, N + MOE_LATENT]

    // MQA + Indexer scratch
    float* mqa_q      = nullptr;  // [PREFILL_MAX_B, N_HEAD_CARD * HD]
    float* mqa_k      = nullptr;  // [PREFILL_MAX_B, HD]
    float* mqa_v      = nullptr;  // [PREFILL_MAX_B, HD]
    float* mqa_out    = nullptr;  // [PREFILL_MAX_B, N_HEAD_CARD * HD]
    float* idx_q_in   = nullptr;  // [PREFILL_MAX_B, N]
    float* idx_q      = nullptr;  // [PREFILL_MAX_B, IDX_HEADS * IDX_DIM]
    float* idx_k_raw  = nullptr;  // [PREFILL_MAX_B, IDX_DIM]
    float* idx_k      = nullptr;  // [PREFILL_MAX_B, IDX_DIM]
    float* idx_w      = nullptr;  // [PREFILL_MAX_B, IDX_HEADS]
    float* idx_scores    = nullptr;  // [128, max_ctx]
    int32_t* idx_topk    = nullptr;  // [PREFILL_MAX_B, IDX_TOP_K]
    uint32_t* idx_hist   = nullptr;  // [IDX_HIST_BINS]
    uint32_t* idx_meta   = nullptr;  // [4]
    int32_t* idx_cand_i  = nullptr;  // [IDX_CAND_CAP]
    uint32_t* idx_cand_u = nullptr;  // [IDX_CAND_CAP]
    float* mqa_part_out  = nullptr;  // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    float* mqa_part_m    = nullptr;  // [N_HEAD_CARD, MQA_SPLIT_K]
    float* mqa_part_l    = nullptr;  // [N_HEAD_CARD, MQA_SPLIT_K]

    // GDP scratch
    float* gdp_qkv    = nullptr;  // [PREFILL_MAX_B, GDP_C_CARD]
    float* gdp_mixed  = nullptr;  // [PREFILL_MAX_B, GDP_C_CARD]
    float* gdp_alpha  = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD]
    float* gdp_beta   = nullptr;  // [PREFILL_MAX_B, GDP_R * GDP_H_CARD]
    float* gdp_gate   = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD * GDP_V]
    float* gdp_out    = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD * GDP_V]

    // FFN / MoE scratch
    float* ffn_h       = nullptr; // [PREFILL_MAX_B, FF_DENSE_CARD]
    float* router_lg   = nullptr; // [PREFILL_MAX_B, NEXP]
    float* router_prob = nullptr; // [NEXP] precomputed sigmoid prob for B=1 MoE decode
    int32_t* d_topk_id = nullptr; // [PREFILL_MAX_B, TOPK]
    float*   d_topk_w  = nullptr; // [PREFILL_MAX_B, TOPK]
    int32_t* d_step_topk = nullptr; // [NL, TOPK] per-step decode topk collector
    int32_t* h_step_topk = nullptr; // pinned [NL, TOPK]
    float*   latent_in = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   latent_n  = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   moe_h     = nullptr; // [PREFILL_MAX_B, TOPK * FF_EXP_CARD]
    int8_t*  moe_lat_xq = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   moe_lat_xd = nullptr; // [PREFILL_MAX_B, EXP_UP_NB]
    int8_t*  moe_h_xq   = nullptr; // [PREFILL_MAX_B * TOPK, FF_EXP_CARD]
    float*   moe_h_xd   = nullptr; // [PREFILL_MAX_B * TOPK, EXP_DN_NB]
    float*   moe_dn_part = nullptr; // [TOPK, MOE_LATENT]
    int32_t* moe_n_act   = nullptr; // [1]
    int32_t* moe_act_exp = nullptr; // [NEXP]
    int32_t* moe_act_off = nullptr; // [NEXP]
    int32_t* moe_act_cnt = nullptr; // [NEXP]
    int32_t* moe_grp_tk  = nullptr; // [PREFILL_MAX_B * TOPK]
    float*   moe_grp_w   = nullptr; // [PREFILL_MAX_B * TOPK]

    // LM head logits slice
    float* logits     = nullptr;  // [VOCAB_CARD]

    // Fast Q8_1 activation scratch & hipBLAS FP16 prefill scratch
    int8_t*  act_xq      = nullptr; // [PREFILL_MAX_B, FF_DENSE_CARD]
    float*   act_xd      = nullptr; // [PREFILL_MAX_B, FF_DENSE_CARD / 32]
    int8_t*  sh_xq       = nullptr; // [FF_DENSE_CARD] (shared/dense FFN decode intermediate)
    float*   sh_xd       = nullptr; // [FF_DENSE_CARD / 32]
    int8_t*  shortcut_xq = nullptr; // [N]
    float*   shortcut_xd = nullptr; // [N / 32]
    __half*  w_f16       = nullptr; // [FF_DENSE_CARD * N]
    __half*  x_f16       = nullptr; // [PREFILL_MAX_B * FF_DENSE_CARD]
    bool     use_decode_graph    = false;
    cudaGraphExec_t dec_graph_short = nullptr;
    cudaGraphExec_t dec_graph_long  = nullptr;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    hipblasHandle_t blas = nullptr;
#else
    cublasHandle_t  blas = nullptr;
#endif

    // P2P fine-grained peer push AllReduce buffers (HIP when probed clean)
    float*    p2p_my_buf    = nullptr;  // [2 * AR_MAX] floats (finegrained device)
    float*    p2p_peer_buf  = nullptr;  // peer card's p2p_my_buf
    uint64_t* p2p_my_fl     = nullptr;  // [2 * P2P_AR_BLKS] uint64 flags (finegrained device)
    uint64_t* p2p_peer_fl   = nullptr;  // peer card's p2p_my_fl
    uint64_t* d_ar_seq      = nullptr;  // [1] monotonically incremented per forward pass
    uint32_t* h_ar_err      = nullptr;  // mapped host uint32 error word
    uint32_t* d_ar_err      = nullptr;  // device pointer to h_ar_err

    // Persistent KV + Indexer caches per MQA layer
    std::vector<__half*> k_cache;
    std::vector<__half*> v_cache;
    std::vector<__half*> k_idx_cache;

    // Persistent GDP recurrent states per GDP layer
    std::vector<float*> gdp_conv_state;  // [3 * GDP_C_CARD]
    std::vector<float*> gdp_state;       // [GDP_H_CARD * GDP_D * GDP_V]

    std::vector<void*> dev_allocs;

    template <typename T>
    T* alloc(size_t count) {
        T* p = nullptr;
        ck(cudaMalloc((void**) &p, count * sizeof(T)), "CardState::alloc");
        dev_allocs.push_back(p);
        return p;
    }

    ~CardState() {
        (void) cudaSetDevice(dev);
        if (dec_graph_short) (void) cudaGraphExecDestroy(dec_graph_short);
        if (dec_graph_long)  (void) cudaGraphExecDestroy(dec_graph_long);
        for (void* p : dev_allocs) (void) cudaFree(p);
        if (h_tokens) (void) cudaFreeHost(h_tokens);
        if (h_pos)    (void) cudaFreeHost(h_pos);
        if (h_dec_args) (void) cudaFreeHost(h_dec_args);
        if (h_step_topk) (void) cudaFreeHost(h_step_topk);
        if (h_ar_err) (void) cudaFreeHost(h_ar_err);
        if (p2p_my_buf) (void) cudaFree(p2p_my_buf);
        if (p2p_my_fl) (void) cudaFree(p2p_my_fl);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (blas) (void) hipblasDestroy(blas);
#else
        if (blas) (void) cublasDestroy(blas);
#endif
        if (stream) (void) cudaStreamDestroy(stream);
    }
};

NcEngine::NcEngine(NcModel& model, int max_ctx) : model_(model), max_ctx_(max_ctx) {
    if (max_ctx_ <= 0) {
        throw std::runtime_error("nemochonk: max_ctx must be positive");
    }
    prefill_chunk_ = env_int_clamped("FNX_PREFILL_CHUNK", PREFILL_MAX_B, 1, PREFILL_MAX_B);
    const auto& arch = model_.arch();

    // Allocate host-pinned AllReduce buffers & logits buffer
    ck(cudaSetDevice(model_.card(0).dev), "cudaSetDevice(0)");
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaHostAlloc((void**) &ar_in_[c], (size_t) AR_MAX * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(ar_in)");
    }
    ck(cudaHostAlloc((void**) &ar_out_, (size_t) AR_MAX * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(ar_out)");
    ck(cudaHostAlloc((void**) &host_logits_, (size_t) VOCAB * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(logits)");

    // Probe P2P fine-grained peer push once across all cards (HIP only, FNX_PEER=0 disables)
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(model_.card(c).dev);
        std::string why;
        const PeerDecision pd = peer_decide(std::getenv("FNX_PEER"), PEER_DEFAULT_ON,
                                            [&](std::string& w) { return peer_enable_and_probe(devs, w); });
        peer_on_ = pd.use;
        if (!pd.line.empty()) std::fprintf(stderr, "nemochonk: %s\n", pd.line.c_str());
    }
#endif

    // Initialize per-card state & caches
    for (int c = 0; c < NCARD; ++c) {
        cs_[c] = std::make_unique<CardState>();
        CardState& st = *cs_[c];
        st.dev = model_.card(c).dev;
        ck(cudaSetDevice(st.dev), "cudaSetDevice");
        ck(cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking), "cudaStreamCreate");

        st.d_tokens   = st.alloc<int32_t>(PREFILL_MAX_B);
        ck(cudaHostAlloc((void**) &st.h_tokens, (size_t) PREFILL_MAX_B * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(h_tokens)");
        st.d_pos      = st.alloc<int32_t>(1);
        ck(cudaHostAlloc((void**) &st.h_pos, sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(h_pos)");
        ck(cudaHostAlloc((void**) &st.h_dec_args, 2 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(h_dec_args)");
        ck(cudaHostGetDevicePointer((void**) &st.d_dec_args, st.h_dec_args, 0), "cudaHostGetDevicePointer(h_dec_args)");

        st.streams    = st.alloc<float>((size_t) PREFILL_MAX_B * HC * N);
        st.cur        = st.alloc<float>((size_t) PREFILL_MAX_B * N);
        st.shortcut   = st.alloc<float>((size_t) PREFILL_MAX_B * N);
        st.upd        = st.alloc<float>((size_t) AR_MAX);

        st.mqa_q      = st.alloc<float>((size_t) PREFILL_MAX_B * N_HEAD_CARD * HD);
        st.mqa_k      = st.alloc<float>((size_t) PREFILL_MAX_B * HD);
        st.mqa_v      = st.alloc<float>((size_t) PREFILL_MAX_B * HD);
        st.mqa_out    = st.alloc<float>((size_t) PREFILL_MAX_B * N_HEAD_CARD * HD);
        st.idx_q_in   = st.alloc<float>((size_t) PREFILL_MAX_B * N);
        st.idx_q      = st.alloc<float>((size_t) PREFILL_MAX_B * IDX_HEADS * IDX_DIM);
        st.idx_k_raw  = st.alloc<float>((size_t) PREFILL_MAX_B * IDX_DIM);
        st.idx_k      = st.alloc<float>((size_t) PREFILL_MAX_B * IDX_DIM);
        st.idx_w      = st.alloc<float>((size_t) PREFILL_MAX_B * IDX_HEADS);
        st.idx_scores   = st.alloc<float>((size_t) 128 * (size_t) max_ctx_);
        st.idx_topk     = st.alloc<int32_t>((size_t) PREFILL_MAX_B * IDX_TOP_K);
        st.idx_hist     = st.alloc<uint32_t>(IDX_HIST_BINS);
        st.idx_meta     = st.alloc<uint32_t>(4);
        st.idx_cand_i   = st.alloc<int32_t>(IDX_CAND_CAP);
        st.idx_cand_u   = st.alloc<uint32_t>(IDX_CAND_CAP);
        st.mqa_part_out = st.alloc<float>((size_t) N_HEAD_CARD * MQA_SPLIT_K * HD);
        st.mqa_part_m   = st.alloc<float>((size_t) N_HEAD_CARD * MQA_SPLIT_K);
        st.mqa_part_l   = st.alloc<float>((size_t) N_HEAD_CARD * MQA_SPLIT_K);

        st.gdp_qkv    = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_C_CARD);
        st.gdp_mixed  = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_C_CARD);
        st.gdp_alpha  = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_H_CARD);
        st.gdp_beta   = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_R * GDP_H_CARD);
        st.gdp_gate   = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_H_CARD * GDP_V);
        st.gdp_out    = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_H_CARD * GDP_V);

        st.ffn_h       = st.alloc<float>((size_t) PREFILL_MAX_B * FF_DENSE_CARD);
        st.router_lg   = st.alloc<float>((size_t) PREFILL_MAX_B * NEXP);
        st.router_prob = st.alloc<float>(NEXP);
        st.d_topk_id   = st.alloc<int32_t>((size_t) PREFILL_MAX_B * TOPK);
        st.d_topk_w    = st.alloc<float>((size_t) PREFILL_MAX_B * TOPK);
        st.d_step_topk = st.alloc<int32_t>((size_t) NL * TOPK);
        ck(cudaHostAlloc((void**) &st.h_step_topk, (size_t) NL * TOPK * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(step_topk)");
        st.latent_in   = st.alloc<float>((size_t) PREFILL_MAX_B * MOE_LATENT);
        st.latent_n    = st.alloc<float>((size_t) PREFILL_MAX_B * MOE_LATENT);
        st.moe_h       = st.alloc<float>((size_t) PREFILL_MAX_B * TOPK * FF_EXP_CARD);
        st.moe_lat_xq  = st.alloc<int8_t>((size_t) PREFILL_MAX_B * MOE_LATENT);
        st.moe_lat_xd  = st.alloc<float>((size_t) PREFILL_MAX_B * EXP_UP_NB);
        st.moe_h_xq    = st.alloc<int8_t>((size_t) PREFILL_MAX_B * TOPK * FF_EXP_CARD);
        st.moe_h_xd    = st.alloc<float>((size_t) PREFILL_MAX_B * TOPK * EXP_DN_NB);
        st.moe_dn_part = st.alloc<float>(TOPK * MOE_LATENT);
        st.moe_n_act   = st.alloc<int32_t>(1);
        st.moe_act_exp = st.alloc<int32_t>(NEXP);
        st.moe_act_off = st.alloc<int32_t>(NEXP);
        st.moe_act_cnt = st.alloc<int32_t>(NEXP);
        st.moe_grp_tk  = st.alloc<int32_t>((size_t) PREFILL_MAX_B * TOPK);
        st.moe_grp_w   = st.alloc<float>((size_t) PREFILL_MAX_B * TOPK);

        st.logits     = st.alloc<float>(VOCAB_CARD);

        st.act_xq      = st.alloc<int8_t>((size_t) PREFILL_MAX_B * FF_DENSE_CARD);
        st.act_xd      = st.alloc<float>((size_t) PREFILL_MAX_B * (FF_DENSE_CARD / 32));
        st.sh_xq       = st.alloc<int8_t>(FF_DENSE_CARD);
        st.sh_xd       = st.alloc<float>(FF_DENSE_CARD / 32);
        st.shortcut_xq = st.alloc<int8_t>(N);
        st.shortcut_xd = st.alloc<float>(N / 32);
        st.w_f16       = st.alloc<__half>((size_t) FF_DENSE_CARD * N);
        st.x_f16       = st.alloc<__half>((size_t) PREFILL_MAX_B * FF_DENSE_CARD);
        st.use_decode_graph = peer_on_ && (env_int_clamped("FNX_DECODE_GRAPH", 1, 0, 1) != 0);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (hipblasCreate(&st.blas) != HIPBLAS_STATUS_SUCCESS ||
            hipblasSetStream(st.blas, st.stream) != HIPBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("nemochonk: hipblasCreate/SetStream failed");
        }
#else
        if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(st.blas, st.stream) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("nemochonk: cublasCreate/SetStream failed");
        }
#endif

        st.d_ar_seq = st.alloc<uint64_t>(1);
        ck(cudaMemset(st.d_ar_seq, 0, sizeof(uint64_t)), "memset(d_ar_seq)");
        ck(cudaHostAlloc((void**) &st.h_ar_err, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(ar_err)");
        *st.h_ar_err = 0;
        ck(cudaHostGetDevicePointer((void**) &st.d_ar_err, st.h_ar_err, 0), "cudaHostGetDevicePointer(ar_err)");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (peer_on_) {
            const size_t pbuf_bytes = (size_t) 2 * AR_MAX * sizeof(float);
            const size_t pfl_bytes  = (size_t) 2 * P2P_AR_BLKS * sizeof(uint64_t);
            if (hipExtMallocWithFlags((void**) &st.p2p_my_buf, pbuf_bytes, hipDeviceMallocFinegrained) != hipSuccess ||
                hipExtMallocWithFlags((void**) &st.p2p_my_fl,  pfl_bytes,  hipDeviceMallocFinegrained) != hipSuccess) {
                throw std::runtime_error("nemochonk: hipExtMallocWithFlags(finegrained P2P) failed");
            }
            ck(cudaMemset(st.p2p_my_buf, 0, pbuf_bytes), "zero p2p_my_buf");
            ck(cudaMemset(st.p2p_my_fl,  0, pfl_bytes),  "zero p2p_my_fl");
        }
#endif

        st.k_cache.resize((size_t) arch.n_attn_layers);
        st.v_cache.resize((size_t) arch.n_attn_layers);
        st.k_idx_cache.resize((size_t) arch.n_attn_layers);
        for (int a = 0; a < arch.n_attn_layers; ++a) {
            st.k_cache[(size_t) a]     = st.alloc<__half>((size_t) max_ctx_ * HD);
            st.v_cache[(size_t) a]     = st.alloc<__half>((size_t) max_ctx_ * HD);
            st.k_idx_cache[(size_t) a] = st.alloc<__half>((size_t) max_ctx_ * IDX_DIM);
        }

        st.gdp_conv_state.resize((size_t) arch.n_gdp_layers);
        st.gdp_state.resize((size_t) arch.n_gdp_layers);
        for (int g = 0; g < arch.n_gdp_layers; ++g) {
            st.gdp_conv_state[(size_t) g] = st.alloc<float>(3 * GDP_C_CARD);
            st.gdp_state[(size_t) g]      = st.alloc<float>((size_t) GDP_H_CARD * GDP_D * GDP_V);
        }
    }

    if (peer_on_) {
        for (int c = 0; c < NCARD; ++c) {
            const int peer = 1 - c;
            cs_[c]->p2p_peer_buf = cs_[peer]->p2p_my_buf;
            cs_[c]->p2p_peer_fl  = cs_[peer]->p2p_my_fl;
        }
    }

    // Launch persistent worker threads (one per card)
    for (int c = 0; c < NCARD; ++c) {
        workers_[c] = std::thread(&NcEngine::worker_loop, this, c);
    }
    reset();
}

NcEngine::~NcEngine() {
    bar_.abort();
    {
        std::lock_guard<std::mutex> lk(cmd_mu_);
        cmd_.store(Cmd::Quit, std::memory_order_release);
        cmd_seq_.fetch_add(1, std::memory_order_release);
    }
    cmd_cv_.notify_all();
    for (int c = 0; c < NCARD; ++c) {
        if (workers_[c].joinable()) workers_[c].join();
    }
    for (int c = 0; c < NCARD; ++c) {
        if (ar_in_[c]) (void) cudaFreeHost(ar_in_[c]);
    }
    if (ar_out_) (void) cudaFreeHost(ar_out_);
    if (host_logits_) (void) cudaFreeHost(host_logits_);
}

void NcEngine::worker_loop(int c) {
    try {
        ck(cudaSetDevice(cs_[c]->dev), "worker cudaSetDevice");
    } catch (...) {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        if (!worker_err_) worker_err_ = std::current_exception();
        bar_.abort();
    }
    int last_seq = 0;
    while (true) {
        // Hybrid spin (~100 us) then condvar sleep so idle CPU usage is 0% while active decode stays low-latency
        int seq = cmd_seq_.load(std::memory_order_acquire);
        if (seq == last_seq) {
            for (int spin = 0; spin < 4096; ++spin) {
                cpu_pause();
                seq = cmd_seq_.load(std::memory_order_acquire);
                if (seq != last_seq) break;
            }
            if (seq == last_seq) {
                std::unique_lock<std::mutex> lk(cmd_mu_);
                cmd_cv_.wait(lk, [&]() { return cmd_seq_.load(std::memory_order_acquire) != last_seq; });
                seq = cmd_seq_.load(std::memory_order_acquire);
            }
        }
        last_seq = seq;
        const Cmd cmd = cmd_.load(std::memory_order_acquire);
        if (cmd == Cmd::Quit) break;
        try {
            if (cmd == Cmd::Reset) {
                CardState& st = *cs_[c];
                for (float* p : st.gdp_conv_state) {
                    ck(cudaMemsetAsync(p, 0, (size_t) 3 * GDP_C_CARD * sizeof(float), st.stream), "zero conv_state");
                }
                for (float* p : st.gdp_state) {
                    ck(cudaMemsetAsync(p, 0, (size_t) GDP_H_CARD * GDP_D * GDP_V * sizeof(float), st.stream), "zero gdp_state");
                }
                ck(cudaStreamSynchronize(st.stream), "reset sync");
            } else if (cmd == Cmd::Forward) {
                run_forward_card(c, cur_tokens_, cur_batch_, cur_pos_, cur_need_logits_);
            }
        } catch (...) {
            bar_.abort();
            std::lock_guard<std::mutex> lk(worker_err_mu_);
            if (!worker_err_) worker_err_ = std::current_exception();
        }
        if (done_count_.fetch_add(1, std::memory_order_acq_rel) == NCARD - 1) {
            std::lock_guard<std::mutex> lk(done_mu_);
            done_cv_.notify_all();
        }
    }
}

void NcEngine::dispatch_cmd(Cmd c) {
    done_count_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(cmd_mu_);
        cmd_.store(c, std::memory_order_release);
        cmd_seq_.fetch_add(1, std::memory_order_release);
    }
    cmd_cv_.notify_all();
    for (int spin = 0; spin < 4096; ++spin) {
        if (done_count_.load(std::memory_order_acquire) >= NCARD) return;
        cpu_pause();
    }
    std::unique_lock<std::mutex> lk(done_mu_);
    done_cv_.wait(lk, [&]() { return done_count_.load(std::memory_order_acquire) >= NCARD; });
}

void NcEngine::allreduce_card(int c, float* d_buf, int count, int call_id) {
    CardState& st = *cs_[c];
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_) {
        cudaStream_t s = st.stream;
        if (count >= 8 * N && (count & 1) == 0) {
            k_p2p_allreduce_f16<<<P2P_AR_BLKS, 256, 0, s>>>(
                d_buf, count, c,
                st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                AR_MAX, P2P_AR_BLKS, st.d_ar_seq, call_id, st.d_ar_err);
        } else {
            const int nblk = std::min(P2P_AR_BLKS, (count + 255) / 256);
            k_p2p_allreduce_f32<<<nblk, 256, 0, s>>>(
                d_buf, count, c,
                st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                AR_MAX, P2P_AR_BLKS, st.d_ar_seq, call_id, st.d_ar_err);
        }
        return;
    }
#else
    (void) call_id;
#endif
    const size_t bytes = (size_t) count * sizeof(float);
    ck(cudaMemcpyAsync(ar_in_[c], d_buf, bytes, cudaMemcpyDeviceToHost, st.stream), "ar D2H");
    ck(cudaStreamSynchronize(st.stream), "ar sync");
    if (!bar_.wait(NCARD)) {
        throw std::runtime_error("nemochonk: peer worker aborted during allreduce");
    }
    if (c == 0) {
        const float* __restrict__ p0 = ar_in_[0];
        const float* __restrict__ p1 = ar_in_[1];
        float* __restrict__ dst = ar_out_;
        if constexpr (NCARD == 2) {
            for (int i = 0; i < count; ++i) dst[i] = p0[i] + p1[i];
        } else {
            for (int i = 0; i < count; ++i) {
                float s = p0[i];
                for (int k = 1; k < NCARD; ++k) s += ar_in_[k][i];
                dst[i] = s;
            }
        }
    }
    if (!bar_.wait(NCARD)) {
        throw std::runtime_error("nemochonk: peer worker aborted after allreduce");
    }
    ck(cudaMemcpyAsync(d_buf, ar_out_, bytes, cudaMemcpyHostToDevice, st.stream), "ar H2D");
}

void NcEngine::allreduce_hc_write_card(int c, const HcMix9& mix, const HcVec3& hw, int B, int upd_stride, int call_id) {
    CardState& st = *cs_[c];
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_ && B == 1 && upd_stride == N) {
        k_p2p_allreduce_f32_hc_write<<<12, 256, 0, st.stream>>>(
            st.streams, mix, hw, st.upd, c,
            st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
            AR_MAX, P2P_AR_BLKS, st.d_ar_seq, call_id, st.d_ar_err);
        return;
    }
#endif
    allreduce_card(c, st.upd, B * upd_stride, call_id);
    k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, st.stream>>>(
        st.streams, mix, hw, st.upd, upd_stride);
}

static void gemm_q8s(
    NcEngine::CardState& st,
    const Q8Split& W,
    const float* x,
    float* y,
    int n_in,
    int n_out,
    int B,
    int y_stride,
    int y_offset,
    float scale,
    bool add_to_y,
    bool apply_relu2,
    bool x_ready_q8 = false,
    bool x_ready_f16 = false,
    const int8_t* xq_custom = nullptr,
    const float*  xd_custom = nullptr) {
    cudaStream_t s = st.stream;
    if (B == 1) {
        const int8_t* xq = xq_custom ? xq_custom : st.act_xq;
        const float*  xd = xd_custom ? xd_custom : st.act_xd;
        if (!x_ready_q8 && !xq_custom) {
            const int nb = n_in >> 5;
            k_quantize_q8_1_batch<<<dim3((unsigned) ((nb + 3) / 4), 1), 128, 0, s>>>(x, st.act_xq, st.act_xd, n_in, nb);
        }
        if (n_out <= 768) {
            constexpr int ROWS_W = 1;
            const int grid = (n_out + (8 * ROWS_W) - 1) / (8 * ROWS_W);
            k_q8s_gemv_sudot4<ROWS_W><<<grid, 256, 0, s>>>(
                W.q, W.d, xq, xd, y, n_in, n_out, y_offset, scale, add_to_y, apply_relu2);
        } else {
            constexpr int ROWS_W = 2;
            const int grid = (n_out + (8 * ROWS_W) - 1) / (8 * ROWS_W);
            k_q8s_gemv_sudot4<ROWS_W><<<grid, 256, 0, s>>>(
                W.q, W.d, xq, xd, y, n_in, n_out, y_offset, scale, add_to_y, apply_relu2);
        }
        return;
    }
    if (B >= 32 && n_out >= 128 && (!apply_relu2 || y_stride == n_out)) {
        if (!x_ready_f16) {
            k_f32_to_f16_batch<<<grid_256(B * n_in), 256, 0, s>>>(x, st.x_f16, B * n_in);
        }
        const float alpha = scale;
        const float beta  = add_to_y ? 1.0f : 0.0f;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        bool ran_wmma = false;
        if (alpha == 1.0f && (beta == 0.0f || beta == 1.0f) && (n_in % 64 == 0)) {
            ran_wmma = strata_pf_q8_gemm_f16(
                reinterpret_cast<const uint16_t*>(st.x_f16),
                W.q, W.d, y + y_offset, B, n_out, n_in, y_stride, beta, s);
        }
        if (!ran_wmma) {
            const int total_blks = n_out * (n_in >> 5);
            k_dequant_q8s_to_f16<<<(total_blks + 31) / 32, 256, 0, s>>>(W.q, W.d, st.w_f16, total_blks);
            if (alpha == 1.0f && (beta == 0.0f || beta == 1.0f)) {
                if (B >= 64 && n_out >= 512) {
                    ran_wmma = strata_pf_gemm_f16(
                        reinterpret_cast<const uint16_t*>(st.x_f16),
                        reinterpret_cast<const uint16_t*>(st.w_f16),
                        y + y_offset, B, n_out, n_in, y_stride, beta, s);
                }
                if (!ran_wmma) {
                    ran_wmma = strata_wmma_gemm_f16(
                        reinterpret_cast<const uint16_t*>(st.x_f16),
                        reinterpret_cast<const uint16_t*>(st.w_f16),
                        y + y_offset, B, n_out, n_in, y_stride, beta, s);
                }
            }
            if (!ran_wmma &&
                hipblasGemmEx(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                              n_out, B, n_in,
                              &alpha,
                              st.w_f16, HIP_R_16F, n_in,
                              st.x_f16, HIP_R_16F, n_in,
                              &beta,
                              y + y_offset, HIP_R_32F, y_stride,
                              HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("nemochonk: hipblasGemmEx failed");
            }
        }
#else
        const int total_blks = n_out * (n_in >> 5);
        k_dequant_q8s_to_f16<<<(total_blks + 31) / 32, 256, 0, s>>>(W.q, W.d, st.w_f16, total_blks);
        if (cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N,
                         n_out, B, n_in,
                         &alpha,
                         st.w_f16, CUDA_R_16F, n_in,
                         st.x_f16, CUDA_R_16F, n_in,
                         &beta,
                         y + y_offset, CUDA_R_32F, y_stride,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("nemochonk: cublasGemmEx failed");
        }
#endif
        if (apply_relu2) {
            k_relu2_inplace<<<grid_256(B * n_out), 256, 0, s>>>(y + y_offset, B * n_out);
        }
        return;
    }
    k_q8_0_gemm<<<grid_gemm(n_out, B), 128, 0, s>>>(
        W.q, W.d, x, y, n_in, n_out, B, y_stride, y_offset, scale, add_to_y, apply_relu2);
}

void NcEngine::run_forward_decode_body(int c, bool long_ctx, bool need_logits) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;
    int ar_call = 0;

    if (peer_on_) {
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
    k_embd_init_streams_batch<<<dim3((unsigned) grid_256(N), 1), 256, 0, s>>>(
        model_.embd_dev_ptr(c), st.d_dec_args, st.streams);

    bool cur_ready  = false;
    bool pair_ready = false;
    bool head_ready = false;
    for (int l = 0; l < NL; ++l) {
        const NcLayerMeta& lm = arch.layers[l];
        const NcLayerW& lw = cw.L[l];

        if (lm.ffn_exp > 0) {
            if (!pair_ready) {
                k_hc_read_rmsnorm_q8_pair_decode<<<1, 512, 0, s>>>(
                    st.streams, lw.hc_attn_read, lw.attn_norm,
                    lw.hc_moe_read, lw.ffn_pre_exp_norm, arch.rms_eps,
                    st.cur, st.act_xq, st.act_xd,
                    st.shortcut, st.shortcut_xq, st.shortcut_xd);
            }
            pair_ready = false;
            cur_ready = false;
        } else {
            if (!cur_ready) {
                k_hc_read_rmsnorm_q8_decode<<<1, 512, 0, s>>>(
                    st.streams, lw.hc_attn_read, lw.attn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
            }
            pair_ready = false;
            cur_ready = false;
        }

        const bool has_ffn = (lm.ffn_dense > 0 || lm.ffn_exp > 0);
        auto emit_p2p_after_attn = [&]() {
            if (has_ffn) {
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                    lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                cur_ready = true;
            } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp == 0) {
                const NcLayerW& lw_n = cw.L[l + 1];
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                    lw_n.hc_attn_read, lw_n.attn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                cur_ready = true;
            } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp > 0) {
                const NcLayerW& lw_n = cw.L[l + 1];
                k_p2p_allreduce_f32_hc_write_rmsnorm_pair_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                    lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                    lw_n.hc_moe_read, lw_n.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
                    arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                pair_ready = true;
            } else if (l == NL - 1 && need_logits) {
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                    cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                head_ready = true;
            } else {
                k_p2p_allreduce_f32_hc_write_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd, c,
                    st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
            }
        };

        if (lm.is_attn) {
            const int ai = lm.attn_idx;
            if (!long_ctx) {
                NcQ8SegDesc<4, 2> desc{};
                desc.q[0] = lw.mqa_wq.q; desc.d[0] = lw.mqa_wq.d; desc.out[0] = st.mqa_q;     desc.end[0] = N_HEAD_CARD * HD;
                desc.q[1] = lw.mqa_wk.q; desc.d[1] = lw.mqa_wk.d; desc.out[1] = st.mqa_k;     desc.end[1] = desc.end[0] + HD;
                desc.q[2] = lw.mqa_wv.q; desc.d[2] = lw.mqa_wv.d; desc.out[2] = st.mqa_v;     desc.end[2] = desc.end[1] + HD;
                desc.q[3] = lw.idx_wk.q; desc.d[3] = lw.idx_wk.d; desc.out[3] = st.idx_k_raw; desc.end[3] = desc.end[2] + IDX_DIM;
                k_q8s_gemv_segs_sudot4<4, 2><<<(desc.end[3] + 15) / 16, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N);

                k_mqa_ln_store_kv_decode<<<1, 256, 0, s>>>(
                    st.mqa_k, st.mqa_v, st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b, arch.ln_eps,
                    st.k_cache[(size_t) ai], st.v_cache[(size_t) ai], st.k_idx_cache[(size_t) ai], st.d_dec_args + 1);

                k_mqa_split_kv_shared_decode<false><<<MQA_SPLIT_K, 256, 0, s>>>(
                    st.mqa_q, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                    nullptr, st.d_dec_args + 1, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
            } else {
                constexpr float IDX_W_SCALE = 0.04419417382415922f;
                NcQ8SegDesc<5, 2> desc{};
                desc.q[0] = lw.mqa_wq.q;   desc.d[0] = lw.mqa_wq.d;   desc.out[0] = st.mqa_q;     desc.end[0] = N_HEAD_CARD * HD;
                desc.q[1] = lw.mqa_wk.q;   desc.d[1] = lw.mqa_wk.d;   desc.out[1] = st.mqa_k;     desc.end[1] = desc.end[0] + HD;
                desc.q[2] = lw.mqa_wv.q;   desc.d[2] = lw.mqa_wv.d;   desc.out[2] = st.mqa_v;     desc.end[2] = desc.end[1] + HD;
                desc.q[3] = lw.idx_wk.q;   desc.d[3] = lw.idx_wk.d;   desc.out[3] = st.idx_k_raw; desc.end[3] = desc.end[2] + IDX_DIM;
                desc.q[4] = lw.idx_proj.q; desc.d[4] = lw.idx_proj.d; desc.out[4] = st.idx_w;     desc.end[4] = desc.end[3] + IDX_HEADS;
                k_q8s_gemv_segs_sudot4<5, 2><<<(desc.end[4] + 15) / 16, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N, IDX_W_SCALE);

                k_mqa_ln_store_kv_and_idx_q_ln_q8_decode<<<2, 512, 0, s>>>(
                    st.mqa_k, st.mqa_v, st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b,
                    st.k_cache[(size_t) ai], st.v_cache[(size_t) ai], st.k_idx_cache[(size_t) ai], st.d_dec_args + 1,
                    st.cur, lw.idx_q_norm, lw.idx_q_norm_b, arch.ln_eps, st.sh_xq, st.sh_xd,
                    st.idx_hist, st.idx_meta);
                gemm_q8s(st, lw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, 1, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false, true, false, st.sh_xq, st.sh_xd);

                k_indexer_scores_and_hist_decode<<<512, 128, 0, s>>>(
                    st.idx_q, st.idx_w, st.k_idx_cache[(size_t) ai], st.idx_scores, st.d_dec_args + 1, st.idx_hist);
                k_indexer_hist_thresh_decode<<<1, 1024, 0, s>>>(st.idx_hist, st.d_dec_args + 1, st.idx_meta);
                k_indexer_filter_decode<<<64, 256, 0, s>>>(
                    st.idx_scores, st.d_dec_args + 1, st.idx_meta, st.idx_topk, st.idx_cand_i, st.idx_cand_u);
                k_indexer_finish_decode<<<1, 1024, 0, s>>>(
                    st.idx_scores, st.d_dec_args + 1, st.idx_meta, st.idx_cand_i, st.idx_cand_u, st.idx_topk);

                k_mqa_split_kv_shared_decode<true><<<MQA_SPLIT_K, 256, 0, s>>>(
                    st.mqa_q, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                    st.idx_topk, st.d_dec_args + 1, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
            }
            k_mqa_combine_q8_decode<<<N_HEAD_CARD, 256, 0, s>>>(
                st.mqa_part_out, st.mqa_part_m, st.mqa_part_l, st.act_xq, st.act_xd);
            k_q8s_gemv_sudot4<1><<<(N + 7) / 8, 256, 0, s>>>(
                lw.mqa_wo.q, lw.mqa_wo.d, st.act_xq, st.act_xd, st.upd, N_HEAD_CARD * HD, N, 0, 1.0f, false, false);
            emit_p2p_after_attn();
        } else {
            constexpr int Q_SZ = GDP_H_CARD * GDP_D;
            constexpr int K_SZ = GDP_R * GDP_H_CARD * GDP_D;
            constexpr int V_SZ = GDP_R * GDP_H_CARD * GDP_V;
            NcQ8SegDesc<6, 2> desc{};
            desc.q[0] = lw.gdp_wq.q;    desc.d[0] = lw.gdp_wq.d;    desc.out[0] = st.gdp_qkv;               desc.end[0] = Q_SZ;
            desc.q[1] = lw.gdp_wk.q;    desc.d[1] = lw.gdp_wk.d;    desc.out[1] = st.gdp_qkv + Q_SZ;        desc.end[1] = desc.end[0] + K_SZ;
            desc.q[2] = lw.gdp_wv.q;    desc.d[2] = lw.gdp_wv.d;    desc.out[2] = st.gdp_qkv + Q_SZ + K_SZ; desc.end[2] = desc.end[1] + V_SZ;
            desc.q[3] = lw.gdp_wg.q;    desc.d[3] = lw.gdp_wg.d;    desc.out[3] = st.gdp_gate;              desc.end[3] = desc.end[2] + GDP_H_CARD * GDP_V;
            desc.q[4] = lw.gdp_alpha.q; desc.d[4] = lw.gdp_alpha.d; desc.out[4] = st.gdp_alpha;             desc.end[4] = desc.end[3] + GDP_H_CARD;
            desc.q[5] = lw.gdp_beta.q;  desc.d[5] = lw.gdp_beta.d;  desc.out[5] = st.gdp_beta;              desc.end[5] = desc.end[4] + GDP_R * GDP_H_CARD;
            k_q8s_gemv_segs_sudot4<6, 2><<<(desc.end[5] + 15) / 16, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N);

            const int gi = lm.gdp_idx;
            k_gdp_fused_decode<<<GDP_H_CARD, 512, 0, s>>>(
                st.gdp_conv_state[(size_t) gi], lw.gdp_conv1d, st.gdp_qkv,
                st.gdp_alpha, st.gdp_beta, lw.gdp_ssm_a, lw.gdp_dt_b, arch.ssm_decay_min,
                st.gdp_state[(size_t) gi], st.gdp_gate, lw.gdp_ssm_norm, arch.rms_eps,
                st.act_xq, st.act_xd);
            k_q8s_gemv_sudot4<2><<<(N + 15) / 16, 256, 0, s>>>(
                lw.gdp_wo.q, lw.gdp_wo.d, st.act_xq, st.act_xd, st.upd, GDP_H_CARD * GDP_V, N, 0, 1.0f, false, false);
            emit_p2p_after_attn();
        }

        if (lm.ffn_dense > 0) {
            cur_ready = false;
            k_q8s_gemv_q8_out_decode<true><<<FF_DENSE_CARD / 32, 256, 0, s>>>(
                lw.ffn_up.q, lw.ffn_up.d, st.act_xq, st.act_xd, N, st.sh_xq, st.sh_xd);
            k_q8s_gemv_sudot4<1><<<(N + 7) / 8, 256, 0, s>>>(
                lw.ffn_down.q, lw.ffn_down.d, st.sh_xq, st.sh_xd, st.upd, FF_DENSE_CARD, N, 0, 1.0f, false, false);
            if (l + 1 < NL && arch.layers[l + 1].ffn_exp == 0) {
                const NcLayerW& lw_n = cw.L[l + 1];
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                    lw_n.hc_attn_read, lw_n.attn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                cur_ready = true;
            } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp > 0) {
                const NcLayerW& lw_n = cw.L[l + 1];
                k_p2p_allreduce_f32_hc_write_rmsnorm_pair_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                    lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                    lw_n.hc_moe_read, lw_n.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
                    arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                pair_ready = true;
            } else if (l == NL - 1 && need_logits) {
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                    cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                head_ready = true;
            } else {
                k_p2p_allreduce_f32_hc_write_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd, c,
                    st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
            }
        } else if (lm.ffn_exp > 0) {
            cur_ready = false;
            int32_t* topk_id_ptr = st.d_step_topk + lm.moe_idx * TOPK;
            constexpr int PREP_BLKS = ((NEXP + 7) / 8) + (FF_SH_CARD / 32) + (MOE_LATENT / 32);
            k_moe_prep_3way_decode<<<PREP_BLKS, 256, 0, s>>>(
                lw.ffn_gate_inp, lw.exp_probs_b, st.shortcut, arch.router_bias_on_logits,
                st.router_lg, st.router_prob,
                lw.ffn_up_shexp.q, lw.ffn_up_shexp.d, st.act_xq, st.act_xd, st.sh_xq, st.sh_xd,
                lw.ffn_latent_down.q, lw.ffn_latent_down.d, st.shortcut_xq, st.shortcut_xd, st.moe_lat_xq, st.moe_lat_xd);

            k_router_topk_and_shexp_down_decode<<<1 + (N / 8), 256, 0, s>>>(
                st.router_lg, st.router_prob, arch.expert_norm, arch.expert_scale, topk_id_ptr, st.d_topk_w,
                lw.ffn_down_shexp.q, lw.ffn_down_shexp.d, st.sh_xq, st.sh_xd, st.upd);

            k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3((unsigned) (FF_EXP_CARD / 32), TOPK), 256, 0, s>>>(
                lw.d_ep_up, topk_id_ptr, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
            k_mxfp4_moe_down_q8_decode_parts<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), 5), 128, 0, s>>>(
                lw.d_ep_dn, topk_id_ptr, st.d_topk_w, st.moe_h_xq, st.moe_h_xd, st.moe_dn_part);

            k_p2p_allreduce_f32_moe_latent_q8_decode<<<1, 1024, 0, s>>>(
                st.upd, st.moe_dn_part, lw.ffn_routed_norm, arch.rms_eps, st.moe_lat_xq, st.moe_lat_xd, c,
                st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                AR_MAX, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);

            k_q8s_gemv_add_hc_write_decode<<<N / 16, 256, 0, s>>>(
                lw.ffn_latent_up.q, lw.ffn_latent_up.d, st.moe_lat_xq, st.moe_lat_xd,
                MOE_LATENT, st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd);
        }
    }

    if (need_logits) {
        if (!head_ready) {
            k_hc_read_rmsnorm_q8_decode<<<1, 512, 0, s>>>(
                st.streams, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
        }
        gemm_q8s(st, cw.output_w, st.cur, st.logits, N, VOCAB_CARD, 1, VOCAB_CARD, 0, 1.0f, false, false, true);
        ck(cudaMemcpyAsync(host_logits_ + (size_t) c * VOCAB_CARD, st.logits,
                           (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H");
    }
    if (arch.n_moe_layers > 0) {
        ck(cudaMemcpyAsync(st.h_step_topk, st.d_step_topk,
                           (size_t) arch.n_moe_layers * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "step_topk D2H");
    }
}

void NcEngine::run_forward_card(int c, const int32_t* tokens, int B, int pos0, bool need_logits) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;

    if (B == 1 && need_logits && peer_on_ && st.use_decode_graph) {
        const bool long_ctx = (pos0 + 1 > IDX_TOP_K);
        cudaGraphExec_t& gexec = long_ctx ? st.dec_graph_long : st.dec_graph_short;
        if (!gexec) {
            cudaGraph_t g = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "decode graph begin capture");
            try {
                run_forward_decode_body(c, long_ctx, true);
            } catch (...) {
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(s, &junk);
                if (junk) (void) cudaGraphDestroy(junk);
                throw;
            }
            ck(cudaStreamEndCapture(s, &g), "decode graph end capture");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != hipSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: hipGraphInstantiate failed");
            }
#else
            if (cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != cudaSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: cudaGraphInstantiate failed");
            }
#endif
            (void) cudaGraphDestroy(g);
            if (!bar_.wait(NCARD)) {
                throw std::runtime_error("nemochonk: peer aborted during decode graph capture");
            }
        }
        st.h_dec_args[0] = tokens[0];
        st.h_dec_args[1] = pos0;
        *st.h_ar_err     = 0;
        std::atomic_thread_fence(std::memory_order_release);
        ck(cudaGraphLaunch(gexec, s), "decode graph launch");
        ck(cudaStreamSynchronize(s), "decode graph sync");
        if (*st.h_ar_err != 0) {
            throw std::runtime_error("nemochonk: peer allreduce error bits=" + std::to_string(*st.h_ar_err));
        }
        if (arch.n_moe_layers > 0) {
            model_.finish_decode_step(c, st.h_step_topk, s);
        }
        return;
    }

    int ar_call = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_) {
        *st.h_ar_err = 0;
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
#endif

    // 1. Stage token IDs & embedding -> 3 HC streams [B, 3, N]
    std::memcpy(st.h_tokens, tokens, (size_t) B * sizeof(int32_t));
    ck(cudaMemcpyAsync(st.d_tokens, st.h_tokens, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, s), "tokens H2D");
    k_embd_init_streams_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(
        model_.embd_dev_ptr(c), st.d_tokens, st.streams);

    // 2. 40 Transformer/GDP+MoE blocks
    for (int l = 0; l < NL; ++l) {
        const NcLayerMeta& lm = arch.layers[l];
        const NcLayerW& lw = cw.L[l];

        // Read attention/GDP input + pre-attention MoE shortcut (before attn writes streams!)
        k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_attn_read, lw.attn_norm, arch.rms_eps, st.cur);
        if (lm.ffn_exp > 0) {
            k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, arch.rms_eps, st.shortcut);
        }

        // Attention or GDP branch
        if (lm.is_attn) {
            if (B == 1) {
                const int nb = N >> 5;
                k_quantize_q8_1_batch<<<dim3((unsigned) ((nb + 3) / 4), 1), 128, 0, s>>>(st.cur, st.act_xq, st.act_xd, N, nb);
                NcQ8SegDesc<4, 2> desc{};
                desc.q[0] = lw.mqa_wq.q; desc.d[0] = lw.mqa_wq.d; desc.out[0] = st.mqa_q;     desc.end[0] = N_HEAD_CARD * HD;
                desc.q[1] = lw.mqa_wk.q; desc.d[1] = lw.mqa_wk.d; desc.out[1] = st.mqa_k;     desc.end[1] = desc.end[0] + HD;
                desc.q[2] = lw.mqa_wv.q; desc.d[2] = lw.mqa_wv.d; desc.out[2] = st.mqa_v;     desc.end[2] = desc.end[1] + HD;
                desc.q[3] = lw.idx_wk.q; desc.d[3] = lw.idx_wk.d; desc.out[3] = st.idx_k_raw; desc.end[3] = desc.end[2] + IDX_DIM;
                const int grid = (desc.end[3] + 15) / 16;
                k_q8s_gemv_segs_sudot4<4, 2><<<grid, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N);
            } else {
                const bool f16 = (B >= 32);
                if (f16) k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.cur, st.x_f16, B * N);
                gemm_q8s(st, lw.mqa_wq, st.cur, st.mqa_q, N, N_HEAD_CARD * HD, B, N_HEAD_CARD * HD, 0, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.mqa_wk, st.cur, st.mqa_k, N, HD, B, HD, 0, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.mqa_wv, st.cur, st.mqa_v, N, HD, B, HD, 0, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.idx_wk, st.cur, st.idx_k_raw, N, IDX_DIM, B, IDX_DIM, 0, 1.0f, false, false, false, f16);
            }
            k_layernorm_affine_batch<<<B, 256, 0, s>>>(
                st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b, IDX_DIM, arch.ln_eps, st.idx_k);

            const int ai = lm.attn_idx;
            k_mqa_store_kv_batch<<<B, 256, 0, s>>>(
                st.mqa_k, st.mqa_v, st.idx_k,
                st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                st.k_idx_cache[(size_t) ai], pos0);

            if (pos0 + B <= IDX_TOP_K) {
                if (B == 1 && (pos0 + 1) >= 128) {
                    k_mqa_split_kv<<<dim3(N_HEAD_CARD, MQA_SPLIT_K), 32, 0, s>>>(
                        st.mqa_q, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                        nullptr, pos0 + 1, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
                    k_mqa_combine<<<N_HEAD_CARD, 256, 0, s>>>(
                        st.mqa_part_out, st.mqa_part_m, st.mqa_part_l, st.mqa_out);
                } else {
                    k_mqa_attn_shared<<<B, 256, 0, s>>>(
                        st.mqa_q, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                        nullptr, pos0, 0, st.mqa_out);
                }
            } else {
                // Zero-sync batched Lightning Indexer + GPU 4-pass Radix Top-2048 (sub-chunked <= 128 to bound idx_scores VRAM)
                k_layernorm_affine_batch<<<B, 256, 0, s>>>(
                    st.cur, lw.idx_q_norm, lw.idx_q_norm_b, N, arch.ln_eps, st.idx_q_in);
                gemm_q8s(st, lw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, B, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false);
                constexpr float IDX_W_SCALE = 0.04419417382415922f; // 1 / sqrt(4 * 128 = 512)
                gemm_q8s(st, lw.idx_proj, st.cur, st.idx_w, N, IDX_HEADS, B, IDX_HEADS, 0, IDX_W_SCALE, false, false, (B == 1), false);

                for (int t0 = 0; t0 < B; t0 += 128) {
                    const int sub = std::min(128, B - t0);
                    const int max_nkv = pos0 + t0 + sub;
                    bool ran_idx_wmma = false;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                    if (strata_wmma_gfx11_device()) {
                        k_indexer_scores_wmma_batch<<<dim3((unsigned) ((max_nkv + 31) / 32), (unsigned) ((sub + 63) / 64)), 256, 0, s>>>(
                            st.idx_q + (size_t) t0 * IDX_HEADS * IDX_DIM,
                            st.idx_w + (size_t) t0 * IDX_HEADS,
                            st.k_idx_cache[(size_t) ai], st.idx_scores, pos0 + t0, sub, max_nkv);
                        ran_idx_wmma = true;
                    }
#endif
                    if (!ran_idx_wmma) {
                        k_indexer_scores_batch<<<dim3((unsigned) grid_gemv(max_nkv), (unsigned) sub), 128, 0, s>>>(
                            st.idx_q + (size_t) t0 * IDX_HEADS * IDX_DIM,
                            st.idx_w + (size_t) t0 * IDX_HEADS,
                            st.k_idx_cache[(size_t) ai], st.idx_scores, pos0 + t0, max_nkv);
                    }
                    k_indexer_topk_batch<<<sub, 512, 0, s>>>(
                        st.idx_scores, pos0 + t0, max_nkv, st.idx_topk + (size_t) t0 * IDX_TOP_K);
                }

                if (B == 1) {
                    k_mqa_split_kv<<<dim3(N_HEAD_CARD, MQA_SPLIT_K), 32, 0, s>>>(
                        st.mqa_q, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                        st.idx_topk, IDX_TOP_K, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
                    k_mqa_combine<<<N_HEAD_CARD, 256, 0, s>>>(
                        st.mqa_part_out, st.mqa_part_m, st.mqa_part_l, st.mqa_out);
                } else {
                    k_mqa_attn_shared<<<B, 256, 0, s>>>(
                        st.mqa_q, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                        st.idx_topk, pos0, IDX_TOP_K, st.mqa_out);
                }
            }

            gemm_q8s(st, lw.mqa_wo, st.mqa_out, st.upd, N_HEAD_CARD * HD, N, B, N, 0, 1.0f, false, false);
        } else {
            // GDP recurrent layer
            constexpr int Q_SZ = GDP_H_CARD * GDP_D;
            constexpr int K_SZ = GDP_R * GDP_H_CARD * GDP_D;
            constexpr int V_SZ = GDP_R * GDP_H_CARD * GDP_V;
            if (B == 1) {
                const int nb = N >> 5;
                k_quantize_q8_1_batch<<<dim3((unsigned) ((nb + 3) / 4), 1), 128, 0, s>>>(st.cur, st.act_xq, st.act_xd, N, nb);
                NcQ8SegDesc<6, 2> desc{};
                desc.q[0] = lw.gdp_wq.q;    desc.d[0] = lw.gdp_wq.d;    desc.out[0] = st.gdp_qkv;               desc.end[0] = Q_SZ;
                desc.q[1] = lw.gdp_wk.q;    desc.d[1] = lw.gdp_wk.d;    desc.out[1] = st.gdp_qkv + Q_SZ;        desc.end[1] = desc.end[0] + K_SZ;
                desc.q[2] = lw.gdp_wv.q;    desc.d[2] = lw.gdp_wv.d;    desc.out[2] = st.gdp_qkv + Q_SZ + K_SZ; desc.end[2] = desc.end[1] + V_SZ;
                desc.q[3] = lw.gdp_wg.q;    desc.d[3] = lw.gdp_wg.d;    desc.out[3] = st.gdp_gate;              desc.end[3] = desc.end[2] + GDP_H_CARD * GDP_V;
                desc.q[4] = lw.gdp_alpha.q; desc.d[4] = lw.gdp_alpha.d; desc.out[4] = st.gdp_alpha;             desc.end[4] = desc.end[3] + GDP_H_CARD;
                desc.q[5] = lw.gdp_beta.q;  desc.d[5] = lw.gdp_beta.d;  desc.out[5] = st.gdp_beta;              desc.end[5] = desc.end[4] + GDP_R * GDP_H_CARD;
                const int grid = (desc.end[5] + 15) / 16;
                k_q8s_gemv_segs_sudot4<6, 2><<<grid, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N);
            } else {
                const bool f16 = (B >= 32);
                if (f16) k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.cur, st.x_f16, B * N);
                gemm_q8s(st, lw.gdp_wq, st.cur, st.gdp_qkv, N, Q_SZ, B, GDP_C_CARD, 0, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.gdp_wk, st.cur, st.gdp_qkv, N, K_SZ, B, GDP_C_CARD, Q_SZ, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.gdp_wv, st.cur, st.gdp_qkv, N, V_SZ, B, GDP_C_CARD, Q_SZ + K_SZ, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.gdp_alpha, st.cur, st.gdp_alpha, N, GDP_H_CARD, B, GDP_H_CARD, 0, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.gdp_beta, st.cur, st.gdp_beta, N, GDP_R * GDP_H_CARD, B, GDP_R * GDP_H_CARD, 0, 1.0f, false, false, false, f16);
                gemm_q8s(st, lw.gdp_wg, st.cur, st.gdp_gate, N, GDP_H_CARD * GDP_V, B, GDP_H_CARD * GDP_V, 0, 1.0f, false, false, false, f16);
            }

            const int gi = lm.gdp_idx;
            k_gdp_conv1d_silu_batch<<<grid_256(GDP_C_CARD), 256, 0, s>>>(
                st.gdp_conv_state[(size_t) gi], lw.gdp_conv1d, st.gdp_qkv, st.gdp_mixed, GDP_C_CARD, B);
            k_gdp_l2norm_batch<<<dim3((unsigned) (GDP_H_CARD * 4), (unsigned) B), 128, 0, s>>>(
                st.gdp_mixed, B);
            k_gdp_scan_wave32<<<dim3((unsigned) GDP_H_CARD, (unsigned) (GDP_V / 4)), 128, 0, s>>>(
                st.gdp_mixed, st.gdp_alpha, st.gdp_beta, lw.gdp_ssm_a, lw.gdp_dt_b,
                arch.ssm_decay_min, st.gdp_state[(size_t) gi], st.gdp_out, B);
            k_gdp_out_norm_silu_batch<<<dim3((unsigned) GDP_H_CARD, (unsigned) B), GDP_V, 0, s>>>(
                st.gdp_out, st.gdp_gate, lw.gdp_ssm_norm, arch.rms_eps);
            gemm_q8s(st, lw.gdp_wo, st.gdp_out, st.upd, GDP_H_CARD * GDP_V, N, B, N, 0, 1.0f, false, false);
        }

        // AllReduce #1 (attention/GDP output) + HC write
        allreduce_hc_write_card(c, lw.hc_attn_mix, lw.hc_attn_write, B, N, ar_call++);

        // FFN / MoE branch
        if (lm.ffn_dense > 0) {
            k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur);
            gemm_q8s(st, lw.ffn_up, st.cur, st.ffn_h, N, FF_DENSE_CARD, B, FF_DENSE_CARD, 0, 1.0f, false, true);
            gemm_q8s(st, lw.ffn_down, st.ffn_h, st.upd, FF_DENSE_CARD, N, B, N, 0, 1.0f, false, false);
            allreduce_hc_write_card(c, lw.hc_ffn_mix, lw.hc_ffn_write, B, N, ar_call++);
        } else if (lm.ffn_exp > 0) {
            constexpr int MOE_UPD_STRIDE = N + MOE_LATENT;
            k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur);

            int32_t* topk_id_ptr = (B == 1) ? (st.d_step_topk + lm.moe_idx * TOPK) : st.d_topk_id;
            bool sc_f16 = false;
            if (B >= 32) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.shortcut, st.x_f16, B * N);
                sc_f16 = true;
                k_f32_to_f16_batch<<<grid_256(NEXP * N), 256, 0, s>>>(lw.ffn_gate_inp, st.w_f16, NEXP * N);
                bool ok = false;
                if (B >= 64) {
                    ok = strata_pf_gemm_f16(
                        reinterpret_cast<const uint16_t*>(st.x_f16),
                        reinterpret_cast<const uint16_t*>(st.w_f16),
                        st.router_lg, B, NEXP, N, NEXP, 0.0f, s);
                }
                if (!ok) {
                    ok = strata_wmma_gemm_f16(
                        reinterpret_cast<const uint16_t*>(st.x_f16),
                        reinterpret_cast<const uint16_t*>(st.w_f16),
                        st.router_lg, B, NEXP, N, NEXP, 0.0f, s);
                }
                if (!ok) {
                    const float one = 1.0f, zero = 0.0f;
                    if (hipblasSgemm(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, NEXP, B, N, &one, lw.ffn_gate_inp, N, st.shortcut, N, &zero, st.router_lg, NEXP) != HIPBLAS_STATUS_SUCCESS) {
                        throw std::runtime_error("nemochonk: hipblasSgemm router failed");
                    }
                }
#else
                const float one = 1.0f, zero = 0.0f;
                if (cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, NEXP, B, N, &one, lw.ffn_gate_inp, N, st.shortcut, N, &zero, st.router_lg, NEXP) != CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("nemochonk: cublasSgemm router failed");
                }
#endif
            } else {
                k_f32_router_logits_batch<<<grid_gemm(NEXP, B), 128, 0, s>>>(
                    lw.ffn_gate_inp, st.shortcut, st.router_lg, N, NEXP, B);
            }
            k_router_topk_batch<<<B, 32, 0, s>>>(
                st.router_lg, lw.exp_probs_b, arch.router_bias_on_logits,
                arch.expert_norm, arch.expert_scale, topk_id_ptr, st.d_topk_w);

            gemm_q8s(st, lw.ffn_latent_down, st.shortcut, st.latent_in, N, MOE_LATENT, B, MOE_LATENT, 0, 1.0f, false, false, false, sc_f16);
            gemm_q8s(st, lw.ffn_up_shexp, st.cur, st.ffn_h, N, FF_SH_CARD, B, FF_SH_CARD, 0, 1.0f, false, true);
            gemm_q8s(st, lw.ffn_down_shexp, st.ffn_h, st.upd, FF_SH_CARD, N, B, MOE_UPD_STRIDE, 0, 1.0f, false, false);

            // Zero mid-layer ExpertCache syncs! Both VRAM & host-spill experts execute seamlessly via d_ep_up/d_ep_dn.
            if (B == 1) {
                k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), (unsigned) B), 128, 0, s>>>(
                    st.latent_in, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
                k_mxfp4_moe_up_relu2_q8_decode<<<dim3((unsigned) ((FF_EXP_CARD + 15) / 16), TOPK), 256, 0, s>>>(
                    lw.d_ep_up, topk_id_ptr, st.moe_lat_xq, st.moe_lat_xd, st.moe_h);
                k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_DN_NB + 3) / 4), TOPK), 128, 0, s>>>(
                    st.moe_h, st.moe_h_xq, st.moe_h_xd, FF_EXP_CARD, EXP_DN_NB);
                k_mxfp4_moe_down_q8_decode_parts<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), 5), 128, 0, s>>>(
                    lw.d_ep_dn, topk_id_ptr, st.d_topk_w, st.moe_h_xq, st.moe_h_xd, st.moe_dn_part);
                k_mxfp4_moe_down_reduce<<<(MOE_LATENT + 255) / 256, 256, 0, s>>>(
                    st.moe_dn_part, st.upd, MOE_UPD_STRIDE);
            } else {
                k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), (unsigned) B), 128, 0, s>>>(
                    st.latent_in, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
                k_moe_group_tokens<<<1, NEXP, 0, s>>>(
                    topk_id_ptr, st.d_topk_w, B * TOPK,
                    st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                    st.moe_grp_tk, st.moe_grp_w);
                k_mxfp4_moe_up_grouped<<<dim3((unsigned) ((FF_EXP_CARD + 7) / 8), NEXP), 128, 0, s>>>(
                    lw.d_ep_up, st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                    st.moe_grp_tk, st.moe_lat_xq, st.moe_lat_xd, st.moe_h);
                k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_DN_NB + 3) / 4), (unsigned) (B * TOPK)), 128, 0, s>>>(
                    st.moe_h, st.moe_h_xq, st.moe_h_xd, FF_EXP_CARD, EXP_DN_NB);
                k_zero_moe_upd<<<dim3((unsigned) ((MOE_LATENT + 255) / 256), (unsigned) B), 256, 0, s>>>(
                    st.upd, MOE_UPD_STRIDE);
                k_mxfp4_moe_down_grouped<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), NEXP), 128, 0, s>>>(
                    lw.d_ep_dn, st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                    st.moe_grp_tk, st.moe_grp_w, st.moe_h_xq, st.moe_h_xd, st.upd, MOE_UPD_STRIDE);
            }

            // Combined AllReduce #2: reduces BOTH shared[0..N-1] and latent_out[N..N+MOE_LATENT-1]
            allreduce_card(c, st.upd, B * MOE_UPD_STRIDE, ar_call++);

            k_rmsnorm_batch<<<B, 256, 0, s>>>(st.upd, MOE_UPD_STRIDE, N, lw.ffn_routed_norm, MOE_LATENT, arch.rms_eps, st.latent_n);
            gemm_q8s(st, lw.ffn_latent_up, st.latent_n, st.upd, MOE_LATENT, N, B, MOE_UPD_STRIDE, 0, 1.0f, true, false);
            k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(
                st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd, MOE_UPD_STRIDE);
        }
    }

    // 3. Final head + vocabulary-split LM head (only for last token t = B - 1 when logits needed)
    if (need_logits) {
        const float* last_stream = st.streams + (size_t) (B - 1) * (HC * N);
        k_hc_read_rmsnorm_batch<<<1, 256, 0, s>>>(last_stream, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur);
        gemm_q8s(st, cw.output_w, st.cur, st.logits, N, VOCAB_CARD, 1, VOCAB_CARD, 0, 1.0f, false, false);
        ck(cudaMemcpyAsync(host_logits_ + (size_t) c * VOCAB_CARD, st.logits,
                           (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H");
    }
    if (B == 1 && arch.n_moe_layers > 0) {
        ck(cudaMemcpyAsync(st.h_step_topk, st.d_step_topk,
                           (size_t) arch.n_moe_layers * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "step_topk D2H");
    }
    ck(cudaGetLastError(), "forward launch");
    ck(cudaStreamSynchronize(s), "forward sync");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_ && *st.h_ar_err != 0) {
        throw std::runtime_error("nemochonk: peer allreduce error bits=" + std::to_string(*st.h_ar_err));
    }
#endif

    // End-of-decode-step asynchronous Swap-Pool promotion (zero mid-layer syncs!)
    if (B == 1 && arch.n_moe_layers > 0) {
        model_.finish_decode_step(c, st.h_step_topk, s);
    }
}

void NcEngine::reset() {
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    dispatch_cmd(Cmd::Reset);
    if (worker_err_) std::rethrow_exception(worker_err_);
    pos_ = 0;
    dirty_state_ = false;
    history_.clear();
}

const float* NcEngine::forward_batch(const int* token_ids, int B, bool compute_logits_last) {
    if (B <= 0 || B > PREFILL_MAX_B) {
        throw std::runtime_error("nemochonk: invalid batch size " + std::to_string(B));
    }
    if (pos_ + B > max_ctx_) {
        throw std::runtime_error("nemochonk: context length exceeded max_context=" + std::to_string(max_ctx_));
    }
    for (int i = 0; i < B; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= VOCAB) {
            throw std::runtime_error("nemochonk: token id out of range: " + std::to_string(token_ids[i]));
        }
        cur_tokens_[i] = token_ids[i];
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    cur_batch_       = B;
    cur_pos_         = pos_;
    cur_need_logits_ = compute_logits_last;
    dispatch_cmd(Cmd::Forward);
    if (worker_err_) {
        dirty_state_ = true;
        pos_ = 0;
        history_.clear();
        std::rethrow_exception(worker_err_);
    }
    for (int i = 0; i < B; ++i) history_.push_back(token_ids[i]);
    pos_ += B;
    return compute_logits_last ? host_logits_ : nullptr;
}

const float* NcEngine::forward_one(int token_id, bool compute_logits) {
    return forward_batch(&token_id, 1, compute_logits);
}

int NcEngine::eval_prompt(const std::vector<int>& tokens,
                          const std::atomic<bool>& cancel_flag,
                          const std::function<void(int, int)>& on_progress,
                          int* out_processed) {
    if ((int) tokens.size() > max_ctx_) {
        throw std::runtime_error("nemochonk: prompt length " + std::to_string(tokens.size()) +
                                 " exceeds max_context=" + std::to_string(max_ctx_));
    }
    int reused = 0;
    if (!dirty_state_ && !history_.empty() && history_.size() < tokens.size()) {
        bool match = true;
        for (size_t i = 0; i < history_.size(); ++i) {
            if (history_[i] != tokens[i]) { match = false; break; }
        }
        if (match) reused = (int) history_.size();
    }
    if (reused == 0) {
        reset();
    }

    const int total = (int) tokens.size();
    int done = reused;
    for (int i = reused; i < total; ) {
        if (cancel_flag.load(std::memory_order_acquire)) break;
        const int B = std::min(prefill_chunk_, total - i);
        const bool last = (i + B == total);
        forward_batch(tokens.data() + i, B, last);
        i += B;
        done = i;
        if (on_progress) {
            on_progress(done, total);
        }
    }
    if (out_processed) *out_processed = done;
    return reused;
}

int NcEngine::sample(const SampleParams& sp, const std::vector<int>& history, std::mt19937_64& rng) const {
    const bool has_pen = (sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) && !history.empty();

    // Zero-allocation fast path for greedy decoding without penalties
    if (sp.temperature <= 0.0f && !has_pen) {
        int best = -1;
        float best_v = -INFINITY;
        for (int i = 0; i < VOCAB; ++i) {
            const float v = host_logits_[i];
            if (std::isfinite(v) && (best < 0 || v > best_v)) {
                best_v = v;
                best = i;
            }
        }
        return (best >= 0) ? best : 0;
    }

    sample_buf_.resize(VOCAB);
    std::memcpy(sample_buf_.data(), host_logits_, (size_t) VOCAB * sizeof(float));
    float* lg = sample_buf_.data();

    if (has_pen) {
        const int n = (int) history.size();
        const int start = std::max(0, n - std::max(1, sp.repeat_last_n));
        std::vector<int> seen;
        seen.reserve((size_t) (n - start));
        for (int i = start; i < n; ++i) seen.push_back(history[(size_t) i]);
        std::sort(seen.begin(), seen.end());
        for (size_t i = 0; i < seen.size(); ) {
            const int tok = seen[i];
            size_t j = i + 1;
            while (j < seen.size() && seen[j] == tok) ++j;
            const int cnt = (int) (j - i);
            i = j;
            if (tok < 0 || tok >= VOCAB) continue;
            float& v = lg[tok];
            if (!std::isfinite(v)) continue;
            if (sp.repeat_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
            v -= sp.presence_penalty + sp.frequency_penalty * (float) cnt;
        }
    }

    if (sp.temperature <= 0.0f) {
        int best = -1;
        float best_v = -INFINITY;
        for (int i = 0; i < VOCAB; ++i) {
            const float v = lg[i];
            if (std::isfinite(v) && (best < 0 || v > best_v)) {
                best_v = v;
                best = i;
            }
        }
        return (best >= 0) ? best : 0;
    }

    const float inv_t = 1.0f / sp.temperature;
    float max_l = -INFINITY;
    int best_finite = -1;
    for (int i = 0; i < VOCAB; ++i) {
        if (std::isfinite(lg[i])) {
            lg[i] *= inv_t;
            if (best_finite < 0 || lg[i] > max_l) {
                max_l = lg[i];
                best_finite = i;
            }
        }
    }
    if (best_finite < 0) return 0;

    std::vector<std::pair<float, int>> cand;
    cand.reserve(1024);
    const float min_p_thresh = (sp.min_p > 0.0f) ? (max_l + std::log(sp.min_p)) : -INFINITY;
    for (int i = 0; i < VOCAB; ++i) {
        if (std::isfinite(lg[i]) && lg[i] >= min_p_thresh) {
            cand.emplace_back(lg[i], i);
        }
    }
    if (cand.empty()) return best_finite;

    if (sp.top_k > 0 && (int) cand.size() > sp.top_k) {
        std::nth_element(cand.begin(), cand.begin() + sp.top_k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize((size_t) sp.top_k);
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    double sum_p = 0.0;
    for (auto& kv : cand) {
        kv.first = (float) std::exp((double) kv.first - (double) max_l);
        sum_p += kv.first;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        const double cutoff = sp.top_p * sum_p;
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cum += cand[keep].first;
            if (cum >= cutoff) { ++keep; break; }
        }
        cand.resize(std::max<size_t>(1, keep));
        sum_p = cum;
    }

    std::uniform_real_distribution<double> dist(0.0, sum_p);
    double r = dist(rng);
    for (const auto& kv : cand) {
        r -= kv.first;
        if (r <= 0.0) return kv.second;
    }
    return cand.back().second;
}

std::vector<VramCardInfo> NcEngine::vram_info() const {
    std::vector<VramCardInfo> out(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        out[(size_t) c].dev = model_.card(c).dev;
        (void) cudaSetDevice(model_.card(c).dev);
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
            out[(size_t) c].free_b  = f;
            out[(size_t) c].total_b = t;
            out[(size_t) c].used_b  = (t > f) ? (t - f) : 0;
        }
        const auto& ec = model_.card(c).ecache;
        out[(size_t) c].ec_hits          = ec.hits.load(std::memory_order_relaxed);
        out[(size_t) c].ec_miss          = ec.misses.load(std::memory_order_relaxed);
        out[(size_t) c].ec_swaps         = ec.swaps.load(std::memory_order_relaxed);
        out[(size_t) c].ec_vram_slots    = ec.n_vram_slots;
        out[(size_t) c].ec_total_experts = ec.total_experts;
        out[(size_t) c].static_vram_b    = model_.card(c).static_vram_bytes;
    }
    return out;
}

}  // namespace fnx::nc
