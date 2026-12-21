// Dual-GPU tensor-parallel execution engine for Muse-Glimmer-1.5-30B (+ DFlash-2 speculative decoding).
// Zero peer-to-peer GPU APIs: all cross-card reductions use page-locked host FP16 staging.
#include "gl_engine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "gl_kernels.cuh"

namespace fnx::gl {

namespace {

inline void gl_ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("strata-split-glimmer: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

inline int kv_cap_for_layer(const GlArch& a, int l, int max_ctx) {
    return a.sw_pattern[l] ? swa_ring_cap(max_ctx, a.sliding_window) : max_ctx;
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

}  // namespace

struct GlEngine::CardState {
    int dev = 0;
    cudaStream_t stream = nullptr;

    // Target KV cache: 39 sliding layers (always FP16, ring cap swa_ring_cap)
    // + 13 full layers (FP16 when KvMode::Fp16, or Q8+fp16 scales when KvMode::Q8Full)
    __half* cache_k[NL]    = {};
    __half* cache_v[NL]    = {};
    int8_t* cache_k_q8[NL] = {};
    __half* cache_k_s[NL]  = {};
    int8_t* cache_v_q8[NL] = {};
    __half* cache_v_s[NL]  = {};
    void*   kv_pool        = nullptr;
    size_t  kv_pool_b      = 0;

    // DFlash-2 KV cache: 5 sliding layers (ring cap DF_SW_WIN=2048, DF_N_KV_CARD=4)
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
    __half*     ar_f16      = nullptr;  // [PREFILL_MAX_B, N]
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
    float*              gqa_split  = nullptr; // [MAX_VERIFY_B * max(N_HEAD_CARD, DF_N_HEAD_CARD) * GQA_MAX_SPLITS * 130]
    kernels::DraftCand* d_argmax   = nullptr; // [MAX_VERIFY_B]
    kernels::DraftCand* d_df_topk  = nullptr; // [DF_DRAFT_K * DF_SEL_TOPK]
    int32_t*            d_df_ids   = nullptr; // [DF_BLOCK_SIZE]
};

GlEngine::GlEngine(GlModel& model, int max_ctx, KvMode kv_mode)
    : model_(model), max_ctx_(std::max(max_ctx, 256)), kv_mode_(kv_mode) {
    try {
    for (int c = 0; c < NCARD; ++c) {
        gl_ck(cudaHostAlloc(&ar_in_f16_[c], (size_t) AR_MAX_ELEMS * sizeof(uint16_t), cudaHostAllocDefault),
              "cudaHostAlloc(ar_in_f16)");
        gl_ck(cudaHostAlloc(&ar_in_f32_[c], (size_t) AR_F32_THRESHOLD * sizeof(float), cudaHostAllocDefault),
              "cudaHostAlloc(ar_in_f32)");
    }
    gl_ck(cudaHostAlloc(&ar_out_f16_, (size_t) AR_MAX_ELEMS * sizeof(uint16_t), cudaHostAllocDefault),
          "cudaHostAlloc(ar_out_f16)");
    gl_ck(cudaHostAlloc(&ar_out_f32_, (size_t) AR_F32_THRESHOLD * sizeof(float), cudaHostAllocDefault),
          "cudaHostAlloc(ar_out_f32)");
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

        size_t kv_off = 0;
        auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        size_t k_offs[NL]{}, v_offs[NL]{}, ks_offs[NL]{}, vs_offs[NL]{};
        for (int l = 0; l < NL; ++l) {
            const int cap = kv_cap_for_layer(arch, l, max_ctx_);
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
            const int dcap = df_ring_cap(max_ctx_, model_.df_arch().sliding_window);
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
        const size_t o_arf16    = alloc_off((size_t) PREFILL_MAX_B * N * sizeof(__half));
        const size_t o_q8       = alloc_off((size_t) PREFILL_MAX_B * (max_q8_in / 32) * sizeof(block_q8_1));
        const int    max_heads  = std::max(N_HEAD_CARD, DF_N_HEAD_CARD);
        const size_t o_gqasplit = alloc_off((size_t) PREFILL_MAX_B * max_heads * kernels::GQA_MAX_SPLITS * 130 * sizeof(float));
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

        std::fprintf(stderr, "[glimmer] card %d: kv=%.1f MiB (%s), df_kv=%.1f MiB, ws=%.1f MiB\n",
                     c, s.kv_pool_b / 1048576.0,
                     (kv_mode_ == KvMode::Q8Full ? "hybrid-q8" : "fp16"),
                     s.df_kv_pool_b / 1048576.0, s.ws_pool_b / 1048576.0);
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
    bool any_worker = false;
    for (int c = 0; c < NCARD; ++c) {
        if (workers_[c].joinable()) any_worker = true;
    }
    if (any_worker) {
        job_kind_ = JobKind::Quit;
        job_start_bar_.abort();
        ar_bar_.abort();
        job_done_bar_.abort();
        for (int c = 0; c < NCARD; ++c) {
            if (workers_[c].joinable()) workers_[c].join();
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        if (cs_[c]) {
            cudaSetDevice(cs_[c]->dev);
            if (cs_[c]->stream)     { cudaStreamDestroy(cs_[c]->stream); cs_[c]->stream = nullptr; }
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

GlEngine::~GlEngine() {
    job_kind_ = JobKind::Quit;
    job_start_bar_.wait(NCARD + 1);
    for (int c = 0; c < NCARD; ++c) {
        if (workers_[c].joinable()) workers_[c].join();
    }
    cleanup();
}

void GlEngine::reset() {
    pos_ = 0;
    df_pos_ = 0;
    furthest_pos_ = 0;
    df_furthest_pos_ = 0;
    history_.clear();
}

void GlEngine::worker_loop(int c) {
    cudaSetDevice(cs_[c]->dev);
    while (true) {
        if (!job_start_bar_.wait(NCARD + 1)) break;
        if (job_kind_ == JobKind::Quit) break;
        try {
            if (job_kind_ == JobKind::TargetForward) {
                run_target_forward(c);
            } else if (job_kind_ == JobKind::DraftIngestTaps) {
                run_draft_ingest_taps(c);
            } else if (job_kind_ == JobKind::DraftPropose) {
                run_draft_propose(c);
            }
        } catch (...) {
            if (!worker_has_err_.exchange(true)) {
                worker_err_ = std::current_exception();
            }
            ar_bar_.abort();
        }
        job_done_bar_.wait(NCARD + 1);
    }
}

void GlEngine::dispatch_job(JobKind kind) {
    worker_has_err_.store(false, std::memory_order_relaxed);
    worker_err_ = nullptr;
    ar_bar_.reset_abort();
    job_kind_ = kind;
    job_start_bar_.wait(NCARD + 1);
    job_done_bar_.wait(NCARD + 1);
    if (worker_has_err_.load(std::memory_order_acquire) && worker_err_) {
        std::rethrow_exception(worker_err_);
    }
}

// Zero-peer host-pinned dual-path AllReduce:
//   - Direct FP32 when n_elems <= AR_F32_THRESHOLD (decode B=1..2: skips 2 GPU conv kernels & FP16 loss)
//   - Vectorized FP16 when n_elems > AR_F32_THRESHOLD (prefill/verify: halves PCIe traffic)
void GlEngine::allreduce_f16(int c, float* d_buf, int n_elems) {
    auto& s = *cs_[c];
    if (n_elems <= AR_F32_THRESHOLD) {
        gl_ck(cudaMemcpyAsync(ar_in_f32_[c], d_buf, (size_t) n_elems * sizeof(float),
                              cudaMemcpyDeviceToHost, s.stream), "ar32 D2H");
        gl_ck(cudaStreamSynchronize(s.stream), "ar32 sync D2H");

        if (!ar_bar_.wait(NCARD)) return;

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

        if (!ar_bar_.wait(NCARD)) return;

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

    if (!ar_bar_.wait(NCARD)) return;

    const int chunk = (n_elems + NCARD - 1) / NCARD;
    const int i0 = c * chunk;
    const int i1 = std::min(n_elems, i0 + chunk);
    for (int i = i0; i < i1; ++i) {
        float sum = 0.0f;
        for (int k = 0; k < NCARD; ++k) sum += fp16_to_f32(ar_in_f16_[k][i]);
        ar_out_f16_[i] = f32_to_fp16(sum);
    }

    if (!ar_bar_.wait(NCARD)) return;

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
    const float attn_scale = 1.0f / std::sqrt((float) HD);

    const float* q8_src = nullptr;
    int q8_rows = 0, q8_cols = 0;
    auto quant_x = [&](const float* x, int rows, int cols) {
        const int n_blks = rows * (cols >> 5);
        kernels::k_quantize_q8_1<<<(n_blks + 7) / 8, 256, 0, s.stream>>>(x, s.q8_1, rows, cols);
        q8_src = x; q8_rows = rows; q8_cols = cols;
    };
    auto project = [&](const GlMatrix& m, const float* x, float* out, int rows, bool reuse_q8) {
        if (!reuse_q8) q8_src = nullptr;
        if (is_qdot_type(m.ggml_type)) {
            const bool can_reuse = reuse_q8 && (q8_src == x && q8_rows == rows && q8_cols == m.n_in);
            if (!can_reuse) quant_x(x, rows, m.n_in);
        }
        kernels::launch_gemm(m.d_ptr, m.ggml_type, x, s.q8_1, out, m.n_out, m.n_in, rows, s.stream);
    };

    gl_ck(cudaMemcpyAsync(s.res, host_emb_, (size_t) T * N * sizeof(float),
                          cudaMemcpyHostToDevice, s.stream), "emb H2D");
    kernels::k_rmsnorm<<<T, 256, 0, s.stream>>>(s.res, cw.layers[0].attn_norm, s.x_norm, N, arch.rms_eps);

    int tap_idx = 0;
    for (int l = 0; l < NL; ++l) {
        const auto& lw = cw.layers[l];
        const bool is_sw  = (arch.sw_pattern[l] != 0);
        const int  kv_cap = kv_cap_for_layer(arch, l, max_ctx_);
        const int  sw_win = is_sw ? arch.sliding_window : 0;

        project(lw.wq,    s.x_norm, s.q,         T, false);
        project(lw.wk,    s.x_norm, s.k,         T, true);
        project(lw.wv,    s.x_norm, s.v,         T, true);
        project(lw.wgate, s.x_norm, s.attn_gate, T, true);

        const bool use_q8 = (kv_mode_ == KvMode::Q8Full && !is_sw);
        const int approx_kv = sw_win > 0 ? std::min(pos0 + T, sw_win) : (pos0 + T);
        const int n_splits  = kernels::choose_gqa_splits(approx_kv, T, N_HEAD_CARD);

        if (use_q8) {
            kernels::k_qk_norm_nope_kv_q8<<<dim3(N_HEAD_CARD + N_KV_CARD, T), HD, 0, s.stream>>>(
                s.q, s.k, s.v, lw.q_norm, lw.k_norm,
                s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l],
                pos0, kv_cap, N_HEAD_CARD, N_KV_CARD, arch.rms_eps);
            kernels::k_gqa_attention_q8_w32<<<dim3(N_HEAD_CARD, T, n_splits), 32, 0, s.stream>>>(
                s.q, s.cache_k_q8[l], s.cache_k_s[l], s.cache_v_q8[l], s.cache_v_s[l],
                s.attn_out, s.gqa_split, pos0, pos0 + T,
                N_HEAD_CARD, N_KV_CARD, kv_cap, true, attn_scale, n_splits);
        } else {
            kernels::k_qk_norm_rope_kv<<<dim3(N_HEAD_CARD + N_KV_CARD, T), HD / 2, 0, s.stream>>>(
                s.q, s.k, s.v, lw.q_norm, lw.k_norm,
                s.cache_k[l], s.cache_v[l], pos0, kv_cap,
                N_HEAD_CARD, N_KV_CARD, HD, arch.rms_eps, arch.rope_base,
                is_sw, true);
            kernels::k_gqa_attention_fp16_w32<<<dim3(N_HEAD_CARD, T, n_splits), 32, 0, s.stream>>>(
                s.q, s.cache_k[l], s.cache_v[l], s.attn_out, s.gqa_split,
                pos0, pos0 + T, N_HEAD_CARD, N_KV_CARD, sw_win, kv_cap,
                true, attn_scale, n_splits);
        }
        if (n_splits > 1) {
            kernels::k_gqa_split_reduce<<<dim3(N_HEAD_CARD, T), HD, 0, s.stream>>>(
                s.gqa_split, s.attn_out, N_HEAD_CARD, n_splits);
        }

        const int gate_v4 = (T * Q_DIM_CARD + 3) >> 2;
        kernels::k_attn_gate<<<(gate_v4 + 255) / 256, 256, 0, s.stream>>>(
            s.attn_out, s.attn_gate, T * Q_DIM_CARD);
        project(lw.wo, s.attn_out, s.branch, T, false);
        allreduce_f16(c, s.branch, T * N);

        kernels::k_residual_post_rmsnorm<<<T, 256, 0, s.stream>>>(
            s.res, s.branch, lw.post_attn_norm, lw.ffn_norm, s.x_norm, N, POST_NORM_EPS, arch.rms_eps);

        project(lw.wffn_gate, s.x_norm, s.ffn_g, T, false);
        project(lw.wffn_up,   s.x_norm, s.ffn_u, T, true);
        kernels::k_swiglu<<<(((T * FF_CARD + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, T * FF_CARD);
        project(lw.wffn_down, s.ffn_g, s.branch, T, false);
        allreduce_f16(c, s.branch, T * N);

        const float* next_w = (l + 1 < NL) ? cw.layers[l + 1].attn_norm : cw.output_norm;
        kernels::k_residual_post_rmsnorm<<<T, 256, 0, s.stream>>>(
            s.res, s.branch, lw.post_ffw_norm, next_w, s.x_norm, N, POST_NORM_EPS, arch.rms_eps);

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
        project(cw.output_weight, logit_x, s.logits, logit_rows, false);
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
    gl_ck(cudaStreamSynchronize(s.stream), "target sync");
}

void GlEngine::run_draft_ingest_taps(int c) {
    auto& s = *cs_[c];
    const auto& cw = model_.card(c);
    const auto& df = model_.df_arch();
    const int T       = job_B_;
    const int df_pos  = job_pos0_;
    const int tap_off = job_tap_off_;
    const int dcap    = df_ring_cap(max_ctx_, df.sliding_window);
    const float* tap_base = s.taps + (size_t) tap_off * DF_TAP_DIM;
    const float* fc_x_f32 = nullptr;
    if (is_qdot_type(cw.df_fc.ggml_type)) {
        const int n_blks = T * (DF_TAP_CARD >> 5);
        kernels::k_quantize_q8_1_strided<<<(n_blks + 7) / 8, 256, 0, s.stream>>>(
            tap_base, s.q8_1, T, DF_TAP_CARD, DF_TAP_DIM, c * DF_TAP_CARD);
    } else {
        const int total = T * DF_TAP_CARD;
        kernels::k_pack_slice_f32<<<(total + 255) / 256, 256, 0, s.stream>>>(
            tap_base, s.df_tap_slice, T, DF_TAP_CARD, DF_TAP_DIM, c * DF_TAP_CARD);
        fc_x_f32 = s.df_tap_slice;
    }
    kernels::launch_gemm(cw.df_fc.d_ptr, cw.df_fc.ggml_type, fc_x_f32, s.q8_1,
                         s.df_ctx, DF_N, DF_TAP_CARD, T, s.stream);
    allreduce_f16(c, s.df_ctx, T * DF_N);

    kernels::k_rmsnorm<<<T, 256, 0, s.stream>>>(s.df_ctx, cw.df_enc_norm, s.df_ctx, DF_N, df.rms_eps);

    const int nb_n = DF_N >> 5;
    kernels::k_quantize_q8_1<<<(T * nb_n + 7) / 8, 256, 0, s.stream>>>(s.df_ctx, s.q8_1, T, DF_N);
    for (int l = 0; l < DF_NL; ++l) {
        const auto& dl = cw.df_layers[l];
        kernels::launch_gemm(dl.wk.d_ptr, dl.wk.ggml_type, s.df_ctx, s.q8_1, s.k, DF_KV_DIM_CARD, DF_N, T, s.stream);
        kernels::launch_gemm(dl.wv.d_ptr, dl.wv.ggml_type, s.df_ctx, s.q8_1, s.v, DF_KV_DIM_CARD, DF_N, T, s.stream);
        kernels::k_qk_norm_rope_kv<<<dim3(DF_N_KV_CARD, T), DF_HD / 2, 0, s.stream>>>(
            nullptr, s.k, s.v, dl.q_norm, dl.k_norm,
            s.df_cache_k[l], s.df_cache_v[l], df_pos, dcap,
            DF_N_HEAD_CARD, DF_N_KV_CARD, DF_HD, df.rms_eps, df.rope_base,
            true, false);
    }
    gl_ck(cudaStreamSynchronize(s.stream), "df ingest sync");
}

void GlEngine::run_draft_propose(int c) {
    auto& s = *cs_[c];
    const auto& cw = model_.card(c);
    const auto& df = model_.df_arch();
    const int M      = DF_BLOCK_SIZE;
    const int H      = DF_N;
    const int df_pos = job_pos0_;
    const int dcap   = df_ring_cap(max_ctx_, df.sliding_window);
    const float attn_scale = 1.0f / std::sqrt((float) DF_HD);

    const float* q8_src = nullptr;
    int q8_rows = 0, q8_cols = 0;
    auto quant_x = [&](const float* x, int rows, int cols) {
        const int n_blks = rows * (cols >> 5);
        kernels::k_quantize_q8_1<<<(n_blks + 7) / 8, 256, 0, s.stream>>>(x, s.q8_1, rows, cols);
        q8_src = x; q8_rows = rows; q8_cols = cols;
    };
    auto project = [&](const GlMatrix& m, const float* x, float* out, int rows, bool reuse_q8) {
        if (!reuse_q8) q8_src = nullptr;
        if (is_qdot_type(m.ggml_type)) {
            const bool can_reuse = reuse_q8 && (q8_src == x && q8_rows == rows && q8_cols == m.n_in);
            if (!can_reuse) quant_x(x, rows, m.n_in);
        }
        kernels::launch_gemm(m.d_ptr, m.ggml_type, x, s.q8_1, out, m.n_out, m.n_in, rows, s.stream);
    };

    gl_ck(cudaMemcpyAsync(s.df_x, host_emb_, (size_t) H * sizeof(float),
                          cudaMemcpyHostToDevice, s.stream), "df anchor H2D");
    kernels::k_fill_mask_rows<<<(H + 255) / 256, 256, 0, s.stream>>>(s.df_x, cw.df_mask_emb, M, H);

    const dim3 conv_grid((H + 255) / 256, M);
    for (int l = 0; l < DF_NL; ++l) {
        const auto& dl = cw.df_layers[l];

        kernels::k_rmsnorm<<<M, 256, 0, s.stream>>>(s.df_x, dl.attn_norm, s.df_norm, H, df.rms_eps);
        project(dl.attn_conv_proj, s.df_norm, s.df_delta, M, false);
        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.df_norm, s.df_delta, dl.attn_conv_base, s.df_prep, M, H, 0);

        project(dl.wq, s.df_prep, s.q, M, false);
        project(dl.wk, s.df_prep, s.k, M, true);
        project(dl.wv, s.df_prep, s.v, M, true);

        kernels::k_qk_norm_rope_kv<<<dim3(DF_N_HEAD_CARD + DF_N_KV_CARD, M), DF_HD / 2, 0, s.stream>>>(
            s.q, s.k, s.v, dl.q_norm, dl.k_norm,
            s.df_cache_k[l], s.df_cache_v[l], df_pos, dcap,
            DF_N_HEAD_CARD, DF_N_KV_CARD, DF_HD, df.rms_eps, df.rope_base,
            true, false);

        const int df_approx_kv = std::min(df_pos + M, df.sliding_window);
        const int df_splits    = kernels::choose_gqa_splits(df_approx_kv, M, DF_N_HEAD_CARD);
        kernels::k_gqa_attention_fp16_w32<<<dim3(DF_N_HEAD_CARD, M, df_splits), 32, 0, s.stream>>>(
            s.q, s.df_cache_k[l], s.df_cache_v[l], s.attn_out, s.gqa_split,
            df_pos, df_pos + M, DF_N_HEAD_CARD, DF_N_KV_CARD,
            df.sliding_window, dcap, false, attn_scale, df_splits);
        if (df_splits > 1) {
            kernels::k_gqa_split_reduce<<<dim3(DF_N_HEAD_CARD, M), DF_HD, 0, s.stream>>>(
                s.gqa_split, s.attn_out, DF_N_HEAD_CARD, df_splits);
        }

        project(dl.wo, s.attn_out, s.branch, M, false);
        allreduce_f16(c, s.branch, M * H);

        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.branch, s.df_delta, dl.attn_conv_base, s.df_prep, M, H, 1);
        kernels::k_add<<<(((M * H + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(s.df_x, s.df_prep, M * H);

        kernels::k_rmsnorm<<<M, 256, 0, s.stream>>>(s.df_x, dl.ffn_norm, s.df_norm, H, df.rms_eps);
        project(dl.ffn_conv_proj, s.df_norm, s.df_delta, M, false);
        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.df_norm, s.df_delta, dl.ffn_conv_base, s.df_prep, M, H, 0);

        project(dl.wffn_gate, s.df_prep, s.ffn_g, M, false);
        project(dl.wffn_up,   s.df_prep, s.ffn_u, M, true);
        kernels::k_swiglu<<<(((M * DF_FF_CARD + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(s.ffn_g, s.ffn_u, M * DF_FF_CARD);
        project(dl.wffn_down, s.ffn_g, s.branch, M, false);
        allreduce_f16(c, s.branch, M * H);

        kernels::k_dflash_conv<<<conv_grid, 256, 0, s.stream>>>(
            s.branch, s.df_delta, dl.ffn_conv_base, s.df_prep, M, H, 1);
        kernels::k_add<<<(((M * H + 3) >> 2) + 255) / 256, 256, 0, s.stream>>>(s.df_x, s.df_prep, M * H);
    }

    kernels::k_rmsnorm<<<DF_DRAFT_K, 256, 0, s.stream>>>(
        s.df_x + H, cw.df_output_norm, s.df_norm, H, df.rms_eps);
    project(cw.output_weight, s.df_norm, s.logits, DF_DRAFT_K, false);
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
        project(cw.df_sel_hidden, s.df_norm, s.df_gate, DF_DRAFT_K, true);
    }
    gl_ck(cudaStreamSynchronize(s.stream), "df topk sync");

    if (!ar_bar_.wait(NCARD)) return;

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

    // Check ring-buffer eviction safety for both target SWA ring and DFlash-2 SWA ring.
    const auto& arch = model_.arch();
    const int sw_cap = swa_ring_cap(max_ctx_, arch.sliding_window);
    if (furthest_pos_ > sw_cap && (furthest_pos_ - reused) > (sw_cap - arch.sliding_window)) {
        reused = 0;
    }
    if (model_.has_dflash()) {
        const auto& df = model_.df_arch();
        const int dcap = df_ring_cap(max_ctx_, df.sliding_window);
        if (df_furthest_pos_ > dcap && (df_furthest_pos_ - reused) > (dcap - df.sliding_window)) {
            reused = 0;
        }
    }

    pos_    = reused;
    df_pos_ = reused;
    if (reused == 0) {
        furthest_pos_    = 0;
        df_furthest_pos_ = 0;
    }
    history_.resize(reused);

    int done = reused;
    if (on_progress && reused > 0) on_progress(done, total);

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
        furthest_pos_ = std::max(furthest_pos_, pos_);
        if (model_.has_dflash()) df_furthest_pos_ = std::max(df_furthest_pos_, df_pos_);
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
    furthest_pos_ = std::max(furthest_pos_, pos_);
    if (model_.has_dflash()) df_furthest_pos_ = std::max(df_furthest_pos_, df_pos_);
    return compute_logits ? host_logits_ : nullptr;
}

std::vector<int32_t> GlEngine::draft_propose(int32_t anchor_tok) {
    if (!model_.has_dflash()) {
        throw std::runtime_error("draft_propose called without DFlash-2 model");
    }
    int a = anchor_tok;
    model_.lookup_embeddings(&a, 1, host_emb_);
    job_B_      = DF_BLOCK_SIZE;
    job_pos0_   = df_pos_;
    job_anchor_ = anchor_tok;
    dispatch_job(JobKind::DraftPropose);
    df_furthest_pos_ = std::max(df_furthest_pos_, df_pos_ + DF_BLOCK_SIZE);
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
    furthest_pos_ = std::max(furthest_pos_, pos_ + B);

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
    int K = (sp.top_k > 0 && sp.top_k < VOCAB) ? sp.top_k : 256;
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
