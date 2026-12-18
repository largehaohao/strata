// Dual-GPU execution engine for NemoChonk-Nano-95B-A7B MXFP4_MOE.
#include "nc_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include <cuda_runtime.h>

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
    float* idx_scores = nullptr;  // [max_ctx]
    int32_t* idx_topk = nullptr;  // [IDX_TOP_K]
    float*   h_idx_scores = nullptr;  // pinned [max_ctx]
    int32_t* h_idx_order  = nullptr;  // pinned [max_ctx]

    // GDP scratch
    float* gdp_qkv    = nullptr;  // [PREFILL_MAX_B, GDP_C_CARD]
    float* gdp_mixed  = nullptr;  // [PREFILL_MAX_B, GDP_C_CARD]
    float* gdp_alpha  = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD]
    float* gdp_beta   = nullptr;  // [PREFILL_MAX_B, GDP_R * GDP_H_CARD]
    float* gdp_gate   = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD * GDP_V]
    float* gdp_out    = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD * GDP_V]

    // FFN / MoE scratch
    float* ffn_h      = nullptr;  // [PREFILL_MAX_B, FF_DENSE_CARD] (6144 >= FF_SH_CARD=2048)
    float* router_lg  = nullptr;  // [PREFILL_MAX_B, NEXP]
    int32_t* d_topk_id = nullptr; // [PREFILL_MAX_B, TOPK]
    float*   d_topk_w  = nullptr; // [PREFILL_MAX_B, TOPK]
    int32_t* h_topk_id = nullptr; // pinned [PREFILL_MAX_B, TOPK]
    float*   latent_in = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   latent_n  = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   moe_h     = nullptr; // [PREFILL_MAX_B, TOPK * FF_EXP_CARD]

    // LM head logits slice
    float* logits     = nullptr;  // [VOCAB_CARD]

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
        for (void* p : dev_allocs) (void) cudaFree(p);
        if (h_tokens) (void) cudaFreeHost(h_tokens);
        if (h_topk_id) (void) cudaFreeHost(h_topk_id);
        if (h_idx_scores) (void) cudaFreeHost(h_idx_scores);
        if (h_idx_order) (void) cudaFreeHost(h_idx_order);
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

    // Initialize per-card state & caches
    for (int c = 0; c < NCARD; ++c) {
        cs_[c] = std::make_unique<CardState>();
        CardState& st = *cs_[c];
        st.dev = model_.card(c).dev;
        ck(cudaSetDevice(st.dev), "cudaSetDevice");
        ck(cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking), "cudaStreamCreate");

        st.d_tokens   = st.alloc<int32_t>(PREFILL_MAX_B);
        ck(cudaHostAlloc((void**) &st.h_tokens, (size_t) PREFILL_MAX_B * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(h_tokens)");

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
        st.idx_scores = st.alloc<float>((size_t) max_ctx_);
        st.idx_topk   = st.alloc<int32_t>(IDX_TOP_K);
        ck(cudaHostAlloc((void**) &st.h_idx_scores, (size_t) max_ctx_ * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(h_idx_scores)");
        ck(cudaHostAlloc((void**) &st.h_idx_order, (size_t) max_ctx_ * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(h_idx_order)");

        st.gdp_qkv    = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_C_CARD);
        st.gdp_mixed  = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_C_CARD);
        st.gdp_alpha  = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_H_CARD);
        st.gdp_beta   = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_R * GDP_H_CARD);
        st.gdp_gate   = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_H_CARD * GDP_V);
        st.gdp_out    = st.alloc<float>((size_t) PREFILL_MAX_B * GDP_H_CARD * GDP_V);

        st.ffn_h      = st.alloc<float>((size_t) PREFILL_MAX_B * FF_DENSE_CARD);
        st.router_lg  = st.alloc<float>((size_t) PREFILL_MAX_B * NEXP);
        st.d_topk_id  = st.alloc<int32_t>((size_t) PREFILL_MAX_B * TOPK);
        st.d_topk_w   = st.alloc<float>((size_t) PREFILL_MAX_B * TOPK);
        ck(cudaHostAlloc((void**) &st.h_topk_id, (size_t) PREFILL_MAX_B * TOPK * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(topk_id)");
        st.latent_in  = st.alloc<float>((size_t) PREFILL_MAX_B * MOE_LATENT);
        st.latent_n   = st.alloc<float>((size_t) PREFILL_MAX_B * MOE_LATENT);
        st.moe_h      = st.alloc<float>((size_t) PREFILL_MAX_B * TOPK * FF_EXP_CARD);

        st.logits     = st.alloc<float>(VOCAB_CARD);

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

    // Launch persistent worker threads (one per card)
    for (int c = 0; c < NCARD; ++c) {
        workers_[c] = std::thread(&NcEngine::worker_loop, this, c);
    }
    reset();
}

NcEngine::~NcEngine() {
    bar_.abort();
    cmd_.store(Cmd::Quit, std::memory_order_release);
    cmd_seq_.fetch_add(1, std::memory_order_release);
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
        int seq = cmd_seq_.load(std::memory_order_acquire);
        while (seq == last_seq) {
            seq = cmd_seq_.load(std::memory_order_acquire);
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
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void NcEngine::allreduce_card(int c, float* d_buf, int count) {
    CardState& st = *cs_[c];
    const size_t bytes = (size_t) count * sizeof(float);
    ck(cudaMemcpyAsync(ar_in_[c], d_buf, bytes, cudaMemcpyDeviceToHost, st.stream), "ar D2H");
    ck(cudaStreamSynchronize(st.stream), "ar sync");
    if (!bar_.wait(NCARD)) {
        throw std::runtime_error("nemochonk: peer worker aborted during allreduce");
    }
    if (c == 0) {
        const float* p0 = ar_in_[0];
        const float* p1 = ar_in_[1];
        if constexpr (NCARD == 2) {
            for (int i = 0; i < count; ++i) ar_out_[i] = p0[i] + p1[i];
        } else {
            for (int i = 0; i < count; ++i) {
                float s = p0[i];
                for (int k = 1; k < NCARD; ++k) s += ar_in_[k][i];
                ar_out_[i] = s;
            }
        }
    }
    if (!bar_.wait(NCARD)) {
        throw std::runtime_error("nemochonk: peer worker aborted after allreduce");
    }
    ck(cudaMemcpyAsync(d_buf, ar_out_, bytes, cudaMemcpyHostToDevice, st.stream), "ar H2D");
}

void NcEngine::run_forward_card(int c, const int32_t* tokens, int B, int pos0, bool need_logits) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;

    // 1. Stage token IDs & embedding -> 3 HC streams [B, 3, N]
    std::memcpy(st.h_tokens, tokens, (size_t) B * sizeof(int32_t));
    ck(cudaMemcpyAsync(st.d_tokens, st.h_tokens, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, s), "tokens H2D");
    k_embd_init_streams_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(
        model_.embd_dev_ptr(c), st.d_tokens, st.streams);

    // 2. 40 Transformer/GDP+MoE blocks
    for (int l = 0; l < NL; ++l) {
        const NcLayerMeta& lm = arch.layers[l];
        const NcLayerW& lw = cw.L[l];

        // Read attention/GDP input + pre-attention MoE shortcut (CRITICAL: before attn writes streams!)
        k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_attn_read, lw.attn_norm, arch.rms_eps, st.cur);
        if (lm.ffn_exp > 0) {
            k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, arch.rms_eps, st.shortcut);
        }

        // Attention or GDP branch
        if (lm.is_attn) {
            k_q8_0_gemm<<<grid_gemm(N_HEAD_CARD * HD, B), 128, 0, s>>>(
                lw.mqa_wq, st.cur, st.mqa_q, N, N_HEAD_CARD * HD, B, N_HEAD_CARD * HD, 0, 1.0f, false, false);
            k_q8_0_gemm<<<grid_gemm(HD, B), 128, 0, s>>>(
                lw.mqa_wk, st.cur, st.mqa_k, N, HD, B, HD, 0, 1.0f, false, false);
            k_q8_0_gemm<<<grid_gemm(HD, B), 128, 0, s>>>(
                lw.mqa_wv, st.cur, st.mqa_v, N, HD, B, HD, 0, 1.0f, false, false);

            // Indexer K = LayerNorm(x @ indexer.attn_k)
            k_q8_0_gemm<<<grid_gemm(IDX_DIM, B), 128, 0, s>>>(
                lw.idx_wk, st.cur, st.idx_k_raw, N, IDX_DIM, B, IDX_DIM, 0, 1.0f, false, false);
            k_layernorm_affine_batch<<<B, 256, 0, s>>>(
                st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b, IDX_DIM, arch.ln_eps, st.idx_k);

            const int ai = lm.attn_idx;
            k_mqa_store_kv_batch<<<B, 256, 0, s>>>(
                st.mqa_k, st.mqa_v, st.idx_k,
                st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                st.k_idx_cache[(size_t) ai], pos0);

            if (pos0 + B <= IDX_TOP_K) {
                // Fast batched causal NoPE MQA (all tokens in batch have n_kv <= 2048)
                k_mqa_attn<<<dim3(N_HEAD_CARD, (unsigned) B), 256, 0, s>>>(
                    st.mqa_q, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                    nullptr, pos0, 0, st.mqa_out);
            } else {
                // Batched Indexer Q/W projections, then per-token DSA top-k selection where n_kv > IDX_TOP_K
                k_layernorm_affine_batch<<<B, 256, 0, s>>>(
                    st.cur, lw.idx_q_norm, lw.idx_q_norm_b, N, arch.ln_eps, st.idx_q_in);
                k_q8_0_gemm<<<grid_gemm(IDX_HEADS * IDX_DIM, B), 128, 0, s>>>(
                    lw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, B, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false);
                constexpr float IDX_W_SCALE = 0.04419417382415922f; // 1 / sqrt(4 * 128 = 512)
                k_q8_0_gemm<<<grid_gemm(IDX_HEADS, B), 128, 0, s>>>(
                    lw.idx_proj, st.cur, st.idx_w, N, IDX_HEADS, B, IDX_HEADS, 0, IDX_W_SCALE, false, false);

                for (int t = 0; t < B; ++t) {
                    const int n_kv = pos0 + t + 1;
                    const float* q_t = st.mqa_q + (size_t) t * (N_HEAD_CARD * HD);
                    float* out_t = st.mqa_out + (size_t) t * (N_HEAD_CARD * HD);
                    if (n_kv <= IDX_TOP_K) {
                        k_mqa_attn<<<dim3(N_HEAD_CARD, 1), 256, 0, s>>>(
                            q_t, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                            nullptr, pos0 + t, 0, out_t);
                    } else {
                        k_indexer_scores<<<grid_gemv(n_kv), 128, 0, s>>>(
                            st.idx_q + (size_t) t * (IDX_HEADS * IDX_DIM),
                            st.idx_w + (size_t) t * IDX_HEADS,
                            st.k_idx_cache[(size_t) ai], st.idx_scores, n_kv);
                        ck(cudaMemcpyAsync(st.h_idx_scores, st.idx_scores, (size_t) n_kv * sizeof(float), cudaMemcpyDeviceToHost, s), "idx D2H");
                        ck(cudaStreamSynchronize(s), "idx sync");
                        std::iota(st.h_idx_order, st.h_idx_order + n_kv, 0);
                        std::nth_element(st.h_idx_order, st.h_idx_order + IDX_TOP_K, st.h_idx_order + n_kv,
                                         [&](int32_t a, int32_t b) { return st.h_idx_scores[a] > st.h_idx_scores[b]; });
                        ck(cudaMemcpyAsync(st.idx_topk, st.h_idx_order, IDX_TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice, s), "idx H2D");
                        k_mqa_attn<<<dim3(N_HEAD_CARD, 1), 256, 0, s>>>(
                            q_t, st.k_cache[(size_t) ai], st.v_cache[(size_t) ai],
                            st.idx_topk, pos0 + t, IDX_TOP_K, out_t);
                    }
                }
            }

            k_q8_0_gemm<<<grid_gemm(N, B), 128, 0, s>>>(
                lw.mqa_wo, st.mqa_out, st.upd, N_HEAD_CARD * HD, N, B, N, 0, 1.0f, false, false);
        } else {
            // GDP recurrent layer (batched projections + register-resident Conv1D + register-resident r=3 scan)
            constexpr int Q_SZ = GDP_H_CARD * GDP_D;
            constexpr int K_SZ = GDP_R * GDP_H_CARD * GDP_D;
            constexpr int V_SZ = GDP_R * GDP_H_CARD * GDP_V;
            k_q8_0_gemm<<<grid_gemm(Q_SZ, B), 128, 0, s>>>(
                lw.gdp_wq, st.cur, st.gdp_qkv, N, Q_SZ, B, GDP_C_CARD, 0, 1.0f, false, false);
            k_q8_0_gemm<<<grid_gemm(K_SZ, B), 128, 0, s>>>(
                lw.gdp_wk, st.cur, st.gdp_qkv, N, K_SZ, B, GDP_C_CARD, Q_SZ, 1.0f, false, false);
            k_q8_0_gemm<<<grid_gemm(V_SZ, B), 128, 0, s>>>(
                lw.gdp_wv, st.cur, st.gdp_qkv, N, V_SZ, B, GDP_C_CARD, Q_SZ + K_SZ, 1.0f, false, false);

            const int gi = lm.gdp_idx;
            k_gdp_conv1d_silu_batch<<<grid_256(GDP_C_CARD), 256, 0, s>>>(
                st.gdp_conv_state[(size_t) gi], lw.gdp_conv1d, st.gdp_qkv, st.gdp_mixed, GDP_C_CARD, B);
            k_q8_0_gemm<<<grid_gemm(GDP_H_CARD, B), 128, 0, s>>>(
                lw.gdp_alpha, st.cur, st.gdp_alpha, N, GDP_H_CARD, B, GDP_H_CARD, 0, 1.0f, false, false);
            k_q8_0_gemm<<<grid_gemm(GDP_R * GDP_H_CARD, B), 128, 0, s>>>(
                lw.gdp_beta, st.cur, st.gdp_beta, N, GDP_R * GDP_H_CARD, B, GDP_R * GDP_H_CARD, 0, 1.0f, false, false);
            k_q8_0_gemm<<<grid_gemm(GDP_H_CARD * GDP_V, B), 128, 0, s>>>(
                lw.gdp_wg, st.cur, st.gdp_gate, N, GDP_H_CARD * GDP_V, B, GDP_H_CARD * GDP_V, 0, 1.0f, false, false);

            k_gdp_step_batch<<<GDP_H_CARD, dim3(64, 4), 0, s>>>(
                st.gdp_mixed, st.gdp_alpha, st.gdp_beta, st.gdp_gate,
                lw.gdp_ssm_a, lw.gdp_dt_b, lw.gdp_ssm_norm,
                arch.rms_eps, arch.ssm_decay_min,
                st.gdp_state[(size_t) gi], st.gdp_out, B);
            k_q8_0_gemm<<<grid_gemm(N, B), 128, 0, s>>>(
                lw.gdp_wo, st.gdp_out, st.upd, GDP_H_CARD * GDP_V, N, B, N, 0, 1.0f, false, false);
        }

        // AllReduce #1 (attention/GDP output) + HC write
        allreduce_card(c, st.upd, B * N);
        k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(
            st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd, N);

        // FFN / MoE branch
        if (lm.ffn_dense > 0) {
            k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur);
            k_q8_0_gemm<<<grid_gemm(FF_DENSE_CARD, B), 128, 0, s>>>(
                lw.ffn_up, st.cur, st.ffn_h, N, FF_DENSE_CARD, B, FF_DENSE_CARD, 0, 1.0f, false, true);
            k_q8_0_gemm<<<grid_gemm(N, B), 128, 0, s>>>(
                lw.ffn_down, st.ffn_h, st.upd, FF_DENSE_CARD, N, B, N, 0, 1.0f, false, false);
            allreduce_card(c, st.upd, B * N);
            k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(
                st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd, N);
        } else if (lm.ffn_exp > 0) {
            constexpr int MOE_UPD_STRIDE = N + MOE_LATENT;
            k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur);

            // Router + parallel wave32 top-10 on pre-attention shortcut
            k_f32_router_logits_batch<<<grid_gemm(NEXP, B), 128, 0, s>>>(
                lw.ffn_gate_inp, st.shortcut, st.router_lg, N, NEXP, B);
            k_router_topk_batch<<<B, 32, 0, s>>>(
                st.router_lg, lw.exp_probs_b, arch.router_bias_on_logits,
                arch.expert_norm, arch.expert_scale, st.d_topk_id, st.d_topk_w);

            // Latent down + Shared expert (fused clamped ReLU^2) run before ExpertCache sync
            k_q8_0_gemm<<<grid_gemm(MOE_LATENT, B), 128, 0, s>>>(
                lw.ffn_latent_down, st.shortcut, st.latent_in, N, MOE_LATENT, B, MOE_LATENT, 0, 1.0f, false, false);
            k_q8_0_gemm<<<grid_gemm(FF_SH_CARD, B), 128, 0, s>>>(
                lw.ffn_up_shexp, st.cur, st.ffn_h, N, FF_SH_CARD, B, FF_SH_CARD, 0, 1.0f, false, true);
            k_q8_0_gemm<<<grid_gemm(N, B), 128, 0, s>>>(
                lw.ffn_down_shexp, st.ffn_h, st.upd, FF_SH_CARD, N, B, MOE_UPD_STRIDE, 0, 1.0f, false, false);

            // Promote any cache-missed MXFP4 routed experts into VRAM (deduplicated across batch)
            if (cw.ecache.n_vram_slots > 0 && cw.ecache.n_vram_slots < cw.ecache.total_experts) {
                ck(cudaMemcpyAsync(st.h_topk_id, st.d_topk_id, (size_t) B * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "topk D2H");
                ck(cudaStreamSynchronize(s), "topk sync");
                model_.touch_experts(c, lm.moe_idx, st.h_topk_id, B * TOPK, s);
            }

            // Routed MXFP4 experts (up + clamped ReLU^2, then down + weighted sum into st.upd[t*stride + N..])
            dim3 g_up((unsigned) ((FF_EXP_CARD + 3) / 4), TOPK, (unsigned) B);
            k_mxfp4_moe_up_relu2_batch<<<g_up, 128, 0, s>>>(lw.d_ep_up, st.d_topk_id, st.latent_in, st.moe_h);
            k_mxfp4_moe_down_accum_batch<<<dim3((unsigned) grid_gemv(MOE_LATENT), (unsigned) B), 128, 0, s>>>(
                lw.d_ep_dn, st.d_topk_id, st.d_topk_w, st.moe_h, st.upd, MOE_UPD_STRIDE);

            // Combined AllReduce #2: reduces BOTH shared[0..N-1] and latent_out[N..N+MOE_LATENT-1] for all B tokens in 1 sync!
            allreduce_card(c, st.upd, B * MOE_UPD_STRIDE);

            // RMSNorm(latent_out) -> ffn_latent_up -> add into shared (st.upd[t*stride + 0..N-1]) -> HC write
            k_rmsnorm_batch<<<B, 256, 0, s>>>(st.upd, MOE_UPD_STRIDE, N, lw.ffn_routed_norm, MOE_LATENT, arch.rms_eps, st.latent_n);
            k_q8_0_gemm<<<grid_gemm(N, B), 128, 0, s>>>(
                lw.ffn_latent_up, st.latent_n, st.upd, MOE_LATENT, N, B, MOE_UPD_STRIDE, 0, 1.0f, true, false);
            k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(
                st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd, MOE_UPD_STRIDE);
        }
    }

    // 3. Final head + vocabulary-split LM head (only for last token t = B - 1 when logits needed)
    if (need_logits) {
        const float* last_stream = st.streams + (size_t) (B - 1) * (HC * N);
        k_hc_read_rmsnorm_batch<<<1, 256, 0, s>>>(last_stream, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur);
        k_q8_0_gemm<<<grid_gemm(VOCAB_CARD, 1), 128, 0, s>>>(
            cw.output_w, st.cur, st.logits, N, VOCAB_CARD, 1, VOCAB_CARD, 0, 1.0f, false, false);
        ck(cudaMemcpyAsync(host_logits_ + (size_t) c * VOCAB_CARD, st.logits,
                           (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H");
    }
    ck(cudaGetLastError(), "forward launch");
    ck(cudaStreamSynchronize(s), "forward sync");
}

void NcEngine::reset() {
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    done_count_.store(0, std::memory_order_relaxed);
    cmd_.store(Cmd::Reset, std::memory_order_release);
    cmd_seq_.fetch_add(1, std::memory_order_release);
    while (done_count_.load(std::memory_order_acquire) < NCARD) {}
    if (worker_err_) std::rethrow_exception(worker_err_);
    pos_ = 0;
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
    done_count_.store(0, std::memory_order_relaxed);
    cmd_.store(Cmd::Forward, std::memory_order_release);
    cmd_seq_.fetch_add(1, std::memory_order_release);
    while (done_count_.load(std::memory_order_acquire) < NCARD) {}
    if (worker_err_) std::rethrow_exception(worker_err_);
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
    // Prefix reuse: can only reuse if existing history_ is a strict prefix of tokens (GDP recurrent state cannot rewind)
    int reused = 0;
    if (!history_.empty() && history_.size() < tokens.size()) {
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
    // Copy logits so penalties can be applied cleanly
    std::vector<float> lg(host_logits_, host_logits_ + VOCAB);

    // Repeat / presence / frequency penalties over recent window
    if ((sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) && !history.empty()) {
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
            float& v = lg[(size_t) tok];
            if (sp.repeat_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
            v -= sp.presence_penalty + sp.frequency_penalty * (float) cnt;
        }
    }

    // Greedy fast path
    if (sp.temperature <= 0.0f) {
        int best = 0;
        float best_v = lg[0];
        for (int i = 1; i < VOCAB; ++i) {
            if (lg[(size_t) i] > best_v) {
                best_v = lg[(size_t) i];
                best = i;
            }
        }
        return best;
    }

    const float inv_t = 1.0f / sp.temperature;
    float max_l = -INFINITY;
    for (int i = 0; i < VOCAB; ++i) {
        lg[(size_t) i] *= inv_t;
        if (lg[(size_t) i] > max_l) max_l = lg[(size_t) i];
    }

    // Build candidate list (top_k or min_p pre-filter)
    std::vector<std::pair<float, int>> cand;
    cand.reserve(1024);
    const float min_p_thresh = (sp.min_p > 0.0f) ? (max_l + std::log(sp.min_p)) : -INFINITY;
    for (int i = 0; i < VOCAB; ++i) {
        if (lg[(size_t) i] >= min_p_thresh) {
            cand.emplace_back(lg[(size_t) i], i);
        }
    }
    if (cand.empty()) {
        int best = 0;
        for (int i = 1; i < VOCAB; ++i) if (lg[(size_t) i] > lg[(size_t) best]) best = i;
        return best;
    }

    if (sp.top_k > 0 && (int) cand.size() > sp.top_k) {
        std::nth_element(cand.begin(), cand.begin() + sp.top_k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize((size_t) sp.top_k);
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    double sum_p = 0.0;
    for (auto& kv : cand) {
        kv.first = std::exp(kv.first - max_l);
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
        out[(size_t) c].ec_hits = model_.card(c).ecache.hits.load(std::memory_order_relaxed);
        out[(size_t) c].ec_miss = model_.card(c).ecache.misses.load(std::memory_order_relaxed);
    }
    return out;
}

}  // namespace fnx::nc
