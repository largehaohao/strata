// Dual-GPU execution engine for NemoChonk-Nano-95B-A7B MXFP4_MOE.
#include "nc_engine.hpp"

#include <algorithm>
#include <array>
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
#include "nc_elastic_hip.hpp"
#include "nc_prefix_cache.hpp"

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

std::string card_error_text(uint32_t bits) {
    const std::string tail = " (error bits=" + std::to_string(bits) + ")";
    if (bits & 2u) return "nemochonk: the CPU experts did not answer the GPU in time" + tail;
    return "nemochonk: peer allreduce failed: the other card did not answer in time" + tail;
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

// Buffers one pass writes. A paired prefill runs two passes at once, each on its own stream with its own set.
struct LaneScratch {
    cudaStream_t stream      = nullptr;
    int32_t* d_tokens = nullptr;  // [PREFILL_MAX_B]
    int32_t* h_tokens = nullptr;  // pinned [PREFILL_MAX_B]
    float* streams    = nullptr;  // [PREFILL_MAX_B, HC, N]
    float* cur        = nullptr;  // [PREFILL_MAX_B, N]
    float* shortcut   = nullptr;  // [PREFILL_MAX_B, N]
    float* upd        = nullptr;  // [PREFILL_MAX_B, N + MOE_LATENT]
    float* mqa_q      = nullptr;  // [PREFILL_MAX_B, N_HEAD_CARD * HD]
    float* mqa_k      = nullptr;  // [PREFILL_MAX_B, HD]
    float* mqa_v      = nullptr;  // [PREFILL_MAX_B, HD]
    float* mqa_out    = nullptr;  // [PREFILL_MAX_B, N_HEAD_CARD * HD]
    float* idx_q_in   = nullptr;  // [PREFILL_MAX_B, N]
    float* idx_q      = nullptr;  // [PREFILL_MAX_B, IDX_HEADS * IDX_DIM]
    float* idx_k_raw  = nullptr;  // [PREFILL_MAX_B, IDX_DIM]
    float* idx_k      = nullptr;  // [PREFILL_MAX_B, IDX_DIM]
    float* idx_w      = nullptr;  // [PREFILL_MAX_B, IDX_HEADS]
    float* idx_scores    = nullptr;  // [IDX_SUB_B, max_ctx]
    int32_t* idx_topk    = nullptr;  // [PREFILL_MAX_B, IDX_TOP_K]
    float*    v_mqa_part_out = nullptr; // [MAX_VERIFY_B, N_HEAD_CARD, MQA_SPLIT_K_V, HD]
    float*    v_mqa_part_m   = nullptr; // [MAX_VERIFY_B, N_HEAD_CARD, MQA_SPLIT_K_V]
    float*    v_mqa_part_l   = nullptr; // [MAX_VERIFY_B, N_HEAD_CARD, MQA_SPLIT_K_V]
    uint32_t* v_idx_hist     = nullptr; // [MAX_VERIFY_B, IDX_VERIFY_HIST_BINS]
    uint32_t* v_idx_meta     = nullptr; // [MAX_VERIFY_B, 4]
    int32_t*  v_idx_cand_i   = nullptr; // [MAX_VERIFY_B, IDX_CAND_CAP]
    uint32_t* v_idx_cand_u   = nullptr; // [MAX_VERIFY_B, IDX_CAND_CAP]
    float*    v_idx_page_ub  = nullptr; // [MAX_VERIFY_B, max_pages]
    float*    v_idx_tau_lb   = nullptr; // [MAX_VERIFY_B]
    int32_t*  moe_b_n3       = nullptr; // [3]
    uint8_t* branch_arena = nullptr;
    float* gdp_qkv    = nullptr;  // [PREFILL_MAX_B, GDP_C_CARD]
    float* gdp_halo   = nullptr;  // [ceil(PREFILL_MAX_B/GDP_CONV_BT), 3, GDP_C_CARD]
    float4*  gdp_coef = nullptr;   // the scan's scalars, [B, GDP_H_CARD]
    float* gdp_alpha  = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD]
    float* gdp_beta   = nullptr;  // [PREFILL_MAX_B, GDP_R * GDP_H_CARD]
    float* gdp_gate   = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD * GDP_V]
    float* gdp_out    = nullptr;  // [PREFILL_MAX_B, GDP_H_CARD * GDP_V]
    float*   ffn_h       = nullptr; // [PREFILL_MAX_B, FF_DENSE_CARD]
    float*   shexp_h     = nullptr; // [PREFILL_MAX_B, FF_SH_CARD]
    __half*  moe_h_f16   = nullptr; // [PREFILL_MAX_B * TOPK, FF_EXP_CARD]
    __half*  moe_lat_f16 = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   router_lg   = nullptr; // [PREFILL_MAX_B, NEXP]
    float* router_prob = nullptr; // [NEXP] precomputed sigmoid prob for B=1 MoE decode
    int32_t* d_topk_id = nullptr; // [PREFILL_MAX_B, TOPK]
    float*   d_topk_w  = nullptr; // [PREFILL_MAX_B, TOPK]
    float*   latent_in = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   latent_n  = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    int8_t*  moe_lat_xq = nullptr; // [PREFILL_MAX_B, MOE_LATENT]
    float*   moe_lat_xd = nullptr; // [PREFILL_MAX_B, EXP_UP_NB]
    int8_t*  moe_h_xq   = nullptr; // [PREFILL_MAX_B * TOPK, FF_EXP_CARD]
    float*   moe_h_xd   = nullptr; // [PREFILL_MAX_B * TOPK, EXP_DN_NB]
    float*   moe_dn_part = nullptr; // [TOPK, MOE_LATENT]
    int32_t* moe_n_act   = nullptr; // [1]
    int32_t* moe_act_exp = nullptr; // [NEXP]
    int32_t* moe_act_off = nullptr; // [NEXP]
    int32_t* moe_act_cnt  = nullptr; // [NEXP]
    int32_t* moe_n_tiles  = nullptr; // [1]
    int32_t* moe_tile_exp = nullptr; // [MOE_MAX_TILES]
    int32_t* moe_tile_off = nullptr; // [MOE_MAX_TILES]
    int32_t* moe_tile_cnt = nullptr; // [MOE_MAX_TILES]
    int32_t* moe_grp_tk   = nullptr; // [PREFILL_MAX_B * TOPK]
    float*   moe_grp_w   = nullptr; // [PREFILL_MAX_B * TOPK]
    // Prefill: host experts of the coming MoE layer, copied to VRAM while the attention branch runs
    cudaStream_t fetch_stream = nullptr;   // null: experts are read where they are
    cudaEvent_t  fetch_plan_ev = nullptr, fetch_done_ev = nullptr;
    char*        fetch_stage  = nullptr;   // [MOE_FETCH_SLOTS, EXP_SLOT_BYTES]
    const char** fetch_ep_up  = nullptr;   // [NEXP]
    const char** fetch_ep_dn  = nullptr;   // [NEXP]
    const char** fetch_src    = nullptr;   // [MOE_FETCH_SLOTS]
    int32_t*     fetch_n      = nullptr;   // [1]
    int8_t*  act_xq      = nullptr; // [PREFILL_MAX_B, FF_DENSE_CARD]
    float*   act_xd      = nullptr; // [PREFILL_MAX_B, FF_DENSE_CARD / 32]
    __half*  w_f16       = nullptr; // [FF_DENSE_CARD * N]
    __half*  x_f16       = nullptr; // [PREFILL_MAX_B * FF_DENSE_CARD]
    float*    p2p_my_buf    = nullptr;  // [2 * AR_MAX] floats (finegrained device)
    float*    p2p_peer_buf  = nullptr;  // peer card's p2p_my_buf
    uint64_t* p2p_my_fl     = nullptr;  // [2 * P2P_AR_BLKS] uint64 flags (finegrained device)
    uint64_t* p2p_peer_fl   = nullptr;  // peer card's p2p_my_fl
    uint64_t* d_ar_seq      = nullptr;  // [1] monotonically incremented per forward pass
    float*    mtp_res       = nullptr;   // [PREFILL_MAX_B, N]
    float*    mtp_pf_h      = nullptr;   // [PREFILL_MAX_B, N]
    float*    mtp_h_in      = nullptr;   // [PREFILL_MAX_B, N]
    int32_t*  d_mtp_toks    = nullptr;   // [PREFILL_MAX_B]
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    hipblasHandle_t blas = nullptr;
#else
    cublasHandle_t  blas = nullptr;
#endif
};

struct NcEngine::CardState : LaneScratch {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    void alloc_fetch(LaneScratch& ln, int slots) {
        // another priority than the lanes: a hardware queue that no lane shares
        if (hipStreamCreateWithPriority(&ln.fetch_stream, hipStreamNonBlocking, -1) != hipSuccess) {
            throw std::runtime_error("nemochonk: hipStreamCreateWithPriority(fetch) failed");
        }
        ck(cudaEventCreateWithFlags(&ln.fetch_plan_ev, cudaEventDisableTiming), "cudaEventCreate(fetch plan)");
        ck(cudaEventCreateWithFlags(&ln.fetch_done_ev, cudaEventDisableTiming), "cudaEventCreate(fetch done)");
        ln.fetch_stage = alloc<char>((size_t) slots * EXP_SLOT_BYTES);
        ln.fetch_ep_up = alloc<const char*>(NEXP);
        ln.fetch_ep_dn = alloc<const char*>(NEXP);
        ln.fetch_src   = alloc<const char*>((size_t) slots);
        ln.fetch_n     = alloc<int32_t>(1);
    }
#endif
    LaneScratch lane1;            // the second pass of a paired prefill; stream == nullptr when pairing is off
    cudaEvent_t pair_conv_ev[NL]{};   // the first pass has taken over the layer's GDP convolution state
    cudaEvent_t pair_state_ev[NL]{};  // the first pass has written the layer's KV rows or GDP state
    cudaEvent_t pair_end_ev = nullptr;
    int dev = 0;
    cudaStream_t swap_stream = nullptr;
    // Verify graphs run the experts of a layer next to its attention or GDP branch, with buffers outside the shared arena.
    cudaStream_t moe_stream = nullptr;        // null: one after the other
    cudaEvent_t  moe_fork_ev = nullptr, moe_join_ev = nullptr;
    float*   vm_router_lg   = nullptr;        // [MAX_VERIFY_B, NEXP]
    float*   vm_router_prob = nullptr;        // [MAX_VERIFY_B, NEXP]
    int8_t*  vm_lat_xq      = nullptr;        // [MAX_VERIFY_B, MOE_LATENT]
    float*   vm_lat_xd      = nullptr;        // [MAX_VERIFY_B, EXP_UP_NB]
    int8_t*  vm_h_xq        = nullptr;        // [MAX_VERIFY_B * TOPK, FF_EXP_CARD]
    float*   vm_h_xd        = nullptr;        // [MAX_VERIFY_B * TOPK, EXP_DN_NB]
    float*   vm_part_dn     = nullptr;        // [MAX_VERIFY_B * TOPK, MOE_LATENT]
    uint32_t* vm_topk_done  = nullptr;        // [1]
    cudaStream_t save_stream = nullptr;       // copies for the prefix cache
    uint8_t*     h_save_pages = nullptr;      // pinned [SAVE_PAGES pages of this card]
    uint8_t*     h_save_ckpt  = nullptr;      // pinned [ckpt_card_bytes()]
    cudaEvent_t  swap_done_ev = nullptr;
    bool         swap_pending = false;

    // Input token staging
    int32_t* d_pos    = nullptr;  // [1] device pos scalar for HIP Graph decode
    int32_t* h_pos    = nullptr;  // pinned [1] host pos scalar
    int32_t* h_dec_args = nullptr;  // mapped [2]: [0]=token, [1]=pos for zero-copy graph decode
    int32_t* d_dec_args = nullptr;  // device pointer to h_dec_args
    int32_t* h_verify_args = nullptr; // mapped [MAX_VERIFY_B + 2]: tokens[0..B-1], pos0, candidate range (float)
    int32_t* d_verify_args = nullptr; // device pointer to h_verify_args

    // Residual streams & activations

    // MQA + Indexer scratch (idx_scores persistent; rest lives in unified branch_arena)
    uint32_t* idx_hist   = nullptr;  // [IDX_HIST_BINS]
    uint32_t* idx_meta   = nullptr;  // [4]
    int32_t* idx_cand_i  = nullptr;  // [IDX_CAND_CAP]
    uint32_t* idx_cand_u = nullptr;  // [IDX_CAND_CAP]
    float* mqa_part_out  = nullptr;  // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    float* mqa_part_m    = nullptr;  // [N_HEAD_CARD, MQA_SPLIT_K]
    float* mqa_part_l    = nullptr;  // [N_HEAD_CARD, MQA_SPLIT_K]

    // Verify-batch (B=2..8) Split-KV & Indexer buffers (aliased inside Layout A after idx_topk)
    int       max_idx_pages  = 0;
    std::vector<uint16_t*> idx_env_min;
    std::vector<uint16_t*> idx_env_max;

    // Unified branch scratch arena (aliased across MQA / GDP / Dense FFN / MoE)

    // GDP scratch (inside branch_arena)

    // FFN / MoE scratch (inside branch_arena; d_step_topk/moe_pf_hist persistent)
    int32_t* d_step_topk = nullptr; // [NL, TOPK] per-step decode topk collector
    int32_t* h_step_topk = nullptr; // pinned [NL, TOPK]
    uint32_t* moe_pf_hist = nullptr; // [NL, NEXP] per-expert prefill activation histogram
    uint32_t* h_pf_hist   = nullptr; // pinned [NL, NEXP]

    // LM head logits slice
    float* logits     = nullptr;  // [VOCAB_CARD]

    // Fast Q8_1 activation scratch & hipBLAS FP16 prefill scratch
    int8_t*  sh_xq       = nullptr; // [FF_DENSE_CARD] (shared/dense FFN decode intermediate)
    float*   sh_xd       = nullptr; // [FF_DENSE_CARD / 32]
    int8_t*  shortcut_xq = nullptr; // [N]
    float*   shortcut_xd = nullptr; // [N / 32]
    bool     use_decode_graph    = false;
    cudaGraphExec_t dec_graph_short = nullptr;
    cudaGraphExec_t dec_graph_long  = nullptr;
    cudaGraphExec_t verify_graph[3][2][MAX_VERIFY_B + 1]{};   // [VerifyOut][long context][B]
    cudaGraphExec_t mtp_step_graph[2][2]{};  // [long_ctx][compute_logits]
    cudaGraphExec_t mtp_kv_graph = nullptr;
    cudaGraphExec_t mtp_kv_batch_graph[MAX_VERIFY_B + 1]{};
    uint32_t* d_hc_done  = nullptr; // [1] atomic finalize counter for decode MoE->next HC norm
    float*    d_hc_ss    = nullptr; // [2] atomic ss accumulator
    uint32_t* d_mqa_done = nullptr; // [1] atomic finalize counter for decode MQA split-KV combine
    NcGdpLayerPtrs* d_gdp_ptrs = nullptr; // [n_gdp] layer pointers for single-launch rollback

    // P2P fine-grained peer push AllReduce buffers (HIP when probed clean)
    uint32_t* d_ar_err      = nullptr;  // error word in VRAM; a set one stays until reset()
    uint32_t* h_ar_err      = nullptr;  // mapped host copy, written at the end of every pass (k_report_err)
    uint32_t* d_ar_err_host = nullptr;  // device pointer to h_ar_err

    // Persistent Split-Q8 KV + Indexer K caches per MQA layer (backed by ElasticBuf when elastic_kv_)
    std::vector<int8_t*>   k_cache_q;
    std::vector<uint16_t*> k_cache_d;
    std::vector<int8_t*>   v_cache_q;
    std::vector<uint16_t*> v_cache_d;
    std::vector<int8_t*>   k_idx_cache_q;
    std::vector<uint16_t*> k_idx_cache_d;
    std::vector<ElasticBuf> kv_elastic;
    Q8Split draft_moved{};   // card 1: a copy of the shortlist rows it computes for card 0
    ElasticBuf lent_buf;   // backs NcExpertCache::lent_pool; lent_buf + kv_elastic never map more than the full KV

    // Phase 3: Lock-free coherent mailbox + AVX-512 VNNI CPU expert worker pool
    CpuMoeMailbox* h_cpu_mb      = nullptr;
    CpuMoeMailbox* d_cpu_mb      = nullptr;
    uint64_t*      d_cpu_seq     = nullptr;
    int32_t*       d_cpu_n_miss  = nullptr;
    CpuMoeWorker   cpu_worker;

    // Persistent GDP recurrent states per GDP layer + verify snapshot/replay buffers
    float*              gdp_conv_state_buf = nullptr; // [n_gdp, 3, GDP_C_CARD]
    float*              gdp_state_buf      = nullptr; // [n_gdp, GDP_H_CARD, GDP_D, GDP_V]
    float*              gdp_conv_bak       = nullptr; // [n_gdp, 3, GDP_C_CARD]
    float*              gdp_state_bak      = nullptr; // [n_gdp, GDP_H_CARD, GDP_D, GDP_V]
    float*              gdp_qkv_save       = nullptr; // [n_gdp, MAX_VERIFY_B, GDP_C_CARD]
    float*              gdp_alpha_save     = nullptr; // [n_gdp, MAX_VERIFY_B, GDP_H_CARD]
    float*              gdp_beta_save      = nullptr; // [n_gdp, MAX_VERIFY_B, GDP_R, GDP_H_CARD]
    int32_t*            d_argmax_id        = nullptr; // [MAX_VERIFY_B]
    float*              d_argmax_val       = nullptr; // [MAX_VERIFY_B]
    float*              d_argmax_val2      = nullptr; // [MAX_VERIFY_B]
    int32_t*            h_argmax_id        = nullptr; // pinned [MAX_VERIFY_B]
    float*              h_argmax_val       = nullptr; // pinned [MAX_VERIFY_B]
    float*              h_argmax_val2      = nullptr; // pinned [MAX_VERIFY_B]
    CandBlock*          d_cands            = nullptr; // [MAX_VERIFY_B, CAND_BLOCKS]
    CandBlock*          h_cands            = nullptr; // pinned [MAX_VERIFY_B, CAND_BLOCKS]
    float*              h_draft_logits     = nullptr; // pinned [n_draft_rows_cap + moved rows], one per row of the draft head
    std::vector<int32_t> draft_ids;                   // the token id of each, -1 for a free row
    std::vector<float*> gdp_conv_state;  // slices into gdp_conv_state_buf
    std::vector<float*> gdp_state;       // slices into gdp_state_buf

    // Native MTP (1-layer Split-Q8 KV + single-stream buffers; allocated ONLY if model.has_mtp())
    int8_t*   mtp_k_q       = nullptr;   // [max_ctx, HD]
    uint16_t* mtp_k_d       = nullptr;   // [max_ctx, HD / 32]
    int8_t*   mtp_v_q       = nullptr;   // [max_ctx, HD]
    uint16_t* mtp_v_d       = nullptr;   // [max_ctx, HD / 32]
    int8_t*   mtp_k_idx_q   = nullptr;   // [max_ctx, IDX_DIM]
    uint16_t* mtp_k_idx_d   = nullptr;   // [max_ctx, IDX_DIM / 32]
    float*    mtp_h_save    = nullptr;   // [MAX_VERIFY_B, N]
    float*    mtp_h_cur     = nullptr;   // [N]
    float*    mtp_h_draft   = nullptr;   // [N]
    int32_t*  h_mtp_args    = nullptr;   // mapped [2]: [0]=tok, [1]=mtp_pos
    int32_t*  d_mtp_args    = nullptr;
    int32_t*  h_mtp_sync_toks = nullptr; // mapped [MAX_VERIFY_B]
    int32_t*  d_mtp_sync_toks = nullptr;
    int32_t*  d_draft_rows    = nullptr; // [VOCAB_CARD] dynamic shortlist row indices
    int       n_draft_rows_cap = 0;

    static constexpr int PROF_MAX_EV = 768;
    cudaEvent_t prof_ev[PROF_MAX_EV]{};
    int         prof_ev_n = 0;
    int         prof_pf_tokens = 0;
    int         prof_ev_bkt[PROF_MAX_EV]{};

    std::vector<void*> dev_allocs;

    template <typename T>
    T* alloc(size_t count) {
        T* p = nullptr;
        ck(cudaMalloc((void**) &p, count * sizeof(T)), "CardState::alloc");
        dev_allocs.push_back(p);
        return p;
    }

    // With a block (NcEngine's card0_pass_bytes), the large buffers of the passes start inside it, as many as fit.
    uint8_t* pass_block = nullptr;
    size_t   pass_block_bytes = 0, pass_block_used = 0;
    template <typename T>
    T* alloc_pass(size_t count) {
        const size_t bytes = (count * sizeof(T) + 4095) & ~size_t(4095);
        if (bytes > pass_block_bytes - pass_block_used) return alloc<T>(count);
        T* p = reinterpret_cast<T*>(pass_block + pass_block_used);
        pass_block_used += bytes;
        return p;
    }

    // Everything one pass needs for itself. The caller has made the card current.
    void alloc_lane(LaneScratch& ln, int max_ctx, bool has_mtp, bool peer) {
        ck(cudaStreamCreateWithFlags(&ln.stream, cudaStreamNonBlocking), "cudaStreamCreate");
        ln.d_tokens   = alloc<int32_t>(PREFILL_MAX_B);
        ck(cudaHostAlloc((void**) &ln.h_tokens, (size_t) PREFILL_MAX_B * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(h_tokens)");

        ln.streams    = alloc_pass<float>((size_t) PREFILL_MAX_B * HC * N);
        ln.cur        = alloc_pass<float>((size_t) PREFILL_MAX_B * N);
        ln.shortcut   = alloc_pass<float>((size_t) PREFILL_MAX_B * N);
        ln.upd        = alloc_pass<float>((size_t) AR_MAX);
        ln.act_xq      = alloc<int8_t>((size_t) PREFILL_MAX_B * N);
        ln.act_xd      = alloc<float>((size_t) PREFILL_MAX_B * (N / 32));
        ln.w_f16       = nullptr;  // lazy-allocated only if Q8 WMMA fallback runs


        // Unified branch scratch arena: size Layout A dynamically so idx_scores (64 * max_ctx * 4B)
        // stays inside branch_arena even at 256K context (152 MiB vs 136+64=200 MiB spilled -> saves ~48 MiB/lane).
        const int max_pages_est = (max_ctx + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
        auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        size_t layout_a_need = 0;
        auto add_a = [&](size_t cnt, size_t esz) { layout_a_need = align256(layout_a_need) + cnt * esz; };
        add_a((size_t) PREFILL_MAX_B * N_HEAD_CARD * HD, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * HD, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * HD, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * N, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * IDX_HEADS * IDX_DIM, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * IDX_DIM, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * IDX_DIM, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * IDX_HEADS, sizeof(float));
        add_a((size_t) PREFILL_MAX_B * IDX_TOP_K, sizeof(int32_t));
        add_a((size_t) MAX_VERIFY_B * N_HEAD_CARD * MQA_SPLIT_K_V * HD, sizeof(float));
        add_a((size_t) MAX_VERIFY_B * N_HEAD_CARD * MQA_SPLIT_K_V, sizeof(float));
        add_a((size_t) MAX_VERIFY_B * N_HEAD_CARD * MQA_SPLIT_K_V, sizeof(float));
        add_a((size_t) MAX_VERIFY_B * IDX_VERIFY_HIST_BINS, sizeof(uint32_t));
        add_a((size_t) MAX_VERIFY_B * 4, sizeof(uint32_t));
        add_a((size_t) MAX_VERIFY_B * IDX_CAND_CAP, sizeof(int32_t));
        add_a((size_t) MAX_VERIFY_B * IDX_CAND_CAP, sizeof(uint32_t));
        add_a((size_t) MAX_VERIFY_B * (size_t) max_pages_est, sizeof(float));
        add_a(MAX_VERIFY_B, sizeof(float));
        add_a((size_t) IDX_SUB_B * (size_t) max_ctx, sizeof(float));
        const size_t arena_branch_bytes = std::max<size_t>(
            (size_t) 136 << 20,
            (layout_a_need + (((size_t) 1 << 20) - 1)) & ~(((size_t) 1 << 20) - 1));
        constexpr size_t XF16_BYTES = (size_t) PREFILL_MAX_B * FF_DENSE_CARD * sizeof(__half);
        const size_t arena_bytes    = arena_branch_bytes + XF16_BYTES;
        ln.branch_arena = alloc_pass<uint8_t>(arena_bytes);
        ln.x_f16        = reinterpret_cast<__half*>(ln.branch_arena + arena_branch_bytes);

        auto arena_take = [&](size_t& cur_off, size_t count, size_t elem_sz) -> void* {
            cur_off = (cur_off + 255u) & ~size_t(255u);
            if (cur_off + count * elem_sz > arena_branch_bytes) {
                throw std::runtime_error("nemochonk: branch arena overflow");
            }
            void* ptr = ln.branch_arena + cur_off;
            cur_off += count * elem_sz;
            return ptr;
        };

        // Layout A: MQA + Indexer (~87 MiB fixed + 64 * max_ctx * 4B idx_scores)
        {
            size_t off = 0;
            ln.mqa_q     = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * N_HEAD_CARD * HD, sizeof(float)));
            ln.mqa_k     = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * HD, sizeof(float)));
            ln.mqa_v     = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * HD, sizeof(float)));
            ln.idx_q_in  = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * N, sizeof(float)));
            ln.mqa_out   = ln.idx_q_in;  // disjoint lifetimes (mqa_out written only after idx_wq_b)
            ln.idx_q     = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * IDX_HEADS * IDX_DIM, sizeof(float)));
            ln.idx_k_raw = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * IDX_DIM, sizeof(float)));
            ln.idx_k     = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * IDX_DIM, sizeof(float)));
            ln.idx_w        = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * IDX_HEADS, sizeof(float)));
            ln.idx_topk     = static_cast<int32_t*>(arena_take(off, (size_t) PREFILL_MAX_B * IDX_TOP_K, sizeof(int32_t)));
            ln.v_mqa_part_out = static_cast<float*>(arena_take(off, (size_t) MAX_VERIFY_B * N_HEAD_CARD * MQA_SPLIT_K_V * HD, sizeof(float)));
            ln.v_mqa_part_m   = static_cast<float*>(arena_take(off, (size_t) MAX_VERIFY_B * N_HEAD_CARD * MQA_SPLIT_K_V, sizeof(float)));
            ln.v_mqa_part_l   = static_cast<float*>(arena_take(off, (size_t) MAX_VERIFY_B * N_HEAD_CARD * MQA_SPLIT_K_V, sizeof(float)));
            ln.v_idx_hist     = static_cast<uint32_t*>(arena_take(off, (size_t) MAX_VERIFY_B * IDX_VERIFY_HIST_BINS, sizeof(uint32_t)));
            ln.v_idx_meta     = static_cast<uint32_t*>(arena_take(off, (size_t) MAX_VERIFY_B * 4, sizeof(uint32_t)));
            ln.v_idx_cand_i   = static_cast<int32_t*>(arena_take(off, (size_t) MAX_VERIFY_B * IDX_CAND_CAP, sizeof(int32_t)));
            ln.v_idx_cand_u   = static_cast<uint32_t*>(arena_take(off, (size_t) MAX_VERIFY_B * IDX_CAND_CAP, sizeof(uint32_t)));
            max_idx_pages  = (max_ctx + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
            ln.v_idx_page_ub  = static_cast<float*>(arena_take(off, (size_t) MAX_VERIFY_B * (size_t) max_idx_pages, sizeof(float)));
            ln.v_idx_tau_lb   = static_cast<float*>(arena_take(off, MAX_VERIFY_B, sizeof(float)));
            ln.moe_b_n3       = alloc<int32_t>(3);
            const size_t idx_sc_elems = (size_t) IDX_SUB_B * (size_t) max_ctx;
            const size_t idx_sc_off   = (off + 255u) & ~size_t(255u);
            if (idx_sc_off + idx_sc_elems * sizeof(float) <= arena_branch_bytes) {
                ln.idx_scores = static_cast<float*>(arena_take(off, idx_sc_elems, sizeof(float)));
            } else {
                ln.idx_scores = alloc<float>(idx_sc_elems);
            }
        }
        // Layout B: GDP (~80 MiB with in-place tiled Conv1D)
        {
            size_t off = 0;
            constexpr size_t GDP_MAX_TILES = (PREFILL_MAX_B + GDP_CONV_BT - 1) / GDP_CONV_BT;
            ln.gdp_qkv   = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * GDP_C_CARD, sizeof(float)));
            ln.gdp_halo  = static_cast<float*>(arena_take(off, GDP_MAX_TILES * 3 * GDP_C_CARD, sizeof(float)));
            ln.gdp_alpha = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * GDP_H_CARD, sizeof(float)));
            ln.gdp_beta  = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * GDP_R * GDP_H_CARD, sizeof(float)));
            ln.gdp_coef  = static_cast<float4*>(arena_take(off, (size_t) PREFILL_MAX_B * GDP_H_CARD, sizeof(float4)));
            ln.gdp_gate  = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * GDP_H_CARD * GDP_V, sizeof(float)));
            ln.gdp_out   = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * GDP_H_CARD * GDP_V, sizeof(float)));
        }
        // Layout C: Dense FFN (ffn_h [2048 * 6144 * 4B = 48 MiB] at off=0)
        {
            size_t off = 0;
            ln.ffn_h       = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * FF_DENSE_CARD, sizeof(float)));
        }
        // Layout D: MoE (disjoint from Layout C; shexp_h 16 MiB + moe_h_f16 80 MiB + moe_lat_f16 3 MiB + routing/misc ~18 MiB <= 118 MiB)
        {
            size_t off = 0;
            ln.shexp_h     = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * FF_SH_CARD, sizeof(float)));
            ln.moe_h_f16   = static_cast<__half*>(arena_take(off, (size_t) PREFILL_MAX_B * TOPK * FF_EXP_CARD, sizeof(__half)));
            ln.moe_lat_f16 = static_cast<__half*>(arena_take(off, (size_t) PREFILL_MAX_B * MOE_LATENT, sizeof(__half)));
            ln.router_lg   = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * NEXP, sizeof(float)));
            ln.router_prob = static_cast<float*>(arena_take(off, (size_t) MAX_VERIFY_B * NEXP, sizeof(float)));
            ln.d_topk_id   = alloc<int32_t>((size_t) PREFILL_MAX_B * TOPK);
            ln.d_topk_w    = alloc<float>((size_t) PREFILL_MAX_B * TOPK);
            ln.latent_in   = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * MOE_LATENT, sizeof(float)));
            ln.latent_n    = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * MOE_LATENT, sizeof(float)));
            ln.moe_lat_xq  = static_cast<int8_t*>(arena_take(off, (size_t) PREFILL_MAX_B * MOE_LATENT, sizeof(int8_t)));
            ln.moe_lat_xd  = static_cast<float*>(arena_take(off, (size_t) PREFILL_MAX_B * EXP_UP_NB, sizeof(float)));
            // Q8 fallback / B=1 decode never runs concurrently with WMMA moe_h_f16: alias into 80 MiB moe_h_f16 (40 MiB + 5 MiB)
            ln.moe_h_xq    = reinterpret_cast<int8_t*>(ln.moe_h_f16);
            ln.moe_h_xd    = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(ln.moe_h_f16) + ((size_t) 44 << 20));
            ln.moe_dn_part = static_cast<float*>(arena_take(off, TOPK * MOE_LATENT, sizeof(float)));
            ln.moe_n_act   = alloc<int32_t>(1);
            ln.moe_act_exp = alloc<int32_t>(NEXP);
            ln.moe_act_off = alloc<int32_t>(NEXP);
            ln.moe_act_cnt  = alloc<int32_t>(NEXP);
            ln.moe_n_tiles  = alloc<int32_t>(1);
            ln.moe_tile_exp = alloc<int32_t>(MOE_TILE_ENTRIES);
            ln.moe_tile_off = alloc<int32_t>(MOE_TILE_ENTRIES);
            ln.moe_tile_cnt = alloc<int32_t>(MOE_TILE_ENTRIES);
            ln.moe_grp_tk   = alloc<int32_t>((size_t) PREFILL_MAX_B * TOPK);
            ln.moe_grp_w   = alloc<float>((size_t) PREFILL_MAX_B * TOPK);
        }

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (hipblasCreate(&ln.blas) != HIPBLAS_STATUS_SUCCESS ||
            hipblasSetStream(ln.blas, ln.stream) != HIPBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("nemochonk: hipblasCreate/SetStream failed");
        }
#else
        if (cublasCreate(&ln.blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(ln.blas, ln.stream) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("nemochonk: cublasCreate/SetStream failed");
        }
#endif

        ln.d_ar_seq = alloc<uint64_t>(1);
        ck(cudaMemset(ln.d_ar_seq, 0, sizeof(uint64_t)), "memset(d_ar_seq)");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (peer) {
            const size_t pbuf_bytes = (size_t) 2 * AR_CHUNK * sizeof(float);
            const size_t pfl_bytes  = (size_t) 2 * P2P_AR_BLKS * sizeof(uint64_t);
            if (hipExtMallocWithFlags((void**) &ln.p2p_my_buf, pbuf_bytes, hipDeviceMallocFinegrained) != hipSuccess ||
                hipExtMallocWithFlags((void**) &ln.p2p_my_fl,  pfl_bytes,  hipDeviceMallocFinegrained) != hipSuccess) {
                throw std::runtime_error("nemochonk: hipExtMallocWithFlags(finegrained P2P) failed");
            }
            ck(cudaMemset(ln.p2p_my_buf, 0, pbuf_bytes), "zero p2p_my_buf");
            ck(cudaMemset(ln.p2p_my_fl,  0, pfl_bytes),  "zero p2p_my_fl");
        }
#endif
        if (has_mtp) {
            // Alias 72 MiB of MTP prefill buffers onto dead target prefill buffers (streams & branch_arena):
            // mtp_res (0..24 MiB) and mtp_h_in (24..48 MiB) live in streams (72 MiB); mtp_pf_h lives in branch_arena.
            ln.mtp_res     = ln.streams;
            ln.mtp_h_in    = ln.streams + (size_t) PREFILL_MAX_B * N;
            ln.mtp_pf_h    = reinterpret_cast<float*>(ln.branch_arena);
            ln.d_mtp_toks  = alloc<int32_t>(PREFILL_MAX_B);
        }
    }

    void create_pair_events() {
        for (int l = 0; l < NL; ++l) {
            ck(cudaEventCreateWithFlags(&pair_conv_ev[l], cudaEventDisableTiming), "cudaEventCreate(pair)");
            ck(cudaEventCreateWithFlags(&pair_state_ev[l], cudaEventDisableTiming), "cudaEventCreate(pair)");
        }
        ck(cudaEventCreateWithFlags(&pair_end_ev, cudaEventDisableTiming), "cudaEventCreate(pair)");
    }

    ~CardState() {
        cpu_worker.stop();
        (void) cudaSetDevice(dev);
        if (dec_graph_short) (void) cudaGraphExecDestroy(dec_graph_short);
        if (dec_graph_long)  (void) cudaGraphExecDestroy(dec_graph_long);
        for (int b = 0; b <= MAX_VERIFY_B; ++b) {
            for (auto& kind : verify_graph) {
                for (auto& ctx : kind) {
                    if (ctx[b]) (void) cudaGraphExecDestroy(ctx[b]);
                }
            }
        }
        for (int lc = 0; lc < 2; ++lc) {
            for (int cl = 0; cl < 2; ++cl) {
                if (mtp_step_graph[lc][cl]) (void) cudaGraphExecDestroy(mtp_step_graph[lc][cl]);
            }
        }
        if (mtp_kv_graph) (void) cudaGraphExecDestroy(mtp_kv_graph);
        for (int b = 0; b <= MAX_VERIFY_B; ++b) {
            if (mtp_kv_batch_graph[b]) (void) cudaGraphExecDestroy(mtp_kv_batch_graph[b]);
        }
        if (swap_stream) { (void) cudaStreamSynchronize(swap_stream); (void) cudaStreamDestroy(swap_stream); }
        if (swap_done_ev) (void) cudaEventDestroy(swap_done_ev);
        if (moe_stream) { (void) cudaStreamSynchronize(moe_stream); (void) cudaStreamDestroy(moe_stream); }
        if (moe_fork_ev) (void) cudaEventDestroy(moe_fork_ev);
        if (moe_join_ev) (void) cudaEventDestroy(moe_join_ev);
        if (save_stream) (void) cudaStreamDestroy(save_stream);
        if (h_save_pages) (void) cudaFreeHost(h_save_pages);
        if (h_save_ckpt) (void) cudaFreeHost(h_save_ckpt);
        for (int i = 0; i < PROF_MAX_EV; ++i) {
            if (prof_ev[i]) { (void) cudaEventDestroy(prof_ev[i]); prof_ev[i] = nullptr; }
        }
        for (LaneScratch* ln : {static_cast<LaneScratch*>(this), &lane1}) {
            if (ln->fetch_stream) { (void) cudaStreamSynchronize(ln->fetch_stream); (void) cudaStreamDestroy(ln->fetch_stream); }
            if (ln->fetch_plan_ev) (void) cudaEventDestroy(ln->fetch_plan_ev);
            if (ln->fetch_done_ev) (void) cudaEventDestroy(ln->fetch_done_ev);
        }
        if (draft_moved.q) (void) cudaFree(const_cast<int8_t*>(draft_moved.q));
        if (draft_moved.d) (void) cudaFree(const_cast<uint16_t*>(draft_moved.d));
        draft_moved = {};
        for (void* p : dev_allocs) (void) cudaFree(p);
        for (auto& eb : kv_elastic) eb.release();
        if (h_cpu_mb) (void) cudaFreeHost(h_cpu_mb);
        if (h_pos)    (void) cudaFreeHost(h_pos);
        if (h_dec_args) (void) cudaFreeHost(h_dec_args);
        if (h_verify_args) (void) cudaFreeHost(h_verify_args);
        if (h_mtp_args) (void) cudaFreeHost(h_mtp_args);
        if (h_mtp_sync_toks) (void) cudaFreeHost(h_mtp_sync_toks);
        if (h_step_topk) (void) cudaFreeHost(h_step_topk);
        if (h_pf_hist) (void) cudaFreeHost(h_pf_hist);
        if (h_argmax_id) (void) cudaFreeHost(h_argmax_id);
        if (h_argmax_val) (void) cudaFreeHost(h_argmax_val);
        if (h_cands) (void) cudaFreeHost(h_cands);
        if (h_argmax_val2) (void) cudaFreeHost(h_argmax_val2);
        if (h_draft_logits) (void) cudaFreeHost(h_draft_logits);
        if (h_ar_err) (void) cudaFreeHost(h_ar_err);
        for (int l = 0; l < NL; ++l) {
            if (pair_conv_ev[l])  (void) cudaEventDestroy(pair_conv_ev[l]);
            if (pair_state_ev[l]) (void) cudaEventDestroy(pair_state_ev[l]);
        }
        if (pair_end_ev) (void) cudaEventDestroy(pair_end_ev);
        for (LaneScratch* ln : {static_cast<LaneScratch*>(this), &lane1}) {
            if (ln->h_tokens) (void) cudaFreeHost(ln->h_tokens);
            if (ln->p2p_my_buf) (void) cudaFree(ln->p2p_my_buf);
            if (ln->p2p_my_fl) (void) cudaFree(ln->p2p_my_fl);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (ln->blas) (void) hipblasDestroy(ln->blas);
#else
            if (ln->blas) (void) cublasDestroy(ln->blas);
#endif
            if (ln->stream) (void) cudaStreamDestroy(ln->stream);
        }
    }
};

NcEngine::NcEngine(NcModel& model, int max_ctx, size_t card0_pass_bytes) : model_(model), max_ctx_(max_ctx) {
    if (max_ctx_ <= 0) {
        throw std::runtime_error("nemochonk: max_ctx must be positive");
    }
    prefill_chunk_ = env_int_clamped("FNX_PREFILL_CHUNK", PREFILL_MAX_B, 1, PREFILL_MAX_B);
    mtp_split_head_ = NCARD == 2 && env_int_clamped("FNX_MTP_SPLIT_HEAD", 0, 0, 1) != 0;
    verify_prof_   = (env_int_clamped("FNX_VERIFY_PROF", 0, 0, 1) != 0);
    prefill_prof_  = (env_int_clamped("FNX_PREFILL_PROF", 0, 0, 1) != 0);
    two_stage_idx_ = (env_int_clamped("FNX_IDX_TWO_STAGE", 0, 0, 1) != 0);
    moe_pf_i8_     = (env_int_clamped("FNX_MOE_PF_I8", 0, 0, 1) != 0);
    cpu_experts_   = (env_int_clamped("FNX_CPU_EXPERTS", 1, 0, 1) != 0);
    cpu_threads_per_card_ = std::max(1, env_int_clamped("FNX_CPU_THREADS", 12, 2, 32) / NCARD);
    prefix_cache_on_ = (env_int_clamped("FNX_PREFIX_CACHE", 1, 0, 1) != 0);
    if (prefix_cache_on_) {
        const size_t pc_mib = (size_t) env_int_clamped("FNX_PREFIX_CACHE_MIB", 6144, 64, 65536);
        prefix_cache_ = std::make_unique<NcPrefixCache>(pc_mib << 20);
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    {
        const bool req_ekv = (env_int_clamped("FNX_ELASTIC_KV", 1, 0, 1) != 0);
        if (req_ekv) {
            bool all_ok = true;
            for (int c = 0; c < NCARD; ++c) {
                if (!ElasticBuf::supported(model_.card(c).dev)) { all_ok = false; break; }
            }
            elastic_kv_ = all_ok;
            kv_lend_ = all_ok && env_int_clamped("FNX_KV_LEND", 0, 0, 1) != 0;
            kv_lend_reserve_b_ = (size_t) env_int_clamped("FNX_KV_LEND_RESERVE_MIB", 256, 0, 8192) << 20;
        }
    }
#endif
    const auto& arch = model_.arch();

    // Allocate host-pinned AllReduce buffers & logits buffer
    ck(cudaSetDevice(model_.card(0).dev), "cudaSetDevice(0)");
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaHostAlloc((void**) &ar_in_[c], (size_t) AR_CHUNK * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(ar_in)");
    }
    ck(cudaHostAlloc((void**) &ar_out_, (size_t) AR_CHUNK * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(ar_out)");
    ck(cudaHostAlloc((void**) &host_logits_, (size_t) VOCAB * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(logits)");
    ck(cudaHostAlloc((void**) &host_verify_logits_, (size_t) MAX_VERIFY_B * VOCAB * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(verify_logits)");

    // Probe P2P fine-grained peer push once across all cards (HIP only, FNX_PEER=0 disables)
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(model_.card(c).dev);
        std::string why;
        const PeerDecision pd = peer_decide(std::getenv("FNX_PEER"), PEER_DEFAULT_ON,
                                            [&](std::string& w) { return peer_enable_and_probe(devs, w); });
        peer_on_ = pd.use && NCARD == 2;  // the push kernels exchange between exactly two cards; more use host memory
        if (!pd.line.empty()) std::fprintf(stderr, "nemochonk: %s\n", pd.line.c_str());
    }
#endif

    // The all-reduce through host memory blocks its worker thread, so two passes at once need the peer path.
    pair_prefill_ = peer_on_ && env_int_clamped("FNX_PREFILL_PAIR", nc_fast_paths() ? 1 : 0, 0, 1) != 0;

    // Initialize per-card state & caches
    for (int c = 0; c < NCARD; ++c) {
        cs_[c] = std::make_unique<CardState>();
        CardState& st = *cs_[c];
        st.dev = model_.card(c).dev;
        ck(cudaSetDevice(st.dev), "cudaSetDevice");
        ck(cudaStreamCreateWithFlags(&st.swap_stream, cudaStreamNonBlocking), "cudaStreamCreate(swap)");
        ck(cudaEventCreateWithFlags(&st.swap_done_ev, cudaEventDisableTiming), "cudaEventCreate(swap_done)");
        if (c == 0 && card0_pass_bytes > 0) {
            st.pass_block = st.alloc<uint8_t>(card0_pass_bytes);
            st.pass_block_bytes = card0_pass_bytes;
        }
        st.alloc_lane(st, max_ctx_, model_.has_mtp(), peer_on_);
        if (pair_prefill_) {
            st.alloc_lane(st.lane1, max_ctx_, model_.has_mtp(), peer_on_);
            st.create_pair_events();
        }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (model_.moe_fetch_slots(c) > 0 && strata_wmma_gfx11_device()) {
            st.alloc_fetch(st, model_.moe_fetch_slots(c));
            if (pair_prefill_) st.alloc_fetch(st.lane1, model_.moe_fetch_slots(c));
        }
#endif

        st.d_pos      = st.alloc<int32_t>(1);
        ck(cudaHostAlloc((void**) &st.h_pos, sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(h_pos)");
        ck(cudaHostAlloc((void**) &st.h_dec_args, 2 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(h_dec_args)");
        ck(cudaHostGetDevicePointer((void**) &st.d_dec_args, st.h_dec_args, 0), "cudaHostGetDevicePointer(h_dec_args)");
        ck(cudaHostAlloc((void**) &st.h_verify_args, (size_t) (MAX_VERIFY_B + 2) * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(h_verify_args)");
        ck(cudaHostGetDevicePointer((void**) &st.d_verify_args, st.h_verify_args, 0), "cudaHostGetDevicePointer(h_verify_args)");

        st.idx_hist     = st.alloc<uint32_t>(IDX_HIST_BINS);
        st.idx_meta     = st.alloc<uint32_t>(4);
        st.idx_cand_i   = st.alloc<int32_t>(IDX_CAND_CAP);
        st.idx_cand_u   = st.alloc<uint32_t>(IDX_CAND_CAP);
        st.mqa_part_out = st.alloc<float>((size_t) N_HEAD_CARD * MQA_SPLIT_K * HD);
        st.mqa_part_m   = st.alloc<float>((size_t) N_HEAD_CARD * MQA_SPLIT_K);
        st.mqa_part_l   = st.alloc<float>((size_t) N_HEAD_CARD * MQA_SPLIT_K);
        st.d_hc_done    = st.alloc<uint32_t>(1);
        st.d_hc_ss      = st.alloc<float>(2 * MAX_VERIFY_B);
        st.d_mqa_done   = st.alloc<uint32_t>(1);
        ck(cudaMemset(st.d_hc_done, 0, sizeof(uint32_t)), "zero d_hc_done");
        ck(cudaMemset(st.d_hc_ss, 0, 2 * MAX_VERIFY_B * sizeof(float)), "zero d_hc_ss");
        ck(cudaMemset(st.d_mqa_done, 0, sizeof(uint32_t)), "zero d_mqa_done");

        st.d_step_topk = st.alloc<int32_t>((size_t) MAX_VERIFY_B * NL * TOPK);
        ck(cudaHostAlloc((void**) &st.h_step_topk, (size_t) MAX_VERIFY_B * NL * TOPK * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(step_topk)");
        st.moe_pf_hist = st.alloc<uint32_t>((size_t) std::max(1, arch.n_moe_layers) * NEXP);
        ck(cudaHostAlloc((void**) &st.h_pf_hist, (size_t) std::max(1, arch.n_moe_layers) * NEXP * sizeof(uint32_t), cudaHostAllocPortable), "cudaHostAlloc(pf_hist)");

        st.logits     = st.alloc<float>(VOCAB_CARD);

        st.sh_xq       = st.alloc<int8_t>((size_t) MAX_VERIFY_B * FF_DENSE_CARD);
        st.sh_xd       = st.alloc<float>((size_t) MAX_VERIFY_B * (FF_DENSE_CARD / 32));
        st.shortcut_xq = st.alloc<int8_t>((size_t) MAX_VERIFY_B * N);
        st.shortcut_xd = st.alloc<float>((size_t) MAX_VERIFY_B * (N / 32));
        st.use_decode_graph = !verify_prof_ && peer_on_ && (env_int_clamped("FNX_DECODE_GRAPH", 1, 0, 1) != 0);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (peer_on_ && !verify_prof_ && arch.n_moe_layers > 0 && env_int_clamped("FNX_VERIFY_FORK", nc_fast_paths() ? 1 : 0, 0, 1) != 0) {
            ck(cudaStreamCreateWithFlags(&st.moe_stream, cudaStreamNonBlocking), "cudaStreamCreate(moe)");
            ck(cudaEventCreateWithFlags(&st.moe_fork_ev, cudaEventDisableTiming), "cudaEventCreate(moe fork)");
            ck(cudaEventCreateWithFlags(&st.moe_join_ev, cudaEventDisableTiming), "cudaEventCreate(moe join)");
            st.vm_router_lg   = st.alloc<float>((size_t) MAX_VERIFY_B * NEXP);
            st.vm_router_prob = st.alloc<float>((size_t) MAX_VERIFY_B * NEXP);
            st.vm_lat_xq      = st.alloc<int8_t>((size_t) MAX_VERIFY_B * MOE_LATENT);
            st.vm_lat_xd      = st.alloc<float>((size_t) MAX_VERIFY_B * EXP_UP_NB);
            st.vm_h_xq        = st.alloc<int8_t>((size_t) MAX_VERIFY_B * TOPK * FF_EXP_CARD);
            st.vm_h_xd        = st.alloc<float>((size_t) MAX_VERIFY_B * TOPK * EXP_DN_NB);
            st.vm_part_dn     = st.alloc<float>((size_t) MAX_VERIFY_B * TOPK * MOE_LATENT);
            st.vm_topk_done   = st.alloc<uint32_t>(1);
            ck(cudaMemset(st.vm_topk_done, 0, sizeof(uint32_t)), "zero topk_done");
        }
#endif
        if ((verify_prof_ || prefill_prof_) && c == 0) {
            for (int i = 0; i < CardState::PROF_MAX_EV; ++i) {
                ck(cudaEventCreate(&st.prof_ev[i]), "cudaEventCreate(prof_ev)");
            }
        }
        ck(cudaHostAlloc((void**) &st.h_ar_err, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(ar_err)");
        *st.h_ar_err = 0;
        ck(cudaHostGetDevicePointer((void**) &st.d_ar_err_host, st.h_ar_err, 0), "cudaHostGetDevicePointer(ar_err)");
        st.d_ar_err = st.alloc<uint32_t>(1);
        ck(cudaMemset(st.d_ar_err, 0, sizeof(uint32_t)), "zero ar_err");
        st.k_cache_q.resize((size_t) arch.n_attn_layers);
        st.k_cache_d.resize((size_t) arch.n_attn_layers);
        st.v_cache_q.resize((size_t) arch.n_attn_layers);
        st.v_cache_d.resize((size_t) arch.n_attn_layers);
        st.k_idx_cache_q.resize((size_t) arch.n_attn_layers);
        st.k_idx_cache_d.resize((size_t) arch.n_attn_layers);
        if (elastic_kv_) {
            st.kv_elastic.reserve((size_t) arch.n_attn_layers * 6);
            auto ereserve = [&](size_t bytes) -> uint8_t* {
                ElasticBuf eb;
                if (!eb.reserve(st.dev, bytes)) {
                    throw std::runtime_error("nemochonk: ElasticBuf::reserve failed for " + std::to_string(bytes) + " bytes");
                }
                uint8_t* p = eb.base();
                st.kv_elastic.push_back(std::move(eb));
                return p;
            };
            for (int a = 0; a < arch.n_attn_layers; ++a) {
                st.k_cache_q[(size_t) a]     = reinterpret_cast<int8_t*>(ereserve((size_t) max_ctx_ * HD));
                st.k_cache_d[(size_t) a]     = reinterpret_cast<uint16_t*>(ereserve((size_t) max_ctx_ * (HD / 32) * sizeof(uint16_t)));
                st.v_cache_q[(size_t) a]     = reinterpret_cast<int8_t*>(ereserve((size_t) max_ctx_ * HD));
                st.v_cache_d[(size_t) a]     = reinterpret_cast<uint16_t*>(ereserve((size_t) max_ctx_ * (HD / 32) * sizeof(uint16_t)));
                st.k_idx_cache_q[(size_t) a] = reinterpret_cast<int8_t*>(ereserve((size_t) max_ctx_ * IDX_DIM));
                st.k_idx_cache_d[(size_t) a] = reinterpret_cast<uint16_t*>(ereserve((size_t) max_ctx_ * (IDX_DIM / 32) * sizeof(uint16_t)));
            }
        } else {
            for (int a = 0; a < arch.n_attn_layers; ++a) {
                st.k_cache_q[(size_t) a]     = st.alloc<int8_t>((size_t) max_ctx_ * HD);
                st.k_cache_d[(size_t) a]     = st.alloc<uint16_t>((size_t) max_ctx_ * (HD / 32));
                st.v_cache_q[(size_t) a]     = st.alloc<int8_t>((size_t) max_ctx_ * HD);
                st.v_cache_d[(size_t) a]     = st.alloc<uint16_t>((size_t) max_ctx_ * (HD / 32));
                st.k_idx_cache_q[(size_t) a] = st.alloc<int8_t>((size_t) max_ctx_ * IDX_DIM);
                st.k_idx_cache_d[(size_t) a] = st.alloc<uint16_t>((size_t) max_ctx_ * (IDX_DIM / 32));
            }
        }

        // Phase 3: Optional coherent pinned mailbox + AVX-512 VNNI CPU expert pool
        if (cpu_experts_) {
            const NcExpertCache& ec = model_.card(c).ecache;
            if (ec.h_pool && ec.h_pool_dev && ec.n_host_slots > 0) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                if (hipHostMalloc((void**) &st.h_cpu_mb, sizeof(CpuMoeMailbox),
                                  hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
                    throw std::runtime_error("nemochonk: hipHostMalloc(CpuMoeMailbox) failed");
                }
#else
                ck(cudaHostAlloc((void**) &st.h_cpu_mb, sizeof(CpuMoeMailbox),
                                 cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(CpuMoeMailbox)");
#endif
                std::memset(st.h_cpu_mb, 0, sizeof(CpuMoeMailbox));
                ck(cudaHostGetDevicePointer((void**) &st.d_cpu_mb, st.h_cpu_mb, 0), "cudaHostGetDevicePointer(CpuMoeMailbox)");
                st.d_cpu_seq    = st.alloc<uint64_t>(1);
                st.d_cpu_n_miss = st.alloc<int32_t>(1);
                ck(cudaMemset(st.d_cpu_seq, 0, sizeof(uint64_t)), "zero d_cpu_seq");
                ck(cudaMemset(st.d_cpu_n_miss, 0, sizeof(int32_t)), "zero d_cpu_n_miss");
                st.cpu_worker.start(st.h_cpu_mb,
                                    reinterpret_cast<const uint8_t*>(ec.h_pool),
                                    (size_t) ec.n_host_slots * EXP_SLOT_BYTES,
                                    cpu_threads_per_card_);
            }
        }
        st.idx_env_min.resize((size_t) arch.n_attn_layers);
        st.idx_env_max.resize((size_t) arch.n_attn_layers);
        for (int a = 0; a < arch.n_attn_layers; ++a) {
            st.idx_env_min[(size_t) a] = st.alloc<uint16_t>((size_t) st.max_idx_pages * IDX_DIM);
            st.idx_env_max[(size_t) a] = st.alloc<uint16_t>((size_t) st.max_idx_pages * IDX_DIM);
        }

        const size_t conv_per_g  = (size_t) 3 * GDP_C_CARD;
        const size_t state_per_g = (size_t) GDP_H_CARD * GDP_D * GDP_V;
        if (arch.n_gdp_layers > 0) {
            st.gdp_conv_state_buf = st.alloc<float>((size_t) arch.n_gdp_layers * conv_per_g);
            st.gdp_state_buf      = st.alloc<float>((size_t) arch.n_gdp_layers * state_per_g);
            st.gdp_conv_bak       = st.alloc<float>((size_t) arch.n_gdp_layers * conv_per_g);
            st.gdp_state_bak      = st.alloc<float>((size_t) arch.n_gdp_layers * state_per_g);
            st.gdp_qkv_save       = st.alloc<float>((size_t) arch.n_gdp_layers * MAX_VERIFY_B * GDP_C_CARD);
            st.gdp_alpha_save     = st.alloc<float>((size_t) arch.n_gdp_layers * MAX_VERIFY_B * GDP_H_CARD);
            st.gdp_beta_save      = st.alloc<float>((size_t) arch.n_gdp_layers * MAX_VERIFY_B * GDP_R * GDP_H_CARD);
        }
        st.gdp_conv_state.resize((size_t) arch.n_gdp_layers);
        st.gdp_state.resize((size_t) arch.n_gdp_layers);
        for (int g = 0; g < arch.n_gdp_layers; ++g) {
            st.gdp_conv_state[(size_t) g] = st.gdp_conv_state_buf + (size_t) g * conv_per_g;
            st.gdp_state[(size_t) g]      = st.gdp_state_buf + (size_t) g * state_per_g;
        }
        if (arch.n_gdp_layers > 0) {
            std::vector<NcGdpLayerPtrs> h_gdp_ptrs((size_t) arch.n_gdp_layers);
            const NcCardW& cw = model_.card(c);
            for (int l = 0; l < NL; ++l) {
                if (!arch.layers[l].is_attn) {
                    const int gi = arch.layers[l].gdp_idx;
                    h_gdp_ptrs[(size_t) gi] = {cw.L[l].gdp_conv1d, cw.L[l].gdp_ssm_a, cw.L[l].gdp_dt_b};
                }
            }
            st.d_gdp_ptrs = st.alloc<NcGdpLayerPtrs>((size_t) arch.n_gdp_layers);
            ck(cudaMemcpy(st.d_gdp_ptrs, h_gdp_ptrs.data(), (size_t) arch.n_gdp_layers * sizeof(NcGdpLayerPtrs), cudaMemcpyHostToDevice), "upload d_gdp_ptrs");
        }
        st.d_argmax_id   = st.alloc<int32_t>(MAX_VERIFY_B);
        st.d_argmax_val  = st.alloc<float>(MAX_VERIFY_B);
        st.d_argmax_val2 = st.alloc<float>(MAX_VERIFY_B);
        ck(cudaHostAlloc((void**) &st.h_argmax_id, (size_t) MAX_VERIFY_B * sizeof(int32_t), cudaHostAllocPortable), "cudaHostAlloc(h_argmax_id)");
        ck(cudaHostAlloc((void**) &st.h_argmax_val, (size_t) MAX_VERIFY_B * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(h_argmax_val)");
        ck(cudaHostAlloc((void**) &st.h_argmax_val2, (size_t) MAX_VERIFY_B * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(h_argmax_val2)");
        if (nc_fast_paths()) {
            st.d_cands = st.alloc<CandBlock>((size_t) MAX_VERIFY_B * CAND_BLOCKS);
            ck(cudaHostAlloc((void**) &st.h_cands, (size_t) MAX_VERIFY_B * CAND_BLOCKS * sizeof(CandBlock), cudaHostAllocPortable), "cudaHostAlloc(h_cands)");
        }

        if (model_.has_mtp()) {
            st.mtp_k_q     = st.alloc<int8_t>((size_t) max_ctx_ * HD);
            st.mtp_k_d     = st.alloc<uint16_t>((size_t) max_ctx_ * (HD / 32));
            st.mtp_v_q     = st.alloc<int8_t>((size_t) max_ctx_ * HD);
            st.mtp_v_d     = st.alloc<uint16_t>((size_t) max_ctx_ * (HD / 32));
            st.mtp_k_idx_q = st.alloc<int8_t>((size_t) max_ctx_ * IDX_DIM);
            st.mtp_k_idx_d = st.alloc<uint16_t>((size_t) max_ctx_ * (IDX_DIM / 32));
            st.mtp_h_save  = st.alloc<float>((size_t) MAX_VERIFY_B * N);
            st.mtp_h_cur   = st.alloc<float>(N);
            st.mtp_h_draft = st.alloc<float>(N);
            ck(cudaHostAlloc((void**) &st.h_mtp_args, 2 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(h_mtp_args)");
            ck(cudaHostGetDevicePointer((void**) &st.d_mtp_args, st.h_mtp_args, 0), "cudaHostGetDevicePointer(h_mtp_args)");
            ck(cudaHostAlloc((void**) &st.h_mtp_sync_toks, (size_t) MAX_VERIFY_B * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(h_mtp_sync_toks)");
            ck(cudaHostGetDevicePointer((void**) &st.d_mtp_sync_toks, st.h_mtp_sync_toks, 0), "cudaHostGetDevicePointer(h_mtp_sync_toks)");
            st.d_draft_rows = st.alloc<int32_t>(VOCAB_CARD);
        }
        if (prefix_cache_) {
            size_t page_b = 0;
            for (const KvSeg& g : kv_page_segments(c)) page_b += g.page_bytes;
            ck(cudaStreamCreateWithFlags(&st.save_stream, cudaStreamNonBlocking), "cudaStreamCreate(save)");
            if (page_b > 0) ck(cudaHostAlloc((void**) &st.h_save_pages, SAVE_PAGES * page_b, cudaHostAllocPortable), "cudaHostAlloc(save pages)");
            ck(cudaHostAlloc((void**) &st.h_save_ckpt, std::max<size_t>(1, ckpt_card_bytes()), cudaHostAllocPortable), "cudaHostAlloc(save ckpt)");
        }
    }

    if (peer_on_) {
        for (int c = 0; c < NCARD; ++c) {
            const int peer = 1 - c;
            cs_[c]->p2p_peer_buf = cs_[peer]->p2p_my_buf;
            cs_[c]->p2p_peer_fl  = cs_[peer]->p2p_my_fl;
            cs_[c]->lane1.p2p_peer_buf = cs_[peer]->lane1.p2p_my_buf;
            cs_[c]->lane1.p2p_peer_fl  = cs_[peer]->lane1.p2p_my_fl;
        }
    }

    // Launch persistent worker threads (one per card)
    for (int c = 0; c < NCARD; ++c) {
        workers_[c] = std::thread(&NcEngine::worker_loop, this, c);
    }
    try {
        reset();
        for (int c = 0; kv_lend_ && c < NCARD; ++c) {
            CardState& st = *cs_[c];
            NcExpertCache& ec = model_.card(c).ecache;
            if (!st.lent_buf.reserve(st.dev, kv_bytes_for(max_ctx_))) continue;
            ck(cudaSetDevice(st.dev), "cudaSetDevice(lend)");
            ec.lent_pool = reinterpret_cast<char*>(st.lent_buf.base());
            ec.exp_to_lent.assign((size_t) ec.total_experts, -1);
            grow_lent(c);
            model_.fill_lent(c, st.stream);
            std::fprintf(stderr, "nemochonk: card %d lends unused KV memory to %d more experts (%.2f GiB)\n",
                         c, ec.n_lent_used.load(), (double) st.lent_buf.mapped_bytes() / (1024.0 * 1024.0 * 1024.0));
        }
    } catch (...) {
        stop_workers();   // a joinable std::thread would end the process before the caller can say why
        throw;
    }
    refresh_vram_cache();
}

void* NcEngine::idle_pass_memory() {
    CardState& st = *cs_[0];
    ck(cudaSetDevice(st.dev), "idle pass memory dev");
    ck(cudaDeviceSynchronize(), "idle pass memory sync");   // the last step of a reply may still run
    return st.pass_block;
}

void NcEngine::stop_workers() {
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
}

static std::array<size_t, 6> kv_layer_bytes(int n_tokens) {   // in the order of CardState::kv_elastic
    const size_t n_t = (size_t) n_tokens;
    return {
        n_t * HD,
        n_t * (HD / 32) * sizeof(uint16_t),
        n_t * HD,
        n_t * (HD / 32) * sizeof(uint16_t),
        n_t * IDX_DIM,
        n_t * (IDX_DIM / 32) * sizeof(uint16_t),
    };
}

NcEngine::~NcEngine() {
    wait_prefix_save();
    if (verify_prof_ || prefill_prof_) dump_and_reset_prof("dtor");
    stop_workers();
    for (int c = 0; c < NCARD; ++c) {   // the model outlives this engine and must not point into its lent memory
        NcExpertCache& ec = model_.card(c).ecache;
        if (!cs_[c]->lent_buf.valid()) continue;
        try {
            shrink_lent(c, 0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "nemochonk: card %d: returning the lent memory failed: %s\n", c, e.what());
        }
        ec.exp_to_lent.clear();
        ec.lent_pool = nullptr;
    }
    for (int c = 0; c < NCARD; ++c) {
        if (ar_in_[c]) (void) cudaFreeHost(ar_in_[c]);
    }
    if (ar_out_) (void) cudaFreeHost(ar_out_);
    if (host_logits_) (void) cudaFreeHost(host_logits_);
    if (host_verify_logits_) (void) cudaFreeHost(host_verify_logits_);
}

#ifdef FNX_NC_FAULT_INJECT
std::atomic<bool> g_fault_card1_forward{false};
std::atomic<bool> g_fault_prefix_save{false};
std::atomic<bool> g_fault_cpu_stall{false};
std::vector<float> g_test_idx_w;
#endif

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
                // A pass that failed may still run on any stream of the card; the KV memory is unmapped below.
                ck(cudaDeviceSynchronize(), "reset card sync");
                st.swap_pending = false;
                if (ar_resync_) {
                    if (st.vm_topk_done) ck(cudaMemsetAsync(st.vm_topk_done, 0, sizeof(uint32_t), st.stream), "reset topk_done");
                    st.cpu_worker.drop_pending();
                }
                if (model_.arch().n_gdp_layers > 0) {
                    ck(cudaMemsetAsync(st.gdp_conv_state_buf, 0,
                                       (size_t) model_.arch().n_gdp_layers * 3 * GDP_C_CARD * sizeof(float), st.stream), "zero conv_state");
                    ck(cudaMemsetAsync(st.gdp_state_buf, 0,
                                       (size_t) model_.arch().n_gdp_layers * GDP_H_CARD * GDP_D * GDP_V * sizeof(float), st.stream), "zero gdp_state");
                }
                if (model_.arch().n_moe_layers > 0) {
                    ck(cudaMemsetAsync(st.moe_pf_hist, 0, (size_t) model_.arch().n_moe_layers * NEXP * sizeof(uint32_t), st.stream), "zero pf_hist");
                }
                ck(cudaMemsetAsync(st.d_ar_err, 0, sizeof(uint32_t), st.stream), "reset ar_err");
                ck(cudaMemsetAsync(st.d_hc_done, 0, sizeof(uint32_t), st.stream), "reset hc_done");
                ck(cudaMemsetAsync(st.d_hc_ss, 0, 2 * MAX_VERIFY_B * sizeof(float), st.stream), "reset hc_ss");
                ck(cudaMemsetAsync(st.d_mqa_done, 0, sizeof(uint32_t), st.stream), "reset mqa_done");
                ck(cudaStreamSynchronize(st.stream), "reset sync");
                if (ar_resync_) {
                    const uint64_t seq = ar_epoch_ << 32;  // above every tag used so far, so an old flag cannot match
                    ck(cudaMemcpy(st.d_ar_seq, &seq, sizeof(seq), cudaMemcpyHostToDevice), "resync ar_seq");
                    if (st.lane1.d_ar_seq) ck(cudaMemcpy(st.lane1.d_ar_seq, &seq, sizeof(seq), cudaMemcpyHostToDevice), "resync ar_seq lane1");
                }
                if (elastic_kv_) {
                    const auto keep = kv_layer_bytes(reset_keep_tokens_);
                    for (size_t i = 0; i < st.kv_elastic.size(); ++i) st.kv_elastic[i].trim(i < st.kv_elastic.size() / 6 * 6 ? keep[i % 6] : 0);
                }
            } else if (cmd == Cmd::RollbackVerify) {
                rollback_gdp_card(c, cur_rollback_keep_);
            } else if (cmd == Cmd::PromotePrefill) {
                CardState& st = *cs_[c];
                if (st.swap_pending) {
                    ck(cudaStreamSynchronize(st.swap_stream), "sync swap_stream");
                    st.swap_pending = false;
                }
                if (model_.arch().n_moe_layers > 0) {
                    const size_t hb = (size_t) model_.arch().n_moe_layers * NEXP * sizeof(uint32_t);
                    ck(cudaMemcpyAsync(st.h_pf_hist, st.moe_pf_hist, hb, cudaMemcpyDeviceToHost, st.stream), "pf_hist D2H");
                    ck(cudaStreamSynchronize(st.stream), "pf_hist sync");
                    if (kv_lend_) grow_lent(c);
                    model_.promote_hot_from_prefill(c, st.h_pf_hist, cur_promote_swaps_, st.stream);
                    if (kv_lend_) model_.fill_lent(c, st.stream);
                    ck(cudaMemsetAsync(st.moe_pf_hist, 0, hb, st.stream), "zero pf_hist");
                    ck(cudaStreamSynchronize(st.stream), "pf promote sync");
                }
            } else if (cmd == Cmd::Forward) {
#ifdef FNX_NC_FAULT_INJECT
                if (c == 1 && g_fault_card1_forward.exchange(false)) throw std::runtime_error("injected fault on card 1");
#endif
                run_forward_card(c, cur_tokens_, cur_batch_, cur_pos_, cur_need_logits_);
            } else if (cmd == Cmd::MtpDraft) {
                run_mtp_draft_card(c);
            } else if (cmd == Cmd::MtpSyncVerify) {
                run_mtp_sync_verify_card(c, true);
            } else if (cmd == Cmd::MtpSyncOne) {
                run_mtp_sync_one_card(c);
            } else if (cmd == Cmd::RollbackAndMtpSync) {
                if (cur_rollback_keep_ < verify_B_) {
                    rollback_gdp_card(c, cur_rollback_keep_, false);
                }
                run_mtp_sync_verify_card(c, true);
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

void NcEngine::allreduce_card(int c, float* d_buf, int count, int& call_id) {
    CardState& st = *cs_[c];
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    const int step = (peer_on_ && count >= 8 * N && (count & 7) == 0) ? AR_CHUNK_F16 : AR_CHUNK;
#else
    const int step = AR_CHUNK;
#endif
    for (int off = 0; off < count; off += step) {
        if ((uint64_t) call_id >= P2P_AR_TAG_STRIDE) {
            throw std::runtime_error("nemochonk: allreduce call_id exceeded P2P_AR_TAG_STRIDE");
        }
        const int n = std::min(step, count - off);
        const int cid = call_id++;
        float* ptr = d_buf + off;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (peer_on_) {
            cudaStream_t s = st.stream;
            if (n >= 8 * N && (n & 1) == 0) {
                k_p2p_allreduce_f16<<<P2P_AR_BLKS, 256, 0, s>>>(
                    ptr, n, c,
                    st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, cid, st.d_ar_err);
            } else {
                const int nblk = std::min(P2P_AR_BLKS, (n + 255) / 256);
                k_p2p_allreduce_f32<<<nblk, 256, 0, s>>>(
                    ptr, n, c,
                    st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, cid, st.d_ar_err);
            }
            continue;
        }
#else
        (void) cid;
#endif
        const size_t bytes = (size_t) n * sizeof(float);
        ck(cudaMemcpyAsync(ar_in_[c], ptr, bytes, cudaMemcpyDeviceToHost, st.stream), "ar D2H");
        ck(cudaStreamSynchronize(st.stream), "ar sync");
        if (!bar_.wait(NCARD)) {
            throw std::runtime_error("nemochonk: peer worker aborted during allreduce");
        }
        if (c == 0) {
            const float* __restrict__ p0 = ar_in_[0];
            const float* __restrict__ p1 = ar_in_[1];
            float* __restrict__ dst = ar_out_;
            if constexpr (NCARD == 2) {
                for (int i = 0; i < n; ++i) dst[i] = p0[i] + p1[i];
            } else {
                for (int i = 0; i < n; ++i) {
                    float s = p0[i];
                    for (int k = 1; k < NCARD; ++k) s += ar_in_[k][i];
                    dst[i] = s;
                }
            }
        }
        if (!bar_.wait(NCARD)) {
            throw std::runtime_error("nemochonk: peer worker aborted after allreduce");
        }
        ck(cudaMemcpyAsync(ptr, ar_out_, bytes, cudaMemcpyHostToDevice, st.stream), "ar H2D");
    }
}

void NcEngine::allreduce_hc_write_card(int c, const HcMix9& mix, const HcVec3& hw, int B, int upd_stride, int& call_id) {
    CardState& st = *cs_[c];
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_ && B == 1 && upd_stride == N) {
        k_p2p_allreduce_f32_hc_write<<<12, 256, 0, st.stream>>>(
            st.streams, mix, hw, st.upd, c,
            st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
            AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, call_id++, st.d_ar_err);
        return;
    }
#endif
    allreduce_card(c, st.upd, B * upd_stride, call_id);
    k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, st.stream>>>(
        st.streams, mix, hw, st.upd, upd_stride);
}

constexpr int SHORT_MOE_MAX_B = 384;   // up to here k_mxfp4_moe_down_short is faster than the tile kernel

// Prefill passes that k_short_gemm_wmma computes: past the verify batch sizes, up to where the long-prompt kernels catch up.
static bool short_gemm_fits(int B, int n_out) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return nc_fast_paths() && B > MAX_VERIFY_B && B <= (n_out <= 2304 ? 1024 : 512) && strata_wmma_gfx11_device();
#else
    (void) B; (void) n_out;
    return false;
#endif
}

// The GEMMs of a pass with B tokens read their input as fp16.
static bool gemm_takes_f16(int B) { return B >= 32 || short_gemm_fits(B, N); }

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
template <bool Q8>
static void short_gemm(cudaStream_t s, const __half* x, const void* W, const uint16_t* W_d, float* y, int B, int n_out, int n_in,
                       int y_stride, float scale = 1.0f, bool add_to_y = false, bool apply_relu2 = false) {
    const int tiles = (B + 63) / 64, per_tile = (B + tiles - 1) / tiles;
    auto run = [&](auto tile) {
        constexpr int BM = decltype(tile)::value;
        k_short_gemm_wmma<BM, Q8><<<dim3((unsigned) ((B + BM - 1) / BM), (unsigned) ((n_out + SHORT_GEMM_ROWS - 1) / SHORT_GEMM_ROWS)), 256, 0, s>>>(
            x, W, W_d, y, B, n_out, n_in, y_stride, scale, add_to_y, apply_relu2);
    };
    if (per_tile <= 32) run(std::integral_constant<int, 32>{});
    else if (per_tile <= 48) run(std::integral_constant<int, 48>{});
    else run(std::integral_constant<int, 64>{});
}
#endif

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
    if (B >= 2 && B <= MAX_VERIFY_B && (n_in & 31) == 0) {
        const int8_t* xq = xq_custom ? xq_custom : st.act_xq;
        const float*  xd = xd_custom ? xd_custom : st.act_xd;
        if (!x_ready_q8 && !xq_custom) {
            const int nb = n_in >> 5;
            k_quantize_q8_1_batch<<<dim3((unsigned) ((nb + 3) / 4), (unsigned) B), 128, 0, s>>>(x, st.act_xq, st.act_xd, n_in, nb);
        }
        const int rows_w = (B <= 4) ? 2 : 1;
        const int grid = (n_out + 8 * rows_w - 1) / (8 * rows_w);
        switch (B) {
            case 2: k_q8s_gemm_small_b_sudot4<2><<<grid, 256, 0, s>>>(W.q, W.d, xq, xd, y, n_in, n_out, 2, y_stride, y_offset, scale, add_to_y, apply_relu2); break;
            case 3: k_q8s_gemm_small_b_sudot4<3><<<grid, 256, 0, s>>>(W.q, W.d, xq, xd, y, n_in, n_out, 3, y_stride, y_offset, scale, add_to_y, apply_relu2); break;
            case 4: k_q8s_gemm_small_b_sudot4<4><<<grid, 256, 0, s>>>(W.q, W.d, xq, xd, y, n_in, n_out, 4, y_stride, y_offset, scale, add_to_y, apply_relu2); break;
            case 5: k_q8s_gemm_small_b_sudot4<5><<<grid, 256, 0, s>>>(W.q, W.d, xq, xd, y, n_in, n_out, 5, y_stride, y_offset, scale, add_to_y, apply_relu2); break;
            case 6: k_q8s_gemm_small_b_sudot4<6><<<grid, 256, 0, s>>>(W.q, W.d, xq, xd, y, n_in, n_out, 6, y_stride, y_offset, scale, add_to_y, apply_relu2); break;
            case 7: k_q8s_gemm_small_b_sudot4<7><<<grid, 256, 0, s>>>(W.q, W.d, xq, xd, y, n_in, n_out, 7, y_stride, y_offset, scale, add_to_y, apply_relu2); break;
            default: k_q8s_gemm_small_b_sudot4<8><<<grid, 256, 0, s>>>(W.q, W.d, xq, xd, y, n_in, n_out, B, y_stride, y_offset, scale, add_to_y, apply_relu2); break;
        }
        return;
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (short_gemm_fits(B, n_out) && (n_in & 31) == 0) {
        if (!x_ready_f16) k_f32_to_f16_batch<<<grid_256(B * n_in), 256, 0, s>>>(x, st.x_f16, B * n_in);
        short_gemm<true>(s, st.x_f16, W.q, W.d, y + y_offset, B, n_out, n_in, y_stride, scale, add_to_y, apply_relu2);
        return;
    }
    if (nc_fast_paths() && B >= 64 && n_out < 128 && (n_in & 63) == 0 && y_offset == 0 && y_stride == n_out && scale == 1.0f && !add_to_y && !apply_relu2 &&
        strata_wmma_gfx11_device()) {   // the GDP gates: a handful of rows
        if (!x_ready_f16) {
            k_f32_to_f16_batch<<<grid_256(B * n_in), 256, 0, s>>>(x, st.x_f16, B * n_in);
        }
        if (strata_pf_hcdown_q8_f16_nk(reinterpret_cast<const uint16_t*>(st.x_f16), W.q, W.d, y, B, n_out, n_in, s)) return;
        if (x_ready_f16) throw std::runtime_error("nemochonk: the wmma GEMM did not run, and x is only there as fp16");
    }
#endif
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
            if (!st.w_f16) st.w_f16 = st.alloc<__half>((size_t) FF_DENSE_CARD * N);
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
        if (!st.w_f16) st.w_f16 = st.alloc<__half>((size_t) FF_DENSE_CARD * N);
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
    k_embd_init_streams_batch<false><<<dim3((unsigned) grid_256(N), 1), 256, 0, s>>>(
        model_.embd_dev_ptr(c), nullptr, st.d_dec_args, st.streams);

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
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                cur_ready = true;
            } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp == 0) {
                const NcLayerW& lw_n = cw.L[l + 1];
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                    lw_n.hc_attn_read, lw_n.attn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                cur_ready = true;
            } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp > 0) {
                const NcLayerW& lw_n = cw.L[l + 1];
                k_p2p_allreduce_f32_hc_write_rmsnorm_pair_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                    lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                    lw_n.hc_moe_read, lw_n.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
                    arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                pair_ready = true;
            } else if (l == NL - 1 && need_logits) {
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                    cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                head_ready = true;
            } else {
                k_p2p_allreduce_f32_hc_write_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd, c,
                    st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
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

                k_mqa_ln_store_kv_q8_decode<<<1, 256, 0, s>>>(
                    st.mqa_k, st.mqa_v, st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b, arch.ln_eps,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                    st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai], st.d_dec_args + 1);
                if (two_stage_idx_) {
                    k_idx_env_update_dpos<1><<<2, 128, 0, s>>>(
                        st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.idx_env_min[(size_t) ai], st.idx_env_max[(size_t) ai], st.d_dec_args + 1);
                }

                k_mqa_split_kv_shared_q8_decode<false><<<MQA_SPLIT_K, 256, 0, s>>>(
                    st.mqa_q,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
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

                k_mqa_ln_store_kv_q8_and_idx_q_ln_q8_decode<<<2, 512, 0, s>>>(
                    st.mqa_k, st.mqa_v, st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                    st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai], st.d_dec_args + 1,
                    st.cur, lw.idx_q_norm, lw.idx_q_norm_b, arch.ln_eps, st.sh_xq, st.sh_xd,
                    two_stage_idx_ ? st.v_idx_hist : st.idx_hist,
                    two_stage_idx_ ? st.v_idx_meta : st.idx_meta);
                gemm_q8s(st, lw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, 1, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false, true, false, st.sh_xq, st.sh_xd);

                if (two_stage_idx_) {
                    k_idx_env_update_dpos<1><<<2, 128, 0, s>>>(
                        st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.idx_env_min[(size_t) ai], st.idx_env_max[(size_t) ai], st.d_dec_args + 1);
                    k_idx_page_ub_batch<1><<<dim3((unsigned) ((st.max_idx_pages + 7) / 8), 1), 256, 0, s>>>(
                        st.idx_q, st.idx_w, st.idx_env_min[(size_t) ai], st.idx_env_max[(size_t) ai],
                        st.d_dec_args + 1, st.max_idx_pages, st.v_idx_page_ub);
                    k_idx_seed_tau_batch<1><<<1, 256, 0, s>>>(
                        st.idx_q, st.idx_w, st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.d_dec_args + 1, st.max_idx_pages, st.v_idx_page_ub, st.v_idx_tau_lb);
                    k_idx_scores_pruned_and_hist_q8_batch<1><<<256, 256, 0, s>>>(
                        st.idx_q, st.idx_w, st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.v_idx_page_ub, st.v_idx_tau_lb, st.max_idx_pages,
                        st.idx_scores, max_ctx_, st.d_dec_args + 1, st.v_idx_hist);
                    k_indexer_hist_thresh_batch<<<1, 512, 0, s>>>(
                        st.v_idx_hist, st.d_dec_args + 1, st.v_idx_meta);
                    k_idx_filter_pruned_batch<<<dim3(64, 1), 256, 0, s>>>(
                        st.idx_scores, st.v_idx_page_ub, st.v_idx_tau_lb, st.max_idx_pages, max_ctx_,
                        st.d_dec_args + 1, st.v_idx_meta, st.idx_topk, st.v_idx_cand_i, st.v_idx_cand_u);
                    k_indexer_finish_batch<<<1, 1024, 0, s>>>(
                        st.idx_scores, max_ctx_, st.d_dec_args + 1, st.v_idx_meta,
                        st.v_idx_cand_i, st.v_idx_cand_u, st.idx_topk, st.v_idx_page_ub, st.v_idx_tau_lb, st.max_idx_pages);
                } else {
                    k_indexer_scores_and_hist_q8_decode<<<512, 128, 0, s>>>(
                        st.idx_q, st.idx_w, st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.idx_scores, st.d_dec_args + 1, st.idx_hist);
                    k_indexer_hist_thresh_decode<<<1, 1024, 0, s>>>(st.idx_hist, st.d_dec_args + 1, st.idx_meta);
                    k_indexer_filter_decode<<<64, 256, 0, s>>>(
                        st.idx_scores, st.d_dec_args + 1, st.idx_meta, st.idx_topk, st.idx_cand_i, st.idx_cand_u);
                    k_indexer_finish_decode<<<1, 1024, 0, s>>>(
                        st.idx_scores, st.d_dec_args + 1, st.idx_meta, st.idx_cand_i, st.idx_cand_u, st.idx_topk);
                }

                k_mqa_split_kv_shared_q8_decode<true><<<MQA_SPLIT_K, 256, 0, s>>>(
                    st.mqa_q,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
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
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                cur_ready = true;
            } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp > 0) {
                const NcLayerW& lw_n = cw.L[l + 1];
                k_p2p_allreduce_f32_hc_write_rmsnorm_pair_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                    lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                    lw_n.hc_moe_read, lw_n.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
                    arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                pair_ready = true;
            } else if (l == NL - 1 && need_logits) {
                k_p2p_allreduce_f32_hc_write_rmsnorm_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                    cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
                    c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                head_ready = true;
            } else {
                k_p2p_allreduce_f32_hc_write_1blk<<<1, 1024, 0, s>>>(
                    st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd, c,
                    st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
            }
        } else if (lm.ffn_exp > 0) {
            cur_ready = false;
            int32_t* topk_id_ptr = st.d_step_topk + lm.moe_idx * TOPK;
            constexpr int PREP_BLKS = ((NEXP + 15) / 16) + (FF_SH_CARD / 32) + (MOE_LATENT / 32);
            k_moe_prep_3way_decode<<<PREP_BLKS, 256, 0, s>>>(
                lw.ffn_gate_inp, lw.exp_probs_b, st.shortcut, arch.router_bias_on_logits,
                st.router_lg, st.router_prob,
                lw.ffn_up_shexp.q, lw.ffn_up_shexp.d, st.act_xq, st.act_xd, st.sh_xq, st.sh_xd,
                lw.ffn_latent_down.q, lw.ffn_latent_down.d, st.shortcut_xq, st.shortcut_xd, st.moe_lat_xq, st.moe_lat_xd);

            k_router_topk_and_shexp_down_decode<<<1 + (N / 16), 256, 0, s>>>(
                st.router_lg, st.router_prob, arch.expert_norm, arch.expert_scale, topk_id_ptr, st.d_topk_w,
                lw.ffn_down_shexp.q, lw.ffn_down_shexp.d, st.sh_xq, st.sh_xd, st.upd);

            if (cpu_experts_ && st.h_cpu_mb) {
                const NcExpertCache& ec = model_.card(c).ecache;
                const uintptr_t hpd = (uintptr_t) ec.h_pool_dev;
                const size_t hpb    = (size_t) ec.n_host_slots * EXP_SLOT_BYTES;
                k_cpu_moe_kick<1><<<1, 128, 0, s>>>(
                    lw.d_ep_up, topk_id_ptr, st.d_topk_w, st.moe_lat_xq, st.moe_lat_xd,
                    hpd, hpb, st.d_cpu_mb, st.d_cpu_seq, st.d_cpu_n_miss);
                k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3((unsigned) (FF_EXP_CARD / 32), TOPK), 256, 0, s>>>(
                    lw.d_ep_up, topk_id_ptr, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd, hpd, hpb);
                k_mxfp4_moe_down_q8_decode_10<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), TOPK), 128, 0, s>>>(
                    lw.d_ep_dn, topk_id_ptr, st.d_topk_w, st.moe_h_xq, st.moe_h_xd, st.moe_dn_part, hpd + EXP_UP_BYTES, hpb);
                k_cpu_moe_wait_accum<<<1, 256, 0, s>>>(
                    st.d_cpu_mb, st.d_cpu_seq, st.d_cpu_n_miss, st.moe_dn_part, st.d_ar_err);
            } else {
                k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3((unsigned) (FF_EXP_CARD / 32), TOPK), 256, 0, s>>>(
                    lw.d_ep_up, topk_id_ptr, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
                k_mxfp4_moe_down_q8_decode_10<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), TOPK), 128, 0, s>>>(
                    lw.d_ep_dn, topk_id_ptr, st.d_topk_w, st.moe_h_xq, st.moe_h_xd, st.moe_dn_part);
            }

            k_p2p_allreduce_f32_moe_latent_q8_decode<TOPK><<<1, 1024, 0, s>>>(
                st.upd, st.moe_dn_part, lw.ffn_routed_norm, arch.rms_eps, st.moe_lat_xq, st.moe_lat_xd, c,
                st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);

            k_q8s_gemv_add_hc_write_decode<<<N / 16, 256, 0, s>>>(
                lw.ffn_latent_up.q, lw.ffn_latent_up.d, st.moe_lat_xq, st.moe_lat_xd,
                MOE_LATENT, st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd);
        }
    }

    if (need_logits || model_.has_mtp()) {
        if (!head_ready) {
            k_hc_read_rmsnorm_q8_decode<<<1, 512, 0, s>>>(
                st.streams, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
        }
        if (model_.has_mtp()) {
            ck(cudaMemcpyAsync(st.mtp_h_save, st.cur, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp h_save dec");
        }
        if (need_logits) {
            gemm_q8s(st, cw.output_w, st.cur, st.logits, N, VOCAB_CARD, 1, VOCAB_CARD, 0, 1.0f, false, false, true);
            ck(cudaMemcpyAsync(host_logits_ + (size_t) c * VOCAB_CARD, st.logits,
                               (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H");
        }
    }
    if (arch.n_moe_layers > 0) {
        ck(cudaMemcpyAsync(st.h_step_topk, st.d_step_topk,
                           (size_t) arch.n_moe_layers * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "step_topk D2H");
    }
    k_report_err<<<1, 1, 0, s>>>(st.d_ar_err, st.d_ar_err_host);
}

template <int B_VAL>
void NcEngine::run_forward_verify_body(int c, bool long_ctx, VerifyOut out_kind) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;
    int ar_call = 0;
    const bool do_prof = (verify_prof_ && c == 0);
    auto prof_mark = [&](int bkt) {
        if (do_prof && st.prof_ev_n < CardState::PROF_MAX_EV) {
            (void) cudaEventRecord(st.prof_ev[st.prof_ev_n], s);
            st.prof_ev_bkt[st.prof_ev_n] = bkt;
            st.prof_ev_n++;
        }
    };

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_) {
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
#endif
    // The experts read the streams as they are before the layer's attention or GDP branch, so they can run next to it.
    const bool fork = st.moe_stream && !do_prof;
    float*  router_lg   = fork ? st.vm_router_lg   : st.router_lg;
    float*  router_prob = fork ? st.vm_router_prob : st.router_prob;
    int8_t* lat_xq      = fork ? st.vm_lat_xq      : st.moe_lat_xq;
    float*  lat_xd      = fork ? st.vm_lat_xd      : st.moe_lat_xd;
    int8_t* h_xq        = fork ? st.vm_h_xq        : st.moe_h_xq;
    float*  h_xd        = fork ? st.vm_h_xd        : st.moe_h_xd;
    float*  v_part_dn   = fork ? st.vm_part_dn
                               : reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(st.moe_h_f16) + ((size_t) 48 << 20));
    auto run_experts = [&](const NcLayerMeta& lm, const NcLayerW& lw, cudaStream_t q) {
        (void) lm;
        if (cpu_experts_ && st.h_cpu_mb) {
            const NcExpertCache& ec = model_.card(c).ecache;
            const uintptr_t hpd = (uintptr_t) ec.h_pool_dev;
            const size_t hpb    = (size_t) ec.n_host_slots * EXP_SLOT_BYTES;
            if (!fork) k_cpu_moe_kick<B_VAL><<<1, 128, 0, q>>>(
                lw.d_ep_up, st.d_topk_id, st.d_topk_w, lat_xq, lat_xd,
                hpd, hpb, st.d_cpu_mb, st.d_cpu_seq, st.d_cpu_n_miss);
            k_mxfp4_moe_up_relu2_q8_out_batch<B_VAL><<<SMALL_B_GROUPS, 256, 0, q>>>(
                lw.d_ep_up, st.d_topk_id, lat_xq, lat_xd, h_xq, h_xd, hpd, hpb);
            k_mxfp4_moe_down_q8_batch_10<B_VAL><<<SMALL_B_GROUPS, 128, 0, q>>>(
                lw.d_ep_dn, st.d_topk_id, st.d_topk_w, h_xq, h_xd, v_part_dn, hpd + EXP_UP_BYTES, hpb);
            if (!fork) k_cpu_moe_wait_accum<<<1, 256, 0, q>>>(
                st.d_cpu_mb, st.d_cpu_seq, st.d_cpu_n_miss, v_part_dn, st.d_ar_err);
        } else {
            k_mxfp4_moe_up_relu2_q8_out_batch<B_VAL><<<SMALL_B_GROUPS, 256, 0, q>>>(
                lw.d_ep_up, st.d_topk_id, lat_xq, lat_xd, h_xq, h_xd);
            k_mxfp4_moe_down_q8_batch_10<B_VAL><<<SMALL_B_GROUPS, 128, 0, q>>>(
                lw.d_ep_dn, st.d_topk_id, st.d_topk_w, h_xq, h_xd, v_part_dn);
        }
    };
    bool cur_ready  = false;
    bool pair_ready = false;
    bool head_ready = false;
    prof_mark(0);
    k_embd_init_streams_batch<false><<<dim3((unsigned) grid_256(N), (unsigned) B_VAL), 256, 0, s>>>(
        model_.embd_dev_ptr(c), nullptr, st.d_verify_args, st.streams);
    constexpr int MOE_UPD_STRIDE = N + MOE_LATENT;
    for (int l = 0; l < NL; ++l) {
        const NcLayerMeta& lm = arch.layers[l];
        const NcLayerW& lw = cw.L[l];
        if (l > 0) prof_mark(0);

        if (lm.ffn_exp > 0) {
            if (!pair_ready) {
                k_hc_read_rmsnorm_q8_pair_batch<<<B_VAL, 512, 0, s>>>(
                    st.streams, lw.hc_attn_read, lw.attn_norm,
                    lw.hc_moe_read, lw.ffn_pre_exp_norm, arch.rms_eps,
                    st.cur, st.act_xq, st.act_xd,
                    st.shortcut, st.shortcut_xq, st.shortcut_xd);
            }
            pair_ready = false;
            cur_ready = false;
        } else {
            if (!cur_ready) {
                k_hc_read_rmsnorm_q8_batch<<<B_VAL, 512, 0, s>>>(
                    st.streams, lw.hc_attn_read, lw.attn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
            }
            pair_ready = false;
            cur_ready = false;
        }

        if (fork && lm.ffn_exp > 0) {
            cudaStream_t q = st.moe_stream;
            ck(cudaEventRecord(st.moe_fork_ev, s), "moe fork record");
            ck(cudaStreamWaitEvent(q, st.moe_fork_ev, 0), "moe fork wait");
            k_moe_prep_3way_batch<B_VAL, 1><<<((NEXP + 7) / 8) + (MOE_LATENT / 32), 256, 0, q>>>(
                lw.ffn_gate_inp, lw.exp_probs_b, st.shortcut, arch.router_bias_on_logits, router_lg, router_prob,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                lw.ffn_latent_down.q, lw.ffn_latent_down.d, st.shortcut_xq, st.shortcut_xd, lat_xq, lat_xd);
            const NcExpertCache& ec = model_.card(c).ecache;
            k_router_topk_kick_batch<B_VAL><<<B_VAL, 512, 0, q>>>(
                router_lg, router_prob, arch.expert_norm, arch.expert_scale, st.d_topk_id, st.d_topk_w,
                st.d_step_topk + (size_t) lm.moe_idx * B_VAL * TOPK, st.vm_topk_done,
                lw.d_ep_up, lat_xq, lat_xd, (uintptr_t) ec.h_pool_dev, (size_t) ec.n_host_slots * EXP_SLOT_BYTES,
                cpu_experts_ ? st.d_cpu_mb : nullptr, st.d_cpu_seq, st.d_cpu_n_miss);
            run_experts(lm, lw, q);
            ck(cudaEventRecord(st.moe_join_ev, q), "moe join record");
        }

        const bool has_ffn = (lm.ffn_dense > 0 || lm.ffn_exp > 0);
        auto emit_p2p_after_attn = [&]() {
            if (peer_on_) {
                if (has_ffn) {
                    k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk<false><<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                        lw.hc_ffn_read, lw.ffn_norm, st.cur, st.act_xq, st.act_xd,
                        HcVec3{}, nullptr, nullptr, nullptr, nullptr,
                        arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                    cur_ready = true;
                } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp == 0) {
                    const NcLayerW& lw_n = cw.L[l + 1];
                    k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk<false><<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                        lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                        HcVec3{}, nullptr, nullptr, nullptr, nullptr,
                        arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                    cur_ready = true;
                } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp > 0) {
                    const NcLayerW& lw_n = cw.L[l + 1];
                    k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk<true><<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                        lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                        lw_n.hc_moe_read, lw_n.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
                        arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                    pair_ready = true;
                } else if (l == NL - 1) {
                    k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk<false><<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd,
                        cw.hc_head_read, cw.output_norm, st.cur, st.act_xq, st.act_xd,
                        HcVec3{}, nullptr, nullptr, nullptr, nullptr,
                        arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                    head_ready = true;
                } else {
                    k_p2p_allreduce_f32_hc_write_batch_bblk<<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_attn_mix, lw.hc_attn_write, st.upd, c,
                        st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                }
            } else {
                allreduce_hc_write_card(c, lw.hc_attn_mix, lw.hc_attn_write, B_VAL, N, ar_call);
            }
        };

        if (lm.is_attn) {
            const int ai = lm.attn_idx;
            prof_mark(1);
            if (!long_ctx) {
                NcQ8BatchSegDesc<4> desc{};
                desc.q[0] = lw.mqa_wq.q; desc.d[0] = lw.mqa_wq.d; desc.out[0] = st.mqa_q;     desc.out_stride[0] = N_HEAD_CARD * HD; desc.end[0] = N_HEAD_CARD * HD;
                desc.q[1] = lw.mqa_wk.q; desc.d[1] = lw.mqa_wk.d; desc.out[1] = st.mqa_k;     desc.out_stride[1] = HD;               desc.end[1] = desc.end[0] + HD;
                desc.q[2] = lw.mqa_wv.q; desc.d[2] = lw.mqa_wv.d; desc.out[2] = st.mqa_v;     desc.out_stride[2] = HD;               desc.end[2] = desc.end[1] + HD;
                desc.q[3] = lw.idx_wk.q; desc.d[3] = lw.idx_wk.d; desc.out[3] = st.idx_k_raw; desc.out_stride[3] = IDX_DIM;          desc.end[3] = desc.end[2] + IDX_DIM;
                k_q8s_gemm_segs_small_b_sudot4<4, B_VAL><<<SMALL_B_GROUPS, 128, 0, s>>>(desc, st.act_xq, st.act_xd, N);

                k_mqa_ln_store_kv_q8_batch_dpos<false><<<B_VAL, 512, 0, s>>>(
                    st.mqa_k, st.mqa_v, st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                    st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai], st.d_verify_args + MAX_VERIFY_B,
                    nullptr, nullptr, nullptr, arch.ln_eps, nullptr, nullptr, nullptr, nullptr);
                if (two_stage_idx_) {
                    k_idx_env_update_dpos<B_VAL><<<2, 128, 0, s>>>(
                        st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.idx_env_min[(size_t) ai], st.idx_env_max[(size_t) ai], st.d_verify_args + MAX_VERIFY_B);
                }

                prof_mark(4);
                k_mqa_split_kv_shared_q8_batch<false><<<dim3(MQA_SPLIT_K_V, B_VAL), 256, 0, s>>>(
                    st.mqa_q,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                    nullptr, st.d_verify_args + MAX_VERIFY_B, st.v_mqa_part_out, st.v_mqa_part_m, st.v_mqa_part_l);
            } else {
                constexpr float IDX_W_SCALE = 0.04419417382415922f;
                NcQ8BatchSegDesc<5> desc{};
                desc.q[0] = lw.mqa_wq.q;   desc.d[0] = lw.mqa_wq.d;   desc.out[0] = st.mqa_q;     desc.out_stride[0] = N_HEAD_CARD * HD; desc.end[0] = N_HEAD_CARD * HD;
                desc.q[1] = lw.mqa_wk.q;   desc.d[1] = lw.mqa_wk.d;   desc.out[1] = st.mqa_k;     desc.out_stride[1] = HD;               desc.end[1] = desc.end[0] + HD;
                desc.q[2] = lw.mqa_wv.q;   desc.d[2] = lw.mqa_wv.d;   desc.out[2] = st.mqa_v;     desc.out_stride[2] = HD;               desc.end[2] = desc.end[1] + HD;
                desc.q[3] = lw.idx_wk.q;   desc.d[3] = lw.idx_wk.d;   desc.out[3] = st.idx_k_raw; desc.out_stride[3] = IDX_DIM;          desc.end[3] = desc.end[2] + IDX_DIM;
                desc.q[4] = lw.idx_proj.q; desc.d[4] = lw.idx_proj.d; desc.out[4] = st.idx_w;     desc.out_stride[4] = IDX_HEADS;        desc.end[4] = desc.end[3] + IDX_HEADS;
                k_q8s_gemm_segs_small_b_sudot4<5, B_VAL><<<SMALL_B_GROUPS, 128, 0, s>>>(desc, st.act_xq, st.act_xd, N, IDX_W_SCALE);

                k_mqa_ln_store_kv_q8_batch_dpos<true><<<B_VAL, 512, 0, s>>>(
                    st.mqa_k, st.mqa_v, st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                    st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai], st.d_verify_args + MAX_VERIFY_B,
                    st.cur, lw.idx_q_norm, lw.idx_q_norm_b, arch.ln_eps, st.sh_xq, st.sh_xd,
                    st.v_idx_hist, st.v_idx_meta);
                gemm_q8s(st, lw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, B_VAL, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false, true, false, st.sh_xq, st.sh_xd);

                prof_mark(2);
                if (two_stage_idx_) {
                    k_idx_env_update_dpos<B_VAL><<<2, 128, 0, s>>>(
                        st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.idx_env_min[(size_t) ai], st.idx_env_max[(size_t) ai], st.d_verify_args + MAX_VERIFY_B);
                    k_idx_page_ub_batch<B_VAL><<<dim3((unsigned) ((st.max_idx_pages + 7) / 8), (unsigned) B_VAL), 256, 0, s>>>(
                        st.idx_q, st.idx_w, st.idx_env_min[(size_t) ai], st.idx_env_max[(size_t) ai],
                        st.d_verify_args + MAX_VERIFY_B, st.max_idx_pages, st.v_idx_page_ub);
                    k_idx_seed_tau_batch<B_VAL><<<B_VAL, 256, 0, s>>>(
                        st.idx_q, st.idx_w, st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.d_verify_args + MAX_VERIFY_B, st.max_idx_pages, st.v_idx_page_ub, st.v_idx_tau_lb);
                    k_idx_scores_pruned_and_hist_q8_batch<B_VAL><<<256, 256, 0, s>>>(
                        st.idx_q, st.idx_w, st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.v_idx_page_ub, st.v_idx_tau_lb, st.max_idx_pages,
                        st.idx_scores, max_ctx_, st.d_verify_args + MAX_VERIFY_B, st.v_idx_hist);
                    prof_mark(3);
                    k_indexer_hist_thresh_batch<<<B_VAL, 512, 0, s>>>(
                        st.v_idx_hist, st.d_verify_args + MAX_VERIFY_B, st.v_idx_meta);
                    k_idx_filter_pruned_batch<<<dim3(64, B_VAL), 256, 0, s>>>(
                        st.idx_scores, st.v_idx_page_ub, st.v_idx_tau_lb, st.max_idx_pages, max_ctx_,
                        st.d_verify_args + MAX_VERIFY_B, st.v_idx_meta,
                        st.idx_topk, st.v_idx_cand_i, st.v_idx_cand_u);
                    k_indexer_finish_batch<<<B_VAL, 1024, 0, s>>>(
                        st.idx_scores, max_ctx_, st.d_verify_args + MAX_VERIFY_B, st.v_idx_meta,
                        st.v_idx_cand_i, st.v_idx_cand_u, st.idx_topk, st.v_idx_page_ub, st.v_idx_tau_lb, st.max_idx_pages);
                } else {
                    k_indexer_scores_and_hist_q8_batch<B_VAL><<<512, 256, 0, s>>>(
                        st.idx_q, st.idx_w, st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                        st.idx_scores, max_ctx_, st.d_verify_args + MAX_VERIFY_B, st.v_idx_hist);
                    prof_mark(3);
                    k_indexer_hist_thresh_batch<<<B_VAL, 512, 0, s>>>(
                        st.v_idx_hist, st.d_verify_args + MAX_VERIFY_B, st.v_idx_meta);
                    k_indexer_filter_batch<<<dim3(64, B_VAL), 256, 0, s>>>(
                        st.idx_scores, max_ctx_, st.d_verify_args + MAX_VERIFY_B, st.v_idx_meta,
                        st.idx_topk, st.v_idx_cand_i, st.v_idx_cand_u);
                    k_indexer_finish_batch<<<B_VAL, 1024, 0, s>>>(
                        st.idx_scores, max_ctx_, st.d_verify_args + MAX_VERIFY_B, st.v_idx_meta,
                        st.v_idx_cand_i, st.v_idx_cand_u, st.idx_topk);
                }

                prof_mark(4);
                k_mqa_split_kv_shared_q8_batch<true><<<dim3(MQA_SPLIT_K_V, B_VAL), 256, 0, s>>>(
                    st.mqa_q,
                    st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                    st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                    st.idx_topk, st.d_verify_args + MAX_VERIFY_B, st.v_mqa_part_out, st.v_mqa_part_m, st.v_mqa_part_l);
            }
            k_mqa_combine_q8_batch<<<dim3(N_HEAD_CARD, B_VAL), 256, 0, s>>>(
                st.v_mqa_part_out, st.v_mqa_part_m, st.v_mqa_part_l, st.act_xq, st.act_xd);
            prof_mark(5);
            gemm_q8s(st, lw.mqa_wo, st.mqa_out, st.upd, N_HEAD_CARD * HD, N, B_VAL, N, 0, 1.0f, false, false, true);
            emit_p2p_after_attn();
        } else {
            constexpr int Q_SZ = GDP_H_CARD * GDP_D;
            constexpr int K_SZ = GDP_R * GDP_H_CARD * GDP_D;
            constexpr int V_SZ = GDP_R * GDP_H_CARD * GDP_V;
            const int gi = lm.gdp_idx;
            float* qkv_buf   = st.gdp_qkv_save   + (size_t) gi * MAX_VERIFY_B * GDP_C_CARD;
            float* alpha_buf = st.gdp_alpha_save + (size_t) gi * MAX_VERIFY_B * GDP_H_CARD;
            float* beta_buf  = st.gdp_beta_save  + (size_t) gi * MAX_VERIFY_B * GDP_R * GDP_H_CARD;

            prof_mark(6);
            NcQ8BatchSegDesc<6> desc{};
            desc.q[0] = lw.gdp_wq.q;    desc.d[0] = lw.gdp_wq.d;    desc.out[0] = qkv_buf;           desc.out_stride[0] = GDP_C_CARD;         desc.end[0] = Q_SZ;
            desc.q[1] = lw.gdp_wk.q;    desc.d[1] = lw.gdp_wk.d;    desc.out[1] = qkv_buf + Q_SZ;    desc.out_stride[1] = GDP_C_CARD;         desc.end[1] = desc.end[0] + K_SZ;
            desc.q[2] = lw.gdp_wv.q;    desc.d[2] = lw.gdp_wv.d;    desc.out[2] = qkv_buf + Q_SZ + K_SZ; desc.out_stride[2] = GDP_C_CARD;     desc.end[2] = desc.end[1] + V_SZ;
            desc.q[3] = lw.gdp_wg.q;    desc.d[3] = lw.gdp_wg.d;    desc.out[3] = st.gdp_gate;       desc.out_stride[3] = GDP_H_CARD * GDP_V; desc.end[3] = desc.end[2] + GDP_H_CARD * GDP_V;
            desc.q[4] = lw.gdp_alpha.q; desc.d[4] = lw.gdp_alpha.d; desc.out[4] = alpha_buf;         desc.out_stride[4] = GDP_H_CARD;         desc.end[4] = desc.end[3] + GDP_H_CARD;
            desc.q[5] = lw.gdp_beta.q;  desc.d[5] = lw.gdp_beta.d;  desc.out[5] = beta_buf;          desc.out_stride[5] = GDP_R * GDP_H_CARD; desc.end[5] = desc.end[4] + GDP_R * GDP_H_CARD;
            k_q8s_gemm_segs_small_b_sudot4<6, B_VAL><<<SMALL_B_GROUPS, 128, 0, s>>>(desc, st.act_xq, st.act_xd, N);

            prof_mark(7);
            k_gdp_fused_verify<B_VAL><<<GDP_H_CARD, 512, 0, s>>>(
                st.gdp_conv_state[(size_t) gi],
                st.gdp_conv_bak + (size_t) gi * 3 * GDP_C_CARD,
                lw.gdp_conv1d, qkv_buf, alpha_buf, beta_buf,
                lw.gdp_ssm_a, lw.gdp_dt_b, arch.ssm_decay_min,
                st.gdp_state[(size_t) gi],
                st.gdp_state_bak + (size_t) gi * GDP_H_CARD * GDP_D * GDP_V,
                st.gdp_gate, lw.gdp_ssm_norm, arch.rms_eps, st.act_xq, st.act_xd);
            prof_mark(8);
            gemm_q8s(st, lw.gdp_wo, st.gdp_out, st.upd, GDP_H_CARD * GDP_V, N, B_VAL, N, 0, 1.0f, false, false, true);
            emit_p2p_after_attn();
        }

        if (lm.ffn_dense > 0) {
            prof_mark(9);
            if (!cur_ready) {
                k_hc_read_rmsnorm_q8_batch<<<B_VAL, 512, 0, s>>>(
                    st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
            }
            cur_ready = false;
            k_q8s_gemm_q8_out_small_b_sudot4<B_VAL, true><<<FF_DENSE_CARD / 32, 256, 0, s>>>(
                lw.ffn_up.q, lw.ffn_up.d, st.act_xq, st.act_xd, N, FF_DENSE_CARD, st.sh_xq, st.sh_xd);
            gemm_q8s(st, lw.ffn_down, st.ffn_h, st.upd, FF_DENSE_CARD, N, B_VAL, N, 0, 1.0f, false, false, true, false, st.sh_xq, st.sh_xd);
            if (peer_on_) {
                if (l + 1 < NL && arch.layers[l + 1].ffn_exp == 0) {
                    const NcLayerW& lw_n = cw.L[l + 1];
                    k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk<false><<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                        lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                        HcVec3{}, nullptr, nullptr, nullptr, nullptr,
                        arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                    cur_ready = true;
                } else if (l + 1 < NL && arch.layers[l + 1].ffn_exp > 0) {
                    const NcLayerW& lw_n = cw.L[l + 1];
                    k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk<true><<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                        lw_n.hc_attn_read, lw_n.attn_norm, st.cur, st.act_xq, st.act_xd,
                        lw_n.hc_moe_read, lw_n.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
                        arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                    pair_ready = true;
                } else if (l == NL - 1) {
                    k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk<false><<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd,
                        cw.hc_head_read, cw.output_norm, st.cur, st.act_xq, st.act_xd,
                        HcVec3{}, nullptr, nullptr, nullptr, nullptr,
                        arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                    head_ready = true;
                } else {
                    k_p2p_allreduce_f32_hc_write_batch_bblk<<<B_VAL, 512, 0, s>>>(
                        st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd, c,
                        st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                        AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
                }
            } else {
                allreduce_hc_write_card(c, lw.hc_ffn_mix, lw.hc_ffn_write, B_VAL, N, ar_call);
            }
        } else if (lm.ffn_exp > 0) {
            prof_mark(10);
            if (!cur_ready) {
                k_hc_read_rmsnorm_q8_batch<<<B_VAL, 512, 0, s>>>(
                    st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
            }
            cur_ready = false;

            constexpr int RW_SH = (B_VAL <= 4) ? 2 : 1;
            if (fork) {
                k_moe_prep_3way_batch<B_VAL, 2><<<FF_SH_CARD / 32, 256, 0, s>>>(
                    nullptr, nullptr, nullptr, false, nullptr, nullptr,
                    lw.ffn_up_shexp.q, lw.ffn_up_shexp.d, st.act_xq, st.act_xd, st.sh_xq, st.sh_xd,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                k_router_topk_and_shexp_down_batch<B_VAL, 2><<<N / (4 * RW_SH), 128, 0, s>>>(
                    nullptr, nullptr, false, 0.0f, nullptr, nullptr,
                    lw.ffn_down_shexp.q, lw.ffn_down_shexp.d, st.sh_xq, st.sh_xd, st.upd, MOE_UPD_STRIDE);
                ck(cudaStreamWaitEvent(s, st.moe_join_ev, 0), "moe join wait");
            } else {
                constexpr int PREP_BLKS = ((NEXP + 7) / 8) + (FF_SH_CARD / 32) + (MOE_LATENT / 32);
                k_moe_prep_3way_batch<B_VAL><<<PREP_BLKS, 256, 0, s>>>(
                    lw.ffn_gate_inp, lw.exp_probs_b, st.shortcut, arch.router_bias_on_logits,
                    router_lg, router_prob,
                    lw.ffn_up_shexp.q, lw.ffn_up_shexp.d, st.act_xq, st.act_xd, st.sh_xq, st.sh_xd,
                    lw.ffn_latent_down.q, lw.ffn_latent_down.d, st.shortcut_xq, st.shortcut_xd, lat_xq, lat_xd);

                k_router_topk_and_shexp_down_batch<B_VAL><<<B_VAL + (N / (4 * RW_SH)), 128, 0, s>>>(
                    router_lg, router_prob, arch.expert_norm, arch.expert_scale, st.d_topk_id, st.d_topk_w,
                    lw.ffn_down_shexp.q, lw.ffn_down_shexp.d, st.sh_xq, st.sh_xd, st.upd, MOE_UPD_STRIDE,
                    st.d_step_topk + (size_t) lm.moe_idx * B_VAL * TOPK);
                prof_mark(11);
                run_experts(lm, lw, s);
            }

            prof_mark(12);
            if (peer_on_) {
                k_p2p_allreduce_f32_moe_latent_q8_batch_bblk<TOPK><<<B_VAL, 512, 0, s>>>(
                    st.upd, lw.ffn_routed_norm, arch.rms_eps, lat_xq, lat_xd, c,
                    st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
                    AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err, v_part_dn,
                    (fork && cpu_experts_) ? st.d_cpu_mb : nullptr, st.d_cpu_seq, st.d_cpu_n_miss);
            } else {
                k_zero_moe_upd<<<dim3((unsigned) ((MOE_LATENT + 255) / 256), (unsigned) B_VAL), 256, 0, s>>>(
                    st.upd, MOE_UPD_STRIDE);
                for (int t = 0; t < B_VAL; ++t) {
                    k_mxfp4_moe_down_reduce<TOPK><<<(MOE_LATENT + 255) / 256, 256, 0, s>>>(
                        v_part_dn + (size_t) t * TOPK * MOE_LATENT, st.upd + (size_t) t * MOE_UPD_STRIDE, MOE_UPD_STRIDE);
                }
                allreduce_card(c, st.upd, B_VAL * MOE_UPD_STRIDE, ar_call);
                k_rmsnorm_batch<<<B_VAL, 256, 0, s>>>(st.upd, MOE_UPD_STRIDE, N, lw.ffn_routed_norm, MOE_LATENT, arch.rms_eps, st.latent_n);
                k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), (unsigned) B_VAL), 128, 0, s>>>(
                    st.latent_n, lat_xq, lat_xd, MOE_LATENT, EXP_UP_NB);
            }

            k_q8s_gemm_add_hc_write_batch<B_VAL><<<N / 8, 256, 0, s>>>(
                lw.ffn_latent_up.q, lw.ffn_latent_up.d, lat_xq, lat_xd,
                MOE_LATENT, st.streams, lw.hc_ffn_mix, lw.hc_ffn_write, st.upd, MOE_UPD_STRIDE);
        }
    }

    prof_mark(13);
    if (!head_ready) {
        k_hc_read_rmsnorm_q8_batch<<<B_VAL, 512, 0, s>>>(
            st.streams, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
    }
    if (model_.has_mtp()) {
        ck(cudaMemcpyAsync(st.mtp_h_save, st.cur, (size_t) B_VAL * N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp h_save verify");
    }
    if (out_kind != VerifyOut::Logits) {
        constexpr int ROWS_W  = (B_VAL <= 4) ? 2 : 1;
        constexpr int N_PARTS = (VOCAB_CARD + 8 * ROWS_W - 1) / (8 * ROWS_W);
        float*   v_logits = (out_kind == VerifyOut::Candidates) ? reinterpret_cast<float*>(st.branch_arena) : nullptr;
        float*   part_val = reinterpret_cast<float*>(st.branch_arena) + (v_logits ? (size_t) B_VAL * VOCAB_CARD : 0);
        int32_t* part_id  = reinterpret_cast<int32_t*>(part_val + (size_t) B_VAL * N_PARTS);
        k_q8s_gemm_small_b_argmax_part_sudot4<B_VAL><<<N_PARTS, 256, 0, s>>>(
            cw.output_w.q, cw.output_w.d, st.act_xq, st.act_xd, N, VOCAB_CARD, part_val, part_id, v_logits);
        if (v_logits) {
            k_select_candidates<<<dim3((unsigned) CAND_BLOCKS, (unsigned) B_VAL), 256, 0, s>>>(
                v_logits, VOCAB_CARD, part_val, N_PARTS, reinterpret_cast<const float*>(st.d_verify_args + MAX_VERIFY_B + 1), st.d_cands);
            ck(cudaMemcpyAsync(st.h_cands, st.d_cands, (size_t) B_VAL * CAND_BLOCKS * sizeof(CandBlock), cudaMemcpyDeviceToHost, s), "candidates D2H");
        } else {
            k_argmax_reduce_part<<<B_VAL, 256, 0, s>>>(part_val, part_id, N_PARTS, st.d_argmax_id, st.d_argmax_val);
            ck(cudaMemcpyAsync(st.h_argmax_id, st.d_argmax_id, (size_t) B_VAL * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "argmax id D2H");
            ck(cudaMemcpyAsync(st.h_argmax_val, st.d_argmax_val, (size_t) B_VAL * sizeof(float), cudaMemcpyDeviceToHost, s), "argmax val D2H");
        }
    } else {
        float* v_logits = reinterpret_cast<float*>(st.branch_arena);
        gemm_q8s(st, cw.output_w, st.cur, v_logits, N, VOCAB_CARD, B_VAL, VOCAB_CARD, 0, 1.0f, false, false, true);
        for (int t = 0; t < B_VAL; ++t) {
            ck(cudaMemcpyAsync(host_verify_logits_ + (size_t) t * VOCAB + (size_t) c * VOCAB_CARD,
                               v_logits + (size_t) t * VOCAB_CARD,
                               (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "verify logits D2H");
        }
    }
    if (arch.n_moe_layers > 0) {
        ck(cudaMemcpyAsync(st.h_step_topk, st.d_step_topk,
                           (size_t) arch.n_moe_layers * B_VAL * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "step_topk D2H");
    }
}

void NcEngine::run_forward_verify_dispatch(int c, int B, bool long_ctx, VerifyOut out_kind) {
    switch (B) {
        case 2: run_forward_verify_body<2>(c, long_ctx, out_kind); break;
        case 3: run_forward_verify_body<3>(c, long_ctx, out_kind); break;
        case 4: run_forward_verify_body<4>(c, long_ctx, out_kind); break;
        case 5: run_forward_verify_body<5>(c, long_ctx, out_kind); break;
        case 6: run_forward_verify_body<6>(c, long_ctx, out_kind); break;
        case 7: run_forward_verify_body<7>(c, long_ctx, out_kind); break;
        default: run_forward_verify_body<8>(c, long_ctx, out_kind); break;
    }
    k_report_err<<<1, 1, 0, cs_[c]->stream>>>(cs_[c]->d_ar_err, cs_[c]->d_ar_err_host);
}

// MQA attention of B tokens over q8 keys and values (topk: the indexer's picks, or null for all tokens before each one)
static void mqa_attn_batch(cudaStream_t s, int B, const float* q, const int8_t* k_q, const uint16_t* k_d, const int8_t* v_q,
                           const uint16_t* v_d, const int32_t* topk, int pos0, int n_sel, float* out) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (nc_fast_paths() && gemm_takes_f16(B) && strata_wmma_gfx11_device()) {
        k_mqa_attn_wmma_q8<<<B, 128, 0, s>>>(q, k_q, k_d, v_q, v_d, topk, pos0, n_sel, out);
        return;
    }
#endif
    k_mqa_attn_shared_q8<<<B, 256, 0, s>>>(q, k_q, k_d, v_q, v_d, topk, pos0, n_sel, out);
}

// Queues one eager pass over B tokens on the card's current lane. Role First and Second are the two halves of a paired
// prefill: Second runs at the same time, one step behind, and waits for First where a layer's state passes from token to token.
void NcEngine::enqueue_pass_card(int c, const int32_t* tokens, int B, int pos0, bool need_logits, int ckpt_off, PassRole role) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;
    const bool verify_mode = cur_verify_mode_;
    auto pass_on = [&](cudaEvent_t ev) {
        if (role == PassRole::First) ck(cudaEventRecord(ev, s), "pair record");
    };
    auto take_over = [&](cudaEvent_t ev) {
        if (role == PassRole::Second) ck(cudaStreamWaitEvent(s, ev, 0), "pair wait");
    };
    if (verify_mode && arch.n_gdp_layers > 0) {
        const size_t conv_bytes  = (size_t) arch.n_gdp_layers * 3 * GDP_C_CARD * sizeof(float);
        const size_t state_bytes = (size_t) arch.n_gdp_layers * GDP_H_CARD * GDP_D * GDP_V * sizeof(float);
        ck(cudaMemcpyAsync(st.gdp_conv_bak, st.gdp_conv_state_buf, conv_bytes, cudaMemcpyDeviceToDevice, s), "backup gdp conv");
        ck(cudaMemcpyAsync(st.gdp_state_bak, st.gdp_state_buf, state_bytes, cudaMemcpyDeviceToDevice, s), "backup gdp state");
    }

    int ar_call = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_) {
        if (role != PassRole::Second) *st.h_ar_err = 0;
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
#endif

    const bool pf_prof = prefill_prof_ && c == 0 && !verify_mode && B >= 256 && role != PassRole::Second;
    auto pf_mark = [&](int bkt) {
        if (pf_prof && st.prof_ev_n < CardState::PROF_MAX_EV) {
            (void) cudaEventRecord(st.prof_ev[st.prof_ev_n], s);
            st.prof_ev_bkt[st.prof_ev_n++] = bkt;
        }
    };
    if (pf_prof) { st.prof_ev_n = 0; st.prof_pf_tokens = B; }
    pf_mark(PF_NORM);

    // 1. Stage token IDs & embedding -> 3 HC streams [B, 3, N]
    std::memcpy(st.h_tokens, tokens, (size_t) B * sizeof(int32_t));
    bool pictures = false;
    if (cur_images_) {
        const int32_t* rows = cur_image_rows_ + (tokens - cur_tokens_);
        for (int i = 0; i < B; ++i) {
            if (rows[i] < 0) continue;
            st.h_tokens[i] = ~rows[i];
            pictures = true;
        }
    }
    ck(cudaMemcpyAsync(st.d_tokens, st.h_tokens, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, s), "tokens H2D");
    const dim3 embd_grid((unsigned) grid_256(N), (unsigned) B);
    if (pictures) {
        k_embd_init_streams_batch<true><<<embd_grid, 256, 0, s>>>(model_.embd_dev_ptr(c), cur_images_->bf16, st.d_tokens, st.streams);
    } else {
        k_embd_init_streams_batch<false><<<embd_grid, 256, 0, s>>>(model_.embd_dev_ptr(c), nullptr, st.d_tokens, st.streams);
    }

    // Prefill: a branch's stream write waits for the next stream read, and both go over the streams together.
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    const bool fuse_hc = nc_fast_paths() && (B >= 64 || short_gemm_fits(B, N)) && !verify_mode && strata_wmma_gfx11_device();
#else
    constexpr bool fuse_hc = false;
#endif
    struct { const HcMix9* mix = nullptr; const HcVec3* w = nullptr; int stride = 0; } pending;
    __half* const x_f16 = st.x_f16;
    struct RestoreX {   // the branches below point st.x_f16 elsewhere for a while, and a launch between may throw
        __half*& p;
        __half* const v;
        ~RestoreX() { p = v; }
    } restore_x{st.x_f16, x_f16};
    __half* const shortcut_f16 = reinterpret_cast<__half*>(st.shortcut);   // fused: the shortcut is only ever read as fp16
    auto write_streams = [&](const HcMix9& mix, const HcVec3& w, int stride) {
        if (fuse_hc) {
            pending = {&mix, &w, stride};
        } else {
            k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(st.streams, mix, w, st.upd, stride);
        }
    };
    auto read_streams_fused = [&](const HcVec3& w, const float* norm, float* out_f32, const HcVec3* w2, const float* norm2) {
        k_hc_write_read_f16_batch<<<B, 256, 0, s>>>(
            st.streams, pending.mix ? *pending.mix : HcMix9{}, pending.w ? *pending.w : HcVec3{},
            pending.mix ? st.upd : nullptr, pending.stride,
            w, norm, out_f32, x_f16, w2 ? *w2 : HcVec3{}, norm2, w2 ? shortcut_f16 : nullptr, arch.rms_eps);
        pending = {};
    };

    // Router and top-k. The router reads the streams as they are before the attention branch, so this can also run first.
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    constexpr bool router_f16 = true;
#else
    constexpr bool router_f16 = false;
#endif
    auto route = [&](const NcLayerMeta& lm, const NcLayerW& lw, int32_t* topk_id_ptr) {
        (void) lm;
        if (gemm_takes_f16(B)) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (fuse_hc) st.x_f16 = shortcut_f16;   // until the latent projection below
            else k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.shortcut, st.x_f16, B * N);
            bool ok = short_gemm_fits(B, NEXP);
            if (ok) {
                short_gemm<false>(s, st.x_f16, lw.ffn_gate_inp, nullptr, st.router_lg, B, NEXP, N, NEXP);
            } else if (B >= 64) {
                ok = strata_pf_gemm_f16(
                    reinterpret_cast<const uint16_t*>(st.x_f16),
                    lw.ffn_gate_inp,
                    st.router_lg, B, NEXP, N, NEXP, 0.0f, s);
            }
            if (!ok) {
                ok = strata_wmma_gemm_f16(
                    reinterpret_cast<const uint16_t*>(st.x_f16),
                    lw.ffn_gate_inp,
                    st.router_lg, B, NEXP, N, NEXP, 0.0f, s);
            }
            if (!ok) {
                const float one = 1.0f, zero = 0.0f;
                if (hipblasGemmEx(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                  NEXP, B, N,
                                  &one,
                                  lw.ffn_gate_inp, HIP_R_16F, N,
                                  st.x_f16, HIP_R_16F, N,
                                  &zero,
                                  st.router_lg, HIP_R_32F, NEXP,
                                  HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("nemochonk: hipblasGemmEx router failed");
                }
            }
#else
            k_f32_router_logits_batch<<<grid_gemm(NEXP, B), 128, 0, s>>>(
                lw.ffn_gate_inp, st.shortcut, st.router_lg, N, NEXP, B);
#endif
        } else {
            k_f32_router_logits_batch<<<grid_gemm(NEXP, B), 128, 0, s>>>(
                lw.ffn_gate_inp, st.shortcut, st.router_lg, N, NEXP, B);
        }
        k_router_topk_batch<<<B, 32, 0, s>>>(
            st.router_lg, lw.exp_probs_b, arch.router_bias_on_logits,
            arch.expert_norm, arch.expert_scale, topk_id_ptr, st.d_topk_w);
    };
    auto group_tokens = [&](const NcLayerMeta& lm, const int32_t* topk_id_ptr) {
        k_moe_group_tokens<<<1, NEXP, 0, s>>>(
            topk_id_ptr, st.d_topk_w, B * TOPK,
            st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
            st.moe_grp_tk, st.moe_grp_w, st.moe_pf_hist + (size_t) lm.moe_idx * NEXP,
            st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt);
    };
    const bool fetch = fuse_hc && st.fetch_stream && !moe_pf_i8_;

    // 2. 40 Transformer/GDP+MoE blocks
    for (int l = 0; l < NL; ++l) {
        const NcLayerMeta& lm = arch.layers[l];
        const NcLayerW& lw = cw.L[l];

        // Read attention/GDP input + pre-attention MoE shortcut (before attn writes streams!)
        pf_mark(PF_NORM);
        if (fuse_hc) {
            const bool moe = lm.ffn_exp > 0;   // the indexer reads the fp32 values
            read_streams_fused(lw.hc_attn_read, lw.attn_norm, lm.is_attn ? st.cur : nullptr,
                               moe ? &lw.hc_moe_read : nullptr, moe ? lw.ffn_pre_exp_norm : nullptr);
        } else {
            k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_attn_read, lw.attn_norm, arch.rms_eps, st.cur);
            if (lm.ffn_exp > 0) {
                k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, arch.rms_eps, st.shortcut);
            }
        }

        const bool routed_early = fetch && lm.ffn_exp > 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (routed_early) {
            pf_mark(PF_ROUTER);
            route(lm, lw, st.d_topk_id);
            st.x_f16 = x_f16;
            group_tokens(lm, st.d_topk_id);
            const NcExpertCache& ec = cw.ecache;
            k_moe_fetch_plan<<<1, NEXP, 0, s>>>(
                st.d_topk_id, B * TOPK, lw.d_ep_up, lw.d_ep_dn, ec.h_pool_dev,
                ec.h_pool_dev + (size_t) ec.n_host_slots * EXP_SLOT_BYTES, st.fetch_stage, model_.moe_fetch_slots(c),
                st.fetch_ep_up, st.fetch_ep_dn, st.fetch_src, st.fetch_n);
            ck(cudaEventRecord(st.fetch_plan_ev, s), "fetch plan record");
            ck(cudaStreamWaitEvent(st.fetch_stream, st.fetch_plan_ev, 0), "fetch plan wait");
            k_moe_fetch_copy<<<16, 64, 0, st.fetch_stream>>>(st.fetch_src, st.fetch_n, st.fetch_stage);
            ck(cudaEventRecord(st.fetch_done_ev, st.fetch_stream), "fetch record");
        }
#endif

        // Attention or GDP branch
        if (lm.is_attn) {
            pf_mark(PF_ATTN_PROJ);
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
                const bool q8_ready = (B <= MAX_VERIFY_B);
                const bool f16 = gemm_takes_f16(B);
                if (q8_ready) {
                    const int nb = N >> 5;
                    k_quantize_q8_1_batch<<<dim3((unsigned) ((nb + 3) / 4), (unsigned) B), 128, 0, s>>>(st.cur, st.act_xq, st.act_xd, N, nb);
                } else if (f16 && !fuse_hc) {
                    k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.cur, st.x_f16, B * N);
                }
                gemm_q8s(st, lw.mqa_wq, st.cur, st.mqa_q, N, N_HEAD_CARD * HD, B, N_HEAD_CARD * HD, 0, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.mqa_wk, st.cur, st.mqa_k, N, HD, B, HD, 0, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.mqa_wv, st.cur, st.mqa_v, N, HD, B, HD, 0, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.idx_wk, st.cur, st.idx_k_raw, N, IDX_DIM, B, IDX_DIM, 0, 1.0f, false, false, q8_ready, f16);
            }
            k_layernorm_affine_batch<<<B, 256, 0, s>>>(
                st.idx_k_raw, lw.idx_k_norm, lw.idx_k_norm_b, IDX_DIM, arch.ln_eps, st.idx_k);

            const int ai = lm.attn_idx;
            k_mqa_store_kv_q8_batch<<<B, 256, 0, s>>>(
                st.mqa_k, st.mqa_v, st.idx_k,
                st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai], pos0);
            take_over(st.pair_state_ev[l]);
            if (two_stage_idx_) {
                const int p0 = pos0 / IDX_ENV_PAGE;
                const int p1 = (pos0 + B - 1) / IDX_ENV_PAGE;
                k_idx_env_update_range<<<p1 - p0 + 1, 128, 0, s>>>(
                    st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                    st.idx_env_min[(size_t) ai], st.idx_env_max[(size_t) ai], p0, pos0 + B);
            }

            pass_on(st.pair_state_ev[l]);
            pf_mark(pos0 + B <= IDX_TOP_K ? PF_MQA : PF_INDEXER);
            if (pos0 + B <= IDX_TOP_K) {
                if (B == 1 && (pos0 + 1) >= 128) {
                    ck(cudaMemcpyAsync(st.d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, s), "eager d_pos");
                    k_mqa_split_kv_shared_q8_decode<false><<<MQA_SPLIT_K, 256, 0, s>>>(
                        st.mqa_q,
                        st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                        st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                        nullptr, st.d_pos, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
                    k_mqa_combine<<<N_HEAD_CARD, 256, 0, s>>>(
                        st.mqa_part_out, st.mqa_part_m, st.mqa_part_l, st.mqa_out);
                } else {
                    mqa_attn_batch(s, B, st.mqa_q, st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai], st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai], nullptr, pos0, 0, st.mqa_out);
                }
            } else {
                // Zero-sync batched Lightning Indexer + GPU 4-pass Radix Top-2048 (sub-chunked <= IDX_SUB_B=64)
                k_layernorm_affine_batch<<<B, 256, 0, s>>>(
                    st.cur, lw.idx_q_norm, lw.idx_q_norm_b, N, arch.ln_eps, st.idx_q_in);
                gemm_q8s(st, lw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, B, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false);
                constexpr float IDX_W_SCALE = 0.04419417382415922f; // 1 / sqrt(4 * 128 = 512)
                gemm_q8s(st, lw.idx_proj, st.cur, st.idx_w, N, IDX_HEADS, B, IDX_HEADS, 0, IDX_W_SCALE, false, false);
#ifdef FNX_NC_FAULT_INJECT
                if (c == 0 && !g_test_idx_w.empty()) {
                    ck(cudaStreamSynchronize(s), "test idx_w sync");
                    ck(cudaMemcpy(g_test_idx_w.data() + (size_t) ai * IDX_HEADS, st.idx_w, IDX_HEADS * sizeof(float), cudaMemcpyDeviceToHost), "test idx_w");
                }
#endif

                for (int t0 = 0; t0 < B; t0 += IDX_SUB_B) {
                    const int sub = std::min(IDX_SUB_B, B - t0);
                    const int max_nkv = pos0 + t0 + sub;
                    bool ran_idx_wmma = false;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                    if (strata_wmma_gfx11_device()) {
                        k_indexer_scores_wmma_q8_batch<<<dim3((unsigned) ((max_nkv + 31) / 32), (unsigned) ((sub + 63) / 64)), 256, 0, s>>>(
                            st.idx_q + (size_t) t0 * IDX_HEADS * IDX_DIM,
                            st.idx_w + (size_t) t0 * IDX_HEADS,
                            st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                            st.idx_scores, pos0 + t0, sub, max_nkv);
                        ran_idx_wmma = true;
                    }
#endif
                    if (!ran_idx_wmma) {
                        k_indexer_scores_q8_batch<<<dim3((unsigned) grid_gemv(max_nkv), (unsigned) sub), 128, 0, s>>>(
                            st.idx_q + (size_t) t0 * IDX_HEADS * IDX_DIM,
                            st.idx_w + (size_t) t0 * IDX_HEADS,
                            st.k_idx_cache_q[(size_t) ai], st.k_idx_cache_d[(size_t) ai],
                            st.idx_scores, pos0 + t0, max_nkv);
                    }
                    k_indexer_topk_det_fast<<<sub, 256, 0, s>>>(
                        st.idx_scores, pos0 + t0, max_nkv, st.idx_topk + (size_t) t0 * IDX_TOP_K);
                }

                pf_mark(PF_MQA);
                if (B == 1) {
                    ck(cudaMemcpyAsync(st.d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, s), "eager d_pos");
                    k_mqa_split_kv_shared_q8_decode<true><<<MQA_SPLIT_K, 256, 0, s>>>(
                        st.mqa_q,
                        st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai],
                        st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai],
                        st.idx_topk, st.d_pos, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
                    k_mqa_combine<<<N_HEAD_CARD, 256, 0, s>>>(
                        st.mqa_part_out, st.mqa_part_m, st.mqa_part_l, st.mqa_out);
                } else {
                    mqa_attn_batch(s, B, st.mqa_q, st.k_cache_q[(size_t) ai], st.k_cache_d[(size_t) ai], st.v_cache_q[(size_t) ai], st.v_cache_d[(size_t) ai], st.idx_topk, pos0, IDX_TOP_K, st.mqa_out);
                }
            }

            pf_mark(PF_WO);
            gemm_q8s(st, lw.mqa_wo, st.mqa_out, st.upd, N_HEAD_CARD * HD, N, B, N, 0, 1.0f, false, false);
        } else {
            // GDP recurrent layer
            constexpr int Q_SZ = GDP_H_CARD * GDP_D;
            constexpr int K_SZ = GDP_R * GDP_H_CARD * GDP_D;
            constexpr int V_SZ = GDP_R * GDP_H_CARD * GDP_V;
            const int gi = lm.gdp_idx;
            float* qkv_buf   = st.gdp_qkv;
            pf_mark(PF_GDP_PROJ);
            float* alpha_buf = verify_mode ? (st.gdp_alpha_save + (size_t) gi * MAX_VERIFY_B * GDP_H_CARD)          : st.gdp_alpha;
            float* beta_buf  = verify_mode ? (st.gdp_beta_save  + (size_t) gi * MAX_VERIFY_B * GDP_R * GDP_H_CARD)  : st.gdp_beta;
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
                const bool q8_ready = (B <= MAX_VERIFY_B);
                const bool f16 = gemm_takes_f16(B);
                if (q8_ready) {
                    const int nb = N >> 5;
                    k_quantize_q8_1_batch<<<dim3((unsigned) ((nb + 3) / 4), (unsigned) B), 128, 0, s>>>(st.cur, st.act_xq, st.act_xd, N, nb);
                } else if (f16 && !fuse_hc) {
                    k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.cur, st.x_f16, B * N);
                }
                gemm_q8s(st, lw.gdp_wq, st.cur, qkv_buf, N, Q_SZ, B, GDP_C_CARD, 0, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.gdp_wk, st.cur, qkv_buf, N, K_SZ, B, GDP_C_CARD, Q_SZ, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.gdp_wv, st.cur, qkv_buf, N, V_SZ, B, GDP_C_CARD, Q_SZ + K_SZ, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.gdp_alpha, st.cur, alpha_buf, N, GDP_H_CARD, B, GDP_H_CARD, 0, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.gdp_beta, st.cur, beta_buf, N, GDP_R * GDP_H_CARD, B, GDP_R * GDP_H_CARD, 0, 1.0f, false, false, q8_ready, f16);
                gemm_q8s(st, lw.gdp_wg, st.cur, st.gdp_gate, N, GDP_H_CARD * GDP_V, B, GDP_H_CARD * GDP_V, 0, 1.0f, false, false, q8_ready, f16);
            }

            if (ckpt_off > 0) {
                ck(cudaMemcpyAsync(st.gdp_conv_bak + (size_t) gi * 3 * GDP_C_CARD, qkv_buf + (size_t) (ckpt_off - 3) * GDP_C_CARD,
                                   (size_t) 3 * GDP_C_CARD * sizeof(float), cudaMemcpyDeviceToDevice, s), "ckpt conv");
            }
            if (verify_mode) {   // the convolution below works in place, and a rollback replays the raw projections
                ck(cudaMemcpyAsync(st.gdp_qkv_save + (size_t) gi * MAX_VERIFY_B * GDP_C_CARD, qkv_buf,
                                   (size_t) B * GDP_C_CARD * sizeof(float), cudaMemcpyDeviceToDevice, s), "save raw qkv");
            }
            pf_mark(PF_GDP_CONV);
            const int n_tiles = (B + GDP_CONV_BT - 1) / GDP_CONV_BT;
            take_over(st.pair_conv_ev[l]);
            k_gdp_save_halos<<<grid_256(GDP_C_CARD), 256, 0, s>>>(
                qkv_buf, B, n_tiles, st.gdp_conv_state[(size_t) gi], st.gdp_halo, GDP_C_CARD);
            pass_on(st.pair_conv_ev[l]);
            k_gdp_conv1d_silu_tiled_inplace<<<dim3((unsigned) ((GDP_C_CARD + 127) / 128), (unsigned) n_tiles), 128, 0, s>>>(
                qkv_buf, lw.gdp_conv1d, st.gdp_halo, GDP_C_CARD, B);
            k_gdp_l2norm_batch<<<dim3((unsigned) (GDP_H_CARD * 4), (unsigned) B), 128, 0, s>>>(
                qkv_buf, B);
            pf_mark(PF_GDP_SCAN);
            auto scan = [&](int t0, int n) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                if (nc_fast_paths()) {
                    float4* coef = st.gdp_coef + (size_t) t0 * GDP_H_CARD;
                    k_gdp_scan_coef<<<grid_256(n * GDP_H_CARD), 256, 0, s>>>(
                        alpha_buf + (size_t) t0 * GDP_H_CARD, beta_buf + (size_t) t0 * GDP_R * GDP_H_CARD,
                        lw.gdp_ssm_a, lw.gdp_dt_b, arch.ssm_decay_min, coef, n);
                    k_gdp_scan_cols2<<<dim3((unsigned) GDP_H_CARD, (unsigned) (GDP_V / 8)), 128, 0, s>>>(
                        qkv_buf + (size_t) t0 * GDP_C_CARD, coef, st.gdp_state[(size_t) gi],
                        st.gdp_out + (size_t) t0 * GDP_H_CARD * GDP_V, n);
                    return;
                }
#endif
                k_gdp_scan_wave32<<<dim3((unsigned) GDP_H_CARD, (unsigned) (GDP_V / 4)), 128, 0, s>>>(
                    qkv_buf + (size_t) t0 * GDP_C_CARD, alpha_buf + (size_t) t0 * GDP_H_CARD,
                    beta_buf + (size_t) t0 * GDP_R * GDP_H_CARD, lw.gdp_ssm_a, lw.gdp_dt_b,
                    arch.ssm_decay_min, st.gdp_state[(size_t) gi], st.gdp_out + (size_t) t0 * GDP_H_CARD * GDP_V, n);
            };
            take_over(st.pair_state_ev[l]);
            if (ckpt_off > 0) {
                constexpr size_t STATE = (size_t) GDP_H_CARD * GDP_D * GDP_V;
                scan(0, ckpt_off);
                ck(cudaMemcpyAsync(st.gdp_state_bak + (size_t) gi * STATE, st.gdp_state[(size_t) gi],
                                   STATE * sizeof(float), cudaMemcpyDeviceToDevice, s), "ckpt state");
            }
            scan(ckpt_off, B - ckpt_off);
            pass_on(st.pair_state_ev[l]);
            pf_mark(PF_WO);
            k_gdp_out_norm_silu_batch<<<dim3((unsigned) GDP_H_CARD, (unsigned) B), GDP_V, 0, s>>>(
                st.gdp_out, st.gdp_gate, lw.gdp_ssm_norm, arch.rms_eps);
            gemm_q8s(st, lw.gdp_wo, st.gdp_out, st.upd, GDP_H_CARD * GDP_V, N, B, N, 0, 1.0f, false, false);
        }

        // AllReduce #1 (attention/GDP output) + HC write
        pf_mark(PF_AR_ATTN);
        auto reduce_and_write = [&](const HcMix9& mix, const HcVec3& w) {
            if (fuse_hc) {
                allreduce_card(c, st.upd, B * N, ar_call);
                write_streams(mix, w, N);
            } else {
                allreduce_hc_write_card(c, mix, w, B, N, ar_call);
            }
        };
        reduce_and_write(lw.hc_attn_mix, lw.hc_attn_write);

        // FFN / MoE branch
        if (lm.ffn_dense > 0) {
            pf_mark(PF_DENSE);
            if (fuse_hc) read_streams_fused(lw.hc_ffn_read, lw.ffn_norm, nullptr, nullptr, nullptr);
            else k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur);
            gemm_q8s(st, lw.ffn_up, st.cur, st.ffn_h, N, FF_DENSE_CARD, B, FF_DENSE_CARD, 0, 1.0f, false, true, false, fuse_hc);
            gemm_q8s(st, lw.ffn_down, st.ffn_h, st.upd, FF_DENSE_CARD, N, B, N, 0, 1.0f, false, false);
            pf_mark(PF_AR_ATTN);
            reduce_and_write(lw.hc_ffn_mix, lw.hc_ffn_write);
        } else if (lm.ffn_exp > 0) {
            constexpr int MOE_UPD_STRIDE = N + MOE_LATENT;
            pf_mark(PF_ROUTER);
            if (fuse_hc) read_streams_fused(lw.hc_ffn_read, lw.ffn_norm, nullptr, nullptr, nullptr);
            else k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, lw.hc_ffn_read, lw.ffn_norm, arch.rms_eps, st.cur);

            int32_t* topk_id_ptr = (B == 1) ? (st.d_step_topk + lm.moe_idx * TOPK) : st.d_topk_id;
            const bool sc_f16 = gemm_takes_f16(B) && router_f16;
            if (!routed_early) route(lm, lw, topk_id_ptr);
            else if (fuse_hc) st.x_f16 = shortcut_f16;   // until the latent projection below

            pf_mark(PF_SHEXP);
            gemm_q8s(st, lw.ffn_latent_down, st.shortcut, st.latent_in, N, MOE_LATENT, B, MOE_LATENT, 0, 1.0f, false, false, false, sc_f16);
            st.x_f16 = x_f16;
            gemm_q8s(st, lw.ffn_up_shexp, st.cur, st.shexp_h, N, FF_SH_CARD, B, FF_SH_CARD, 0, 1.0f, false, true, false, fuse_hc);
            gemm_q8s(st, lw.ffn_down_shexp, st.shexp_h, st.upd, FF_SH_CARD, N, B, MOE_UPD_STRIDE, 0, 1.0f, false, false);

            pf_mark(PF_MOE_GROUP);
            // Zero mid-layer ExpertCache syncs! Both VRAM & host-spill experts execute seamlessly via d_ep_up/d_ep_dn.
            if (B == 1) {
                k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), (unsigned) B), 128, 0, s>>>(
                    st.latent_in, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
                k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3((unsigned) (FF_EXP_CARD / 32), TOPK), 256, 0, s>>>(
                    lw.d_ep_up, topk_id_ptr, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
                k_mxfp4_moe_down_q8_decode_parts<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), 5), 128, 0, s>>>(
                    lw.d_ep_dn, topk_id_ptr, st.d_topk_w, st.moe_h_xq, st.moe_h_xd, st.moe_dn_part);
                k_mxfp4_moe_down_reduce<5><<<(MOE_LATENT + 255) / 256, 256, 0, s>>>(
                    st.moe_dn_part, st.upd, MOE_UPD_STRIDE);
            } else {
                bool ran_wmma_moe = false;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                if (B >= 16 && strata_wmma_gfx11_device() && moe_pf_i8_) {
                    // An expert adds at most one tile to buckets 0 (1..16 tokens) and 1 (17..32); a tile of bucket 2 has 33 or more.
                    constexpr int TILE_STRIDE = MOE_BUCKET_TILES;
                    const int max_tb  = std::min(NEXP, B * TOPK);
                    const int max_tb1 = std::min(NEXP, B * TOPK / 17);
                    const int max_tb2 = B * TOPK / 33;
                    k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), (unsigned) B), 128, 0, s>>>(
                        st.latent_in, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
                    k_moe_group_tokens_bucket<<<1, NEXP, 0, s>>>(
                        topk_id_ptr, st.d_topk_w, B * TOPK, TILE_STRIDE,
                        st.moe_b_n3, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_pf_hist + (size_t) lm.moe_idx * NEXP);
                    pf_mark(PF_MOE_UP);
                    k_mxfp4_moe_up_wmma_i8_bucket<16><<<dim3((unsigned) (FF_EXP_CARD / 64), (unsigned) max_tb), 256, 0, s>>>(
                        lw.d_ep_up, st.moe_b_n3 + 0, st.moe_tile_exp + 0 * TILE_STRIDE, st.moe_tile_off + 0 * TILE_STRIDE, st.moe_tile_cnt + 0 * TILE_STRIDE,
                        st.moe_grp_tk, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
                    k_mxfp4_moe_up_wmma_i8_bucket<32><<<dim3((unsigned) (FF_EXP_CARD / 64), (unsigned) max_tb1), 256, 0, s>>>(
                        lw.d_ep_up, st.moe_b_n3 + 1, st.moe_tile_exp + 1 * TILE_STRIDE, st.moe_tile_off + 1 * TILE_STRIDE, st.moe_tile_cnt + 1 * TILE_STRIDE,
                        st.moe_grp_tk, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
                    k_mxfp4_moe_up_wmma_i8_bucket<64><<<dim3((unsigned) (FF_EXP_CARD / 64), (unsigned) max_tb2), 256, 0, s>>>(
                        lw.d_ep_up, st.moe_b_n3 + 2, st.moe_tile_exp + 2 * TILE_STRIDE, st.moe_tile_off + 2 * TILE_STRIDE, st.moe_tile_cnt + 2 * TILE_STRIDE,
                        st.moe_grp_tk, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
                    k_zero_moe_upd<<<dim3((unsigned) ((MOE_LATENT + 255) / 256), (unsigned) B), 256, 0, s>>>(
                        st.upd, MOE_UPD_STRIDE);
                    pf_mark(PF_MOE_DOWN);
                    k_mxfp4_moe_down_wmma_i8_bucket<16><<<dim3((unsigned) (MOE_LATENT / 64), (unsigned) max_tb), 256, 0, s>>>(
                        lw.d_ep_dn, st.moe_b_n3 + 0, st.moe_tile_exp + 0 * TILE_STRIDE, st.moe_tile_off + 0 * TILE_STRIDE, st.moe_tile_cnt + 0 * TILE_STRIDE,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_h_xq, st.moe_h_xd, st.upd, MOE_UPD_STRIDE);
                    k_mxfp4_moe_down_wmma_i8_bucket<32><<<dim3((unsigned) (MOE_LATENT / 64), (unsigned) max_tb1), 256, 0, s>>>(
                        lw.d_ep_dn, st.moe_b_n3 + 1, st.moe_tile_exp + 1 * TILE_STRIDE, st.moe_tile_off + 1 * TILE_STRIDE, st.moe_tile_cnt + 1 * TILE_STRIDE,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_h_xq, st.moe_h_xd, st.upd, MOE_UPD_STRIDE);
                    k_mxfp4_moe_down_wmma_i8_bucket<64><<<dim3((unsigned) (MOE_LATENT / 64), (unsigned) max_tb2), 256, 0, s>>>(
                        lw.d_ep_dn, st.moe_b_n3 + 2, st.moe_tile_exp + 2 * TILE_STRIDE, st.moe_tile_off + 2 * TILE_STRIDE, st.moe_tile_cnt + 2 * TILE_STRIDE,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_h_xq, st.moe_h_xd, st.upd, MOE_UPD_STRIDE);
                    ran_wmma_moe = true;
                } else if (B >= 16 && strata_wmma_gfx11_device()) {
                    const int max_tiles = std::min(MOE_MAX_TILES, (B * TOPK + 63) / 64 + NEXP);
                    k_f32_to_f16_batch<<<grid_256(B * MOE_LATENT), 256, 0, s>>>(
                        st.latent_in, st.moe_lat_f16, B * MOE_LATENT);
                    if (!routed_early) group_tokens(lm, topk_id_ptr);
                    if (routed_early) ck(cudaStreamWaitEvent(s, st.fetch_done_ev, 0), "fetch wait");
                    const char* const* ep_up = routed_early ? st.fetch_ep_up : lw.d_ep_up;
                    const char* const* ep_dn = routed_early ? st.fetch_ep_dn : lw.d_ep_dn;
                    pf_mark(PF_MOE_UP);
                    if (nc_fast_paths()) {
                        k_mxfp4_moe_wmma_tile<true><<<dim3((unsigned) (FF_EXP_CARD / MOE_TILE_ROWS), (unsigned) max_tiles), 256, 0, s>>>(
                            ep_up, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                            st.moe_grp_tk, nullptr, st.moe_lat_f16, st.moe_h_f16, nullptr, 0);
                    } else {
                        k_mxfp4_moe_up_wmma_f16_grouped<<<dim3((unsigned) (FF_EXP_CARD / 64), (unsigned) max_tiles), 256, 0, s>>>(
                            ep_up, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                            st.moe_grp_tk, st.moe_lat_f16, st.moe_h_f16);
                    }
                    k_zero_moe_upd<<<dim3((unsigned) ((MOE_LATENT + 255) / 256), (unsigned) B), 256, 0, s>>>(
                        st.upd, MOE_UPD_STRIDE);
                    pf_mark(PF_MOE_DOWN);
                    if (nc_fast_paths() && B <= SHORT_MOE_MAX_B) {
                        k_mxfp4_moe_down_short<<<dim3((unsigned) (MOE_LATENT / 64), (unsigned) max_tiles), 256, 0, s>>>(
                            ep_dn, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                            st.moe_grp_tk, st.moe_grp_w, st.moe_h_f16, st.upd, MOE_UPD_STRIDE);
                    } else if (nc_fast_paths()) {
                        k_mxfp4_moe_wmma_tile<false><<<dim3((unsigned) (MOE_LATENT / MOE_TILE_ROWS), (unsigned) max_tiles), 256, 0, s>>>(
                            ep_dn, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                            st.moe_grp_tk, st.moe_grp_w, st.moe_h_f16, nullptr, st.upd, MOE_UPD_STRIDE);
                    } else {
                        k_mxfp4_moe_down_wmma_f16_grouped<<<dim3((unsigned) (MOE_LATENT / 64), (unsigned) max_tiles), 256, 0, s>>>(
                            ep_dn, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                            st.moe_grp_tk, st.moe_grp_w, st.moe_h_f16, st.upd, MOE_UPD_STRIDE);
                    }
                    ran_wmma_moe = true;
                }
#endif
                if (!ran_wmma_moe) {
                    const unsigned moe_gy = (unsigned) std::min(NEXP, B * TOPK);
                    k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), (unsigned) B), 128, 0, s>>>(
                        st.latent_in, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
                    k_moe_group_tokens<<<1, NEXP, 0, s>>>(
                        topk_id_ptr, st.d_topk_w, B * TOPK,
                        st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                        st.moe_grp_tk, st.moe_grp_w,
                        verify_mode ? nullptr : (st.moe_pf_hist + (size_t) lm.moe_idx * NEXP));
                    k_mxfp4_moe_up_q8_grouped<<<dim3((unsigned) (FF_EXP_CARD / 32), moe_gy), 256, 0, s>>>(
                        lw.d_ep_up, st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                        st.moe_grp_tk, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
                    k_zero_moe_upd<<<dim3((unsigned) ((MOE_LATENT + 255) / 256), (unsigned) B), 256, 0, s>>>(
                        st.upd, MOE_UPD_STRIDE);
                    k_mxfp4_moe_down_grouped<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), moe_gy), 128, 0, s>>>(
                        lw.d_ep_dn, st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_h_xq, st.moe_h_xd, st.upd, MOE_UPD_STRIDE);
                }
            }

            pf_mark(PF_AR_MOE);
            // Combined AllReduce #2: reduces BOTH shared[0..N-1] and latent_out[N..N+MOE_LATENT-1]
            allreduce_card(c, st.upd, B * MOE_UPD_STRIDE, ar_call);

            pf_mark(PF_LATENT_UP);
            k_rmsnorm_batch<<<B, 256, 0, s>>>(st.upd, MOE_UPD_STRIDE, N, lw.ffn_routed_norm, MOE_LATENT, arch.rms_eps, st.latent_n);
            gemm_q8s(st, lw.ffn_latent_up, st.latent_n, st.upd, MOE_LATENT, N, B, MOE_UPD_STRIDE, 0, 1.0f, true, false);
            write_streams(lw.hc_ffn_mix, lw.hc_ffn_write, MOE_UPD_STRIDE);
        }
    }
    if (pending.mix) {
        k_hc_write_batch<<<dim3((unsigned) grid_256(N), (unsigned) B), 256, 0, s>>>(
            st.streams, *pending.mix, *pending.w, st.upd, pending.stride);
    }

    pf_mark(PF_HEAD);
    // 3. Final head + vocabulary-split LM head (multi-row in verify_mode, else last token t = B - 1)
    if (verify_mode) {
        k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur);
        if (model_.has_mtp()) {
            ck(cudaMemcpyAsync(st.mtp_h_save, st.cur, (size_t) B * N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp h_save verify eager");
        }
        float* v_logits = reinterpret_cast<float*>(st.branch_arena); // [B, VOCAB_CARD] (<= 4 MiB, branch_arena idle after L39)
        gemm_q8s(st, cw.output_w, st.cur, v_logits, N, VOCAB_CARD, B, VOCAB_CARD, 0, 1.0f, false, false);
        if (cur_verify_out_ == VerifyOut::Argmax) {
            k_argmax_rows<<<B, 256, 0, s>>>(v_logits, VOCAB_CARD, st.d_argmax_id, st.d_argmax_val);
            ck(cudaMemcpyAsync(st.h_argmax_id, st.d_argmax_id, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "argmax id D2H");
            ck(cudaMemcpyAsync(st.h_argmax_val, st.d_argmax_val, (size_t) B * sizeof(float), cudaMemcpyDeviceToHost, s), "argmax val D2H");
        } else {
            for (int t = 0; t < B; ++t) {
                ck(cudaMemcpyAsync(host_verify_logits_ + (size_t) t * VOCAB + (size_t) c * VOCAB_CARD,
                                   v_logits + (size_t) t * VOCAB_CARD,
                                   (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "verify logits D2H");
            }
        }
    } else if (model_.has_mtp() && B > 1) {
        // Compute final head hidden states for ALL B tokens in this prefill chunk, then advance MTP KV on shifted pairs
        k_hc_read_rmsnorm_batch<<<B, 256, 0, s>>>(st.streams, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.mtp_pf_h);
        if (ckpt_off > 0) {   // row 1: run_mtp_prefill_chunk_card uses row 0
            ck(cudaMemcpyAsync(st.mtp_h_save + N, st.mtp_pf_h + (size_t) (ckpt_off - 1) * N, (size_t) N * sizeof(float),
                               cudaMemcpyDeviceToDevice, s), "ckpt mtp_h");
        }
        if (need_logits) {
            const float* last_h = st.mtp_pf_h + (size_t) (B - 1) * N;
            gemm_q8s(st, cw.output_w, last_h, st.logits, N, VOCAB_CARD, 1, VOCAB_CARD, 0, 1.0f, false, false);
            ck(cudaMemcpyAsync(host_logits_ + (size_t) c * VOCAB_CARD, st.logits,
                               (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H");
        }
        take_over(st.pair_end_ev);   // the MTP layer starts from the last hidden row of the tokens before
        run_mtp_prefill_chunk_card(c, tokens, B, pos0, &ar_call);
    } else if (need_logits || (model_.has_mtp() && B == 1)) {
        const float* last_stream = st.streams + (size_t) (B - 1) * (HC * N);
        k_hc_read_rmsnorm_batch<<<1, 256, 0, s>>>(last_stream, cw.hc_head_read, cw.output_norm, arch.rms_eps, st.cur);
        if (model_.has_mtp() && B == 1) {
            ck(cudaMemcpyAsync(st.mtp_h_save, st.cur, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp h_save eager1");
        }
        if (need_logits) {
            gemm_q8s(st, cw.output_w, st.cur, st.logits, N, VOCAB_CARD, 1, VOCAB_CARD, 0, 1.0f, false, false);
            ck(cudaMemcpyAsync(host_logits_ + (size_t) c * VOCAB_CARD, st.logits,
                               (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H");
        }
    }
    if (B == 1 && arch.n_moe_layers > 0) {
        ck(cudaMemcpyAsync(st.h_step_topk, st.d_step_topk,
                           (size_t) arch.n_moe_layers * TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "step_topk D2H");
    }
    pf_mark(PF_HEAD);
    k_report_err<<<1, 1, 0, s>>>(st.d_ar_err, st.d_ar_err_host);
    pass_on(st.pair_end_ev);
    ck(cudaGetLastError(), "forward launch");
}

void NcEngine::run_forward_card(int c, const int32_t* tokens, int B, int pos0, bool need_logits) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;

    if (st.swap_pending) {
        ck(cudaStreamWaitEvent(st.stream, st.swap_done_ev, 0), "wait swap_done_ev");
        if (st.lane1.stream) {
            ck(cudaStreamWaitEvent(st.lane1.stream, st.swap_done_ev, 0), "wait swap_done_ev lane1");
        }
        st.swap_pending = false;
    }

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
            const uint32_t eb = *st.h_ar_err;
            std::fprintf(stderr, "nemochonk: card %d peer allreduce error bits=0x%x (call_id=%u, B=%d, pos0=%d)\n",
                         c, eb, (eb >> 8) ? ((eb >> 8) - 1u) : 0u, 1, pos0);
            throw std::runtime_error(card_error_text(eb));
        }
        if (arch.n_moe_layers > 0) {
            model_.finish_decode_step(c, st.h_step_topk, st.swap_stream);
            ck(cudaEventRecord(st.swap_done_ev, st.swap_stream), "record swap_done_ev");
            st.swap_pending = true;
        }
        return;
    }

    const bool verify_mode = cur_verify_mode_;
    if (verify_mode && B >= 2 && B <= MAX_VERIFY_B && (pos0 >= IDX_TOP_K || pos0 + B <= IDX_TOP_K)) {
        const bool long_ctx = (pos0 >= IDX_TOP_K);
        for (int i = 0; i < B; ++i) st.h_verify_args[i] = tokens[i];
        st.h_verify_args[MAX_VERIFY_B] = pos0;
        std::memcpy(&st.h_verify_args[MAX_VERIFY_B + 1], &cur_cand_range_, sizeof(float));
        *st.h_ar_err = 0;
        std::atomic_thread_fence(std::memory_order_release);

        if (peer_on_ && st.use_decode_graph) {
            cudaGraphExec_t& gexec = st.verify_graph[(int) cur_verify_out_][long_ctx][B];
            if (!gexec) {
                cudaGraph_t g = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "verify graph begin capture");
                try {
                    run_forward_verify_dispatch(c, B, long_ctx, cur_verify_out_);
                } catch (...) {
                    cudaGraph_t junk = nullptr;
                    (void) cudaStreamEndCapture(s, &junk);
                    if (junk) (void) cudaGraphDestroy(junk);
                    throw;
                }
                ck(cudaStreamEndCapture(s, &g), "verify graph end capture");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                if (hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != hipSuccess) {
                    (void) cudaGraphDestroy(g);
                    throw std::runtime_error("nemochonk: hipGraphInstantiate(verify) failed");
                }
#else
                if (cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != cudaSuccess) {
                    (void) cudaGraphDestroy(g);
                    throw std::runtime_error("nemochonk: cudaGraphInstantiate(verify) failed");
                }
#endif
                (void) cudaGraphDestroy(g);
                if (!bar_.wait(NCARD)) {
                    throw std::runtime_error("nemochonk: peer aborted during verify graph capture");
                }
            }
            ck(cudaGraphLaunch(gexec, s), "verify graph launch");
        } else {
            if (verify_prof_ && c == 0) st.prof_ev_n = 0;
            run_forward_verify_dispatch(c, B, long_ctx, cur_verify_out_);
            if (verify_prof_ && c == 0 && st.prof_ev_n > 0 && st.prof_ev_n < CardState::PROF_MAX_EV) {
                (void) cudaEventRecord(st.prof_ev[st.prof_ev_n], s);
                st.prof_ev_n++;
            }
            ck(cudaGetLastError(), "verify forward launch");
        }
        ck(cudaStreamSynchronize(s), "verify forward sync");
        if (verify_prof_ && c == 0 && st.prof_ev_n >= 2) {
            for (int i = 0; i < st.prof_ev_n - 1; ++i) {
                float ems = 0.0f;
                if (cudaEventElapsedTime(&ems, st.prof_ev[i], st.prof_ev[i + 1]) == cudaSuccess) {
                    prof_ms_[st.prof_ev_bkt[i]] += (double) ems;
                }
            }
            prof_verify_calls_++;
            st.prof_ev_n = 0;
        }
        if (*st.h_ar_err != 0) {
            const uint32_t eb = *st.h_ar_err;
            std::fprintf(stderr, "nemochonk: card %d peer allreduce error bits=0x%x (call_id=%u, B=%d, pos0=%d)\n",
                         c, eb, (eb >> 8) ? ((eb >> 8) - 1u) : 0u, B, pos0);
            throw std::runtime_error(card_error_text(eb));
        }
        if (arch.n_moe_layers > 0) {
            model_.finish_decode_step(c, st.h_step_topk, st.swap_stream, B);
            ck(cudaEventRecord(st.swap_done_ev, st.swap_stream), "record swap_done_ev");
            st.swap_pending = true;
        }
        return;
    }

    if (cur_batch2_ > 0) {
        // Both passes wait for each other's card inside their own kernels, so they must be queued in the same order on both cards.
        enqueue_pass_card(c, tokens, B, pos0, false, 0, PassRole::First);
        {
            struct UseLane1 {
                CardState& st;
                explicit UseLane1(CardState& x) : st(x) { std::swap(static_cast<LaneScratch&>(st), st.lane1); }
                ~UseLane1() { std::swap(static_cast<LaneScratch&>(st), st.lane1); }
            } lane(st);
            enqueue_pass_card(c, tokens + B, cur_batch2_, pos0 + B, need_logits, cur_ckpt_off_, PassRole::Second);
        }
        ck(cudaStreamSynchronize(st.lane1.stream), "forward sync lane1");
    } else {
        enqueue_pass_card(c, tokens, B, pos0, need_logits, verify_mode ? 0 : cur_ckpt_off_, PassRole::Single);
    }
    ck(cudaGetLastError(), "forward launch");
    ck(cudaStreamSynchronize(s), "forward sync");
    if (st.prof_ev_n > 0 && prefill_prof_) {
        for (int i = 0; i + 1 < st.prof_ev_n; ++i) {
            float ems = 0.0f;
            if (cudaEventElapsedTime(&ems, st.prof_ev[i], st.prof_ev[i + 1]) == cudaSuccess) pf_ms_[st.prof_ev_bkt[i]] += (double) ems;
        }
        st.prof_ev_n = 0;
        pf_tokens_ += st.prof_pf_tokens;
        ++pf_calls_;
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_ && *st.h_ar_err != 0) {
        const uint32_t eb = *st.h_ar_err;
        std::fprintf(stderr, "nemochonk: card %d peer allreduce error bits=0x%x (call_id=%u, B=%d, pos0=%d)\n",
                     c, eb, (eb >> 8) ? ((eb >> 8) - 1u) : 0u, B, pos0);
        throw std::runtime_error(card_error_text(eb));
    }
#endif

    // End-of-decode-step asynchronous Swap-Pool promotion (zero mid-layer syncs!)
    if (B == 1 && arch.n_moe_layers > 0) {
        model_.finish_decode_step(c, st.h_step_topk, st.swap_stream);
        ck(cudaEventRecord(st.swap_done_ev, st.swap_stream), "record swap_done_ev");
        st.swap_pending = true;
    }
}

void NcEngine::reset() {
    wait_prefix_save();
    if (verify_prof_ || prefill_prof_) dump_and_reset_prof("reset");
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    ar_resync_ = dirty_state_;
    if (ar_resync_) ++ar_epoch_;
    dirty_state_ = true;  // until the cards are clean: a throw below must not leave the old history reusable
    dispatch_cmd(Cmd::Reset);
    if (worker_err_) std::rethrow_exception(worker_err_);
    pos_ = 0;
    mtp_pos_ = 0;
    dirty_state_ = false;
    history_.clear();
    if (model_.has_mtp() && draft_vocab_base_ > 0) {
        set_mtp_draft_vocab(draft_vocab_base_);
    }
    refresh_vram_cache();
}

size_t NcEngine::kv_bytes_for(int n_tokens) const {
    const size_t cs = ElasticBuf::chunk_size();
    size_t total = 0;
    for (size_t b : kv_layer_bytes(std::min(n_tokens, max_ctx_))) total += (b + cs - 1) / cs * cs;
    return total * (size_t) model_.arch().n_attn_layers;
}

void NcEngine::ensure_kv_mapped(int min_tokens) {
    if (!elastic_kv_ || min_tokens <= 0) return;
    if (min_tokens > max_ctx_) min_tokens = max_ctx_;
    const auto bytes = kv_layer_bytes(min_tokens);
    const int n_attn = model_.arch().n_attn_layers;
    bool changed = false;
    for (int c = 0; c < NCARD; ++c) {
        CardState& st = *cs_[c];
        size_t kv_mapped = 0;
        for (const auto& eb : st.kv_elastic) kv_mapped += eb.mapped_bytes();
        const size_t before = st.lent_buf.mapped_bytes() + kv_mapped;
        auto map_all = [&]() {
            for (int a = 0; a < n_attn; ++a) {
                for (int k = 0; k < 6; ++k) {
                    if (!st.kv_elastic[(size_t) a * 6 + k].ensure(bytes[(size_t) k])) return false;
                }
            }
            std::vector<ElasticBuf*> bufs;
            for (auto& eb : st.kv_elastic) bufs.push_back(&eb);
            return ElasticBuf::flush_remapped(bufs);
        };
        const size_t kv_need = kv_bytes_for(min_tokens);
        if (st.lent_buf.mapped_bytes() > 0) shrink_lent(c, kv_bytes_for(max_ctx_) - kv_need);
        if (st.lent_buf.mapped_bytes() > 0 && kv_need > kv_mapped) {
            // Another program may have taken VRAM since: the experts give up more, so that the reserve stays free.
            size_t free_b = 0, total_b = 0;
            const size_t want = kv_need - kv_mapped + kv_lend_reserve_b_;
            if (cudaSetDevice(st.dev) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < want) {
                const size_t lent = st.lent_buf.mapped_bytes();
                shrink_lent(c, lent - std::min(lent, want - free_b));
            }
        }
        bool ok = map_all();
        if (!ok && st.lent_buf.mapped_bytes() > 0) {
            shrink_lent(c, 0);
            ok = map_all();
        }
        for (int i = 0; !ok && i < 30; ++i) {   // the driver takes a moment to give back what was just freed
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            ok = map_all();
        }
        if (!ok) {
            throw KvMemoryError("card " + std::to_string(c) + " has no memory left for a context of " + std::to_string(min_tokens) + " tokens");
        }
        size_t after = st.lent_buf.mapped_bytes();
        for (const auto& eb : st.kv_elastic) after += eb.mapped_bytes();
        if (after != before) changed = true;
    }
    if (changed) refresh_vram_cache();
}

void NcEngine::shrink_lent(int c, size_t max_bytes) {
    CardState& st = *cs_[c];
    if (st.lent_buf.mapped_bytes() <= max_bytes) return;
    const size_t cs = ElasticBuf::chunk_size();
    const size_t keep = max_bytes / cs * cs;
    ck(cudaSetDevice(st.dev), "lent shrink dev");
    ck(cudaDeviceSynchronize(), "lent shrink sync");   // every stream: experts run on several, and swaps write the pointer tables
    model_.resize_lent(c, (int) (keep / EXP_SLOT_BYTES));
    st.lent_buf.trim(keep);
}

void NcEngine::grow_lent(int c) {
    CardState& st = *cs_[c];
    if (!st.lent_buf.valid()) return;
    const NcExpertCache& ec = model_.card(c).ecache;
    size_t kv_mapped = 0;
    for (const auto& eb : st.kv_elastic) kv_mapped += eb.mapped_bytes();
    const size_t kv_need  = std::max(kv_mapped, kv_bytes_for(kv_plan_tokens_));
    const size_t kv_full  = kv_bytes_for(max_ctx_);
    const size_t mapped   = st.lent_buf.mapped_bytes();
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "lent grow meminfo");
    cached_vram_free_[c].store(free_b, std::memory_order_relaxed);
    cached_vram_total_[c].store(total_b, std::memory_order_relaxed);
    const size_t kv_to_come = kv_need - kv_mapped;
    const size_t room = (free_b > kv_lend_reserve_b_ + kv_to_come) ? free_b - kv_lend_reserve_b_ - kv_to_come : 0;
    const size_t host_experts = (size_t) (ec.total_experts - ec.n_vram_slots) * EXP_SLOT_BYTES;
    const size_t cs = ElasticBuf::chunk_size();
    const size_t target = std::min({kv_full - kv_need, mapped + room, host_experts}) / cs * cs;
    if (target <= mapped) return;
    (void) st.lent_buf.ensure(target);   // less than asked is fine
    if (!ElasticBuf::flush_remapped({&st.lent_buf})) {
        st.lent_buf.trim(mapped);
        return;
    }
    model_.resize_lent(c, (int) (st.lent_buf.mapped_bytes() / EXP_SLOT_BYTES));
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        cached_vram_free_[c].store(free_b, std::memory_order_relaxed);
        cached_vram_total_[c].store(total_b, std::memory_order_relaxed);
    }
}

uint64_t NcEngine::cpu_experts_done() const {
    uint64_t total = 0;
    for (int c = 0; c < NCARD; ++c) total += cs_[c]->cpu_worker.jobs_done();
    return total;
}

size_t NcEngine::kv_mapped_bytes() const {
    size_t total = 0;
    for (int c = 0; c < NCARD; ++c) {
        for (const auto& eb : cs_[c]->kv_elastic) total += eb.mapped_bytes();
    }
    return total;
}

const float* NcEngine::forward_batch(const int* token_ids, int B1, bool compute_logits_last, int ckpt_off, int B2) {
    if (B1 <= 0 || B1 > PREFILL_MAX_B || B2 < 0 || B2 > PREFILL_MAX_B || (B2 > 0 && (!pair_prefill_ || B1 < 32 || B2 < 32))) {
        throw std::runtime_error("nemochonk: invalid batch size " + std::to_string(B1) + "+" + std::to_string(B2));
    }
    if (dirty_state_) {
        throw std::runtime_error("nemochonk: engine state is poisoned after error; call reset() first");
    }
    const int B = B1 + B2;
    if (pos_ + B > max_ctx_) {
        throw std::runtime_error("nemochonk: context length exceeded max_context=" + std::to_string(max_ctx_));
    }
    ensure_kv_mapped(pos_ + B);
    for (int i = 0; i < B; ++i) {
        const int row = cur_images_ ? cur_images_->row_of[(size_t) (pos_ + i)] : -1;
        if (row < 0 && (token_ids[i] < 0 || token_ids[i] >= VOCAB)) {
            throw std::runtime_error("nemochonk: token id out of range: " + std::to_string(token_ids[i]));
        }
        cur_tokens_[i] = row < 0 ? token_ids[i] : IMG_ID;   // the drafter has no picture rows: it reads the plain [IMG]
        cur_image_rows_[i] = row;
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    cur_batch_       = B1;
    cur_batch2_      = B2;
    cur_pos_         = pos_;
    cur_need_logits_ = compute_logits_last;
    cur_ckpt_off_    = ckpt_off;
    if (cpu_experts_ && B == 1
#ifdef FNX_NC_FAULT_INJECT
        && !g_fault_cpu_stall.exchange(false)
#endif
    ) {
        for (int c = 0; c < NCARD; ++c) cs_[c]->cpu_worker.set_active(true);
    }
    dispatch_cmd(Cmd::Forward);
    cur_batch2_ = 0;
    if (cpu_experts_ && B == 1) {
        for (int c = 0; c < NCARD; ++c) cs_[c]->cpu_worker.set_active(false);
    }
    if (worker_err_) {
        dirty_state_ = true;
        pos_ = 0;
        history_.clear();
        std::rethrow_exception(worker_err_);
    }
    for (int i = 0; i < B; ++i) history_.push_back(token_ids[i]);
    pos_ += B;
    if (model_.has_mtp()) {
        if (B > 1) {
            mtp_pos_ += (cur_pos_ == 0) ? (B - 1) : B;
        } else {
            // B == 1: cur_pos_ == 0 copies st.mtp_h_save -> st.mtp_h_cur (mtp_pos stays 0); cur_pos_ > 0 advances MTP KV by 1
            mtp_anchor_tok_ = cur_tokens_[0];
            mtp_sync_matched_ = (cur_pos_ == 0) ? -1 : 0;
            bar_.reset_abort();
            dispatch_cmd(Cmd::MtpSyncOne);
            if (worker_err_) {
                dirty_state_ = true;
                pos_ = 0;
                mtp_pos_ = 0;
                history_.clear();
                std::rethrow_exception(worker_err_);
            }
            if (cur_pos_ > 0) mtp_pos_ += 1;
        }
    }
    return compute_logits_last ? host_logits_ : nullptr;
}

const float* NcEngine::forward_one(int token_id, bool compute_logits) {
    return forward_batch(&token_id, 1, compute_logits);
}

void NcEngine::rollback_gdp_card(int c, int n_keep, bool sync_stream) {
    CardState& st = *cs_[c];
    const NcArch& arch = model_.arch();
    if (arch.n_gdp_layers <= 0) return;
    cudaStream_t s = st.stream;
    k_gdp_fused_replay_all<<<dim3((unsigned) GDP_H_CARD, (unsigned) arch.n_gdp_layers), 512, 0, s>>>(
        st.gdp_conv_state_buf, st.gdp_state_buf, st.gdp_conv_bak, st.gdp_state_bak, st.d_gdp_ptrs,
        st.gdp_qkv_save, st.gdp_alpha_save, st.gdp_beta_save,
        arch.ssm_decay_min, n_keep);
    if (two_stage_idx_ && !st.idx_env_min.empty()) {
        const int new_pos = verify_pos0_ + n_keep;
        if (new_pos > 0 && (new_pos % IDX_ENV_PAGE) != 0) {
            const int p_tail = new_pos / IDX_ENV_PAGE;
            for (int a = 0; a < arch.n_attn_layers; ++a) {
                k_idx_env_update_range<<<1, 128, 0, s>>>(
                    st.k_idx_cache_q[(size_t) a], st.k_idx_cache_d[(size_t) a],
                    st.idx_env_min[(size_t) a], st.idx_env_max[(size_t) a], p_tail, new_pos);
            }
        }
    }
    if (sync_stream) {
        ck(cudaStreamSynchronize(s), "rollback gdp sync");
    }
}

void NcEngine::verify_batch(const int32_t* token_ids, int B, bool need_full_logits, const SampleParams* sp) {
    if (dirty_state_) {
        throw std::runtime_error("nemochonk: engine state is poisoned after error; call reset() first");
    }
    if (B < 2 || B > MAX_VERIFY_B) {
        throw std::runtime_error("nemochonk: verify batch B=" + std::to_string(B) + " out of range");
    }
    if (pos_ + B > max_ctx_) {
        throw std::runtime_error("nemochonk: context length " + std::to_string(pos_ + B) +
                                 " exceeds max_context=" + std::to_string(max_ctx_));
    }
    ensure_kv_mapped(pos_ + B);
    for (int i = 0; i < B; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= VOCAB) {
            throw std::runtime_error("nemochonk: token_id out of range: " + std::to_string(token_ids[i]));
        }
        cur_tokens_[i] = token_ids[i];
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    verify_pos0_            = pos_;
    verify_B_               = B;
    cur_batch_              = B;
    cur_pos_                = pos_;
    cur_need_logits_        = true;
    cur_verify_mode_        = true;
    cur_verify_out_         = need_full_logits ? VerifyOut::Logits : VerifyOut::Argmax;
    // Beyond e^-8 of the best token's weight there are too many tokens to send. A pass over the IDX_TOP_K boundary sends whole rows.
    if (need_full_logits && sp && cs_[0]->h_cands && (pos_ >= IDX_TOP_K || pos_ + B <= IDX_TOP_K) && NcSampler::range(*sp) <= 8.0f) {
        cur_verify_out_ = VerifyOut::Candidates;
        cur_cand_range_ = NcSampler::range(*sp);
    }
    if (cpu_experts_) {
        for (int c = 0; c < NCARD; ++c) cs_[c]->cpu_worker.set_active(true);
    }
    try {
        dispatch_cmd(Cmd::Forward);
    } catch (...) {
        if (cpu_experts_) {
            for (int c = 0; c < NCARD; ++c) cs_[c]->cpu_worker.set_active(false);
        }
        cur_verify_mode_ = false;
        throw;
    }
    if (cpu_experts_) {
        for (int c = 0; c < NCARD; ++c) cs_[c]->cpu_worker.set_active(false);
    }
    cur_verify_mode_ = false;
    if (worker_err_) {
        dirty_state_ = true;
        pos_ = 0;
        history_.clear();
        std::rethrow_exception(worker_err_);
    }
    if (!need_full_logits) {
        for (int t = 0; t < B; ++t) {
            int32_t best_id = -1;   // no finite logit
            float best_val  = -INFINITY;
            bool has_finite = false;
            for (int c = 0; c < NCARD; ++c) {
                const float v    = cs_[c]->h_argmax_val[t];
                const int32_t id = c * VOCAB_CARD + cs_[c]->h_argmax_id[t];
                if (std::isfinite(v) && (!has_finite || v > best_val || (v == best_val && id < best_id))) {
                    has_finite = true;
                    best_val   = v;
                    best_id    = id;
                }
            }
            verify_argmax_id_[t] = best_id;
        }
    }
    for (int i = 0; i < B; ++i) history_.push_back(token_ids[i]);
    pos_ += B;
}

void NcEngine::rollback_verify(int n_keep) {
    if (n_keep < 1 || n_keep >= verify_B_) {
        throw std::runtime_error("nemochonk: invalid rollback n_keep=" + std::to_string(n_keep));
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    cur_rollback_keep_ = n_keep;
    dispatch_cmd(Cmd::RollbackVerify);
    if (worker_err_) {
        dirty_state_ = true;
        pos_ = 0;
        history_.clear();
        std::rethrow_exception(worker_err_);
    }
    pos_ = verify_pos0_ + n_keep;
    history_.resize((size_t) pos_);
}

int NcEngine::eval_prompt(const std::vector<int>& tokens,
                          const std::atomic<bool>& cancel_flag,
                          const std::function<void(int, int)>& on_progress,
                          int* out_processed,
                          const PromptImages* images) {
    if ((int) tokens.size() > max_ctx_) {
        throw std::runtime_error("nemochonk: prompt length " + std::to_string(tokens.size()) +
                                 " exceeds max_context=" + std::to_string(max_ctx_));
    }
    wait_prefix_save();
    struct KeepKv {   // a reset for this prompt leaves the KV memory mapped that the prompt will need
        int& t;
        ~KeepKv() { t = 0; }
    } keep_kv{reset_keep_tokens_};
    reset_keep_tokens_ = (int) tokens.size();
    struct Images {   // for the forwards of this prompt only
        const PromptImages*& p;
        ~Images() { p = nullptr; }
    } images_guard{cur_images_};
    cur_images_ = images;
    int reused = 0;
    if (!dirty_state_ && !history_.empty() && history_.size() < tokens.size()) {
        bool match = true;
        for (size_t i = 0; i < history_.size(); ++i) {
            if (history_[i] != tokens[i]) { match = false; break; }
        }
        if (match) reused = (int) history_.size();
    }
    if (reused == 0 && prefix_cache_ && (int) tokens.size() > NcPrefixCache::PAGE_TOKS) {
        const auto hit = prefix_cache_->lookup(tokens.data(), (int) tokens.size());
        if (hit.matched_tokens > 0 && hit.checkpoint != nullptr) {
            std::vector<const void*> raw_pages;
            raw_pages.reserve(hit.pages.size());
            for (const auto* p : hit.pages) raw_pages.push_back(p);
            restore_prefix_from_cache(tokens.data(), hit.matched_tokens, raw_pages, hit.checkpoint);
            reused = hit.matched_tokens;
        }
    }
    if (reused == 0) {
        reset();
    }

    constexpr int P = NcPrefixCache::PAGE_TOKS;
    const int total = (int) tokens.size();
    kv_plan_tokens_ = total;
    ensure_kv_mapped(total);   // once, not at every chunk: a prompt that does not fit fails here, before any work
    // Without reasoning the server ends the prompt with an empty thinking block, which the next turn's history leaves
    // out. A checkpoint with a part of it inside would never match again.
    const int tail = (total >= 2 && tokens[(size_t) total - 2] == THINK_ID && tokens[(size_t) total - 1] == THINK_END_ID) ? 2 : 1;
    const int align_stop = (prefix_cache_ && total > NcPrefixCache::PAGE_TOKS)
        ? (((total - tail) / NcPrefixCache::PAGE_TOKS) * NcPrefixCache::PAGE_TOKS)
        : 0;
    int done = reused;
    // Scan contiguous cached prefix so decode-generated pages skipped by history_ reuse are still persisted,
    // and touch active root pages so stale branches/checkpoints are evicted before Page 0.
    int cached_up_to = (prefix_cache_ && align_stop > 0)
        ? prefix_cache_->first_missing_page_tokens(tokens.data(), align_stop)
        : ((reused / NcPrefixCache::PAGE_TOKS) * NcPrefixCache::PAGE_TOKS);
    if (prefix_cache_ && cached_up_to > 0) {
        prefix_cache_->touch_prefix(tokens.data(), cached_up_to);
    }
    bool promoted_early = false;
    int last_promote_done = reused;
    for (int i = reused; i < total; ) {
        if (cancel_flag.load(std::memory_order_acquire)) break;
        int B = std::min(prefill_chunk_, total - i);
        if (pos_ < IDX_TOP_K && pos_ + B > IDX_TOP_K) B = IDX_TOP_K - pos_;
        // Two passes at once, when there are enough tokens for a second one. The state after a multiple of 8192 tokens is
        // saved between forwards, so such a boundary stays at the end of one.
        int B2 = 0;
        if (pair_prefill_) {
            const int rest = total - (i + B);
            if (rest >= PAIR_SECOND_MIN && B >= PAIR_SECOND_MIN && (i + B) % 8192 != 0) {
                B2 = std::min(prefill_chunk_, rest);
                if (pos_ + B < IDX_TOP_K && pos_ + B + B2 > IDX_TOP_K) B2 = IDX_TOP_K - (pos_ + B);
                if (B2 < PAIR_SECOND_MIN) B2 = 0;   // FNX_PREFILL_CHUNK just below IDX_TOP_K
            }
        }
        // The checkpoint at align_stop is taken inside the last pass. It needs the last 3 inputs before it from this pass.
        // align_stop is at most a page before the end, so it is never in the first pass of a pair.
        int& B_last = (B2 > 0) ? B2 : B;
        const int p_last = pos_ + (B2 > 0 ? B : 0);
        int ckpt_off = (align_stop > p_last && p_last + B_last > align_stop) ? (align_stop - p_last) : 0;
        if (ckpt_off > 0 && ckpt_off < 3) {
            if (B2 > 0) {
                B2 = 0;
            } else {
                B = ckpt_off;
            }
            ckpt_off = 0;
        }
        const bool last = (i + B + B2 == total);
        forward_batch(tokens.data() + i, B, last, ckpt_off, B2);
        i += B + B2;
        done = i;
        if (prefix_cache_ && done > reused) {   // also when cancelled: the pass is whole, so its pages and checkpoint are good
            const bool ckpt_now = ckpt_off > 0 || done == align_stop || done % 8192 == 0;
            // MTP KV is stored shifted by 1 row (page p holds MTP rows [64*p-1 .. 64*p+62], page 0 holds [0..62]),
            // so every full 64-token page depends strictly on tokens[0..64*(p+1)-1] and is complete at `done`.
            const int pages_to = (align_stop > 0) ? std::max(cached_up_to, std::min(align_stop, (done / P) * P)) : cached_up_to;
            if (ckpt_now || pages_to > cached_up_to) {
                start_prefix_save(tokens.data(), cached_up_to, pages_to, !ckpt_now ? 0 : (ckpt_off > 0) ? align_stop : done, ckpt_off > 0);
            }
            cached_up_to = pages_to;
        }
        if (on_progress) {
            on_progress(done, total);
        }
        if (!promoted_early && !cancel_flag.load(std::memory_order_acquire) &&
            (done - reused) >= 512 && (total - done) >= 2048 && model_.arch().n_moe_layers > 0) {
            promote_prompt_experts(INT_MAX);
            promoted_early = true;
            last_promote_done = done;
        }
    }
    const bool promote = !cancel_flag.load(std::memory_order_acquire) && (done - last_promote_done) >= 64 && model_.arch().n_moe_layers > 0;
    promote_tokens_ = promote ? done - last_promote_done : 0;
    refresh_vram_cache();
    if (out_processed) *out_processed = done;
    return reused;
}

void NcEngine::promote_prompt_experts(int max_swaps) {
    cur_promote_swaps_ = max_swaps;
    bar_.reset_abort();
    dispatch_cmd(Cmd::PromotePrefill);
    if (worker_err_) {
        dirty_state_ = true;
        std::rethrow_exception(worker_err_);
    }
}

void NcEngine::finish_prompt() {
    // A swap takes 0.26 ms and a prompt token about 0.2 ms, so this many swaps cost about 2% of the prompt's time.
    if (promote_tokens_ > 0) {
        promote_prompt_experts(nc_fast_paths() ? promote_tokens_ / 64 : INT_MAX);
    } else if (kv_lend_ && model_.arch().n_moe_layers > 0) {
        // Reclaim freed KV VRAM into lent expert slots even after short (< 64 tok) or prefix-reused prompts.
        promote_prompt_experts(0);
    }
    promote_tokens_ = 0;
    if (model_.has_mtp() && draft_vocab_base_ > 0) register_draft_tokens(history_.data(), (int) history_.size());
    refresh_vram_cache();
}

int NcEngine::sample(const SampleParams& sp, const std::vector<int>& history, std::mt19937_64& rng) const {
    bool accepted = false;
    return sampler_.sample(host_logits_, VOCAB, sp, history.data(), (int) history.size(), rng, -1, accepted);
}

int NcEngine::verify_sample_step(int row, int draft_tok, const SampleParams& sp, int hist_len,
                                 std::mt19937_64& rng, bool& accepted_draft, const DraftDist* drawn_from) const {
    if (cur_verify_out_ == VerifyOut::Candidates) {
        float best = -INFINITY;
        for (const auto& st : cs_) best = std::max(best, st->h_cands[(size_t) row * CAND_BLOCKS].row_max);
        cand_rows_.clear();
        bool all = true;
        for (int c = 0; c < NCARD; ++c) {
            const CandBlock* b = cs_[c]->h_cands + (size_t) row * CAND_BLOCKS;
            if (b->row_max < best - cur_cand_range_) continue;
            for (int i = 0; i < CAND_BLOCKS; ++i) {
                all = all && b[i].n <= CandBlock::CAP;
                for (int j = 0; j < std::min(b[i].n, CandBlock::CAP); ++j) cand_rows_.emplace_back(b[i].logit[j], c * VOCAB_CARD + b[i].id[j]);
            }
        }
        if (all) return sampler_.sample_top(cand_rows_, best, sp, rng, draft_tok, accepted_draft, drawn_from);
        // Too many candidates for the blocks: fetch the row, which stays on the cards until the next pass
        for (int c = 0; c < NCARD; ++c) {
            CardState& st = *cs_[c];
            ck(cudaSetDevice(st.dev), "cudaSetDevice(verify row)");
            ck(cudaMemcpyAsync(host_verify_logits_ + (size_t) row * VOCAB + (size_t) c * VOCAB_CARD,
                               reinterpret_cast<const float*>(st.branch_arena) + (size_t) row * VOCAB_CARD,
                               (size_t) VOCAB_CARD * sizeof(float), cudaMemcpyDeviceToHost, st.stream), "verify row D2H");
            ck(cudaStreamSynchronize(st.stream), "verify row sync");
        }
    }
    return sampler_.sample(verify_logits(row), VOCAB, sp, history_.data(), std::min(hist_len, (int) history_.size()),
                           rng, draft_tok, accepted_draft, drawn_from);
}

void NcEngine::refresh_vram_cache() const {
    for (int c = 0; c < NCARD; ++c) {
        (void) cudaSetDevice(model_.card(c).dev);
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
            cached_vram_free_[c].store(f, std::memory_order_relaxed);
            cached_vram_total_[c].store(t, std::memory_order_relaxed);
        }
    }
}

std::vector<VramCardInfo> NcEngine::vram_info(bool live_query) const {
    if (live_query) refresh_vram_cache();
    std::vector<VramCardInfo> out(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        out[(size_t) c].dev = model_.card(c).dev;
        const size_t f = cached_vram_free_[c].load(std::memory_order_relaxed);
        const size_t t = cached_vram_total_[c].load(std::memory_order_relaxed);
        out[(size_t) c].free_b  = f;
        out[(size_t) c].total_b = t;
        out[(size_t) c].used_b  = (t > f) ? (t - f) : 0;
        const auto& ec = model_.card(c).ecache;
        out[(size_t) c].ec_hits          = ec.hits.load(std::memory_order_relaxed);
        out[(size_t) c].ec_miss          = ec.misses.load(std::memory_order_relaxed);
        out[(size_t) c].ec_swaps         = ec.swaps.load(std::memory_order_relaxed);
        out[(size_t) c].ec_vram_slots    = ec.n_vram_slots + ec.n_lent_used.load(std::memory_order_relaxed);
        out[(size_t) c].ec_total_experts = ec.total_experts;
        out[(size_t) c].static_vram_b    = model_.card(c).static_vram_bytes;
    }
    return out;
}

void NcEngine::run_mtp_forward_step_body(int c, bool long_ctx, bool compute_logits) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcMtpCardW& mw = cw.mtp;
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;
    int ar_call = 0;
    const bool do_prof = (verify_prof_ && c == 0 && compute_logits);
    auto prof_mark = [&](int bkt) {
        if (do_prof && st.prof_ev_n < CardState::PROF_MAX_EV) {
            (void) cudaEventRecord(st.prof_ev[st.prof_ev_n], s);
            st.prof_ev_bkt[st.prof_ev_n] = bkt;
            st.prof_ev_n++;
        }
    };

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_) {
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
#endif

    // 1. Input norm: Card 0 normalizes token_embd[tok] (norm_e); Card 1 normalizes mtp_h_draft (norm_h)
    prof_mark(14);
    if (c == 0) {
        k_mtp_prep_in_batch<true><<<1, 512, 0, s>>>(
            model_.embd_dev_ptr(0), st.d_mtp_args, nullptr, mw.norm_e, arch.rms_eps, nullptr, st.act_xq, st.act_xd);
    } else {
        k_mtp_prep_in_batch<false><<<1, 512, 0, s>>>(
            nullptr, nullptr, st.mtp_h_draft, mw.norm_h, arch.rms_eps, nullptr, st.act_xq, st.act_xd);
    }
    gemm_q8s(st, mw.linear_half, nullptr, st.upd, N, N, 1, N, 0, 1.0f, false, false, true);

    if (peer_on_) {
        k_p2p_allreduce_f32_mtp_init_1blk<<<1, 1024, 0, s>>>(
            st.mtp_res, st.upd, mw.attn_norm, st.cur, st.act_xq, st.act_xd,
            mw.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
            arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
            AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
    } else {
        allreduce_card(c, st.upd, N, ar_call);
        k_mtp_init_norms_batch<<<1, 512, 0, s>>>(
            st.mtp_res, st.upd, mw.attn_norm, st.cur, st.act_xq, st.act_xd,
            mw.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd, arch.rms_eps);
    }

    // 2. Single-layer Sparse MQA + DSA Indexer
    prof_mark(15);
    if (!long_ctx) {
        NcQ8SegDesc<4, 2> desc{};
        desc.q[0] = mw.mqa_wq.q; desc.d[0] = mw.mqa_wq.d; desc.out[0] = st.mqa_q;     desc.end[0] = N_HEAD_CARD * HD;
        desc.q[1] = mw.mqa_wk.q; desc.d[1] = mw.mqa_wk.d; desc.out[1] = st.mqa_k;     desc.end[1] = desc.end[0] + HD;
        desc.q[2] = mw.mqa_wv.q; desc.d[2] = mw.mqa_wv.d; desc.out[2] = st.mqa_v;     desc.end[2] = desc.end[1] + HD;
        desc.q[3] = mw.idx_wk.q; desc.d[3] = mw.idx_wk.d; desc.out[3] = st.idx_k_raw; desc.end[3] = desc.end[2] + IDX_DIM;
        k_q8s_gemv_segs_sudot4<4, 2><<<(desc.end[3] + 15) / 16, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N);

        k_mqa_ln_store_kv_q8_decode<<<1, 256, 0, s>>>(
            st.mqa_k, st.mqa_v, st.idx_k_raw, mw.idx_k_norm, mw.idx_k_norm_b, arch.ln_eps,
            st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.mtp_k_idx_q, st.mtp_k_idx_d, st.d_mtp_args + 1);
        prof_mark(16);
        k_mqa_split_kv_shared_q8_decode<false><<<MQA_SPLIT_K, 256, 0, s>>>(
            st.mqa_q, st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d,
            nullptr, st.d_mtp_args + 1, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
    } else {
        constexpr float IDX_W_SCALE = 0.04419417382415922f;
        NcQ8SegDesc<5, 2> desc{};
        desc.q[0] = mw.mqa_wq.q;   desc.d[0] = mw.mqa_wq.d;   desc.out[0] = st.mqa_q;     desc.end[0] = N_HEAD_CARD * HD;
        desc.q[1] = mw.mqa_wk.q;   desc.d[1] = mw.mqa_wk.d;   desc.out[1] = st.mqa_k;     desc.end[1] = desc.end[0] + HD;
        desc.q[2] = mw.mqa_wv.q;   desc.d[2] = mw.mqa_wv.d;   desc.out[2] = st.mqa_v;     desc.end[2] = desc.end[1] + HD;
        desc.q[3] = mw.idx_wk.q;   desc.d[3] = mw.idx_wk.d;   desc.out[3] = st.idx_k_raw; desc.end[3] = desc.end[2] + IDX_DIM;
        desc.q[4] = mw.idx_proj.q; desc.d[4] = mw.idx_proj.d; desc.out[4] = st.idx_w;     desc.end[4] = desc.end[3] + IDX_HEADS;
        k_q8s_gemv_segs_sudot4<5, 2><<<(desc.end[4] + 15) / 16, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N, IDX_W_SCALE);

        k_mqa_ln_store_kv_q8_and_idx_q_ln_q8_decode<<<2, 512, 0, s>>>(
            st.mqa_k, st.mqa_v, st.idx_k_raw, mw.idx_k_norm, mw.idx_k_norm_b,
            st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.mtp_k_idx_q, st.mtp_k_idx_d, st.d_mtp_args + 1,
            st.cur, mw.idx_q_norm, mw.idx_q_norm_b, arch.ln_eps, st.sh_xq, st.sh_xd,
            st.idx_hist, st.idx_meta);
        gemm_q8s(st, mw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, 1, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false, true, false, st.sh_xq, st.sh_xd);

        k_indexer_scores_and_hist_q8_decode<<<512, 128, 0, s>>>(
            st.idx_q, st.idx_w, st.mtp_k_idx_q, st.mtp_k_idx_d, st.idx_scores, st.d_mtp_args + 1, st.idx_hist);
        k_indexer_hist_thresh_decode<<<1, 1024, 0, s>>>(st.idx_hist, st.d_mtp_args + 1, st.idx_meta);
        k_indexer_filter_decode<<<64, 256, 0, s>>>(st.idx_scores, st.d_mtp_args + 1, st.idx_meta, st.idx_topk, st.idx_cand_i, st.idx_cand_u);
        k_indexer_finish_decode<<<1, 1024, 0, s>>>(st.idx_scores, st.d_mtp_args + 1, st.idx_meta, st.idx_cand_i, st.idx_cand_u, st.idx_topk);

        prof_mark(16);
        k_mqa_split_kv_shared_q8_decode<true><<<MQA_SPLIT_K, 256, 0, s>>>(
            st.mqa_q, st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d,
            st.idx_topk, st.d_mtp_args + 1, st.mqa_part_out, st.mqa_part_m, st.mqa_part_l);
    }
    k_mqa_combine_q8_decode<<<N_HEAD_CARD, 256, 0, s>>>(st.mqa_part_out, st.mqa_part_m, st.mqa_part_l, st.act_xq, st.act_xd);
    k_q8s_gemv_sudot4<1><<<(N + 7) / 8, 256, 0, s>>>(mw.mqa_wo.q, mw.mqa_wo.d, st.act_xq, st.act_xd, st.upd, N_HEAD_CARD * HD, N, 0, 1.0f, false, false);

    if (peer_on_) {
        k_p2p_allreduce_f32_res_rmsnorm_1blk<<<1, 1024, 0, s>>>(
            st.mtp_res, st.upd, mw.ffn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd,
            c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
            AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
    } else {
        allreduce_card(c, st.upd, N, ar_call);
        k_res_add_rmsnorm_q8_batch<<<1, 512, 0, s>>>(
            st.mtp_res, st.upd, N, mw.ffn_norm, arch.rms_eps, st.cur, st.act_xq, st.act_xd);
    }

    // 3. Shortcut Latent MoE (10 routed + 1 shared)
    prof_mark(17);
    constexpr int PREP_BLKS = ((NEXP + 15) / 16) + (FF_SH_CARD / 32) + (MOE_LATENT / 32);
    k_moe_prep_3way_decode<<<PREP_BLKS, 256, 0, s>>>(
        mw.ffn_gate_inp, mw.exp_probs_b, st.shortcut, arch.router_bias_on_logits,
        st.router_lg, st.router_prob,
        mw.ffn_up_shexp.q, mw.ffn_up_shexp.d, st.act_xq, st.act_xd, st.sh_xq, st.sh_xd,
        mw.ffn_latent_down.q, mw.ffn_latent_down.d, st.shortcut_xq, st.shortcut_xd, st.moe_lat_xq, st.moe_lat_xd);
    k_router_topk_and_shexp_down_decode<<<1 + (N / 16), 256, 0, s>>>(
        st.router_lg, st.router_prob, arch.expert_norm, arch.expert_scale, st.d_topk_id, st.d_topk_w,
        mw.ffn_down_shexp.q, mw.ffn_down_shexp.d, st.sh_xq, st.sh_xd, st.upd);
    k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3((unsigned) (FF_EXP_CARD / 32), TOPK), 256, 0, s>>>(
        mw.d_ep_up, st.d_topk_id, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
    k_mxfp4_moe_down_q8_decode_10<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), TOPK), 128, 0, s>>>(
        mw.d_ep_dn, st.d_topk_id, st.d_topk_w, st.moe_h_xq, st.moe_h_xd, st.moe_dn_part);

    if (peer_on_) {
        k_p2p_allreduce_f32_moe_latent_q8_decode<TOPK><<<1, 1024, 0, s>>>(
            st.upd, st.moe_dn_part, mw.ffn_routed_norm, arch.rms_eps, st.moe_lat_xq, st.moe_lat_xd, c,
            st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
            AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
    } else {
        constexpr int MOE_UPD_STRIDE = N + MOE_LATENT;
        k_mxfp4_moe_down_reduce<TOPK><<<(MOE_LATENT + 255) / 256, 256, 0, s>>>(st.moe_dn_part, st.upd, MOE_UPD_STRIDE);
        allreduce_card(c, st.upd, MOE_UPD_STRIDE, ar_call);
        k_rmsnorm_batch<<<1, 256, 0, s>>>(st.upd, MOE_UPD_STRIDE, N, mw.ffn_routed_norm, MOE_LATENT, arch.rms_eps, st.latent_n);
        k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), 1), 128, 0, s>>>(
            st.latent_n, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
    }

    gemm_q8s(st, mw.ffn_latent_up, nullptr, st.upd, MOE_LATENT, N, 1, N, 0, 1.0f, true, false, true, false, st.moe_lat_xq, st.moe_lat_xd);
    k_res_add_rmsnorm_q8_batch<<<1, 512, 0, s>>>(
        st.mtp_res, st.upd, N, mw.norm_out, arch.rms_eps, st.mtp_h_draft, st.act_xq, st.act_xd);

    if (compute_logits) {
        prof_mark(18);
        if (draft_vocab_base_ > 0) {
            const int n_rows = st.n_draft_rows_cap;
            const int own_parts = (n_rows + 31) / 32;
            const int n_moved = (c == 1) ? draft_moved_rows() : 0;
            const int n_parts = own_parts + (n_moved + 31) / 32;
            float*   part_val  = st.logits;
            int32_t* part_id   = reinterpret_cast<int32_t*>(st.logits + n_parts);
            float*   part_val2 = st.logits + 2 * n_parts;
            float*   row_logits = st.h_draft_logits ? st.logits + 3 * n_parts : nullptr;
            k_q8s_gemv_argmax_indexed_part_sudot4<4><<<own_parts, 256, 0, s>>>(
                cw.output_w.q, cw.output_w.d, st.act_xq, st.act_xd, N, st.d_draft_rows, n_rows, part_val, part_id, part_val2, 0, row_logits);
            if (n_moved > 0) {
                k_q8s_gemv_argmax_indexed_part_sudot4<4><<<n_parts - own_parts, 256, 0, s>>>(
                    st.draft_moved.q, st.draft_moved.d, st.act_xq, st.act_xd, N, nullptr, n_moved,
                    part_val + own_parts, part_id + own_parts, part_val2 + own_parts, VOCAB_CARD,   // ids from VOCAB_CARD up: moved rows (a negative id means none)
                    row_logits ? row_logits + n_rows : nullptr);
            }
            if (row_logits) {
                ck(cudaMemcpyAsync(st.h_draft_logits, row_logits, (size_t) (n_rows + n_moved) * sizeof(float), cudaMemcpyDeviceToHost, s), "draft logits");
            }
            k_argmax_reduce_part<<<1, 256, 0, s>>>(part_val, part_id, n_parts, st.d_argmax_id, st.d_argmax_val, part_val2, st.d_argmax_val2);
        } else {
            constexpr int N_PARTS = (VOCAB_CARD + 31) / 32;  // 4096
            float*   part_val  = st.logits;
            int32_t* part_id   = reinterpret_cast<int32_t*>(st.logits + N_PARTS);
            float*   part_val2 = st.logits + 2 * N_PARTS;
            k_q8s_gemv_argmax_part_sudot4<4><<<N_PARTS, 256, 0, s>>>(
                cw.output_w.q, cw.output_w.d, st.act_xq, st.act_xd, N, VOCAB_CARD, part_val, part_id, part_val2);
            k_argmax_reduce_part<<<1, 256, 0, s>>>(part_val, part_id, N_PARTS, st.d_argmax_id, st.d_argmax_val, part_val2, st.d_argmax_val2);
        }
        ck(cudaMemcpyAsync(st.h_argmax_id, st.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, s), "mtp argmax id");
        ck(cudaMemcpyAsync(st.h_argmax_val, st.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, s), "mtp argmax val");
        ck(cudaMemcpyAsync(st.h_argmax_val2, st.d_argmax_val2, sizeof(float), cudaMemcpyDeviceToHost, s), "mtp argmax val2");
    }
    k_report_err<<<1, 1, 0, s>>>(st.d_ar_err, st.d_ar_err_host);
}

void NcEngine::run_mtp_forward_step_card(int c, int tok, const float* d_h_in, int mtp_p,
                                         bool compute_logits, float* d_h_out) {
    CardState& st = *cs_[c];
    cudaStream_t s = st.stream;

    if (c == 1 && d_h_in != st.mtp_h_draft) {
        ck(cudaMemcpyAsync(st.mtp_h_draft, d_h_in, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp h_in copy");
    }
    st.h_mtp_args[0] = tok;
    st.h_mtp_args[1] = mtp_p;
    *st.h_ar_err = 0;
    std::atomic_thread_fence(std::memory_order_release);

    const bool long_ctx = (mtp_p + 1 > IDX_TOP_K);
    if (peer_on_ && st.use_decode_graph) {
        cudaGraphExec_t& gexec = st.mtp_step_graph[long_ctx ? 1 : 0][compute_logits ? 1 : 0];
        if (!gexec) {
            cudaGraph_t g = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "mtp step graph begin capture");
            try {
                run_mtp_forward_step_body(c, long_ctx, compute_logits);
            } catch (...) {
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(s, &junk);
                if (junk) (void) cudaGraphDestroy(junk);
                throw;
            }
            ck(cudaStreamEndCapture(s, &g), "mtp step graph end capture");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != hipSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: hipGraphInstantiate(mtp_step) failed");
            }
#else
            if (cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != cudaSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: cudaGraphInstantiate(mtp_step) failed");
            }
#endif
            (void) cudaGraphDestroy(g);
            if (!bar_.wait(NCARD)) {
                throw std::runtime_error("nemochonk: peer aborted during mtp step graph capture");
            }
        }
        ck(cudaGraphLaunch(gexec, s), "mtp step graph launch");
    } else {
        if (verify_prof_ && c == 0 && compute_logits) st.prof_ev_n = 0;
        run_mtp_forward_step_body(c, long_ctx, compute_logits);
        if (verify_prof_ && c == 0 && compute_logits && st.prof_ev_n > 0 && st.prof_ev_n < CardState::PROF_MAX_EV) {
            (void) cudaEventRecord(st.prof_ev[st.prof_ev_n], s);
            st.prof_ev_n++;
        }
        ck(cudaGetLastError(), "mtp step launch");
    }
    if (d_h_out && d_h_out != st.mtp_h_draft) {
        ck(cudaMemcpyAsync(d_h_out, st.mtp_h_draft, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp h_out copy");
    }
    ck(cudaStreamSynchronize(s), "mtp step sync");
    if (verify_prof_ && c == 0 && compute_logits && st.prof_ev_n >= 2) {
        for (int i = 0; i < st.prof_ev_n - 1; ++i) {
            float ems = 0.0f;
            if (cudaEventElapsedTime(&ems, st.prof_ev[i], st.prof_ev[i + 1]) == cudaSuccess) {
                prof_ms_[st.prof_ev_bkt[i]] += (double) ems;
            }
        }
        prof_mtp_calls_++;
        st.prof_ev_n = 0;
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_ && *st.h_ar_err != 0) {
        const uint32_t eb = *st.h_ar_err;
        throw std::runtime_error("nemochonk: mtp peer allreduce error bits=" + std::to_string(eb));
    }
#endif
}

void NcEngine::run_mtp_kv_only_step_body(int c) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcMtpCardW& mw = cw.mtp;
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;
    int ar_call = 0;

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_) {
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
#endif

    // 1. Input norm & card-split mtp.linear
    if (c == 0) {
        k_mtp_prep_in_batch<true><<<1, 512, 0, s>>>(
            model_.embd_dev_ptr(0), st.d_mtp_args, nullptr, mw.norm_e, arch.rms_eps, nullptr, st.act_xq, st.act_xd);
    } else {
        k_mtp_prep_in_batch<false><<<1, 512, 0, s>>>(
            nullptr, nullptr, st.mtp_h_draft, mw.norm_h, arch.rms_eps, nullptr, st.act_xq, st.act_xd);
    }
    gemm_q8s(st, mw.linear_half, nullptr, st.upd, N, N, 1, N, 0, 1.0f, false, false, true);

    if (peer_on_) {
        k_p2p_allreduce_f32_mtp_init_1blk<<<1, 1024, 0, s>>>(
            st.mtp_res, st.upd, mw.attn_norm, st.cur, st.act_xq, st.act_xd,
            mw.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd,
            arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
            AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
    } else {
        allreduce_card(c, st.upd, N, ar_call);
        k_mtp_init_norms_batch<<<1, 512, 0, s>>>(
            st.mtp_res, st.upd, mw.attn_norm, st.cur, st.act_xq, st.act_xd,
            mw.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd, arch.rms_eps);
    }

    // 2. KV + idx_k only (1-layer MTP persists only KV caches; hidden output is overwritten by target)
    NcQ8SegDesc<3, 2> desc{};
    desc.q[0] = mw.mqa_wk.q; desc.d[0] = mw.mqa_wk.d; desc.out[0] = st.mqa_k;     desc.end[0] = HD;
    desc.q[1] = mw.mqa_wv.q; desc.d[1] = mw.mqa_wv.d; desc.out[1] = st.mqa_v;     desc.end[1] = desc.end[0] + HD;
    desc.q[2] = mw.idx_wk.q; desc.d[2] = mw.idx_wk.d; desc.out[2] = st.idx_k_raw; desc.end[2] = desc.end[1] + IDX_DIM;
    k_q8s_gemv_segs_sudot4<3, 2><<<(desc.end[2] + 15) / 16, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N);

    k_mqa_ln_store_kv_q8_decode<<<1, 256, 0, s>>>(
        st.mqa_k, st.mqa_v, st.idx_k_raw, mw.idx_k_norm, mw.idx_k_norm_b, arch.ln_eps,
        st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.mtp_k_idx_q, st.mtp_k_idx_d, st.d_mtp_args + 1);
    k_report_err<<<1, 1, 0, s>>>(st.d_ar_err, st.d_ar_err_host);
}

void NcEngine::run_mtp_kv_only_step_card(int c, int tok, const float* d_h_in, int mtp_p) {
    CardState& st = *cs_[c];
    cudaStream_t s = st.stream;

    if (c == 1 && d_h_in != st.mtp_h_draft) {
        ck(cudaMemcpyAsync(st.mtp_h_draft, d_h_in, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp kv h_in copy");
    }
    st.h_mtp_args[0] = tok;
    st.h_mtp_args[1] = mtp_p;
    *st.h_ar_err = 0;
    std::atomic_thread_fence(std::memory_order_release);

    if (peer_on_ && st.use_decode_graph) {
        cudaGraphExec_t& gexec = st.mtp_kv_graph;
        if (!gexec) {
            cudaGraph_t g = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "mtp kv graph begin capture");
            try {
                run_mtp_kv_only_step_body(c);
            } catch (...) {
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(s, &junk);
                if (junk) (void) cudaGraphDestroy(junk);
                throw;
            }
            ck(cudaStreamEndCapture(s, &g), "mtp kv graph end capture");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != hipSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: hipGraphInstantiate(mtp_kv) failed");
            }
#else
            if (cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != cudaSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: cudaGraphInstantiate(mtp_kv) failed");
            }
#endif
            (void) cudaGraphDestroy(g);
            if (!bar_.wait(NCARD)) {
                throw std::runtime_error("nemochonk: peer aborted during mtp kv graph capture");
            }
        }
        ck(cudaGraphLaunch(gexec, s), "mtp kv graph launch");
    } else {
        run_mtp_kv_only_step_body(c);
        ck(cudaGetLastError(), "mtp kv launch");
    }
    ck(cudaStreamSynchronize(s), "mtp kv sync");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_ && *st.h_ar_err != 0) {
        const uint32_t eb = *st.h_ar_err;
        throw std::runtime_error("nemochonk: mtp kv peer allreduce error bits=" + std::to_string(eb));
    }
#endif
}

template <int B_VAL>
void NcEngine::run_mtp_kv_only_batch_body(int c) {
    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcMtpCardW& mw = cw.mtp;
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;
    int ar_call = 0;

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_) {
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
#endif

    if (c == 0) {
        k_mtp_prep_in_batch<true><<<B_VAL, 512, 0, s>>>(
            model_.embd_dev_ptr(0), st.d_mtp_sync_toks, nullptr, mw.norm_e, arch.rms_eps, nullptr, st.act_xq, st.act_xd);
    } else {
        k_mtp_prep_in_batch<false><<<B_VAL, 512, 0, s>>>(
            nullptr, nullptr, st.mtp_h_in, mw.norm_h, arch.rms_eps, nullptr, st.act_xq, st.act_xd);
    }
    gemm_q8s(st, mw.linear_half, nullptr, st.upd, N, N, B_VAL, N, 0, 1.0f, false, false, true);

    if (peer_on_) {
        k_p2p_allreduce_f32_mtp_init_kv_batch_bblk<<<B_VAL, 1024, 0, s>>>(
            st.upd, mw.attn_norm, st.act_xq, st.act_xd,
            arch.rms_eps, c, st.p2p_my_buf, st.p2p_peer_buf, st.p2p_my_fl, st.p2p_peer_fl,
            AR_CHUNK, P2P_AR_BLKS, st.d_ar_seq, ar_call++, st.d_ar_err);
    } else {
        allreduce_card(c, st.upd, B_VAL * N, ar_call);
        k_mtp_init_norms_batch<<<B_VAL, 512, 0, s>>>(
            st.mtp_res, st.upd, mw.attn_norm, st.cur, st.act_xq, st.act_xd,
            mw.ffn_pre_exp_norm, st.shortcut, st.shortcut_xq, st.shortcut_xd, arch.rms_eps);
    }

    if constexpr (B_VAL == 1) {
        NcQ8SegDesc<3, 2> desc{};
        desc.q[0] = mw.mqa_wk.q; desc.d[0] = mw.mqa_wk.d; desc.out[0] = st.mqa_k;     desc.end[0] = HD;
        desc.q[1] = mw.mqa_wv.q; desc.d[1] = mw.mqa_wv.d; desc.out[1] = st.mqa_v;     desc.end[1] = desc.end[0] + HD;
        desc.q[2] = mw.idx_wk.q; desc.d[2] = mw.idx_wk.d; desc.out[2] = st.idx_k_raw; desc.end[2] = desc.end[1] + IDX_DIM;
        k_q8s_gemv_segs_sudot4<3, 2><<<(desc.end[2] + 15) / 16, 256, 0, s>>>(desc, st.act_xq, st.act_xd, N);

        k_mqa_ln_store_kv_q8_decode<<<1, 256, 0, s>>>(
            st.mqa_k, st.mqa_v, st.idx_k_raw, mw.idx_k_norm, mw.idx_k_norm_b, arch.ln_eps,
            st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.mtp_k_idx_q, st.mtp_k_idx_d, st.d_mtp_args + 1);
    } else {
        NcQ8BatchSegDesc<3> desc{};
        desc.q[0] = mw.mqa_wk.q; desc.d[0] = mw.mqa_wk.d; desc.out[0] = st.mqa_k;     desc.out_stride[0] = HD;      desc.end[0] = HD;
        desc.q[1] = mw.mqa_wv.q; desc.d[1] = mw.mqa_wv.d; desc.out[1] = st.mqa_v;     desc.out_stride[1] = HD;      desc.end[1] = desc.end[0] + HD;
        desc.q[2] = mw.idx_wk.q; desc.d[2] = mw.idx_wk.d; desc.out[2] = st.idx_k_raw; desc.out_stride[2] = IDX_DIM; desc.end[2] = desc.end[1] + IDX_DIM;
        k_q8s_gemm_segs_small_b_sudot4<3, B_VAL><<<SMALL_B_GROUPS, 128, 0, s>>>(desc, st.act_xq, st.act_xd, N);

        k_mqa_ln_store_kv_q8_batch_dpos<false><<<B_VAL, 512, 0, s>>>(
            st.mqa_k, st.mqa_v, st.idx_k_raw, mw.idx_k_norm, mw.idx_k_norm_b,
            st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.mtp_k_idx_q, st.mtp_k_idx_d, st.d_mtp_args + 1,
            nullptr, nullptr, nullptr, arch.ln_eps, nullptr, nullptr, nullptr, nullptr);
    }
}

void NcEngine::run_mtp_kv_only_batch_card(int c, int B_sync, int mtp_p0, bool sync_stream) {
    CardState& st = *cs_[c];
    cudaStream_t s = st.stream;
    st.h_mtp_args[0] = st.h_mtp_sync_toks[0];
    st.h_mtp_args[1] = mtp_p0;
    *st.h_ar_err = 0;
    std::atomic_thread_fence(std::memory_order_release);

    auto launch_body = [&]() {
        switch (B_sync) {
            case 1: run_mtp_kv_only_batch_body<1>(c); break;
            case 2: run_mtp_kv_only_batch_body<2>(c); break;
            case 3: run_mtp_kv_only_batch_body<3>(c); break;
            case 4: run_mtp_kv_only_batch_body<4>(c); break;
            case 5: run_mtp_kv_only_batch_body<5>(c); break;
            case 6: run_mtp_kv_only_batch_body<6>(c); break;
            case 7: run_mtp_kv_only_batch_body<7>(c); break;
            default: run_mtp_kv_only_batch_body<8>(c); break;
        }
        k_report_err<<<1, 1, 0, s>>>(st.d_ar_err, st.d_ar_err_host);
    };

    if (peer_on_ && st.use_decode_graph) {
        cudaGraphExec_t& gexec = st.mtp_kv_batch_graph[B_sync];
        if (!gexec) {
            cudaGraph_t g = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "mtp kv batch graph begin capture");
            try {
                launch_body();
            } catch (...) {
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(s, &junk);
                if (junk) (void) cudaGraphDestroy(junk);
                throw;
            }
            ck(cudaStreamEndCapture(s, &g), "mtp kv batch graph end capture");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (hipGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != hipSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: hipGraphInstantiate(mtp_kv_batch) failed");
            }
#else
            if (cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0) != cudaSuccess) {
                (void) cudaGraphDestroy(g);
                throw std::runtime_error("nemochonk: cudaGraphInstantiate(mtp_kv_batch) failed");
            }
#endif
            (void) cudaGraphDestroy(g);
            if (!bar_.wait(NCARD)) {
                throw std::runtime_error("nemochonk: peer aborted during mtp kv batch graph capture");
            }
        }
        ck(cudaGraphLaunch(gexec, s), "mtp kv batch graph launch");
    } else {
        launch_body();
        ck(cudaGetLastError(), "mtp kv batch launch");
    }
    if (sync_stream) {
        ck(cudaStreamSynchronize(s), "mtp kv batch sync");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (peer_on_ && *st.h_ar_err != 0) {
            const uint32_t eb = *st.h_ar_err;
            throw std::runtime_error("nemochonk: mtp kv batch peer allreduce error bits=" + std::to_string(eb));
        }
#endif
    }
}

void NcEngine::run_mtp_forward_batch_card(int c, const int32_t* d_toks, const float* d_h_in,
                                          int B, int mtp_p0, float* d_h_out, bool clear_ar_err,
                                          int* shared_ar_call) {
    if (B <= 0) return;

    CardState& st = *cs_[c];
    const NcCardW& cw = model_.card(c);
    const NcMtpCardW& mw = cw.mtp;
    const NcArch& arch = model_.arch();
    cudaStream_t s = st.stream;
    int local_ar_call = 0;
    int& ar_call = shared_ar_call ? *shared_ar_call : local_ar_call;

    if (clear_ar_err) {
        *st.h_ar_err = 0;
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (peer_on_ && !shared_ar_call) {
        k_inc_u64<<<1, 1, 0, s>>>(st.d_ar_seq);
    }
#endif

    if (d_h_out != nullptr && B > 1 && mtp_p0 < IDX_TOP_K && mtp_p0 + B > IDX_TOP_K) {
        const int b0 = IDX_TOP_K - mtp_p0;
        run_mtp_forward_batch_card(c, d_toks, d_h_in, b0, mtp_p0, d_h_out, false, &ar_call);
        run_mtp_forward_batch_card(c, d_toks + b0, d_h_in + (size_t) b0 * N, B - b0, mtp_p0 + b0,
                                   d_h_out + (size_t) b0 * N, false, &ar_call);
        return;
    }

    // 1. Input norm & card-split mtp.linear
    const bool small_q8 = (B <= MAX_VERIFY_B);
    if (c == 0) {
        k_mtp_prep_in_batch<true><<<B, 512, 0, s>>>(
            model_.embd_dev_ptr(0), d_toks, nullptr, mw.norm_e, arch.rms_eps, small_q8 ? nullptr : st.cur, st.act_xq, st.act_xd);
    } else {
        k_mtp_prep_in_batch<false><<<B, 512, 0, s>>>(
            nullptr, nullptr, d_h_in, mw.norm_h, arch.rms_eps, small_q8 ? nullptr : st.cur, st.act_xq, st.act_xd);
    }
    if (B == 1) {
        gemm_q8s(st, mw.linear_half, st.cur, st.upd, N, N, 1, N, 0, 1.0f, false, false, true);
    } else {
        gemm_q8s(st, mw.linear_half, st.cur, st.upd, N, N, B, N, 0, 1.0f, false, false, small_q8);
    }
    allreduce_card(c, st.upd, B * N, ar_call);
    k_mtp_init_norms_batch<<<B, 512, 0, s>>>(
        st.mtp_res, st.upd, mw.attn_norm, st.cur, (B <= MAX_VERIFY_B) ? st.act_xq : nullptr, (B <= MAX_VERIFY_B) ? st.act_xd : nullptr,
        mw.ffn_pre_exp_norm, st.shortcut, (B <= MAX_VERIFY_B) ? st.shortcut_xq : nullptr, (B <= MAX_VERIFY_B) ? st.shortcut_xd : nullptr, arch.rms_eps);

    // 2. Single-layer Sparse MQA + DSA Indexer
    {
        const bool q8_ready = (B <= MAX_VERIFY_B);
        const bool f16 = gemm_takes_f16(B);
        if (f16) k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.cur, st.x_f16, B * N);
        if (d_h_out == nullptr) {
            gemm_q8s(st, mw.mqa_wk, st.cur, st.mqa_k, N, HD, B, HD, 0, 1.0f, false, false, q8_ready, f16);
            gemm_q8s(st, mw.mqa_wv, st.cur, st.mqa_v, N, HD, B, HD, 0, 1.0f, false, false, q8_ready, f16);
            gemm_q8s(st, mw.idx_wk, st.cur, st.idx_k_raw, N, IDX_DIM, B, IDX_DIM, 0, 1.0f, false, false, q8_ready, f16);
            k_layernorm_affine_batch<<<B, 256, 0, s>>>(st.idx_k_raw, mw.idx_k_norm, mw.idx_k_norm_b, IDX_DIM, arch.ln_eps, st.idx_k);
            k_mqa_store_kv_q8_batch<<<B, 256, 0, s>>>(
                st.mqa_k, st.mqa_v, st.idx_k,
                st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.mtp_k_idx_q, st.mtp_k_idx_d, mtp_p0);
            return;
        }
        gemm_q8s(st, mw.mqa_wq, st.cur, st.mqa_q, N, N_HEAD_CARD * HD, B, N_HEAD_CARD * HD, 0, 1.0f, false, false, q8_ready, f16);
        gemm_q8s(st, mw.mqa_wk, st.cur, st.mqa_k, N, HD, B, HD, 0, 1.0f, false, false, q8_ready, f16);
        gemm_q8s(st, mw.mqa_wv, st.cur, st.mqa_v, N, HD, B, HD, 0, 1.0f, false, false, q8_ready, f16);
        gemm_q8s(st, mw.idx_wk, st.cur, st.idx_k_raw, N, IDX_DIM, B, IDX_DIM, 0, 1.0f, false, false, q8_ready, f16);
        k_layernorm_affine_batch<<<B, 256, 0, s>>>(st.idx_k_raw, mw.idx_k_norm, mw.idx_k_norm_b, IDX_DIM, arch.ln_eps, st.idx_k);
        k_mqa_store_kv_q8_batch<<<B, 256, 0, s>>>(
            st.mqa_k, st.mqa_v, st.idx_k,
            st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.mtp_k_idx_q, st.mtp_k_idx_d, mtp_p0);

        if (mtp_p0 + B <= IDX_TOP_K) {
            mqa_attn_batch(s, B, st.mqa_q, st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, nullptr, mtp_p0, 0, st.mqa_out);
        } else {
            k_layernorm_affine_batch<<<B, 256, 0, s>>>(st.cur, mw.idx_q_norm, mw.idx_q_norm_b, N, arch.ln_eps, st.idx_q_in);
            gemm_q8s(st, mw.idx_wq_b, st.idx_q_in, st.idx_q, N, IDX_HEADS * IDX_DIM, B, IDX_HEADS * IDX_DIM, 0, 1.0f, false, false);
            constexpr float IDX_W_SCALE = 0.04419417382415922f;
            gemm_q8s(st, mw.idx_proj, st.cur, st.idx_w, N, IDX_HEADS, B, IDX_HEADS, 0, IDX_W_SCALE, false, false);
            for (int t0 = 0; t0 < B; t0 += IDX_SUB_B) {
                const int sub = std::min(IDX_SUB_B, B - t0);
                const int max_nkv = mtp_p0 + t0 + sub;
                bool ran_idx_wmma = false;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                if (strata_wmma_gfx11_device()) {
                    k_indexer_scores_wmma_q8_batch<<<dim3((unsigned) ((max_nkv + 31) / 32), (unsigned) ((sub + 63) / 64)), 256, 0, s>>>(
                        st.idx_q + (size_t) t0 * IDX_HEADS * IDX_DIM,
                        st.idx_w + (size_t) t0 * IDX_HEADS,
                        st.mtp_k_idx_q, st.mtp_k_idx_d,
                        st.idx_scores, mtp_p0 + t0, sub, max_nkv);
                    ran_idx_wmma = true;
                }
#endif
                if (!ran_idx_wmma) {
                    k_indexer_scores_q8_batch<<<dim3((unsigned) grid_gemv(max_nkv), (unsigned) sub), 128, 0, s>>>(
                        st.idx_q + (size_t) t0 * IDX_HEADS * IDX_DIM,
                        st.idx_w + (size_t) t0 * IDX_HEADS,
                        st.mtp_k_idx_q, st.mtp_k_idx_d,
                        st.idx_scores, mtp_p0 + t0, max_nkv);
                }
                k_indexer_topk_det_fast<<<sub, 256, 0, s>>>(
                    st.idx_scores, mtp_p0 + t0, max_nkv, st.idx_topk + (size_t) t0 * IDX_TOP_K);
            }
            mqa_attn_batch(s, B, st.mqa_q, st.mtp_k_q, st.mtp_k_d, st.mtp_v_q, st.mtp_v_d, st.idx_topk, mtp_p0, IDX_TOP_K, st.mqa_out);
        }
        gemm_q8s(st, mw.mqa_wo, st.mqa_out, st.upd, N_HEAD_CARD * HD, N, B, N, 0, 1.0f, false, false);
        allreduce_card(c, st.upd, B * N, ar_call);
        k_res_add_rmsnorm_q8_batch<<<B, 512, 0, s>>>(
            st.mtp_res, st.upd, N, mw.ffn_norm, arch.rms_eps, st.cur,
            (B <= MAX_VERIFY_B) ? st.act_xq : nullptr,
            (B <= MAX_VERIFY_B) ? st.act_xd : nullptr);
    }

    // 3. Shortcut Latent MoE (10 routed + 1 shared)
    {
        constexpr int MOE_UPD_STRIDE = N + MOE_LATENT;
        bool sc_f16 = false;
        if (gemm_takes_f16(B)) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            k_f32_to_f16_batch<<<grid_256(B * N), 256, 0, s>>>(st.shortcut, st.x_f16, B * N);
            sc_f16 = true;
            bool ok = short_gemm_fits(B, NEXP);
            if (ok) {
                short_gemm<false>(s, st.x_f16, mw.ffn_gate_inp, nullptr, st.router_lg, B, NEXP, N, NEXP);
            } else if (B >= 64) {
                ok = strata_pf_gemm_f16(reinterpret_cast<const uint16_t*>(st.x_f16), mw.ffn_gate_inp,
                                        st.router_lg, B, NEXP, N, NEXP, 0.0f, s);
            }
            if (!ok) {
                ok = strata_wmma_gemm_f16(reinterpret_cast<const uint16_t*>(st.x_f16), mw.ffn_gate_inp,
                                          st.router_lg, B, NEXP, N, NEXP, 0.0f, s);
            }
            if (!ok) {
                const float one = 1.0f, zero = 0.0f;
                if (hipblasGemmEx(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, NEXP, B, N,
                                  &one, mw.ffn_gate_inp, HIP_R_16F, N, st.x_f16, HIP_R_16F, N,
                                  &zero, st.router_lg, HIP_R_32F, NEXP,
                                  HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("nemochonk: mtp hipblasGemmEx router failed");
                }
            }
#else
            k_f32_router_logits_batch<<<grid_gemm(NEXP, B), 128, 0, s>>>(
                mw.ffn_gate_inp, st.shortcut, st.router_lg, N, NEXP, B);
#endif
        } else {
            k_f32_router_logits_batch<<<grid_gemm(NEXP, B), 128, 0, s>>>(
                mw.ffn_gate_inp, st.shortcut, st.router_lg, N, NEXP, B);
        }
        k_router_topk_batch<<<B, 32, 0, s>>>(
            st.router_lg, mw.exp_probs_b, arch.router_bias_on_logits,
            arch.expert_norm, arch.expert_scale, st.d_topk_id, st.d_topk_w);

        gemm_q8s(st, mw.ffn_latent_down, st.shortcut, st.latent_in, N, MOE_LATENT, B, MOE_LATENT, 0, 1.0f, false, false, false, sc_f16);
        gemm_q8s(st, mw.ffn_up_shexp, st.cur, st.shexp_h, N, FF_SH_CARD, B, FF_SH_CARD, 0, 1.0f, false, true, (B <= MAX_VERIFY_B));
        gemm_q8s(st, mw.ffn_down_shexp, st.shexp_h, st.upd, FF_SH_CARD, N, B, MOE_UPD_STRIDE, 0, 1.0f, false, false);

        if (B == 1) {
            k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), 1), 128, 0, s>>>(
                st.latent_in, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
            k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3((unsigned) (FF_EXP_CARD / 32), TOPK), 256, 0, s>>>(
                mw.d_ep_up, st.d_topk_id, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
            k_mxfp4_moe_down_q8_decode_parts<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), 5), 128, 0, s>>>(
                mw.d_ep_dn, st.d_topk_id, st.d_topk_w, st.moe_h_xq, st.moe_h_xd, st.moe_dn_part);
            k_mxfp4_moe_down_reduce<5><<<(MOE_LATENT + 255) / 256, 256, 0, s>>>(
                st.moe_dn_part, st.upd, MOE_UPD_STRIDE);
        } else {
            bool ran_wmma_moe = false;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (B >= 16 && strata_wmma_gfx11_device()) {
                const int max_tiles = std::min(MOE_MAX_TILES, (B * TOPK + 63) / 64 + NEXP);
                k_f32_to_f16_batch<<<grid_256(B * MOE_LATENT), 256, 0, s>>>(
                    st.latent_in, st.moe_lat_f16, B * MOE_LATENT);
                k_moe_group_tokens<<<1, NEXP, 0, s>>>(
                    st.d_topk_id, st.d_topk_w, B * TOPK,
                    st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                    st.moe_grp_tk, st.moe_grp_w, nullptr,
                    st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt);
                if (nc_fast_paths()) {
                    k_mxfp4_moe_wmma_tile<true><<<dim3((unsigned) (FF_EXP_CARD / MOE_TILE_ROWS), (unsigned) max_tiles), 256, 0, s>>>(
                        mw.d_ep_up, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                        st.moe_grp_tk, nullptr, st.moe_lat_f16, st.moe_h_f16, nullptr, 0);
                } else {
                    k_mxfp4_moe_up_wmma_f16_grouped<<<dim3((unsigned) (FF_EXP_CARD / 64), (unsigned) max_tiles), 256, 0, s>>>(
                        mw.d_ep_up, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                        st.moe_grp_tk, st.moe_lat_f16, st.moe_h_f16);
                }
                k_zero_moe_upd<<<dim3((unsigned) ((MOE_LATENT + 255) / 256), (unsigned) B), 256, 0, s>>>(
                    st.upd, MOE_UPD_STRIDE);
                if (nc_fast_paths() && B <= SHORT_MOE_MAX_B) {
                    k_mxfp4_moe_down_short<<<dim3((unsigned) (MOE_LATENT / 64), (unsigned) max_tiles), 256, 0, s>>>(
                        mw.d_ep_dn, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_h_f16, st.upd, MOE_UPD_STRIDE);
                } else if (nc_fast_paths()) {
                    k_mxfp4_moe_wmma_tile<false><<<dim3((unsigned) (MOE_LATENT / MOE_TILE_ROWS), (unsigned) max_tiles), 256, 0, s>>>(
                        mw.d_ep_dn, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_h_f16, nullptr, st.upd, MOE_UPD_STRIDE);
                } else {
                    k_mxfp4_moe_down_wmma_f16_grouped<<<dim3((unsigned) (MOE_LATENT / 64), (unsigned) max_tiles), 256, 0, s>>>(
                        mw.d_ep_dn, st.moe_n_tiles, st.moe_tile_exp, st.moe_tile_off, st.moe_tile_cnt,
                        st.moe_grp_tk, st.moe_grp_w, st.moe_h_f16, st.upd, MOE_UPD_STRIDE);
                }
                ran_wmma_moe = true;
            }
#endif
            if (!ran_wmma_moe) {
                const unsigned moe_gy = (unsigned) std::min(NEXP, B * TOPK);
                k_quantize_q8_1_batch<<<dim3((unsigned) ((EXP_UP_NB + 3) / 4), (unsigned) B), 128, 0, s>>>(
                    st.latent_in, st.moe_lat_xq, st.moe_lat_xd, MOE_LATENT, EXP_UP_NB);
                k_moe_group_tokens<<<1, NEXP, 0, s>>>(
                    st.d_topk_id, st.d_topk_w, B * TOPK,
                    st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                    st.moe_grp_tk, st.moe_grp_w, nullptr);
                k_mxfp4_moe_up_q8_grouped<<<dim3((unsigned) (FF_EXP_CARD / 32), moe_gy), 256, 0, s>>>(
                    mw.d_ep_up, st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                    st.moe_grp_tk, st.moe_lat_xq, st.moe_lat_xd, st.moe_h_xq, st.moe_h_xd);
                k_zero_moe_upd<<<dim3((unsigned) ((MOE_LATENT + 255) / 256), (unsigned) B), 256, 0, s>>>(
                    st.upd, MOE_UPD_STRIDE);
                k_mxfp4_moe_down_grouped<<<dim3((unsigned) ((MOE_LATENT + 7) / 8), moe_gy), 128, 0, s>>>(
                    mw.d_ep_dn, st.moe_n_act, st.moe_act_exp, st.moe_act_off, st.moe_act_cnt,
                    st.moe_grp_tk, st.moe_grp_w, st.moe_h_xq, st.moe_h_xd, st.upd, MOE_UPD_STRIDE);
            }
        }
        allreduce_card(c, st.upd, B * MOE_UPD_STRIDE, ar_call);
        k_rmsnorm_batch<<<B, 256, 0, s>>>(st.upd, MOE_UPD_STRIDE, N, mw.ffn_routed_norm, MOE_LATENT, arch.rms_eps, st.latent_n);
        gemm_q8s(st, mw.ffn_latent_up, st.latent_n, st.upd, MOE_LATENT, N, B, MOE_UPD_STRIDE, 0, 1.0f, true, false);
        float* h_dst = d_h_out ? d_h_out : st.cur;
        k_res_add_rmsnorm_q8_batch<<<B, 512, 0, s>>>(
            st.mtp_res, st.upd, MOE_UPD_STRIDE, mw.norm_out, arch.rms_eps, h_dst, nullptr, nullptr);
    }
}

void NcEngine::run_mtp_prefill_chunk_card(int c, const int32_t* tokens, int B, int pos0, int* shared_ar_call) {
    CardState& st = *cs_[c];
    cudaStream_t s = st.stream;
    // Save last hidden row into mtp_h_save BEFORE run_mtp_forward_batch_card overwrites aliased branch_arena/mtp_pf_h!
    if (pos0 == 0) {
        if (B > 1) {
            const int B_mtp = B - 1;
            ck(cudaMemcpyAsync(st.d_mtp_toks, tokens + 1, (size_t) B_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, s), "mtp toks0");
            k_mtp_gather_shifted_h<<<B_mtp, 256, 0, s>>>(st.mtp_h_cur, st.mtp_pf_h, st.mtp_h_in, false);
            ck(cudaMemcpyAsync(st.mtp_h_save, st.mtp_pf_h + (size_t) (B - 1) * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp save last h");
            run_mtp_forward_batch_card(c, st.d_mtp_toks, st.mtp_h_in, B_mtp, 0, nullptr, false, shared_ar_call);
            ck(cudaMemcpyAsync(st.mtp_h_cur, st.mtp_h_save, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp save h_cur");
        } else {
            ck(cudaMemcpyAsync(st.mtp_h_cur, st.mtp_pf_h + (size_t) (B - 1) * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp save h_cur");
        }
    } else {
        const int B_mtp = B;
        ck(cudaMemcpyAsync(st.d_mtp_toks, tokens, (size_t) B_mtp * sizeof(int32_t), cudaMemcpyHostToDevice, s), "mtp toks");
        k_mtp_gather_shifted_h<<<B_mtp, 256, 0, s>>>(st.mtp_h_cur, st.mtp_pf_h, st.mtp_h_in, true);
        ck(cudaMemcpyAsync(st.mtp_h_save, st.mtp_pf_h + (size_t) (B - 1) * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp save last h");
        run_mtp_forward_batch_card(c, st.d_mtp_toks, st.mtp_h_in, B_mtp, pos0 - 1, nullptr, false, shared_ar_call);
        ck(cudaMemcpyAsync(st.mtp_h_cur, st.mtp_h_save, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp save h_cur");
    }
}

void NcEngine::run_mtp_draft_card(int c) {
    CardState& st = *cs_[c];
    int tok = mtp_anchor_tok_;
    for (int k = 0; k < mtp_K_; ++k) {
        const float* h_in = (k == 0) ? st.mtp_h_cur : st.mtp_h_draft;
        run_mtp_forward_step_card(c, tok, h_in, mtp_pos_ + k, true, st.mtp_h_draft);
        if (k == 0 && mtp_step0_hidden_out_ && c == 0) {
            ck(cudaMemcpyAsync(mtp_step0_hidden_out_, st.mtp_h_draft, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost, st.stream), "mtp step0 hidden D2H");
            ck(cudaStreamSynchronize(st.stream), "mtp step0 hidden sync");
        }
        if (!bar_.wait(NCARD)) {
            throw std::runtime_error("nemochonk: peer aborted during mtp_draft");
        }
        if (c == 0) {
            int32_t best_id = 0;
            float best_val = -INFINITY;
            float best_val2 = -INFINITY;
            bool has_finite = false;
            for (int card = 0; card < NCARD; ++card) {
                const float v    = cs_[card]->h_argmax_val[0];
                const float v2   = cs_[card]->h_argmax_val2[0];
                const int32_t row = cs_[card]->h_argmax_id[0];
                const int32_t id = row < VOCAB_CARD ? card * VOCAB_CARD + row : draft_base_rows(0) + row - VOCAB_CARD;
                if (std::isfinite(v)) {
                    if (!has_finite || v > best_val || (v == best_val && id < best_id)) {
                        if (has_finite && best_val > best_val2) best_val2 = best_val;
                        has_finite = true;
                        best_val   = v;
                        best_id    = id;
                    } else if (v > best_val2) {
                        best_val2 = v;
                    }
                }
                if (std::isfinite(v2) && v2 > best_val2) best_val2 = v2;
            }
            if (mtp_draw_) {
                std::vector<NcSampler::DraftRows> rows;
                for (const auto& card : cs_) rows.push_back({card->h_draft_logits, card->draft_ids.data(), (int) card->draft_ids.size()});
                mtp_draw_->dist.emplace_back();
                const int drawn = NcSampler::draw_draft(rows, mtp_draw_->sp, mtp_draw_->rng, mtp_draw_->dist.back());
                if (drawn >= 0) best_id = drawn;
                else mtp_draw_->dist.back().p.assign(1, {best_id, 1.0f});
            }
            mtp_out_toks_[(size_t) k] = best_id;
            const float margin = (has_finite && std::isfinite(best_val2)) ? (best_val - best_val2) : 20.0f;
            const float clamped_m = std::max(-20.0f, std::min(20.0f, margin));
            const float prob = mtp_draw_ ? (float) mtp_draw_->dist.back().at(best_id) : 1.0f / (1.0f + std::exp(-clamped_m));
            mtp_out_probs_[(size_t) k] = prob;
            mtp_actual_k_ = k + 1;
            const bool margin_stop = (mtp_stop_margin_ > 0.0f && has_finite && std::isfinite(best_val2) &&
                                      margin < mtp_stop_margin_);
            const bool cb_stop = (mtp_stop_cb_ && (k + 1) < mtp_K_ && mtp_stop_cb_(k, best_id, prob));
            mtp_stop_early_ = margin_stop || cb_stop;
        }
        if (!bar_.wait(NCARD)) {
            throw std::runtime_error("nemochonk: peer aborted after mtp_draft argmax");
        }
        if (mtp_stop_early_) break;
        tok = mtp_out_toks_[(size_t) k];
    }
}

void NcEngine::run_mtp_sync_verify_card(int c, bool sync_stream) {
    CardState& st = *cs_[c];
    cudaStream_t s = st.stream;
    const int B_sync = (mtp_sync_used_step0_ ? 0 : 1) + mtp_sync_matched_;
    const int mtp_p0 = mtp_pos_ + (mtp_sync_used_step0_ ? 1 : 0);
    if (B_sync > 0) {
        int w = 0;
        if (!mtp_sync_used_step0_) {
            st.h_mtp_sync_toks[w] = cur_tokens_[0];
            if (c == 1) {
                ck(cudaMemcpyAsync(st.mtp_h_in + (size_t) w * N, st.mtp_h_cur,
                                   (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp sync h_in0");
            }
            w++;
        }
        for (int i = 0; i < mtp_sync_matched_; ++i) {
            st.h_mtp_sync_toks[w] = cur_tokens_[1 + i];
            if (c == 1) {
                ck(cudaMemcpyAsync(st.mtp_h_in + (size_t) w * N, st.mtp_h_save + (size_t) i * N,
                                   (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp sync h_in");
            }
            w++;
        }
        run_mtp_kv_only_batch_card(c, B_sync, mtp_p0, false);
    }
    ck(cudaMemcpyAsync(st.mtp_h_cur, st.mtp_h_save + (size_t) mtp_sync_matched_ * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp sync h_cur");
    if (sync_stream) {
        ck(cudaStreamSynchronize(s), "mtp sync h_cur");
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        if (peer_on_ && B_sync > 0 && *st.h_ar_err != 0) {
            const uint32_t eb = *st.h_ar_err;
            throw std::runtime_error("nemochonk: mtp kv batch peer allreduce error bits=" + std::to_string(eb));
        }
#endif
    }
}

void NcEngine::run_mtp_sync_one_card(int c) {
    CardState& st = *cs_[c];
    cudaStream_t s = st.stream;
    if (mtp_sync_matched_ >= 0) {
        run_mtp_kv_only_step_card(c, mtp_anchor_tok_, st.mtp_h_cur, mtp_pos_);
    }
    ck(cudaMemcpyAsync(st.mtp_h_cur, st.mtp_h_save, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, s), "mtp sync one h_cur");
    ck(cudaStreamSynchronize(s), "mtp sync one");
}

void NcEngine::mtp_draft(int anchor_tok, int K, std::vector<int>& out_drafts, float* out_step0_hidden,
                         std::vector<float>* out_probs,
                         std::function<bool(int depth, int tok, float prob)> stop_cb, DraftDraw* draw) {
    if (!model_.has_mtp()) {
        throw std::runtime_error("nemochonk: mtp_draft called without MTP weights");
    }
    if (dirty_state_) {
        throw std::runtime_error("nemochonk: engine state is poisoned");
    }
    if (K < 1 || K >= MAX_VERIFY_B) {
        throw std::runtime_error("nemochonk: invalid mtp_draft K=" + std::to_string(K));
    }
    if (mtp_pos_ + K > max_ctx_) {
        out_drafts.clear();
        if (out_probs) out_probs->clear();
        return;
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    mtp_anchor_tok_ = anchor_tok;
    mtp_K_ = K;
    mtp_actual_k_ = 0;
    mtp_stop_early_ = false;
    mtp_out_toks_.assign((size_t) K, 0);
    mtp_out_probs_.assign((size_t) K, 0.0f);
    mtp_stop_cb_ = std::move(stop_cb);
    mtp_step0_hidden_out_ = out_step0_hidden;
    mtp_draw_ = (draw && draws_drafts()) ? draw : nullptr;
    dispatch_cmd(Cmd::MtpDraft);
    mtp_draw_ = nullptr;
    mtp_step0_hidden_out_ = nullptr;
    mtp_stop_cb_ = nullptr;
    if (worker_err_) {
        dirty_state_ = true;
        std::rethrow_exception(worker_err_);
    }
    out_drafts.assign(mtp_out_toks_.begin(), mtp_out_toks_.begin() + mtp_actual_k_);
    if (out_probs) out_probs->assign(mtp_out_probs_.begin(), mtp_out_probs_.begin() + mtp_actual_k_);
}

void NcEngine::mtp_sync_after_verify(const int32_t* verify_toks, int n_matched_kv, bool used_mtp_step0) {
    if (!model_.has_mtp()) return;
    if (dirty_state_) {
        throw std::runtime_error("nemochonk: engine state is poisoned");
    }
    if (n_matched_kv < 0 || n_matched_kv >= MAX_VERIFY_B) {
        throw std::runtime_error("nemochonk: invalid mtp_sync_after_verify n_matched_kv");
    }
    for (int i = 0; i <= n_matched_kv; ++i) {
        cur_tokens_[i] = verify_toks[i];
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    mtp_sync_matched_ = n_matched_kv;
    mtp_sync_used_step0_ = used_mtp_step0;
    dispatch_cmd(Cmd::MtpSyncVerify);
    if (worker_err_) {
        dirty_state_ = true;
        std::rethrow_exception(worker_err_);
    }
    mtp_pos_ += 1 + n_matched_kv;
}

void NcEngine::mtp_sync_after_one(int tok) {
    if (!model_.has_mtp()) return;
    if (dirty_state_) {
        throw std::runtime_error("nemochonk: engine state is poisoned");
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    mtp_anchor_tok_ = tok;
    mtp_sync_matched_ = 0;
    dispatch_cmd(Cmd::MtpSyncOne);
    if (worker_err_) {
        dirty_state_ = true;
        std::rethrow_exception(worker_err_);
    }
    mtp_pos_ += 1;
}

void NcEngine::rollback_and_mtp_sync(int n_keep, const int32_t* verify_toks, int n_matched_kv, bool used_mtp_step0) {
    if (n_keep < 1 || n_keep > verify_B_) {
        throw std::runtime_error("nemochonk: invalid rollback_and_mtp_sync n_keep=" + std::to_string(n_keep));
    }
    if (!model_.has_mtp()) {
        if (n_keep < verify_B_) rollback_verify(n_keep);
        return;
    }
    if (dirty_state_) {
        throw std::runtime_error("nemochonk: engine state is poisoned");
    }
    if (n_matched_kv < 0 || n_matched_kv >= MAX_VERIFY_B) {
        throw std::runtime_error("nemochonk: invalid rollback_and_mtp_sync n_matched_kv");
    }
    for (int i = 0; i <= n_matched_kv; ++i) {
        cur_tokens_[i] = verify_toks[i];
    }
    {
        std::lock_guard<std::mutex> lk(worker_err_mu_);
        worker_err_ = nullptr;
    }
    bar_.reset_abort();
    cur_rollback_keep_   = n_keep;
    mtp_sync_matched_    = n_matched_kv;
    mtp_sync_used_step0_ = used_mtp_step0;
    dispatch_cmd(Cmd::RollbackAndMtpSync);
    if (worker_err_) {
        dirty_state_ = true;
        pos_ = 0;
        history_.clear();
        std::rethrow_exception(worker_err_);
    }
    if (n_keep < verify_B_) {
        pos_ = verify_pos0_ + n_keep;
        history_.resize((size_t) pos_);
    }
    mtp_pos_ += 1 + n_matched_kv;
}

bool NcEngine::draws_drafts() const {
    return draft_vocab_base_ > 0 && std::all_of(std::begin(cs_), std::end(cs_), [](const auto& st) { return st->h_draft_logits != nullptr; });
}

int NcEngine::draft_moved_rows() const {
    return (mtp_split_head_ && draft_vocab_base_ <= VOCAB_CARD) ? draft_vocab_base_ / 64 * 32 : 0;
}

int NcEngine::draft_base_rows(int c) const {
    const int rows = std::max(0, std::min(VOCAB_CARD, draft_vocab_base_ - c * VOCAB_CARD));
    return c == 0 ? rows - draft_moved_rows() : rows;
}

void NcEngine::set_mtp_draft_vocab(int base_v) {
    if (!model_.has_mtp()) return;
    base_v = std::max(0, std::min(VOCAB, base_v));
    if (base_v != draft_vocab_base_) {
        if (NCARD == 2) {
            CardState& st1 = *cs_[1];
            ck(cudaSetDevice(st1.dev), "cudaSetDevice(free draft_moved)");
            if (st1.draft_moved.q) (void) cudaFree(const_cast<int8_t*>(st1.draft_moved.q));
            if (st1.draft_moved.d) (void) cudaFree(const_cast<uint16_t*>(st1.draft_moved.d));
            st1.draft_moved = {};
        }
        for (int c = 0; c < NCARD; ++c) {
            CardState& st = *cs_[c];
            ck(cudaSetDevice(st.dev), "cudaSetDevice(set_mtp_draft_vocab)");
            for (int lc = 0; lc < 2; ++lc) {
                for (int cl = 0; cl < 2; ++cl) {
                    if (st.mtp_step_graph[lc][cl]) {
                        (void) cudaGraphExecDestroy(st.mtp_step_graph[lc][cl]);
                        st.mtp_step_graph[lc][cl] = nullptr;
                    }
                }
            }
            if (st.h_draft_logits) (void) cudaFreeHost(st.h_draft_logits);
            st.h_draft_logits = nullptr;
        }
    }
    draft_vocab_base_ = base_v;
    if (base_v == 0) {
        draft_seen_.clear();
        for (int c = 0; c < NCARD; ++c) {
            cs_[c]->n_draft_rows_cap = 0;
            draft_extra_cnt_[c] = 0;
        }
        return;
    }
    if (const int n_moved = draft_moved_rows(); n_moved > 0 && !cs_[NCARD - 1]->draft_moved.q) {
        CardState& st = *cs_[NCARD - 1];
        const Q8Split& w = model_.card(0).output_w;
        const size_t row0 = (size_t) draft_base_rows(0), nq = (size_t) n_moved * N, nd = (size_t) n_moved * (N / 32);
        std::vector<int8_t> q(nq);
        std::vector<uint16_t> d(nd);
        ck(cudaSetDevice(cs_[0]->dev), "cudaSetDevice(draft head source)");
        ck(cudaMemcpy(q.data(), w.q + row0 * N, nq, cudaMemcpyDeviceToHost), "draft head q D2H");
        ck(cudaMemcpy(d.data(), w.d + row0 * (N / 32), nd * sizeof(uint16_t), cudaMemcpyDeviceToHost), "draft head d D2H");
        ck(cudaSetDevice(st.dev), "cudaSetDevice(draft head copy)");
        int8_t* dq = nullptr;
        uint16_t* dd = nullptr;
        ck(cudaMalloc((void**) &dq, nq * sizeof(int8_t)), "cudaMalloc(draft_moved.q)");
        if (cudaMalloc((void**) &dd, nd * sizeof(uint16_t)) != cudaSuccess) {
            (void) cudaFree(dq);
            throw std::runtime_error("nemochonk: cudaMalloc(draft_moved.d) failed");
        }
        st.draft_moved.q = dq;
        st.draft_moved.d = dd;
        ck(cudaMemcpy(dq, q.data(), nq, cudaMemcpyHostToDevice), "draft head q H2D");
        ck(cudaMemcpy(dd, d.data(), nd * sizeof(uint16_t), cudaMemcpyHostToDevice), "draft head d H2D");
    }
    draft_seen_.assign((size_t) VOCAB, 0);
    std::fill_n(draft_seen_.begin(), draft_base_rows(0) + draft_moved_rows(), (uint8_t) 1);
    constexpr int DYN_SLOTS = 4096;
    for (int c = 0; c < NCARD; ++c) {
        CardState& st = *cs_[c];
        const int base_cnt = draft_base_rows(c);
        const int cap = std::min(VOCAB_CARD, base_cnt + DYN_SLOTS);
        std::vector<int32_t> rows((size_t) cap, -1);
        for (int r = 0; r < base_cnt; ++r) {
            rows[(size_t) r] = r;
            draft_seen_[(size_t) (c * VOCAB_CARD + r)] = 1;
        }
        st.n_draft_rows_cap = cap;
        draft_extra_cnt_[c] = 0;
        ck(cudaSetDevice(st.dev), "cudaSetDevice(upload d_draft_rows)");
        const int n_moved = (c == 1) ? draft_moved_rows() : 0, n_ids = cap + n_moved;
        if (nc_fast_paths() && !st.h_draft_logits && n_ids + 3 * ((cap + 31) / 32 + (n_moved + 31) / 32) <= VOCAB_CARD) {
            ck(cudaHostAlloc((void**) &st.h_draft_logits, (size_t) n_ids * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc(draft logits)");
        }
        st.draft_ids.assign((size_t) n_ids, -1);
        for (int r = 0; r < base_cnt; ++r) st.draft_ids[(size_t) r] = c * VOCAB_CARD + r;
        for (int r = 0; r < n_moved; ++r) st.draft_ids[(size_t) (cap + r)] = draft_base_rows(0) + r;
        ck(cudaMemcpy(st.d_draft_rows, rows.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice), "upload d_draft_rows");
    }
}

void NcEngine::register_draft_tokens(const int* toks, int n) {
    if (!model_.has_mtp() || draft_vocab_base_ <= 0 || !toks || n <= 0) return;
    if (draft_seen_.size() != (size_t) VOCAB) return;
    std::vector<int32_t> add[NCARD];
    int start_off[NCARD]{};
    for (int c = 0; c < NCARD; ++c) {
        const int base_cnt = draft_base_rows(c);
        start_off[c] = base_cnt + draft_extra_cnt_[c];
    }
    for (int i = 0; i < n; ++i) {
        const int t = toks[i];
        if (t < 0 || t >= VOCAB || draft_seen_[(size_t) t]) continue;
        const int c = t / VOCAB_CARD;
        const int base_cnt = draft_base_rows(c);
        if (base_cnt + draft_extra_cnt_[c] >= cs_[c]->n_draft_rows_cap) continue;
        draft_seen_[(size_t) t] = 1;
        cs_[c]->draft_ids[(size_t) (base_cnt + draft_extra_cnt_[c])] = t;
        add[c].push_back(t - c * VOCAB_CARD);
        draft_extra_cnt_[c]++;
    }
    for (int c = 0; c < NCARD; ++c) {
        if (add[c].empty()) continue;
        CardState& st = *cs_[c];
        ck(cudaSetDevice(st.dev), "cudaSetDevice(register_draft_tokens)");
        // In the engine's own stream: the default one waits for the prefix save that runs behind the first tokens
        ck(cudaMemcpyAsync(st.d_draft_rows + start_off[c], add[c].data(),
                           add[c].size() * sizeof(int32_t), cudaMemcpyHostToDevice, st.stream), "append d_draft_rows");
        ck(cudaStreamSynchronize(st.stream), "append d_draft_rows");
    }
}

void NcEngine::set_mtp_stop_margin(float margin) {
    mtp_stop_margin_ = std::max(0.0f, margin);
}

void NcEngine::dump_and_reset_prof(const char* tag) {
    if (prof_verify_calls_ > 0) {
        static const char* kVNames[14] = {
            "embd_norm", "attn_proj", "idx_score", "idx_sel", "mqa_kv", "attn_wo_p2p",
            "gdp_proj", "gdp_fused", "gdp_wo_p2p", "dense_ffn", "moe_prep", "moe_exp",
            "moe_post", "lm_head"
        };
        double sum = 0.0;
        std::fprintf(stderr, "[verify-prof %s] calls=%d", tag, prof_verify_calls_);
        for (int b = 0; b < 14; ++b) {
            const double v = prof_ms_[b] / (double) prof_verify_calls_;
            sum += v;
            std::fprintf(stderr, " %s=%.3f", kVNames[b], v);
        }
        std::fprintf(stderr, " SUM=%.3f ms/call\n", sum);
    }
    if (prof_mtp_calls_ > 0) {
        static const char* kMNames[5] = {
            "mtp_in", "mtp_idx", "mtp_mqa", "mtp_moe", "mtp_lm"
        };
        double sum = 0.0;
        std::fprintf(stderr, "[mtp-step-prof %s] calls=%d", tag, prof_mtp_calls_);
        for (int b = 0; b < 5; ++b) {
            const double v = prof_ms_[14 + b] / (double) prof_mtp_calls_;
            sum += v;
            std::fprintf(stderr, " %s=%.3f", kMNames[b], v);
        }
        std::fprintf(stderr, " SUM=%.3f ms/call\n", sum);
    }
    if (pf_calls_ > 0) {
        static const char* kPNames[PF_BUCKETS] = {
            "norm", "attn_proj", "indexer", "mqa", "wo", "ar_attn", "gdp_proj", "gdp_conv", "gdp_scan", "dense",
            "router", "shexp", "moe_group", "moe_up", "moe_down", "ar_moe", "latent_up", "head_mtp"
        };
        double sum = 0.0;
        std::fprintf(stderr, "[prefill-prof %s] calls=%d tokens=%d", tag, pf_calls_, pf_tokens_);
        for (int b = 0; b < PF_BUCKETS; ++b) {
            const double v = pf_ms_[b] * 1000.0 / (double) pf_tokens_;
            sum += v;
            std::fprintf(stderr, " %s=%.1f", kPNames[b], v);
            pf_ms_[b] = 0.0;
        }
        std::fprintf(stderr, " SUM=%.1f us/token\n", sum);
        pf_calls_ = pf_tokens_ = 0;
    }
    for (int b = 0; b < PROF_BUCKETS; ++b) prof_ms_[b] = 0.0;
    prof_verify_calls_ = 0;
    prof_mtp_calls_ = 0;
}

void NcEngine::clear_prefix_cache() {
    wait_prefix_save();
    if (prefix_cache_) prefix_cache_->clear();
}

void NcEngine::save_decode_checkpoint() {
    if (!prefix_cache_ || dirty_state_ || pos_ < NcPrefixCache::PAGE_TOKS) return;
    if ((pos_ % NcPrefixCache::PAGE_TOKS) != 0 || history_.size() != (size_t) pos_) return;
    wait_prefix_save();
    const int page_end = pos_;
    const int p_start = prefix_cache_->first_missing_page_tokens(history_.data(), page_end);
    start_prefix_save(history_.data(), p_start, page_end, pos_, false);
}

size_t NcEngine::prefix_cache_used_bytes() const {
    wait_prefix_save();
    return prefix_cache_ ? prefix_cache_->used_bytes() : 0;
}

size_t NcEngine::prefix_cache_pages() const {
    wait_prefix_save();
    return prefix_cache_ ? prefix_cache_->num_pages() : 0;
}

// Declare after the host buffers of asynchronous copies: waits for both cards before those buffers are freed, also on a throw.
struct NcEngine::StreamsIdleGuard {
    NcEngine& e;
    ~StreamsIdleGuard() {
        for (int c = 0; c < NCARD; ++c) {
            (void) cudaSetDevice(e.cs_[c]->dev);
            (void) cudaStreamSynchronize(e.cs_[c]->stream);
        }
    }
};

void NcEngine::wait_prefix_save() const {
    if (prefix_save_.valid()) prefix_save_.get();
}

// Saves the KV pages of [p_start_tok, p_end_tok) and, with ckpt_tok > 0, the recurrent state after ckpt_tok tokens. The state is
// copied before this returns. The pages follow on another thread and stream, next to the forwards that come after: KV rows do not
// change once written, and everything that unmaps them or uses the cache waits for this first.
// The cache only saves later work, so a failed save (host memory, usually) must not fail the request that ran it.
void NcEngine::start_prefix_save(const int* tokens, int p_start_tok, int p_end_tok, int ckpt_tok, bool from_pass) {
    wait_prefix_save();
    if (!prefix_cache_) return;
    try {
#ifdef FNX_NC_FAULT_INJECT
        if (g_fault_prefix_save.exchange(false)) throw std::bad_alloc();
#endif
        std::vector<int> toks(tokens, tokens + std::max(p_end_tok, ckpt_tok));
        const bool ckpt = ckpt_tok > 0 && stage_checkpoint(from_pass);
        prefix_save_ = std::async(std::launch::async, [this, toks = std::move(toks), p_start_tok, p_end_tok, ckpt_tok, ckpt]() {
            try {
                if (ckpt) insert_checkpoint(toks.data(), ckpt_tok);
                if (p_end_tok > p_start_tok) save_kv_pages(toks.data(), p_start_tok, p_end_tok);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "nemochonk: prefix cache save at %d tokens skipped: %s\n", p_end_tok, e.what());
            }
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nemochonk: prefix cache save at %d tokens skipped: %s\n", std::max(p_end_tok, ckpt_tok), e.what());
    }
}

std::vector<NcEngine::KvSeg> NcEngine::kv_page_segments(int c) const {
    constexpr size_t P = NcPrefixCache::PAGE_TOKS;
    const CardState& st = *cs_[c];
    std::vector<KvSeg> segs;
    auto add = [&](const auto* p, size_t per_tok, bool mtp_shift) {
        const size_t rb = per_tok * sizeof(*p);
        segs.push_back({reinterpret_cast<const uint8_t*>(p), P * rb, rb, mtp_shift});
    };
    for (size_t a = 0; a < (size_t) model_.arch().n_attn_layers; ++a) {
        add(st.k_cache_q[a], HD, false);
        add(st.k_cache_d[a], HD / 32, false);
        add(st.v_cache_q[a], HD, false);
        add(st.v_cache_d[a], HD / 32, false);
        add(st.k_idx_cache_q[a], IDX_DIM, false);
        add(st.k_idx_cache_d[a], IDX_DIM / 32, false);
        if (two_stage_idx_) {   // one row per page
            const size_t eb = IDX_DIM * sizeof(uint16_t);
            segs.push_back({reinterpret_cast<const uint8_t*>(st.idx_env_min[a]), eb, eb, false});
            segs.push_back({reinterpret_cast<const uint8_t*>(st.idx_env_max[a]), eb, eb, false});
        }
    }
    if (model_.has_mtp()) {
        // MTP KV row j depends on (h[j], tokens[j+1]), so shift by 1 row inside pages:
        // page 0 stores GPU rows [0..62] at slots [1..63]; page p>=1 stores GPU rows [64*p-1 .. 64*p+62].
        add(st.mtp_k_q, HD, true);
        add(st.mtp_k_d, HD / 32, true);
        add(st.mtp_v_q, HD, true);
        add(st.mtp_v_d, HD / 32, true);
        add(st.mtp_k_idx_q, IDX_DIM, true);
        add(st.mtp_k_idx_d, IDX_DIM / 32, true);
    }
    return segs;
}

void NcEngine::save_kv_pages(const int* tokens, int p_start_tok, int p_end_tok) {
    constexpr int P = NcPrefixCache::PAGE_TOKS;
    const auto hashes = NcPrefixCache::compute_page_hashes(tokens, p_end_tok);
    std::array<std::vector<KvSeg>, NCARD> segs;
    size_t page_b = 0;
    for (int c = 0; c < NCARD; ++c) {
        segs[(size_t) c] = kv_page_segments(c);
        for (const KvSeg& g : segs[(size_t) c]) page_b += g.page_bytes;
    }
    // Slices from the root on, each inserted leaf to root, then the pages before it are refreshed: page 0 stays the newest.
    for (int p0 = p_start_tok / P; p0 < (int) hashes.size(); p0 += SAVE_PAGES) {
        const size_t ns = std::min((size_t) SAVE_PAGES, hashes.size() - (size_t) p0);
        for (int c = 0; c < NCARD; ++c) {
            CardState& st = *cs_[c];
            ck(cudaSetDevice(st.dev), "prefix pages dev");
            uint8_t* dst = st.h_save_pages;
            for (const KvSeg& g : segs[(size_t) c]) {
                if (g.mtp_shift) {
                    if (p0 == 0) {
                        std::memset(dst, 0, g.row_bytes);
                        ck(cudaMemcpyAsync(dst + g.row_bytes, g.base, (ns * (size_t) P - 1) * g.row_bytes,
                                           cudaMemcpyDeviceToHost, st.save_stream), "prefix pages mtp0 copy");
                    } else {
                        ck(cudaMemcpyAsync(dst, g.base + ((size_t) p0 * P - 1) * g.row_bytes, ns * g.page_bytes,
                                           cudaMemcpyDeviceToHost, st.save_stream), "prefix pages mtp copy");
                    }
                } else {
                    ck(cudaMemcpyAsync(dst, g.base + (size_t) p0 * g.page_bytes, ns * g.page_bytes,
                                       cudaMemcpyDeviceToHost, st.save_stream), "prefix pages copy");
                }
                dst += ns * g.page_bytes;
            }
        }
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cs_[c]->dev), "prefix pages dev");
            ck(cudaStreamSynchronize(cs_[c]->save_stream), "prefix pages sync");
        }
        for (size_t rel = ns; rel-- > 0; ) {
            const size_t pidx = (size_t) p0 + rel;
            const uint64_t h = hashes[pidx];
            const int32_t* page_toks = tokens + pidx * (size_t) P;
            if (prefix_cache_->has_page(h, page_toks)) continue;
            const uint64_t parent_h = (pidx == 0) ? NcPrefixCache::ROOT_HASH : hashes[pidx - 1];
            std::vector<uint8_t> buf;
            buf.reserve(page_b);
            for (int c = 0; c < NCARD; ++c) {
                const uint8_t* src = cs_[c]->h_save_pages;
                for (const KvSeg& g : segs[(size_t) c]) {
                    buf.insert(buf.end(), src + rel * g.page_bytes, src + (rel + 1) * g.page_bytes);
                    src += ns * g.page_bytes;
                }
            }
            prefix_cache_->put_page(h, parent_h, page_toks, std::move(buf));
        }
        if (p0 > 0) prefix_cache_->touch_prefix(tokens, p0 * P);
    }
}

size_t NcEngine::ckpt_card_bytes() const {
    return (size_t) model_.arch().n_gdp_layers * (3 * GDP_C_CARD + GDP_H_CARD * GDP_D * GDP_V) * sizeof(float) +
           (model_.has_mtp() ? (size_t) N * sizeof(float) : 0);
}

bool NcEngine::stage_checkpoint(bool from_pass) {
    const size_t conv_b  = (size_t) model_.arch().n_gdp_layers * 3 * GDP_C_CARD * sizeof(float);
    const size_t state_b = (size_t) model_.arch().n_gdp_layers * GDP_H_CARD * GDP_D * GDP_V * sizeof(float);
    for (int c = 0; c < NCARD; ++c) {
        CardState& st = *cs_[c];
        uint8_t* dst = st.h_save_ckpt;
        ck(cudaSetDevice(st.dev), "prefix ckpt dev");
        if (conv_b > 0) {
            ck(cudaMemcpyAsync(dst, from_pass ? st.gdp_conv_bak : st.gdp_conv_state_buf, conv_b, cudaMemcpyDeviceToHost, st.stream), "pc conv");
            ck(cudaMemcpyAsync(dst + conv_b, from_pass ? st.gdp_state_bak : st.gdp_state_buf, state_b, cudaMemcpyDeviceToHost, st.stream), "pc state");
        }
        if (model_.has_mtp()) {
            ck(cudaMemcpyAsync(dst + conv_b + state_b, from_pass ? st.mtp_h_save + N : st.mtp_h_cur, (size_t) N * sizeof(float),
                               cudaMemcpyDeviceToHost, st.stream), "pc mtp_h");
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cs_[c]->dev), "prefix ckpt dev");
        ck(cudaStreamSynchronize(cs_[c]->stream), "prefix ckpt sync");
    }
    return true;
}

void NcEngine::insert_checkpoint(const int* tokens, int n_tokens) {
    const auto hashes = NcPrefixCache::compute_page_hashes(tokens, n_tokens);
    if (hashes.empty() || prefix_cache_->has_checkpoint(hashes.back())) return;
    std::vector<uint8_t> state;
    state.reserve((size_t) NCARD * ckpt_card_bytes());
    for (int c = 0; c < NCARD; ++c) state.insert(state.end(), cs_[c]->h_save_ckpt, cs_[c]->h_save_ckpt + ckpt_card_bytes());
    prefix_cache_->put_checkpoint(hashes.back(), (int) hashes.size() * NcPrefixCache::PAGE_TOKS, std::move(state));
}

// The inverse of save_kv_pages, through the same pinned buffers: from pageable memory the copies of the two cards run one after the other.
void NcEngine::upload_prefix_pages(const std::vector<const void*>& pages) {
    constexpr size_t P = NcPrefixCache::PAGE_TOKS;
    StreamsIdleGuard idle{*this};
    for (size_t p0 = 0; p0 < pages.size(); p0 += SAVE_PAGES) {
        const size_t ns = std::min((size_t) SAVE_PAGES, pages.size() - p0);
        size_t src_off = 0;   // of this card's segment in a saved page
        for (int c = 0; c < NCARD; ++c) {
            CardState& st = *cs_[c];
            ck(cudaSetDevice(st.dev), "prefix restore dev");
            uint8_t* buf = st.h_save_pages;
            for (const KvSeg& g : kv_page_segments(c)) {
                for (size_t p = 0; p < ns; ++p) {
                    const auto* pg = static_cast<const NcPrefixCache::KvPage*>(pages[p0 + p]);
                    std::memcpy(buf + p * g.page_bytes, pg->bytes.data() + src_off, g.page_bytes);
                }
                if (g.mtp_shift) {
                    if (p0 == 0) {
                        ck(cudaMemcpyAsync(const_cast<uint8_t*>(g.base), buf + g.row_bytes,
                                           (ns * P - 1) * g.row_bytes, cudaMemcpyHostToDevice, st.stream), "prefix restore mtp0 copy");
                    } else {
                        ck(cudaMemcpyAsync(const_cast<uint8_t*>(g.base) + (p0 * P - 1) * g.row_bytes, buf,
                                           ns * g.page_bytes, cudaMemcpyHostToDevice, st.stream), "prefix restore mtp copy");
                    }
                } else {
                    ck(cudaMemcpyAsync(const_cast<uint8_t*>(g.base) + p0 * g.page_bytes, buf,
                                       ns * g.page_bytes, cudaMemcpyHostToDevice, st.stream), "prefix restore copy");
                }
                buf += ns * g.page_bytes;
                src_off += g.page_bytes;
            }
        }
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cs_[c]->dev), "prefix restore dev");
            ck(cudaStreamSynchronize(cs_[c]->stream), "prefix restore sync");
        }
    }
}

void NcEngine::restore_prefix_from_cache(const int* tokens, int matched_tokens,
                                         const std::vector<const void*>& pages, const void* ckpt_ptr) {
    const auto* ckpt = static_cast<const NcPrefixCache::Checkpoint*>(ckpt_ptr);
    const NcArch& arch = model_.arch();
    const bool has_mtp = model_.has_mtp();

    // The next turn of the same conversation: the cards still hold the KV of the whole matched prefix, so only the
    // recurrent state goes back to the checkpoint. The two-stage index keeps page envelopes that a rewind would leave stale.
    const bool kv_live = !dirty_state_ && !two_stage_idx_ && history_.size() >= (size_t) matched_tokens &&
                         std::equal(tokens, tokens + matched_tokens, history_.begin()) &&
                         (!has_mtp || mtp_pos_ >= matched_tokens - 1);
    if (kv_live) {
        if (has_mtp && draft_vocab_base_ > 0) set_mtp_draft_vocab(draft_vocab_base_);
    } else {
        reset();
        dirty_state_ = true;
        ensure_kv_mapped(matched_tokens);
        upload_prefix_pages(pages);
    }
    dirty_state_ = true;  // the recurrent state is replaced below; history_ matches it again only at the end

    const size_t conv_cnt  = (size_t) arch.n_gdp_layers * 3 * GDP_C_CARD;
    const size_t state_cnt = (size_t) arch.n_gdp_layers * GDP_H_CARD * GDP_D * GDP_V;
    const size_t mtp_h_b   = has_mtp ? ((size_t) N * sizeof(float)) : 0;
    const uint8_t* src = ckpt->state_bytes.data();
    for (int c = 0; c < NCARD; ++c) {
        CardState& st = *cs_[c];
        ck(cudaSetDevice(st.dev), "prefix ckpt restore setDevice");
        if (conv_cnt > 0) {
            ck(cudaMemcpyAsync(st.gdp_conv_state_buf, src, conv_cnt * sizeof(float), cudaMemcpyHostToDevice, st.stream), "pr conv");
            src += conv_cnt * sizeof(float);
        }
        if (state_cnt > 0) {
            ck(cudaMemcpyAsync(st.gdp_state_buf, src, state_cnt * sizeof(float), cudaMemcpyHostToDevice, st.stream), "pr state");
            src += state_cnt * sizeof(float);
        }
        if (has_mtp) {
            ck(cudaMemcpyAsync(st.mtp_h_cur, src, mtp_h_b, cudaMemcpyHostToDevice, st.stream), "pr mtp_h");
            src += mtp_h_b;
        }
        ck(cudaStreamSynchronize(st.stream), "prefix restore sync");
    }

    pos_ = matched_tokens;
    mtp_pos_ = has_mtp ? std::max(0, matched_tokens - 1) : 0;
    dirty_state_ = false;
    history_.assign(tokens, tokens + matched_tokens);
}

#ifdef FNX_NC_FAULT_INJECT
std::vector<float> test_streams(NcEngine& e, int c, int B) {
    std::vector<float> out((size_t) B * HC * N);
    ck(cudaSetDevice(e.cs_[c]->dev), "test streams dev");
    ck(cudaMemcpy(out.data(), e.cs_[c]->streams, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "test streams");
    return out;
}
#endif

}  // namespace fnx::nc
