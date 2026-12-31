// NemoChonk-Nano-95B-A7B dual-GPU model weights & Bidirectional Swap-Pool MXFP4 ExpertCache.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../src/gguf.hpp"
#include "nc_config.hpp"

namespace fnx::nc {

struct HcMix9 {
    float m[9];  // row-major [s_out * 3 + s_in]
};

struct HcVec3 {
    float v[3];
};

struct NcLayerW {
    // Attention / GDP norm + static HC
    float* attn_norm = nullptr;
    HcVec3 hc_attn_read{};
    HcVec3 hc_attn_write{};
    HcMix9 hc_attn_mix{};

    // MQA + Indexer (valid when arch.layers[l].is_attn)
    Q8Split mqa_wq{};    // [N_HEAD_CARD * HD, N]
    Q8Split mqa_wk{};    // [HD, N] (replicated)
    Q8Split mqa_wv{};    // [HD, N] (replicated)
    Q8Split mqa_wo{};    // [N, N_HEAD_CARD * HD] (col-split)

    float*  idx_q_norm   = nullptr;  // [N] F32
    float*  idx_q_norm_b = nullptr;  // [N] F32
    float*  idx_k_norm   = nullptr;  // [IDX_DIM] F32
    float*  idx_k_norm_b = nullptr;  // [IDX_DIM] F32
    Q8Split idx_wq_b{};  // [IDX_HEADS * IDX_DIM, N]
    Q8Split idx_wk{};    // [IDX_DIM, N]
    Q8Split idx_proj{};  // [IDX_HEADS, N]

    // GDP recurrent (valid when !arch.layers[l].is_attn)
    Q8Split gdp_wq{};    // [GDP_H_CARD * GDP_D, N]
    Q8Split gdp_wk{};    // [GDP_R * GDP_H_CARD * GDP_D, N]
    Q8Split gdp_wv{};    // [GDP_R * GDP_H_CARD * GDP_V, N]
    Q8Split gdp_wg{};    // [GDP_H_CARD * GDP_V, N]
    Q8Split gdp_wo{};    // [N, GDP_H_CARD * GDP_V] (col-split)
    Q8Split gdp_alpha{}; // [GDP_H_CARD, N]
    Q8Split gdp_beta{};  // [GDP_R * GDP_H_CARD, N]
    float*  gdp_conv1d   = nullptr;  // [GDP_C_CARD, 4] F32
    float*  gdp_ssm_a    = nullptr;  // [GDP_H_CARD] F32
    float*  gdp_dt_b     = nullptr;  // [GDP_H_CARD] F32
    float*  gdp_ssm_norm = nullptr;  // [GDP_H_CARD * GDP_V] F32

    // FFN / MoE norm + static HC
    float* ffn_norm = nullptr;
    HcVec3 hc_ffn_read{};
    HcVec3 hc_ffn_write{};
    HcMix9 hc_ffn_mix{};

    // Dense FFN (valid when arch.layers[l].ffn_dense > 0)
    Q8Split ffn_up{};    // [FF_DENSE_CARD, N]
    Q8Split ffn_down{};  // [N, FF_DENSE_CARD] (col-split)

    // Latent MoE (valid when arch.layers[l].ffn_exp > 0)
    HcVec3  hc_moe_read{};
    float*    ffn_pre_exp_norm = nullptr;  // [N] F32
    float*    ffn_routed_norm  = nullptr;  // [MOE_LATENT] F32
    uint16_t* ffn_gate_inp     = nullptr;  // [NEXP, N] F16
    float*    exp_probs_b      = nullptr;  // [NEXP] F32
    Q8Split ffn_latent_down{}; // [MOE_LATENT, N]
    Q8Split ffn_latent_up{};   // [N, MOE_LATENT]
    Q8Split ffn_up_shexp{};    // [FF_SH_CARD, N]
    Q8Split ffn_down_shexp{};  // [N, FF_SH_CARD] (col-split)

    // Device pointer tables [NEXP] pointing into VRAM ExpertCache or mapped host spill pool
    const char** d_ep_up = nullptr;
    const char** d_ep_dn = nullptr;
};

// Per-card Bidirectional Swap-Pool for Split-MXFP4 routed experts.
// Total per-card experts across 28 MoE layers = 14,336 slots * 1.594 MiB = 22.31 GiB.
// Resident experts (~85-90% on 24 GiB RX 7900 XTX) live in VRAM (`d_pool`).
// Only the spill experts + 1 swap slot live in mapped pinned host RAM (`h_pool`: ~2.4 GiB/card,
// staying well inside the 30.98 GiB AMD TTM GTT cap across both cards!).
// Every expert lives in EXACTLY ONE of VRAM (`exp_to_vslot >= 0`) or host (`exp_to_hslot >= 0`).
struct NcExpertCache {
    int total_experts = 0;  // n_moe_layers * NEXP (14,336)
    int n_vram_slots  = 0;  // slots in VRAM d_pool
    int n_host_slots  = 0;  // (total_experts - n_vram_slots) + swap_scratch (0 or 1)
    int free_hslot    = -1; // index of the free swap slot in h_pool, or -1 if none
    int clock_hand    = 0;
    int promote_thresh = 2; // hits before a host expert is promoted during decode
    int max_swaps_step = 4; // max swaps per decode step
    bool promote_on    = true;

    char* d_pool     = nullptr;          // [n_vram_slots * EXP_SLOT_BYTES] on GPU
    char* h_pool     = nullptr;          // [n_host_slots * EXP_SLOT_BYTES] mapped pinned host RAM
    char* h_pool_dev = nullptr;          // device-accessible pointer to h_pool
    int   fetch_slots = 0;               // VRAM kept free for one prefill pass to copy a layer's host experts into

    std::vector<int>      exp_to_vslot;  // [total_experts]: VRAM slot or -1
    std::vector<int>      exp_to_hslot;  // [total_experts]: host slot or -1
    std::vector<int>      slot_to_exp;   // [n_vram_slots]: global expert index or -1
    std::vector<uint8_t>  slot_ref;      // CLOCK reference bit
    std::vector<uint16_t> exp_hits;      // [total_experts] recent hit counter for hysteresis promotion
    uint64_t              step_counter = 0;

    // Lent slots: VRAM that is reserved for the KV cache but not used by it yet holds read-only copies of host experts.
    // The host copy stays valid, so giving a slot back only points its expert at the host again.
    char* lent_pool = nullptr;           // virtual range of the engine's; its first lent_to_exp.size() slots are backed
    std::vector<int>      lent_to_exp;   // [lent slots]: global expert index or -1
    std::vector<int>      exp_to_lent;   // [total_experts]: lent slot or -1; empty when nothing is ever lent
    std::atomic<int>      n_lent_used{0};
    int lent_slot(int ge) const { return exp_to_lent.empty() ? -1 : exp_to_lent[(size_t) ge]; }

    // Pinned host mirrors of per-layer device pointer tables
    const char** h_ep_up     = nullptr;  // pinned [total_experts]
    const char** h_ep_dn     = nullptr;  // pinned [total_experts]
    const char** d_ep_up_all = nullptr;  // [total_experts] on GPU
    const char** d_ep_dn_all = nullptr;  // [total_experts] on GPU

    // Cache hit/miss/swap counters
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> swaps{0};
};

struct NcMtpCardW {
    bool      loaded            = false;
    float*    norm_e            = nullptr;  // [N] F32 (used on card 0)
    float*    norm_h            = nullptr;  // [N] F32 (used on card 1)
    float*    norm_out          = nullptr;  // [N] F32 (replicated mtp.norm.weight)
    Q8Split   linear_half{};                // [N, N] col-split half of mtp.linear.weight

    float*    attn_norm         = nullptr;  // [N] F32
    Q8Split   mqa_wq{};                     // [N_HEAD_CARD * HD, N]
    Q8Split   mqa_wk{};                     // [HD, N]
    Q8Split   mqa_wv{};                     // [HD, N]
    Q8Split   mqa_wo{};                     // [N, N_HEAD_CARD * HD]
    float*    idx_q_norm        = nullptr;  // [N] F32
    float*    idx_q_norm_b      = nullptr;  // [N] F32
    float*    idx_k_norm        = nullptr;  // [IDX_DIM] F32
    float*    idx_k_norm_b      = nullptr;  // [IDX_DIM] F32
    Q8Split   idx_wq_b{};                   // [IDX_HEADS * IDX_DIM, N]
    Q8Split   idx_wk{};                     // [IDX_DIM, N]
    Q8Split   idx_proj{};                   // [IDX_HEADS, N]

    float*    ffn_norm          = nullptr;  // [N] F32
    float*    ffn_pre_exp_norm  = nullptr;  // [N] F32
    float*    ffn_routed_norm   = nullptr;  // [MOE_LATENT] F32
    uint16_t* ffn_gate_inp      = nullptr;  // [NEXP, N] F16
    float*    exp_probs_b       = nullptr;  // [NEXP] F32
    Q8Split   ffn_latent_down{};            // [MOE_LATENT, N]
    Q8Split   ffn_latent_up{};              // [N, MOE_LATENT]
    Q8Split   ffn_up_shexp{};               // [FF_SH_CARD, N]
    Q8Split   ffn_down_shexp{};             // [N, FF_SH_CARD]

    const char** d_ep_up        = nullptr;  // [NEXP]
    const char** d_ep_dn        = nullptr;  // [NEXP]
    char*        ep_vpool       = nullptr;
    char*        ep_hpool       = nullptr;
    char*        ep_hpool_dev   = nullptr;
    int          ep_vram_slots  = 0;
};

struct NcCardW {
    int dev = 0;
    std::vector<void*> dev_allocs;
    NcLayerW L[NL];
    float*   output_norm = nullptr;  // [N] F32
    Q8Split  output_w{};             // [VOCAB_CARD, N]
    HcVec3   hc_head_read{};
    NcExpertCache ecache;
    NcMtpCardW mtp;
    size_t static_vram_bytes = 0;
};

class NcModel {
public:
    NcModel(const std::string& gguf_path, const int devs[NCARD], int max_ctx,
            const std::string& mtp_gguf_path = "", size_t card0_pass_bytes = 0);   // see NcEngine
    // Construct an empty NcModel shell for unit/GPU testing (without opening a 53 GB GGUF)
    struct TestTag {};
    NcModel(TestTag, const NcArch& arch, const int devs[NCARD]);
    void init_test_embd();
    void init_test_mtp();
    ~NcModel();

    NcModel(const NcModel&) = delete;
    NcModel& operator=(const NcModel&) = delete;

    const NcArch& arch() const { return arch_; }
    NcCardW& card(int c) { return cards_[c]; }
    const NcCardW& card(int c) const { return cards_[c]; }
    int moe_fetch_slots(int c) const { return cards_[c].ecache.fetch_slots; }
    bool has_mtp() const { return has_mtp_; }

    // Mapped pinned host pointer for token_embd.weight ([VOCAB, N] raw Q8_0)
    const uint8_t* embd_dev_ptr(int c) const { return embd_dev_ptr_[c]; }

    // End-of-decode-step hot-expert promotion (zero mid-layer syncs!).
    // `step_topk` has `arch_.n_moe_layers * B * TOPK` expert IDs for this decode/verify step.
    void finish_decode_step(int c, const int32_t* step_topk, void* stream, int B = 1);

    // End-of-prefill batch promotion of hottest host experts based on per-expert activation histogram [n_moe * NEXP]
    void promote_hot_from_prefill(int c, const uint32_t* pf_hist, int max_swaps, void* stream);

    // Lent slots of card c. The card must be idle for resize_lent. fill_lent copies the most used host experts into the empty ones.
    void resize_lent(int c, int n_slots);
    void fill_lent(int c, void* stream);

    // Record prefill cache telemetry without swapping/stalling
    void record_prefill_hits(int c, int moe_idx, const int32_t* topk_ids, int k);

    // Verify Swap-Pool invariants (used by unit & GPU tests)
    static void check_ecache_invariants(const NcExpertCache& ec);

    int vocab_size() const { return VOCAB; }
    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }

    // Makes the logits of the unnamed control tokens NaN on card 0, which holds their rows. Every argmax and sampler skips those,
    // the drafter's too, as it uses the same matrix.
    static void block_unnamed_control_ids(const NcCardW& card0);

private:
    NcArch arch_;
    NcCardW cards_[NCARD];
    uint8_t* embd_host_ = nullptr;
    const uint8_t* embd_dev_ptr_[NCARD] = {};
    int bos_id_ = BOS_ID;
    int eos_id_ = EOS_ID;
    bool has_mtp_ = false;

    void cleanup_resources() noexcept;
    void parse_arch(const fnx::Gguf& g);
    void load_card(int c, fnx::Stager& g, int max_ctx, fnx::Stager* mtp_g, size_t min_pass_bytes);
    void load_mtp_card(int c, fnx::Stager& mg, int mtp_vram_slots);
};

}  // namespace fnx::nc
