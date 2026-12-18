// NemoChonk-Nano-95B-A7B dual-GPU model weights & hybrid VRAM/pinned-RAM MXFP4 ExpertCache.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../src/gguf.hpp"
#include "nc_config.hpp"
#include "nc_kernels.cuh"

namespace fnx::nc {

struct NcLayerW {
    // Attention / GDP norm + static HC
    float* attn_norm = nullptr;
    HcVec3 hc_attn_read{};
    HcVec3 hc_attn_write{};
    HcMix9 hc_attn_mix{};

    // MQA + Indexer (valid when arch.layers[l].is_attn)
    uint8_t* mqa_wq = nullptr;    // [N_HEAD_CARD * HD, N] Q8_0
    uint8_t* mqa_wk = nullptr;    // [HD, N] Q8_0 (replicated)
    uint8_t* mqa_wv = nullptr;    // [HD, N] Q8_0 (replicated)
    uint8_t* mqa_wo = nullptr;    // [N, N_HEAD_CARD * HD] Q8_0 (col-split)

    float*   idx_q_norm   = nullptr;  // [N] F32
    float*   idx_q_norm_b = nullptr;  // [N] F32
    float*   idx_k_norm   = nullptr;  // [IDX_DIM] F32
    float*   idx_k_norm_b = nullptr;  // [IDX_DIM] F32
    uint8_t* idx_wq_b     = nullptr;  // [IDX_HEADS * IDX_DIM, N] Q8_0
    uint8_t* idx_wk       = nullptr;  // [IDX_DIM, N] Q8_0
    uint8_t* idx_proj     = nullptr;  // [IDX_HEADS, N] Q8_0

    // GDP recurrent (valid when !arch.layers[l].is_attn)
    uint8_t* gdp_wq       = nullptr;  // [GDP_H_CARD * GDP_D, N] Q8_0
    uint8_t* gdp_wk       = nullptr;  // [GDP_R * GDP_H_CARD * GDP_D, N] Q8_0
    uint8_t* gdp_wv       = nullptr;  // [GDP_R * GDP_H_CARD * GDP_V, N] Q8_0
    uint8_t* gdp_wg       = nullptr;  // [GDP_H_CARD * GDP_V, N] Q8_0
    uint8_t* gdp_wo       = nullptr;  // [N, GDP_H_CARD * GDP_V] Q8_0 (col-split)
    uint8_t* gdp_alpha    = nullptr;  // [GDP_H_CARD, N] Q8_0
    uint8_t* gdp_beta     = nullptr;  // [GDP_R * GDP_H_CARD, N] Q8_0
    float*   gdp_conv1d   = nullptr;  // [GDP_C_CARD, 4] F32
    float*   gdp_ssm_a    = nullptr;  // [GDP_H_CARD] F32
    float*   gdp_dt_b     = nullptr;  // [GDP_H_CARD] F32
    float*   gdp_ssm_norm = nullptr;  // [GDP_H_CARD * GDP_V] F32

    // FFN / MoE norm + static HC
    float* ffn_norm = nullptr;
    HcVec3 hc_ffn_read{};
    HcVec3 hc_ffn_write{};
    HcMix9 hc_ffn_mix{};

    // Dense FFN (valid when arch.layers[l].ffn_dense > 0)
    uint8_t* ffn_up   = nullptr;  // [FF_DENSE_CARD, N] Q8_0
    uint8_t* ffn_down = nullptr;  // [N, FF_DENSE_CARD] Q8_0 (col-split)

    // Latent MoE (valid when arch.layers[l].ffn_exp > 0)
    HcVec3   hc_moe_read{};
    float*   ffn_pre_exp_norm = nullptr;  // [N] F32
    float*   ffn_routed_norm  = nullptr;  // [MOE_LATENT] F32
    float*   ffn_gate_inp     = nullptr;  // [NEXP, N] F32
    float*   exp_probs_b      = nullptr;  // [NEXP] F32
    uint8_t* ffn_latent_down  = nullptr;  // [MOE_LATENT, N] Q8_0
    uint8_t* ffn_latent_up    = nullptr;  // [N, MOE_LATENT] Q8_0
    uint8_t* ffn_up_shexp     = nullptr;  // [FF_SH_CARD, N] Q8_0
    uint8_t* ffn_down_shexp   = nullptr;  // [N, FF_SH_CARD] Q8_0 (col-split)

    // Device pointer tables [NEXP] pointing into VRAM ExpertCache or mapped pinned host RAM
    const char** d_ep_up = nullptr;
    const char** d_ep_dn = nullptr;
};

// Per-card hybrid VRAM + mapped pinned host RAM cache for MXFP4 routed experts.
// Total per-card experts across 28 MoE layers = 28 * 512 = 14,336 slots * 1.594 MiB = 22.31 GiB.
// On dual 24 GB RX 7900 XTX, ~11,000-12,000 slots (~80%) stay resident in VRAM and the rest
// stream seamlessly from page-locked mapped host RAM with CLOCK promotion on cache miss.
struct NcExpertCache {
    int total_experts = 0;  // n_moe_layers * NEXP (14,336)
    int n_vram_slots  = 0;  // number of EXP_SLOT_BYTES slots in VRAM
    int clock_hand    = 0;

    char* d_pool = nullptr;              // [n_vram_slots * EXP_SLOT_BYTES] on GPU
    char* h_pool = nullptr;              // [total_experts * EXP_SLOT_BYTES] pinned mapped host RAM
    char* h_pool_dev = nullptr;          // device-accessible pointer to h_pool

    std::vector<int> exp_to_slot;        // [total_experts]: VRAM slot index or -1 if in host RAM
    std::vector<int> slot_to_exp;        // [n_vram_slots]: global expert index or -1
    std::vector<uint8_t> slot_ref;       // CLOCK reference bit

    // Pinned host mirrors of per-layer device pointer tables (truly async H2D updates)
    const char** h_ep_up = nullptr;      // pinned [total_experts]
    const char** h_ep_dn = nullptr;      // pinned [total_experts]
    const char** d_ep_up_all = nullptr;  // [total_experts] on GPU
    const char** d_ep_dn_all = nullptr;  // [total_experts] on GPU

    // Cache hit/miss counters (atomic for lock-free VRAM telemetry from main thread)
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
};

struct NcCardW {
    int dev = 0;
    std::vector<void*> dev_allocs;
    NcLayerW L[NL];
    float*   output_norm = nullptr;  // [N] F32
    uint8_t* output_w    = nullptr;  // [VOCAB_CARD, N] Q8_0
    HcVec3   hc_head_read{};
    NcExpertCache ecache;
    size_t static_vram_bytes = 0;
};

class NcModel {
public:
    NcModel(const std::string& gguf_path, const int devs[NCARD], int max_ctx);
    ~NcModel();

    NcModel(const NcModel&) = delete;
    NcModel& operator=(const NcModel&) = delete;

    const NcArch& arch() const { return arch_; }
    NcCardW& card(int c) { return cards_[c]; }
    const NcCardW& card(int c) const { return cards_[c]; }

    // Mapped pinned host pointer for token_embd.weight ([VOCAB, N] Q8_0)
    const uint8_t* embd_dev_ptr(int c) const { return embd_dev_ptr_[c]; }

    // Ensure expert `e` in MoE layer `moe_idx` is promoted (if VRAM slots exist) on card `c`.
    // Safe to call synchronously on card `c`'s worker thread before MoE kernel launch.
    void touch_experts(int c, int moe_idx, const int32_t* topk_ids, int k, void* stream);

    int vocab_size() const { return VOCAB; }
    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }

private:
    NcArch arch_;
    NcCardW cards_[NCARD];
    uint8_t* embd_host_ = nullptr;
    const uint8_t* embd_dev_ptr_[NCARD] = {};
    int bos_id_ = BOS_ID;
    int eos_id_ = EOS_ID;

    void parse_arch(const fnx::Gguf& g);
    void load_card(int c, const fnx::Gguf& g, int max_ctx);
};

}  // namespace fnx::nc
