// Muse-Glimmer-1.5-30B (+ DFlash-2) dual-GPU tensor-parallel weight container and GGUF loader.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../src/gguf.hpp"
#include "gl_config.hpp"

namespace fnx::gl {

struct GlMatrix {
    void*    d_ptr     = nullptr;
    uint32_t ggml_type = 0;
    int      n_in      = 0;
    int      n_out     = 0;
    size_t   bytes     = 0;
    bool     tiled     = false;   // rearranged on the card for the matrix kernels (gl_fast.cuh), no longer in GGUF order
};

struct GlLayerW {
    float* attn_norm      = nullptr;  // [N] F32
    float* post_attn_norm = nullptr;  // [N] F32
    float* ffn_norm       = nullptr;  // [N] F32
    float* post_ffw_norm  = nullptr;  // [N] F32
    float* q_norm         = nullptr;  // [HD] F32
    float* k_norm         = nullptr;  // [HD] F32

    GlMatrix wq{};        // [Q_DIM_CARD, N]     row-split
    GlMatrix wgate{};     // [Q_DIM_CARD, N]     row-split
    GlMatrix wk{};        // [KV_DIM_CARD, N]    row-split (1 KV head/card on 2 GPUs)
    GlMatrix wv{};        // [KV_DIM_CARD, N]    row-split (1 KV head/card on 2 GPUs)
    GlMatrix wo{};        // [N, Q_DIM_CARD]     col-split -> AllReduce
    GlMatrix wffn_gate{}; // [FF_CARD, N]        row-split
    GlMatrix wffn_up{};   // [FF_CARD, N]        row-split
    GlMatrix wffn_down{}; // [N, FF_CARD]        col-split -> AllReduce
};

struct DfLayerW {
    float* attn_norm      = nullptr;  // [DF_N] F32
    float* ffn_norm       = nullptr;  // [DF_N] F32
    float* q_norm         = nullptr;  // [DF_HD] F32
    float* k_norm         = nullptr;  // [DF_HD] F32
    float* attn_conv_base = nullptr;  // [DF_N * 4] F32
    float* ffn_conv_base  = nullptr;  // [DF_N * 4] F32

    GlMatrix attn_conv_proj{}; // [DF_CONV_PROJ, DF_N] replicated BF16
    GlMatrix ffn_conv_proj{};  // [DF_CONV_PROJ, DF_N] replicated BF16

    GlMatrix wq{};        // [DF_Q_DIM_CARD, DF_N]  row-split
    GlMatrix wk{};        // [DF_KV_DIM_CARD, DF_N] row-split (4 KV heads/card on 2 GPUs)
    GlMatrix wv{};        // [DF_KV_DIM_CARD, DF_N] row-split
    GlMatrix wo{};        // [DF_N, DF_Q_DIM_CARD]  col-split -> AllReduce
    GlMatrix wffn_gate{}; // [DF_FF_CARD, DF_N]     row-split
    GlMatrix wffn_up{};   // [DF_FF_CARD, DF_N]     row-split
    GlMatrix wffn_down{}; // [DF_N, DF_FF_CARD]     col-split -> AllReduce
};

struct GlCardW {
    int dev = 0;

    // Target model weights on this card
    GlLayerW layers[NL];
    float*   output_norm = nullptr;   // [N] F32
    GlMatrix output_weight{};         // [VOCAB_CARD, N] row-split

    // DFlash-2 drafter weights on this card (valid when df_arch.enabled)
    GlMatrix df_fc{};                 // [DF_N, DF_TAP_CARD] col-split -> AllReduce
    float*   df_enc_norm    = nullptr;// [DF_N] F32
    float*   df_output_norm = nullptr;// [DF_N] F32
    float*   df_mask_emb    = nullptr;// [DF_N] F32 (target token_embd[mask_id])
    GlMatrix df_head{};               // [VOCAB_CARD, DF_N] row-split; empty: the drafts use output_weight
    int32_t* df_head_ids = nullptr;   // the token of each row of df_head on this card, when it holds a part of the vocabulary
    int32_t* df_head_ids_all = nullptr; // card 0: full token table across all cards for GPU-side P2P merge
    DfLayerW df_layers[DF_NL];

    // DFlash-2 selector tables (only resident on card 0)
    GlMatrix  df_sel_hidden{};        // [DF_SEL_RANK, DF_N] BF16
    uint16_t* df_sel_pred = nullptr;  // [VOCAB, DF_SEL_RANK] BF16
    uint16_t* df_sel_succ = nullptr;  // [VOCAB, DF_SEL_RANK] BF16

    // Single contiguous VRAM pool for all static weights on this card
    void*  vram_pool       = nullptr;
    size_t vram_pool_bytes = 0;
};

class GlModel {
public:
    GlModel(const std::string& gguf_path, const int devs[NCARD],
            const std::string& dflash_gguf_path = "");
    ~GlModel();

    GlModel(const GlModel&) = delete;
    GlModel& operator=(const GlModel&) = delete;

    const GlArch&  arch() const { return arch_; }
    const DfArch&  df_arch() const { return df_arch_; }
    bool           has_dflash() const { return df_arch_.enabled; }
    const GlCardW& card(int c) const { return cards_[c]; }
    const std::vector<GlMatrix*>& matrices(int c) const { return matrices_[c]; }
    int            vocab_size() const { return arch_.vocab_size; }
    int            bos_id() const { return arch_.bos_id; }
    int            eos_id() const { return arch_.eos_id; }
    int            eot_id() const { return arch_.eot_id; }

    // Dequantize token IDs from host-resident token_embd.weight into dst [B, N] F32; normalized: with the target's weightless input RMSNorm
    void lookup_embeddings(const int* token_ids, int B, float* dst, bool normalized = true) const;
    // The rows as stored, for a card to dequantize (k_embed_q8_0). False, with nothing written, when they are not Q8_0.
    bool gather_q8_embeddings(const int* token_ids, int B, uint8_t* dst) const;

private:
    GlArch  arch_;
    DfArch  df_arch_;
    GlCardW cards_[NCARD];
    std::vector<GlMatrix*> matrices_[NCARD];

    // Host-resident token_embd.weight (raw GGUF bytes, ~755 MiB for Q4_K)
    std::vector<uint8_t> tok_embd_raw_;
    uint32_t             tok_embd_type_ = 0;
    size_t               tok_embd_row_bytes_ = 0;

    void parse_target_arch(const fnx::Gguf& g);
    void parse_dflash_arch(const fnx::Gguf& g);
    void load_card(int c, const fnx::Gguf& g, fnx::Stager& stage, const fnx::Gguf* df_g, fnx::Stager* df_stage);
};

}  // namespace fnx::gl
