// NemoChonk-Nano-95B-A7B dual-GPU GGUF loader & hybrid VRAM/pinned-RAM MXFP4 ExpertCache.
#include "nc_model.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <cuda_runtime.h>

namespace fnx::nc {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
    }
}

void* dev_alloc(NcCardW& cw, size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    cw.dev_allocs.push_back(p);
    cw.static_vram_bytes += bytes;
    return p;
}

float* upload_f32(NcCardW& cw, const fnx::Tensor& t, size_t offset_elems = 0, size_t count = 0) {
    if (t.type != fnx::T_F32) {
        throw std::runtime_error("nemochonk: expected F32 tensor for " + t.name);
    }
    const size_t total = (size_t) t.ne[0] * (size_t) t.nrows();
    if (offset_elems > total) {
        throw std::runtime_error("nemochonk: F32 slice offset out of range for " + t.name);
    }
    if (count == 0) count = total - offset_elems;
    if (offset_elems + count > total) {
        throw std::runtime_error("nemochonk: F32 slice count out of range for " + t.name);
    }
    const size_t bytes = count * sizeof(float);
    float* d = static_cast<float*>(dev_alloc(cw, bytes));
    ck(cudaMemcpy(d, t.data + offset_elems * sizeof(float), bytes, cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

HcVec3 read_hc_vec3(const fnx::Tensor& t) {
    if (t.type != fnx::T_F32 || t.ne[0] != HC) {
        throw std::runtime_error("nemochonk: expected F32[3] for " + t.name);
    }
    HcVec3 out{};
    std::memcpy(out.v, t.data, 3 * sizeof(float));
    return out;
}

HcMix9 read_hc_mix9(const fnx::Tensor& t) {
    if (t.ne[0] != HC || t.ne[1] != HC) {
        throw std::runtime_error("nemochonk: expected [3,3] for " + t.name);
    }
    HcMix9 out{};
    if (t.type == fnx::T_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
        for (int i = 0; i < 9; ++i) out.m[i] = fp16_to_fp32_host(p[i]);
    } else if (t.type == fnx::T_F32) {
        std::memcpy(out.m, t.data, 9 * sizeof(float));
    } else {
        throw std::runtime_error("nemochonk: unsupported type for " + t.name);
    }
    return out;
}

// Upload contiguous row slice [row0, row0 + n_rows) of a Q8_0 2D tensor [n_in, n_out_full]
uint8_t* upload_q8_rows(NcCardW& cw, const fnx::Tensor& t, int row0, int n_rows) {
    if (t.type != fnx::T_Q8_0) {
        throw std::runtime_error("nemochonk: expected Q8_0 tensor for " + t.name);
    }
    if (row0 < 0 || n_rows <= 0 || (int64_t) (row0 + n_rows) > t.nrows()) {
        throw std::runtime_error("nemochonk: Q8_0 row slice out of bounds for " + t.name);
    }
    const size_t rb = t.row_bytes();
    const size_t bytes = (size_t) n_rows * rb;
    uint8_t* d = static_cast<uint8_t*>(dev_alloc(cw, bytes));
    ck(cudaMemcpy(d, t.data + (size_t) row0 * rb, bytes, cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

// Upload column slice [col0, col0 + n_cols) of a Q8_0 2D tensor [n_in_full, n_out]
// col0 and n_cols must be multiples of 32.
uint8_t* upload_q8_cols(NcCardW& cw, const fnx::Tensor& t, int col0, int n_cols) {
    if (t.type != fnx::T_Q8_0) {
        throw std::runtime_error("nemochonk: expected Q8_0 tensor for " + t.name);
    }
    if (col0 < 0 || n_cols <= 0 || (col0 % 32) != 0 || (n_cols % 32) != 0 || (int64_t) (col0 + n_cols) > t.ne[0]) {
        throw std::runtime_error("nemochonk: Q8_0 col slice out of bounds for " + t.name);
    }
    const int n_rows = (int) t.ne[1];
    const size_t src_rb = t.row_bytes();
    const size_t dst_rb = (size_t) (n_cols / 32) * 34;
    const size_t col_byte_off = (size_t) (col0 / 32) * 34;
    std::vector<uint8_t> tmp((size_t) n_rows * dst_rb);
    for (int r = 0; r < n_rows; ++r) {
        std::memcpy(tmp.data() + (size_t) r * dst_rb,
                    t.data + (size_t) r * src_rb + col_byte_off,
                    dst_rb);
    }
    uint8_t* d = static_cast<uint8_t*>(dev_alloc(cw, tmp.size()));
    ck(cudaMemcpy(d, tmp.data(), tmp.size(), cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

// Upload stepped head slice for GDP tensors ordered (step j in 0..GDP_R-1, head h in 0..GDP_H-1, elem in 0..stride-1)
uint8_t* upload_q8_gdp_stepped(NcCardW& cw, const fnx::Tensor& t, int card, int rows_per_head) {
    if (t.type != fnx::T_Q8_0) {
        throw std::runtime_error("nemochonk: expected Q8_0 tensor for " + t.name);
    }
    const int64_t expect_rows = (int64_t) GDP_R * GDP_H * rows_per_head;
    if (t.nrows() != expect_rows) {
        throw std::runtime_error("nemochonk: unexpected GDP stepped row count for " + t.name);
    }
    const size_t rb = t.row_bytes();
    const int dst_rows = GDP_R * GDP_H_CARD * rows_per_head;
    std::vector<uint8_t> tmp((size_t) dst_rows * rb);
    const int head0 = card * GDP_H_CARD;
    for (int j = 0; j < GDP_R; ++j) {
        const int src_row0 = (j * GDP_H + head0) * rows_per_head;
        const int dst_row0 = (j * GDP_H_CARD) * rows_per_head;
        const size_t chunk_bytes = (size_t) (GDP_H_CARD * rows_per_head) * rb;
        std::memcpy(tmp.data() + (size_t) dst_row0 * rb,
                    t.data + (size_t) src_row0 * rb,
                    chunk_bytes);
    }
    uint8_t* d = static_cast<uint8_t*>(dev_alloc(cw, tmp.size()));
    ck(cudaMemcpy(d, tmp.data(), tmp.size(), cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

// Slice GDP ssm_conv1d [4, 16896] F32 to local channels [4, GDP_C_CARD]
float* upload_gdp_conv1d(NcCardW& cw, const fnx::Tensor& t, int card) {
    const int64_t full_channels = (int64_t) GDP_H * (GDP_D + GDP_R * (GDP_D + GDP_V));
    if (t.type != fnx::T_F32 || t.ne[0] != GDP_K || t.ne[1] != full_channels) {
        throw std::runtime_error("nemochonk: expected F32[4, 16896] for " + t.name);
    }
    const float* src = reinterpret_cast<const float*>(t.data);
    std::vector<float> tmp((size_t) GDP_C_CARD * GDP_K);
    const int head0 = card * GDP_H_CARD;
    int dst_c = 0;

    // 1. Q channels: [GDP_H, GDP_D]
    for (int h = 0; h < GDP_H_CARD; ++h) {
        const int src_c = (head0 + h) * GDP_D;
        std::memcpy(tmp.data() + (size_t) dst_c * GDP_K,
                    src + (size_t) src_c * GDP_K,
                    (size_t) GDP_D * GDP_K * sizeof(float));
        dst_c += GDP_D;
    }
    // 2. K channels: base = GDP_H * GDP_D, layout [GDP_R, GDP_H, GDP_D]
    const int k_base = GDP_H * GDP_D;
    for (int j = 0; j < GDP_R; ++j) {
        for (int h = 0; h < GDP_H_CARD; ++h) {
            const int src_c = k_base + (j * GDP_H + head0 + h) * GDP_D;
            std::memcpy(tmp.data() + (size_t) dst_c * GDP_K,
                        src + (size_t) src_c * GDP_K,
                        (size_t) GDP_D * GDP_K * sizeof(float));
            dst_c += GDP_D;
        }
    }
    // 3. V channels: base = GDP_H * GDP_D * (1 + GDP_R), layout [GDP_R, GDP_H, GDP_V]
    const int v_base = GDP_H * GDP_D * (1 + GDP_R);
    for (int j = 0; j < GDP_R; ++j) {
        for (int h = 0; h < GDP_H_CARD; ++h) {
            const int src_c = v_base + (j * GDP_H + head0 + h) * GDP_V;
            std::memcpy(tmp.data() + (size_t) dst_c * GDP_K,
                        src + (size_t) src_c * GDP_K,
                        (size_t) GDP_V * GDP_K * sizeof(float));
            dst_c += GDP_V;
        }
    }
    if (dst_c != GDP_C_CARD) {
        throw std::runtime_error("nemochonk: conv1d channel slice mismatch");
    }
    float* d = static_cast<float*>(dev_alloc(cw, tmp.size() * sizeof(float)));
    ck(cudaMemcpy(d, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

long env_long(const char* name, long def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return std::strtol(v, nullptr, 10);
}

}  // namespace

void NcModel::parse_arch(const fnx::Gguf& g) {
    const std::string arch_name = g.has("general.architecture") ? g.s("general.architecture") : "";
    if (arch_name != "nemochonk") {
        throw std::runtime_error("strata-split-nemochonk: expected general.architecture=nemochonk, got '" + arch_name + "'");
    }
    const int64_t n_layer = g.i("nemochonk.block_count");
    const int64_t n_embd  = g.i("nemochonk.embedding_length");
    const int64_t n_exp   = g.i("nemochonk.expert_count");
    const int64_t n_used  = g.i("nemochonk.expert_used_count");
    const int64_t latent  = g.i("nemochonk.moe_latent_size");
    const int64_t hc      = g.i("nemochonk.hyper_connection.count");
    if (n_layer != NL || n_embd != N || n_exp != NEXP || n_used != TOPK || latent != MOE_LATENT || hc != HC) {
        throw std::runtime_error("strata-split-nemochonk: GGUF geometry does not match NemoChonk-Nano-95B-A7B");
    }

    arch_.rms_eps      = (float) g.num("nemochonk.attention.layer_norm_rms_epsilon");
    arch_.ln_eps       = (float) g.num("nemochonk.attention.layer_norm_epsilon");
    arch_.expert_scale = (float) g.num("nemochonk.expert_weights_scale");
    arch_.expert_norm  = g.has("nemochonk.expert_weights_norm") ? (g.i("nemochonk.expert_weights_norm") != 0) : true;
    if (g.has("nemochonk.router_bias_space")) {
        arch_.router_bias_on_logits = (g.s("nemochonk.router_bias_space") == "logit");
    }
    if (g.has("nemochonk.ssm.decay_min")) {
        arch_.ssm_decay_min = (float) g.num("nemochonk.ssm.decay_min");
    }
    if (g.has("tokenizer.ggml.bos_token_id")) bos_id_ = (int) g.i("tokenizer.ggml.bos_token_id");
    if (g.has("tokenizer.ggml.eos_token_id")) eos_id_ = (int) g.i("tokenizer.ggml.eos_token_id");

    const auto kv_heads = g.ia("nemochonk.attention.head_count_kv");
    const auto ff_dense = g.ia("nemochonk.feed_forward_length");
    const auto ff_exp   = g.ia("nemochonk.expert_feed_forward_length");
    if ((int) kv_heads.size() != NL || (int) ff_dense.size() != NL || (int) ff_exp.size() != NL) {
        throw std::runtime_error("strata-split-nemochonk: layer array metadata length mismatch");
    }

    arch_.n_attn_layers = 0;
    arch_.n_gdp_layers  = 0;
    arch_.n_moe_layers  = 0;
    for (int l = 0; l < NL; ++l) {
        auto& m = arch_.layers[l];
        m.is_attn   = (kv_heads[(size_t) l] > 0);
        m.ffn_dense = (int) ff_dense[(size_t) l];
        m.ffn_exp   = (int) ff_exp[(size_t) l];
        if (m.is_attn) {
            m.attn_idx = arch_.n_attn_layers++;
        } else {
            m.gdp_idx = arch_.n_gdp_layers++;
        }
        if (m.ffn_exp > 0) {
            m.moe_idx = arch_.n_moe_layers++;
        }
    }
    std::fprintf(stderr, "nemochonk: arch verified (%d layers: %d MQA+Indexer, %d GDP, %d MoE, bos=%d, eos=%d)\n",
                 NL, arch_.n_attn_layers, arch_.n_gdp_layers, arch_.n_moe_layers, bos_id_, eos_id_);
}

void NcModel::load_card(int c, const fnx::Gguf& g, int max_ctx) {
    NcCardW& cw = cards_[c];
    ck(cudaSetDevice(cw.dev), "cudaSetDevice");

    // 1. Global head weights
    cw.output_norm  = upload_f32(cw, g.t("output_norm.weight"));
    cw.output_w     = upload_q8_rows(cw, g.t("output.weight"), c * VOCAB_CARD, VOCAB_CARD);
    cw.hc_head_read = read_hc_vec3(g.t("hc_head_read.weight"));

    // 2. Per-layer dense/attention/GDP/router/shared weights
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        NcLayerW& lw = cw.L[l];
        const NcLayerMeta& lm = arch_.layers[l];

        lw.attn_norm     = upload_f32(cw, g.t(p + "attn_norm.weight"));
        lw.hc_attn_read  = read_hc_vec3(g.t(p + "hc_attn_read.weight"));
        lw.hc_attn_write = read_hc_vec3(g.t(p + "hc_attn_write.weight"));
        lw.hc_attn_mix   = read_hc_mix9(g.t(p + "hc_attn_mix.weight"));

        if (lm.is_attn) {
            lw.mqa_wq = upload_q8_rows(cw, g.t(p + "attn_q.weight"), c * N_HEAD_CARD * HD, N_HEAD_CARD * HD);
            lw.mqa_wk = upload_q8_rows(cw, g.t(p + "attn_k.weight"), 0, HD);
            lw.mqa_wv = upload_q8_rows(cw, g.t(p + "attn_v.weight"), 0, HD);
            lw.mqa_wo = upload_q8_cols(cw, g.t(p + "attn_output.weight"), c * N_HEAD_CARD * HD, N_HEAD_CARD * HD);

            lw.idx_q_norm   = upload_f32(cw, g.t(p + "indexer.q_norm.weight"));
            lw.idx_q_norm_b = upload_f32(cw, g.t(p + "indexer.q_norm.bias"));
            lw.idx_k_norm   = upload_f32(cw, g.t(p + "indexer.k_norm.weight"));
            lw.idx_k_norm_b = upload_f32(cw, g.t(p + "indexer.k_norm.bias"));
            lw.idx_wq_b     = upload_q8_rows(cw, g.t(p + "indexer.attn_q_b.weight"), 0, IDX_HEADS * IDX_DIM);
            lw.idx_wk       = upload_q8_rows(cw, g.t(p + "indexer.attn_k.weight"), 0, IDX_DIM);
            lw.idx_proj     = upload_q8_rows(cw, g.t(p + "indexer.proj.weight"), 0, IDX_HEADS);
        } else {
            lw.gdp_wq       = upload_q8_rows(cw, g.t(p + "attn_q.weight"), c * GDP_H_CARD * GDP_D, GDP_H_CARD * GDP_D);
            lw.gdp_wk       = upload_q8_gdp_stepped(cw, g.t(p + "attn_k.weight"), c, GDP_D);
            lw.gdp_wv       = upload_q8_gdp_stepped(cw, g.t(p + "attn_v.weight"), c, GDP_V);
            lw.gdp_wg       = upload_q8_rows(cw, g.t(p + "attn_gate.weight"), c * GDP_H_CARD * GDP_V, GDP_H_CARD * GDP_V);
            lw.gdp_wo       = upload_q8_cols(cw, g.t(p + "attn_output.weight"), c * GDP_H_CARD * GDP_V, GDP_H_CARD * GDP_V);
            lw.gdp_alpha    = upload_q8_rows(cw, g.t(p + "ssm_alpha.weight"), c * GDP_H_CARD, GDP_H_CARD);
            lw.gdp_beta     = upload_q8_gdp_stepped(cw, g.t(p + "ssm_beta.weight"), c, 1);
            lw.gdp_conv1d   = upload_gdp_conv1d(cw, g.t(p + "ssm_conv1d.weight"), c);
            lw.gdp_ssm_a    = upload_f32(cw, g.t(p + "ssm_a.weight"), (size_t) c * GDP_H_CARD, GDP_H_CARD);
            lw.gdp_dt_b     = upload_f32(cw, g.t(p + "ssm_dt.bias"), (size_t) c * GDP_H_CARD, GDP_H_CARD);
            lw.gdp_ssm_norm = upload_f32(cw, g.t(p + "ssm_norm.weight"), (size_t) c * GDP_H_CARD * GDP_V, GDP_H_CARD * GDP_V);
        }

        if (lm.ffn_dense > 0 || lm.ffn_exp > 0) {
            lw.ffn_norm     = upload_f32(cw, g.t(p + "ffn_norm.weight"));
            lw.hc_ffn_read  = read_hc_vec3(g.t(p + "hc_ffn_read.weight"));
            lw.hc_ffn_write = read_hc_vec3(g.t(p + "hc_ffn_write.weight"));
            lw.hc_ffn_mix   = read_hc_mix9(g.t(p + "hc_ffn_mix.weight"));
        }

        if (lm.ffn_dense > 0) {
            lw.ffn_up   = upload_q8_rows(cw, g.t(p + "ffn_up.weight"), c * FF_DENSE_CARD, FF_DENSE_CARD);
            lw.ffn_down = upload_q8_cols(cw, g.t(p + "ffn_down.weight"), c * FF_DENSE_CARD, FF_DENSE_CARD);
        } else if (lm.ffn_exp > 0) {
            lw.hc_moe_read      = read_hc_vec3(g.t(p + "hc_moe_read.weight"));
            lw.ffn_pre_exp_norm = upload_f32(cw, g.t(p + "ffn_pre_exp_norm.weight"));
            lw.ffn_routed_norm  = upload_f32(cw, g.t(p + "ffn_routed_norm.weight"));
            lw.ffn_gate_inp     = upload_f32(cw, g.t(p + "ffn_gate_inp.weight"));
            lw.exp_probs_b      = upload_f32(cw, g.t(p + "exp_probs_b.bias"));
            lw.ffn_latent_down  = upload_q8_rows(cw, g.t(p + "ffn_latent_down.weight"), 0, MOE_LATENT);
            lw.ffn_latent_up    = upload_q8_rows(cw, g.t(p + "ffn_latent_up.weight"), 0, N);
            lw.ffn_up_shexp     = upload_q8_rows(cw, g.t(p + "ffn_up_shexp.weight"), c * FF_SH_CARD, FF_SH_CARD);
            lw.ffn_down_shexp   = upload_q8_cols(cw, g.t(p + "ffn_down_shexp.weight"), c * FF_SH_CARD, FF_SH_CARD);
        }
    }

    // 3. Hybrid VRAM + mapped pinned host RAM MXFP4 ExpertCache
    NcExpertCache& ec = cw.ecache;
    ec.total_experts = arch_.n_moe_layers * NEXP;
    const size_t host_pool_bytes = (size_t) ec.total_experts * EXP_SLOT_BYTES;
    ck(cudaHostAlloc((void**) &ec.h_pool, host_pool_bytes, cudaHostAllocMapped), "cudaHostAlloc(expert_pool)");
    ck(cudaHostGetDevicePointer((void**) &ec.h_pool_dev, ec.h_pool, 0), "cudaHostGetDevicePointer(expert_pool)");

    // Slice all 28 MoE layers' MXFP4 experts into this card's pinned host pool
    for (int l = 0; l < NL; ++l) {
        const NcLayerMeta& lm = arch_.layers[l];
        if (lm.ffn_exp <= 0) continue;
        const std::string p = "blk." + std::to_string(l) + ".";
        const fnx::Tensor& t_up = g.t(p + "ffn_up_exps.weight");
        const fnx::Tensor& t_dn = g.t(p + "ffn_down_exps.weight");
        if (t_up.type != fnx::T_MXFP4 || t_dn.type != fnx::T_MXFP4) {
            throw std::runtime_error("nemochonk: expected MXFP4 routed experts in " + p);
        }
        if (t_up.ne[0] != MOE_LATENT || t_up.ne[1] != FF_EXP || t_up.ne[2] != NEXP ||
            t_dn.ne[0] != FF_EXP || t_dn.ne[1] != MOE_LATENT || t_dn.ne[2] != NEXP) {
            throw std::runtime_error("nemochonk: unexpected routed expert tensor shape in " + p);
        }

        const size_t full_up_exp_bytes = (size_t) FF_EXP * EXP_UP_ROW_BYTES;
        const size_t full_dn_row_bytes = (size_t) (FF_EXP / QK_MXFP4_NC) * MXFP4_BLOCK_SIZE;
        const size_t full_dn_exp_bytes = (size_t) MOE_LATENT * full_dn_row_bytes;
        const size_t dn_col_byte_off   = (size_t) (c * FF_EXP_CARD / QK_MXFP4_NC) * MXFP4_BLOCK_SIZE;

        for (int e = 0; e < NEXP; ++e) {
            const int ge = lm.moe_idx * NEXP + e;
            char* dst_slot = ec.h_pool + (size_t) ge * EXP_SLOT_BYTES;

            // Up slice: rows [c * FF_EXP_CARD, (c+1) * FF_EXP_CARD)
            const uint8_t* src_up = t_up.data + (size_t) e * full_up_exp_bytes
                                              + (size_t) (c * FF_EXP_CARD) * EXP_UP_ROW_BYTES;
            std::memcpy(dst_slot, src_up, EXP_UP_BYTES);

            // Down slice: cols [c * FF_EXP_CARD, (c+1) * FF_EXP_CARD) for each of MOE_LATENT rows
            const uint8_t* src_dn = t_dn.data + (size_t) e * full_dn_exp_bytes;
            char* dst_dn = dst_slot + EXP_UP_BYTES;
            for (int r = 0; r < MOE_LATENT; ++r) {
                std::memcpy(dst_dn + (size_t) r * EXP_DN_ROW_BYTES,
                            src_dn + (size_t) r * full_dn_row_bytes + dn_col_byte_off,
                            EXP_DN_ROW_BYTES);
            }
        }
    }

    // Determine how many expert slots fit in VRAM after leaving reserve for KV cache + scratch
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const size_t kv_est_bytes = (size_t) arch_.n_attn_layers * (size_t) max_ctx * (2 * HD + IDX_DIM) * sizeof(uint16_t);
    const size_t reserve_mib  = (size_t) std::max<long>(512, env_long("FNX_EXPERT_RESERVE_MIB", 1536));
    const size_t reserve_b    = kv_est_bytes + (reserve_mib << 20);

    size_t vram_budget = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
    const long override_gib = env_long("FNX_EXPERT_VRAM_GIB", -1);
    if (override_gib >= 0) {
        vram_budget = std::min(vram_budget, (size_t) override_gib << 30);
    }
    ec.n_vram_slots = (int) std::min<size_t>((size_t) ec.total_experts, vram_budget / EXP_SLOT_BYTES);

    if (ec.n_vram_slots > 0) {
        ck(cudaMalloc((void**) &ec.d_pool, (size_t) ec.n_vram_slots * EXP_SLOT_BYTES), "cudaMalloc(ecache_vram)");
    }

    ec.exp_to_slot.assign((size_t) ec.total_experts, -1);
    ec.slot_to_exp.assign((size_t) ec.n_vram_slots, -1);
    ec.slot_ref.assign((size_t) ec.n_vram_slots, 0);
    const size_t tbl_bytes = (size_t) ec.total_experts * sizeof(const char*);
    ck(cudaHostAlloc((void**) &ec.h_ep_up, tbl_bytes, cudaHostAllocPortable), "cudaHostAlloc(h_ep_up)");
    ck(cudaHostAlloc((void**) &ec.h_ep_dn, tbl_bytes, cudaHostAllocPortable), "cudaHostAlloc(h_ep_dn)");

    // Pre-populate VRAM slots with the first n_vram_slots experts; remainder point to mapped pinned host RAM
    for (int ge = 0; ge < ec.total_experts; ++ge) {
        if (ge < ec.n_vram_slots) {
            char* d_slot = ec.d_pool + (size_t) ge * EXP_SLOT_BYTES;
            ck(cudaMemcpy(d_slot, ec.h_pool + (size_t) ge * EXP_SLOT_BYTES, EXP_SLOT_BYTES, cudaMemcpyHostToDevice),
               "ecache preload");
            ec.exp_to_slot[(size_t) ge] = ge;
            ec.slot_to_exp[(size_t) ge] = ge;
            ec.slot_ref[(size_t) ge] = 1;
            ec.h_ep_up[ge] = d_slot;
            ec.h_ep_dn[ge] = d_slot + EXP_UP_BYTES;
        } else {
            char* h_dev = ec.h_pool_dev + (size_t) ge * EXP_SLOT_BYTES;
            ec.h_ep_up[ge] = h_dev;
            ec.h_ep_dn[ge] = h_dev + EXP_UP_BYTES;
        }
    }

    ec.d_ep_up_all = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
    ec.d_ep_dn_all = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
    ck(cudaMemcpy(ec.d_ep_up_all, ec.h_ep_up, tbl_bytes, cudaMemcpyHostToDevice), "d_ep_up_all");
    ck(cudaMemcpy(ec.d_ep_dn_all, ec.h_ep_dn, tbl_bytes, cudaMemcpyHostToDevice), "d_ep_dn_all");

    for (int l = 0; l < NL; ++l) {
        if (arch_.layers[l].ffn_exp > 0) {
            const int off = arch_.layers[l].moe_idx * NEXP;
            cw.L[l].d_ep_up = ec.d_ep_up_all + off;
            cw.L[l].d_ep_dn = ec.d_ep_dn_all + off;
        }
    }

    std::fprintf(stderr,
                 "nemochonk: card %d (dev %d) loaded — static=%.2f GiB, experts=%d/%d in VRAM (%.2f GiB / %.1f%%), host=%.2f GiB\n",
                 c, cw.dev,
                 (double) cw.static_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                 ec.n_vram_slots, ec.total_experts,
                 (double) ((size_t) ec.n_vram_slots * EXP_SLOT_BYTES) / (1024.0 * 1024.0 * 1024.0),
                 ec.total_experts > 0 ? 100.0 * ec.n_vram_slots / ec.total_experts : 0.0,
                 (double) host_pool_bytes / (1024.0 * 1024.0 * 1024.0));
}

NcModel::NcModel(const std::string& gguf_path, const int devs[NCARD], int max_ctx) {
    if (max_ctx <= 0) {
        throw std::runtime_error("nemochonk: max_ctx must be positive");
    }
    fnx::Gguf g(gguf_path);
    parse_arch(g);

    // Put token_embd in mapped pinned host RAM (0.86 GB, read once per token: zero VRAM cost on both cards)
    const fnx::Tensor& embd = g.t("token_embd.weight");
    if (embd.type != fnx::T_Q8_0 || embd.ne[0] != N || embd.ne[1] != VOCAB) {
        throw std::runtime_error("nemochonk: unexpected token_embd.weight shape or type");
    }
    ck(cudaSetDevice(devs[0]), "cudaSetDevice(0)");
    ck(cudaHostAlloc((void**) &embd_host_, embd.nbytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(token_embd)");
    std::memcpy(embd_host_, embd.data, embd.nbytes);

    for (int c = 0; c < NCARD; ++c) {
        cards_[c].dev = devs[c];
        ck(cudaSetDevice(devs[c]), "cudaSetDevice");
        void* dp = nullptr;
        ck(cudaHostGetDevicePointer(&dp, embd_host_, 0), "cudaHostGetDevicePointer(token_embd)");
        embd_dev_ptr_[c] = static_cast<const uint8_t*>(dp);
    }

    // Load both cards in parallel (mutex protects exception capture)
    std::vector<std::thread> ths;
    std::mutex err_mu;
    std::exception_ptr err;
    for (int c = 0; c < NCARD; ++c) {
        ths.emplace_back([&, c]() {
            try {
                load_card(c, g, max_ctx);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (auto& th : ths) th.join();
    if (err) std::rethrow_exception(err);
}

NcModel::~NcModel() {
    for (int c = 0; c < NCARD; ++c) {
        (void) cudaSetDevice(cards_[c].dev);
        for (void* p : cards_[c].dev_allocs) (void) cudaFree(p);
        if (cards_[c].ecache.d_pool) (void) cudaFree(cards_[c].ecache.d_pool);
        if (cards_[c].ecache.h_pool) (void) cudaFreeHost(cards_[c].ecache.h_pool);
        if (cards_[c].ecache.h_ep_up) (void) cudaFreeHost(cards_[c].ecache.h_ep_up);
        if (cards_[c].ecache.h_ep_dn) (void) cudaFreeHost(cards_[c].ecache.h_ep_dn);
    }
    if (embd_host_) (void) cudaFreeHost(embd_host_);
}

void NcModel::touch_experts(int c, int moe_idx, const int32_t* topk_ids, int k, void* stream_void) {
    if (k <= 0) return;
    NcExpertCache& ec = cards_[c].ecache;
    if (ec.n_vram_slots <= 0 || ec.n_vram_slots >= ec.total_experts) {
        ec.hits.fetch_add((uint64_t) k, std::memory_order_relaxed);
        return;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream_void);

    // Deduplicate routed experts across a decode step (k=10) or prefill batch (k<=320)
    uint8_t seen[NEXP] = {};
    int uniq_ge[NEXP];
    int n_uniq = 0;
    for (int i = 0; i < k; ++i) {
        const int e = topk_ids[i];
        if (e < 0 || e >= NEXP) {
            throw std::runtime_error("nemochonk: invalid routed expert id " + std::to_string(e));
        }
        if (!seen[e]) {
            seen[e] = 1;
            uniq_ge[n_uniq++] = moe_idx * NEXP + e;
        }
    }

    // Mark already-resident experts as pinned (ref=2) so CLOCK won't evict any expert needed in this batch
    int pinned_cnt = 0;
    for (int i = 0; i < n_uniq; ++i) {
        const int ge = uniq_ge[i];
        const int slot = ec.exp_to_slot[(size_t) ge];
        if (slot >= 0) {
            ec.slot_ref[(size_t) slot] = 2;
            pinned_cnt++;
            ec.hits.fetch_add(1, std::memory_order_relaxed);
        }
    }

    for (int i = 0; i < n_uniq; ++i) {
        const int ge = uniq_ge[i];
        if (ec.exp_to_slot[(size_t) ge] >= 0) continue;
        ec.misses.fetch_add(1, std::memory_order_relaxed);
        if (pinned_cnt >= ec.n_vram_slots) {
            // All VRAM slots are already pinned by this batch; remaining experts stream cleanly from mapped host RAM
            continue;
        }

        // CLOCK eviction scan (skip slots with ref == 2)
        int victim = -1;
        for (int scan = 0; scan < ec.n_vram_slots * 2 + n_uniq; ++scan) {
            const int s = ec.clock_hand;
            ec.clock_hand = (ec.clock_hand + 1) % ec.n_vram_slots;
            if (ec.slot_ref[(size_t) s] == 0) {
                victim = s;
                break;
            }
            if (ec.slot_ref[(size_t) s] == 1) {
                ec.slot_ref[(size_t) s] = 0;
            }
        }
        if (victim < 0) continue;

        const int old_ge = ec.slot_to_exp[(size_t) victim];
        if (old_ge >= 0) {
            ec.exp_to_slot[(size_t) old_ge] = -1;
            char* h_dev = ec.h_pool_dev + (size_t) old_ge * EXP_SLOT_BYTES;
            ec.h_ep_up[old_ge] = h_dev;
            ec.h_ep_dn[old_ge] = h_dev + EXP_UP_BYTES;
            ck(cudaMemcpyAsync(ec.d_ep_up_all + old_ge, ec.h_ep_up + old_ge, sizeof(const char*), cudaMemcpyHostToDevice, st), "ecache evict up");
            ck(cudaMemcpyAsync(ec.d_ep_dn_all + old_ge, ec.h_ep_dn + old_ge, sizeof(const char*), cudaMemcpyHostToDevice, st), "ecache evict dn");
        }

        char* d_slot = ec.d_pool + (size_t) victim * EXP_SLOT_BYTES;
        ck(cudaMemcpyAsync(d_slot, ec.h_pool + (size_t) ge * EXP_SLOT_BYTES, EXP_SLOT_BYTES, cudaMemcpyHostToDevice, st), "ecache promote");
        ec.slot_to_exp[(size_t) victim] = ge;
        ec.exp_to_slot[(size_t) ge] = victim;
        ec.slot_ref[(size_t) victim] = 2;
        pinned_cnt++;
        ec.h_ep_up[ge] = d_slot;
        ec.h_ep_dn[ge] = d_slot + EXP_UP_BYTES;
        ck(cudaMemcpyAsync(ec.d_ep_up_all + ge, ec.h_ep_up + ge, sizeof(const char*), cudaMemcpyHostToDevice, st), "ecache link up");
        ck(cudaMemcpyAsync(ec.d_ep_dn_all + ge, ec.h_ep_dn + ge, sizeof(const char*), cudaMemcpyHostToDevice, st), "ecache link dn");
    }

    // Demote ref == 2 back to 1
    for (int i = 0; i < n_uniq; ++i) {
        const int slot = ec.exp_to_slot[(size_t) uniq_ge[i]];
        if (slot >= 0) ec.slot_ref[(size_t) slot] = 1;
    }
}

}  // namespace fnx::nc
