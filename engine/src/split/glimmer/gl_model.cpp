// Muse-Glimmer-1.5-30B (+ DFlash-2) dual-GPU tensor-parallel GGUF loader.
// Shards all large projections cleanly across NCARD GPUs (zero peer-to-peer APIs).
#include "gl_model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fnx::gl {

namespace {

inline void gl_ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("strata-split-glimmer: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

inline size_t align256(size_t x) {
    return (x + 255u) & ~size_t(255u);
}

inline size_t row_bytes_for(uint32_t ggml_type, int n_in) {
    const auto ti = fnx::type_info(ggml_type);
    if (n_in <= 0 || (n_in % ti.block) != 0) {
        throw std::runtime_error("gl_model: n_in=" + std::to_string(n_in) +
                                 " not divisible by block=" + std::to_string(ti.block) +
                                 " for type=" + std::to_string(ggml_type));
    }
    return (size_t) (n_in / ti.block) * (size_t) ti.bytes;
}

// Convert any 1D norm/bias tensor (F32, F16, BF16) to host F32 vector
std::vector<float> tensor_to_f32(const fnx::Tensor& t, int expected_len) {
    const int64_t total = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    if (expected_len > 0 && total != expected_len) {
        throw std::runtime_error("gl_model: tensor " + t.name + " length mismatch: got " +
                                 std::to_string(total) + ", expected " + std::to_string(expected_len));
    }
    std::vector<float> out((size_t) total);
    if (t.type == fnx::T_F32) {
        std::memcpy(out.data(), t.data, (size_t) total * sizeof(float));
    } else if (t.type == fnx::T_F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(t.data);
        for (int64_t i = 0; i < total; ++i) out[(size_t) i] = fp16_to_f32(p[i]);
    } else if (t.type == fnx::T_BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(t.data);
        for (int64_t i = 0; i < total; ++i) out[(size_t) i] = bf16_to_f32(p[i]);
    } else {
        throw std::runtime_error("gl_model: unsupported 1D tensor type " + std::to_string(t.type) +
                                 " for " + t.name);
    }
    return out;
}

// Extract a column slice [col0, col0 + n_cols) of a 2D GGUF tensor [n_in_total, n_out]
// Requires col0 and n_cols to be multiples of the quantization block size.
void copy_col_slice(const fnx::Tensor& t, int col0, int n_cols, std::vector<uint8_t>& dst) {
    const auto ti = fnx::type_info(t.type);
    if ((col0 % ti.block) != 0 || (n_cols % ti.block) != 0) {
        throw std::runtime_error("gl_model: col slice not block-aligned for " + t.name +
                                 " (col0=" + std::to_string(col0) + ", n_cols=" + std::to_string(n_cols) +
                                 ", block=" + std::to_string(ti.block) + ")");
    }
    const size_t src_rb = t.row_bytes();
    const size_t col_off_b = (size_t) (col0 / ti.block) * (size_t) ti.bytes;
    const size_t dst_rb    = (size_t) (n_cols / ti.block) * (size_t) ti.bytes;
    const int64_t nrows    = t.nrows();
    dst.resize((size_t) nrows * dst_rb);
    for (int64_t r = 0; r < nrows; ++r) {
        std::memcpy(dst.data() + (size_t) r * dst_rb,
                    t.data + (size_t) r * src_rb + col_off_b,
                    dst_rb);
    }
}

// The file's tensors in the order load_card uploads them: group l every tensor of layer l, group n_layers the rest.
// The token embedding is not a card's: it is read only where it is the output matrix too.
std::vector<fnx::Stager::Group> stage_groups(const fnx::Gguf& g, int n_layers) {
    std::vector<fnx::Stager::Group> groups((size_t) n_layers + 1);
    const bool tied = !g.find("output.weight");
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) == 1 && n > 0 && l >= 0 && l < n_layers) groups[(size_t) l].names.push_back(kv.first);
        else if (tied || kv.first != "token_embd.weight") groups[(size_t) n_layers].names.push_back(kv.first);
    }
    return groups;
}

struct PoolPlanner {
    size_t offset = 0;
    size_t reserve(size_t bytes) {
        const size_t off = offset;
        offset = align256(offset + bytes);
        return off;
    }
};

}  // namespace

void GlModel::parse_target_arch(const fnx::Gguf& g) {
    arch_ = GlArch{};
    arch_.init_default_sw_pattern();

    if (g.has("general.architecture")) {
        const std::string a = g.s("general.architecture");
        if (a != "muse-glimmer") {
            std::fprintf(stderr, "[glimmer] warning: unexpected GGUF architecture '%s' (expected 'muse-glimmer')\n",
                         a.c_str());
        }
    }
    if (g.has("muse-glimmer.block_count"))
        arch_.n_layers = (int) g.i("muse-glimmer.block_count");
    if (g.has("muse-glimmer.embedding_length"))
        arch_.n_embd = (int) g.i("muse-glimmer.embedding_length");
    if (g.has("muse-glimmer.feed_forward_length"))
        arch_.n_ff = (int) g.i("muse-glimmer.feed_forward_length");
    if (g.has("muse-glimmer.attention.head_count"))
        arch_.n_head = (int) g.i("muse-glimmer.attention.head_count");
    if (g.has("muse-glimmer.attention.head_count_kv"))
        arch_.n_kv = (int) g.i("muse-glimmer.attention.head_count_kv");
    if (g.has("muse-glimmer.attention.key_length"))
        arch_.head_dim = (int) g.i("muse-glimmer.attention.key_length");
    if (g.has("muse-glimmer.attention.sliding_window"))
        arch_.sliding_window = (int) g.i("muse-glimmer.attention.sliding_window");
    if (g.has("muse-glimmer.attention.sliding_window_pattern")) {
        // Scalar period P (default 4): l % P < P - 1 is SWA, else full attention (NoPE).
        try {
            const int period = (int) g.i("muse-glimmer.attention.sliding_window_pattern");
            if (period > 0) {
                arch_.n_sw_layers = 0;
                arch_.n_full_layers = 0;
                for (int l = 0; l < NL; ++l) {
                    const uint8_t sw = (l % period < period - 1) ? 1 : 0;
                    arch_.sw_pattern[l] = sw;
                    if (sw) ++arch_.n_sw_layers; else ++arch_.n_full_layers;
                }
            }
        } catch (...) {
            try {
                auto pat = g.ia("muse-glimmer.attention.sliding_window_pattern");
                if ((int) pat.size() == NL) {
                    arch_.n_sw_layers = 0;
                    arch_.n_full_layers = 0;
                    for (int l = 0; l < NL; ++l) {
                        const uint8_t sw = (pat[l] != 0) ? 1 : 0;
                        arch_.sw_pattern[l] = sw;
                        if (sw) ++arch_.n_sw_layers; else ++arch_.n_full_layers;
                    }
                }
            } catch (...) {}
        }
    }
    if (g.has("muse-glimmer.attention.layer_norm_rms_epsilon"))
        arch_.rms_eps = (float) g.num("muse-glimmer.attention.layer_norm_rms_epsilon");
    if (g.has("muse-glimmer.rope.freq_base"))
        arch_.rope_base = (float) g.num("muse-glimmer.rope.freq_base");
    if (g.has("muse-glimmer.logit_scale"))
        arch_.logit_scale = (float) g.num("muse-glimmer.logit_scale");
    if (g.has("muse-glimmer.final_logit_softcapping"))
        arch_.logit_softcap = (float) g.num("muse-glimmer.final_logit_softcapping");
    if (g.has("tokenizer.ggml.bos_token_id"))
        arch_.bos_id = (int) g.i("tokenizer.ggml.bos_token_id");
    if (g.has("tokenizer.ggml.eos_token_id"))
        arch_.eos_id = (int) g.i("tokenizer.ggml.eos_token_id");
    if (g.has("tokenizer.ggml.eot_token_id"))
        arch_.eot_id = (int) g.i("tokenizer.ggml.eot_token_id");

    // Check vocab_size from output.weight (or tied token_embd.weight)
    const auto& t_out = g.find("output.weight") ? g.t("output.weight") : g.t("token_embd.weight");
    arch_.vocab_size = (int) t_out.nrows();

    if (arch_.n_layers != NL || arch_.n_embd != N || arch_.n_ff != FF ||
        arch_.n_head != N_HEAD || arch_.n_kv != N_KV || arch_.head_dim != HD ||
        arch_.vocab_size != VOCAB) {
        throw std::runtime_error(
            "gl_model: geometry mismatch: expected Muse-Glimmer-1.5-30B (NL=52, N=6656, FF=19968, H=32, KV=2, HD=128, V=202048), got (" +
            std::to_string(arch_.n_layers) + "," + std::to_string(arch_.n_embd) + "," +
            std::to_string(arch_.n_ff) + "," + std::to_string(arch_.n_head) + "," +
            std::to_string(arch_.n_kv) + "," + std::to_string(arch_.head_dim) + "," +
            std::to_string(arch_.vocab_size) + ")");
    }
}

void GlModel::parse_dflash_arch(const fnx::Gguf& g) {
    df_arch_ = DfArch{};
    df_arch_.enabled = true;
    if (g.has("dflash.block_count"))             df_arch_.n_layers       = (int) g.i("dflash.block_count");
    if (g.has("dflash.embedding_length"))        df_arch_.n_embd         = (int) g.i("dflash.embedding_length");
    if (g.has("dflash.feed_forward_length"))     df_arch_.n_ff           = (int) g.i("dflash.feed_forward_length");
    if (g.has("dflash.attention.head_count"))    df_arch_.n_head         = (int) g.i("dflash.attention.head_count");
    if (g.has("dflash.attention.head_count_kv")) df_arch_.n_kv           = (int) g.i("dflash.attention.head_count_kv");
    if (g.has("dflash.attention.key_length"))    df_arch_.head_dim       = (int) g.i("dflash.attention.key_length");
    if (g.has("dflash.attention.sliding_window"))df_arch_.sliding_window = (int) g.i("dflash.attention.sliding_window");
    if (g.has("dflash.block_size"))              df_arch_.block_size     = (int) g.i("dflash.block_size");
    if (g.has("dflash.selector_rank"))           df_arch_.selector_rank  = (int) g.i("dflash.selector_rank");
    if (g.has("dflash.output_ids")) {
        std::vector<uint8_t> seen_id(VOCAB, 0);
        for (int64_t id : g.ia("dflash.output_ids")) {
            if (id < 0 || id >= VOCAB) throw std::runtime_error("gl_model: dflash.output_ids holds no token " + std::to_string(id));
            if (seen_id[(size_t) id]) throw std::runtime_error("gl_model: dflash.output_ids contains duplicate token " + std::to_string(id));
            seen_id[(size_t) id] = 1;
            df_arch_.head_ids.push_back((int32_t) id);
        }
        if (df_arch_.head_ids.size() > (size_t) VOCAB || df_arch_.head_ids.size() % (NCARD * 256) || df_arch_.head_ids.empty() || !g.find("output.weight") ||
            g.t("output.weight").nrows() != (int64_t) df_arch_.head_ids.size()) {
            throw std::runtime_error("gl_model: dflash.output_ids must name a token for each row of the drafter's output.weight, a multiple of " +
                                     std::to_string(NCARD * 256));
        }
    }
    if (g.has("dflash.selector_top_k"))          df_arch_.selector_topk  = (int) g.i("dflash.selector_top_k");
    if (g.has("dflash.attention.layer_norm_rms_epsilon"))
        df_arch_.rms_eps = (float) g.num("dflash.attention.layer_norm_rms_epsilon");
    if (g.has("dflash.rope.freq_base"))
        df_arch_.rope_base = (float) g.num("dflash.rope.freq_base");
    if (g.has("dflash.logit_scale"))
        df_arch_.logit_scale = (float) g.num("dflash.logit_scale");
    if (df_arch_.logit_scale == 0.0f) df_arch_.logit_scale = 1.0f;   // 0 means not set, as in llama.cpp
    if (g.has("dflash.final_logit_softcapping"))
        df_arch_.logit_softcap = (float) g.num("dflash.final_logit_softcapping");
    if (g.has("tokenizer.ggml.mask_token_id"))
        df_arch_.mask_id = (int) g.i("tokenizer.ggml.mask_token_id");
    if (df_arch_.mask_id < 0 || df_arch_.mask_id >= VOCAB) {
        throw std::runtime_error("gl_model: invalid DFlash-2 mask_id=" + std::to_string(df_arch_.mask_id));
    }
    if (g.has("dflash.target_layers")) {
        auto tl = g.ia("dflash.target_layers");
        if (tl.size() != DF_N_TAPS) {
            throw std::runtime_error("gl_model: dflash.target_layers must have 5 entries");
        }
        for (int i = 0; i < DF_N_TAPS; ++i) {
            if (tl[i] < 1 || tl[i] > NL) {
                throw std::runtime_error("gl_model: dflash.target_layers[" + std::to_string(i) +
                                         "]=" + std::to_string(tl[i]) + " out of [1, " + std::to_string(NL) + "]");
            }
            df_arch_.target_layers[i] = (int) tl[i];
        }
    }

    if (df_arch_.n_layers != DF_NL || df_arch_.n_embd != DF_N || df_arch_.n_ff != DF_FF ||
        df_arch_.n_head != DF_N_HEAD || df_arch_.n_kv != DF_N_KV || df_arch_.head_dim != DF_HD ||
        df_arch_.block_size != DF_BLOCK_SIZE || df_arch_.selector_rank != DF_SEL_RANK ||
        df_arch_.selector_topk != DF_SEL_TOPK) {
        throw std::runtime_error("gl_model: DFlash-2 geometry mismatch with Muse-Glimmer-1.5-30B-assistant");
    }
}

void GlModel::load_card(int c, const fnx::Gguf& g, fnx::Stager& stage, const fnx::Gguf* df_g, fnx::Stager* df_stage) {
    GlCardW& cw = cards_[c];
    gl_ck(cudaSetDevice(cw.dev), "cudaSetDevice");

    // Pass 1: compute total contiguous VRAM pool size for this card
    PoolPlanner plan;

    struct VecJob {
        float** dst_ptr;
        size_t  off;
        const fnx::Tensor* src;
        int len;
        fnx::Stager* stage;   // who reads src, and in which group
        int group;
    };
    struct RawJob {
        float** dst_ptr;
        size_t  off;
        std::vector<float> host_data;
    };
    struct I32Job {
        int32_t** dst_ptr;
        size_t    off;
        std::vector<int32_t> host_data;
    };
    struct MatJob {
        GlMatrix* dst;
        size_t    off;
        const fnx::Tensor* src;
        int mode; // 0 = full, 1 = row-slice, 2 = col-slice
        int start;
        int count;
        int n_in;
        int n_out;
        fnx::Stager* stage;
        int group;
    };
    fnx::Stager* job_stage = &stage;
    int job_group = 0;
    std::vector<VecJob> vjobs;
    std::vector<RawJob> rjobs;
    std::vector<I32Job> ijobs;
    std::vector<MatJob> mjobs;
    vjobs.reserve(NL * 6 + 64);
    mjobs.reserve(NL * 8 + 64);

    auto add_vec = [&](float*& ptr, const fnx::Tensor& t, int len) {
        const size_t off = plan.reserve((size_t) len * sizeof(float));
        vjobs.push_back(VecJob{&ptr, off, &t, len, job_stage, job_group});
    };
    auto add_vec_raw = [&](float*& ptr, std::vector<float> v) {
        const size_t off = plan.reserve(v.size() * sizeof(float));
        rjobs.push_back(RawJob{&ptr, off, std::move(v)});
    };
    auto add_i32_vec = [&](int32_t*& ptr, std::vector<int32_t> v) {
        const size_t off = plan.reserve(v.size() * sizeof(int32_t));
        ijobs.push_back(I32Job{&ptr, off, std::move(v)});
    };
    auto validate_mat = [](const fnx::Tensor& t) {
        if (!is_supported_mat_type(t.type)) {
            throw std::runtime_error("gl_model: unsupported matrix ggml_type=" + std::to_string(t.type) + " for " + t.name);
        }
    };
    auto add_mat_full = [&](GlMatrix& dst, const fnx::Tensor& t, int n_in, int n_out) {
        validate_mat(t);
        if ((int) t.ne[0] != n_in || (int) t.nrows() != n_out) {
            throw std::runtime_error("gl_model: bad full matrix shape for " + t.name);
        }
        const size_t bytes = (size_t) n_out * row_bytes_for(t.type, n_in);
        const size_t off = plan.reserve(bytes);
        dst.ggml_type = t.type; dst.n_in = n_in; dst.n_out = n_out; dst.bytes = bytes;
        mjobs.push_back(MatJob{&dst, off, &t, 0, 0, n_out, n_in, n_out, job_stage, job_group});
    };
    auto add_mat_rows = [&](GlMatrix& dst, const fnx::Tensor& t, int row0, int n_rows, int n_in) {
        validate_mat(t);
        if ((int) t.ne[0] != n_in || row0 + n_rows > (int) t.nrows()) {
            throw std::runtime_error("gl_model: bad row-sharded shape for " + t.name);
        }
        const size_t bytes = (size_t) n_rows * row_bytes_for(t.type, n_in);
        const size_t off = plan.reserve(bytes);
        dst.ggml_type = t.type; dst.n_in = n_in; dst.n_out = n_rows; dst.bytes = bytes;
        mjobs.push_back(MatJob{&dst, off, &t, 1, row0, n_rows, n_in, n_rows, job_stage, job_group});
    };
    auto add_mat_cols = [&](GlMatrix& dst, const fnx::Tensor& t, int col0, int n_cols, int n_out) {
        validate_mat(t);
        if ((int) t.nrows() != n_out || col0 + n_cols > (int) t.ne[0]) {
            throw std::runtime_error("gl_model: bad col-sharded shape for " + t.name);
        }
        const size_t bytes = (size_t) n_out * row_bytes_for(t.type, n_cols);
        const size_t off = plan.reserve(bytes);
        dst.ggml_type = t.type; dst.n_in = n_cols; dst.n_out = n_out; dst.bytes = bytes;
        mjobs.push_back(MatJob{&dst, off, &t, 2, col0, n_cols, n_cols, n_out, job_stage, job_group});
    };

    // Target 52 layers
    const int kv_row0 = kv_head_start(c) * HD;
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        GlLayerW& lw = cw.layers[l];
        job_group = l;
        add_vec(lw.attn_norm,      g.t(p + "attn_norm.weight"),           N);
        add_vec(lw.post_attn_norm, g.t(p + "post_attention_norm.weight"), N);
        add_vec(lw.ffn_norm,       g.t(p + "ffn_norm.weight"),            N);
        add_vec(lw.post_ffw_norm,  g.t(p + "post_ffw_norm.weight"),       N);
        add_vec(lw.q_norm,         g.t(p + "attn_q_norm.weight"),         HD);
        add_vec(lw.k_norm,         g.t(p + "attn_k_norm.weight"),         HD);

        add_mat_rows(lw.wq,    g.t(p + "attn_q.weight"),    c * Q_DIM_CARD, Q_DIM_CARD, N);
        add_mat_rows(lw.wgate, g.t(p + "attn_gate.weight"), c * Q_DIM_CARD, Q_DIM_CARD, N);
        add_mat_rows(lw.wk,    g.t(p + "attn_k.weight"),    kv_row0,        KV_DIM_CARD, N);
        add_mat_rows(lw.wv,    g.t(p + "attn_v.weight"),    kv_row0,        KV_DIM_CARD, N);
        add_mat_cols(lw.wo,        g.t(p + "attn_output.weight"), c * Q_DIM_CARD, Q_DIM_CARD, N);
        add_mat_rows(lw.wffn_gate, g.t(p + "ffn_gate.weight"),    c * FF_CARD,    FF_CARD,    N);
        add_mat_rows(lw.wffn_up,   g.t(p + "ffn_up.weight"),      c * FF_CARD,    FF_CARD,    N);
        add_mat_cols(lw.wffn_down, g.t(p + "ffn_down.weight"),    c * FF_CARD,    FF_CARD,    N);
    }

    job_group = NL;
    add_vec(cw.output_norm, g.t("output_norm.weight"), N);
    const auto& t_out_w = g.find("output.weight") ? g.t("output.weight") : g.t("token_embd.weight");
    add_mat_rows(cw.output_weight, t_out_w, c * VOCAB_CARD, VOCAB_CARD, N);

    // Optional DFlash-2 drafter weights
    size_t sel_pred_off = 0, sel_succ_off = 0;
    const fnx::Tensor* t_sel_pred = nullptr;
    const fnx::Tensor* t_sel_succ = nullptr;
    if (df_g && df_arch_.enabled) {
        job_stage = df_stage;
        job_group = DF_NL;
        add_mat_cols(cw.df_fc, df_g->t("fc.weight"), c * DF_TAP_CARD, DF_TAP_CARD, DF_N);
        add_vec(cw.df_enc_norm,    df_g->t("enc.output_norm.weight"), DF_N);
        add_vec(cw.df_output_norm, df_g->t("output_norm.weight"),     DF_N);

        // A drafter file may bring its own copy of the target's output matrix, in fewer bits.
        // It may leave out rare tokens, which are then never drafted by the drafter: dflash.output_ids names the token of each row.
        if (df_g->find("output.weight")) {
            const auto& ids  = df_arch_.head_ids;
            const int   rows = ids.empty() ? VOCAB_CARD : (int) ids.size() / NCARD;
            add_mat_rows(cw.df_head, df_g->t("output.weight"), c * rows, rows, DF_N);
            if (!ids.empty()) {
                add_i32_vec(cw.df_head_ids, std::vector<int32_t>(ids.begin() + (ptrdiff_t) c * rows,
                                                                 ids.begin() + (ptrdiff_t) (c + 1) * rows));
                if (c == 0) add_i32_vec(cw.df_head_ids_all, ids);
            }
        }

        // Pre-dequantize target mask_id embedding
        std::vector<float> mask_emb(DF_N);
        const fnx::Tensor& t_emb = g.t("token_embd.weight");   // tok_embd_raw_ is still being filled
        dequant_row_generic(t_emb.type, t_emb.data + (size_t) df_arch_.mask_id * t_emb.row_bytes(), mask_emb.data(), DF_N);
        add_vec_raw(cw.df_mask_emb, std::move(mask_emb));

        for (int l = 0; l < DF_NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            DfLayerW& dl = cw.df_layers[l];
            job_group = l;
            add_vec(dl.attn_norm,      df_g->t(p + "attn_norm.weight"),   DF_N);
            add_vec(dl.ffn_norm,       df_g->t(p + "ffn_norm.weight"),    DF_N);
            add_vec(dl.q_norm,         df_g->t(p + "attn_q_norm.weight"), DF_HD);
            add_vec(dl.k_norm,         df_g->t(p + "attn_k_norm.weight"), DF_HD);
            add_vec(dl.attn_conv_base, df_g->t(p + "attn_conv_base"),     DF_N * 4);
            add_vec(dl.ffn_conv_base,  df_g->t(p + "ffn_conv_base"),      DF_N * 4);

            add_mat_full(dl.attn_conv_proj, df_g->t(p + "attn_conv_proj.weight"), DF_N, DF_CONV_PROJ);
            add_mat_full(dl.ffn_conv_proj,  df_g->t(p + "ffn_conv_proj.weight"),  DF_N, DF_CONV_PROJ);

            add_mat_rows(dl.wq,        df_g->t(p + "attn_q.weight"),      c * DF_Q_DIM_CARD,  DF_Q_DIM_CARD,  DF_N);
            add_mat_rows(dl.wk,        df_g->t(p + "attn_k.weight"),      c * DF_KV_DIM_CARD, DF_KV_DIM_CARD, DF_N);
            add_mat_rows(dl.wv,        df_g->t(p + "attn_v.weight"),      c * DF_KV_DIM_CARD, DF_KV_DIM_CARD, DF_N);
            add_mat_cols(dl.wo,        df_g->t(p + "attn_output.weight"), c * DF_Q_DIM_CARD,  DF_Q_DIM_CARD,  DF_N);
            add_mat_rows(dl.wffn_gate, df_g->t(p + "ffn_gate.weight"),    c * DF_FF_CARD,     DF_FF_CARD,     DF_N);
            add_mat_rows(dl.wffn_up,   df_g->t(p + "ffn_up.weight"),      c * DF_FF_CARD,     DF_FF_CARD,     DF_N);
            add_mat_cols(dl.wffn_down, df_g->t(p + "ffn_down.weight"),    c * DF_FF_CARD,     DF_FF_CARD,     DF_N);
        }

        job_group = DF_NL;
        if (c == 0) {
            add_mat_full(cw.df_sel_hidden, df_g->t("selector_hidden.weight"), DF_N, DF_SEL_RANK);
            t_sel_pred = &df_g->t("selector_predecessor.weight");
            t_sel_succ = &df_g->t("selector_successor.weight");
            for (const fnx::Tensor* t : {t_sel_pred, t_sel_succ}) {
                if (!is_supported_dequant_type(t->type)) {
                    throw std::runtime_error("gl_model: unsupported DFlash-2 selector ggml_type=" +
                                             std::to_string(t->type) + " for " + t->name);
                }
                if ((int) t->ne[0] != DF_SEL_RANK || (int) t->nrows() != VOCAB) {
                    throw std::runtime_error("gl_model: bad DFlash-2 selector shape for " + t->name);
                }
            }
            const size_t sel_bytes = (size_t) VOCAB * DF_SEL_RANK * sizeof(uint16_t);
            sel_pred_off = plan.reserve(sel_bytes);
            sel_succ_off = plan.reserve(sel_bytes);
        }
    }

    // Pass 2: single VRAM allocation & upload
    cw.vram_pool_bytes = plan.offset;
    gl_ck(cudaMalloc(&cw.vram_pool, cw.vram_pool_bytes), "cudaMalloc(vram_pool)");
    char* base = static_cast<char*>(cw.vram_pool);

    for (const auto& rj : rjobs) {
        float* dptr = reinterpret_cast<float*>(base + rj.off);
        *rj.dst_ptr = dptr;
        gl_ck(cudaMemcpy(dptr, rj.host_data.data(), rj.host_data.size() * sizeof(float),
                         cudaMemcpyHostToDevice), "cudaMemcpy(raw)");
    }
    for (const auto& ij : ijobs) {
        int32_t* dptr = reinterpret_cast<int32_t*>(base + ij.off);
        *ij.dst_ptr = dptr;
        gl_ck(cudaMemcpy(dptr, ij.host_data.data(), ij.host_data.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice), "cudaMemcpy(i32)");
    }

    for (const auto& mj : mjobs) {
        mj.dst->d_ptr = base + mj.off;
        matrices_[c].push_back(mj.dst);
    }
    std::vector<uint8_t> scratch;
    auto upload_group = [&](fnx::Stager& st, int group) {
        for (const auto& vj : vjobs) {
            if (vj.stage != &st || vj.group != group) continue;
            const std::vector<float> v = tensor_to_f32(st.t(group, vj.src->name), vj.len);
            *vj.dst_ptr = reinterpret_cast<float*>(base + vj.off);
            gl_ck(cudaMemcpy(*vj.dst_ptr, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(vec)");
        }
        for (const auto& mj : mjobs) {
            if (mj.stage != &st || mj.group != group) continue;
            const fnx::Tensor& src = st.t(group, mj.src->name);
            const uint8_t* from = src.data;   // whole rows go up straight from the read buffer
            if (mj.mode == 1) {
                from += (size_t) mj.start * src.row_bytes();
            } else if (mj.mode == 2) {
                copy_col_slice(src, mj.start, mj.count, scratch);
                from = scratch.data();
            }
            gl_ck(cudaMemcpy(mj.dst->d_ptr, from, mj.dst->bytes, cudaMemcpyHostToDevice), "cudaMemcpy(mat)");
        }
    };
    for (int group = 0; group <= NL; ++group) {
        upload_group(stage, group);
        stage.done(group);
    }
    if (df_stage) {
        for (int group = 0; group < DF_NL; ++group) {
            upload_group(*df_stage, group);
            df_stage->done(group);
        }
        upload_group(*df_stage, DF_NL);
        if (c == 0) {
            cw.df_sel_pred = reinterpret_cast<uint16_t*>(base + sel_pred_off);
            cw.df_sel_succ = reinterpret_cast<uint16_t*>(base + sel_succ_off);
            // The selector kernel reads BF16; a fully quantized drafter (Q4_0) stores these tables quantized.
            std::vector<uint16_t> host((size_t) VOCAB * DF_SEL_RANK);
            auto upload = [&](uint16_t* dst, const fnx::Tensor& t, const char* what) {
                const size_t rb = t.row_bytes();
                for (int r = 0; r < VOCAB; ++r)
                    dequant_row_bf16(t.type, t.data + (size_t) r * rb, host.data() + (size_t) r * DF_SEL_RANK, DF_SEL_RANK);
                gl_ck(cudaMemcpy(dst, host.data(), host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), what);
            };
            upload(cw.df_sel_pred, df_stage->t(DF_NL, t_sel_pred->name), "cudaMemcpy(df_sel_pred)");
            upload(cw.df_sel_succ, df_stage->t(DF_NL, t_sel_succ->name), "cudaMemcpy(df_sel_succ)");
        }
        df_stage->done(DF_NL);
    }

    std::fprintf(stderr, "[glimmer] card %d (dev %d): loaded %.2f GiB static weights%s\n",
                 c, cw.dev, (double) cw.vram_pool_bytes / (1024.0 * 1024.0 * 1024.0),
                 (df_g && df_arch_.enabled) ? " (+DFlash-2)" : "");
}

GlModel::GlModel(const std::string& gguf_path, const int devs[NCARD],
                 const std::string& dflash_gguf_path) {
    fnx::Gguf g(gguf_path, false, /*keep_types=*/true);
    parse_target_arch(g);

    const auto& t_emb = g.t("token_embd.weight");
    tok_embd_type_      = t_emb.type;
    if (!is_supported_dequant_type(tok_embd_type_)) {
        throw std::runtime_error("gl_model: unsupported token_embd.weight ggml_type=" + std::to_string(tok_embd_type_));
    }
    tok_embd_row_bytes_ = t_emb.row_bytes();

    std::unique_ptr<fnx::Gguf> df_g;
    if (!dflash_gguf_path.empty()) {
        df_g = std::make_unique<fnx::Gguf>(dflash_gguf_path, false, /*keep_types=*/true);
        parse_dflash_arch(*df_g);
    }

    for (int c = 0; c < NCARD; ++c) cards_[c].dev = devs[c];

    // Both cards at once, and the token embedding's copy in host RAM (~755 MiB for Q4_K) for fast CPU lookup.
    // Everything is read past the page cache in large pieces: through the mapping a cold model came at 1.4 GB/s from an SSD that gives 7.
    fnx::Stager stage(g, stage_groups(g, NL), NCARD);
    std::unique_ptr<fnx::Stager> df_stage;
    if (df_g) df_stage = std::make_unique<fnx::Stager>(*df_g, stage_groups(*df_g, DF_NL), NCARD);
    fnx::Stager emb_stage(g, {{{t_emb.name}}}, 1);

    std::vector<std::thread> threads;
    std::exception_ptr eptr;
    std::mutex emtx;
    auto start = [&](auto work) {
        threads.emplace_back([&, work]() {
            try {
                work();
            } catch (const std::exception& e) {
                {
                    std::lock_guard<std::mutex> lk(emtx);
                    if (!eptr) eptr = std::current_exception();
                }
                for (fnx::Stager* st : {&stage, df_stage.get(), &emb_stage})
                    if (st) st->abort(e.what());   // the others wait on groups no one gives back
            }
        });
    };
    for (int c = 0; c < NCARD; ++c) start([&, c] { load_card(c, g, stage, df_g.get(), df_stage.get()); });
    start([&] {
        const uint8_t* rows = emb_stage.t(0, t_emb.name).data;
        tok_embd_raw_.assign(rows, rows + t_emb.nbytes);
    });
    for (auto& th : threads) th.join();
    if (eptr) {
        for (int c = 0; c < NCARD; ++c) {
            if (cards_[c].vram_pool) {
                cudaSetDevice(cards_[c].dev);
                cudaFree(cards_[c].vram_pool);
                cards_[c].vram_pool = nullptr;
            }
        }
        std::rethrow_exception(eptr);
    }
}

GlModel::~GlModel() {
    for (int c = 0; c < NCARD; ++c) {
        if (cards_[c].vram_pool) {
            cudaSetDevice(cards_[c].dev);
            cudaFree(cards_[c].vram_pool);
            cards_[c].vram_pool = nullptr;
        }
    }
}

void GlModel::lookup_embeddings(const int* token_ids, int B, float* dst, bool normalized) const {
    for (int b = 0; b < B; ++b) {
        int id = token_ids[b];
        if (id < 0 || id >= arch_.vocab_size) id = 0;
        const uint8_t* row = tok_embd_raw_.data() + (size_t) id * tok_embd_row_bytes_;
        float* out = dst + (size_t) b * N;
        dequant_row_generic(tok_embd_type_, row, out, N);
        // The target graph applies a weightless RMSNorm to its input embeddings; the DFlash-2 graph reads the rows as stored.
        if (normalized) apply_rms_norm_unit(out, N, arch_.rms_eps);
    }
}

bool GlModel::gather_q8_embeddings(const int* token_ids, int B, uint8_t* dst) const {
    if (tok_embd_type_ != 8) return false;
    for (int b = 0; b < B; ++b) {
        const int id = token_ids[b] < 0 || token_ids[b] >= arch_.vocab_size ? 0 : token_ids[b];
        std::memcpy(dst + (size_t) b * tok_embd_row_bytes_, tok_embd_raw_.data() + (size_t) id * tok_embd_row_bytes_, tok_embd_row_bytes_);
    }
    return true;
}

}  // namespace fnx::gl
