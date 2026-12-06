// loop_adapter.hpp - Open-Channel v4 Pure-Recurrence Loop Adapter (sliderforthewin/Looped-Qwen4-35B-A3B,
// format mlx_serve_looped_qwen4_exp_v1, 0-LoRA, 36 tensors, 22.8 MiB) for strata-split (FNX_QWEN4_35B).
//
// Exact forward contract (verified against jasontitus/loopedqwen-next src/looped_qwen_next/loop_math.py
// and docs/SUSHI_QWEN4_35B.md):
//   - Core layers: [core_start, core_end) = [12, 28) (16 layers = 4 x [3 GDN + 1 QSA]).
//   - GroupedRMSNorm per stream h in [0..HC-1]:
//       norm(x_h) = x_h * rsqrt(mean(x_h^2) + eps) * (1 + w_h)    (eps = 1e-6)
//   - Pass 0 runs L0..11, flushes HcPending -> anchor = R, runs L12..27, flushes HcPending -> m_prev = R.
//   - Extra pass p in 1..T-1:
//     1) Before L12 (HCWorkspaceEntry):
//          na = norm_a(anchor), ns = norm_s(m_prev)
//          s_hat = (s_hat_mode == "rms_match") ? rms_match(ns, anchor) : ns * rms(anchor)
//          cat = concat([ns, na])   // [T, 2*D] = [T, 16384]  (ns FIRST, na SECOND)
//          delta = (cat @ entry_a_t) @ entry_b_t              // pure linear, no activation
//          if (delta_rms_match) delta = rms_match(delta, anchor)
//          R = anchor + gs_eff * (s_hat - anchor) + gm_eff * delta
//     2) Before each mixer layer lid in {15, 19, 23, 27} (HCCrossPassMixer, mixer_source == "core_exit"):
//          flush HcPending -> x = R
//          u = norm_lid(m_prev)
//          delta = (u @ mix_a_t) @ mix_b_t                    // pure linear, no activation
//          if (delta_rms_match) delta = rms_match(delta, x)
//          R = one_plus_dkappa_eff * x + gamma_eff * delta
//     3) After L27: flush HcPending -> m_prev = R.
//   - Coda L28..39 runs once after the final pass.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef FNX_LOOP_HOST_ONLY
#include <cuda_runtime.h>
#endif

namespace fnx {

struct LoopAdapterConfig {
    int core_start = 12;
    int core_end = 28;
    int hc = 4;
    int hidden = 2048;
    int rank = 128;
    int max_trained_passes = 3;
    std::vector<int> mixer_layers = {15, 19, 23, 27};
    bool s_hat_rms_match = true;     // true: rms_match(ns, anchor); false: ns * rms(anchor)
    bool delta_rms_match = true;     // Open-Channel v4 per-stream RMS match on low-rank delta
    bool sushi_compat = true;        // true: gm / gamma / one_plus_dkappa already have tanh folded
    float eps = 1e-6f;

    int D() const { return hc * hidden; }
    int core_len() const { return core_end - core_start; }
    int mixer_slot(int layer) const {
        for (int i = 0; i < (int) mixer_layers.size(); ++i)
            if (mixer_layers[(size_t) i] == layer) return i;
        return -1;
    }
};

struct LoopAdapterHost {
    LoopAdapterConfig cfg;
    int loaded_extra_passes = 0;   // number of pass.{p} sets present (1..loaded_extra_passes)

    // Entry weights (shared across passes)
    std::vector<float> norm_a_w;         // [D] F32
    std::vector<float> norm_s_w;         // [D] F32
    std::vector<uint16_t> entry_a_t;     // [2*D, rank] BF16 (row-major: in x rank)
    std::vector<uint16_t> entry_b_t;     // [rank, D]   BF16 (row-major: rank x out)

    // Per-extra-pass entry gates (indexed by p-1, size = loaded_extra_passes)
    // Always stored with tanh already applied (gs_eff = tanh(gs), gm_eff = tanh(gm) if delta_rms_match)
    std::vector<std::vector<float>> gs_eff;   // [p-1][D]
    std::vector<std::vector<float>> gm_eff;   // [p-1][D]

    // Per-mixer-layer weights (indexed by m in 0..mixer_layers.size()-1)
    struct MixerW {
        std::vector<float> norm_w;       // [D] F32
        std::vector<uint16_t> mix_a_t;   // [D, rank] BF16
        std::vector<uint16_t> mix_b_t;   // [rank, D] BF16
        std::vector<std::vector<float>> gamma_eff;            // [p-1][D]
        std::vector<std::vector<float>> one_plus_dkappa_eff;  // [p-1][D]
    };
    std::vector<MixerW> mixers;

    static inline float bf16_to_f32(uint16_t h) {
        uint32_t u = (uint32_t) h << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    }

    static inline uint16_t f32_to_bf16(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof u);
        // round-to-nearest-even
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t) (u >> 16);
    }

    bool load(const std::string& safetensors_path, std::string& err);
};

// ---- Minimal JSON + Safetensors header parser (header-only, usable in host tests & GPU engine) ----
namespace loop_detail {

struct STInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t a = 0, b = 0;
};

struct MiniJson {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    explicit MiniJson(const std::string& t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
    bool lit(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    std::string str() {
        std::string r;
        ws();
        if (i >= s.size() || s[i] != '"') { ok = false; return r; }
        ++i;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            r += s[i++];
        }
        if (i >= s.size()) { ok = false; return r; }
        ++i;
        return r;
    }
    double num() {
        ws();
        char* e = nullptr;
        const double v = std::strtod(s.c_str() + i, &e);
        if (e == s.c_str() + i) ok = false;
        i = (size_t) (e - s.c_str());
        return v;
    }
    bool boolean(bool& out) {
        ws();
        if (s.compare(i, 4, "true") == 0) { i += 4; out = true; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; out = false; return true; }
        return false;
    }
    void skip() {
        ws();
        if (i >= s.size()) { ok = false; return; }
        if (s[i] == '"') { str(); return; }
        if (s[i] == '{' || s[i] == '[') {
            const char open = s[i], close = open == '{' ? '}' : ']';
            ++i;
            if (lit(close)) return;
            do {
                if (open == '{') { str(); lit(':'); }
                skip();
            } while (ok && lit(','));
            lit(close);
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }
};

inline bool parse_safetensors_header(std::ifstream& f, std::map<std::string, STInfo>& out, uint64_t& data_start, std::string& err) {
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) { err = "loop_adapter: invalid safetensors header length"; return false; }
    std::string h(n, '\0');
    f.read(&h[0], (std::streamsize) n);
    if (!f) { err = "loop_adapter: truncated safetensors header"; return false; }
    data_start = 8 + n;
    MiniJson j(h);
    if (!j.lit('{')) { err = "loop_adapter: header is not a JSON object"; return false; }
    if (j.lit('}')) return true;
    do {
        const std::string name = j.str();
        j.lit(':');
        if (name == "__metadata__") { j.skip(); continue; }
        STInfo t;
        j.lit('{');
        do {
            const std::string k = j.str();
            j.lit(':');
            if (k == "dtype") t.dtype = j.str();
            else if (k == "shape") {
                j.lit('[');
                if (!j.lit(']')) do { t.shape.push_back((int64_t) j.num()); } while (j.ok && j.lit(','));
                j.lit(']');
            } else if (k == "data_offsets") {
                j.lit('[');
                t.a = (uint64_t) j.num(); j.lit(','); t.b = (uint64_t) j.num();
                j.lit(']');
            } else {
                j.skip();
            }
        } while (j.ok && j.lit(','));
        j.lit('}');
        out[name] = std::move(t);
    } while (j.ok && j.lit(','));
    if (!j.ok) { err = "loop_adapter: safetensors header parse error"; return false; }
    return true;
}

inline void parse_sidecar_json(const std::string& json_path, LoopAdapterConfig& cfg) {
    std::ifstream jf(json_path);
    if (!jf) return;
    std::string txt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    MiniJson j(txt);
    if (!j.lit('{')) return;
    if (j.lit('}')) return;
    do {
        const std::string k = j.str();
        j.lit(':');
        bool bv = false;
        if (k == "core_start") cfg.core_start = (int) j.num();
        else if (k == "core_end") cfg.core_end = (int) j.num();
        else if (k == "hc_count") cfg.hc = (int) j.num();
        else if (k == "hidden_size") cfg.hidden = (int) j.num();
        else if (k == "max_trained_passes" || k == "num_passes") {
            const int v = (int) j.num();
            if (v > 0) cfg.max_trained_passes = v;
        } else if (k == "s_hat_mode") {
            cfg.s_hat_rms_match = (j.str() != "mul_ref_rms");
        } else if (k == "delta_rms_match" && j.boolean(bv)) {
            cfg.delta_rms_match = bv;
        } else if (k == "sushi_compat" && j.boolean(bv)) {
            cfg.sushi_compat = bv;
        } else if (k == "mixer_layers") {
            cfg.mixer_layers.clear();
            j.lit('[');
            if (!j.lit(']')) do { cfg.mixer_layers.push_back((int) j.num()); } while (j.ok && j.lit(','));
            j.lit(']');
        } else {
            j.skip();
        }
    } while (j.ok && j.lit(','));
}

inline bool read_f32(std::ifstream& f, uint64_t data_start, const STInfo& info, size_t expected_elems,
                     std::vector<float>& out, std::string& err, const std::string& name) {
    out.resize(expected_elems);
    f.seekg((std::streamoff) (data_start + info.a), std::ios::beg);
    if (info.dtype == "F32") {
        if (info.b - info.a != expected_elems * 4) { err = "loop_adapter: size mismatch for " + name; return false; }
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (expected_elems * 4));
    } else if (info.dtype == "BF16") {
        if (info.b - info.a != expected_elems * 2) { err = "loop_adapter: size mismatch for " + name; return false; }
        std::vector<uint16_t> tmp(expected_elems);
        f.read(reinterpret_cast<char*>(tmp.data()), (std::streamsize) (expected_elems * 2));
        for (size_t i = 0; i < expected_elems; ++i) out[i] = LoopAdapterHost::bf16_to_f32(tmp[i]);
    } else {
        err = "loop_adapter: unsupported dtype " + info.dtype + " for " + name;
        return false;
    }
    if (!f) { err = "loop_adapter: read error for " + name; return false; }
    return true;
}

inline bool read_bf16(std::ifstream& f, uint64_t data_start, const STInfo& info, size_t expected_elems,
                      std::vector<uint16_t>& out, std::string& err, const std::string& name) {
    out.resize(expected_elems);
    f.seekg((std::streamoff) (data_start + info.a), std::ios::beg);
    if (info.dtype == "BF16") {
        if (info.b - info.a != expected_elems * 2) { err = "loop_adapter: size mismatch for " + name; return false; }
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (expected_elems * 2));
    } else if (info.dtype == "F32") {
        if (info.b - info.a != expected_elems * 4) { err = "loop_adapter: size mismatch for " + name; return false; }
        std::vector<float> tmp(expected_elems);
        f.read(reinterpret_cast<char*>(tmp.data()), (std::streamsize) (expected_elems * 4));
        for (size_t i = 0; i < expected_elems; ++i) out[i] = LoopAdapterHost::f32_to_bf16(tmp[i]);
    } else {
        err = "loop_adapter: unsupported dtype " + info.dtype + " for " + name;
        return false;
    }
    if (!f) { err = "loop_adapter: read error for " + name; return false; }
    return true;
}

}  // namespace loop_detail

inline bool LoopAdapterHost::load(const std::string& safetensors_path, std::string& err) {
    // Try sibling .json manifest if present (e.g. loop_adapter_mlx.safetensors -> loop_adapter_mlx.json)
    cfg = LoopAdapterConfig{};
    const size_t dot = safetensors_path.rfind('.');
    if (dot != std::string::npos) {
        loop_detail::parse_sidecar_json(safetensors_path.substr(0, dot) + ".json", cfg);
    }

    std::ifstream f(safetensors_path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + safetensors_path; return false; }
    std::map<std::string, loop_detail::STInfo> hdr;
    uint64_t data_start = 0;
    if (!loop_detail::parse_safetensors_header(f, hdr, data_start, err)) return false;

    auto req = [&](const std::string& name, const loop_detail::STInfo*& out) -> bool {
        auto it = hdr.find(name);
        if (it == hdr.end()) { err = "loop_adapter: missing tensor " + name; return false; }
        out = &it->second;
        return true;
    };

    const loop_detail::STInfo* info = nullptr;
    if (!req("workspace_entry.entry_a_t", info)) return false;
    if (info->shape.size() != 2) { err = "loop_adapter: workspace_entry.entry_a_t must be 2D"; return false; }
    const int D = (int) (info->shape[0] / 2);
    cfg.rank = (int) info->shape[1];
    if (D != cfg.D()) {
        if (D % cfg.hc != 0) { err = "loop_adapter: entry_a_t dim not divisible by hc"; return false; }
        cfg.hidden = D / cfg.hc;
    }

    if (!loop_detail::read_bf16(f, data_start, *info, (size_t) (2 * D) * cfg.rank, entry_a_t, err, "workspace_entry.entry_a_t")) return false;
    if (!req("workspace_entry.entry_b_t", info)) return false;
    if (!loop_detail::read_bf16(f, data_start, *info, (size_t) cfg.rank * D, entry_b_t, err, "workspace_entry.entry_b_t")) return false;
    if (!req("workspace_entry.norm_a.weight", info)) return false;
    if (!loop_detail::read_f32(f, data_start, *info, (size_t) D, norm_a_w, err, "workspace_entry.norm_a.weight")) return false;
    if (!req("workspace_entry.norm_s.weight", info)) return false;
    if (!loop_detail::read_f32(f, data_start, *info, (size_t) D, norm_s_w, err, "workspace_entry.norm_s.weight")) return false;

    // Discover how many extra pass gate sets exist (pass.1, pass.2, ...)
    loaded_extra_passes = 0;
    while (hdr.count("pass." + std::to_string(loaded_extra_passes + 1) + ".workspace_entry.gs_tanh") ||
           hdr.count("pass." + std::to_string(loaded_extra_passes + 1) + ".workspace_entry.gs")) {
        ++loaded_extra_passes;
    }
    if (loaded_extra_passes < 1) { err = "loop_adapter: no pass.1.workspace_entry gates found"; return false; }

    gs_eff.assign((size_t) loaded_extra_passes, {});
    gm_eff.assign((size_t) loaded_extra_passes, {});
    for (int p = 1; p <= loaded_extra_passes; ++p) {
        const std::string pre = "pass." + std::to_string(p) + ".workspace_entry.";
        if (hdr.count(pre + "gs_tanh")) {
            if (!loop_detail::read_f32(f, data_start, hdr[pre + "gs_tanh"], (size_t) D, gs_eff[(size_t) (p - 1)], err, pre + "gs_tanh")) return false;
        } else if (hdr.count(pre + "gs")) {
            if (!loop_detail::read_f32(f, data_start, hdr[pre + "gs"], (size_t) D, gs_eff[(size_t) (p - 1)], err, pre + "gs")) return false;
            for (float& v : gs_eff[(size_t) (p - 1)]) v = std::tanh(v);
        } else {
            err = "loop_adapter: missing " + pre + "gs_tanh";
            return false;
        }
        if (hdr.count(pre + "gm_tanh")) {
            if (!loop_detail::read_f32(f, data_start, hdr[pre + "gm_tanh"], (size_t) D, gm_eff[(size_t) (p - 1)], err, pre + "gm_tanh")) return false;
        } else if (hdr.count(pre + "gm")) {
            if (!loop_detail::read_f32(f, data_start, hdr[pre + "gm"], (size_t) D, gm_eff[(size_t) (p - 1)], err, pre + "gm")) return false;
            // In sushi_compat bundles, gm already has tanh folded; in raw mlx bundles without gm_tanh, apply tanh if delta_rms_match
            if (cfg.delta_rms_match && !cfg.sushi_compat) {
                for (float& v : gm_eff[(size_t) (p - 1)]) v = std::tanh(v);
            }
        } else {
            err = "loop_adapter: missing " + pre + "gm";
            return false;
        }
    }

    mixers.resize(cfg.mixer_layers.size());
    for (size_t mi = 0; mi < cfg.mixer_layers.size(); ++mi) {
        const int lid = cfg.mixer_layers[mi];
        const std::string mp = "mixer." + std::to_string(lid) + ".";
        MixerW& mw = mixers[mi];
        if (!req(mp + "norm.weight", info)) return false;
        if (!loop_detail::read_f32(f, data_start, *info, (size_t) D, mw.norm_w, err, mp + "norm.weight")) return false;
        if (!req(mp + "mix_a_t", info)) return false;
        if (!loop_detail::read_bf16(f, data_start, *info, (size_t) D * cfg.rank, mw.mix_a_t, err, mp + "mix_a_t")) return false;
        if (!req(mp + "mix_b_t", info)) return false;
        if (!loop_detail::read_bf16(f, data_start, *info, (size_t) cfg.rank * D, mw.mix_b_t, err, mp + "mix_b_t")) return false;

        mw.gamma_eff.assign((size_t) loaded_extra_passes, {});
        mw.one_plus_dkappa_eff.assign((size_t) loaded_extra_passes, {});
        for (int p = 1; p <= loaded_extra_passes; ++p) {
            const std::string pp = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
            if (hdr.count(pp + "gamma_tanh")) {
                if (!loop_detail::read_f32(f, data_start, hdr[pp + "gamma_tanh"], (size_t) D, mw.gamma_eff[(size_t) (p - 1)], err, pp + "gamma_tanh")) return false;
            } else if (hdr.count(pp + "gamma")) {
                if (!loop_detail::read_f32(f, data_start, hdr[pp + "gamma"], (size_t) D, mw.gamma_eff[(size_t) (p - 1)], err, pp + "gamma")) return false;
                if (cfg.delta_rms_match && !cfg.sushi_compat) {
                    for (float& v : mw.gamma_eff[(size_t) (p - 1)]) v = std::tanh(v);
                }
            } else {
                err = "loop_adapter: missing " + pp + "gamma";
                return false;
            }
            if (hdr.count(pp + "one_plus_dkappa_tanh")) {
                if (!loop_detail::read_f32(f, data_start, hdr[pp + "one_plus_dkappa_tanh"], (size_t) D, mw.one_plus_dkappa_eff[(size_t) (p - 1)], err, pp + "one_plus_dkappa_tanh")) return false;
            } else if (hdr.count(pp + "one_plus_dkappa")) {
                if (!loop_detail::read_f32(f, data_start, hdr[pp + "one_plus_dkappa"], (size_t) D, mw.one_plus_dkappa_eff[(size_t) (p - 1)], err, pp + "one_plus_dkappa")) return false;
                if (cfg.delta_rms_match && !cfg.sushi_compat) {
                    for (float& v : mw.one_plus_dkappa_eff[(size_t) (p - 1)]) v = 1.0f + std::tanh(v - 1.0f);
                }
            } else {
                err = "loop_adapter: missing " + pp + "one_plus_dkappa";
                return false;
            }
        }
    }
    return true;
}

// ---- Exact CPU reference math (for unit tests & parity checks) ----
inline void loop_entry_cpu(const LoopAdapterHost& la, int pass, const float* anchor, const float* m_prev, float* out, int T) {
    const int HC = la.cfg.hc, H = la.cfg.hidden, D = la.cfg.D(), R = la.cfg.rank;
    const float eps = la.cfg.eps;
    const int pslot = std::min(std::max(pass, 1), la.loaded_extra_passes) - 1;
    std::vector<float> cat((size_t) 2 * D), tmp((size_t) R), delta((size_t) D);
    for (int t = 0; t < T; ++t) {
        const float* a = anchor + (size_t) t * D;
        const float* s = m_prev + (size_t) t * D;
        float* o = out + (size_t) t * D;
        float rms_a[8] = {}, rms_ns[8] = {};
        for (int h = 0; h < HC; ++h) {
            double sa = 0.0, ss = 0.0;
            for (int d = 0; d < H; ++d) {
                const float av = a[h * H + d], sv = s[h * H + d];
                sa += (double) av * av;
                ss += (double) sv * sv;
            }
            rms_a[h] = std::sqrt((float) (sa / H) + eps);
            const float inv_a = 1.0f / rms_a[h];
            const float inv_s = 1.0f / std::sqrt((float) (ss / H) + eps);
            double sns = 0.0;
            for (int d = 0; d < H; ++d) {
                const int idx = h * H + d;
                const float ns = s[idx] * inv_s * (1.0f + la.norm_s_w[(size_t) idx]);
                const float na = a[idx] * inv_a * (1.0f + la.norm_a_w[(size_t) idx]);
                cat[(size_t) idx] = ns;         // ns FIRST
                cat[(size_t) (D + idx)] = na;   // na SECOND
                sns += (double) ns * ns;
            }
            rms_ns[h] = std::sqrt((float) (sns / H) + eps);
        }
        // tmp = cat @ entry_a_t  ([2*D] @ [2*D, R])
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < 2 * D; ++k) acc += cat[(size_t) k] * LoopAdapterHost::bf16_to_f32(la.entry_a_t[(size_t) k * R + r]);
            tmp[(size_t) r] = acc;
        }
        // delta = tmp @ entry_b_t ([R] @ [R, D])
        for (int k = 0; k < D; ++k) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) acc += tmp[(size_t) r] * LoopAdapterHost::bf16_to_f32(la.entry_b_t[(size_t) r * D + k]);
            delta[(size_t) k] = acc;
        }
        const auto& gs = la.gs_eff[(size_t) pslot];
        const auto& gm = la.gm_eff[(size_t) pslot];
        for (int h = 0; h < HC; ++h) {
            float d_scale = 1.0f;
            if (la.cfg.delta_rms_match) {
                double sd = 0.0;
                for (int d = 0; d < H; ++d) { const float v = delta[(size_t) (h * H + d)]; sd += (double) v * v; }
                d_scale = rms_a[h] / std::sqrt((float) (sd / H) + eps);
            }
            const float s_scale = la.cfg.s_hat_rms_match ? (rms_a[h] / rms_ns[h]) : rms_a[h];
            for (int d = 0; d < H; ++d) {
                const int idx = h * H + d;
                const float s_hat = cat[(size_t) idx] * s_scale;
                o[idx] = a[idx] + gs[(size_t) idx] * (s_hat - a[idx]) + gm[(size_t) idx] * (delta[(size_t) idx] * d_scale);
            }
        }
    }
}

inline void loop_mixer_cpu(const LoopAdapterHost& la, int pass, int mixer_idx, const float* x_in, const float* m_prev, float* out, int T) {
    const int HC = la.cfg.hc, H = la.cfg.hidden, D = la.cfg.D(), R = la.cfg.rank;
    const float eps = la.cfg.eps;
    const int pslot = std::min(std::max(pass, 1), la.loaded_extra_passes) - 1;
    const auto& mw = la.mixers[(size_t) mixer_idx];
    std::vector<float> u((size_t) D), tmp((size_t) R), delta((size_t) D);
    for (int t = 0; t < T; ++t) {
        const float* x = x_in + (size_t) t * D;
        const float* s = m_prev + (size_t) t * D;
        float* o = out + (size_t) t * D;
        for (int h = 0; h < HC; ++h) {
            double ss = 0.0;
            for (int d = 0; d < H; ++d) { const float sv = s[h * H + d]; ss += (double) sv * sv; }
            const float inv_s = 1.0f / std::sqrt((float) (ss / H) + eps);
            for (int d = 0; d < H; ++d) {
                const int idx = h * H + d;
                u[(size_t) idx] = s[idx] * inv_s * (1.0f + mw.norm_w[(size_t) idx]);
            }
        }
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < D; ++k) acc += u[(size_t) k] * LoopAdapterHost::bf16_to_f32(mw.mix_a_t[(size_t) k * R + r]);
            tmp[(size_t) r] = acc;
        }
        for (int k = 0; k < D; ++k) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) acc += tmp[(size_t) r] * LoopAdapterHost::bf16_to_f32(mw.mix_b_t[(size_t) r * D + k]);
            delta[(size_t) k] = acc;
        }
        const auto& g = mw.gamma_eff[(size_t) pslot];
        const auto& dk = mw.one_plus_dkappa_eff[(size_t) pslot];
        for (int h = 0; h < HC; ++h) {
            float d_scale = 1.0f;
            if (la.cfg.delta_rms_match) {
                double sx = 0.0, sd = 0.0;
                for (int d = 0; d < H; ++d) {
                    const float xv = x[h * H + d], dv = delta[(size_t) (h * H + d)];
                    sx += (double) xv * xv;
                    sd += (double) dv * dv;
                }
                d_scale = std::sqrt((float) (sx / H) + eps) / std::sqrt((float) (sd / H) + eps);
            }
            for (int d = 0; d < H; ++d) {
                const int idx = h * H + d;
                o[idx] = dk[(size_t) idx] * x[idx] + g[(size_t) idx] * (delta[(size_t) idx] * d_scale);
            }
        }
    }
}

#ifndef FNX_LOOP_HOST_ONLY
struct LoopAdapterDev {
    LoopAdapterConfig cfg;
    int loaded_extra_passes = 0;
    int dev = -1;

    float* norm_a_w = nullptr;
    float* norm_s_w = nullptr;
    uint16_t* entry_a = nullptr;     // [rank, 2*D] BF16 (transposed at upload for coalesced loads)
    uint16_t* entry_b_t = nullptr;   // [rank, D]   BF16
    std::vector<float*> gs_eff;      // [p-1]
    std::vector<float*> gm_eff;      // [p-1]

    struct MixerDev {
        float* norm_w = nullptr;
        uint16_t* mix_a = nullptr;   // [rank, D] BF16 (transposed at upload for coalesced loads)
        uint16_t* mix_b_t = nullptr; // [rank, D] BF16
        std::vector<float*> gamma_eff;
        std::vector<float*> one_plus_dkappa_eff;
    };
    std::vector<MixerDev> mixers;
    std::vector<void*> allocs;

    // Scratch buffers sized for max_rows (MAXT in decode, or PF_LOOP_SLICE in prefill)
    struct Scratch {
        float* cat = nullptr;        // [max_rows, 2*D]
        float* tmp = nullptr;        // [max_rows, rank]
        float* delta = nullptr;      // [max_rows, D]
        float* stats = nullptr;      // [max_rows, HC * 2]  (rms_a, rms_ns)
        int max_rows = 0;
    };

    bool upload(const LoopAdapterHost& host, int device, std::string& err);
    void destroy();
    void alloc_scratch(Scratch& sc, int max_rows);
    void free_scratch(Scratch& sc);

    void launch_entry(const float* anchor, const float* m_prev, float* out, int pass, int T,
                      const Scratch& sc, cudaStream_t st,
                      void* blas = nullptr, float* w_f32 = nullptr, size_t w_f32_floats = 0) const;
    void launch_mixer(const float* x_in, const float* m_prev, float* out, int pass, int mixer_idx, int T,
                      const Scratch& sc, cudaStream_t st,
                      const float* bo_f = nullptr, const float* inj_f = nullptr,
                      void* blas = nullptr, float* w_f32 = nullptr, size_t w_f32_floats = 0) const;
};
#endif

}  // namespace fnx
