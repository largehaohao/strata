// loop_adapter_test.cpp - Host unit test for Open-Channel v4 LoopAdapter safetensors loading and exact math parity.
#define FNX_LOOP_HOST_ONLY 1
#include "loop_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace fnx;

namespace {

struct TensorBlob {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const std::string& path, const std::vector<TensorBlob>& blobs) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i > 0) hdr += ",";
        const auto& b = blobs[i];
        const uint64_t end = off + b.bytes.size();
        hdr += "\"" + b.name + "\":{\"dtype\":\"" + b.dtype + "\",\"shape\":[";
        for (size_t j = 0; j < b.shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(b.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), (std::streamsize) n);
    for (const auto& b : blobs) f.write(reinterpret_cast<const char*>(b.bytes.data()), (std::streamsize) b.bytes.size());
}

TensorBlob make_f32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& v) {
    TensorBlob b{name, "F32", shape, std::vector<uint8_t>(v.size() * 4)};
    std::memcpy(b.bytes.data(), v.data(), b.bytes.size());
    return b;
}

TensorBlob make_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& v) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = LoopAdapterHost::f32_to_bf16(v[i]);
    TensorBlob b{name, "BF16", shape, std::vector<uint8_t>(h.size() * 2)};
    std::memcpy(b.bytes.data(), h.data(), b.bytes.size());
    return b;
}

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol * std::fmax(1.0f, std::fabs(b));
}

}  // namespace

int main() {
    constexpr int HC = 4, H = 8, D = HC * H, R = 4, T = 2;
    std::mt19937 rng(20261205u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto rvec = [&](int n, float scale = 1.0f) {
        std::vector<float> v((size_t) n);
        for (float& x : v) x = scale * nd(rng);
        return v;
    };

    const std::string base = "test_loop_adapter_tmp";
    const std::string st_path = base + ".safetensors";
    const std::string js_path = base + ".json";

    // Write manifest matching loop_adapter_mlx.json (sushi_compat=true, delta_rms_match=true)
    {
        std::ofstream jf(js_path);
        jf << "{\"core_start\":12,\"core_end\":28,\"hc_count\":4,\"hidden_size\":8,"
           << "\"mixer_layers\":[15,19,23,27],\"s_hat_mode\":\"rms_match\","
           << "\"delta_rms_match\":true,\"sushi_compat\":true,\"max_trained_passes\":3}\n";
    }

    std::vector<TensorBlob> blobs;
    blobs.push_back(make_f32("workspace_entry.norm_a.weight", {HC, H}, rvec(D, 0.1f)));
    blobs.push_back(make_f32("workspace_entry.norm_s.weight", {HC, H}, rvec(D, 0.1f)));
    blobs.push_back(make_bf16("workspace_entry.entry_a_t", {2 * D, R}, rvec(2 * D * R, 0.2f)));
    blobs.push_back(make_bf16("workspace_entry.entry_b_t", {R, D}, rvec(R * D, 0.2f)));
    // Pass 1: exact zero gates -> must return anchor bit-identically
    blobs.push_back(make_f32("pass.1.workspace_entry.gs_tanh", {HC, H}, std::vector<float>(D, 0.0f)));
    blobs.push_back(make_f32("pass.1.workspace_entry.gm", {HC, H}, std::vector<float>(D, 0.0f)));
    // Pass 2: non-zero gates
    blobs.push_back(make_f32("pass.2.workspace_entry.gs_tanh", {HC, H}, rvec(D, 0.05f)));
    blobs.push_back(make_f32("pass.2.workspace_entry.gm", {HC, H}, rvec(D, 0.02f)));

    for (int lid : {15, 19, 23, 27}) {
        const std::string mp = "mixer." + std::to_string(lid) + ".";
        blobs.push_back(make_f32(mp + "norm.weight", {HC, H}, rvec(D, 0.1f)));
        blobs.push_back(make_bf16(mp + "mix_a_t", {D, R}, rvec(D * R, 0.2f)));
        blobs.push_back(make_bf16(mp + "mix_b_t", {R, D}, rvec(R * D, 0.2f)));
        // Pass 1: identity (one_plus_dkappa = 1, gamma = 0)
        blobs.push_back(make_f32("pass.1.mixer." + std::to_string(lid) + ".gamma", {HC, H}, std::vector<float>(D, 0.0f)));
        blobs.push_back(make_f32("pass.1.mixer." + std::to_string(lid) + ".one_plus_dkappa", {HC, H}, std::vector<float>(D, 1.0f)));
        // Pass 2: active
        blobs.push_back(make_f32("pass.2.mixer." + std::to_string(lid) + ".gamma", {HC, H}, rvec(D, 0.02f)));
        std::vector<float> dk = rvec(D, 0.02f);
        for (float& x : dk) x += 1.0f;
        blobs.push_back(make_f32("pass.2.mixer." + std::to_string(lid) + ".one_plus_dkappa", {HC, H}, dk));
    }
    write_safetensors(st_path, blobs);

    LoopAdapterHost la;
    std::string err;
    if (!la.load(st_path, err)) {
        std::fprintf(stderr, "FAIL: load: %s\n", err.c_str());
        return 1;
    }
    if (la.loaded_extra_passes != 2 || la.cfg.rank != R || la.mixers.size() != 4) {
        std::fprintf(stderr, "FAIL: bad loaded metadata\n");
        return 1;
    }

    const std::vector<float> anchor = rvec(T * D, 1.0f);
    const std::vector<float> m_prev = rvec(T * D, 1.0f);
    std::vector<float> out(T * D, 0.0f);

    // 1. Pass 1 zero gates -> exact identity for entry and mixer
    loop_entry_cpu(la, 1, anchor.data(), m_prev.data(), out.data(), T);
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != anchor[i]) {
            std::fprintf(stderr, "FAIL: zero-gate entry not bit-exact at %zu\n", i);
            return 1;
        }
    }
    loop_mixer_cpu(la, 1, 0, anchor.data(), m_prev.data(), out.data(), T);
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != anchor[i]) {
            std::fprintf(stderr, "FAIL: identity mixer not bit-exact at %zu\n", i);
            return 1;
        }
    }

    // 2. Pass 2 active gates -> finite, non-trivial, and scale-invariant in delta (delta_rms_match)
    loop_entry_cpu(la, 2, anchor.data(), m_prev.data(), out.data(), T);
    float max_diff = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) { std::fprintf(stderr, "FAIL: non-finite entry output\n"); return 1; }
        max_diff = std::fmax(max_diff, std::fabs(out[i] - anchor[i]));
    }
    if (max_diff < 1e-4f) { std::fprintf(stderr, "FAIL: active entry produced zero delta\n"); return 1; }

    // Scaling entry_b_t by 8x must leave output identical under delta_rms_match (up to BF16 rounding)
    LoopAdapterHost la_scaled = la;
    for (uint16_t& h : la_scaled.entry_b_t) h = LoopAdapterHost::f32_to_bf16(LoopAdapterHost::bf16_to_f32(h) * 8.0f);
    std::vector<float> out_scaled(T * D, 0.0f);
    loop_entry_cpu(la_scaled, 2, anchor.data(), m_prev.data(), out_scaled.data(), T);
    for (size_t i = 0; i < out.size(); ++i) {
        if (!near(out[i], out_scaled[i], 1e-4f)) {
            std::fprintf(stderr, "FAIL: delta_rms_match not scale-invariant at %zu (%g vs %g)\n", i, out[i], out_scaled[i]);
            return 1;
        }
    }

    // 3. Pass 2 mixer active -> finite and scale-invariant under delta_rms_match
    loop_mixer_cpu(la, 2, 2, anchor.data(), m_prev.data(), out.data(), T);
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) { std::fprintf(stderr, "FAIL: non-finite mixer output\n"); return 1; }
    }
    for (uint16_t& h : la_scaled.mixers[2].mix_b_t) h = LoopAdapterHost::f32_to_bf16(LoopAdapterHost::bf16_to_f32(h) * 8.0f);
    loop_mixer_cpu(la_scaled, 2, 2, anchor.data(), m_prev.data(), out_scaled.data(), T);
    for (size_t i = 0; i < out.size(); ++i) {
        if (!near(out[i], out_scaled[i], 1e-4f)) {
            std::fprintf(stderr, "FAIL: mixer delta_rms_match not scale-invariant at %zu (%g vs %g)\n", i, out[i], out_scaled[i]);
            return 1;
        }
    }

    std::remove(st_path.c_str());
    std::remove(js_path.c_str());
    std::printf("loop_adapter_test: ALL PASS\n");
    return 0;
}
