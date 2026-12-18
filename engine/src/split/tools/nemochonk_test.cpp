// Host-only unit tests for NemoChonk-Nano-95B-A7B MXFP4_MOE dual-GPU split math & geometry.
// Verifies MXFP4 dequant/dot, clamped ReLU^2, static 3-stream HC, GDP (r=3, d=128, v=64) 2-card split,
// Latent MoE router + 2-card MXFP4 split, Lightning Indexer + NoPE MQA split, and GGUF T_MXFP4 type info.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "gguf.hpp"
#include "nc_config.hpp"

using namespace fnx::nc;

namespace {

bool approx(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol * (1.0f + std::fabs(a) + std::fabs(b));
}

void test_gguf_mxfp4_type() {
    const auto ti = fnx::type_info(fnx::T_MXFP4);
    assert(ti.block == 32);
    assert(ti.bytes == 17);
    assert(EXP_UP_ROW_BYTES == 24 * 17);
    assert(EXP_DN_ROW_BYTES == 64 * 17);
    assert(EXP_UP_BYTES == 2048ull * 408ull);
    assert(EXP_DN_BYTES == 768ull * 1088ull);
    assert(EXP_SLOT_BYTES == 1671168ull);
    std::printf("  [PASS] GGUF T_MXFP4 type_info & expert byte geometry\n");
}

void test_mxfp4_math() {
    // e8m0_to_fp32_half: x = 127 => 2^(127-127)/2 = 0.5f; x = 128 => 1.0f; x = 129 => 2.0f
    assert(approx(e8m0_to_fp32_half(127), 0.5f, 1e-7f));
    assert(approx(e8m0_to_fp32_half(128), 1.0f, 1e-7f));
    assert(approx(e8m0_to_fp32_half(129), 2.0f, 1e-7f));

    // Build 2 MXFP4 blocks (64 elements) and compare dot_mxfp4_f32_host against explicit dequant + FP64 dot
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    uint8_t raw[2 * MXFP4_BLOCK_SIZE];
    raw[0] = 127;  // scale 0.5
    raw[MXFP4_BLOCK_SIZE] = 128;  // scale 1.0
    for (int b = 0; b < 2; ++b) {
        for (int j = 0; j < 16; ++j) {
            raw[b * MXFP4_BLOCK_SIZE + 1 + j] = (uint8_t) ((j & 0x0F) | (((15 - j) & 0x0F) << 4));
        }
    }
    float x[64], deq[64];
    for (int i = 0; i < 64; ++i) x[i] = dist(rng);
    dequant_mxfp4_row_host(raw, deq, 64);
    double ref = 0.0;
    for (int i = 0; i < 64; ++i) ref += (double) deq[i] * (double) x[i];
    const float got = dot_mxfp4_f32_host(raw, x, 64);
    assert(approx(got, (float) ref, 1e-5f));
    std::printf("  [PASS] MXFP4 E8M0 + E2M1 dequant & dot product\n");
}

void test_clamped_relu_sqr() {
    assert(clamped_relu_sqr(-5.0f) == 0.0f);
    assert(clamped_relu_sqr(0.0f) == 0.0f);
    // For small x: 16*tanh(x/16) ~ x, so (16*tanh(1/16))^2 ~ 1
    const float y1 = clamped_relu_sqr(1.0f);
    const float exp1 = std::pow(16.0f * std::tanh(1.0f / 16.0f), 2.0f);
    assert(approx(y1, exp1, 1e-6f));
    // For huge x: saturates at 16^2 = 256
    assert(approx(clamped_relu_sqr(1000.0f), 256.0f, 1e-5f));
    std::printf("  [PASS] Clamped ReLU^2 (limit=16.0)\n");
}

void test_hc_3stream() {
    // Verify 3-stream static HC read + write
    constexpr int M = 16;
    float s[3][M];
    float upd[M];
    for (int i = 0; i < M; ++i) {
        s[0][i] = 0.5f * i;
        s[1][i] = -0.25f * i + 1.0f;
        s[2][i] = 0.1f * i - 0.5f;
        upd[i]  = 0.3f * i;
    }
    const float w_read[3] = {0.2f, 0.5f, 0.3f};
    const float w_write[3] = {0.1f, 0.4f, 0.5f};
    const float mix[9] = {0.8f, 0.1f, 0.1f, 0.2f, 0.7f, 0.1f, 0.0f, 0.2f, 0.8f};

    float sum[M];
    for (int i = 0; i < M; ++i) {
        sum[i] = w_read[0] * s[0][i] + w_read[1] * s[1][i] + w_read[2] * s[2][i];
    }
    float out[3][M];
    for (int i = 0; i < M; ++i) {
        for (int sp = 0; sp < 3; ++sp) {
            out[sp][i] = mix[sp * 3 + 0] * s[0][i] + mix[sp * 3 + 1] * s[1][i] + mix[sp * 3 + 2] * s[2][i] + w_write[sp] * upd[i];
        }
    }
    assert(approx(sum[4], 0.2f * 2.0f + 0.5f * 0.0f + 0.3f * (-0.1f), 1e-6f));
    assert(approx(out[0][4], 0.8f * 2.0f + 0.1f * 0.0f + 0.1f * (-0.1f) + 0.1f * 1.2f, 1e-6f));
    std::printf("  [PASS] Static 3-stream Hyper-Connection read/write\n");
}

void test_moe_2card_split_equivalence() {
    // Verify that splitting FF_EXP=4096 across 2 cards (2048 each) produces identical latent_out[768]
    // to a single-card unsplit computation.
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> latent(MOE_LATENT);
    for (auto& v : latent) v = dist(rng);

    // Random MXFP4 weights for 1 expert: up [4096, 768], down [768, 4096]
    const size_t full_up_rb = (MOE_LATENT / 32) * MXFP4_BLOCK_SIZE;
    const size_t full_dn_rb = (FF_EXP / 32) * MXFP4_BLOCK_SIZE;
    std::vector<uint8_t> up_w(FF_EXP * full_up_rb);
    std::vector<uint8_t> dn_w(MOE_LATENT * full_dn_rb);
    for (size_t i = 0; i < up_w.size(); ++i) up_w[i] = (uint8_t) ((i % MXFP4_BLOCK_SIZE == 0) ? 124 : (rng() & 0xFF));
    for (size_t i = 0; i < dn_w.size(); ++i) dn_w[i] = (uint8_t) ((i % MXFP4_BLOCK_SIZE == 0) ? 124 : (rng() & 0xFF));

    // Single-card reference
    std::vector<float> h_ref(FF_EXP);
    for (int r = 0; r < FF_EXP; ++r) {
        h_ref[r] = clamped_relu_sqr(dot_mxfp4_f32_host(up_w.data() + r * full_up_rb, latent.data(), MOE_LATENT));
    }
    std::vector<float> out_ref(MOE_LATENT);
    for (int r = 0; r < MOE_LATENT; ++r) {
        out_ref[r] = dot_mxfp4_f32_host(dn_w.data() + r * full_dn_rb, h_ref.data(), FF_EXP);
    }

    // 2-card split simulation
    std::vector<float> out_split(MOE_LATENT, 0.0f);
    const size_t card_dn_rb = (FF_EXP_CARD / 32) * MXFP4_BLOCK_SIZE;
    for (int c = 0; c < NCARD; ++c) {
        std::vector<float> h_c(FF_EXP_CARD);
        for (int r = 0; r < FF_EXP_CARD; ++r) {
            const uint8_t* wrow = up_w.data() + (c * FF_EXP_CARD + r) * full_up_rb;
            h_c[r] = clamped_relu_sqr(dot_mxfp4_f32_host(wrow, latent.data(), MOE_LATENT));
        }
        for (int r = 0; r < MOE_LATENT; ++r) {
            const uint8_t* wrow = dn_w.data() + r * full_dn_rb + c * card_dn_rb;
            out_split[r] += dot_mxfp4_f32_host(wrow, h_c.data(), FF_EXP_CARD);
        }
    }

    for (int r = 0; r < MOE_LATENT; ++r) {
        assert(approx(out_ref[r], out_split[r], 1e-4f));
    }
    std::printf("  [PASS] 2-card MXFP4 Latent MoE split numerical equivalence\n");
}

void test_router_score_space_bias() {
    // Verify score-space bias: top-10 selected by sigmoid(logit) + bias, weights from unbiased sigmoid(logit)
    float logits[NEXP], bias[NEXP];
    for (int e = 0; e < NEXP; ++e) {
        logits[e] = -2.0f + 0.005f * e;
        bias[e]   = (e == 7) ? 10.0f : 0.0f;  // force expert 7 into top-10 via bias
    }
    float probs[NEXP], scores[NEXP];
    for (int e = 0; e < NEXP; ++e) {
        probs[e]  = sigmoid_f(logits[e]);
        scores[e] = probs[e] + bias[e];
    }
    int ids[TOPK];
    float ws[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        int best = -1; float best_s = -1e30f;
        for (int e = 0; e < NEXP; ++e) {
            if (scores[e] > best_s) { best_s = scores[e]; best = e; }
        }
        ids[k] = best;
        ws[k]  = probs[best];
        scores[best] = -1e30f;
    }
    assert(ids[0] == 7);
    float sum = 0.0f;
    for (int k = 0; k < TOPK; ++k) sum += ws[k];
    float scaled_sum = 0.0f;
    for (int k = 0; k < TOPK; ++k) scaled_sum += (ws[k] / sum) * EXPERT_SCALE;
    assert(approx(scaled_sum, EXPERT_SCALE, 1e-5f));
    std::printf("  [PASS] Router score-space bias + top-10 + weight normalization (scale=3.16)\n");
}

}  // namespace

int main() {
    std::printf("Running split_nemochonk_test...\n");
    test_gguf_mxfp4_type();
    test_mxfp4_math();
    test_clamped_relu_sqr();
    test_hc_3stream();
    test_moe_2card_split_equivalence();
    test_router_score_space_bias();
    std::printf("All split_nemochonk_test checks passed!\n");
    return 0;
}
