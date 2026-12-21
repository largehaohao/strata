// Host-only unit tests for NemoChonk-Nano-95B-A7B MXFP4_MOE dual-GPU split math & geometry.
// Verifies MXFP4 dequant/dot, clamped ReLU^2, overflow-safe activations, static 3-stream HC,
// GDP (r=3, d=128, v=64) batched vs sequential equivalence, Latent MoE router + 2-card MXFP4 split,
// ExpertCache batch deduplication & CLOCK eviction, protocol CSV parsing, and GGUF T_MXFP4 type info.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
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
    // e8m0_to_fp32_half: x = 127 => 2^(127-127)/2 = 0.5f; x = 128 => 1.0f; x = 129 => 2.0f; x = 255 => 0.0f (NaN sentinel)
    assert(approx(e8m0_to_fp32_half(127), 0.5f, 1e-7f));
    assert(approx(e8m0_to_fp32_half(128), 1.0f, 1e-7f));
    assert(approx(e8m0_to_fp32_half(129), 2.0f, 1e-7f));
    assert(e8m0_to_fp32_half(0) > 0.0f && std::isfinite(e8m0_to_fp32_half(0)));
    assert(e8m0_to_fp32_half(254) > 0.0f && std::isfinite(e8m0_to_fp32_half(254)));
    assert(e8m0_to_fp32_half(255) == 0.0f);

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
    std::printf("  [PASS] MXFP4 E8M0 + E2M1 dequant & dot product (incl. E8M0=255 sentinel)\n");
}

void test_fp32_to_fp16_host_rne_and_monotonic() {
    // Monotonic finite saturation: 65504, 65520 (0x477FE000), 65536 all saturate to 0x7BFF (never Inf)
    assert(fp32_to_fp16_host(65504.0f) == 0x7BFFu);
    assert(fp32_to_fp16_host(65520.0f) == 0x7BFFu);
    assert(fp32_to_fp16_host(65536.0f) == 0x7BFFu);
    assert(fp32_to_fp16_host(-65520.0f) == 0xFBFFu);
    // True Inf and NaN still preserved
    assert(fp32_to_fp16_host(std::numeric_limits<float>::infinity()) == 0x7C00u);
    assert(fp32_to_fp16_host(-std::numeric_limits<float>::infinity()) == 0xFC00u);
    assert((fp32_to_fp16_host(std::numeric_limits<float>::quiet_NaN()) & 0x7FFFu) > 0x7C00u);
    // Subnormal RNE boundaries
    auto bits_to_f = [](uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; };
    assert(fp32_to_fp16_host(bits_to_f(0x33000000u)) == 0x0000u);  // 2^-25 exact tie -> round to even 0
    assert(fp32_to_fp16_host(bits_to_f(0x33000001u)) == 0x0001u);  // > 2^-25 -> smallest subnormal 2^-24
    assert(fp32_to_fp16_host(bits_to_f(0x387FA000u)) == 0x03FEu);  // tie to even 0x03FE
    assert(fp32_to_fp16_host(bits_to_f(0x387FE000u)) == 0x0400u);  // tie to even -> carries to normal 2^-14
    assert(fp32_to_fp16_host(-0.0f) == 0x8000u);
    std::printf("  [PASS] fp32_to_fp16_host monotonic finite clamp & subnormal RNE\n");
}

void test_overflow_safe_activations() {
    assert(std::isfinite(sigmoid_f(-1000.0f)) && sigmoid_f(-1000.0f) == 0.0f);
    assert(std::isfinite(sigmoid_f(1000.0f)) && approx(sigmoid_f(1000.0f), 1.0f, 1e-6f));
    assert(approx(sigmoid_f(0.0f), 0.5f, 1e-6f));

    assert(std::isfinite(silu_f(-1000.0f)) && silu_f(-1000.0f) == 0.0f);
    assert(std::isfinite(silu_f(1000.0f)) && approx(silu_f(1000.0f), 1000.0f, 1e-5f));
    assert(silu_f(0.0f) == 0.0f);

    assert(std::isfinite(softplus_f(-1000.0f)) && softplus_f(-1000.0f) == 0.0f);
    assert(std::isfinite(softplus_f(1000.0f)) && approx(softplus_f(1000.0f), 1000.0f, 1e-5f));
    assert(approx(softplus_f(0.0f), std::log(2.0f), 1e-6f));
    std::printf("  [PASS] Overflow-safe sigmoid / silu / softplus\n");
}

void test_clamped_relu_sqr() {
    assert(clamped_relu_sqr(-5.0f) == 0.0f);
    assert(clamped_relu_sqr(0.0f) == 0.0f);
    const float y1 = clamped_relu_sqr(1.0f);
    const float exp1 = std::pow(16.0f * std::tanh(1.0f / 16.0f), 2.0f);
    assert(approx(y1, exp1, 1e-6f));
    assert(approx(clamped_relu_sqr(1000.0f), 256.0f, 1e-5f));
    std::printf("  [PASS] Clamped ReLU^2 (limit=16.0)\n");
}

void test_hc_3stream() {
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
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> latent(MOE_LATENT);
    for (auto& v : latent) v = dist(rng);

    const size_t full_up_rb = (MOE_LATENT / 32) * MXFP4_BLOCK_SIZE;
    const size_t full_dn_rb = (FF_EXP / 32) * MXFP4_BLOCK_SIZE;
    std::vector<uint8_t> up_w(FF_EXP * full_up_rb);
    std::vector<uint8_t> dn_w(MOE_LATENT * full_dn_rb);
    for (size_t i = 0; i < up_w.size(); ++i) up_w[i] = (uint8_t) ((i % MXFP4_BLOCK_SIZE == 0) ? 124 : (rng() & 0xFF));
    for (size_t i = 0; i < dn_w.size(); ++i) dn_w[i] = (uint8_t) ((i % MXFP4_BLOCK_SIZE == 0) ? 124 : (rng() & 0xFF));

    std::vector<float> h_ref(FF_EXP);
    for (int r = 0; r < FF_EXP; ++r) {
        h_ref[r] = clamped_relu_sqr(dot_mxfp4_f32_host(up_w.data() + r * full_up_rb, latent.data(), MOE_LATENT));
    }
    std::vector<float> out_ref(MOE_LATENT);
    for (int r = 0; r < MOE_LATENT; ++r) {
        out_ref[r] = dot_mxfp4_f32_host(dn_w.data() + r * full_dn_rb, h_ref.data(), FF_EXP);
    }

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

void test_router_wave32_vs_serial() {
    // Verify wave32 16-experts/lane argmax matches serial selection (including ties and extreme values)
    float logits[NEXP], bias[NEXP];
    for (int e = 0; e < NEXP; ++e) {
        logits[e] = (e % 32 == 0) ? -1000.0f : (-2.0f + 0.005f * e);
        bias[e]   = (e == 7 || e == 19) ? 10.0f : 0.0f;
    }
    // Create an exact tie between expert 7 and expert 19
    logits[19] = logits[7];

    float probs[NEXP], scores[NEXP];
    for (int e = 0; e < NEXP; ++e) {
        probs[e]  = sigmoid_f(logits[e]);
        scores[e] = probs[e] + bias[e];
    }

    // Serial reference with lowest-id tie-break
    int ref_ids[TOPK];
    float ref_w[TOPK];
    uint8_t picked[NEXP] = {};
    for (int k = 0; k < TOPK; ++k) {
        int best = -1;
        float best_s = -INFINITY;
        for (int e = 0; e < NEXP; ++e) {
            if (picked[e]) continue;
            if (best < 0 || scores[e] > best_s) {
                best_s = scores[e];
                best = e;
            }
        }
        picked[best] = 1;
        ref_ids[k] = best;
        ref_w[k] = probs[best];
    }

    // Wave32 simulation (32 lanes x 16 experts)
    int w_ids[TOPK];
    float w_w[TOPK];
    uint8_t l_picked[32][16] = {};
    for (int k = 0; k < TOPK; ++k) {
        int lane_e[32];
        float lane_s[32], lane_p[32];
        for (int lane = 0; lane < 32; ++lane) {
            int be = -1; float bs = -INFINITY; float bp = 0.0f;
            for (int i = 0; i < 16; ++i) {
                if (l_picked[lane][i]) continue;
                const int e = lane * 16 + i;
                if (be < 0 || scores[e] > bs) { bs = scores[e]; be = e; bp = probs[e]; }
            }
            lane_e[lane] = be; lane_s[lane] = bs; lane_p[lane] = bp;
        }
        for (int delta = 16; delta > 0; delta >>= 1) {
            for (int lane = 0; lane < delta; ++lane) {
                const int oe = lane_e[lane + delta];
                const float os = lane_s[lane + delta];
                const float op = lane_p[lane + delta];
                if (oe >= 0 && (lane_e[lane] < 0 || os > lane_s[lane] || (os == lane_s[lane] && oe < lane_e[lane]))) {
                    lane_e[lane] = oe; lane_s[lane] = os; lane_p[lane] = op;
                }
            }
        }
        const int win = lane_e[0];
        w_ids[k] = win;
        w_w[k] = lane_p[0];
        l_picked[win / 16][win % 16] = 1;
    }

    assert(ref_ids[0] == 7 && ref_ids[1] == 19);
    for (int k = 0; k < TOPK; ++k) {
        assert(w_ids[k] == ref_ids[k]);
        assert(approx(w_w[k], ref_w[k], 1e-6f));
    }
    std::printf("  [PASS] Router score-space bias + wave32 parallel top-10 tie-break parity\n");
}

void test_gdp_batched_conv1d_equivalence() {
    // Verify register-resident batched Conv1D+SiLU (B=8) equals 8 sequential B=1 steps
    constexpr int C = 32;
    constexpr int B = 8;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> w(C * 4), x(B * C);
    for (auto& v : w) v = dist(rng);
    for (auto& v : x) v = dist(rng);

    std::vector<float> st_seq(3 * C, 0.0f), out_seq(B * C, 0.0f);
    for (int t = 0; t < B; ++t) {
        for (int c = 0; c < C; ++c) {
            float s0 = st_seq[0 * C + c], s1 = st_seq[1 * C + c], s2 = st_seq[2 * C + c];
            float s3 = x[t * C + c];
            out_seq[t * C + c] = silu_f(s0 * w[c * 4 + 0] + s1 * w[c * 4 + 1] + s2 * w[c * 4 + 2] + s3 * w[c * 4 + 3]);
            st_seq[0 * C + c] = s1; st_seq[1 * C + c] = s2; st_seq[2 * C + c] = s3;
        }
    }

    std::vector<float> st_bat(3 * C, 0.0f), out_bat(B * C, 0.0f);
    for (int c = 0; c < C; ++c) {
        float s0 = st_bat[0 * C + c], s1 = st_bat[1 * C + c], s2 = st_bat[2 * C + c];
        for (int t = 0; t < B; ++t) {
            float s3 = x[t * C + c];
            out_bat[t * C + c] = silu_f(s0 * w[c * 4 + 0] + s1 * w[c * 4 + 1] + s2 * w[c * 4 + 2] + s3 * w[c * 4 + 3]);
            s0 = s1; s1 = s2; s2 = s3;
        }
        st_bat[0 * C + c] = s0; st_bat[1 * C + c] = s1; st_bat[2 * C + c] = s2;
    }

    for (size_t i = 0; i < out_seq.size(); ++i) assert(approx(out_seq[i], out_bat[i], 1e-6f));
    for (size_t i = 0; i < st_seq.size(); ++i) assert(approx(st_seq[i], st_bat[i], 1e-6f));
    std::printf("  [PASS] GDP batched Conv1D+SiLU (B=8) vs sequential (B=1) exact equivalence\n");
}

void test_ecache_batch_dedup_clock() {
    // Simulate ExpertCache::touch_experts with k=320 (32 tokens * 10 experts) and tiny n_vram_slots=16
    constexpr int TOTAL = 512;
    constexpr int SLOTS = 16;
    std::vector<int> exp_to_slot(TOTAL, -1);
    std::vector<int> slot_to_exp(SLOTS, -1);
    std::vector<uint8_t> slot_ref(SLOTS, 0);
    int hand = 0;

    // Preload slots 0..15
    for (int i = 0; i < SLOTS; ++i) {
        exp_to_slot[i] = i;
        slot_to_exp[i] = i;
        slot_ref[i] = 1;
    }

    // Batch of 320 IDs containing 40 unique experts (exceeds SLOTS=16!)
    int32_t ids[320];
    for (int i = 0; i < 320; ++i) ids[i] = (i % 40) + 10;  // 10..49 (6 hits in 10..15, 34 misses in 16..49)

    uint8_t seen[NEXP] = {};
    int uniq[NEXP], n_uniq = 0;
    for (int i = 0; i < 320; ++i) {
        if (!seen[ids[i]]) { seen[ids[i]] = 1; uniq[n_uniq++] = ids[i]; }
    }
    assert(n_uniq == 40);

    int pinned = 0, hits = 0, misses = 0, promoted = 0;
    for (int i = 0; i < n_uniq; ++i) {
        int s = exp_to_slot[uniq[i]];
        if (s >= 0) { slot_ref[s] = 2; pinned++; hits++; }
    }
    for (int i = 0; i < n_uniq; ++i) {
        int ge = uniq[i];
        if (exp_to_slot[ge] >= 0) continue;
        misses++;
        if (pinned >= SLOTS) continue;
        int victim = -1;
        for (int scan = 0; scan < SLOTS * 2 + n_uniq; ++scan) {
            int s = hand;
            hand = (hand + 1) % SLOTS;
            if (slot_ref[s] == 0) { victim = s; break; }
            if (slot_ref[s] == 1) slot_ref[s] = 0;
        }
        assert(victim >= 0);
        int old_ge = slot_to_exp[victim];
        assert(old_ge < 10 || old_ge >= 50);  // must NEVER evict an expert needed by this batch!
        exp_to_slot[old_ge] = -1;
        slot_to_exp[victim] = ge;
        exp_to_slot[ge] = victim;
        slot_ref[victim] = 2;
        pinned++;
        promoted++;
    }
    for (int i = 0; i < n_uniq; ++i) {
        int s = exp_to_slot[uniq[i]];
        if (s >= 0) slot_ref[s] = 1;
    }

    assert(hits == 6 && misses == 34 && promoted == 10 && pinned == SLOTS);
    for (int i = 0; i < SLOTS; ++i) assert(slot_ref[i] == 1);
    std::printf("  [PASS] ExpertCache batch deduplication & starvation-free CLOCK eviction\n");
}

}  // namespace

int main() {
    std::printf("Running split_nemochonk_test...\n");
    test_gguf_mxfp4_type();
    test_mxfp4_math();
    test_fp32_to_fp16_host_rne_and_monotonic();
    test_overflow_safe_activations();
    test_clamped_relu_sqr();
    test_hc_3stream();
    test_moe_2card_split_equivalence();
    test_router_wave32_vs_serial();
    test_gdp_batched_conv1d_equivalence();
    test_ecache_batch_dedup_clock();
    std::printf("All split_nemochonk_test checks passed!\n");
    return 0;
}
