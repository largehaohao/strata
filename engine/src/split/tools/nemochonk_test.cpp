// Host-only unit tests for NemoChonk-Nano-95B-A7B MXFP4_MOE dual-GPU split math & geometry.
// Verifies MXFP4 dequant/dot, clamped ReLU^2, overflow-safe activations, static 3-stream HC,
// GDP (r=3, d=128, v=64) batched vs sequential equivalence, Latent MoE router + 2-card MXFP4 split,
// ExpertCache batch deduplication & CLOCK eviction, protocol CSV parsing, and GGUF T_MXFP4 type info.
#include <algorithm>
#include <atomic>
#undef NDEBUG   // the checks below are assert(): a Release build must not drop them
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "gguf.hpp"
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_prefix_cache.hpp"
#include "nc_routing_prior.hpp"
#include "nc_sampler.hpp"
#include "nc_spec_policy.hpp"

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

void test_spec_policy_and_drafters() {
    // 1. NcSuffixDrafter: 3-gram, 8-gram disambiguation, live cursor, propose_after_chain
    NcSuffixDrafter sfx;
    std::vector<int> prompt = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                               99, 15, 16, 17, 18, 19, 20, 21, 50, 51, 52,
                               10, 11, 12, 13, 14, 15, 16, 17};
    sfx.reset(prompt, 3);
    int mlen = 0;
    auto d1 = sfx.propose(4, 1000, &mlen);
    assert(d1.size() >= 3 && d1[0] == 18 && d1[1] == 19 && mlen >= 8);
    auto tail = sfx.propose_after_chain({18, 19}, 2, 1000);
    assert(tail.size() == 2 && tail[0] == 20 && tail[1] == 21);

    // A run of one token, and a pattern of two, are drafted at full length, by the search and by the live cursor
    {
        NcSuffixDrafter run;
        run.reset({5, 6, 7, 8, 9, 9, 9, 9, 9}, 3);
        const std::vector<int> nines(6, 9);
        const auto first = run.propose(6, 1000);
        const int nine = 9;
        run.append(&nine, 1);
        run.on_cursor_observe(nine);
        const auto next = run.propose(6, 1000);
        run.reset({5, 1, 2, 1, 2, 1, 2}, 3);
        const auto two = run.propose(5, 1000);
        if (first != nines || next != nines || two != std::vector<int>({1, 2, 1, 2, 1})) {
            std::fprintf(stderr, "  [FAIL] a repeated pattern is not drafted: %zu %zu %zu tokens\n", first.size(), next.size(), two.size());
            std::exit(1);
        }
    }

    // 2. NcPredCursor: exact follow + mismatch 3-gram realignment
    NcPredCursor pred;
    pred.set_prediction({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    pred.begin(1);
    auto p1 = pred.propose(3, 1000);
    assert(p1.size() == 3 && p1[0] == 2 && p1[1] == 3 && p1[2] == 4);
    pred.note_token(99);
    assert(pred.pcur == -1);
    std::vector<int> hist = {100, 1, 99, 5, 6, 7};
    pred.realign(hist, 1);
    auto p2 = pred.propose(2, 1000);
    assert(p2.size() == 2 && p2[0] == 8 && p2[1] == 9);

    // The serve loop's own order: commit x, begin(x); after a mismatch the reply's last token is the one not yet read
    {
        NcPredCursor c;
        c.set_prediction({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        c.note_token(1);
        c.begin(1);
        const auto a = c.propose(2, 1000);
        if (!(a.size() == 2 && a[0] == 2 && a[1] == 3)) { std::fprintf(stderr, "  [FAIL] PRED: no draft after the first token\n"); std::exit(1); }
        c.note_token(99);
        c.realign({1, 99, 5, 6, 7}, 0);
        const auto b = c.propose(2, 1000);
        if (!(b.size() == 2 && b[0] == 8 && b[1] == 9)) { std::fprintf(stderr, "  [FAIL] PRED: realigned draft is shifted\n"); std::exit(1); }
    }

    // 3. NcSpecPolicy: cost interpolation, 8-bin updates, renewal-reward stop gating
    NcSpecPolicy pol;
    std::vector<float> probs = {0.95f, 0.20f};
    pol.record_verify(1, 10.0, NcSpecPolicy::SRC_NONE, 0, 0, 0, {});
    pol.record_verify(1, 10.0, NcSpecPolicy::SRC_NONE, 0, 0, 0, {});
    pol.record_verify(3, 12.0, NcSpecPolicy::SRC_MTP, 0, 2, 1, probs);
    pol.record_verify(3, 12.0, NcSpecPolicy::SRC_MTP, 0, 2, 1, probs);
    assert(pol.cost(1) > 9.9 && pol.cost(1) < 10.1);
    assert(pol.cost(2) > 10.5 && pol.cost(2) < 11.5);
    assert(pol.should_skip_mtp_for_lookup(4, 10, 3, true));
    assert(!pol.should_skip_mtp_for_lookup(1, 3, 3, true));
    double ec = 1.0, rc = 1.0;
    assert(!pol.should_stop_mtp_chain(0, 0.95f, 3, ec, rc, 0.5));
    assert(pol.should_stop_mtp_chain(1, 0.05f, 3, ec, rc, 1.0));
    std::printf("  [PASS] NcSuffixDrafter, NcPredCursor & NcSpecPolicy renewal-reward tests\n");
}

void test_cpu_mxfp4_avx512_vnni() {
    auto chk = [](bool c, const char* msg) {
        if (!c) {
            std::fprintf(stderr, "  [FAIL] %s\n", msg);
            std::exit(1);
        }
    };
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<uint8_t> up(EXP_UP_BYTES), dn(EXP_DN_BYTES);
    for (size_t i = 0; i < EXP_UP_QS_BYTES; ++i) up[i] = (uint8_t) (rng() & 0xFFu);
    for (size_t i = EXP_UP_QS_BYTES; i < EXP_UP_BYTES; ++i) up[i] = (uint8_t) (123 + (rng() % 4));
    for (size_t i = 0; i < EXP_DN_QS_BYTES; ++i) dn[i] = (uint8_t) (rng() & 0xFFu);
    for (size_t i = EXP_DN_QS_BYTES; i < EXP_DN_BYTES; ++i) dn[i] = (uint8_t) (123 + (rng() % 4));

    std::vector<float> lat(MOE_LATENT);
    std::vector<int8_t> lat_q(MOE_LATENT);
    std::vector<float> lat_d(EXP_UP_NB);
    for (auto& v : lat) v = dist(rng);
    for (int b = 0; b < EXP_UP_NB; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(lat[b * 32 + j]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        lat_d[b] = d;
        for (int j = 0; j < 32; ++j) lat_q[b * 32 + j] = (int8_t) std::lrintf(lat[b * 32 + j] * inv);
    }

    std::vector<uint8_t> h_u8_a(FF_EXP_CARD), h_u8_b(FF_EXP_CARD);
    std::vector<float> h_d_a(EXP_DN_NB), h_d_b(EXP_DN_NB);
    std::vector<float> y_vnni(MOE_LATENT), y_scalar(MOE_LATENT);
    compute_mxfp4_expert_cpu(up.data(), dn.data(), lat_q.data(), lat_d.data(), 0.75f, y_vnni.data(),
                             h_u8_a.data(), h_d_a.data(), true);
    compute_mxfp4_expert_cpu(up.data(), dn.data(), lat_q.data(), lat_d.data(), 0.75f, y_scalar.data(),
                             h_u8_b.data(), h_d_b.data(), false);

    float max_diff = 0.0f;
    int wi = -1;
    for (int i = 0; i < MOE_LATENT; ++i) {
        const float d = std::fabs(y_vnni[i] - y_scalar[i]) / (1.0f + std::fabs(y_scalar[i]));
        if (d > max_diff) { max_diff = d; wi = i; }
    }
    int n_u8_diff = 0;
    for (int i = 0; i < FF_EXP_CARD; ++i) if (h_u8_a[i] != h_u8_b[i]) ++n_u8_diff;
    float max_hd = 0.0f;
    for (int i = 0; i < EXP_DN_NB; ++i) max_hd = std::fmax(max_hd, std::fabs(h_d_a[i] - h_d_b[i]));
    float max_dn_same = 0.0f;
    for (int r = 0; r < MOE_LATENT; ++r) {
        const float ds = cpu_mxfp4_detail::dot_mxfp4_u8_scalar(
            dn.data() + (size_t) r * EXP_DN_QS_ROW_BYTES,
            dn.data() + EXP_DN_QS_BYTES + (size_t) r * EXP_DN_NB,
            h_u8_a.data(), h_d_a.data(), EXP_DN_NB);
        const float dv = y_vnni[r] / 0.75f;
        max_dn_same = std::fmax(max_dn_same, std::fabs(dv - ds) / (1.0f + std::fabs(ds)));
    }
    std::printf("  [CPU-DIAG] max_diff=%.6f at %d (vnni=%.5f scalar=%.5f) u8_diff=%d max_hd=%.2e dn_same=%.2e\n",
                max_diff, wi, wi >= 0 ? y_vnni[wi] : 0.0f, wi >= 0 ? y_scalar[wi] : 0.0f,
                n_u8_diff, max_hd, max_dn_same);
    // Verify EXACT integer equality of AVX-512 VNNI vs scalar dot products on a single row
    const int64_t up_i_ok = [&]() -> int {
        const uint8_t* qs = up.data();
        const uint8_t* sc = up.data() + EXP_UP_QS_BYTES;
        alignas(64) int8_t lat_sw[MOE_LATENT];
        alignas(64) int32_t s12[EXP_UP_NB];
        std::vector<uint8_t> sc_one(EXP_UP_NB, 128);  // e8m0_to_fp32_half(128) = 1.0f exactly
        std::vector<float> xd_one(EXP_UP_NB, 1.0f);
        cpu_mxfp4_detail::swizzle_q8_pairs(lat_q.data(), EXP_UP_NB, lat_sw);
        cpu_mxfp4_detail::precompute_sum_x12(lat_q.data(), EXP_UP_NB, s12);
        const float vs = cpu_mxfp4_detail::dot_mxfp4_q8_scalar(qs, sc_one.data(), lat_q.data(), xd_one.data(), EXP_UP_NB);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        const float vv = cpu_mxfp4_detail::cpu_has_avx512_vnni()
            ? cpu_mxfp4_detail::dot_mxfp4_q8_avx512vnni(qs, sc_one.data(), lat_sw, xd_one.data(), s12, EXP_UP_NB)
            : vs;
#else
        const float vv = vs;
#endif
        (void) sc;
        return (vs == vv) ? 1 : 0;
    }();
    chk(up_i_ok == 1, "AVX-512 VNNI Up integer dot != scalar exact");
    chk(n_u8_diff == 0 && max_dn_same < 1e-3f && max_diff < 1e-3f, "CPU AVX-512 VNNI vs scalar MXFP4 mismatch");

    // Cross-check vs unquantized FP64 reference (RMS rel < 0.015)
    auto dot_fp64 = [](const uint8_t* qs, const uint8_t* sc, const float* x, int nb) -> double {
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            double bs = 0.0;
            const uint8_t* q = qs + b * 16;
            for (int j = 0; j < 16; ++j) {
                bs += (double) mxfp4_kval(q[j] & 0x0Fu) * (double) x[b * 32 + j];
                bs += (double) mxfp4_kval(q[j] >> 4)    * (double) x[b * 32 + j + 16];
            }
            acc += bs * (double) e8m0_to_fp32_half(sc[b]);
        }
        return acc;
    };
    std::vector<float> mid(FF_EXP_CARD);
    for (int r = 0; r < FF_EXP_CARD; ++r) {
        mid[r] = clamped_relu_sqr((float) dot_fp64(up.data() + (size_t) r * EXP_UP_QS_ROW_BYTES,
                                                   up.data() + EXP_UP_QS_BYTES + (size_t) r * EXP_UP_NB,
                                                   lat.data(), EXP_UP_NB));
    }
    double e2 = 0.0, r2 = 0.0;
    for (int r = 0; r < MOE_LATENT; ++r) {
        const double rf = 0.75 * dot_fp64(dn.data() + (size_t) r * EXP_DN_QS_ROW_BYTES,
                                          dn.data() + EXP_DN_QS_BYTES + (size_t) r * EXP_DN_NB,
                                          mid.data(), EXP_DN_NB);
        const double err = (double) y_vnni[r] - rf;
        e2 += err * err;
        r2 += rf * rf;
    }
    const double rms = std::sqrt(e2 / (r2 + 1e-12));
    chk(rms < 0.015, "CPU MXFP4 RMS rel vs FP64 exceeded 0.015");
    std::printf("  [PASS] CPU Split-MXFP4 (avx512_vnni=%d, vnni_vs_scalar=%.6f, rms_vs_fp64=%.5f)\n",
                cpu_mxfp4_detail::cpu_has_avx512_vnni() ? 1 : 0, max_diff, rms);
}

// A pass that fails lets go of the CPU experts at any moment of a job. stop() must still return.
void test_cpu_worker_let_go() {
    std::atomic<bool> finished{false};
    std::thread watchdog([&]() {
        for (int i = 0; i < 300 && !finished.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!finished.load()) {
            std::fprintf(stderr, "  [FAIL] the CPU expert threads hang after they were let go\n");
            std::_Exit(1);
        }
    });
    std::vector<uint8_t> pool(2 * EXP_SLOT_BYTES, 0x7B);
    auto mb = std::make_unique<CpuMoeMailbox>();
    std::memset(mb->lat_xq, 1, sizeof(mb->lat_xq));
    std::fill(std::begin(mb->lat_xd), std::end(mb->lat_xd), 0.01f);
    auto post = [&](int n_miss) {
        mb->batch_b = MAX_VERIFY_B;
        mb->n_miss = n_miss;
        for (int i = 0; i < n_miss; ++i) {
            mb->miss_pair[i] = i;
            mb->miss_off[i] = (uint64_t) (i & 1) * EXP_SLOT_BYTES;
            mb->miss_w[i] = 0.1f;
        }
        return __atomic_add_fetch(&mb->req_seq, 1, __ATOMIC_RELEASE);
    };
    std::mt19937 rng(3);
    for (int round = 0; round < 60; ++round) {
        mb->req_seq = mb->done_seq = 0;
        CpuMoeWorker w;
        w.start(mb.get(), pool.data(), pool.size(), 4);
        w.set_active(true);
        post(MAX_VERIFY_B * TOPK);
        for (volatile unsigned i = rng() % 60000; i > 0; i = i - 1) {}
        w.set_active(false);
        if (round & 1) {
            // the next request starts clean, and its own job is answered
            w.drop_pending();
            assert(mb->done_seq == mb->req_seq);
            w.set_active(true);
            const uint64_t want = post(3);
            while (__atomic_load_n(&mb->done_seq, __ATOMIC_ACQUIRE) < want) std::this_thread::yield();
            w.set_active(false);
        }
        w.stop();
    }
    finished.store(true);
    watchdog.join();
    std::printf("  [PASS] CPU expert threads end cleanly when a job is let go\n");
}

void test_prefix_cache() {
    auto chk = [](bool c, const char* msg) {
        if (!c) {
            std::fprintf(stderr, "  [FAIL] %s\n", msg);
            std::exit(1);
        }
    };
    // Budget for ~10 pages (1024 B each) + 2 checkpoints (2048 B each)
    NcPrefixCache cache(16384);
    std::vector<int32_t> p1(256);
    std::iota(p1.begin(), p1.end(), 100);
    auto h1 = NcPrefixCache::compute_page_hashes(p1.data(), (int) p1.size());
    chk(h1.size() == 4, "expected 4 pages");
    for (int i = 0; i < 4; ++i) cache.put_page(h1[i], std::vector<uint8_t>(1024, (uint8_t) i));
    cache.put_checkpoint(h1[2], 192, std::vector<uint8_t>(2048, 0xAB));

    // Shared 192-tok prefix with different suffix must hit 192 tokens!
    std::vector<int32_t> p2 = p1;
    for (int i = 192; i < 256; ++i) p2[i] = 9000 + i;
    auto hit = cache.lookup(p2.data(), (int) p2.size());
    chk(hit.matched_tokens == 192 && hit.pages.size() == 3 && hit.checkpoint != nullptr, "branching CoW prefix hit failed");

    // Missing interior page must report the earliest gap so decode-generated pages get backfilled.
    chk(cache.first_missing_page_tokens(p1.data(), 256) == 256, "all 4 pages should be contiguous");
    std::vector<int32_t> p_gap = p1;
    p_gap[130] = 55555;  // diverges inside page 2 (tokens 128..191)
    chk(cache.first_missing_page_tokens(p_gap.data(), 256) == 128, "expected gap at 128 tokens");

    // Exact prompt of length 192 must leave at least 1 token -> matches 0 (no ckpt at 64/128)
    auto hit_exact = cache.lookup(p1.data(), 192);
    chk(hit_exact.matched_tokens == 0, "exact length lookup must leave >=1 suffix token");

    // Diverging at token 10 must miss
    std::vector<int32_t> p3 = p1;
    p3[10] = 77777;
    auto miss = cache.lookup(p3.data(), (int) p3.size());
    chk(miss.matched_tokens == 0, "diverged prefix must miss");

    // Old checkpoints must be evicted when stale instead of starving active KV pages down to Page 0
    {
        NcPrefixCache c2(16384);  // 16 KiB budget
        std::vector<int32_t> active(256);
        std::iota(active.begin(), active.end(), 1);
        auto ha = NcPrefixCache::compute_page_hashes(active.data(), (int) active.size());
        for (int i = 3; i >= 0; --i) c2.put_page(ha[i], std::vector<uint8_t>(1024, (uint8_t) i));
        c2.put_checkpoint(ha[2], 192, std::vector<uint8_t>(2048, 0xAA));
        // Flood with 12 stale checkpoints across other branches (each 2048 B -> 24 KiB > 16 KiB budget)
        for (int k = 0; k < 12; ++k) {
            c2.touch_prefix(active.data(), 192);
            c2.put_checkpoint(0xCAFE0000ULL + (uint64_t) k, 64, std::vector<uint8_t>(2048, (uint8_t) k));
        }
        chk(c2.used_bytes() <= c2.max_bytes(), "checkpoint flood exceeded budget");
        auto active_hit = c2.lookup(active.data(), (int) active.size());
        chk(active_hit.matched_tokens == 192 && active_hit.checkpoint != nullptr,
            "stale checkpoints starved active prefix pages/checkpoint");
    }

    // Evicting an anchor page co-evicts its now-unreachable checkpoint cleanly
    {
        NcPrefixCache c3(8192);
        std::vector<int32_t> br(256);
        std::iota(br.begin(), br.end(), 5000);
        auto hb = NcPrefixCache::compute_page_hashes(br.data(), (int) br.size());
        for (int i = 3; i >= 0; --i) c3.put_page(hb[i], std::vector<uint8_t>(1024, (uint8_t) i));
        c3.put_checkpoint(hb[3], 256, std::vector<uint8_t>(2048, 0x55));  // page 3 anchors ckpt
        // Push newer pages so branch tail (hb[3]) gets evicted
        for (int k = 0; k < 8; ++k) {
            c3.put_page(0xBEEF0000ULL + (uint64_t) k, std::vector<uint8_t>(1024, (uint8_t) k));
        }
        chk(!c3.has_page(hb[3]) && !c3.has_checkpoint(hb[3]),
            "evicting anchor page should co-evict unreachable checkpoint");
        chk(c3.used_bytes() <= c3.max_bytes(), "co-eviction budget mismatch");
    }

    // LRU eviction respects byte cap
    for (int k = 0; k < 40; ++k) {
        std::vector<uint8_t> dummy(1024, (uint8_t) k);
        cache.put_page(0xDEAD0000ULL + (uint64_t) k, std::move(dummy));
    }
    chk(cache.used_bytes() <= cache.max_bytes(), "prefix cache exceeded max_bytes");
    std::printf("  [PASS] NcPrefixCache (64-tok rolling hash, branching CoW, BF16, unified LRU cap)\n");
}

void test_sample_params_default_greedy() {
    const SampleParams sp{};
    assert(sp.temperature == 0.0f);
    assert(sp.repeat_penalty == 1.0f);
    assert(sp.presence_penalty == 0.0f);
    assert(sp.frequency_penalty == 0.0f);
    std::printf("  [PASS] SampleParams defaults to greedy (temp=0.0, penalties neutral)\n");
}

// Every token comes up as often as its probability says, whether or not a drafted token is tested first.
void test_sampler_distribution() {
    constexpr int V = 100, DRAWS = 40000;
    std::mt19937 gen(5);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> lg((size_t) V);
    for (float& v : lg) v = nd(gen);
    lg[7]  = -INFINITY;
    lg[21] = std::numeric_limits<float>::quiet_NaN();
    lg[40] = 6.0f;
    const std::vector<int> hist = {40, 3, 40, 12, 99};

    struct Case { float temp, top_p, min_p; int top_k; float rep, pres, freq; };
    for (const Case& cs : {Case{1.0f, 1.0f, 0.0f, 0, 1, 0, 0}, Case{0.7f, 0.95f, 0.0f, 0, 1, 0, 0}, Case{0.7f, 0.9f, 0.0f, 20, 1, 0, 0},
                           Case{1.0f, 1.0f, 0.05f, 0, 1, 0, 0}, Case{1.3f, 0.8f, 0.01f, 30, 1.2f, 0.3f, 0.2f}}) {
        SampleParams sp;
        sp.temperature = cs.temp; sp.top_p = cs.top_p; sp.min_p = cs.min_p; sp.top_k = cs.top_k;
        sp.repeat_penalty = cs.rep; sp.presence_penalty = cs.pres; sp.frequency_penalty = cs.freq;

        // The definition, step by step over the fully sorted vocabulary
        std::vector<std::pair<double, int>> c;
        for (int t = 0; t < V; ++t) {
            double v = lg[(size_t) t];
            if (!std::isfinite(v)) continue;
            const int n = (int) std::count(hist.begin(), hist.end(), t);
            if (n > 0) v = (v > 0 ? v / cs.rep : v * cs.rep) - cs.pres - cs.freq * n;
            c.push_back({v / cs.temp, t});
        }
        std::sort(c.rbegin(), c.rend());
        const double top = c[0].first;
        double sum = 0;
        for (auto& x : c) x.first = std::exp(x.first - top);
        while (c.back().first < cs.min_p) c.pop_back();
        if (cs.top_k > 0 && (int) c.size() > cs.top_k) c.resize((size_t) cs.top_k);
        for (const auto& x : c) sum += x.first;
        size_t keep = 0;
        double cum = 0;
        while (keep < c.size() && cum < cs.top_p * sum) cum += c[keep++].first;
        c.resize(keep);
        std::vector<double> prob((size_t) V, 0.0);
        for (const auto& x : c) prob[(size_t) x.second] = x.first / cum;

        NcSampler smp;
        for (int draft : {-1, 40, c[c.size() / 2].second, 7}) {
            std::mt19937_64 rng(11);
            std::vector<int> cnt((size_t) V, 0);
            for (int i = 0; i < DRAWS; ++i) {
                bool acc = false;
                const int y = smp.sample(lg.data(), V, sp, hist.data(), (int) hist.size(), rng, draft, acc);
                assert(y >= 0 && y < V && acc == (y == draft));
                ++cnt[(size_t) y];
            }
            for (int t = 0; t < V; ++t) {
                const double p = prob[(size_t) t], f = (double) cnt[(size_t) t] / DRAWS;
                if (p == 0.0) assert(cnt[(size_t) t] == 0);
                assert(std::fabs(f - p) <= 5.0 * std::sqrt(p * (1.0 - p) / DRAWS) + 4.0 / DRAWS);
            }
        }
    }

    NcSampler smp;
    std::mt19937_64 rng(1);
    bool acc = false;
    const SampleParams greedy;
    assert(smp.sample(lg.data(), V, greedy, nullptr, 0, rng, 40, acc) == 40 && acc);
    const std::vector<float> none((size_t) V, -INFINITY);
    assert(smp.sample(none.data(), V, greedy, nullptr, 0, rng, 5, acc) == -1 && !acc);
    SampleParams warm;
    warm.temperature = 1.0f;
    const std::vector<float> nan((size_t) V, NAN);
    assert(smp.sample(nan.data(), V, warm, nullptr, 0, rng, 5, acc) == -1 && !acc);
    std::vector<std::pair<float, int>> no_rows;
    assert(smp.sample_top(no_rows, -INFINITY, warm, rng, 5, acc, nullptr) == -1 && !acc);
}

// A draft drawn from a drafter's distribution and tested against the target: the results follow the target, and the draft is kept
// as often as the two distributions overlap. sample_top() does what sample() does.
void test_drawn_drafts() {
    constexpr int V = 64, DRAWS = 60000;
    std::mt19937 gen(9);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> lg((size_t) V), dl((size_t) V);
    for (int t = 0; t < V; ++t) {
        lg[(size_t) t] = nd(gen);
        dl[(size_t) t] = 0.7f * lg[(size_t) t] + 0.7f * nd(gen);
    }
    lg[9] = -INFINITY;   // the target never makes 9, the drafter likes it
    dl[9] = 4.0f;
    // The drafter knows two thirds of the tokens, in two parts and in no order. One row has no token.
    std::vector<int32_t> ids[2];
    std::vector<float> rows[2];
    for (int t = V - 1; t >= 0; --t) {
        if (t % 3 == 1) continue;
        ids[t % 2].push_back(t);
        rows[t % 2].push_back(dl[(size_t) t]);
    }
    ids[1].push_back(-1);
    rows[1].push_back(3.0f);
    const std::vector<NcSampler::DraftRows> parts = {{rows[0].data(), ids[0].data(), (int) ids[0].size()},
                                                     {rows[1].data(), ids[1].data(), (int) ids[1].size()}};
    for (const float min_p : {0.0f, 0.05f}) {
        for (const float temp : {0.6f, 1.0f}) {
            SampleParams sp;
            sp.temperature = temp;
            sp.min_p = min_p;
            const float top = *std::max_element(lg.begin(), lg.end());
            std::vector<double> prob((size_t) V, 0.0);
            double sum = 0.0;
            for (int t = 0; t < V; ++t) {
                const double w = std::exp((lg[(size_t) t] - top) / temp);
                if (w >= min_p && w > 0.0) sum += prob[(size_t) t] = w;
            }
            for (double& p : prob) p /= sum;

            NcSampler smp;
            std::mt19937_64 rng(3);
            DraftDist q;
            std::vector<int> cnt((size_t) V, 0);
            int kept = 0;
            for (int i = 0; i < DRAWS; ++i) {
                const int d = NcSampler::draw_draft(parts, sp, rng, q);
                assert(d >= 0 && d < V && d % 3 != 1 && q.at(d) > 0.0);
                bool acc = false;
                const int y = smp.sample(lg.data(), V, sp, nullptr, 0, rng, d, acc, &q);
                assert(acc == (y == d));
                ++cnt[(size_t) y];
                kept += acc;
            }
            double overlap = 0.0, q_sum = 0.0;
            for (int t = 0; t < V; ++t) {
                const double p = prob[(size_t) t], f = (double) cnt[(size_t) t] / DRAWS;
                overlap += std::min(p, q.at(t));
                q_sum += q.at(t);
                assert(p > 0.0 || cnt[(size_t) t] == 0);
                assert(std::fabs(f - p) <= 5.0 * std::sqrt(p * (1.0 - p) / DRAWS) + 4.0 / DRAWS);
            }
            assert(std::fabs(q_sum - 1.0) < 1e-5);
            assert(std::fabs((double) kept / DRAWS - overlap) < 0.011);

            if (min_p == 0.0f) continue;
            std::vector<std::pair<float, int>> near;
            for (int t = 0; t < V; ++t) if (lg[(size_t) t] >= top - NcSampler::range(sp) - 0.5f) near.push_back({lg[(size_t) t], t});
            std::shuffle(near.begin(), near.end(), gen);
            for (int i = 0; i < 2000; ++i) {
                std::mt19937_64 r1((uint64_t) i), r2((uint64_t) i);
                const int d = (i % 3 == 0) ? -1 : NcSampler::draw_draft(parts, sp, rng, q);
                const DraftDist* from = (i % 3 == 1) ? &q : nullptr;
                bool a1 = false, a2 = false;
                const int y1 = smp.sample(lg.data(), V, sp, nullptr, 0, r1, d, a1, from);
                const int y2 = smp.sample_top(near, top, sp, r2, d, a2, from);
                assert(y1 == y2 && a1 == a2 && r1 == r2);
            }
        }
    }
    SampleParams greedy;
    assert(NcSampler::range(greedy) == INFINITY);
    const std::vector<float> none((size_t) ids[0].size(), -INFINITY);
    DraftDist q;
    std::mt19937_64 rng(1);
    SampleParams warm;
    warm.temperature = 1.0f;
    assert(NcSampler::draw_draft({{none.data(), ids[0].data(), (int) none.size()}}, warm, rng, q) == -1);
    std::printf("  [PASS] Drawn drafts: exact output distribution, kept as often as the distributions overlap\n");
}

void test_draft_depth() {
    const NcDraftDepth fresh;
    // A sure drafter goes on, an unsure one stops at once, and a chain of fair tokens ends by itself.
    double reach = 1.0;
    assert(!fresh.stop_after(0.99f, reach) && reach > 0.9);
    reach = 1.0;
    assert(fresh.stop_after(0.1f, reach));
    reach = 1.0;
    int depth = 1;
    while (!fresh.stop_after(0.9f, reach)) assert(++depth < 7);
    assert(std::fabs(fresh.reach_of(std::vector<float>((size_t) depth, 0.9f)) - reach) < 1e-9);

    // A short match is worth less than the drafter, a long one more. Nothing is copied behind drafts that will not be kept.
    assert(!fresh.copy_beats_drafter(3, fresh.copied(3, 7, 1.0)));
    assert(fresh.copy_beats_drafter(8, fresh.copied(8, 7, 1.0)));
    assert(fresh.copied(8, 7, 1.0) > fresh.copied(8, 7, 0.4));
    assert(fresh.copied(8, 7, 0.0) == 0);

    // The measured rates take over.
    NcDraftDepth good, bad;
    for (int i = 0; i < 300; ++i) {
        for (NcDraftDepth* d : {&good, &bad}) d->record_round(7.5, 9.0, 2, {0.9f, 0.6f}, 0, 0, 1);
        good.record_round(12.0, 12.5, 8, {}, 7, 9, 7);
        bad.record_round(12.0, 12.5, 1, {}, 7, 9, 0);
    }
    assert(good.copied(9, 7, 1.0) == 7 && good.copy_beats_drafter(9, 7));
    assert(!bad.copy_beats_drafter(9, bad.copied(9, 7, 1.0)));
    std::printf("  [PASS] NcDraftDepth: draft length from acceptance and cost\n");
}

void test_experts_by_prior() {
    const int total = PRIOR_MOE_LAYERS * NEXP;
    for (int n : {0, 1, 11766, total}) {
        const std::vector<uint8_t> pick = experts_by_prior(n);
        assert((int) pick.size() == total);
        assert(std::accumulate(pick.begin(), pick.end(), 0) == n);   // the loader fills exactly this many VRAM slots
        int lowest_in = 65536, highest_out = -1;
        for (int ge = 0; ge < total; ++ge) {
            if (pick[(size_t) ge]) lowest_in = std::min(lowest_in, (int) ROUTING_PRIOR[ge]);
            else highest_out = std::max(highest_out, (int) ROUTING_PRIOR[ge]);
        }
        assert(lowest_in >= highest_out);
    }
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
    test_spec_policy_and_drafters();
    test_cpu_mxfp4_avx512_vnni();
    test_cpu_worker_let_go();
    test_prefix_cache();
    test_sample_params_default_greedy();
    test_sampler_distribution();
    test_drawn_drafts();
    test_draft_depth();
    test_experts_by_prior();
    std::printf("All split_nemochonk_test checks passed!\n");
    return 0;
}
