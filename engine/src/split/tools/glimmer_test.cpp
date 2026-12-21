// Host CPU unit tests for strata-split-glimmer (Muse-Glimmer-1.5-30B + DFlash-2).
// Verifies TP sharding geometry, FP16/BF16 helpers, Q4_K/Q6_K/Q8_0 CPU dequantization,
// DFlash-2 dynamic conv reference math, and default SWA/NoPE layer topology.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gl_config.hpp"

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                    \
    do {                                                                         \
        const float _a = (a), _b = (b);                                          \
        if (std::fabs(_a - _b) > (eps)) {                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %f vs %f (eps=%f)\n",            \
                         __FILE__, __LINE__, _a, _b, (float) (eps));             \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

void test_tp_geometry() {
    using namespace fnx::gl;
    CHECK(NCARD == 2);
    CHECK(N == 6656 && (N % 256) == 0);
    CHECK(FF == 19968 && FF_CARD == 9984 && (FF_CARD % 256) == 0);
    CHECK(N_HEAD == 32 && N_HEAD_CARD == 16);
    CHECK(N_KV == 2 && N_KV_CARD == 1 && KV_SHARDED);
    CHECK(Q_DIM_CARD == 2048 && (Q_DIM_CARD % 256) == 0);
    CHECK(KV_DIM_CARD == 128);
    CHECK(VOCAB == 202048 && VOCAB_CARD == 101024);

    // DFlash-2 geometry
    CHECK(DF_NL == 5 && DF_N == 6656 && DF_FF_CARD == 9984);
    CHECK(DF_N_HEAD_CARD == 16 && DF_N_KV_CARD == 4);
    CHECK(DF_TAP_DIM == 33280 && DF_TAP_CARD == 16640 && (DF_TAP_CARD % 256) == 0);
    CHECK(DF_BLOCK_SIZE == 16 && DF_DRAFT_K == 15);
    CHECK(DF_CONV_PROJ == 1664);

    // Default Muse-Glimmer-1.5 SWA/NoPE pattern: 39 sliding (RoPE) + 13 full (NoPE)
    GlArch arch;
    arch.init_default_sw_pattern();
    CHECK(arch.n_sw_layers == 39);
    CHECK(arch.n_full_layers == 13);
    CHECK(arch.sw_pattern[0] == 1 && arch.sw_pattern[1] == 1 && arch.sw_pattern[2] == 1);
    CHECK(arch.sw_pattern[3] == 0);
    CHECK(arch.sw_pattern[51] == 0);
}

void test_fp16_bf16() {
    using namespace fnx::gl;
    const float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, -3.25f, 12.5f, 0.0009765625f};
    for (float v : vals) {
        const uint16_t h = f32_to_fp16(v);
        CHECK_NEAR(fp16_to_f32(h), v, 1e-3f);
    }
    // BF16: 0x3F80 = 1.0f, 0xC000 = -2.0f
    CHECK_NEAR(bf16_to_f32(0x3F80u), 1.0f, 1e-6f);
    CHECK_NEAR(bf16_to_f32(0xC000u), -2.0f, 1e-6f);
}

void test_dequant_q4_k_q8_0() {
    using namespace fnx::gl;
    // Synthetic Q4_K block: d=1.0, dmin=0.0, all scales=1, all nibbles=3 -> all 256 outputs == 3.0f
    uint8_t blk_q4k[144] = {};
    const uint16_t one_h = f32_to_fp16(1.0f);
    std::memcpy(blk_q4k, &one_h, 2);
    // scales[0..3] = 1 (s0..s3), scales[4..7] = 0 (m0..m3), scales[8..11] = 1 (s4..s7 low 4 bits)
    for (int i = 0; i < 4; ++i) blk_q4k[4 + i] = 1;
    for (int i = 0; i < 4; ++i) blk_q4k[4 + 8 + i] = 1;
    std::memset(blk_q4k + 16, 0x33, 128);
    float out[256] = {};
    dequant_row_q4_k(blk_q4k, out, 256);
    for (int i = 0; i < 256; ++i) CHECK_NEAR(out[i], 3.0f, 1e-4f);

    // Synthetic Q8_0 block: d=0.5, qs[i] = i - 16
    uint8_t blk_q8[34] = {};
    const uint16_t half_h = f32_to_fp16(0.5f);
    std::memcpy(blk_q8, &half_h, 2);
    for (int i = 0; i < 32; ++i) blk_q8[2 + i] = (uint8_t) static_cast<int8_t>(i - 16);
    float out8[32] = {};
    dequant_row_q8_0(blk_q8, out8, 32);
    for (int i = 0; i < 32; ++i) CHECK_NEAR(out8[i], 0.5f * (i - 16), 1e-4f);
}

void test_dflash_conv_math() {
    using namespace fnx::gl;
    const int M = 4, H = DF_N;
    std::vector<float> x((size_t) M * H, 0.0f);
    std::vector<float> delta((size_t) M * DF_CONV_PROJ, 0.0f);
    std::vector<float> base((size_t) 4 * H, 0.0f);
    std::vector<float> y((size_t) M * H, 0.0f);

    for (int b = 0; b < M; ++b) {
        for (int c = 0; c < H; ++c) x[(size_t) b * H + c] = (float) (b + 1);
    }
    // side=0: base[0..H-1] = 2.0 (cur), base[H..2H-1] = 0.5 (prev); delta[0..415] = 1.0, delta[416..831] = 0.25
    for (int c = 0; c < H; ++c) {
        base[c]     = 2.0f;
        base[H + c] = 0.5f;
    }
    for (int b = 0; b < M; ++b) {
        for (int g = 0; g < 416; ++g) {
            delta[(size_t) b * DF_CONV_PROJ + g]       = 1.0f;
            delta[(size_t) b * DF_CONV_PROJ + 416 + g] = 0.25f;
        }
    }
    dflash_conv_cpu(x.data(), delta.data(), base.data(), y.data(), M, H, 0);
    // Row 0: (2+1)*1 + 0 = 3.0
    CHECK_NEAR(y[0], 3.0f, 1e-5f);
    // Row 1: (2+1)*2 + (0.5+0.25)*1 = 6.75
    CHECK_NEAR(y[H], 6.75f, 1e-5f);
    // Row 3: (2+1)*4 + (0.5+0.25)*3 = 14.25
    CHECK_NEAR(y[3 * H + 123], 14.25f, 1e-5f);
}

}  // namespace

int main() {
    test_tp_geometry();
    test_fp16_bf16();
    test_dequant_q4_k_q8_0();
    test_dflash_conv_math();
    if (g_fail == 0) {
        std::printf("split_glimmer_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "split_glimmer_test: %d FAILED\n", g_fail);
    return 1;
}
