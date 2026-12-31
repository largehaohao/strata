// Host CPU unit tests for strata-split-glimmer (Muse-Glimmer-1.5-30B + DFlash-2).
// Verifies TP sharding geometry, FP16/BF16 helpers, all CPU dequantizers
// (Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/Q5_0/Q5_1/IQ4_NL/IQ4_XS), weightless RMSNorm,
// SWA/DFlash-2 ring capacities, DFlash-2 dynamic conv reference math, and SWA/NoPE topology.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "gl_config.hpp"
#include "gl_draft.hpp"
#include "gl_images.hpp"
#include "gl_kv_cache.hpp"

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
    CHECK(NCARD == 2 || NCARD == 4);
    CHECK(N == 6656 && (N % 256) == 0);
    CHECK(FF == 19968 && FF_CARD == FF / NCARD && (FF_CARD % 256) == 0);
    CHECK(N_HEAD == 32 && N_HEAD_CARD == N_HEAD / NCARD);
    CHECK(N_KV == 2 && N_KV_CARD == 1 && KV_SHARDED);
    CHECK(Q_DIM_CARD == N_HEAD_CARD * HD && (Q_DIM_CARD % 256) == 0);
    CHECK(KV_DIM_CARD == 128);
    CHECK(VOCAB == 202048 && VOCAB_CARD == VOCAB / NCARD);
    CHECK_NEAR(POST_NORM_EPS, 1e-8f, 1e-12f);
    for (int c = 0; c < NCARD; ++c) {
        const int expect_kv = (c * N_KV) / NCARD;
        CHECK(kv_head_start(c) == expect_kv);
        CHECK(kv_head_start(c) >= 0 && kv_head_start(c) < N_KV);
    }

    // DFlash-2 geometry
    CHECK(DF_NL == 5 && DF_N == 6656 && DF_FF_CARD == DF_FF / NCARD);
    CHECK(DF_N_HEAD_CARD == DF_N_HEAD / NCARD && DF_N_KV_CARD == DF_N_KV / NCARD);
    CHECK(DF_TAP_DIM == 33280 && DF_TAP_CARD == DF_TAP_DIM / NCARD && (DF_TAP_CARD % 256) == 0);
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

    // KV rows: the context plus one verify pass behind its last token, in whole tiles of 16
    CHECK(kv_rows(131072) == 131072 + MAX_VERIFY_B);
    CHECK(kv_rows(1000) >= 1000 + MAX_VERIFY_B && kv_rows(1000) % 16 == 0);

    // Verify plan: every row of a sure path, none behind a hopeless first draft, a cut where the confidence collapses
    {
        // Candidate 0 of every position holds with conf(r), candidate 1 has most of the rest, whatever stands before them. Without
        // confidence all candidates are alike.
        const auto table = [](auto&& conf) {
            DraftTable d{};
            for (int r = 0; r < DF_DRAFT_K; ++r)
                for (int j = 0; j < DF_SEL_TOPK; ++j) {
                    d.id[r][j] = 100 * (j + 1) + r;
                    const float c = conf(r), p = c < 0.1f ? 1.0f / 16.0f : j == 0 ? c : (1.0f - c) * (j == 1 ? 0.9f : 0.1f / 14.0f);
                    for (int i = 0; i < DF_SEL_TOPK; ++i) d.score[r][i][j] = p > 0.0f ? std::log(p) : -1e30f;
                }
            return d;
        };
        const DraftTable sure = table([](int) { return 1.0f; }), open = table([](int r) { return r == 1 ? 0.55f : 0.98f; });
        const DraftTable cut = table([](int r) { return r < 5 ? 1.0f : 0.0f; });
        const auto plan = [](const DraftTable& d, int rows, int depth, bool tree) { return plan_verify(d, 7, rows, depth, tree); };
        CHECK(plan(sure, MAX_VERIFY_B, DF_DRAFT_K, false).rows == DF_BLOCK_SIZE);
        CHECK(plan(sure, MAX_VERIFY_B, DF_DRAFT_K, true).rows == DF_BLOCK_SIZE);
        CHECK(plan(sure, 3, DF_DRAFT_K, true).rows == 3);
        CHECK(plan(sure, 1, DF_DRAFT_K, true).rows == 1);
        CHECK(plan(sure, MAX_VERIFY_B, 4, true).rows == 5);
        {   // the drafter knows five tokens, then nothing
            const VerifyPlan v = plan(cut, MAX_VERIFY_B, DF_DRAFT_K, true);
            for (int r = 1; r < 6; ++r) CHECK(v.token[r] == 99 + r && v.parent[r] == r - 1);
            CHECK(v.rows < plan(sure, MAX_VERIFY_B, DF_DRAFT_K, true).rows + DF_SEL_TOPK && plan(cut, MAX_VERIFY_B, DF_DRAFT_K, false).rows < DF_BLOCK_SIZE);
        }
        // The uncertain draft 1 gets its runner-up as well, and that path goes on.
        const VerifyPlan p = plan(open, MAX_VERIFY_B, DF_DRAFT_K, true);
        const int main = p.child(p.child(0, 100), 101), alt = p.child(p.child(0, 100), 201);
        CHECK(p.token[0] == 7 && p.rows <= MAX_VERIFY_B && !p.chain());
        CHECK(main > 0 && alt > 0 && p.at[main] == 2 && p.at[alt] == 2 && p.child(alt, 102) > alt && p.child(main, 102) > main);
        CHECK(p.child(0, 101) == -1 && p.has_child(alt) && !p.has_child(p.rows - 1));
        for (int r = 1; r < p.rows; ++r) {
            CHECK(p.parent[r] < r && p.at[r] == p.at[p.parent[r]] + 1);
            CHECK(p.path[r] == (p.path[p.parent[r]] | 1u << r));
        }
        CHECK(plan(open, MAX_VERIFY_B, DF_DRAFT_K, false).chain());

        // Copied text: 5000, 5001, ... The drafter does not know it, or proposes the same tokens.
        const auto copy = [](int first, int match) {
            return [=](const int32_t* path, int n) {
                Hint h;
                for (int i = 0; i < n; ++i) if (path[i] != first + i) return h;
                h.copied = first + n;
                h.match  = match + n;
                return h;
            };
        };
        const auto with = [&](const DraftTable& t, int rows, int depth, bool tree, const HintLookup& c) { return plan_verify(t, 7, rows, depth, tree, c); };
        const auto depth_of = [](const VerifyPlan& v, int first) {
            int n = 0;
            for (int r = 0; (r = v.child(r, first + n)) >= 0; ) ++n;
            return n;
        };
        CHECK(depth_of(with(cut, MAX_VERIFY_B, MAX_VERIFY_B - 1, true, copy(5000, 40)), 5000) > 0);
        CHECK(depth_of(with(sure, MAX_VERIFY_B, MAX_VERIFY_B - 1, true, copy(100, 40)), 100) > DF_DRAFT_K);
        CHECK(depth_of(with(sure, MAX_VERIFY_B, 4, true, copy(100, 40)), 100) == 4);
        CHECK(with(sure, MAX_VERIFY_B, MAX_VERIFY_B - 1, false, copy(5000, 40)).chain());
        // A token both sources propose stands in the pass once.
        const VerifyPlan both = with(sure, MAX_VERIFY_B, MAX_VERIFY_B - 1, true, copy(100, 40));
        for (int a = 1; a < both.rows; ++a) for (int b = a + 1; b < both.rows; ++b) CHECK(both.parent[a] != both.parent[b] || both.token[a] != both.token[b]);
        // No match: the drafter's plan.
        const VerifyPlan alone = with(open, MAX_VERIFY_B, DF_DRAFT_K, true, [](const int32_t*, int) { return Hint{}; });
        CHECK(alone.rows == p.rows && std::equal(p.token, p.token + p.rows, alone.token) && std::equal(p.parent, p.parent + p.rows, alone.parent));
    }

    // Supported matrix & dequant types
    CHECK(is_supported_mat_type(0));   // F32
    CHECK(is_supported_mat_type(1));   // F16
    CHECK(is_supported_mat_type(2));   // Q4_0
    CHECK(is_supported_mat_type(6));   // Q5_0
    CHECK(is_supported_mat_type(7));   // Q5_1
    CHECK(is_supported_mat_type(8));   // Q8_0
    CHECK(is_supported_mat_type(12));  // Q4_K
    CHECK(is_supported_mat_type(13));  // Q5_K
    CHECK(is_supported_mat_type(14));  // Q6_K
    CHECK(is_supported_mat_type(16));  // IQ2_XXS
    CHECK(is_supported_mat_type(18));  // IQ3_XXS
    CHECK(is_supported_mat_type(20));  // IQ4_NL
    CHECK(is_supported_mat_type(21));  // IQ3_S
    CHECK(is_supported_mat_type(22));  // IQ2_S
    CHECK(is_supported_mat_type(23));  // IQ4_XS
    CHECK(is_supported_mat_type(30));  // BF16
    CHECK(!is_supported_mat_type(999));
}

void test_fp16_bf16() {
    using namespace fnx::gl;
    const float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, -3.25f, 12.5f, 0.0009765625f};
    for (float v : vals) {
        const uint16_t h = f32_to_fp16(v);
        CHECK_NEAR(fp16_to_f32(h), v, 1e-3f);
    }
    // Just below a power of two, the rounding carries into the exponent
    CHECK(f32_to_fp16(1.9999f) == 0x4000u);
    CHECK(f32_to_fp16(-7.9999f) == 0xC800u);
    CHECK(f32_to_fp16(3.9999f) == 0x4400u);
    CHECK(f32_to_fp16(65530.0f) == 0x7BFFu);     // the largest finite value, as for everything above it
    CHECK(f32_to_fp16(INFINITY) == 0x7BFFu);
    CHECK(std::isnan(fp16_to_f32(f32_to_fp16(NAN))) && std::isnan(fp16_to_f32(f32_to_fp16(-NAN))));
    // BF16: 0x3F80 = 1.0f, 0xC000 = -2.0f
    CHECK_NEAR(bf16_to_f32(0x3F80u), 1.0f, 1e-6f);
    CHECK_NEAR(bf16_to_f32(0xC000u), -2.0f, 1e-6f);
}

// The drafter's cache through prompts, replies and rewinds: before every draft the rows it sees hold their positions, a prompt never
// goes back more than 15 tokens for it, and it has its whole window again after as many tokens.
void test_draft_window() {
    using namespace fnx::gl;
    std::mt19937 rng(5);
    for (const int window : {DF_SW_WIN, 8128}) for (const int ctx : {4096, 20000, 196608}) {
        DraftWindow w;
        w.rows = df_kv_rows(window, ctx);
        std::vector<int> row((size_t) w.rows, -1);
        int pos = 0, shifts = 0, restarts = 0, bad = 0, whole_from = 0;
        const auto room = [&](int n) {
            const int by = w.shift_for(pos, n);
            if (by) { std::copy(row.begin() + by, row.end(), row.begin()); w.base += by; ++shifts; }
            bad += w.base % 16 != 0 || pos < w.base || pos + n - w.base > w.rows;
        };
        const auto store = [&](int n) {
            room(n);
            for (int i = 0; i < n && !bad; ++i, ++pos) row[(size_t) (pos - w.base)] = pos;
        };
        for (int turn = 0; turn < 300 && !bad; ++turn) {
            const int shared = turn % 7 == 0 ? 0 : turn % 3 == 0 ? (int) (rng() % (unsigned) (pos + 1)) : std::max(0, pos - (int) (rng() % 3000u));
            const int had = w.base, start = w.resume(shared);
            CHECK(w.base == had ? had <= shared && start == shared : had > shared && start == (shared & ~15) && w.base == start);
            restarts += w.base != had;
            whole_from = w.base == 0 ? 0 : w.base + window;
            pos = start;
            const int total = std::min(ctx - 1, shared + 1 + (int) (rng() % 9000u));
            while (pos < total && !bad) store(std::min(PREFILL_CHUNK, total - pos));
            for (int step = 0; step < 200 && pos + DF_BLOCK_SIZE < ctx && !bad; ++step) {
                room(DF_BLOCK_SIZE);
                bad += pos > whole_from && w.base > std::max(0, pos + 1 - window);
                for (int p = std::max(w.base, pos + 1 - window); p < pos; ++p) bad += row[(size_t) (p - w.base)] != p;
                std::fill_n(row.begin() + (pos - w.base), DF_BLOCK_SIZE, -1);      // the draft's own rows
                store(1 + (int) (rng() % DF_BLOCK_SIZE));
            }
        }
        CHECK(bad == 0);
        CHECK((shifts > 0) == (ctx > w.rows) && (restarts > 0) == (ctx > w.rows));   // a short context keeps every row
    }
}

void test_weightless_rmsnorm() {
    using namespace fnx::gl;
    // Muse-Glimmer embedding RMSNorm: x *= 1 / sqrt(mean(x^2) + eps)
    float x[4] = {3.0f, 4.0f, 0.0f, 0.0f};
    // mean(x^2) = (9 + 16) / 4 = 6.25 -> rms = 2.5
    apply_rms_norm_unit(x, 4, 0.0f);
    CHECK_NEAR(x[0], 3.0f / 2.5f, 1e-5f);
    CHECK_NEAR(x[1], 4.0f / 2.5f, 1e-5f);
    CHECK_NEAR(x[2], 0.0f, 1e-6f);
    CHECK_NEAR(x[3], 0.0f, 1e-6f);

    // Zero vector must stay finite with eps > 0
    float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    apply_rms_norm_unit(z, 4, 1e-5f);
    for (int i = 0; i < 4; ++i) CHECK(std::isfinite(z[i]) && z[i] == 0.0f);
}

void test_dequant_all_types() {
    using namespace fnx::gl;
    // 1. Synthetic Q4_K block: d=1.0, dmin=0.0, all scales=1, all nibbles=3 -> all 256 outputs == 3.0f
    {
        uint8_t blk[144] = {};
        const uint16_t one_h = f32_to_fp16(1.0f);
        std::memcpy(blk, &one_h, 2);
        for (int i = 0; i < 4; ++i) blk[4 + i] = 1;
        for (int i = 0; i < 4; ++i) blk[4 + 8 + i] = 1;
        std::memset(blk + 16, 0x33, 128);
        float out[256] = {};
        dequant_row_q4_k(blk, out, 256);
        for (int i = 0; i < 256; ++i) CHECK_NEAR(out[i], 3.0f, 1e-4f);
    }

    // 2. Synthetic Q5_K block: d=1.0, dmin=0.0, scales=1, low nibbles=3, qh=0xFF (+16) -> 19.0f
    {
        uint8_t blk[176] = {};
        const uint16_t one_h = f32_to_fp16(1.0f);
        std::memcpy(blk, &one_h, 2);
        for (int i = 0; i < 4; ++i) blk[4 + i] = 1;
        for (int i = 0; i < 4; ++i) blk[4 + 8 + i] = 1;
        std::memset(blk + 16, 0xFF, 32);  // qh all 1s -> +16
        std::memset(blk + 48, 0x33, 128); // qs all 3s
        float out[256] = {};
        dequant_row_q5_k(blk, out, 256);
        for (int i = 0; i < 256; ++i) CHECK_NEAR(out[i], 19.0f, 1e-4f);
    }

    // 3. Synthetic Q8_0 block: d=0.5, qs[i] = i - 16
    {
        uint8_t blk[34] = {};
        const uint16_t half_h = f32_to_fp16(0.5f);
        std::memcpy(blk, &half_h, 2);
        for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) static_cast<int8_t>(i - 16);
        float out[32] = {};
        dequant_row_q8_0(blk, out, 32);
        for (int i = 0; i < 32; ++i) CHECK_NEAR(out[i], 0.5f * (i - 16), 1e-4f);
    }

    // 4. Synthetic Q4_0 block: d=2.0, qs=0xA5 (lo=5 -> (5-8)*2=-6, hi=10 -> (10-8)*2=+4)
    {
        uint8_t blk[18] = {};
        const uint16_t two_h = f32_to_fp16(2.0f);
        std::memcpy(blk, &two_h, 2);
        std::memset(blk + 2, 0xA5, 16);
        float out[32] = {};
        dequant_row_q4_0(blk, out, 32);
        for (int i = 0; i < 16; ++i) {
            CHECK_NEAR(out[i], -6.0f, 1e-4f);
            CHECK_NEAR(out[i + 16], 4.0f, 1e-4f);
        }
        // The same block as BF16, the way the loader stores a Q4_0 DFlash-2 selector table
        uint16_t bf[32] = {};
        dequant_row_bf16(2, blk, bf, 32);
        for (int i = 0; i < 16; ++i) {
            CHECK(bf[i] == 0xC0C0u);       // -6.0
            CHECK(bf[i + 16] == 0x4080u);  // 4.0
        }
        // BF16 rows pass through bit for bit
        const uint16_t src[4] = {0x3F80u, 0xC000u, 0x0001u, 0x7FC1u};
        uint16_t same[4] = {};
        dequant_row_bf16(30, reinterpret_cast<const uint8_t*>(src), same, 4);
        CHECK(std::memcmp(src, same, sizeof(src)) == 0);
    }

    // 5. Synthetic Q5_0 block: d=1.0, qh=0xFFFF0000 (hi16 have bit 4 set, lo16 clear), qs=0x00
    // lo16: (0 - 16) = -16, hi16: (16 - 16) = 0
    {
        uint8_t blk[22] = {};
        const uint16_t one_h = f32_to_fp16(1.0f);
        std::memcpy(blk, &one_h, 2);
        const uint32_t qh = 0xFFFF0000u;
        std::memcpy(blk + 2, &qh, 4);
        float out[32] = {};
        dequant_row_q5_0(blk, out, 32);
        for (int i = 0; i < 16; ++i) {
            CHECK_NEAR(out[i], -16.0f, 1e-4f);
            CHECK_NEAR(out[i + 16], 0.0f, 1e-4f);
        }
    }

    // 6. Synthetic Q5_1 block: d=2.0, m=1.5, qh=0, qs=0x32 -> lo=2*2+1.5=5.5, hi=3*2+1.5=7.5
    {
        uint8_t blk[24] = {};
        const uint16_t two_h = f32_to_fp16(2.0f);
        const uint16_t m_h   = f32_to_fp16(1.5f);
        std::memcpy(blk, &two_h, 2);
        std::memcpy(blk + 2, &m_h, 2);
        std::memset(blk + 8, 0x32, 16);
        float out[32] = {};
        dequant_row_q5_1(blk, out, 32);
        for (int i = 0; i < 16; ++i) {
            CHECK_NEAR(out[i], 5.5f, 1e-4f);
            CHECK_NEAR(out[i + 16], 7.5f, 1e-4f);
        }
    }

    // 7. Synthetic IQ4_NL block: d=1.0, qs=0x88 -> kvalues_iq4nl[8] = 1
    {
        uint8_t blk[18] = {};
        const uint16_t one_h = f32_to_fp16(1.0f);
        std::memcpy(blk, &one_h, 2);
        std::memset(blk + 2, 0x88, 16);
        float out[32] = {};
        dequant_row_iq4_nl(blk, out, 32);
        for (int i = 0; i < 32; ++i) CHECK_NEAR(out[i], 1.0f, 1e-4f);
    }

    // 8. Synthetic IQ4_XS block: d=1.0, scales_l=0x11 (ls_lo=1), scales_h=0xAAAA (ls_hi=2 -> ls=33 -> dl=(33-32)=1.0), qs=0x99 -> kvalues_iq4nl[9] = 13
    {
        uint8_t blk[136] = {};
        const uint16_t one_h = f32_to_fp16(1.0f);
        std::memcpy(blk, &one_h, 2);
        const uint16_t sh = 0xAAAAu; // every 2-bit pair = 2 (binary 10) -> (2 << 4) = 32
        std::memcpy(blk + 2, &sh, 2);
        std::memset(blk + 4, 0x11, 4); // every 4-bit nibble = 1 -> ls = 33 -> ls-32 = 1
        std::memset(blk + 8, 0x99, 128);
        float out[256] = {};
        dequant_row_iq4_xs(blk, out, 256);
        for (int i = 0; i < 256; ++i) CHECK_NEAR(out[i], 13.0f, 1e-4f);
    }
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

// The largest log p + noise draws from p, and the plan puts the token first that the noise favours.
void test_noise() {
    using namespace fnx::gl;
    const TokenNoise noise{42};
    CHECK(noise(5, 7) == TokenNoise{42}(5, 7) && noise(5, 7) != noise(6, 7) && noise(5, 7) != noise(5, 8) && noise(5, 7) != TokenNoise{43}(5, 7));
    const double p[4] = {0.6, 0.25, 0.1, 0.05};
    const int    n = 200000;
    int drawn[4] = {};
    for (int i = 0; i < n; ++i) {
        int best = 0;
        for (int j = 1; j < 4; ++j) if (std::log(p[j]) + noise((size_t) i, 1000 + j) > std::log(p[best]) + noise((size_t) i, 1000 + best)) best = j;
        ++drawn[best];
    }
    for (int j = 0; j < 4; ++j) CHECK(std::fabs((double) drawn[j] / n - p[j]) < 4.0 * std::sqrt(p[j] * (1.0 - p[j]) / n));

    DraftTable even{};
    for (int r = 0; r < DF_DRAFT_K; ++r) for (int j = 0; j < DF_SEL_TOPK; ++j) even.id[r][j] = 100 * (j + 1) + r;     // all scores are 0
    for (size_t pos = 0; pos < 20; ++pos) {
        const VerifyPlan plan = plan_verify(even, 7, MAX_VERIFY_B, DF_DRAFT_K, true, {}, {&noise, pos, 1.0f});
        int best = 0;
        for (int j = 1; j < DF_SEL_TOPK; ++j) if (noise(pos, even.id[0][j]) > noise(pos, even.id[0][best])) best = j;
        CHECK(plan.rows > 1 && plan.token[1] == even.id[0][best]);
    }
}

// What the conversation and the last passes say about the next token.
void test_hints() {
    using namespace fnx::gl;
    DraftHints hints;
    hints.start({1, 2, 3, 4, 5, 9, 9, 2, 3, 6, 9, 9, 2, 3, 6, 8});
    const HintLookup look = hints.lookup();
    const int32_t path[] = {2, 3};
    Hint h = look(path, 2);
    CHECK(h.pairs == 3 && h.after[0] == 6 && h.after[1] == 4 && h.count(6) == 2 && h.count(4) == 1 && h.count(5) == 0 && !h.old);
    // A pass held 10 -> 20 -> 30; the reply went on with 11 instead of 10. Behind 11, 20 the target's old opinion on what follows 20 counts.
    VerifyPlan plan;
    plan.add(0, 8);
    plan.add(plan.add(plan.add(0, 10), 20), 30);
    hints.saw(plan, 0, 15, [](int r) { RowBest b; b.id[0] = 1000 + r; b.p[0] = 0.9f; return b; });
    hints.add(11);
    const int32_t again[] = {20, 30};
    h = look(again, 1);
    CHECK(h.old && h.old->id[0] == 1002 && h.old_match == 1);
    h = look(again, 2);
    CHECK(h.old && h.old->id[0] == 1003 && h.old_match == 2);
    const int32_t other[] = {21};
    CHECK(!look(other, 1).old);
    // The candidates' chances and that of "none of them" make one. A long copy and the noise raise a token's chance; no candidate is no error.
    int32_t ids[DF_SEL_TOPK];
    float scores[DF_SEL_TOPK];
    for (int j = 0; j < DF_SEL_TOPK; ++j) { ids[j] = 100 + j; scores[j] = -0.5f * (float) j; }
    const auto chance = [&](const Hint& hint, const Draw& draw, int32_t id) {
        const Candidates c = mix_candidates(ids, scores, false, 1.0f, hint, draw, 0);
        float sum = 0.0f, of = 0.0f;
        for (int j = 0; j < c.n; ++j) { CHECK(c.chance[j] >= 0.0f); sum += c.chance[j]; if (c.id[j] == id) of = c.chance[j]; }
        CHECK(sum > 0.0f && sum <= 1.0001f);
        return of;
    };
    Hint copy;
    copy.copied = 103;
    copy.match  = 30;
    CHECK(chance({}, {}, 100) > chance({}, {}, 103) && chance(copy, {}, 103) > 2.0f * chance({}, {}, 103));
    int32_t loud = 100, quiet = 100;
    const TokenNoise noise{7};
    for (int32_t id : ids) { if (noise(5, id) > noise(5, loud)) loud = id; if (noise(5, id) < noise(5, quiet)) quiet = id; }
    std::fill(scores, scores + DF_SEL_TOPK, 0.0f);
    CHECK(chance({}, {&noise, 5, 1.0f}, loud) > chance({}, {&noise, 5, 1.0f}, quiet));
    std::fill(ids, ids + DF_SEL_TOPK, -1);
    CHECK(mix_candidates(ids, scores, false, 1.0f, {}, {}, 0).n == 0);
    // A new conversation forgets both.
    hints.start({1, 2, 3});
    CHECK(!look(again, 1).old && look(path, 2).pairs == 0);
    // Out-of-bounds / negative token IDs never corrupt the open-addressing table.
    hints.add(-1);
    hints.add(VOCAB);
    hints.add(0x7fffffff);
    const int32_t bad_path[] = {-1, 2};
    CHECK(look(bad_path, 2).pairs == 0);
    hints.reset();
    CHECK(look(path, 2).pairs == 0);
}

void test_swa_window() {
    using namespace fnx::gl;
    const int win = 2048;
    CHECK(swa_kv_rows(win, 4096) == kv_rows(4096));
    CHECK(swa_kv_rows(win, 262144) == win + SWA_KV_SPARE);
    CHECK(swa_kv_rows(win, 262144) % 16 == 0);

    SwaWindow swa{swa_kv_rows(win, 262144), 0};
    int pos = 0;
    while (pos < 65536) {
        const int chunk = std::min(PREFILL_CHUNK, 65536 - pos);
        const int sh = swa.shift_for(pos, chunk);
        CHECK(sh % 16 == 0);
        swa.base += sh;
        CHECK(pos - swa.base >= 0 && pos + chunk - swa.base <= swa.rows);
        if (swa.base > 0) CHECK(pos - swa.base >= win);
        pos += chunk;
    }
    CHECK(swa.base > 0);
    // Going back within the rows that are there needs nothing; past them the layers cannot go on.
    CHECK(swa.holds(swa.base + win + 128, win) && swa.holds(swa.base + win + 15, win) && swa.holds(swa.base + win, win));
    CHECK(!swa.holds(swa.base + win - 1, win) && !swa.holds(0 + 16, win));
    CHECK((SwaWindow{swa.rows, 0}.holds(5, win)));

    // Going back up to 20K tokens never starts over, wherever the text ends.
    const int ctx = 262144;
    for (int end = 45000; end < 45000 + 6000; end += 371) {
        SwaWindow s{swa_kv_rows(win, ctx), 0};
        for (int at = 0; at < end;) {
            const int n = std::min(at < 40000 ? PREFILL_CHUNK : MAX_VERIFY_B, end - at);
            s.base += s.shift_for(at, n);
            at += n;
        }
        for (int back = 0; back <= 20480; back += 512) CHECK(s.holds(end - back, win));
    }
}

fnx::gl::KvSpan span(int first, int end, size_t card_bytes = 0) {
    fnx::gl::KvSpan s;
    s.first = first;
    s.end   = end;
    for (auto& c : s.card) c = fnx::gl::HostBytes(card_bytes);
    return s;
}
std::shared_ptr<const fnx::gl::KvSpan> checkpoint(int first, int end, size_t card_bytes = 0) {
    return std::make_shared<const fnx::gl::KvSpan>(span(first, end, card_bytes));
}

// Which place a prompt goes on at, and what stays in memory.
void test_kv_store() {
    using namespace fnx::gl;
    const int win = 2048;
    const std::vector<int> a = [] { std::vector<int> v(40000); std::iota(v.begin(), v.end(), 0); return v; }();

    // Checkpoints: the last one in front of the shared text; the one behind a conversation serves every place its rows reach.
    const SwaCheckpoints at{checkpoint(6144, 8192), checkpoint(14336, 16384), checkpoint(33856, 40000)};
    CHECK(resume_from(at, 8191, win).at == 0 && resume_from(at, 8192, win).at == 8192 && resume_from(at, 16383, win).at == 8192);
    CHECK(resume_from(at, 30000, win).at == 16384 && resume_from(at, 30000, win).swa == at[1]);
    CHECK(resume_from(at, 33856 + win - 1, win).at == 16384 && resume_from(at, 33856 + win + 5, win).at == 33856 + win + 5);
    CHECK(resume_from(at, 39999, win).at == 39999 && resume_from({}, 39999, win).at == 0);
    CHECK(resume_from({checkpoint(0, 3008)}, 100, win).at == 100);      // a short conversation is there from its start

    KvStore store;
    CHECK(!store.on());
    store.set_budget(4 * 2 * 1000);      // a quarter of it: 1000 bytes per card
    for (int end = 8192; end <= 20 * 8192; end += 8192) store.add_checkpoint(checkpoint(end - win, end, 100));
    CHECK(store.checkpoints().size() == 10);
    int before = 0, widest = 0;
    for (const auto& c : store.checkpoints()) { CHECK(c->end > before); widest = std::max(widest, c->end - before); before = c->end; }
    CHECK(before == 20 * 8192 && widest <= 4 * 8192);
    CHECK(store.has_checkpoint(before));
    store.cut(before - 1);
    CHECK(!store.has_checkpoint(before) && store.checkpoints().size() == 9);

    const auto conversation = [&](std::vector<int> tokens, size_t card_bytes) {
        Parked p;
        const int end = ((int) tokens.size() + 15) & ~15;
        p.tokens = std::move(tokens);
        p.full   = span(0, end, card_bytes);
        p.swa    = {checkpoint(std::max(0, end - win - PARK_SWA_SPARE), end)};
        return p;
    };
    std::vector<int> b(a.begin(), a.begin() + 20000), c(a.begin(), a.begin() + 1000);
    std::fill(b.begin() + 3000, b.end(), -1);
    std::fill(c.begin() + 10, c.end(), -2);
    store.clear();
    store.park(conversation(a, 1500));
    store.park(conversation(b, 1500));
    CHECK(store.parked() == 2 && store.parked_bytes() == 6000);
    CHECK(store.take(c, 999, win, SWITCH_MIN).conversation.tokens.empty() && store.parked() == 2);   // 10 shared tokens are not worth it
    {
        std::vector<int> next = b;
        next.resize(25000, -3);
        const KvStore::Hit hit = store.take(next, 24999, win, SWITCH_MIN);
        CHECK(hit.conversation.tokens == b && hit.resume.at == 20000 && store.parked() == 1);
        CHECK(store.take(next, 24999, win, 3000).conversation.tokens.empty());      // the other one shares 3000, not more
    }
    // Room: the one used longest ago goes, and what is larger than the budget is refused.
    store.park(conversation(b, 1500));
    store.park(conversation(c, 1500));
    CHECK(store.parked() == 2 && store.evictions() == 1 && store.take(a, 39999, win, 3000).conversation.tokens.empty());
    CHECK(!store.make_room(8001) && store.parked() == 2);
    // An older state of a conversation goes, also when its last reply was dropped since; one that only begins alike stays.
    std::vector<int> later(b.begin(), b.begin() + 19000);
    later.resize(30000, -4);
    store.drop_older(later, 500);
    CHECK(store.parked() == 1);
    CHECK(!worth_keeping(100000, 90000, 1024) && worth_keeping(100000, 8000, 1024) && !worth_keeping(900, 0, 1024) && !worth_keeping(0, 0, 0));
}

// Where pictures stand in the prompt the model reads.
void test_place_pictures() {
    using namespace fnx::gl;
    const auto picture = [](uint64_t hash, int n) { Picture p; p.hash = hash; p.n = n; return p; };
    std::vector<int> at;
    const std::vector<int> bare = place_pictures({5, TOK_PATCH, 6, TOK_IMAGE, 7}, {picture(1, 3), picture(2, 4)}, VOCAB, at);
    CHECK((at == std::vector<int>{2, 8}) && bare.size() == 3 + 2 * 2 + 7);
    CHECK(bare[1] == TOK_IMAGE_START && bare[5] == TOK_IMAGE_END && bare[6] == 6 && bare[7] == TOK_IMAGE_START && bare[12] == TOK_IMAGE_END && bare[13] == 7);
    CHECK(std::all_of(bare.begin() + 2, bare.begin() + 5, [](int id) { return id >= VOCAB; }));
    CHECK(place_pictures({5, TOK_IMAGE_START, TOK_PATCH, TOK_IMAGE_END, 6, TOK_PATCH, 7}, {picture(1, 3), picture(2, 4)}, VOCAB, at) == bare);

    // The same picture again shares its rows; another one shares none.
    const std::vector<int> other = place_pictures({5, TOK_PATCH, 6, TOK_IMAGE, 7}, {picture(3, 3), picture(2, 4)}, VOCAB, at);
    CHECK(shared_prefix(bare, other, 100) == 2 && other[8] == bare[8]);
    CHECK(picture_id(1, 0, VOCAB) != picture_id(1, 1, VOCAB));
    for (uint64_t h = 1; h < 1000; ++h) CHECK(picture_id(h * 0x123456789ABCDEFULL, (int) h, VOCAB) >= VOCAB);

    bool refused = false;
    try { place_pictures({5, TOK_PATCH}, {}, VOCAB, at); } catch (const std::runtime_error&) { refused = true; }
    CHECK(refused);
}

}  // namespace

int main() {
    test_tp_geometry();
    test_noise();
    test_hints();
    test_fp16_bf16();
    test_draft_window();
    test_swa_window();
    test_kv_store();
    test_place_pictures();
    test_weightless_rmsnorm();
    test_dequant_all_types();
    test_dflash_conv_math();
    if (g_fail == 0) {
        std::printf("split_glimmer_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "split_glimmer_test: %d FAILED\n", g_fail);
    return 1;
}
