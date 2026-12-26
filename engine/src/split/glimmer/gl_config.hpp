// Muse-Glimmer-1.5-30B (+ DFlash-2 speculative drafter) dual-GPU tensor-parallel configuration
// and shared host/device math helpers.
// Zero peer-to-peer GPU APIs: all cross-card reductions use page-locked host FP16 staging.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef FNX_NCARD
#define FNX_NCARD 2
#endif

namespace fnx::gl {

constexpr int NCARD = FNX_NCARD;
static_assert(NCARD == 2, "strata-split-glimmer requires 2 cards (FF=78*256 and DF_TAP_DIM=130*256 require TP2 for QK_K=256 superblocks)");

// Canonical Muse-Glimmer-1.5-30B geometry (verified against unsloth/Muse-Glimmer-1.5-30B-GGUF)
constexpr int N             = 6656;    // embedding_length (26 * 256)
constexpr int FF            = 19968;   // feed_forward_length (78 * 256)
constexpr int NL            = 52;      // block_count
constexpr int VOCAB         = 202048;  // inkling2 GPT-2 BPE vocab
constexpr int N_HEAD        = 32;      // attention.head_count
constexpr int N_KV          = 2;       // attention.head_count_kv
constexpr int HD            = 128;     // key_length = value_length
constexpr int SW_WIN        = 2048;    // attention.sliding_window
constexpr int BOS_ID        = 200000;
constexpr int EOS_ID        = 200001;
constexpr int EOT_ID        = 200008;
constexpr int PAD_ID        = 200018;
constexpr int MASK_ID       = 201818;

// Tensor-parallel per-card geometry (clean divisibility for NCARD=2 and NCARD=4:
// each card's Q heads map cleanly to 1 KV head on both TP2 and TP4)
constexpr int N_HEAD_CARD   = N_HEAD / NCARD;
static_assert(N_HEAD % NCARD == 0, "N_HEAD must divide evenly across NCARD");
constexpr int N_KV_CARD     = (N_KV >= NCARD && (N_KV % NCARD) == 0) ? (N_KV / NCARD) : 1;
constexpr bool KV_SHARDED   = (N_KV >= NCARD && (N_KV % NCARD) == 0);
static_assert((N_KV >= NCARD && (N_KV % NCARD) == 0) ||
              ((NCARD % N_KV) == 0 && ((N_HEAD / N_KV) % N_HEAD_CARD) == 0),
              "Each card's Q heads must map cleanly to N_KV_CARD KV heads");
constexpr int kv_head_start(int card) {
    return KV_SHARDED ? (card * N_KV_CARD) : ((card * N_KV) / NCARD);
}
constexpr int Q_DIM_CARD    = N_HEAD_CARD * HD;   // 2048 on 2 cards (8 * 256)
constexpr int KV_DIM_CARD   = N_KV_CARD * HD;     // 128 on 2 and 4 cards
constexpr int FF_CARD       = FF / NCARD;         // 9984 on 2 cards (39 * 256)
static_assert(FF % NCARD == 0 && (FF_CARD % 256) == 0, "FF_CARD must be a multiple of 256 (QK_K)");
constexpr int VOCAB_CARD    = VOCAB / NCARD;      // 101024 on 2 cards
static_assert(VOCAB % NCARD == 0, "VOCAB must divide evenly across NCARD");

// DFlash-2 drafter geometry (verified against dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf)
constexpr int DF_NL          = 5;
constexpr int DF_N           = 6656;
constexpr int DF_FF          = 19968;
constexpr int DF_N_HEAD      = 32;
constexpr int DF_N_KV        = 8;
constexpr int DF_HD          = 128;
constexpr int DF_SW_WIN      = 2048;
constexpr int DF_BLOCK_SIZE  = 16;                // 1 anchor + 15 masked tokens -> 15 drafts
constexpr int DF_DRAFT_K     = DF_BLOCK_SIZE - 1; // 15
constexpr int DF_CONV_PROJ   = 1664;              // 4 * (6656 / 16)
constexpr int DF_SEL_RANK    = 256;
constexpr int DF_SEL_TOPK    = 16;
constexpr int DF_N_TAPS      = 5;
constexpr int DF_TAP_DIM     = DF_N_TAPS * DF_N;  // 33280 (130 * 256)

constexpr int DF_N_HEAD_CARD = DF_N_HEAD / NCARD; // 16 on 2 cards
constexpr int DF_N_KV_CARD   = DF_N_KV / NCARD;   // 4 on 2 cards
constexpr int DF_Q_DIM_CARD  = DF_N_HEAD_CARD * DF_HD; // 2048
constexpr int DF_KV_DIM_CARD = DF_N_KV_CARD * DF_HD;   // 512
constexpr int DF_FF_CARD     = DF_FF / NCARD;          // 9984
constexpr int DF_TAP_CARD    = DF_TAP_DIM / NCARD;     // 16640 on 2 cards (65 * 256)
static_assert(DF_TAP_DIM % NCARD == 0 && (DF_TAP_CARD % 256) == 0, "DF_TAP_CARD must be a multiple of 256");

// Runtime batch limits
constexpr int PREFILL_MAX_B  = 1024;              // rows per kernel launch
constexpr int PREFILL_CHUNK  = 4 * PREFILL_MAX_B; // rows per job: up to four parts, one computes while another is on the bus
constexpr int SAMPLE_TOPK    = 64;                // candidates per row and card the sampler gets without the whole row
constexpr int MAX_VERIFY_B   = 32;                // two tiles of the matrix unit
constexpr float NO_LOGIT     = -1e30f;            // the best score of a row in which every logit is NaN

// Canonical model constants
constexpr float RMS_EPS_DEFAULT       = 1e-5f;
constexpr float POST_NORM_EPS         = 1e-8f;    // hardcoded eps for post_attention_norm & post_ffw_norm (llama.cpp muse-glimmer)
constexpr float ROPE_BASE_DEFAULT     = 500000.0f;
constexpr float LOGIT_SCALE_DEFAULT   = 0.1961161345243454f;
constexpr float LOGIT_SOFTCAP_DEFAULT = 20.0f;

// Rows of the target's full-attention KV caches. The draft block is written behind the last token; attention reads tiles of 16 keys.
inline int kv_rows(int max_ctx) { return (max_ctx + MAX_VERIFY_B + 15) & ~15; }

// Rows of the drafter's KV caches, whose layers see `window` keys only (0: all). They hold the last rows of a longer context; when
// they are full, the rows that stay move to the front. DF_KV_SPARE lets a prompt go back a few thousand tokens for free.
constexpr int DF_KV_SPARE = 10240;
constexpr int DF_KV_SHIFT = 2048;      // rows dropped at a time, at least
static_assert(DF_KV_SPARE % 16 == 0 && DF_KV_SHIFT % 16 == 0 && DF_KV_SPARE >= PREFILL_CHUNK + 16 && DF_KV_SPARE >= DF_BLOCK_SIZE + DF_KV_SHIFT);
inline int df_kv_rows(int window, int max_ctx) {
    const int all = kv_rows(max_ctx);
    return window > 0 && window < all ? std::min(((window + 15) & ~15) + DF_KV_SPARE, all) : all;
}

// Rows of the target's 39 sliding-window (SWA) KV caches: the last ones of a longer context, which saves about 4.3 GiB per card at
// 262K. A prompt can go back SWA_KV_FREE tokens for free. The drafter may then read its own window (`draft_window`) again, and the
// target the same tokens with it, so that window comes on top.
constexpr int SWA_KV_FREE  = 20480;
constexpr int SWA_KV_SHIFT = 2048;      // rows dropped at a time, at least
constexpr int SWA_KV_SPARE = SWA_KV_FREE + SWA_KV_SHIFT + MAX_VERIFY_B + 16;
static_assert(SWA_KV_SPARE % 16 == 0 && SWA_KV_SHIFT % 16 == 0 && SWA_KV_SPARE >= PREFILL_CHUNK + MAX_VERIFY_B + 16);
inline int swa_kv_rows(int window, int max_ctx, int draft_window = 0) {
    const int all = kv_rows(max_ctx);
    return window > 0 && window < all ? std::min(((window + draft_window + 15) & ~15) + SWA_KV_SPARE, all) : all;
}

// The drafter's cache as a window on the positions: row 0 holds position `base`, a multiple of 16.
struct DraftWindow {
    int rows = 0;      // capacity
    int base = 0;

    // Rows to drop from the front before `n` more fit behind position `pos`.
    int shift_for(int pos, int n) const {
        const int over = pos + n - base - rows;
        return over <= 0 ? 0 : std::max(DF_KV_SHIFT, (over + 15) & ~15);
    }
    // A prompt shares `reused` tokens with the last one. Returns where it has to start, so that the drafter finds its window.
    int go_back(int reused, int window) {
        const int first = std::max(0, reused - window);
        return base <= first ? reused : base = first & ~15;
    }
};

// The target's SWA caches as a shiftable window: row 0 holds position `base` (multiple of 16).
// Unlike the drafter (which only attends after prefill), target SWA layers attend during prefill, so resuming at `reused`
// requires all keys in [max(0, reused - window), reused) to still be resident; otherwise it cleanly restarts from 0.
struct SwaWindow {
    int rows = 0;
    int base = 0;

    int shift_for(int pos, int n) const {
        const int over = pos + n - base - rows;
        return over <= 0 ? 0 : std::max(SWA_KV_SHIFT, (over + 15) & ~15);
    }
    int go_back(int reused, int window) {
        const int first = std::max(0, reused - window);
        if (base == 0 || base <= first) return reused;
        base = 0;
        return 0;
    }
};

// A prompt shares `reused` tokens with the last one. Returns where both models have to start: where the drafter reads its window
// again, the target reads the same tokens with it, and without the target's keys both start from 0. The drafter is asked once: it
// starts at the front of its window, so asking again from there would go back one more window each time. `df` is null without one.
inline int go_back(DraftWindow* df, int df_window, SwaWindow& swa, int swa_window, int reused) {
    if (df) reused = df->go_back(reused, df_window);
    reused = swa.go_back(reused, swa_window);
    if (df && reused == 0) df->go_back(0, df_window);
    return reused;
}

// What the drafter proposes: 16 candidates for each of the 15 positions behind the anchor. score[r][i][j]: the log-probability, up
// to a constant, of candidate j at position r behind candidate i of the position before (position 0: behind the anchor, i = 0).
struct DraftTable {
    int32_t id[DF_DRAFT_K][DF_SEL_TOPK];
    float   score[DF_DRAFT_K][DF_SEL_TOPK][DF_SEL_TOPK];
};

// Rows of one verify pass: a tree of drafts. Row 0 is the anchor; every other row continues the row `parent`, which stands before it.
struct VerifyPlan {
    int      rows = 0;
    int32_t  token[MAX_VERIFY_B]{};
    int8_t   parent[MAX_VERIFY_B]{};
    int8_t   at[MAX_VERIFY_B]{};       // position relative to the anchor
    uint32_t path[MAX_VERIFY_B]{};     // bit r: row r is this row or lies on the way to it
    static_assert(MAX_VERIFY_B <= 32);

    int add(int par, int32_t tok) {
        const int r = rows++;
        token[r]  = tok;
        parent[r] = (int8_t) par;
        at[r]     = (int8_t) (r ? at[par] + 1 : 0);
        path[r]   = (r ? path[par] : 0u) | 1u << r;
        return r;
    }
    // True when every row continues the one before it.
    bool chain() const { return rows == 0 || at[rows - 1] == rows - 1; }
    // The row that continues `row` with `tok`, or -1.
    int child(int row, int32_t tok) const {
        for (int r = row + 1; r < rows; ++r) if (parent[r] == row && token[r] == tok) return r;
        return -1;
    }
    // True when the pass holds any token behind `row`.
    bool has_child(int row) const {
        for (int r = row + 1; r < rows; ++r) if (parent[r] == row) return true;
        return false;
    }
};

// Supported GGUF matrix weight types (dispatched by gl_kernels.cuh)
inline bool is_supported_mat_type(uint32_t t) {
    switch (t) {
        case 0:  // F32
        case 1:  // F16
        case 2:  // Q4_0
        case 6:  // Q5_0
        case 7:  // Q5_1
        case 8:  // Q8_0
        case 12: // Q4_K
        case 13: // Q5_K
        case 14: // Q6_K
        case 16: // IQ2_XXS
        case 18: // IQ3_XXS
        case 20: // IQ4_NL
        case 21: // IQ3_S
        case 22: // IQ2_S
        case 23: // IQ4_XS
        case 30: // BF16
            return true;
        default:
            return false;
    }
}

// Supported CPU dequantization types (for token_embd.weight and 1D/small vectors)
inline bool is_supported_dequant_type(uint32_t t) {
    switch (t) {
        case 0:  // F32
        case 1:  // F16
        case 2:  // Q4_0
        case 6:  // Q5_0
        case 7:  // Q5_1
        case 8:  // Q8_0
        case 12: // Q4_K
        case 13: // Q5_K
        case 14: // Q6_K
        case 20: // IQ4_NL
        case 23: // IQ4_XS
        case 30: // BF16
            return true;
        default:
            return false;
    }
}

// Shared host/device helpers
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__CUDA__) || defined(__HIP__)
#define GL_HD __host__ __device__ __forceinline__
#else
#define GL_HD inline
#endif

// The random part of a sampled reply. The token at position `pos` is the one with the largest log p + noise(pos, token), which draws
// it from p (Gumbel-max). The noise comes from the seed alone, so the drafts can be ranked with the noise the target will meet, and
// the reply does not depend on what was drafted.
struct TokenNoise {
    uint64_t key = 0;
    GL_HD float operator()(size_t pos, int32_t token) const { return behind(at(pos), token); }
    GL_HD uint64_t at(size_t pos) const { return mix(key + 0x9E3779B97F4A7C15ull * (uint64_t) (pos + 1)); }
    static GL_HD float behind(uint64_t at_pos, int32_t token) {
        const uint64_t m = mix(at_pos ^ (uint64_t) (uint32_t) token) >> 11;      // u = m / 2^53, uniform
        const float e = m >> 52 ? -::log1pf(-(float) ((1ull << 53) - m) * 0x1p-53f) : -::logf(((float) m + 0.5f) * 0x1p-53f);
        return -::logf(e);
    }
    static GL_HD uint64_t mix(uint64_t x) {      // splitmix64
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
};

GL_HD float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(out);
#else
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

GL_HD float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

GL_HD uint16_t f32_to_fp16(float x) {
    uint32_t u = 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    u = __float_as_uint(x);
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000u;
        const int shift = 14 - exp;
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);   // NaN stays NaN
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t h = (static_cast<uint32_t>(exp) << 10) + ((mant + 0x1000u) >> 13);   // the rounding may carry into the exponent
    return static_cast<uint16_t>(sign | (h < 0x7C00u ? h : 0x7BFFu));
}

// Target architecture metadata loaded from GGUF
struct GlArch {
    int   n_layers       = NL;
    int   n_embd         = N;
    int   n_ff           = FF;
    int   n_head         = N_HEAD;
    int   n_kv           = N_KV;
    int   head_dim       = HD;
    int   vocab_size     = VOCAB;
    int   sliding_window = SW_WIN;
    float rms_eps        = RMS_EPS_DEFAULT;
    float rope_base      = ROPE_BASE_DEFAULT;
    float logit_scale    = LOGIT_SCALE_DEFAULT;
    float logit_softcap  = LOGIT_SOFTCAP_DEFAULT;
    int   bos_id         = BOS_ID;
    int   eos_id         = EOS_ID;
    int   eot_id         = EOT_ID;
    uint8_t sw_pattern[NL] = {}; // 1 = sliding_attention (RoPE interleaved), 0 = full_attention (NoPE)
    int   n_sw_layers    = 0;
    int   n_full_layers  = 0;

    void init_default_sw_pattern() {
        n_sw_layers = 0;
        n_full_layers = 0;
        for (int l = 0; l < NL; ++l) {
            sw_pattern[l] = ((l % 4) != 3) ? 1 : 0;
            if (sw_pattern[l]) ++n_sw_layers;
            else ++n_full_layers;
        }
    }
};

// DFlash-2 drafter metadata loaded from GGUF
struct DfArch {
    bool  enabled        = false;
    int   n_layers       = DF_NL;
    int   n_embd         = DF_N;
    int   n_ff           = DF_FF;
    int   n_head         = DF_N_HEAD;
    int   n_kv           = DF_N_KV;
    int   head_dim       = DF_HD;
    int   sliding_window = DF_SW_WIN;
    int   block_size     = DF_BLOCK_SIZE;
    int   conv_kernel    = 2;
    int   conv_groups    = 16;
    int   selector_rank  = DF_SEL_RANK;
    int   selector_topk  = DF_SEL_TOPK;
    int   mask_id        = MASK_ID;
    float rms_eps        = RMS_EPS_DEFAULT;
    float rope_base      = ROPE_BASE_DEFAULT;
    float logit_scale    = 1.0f;
    float logit_softcap  = 0.0f;
    int   target_layers[DF_N_TAPS] = {2, 14, 26, 38, 50}; // 1-based layer indices in GGUF
    std::vector<int32_t> head_ids;                        // the tokens the drafter's own output matrix knows; empty: all
};

// CPU dequantization helpers for host-resident token_embd.weight (supports Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32)
inline void dequant_row_q4_k(const uint8_t* src, float* dst, int n) {
    // block_q4_K: 2B fp16 d, 2B fp16 dmin, 12B scales, 128B qs = 144B per 256 elements
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 144;
        uint16_t hd, hdm;
        std::memcpy(&hd, b, 2);
        std::memcpy(&hdm, b + 2, 2);
        const float d    = fp16_to_f32(hd);
        const float dmin = fp16_to_f32(hdm);
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
        float* y = dst + i * 256;

        auto get_scale_min = [&](int j, uint8_t& s, uint8_t& m) {
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4)  | ((sc[j] >> 6) << 4);
            }
        };

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1, m1, s2, m2;
            get_scale_min(is + 0, s1, m1);
            get_scale_min(is + 1, s2, m2);
            const float d1 = d * s1, min1 = dmin * m1;
            const float d2 = d * s2, min2 = dmin * m2;
            const uint8_t* q = qs + (j >> 1);
            for (int l = 0; l < 32; ++l) y[j + l]      = d1 * (q[l] & 0xF) - min1;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4)  - min2;
            is += 2;
        }
    }
}

inline void dequant_row_q6_k(const uint8_t* src, float* dst, int n) {
    // block_q6_K: 128B ql, 64B qh, 16B scales (int8), 2B fp16 d = 210B per 256 elements
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 210;
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192);
        uint16_t hd;
        std::memcpy(&hd, b + 208, 2);
        const float d = fp16_to_f32(hd);
        float* y = dst + i * 256;

        for (int n128 = 0; n128 < 2; ++n128) {
            const uint8_t* qlp = ql + n128 * 64;
            const uint8_t* qhp = qh + n128 * 32;
            const int8_t*  scp = sc + n128 * 8;
            float* yp = y + n128 * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((qlp[l +  0] & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((qlp[l +  0] >> 4)  | (((qhp[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((qlp[l + 32] >> 4)  | (((qhp[l] >> 6) & 3) << 4)) - 32;
                yp[l +  0] = d * scp[is + 0] * q1;
                yp[l + 32] = d * scp[is + 2] * q2;
                yp[l + 64] = d * scp[is + 4] * q3;
                yp[l + 96] = d * scp[is + 6] * q4;
            }
        }
    }
}

inline void dequant_row_q8_0(const uint8_t* src, float* dst, int n) {
    // block_q8_0: 2B fp16 d + 32B int8 qs = 34B per 32 elements
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 34;
        uint16_t hd;
        std::memcpy(&hd, b, 2);
        const float d = fp16_to_f32(hd);
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        for (int j = 0; j < 32; ++j) dst[i * 32 + j] = d * qs[j];
    }
}

inline void dequant_row_q5_k(const uint8_t* src, float* dst, int n) {
    // block_q5_K: 2B fp16 d, 2B fp16 dmin, 12B scales, 32B qh, 128B qs = 176B per 256 elements
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 176;
        uint16_t hd, hdm;
        std::memcpy(&hd, b, 2);
        std::memcpy(&hdm, b + 2, 2);
        const float d    = fp16_to_f32(hd);
        const float dmin = fp16_to_f32(hdm);
        const uint8_t* sc = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48;
        float* y = dst + i * 256;

        auto get_scale_min = [&](int j, uint8_t& s, uint8_t& m) {
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4)  | ((sc[j] >> 6) << 4);
            }
        };

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s1, m1, s2, m2;
            get_scale_min(is + 0, s1, m1);
            get_scale_min(is + 1, s2, m2);
            const float d1 = d * s1, min1 = dmin * m1;
            const float d2 = d * s2, min2 = dmin * m2;
            const uint8_t* q = qs + (j >> 1);
            for (int l = 0; l < 32; ++l) {
                const int lo = (q[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                const int hi = (q[l] >> 4)  + ((qh[l] & u2) ? 16 : 0);
                y[j + l]      = d1 * lo - min1;
                y[j + 32 + l] = d2 * hi - min2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

inline void dequant_row_q4_0(const uint8_t* src, float* dst, int n) {
    // block_q4_0: 2B fp16 d + 16B qs = 18B per 32 elements
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 18;
        uint16_t hd;
        std::memcpy(&hd, b, 2);
        const float d = fp16_to_f32(hd);
        const uint8_t* qs = b + 2;
        float* y = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            y[j]      = ((int) (qs[j] & 0xF) - 8) * d;
            y[j + 16] = ((int) (qs[j] >> 4)  - 8) * d;
        }
    }
}

inline void dequant_row_q5_0(const uint8_t* src, float* dst, int n) {
    // block_q5_0: 2B fp16 d + 4B qh + 16B qs = 22B per 32 elements
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 22;
        uint16_t hd;
        uint32_t qh;
        std::memcpy(&hd, b, 2);
        std::memcpy(&qh, b + 2, 4);
        const float d = fp16_to_f32(hd);
        const uint8_t* qs = b + 6;
        float* y = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) & 1u) << 4;
            const int xh1 = ((qh >> (j + 16)) & 1u) << 4;
            y[j]      = (((int) (qs[j] & 0xF) | xh0) - 16) * d;
            y[j + 16] = (((int) (qs[j] >> 4)  | xh1) - 16) * d;
        }
    }
}

inline void dequant_row_q5_1(const uint8_t* src, float* dst, int n) {
    // block_q5_1: 2B fp16 d + 2B fp16 m + 4B qh + 16B qs = 24B per 32 elements
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 24;
        uint16_t hd, hm;
        uint32_t qh;
        std::memcpy(&hd, b, 2);
        std::memcpy(&hm, b + 2, 2);
        std::memcpy(&qh, b + 4, 4);
        const float d = fp16_to_f32(hd);
        const float m = fp16_to_f32(hm);
        const uint8_t* qs = b + 8;
        float* y = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) & 1u) << 4;
            const int xh1 = ((qh >> (j + 16)) & 1u) << 4;
            y[j]      = ((int) (qs[j] & 0xF) | xh0) * d + m;
            y[j + 16] = ((int) (qs[j] >> 4)  | xh1) * d + m;
        }
    }
}

inline const int8_t* kvalues_iq4nl_table() {
    static const int8_t tbl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return tbl;
}

inline void dequant_row_iq4_nl(const uint8_t* src, float* dst, int n) {
    // block_iq4_nl: 2B fp16 d + 16B qs = 18B per 32 elements
    const int8_t* kvals = kvalues_iq4nl_table();
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 18;
        uint16_t hd;
        std::memcpy(&hd, b, 2);
        const float d = fp16_to_f32(hd);
        const uint8_t* qs = b + 2;
        float* y = dst + i * 32;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * kvals[qs[j] & 0xF];
            y[j + 16] = d * kvals[qs[j] >> 4];
        }
    }
}

inline void dequant_row_iq4_xs(const uint8_t* src, float* dst, int n) {
    // block_iq4_xs: 2B fp16 d + 2B uint16 scales_h + 4B scales_l + 128B qs = 136B per 256 elements
    const int8_t* kvals = kvalues_iq4nl_table();
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b = src + (size_t) i * 136;
        uint16_t hd, scales_h;
        std::memcpy(&hd, b, 2);
        std::memcpy(&scales_h, b + 2, 2);
        const float d = fp16_to_f32(hd);
        const uint8_t* scales_l = b + 4;
        const uint8_t* qs = b + 8;
        float* y = dst + i * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF)
                         | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            const uint8_t* q = qs + ib * 16;
            for (int j = 0; j < 16; ++j) {
                y[ib * 32 + j]      = dl * kvals[q[j] & 0xF];
                y[ib * 32 + j + 16] = dl * kvals[q[j] >> 4];
            }
        }
    }
}

inline void dequant_row_generic(uint32_t ggml_type, const uint8_t* src, float* dst, int n) {
    switch (ggml_type) {
        case 0:  // F32
            std::memcpy(dst, src, (size_t) n * sizeof(float));
            return;
        case 1: { // F16
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < n; ++i) dst[i] = fp16_to_f32(p[i]);
            return;
        }
        case 2:  dequant_row_q4_0(src, dst, n);   return;
        case 6:  dequant_row_q5_0(src, dst, n);   return;
        case 7:  dequant_row_q5_1(src, dst, n);   return;
        case 8:  dequant_row_q8_0(src, dst, n);   return;
        case 12: dequant_row_q4_k(src, dst, n);   return;
        case 13: dequant_row_q5_k(src, dst, n);   return;
        case 14: dequant_row_q6_k(src, dst, n);   return;
        case 20: dequant_row_iq4_nl(src, dst, n); return;
        case 23: dequant_row_iq4_xs(src, dst, n); return;
        case 30: { // BF16
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
            return;
        }
        default:
            throw std::runtime_error("gl_config: unsupported dequant ggml_type=" + std::to_string(ggml_type));
    }
}

// Nearest BF16, ties to even.
inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One row of any type is_supported_dequant_type accepts, as the BF16 the DFlash-2 selector kernel reads.
// A BF16 row is copied bit for bit.
inline void dequant_row_bf16(uint32_t ggml_type, const uint8_t* src, uint16_t* dst, int n) {
    if (ggml_type == 30) {
        std::memcpy(dst, src, (size_t) n * sizeof(uint16_t));
        return;
    }
    if (n <= 4096) {
        float f[4096];
        dequant_row_generic(ggml_type, src, f, n);
        for (int i = 0; i < n; ++i) dst[i] = f32_to_bf16(f[i]);
        return;
    }
    std::vector<float> f((size_t) n);
    dequant_row_generic(ggml_type, src, f.data(), n);
    for (int i = 0; i < n; ++i) dst[i] = f32_to_bf16(f[(size_t) i]);
}

// Muse-Glimmer applies weightless RMSNorm directly to input token embeddings
// (replaces sqrt(hidden_size) scaling used by Gemma-family models).
inline void apply_rms_norm_unit(float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += (double) x[i] * (double) x[i];
    const float inv = 1.0f / std::sqrt((float) (sum / (double) n) + eps);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// Host-side reference for DFlash-2 dynamic conv (used by CPU unit tests)
inline void dflash_conv_cpu(const float* x, const float* delta, const float* base,
                            float* y, int rows, int H, int side) {
    for (int b = 0; b < rows; ++b) {
        for (int c = 0; c < H; ++c) {
            const size_t i = (size_t) b * H + c;
            const float* d  = delta + (size_t) b * DF_CONV_PROJ + side * 832 + (c >> 4);
            const float* bk = base + side * 2 * H + c;
            const float a = (bk[0] + d[0]) * x[i];
            const float p = (b == 0) ? 0.0f : ((bk[H] + d[416]) * x[i - H]);
            y[i] = a + p;
        }
    }
}

}  // namespace fnx::gl
