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
static_assert(NCARD == 2 || NCARD == 4, "strata-split-glimmer supports 2 or 4 cards");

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

// Tensor-parallel per-card geometry (clean divisibility for NCARD=2; N_KV=2 -> 1 KV head/card on 2 cards)
constexpr int N_HEAD_CARD   = N_HEAD / NCARD;
static_assert(N_HEAD % NCARD == 0, "N_HEAD must divide evenly across NCARD");
constexpr int N_KV_CARD     = (N_KV >= NCARD && (N_KV % NCARD) == 0) ? (N_KV / NCARD) : N_KV;
constexpr bool KV_SHARDED   = (N_KV >= NCARD && (N_KV % NCARD) == 0);
constexpr int Q_DIM_CARD    = N_HEAD_CARD * HD;   // 2048 on 2 cards (8 * 256)
constexpr int KV_DIM_CARD   = N_KV_CARD * HD;     // 128 on 2 cards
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
constexpr int PREFILL_MAX_B  = 128;
constexpr int MAX_VERIFY_B   = DF_BLOCK_SIZE;     // 16

// Canonical model constants
constexpr float RMS_EPS_DEFAULT       = 1e-5f;
constexpr float ROPE_BASE_DEFAULT     = 500000.0f;
constexpr float LOGIT_SCALE_DEFAULT   = 0.1961161345243454f;
constexpr float LOGIT_SOFTCAP_DEFAULT = 20.0f;

// Shared host/device helpers
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GL_HD __host__ __device__ __forceinline__
#else
#define GL_HD inline
#endif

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
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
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

inline void dequant_row_generic(uint32_t ggml_type, const uint8_t* src, float* dst, int n) {
    if (ggml_type == 12) { // Q4_K
        dequant_row_q4_k(src, dst, n);
    } else if (ggml_type == 14) { // Q6_K
        dequant_row_q6_k(src, dst, n);
    } else if (ggml_type == 8) { // Q8_0
        dequant_row_q8_0(src, dst, n);
    } else if (ggml_type == 0) { // F32
        std::memcpy(dst, src, (size_t) n * sizeof(float));
    } else if (ggml_type == 1) { // F16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int i = 0; i < n; ++i) dst[i] = fp16_to_f32(p[i]);
    } else if (ggml_type == 30) { // BF16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (int i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
    } else {
        throw std::runtime_error("gl_config: unsupported embedding ggml_type=" + std::to_string(ggml_type));
    }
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
