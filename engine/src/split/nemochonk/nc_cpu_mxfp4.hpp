// AVX-512 VNNI concurrent CPU computation for GTT-spilled Split-MXFP4 experts (Ryzen 7 7700 / Zen 4+).
// Computes h = clamped_relu_sqr(W_up * x_q8) -> u8[0..255] -> y = W_dn * h directly from host RAM slabs
// (1.6 MiB weights stay in RAM; only 768-dim latents = 3 KiB cross PCIe).
// Includes a lock-free mailbox protocol safe inside HIP Graph replay (zero host syncs).
#pragma once

#include "nc_config.hpp"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace fnx::nc {

// Lock-free GPU <-> CPU mailbox stored in coherent pinned host memory (hipHostMallocMapped).
// One slot per MoE layer / card, supporting up to MAX_VERIFY_B * TOPK routed pairs.
struct alignas(64) CpuMoeMailbox {
    static constexpr int MAX_PAIRS = MAX_VERIFY_B * TOPK;
    // Written by GPU (k_cpu_moe_kick), read by CPU worker pool:
    alignas(64) uint64_t req_seq;
    int32_t batch_b;
    int32_t n_miss;
    int32_t miss_pair[MAX_PAIRS];   // index in [0, B * TOPK)
    uint64_t miss_off[MAX_PAIRS];   // byte offset into ec.h_pool (slot start: up at +0, dn at +EXP_UP_BYTES)
    float   miss_w[MAX_PAIRS];      // router weight
    int8_t  lat_xq[MAX_VERIFY_B * MOE_LATENT];
    float   lat_xd[MAX_VERIFY_B * EXP_UP_NB];
    // Written by CPU worker pool, read by GPU (k_cpu_moe_wait_accum):
    alignas(64) uint64_t done_seq;
    alignas(64) float   out_y[MAX_PAIRS * MOE_LATENT];  // already scaled by miss_w[i]
};

namespace cpu_mxfp4_detail {

// Pre-swizzle 2 consecutive Q8_1 blocks (64 elems) into [b0:0..15, b1:0..15, b0:16..31, b1:16..31]
// so a single 256-bit MXFP4 qs load + _mm512_shuffle_epi8 matches x lanes with ZERO cross-lane permutes!
inline void swizzle_q8_pairs(const int8_t* xq, int nb, int8_t* out_swiz) {
    for (int b = 0; b < nb; b += 2) {
        const int8_t* b0 = xq + (size_t) b * 32;
        const int8_t* b1 = xq + (size_t) (b + 1) * 32;
        int8_t* dst = out_swiz + (size_t) b * 32;
        std::memcpy(dst + 0,  b0 + 0,  16);
        std::memcpy(dst + 16, b1 + 0,  16);
        std::memcpy(dst + 32, b0 + 16, 16);
        std::memcpy(dst + 48, b1 + 16, 16);
    }
}

inline void swizzle_u8_pairs(const uint8_t* xq, int nb, uint8_t* out_swiz) {
    swizzle_q8_pairs(reinterpret_cast<const int8_t*>(xq), nb, reinterpret_cast<int8_t*>(out_swiz));
}

inline void precompute_sum_x12(const int8_t* xq, int nb, int32_t* sum_x12) {
    for (int b = 0; b < nb; ++b) {
        int32_t s = 0;
        const int8_t* xb = xq + (size_t) b * 32;
        for (int i = 0; i < 32; ++i) s += (int32_t) xb[i];
        sum_x12[b] = s * 12;
    }
}

// Scalar reference for Split-MXFP4 x Q8_1 dot product (used as fallback & unit test cross-check)
inline float dot_mxfp4_q8_scalar(const uint8_t* qs_row, const uint8_t* sc_row,
                                 const int8_t* xq, const float* xd, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* q = qs_row + (size_t) b * 16;
        const int8_t*  x = xq + (size_t) b * 32;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += (int32_t) mxfp4_kval(q[j] & 0x0Fu) * (int32_t) x[j];
            isum += (int32_t) mxfp4_kval(q[j] >> 4)    * (int32_t) x[j + 16];
        }
        acc += (float) isum * (e8m0_to_fp32_half(sc_row[b]) * xd[b]);
    }
    return acc;
}

inline float dot_mxfp4_u8_scalar(const uint8_t* qs_row, const uint8_t* sc_row,
                                 const uint8_t* xq, const float* xd, int nb) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* q = qs_row + (size_t) b * 16;
        const uint8_t* x = xq + (size_t) b * 32;
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += (int32_t) mxfp4_kval(q[j] & 0x0Fu) * (int32_t) x[j];
            isum += (int32_t) mxfp4_kval(q[j] >> 4)    * (int32_t) x[j + 16];
        }
        acc += (float) isum * (e8m0_to_fp32_half(sc_row[b]) * xd[b]);
    }
    return acc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
// Runtime CPUID checks so the binary stays safe on both AVX-512 VNNI and AVX2-only CPUs.
inline bool cpu_has_avx512_vnni() {
    static const bool has = []() -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512vnni");
    }();
    return has;
}

inline bool cpu_has_avx2() {
    static const bool has = []() -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }();
    return has;
}

// Fast pair horizontal reduction of 8x int32: lanes 0..3 -> d0, lanes 4..7 -> d1 (avoids slow phaddd).
__attribute__((target("avx2")))
inline void hsum_pair_256(__m256i sum8, int32_t& d0, int32_t& d1) {
    const __m128i s0 = _mm256_castsi256_si128(sum8);
    const __m128i s1 = _mm256_extracti128_si256(sum8, 1);
    const __m128i t0 = _mm_unpacklo_epi32(s0, s1);
    const __m128i t1 = _mm_unpackhi_epi32(s0, s1);
    const __m128i u  = _mm_add_epi32(t0, t1);
    const __m128i v  = _mm_add_epi32(u, _mm_shuffle_epi32(u, _MM_SHUFFLE(1, 0, 3, 2)));
    d0 = _mm_cvtsi128_si32(v);
    d1 = _mm_extract_epi32(v, 1);
}

// AVX-512 VNNI: Split-MXFP4 (w+12 in [0..24], unsigned) x swizzled Q8_1 (signed int8)
// Subtract 12 * sum(x_blk) per 32-element block -> ZERO bias error, 1 vpdpbusd per 64 weights!
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline float dot_mxfp4_q8_avx512vnni(const uint8_t* qs_row, const uint8_t* sc_row,
                                     const int8_t* x_swiz, const float* xd,
                                     const int32_t* sum_x12, int nb) {
    static constexpr int8_t LUT_P12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0
    };
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_P12)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i zero512 = _mm512_setzero_si512();

    float acc = 0.0f;
    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i lo   = _mm256_and_si256(q256, mask0f);
        const __m256i hi   = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f);
        const __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        const __m512i w_u8 = _mm512_shuffle_epi8(lut512, q512);
        const __m512i xv   = _mm512_loadu_si512(x_swiz + (size_t) b * 32);
        const __m512i dp   = _mm512_dpbusd_epi32(zero512, w_u8, xv);
        const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(dp), _mm512_extracti64x4_epi64(dp, 1));
        int32_t d0 = 0, d1 = 0;
        hsum_pair_256(sum8, d0, d1);
        d0 -= sum_x12[b];
        d1 -= sum_x12[b + 1];
        acc += (float) d0 * (e8m0_to_fp32_half(sc_row[b])     * xd[b]);
        acc += (float) d1 * (e8m0_to_fp32_half(sc_row[b + 1]) * xd[b + 1]);
    }
    return acc;
}

// Multi-token AVX-512 VNNI: unpack each 64-weight MXFP4 block ONCE across all glen tokens sharing an expert.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline void dot_mxfp4_q8_multi_avx512vnni(const uint8_t* qs_row, const uint8_t* sc_row,
                                          const int8_t* const* x_swiz, const float* const* xd,
                                          const int32_t* const* sum_x12, int glen, int nb, float* out_dots) {
    static constexpr int8_t LUT_P12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0
    };
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_P12)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i zero512 = _mm512_setzero_si512();
    for (int k = 0; k < glen; ++k) out_dots[k] = 0.0f;

    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i lo   = _mm256_and_si256(q256, mask0f);
        const __m256i hi   = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f);
        const __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        const __m512i w_u8 = _mm512_shuffle_epi8(lut512, q512);
        const float sw0 = e8m0_to_fp32_half(sc_row[b]);
        const float sw1 = e8m0_to_fp32_half(sc_row[b + 1]);
        for (int k = 0; k < glen; ++k) {
            const __m512i xv   = _mm512_loadu_si512(x_swiz[k] + (size_t) b * 32);
            const __m512i dp   = _mm512_dpbusd_epi32(zero512, w_u8, xv);
            const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(dp), _mm512_extracti64x4_epi64(dp, 1));
            int32_t d0 = 0, d1 = 0;
            hsum_pair_256(sum8, d0, d1);
            d0 -= sum_x12[k][b];
            d1 -= sum_x12[k][b + 1];
            out_dots[k] += (float) d0 * (sw0 * xd[k][b]);
            out_dots[k] += (float) d1 * (sw1 * xd[k][b + 1]);
        }
    }
}

// AVX-512 VNNI: swizzled unsigned u8 [0..255] x signed MXFP4 (ZERO offset subtraction!)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline float dot_mxfp4_u8_avx512vnni(const uint8_t* qs_row, const uint8_t* sc_row,
                                     const uint8_t* h_swiz, const float* hd, int nb) {
    static constexpr int8_t LUT_S[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_S)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i zero512 = _mm512_setzero_si512();

    float acc = 0.0f;
    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i lo   = _mm256_and_si256(q256, mask0f);
        const __m256i hi   = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f);
        const __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        const __m512i w_i8 = _mm512_shuffle_epi8(lut512, q512);
        const __m512i hv   = _mm512_loadu_si512(h_swiz + (size_t) b * 32);
        const __m512i dp   = _mm512_dpbusd_epi32(zero512, hv, w_i8);
        const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(dp), _mm512_extracti64x4_epi64(dp, 1));
        int32_t d0 = 0, d1 = 0;
        hsum_pair_256(sum8, d0, d1);
        acc += (float) d0 * (e8m0_to_fp32_half(sc_row[b])     * hd[b]);
        acc += (float) d1 * (e8m0_to_fp32_half(sc_row[b + 1]) * hd[b + 1]);
    }
    return acc;
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
inline void dot_mxfp4_u8_multi_avx512vnni(const uint8_t* qs_row, const uint8_t* sc_row,
                                          const uint8_t* const* h_swiz, const float* const* hd,
                                          int glen, int nb, float* out_dots) {
    static constexpr int8_t LUT_S[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_S)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i zero512 = _mm512_setzero_si512();
    for (int k = 0; k < glen; ++k) out_dots[k] = 0.0f;

    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i lo   = _mm256_and_si256(q256, mask0f);
        const __m256i hi   = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f);
        const __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        const __m512i w_i8 = _mm512_shuffle_epi8(lut512, q512);
        const float sw0 = e8m0_to_fp32_half(sc_row[b]);
        const float sw1 = e8m0_to_fp32_half(sc_row[b + 1]);
        for (int k = 0; k < glen; ++k) {
            const __m512i hv   = _mm512_loadu_si512(h_swiz[k] + (size_t) b * 32);
            const __m512i dp   = _mm512_dpbusd_epi32(zero512, hv, w_i8);
            const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(dp), _mm512_extracti64x4_epi64(dp, 1));
            int32_t d0 = 0, d1 = 0;
            hsum_pair_256(sum8, d0, d1);
            out_dots[k] += (float) d0 * (sw0 * hd[k][b]);
            out_dots[k] += (float) d1 * (sw1 * hd[k][b + 1]);
        }
    }
}

// AVX2 fallback (Zen 3 / non-AVX512 x86-64): exact int16 pmaddubsw (max |2*24*127|=6096 << 32767, zero saturation).
__attribute__((target("avx2")))
inline float dot_mxfp4_q8_avx2(const uint8_t* qs_row, const uint8_t* sc_row,
                               const int8_t* x_swiz, const float* xd,
                               const int32_t* sum_x12, int nb) {
    static constexpr int8_t LUT_P12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0
    };
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_P12)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    float acc = 0.0f;
    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i w_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q256, mask0f));
        const __m256i w_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f));
        const __m256i x_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_swiz + (size_t) b * 32));
        const __m256i x_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_swiz + (size_t) b * 32 + 32));
        const __m256i p16  = _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, x_lo), _mm256_maddubs_epi16(w_hi, x_hi));
        const __m256i sum8 = _mm256_madd_epi16(p16, ones16);
        int32_t d0 = 0, d1 = 0;
        hsum_pair_256(sum8, d0, d1);
        d0 -= sum_x12[b];
        d1 -= sum_x12[b + 1];
        acc += (float) d0 * (e8m0_to_fp32_half(sc_row[b])     * xd[b]);
        acc += (float) d1 * (e8m0_to_fp32_half(sc_row[b + 1]) * xd[b + 1]);
    }
    return acc;
}

__attribute__((target("avx2")))
inline void dot_mxfp4_q8_multi_avx2(const uint8_t* qs_row, const uint8_t* sc_row,
                                    const int8_t* const* x_swiz, const float* const* xd,
                                    const int32_t* const* sum_x12, int glen, int nb, float* out_dots) {
    static constexpr int8_t LUT_P12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0
    };
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_P12)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int k = 0; k < glen; ++k) out_dots[k] = 0.0f;

    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i w_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q256, mask0f));
        const __m256i w_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f));
        const float sw0 = e8m0_to_fp32_half(sc_row[b]);
        const float sw1 = e8m0_to_fp32_half(sc_row[b + 1]);
        for (int k = 0; k < glen; ++k) {
            const __m256i x_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_swiz[k] + (size_t) b * 32));
            const __m256i x_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_swiz[k] + (size_t) b * 32 + 32));
            const __m256i p16  = _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, x_lo), _mm256_maddubs_epi16(w_hi, x_hi));
            const __m256i sum8 = _mm256_madd_epi16(p16, ones16);
            int32_t d0 = 0, d1 = 0;
            hsum_pair_256(sum8, d0, d1);
            d0 -= sum_x12[k][b];
            d1 -= sum_x12[k][b + 1];
            out_dots[k] += (float) d0 * (sw0 * xd[k][b]);
            out_dots[k] += (float) d1 * (sw1 * xd[k][b + 1]);
        }
    }
}

// AVX2 fallback for Down projection: unsigned h in [0..255] x signed MXFP4 in [-12..12] (max |2*255*12|=6120 << 32767).
__attribute__((target("avx2")))
inline float dot_mxfp4_u8_avx2(const uint8_t* qs_row, const uint8_t* sc_row,
                               const uint8_t* h_swiz, const float* hd, int nb) {
    static constexpr int8_t LUT_S[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_S)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    float acc = 0.0f;
    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i w_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q256, mask0f));
        const __m256i w_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f));
        const __m256i h_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h_swiz + (size_t) b * 32));
        const __m256i h_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h_swiz + (size_t) b * 32 + 32));
        const __m256i p16  = _mm256_add_epi16(_mm256_maddubs_epi16(h_lo, w_lo), _mm256_maddubs_epi16(h_hi, w_hi));
        const __m256i sum8 = _mm256_madd_epi16(p16, ones16);
        int32_t d0 = 0, d1 = 0;
        hsum_pair_256(sum8, d0, d1);
        acc += (float) d0 * (e8m0_to_fp32_half(sc_row[b])     * hd[b]);
        acc += (float) d1 * (e8m0_to_fp32_half(sc_row[b + 1]) * hd[b + 1]);
    }
    return acc;
}

__attribute__((target("avx2")))
inline void dot_mxfp4_u8_multi_avx2(const uint8_t* qs_row, const uint8_t* sc_row,
                                    const uint8_t* const* h_swiz, const float* const* hd,
                                    int glen, int nb, float* out_dots) {
    static constexpr int8_t LUT_S[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(LUT_S)));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int k = 0; k < glen; ++k) out_dots[k] = 0.0f;

    for (int b = 0; b < nb; b += 2) {
        const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_row + (size_t) b * 16));
        const __m256i w_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(q256, mask0f));
        const __m256i w_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask0f));
        const float sw0 = e8m0_to_fp32_half(sc_row[b]);
        const float sw1 = e8m0_to_fp32_half(sc_row[b + 1]);
        for (int k = 0; k < glen; ++k) {
            const __m256i h_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h_swiz[k] + (size_t) b * 32));
            const __m256i h_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h_swiz[k] + (size_t) b * 32 + 32));
            const __m256i p16  = _mm256_add_epi16(_mm256_maddubs_epi16(h_lo, w_lo), _mm256_maddubs_epi16(h_hi, w_hi));
            const __m256i sum8 = _mm256_madd_epi16(p16, ones16);
            int32_t d0 = 0, d1 = 0;
            hsum_pair_256(sum8, d0, d1);
            out_dots[k] += (float) d0 * (sw0 * hd[k][b]);
            out_dots[k] += (float) d1 * (sw1 * hd[k][b + 1]);
        }
    }
}
#else
inline bool cpu_has_avx512_vnni() { return false; }
inline bool cpu_has_avx2() { return false; }
#endif

}  // namespace cpu_mxfp4_detail

// Compute one Split-MXFP4 expert directly from host slab:
//   h = clamped_relu_sqr(W_up * lat_q8) -> u8 Q8_1 (32-elem blocks) -> y = weight * (W_dn * h)
inline void compute_mxfp4_expert_cpu(
    const uint8_t* up_slab, const uint8_t* dn_slab,
    const int8_t* lat_xq, const float* lat_xd,
    float weight, float* out_y,
    uint8_t* h_u8_scratch, float* h_d_scratch,
    bool use_simd = true) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    const bool vnni = use_simd && cpu_mxfp4_detail::cpu_has_avx512_vnni();
    const bool avx2 = use_simd && !vnni && cpu_mxfp4_detail::cpu_has_avx2();
#else
    (void) use_simd;
    const bool vnni = false;
    const bool avx2 = false;
#endif
    const bool simd = vnni || avx2;
    alignas(64) int8_t  lat_swiz[MOE_LATENT];
    alignas(64) int32_t sum_x12[EXP_UP_NB];
    alignas(64) uint8_t h_swiz[FF_EXP_CARD];
    if (simd) {
        cpu_mxfp4_detail::swizzle_q8_pairs(lat_xq, EXP_UP_NB, lat_swiz);
        cpu_mxfp4_detail::precompute_sum_x12(lat_xq, EXP_UP_NB, sum_x12);
    }

    const uint8_t* up_sc_base = up_slab + EXP_UP_QS_BYTES;
    const uint8_t* dn_sc_base = dn_slab + EXP_DN_QS_BYTES;

    // Up + Clamped ReLU^2 -> unsigned uint8[0..255] per 32-element block
    for (int b = 0; b < EXP_DN_NB; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int r = b * 32 + j;
            const uint8_t* qs_row = up_slab + (size_t) r * EXP_UP_QS_ROW_BYTES;
            const uint8_t* sc_row = up_sc_base + (size_t) r * EXP_UP_NB;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
            const float dot = vnni
                ? cpu_mxfp4_detail::dot_mxfp4_q8_avx512vnni(qs_row, sc_row, lat_swiz, lat_xd, sum_x12, EXP_UP_NB)
                : (avx2
                    ? cpu_mxfp4_detail::dot_mxfp4_q8_avx2(qs_row, sc_row, lat_swiz, lat_xd, sum_x12, EXP_UP_NB)
                    : cpu_mxfp4_detail::dot_mxfp4_q8_scalar(qs_row, sc_row, lat_xq, lat_xd, EXP_UP_NB));
#else
            const float dot = cpu_mxfp4_detail::dot_mxfp4_q8_scalar(qs_row, sc_row, lat_xq, lat_xd, EXP_UP_NB);
#endif
            const float v = clamped_relu_sqr(dot);
            vals[j] = v;
            if (v > amax) amax = v;
        }
        const float d = amax * (1.0f / 255.0f);
        const float inv_d = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
        h_d_scratch[b] = d;
        uint8_t* dst = h_u8_scratch + (size_t) b * 32;
        for (int j = 0; j < 32; ++j) {
            int q = (int) std::lrintf(vals[j] * inv_d);
            if (q < 0) q = 0;
            if (q > 255) q = 255;
            dst[j] = (uint8_t) q;
        }
    }

    if (simd) {
        cpu_mxfp4_detail::swizzle_u8_pairs(h_u8_scratch, EXP_DN_NB, h_swiz);
    }

    // Down * weight
    for (int r = 0; r < MOE_LATENT; ++r) {
        const uint8_t* qs_row = dn_slab + (size_t) r * EXP_DN_QS_ROW_BYTES;
        const uint8_t* sc_row = dn_sc_base + (size_t) r * EXP_DN_NB;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
        const float dot = vnni
            ? cpu_mxfp4_detail::dot_mxfp4_u8_avx512vnni(qs_row, sc_row, h_swiz, h_d_scratch, EXP_DN_NB)
            : (avx2
                ? cpu_mxfp4_detail::dot_mxfp4_u8_avx2(qs_row, sc_row, h_swiz, h_d_scratch, EXP_DN_NB)
                : cpu_mxfp4_detail::dot_mxfp4_u8_scalar(qs_row, sc_row, h_u8_scratch, h_d_scratch, EXP_DN_NB));
#else
        const float dot = cpu_mxfp4_detail::dot_mxfp4_u8_scalar(qs_row, sc_row, h_u8_scratch, h_d_scratch, EXP_DN_NB);
#endif
        out_y[r] = dot * weight;
    }
}

// Persistent worker threadpool polling a card's coherent CpuMoeMailbox during active decode/verify steps.
// Parks on condition_variable when idle (0% CPU usage between requests).
class CpuMoeWorker {
public:
    CpuMoeWorker() = default;
    ~CpuMoeWorker() { stop(); }
    CpuMoeWorker(const CpuMoeWorker&) = delete;
    CpuMoeWorker& operator=(const CpuMoeWorker&) = delete;

    void start(CpuMoeMailbox* mb,
               const uint8_t* h_pool,
               size_t h_pool_bytes,
               int n_workers = 6) {
        stop();
        mb_ = mb;
        h_pool_ = h_pool;
        h_pool_bytes_ = h_pool_bytes;
        if (n_workers < 1) n_workers = 1;
        n_workers_ = n_workers;
        last_seq_ = __atomic_load_n(&mb_->req_seq, __ATOMIC_ACQUIRE);
        quit_.store(false, std::memory_order_release);
        active_.store(false, std::memory_order_release);
        sub_pending_.store(0, std::memory_order_release);
        sub_epoch_.store(0, std::memory_order_release);
        sleeping_helpers_.store(0, std::memory_order_release);
        coord_parked_ = false;
        // Primary coordinator thread polls the mailbox; helper threads split rows / experts in parallel.
        helpers_.reserve((size_t) std::max(0, n_workers_ - 1));
        for (int wi = 1; wi < n_workers_; ++wi) {
            helpers_.emplace_back([this, wi]() { helper_loop(wi); });
        }
        coord_ = std::thread([this]() { coord_loop(); });
    }

    void set_active(bool on) {
        if (!mb_) return;
        const bool was = active_.exchange(on, std::memory_order_acq_rel);
        if (on && !was) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }

    // Forgets a request nobody waits for any more (the pass that made it failed). The card must be idle.
    void drop_pending() {
        if (!coord_.joinable()) return;
        set_active(false);
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return coord_parked_; });
        last_seq_ = __atomic_load_n(&mb_->req_seq, __ATOMIC_ACQUIRE);
        __atomic_store_n(&mb_->done_seq, last_seq_, __ATOMIC_RELEASE);
    }

    void stop() {
        if (!coord_.joinable() && helpers_.empty()) return;
        quit_.store(true, std::memory_order_release);
        active_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        if (coord_.joinable()) coord_.join();
        for (auto& t : helpers_) {
            if (t.joinable()) t.join();
        }
        helpers_.clear();
    }

    uint64_t jobs_done() const { return jobs_done_.load(std::memory_order_relaxed); }

private:
    void run_task_range(int wi) {
        const int n_miss = cur_n_miss_;
        if (n_miss <= 0) return;
        if (!h_pool_ || h_pool_bytes_ < EXP_SLOT_BYTES) {
            if (wi == 0 && n_miss <= CpuMoeMailbox::MAX_PAIRS) {
                std::memset(mb_->out_y, 0, (size_t) n_miss * MOE_LATENT * sizeof(float));
            }
            return;
        }
        const bool vnni = cpu_mxfp4_detail::cpu_has_avx512_vnni();
        const bool avx2 = !vnni && cpu_mxfp4_detail::cpu_has_avx2();
        const bool simd = vnni || avx2;
        const uint64_t max_valid_off = (uint64_t) (h_pool_bytes_ - EXP_SLOT_BYTES);

        // Phase 1: Up + Clamped ReLU^2 grouped by unique expert slab (reads DDR5 weights once per unique expert!)
        const int n_grp = cur_n_grp_;
        const int total_up = n_grp * EXP_DN_NB;
        for (int idx = wi; idx < total_up; idx += n_workers_) {
            const int g = idx / EXP_DN_NB;
            const int b = idx % EXP_DN_NB;
            const uint64_t off = grp_off_[g];
            const int glen = grp_len_[g];
            if (off > max_valid_off) {
                for (int k = 0; k < glen; ++k) {
                    const int mi = grp_mi_[g][k];
                    h_d_[mi][b] = 0.0f;
                    std::memset(h_u8_[mi] + (size_t) b * 32, 0, 32);
                }
                continue;
            }
            const uint8_t* up_slab = h_pool_ + off;
            const uint8_t* up_sc   = up_slab + EXP_UP_QS_BYTES;

            if (glen == 1) {
                const int mi  = grp_mi_[g][0];
                const int tok = mb_->miss_pair[mi] / TOPK;
                if (tok < 0 || tok >= MAX_VERIFY_B) {
                    h_d_[mi][b] = 0.0f;
                    std::memset(h_u8_[mi] + (size_t) b * 32, 0, 32);
                    continue;
                }
                const int8_t*  lat_xq = mb_->lat_xq + (size_t) tok * MOE_LATENT;
                const float*   lat_xd = mb_->lat_xd + (size_t) tok * EXP_UP_NB;
                const int8_t*  lat_sw = tok_lat_swiz_[tok];
                const int32_t* s12    = tok_sum_x12_[tok];

                float vals[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const int r = b * 32 + j;
                    const uint8_t* qs_row = up_slab + (size_t) r * EXP_UP_QS_ROW_BYTES;
                    const uint8_t* sc_row = up_sc + (size_t) r * EXP_UP_NB;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
                    const float dot = vnni
                        ? cpu_mxfp4_detail::dot_mxfp4_q8_avx512vnni(qs_row, sc_row, lat_sw, lat_xd, s12, EXP_UP_NB)
                        : (avx2
                            ? cpu_mxfp4_detail::dot_mxfp4_q8_avx2(qs_row, sc_row, lat_sw, lat_xd, s12, EXP_UP_NB)
                            : cpu_mxfp4_detail::dot_mxfp4_q8_scalar(qs_row, sc_row, lat_xq, lat_xd, EXP_UP_NB));
#else
                    const float dot = cpu_mxfp4_detail::dot_mxfp4_q8_scalar(qs_row, sc_row, lat_xq, lat_xd, EXP_UP_NB);
#endif
                    const float v = clamped_relu_sqr(dot);
                    vals[j] = v;
                    if (v > amax) amax = v;
                }
                const float d = amax * (1.0f / 255.0f);
                const float inv_d = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
                h_d_[mi][b] = d;
                uint8_t* dst = h_u8_[mi] + (size_t) b * 32;
                for (int j = 0; j < 32; ++j) {
                    int q = (int) std::lrintf(vals[j] * inv_d);
                    if (q < 0) q = 0;
                    if (q > 255) q = 255;
                    dst[j] = (uint8_t) q;
                }
            } else {
                int valid_mi[MAX_VERIFY_B];
                const int8_t*  ptrs_xq[MAX_VERIFY_B];
                const int8_t*  ptrs_sw[MAX_VERIFY_B];
                const float*   ptrs_xd[MAX_VERIFY_B];
                const int32_t* ptrs_s12[MAX_VERIFY_B];
                int n_val = 0;
                for (int k = 0; k < glen; ++k) {
                    const int mi  = grp_mi_[g][k];
                    const int tok = mb_->miss_pair[mi] / TOPK;
                    if (tok < 0 || tok >= MAX_VERIFY_B) {
                        h_d_[mi][b] = 0.0f;
                        std::memset(h_u8_[mi] + (size_t) b * 32, 0, 32);
                        continue;
                    }
                    valid_mi[n_val] = mi;
                    ptrs_xq[n_val]  = mb_->lat_xq + (size_t) tok * MOE_LATENT;
                    ptrs_sw[n_val]  = tok_lat_swiz_[tok];
                    ptrs_xd[n_val]  = mb_->lat_xd + (size_t) tok * EXP_UP_NB;
                    ptrs_s12[n_val] = tok_sum_x12_[tok];
                    ++n_val;
                }
                if (n_val == 0) continue;
                float vals[MAX_VERIFY_B][32];
                float amax[MAX_VERIFY_B]{};
                float dots[MAX_VERIFY_B];
                for (int j = 0; j < 32; ++j) {
                    const int r = b * 32 + j;
                    const uint8_t* qs_row = up_slab + (size_t) r * EXP_UP_QS_ROW_BYTES;
                    const uint8_t* sc_row = up_sc + (size_t) r * EXP_UP_NB;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
                    if (vnni) {
                        cpu_mxfp4_detail::dot_mxfp4_q8_multi_avx512vnni(qs_row, sc_row, ptrs_sw, ptrs_xd, ptrs_s12, n_val, EXP_UP_NB, dots);
                    } else if (avx2) {
                        cpu_mxfp4_detail::dot_mxfp4_q8_multi_avx2(qs_row, sc_row, ptrs_sw, ptrs_xd, ptrs_s12, n_val, EXP_UP_NB, dots);
                    } else {
                        for (int k = 0; k < n_val; ++k) {
                            dots[k] = cpu_mxfp4_detail::dot_mxfp4_q8_scalar(qs_row, sc_row, ptrs_xq[k], ptrs_xd[k], EXP_UP_NB);
                        }
                    }
#else
                    for (int k = 0; k < n_val; ++k) {
                        dots[k] = cpu_mxfp4_detail::dot_mxfp4_q8_scalar(qs_row, sc_row, ptrs_xq[k], ptrs_xd[k], EXP_UP_NB);
                    }
#endif
                    for (int k = 0; k < n_val; ++k) {
                        const float v = clamped_relu_sqr(dots[k]);
                        vals[k][j] = v;
                        if (v > amax[k]) amax[k] = v;
                    }
                }
                for (int k = 0; k < n_val; ++k) {
                    const int mi = valid_mi[k];
                    const float d = amax[k] * (1.0f / 255.0f);
                    const float inv_d = (amax[k] > 0.0f) ? (255.0f / amax[k]) : 0.0f;
                    h_d_[mi][b] = d;
                    uint8_t* dst = h_u8_[mi] + (size_t) b * 32;
                    for (int j = 0; j < 32; ++j) {
                        int q = (int) std::lrintf(vals[k][j] * inv_d);
                        if (q < 0) q = 0;
                        if (q > 255) q = 255;
                        dst[j] = (uint8_t) q;
                    }
                }
            }
        }
        // Simple spin barrier between Up and Down phases
        phase_arrive();

        // Swizzle h_u8_[mi] in parallel (1 task per miss)
        if (simd) {
            for (int mi = wi; mi < n_miss; mi += n_workers_) {
                cpu_mxfp4_detail::swizzle_u8_pairs(h_u8_[mi], EXP_DN_NB, h_swiz_[mi]);
            }
            phase_arrive();
        }

        // Phase 2: Down * weight grouped by unique expert slab across (group, row_chunk_16)
        constexpr int DN_CHUNKS = MOE_LATENT / 16;  // 48
        const int total_dn = n_grp * DN_CHUNKS;
        for (int idx = wi; idx < total_dn; idx += n_workers_) {
            const int g  = idx / DN_CHUNKS;
            const int r0 = (idx % DN_CHUNKS) * 16;
            const uint64_t off = grp_off_[g];
            const int glen = grp_len_[g];
            if (off > max_valid_off) {
                for (int k = 0; k < glen; ++k) {
                    const int mi = grp_mi_[g][k];
                    std::memset(mb_->out_y + (size_t) mi * MOE_LATENT + r0, 0, 16 * sizeof(float));
                }
                continue;
            }
            const uint8_t* dn_slab = h_pool_ + off + EXP_UP_BYTES;
            const uint8_t* dn_sc   = dn_slab + EXP_DN_QS_BYTES;
            if (glen == 1) {
                const int mi = grp_mi_[g][0];
                const float w = mb_->miss_w[mi];
                float* out = mb_->out_y + (size_t) mi * MOE_LATENT + r0;
                for (int j = 0; j < 16; ++j) {
                    const int r = r0 + j;
                    const uint8_t* qs_row = dn_slab + (size_t) r * EXP_DN_QS_ROW_BYTES;
                    const uint8_t* sc_row = dn_sc + (size_t) r * EXP_DN_NB;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
                    const float dot = vnni
                        ? cpu_mxfp4_detail::dot_mxfp4_u8_avx512vnni(qs_row, sc_row, h_swiz_[mi], h_d_[mi], EXP_DN_NB)
                        : (avx2
                            ? cpu_mxfp4_detail::dot_mxfp4_u8_avx2(qs_row, sc_row, h_swiz_[mi], h_d_[mi], EXP_DN_NB)
                            : cpu_mxfp4_detail::dot_mxfp4_u8_scalar(qs_row, sc_row, h_u8_[mi], h_d_[mi], EXP_DN_NB));
#else
                    const float dot = cpu_mxfp4_detail::dot_mxfp4_u8_scalar(qs_row, sc_row, h_u8_[mi], h_d_[mi], EXP_DN_NB);
#endif
                    out[j] = dot * w;
                }
            } else {
                const uint8_t* ptrs_hu[MAX_VERIFY_B];
                const uint8_t* ptrs_hs[MAX_VERIFY_B];
                const float*   ptrs_hd[MAX_VERIFY_B];
                float ws[MAX_VERIFY_B];
                int mis[MAX_VERIFY_B];
                for (int k = 0; k < glen; ++k) {
                    const int mi = grp_mi_[g][k];
                    mis[k]     = mi;
                    ws[k]      = mb_->miss_w[mi];
                    ptrs_hu[k] = h_u8_[mi];
                    ptrs_hs[k] = h_swiz_[mi];
                    ptrs_hd[k] = h_d_[mi];
                }
                float dots[MAX_VERIFY_B];
                for (int j = 0; j < 16; ++j) {
                    const int r = r0 + j;
                    const uint8_t* qs_row = dn_slab + (size_t) r * EXP_DN_QS_ROW_BYTES;
                    const uint8_t* sc_row = dn_sc + (size_t) r * EXP_DN_NB;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
                    if (vnni) {
                        cpu_mxfp4_detail::dot_mxfp4_u8_multi_avx512vnni(qs_row, sc_row, ptrs_hs, ptrs_hd, glen, EXP_DN_NB, dots);
                    } else if (avx2) {
                        cpu_mxfp4_detail::dot_mxfp4_u8_multi_avx2(qs_row, sc_row, ptrs_hs, ptrs_hd, glen, EXP_DN_NB, dots);
                    } else {
                        for (int k = 0; k < glen; ++k) {
                            dots[k] = cpu_mxfp4_detail::dot_mxfp4_u8_scalar(qs_row, sc_row, ptrs_hu[k], ptrs_hd[k], EXP_DN_NB);
                        }
                    }
#else
                    for (int k = 0; k < glen; ++k) {
                        dots[k] = cpu_mxfp4_detail::dot_mxfp4_u8_scalar(qs_row, sc_row, ptrs_hu[k], ptrs_hd[k], EXP_DN_NB);
                    }
#endif
                    for (int k = 0; k < glen; ++k) {
                        mb_->out_y[(size_t) mis[k] * MOE_LATENT + r] = dots[k] * ws[k];
                    }
                }
            }
        }
    }

    void phase_arrive() {
        const uint64_t gen = bar_gen_.load(std::memory_order_acquire);
        if (bar_cnt_.fetch_add(1, std::memory_order_acq_rel) == n_workers_ - 1) {
            bar_cnt_.store(0, std::memory_order_relaxed);
            bar_gen_.store(gen + 1, std::memory_order_release);
        } else {
            while (bar_gen_.load(std::memory_order_acquire) == gen) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
    }

    void helper_loop(int wi) {
        uint64_t seen = 0;
        while (true) {
            // A job that was handed out is always done, also after set_active(false) or stop(): the others wait at its barriers.
            const uint64_t epoch = sub_epoch_.load(std::memory_order_acquire);
            if (epoch != seen) {
                seen = epoch;
                run_task_range(wi);
                sub_pending_.fetch_sub(1, std::memory_order_release);
                continue;
            }
            if (!active_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_helpers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&]() {
                    return sub_epoch_.load(std::memory_order_seq_cst) != seen ||
                           active_.load(std::memory_order_seq_cst) ||
                           (quit_.load(std::memory_order_seq_cst) && coord_parked_);
                });
                sleeping_helpers_.fetch_sub(1, std::memory_order_seq_cst);
                if (sub_epoch_.load(std::memory_order_acquire) == seen &&
                    quit_.load(std::memory_order_acquire) && coord_parked_) {
                    return;
                }
                continue;
            }
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }

    void coord_loop() {
        const bool simd = cpu_mxfp4_detail::cpu_has_avx512_vnni() || cpu_mxfp4_detail::cpu_has_avx2();
        while (true) {
            if (!active_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                coord_parked_ = true;
                cv_.notify_all();
                cv_.wait(lk, [&]() { return quit_.load() || active_.load(); });
                if (quit_.load()) return;   // parked for good: no job follows, so the helpers may go
                coord_parked_ = false;
                continue;
            }
            const uint64_t seq = __atomic_load_n(&mb_->req_seq, __ATOMIC_ACQUIRE);
            if (seq == last_seq_) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
                continue;
            }
            last_seq_ = seq;
            cur_n_miss_ = mb_->n_miss;
            const int B = mb_->batch_b;
            if (cur_n_miss_ > 0 && B > 0 && B <= MAX_VERIFY_B && simd) {
                for (int t = 0; t < B; ++t) {
                    const int8_t* lx = mb_->lat_xq + (size_t) t * MOE_LATENT;
                    cpu_mxfp4_detail::swizzle_q8_pairs(lx, EXP_UP_NB, tok_lat_swiz_[t]);
                    cpu_mxfp4_detail::precompute_sum_x12(lx, EXP_UP_NB, tok_sum_x12_[t]);
                }
            }
            if (cur_n_miss_ > 0 && cur_n_miss_ <= CpuMoeMailbox::MAX_PAIRS) {
                // Group misses by unique expert slab offset so DDR5 weights are read once per expert across batch B.
                int n_grp = 0;
                for (int mi = 0; mi < cur_n_miss_; ++mi) {
                    const uint64_t off = mb_->miss_off[mi];
                    int found = -1;
                    for (int g = 0; g < n_grp; ++g) {
                        if (grp_off_[g] == off) { found = g; break; }
                    }
                    if (found >= 0 && grp_len_[found] < MAX_VERIFY_B) {
                        grp_mi_[found][grp_len_[found]++] = mi;
                    } else {
                        grp_off_[n_grp] = off;
                        grp_mi_[n_grp][0] = mi;
                        grp_len_[n_grp] = 1;
                        ++n_grp;
                    }
                }
                cur_n_grp_ = n_grp;
                bar_cnt_.store(0, std::memory_order_relaxed);
                if (n_workers_ > 1) {
                    sub_pending_.store(n_workers_ - 1, std::memory_order_release);
                    sub_epoch_.fetch_add(1, std::memory_order_seq_cst);
                    if (sleeping_helpers_.load(std::memory_order_seq_cst) > 0) {
                        std::lock_guard<std::mutex> lk(mu_);   // wake helpers that just entered cv_.wait
                        cv_.notify_all();
                    }
                }
                run_task_range(0);
                while (sub_pending_.load(std::memory_order_acquire) != 0) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                }
                jobs_done_.fetch_add((uint64_t) cur_n_miss_, std::memory_order_relaxed);
            }
            __atomic_store_n(&mb_->done_seq, seq, __ATOMIC_RELEASE);
        }
    }

    CpuMoeMailbox* mb_ = nullptr;
    const uint8_t* h_pool_ = nullptr;
    size_t h_pool_bytes_ = 0;
    int n_workers_ = 1;
    uint64_t last_seq_ = 0;
    int cur_n_miss_ = 0;
    int cur_n_grp_  = 0;
    uint64_t grp_off_[CpuMoeMailbox::MAX_PAIRS]{};
    int grp_mi_[CpuMoeMailbox::MAX_PAIRS][MAX_VERIFY_B]{};
    int grp_len_[CpuMoeMailbox::MAX_PAIRS]{};

    std::atomic<bool> quit_{false};
    std::atomic<bool> active_{false};
    std::atomic<uint64_t> sub_epoch_{0};
    std::atomic<int> sub_pending_{0};
    std::atomic<int> sleeping_helpers_{0};
    std::atomic<uint64_t> bar_gen_{0};
    std::atomic<int> bar_cnt_{0};
    std::atomic<uint64_t> jobs_done_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    bool coord_parked_ = false;   // under mu_: the coordinator waits in cv_ (or has ended) and has no job open
    std::thread coord_;
    std::vector<std::thread> helpers_;

    alignas(64) int8_t  tok_lat_swiz_[MAX_VERIFY_B][MOE_LATENT];
    alignas(64) int32_t tok_sum_x12_[MAX_VERIFY_B][EXP_UP_NB];
    alignas(64) uint8_t h_u8_[CpuMoeMailbox::MAX_PAIRS][FF_EXP_CARD];
    alignas(64) uint8_t h_swiz_[CpuMoeMailbox::MAX_PAIRS][FF_EXP_CARD];
    alignas(64) float   h_d_[CpuMoeMailbox::MAX_PAIRS][EXP_DN_NB];
};

}  // namespace fnx::nc
