// strata-split: load-time conversion of routed-expert tensors in IQ2_XS or IQ1_M to Q6_K (default), Q5_K, or Q4_K.
//
// The split engine has expert kernels for IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and the K-quants, but none for IQ2_XS or IQ1_M. A few
// mixed-precision sets (the Qwen4-35B-A3B GSQ-RCO IQ3_XXS file keeps IQ1_M in layer 1 and IQ2_XS in nine more expert tensors) use them for
// a handful of layers. Those tensors are dequantized block by block (ggml's reference dequantizers, the codebooks from
// include/strata/quant/strata-quant-common.h) and written again as Q6_K by default (or Q5_K / Q4_K via STRATA_IQX_EXPERT_TYPE) using
// ggml's reference K-quantizers. Every other tensor, and every file without these types, is untouched. Pure host code.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#if defined(__has_include)
#  if __has_include("strata/quant/strata-quant-common.h")
#    include "strata/quant/strata-quant-common.h"
#  else
#    include "../../../include/strata/quant/strata-quant-common.h"
#  endif
#else
#  include "strata/quant/strata-quant-common.h"
#endif

#include "gguf.hpp"
#include "tensor_convert.hpp"   // scale_min_k4

namespace fnx {
namespace conv {

constexpr int IQX_BLOCK = 256;
constexpr int IQ2_XS_BYTES = 74;
constexpr int IQ1_M_BYTES = 56;
constexpr int Q4_K_BYTES = 144;
constexpr int Q5_K_BYTES = 176;
constexpr int Q6_K_BYTES = 210;
constexpr float IQX_GROUP_MAX_EPS = 1e-15f;

inline float iqx_h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float f;
    if (e == 0) f = std::ldexp((float) m, -24);
    else if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp((float) (m + 1024), (int) e - 25);
    return s ? -f : f;
}
inline uint16_t iqx_f2h(float x) {   // round to nearest even
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t s = (b >> 16) & 0x8000, e = (b >> 23) & 0xFF, m = b & 0x7FFFFF;
    if (e == 0xFF) return (uint16_t) (s | 0x7C00 | (m ? 0x200 : 0));
    int ne = (int) e - 127 + 15;
    if (ne >= 31) return (uint16_t) (s | 0x7C00);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t) s;
        const uint32_t mm = (m | 0x800000) >> (1 - ne);
        uint32_t r = mm >> 13;
        const uint32_t rem = mm & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
        return (uint16_t) (s | r);
    }
    uint32_t r = ((uint32_t) ne << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
    return (uint16_t) (s | r);
}

// ggml dequantize_row_iq2_xs for one 256-value block (74 bytes: f16 d, 32 x u16 grid index | sign index << 9, 8 scale bytes)
inline void iqx_dequant_iq2_xs_block(const uint8_t* p, float* y) {
    uint16_t dh;
    std::memcpy(&dh, p, 2);
    const float d = iqx_h2f(dh);
    const uint8_t* sc = p + 2 + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {d * (0.5f + (float) (sc[ib32] & 0xf)) * 0.25f, d * (0.5f + (float) (sc[ib32] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            uint16_t q;
            std::memcpy(&q, p + 2 + 2 * (4 * ib32 + l), 2);
            const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q & 511));
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * (float) grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
    }
}

// ggml dequantize_row_iq1_m for one 256-value block (56 bytes: 32 x u8 qs, 16 x u8 qh, 4 x u16 scales holding the f16 d in their top nibbles)
inline void iqx_dequant_iq1_m_block(const uint8_t* p, float* y) {
    const uint8_t* qs = p;
    const uint8_t* qh = p + 32;
    uint16_t sc[4];
    std::memcpy(sc, p + 48, 8);
    const uint16_t dbits = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = iqx_h2f(dbits);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        const uint16_t idx[4] = {(uint16_t) (qs[0] | ((qh[0] << 8) & 0x700)), (uint16_t) (qs[1] | ((qh[0] << 4) & 0x700)),
                                 (uint16_t) (qs[2] | ((qh[1] << 8) & 0x700)), (uint16_t) (qs[3] | ((qh[1] << 4) & 0x700))};
        const float delta[4] = {(qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA,
                                (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA, (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA};
        for (int l = 0; l < 4; ++l) {
            const int8_t* grid = (const int8_t*) (iq1s_grid + idx[l]);
            const float dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; ++j) y[j] = dl * ((float) grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

inline int iqx_nearest_int(float v) { return (int) std::lrintf(v); }

// ggml make_qkx2_quants (use_mad = false): the affine fit  x ~ scale * L + min  of n values, L in [0, nmax]; returns scale, *the_min = -min
inline float iqx_make_qkx2_quants(int n, int nmax, const float* x, const float* weights, uint8_t* L, float* the_min, uint8_t* Laux, float rmin,
                                  float rdelta, int nstep) {
    float min = x[0], max = x[0];
    float sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = (float) nmax / (max - min);
    float scale = 1 / iscale;
    float best = 0;
    for (int i = 0; i < n; ++i) {
        int l = iqx_nearest_int(iscale * (x[i] - min));
        L[i] = (uint8_t) std::max(0, std::min(nmax, l));
        const float diff = scale * (float) L[i] + min - x[i];
        best += weights[i] * diff * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * (float) is + (float) nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = iqx_nearest_int(iscale * (x[i] - min));
            l = std::max(0, std::min(nmax, l));
            Laux[i] = (uint8_t) l;
            const float w = weights[i];
            sum_l += w * (float) l;
            sum_l2 += w * (float) (l * l);
            sum_xl += w * (float) l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0;
            for (int i = 0; i < n; ++i) {
                const float diff = this_scale * (float) Laux[i] + this_min - x[i];
                mad += weights[i] * diff * diff;
            }
            if (mad < best) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

// ggml make_qx_quants (rmse_type = 1, qw = nullptr) for Q6_K: symmetric fit x ~ scale * (L - nmax) of n values, L in [0, 2*nmax - 1]
inline float iqx_make_qx_quants(int n, int nmax, const float* x, int8_t* L) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; ++i) {
        const float ax = std::fabs(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < IQX_GROUP_MAX_EPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = -(float) nmax / max;
    float sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; ++i) {
        const int l = std::max(-nmax, std::min(nmax - 1, iqx_nearest_int(iscale * x[i])));
        L[i] = (int8_t) (l + nmax);
        const float w = x[i] * x[i];
        sumlx += w * x[i] * (float) l;
        suml2 += w * (float) (l * l);
    }
    float scale = suml2 > 0 ? sumlx / suml2 : 0.f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = -((float) nmax + 0.1f * (float) is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; ++i) {
            const int l = std::max(-nmax, std::min(nmax - 1, iqx_nearest_int(iscale * x[i])));
            const float w = x[i] * x[i];
            sumlx += w * x[i] * (float) l;
            suml2 += w * (float) (l * l);
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) {
                const int l = std::max(-nmax, std::min(nmax - 1, iqx_nearest_int(iscale * x[i])));
                L[i] = (int8_t) (nmax + l);
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

// Shared Q4_K / Q5_K header packing (d, dmin, 12-byte 6-bit scales/mins) and 32-value sub-block requantization into L[0..255]
inline void iqx_pack_k4_scales_and_requant(int nmax, const float* x, const float scales[8], const float mins[8], float max_scale, float max_min,
                                           uint8_t* dst, uint8_t L[IQX_BLOCK]) {
    uint8_t* sc = dst + 4;
    const float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
    const float inv_min = max_min > 0 ? 63.f / max_min : 0.f;
    for (int j = 0; j < 8; ++j) {
        const uint8_t ls = (uint8_t) std::min(63, iqx_nearest_int(inv_scale * scales[j]));
        const uint8_t lm = (uint8_t) std::min(63, iqx_nearest_int(inv_min * mins[j]));
        if (j < 4) {
            sc[j] = ls;
            sc[j + 4] = lm;
        } else {
            sc[j + 4] = (uint8_t) ((ls & 0xF) | ((lm & 0xF) << 4));
            sc[j - 4] |= (uint8_t) ((ls >> 4) << 6);
            sc[j] |= (uint8_t) ((lm >> 4) << 6);
        }
    }
    const uint16_t dh = iqx_f2h(max_scale / 63.f), mh = iqx_f2h(max_min / 63.f);
    std::memcpy(dst, &dh, 2);
    std::memcpy(dst + 2, &mh, 2);
    const float dd = iqx_h2f(dh), dmin = iqx_h2f(mh);
    for (int j = 0; j < 8; ++j) {
        uint8_t s, m;
        scale_min_k4(j, sc, s, m);
        const float d = dd * (float) s;
        if (d == 0.f) continue;
        const float dm = dmin * (float) m;
        for (int ii = 0; ii < 32; ++ii) {
            const int l = iqx_nearest_int((x[32 * j + ii] + dm) / d);
            L[32 * j + ii] = (uint8_t) std::max(0, std::min(nmax, l));
        }
    }
}

// ggml quantize_row_q4_K_ref for one 256-value block -> 144 bytes
inline void iqx_quantize_q4_k_block(const float* x, uint8_t* dst) {
    uint8_t L[IQX_BLOCK], Laux[32];
    float weights[32], mins[8], scales[8];
    float sum_x2 = 0;
    for (int l = 0; l < IQX_BLOCK; ++l) sum_x2 += x[l] * x[l];
    const float av_x = std::sqrt(sum_x2 / IQX_BLOCK);
    float max_scale = 0, max_min = 0;
    for (int j = 0; j < 8; ++j) {
        for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
        scales[j] = iqx_make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.f, 0.1f, 20);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }
    std::memset(dst, 0, Q4_K_BYTES);
    iqx_pack_k4_scales_and_requant(15, x, scales, mins, max_scale, max_min, dst, L);
    uint8_t* q = dst + 16;
    for (int j = 0; j < IQX_BLOCK; j += 64) {
        for (int l = 0; l < 32; ++l) q[l] = (uint8_t) (L[j + l] | (L[j + l + 32] << 4));
        q += 32;
    }
}

// ggml quantize_row_q5_K_ref for one 256-value block -> 176 bytes (f16 d, f16 dmin, 12B scales, 32B qh, 128B qs)
inline void iqx_quantize_q5_k_block(const float* x, uint8_t* dst) {
    uint8_t L[IQX_BLOCK], Laux[32];
    float weights[32], mins[8], scales[8];
    float max_scale = 0, max_min = 0;
    for (int j = 0; j < 8; ++j) {
        float sum_x2 = 0;
        for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
        const float av_x = std::sqrt(sum_x2 / 32);
        for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
        scales[j] = iqx_make_qkx2_quants(32, 31, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -0.5f, 0.1f, 15);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }
    std::memset(dst, 0, Q5_K_BYTES);
    iqx_pack_k4_scales_and_requant(31, x, scales, mins, max_scale, max_min, dst, L);
    uint8_t* qh = dst + 16;
    uint8_t* ql = dst + 48;
    uint8_t m1 = 1, m2 = 2;
    for (int n = 0; n < IQX_BLOCK; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j];
            if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
            int l2 = L[n + j + 32];
            if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
            ql[j] = (uint8_t) (l1 | (l2 << 4));
        }
        m1 = (uint8_t) (m1 << 2);
        m2 = (uint8_t) (m2 << 2);
        ql += 32;
    }
}

// ggml quantize_row_q6_K_ref for one 256-value block -> 210 bytes (128B ql, 64B qh, 16B scales, f16 d)
inline void iqx_quantize_q6_k_block(const float* x, uint8_t* dst) {
    int8_t L[IQX_BLOCK];
    float scales[16];
    float max_scale = 0, max_abs_scale = 0;
    for (int ib = 0; ib < 16; ++ib) {
        const float scale = iqx_make_qx_quants(16, 32, x + 16 * ib, L + 16 * ib);
        scales[ib] = scale;
        const float abs_scale = std::fabs(scale);
        if (abs_scale > max_abs_scale) {
            max_abs_scale = abs_scale;
            max_scale = scale;
        }
    }
    std::memset(dst, 0, Q6_K_BYTES);
    if (max_abs_scale < IQX_GROUP_MAX_EPS) return;
    const float iscale = -128.f / max_scale;
    const uint16_t dh = iqx_f2h(1.f / iscale);
    std::memcpy(dst + 208, &dh, 2);
    int8_t* sc = (int8_t*) (dst + 192);
    for (int ib = 0; ib < 16; ++ib) sc[ib] = (int8_t) std::min(127, iqx_nearest_int(iscale * scales[ib]));
    const float dd = iqx_h2f(dh);
    for (int j = 0; j < 16; ++j) {
        const float d = dd * (float) sc[j];
        if (d == 0.f) continue;
        for (int ii = 0; ii < 16; ++ii) {
            const int l = std::max(-32, std::min(31, iqx_nearest_int(x[16 * j + ii] / d)));
            L[16 * j + ii] = (int8_t) (l + 32);
        }
    }
    uint8_t* ql = dst;
    uint8_t* qh = dst + 128;
    for (int j = 0; j < IQX_BLOCK; j += 128) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = (uint8_t) (L[j + l + 0] & 0xF);
            const uint8_t q2 = (uint8_t) (L[j + l + 32] & 0xF);
            const uint8_t q3 = (uint8_t) (L[j + l + 64] & 0xF);
            const uint8_t q4 = (uint8_t) (L[j + l + 96] & 0xF);
            ql[l + 0] = (uint8_t) (q1 | (q3 << 4));
            ql[l + 32] = (uint8_t) (q2 | (q4 << 4));
            qh[l] = (uint8_t) ((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
        }
        ql += 64;
        qh += 32;
    }
}

inline bool is_iqx_expert_type(uint32_t type) { return type == T_IQ2_XS || type == T_IQ1_M; }

inline uint32_t iqx_target_type() {
    const char* v = std::getenv("STRATA_IQX_EXPERT_TYPE");
    if (!v || !*v) return 0xFFFFFFFFu;
    std::string s(v);
    for (char& ch : s) ch = (char) std::tolower((unsigned char) ch);
    if (s == "native") return 0xFFFFFFFFu;
    if (s == "q6_k" || s == "q6k") return T_Q6_K;
    if (s == "q5_k" || s == "q5k") return T_Q5_K;
    if (s == "q4_k" || s == "q4k") return T_Q4_K;
    throw std::runtime_error("STRATA_IQX_EXPERT_TYPE: expected native, q6_k, q5_k, or q4_k, got " + std::string(v));
}

inline const char* iqx_type_name(uint32_t type) {
    switch (type) {
        case 0xFFFFFFFFu: return "native";
        case T_Q6_K: return "Q6_K";
        case T_Q5_K: return "Q5_K";
        case T_Q4_K: return "Q4_K";
        default: return "?";
    }
}

// `t` (routed experts in IQ2_XS or IQ1_M) rewritten as `target` (Q6_K, Q5_K, or Q4_K) into `out`; the Tensor then points at `out`
inline void convert_iqx_expert(Tensor& t, uint32_t target, std::vector<uint8_t>& out) {
    const int in_bytes = t.type == T_IQ2_XS ? IQ2_XS_BYTES : IQ1_M_BYTES;
    const int out_bytes = target == T_Q6_K ? Q6_K_BYTES : target == T_Q5_K ? Q5_K_BYTES : target == T_Q4_K ? Q4_K_BYTES : 0;
    if (!out_bytes) throw std::runtime_error("convert_iqx_expert: unsupported target type " + std::to_string(target));
    if (t.nbytes % (size_t) in_bytes) throw std::runtime_error(t.name + ": not a whole number of blocks");
    if (t.ne[0] % IQX_BLOCK) throw std::runtime_error(t.name + ": rows are not a whole number of 256-value blocks");
    const size_t nb = t.nbytes / (size_t) in_bytes;
    out.resize(nb * (size_t) out_bytes);
    float f[IQX_BLOCK];
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* src = t.data + b * (size_t) in_bytes;
        uint8_t* dst = out.data() + b * (size_t) out_bytes;
        if (t.type == T_IQ2_XS) iqx_dequant_iq2_xs_block(src, f);
        else iqx_dequant_iq1_m_block(src, f);
        if (target == T_Q6_K) iqx_quantize_q6_k_block(f, dst);
        else if (target == T_Q5_K) iqx_quantize_q5_k_block(f, dst);
        else iqx_quantize_q4_k_block(f, dst);
    }
    t.type = target;
    t.data = out.data();
    t.nbytes = out.size();
    t.shard = -1;   // no longer in a GGUF file: readers that stage from the file by offset must take the bytes at t.data
    t.offset = 0;
}

}  // namespace conv
}  // namespace fnx
