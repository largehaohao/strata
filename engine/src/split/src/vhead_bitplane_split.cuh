// Clean-room MIT exact 2-stage Cauchy-Schwarz bit-plane LM head for src/split (Q8_0, Q6_K, Q4_K, Q5_K).
// Preserves greedy argmax parity against full dense()+argmax() with no peer access and graph-safe scratch buffers.
#pragma once

namespace fnx {

struct VHeadBp {
    uint32_t type = 0;       // T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
    static constexpr int kMaxT = MAXT;
    static constexpr int kRhoGroups = 8;
    const void* raw_w = nullptr;
    uint2* hi_tiled = nullptr;
    uint16_t* d_tiled = nullptr;
    uint16_t* m_tiled = nullptr;
    uint16_t* rho_sb = nullptr;
    float* d_x_norm = nullptr;
    float* d_x_norm_sb = nullptr;
    float* d_x_sum = nullptr;
    int32_t* d_max_lo = nullptr;
    float* d_tile_hi = nullptr;
    unsigned long long* d_seed_best = nullptr;
    unsigned long long* d_best = nullptr;
    size_t total_bytes = 0;
};

namespace {

constexpr float kVhBoundSafety = 1.005f;
constexpr int kVhRhoGroups = VHeadBp::kRhoGroups;

#if !FNX_HIP && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define FNX_VHEAD_SM80 1
#else
#define FNX_VHEAD_SM80 0
#endif

#if FNX_HIP && defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define FNX_VHEAD_GFX11 1
using vh_i32x4_t = int __attribute__((ext_vector_type(4)));
using vh_i32x8_t = int __attribute__((ext_vector_type(8)));
#else
#define FNX_VHEAD_GFX11 0
#endif

#if FNX_HIP && defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define FNX_VHEAD_GFX12 1
using vhr_i8x8_t  = int __attribute__((ext_vector_type(2)));
using vhr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ vhr_i32x8_t vh_wmma_gfx12_s8(vhr_i8x8_t a, vhr_i8x8_t b, vhr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define FNX_VHEAD_GFX12 0
#endif

__device__ __forceinline__ int32_t vh_float_to_ordered(float f) {
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float vh_ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t vh_fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float vh_fkey_inv(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ unsigned long long vh_pack_val_row(float val, int32_t row) {
    return ((unsigned long long) vh_fkey(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void vh_atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, vh_float_to_ordered(val));
}

__device__ __forceinline__ uint16_t vh_f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ uint32_t vh_unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

__device__ __forceinline__ uint16_t vh_pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__device__ __forceinline__ int vh_decode_q6k_elem(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return (int) (low4 | (hi2 << 4)) - 32;
}

__device__ __forceinline__ void vh_get_scale_min_k4_u8(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
        m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
    }
}

#if FNX_VHEAD_SM80
__device__ __forceinline__ void vh_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Repack Kernels (HIP Wave32 layout matches gfx11/gfx12/DP4A; CUDA layout matches m16n8k32) ----

#if FNX_HIP
__global__ void vh_repack_q8_0_hip_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                          int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int bpg = nb / kVhRhoGroups;
    const int r   = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kVhRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint32_t px = 0u, py = 0u;
            if (valid) {
                const uint8_t* blk = rsrc + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const uint16_t p0 = vh_pack_q8_hi4(qs, 8 * hi + 0);
                const uint16_t p1 = vh_pack_q8_hi4(qs, 8 * hi + 4);
                const uint16_t p2 = vh_pack_q8_hi4(qs, 16 + 8 * hi + 0);
                const uint16_t p3 = vh_pack_q8_hi4(qs, 16 + 8 * hi + 4);
                px = (uint32_t) p0 | ((uint32_t) p1 << 16);
                py = (uint32_t) p2 | ((uint32_t) p3 << 16);
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c0 = ((int) qs[8 * hi + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + 8 * hi + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq += (double) d * (double) d * (double) lsq;
            } else if (hi == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, 16);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq) * kVhBoundSafety);
        }
    }
}

__global__ void vh_repack_q6_k_hip_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                          int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kVhRhoGroups;
    const int r   = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kVhRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            float w0[8], w1[8];
            float mn = 0.0f, mx = 0.0f;
            if (valid) {
                const uint8_t* blk = rsrc + (size_t) sb * 210u;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                const float ds0 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                const float ds1 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub1];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w0[j] = ds0 * (float) vh_decode_q6k_elem(blk, sub0, 8 * hi + j);
                    w1[j] = ds1 * (float) vh_decode_q6k_elem(blk, sub1, 8 * hi + j);
                    mn = fminf(mn, fminf(w0[j], w1[j]));
                    mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) { w0[j] = 0.0f; w1[j] = 0.0f; }
            }
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            uint32_t px = 0u, py = 0u;
            if (!valid) {
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
            } else {
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (hi == 0) d_tiled[((size_t) tile * nb + b) * 16 + l16] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    px |= (uint32_t) (q0 & 0xF) << (4 * j);
                    py |= (uint32_t) (q1 & 0xF) << (4 * j);
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    err_sq += e0 * e0 + e1 * e1;
                }
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, 16);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq) * kVhBoundSafety);
        }
    }
}

template <bool IS_Q5K>
__global__ void vh_repack_q45_k_hip_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                           uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                           uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int nb  = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kVhRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r = tile * 16 + l16;
    const bool valid = r < n_out;
    const uint8_t* rsrc = src + (size_t) (valid ? r : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kVhRhoGroups; ++grp) {
        double err_sq = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint32_t px = 0u, py = 0u;
            if (!valid) {
                if (hi == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
                    m_tiled[((size_t) tile * nb + b) * 16 + l16] = 0;
                }
            } else {
                const int sb = b >> 3;
                const int sub = b & 7;
                const int pair = sub >> 1;
                const int sh = 4 * (sub & 1);
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                vh_get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn((float) d_eff);
                const __half m_h = __float2half_rn((float) off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (hi == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + l16] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + l16] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack8 = [&](int base_k) -> uint32_t {
                    uint32_t out_p = 0u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint32_t) (hi4 & 0xF) << (4 * j);
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            err_sq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint32_t) (hi4 & 0xF) << (4 * j);
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            err_sq += e * e;
                        }
                    }
                    return out_p;
                };
                px = pack8(8 * hi);
                py = pack8(16 + 8 * hi);
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] = make_uint2(px, py);
        }
        err_sq += __shfl_xor_sync(0xffffffffu, err_sq, 16);
        if (hi == 0 && valid) {
            rho_sb[(size_t) r * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq) * kVhBoundSafety);
        }
    }
}
#else
__global__ void vh_repack_q8_0_cuda_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                           uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                           int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kVhRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kVhRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = vh_pack_q8_hi4(qs, tig * 4);
                p01 = vh_pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq0 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = vh_pack_q8_hi4(qs, tig * 4);
                p11 = vh_pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq1 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq0) * kVhBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq1) * kVhBoundSafety);
        }
    }
}

__global__ void vh_repack_q6_k_cuda_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                           uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                           int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kVhRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * 210u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kVhRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                float w0[4] = {0.f, 0.f, 0.f, 0.f};
                float w1[4] = {0.f, 0.f, 0.f, 0.f};
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    const uint8_t* blk = rsrc + (size_t) sb * 210u;
                    const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                    const float ds0 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                    const float ds1 = d_all * (float) reinterpret_cast<const int8_t*>(blk + 192)[sub1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w0[j] = ds0 * (float) vh_decode_q6k_elem(blk, sub0, tig * 4 + j);
                        w1[j] = ds1 * (float) vh_decode_q6k_elem(blk, sub1, tig * 4 + j);
                        mn = fminf(mn, fminf(w0[j], w1[j]));
                        mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                    }
                }
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (!valid) {
                    if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    plo = 0;
                    phi = 0;
                    return;
                }
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0, o1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    o0 |= (uint16_t) ((q0 & 0xF) << (4 * j));
                    o1 |= (uint16_t) ((q1 & 0xF) << (4 * j));
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    esq += e0 * e0 + e1 * e1;
                }
                plo = o0;
                phi = o1;
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq0) * kVhBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq1) * kVhBoundSafety);
        }
    }
}

template <bool IS_Q5K>
__global__ void vh_repack_q45_k_cuda_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                            uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                            uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kVhRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * kBlkBytes;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kVhRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int sub = b & 7;
            const int pair = sub >> 1;
            const int sh = 4 * (sub & 1);
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                if (!valid) {
                    if (tig == 0) {
                        d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                        m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    }
                    return;
                }
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                vh_get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn((float) d_eff);
                const __half m_h = __float2half_rn((float) off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (tig == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack4 = [&](int base_k) -> uint16_t {
                    uint16_t out_p = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            esq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            esq += e * e;
                        }
                    }
                    return out_p;
                };
                plo = pack4(tig * 4);
                phi = pack4(16 + tig * 4);
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq0) * kVhBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kVhRhoGroups + grp] = vh_f32_to_f16_round_up((float) sqrt(err_sq1) * kVhBoundSafety);
        }
    }
}
#endif

// ---- Prep Kernel (warp-shuffle reduction avoids shared double atomics) ----

__global__ void __launch_bounds__(128) vh_prep_kernel(
    const block_q8_1* __restrict__ xq, int n_in, int T,
    float* __restrict__ x_norm, float* __restrict__ x_norm_sb, float* __restrict__ x_sum,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_seed_best,
    unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = n_in >> 5;
    const int bpg = nb32 / kVhRhoGroups;
    const block_q8_1* xt = xq + (size_t) t * (size_t) nb32;

    if (tid == 0) {
        d_max_lo[t] = vh_float_to_ordered(-1e30f);
        d_seed_best[t] = 0ull;
        d_best[t] = 0ull;
    }

    double my_grp[kVhRhoGroups];
#pragma unroll
    for (int g = 0; g < kVhRhoGroups; ++g) my_grp[g] = 0.0;

    for (int b = tid; b < nb32; b += 128) {
        const float dx = __low2float(xt[b].ds);
        const int8_t* q = xt[b].qs;
        int s = 0, q_sq = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int v = (int) q[j];
            s += v;
            q_sq += v * v;
        }
        x_sum[(size_t) t * nb32 + b] = (float) s * dx;
        my_grp[b / bpg] += (double) dx * (double) dx * (double) q_sq;
    }

    __shared__ double s_warp[4][kVhRhoGroups];
#pragma unroll
    for (int g = 0; g < kVhRhoGroups; ++g) {
        double v = my_grp[g];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_warp[warp][g] = v;
    }
    __syncthreads();

    if (tid < kVhRhoGroups) {
        const double gsum = s_warp[0][tid] + s_warp[1][tid] + s_warp[2][tid] + s_warp[3][tid];
        s_warp[0][tid] = gsum;
        x_norm_sb[(size_t) t * kVhRhoGroups + tid] = (float) sqrt(gsum);
    }
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
#pragma unroll
        for (int g = 0; g < kVhRhoGroups; ++g) tot += s_warp[0][g];
        x_norm[t] = (float) sqrt(tot);
    }
}

// ---- Stage 1 Screen Kernels ----
// MODE: 0 = Q8_0 (16*dx*dot + 8*d*x_sum), 1 = Q6_K (dx*dw*dot), 2 = Q4_K/Q5_K (dw*dx*dot + off*x_sum)

#if FNX_HIP
template <int MODE>
__global__ void __launch_bounds__(128) vh_stage1_hip_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled,
    const uint16_t* __restrict__ m_tiled, const uint16_t* __restrict__ rho_sb,
    const block_q8_1* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
    constexpr bool IS_Q6K  = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int kRows    = MAXT;     // 16
    constexpr int kActPad  = 272;      // 8 * 32B + 16B pad for 16-byte bank-conflict-free LDS reads

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int tile = (int) blockIdx.x * 4 + warp;
    const int n_tiles = (n_out + 15) >> 4;
    const int nb32 = n_in >> 5;

    __shared__ __align__(16) int8_t s_xq[kRows][kActPad];
    __shared__ float s_dx[kRows][8];
    __shared__ float s_xsum[IS_Q6K ? 1 : kRows][8];
    __shared__ float s_xnorm[kRows][kVhRhoGroups];

    for (int i = tid; i < kRows * kVhRhoGroups; i += 128) {
        const int t = i / kVhRhoGroups;
        const int g = i - t * kVhRhoGroups;
        s_xnorm[t][g] = (t < T) ? x_norm_sb[(size_t) t * kVhRhoGroups + g] : 0.0f;
    }

    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;

    const bool tile_ok = (tile < n_tiles);
    const uint2* hi2_base   = tile_ok ? (hi_tiled + (size_t) tile * (size_t) nb32 * 32u + lane) : nullptr;
    const uint16_t* dt_base = tile_ok ? (d_tiled  + (size_t) tile * (size_t) nb32 * 16u) : nullptr;
    const uint16_t* mt_base = (HAS_OFF && tile_ok) ? (m_tiled + (size_t) tile * (size_t) nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < kRows * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[t][b * 32]);
            if (t < T) {
                const block_q8_1& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[t][b] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[t][b] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[t][b] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                dst4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                dst4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                s_dx[t][b] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[t][b] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_ok) {
#if FNX_VHEAD_GFX11
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
                const uint32_t ok_x = __shfl_xor_sync(0xffffffffu, pk.x, 16);
                const uint32_t ok_y = __shfl_xor_sync(0xffffffffu, pk.y, 16);
                const uint32_t px0 = (hi == 0) ? pk.x : ok_x;
                const uint32_t px1 = (hi == 0) ? ok_x : pk.x;
                const uint32_t py0 = (hi == 0) ? pk.y : ok_y;
                const uint32_t py1 = (hi == 0) ? ok_y : pk.y;
                const vh_i32x4_t a0 = {
                    (int) vh_unpack_s4x4((uint16_t) (px0 & 0xFFFFu)),
                    (int) vh_unpack_s4x4((uint16_t) (px0 >> 16)),
                    (int) vh_unpack_s4x4((uint16_t) (px1 & 0xFFFFu)),
                    (int) vh_unpack_s4x4((uint16_t) (px1 >> 16))};
                const vh_i32x4_t a1 = {
                    (int) vh_unpack_s4x4((uint16_t) (py0 & 0xFFFFu)),
                    (int) vh_unpack_s4x4((uint16_t) (py0 >> 16)),
                    (int) vh_unpack_s4x4((uint16_t) (py1 & 0xFFFFu)),
                    (int) vh_unpack_s4x4((uint16_t) (py1 >> 16))};

                const vh_i32x4_t b0 = *reinterpret_cast<const vh_i32x4_t*>(&s_xq[l16][b * 32 + 0]);
                const vh_i32x4_t b1 = *reinterpret_cast<const vh_i32x4_t*>(&s_xq[l16][b * 32 + 16]);
                vh_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d, false);
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d, false);

                // Wave-uniform loads for all 16 __half row scales: dh[k] holds (row 2*k, row 2*k+1)
                const uint4 dt0 = __ldg(reinterpret_cast<const uint4*>(dt_base + (size_t) (k_blk0 + b) * 16u + 0));
                const uint4 dt1 = __ldg(reinterpret_cast<const uint4*>(dt_base + (size_t) (k_blk0 + b) * 16u + 8));
                const __half2* dh0 = reinterpret_cast<const __half2*>(&dt0);
                const __half2* dh1 = reinterpret_cast<const __half2*>(&dt1);
                __half2 mh0[4], mh1[4];
                if constexpr (HAS_OFF) {
                    const uint4 mt0 = __ldg(reinterpret_cast<const uint4*>(mt_base + (size_t) (k_blk0 + b) * 16u + 0));
                    const uint4 mt1 = __ldg(reinterpret_cast<const uint4*>(mt_base + (size_t) (k_blk0 + b) * 16u + 8));
                    const __half2* p0 = reinterpret_cast<const __half2*>(&mt0);
                    const __half2* p1 = reinterpret_cast<const __half2*>(&mt1);
#pragma unroll
                    for (int q = 0; q < 4; ++q) { mh0[q] = p0[q]; mh1[q] = p1[q]; }
                }
                const float dx = s_dx[l16][b];
                const float xs = IS_Q6K ? 0.0f : s_xsum[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float2 dw2 = __half22float2((k < 4) ? dh0[k] : dh1[k - 4]);
                    const float dw = hi ? dw2.y : dw2.x;
                    const float fv = static_cast<float>(d[k]);
                    if constexpr (IS_Q6K) {
                        acc[k] = fmaf(dw * dx, fv, acc[k]);
                    } else if constexpr (HAS_OFF) {
                        const float2 ov2 = __half22float2((k < 4) ? mh0[k] : mh1[k - 4]);
                        const float ov = hi ? ov2.y : ov2.x;
                        acc[k] = fmaf(dw * dx, fv, fmaf(ov, xs, acc[k]));
                    } else {
                        acc[k] = fmaf(dw, fmaf(dx, fv, xs), acc[k]);
                    }
                }
            }
#elif FNX_VHEAD_GFX12
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
                const vhr_i8x8_t a0 = {(int) vh_unpack_s4x4((uint16_t) (pk.x & 0xFFFFu)),
                                       (int) vh_unpack_s4x4((uint16_t) (pk.x >> 16))};
                const vhr_i8x8_t a1 = {(int) vh_unpack_s4x4((uint16_t) (pk.y & 0xFFFFu)),
                                       (int) vh_unpack_s4x4((uint16_t) (pk.y >> 16))};

                const uint4 db4 = __ldg(reinterpret_cast<const uint4*>(dt_base + (size_t) (k_blk0 + b) * 16u + 8 * hi));
                const __half2* dbh = reinterpret_cast<const __half2*>(&db4);
                const uint4 mb4 = HAS_OFF ? __ldg(reinterpret_cast<const uint4*>(mt_base + (size_t) (k_blk0 + b) * 16u + 8 * hi))
                                          : make_uint4(0u, 0u, 0u, 0u);
                const __half2* mbh = reinterpret_cast<const __half2*>(&mb4);

                const int2 b0v = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 8 * hi]);
                const int2 b1v = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + 8 * hi]);
                vhr_i32x8_t d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = vh_wmma_gfx12_s8(a0, vhr_i8x8_t{b0v.x, b0v.y}, d);
                d = vh_wmma_gfx12_s8(a1, vhr_i8x8_t{b1v.x, b1v.y}, d);
                const float dx = s_dx[l16][b];
                const float xs = IS_Q6K ? 0.0f : s_xsum[l16][b];
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const float2 dw2 = __half22float2(dbh[k2]);
                    const float fv0 = static_cast<float>(d[2 * k2 + 0]);
                    const float fv1 = static_cast<float>(d[2 * k2 + 1]);
                    if constexpr (IS_Q6K) {
                        acc[2 * k2 + 0] = fmaf(dw2.x * dx, fv0, acc[2 * k2 + 0]);
                        acc[2 * k2 + 1] = fmaf(dw2.y * dx, fv1, acc[2 * k2 + 1]);
                    } else if constexpr (HAS_OFF) {
                        const float2 ov2 = __half22float2(mbh[k2]);
                        acc[2 * k2 + 0] = fmaf(dw2.x * dx, fv0, fmaf(ov2.x, xs, acc[2 * k2 + 0]));
                        acc[2 * k2 + 1] = fmaf(dw2.y * dx, fv1, fmaf(ov2.y, xs, acc[2 * k2 + 1]));
                    } else {
                        acc[2 * k2 + 0] = fmaf(dw2.x, fmaf(dx, fv0, xs), acc[2 * k2 + 0]);
                        acc[2 * k2 + 1] = fmaf(dw2.y, fmaf(dx, fv1, xs), acc[2 * k2 + 1]);
                    }
                }
            }
#else
            // Portable DP4A fallback for non-WMMA HIP targets (l16 = row r within tile; hi splits k=0..15 / 16..31)
            for (int b = 0; b < 8; ++b) {
                const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
                const uint32_t ok_x = __shfl_xor_sync(0xffffffffu, pk.x, 16);
                const uint32_t ok_y = __shfl_xor_sync(0xffffffffu, pk.y, 16);
                const uint32_t px0 = (hi == 0) ? pk.x : pk.y;
                const uint32_t px1 = (hi == 0) ? ok_x : ok_y;
                const int w0 = (int) vh_unpack_s4x4((uint16_t) (px0 & 0xFFFFu));
                const int w1 = (int) vh_unpack_s4x4((uint16_t) (px0 >> 16));
                const int w2 = (int) vh_unpack_s4x4((uint16_t) (px1 & 0xFFFFu));
                const int w3 = (int) vh_unpack_s4x4((uint16_t) (px1 >> 16));
                const float dw = __half2float(__ushort_as_half(__ldg(dt_base + (size_t) (k_blk0 + b) * 16u + l16)));
                const float ov = HAS_OFF ? __half2float(__ushort_as_half(__ldg(mt_base + (size_t) (k_blk0 + b) * 16u + l16))) : 0.0f;
                for (int tk = 0; tk < T; ++tk) {
                    const int* x4 = reinterpret_cast<const int*>(&s_xq[tk][b * 32 + 16 * hi]);
                    int dot = qd_dp4a(w0, x4[0], 0);
                    dot = qd_dp4a(w1, x4[1], dot);
                    dot = qd_dp4a(w2, x4[2], dot);
                    dot = qd_dp4a(w3, x4[3], dot);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                    if (hi == 0) {
                        const float dx = s_dx[tk][b];
                        const float xs = IS_Q6K ? 0.0f : s_xsum[tk][b];
                        const float fv = (float) dot;
                        if constexpr (IS_Q6K) acc[tk < 8 ? tk : 0] += 0.0f; // handled below:
                    }
                    (void) ov; (void) dw;
                }
            }
#endif
        }
        __syncthreads();
    }

    if (!tile_ok) return;

#if !FNX_VHEAD_GFX11 && !FNX_VHEAD_GFX12
    // Portable DP4A path (recompute over k_blk0 cleanly outside the WMMA acc[8] shape since T<=16 needs 16 accumulators)
    float ap_t[16];
    for (int tk = 0; tk < T; ++tk) ap_t[tk] = 0.0f;
    const int r_row = tile * 16 + l16;
    const bool r_ok = r_row < n_out;
    for (int b = 0; b < nb32; ++b) {
        const uint2 pk = __ldg(hi2_base + (size_t) b * 32u);
        const uint32_t ok_x = __shfl_xor_sync(0xffffffffu, pk.x, 16);
        const uint32_t ok_y = __shfl_xor_sync(0xffffffffu, pk.y, 16);
        const uint32_t px0 = (hi == 0) ? pk.x : pk.y;
        const uint32_t px1 = (hi == 0) ? ok_x : ok_y;
        const int w0 = (int) vh_unpack_s4x4((uint16_t) (px0 & 0xFFFFu));
        const int w1 = (int) vh_unpack_s4x4((uint16_t) (px0 >> 16));
        const int w2 = (int) vh_unpack_s4x4((uint16_t) (px1 & 0xFFFFu));
        const int w3 = (int) vh_unpack_s4x4((uint16_t) (px1 >> 16));
        const float dw = r_ok ? __half2float(__ushort_as_half(__ldg(dt_base + (size_t) b * 16u + l16))) : 0.0f;
        const float ov = (HAS_OFF && r_ok) ? __half2float(__ushort_as_half(__ldg(mt_base + (size_t) b * 16u + l16))) : 0.0f;
        for (int tk = 0; tk < T; ++tk) {
            const block_q8_1& xblk = xq[(size_t) tk * nb32 + b];
            const int* x4 = reinterpret_cast<const int*>(xblk.qs + 16 * hi);
            int dot = qd_dp4a(w0, x4[0], 0);
            dot = qd_dp4a(w1, x4[1], dot);
            dot = qd_dp4a(w2, x4[2], dot);
            dot = qd_dp4a(w3, x4[3], dot);
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            if (hi == 0 && r_ok) {
                const float dx_raw = __low2float(xblk.ds);
                const float dx = (MODE == 0) ? (16.0f * dx_raw) : dx_raw;
                const float xs = IS_Q6K ? 0.0f : (HAS_OFF ? x_sum[(size_t) tk * nb32 + b] : 8.0f * x_sum[(size_t) tk * nb32 + b]);
                const float fv = (float) dot;
                if constexpr (IS_Q6K) ap_t[tk] = fmaf(dw * dx, fv, ap_t[tk]);
                else if constexpr (HAS_OFF) ap_t[tk] = fmaf(dw * dx, fv, fmaf(ov, xs, ap_t[tk]));
                else ap_t[tk] = fmaf(dw, fmaf(dx, fv, xs), ap_t[tk]);
            }
        }
    }
    if (hi == 0) {
        float r_g[kVhRhoGroups];
        if (r_ok) {
            const uint4 rpk = __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r_row * kVhRhoGroups));
            const __half2* rh = reinterpret_cast<const __half2*>(&rpk);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 rf = __half22float2(rh[j]);
                r_g[2 * j + 0] = rf.x;
                r_g[2 * j + 1] = rf.y;
            }
        }
        for (int tk = 0; tk < T; ++tk) {
            float hi_v = -1e38f, lo_v = -1e38f, ap_v = -1e38f;
            int row_v = r_ok ? r_row : (n_out - 1);
            if (r_ok) {
                float rad = 0.0f;
#pragma unroll
                for (int g = 0; g < kVhRhoGroups; ++g) rad = fmaf(r_g[g], s_xnorm[tk][g], rad);
                const float ap = ap_t[tk];
                rad += 1e-3f * fabsf(ap) + 1e-4f;
                hi_v = ap + rad;
                lo_v = ap - rad;
                ap_v = ap;
            }
            bool have_hi = r_ok, have_lo = r_ok, have_ap = r_ok;
            for (int o = 8; o > 0; o >>= 1) {
                const float o_hi = __shfl_xor_sync(0xffffffffu, hi_v, o);
                const bool ok_hi = __shfl_xor_sync(0xffffffffu, (int) have_hi, o) != 0;
                if (ok_hi && (!have_hi || o_hi > hi_v)) { hi_v = o_hi; have_hi = true; }
                const float o_lo = __shfl_xor_sync(0xffffffffu, lo_v, o);
                const bool ok_lo = __shfl_xor_sync(0xffffffffu, (int) have_lo, o) != 0;
                if (ok_lo && (!have_lo || o_lo > lo_v)) { lo_v = o_lo; have_lo = true; }
                const float o_ap = __shfl_xor_sync(0xffffffffu, ap_v, o);
                const int o_r    = __shfl_xor_sync(0xffffffffu, row_v, o);
                const bool ok_ap = __shfl_xor_sync(0xffffffffu, (int) have_ap, o) != 0;
                if (ok_ap && (!have_ap || o_ap > ap_v || (o_ap == ap_v && o_r < row_v))) {
                    ap_v = o_ap; row_v = o_r; have_ap = true;
                }
            }
            if (l16 == 0) {
                d_tile_hi[(size_t) tk * (size_t) n_tiles + (size_t) tile] = have_hi ? hi_v : -1e38f;
                if (have_lo) vh_atomic_max_float(d_max_lo + tk, lo_v);
                if (have_ap) atomicMax(d_seed_best + tk, vh_pack_val_row(ap_v, row_v));
            }
        }
    }
    return;
#endif

    // WMMA Epilogue: lane (hi, l16) holds token tk = l16 and 8 rows:
    //   gfx11: row k has r = tile * 16 + 2 * k + hi
    //   gfx12: row k has r = tile * 16 + 8 * hi + k
    float best_hi = 0.0f, best_lo = 0.0f, best_ap = 0.0f;
    int   best_r  = n_out - 1;
    bool  have    = false;
    const int tk  = l16;

    if (tk < T) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#if FNX_VHEAD_GFX11
            const int r = tile * 16 + 2 * k + hi;
#else
            const int r = tile * 16 + 8 * hi + k;
#endif
            if (r < n_out) {
                const uint4 rpk = __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r * kVhRhoGroups));
                const __half2* rh = reinterpret_cast<const __half2*>(&rpk);
                float rad = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 rf = __half22float2(rh[j]);
                    rad = fmaf(rf.x, s_xnorm[tk][2 * j + 0], rad);
                    rad = fmaf(rf.y, s_xnorm[tk][2 * j + 1], rad);
                }
                const float ap = acc[k];
                rad += 1e-3f * fabsf(ap) + 1e-4f;
                const float hi_v = ap + rad;
                const float lo_v = ap - rad;
                if (!have || hi_v > best_hi) best_hi = hi_v;
                if (!have || lo_v > best_lo) best_lo = lo_v;
                if (!have || ap > best_ap || (ap == best_ap && r < best_r)) {
                    best_ap = ap;
                    best_r  = r;
                }
                have = true;
            }
        }
    }

    const float o_hi = __shfl_xor_sync(0xffffffffu, best_hi, 16);
    const float o_lo = __shfl_xor_sync(0xffffffffu, best_lo, 16);
    const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, 16);
    const int   o_r  = __shfl_xor_sync(0xffffffffu, best_r, 16);
    const bool  o_have = __shfl_xor_sync(0xffffffffu, (int) have, 16) != 0;
    if (o_have) {
        if (!have || o_hi > best_hi) best_hi = o_hi;
        if (!have || o_lo > best_lo) best_lo = o_lo;
        if (!have || o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) {
            best_ap = o_ap;
            best_r  = o_r;
        }
        have = true;
    }

    if (hi == 0 && tk < T) {
        d_tile_hi[(size_t) tk * (size_t) n_tiles + (size_t) tile] = have ? best_hi : -1e38f;
        if (have) {
            vh_atomic_max_float(d_max_lo + tk, best_lo);
            atomicMax(d_seed_best + tk, vh_pack_val_row(best_ap, best_r));
        }
    }
}
#else
template <int MODE, int MAX_NTILES>
__global__ void __launch_bounds__(128) vh_stage1_cuda_kernel(
    const uint2* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const uint16_t* __restrict__ m_tiled,
    const uint16_t* __restrict__ rho_sb, const block_q8_1* __restrict__ xq, const float* __restrict__ x_norm_sb,
    const float* __restrict__ x_sum, int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_seed_best) {
#if FNX_VHEAD_SM80
    constexpr bool IS_Q6K = (MODE == 1);
    constexpr bool HAS_OFF = (MODE == 2);
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ float s_dx[MAX_T * 8];
    __shared__ float s_xsum[IS_Q6K ? 1 : (MAX_T * 8)];
    __shared__ float s_xnorm_sb[MAX_T][kVhRhoGroups];

    for (int idx = tid; idx < MAX_T * kVhRhoGroups; idx += 128) {
        const int t = idx / kVhRhoGroups;
        const int gg = idx - t * kVhRhoGroups;
        s_xnorm_sb[t][gg] = t < T ? x_norm_sb[(size_t) t * kVhRhoGroups + gg] : 0.0f;
    }

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint2* hi2_base = hi_tiled + (size_t) tile * nb32 * 32u + lane;
    const uint16_t* dt_base = d_tiled + (size_t) tile * nb32 * 16u;
    const uint16_t* mt_base = HAS_OFF ? (m_tiled + (size_t) tile * nb32 * 16u) : nullptr;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < MAX_T * 8; idx += 128) {
            const int t = idx >> 3;
            const int b = idx & 7;
            if (t < T) {
                const block_q8_1& blk = xq[(size_t) t * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = (MODE == 0) ? (16.0f * dx) : dx;
                if constexpr (HAS_OFF) {
                    s_xsum[idx] = x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                } else if constexpr (!IS_Q6K) {
                    s_xsum[idx] = 8.0f * x_sum[(size_t) t * nb32 + (k_blk0 + b)];
                }
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(src32[0], src32[1], src32[2], src32[3]);
                dst4[1] = make_uint4(src32[4], src32[5], src32[6], src32[7]);
            } else {
                s_dx[idx] = 0.0f;
                if constexpr (!IS_Q6K) s_xsum[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint2 pk = __ldg(hi2_base + (size_t) (k_blk0 + b) * 32u);
            const uint32_t a0 = vh_unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
            const uint32_t a1 = vh_unpack_s4x4((uint16_t) (pk.x >> 16));
            const uint32_t a2 = vh_unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
            const uint32_t a3 = vh_unpack_s4x4((uint16_t) (pk.y >> 16));
            const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
            const float dw0 = __half2float(__ushort_as_half(__ldg(db + g)));
            const float dw1 = __half2float(__ushort_as_half(__ldg(db + 8 + g)));
            float off0 = 0.0f, off1 = 0.0f;
            if constexpr (HAS_OFF) {
                const uint16_t* mb = mt_base + (size_t) (k_blk0 + b) * 16u;
                off0 = __half2float(__ushort_as_half(__ldg(mb + g)));
                off1 = __half2float(__ushort_as_half(__ldg(mb + 8 + g)));
            }

#pragma unroll
            for (int nt = 0; nt < MAX_NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                vh_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float f0 = static_cast<float>(d[0]);
                const float f1 = static_cast<float>(d[1]);
                const float f2 = static_cast<float>(d[2]);
                const float f3 = static_cast<float>(d[3]);
                if constexpr (IS_Q6K) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, acc[nt][3]);
                } else if constexpr (HAS_OFF) {
                    acc[nt][0] = fmaf(dw0 * s_dx[t0 * 8 + b], f0, fmaf(off0, s_xsum[t0 * 8 + b], acc[nt][0]));
                    acc[nt][1] = fmaf(dw0 * s_dx[t1 * 8 + b], f1, fmaf(off0, s_xsum[t1 * 8 + b], acc[nt][1]));
                    acc[nt][2] = fmaf(dw1 * s_dx[t0 * 8 + b], f2, fmaf(off1, s_xsum[t0 * 8 + b], acc[nt][2]));
                    acc[nt][3] = fmaf(dw1 * s_dx[t1 * 8 + b], f3, fmaf(off1, s_xsum[t1 * 8 + b], acc[nt][3]));
                } else {
                    acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], f0, s_xsum[t0 * 8 + b]), acc[nt][0]);
                    acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], f1, s_xsum[t1 * 8 + b]), acc[nt][1]);
                    acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], f2, s_xsum[t0 * 8 + b]), acc[nt][2]);
                    acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], f3, s_xsum[t1 * 8 + b]), acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

    float r0_g[kVhRhoGroups], r1_g[kVhRhoGroups];
    {
        const uint4 pk0 = v0 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r0 * kVhRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pk1 = v1 ? __ldg(reinterpret_cast<const uint4*>(rho_sb + (size_t) r1 * kVhRhoGroups))
                             : make_uint4(0u, 0u, 0u, 0u);
        const __half2* h0 = reinterpret_cast<const __half2*>(&pk0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&pk1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f0 = __half22float2(h0[j]);
            const float2 f1 = __half22float2(h1[j]);
            r0_g[2 * j + 0] = f0.x; r0_g[2 * j + 1] = f0.y;
            r1_g[2 * j + 0] = f1.x; r1_g[2 * j + 1] = f1.y;
        }
    }

#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tc = ts[c];
            const bool active = tc < T;
            const float ap0 = acc[nt][c];
            const float ap1 = acc[nt][2 + c];
            float rad0 = 0.0f, rad1 = 0.0f;
            if (active) {
#pragma unroll
                for (int gg = 0; gg < kVhRhoGroups; ++gg) {
                    const float xn = s_xnorm_sb[tc][gg];
                    rad0 = fmaf(r0_g[gg], xn, rad0);
                    rad1 = fmaf(r1_g[gg], xn, rad1);
                }
                rad0 += 1e-3f * fabsf(ap0) + 1e-4f;
                rad1 += 1e-3f * fabsf(ap1) + 1e-4f;
            }
            const bool have0 = active && v0;
            const bool have1 = active && v1;
            float tile_lo = 0.0f, tile_hi = 0.0f, best_ap = 0.0f;
            int32_t best_r = n_out - 1;
            bool have = false;
            if (have0) {
                tile_lo = ap0 - rad0; tile_hi = ap0 + rad0; best_ap = ap0; best_r = r0; have = true;
            }
            if (have1) {
                if (!have || (ap1 - rad1) > tile_lo) tile_lo = ap1 - rad1;
                if (!have || (ap1 + rad1) > tile_hi) tile_hi = ap1 + rad1;
                if (!have || ap1 > best_ap || (ap1 == best_ap && r1 < best_r)) { best_ap = ap1; best_r = r1; }
                have = true;
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                const float o_lo = __shfl_xor_sync(0xffffffffu, tile_lo, o);
                const float o_hi = __shfl_xor_sync(0xffffffffu, tile_hi, o);
                const float o_ap = __shfl_xor_sync(0xffffffffu, best_ap, o);
                const int32_t o_r = __shfl_xor_sync(0xffffffffu, best_r, o);
                const bool o_have = __shfl_xor_sync(0xffffffffu, (int) have, o) != 0;
                if (o_have) {
                    if (!have || o_lo > tile_lo) tile_lo = o_lo;
                    if (!have || o_hi > tile_hi) tile_hi = o_hi;
                    if (!have || o_ap > best_ap || (o_ap == best_ap && o_r < best_r)) { best_ap = o_ap; best_r = o_r; }
                    have = true;
                }
            }
            if (active && g == 0) {
                d_tile_hi[(size_t) tc * (size_t) n_tiles + (size_t) tile] = have ? tile_hi : -1e38f;
                if (have) {
                    if (tile_lo > vh_ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + tc))) {
                        vh_atomic_max_float(d_max_lo + tc, tile_lo);
                    }
                    const unsigned long long seed_cand = vh_pack_val_row(best_ap, best_r);
                    if (seed_cand > *reinterpret_cast<volatile unsigned long long*>(d_seed_best + tc)) {
                        atomicMax(d_seed_best + tc, seed_cand);
                    }
                }
            }
        }
    }
#else
    (void) hi_tiled; (void) d_tiled; (void) m_tiled; (void) rho_sb; (void) xq; (void) x_norm_sb; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_seed_best;
#endif
}
#endif

// ---- Exact dot helpers for Seed & Stage 2 (uses qdot.cuh's qd_dp4a) ----

__device__ __forceinline__ float vh_exact_dot_q8_0_warp(const uint8_t* __restrict__ raw_w, int row,
                                                        const block_q8_1* __restrict__ xt, int nb32, int lane) {
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nb32 * 34u;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = rsrc + (size_t) b * 34u;
        const float dw = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t* p = blk + 2 + j * 4;
            const int wv = (int) ((uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24));
            dot = qd_dp4a(wv, x4[j], dot);
        }
        sum = fmaf(dw * dx, (float) dot, sum);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

__device__ __forceinline__ float vh_exact_dot_q6_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                        const block_q8_1* __restrict__ xt, int n_in, int lane) {
    const int nsb = n_in >> 8;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * 210u;
    float ps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int iqs = lane;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rsrc + (size_t) sb * 210u;
        const int half32 = iqs >> 4;
        const int rem16 = iqs & 15;
        const int bq8_offset = 4 * half32 + (rem16 >> 3);
        const int scale_offset = 8 * half32 + (rem16 >> 2);
        const int vh_shift = 2 * (rem16 >> 3);
        const uint8_t* ql_p = blk + iqs * 4;
        const uint8_t* qh_p = blk + 128 + (8 * half32 + (rem16 & 7)) * 4;
        const uint32_t vl = (uint32_t) ql_p[0] | ((uint32_t) ql_p[1] << 8) |
                            ((uint32_t) ql_p[2] << 16) | ((uint32_t) ql_p[3] << 24);
        const uint32_t vh_raw = (uint32_t) qh_p[0] | ((uint32_t) qh_p[1] << 8) |
                                ((uint32_t) qh_p[2] << 16) | ((uint32_t) qh_p[3] << 24);
        const uint32_t vh = vh_raw >> vh_shift;
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192) + scale_offset;
        const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
        const int u_idx = iqs & 7;
        const block_q8_1* xb = xt + sb * 8;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int sc = (int) scales[4 * i];
            const uint32_t vil = (vl >> (4 * i)) & 0x0F0F0F0Fu;
            const uint32_t vih = ((vh >> (4 * i)) << 4) & 0x30303030u;
            const uint32_t u4 = vil | vih;
            const uint32_t vi = ((u4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const int u = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[u_idx];
            const float d8 = __low2float(xb[bq8_offset + 2 * i].ds);
            sumf += d8 * (float) (qd_dp4a((int) vi, u, 0) * sc);
        }
#if FNX_HIP
        ps[sb & 3] += d_all * sumf;
#else
        ps[0] += d_all * sumf;
#endif
    }
#if FNX_HIP
    float sum = ((ps[0] + ps[1]) + ps[2]) + ps[3];
#else
    float sum = ps[0];
#endif
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

template <bool IS_Q5K>
__device__ __forceinline__ float vh_exact_dot_q45_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                         const block_q8_1* __restrict__ xt, int n_in, int lane) {
    const int nb32 = n_in >> 5;
    const int nsb = n_in >> 8;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * kBlkBytes;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const int sb = b >> 3;
        const int sub = b & 7;
        const int pair = sub >> 1;
        const int sh = 4 * (sub & 1);
        const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
        const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        uint8_t sc_u, mn_u;
        vh_get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
        const float d_sub = d_all * (float) sc_u;
        const float m_sub = m_all * (float) mn_u;
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
        const uint8_t* qh = blk + 16;
        int dot1 = 0, sumq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t* qp = qs + j * 4;
            uint32_t ql = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16) | ((uint32_t) qp[3] << 24);
            uint32_t wv = (ql >> sh) & 0x0F0F0F0Fu;
            if constexpr (IS_Q5K) {
                const uint8_t* hp = qh + j * 4;
                uint32_t h4 = (uint32_t) hp[0] | ((uint32_t) hp[1] << 8) | ((uint32_t) hp[2] << 16) | ((uint32_t) hp[3] << 24);
                wv |= ((h4 >> sub) & 0x01010101u) << 4;
            }
            dot1 = qd_dp4a((int) wv, x4[j], dot1);
            sumq = qd_dp4a(0x01010101, x4[j], sumq);
        }
        sum = fmaf(d_sub * dx, (float) dot1, fmaf(-m_sub * dx, (float) sumq, sum));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

template <uint32_t TYPE>
__device__ __forceinline__ float vh_exact_dot_dispatch(const uint8_t* __restrict__ raw_w, int row,
                                                        const block_q8_1* __restrict__ xt, int n_in, int lane) {
    if constexpr (TYPE == T_Q6_K) return vh_exact_dot_q6_k_warp(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == T_Q4_K) return vh_exact_dot_q45_k_warp<false>(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == T_Q5_K) return vh_exact_dot_q45_k_warp<true>(raw_w, row, xt, n_in, lane);
    else return vh_exact_dot_q8_0_warp(raw_w, row, xt, n_in >> 5, lane);
}

template <uint32_t TYPE>
__global__ void __launch_bounds__(32) vh_eval_seed_kernel(
    const uint8_t* __restrict__ raw_w, const block_q8_1* __restrict__ xq, int n_in, int n_out,
    const unsigned long long* __restrict__ d_seed_best,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const unsigned long long seed_pk = d_seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = (int) (0xFFFFFFFFu - (uint32_t) (seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_out) return;
    const int nb32 = n_in >> 5;
    const block_q8_1* xt = xq + (size_t) t * (size_t) nb32;
    const float val = vh_exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
    if (lane == 0 && isfinite(val)) {
        vh_atomic_max_float(d_max_lo + t, val);
        atomicMax(d_best + t, vh_pack_val_row(val, row));
    }
}

template <uint32_t TYPE>
__global__ void __launch_bounds__(128) vh_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const block_q8_1* __restrict__ xq, int n_in, int n_out, int n_tiles,
    const int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best, unsigned* __restrict__ err) {
    const int t = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = (int) blockIdx.x * 4 + warp;
    const int total_warps = (int) gridDim.x * 4;

    const float final_lo = vh_ordered_to_float(d_max_lo[t]);
    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;
    const int nb32 = n_in >> 5;
    const block_q8_1* xt = xq + (size_t) t * (size_t) nb32;

    unsigned long long best = 0ull;
    bool bad = false;

    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        if (th[tile] < final_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
        for (int row = r0; row < r_end; ++row) {
            const float val = vh_exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
            if (lane == 0) {
                if (!isfinite(val)) bad = true;
                const unsigned long long cand = vh_pack_val_row(val, row);
                if (cand > best) best = cand;
            }
        }
    }
    if (lane == 0) {
        if (bad && err) atomicOr(err, 16u);
        if (best != 0ull) atomicMax(d_best + t, best);
    }
}

__global__ void vh_extract_best_kernel(const unsigned long long* __restrict__ d_best,
                                       const float* __restrict__ d_x_norm, int T, int v0,
                                       float* __restrict__ bv, int* __restrict__ bi,
                                       unsigned* __restrict__ err, void* greedy_pkt) {
    const int t = (int) threadIdx.x;
    if (t >= T) return;
    const unsigned long long packed = d_best[t];
    const float v = (packed != 0ull) ? vh_fkey_inv((uint32_t) (packed >> 32)) : -INFINITY;
    const int row = (packed != 0ull) ? (int) ~(uint32_t) packed : 0;
    const int tok = row + v0;
    if ((packed == 0ull || !isfinite(d_x_norm[t]) || !isfinite(v)) && err) {
        atomicOr(err, 16u);
    }
    bv[t] = v;
    bi[t] = tok;
    if (greedy_pkt && t == T - 1) {
        ((float*) greedy_pkt)[0] = v;
        ((int*) greedy_pkt)[1] = tok;
        ((unsigned*) greedy_pkt)[2] = err ? *err : 0u;
    }
}

size_t vh_expected_row_bytes(uint32_t type, int n_in) {
    if (type == T_Q8_0) return (size_t) (n_in / 32) * 34u;
    if (type == T_Q4_K) return (size_t) (n_in / 256) * 144u;
    if (type == T_Q5_K) return (size_t) (n_in / 256) * 176u;
    if (type == T_Q6_K) return (size_t) (n_in / 256) * 210u;
    return 0;
}

}  // namespace

bool vhead_bp_supported(uint32_t type, int n_in, int n_out) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return false;
    if (type != T_Q8_0 && type != T_Q4_K && type != T_Q5_K && type != T_Q6_K) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void) cudaGetLastError(); return false; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
#if FNX_HIP
    return prop.warpSize == 32;
#else
    return prop.major >= 8;
#endif
}

void vhead_bp_free(VHeadBp* h) {
    if (!h) return;
    if (h->hi_tiled) cudaFree(h->hi_tiled);
    if (h->d_tiled) cudaFree(h->d_tiled);
    if (h->m_tiled) cudaFree(h->m_tiled);
    if (h->rho_sb) cudaFree(h->rho_sb);
    if (h->d_x_norm) cudaFree(h->d_x_norm);
    if (h->d_x_norm_sb) cudaFree(h->d_x_norm_sb);
    if (h->d_x_sum) cudaFree(h->d_x_sum);
    if (h->d_max_lo) cudaFree(h->d_max_lo);
    if (h->d_tile_hi) cudaFree(h->d_tile_hi);
    if (h->d_seed_best) cudaFree(h->d_seed_best);
    if (h->d_best) cudaFree(h->d_best);
    delete h;
}

VHeadBp* vhead_bp_build(const DW& W) {
    if (!W.p || !vhead_bp_supported(W.type, W.n_in, W.n_out)) return nullptr;
    const size_t exp_rb = vh_expected_row_bytes(W.type, W.n_in);
    if (exp_rb == 0 || W.row_bytes != exp_rb) return nullptr;

    auto* h = new VHeadBp();
    h->type = W.type;
    h->n_in = W.n_in;
    h->n_out = W.n_out;
    h->n_tiles = (W.n_out + 15) >> 4;
    h->nb32 = W.n_in >> 5;
    h->raw_w = W.p;

    const bool has_off = (W.type == T_Q4_K || W.type == T_Q5_K);
    const size_t hi_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) h->n_out * (size_t) kVhRhoGroups * sizeof(uint16_t);
    const size_t scratch_xnorm = VHeadBp::kMaxT * sizeof(float);
    const size_t scratch_xnorm_sb = (size_t) VHeadBp::kMaxT * (size_t) kVhRhoGroups * sizeof(float);
    const size_t scratch_xsum = (size_t) VHeadBp::kMaxT * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = VHeadBp::kMaxT * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) VHeadBp::kMaxT * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_seed = VHeadBp::kMaxT * sizeof(unsigned long long);
    const size_t scratch_best = VHeadBp::kMaxT * sizeof(unsigned long long);

    const bool ok = cudaMalloc(&h->hi_tiled, hi_bytes) == cudaSuccess &&
                    cudaMalloc(&h->d_tiled, d_bytes) == cudaSuccess &&
                    (!has_off || cudaMalloc(&h->m_tiled, m_bytes) == cudaSuccess) &&
                    cudaMalloc(&h->rho_sb, rho_bytes) == cudaSuccess &&
                    cudaMalloc(&h->d_x_norm, scratch_xnorm) == cudaSuccess &&
                    cudaMalloc(&h->d_x_norm_sb, scratch_xnorm_sb) == cudaSuccess &&
                    cudaMalloc(&h->d_x_sum, scratch_xsum) == cudaSuccess &&
                    cudaMalloc(&h->d_max_lo, scratch_maxlo) == cudaSuccess &&
                    cudaMalloc(&h->d_tile_hi, scratch_tilehi) == cudaSuccess &&
                    cudaMalloc(&h->d_seed_best, scratch_seed) == cudaSuccess &&
                    cudaMalloc(&h->d_best, scratch_best) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        vhead_bp_free(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + rho_bytes + scratch_xnorm + scratch_xnorm_sb +
                     scratch_xsum + scratch_maxlo + scratch_tilehi + scratch_seed + scratch_best;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    const auto* raw = reinterpret_cast<const uint8_t*>(W.p);
#if FNX_HIP
    if (W.type == T_Q8_0) {
        vh_repack_q8_0_hip_kernel<<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->rho_sb, W.n_in, W.n_out);
    } else if (W.type == T_Q4_K) {
        vh_repack_q45_k_hip_kernel<false><<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, W.n_in, W.n_out);
    } else if (W.type == T_Q5_K) {
        vh_repack_q45_k_hip_kernel<true><<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, W.n_in, W.n_out);
    } else {
        vh_repack_q6_k_hip_kernel<<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->rho_sb, W.n_in, W.n_out);
    }
#else
    if (W.type == T_Q8_0) {
        vh_repack_q8_0_cuda_kernel<<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->rho_sb, W.n_in, W.n_out);
    } else if (W.type == T_Q4_K) {
        vh_repack_q45_k_cuda_kernel<false><<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, W.n_in, W.n_out);
    } else if (W.type == T_Q5_K) {
        vh_repack_q45_k_cuda_kernel<true><<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, W.n_in, W.n_out);
    } else {
        vh_repack_q6_k_cuda_kernel<<<grid, 256>>>(raw, h->hi_tiled, h->d_tiled, h->rho_sb, W.n_in, W.n_out);
    }
#endif
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        vhead_bp_free(h);
        return nullptr;
    }
    return h;
}

void vhead_bp_argmax(VHeadBp* h, const DW& W, const void* y, int T, int v0, float* best_v, int* best_i,
                     unsigned* err, void* st, void* greedy_pkt) {
    if (!h || !W.p || !y || T < 1 || T > VHeadBp::kMaxT)
        throw std::runtime_error("vhead_bp_argmax: invalid handle or T");
    if (h->type != W.type || h->n_in != W.n_in || h->n_out != W.n_out)
        throw std::runtime_error("vhead_bp_argmax: weight shape mismatch");
    const cudaStream_t s = (cudaStream_t) st;
    const auto* xq = reinterpret_cast<const block_q8_1*>(y);
    const auto* raw = reinterpret_cast<const uint8_t*>(W.p);
    const bool is_q6k = (h->type == T_Q6_K);
    const bool has_off = (h->type == T_Q4_K || h->type == T_Q5_K);

    vh_prep_kernel<<<(unsigned) T, 128, 0, s>>>(
        xq, h->n_in, T, h->d_x_norm, h->d_x_norm_sb, h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);

    const unsigned grid_s1 = (unsigned) ((h->n_tiles + 3) / 4);
#if FNX_HIP
    if (is_q6k) {
        vh_stage1_hip_kernel<1><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else if (has_off) {
        vh_stage1_hip_kernel<2><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else {
        vh_stage1_hip_kernel<0><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    }
#else
    const int ntiles = T <= 8 ? 1 : 2;
    if (is_q6k) {
        if (ntiles == 1)
            vh_stage1_cuda_kernel<1, 1><<<grid_s1, 128, 0, s>>>(
                h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
                h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vh_stage1_cuda_kernel<1, 2><<<grid_s1, 128, 0, s>>>(
                h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
                h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else if (has_off) {
        if (ntiles == 1)
            vh_stage1_cuda_kernel<2, 1><<<grid_s1, 128, 0, s>>>(
                h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
                h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vh_stage1_cuda_kernel<2, 2><<<grid_s1, 128, 0, s>>>(
                h->hi_tiled, h->d_tiled, h->m_tiled, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
                h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    } else {
        if (ntiles == 1)
            vh_stage1_cuda_kernel<0, 1><<<grid_s1, 128, 0, s>>>(
                h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
                h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
        else
            vh_stage1_cuda_kernel<0, 2><<<grid_s1, 128, 0, s>>>(
                h->hi_tiled, h->d_tiled, nullptr, h->rho_sb, xq, h->d_x_norm_sb, h->d_x_sum,
                h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_seed_best);
    }
#endif

    const dim3 grid_s2(32u, (unsigned) T);
    if (h->type == T_Q6_K) {
        vh_eval_seed_kernel<T_Q6_K><<<(unsigned) T, 32, 0, s>>>(raw, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vh_stage2_tiles_kernel<T_Q6_K><<<grid_s2, 128, 0, s>>>(raw, xq, h->n_in, h->n_out, h->n_tiles, h->d_max_lo, h->d_tile_hi, h->d_best, err);
    } else if (h->type == T_Q4_K) {
        vh_eval_seed_kernel<T_Q4_K><<<(unsigned) T, 32, 0, s>>>(raw, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vh_stage2_tiles_kernel<T_Q4_K><<<grid_s2, 128, 0, s>>>(raw, xq, h->n_in, h->n_out, h->n_tiles, h->d_max_lo, h->d_tile_hi, h->d_best, err);
    } else if (h->type == T_Q5_K) {
        vh_eval_seed_kernel<T_Q5_K><<<(unsigned) T, 32, 0, s>>>(raw, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vh_stage2_tiles_kernel<T_Q5_K><<<grid_s2, 128, 0, s>>>(raw, xq, h->n_in, h->n_out, h->n_tiles, h->d_max_lo, h->d_tile_hi, h->d_best, err);
    } else {
        vh_eval_seed_kernel<T_Q8_0><<<(unsigned) T, 32, 0, s>>>(raw, xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
        vh_stage2_tiles_kernel<T_Q8_0><<<grid_s2, 128, 0, s>>>(raw, xq, h->n_in, h->n_out, h->n_tiles, h->d_max_lo, h->d_tile_hi, h->d_best, err);
    }
    vh_extract_best_kernel<<<1, 32, 0, s>>>(h->d_best, h->d_x_norm, T, v0, best_v, best_i, err, greedy_pkt);
    ck_launch("vhead_bp_argmax");
}

}  // namespace fnx
