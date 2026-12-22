// Muse-Glimmer kernels that only exist for the AMD cards: the peer-push AllReduce, the Q4_K -> FP16 unpacker that feeds
// the FP16 matrix kernels of prefill/wmma_gemm.cu, and the wave32 matrix (WMMA) attention.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "gl_kernels.cuh"

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define GL_WMMA_DEVICE 1
#endif

namespace fnx::gl::kernels {

#if defined(FNX_HIP)

constexpr int       P2P_BLKS       = 96;
constexpr long long P2P_WAIT_TICKS = 1000000000LL;   // 10 s of the 100 MHz wall clock

// x += the other card's x. Both cards run this at the same time: each block stores its slice into the peer's receive buffer,
// raises the peer's flag to `tag`, waits for its own flag and adds what arrived. Two slots alternate with the tag, so a card
// that is one call ahead never overwrites a slice the other has not read yet. HALF: the slices travel as FP16.
// Grid: <= P2P_BLKS, Block: 256; count is a multiple of 8.
template <bool HALF>
__global__ void __launch_bounds__(256) k_p2p_allreduce(float* __restrict__ x, int count,
                                                       void* __restrict__ my_buf, void* __restrict__ peer_buf,
                                                       uint64_t* __restrict__ my_flag, uint64_t* __restrict__ peer_flag,
                                                       size_t slot_bytes, uint64_t tag, uint32_t* __restrict__ err) {
    if (*reinterpret_cast<const volatile uint32_t*>(err)) return;
    const int slot  = (int) (tag & 1u);
    const int n8    = count >> 3;
    const int chunk = (n8 + gridDim.x - 1) / gridDim.x;
    const int e0    = blockIdx.x * chunk;
    const int e1    = min(n8, e0 + chunk);
    char*       dst = static_cast<char*>(peer_buf) + slot * slot_bytes;
    const char* src = static_cast<const char*>(my_buf) + slot * slot_bytes;
    uint64_t* theirs = peer_flag + slot * P2P_BLKS + blockIdx.x;
    uint64_t* mine   = my_flag + slot * P2P_BLKS + blockIdx.x;
    float4* x4 = reinterpret_cast<float4*>(x);

    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        const float4 a = x4[2 * e], b = x4[2 * e + 1];
        if constexpr (HALF) {
            const __half2 h[4] = {__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
                                  __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)};
            uint4 p;
            __builtin_memcpy(&p, h, 16);
            reinterpret_cast<uint4*>(dst)[e] = p;
        } else {
            reinterpret_cast<float4*>(dst)[2 * e]     = a;
            reinterpret_cast<float4*>(dst)[2 * e + 1] = b;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(theirs, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const long long t0 = wall_clock64();
        while (__hip_atomic_load(mine, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != tag) {
            if (wall_clock64() - t0 > P2P_WAIT_TICKS) {
                *reinterpret_cast<volatile uint32_t*>(err) = 1u;
                break;
            }
        }
    }
    __syncthreads();
    // The flag's release / acquire pair orders the slice before it; the fence drops what this wave's caches still hold of the
    // slot, so plain 16-byte loads read what arrived (8-byte system-scope loads took as long as the transfer itself).
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (*reinterpret_cast<const volatile uint32_t*>(err)) return;

    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        float4 r[2];
        if constexpr (HALF) {
            const uint4 p = reinterpret_cast<const uint4*>(src)[e];
            __half2 h[4];
            __builtin_memcpy(h, &p, 16);
            const float2 f[4] = {__half22float2(h[0]), __half22float2(h[1]), __half22float2(h[2]), __half22float2(h[3])};
            r[0] = make_float4(f[0].x, f[0].y, f[1].x, f[1].y);
            r[1] = make_float4(f[2].x, f[2].y, f[3].x, f[3].y);
        } else {
            r[0] = reinterpret_cast<const float4*>(src)[2 * e];
            r[1] = reinterpret_cast<const float4*>(src)[2 * e + 1];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 a = x4[2 * e + i];
            x4[2 * e + i] = make_float4(a.x + r[i].x, a.y + r[i].y, a.z + r[i].z, a.w + r[i].w);
        }
    }
}

// ---------------------------------------------------------------------------
// Weights in tiles of 16 rows, the shape one matrix op eats: lane l of a wave loads row l, and the 16 lanes together read
// one contiguous piece of memory. Rearranged in place after loading (k_tile_*); a tile covers the same bytes as its rows.
//   Q4_K      [tile][superblock][9 pieces][16 rows] x 16 bytes. Piece 0 is the block header (d, dmin, packed 6-bit scales),
//             piece 1 + g the 32 weights of scale group g: 8 per word, pair i of a word at bits 4i and 16 + 4i.
//   F16/BF16  [tile][16 columns][16 rows] x 16 FP16 weights.
// ---------------------------------------------------------------------------
constexpr int Q4K_TILE = 9 * 16;   // uint4 per tile and superblock

__global__ void k_tile_q4k(const uint4* __restrict__ src, uint4* __restrict__ dst, int n_out, int n_sb) {
    const size_t total = (size_t) n_out * n_sb * 9;
    for (size_t e = blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (size_t) gridDim.x * blockDim.x) {
        const size_t blk = e / 9, row = blk / n_sb, sb = blk % n_sb;
        const int    p   = (int) (e % 9);
        const uint4* b   = src + blk * 9;
        uint4 v = b[0];
        if (p > 0) {
            const int g = p - 1, sh = (g & 1) * 4;
            const uint8_t* q = reinterpret_cast<const uint8_t*>(b + 1) + (g >> 1) * 32;
            uint32_t o[4] = {0, 0, 0, 0};
            for (int i = 0; i < 32; ++i) o[i >> 3] |= (uint32_t) (q[i] >> sh & 15) << ((i & 6) * 2 + (i & 1) * 16);
            v = make_uint4(o[0], o[1], o[2], o[3]);
        }
        dst[((row >> 4) * n_sb + sb) * Q4K_TILE + p * 16 + (row & 15)] = v;
    }
}

template <bool BF16>
__global__ void k_tile_16bit(const uint16_t* __restrict__ src, __half* __restrict__ dst, int n_out, int n_in) {
    const size_t total = (size_t) n_out * n_in;
    for (size_t e = blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (size_t) gridDim.x * blockDim.x) {
        const size_t row = e / n_in, k = e % n_in;
        const __half v = BF16 ? __float2half(bf16_to_f32(src[e])) : reinterpret_cast<const __half*>(src)[e];
        dst[(row >> 4) * 16 * n_in + (k >> 4) * 256 + (row & 15) * 16 + (k & 15)] = v;
    }
}

// Scale and offset of group g from a block header, as weight = (16 + q) * s + c, scaled up by Q4K_GAIN so that small
// weights keep all FP16 bits.
constexpr float Q4K_GAIN = 64.0f;
__device__ __forceinline__ void q4k_scale(const uint4& h, int g, float gain, float& s, float& c) {
    const float2 dm = __half22float2(__builtin_bit_cast(__half2, h.x));
    const int b = (g & 3) * 8;
    uint32_t ls, lm;
    if (g < 4) {
        ls = h.y >> b & 63u;
        lm = h.z >> b & 63u;
    } else {
        ls = (h.w >> b & 15u) | (h.y >> (b + 6) & 3u) << 4;
        lm = (h.w >> (b + 4) & 15u) | (h.z >> (b + 6) & 3u) << 4;
    }
    s = gain * dm.x * (float) ls;
    c = -gain * dm.y * (float) lm - 16.0f * s;
}
// Weights 2i, 2i + 1 of a word as FP16 16 + q: the 4 bits go to the top of the mantissa, so no conversion is needed.
__device__ __forceinline__ __half2 q4k_pair(uint32_t w, int i) {
    const uint32_t t = i == 0 ? w << 6 : i == 1 ? w << 2 : i == 2 ? w >> 2 : w >> 6;
    return __builtin_bit_cast(__half2, (t & 0x03C003C0u) | 0x4C004C00u);
}

// Tiled Q4_K -> FP16 rows for the prompt's matrix products. Block: 256, one wave per (tile, superblock, 4 scale groups).
__global__ void __launch_bounds__(256) k_unpack_q4k_f16(const uint4* __restrict__ w, __half* __restrict__ out, int n_out, int n_sb) {
    const int unit = blockIdx.x * 8 + (threadIdx.x >> 5);          // (tile, superblock) * 4 + pair of groups
    const int lane = threadIdx.x & 31, lo = lane & 15;
    const int cell = unit >> 2, tile = cell / n_sb, sb = cell % n_sb, g = (unit & 3) * 2 + (lane >> 4);
    if (tile * 16 >= n_out) return;
    const uint4* ws = w + (size_t) cell * Q4K_TILE + lo;
    float s, c;
    q4k_scale(ws[0], g, 1.0f, s, c);
    c += 16.0f * s;
    const uint4 raw = ws[16 + g * 16];
    const uint32_t v[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4* o = reinterpret_cast<uint4*>(out + ((size_t) (tile * 16 + lo) * n_sb + sb) * 256 + g * 32);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        __half2 h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t t = v[d] >> (4 * i);
            h[i] = __floats2half2_rn((float) (t & 15u) * s + c, (float) (t >> 16 & 15u) * s + c);
        }
        uint4 p;
        __builtin_memcpy(&p, h, 16);
        o[d] = p;
    }
}

// Up to 4 matrices with the same input, one launch: the attention's q / k / v / gate, the FFN's gate / up.
struct TiledSet {
    const uint4* w[4];
    float*       out[4];
    int          n_out[4];
    int          tiles[4];   // running count of 16-row tiles, up to and including this matrix
};

#if defined(GL_WMMA_DEVICE)
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using f8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ h16 load_h16(const void* p) {
    h16 v;
    __builtin_memcpy(&v, static_cast<const uint4*>(p), 32);
    return v;
}
__device__ __forceinline__ h16 q4k_fragment(uint32_t w0, uint32_t w1, __half2 s, __half2 c) {
    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        h[i]     = __hfma2(q4k_pair(w0, i), s, c);
        h[4 + i] = __hfma2(q4k_pair(w1, i), s, c);
    }
    h16 v;
    __builtin_memcpy(&v, h, 32);
    return v;
}
#endif

// out = W x for up to 16 * TT token rows on tiled weights: Q4_K weights become FP16 in registers and go straight into the
// matrix unit, once per 16 tokens, so a pass costs the same for 1 row and for 16. A block owns one tile; its 8 waves share
// the columns and add up in LDS.
// Grid: set.tiles[last], Block: 256
template <bool Q4K, int TT>
__global__ void __launch_bounds__(256) k_tiled_wmma(TiledSet set, const __half* __restrict__ x, int n_in, int T) {
#if defined(GL_WMMA_DEVICE)
    int mat = 0;
    while ((int) blockIdx.x >= set.tiles[mat]) ++mat;
    const int tile = blockIdx.x - (mat ? set.tiles[mat - 1] : 0);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lo = lane & 15;
    const int n_sb = n_in >> 8;
    const int sb0  = wave * n_sb / 8, sb1 = (wave + 1) * n_sb / 8;
    const uint4*  wt = set.w[mat] + (size_t) tile * n_sb * (Q4K ? Q4K_TILE : 512) + (Q4K ? lo : 2 * lo);
    const __half* xr[TT];
    f8 acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        xr[t]  = x + (size_t) min(16 * t + lo, T - 1) * n_in;
        acc[t] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint4* ws = wt + (size_t) sb * (Q4K ? Q4K_TILE : 512);
        uint4 head;
        if constexpr (Q4K) head = ws[0];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            h16 w0, w1;
            if constexpr (Q4K) {
                float s, c;
                q4k_scale(head, g, Q4K_GAIN, s, c);
                const __half2 s2 = __floats2half2_rn(s, s), c2 = __floats2half2_rn(c, c);
                const uint4 raw = ws[16 + g * 16];
                w0 = q4k_fragment(raw.x, raw.y, s2, c2);
                w1 = q4k_fragment(raw.z, raw.w, s2, c2);
            } else {
                w0 = load_h16(ws + g * 64);
                w1 = load_h16(ws + g * 64 + 32);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_h16(xr[t] + sb * 256 + g * 32), w0, acc[t]);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_h16(xr[t] + sb * 256 + g * 32 + 16), w1, acc[t]);
            }
        }
    }

    __shared__ __align__(16) float s_acc[8][32][8 * TT];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) s_acc[wave][lane][8 * t + i] = acc[t][i];
    __syncthreads();
#pragma unroll
    for (int t = 0; t < TT; ++t) {                                 // one (lane, element) cell per thread, summed over the waves
        const int l = threadIdx.x >> 3, e = threadIdx.x & 7;
        const int token = 16 * t + 2 * e + (l >> 4), row = tile * 16 + (l & 15);
        if (token >= T) return;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) v += s_acc[k][l][8 * t + e];
        set.out[mat][(size_t) token * set.n_out[mat] + row] = Q4K ? v * (1.0f / Q4K_GAIN) : v;
    }
#else
    __builtin_trap();
#endif
}

// WMMA attention. One wave32 owns 16 query rows of one head over one split of the keys and keeps everything in registers.
// Per tile of 16 keys: S = K Q^T in 8 matrix ops (lane l holds query row l&15 and 8 of the 16 keys, its twin lane l^16 the
// other 8), the online softmax per row, then O = V^T P in 8 matrix ops. cache_v is stored key-transposed (kv_v_index).
// Grid: (n_head, ceil(T / 16), n_splits), Block: 32
__global__ void __launch_bounds__(32) k_attention_wmma(const float* __restrict__ q,
                                                       const __half* __restrict__ cache_k,
                                                       const __half* __restrict__ cache_v,
                                                       float* __restrict__ out, float* __restrict__ split_buf,
                                                       int pos0, int T, int kv_len, int n_head, int n_kv,
                                                       int sw_win, bool causal, float scale, int n_splits) {
#if defined(GL_WMMA_DEVICE)
    const int h    = blockIdx.x;
    const int t0   = blockIdx.y * 16;
    const int lane = threadIdx.x, lo = lane & 15, hi = lane >> 4;
    const int kv_h = h / (n_head / n_kv);
    const int last = min(T, t0 + 16) - 1;
    const bool live = t0 + lo <= last;

    const int row   = live ? t0 + lo : last;
    const int k_end = causal ? pos0 + row + 1 : kv_len;                      // this row's keys: [k_beg, k_end)
    const int k_beg = sw_win > 0 ? max(0, pos0 + row + 1 - sw_win) : 0;
    const int tile0 = (sw_win > 0 ? max(0, pos0 + t0 + 1 - sw_win) : 0) >> 4;
    const int tile1 = ((causal ? pos0 + last + 1 : kv_len) + 15) >> 4;
    const int chunk = (tile1 - tile0 + n_splits - 1) / n_splits;
    const int ta    = tile0 + (int) blockIdx.z * chunk;
    const int tb    = min(tile1, ta + chunk);

    h16 qf[8];
    const float* qr = q + ((size_t) row * n_head + h) * 128;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 v = *reinterpret_cast<const float4*>(qr + j * 16 + i);
            qf[j][i] = (_Float16) v.x; qf[j][i + 1] = (_Float16) v.y; qf[j][i + 2] = (_Float16) v.z; qf[j][i + 3] = (_Float16) v.w;
        }

    f8 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    float m = -1e30f, l = 0.0f;

    for (int t = ta; t < tb; ++t) {
        const int s0 = t << 4;
        const __half* kr = cache_k + ((size_t) (s0 + lo) * n_kv + kv_h) * 128;
        f8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_h16(kr + j * 16), qf[j], s);
        }
        const bool edge = s0 < k_beg || s0 + 16 > k_end;
        float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] *= scale;
            const int key = s0 + 2 * i + hi;
            if (edge && (key < k_beg || key >= k_end)) s[i] = -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float m_new = fmaxf(m, mx);
        const float alpha = expf(m - m_new);
        m = m_new;

        uint32_t own[4], pw[8];
        float ps = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 p = __floats2half2_rn(expf(s[2 * i] - m), expf(s[2 * i + 1] - m));
            const float2 pf = __half22float2(p);
            ps += pf.x + pf.y;
            __builtin_memcpy(&own[i], &p, 4);
        }
        l = l * alpha + ps + __shfl_xor_sync(0xffffffffu, ps, 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t oth  = __shfl_xor_sync(0xffffffffu, own[i], 16);
            const uint32_t even = hi ? oth : own[i], odd = hi ? own[i] : oth;
            pw[2 * i]     = (even & 0xFFFFu) | (odd << 16);
            pw[2 * i + 1] = (even >> 16) | (odd & 0xFFFF0000u);
        }
        h16 pf;
        __builtin_memcpy(&pf, pw, 32);
        if (alpha != 1.0f) {
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] *= alpha;
        }
        const __half* vt = cache_v + ((size_t) t * n_kv + kv_h) * 2048 + lo * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_h16(vt + j * 256), pf, o[j]);
        }
    }
    if (!live) return;
    float* dst;
    float inv = 1.0f;
    if (n_splits == 1) {
        inv = l > 0.0f ? 1.0f / l : 0.0f;
        dst = out + ((size_t) row * n_head + h) * 128;
    } else {
        dst = split_buf + (((size_t) row * n_head + h) * n_splits + blockIdx.z) * 130;
        if (hi == 0) { dst[128] = m; dst[129] = l; }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[j * 16 + 2 * i + hi] = o[j][i] * inv;
#else
    __builtin_trap();   // the engine starts this kernel on gfx11 cards only
#endif
}

#endif  // FNX_HIP

}  // namespace fnx::gl::kernels
