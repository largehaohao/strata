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

// Waits until the peer has written the slice behind `flag`. All threads of a block call it. False after a timeout.
__device__ __forceinline__ bool p2p_await(const uint64_t* flag, uint64_t tag, uint32_t* err) {
    if (threadIdx.x == 0) {
        const long long t0 = wall_clock64();
        while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != tag) {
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
    return !*reinterpret_cast<const volatile uint32_t*>(err);
}
// One block's part of the exchange: raise the peer's flag to `tag`, then wait for the own one.
__device__ __forceinline__ bool p2p_handshake(const uint64_t* mine, uint64_t* theirs, uint64_t tag, uint32_t* err) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(theirs, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    return p2p_await(mine, tag, err);
}
// Unit e of a slice: 8 floats, sent as FP16 (HALF) or as they are.
template <bool HALF>
__device__ __forceinline__ void p2p_send(void* dst, int e, const float4& a, const float4& b) {
    if constexpr (HALF) {
        store4(static_cast<__half*>(dst), 2 * (size_t) e, a);
        store4(static_cast<__half*>(dst), 2 * (size_t) e + 1, b);
    } else {
        static_cast<float4*>(dst)[2 * e]     = a;
        static_cast<float4*>(dst)[2 * e + 1] = b;
    }
}
template <bool HALF>
__device__ __forceinline__ void p2p_recv(const void* src, int e, float4 (&r)[2]) {
    if constexpr (HALF) {
        const uint4 p = static_cast<const uint4*>(src)[e];
        __half2 h[4];
        __builtin_memcpy(h, &p, 16);
        const float2 f[4] = {__half22float2(h[0]), __half22float2(h[1]), __half22float2(h[2]), __half22float2(h[3])};
        r[0] = make_float4(f[0].x, f[0].y, f[1].x, f[1].y);
        r[1] = make_float4(f[2].x, f[2].y, f[3].x, f[3].y);
    } else {
        r[0] = static_cast<const float4*>(src)[2 * e];
        r[1] = static_cast<const float4*>(src)[2 * e + 1];
    }
}
// Where unit i of a row lies when k_tiled_wmma has sent it.
__device__ __forceinline__ int sent_unit(int row, int i) { return (i >> 1) * 32 + row * 2 + (i & 1); }
__device__ __forceinline__ float4 add4(const float4& a, const float4& b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float dot4(const float4& a) { return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }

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

    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) p2p_send<HALF>(dst, e, x4[2 * e], x4[2 * e + 1]);
    if (!p2p_handshake(mine, theirs, tag, err)) return;
    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        float4 r[2];
        p2p_recv<HALF>(src, e, r);
        x4[2 * e]     = add4(x4[2 * e], r[0]);
        x4[2 * e + 1] = add4(x4[2 * e + 1], r[1]);
    }
}

// The AllReduce of a small batch together with what follows it (k_residual_post_rmsnorm): a block owns one row, so the sum
// stays in registers. SENT: k_tiled_wmma has written the branch to the peer already, in tiles, as FP16; the row's flag follows
// here, once that kernel is done. Grid: rows (<= P2P_BLKS), Block: 256
template <bool HALF, bool SENT, typename Out>
__global__ void __launch_bounds__(256) k_p2p_reduce_norm(const float* __restrict__ branch, float* __restrict__ res,
                                                         const float* __restrict__ post_w, const float* __restrict__ next_w,
                                                         Out* __restrict__ out_norm, float post_eps, float next_eps,
                                                         void* __restrict__ my_buf, void* __restrict__ peer_buf,
                                                         uint64_t* __restrict__ my_flag, uint64_t* __restrict__ peer_flag,
                                                         size_t slot_bytes, uint64_t tag, uint32_t* __restrict__ err) {
    if (*reinterpret_cast<const volatile uint32_t*>(err)) return;
    constexpr int UNITS = N / 8, PER = (UNITS + 255) / 256;      // units of 8 floats in a row, at most PER of them per thread
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, row = blockIdx.x, slot = (int) (tag & 1u);
    const int own = tid < UNITS - (PER - 1) * 256 ? PER : PER - 1;
    const float4* br = reinterpret_cast<const float4*>(branch) + (size_t) row * (N / 4);
    float4*       rr = reinterpret_cast<float4*>(res) + (size_t) row * (N / 4);
    const float4* pw = reinterpret_cast<const float4*>(post_w);
    const float4* nw = reinterpret_cast<const float4*>(next_w);
    char*       dst = static_cast<char*>(peer_buf) + slot * slot_bytes;
    const char* src = static_cast<const char*>(my_buf) + slot * slot_bytes;

    float4 v[PER][2];
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
        const int i = tid + u * 256;
        v[u][0] = br[2 * i];
        v[u][1] = br[2 * i + 1];
        if constexpr (!SENT) p2p_send<HALF>(dst, row * UNITS + i, v[u][0], v[u][1]);
    }
    if (!p2p_handshake(my_flag + slot * P2P_BLKS + row, peer_flag + slot * P2P_BLKS + row, tag, err)) return;

    __shared__ float s_sum[2][8];
    const auto inv_rms = [&](int k, float sq, float eps) {
        sq = warp_sum(sq);
        if (lane == 0) s_sum[k][wave] = sq;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_sum[k][w];
        return rsqrtf(tot / (float) N + eps);
    };
    float sq = 0.0f;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
        float4 r[2];
        const int i = tid + u * 256;
        p2p_recv<HALF>(src, SENT ? sent_unit(row, i) : row * UNITS + i, r);
        v[u][0] = add4(v[u][0], r[0]);
        v[u][1] = add4(v[u][1], r[1]);
        sq += dot4(v[u][0]) + dot4(v[u][1]);
    }
    const float binv = inv_rms(0, sq, post_eps);
    sq = 0.0f;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = 2 * (tid + u * 256) + j;
            const float4 r = rr[i], b = v[u][j], p = pw[i];
            v[u][j] = make_float4(r.x + b.x * binv * p.x, r.y + b.y * binv * p.y, r.z + b.z * binv * p.z, r.w + b.w * binv * p.w);
            rr[i] = v[u][j];
            sq += dot4(v[u][j]);
        }
    }
    const float rinv = inv_rms(1, sq, next_eps);
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = 2 * (tid + u * 256) + j;
            const float4 r = v[u][j], n = nw[i];
            store4(out_norm + (size_t) row * N, i, make_float4(r.x * rinv * n.x, r.y * rinv * n.y, r.z * rinv * n.z, r.w * rinv * n.w));
        }
    }
}

// The drafter's AllReduce with what follows it: the convolution over a row and the one before it (k_dflash_conv, side 1), the
// residual, and the next stage's norm, which leaves its result as FP32 for the next convolution and as FP16 for its projection.
// A block owns one row and reads the peer's part of two. SENT: as in k_p2p_reduce_norm. Grid: rows (<= P2P_BLKS), Block: 256
template <bool SENT>
__global__ void __launch_bounds__(256) k_p2p_reduce_conv_norm(const float* __restrict__ branch, const float* __restrict__ delta,
                                                              const float* __restrict__ base, float* __restrict__ res,
                                                              const float* __restrict__ next_w, float* __restrict__ out,
                                                              __half* __restrict__ out_f16, float eps,
                                                              void* __restrict__ my_buf, void* __restrict__ peer_buf,
                                                              uint64_t* __restrict__ my_flag, uint64_t* __restrict__ peer_flag,
                                                              size_t slot_bytes, uint64_t tag, uint32_t* __restrict__ err) {
    static_assert(DF_N == N);
    if (*reinterpret_cast<const volatile uint32_t*>(err)) return;
    constexpr int UNITS = N / 8, PER = (UNITS + 255) / 256;      // as in k_p2p_reduce_norm
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, row = blockIdx.x, slot = (int) (tag & 1u);
    const int own = tid < UNITS - (PER - 1) * 256 ? PER : PER - 1;
    const float4* br = reinterpret_cast<const float4*>(branch) + (size_t) row * (N / 4);
    float4*       rr = reinterpret_cast<float4*>(res) + (size_t) row * (N / 4);
    const float*  dl = delta + (size_t) row * DF_CONV_PROJ + DF_CONV_PROJ / 2;
    const float4* b0 = reinterpret_cast<const float4*>(base) + 2 * (N / 4);
    const float4* b1 = b0 + N / 4;
    const float4* nw = reinterpret_cast<const float4*>(next_w);
    char*       dst = static_cast<char*>(peer_buf) + slot * slot_bytes;
    const char* src = static_cast<const char*>(my_buf) + slot * slot_bytes;

    float4 v[PER][2];
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
        const int i = tid + u * 256;
        v[u][0] = br[2 * i];
        v[u][1] = br[2 * i + 1];
        if constexpr (!SENT) p2p_send<true>(dst, row * UNITS + i, v[u][0], v[u][1]);
    }
    const uint64_t* flag = my_flag + slot * P2P_BLKS;
    if (!p2p_handshake(flag + row, peer_flag + slot * P2P_BLKS + row, tag, err)) return;
    if (row > 0 && !p2p_await(flag + row - 1, tag, err)) return;

    float sq = 0.0f;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
        const int i = tid + u * 256;
        float4 r[2], q[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        p2p_recv<true>(src, SENT ? sent_unit(row, i) : row * UNITS + i, r);
        if (row > 0) p2p_recv<true>(src, SENT ? sent_unit(row - 1, i) : (row - 1) * UNITS + i, q);
        const float d0 = dl[i >> 1], d1 = dl[(i >> 1) + DF_CONV_PROJ / 4];      // one value per 16 dims
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = 2 * i + j;
            const float4 a = add4(v[u][j], r[j]), k0 = b0[e], k1 = b1[e], x = rr[e];
            float4 y = make_float4((k0.x + d0) * a.x, (k0.y + d0) * a.y, (k0.z + d0) * a.z, (k0.w + d0) * a.w);
            if (row > 0) {
                const float4 p = add4(br[e - N / 4], q[j]);
                y = add4(y, make_float4((k1.x + d1) * p.x, (k1.y + d1) * p.y, (k1.z + d1) * p.z, (k1.w + d1) * p.w));
            }
            v[u][j] = add4(x, y);
            rr[e] = v[u][j];
            sq += dot4(v[u][j]);
        }
    }
    __shared__ float s_sum[8];
    sq = warp_sum(sq);
    if (lane == 0) s_sum[wave] = sq;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sum[w];
    const float inv = rsqrtf(tot / (float) N + eps);
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = 2 * (tid + u * 256) + j;
            const float4 r = v[u][j], n = nw[e];
            const float4 y = make_float4(r.x * inv * n.x, r.y * inv * n.y, r.z * inv * n.z, r.w * inv * n.w);
            reinterpret_cast<float4*>(out)[(size_t) row * (N / 4) + e] = y;
            store4(out_f16 + (size_t) row * N, e, y);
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
// matrix unit, once per 16 * TT tokens, so a pass costs the same for 1 row and for 16. A block owns NT neighbouring tiles of one
// matrix, which share the loaded x; its 8 waves take equal parts of the columns (in scale groups, as n_in / 256 rarely divides
// by 8) and add up in LDS.
// SEND (one matrix, TT = NT = 1): each tile of 16 columns x 16 tokens also goes to the peer as FP16, [tile][token][column], 512
// bytes in one piece, for k_p2p_reduce_norm.
// Grid: set.tiles[last] / NT, Block: 256. Every matrix has a multiple of NT tiles.
template <bool Q4K, int TT, int NT, bool SEND = false>
__global__ void __launch_bounds__(256) k_tiled_wmma(TiledSet set, const __half* __restrict__ x, int n_in, int T, uint4* __restrict__ peer) {
#if defined(GL_WMMA_DEVICE)
    constexpr int CELL = Q4K ? Q4K_TILE : 512;                     // uint4 per tile and 256 columns
    int mat = 0;
    while ((int) blockIdx.x * NT >= set.tiles[mat]) ++mat;
    const int tile0 = blockIdx.x * NT - (mat ? set.tiles[mat - 1] : 0);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lo = lane & 15;
    const int n_sb = n_in >> 8, u0 = wave * n_sb, u1 = u0 + n_sb;  // of n_sb * 8 scale groups
    const uint4*  wt[NT];
    const __half* xr[TT];
    f8 acc[NT][TT];
#pragma unroll
    for (int j = 0; j < NT; ++j) wt[j] = set.w[mat] + (size_t) (tile0 + j) * n_sb * CELL + (Q4K ? lo : 2 * lo);
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        xr[t] = x + (size_t) min(16 * t + lo, T - 1) * n_in;
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[j][t] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    uint4 head[NT];
    for (int u = u0; u < u1; ++u) {
        const int sb = u >> 3, g = u & 7;
        if (Q4K && (g == 0 || u == u0)) {
#pragma unroll
            for (int j = 0; j < NT; ++j) head[j] = wt[j][(size_t) sb * CELL];
        }
        h16 w0[NT], w1[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const uint4* ws = wt[j] + (size_t) sb * CELL;
            if constexpr (Q4K) {
                float s, c;
                q4k_scale(head[j], g, Q4K_GAIN, s, c);
                const __half2 s2 = __floats2half2_rn(s, s), c2 = __floats2half2_rn(c, c);
                const uint4 raw = ws[16 + g * 16];
                w0[j] = q4k_fragment(raw.x, raw.y, s2, c2);
                w1[j] = q4k_fragment(raw.z, raw.w, s2, c2);
            } else {
                w0[j] = load_h16(ws + g * 64);
                w1[j] = load_h16(ws + g * 64 + 32);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const h16 x0 = load_h16(xr[t] + u * 32), x1 = load_h16(xr[t] + u * 32 + 16);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[j][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, w0[j], acc[j][t]);
                acc[j][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, w1[j], acc[j][t]);
            }
        }
    }

    __shared__ __align__(16) float s_acc[8][32][8 * TT];
    __shared__ __align__(16) __half s_send[SEND ? 256 : 8];
    const int l = threadIdx.x >> 3, e = threadIdx.x & 7;           // one (lane, element) cell per thread, summed over the waves
#pragma unroll
    for (int j = 0; j < NT; ++j) {                                 // tile by tile, so that the LDS does not limit the blocks per WGP
        if (j > 0) __syncthreads();
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) s_acc[wave][lane][8 * t + i] = acc[j][t][i];
        __syncthreads();
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int token = 16 * t + 2 * e + (l >> 4), row = (tile0 + j) * 16 + (l & 15);
            if (token >= T) continue;
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) v += s_acc[k][l][8 * t + e];
            const float y = Q4K ? v * (1.0f / Q4K_GAIN) : v;
            set.out[mat][(size_t) token * set.n_out[mat] + row] = y;
            if constexpr (SEND) s_send[token * 16 + (l & 15)] = __float2half(y);
        }
    }
    if constexpr (SEND) {
        static_assert(TT == 1 && NT == 1);
        __syncthreads();
        if (wave == 0) {
            if (lane >> 1 < T) peer[(size_t) tile0 * 32 + lane] = *reinterpret_cast<const uint4*>(s_send + lane * 8);
            __threadfence_system();        // the block ends after its write has left the card, so the flag cannot overtake it
        }
    }
#else
    __builtin_trap();
#endif
}

// out = silu(Wg x) * (Wu x) as FP16 for up to 16 token rows on tiled Q4_K weights: k_tiled_wmma for a tile of each matrix, which
// share the loaded x. Grid: n_out / 16, Block: 256
__global__ void __launch_bounds__(256) k_tiled_swiglu(const uint4* __restrict__ wg, const uint4* __restrict__ wu, const __half* __restrict__ x,
                                                      __half* __restrict__ out, int n_out, int n_in, int T) {
#if defined(GL_WMMA_DEVICE)
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lo = lane & 15;
    const int n_sb = n_in >> 8, u0 = wave * n_sb, u1 = u0 + n_sb;
    const size_t at = (size_t) blockIdx.x * n_sb * Q4K_TILE + lo;
    const uint4* wt[2] = {wg + at, wu + at};
    const __half* xr = x + (size_t) min(lo, T - 1) * n_in;
    f8 acc[2] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
    uint4 head[2];
    for (int u = u0; u < u1; ++u) {
        const int sb = u >> 3, g = u & 7;
        if (g == 0 || u == u0) {
            head[0] = wt[0][(size_t) sb * Q4K_TILE];
            head[1] = wt[1][(size_t) sb * Q4K_TILE];
        }
        const h16 x0 = load_h16(xr + u * 32), x1 = load_h16(xr + u * 32 + 16);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float s, c;
            q4k_scale(head[m], g, Q4K_GAIN, s, c);
            const __half2 s2 = __floats2half2_rn(s, s), c2 = __floats2half2_rn(c, c);
            const uint4 raw = wt[m][(size_t) sb * Q4K_TILE + 16 + g * 16];
            acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, q4k_fragment(raw.x, raw.y, s2, c2), acc[m]);
            acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, q4k_fragment(raw.z, raw.w, s2, c2), acc[m]);
        }
    }
    __shared__ __align__(16) float s_acc[8][32][16];
#pragma unroll
    for (int i = 0; i < 8; ++i) { s_acc[wave][lane][i] = acc[0][i]; s_acc[wave][lane][8 + i] = acc[1][i]; }
    __syncthreads();
    const int l = threadIdx.x >> 3, e = threadIdx.x & 7, token = 2 * e + (l >> 4), row = blockIdx.x * 16 + (l & 15);
    if (token >= T) return;
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { g += s_acc[k][l][e]; u += s_acc[k][l][8 + e]; }
    g *= 1.0f / Q4K_GAIN;
    u *= 1.0f / Q4K_GAIN;
    out[(size_t) token * n_out + row] = __float2half(g / (1.0f + expf(-g)) * u);
#else
    __builtin_trap();
#endif
}

// WMMA attention. One wave32 owns 16 query rows of one head over one split of the keys and keeps everything in registers.
// Per tile of 16 keys: S = K Q^T in 8 matrix ops (lane l holds query row l&15 and 8 of the 16 keys, its twin lane l^16 the
// other 8), the online softmax per row, then O = V^T P in 8 matrix ops. cache_v is stored key-transposed (kv_v_index).
// NW > 1: a block's waves are the splits; they add up in LDS and leave the finished rows, times sigmoid(gate) if there is a
// gate, in out_f16.
// Grid: (n_head, ceil(T / 16), NW > 1 ? 1 : n_splits), Block: 32 * NW
template <int NW>
__global__ void __launch_bounds__(32 * NW) k_attention_wmma(const float* __restrict__ q,
                                                       const __half* __restrict__ cache_k,
                                                       const __half* __restrict__ cache_v,
                                                       float* __restrict__ out, float* __restrict__ split_buf,
                                                       int pos0, int T, int kv_len, int n_head, int n_kv,
                                                       int sw_win, bool causal, float scale, int n_splits,
                                                       const float* __restrict__ gate, __half* __restrict__ out_f16, RowMap map) {
#if defined(GL_WMMA_DEVICE)
    const int h    = blockIdx.x;
    const int t0   = blockIdx.y * 16;
    const int lane = threadIdx.x & 31, lo = lane & 15, hi = lane >> 4;
    const int split = NW > 1 ? threadIdx.x >> 5 : blockIdx.z;
    const int kv_h = h / (n_head / n_kv);
    const int last = min(T, t0 + 16) - 1;
    const bool live = t0 + lo <= last;

    const int row   = live ? t0 + lo : last;
    const int own   = pos0 + row;                                            // this row's keys: [k_beg, k_end) and its own
    const int k_end = causal ? pos0 + map[row] : kv_len;
    const int k_beg = sw_win > 0 ? max(0, pos0 + map[row] + 1 - sw_win) : 0;
    const int tile0 = (sw_win > 0 ? max(0, pos0 + t0 + 1 - sw_win) : 0) >> 4;
    const int tile1 = ((causal ? pos0 + last + 1 : kv_len) + 15) >> 4;
    const int chunk = (tile1 - tile0 + n_splits - 1) / n_splits;
    const int ta    = tile0 + split * chunk;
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
            if (edge && (key < k_beg || key >= k_end) && key != own) s[i] = -INFINITY;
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
    if constexpr (NW > 1) {
        __shared__ float s_ml[NW][16][2];
        if (hi == 0) { s_ml[split][lo][0] = m; s_ml[split][lo][1] = l; }
        __syncthreads();
        float top = -1e30f, sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) top = fmaxf(top, s_ml[w][lo][0]);
#pragma unroll
        for (int w = 0; w < NW; ++w) sum += s_ml[w][lo][1] * expf(s_ml[w][lo][0] - top);
        const float part = sum > 0.0f ? expf(m - top) / sum : 0.0f;
        // 16 rows x 128 dims in rounds of 128 / ROUNDS dims, so the waves' parts fit in LDS. A thread sums whole pairs of dims.
        constexpr int ROUNDS = NW / 4, TILES = 8 / ROUNDS, PAIRS = TILES * 128;
        __shared__ __align__(16) float s_o[NW][32][TILES * 8];
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            if (r > 0) __syncthreads();
#pragma unroll
            for (int j = 0; j < TILES; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) s_o[split][lane][j * 8 + i] = o[r * TILES + j][i] * part;
            __syncthreads();
            for (int p = threadIdx.x; p < PAIRS; p += 32 * NW) {
                const int qrow = p & 15, cell = p >> 4, t = t0 + qrow;
                if (t >= T) continue;
                float a = 0.0f, b = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) { a += s_o[w][qrow][cell]; b += s_o[w][qrow + 16][cell]; }
                const size_t at = ((size_t) t * n_head + h) * 128 + (r * TILES + (cell >> 3)) * 16 + 2 * (cell & 7);
                if (gate) {
                    const float2 g = *reinterpret_cast<const float2*>(gate + at);
                    a /= 1.0f + expf(-g.x);
                    b /= 1.0f + expf(-g.y);
                }
                *reinterpret_cast<__half2*>(out_f16 + at) = __floats2half2_rn(a, b);
            }
        }
        return;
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
