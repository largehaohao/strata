// Muse-Glimmer kernels that only exist for the AMD cards: the peer-push AllReduce, the Q4_K -> FP16 unpacker that feeds
// the FP16 matrix kernels of prefill/wmma_gemm.cu, and the wave32 matrix (WMMA) attention.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "gl_kernels.cuh"

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define GL_WMMA_DEVICE 1
#endif

namespace fnx::gl::kernels {

#if defined(FNX_HIP)

constexpr int       P2P_BLKS       = 96;
constexpr long long P2P_WAIT_TICKS = 1000000000LL;   // 10 s of the 100 MHz wall clock

// The AllReduce timeout word: `flag` for the kernels behind it on this card, *host for the CPU. The kernels take &flag.
struct ErrWord {
    uint32_t           flag;
    volatile uint32_t* host;
};

__device__ __forceinline__ bool p2p_err_set(const uint32_t* err) {
    return __hip_atomic_load(err, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u;
}

// Waits until the peer has written the slice behind `flag`. All threads of a block call it. False after a timeout.
__device__ __forceinline__ bool p2p_await(const uint64_t* flag, uint64_t tag, uint32_t* err) {
    if (threadIdx.x == 0) {
        const long long t0 = wall_clock64();
        while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != tag) {
            if (p2p_err_set(err)) break;
            if (wall_clock64() - t0 > P2P_WAIT_TICKS) {
                __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                uint32_t* host_err = const_cast<uint32_t*>(reinterpret_cast<const ErrWord*>(err)->host);
                __hip_atomic_store(host_err, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                break;
            }
        }
    }
    __syncthreads();
    // The flag's release / acquire pair orders the slice before it; the system-scope fence drops what this wave's
    // caches still hold of the slot, so plain 16-byte loads read what arrived.
    __threadfence_system();
    return !p2p_err_set(err);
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
__device__ __forceinline__ float4 bf16_round4(const float4& v) {
    return make_float4(bf16_round_f32(v.x), bf16_round_f32(v.y), bf16_round_f32(v.z), bf16_round_f32(v.w));
}
// Unit e of a slice: 8 floats, sent as BF16 (HALF, full FP32 exponent range so partial sums never overflow to Inf) or FP32.
template <bool HALF>
__device__ __forceinline__ void p2p_send(void* dst, int e, const float4& a, const float4& b) {
    if constexpr (HALF) {
        const uint4 p = make_uint4(
            (uint32_t) f32_to_bf16(a.x) | ((uint32_t) f32_to_bf16(a.y) << 16),
            (uint32_t) f32_to_bf16(a.z) | ((uint32_t) f32_to_bf16(a.w) << 16),
            (uint32_t) f32_to_bf16(b.x) | ((uint32_t) f32_to_bf16(b.y) << 16),
            (uint32_t) f32_to_bf16(b.z) | ((uint32_t) f32_to_bf16(b.w) << 16));
        static_cast<uint4*>(dst)[e] = p;
    } else {
        static_cast<float4*>(dst)[2 * e]     = a;
        static_cast<float4*>(dst)[2 * e + 1] = b;
    }
}
template <bool HALF>
__device__ __forceinline__ void p2p_recv(const void* src, int e, float4 (&r)[2]) {
    if constexpr (HALF) {
        const uint4 p = static_cast<const uint4*>(src)[e];
        r[0] = make_float4(bf16_to_f32((uint16_t) (p.x & 0xFFFFu)), bf16_to_f32((uint16_t) (p.x >> 16)),
                           bf16_to_f32((uint16_t) (p.y & 0xFFFFu)), bf16_to_f32((uint16_t) (p.y >> 16)));
        r[1] = make_float4(bf16_to_f32((uint16_t) (p.z & 0xFFFFu)), bf16_to_f32((uint16_t) (p.z >> 16)),
                           bf16_to_f32((uint16_t) (p.w & 0xFFFFu)), bf16_to_f32((uint16_t) (p.w >> 16)));
    } else {
        r[0] = static_cast<const float4*>(src)[2 * e];
        r[1] = static_cast<const float4*>(src)[2 * e + 1];
    }
}
// Where unit i of a row lies when k_tiled_wmma has sent it in tiles of 16 * TT rows.
template <int TT>
__device__ __forceinline__ int sent_unit(int row, int i) { return (i >> 1) * 32 * TT + row * 2 + (i & 1); }
__device__ __forceinline__ float4 add4(const float4& a, const float4& b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float dot4(const float4& a) { return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }

// x += the other card's x. Both cards run this at the same time: each block stores its slice into the peer's receive buffer,
// raises the peer's flag to `tag`, waits for its own flag and adds what arrived. Two slots alternate with the tag, so a card
// that is one call ahead never overwrites a slice the other has not read yet.
// HALF: slices travel as BF16 and the local operand is symmetrically BF16-rounded before addition so both cards stay bit-identical.
// Grid: <= P2P_BLKS, Block: 256; count is a multiple of 8.
template <bool HALF, typename X>
__global__ void __launch_bounds__(256) k_p2p_allreduce(X* __restrict__ x, int count,
                                                       void* __restrict__ my_buf, void* __restrict__ peer_buf,
                                                       uint64_t* __restrict__ my_flag, uint64_t* __restrict__ peer_flag,
                                                       size_t slot_bytes, uint64_t tag, uint32_t* __restrict__ err) {
    if (p2p_err_set(err)) return;
    const int slot  = (int) (tag & 1u);
    const int n8    = count >> 3;
    const int chunk = (n8 + gridDim.x - 1) / gridDim.x;
    const int e0    = blockIdx.x * chunk;
    const int e1    = min(n8, e0 + chunk);
    char*       dst = static_cast<char*>(peer_buf) + slot * slot_bytes;
    const char* src = static_cast<const char*>(my_buf) + slot * slot_bytes;
    uint64_t* theirs = peer_flag + slot * P2P_BLKS + blockIdx.x;
    uint64_t* mine   = my_flag + slot * P2P_BLKS + blockIdx.x;
    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) p2p_send<HALF>(dst, e, load4(x, 2 * e), load4(x, 2 * e + 1));
    if (!p2p_handshake(mine, theirs, tag, err)) return;
    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        float4 r[2];
        p2p_recv<HALF>(src, e, r);
        float4 l0 = load4(x, 2 * e), l1 = load4(x, 2 * e + 1);
        if constexpr (HALF) { l0 = bf16_round4(l0); l1 = bf16_round4(l1); }
        store4(x, 2 * e, add4(l0, r[0]));
        store4(x, 2 * e + 1, add4(l1, r[1]));
    }
}

// The AllReduce of a small batch together with what follows it (k_residual_post_rmsnorm): a block owns one row, so the sum
// stays in registers. SENT: k_tiled_wmma has written the branch to the peer already, in tiles of 16 * SENT rows, as BF16, and
// raised the single slot flag peer_flag[slot * P2P_BLKS] upon completion. 0: it has not. Grid: rows (<= P2P_BLKS), Block: 256
template <bool HALF, int SENT, typename Out>
__global__ void __launch_bounds__(256) k_p2p_reduce_norm(const float* __restrict__ branch, float* __restrict__ res,
                                                         const float* __restrict__ post_w, const float* __restrict__ next_w,
                                                         Out* __restrict__ out_norm, float post_eps, float next_eps,
                                                         void* __restrict__ my_buf, void* __restrict__ peer_buf,
                                                         uint64_t* __restrict__ my_flag, uint64_t* __restrict__ peer_flag,
                                                         size_t slot_bytes, uint64_t tag, uint32_t* __restrict__ err,
                                                         TapSlice tap = {}) {
    if (p2p_err_set(err)) return;
    constexpr int UNITS = N / 8, PER = (UNITS + 255) / 256;      // units of 8 floats in a row, at most PER of them per thread
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, row = blockIdx.x, slot = (int) (tag & 1u);
    const int own = tid < UNITS - (PER - 1) * 256 ? PER : PER - 1;
    const float4* br = reinterpret_cast<const float4*>(branch) + (size_t) row * (N / 4);
    float4*       rr = reinterpret_cast<float4*>(res) + (size_t) row * (N / 4);
    const float4* pw = reinterpret_cast<const float4*>(post_w);
    const float4* nw = reinterpret_cast<const float4*>(next_w);
    float4*       tr = tap.dst ? reinterpret_cast<float4*>(tap.dst + (size_t) row * DF_TAP_CARD) : nullptr;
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
    if constexpr (SENT) {
        if (!p2p_await(my_flag + slot * P2P_BLKS, tag, err)) return;
    } else {
        if (!p2p_handshake(my_flag + slot * P2P_BLKS + row, peer_flag + slot * P2P_BLKS + row, tag, err)) return;
    }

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
        p2p_recv<HALF>(src, SENT ? sent_unit<SENT>(row, i) : row * UNITS + i, r);
        if constexpr (HALF) {
            v[u][0] = add4(bf16_round4(v[u][0]), r[0]);
            v[u][1] = add4(bf16_round4(v[u][1]), r[1]);
        } else {
            v[u][0] = add4(v[u][0], r[0]);
            v[u][1] = add4(v[u][1], r[1]);
        }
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
            if (tr && i >= tap.res_i0 && i < tap.res_i1) tr[tap.dst_off4 + (i - tap.res_i0)] = v[u][j];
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
    if (p2p_err_set(err)) return;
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
    if constexpr (SENT) {
        if (!p2p_await(flag, tag, err)) return;
    } else {
        if (!p2p_handshake(flag + row, peer_flag + slot * P2P_BLKS + row, tag, err)) return;
        if (row > 0 && !p2p_await(flag + row - 1, tag, err)) return;
    }

    float sq = 0.0f;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
        if (u >= own) break;
        const int i = tid + u * 256;
        float4 r[2], q[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        p2p_recv<true>(src, SENT ? sent_unit<1>(row, i) : row * UNITS + i, r);
        if (row > 0) p2p_recv<true>(src, SENT ? sent_unit<1>(row - 1, i) : (row - 1) * UNITS + i, q);
        const float d0 = dl[i >> 1], d1 = dl[(i >> 1) + DF_CONV_PROJ / 4];      // one value per 16 dims
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = 2 * i + j;
            const float4 a = add4(bf16_round4(v[u][j]), r[j]), k0 = b0[e], k1 = b1[e], x = rr[e];
            float4 y = make_float4((k0.x + d0) * a.x, (k0.y + d0) * a.y, (k0.z + d0) * a.z, (k0.w + d0) * a.w);
            if (row > 0) {
                const float4 p = add4(bf16_round4(br[e - N / 4]), q[j]);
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

// Push this card's DFlash-2 local top-16 candidates (DF_DRAFT_K * DF_SEL_TOPK) to card 0 over P2P and raise the slot flag.
// Grid: 1, Block: 256
__global__ void __launch_bounds__(256)
k_p2p_push_df_topk(const DraftCand* __restrict__ my_topk, void* __restrict__ peer_buf,
                   uint64_t* __restrict__ peer_flag, size_t slot_bytes, uint64_t tag, uint32_t* __restrict__ err) {
    if (p2p_err_set(err)) return;
    constexpr int TOTAL = DF_DRAFT_K * DF_SEL_TOPK;
    const int slot = (int) (tag & 1u);
    DraftCand* dst = reinterpret_cast<DraftCand*>(static_cast<char*>(peer_buf) + slot * slot_bytes);
    for (int i = threadIdx.x; i < TOTAL; i += blockDim.x) dst[i] = my_topk[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flag + slot * P2P_BLKS, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Card 0: wait for card 1's DFlash-2 top-16 candidates over P2P, merge 32 -> top-16 per draft row on GPU,
// map reduced head_ids if present, write draft.id directly to host, and leave un-noised candidates in `merged_dev` for k_dflash_pairs.
// Grid: DF_DRAFT_K, Block: 32
__global__ void __launch_bounds__(32)
k_dflash_merge_p2p(const DraftCand* __restrict__ my_topk, const void* __restrict__ my_buf,
                   const int32_t* __restrict__ head_ids_all, DraftCand* __restrict__ merged_dev,
                   int32_t* __restrict__ draft_ids, bool use_noise, TokenNoise noise, size_t noise_pos, float noise_weight,
                   const uint64_t* __restrict__ my_flag, size_t slot_bytes, uint64_t tag, uint32_t* __restrict__ err) {
    if (p2p_err_set(err)) return;
    const int r    = blockIdx.x;
    const int lane = threadIdx.x;
    const int slot = (int) (tag & 1u);
    if (!p2p_await(my_flag + slot * P2P_BLKS, tag, err)) return;
    const DraftCand* peer_topk = reinterpret_cast<const DraftCand*>(static_cast<const char*>(my_buf) + slot * slot_bytes);
    __shared__ DraftCand s_all[2 * DF_SEL_TOPK];
    __shared__ DraftCand s_top[DF_SEL_TOPK];
    DraftCand c = (lane < DF_SEL_TOPK) ? my_topk[r * DF_SEL_TOPK + lane] : peer_topk[r * DF_SEL_TOPK + (lane - DF_SEL_TOPK)];
    if (c.id >= 0 && head_ids_all != nullptr) c.id = head_ids_all[c.id];
    s_all[lane] = c;
    __syncthreads();
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 2 * DF_SEL_TOPK; ++j) {
        const DraftCand o = s_all[j];
        const bool better = (o.score != c.score) ? (o.score > c.score) : ((o.id != c.id) ? (o.id < c.id) : (j < lane));
        rank += better;
    }
    if (rank < DF_SEL_TOPK) s_top[rank] = c;
    __syncthreads();
    if (lane < DF_SEL_TOPK) {
        DraftCand out = s_top[lane];
        draft_ids[r * DF_SEL_TOPK + lane] = out.id;
        if (use_noise && out.id >= 0) out.score -= noise_weight * TokenNoise::behind(noise.at(noise_pos + (size_t) r), out.id);
        merged_dev[r * DF_SEL_TOPK + lane] = out;
    }
}

// ---------------------------------------------------------------------------
// Weights in tiles of 16 rows, the shape one matrix op eats: lane l of a wave loads row l, and the 16 lanes together read
// one contiguous piece of memory. Rearranged in place after loading (k_tile*); a tile covers the same bytes as its rows.
//   F16/BF16   [tile][16 columns][16 rows] x 16 FP16 weights.
//   quantized  [tile][superblock][pieces][16 rows] x 16 bytes; a codec below says which pieces. Every codec has 8 groups of 32
//              weights per superblock. The low 4 bits of a group fill one piece, 8 weights per word: weight k at put4(k),
//              in IQ4_XS at bit 4k; Q8_0 takes two pieces per group.
// A codec holds: BYTES, a superblock's size in GGUF order; CELL, uint4 per tile and superblock; tile(), which writes one row's
// superblock; head(), the scales of a superblock; half(), weights 16 * part .. + 15 of a group as FP16, times GAIN. SPLIT: decoding
// costs more than exchanging the result, so a wave's two halves, which need the same weights, decode 16 of the 32 each.
// ---------------------------------------------------------------------------
constexpr int Q4K_TILE = 9 * 16;   // uint4 per tile and superblock

// Pair i of a word lies at bits 4i and 16 + 4i.
__device__ __forceinline__ int put4(int k) { return (k & 6) * 2 + (k & 1) * 16; }
__device__ __forceinline__ uint32_t load_u16(const uint8_t* b) { return (uint32_t) b[0] | (uint32_t) b[1] << 8; }

// GGUF rows -> tiles, one superblock per thread.
template <class C>
__global__ void k_tile(const uint8_t* __restrict__ src, uint4* __restrict__ dst, int n_out, int n_sb) {
    const size_t total = (size_t) n_out * n_sb;
    for (size_t e = blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (size_t) gridDim.x * blockDim.x) {
        const size_t row = e / n_sb, sb = e % n_sb;
        C::tile(src + e * C::BYTES, dst + ((row >> 4) * n_sb + sb) * C::CELL, (int) (row & 15));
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

// Weights travel scaled up by GAIN so that small ones keep all FP16 bits.
constexpr float Q4K_GAIN = 64.0f;
// Scale and offset of group g from a Q4_K / Q5_K block header, as weight = (BIAS + q) * s + c.
template <int BIAS = 16>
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
    c = -gain * dm.y * (float) lm - (float) BIAS * s;
}
// Weights 2i, 2i + 1 of a word as FP16 16 + q: the 4 bits go to the top of the mantissa, so no conversion is needed.
__device__ __forceinline__ __half2 q4k_pair(uint32_t w, int i) {
    const uint32_t t = i == 0 ? w << 6 : i == 1 ? w << 2 : i == 2 ? w >> 2 : w >> 6;
    return __builtin_bit_cast(__half2, (t & 0x03C003C0u) | 0x4C004C00u);
}
__device__ __forceinline__ uint32_t shift_to(uint32_t w, int from, int to) { return from <= to ? w << (to - from) : w >> (from - to); }

using h16 = _Float16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ float low_half(uint32_t bits) { return (float) __builtin_bit_cast(_Float16, (uint16_t) bits); }
__device__ __forceinline__ __half2 twice(float v) { return __floats2half2_rn(v, v); }
// A scale rounded to 9 bits: 3 * 2^n times it is then an FP16 number, so an offset of that size cancels without an error.
__device__ __forceinline__ float scale9(float s) { return __uint_as_float((__float_as_uint(s) + 0x4000u) & 0xFFFF8000u); }
// 16 weights from 8 pairs, each through pair * s + c.
template <class Pair>
__device__ __forceinline__ h16 scaled(Pair pair, __half2 s, __half2 c) {
    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __hfma2(pair(i), s, c);
    h16 v;
    __builtin_memcpy(&v, h, 32);
    return v;
}
__device__ __forceinline__ h16 q4k_fragment(uint32_t w0, uint32_t w1, __half2 s, __half2 c) {
    return scaled([&](int i) { return q4k_pair(i < 4 ? w0 : w1, i & 3); }, s, c);
}

// Pieces: block header (d, dmin, packed 6-bit scales), 8 groups.
struct Q4K {
    static constexpr int BYTES = 144, CELL = Q4K_TILE;
    static constexpr bool SPLIT = false;
    static constexpr float GAIN = Q4K_GAIN;
    using Head = uint4;
    __device__ static void tile(const uint8_t* b, uint4* cell, int lo) {
        __builtin_memcpy(cell + lo, b, 16);
        for (int g = 0; g < 8; ++g) {
            uint32_t o[4] = {0, 0, 0, 0};
            for (int k = 0; k < 32; ++k) o[k >> 3] |= (uint32_t) (b[16 + (g >> 1) * 32 + k] >> (g & 1) * 4 & 15) << put4(k);
            cell[16 + g * 16 + lo] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
    __device__ __forceinline__ static Head head(const uint4* cell, int lo) { return cell[lo]; }
    __device__ __forceinline__ static h16 half(const uint4* cell, int lo, const Head& h, int g, int part) {
        float s, c;
        q4k_scale(h, g, GAIN, s, c);
        const __half2 s2 = twice(s), c2 = twice(c);
        const uint2 raw = reinterpret_cast<const uint2*>(cell + 16 + g * 16 + lo)[part];
        return q4k_fragment(raw.x, raw.y, s2, c2);
    }
};

// Pieces: the 8 blocks' FP16 scales, 8 groups. weight = (q - 8) * d.
struct Q40 {
    static constexpr int BYTES = 8 * 18, CELL = 9 * 16;
    static constexpr bool SPLIT = false;
    static constexpr float GAIN = Q4K_GAIN;
    using Head = uint4;
    __device__ static void tile(const uint8_t* b, uint4* cell, int lo) {
        uint32_t d[4] = {0, 0, 0, 0};
        for (int g = 0; g < 8; ++g, b += 18) {
            d[g >> 1] |= load_u16(b) << (g & 1) * 16;
            uint32_t o[4] = {0, 0, 0, 0};
            for (int k = 0; k < 32; ++k) o[k >> 3] |= (uint32_t) (b[2 + (k & 15)] >> (k >> 4) * 4 & 15) << put4(k);
            cell[16 + g * 16 + lo] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        cell[lo] = make_uint4(d[0], d[1], d[2], d[3]);
    }
    __device__ __forceinline__ static Head head(const uint4* cell, int lo) { return cell[lo]; }
    __device__ __forceinline__ static h16 half(const uint4* cell, int lo, const Head& h, int g, int part) {
        const uint32_t d2 = g < 2 ? h.x : g < 4 ? h.y : g < 6 ? h.z : h.w;
        const float s = scale9(GAIN * low_half(g & 1 ? d2 >> 16 : d2));
        const __half2 s2 = twice(s), c2 = twice(-24.0f * s);
        const uint2 raw = reinterpret_cast<const uint2*>(cell + 16 + g * 16 + lo)[part];
        return q4k_fragment(raw.x, raw.y, s2, c2);
    }
};

// Pieces: block header as Q4_K, the 5th bits (one word per group in two pieces: weight k at bit k / 2 + 16 * (k & 1)), 8 groups.
struct Q5K {
    static constexpr int BYTES = 176, CELL = 11 * 16;
    static constexpr bool SPLIT = true;
    static constexpr float GAIN = Q4K_GAIN;
    using Head = uint4;
    __device__ static void tile(const uint8_t* b, uint4* cell, int lo) {
        __builtin_memcpy(cell + lo, b, 16);
        uint32_t top[8];
        for (int g = 0; g < 8; ++g) {
            uint32_t o[4] = {0, 0, 0, 0};
            top[g] = 0;
            for (int k = 0; k < 32; ++k) {
                o[k >> 3] |= (uint32_t) (b[48 + (g >> 1) * 32 + k] >> (g & 1) * 4 & 15) << put4(k);
                top[g] |= (uint32_t) (b[16 + k] >> g & 1) << ((k >> 1) + (k & 1) * 16);
            }
            cell[48 + g * 16 + lo] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        cell[16 + lo] = make_uint4(top[0], top[1], top[2], top[3]);
        cell[32 + lo] = make_uint4(top[4], top[5], top[6], top[7]);
    }
    __device__ __forceinline__ static Head head(const uint4* cell, int lo) { return cell[lo]; }
    __device__ __forceinline__ static h16 half(const uint4* cell, int lo, const Head& h, int g, int part) {
        float s, c;
        q4k_scale<32>(h, g, GAIN, s, c);
        const __half2 s2 = twice(s), c2 = twice(c);
        const uint2 raw = reinterpret_cast<const uint2*>(cell + 48 + g * 16 + lo)[part];
        const uint32_t top = reinterpret_cast<const uint32_t*>(cell + 16 + (g >> 2) * 16 + lo)[g & 3] >> part * 8;
        return scaled([&](int i) {         // 32 + q
            return __builtin_bit_cast(__half2, (shift_to(i < 4 ? raw.x : raw.y, (i & 3) * 4, 5) & 0x01E001E0u) | (shift_to(top, i, 9) & 0x02000200u) | 0x50005000u);
        }, s2, c2);
    }
};

// Pieces: the 16 int8 scales, 8 groups, the upper 2 bits (two words per group in four pieces: weight k of 16 at bits
// k / 2 * 2 + 16 * (k & 1)); then the 16 rows' FP16 d. weight = (q - 32) * d * scale.
struct Q6K {
    static constexpr int BYTES = 210, CELL = 210;
    static constexpr bool SPLIT = true;
    static constexpr float GAIN = Q4K_GAIN;
    struct Head { uint4 sc; float d; };
    __device__ static void tile(const uint8_t* b, uint4* cell, int lo) {
        __builtin_memcpy(cell + lo, b + 192, 16);
        for (int g = 0; g < 8; ++g) {
            const int m = g & 3;
            const uint8_t* ql = b + (g >> 2) * 64 + (m & 1) * 32;
            const uint8_t* qh = b + 128 + (g >> 2) * 32;
            uint32_t o[4] = {0, 0, 0, 0}, top[2] = {0, 0};
            for (int k = 0; k < 32; ++k) {
                o[k >> 3]   |= (uint32_t) (ql[k] >> (m >> 1) * 4 & 15) << put4(k);
                top[k >> 4] |= (uint32_t) (qh[k] >> m * 2 & 3) << ((k & 14) + (k & 1) * 16);
            }
            cell[16 + g * 16 + lo] = make_uint4(o[0], o[1], o[2], o[3]);
            __builtin_memcpy(reinterpret_cast<uint32_t*>(cell + 144 + (g >> 1) * 16 + lo) + (g & 1) * 2, top, 8);
        }
        reinterpret_cast<uint16_t*>(cell + 208)[lo] = (uint16_t) load_u16(b + 208);
    }
    __device__ __forceinline__ static Head head(const uint4* cell, int lo) {
        return {cell[lo], GAIN * (float) reinterpret_cast<const _Float16*>(cell + 208)[lo]};
    }
    __device__ __forceinline__ static h16 half(const uint4* cell, int lo, const Head& h, int g, int part) {
        const uint32_t sc = (g < 2 ? h.sc.x : g < 4 ? h.sc.y : g < 6 ? h.sc.z : h.sc.w) >> (g & 1) * 16;
        const float s = scale9(h.d * (float) (int8_t) (sc >> part * 8));
        const uint2 raw = reinterpret_cast<const uint2*>(cell + 16 + g * 16 + lo)[part];
        const uint32_t top = reinterpret_cast<const uint32_t*>(cell + 144 + (g >> 1) * 16 + lo)[(g & 1) * 2 + part];
        return scaled([&](int i) {         // 64 + q
            return __builtin_bit_cast(__half2, (shift_to(i < 4 ? raw.x : raw.y, (i & 3) * 4, 4) & 0x00F000F0u) | (shift_to(top, i * 2, 8) & 0x03000300u) | 0x54005400u);
        }, twice(s), twice(-96.0f * s));
    }
};

// Pieces: the 8 blocks' FP16 scales, then per group its weights 0..15 and 16..31 as bytes 128 + q: a word holds weights 2n, 2n + 1 in
// bytes n and n + 2. weight = q * d. The offset goes in a step of its own, so that d keeps all its bits.
struct Q80 {
    static constexpr int BYTES = 8 * 34, CELL = 17 * 16;
    static constexpr bool SPLIT = true;
    static constexpr float GAIN = Q4K_GAIN;
    using Head = uint4;
    __device__ static void tile(const uint8_t* b, uint4* cell, int lo) {
        uint32_t d[4] = {0, 0, 0, 0};
        for (int g = 0; g < 8; ++g, b += 34) {
            d[g >> 1] |= load_u16(b) << (g & 1) * 16;
            for (int part = 0; part < 2; ++part) {
                uint32_t o[4] = {0, 0, 0, 0};
                for (int k = 0; k < 16; ++k) o[k >> 2] |= (uint32_t) (b[2 + part * 16 + k] ^ 0x80) << ((k & 2) * 4 + (k & 1) * 16);
                cell[16 + (g * 2 + part) * 16 + lo] = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
        cell[lo] = make_uint4(d[0], d[1], d[2], d[3]);
    }
    __device__ __forceinline__ static Head head(const uint4* cell, int lo) { return cell[lo]; }
    __device__ __forceinline__ static h16 half(const uint4* cell, int lo, const Head& h, int g, int part) {
        const uint32_t d2 = g < 2 ? h.x : g < 4 ? h.y : g < 6 ? h.z : h.w;
        const float s = 0.25f * GAIN * low_half(g & 1 ? d2 >> 16 : d2);       // a pair is 4 * q
        const uint4 raw = cell[16 + (g * 2 + part) * 16 + lo];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        return scaled([&](int i) {         // 1024 + 4 * (128 + q) - 1536
            const uint32_t t = shift_to(w[i >> 1], (i & 1) * 8, 2) & 0x03FC03FCu;
            return __hadd2(__builtin_bit_cast(__half2, t | 0x64006400u), twice(-1536.0f));
        }, twice(s), twice(0.0f));
    }
};

// The IQ4 code book as bytes 128 + value, for two byte permutes: v_perm_b32 picks byte `sel` of 8 for sel 0..7. For the other
// half of the codes it returns a constant (8..11: the sign of byte 1, 3, 5, 7; 12: 0; 13..15: 0xFF), which the other table
// has XORed in, so lo[code] ^ hi[code ^ 8] is the entry.
struct Iq4Book {
    uint32_t lo[2] = {0, 0}, hi[2] = {0, 0};
    constexpr Iq4Book() {
        const int v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        uint8_t a[8] = {}, b[8] = {};
        const auto other = [](const uint8_t* t, int j) -> uint8_t {
            return j < 4 ? (t[2 * j + 1] & 0x80 ? 0xFF : 0) : j == 4 ? 0 : 0xFF;
        };
        for (int pass = 0; pass < 8; ++pass)       // each constant hangs on a sign of the other table; the chain ends after 4
            for (int j = 0; j < 8; ++j) {
                a[j] = (uint8_t) (v[j] + 128) ^ other(b, j);
                b[j] = (uint8_t) (v[j + 8] + 128) ^ other(a, j);
            }
        for (int j = 0; j < 8; ++j) {
            lo[j >> 2] |= (uint32_t) a[j] << (j & 3) * 8;
            hi[j >> 2] |= (uint32_t) b[j] << (j & 3) * 8;
        }
    }
};
// 4 codes, one per byte -> 4 bytes 128 + value
__device__ __forceinline__ uint32_t iq4_bytes(uint32_t codes) {
    constexpr Iq4Book T;
    return __builtin_amdgcn_perm(T.lo[1], T.lo[0], codes) ^ __builtin_amdgcn_perm(T.hi[1], T.hi[0], codes ^ 0x08080808u);
}

// Pieces: 8 bytes per row of d and packed 6-bit scales (half a piece), 8 groups in GGUF's nibble values, weight k of a word at
// bit 4k, so that a byte is a pair. weight = value[code] * d * (scale - 32).
struct IQ4XS {
    static constexpr int BYTES = 136, CELL = 136;
    static constexpr float GAIN = Q4K_GAIN;
    using Head = uint2;
    __device__ static void tile(const uint8_t* b, uint4* cell, int lo) {
        __builtin_memcpy(reinterpret_cast<uint2*>(cell) + lo, b, 8);
        for (int g = 0; g < 8; ++g) {
            uint32_t o[4] = {0, 0, 0, 0};
            for (int k = 0; k < 32; ++k)
                o[k >> 3] |= (uint32_t) (b[8 + g * 16 + (k & 15)] >> (k >> 4) * 4 & 15) << (k & 7) * 4;
            cell[8 + g * 16 + lo] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
    // The scale of group g, times GAIN
    __device__ __forceinline__ static float scale(const Head& h, int g) {
        return GAIN * low_half(h.x) * (float) ((int) ((h.y >> g * 4 & 15u) | (h.x >> (16 + g * 2) & 3u) << 4) - 32);
    }
    __device__ __forceinline__ static Head head(const uint4* cell, int lo) { return reinterpret_cast<const uint2*>(cell)[lo]; }
    __device__ __forceinline__ static h16 half(const uint4* cell, int lo, const Head& h, int g, int part) {
        const float s = 0.25f * scale(h, g);               // a pair is 1024 + 4 * (128 + value) - 1536 = 4 * value
        const __half2 s2 = twice(s), m1536 = twice(-1536.0f), zero = twice(0.0f);
        const uint2 raw = reinterpret_cast<const uint2*>(cell + 8 + g * 16 + lo)[part];
        const uint32_t even[2] = {iq4_bytes(raw.x & 0x0F0F0F0Fu), iq4_bytes(raw.y & 0x0F0F0F0Fu)};
        const uint32_t odd[2]  = {iq4_bytes(raw.x >> 4 & 0x0F0F0F0Fu), iq4_bytes(raw.y >> 4 & 0x0F0F0F0Fu)};
        return scaled([&](int i) {
            const uint32_t b = i & 3, t = __builtin_amdgcn_perm(odd[i >> 2], even[i >> 2], 0x0C040C00u + b * 0x00010001u);
            return __hadd2(__builtin_bit_cast(__half2, t << 2 | 0x64006400u), m1536);
        }, s2, zero);
    }
};

// 16-bit weights, tiled by k_tile_16bit.
struct F16 {
    static constexpr int CELL = 512;
    static constexpr bool SPLIT = false;
    static constexpr float GAIN = 1.0f;
    struct Head {};
    __device__ __forceinline__ static Head head(const uint4*, int) { return {}; }
    __device__ __forceinline__ static h16 half(const uint4* cell, int lo, const Head&, int g, int part) {
        h16 v;
        __builtin_memcpy(&v, cell + g * 64 + part * 32 + 2 * lo, 32);
        return v;
    }
};

// Lanes l and l + 16 hold the weights of one row, 0..15 and 16..31 of a group: both get both.
__device__ __forceinline__ void share_halves(const h16& own, int hi, h16& w0, h16& w1) {
    uint32_t v[8], a[8], b[8];
    __builtin_memcpy(v, &own, 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t oth = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210u, 0xfedcba98u, false, false);   // lane ^ 16
        a[i] = hi ? oth : v[i];
        b[i] = hi ? v[i] : oth;
    }
    __builtin_memcpy(&w0, a, 32);
    __builtin_memcpy(&w1, b, 32);
}
// The 32 weights of a group, for a wave whose lanes l and l + 16 load the same row.
template <class C>
__device__ __forceinline__ void load_unit(const uint4* cell, int lane, const typename C::Head& h, int g, h16& w0, h16& w1) {
    const int lo = lane & 15, hi = lane >> 4;
    if constexpr (C::SPLIT) {
        const h16 own = C::half(cell, lo, h, g, hi);
        share_halves(own, hi, w0, w1);
    } else {
        w0 = C::half(cell, lo, h, g, 0);
        w1 = C::half(cell, lo, h, g, 1);
    }
}

// Tiled weights of the other codecs -> FP16 rows, as k_unpack_q4k_f16 does it for Q4_K.
template <class C>
__global__ void __launch_bounds__(256) k_unpack_f16(const uint4* __restrict__ w, __half* __restrict__ out, int n_out, int n_sb) {
    const int unit = blockIdx.x * 8 + (threadIdx.x >> 5);          // (tile, superblock) * 4 + pair of groups
    const int lane = threadIdx.x & 31, lo = lane & 15;
    const int cell = unit >> 2, tile = cell / n_sb, sb = cell % n_sb, g = (unit & 3) * 2 + (lane >> 4);
    if (tile * 16 >= n_out) return;
    const uint4* wc = w + (size_t) cell * C::CELL;
    const typename C::Head h = C::head(wc, lo);
    const h16 v[2] = {C::half(wc, lo, h, g, 0) * (_Float16) (1.0f / C::GAIN), C::half(wc, lo, h, g, 1) * (_Float16) (1.0f / C::GAIN)};
    __builtin_memcpy(out + ((size_t) (tile * 16 + lo) * n_sb + sb) * 256 + g * 32, v, 64);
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

// Waves of a block of the matrix kernels, which take 16 * TT rows. For up to 16 rows of Q8_0, measured on 2 x RX 7900 XTX: blocks of
// 4 keep the memory busiest. A kernel that sends its rows to the peer wants 24: a compute unit then finishes its tiles one after the
// other, and the link works while the kernel still computes. A verify pass took 22.1 ms with 8 everywhere, 20.5 ms so.
template <class C, int TT, bool SEND = false>
constexpr int column_waves = std::is_same_v<C, Q80> && TT == 1 ? (SEND ? 24 : 4) : 8;

// Reads one word of every 128-byte line of a range, so that the 96 MB memory-side cache holds it when the kernel that needs it
// comes. Not through a volatile pointer: such loads pass that cache by. Grid: any, Block: 128
__global__ void k_prefetch(const uint32_t* __restrict__ p, size_t lines) {
    uint32_t sum = 0;
    for (size_t i = (size_t) blockIdx.x * 128 + threadIdx.x; i < lines; i += (size_t) gridDim.x * 128) sum += p[i * 32];
    asm volatile("" : : "v"(sum));
}

// Up to 4 matrices with the same input, one launch: the attention's q / k / v / gate, the FFN's gate / up.
struct TiledSet {
    const uint4* w[4];
    float*       out[4];
    int          n_out[4];
    int          tiles[4];   // running count of 16-row tiles, up to and including this matrix
    bool         other[4];   // tiled for the kernel's second codec
};

#if defined(GL_WMMA_DEVICE)
using f8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ h16 load_h16(const void* p) {
    const uint4 a = static_cast<const uint4*>(p)[0], b = static_cast<const uint4*>(p)[1];
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};      // a memcpy into the vector takes every half apart
    return __builtin_bit_cast(h16, w);
}
#endif

#if defined(GL_WMMA_DEVICE)
// LDS table of IQ4_XS: the values of a byte's two codes as FP16.
__device__ __forceinline__ void fill_iq4_pairs(uint32_t* pairs) {
    const uint32_t i = threadIdx.x, v = iq4_bytes((i & 15u) | (i >> 4 & 15u) << 8);
    if (i < 256) pairs[i] = __builtin_bit_cast(uint32_t, __floats2half2_rn((float) (int) (v & 255u) - 128.0f, (float) (int) (v >> 8 & 255u) - 128.0f));
}
template <class P>
__device__ __forceinline__ P load_at(const void* base, uint32_t bytes) { return *reinterpret_cast<const P*>(static_cast<const char*>(base) + bytes); }

// tiled_columns for IQ4_XS. A wave takes two neighbouring groups of every other superblock: they read whole cache lines of x, and
// all addresses are a base plus a 32-bit offset that grows by a constant. The weights come out of `pairs` (fill_iq4_pairs) exact,
// with nothing left but the scale.
template <int TT, int M>
__device__ __forceinline__ void iq4_columns(const uint4* const (&w)[M], const __half* x, int n_in, int T, f8 (&acc)[M][TT], const uint32_t* pairs) {
    constexpr uint32_t CELL_BYTES = IQ4XS::CELL * 16;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lo = lane & 15, hi = lane >> 4, n_sb = n_in >> 8;
    const int g = (wave & 3) * 2, sb0 = wave >> 2;
    uint32_t at_h = sb0 * CELL_BYTES + lo * 8, at_w = sb0 * CELL_BYTES + (8 + g * 16 + lo) * 16 + hi * 8, at_x[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        at_x[t] = (uint32_t) min(16 * t + lo, T - 1) * n_in * 2 + sb0 * 512 + g * 64;
#pragma unroll
        for (int j = 0; j < M; ++j) acc[j][t] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    for (int sb = sb0; sb < n_sb; sb += 2) {
        uint2 raw[2][M], head[M];
#pragma unroll
        for (int j = 0; j < M; ++j) {
            head[j]   = load_at<uint2>(w[j], at_h);
            raw[0][j] = load_at<uint2>(w[j], at_w);
            raw[1][j] = load_at<uint2>(w[j], at_w + 256);
        }
        at_h += 2 * CELL_BYTES;
        at_w += 2 * CELL_BYTES;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            h16 xv[TT][2], wv[M][2];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                xv[t][0] = load_h16(reinterpret_cast<const char*>(x) + at_x[t] + k * 64);
                xv[t][1] = load_h16(reinterpret_cast<const char*>(x) + at_x[t] + k * 64 + 32);
            }
#pragma unroll
            for (int j = 0; j < M; ++j) {
                const __half2 s = twice(IQ4XS::scale(head[j], g + k));
                __half2 h[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t v = i < 4 ? raw[k][j].x : raw[k][j].y, b = i & 3;
                    h[i] = __hmul2(load_at<__half2>(pairs, (b == 0 ? v << 2 : v >> (8 * b - 2)) & 0x3FCu), s);
                }
                h16 own;
                __builtin_memcpy(&own, h, 32);
                share_halves(own, hi, wv[j][0], wv[j][1]);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t)
#pragma unroll
                for (int j = 0; j < M; ++j) {
                    acc[j][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xv[t][0], wv[j][0], acc[j][t]);
                    acc[j][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xv[t][1], wv[j][1], acc[j][t]);
                }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) at_x[t] += 1024;
    }
}

// One wave's part of the matrix kernels: acc = its columns of M tiles, which start at w[], times x.
template <class C, int TT, int M, int WAVES>
__device__ __forceinline__ void tiled_columns(const uint4* const (&wt)[M], const __half* x, int n_in, int T, f8 (&acc)[M][TT]) {
    if constexpr (std::is_same_v<C, IQ4XS>) {
        __shared__ uint32_t s_pairs[256];
        fill_iq4_pairs(s_pairs);
        __syncthreads();
        iq4_columns<TT, M>(wt, x, n_in, T, acc, s_pairs);
    } else {
        const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lo = lane & 15;
        const int n_sb = n_in >> 8, u0 = wave * n_sb * 8 / WAVES, u1 = (wave + 1) * n_sb * 8 / WAVES;  // of n_sb * 8 scale groups
        const __half* xr[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            xr[t] = x + (size_t) min(16 * t + lo, T - 1) * n_in;
#pragma unroll
            for (int j = 0; j < M; ++j) acc[j][t] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
        typename C::Head head[M];
        for (int u = u0; u < u1; ++u) {
            const int sb = u >> 3, g = u & 7;
            if (g == 0 || u == u0) {
#pragma unroll
                for (int j = 0; j < M; ++j) head[j] = C::head(wt[j] + (size_t) sb * C::CELL, lo);
            }
            if constexpr (TT == 1 && M > 1) {          // one matrix after the other keeps fewer registers alive
                const h16 x0 = load_h16(xr[0] + u * 32), x1 = load_h16(xr[0] + u * 32 + 16);
#pragma unroll
                for (int j = 0; j < M; ++j) {
                    h16 w0, w1;
                    load_unit<C>(wt[j] + (size_t) sb * C::CELL, lane, head[j], g, w0, w1);
                    acc[j][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, w0, acc[j][0]);
                    acc[j][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, w1, acc[j][0]);
                }
                continue;
            }
            h16 w0[M], w1[M];
#pragma unroll
            for (int j = 0; j < M; ++j) load_unit<C>(wt[j] + (size_t) sb * C::CELL, lane, head[j], g, w0[j], w1[j]);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const h16 x0 = load_h16(xr[t] + u * 32), x1 = load_h16(xr[t] + u * 32 + 16);
#pragma unroll
                for (int j = 0; j < M; ++j) {
                    acc[j][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, w0[j], acc[j][t]);
                    acc[j][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, w1[j], acc[j][t]);
                }
            }
        }
    }
}
template <class C, int TT, int NT, int WAVES>
__device__ __forceinline__ void tile_columns(const uint4* w, int tile0, const __half* x, int n_in, int T, f8 (&acc)[NT][TT]) {
    const uint4* wt[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) wt[j] = w + (size_t) (tile0 + j) * (n_in >> 8) * C::CELL;
    tiled_columns<C, TT, NT, WAVES>(wt, x, n_in, T, acc);
}
#endif

// out = W x for up to 16 * TT token rows on weights tiled for codec C: quantized weights become FP16 in registers and go straight into the
// matrix unit, once per 16 * TT tokens, so a pass costs the same for 1 row and for 16. A block owns NT neighbouring tiles of one
// matrix, which share the loaded x; its waves take equal parts of the columns (in scale groups, as n_in / 256 rarely divides
// by their number) and add up in LDS.
// SEND (one matrix, NT = 1): each tile of 16 columns x 16 * TT tokens also goes to the peer as BF16, [tile][token][column], 512 * TT
// bytes in one piece, for k_p2p_reduce_norm. If done_cnt != nullptr, the last block to finish raises peer_flag to tag.
// C2: the codec of the matrices marked `other`.
// Grid: set.tiles[last] / NT, Block: 32 * column_waves<C, TT, SEND>. Every matrix has a multiple of NT tiles.
template <class C, int TT, int NT, bool SEND = false, class C2 = C>
__global__ void __launch_bounds__(32 * (SEND ? 24 : 8)) k_tiled_wmma(TiledSet set, const __half* __restrict__ x, int n_in, int T,
                                                                      uint4* __restrict__ peer, uint32_t* __restrict__ done_cnt = nullptr,
                                                                      uint64_t* __restrict__ peer_flag = nullptr, uint64_t tag = 0) {
#if defined(GL_WMMA_DEVICE)
    int mat = 0;
    while ((int) blockIdx.x * NT >= set.tiles[mat]) ++mat;
    const int tile0 = blockIdx.x * NT - (mat ? set.tiles[mat - 1] : 0);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    f8 acc[NT][TT];
    constexpr int WAVES = column_waves<C, TT, SEND>;
    static_assert(WAVES == column_waves<C2, TT, SEND>);
    if constexpr (std::is_same_v<C, C2>) tile_columns<C, TT, NT, WAVES>(set.w[mat], tile0, x, n_in, T, acc);
    else if (set.other[mat])             tile_columns<C2, TT, NT, WAVES>(set.w[mat], tile0, x, n_in, T, acc);
    else                                 tile_columns<C, TT, NT, WAVES>(set.w[mat], tile0, x, n_in, T, acc);

    __shared__ __align__(16) float    s_acc[WAVES][32][8 * TT];
    __shared__ __align__(16) uint16_t s_send[SEND ? 256 * TT : 8];
#pragma unroll
    for (int j = 0; j < NT; ++j) {                                 // tile by tile, so that the LDS does not limit the blocks per WGP
        if (j > 0) __syncthreads();
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) s_acc[wave][lane][8 * t + i] = acc[j][t][i];
        __syncthreads();
        for (int cell = threadIdx.x; cell < 256; cell += 32 * WAVES) {   // one (lane, element) cell at a time, summed over the waves
            const int l = cell >> 3, e = cell & 7;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const int token = 16 * t + 2 * e + (l >> 4), row = (tile0 + j) * 16 + (l & 15);
                if (token >= T) continue;
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < WAVES; ++k) v += s_acc[k][l][8 * t + e];
                const float y = v * (1.0f / C::GAIN);
                set.out[mat][(size_t) token * set.n_out[mat] + row] = y;
                if constexpr (SEND) s_send[token * 16 + (l & 15)] = f32_to_bf16(y);
            }
        }
    }
    if constexpr (SEND) {
        static_assert(NT == 1);
        __syncthreads();
        if (wave < TT) {
            const int i = threadIdx.x;
            if (i >> 1 < T) peer[(size_t) tile0 * 32 * TT + i] = *reinterpret_cast<const uint4*>(s_send + i * 8);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();        // this block's peer writes are globally visible before arrival count / kernel exit
            if (done_cnt != nullptr) {
                if (__hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
                    __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_store(peer_flag, tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// out = silu(Wg x) * (Wu x) as FP16 for up to 16 * TT token rows on tiled weights: k_tiled_wmma for a tile of each matrix, which
// share the loaded x. Grid: n_out / 16, Block: 32 * column_waves<C, TT>
template <class C, int TT>
__global__ void __launch_bounds__(256) k_tiled_swiglu(const uint4* __restrict__ wg, const uint4* __restrict__ wu, const __half* __restrict__ x,
                                                      __half* __restrict__ out, int n_out, int n_in, int T) {
#if defined(GL_WMMA_DEVICE)
    constexpr int WAVES = column_waves<C, TT>;
    const size_t at = (size_t) blockIdx.x * (n_in >> 8) * C::CELL;
    const uint4* wt[2] = {wg + at, wu + at};
    f8 acc[2][TT];
    tiled_columns<C, TT, 2, WAVES>(wt, x, n_in, T, acc);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ __align__(16) float s_acc[WAVES][32][16 * TT];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) { s_acc[wave][lane][16 * t + i] = acc[0][t][i]; s_acc[wave][lane][16 * t + 8 + i] = acc[1][t][i]; }
    __syncthreads();
    for (int cell = threadIdx.x; cell < 256; cell += 32 * WAVES) {   // one (lane, element) cell at a time, summed over the waves
        const int l = cell >> 3, e = cell & 7, row = blockIdx.x * 16 + (l & 15);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int token = 16 * t + 2 * e + (l >> 4);
            if (token >= T) continue;
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int k = 0; k < WAVES; ++k) { g += s_acc[k][l][16 * t + e]; u += s_acc[k][l][16 * t + 8 + e]; }
            g *= 1.0f / C::GAIN;
            u *= 1.0f / C::GAIN;
            out[(size_t) token * n_out + row] = f32_to_half_sat(g / (1.0f + expf(-g)) * u);
        }
    }
#else
    __builtin_trap();
#endif
}

// Matrix products of a prompt chunk on unpacked FP16 weights: the 128 x 96 tile of kernel_bk64_n96 (prefill/wmma_gemm.cu), whose
// weight rows and results the caller places. acc[i][j] holds rows m0 + 64 * (wave & 1) + 16 * i + 2 * e + (lane >> 4) of the
// weight rows 48 * (wave >> 1) + 16 * j + (lane & 15) of the tile. wrow(r): the row of W behind row r = 16 * i + 0..15 of the tile.
constexpr int PT_ROWS = 128, PT_COLS = 96, PT_LD = 72;
#if defined(GL_WMMA_DEVICE)
// f(0), f(1), ... with constant arguments. An unrolled loop is not enough: its indices become constant too late, and the compiler
// has then taken the FP16 vectors apart into halves.
template <int... I, class F>
__device__ __forceinline__ void constant_steps(std::integer_sequence<int, I...>, F&& f) { (f(std::integral_constant<int, I>{}), ...); }
template <class RowOf>
__device__ __forceinline__ void prompt_tile(const __half* X, const __half* W, uint32_t w_rows, int M, int K, int ldx, int m0, RowOf wrow,
                                            __half (&sA)[PT_ROWS][PT_LD], __half (&sB)[PT_COLS][PT_LD], f8 (&acc)[4][3]) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave & 1, wn = wave >> 1;
    const int sr = tid >> 3, col = 8 * (tid & 7);
    // A descriptor holds the base, so only a 32-bit byte offset lives in vector registers; rows past the end read zero.
    const auto xr = __builtin_amdgcn_make_buffer_rsrc(const_cast<__half*>(X), 0, (uint32_t) ((size_t) M * ldx * 2), 0x31004000u);
    const auto wr = __builtin_amdgcn_make_buffer_rsrc(const_cast<__half*>(W), 0, (uint32_t) ((size_t) w_rows * K * 2), 0x31004000u);
    const auto fetch = [](auto rsrc, uint32_t at, int k) { return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rsrc, at, k * 2, 0)); };
    const uint32_t xo = (uint32_t) (m0 + sr) * ldx * 2u + col * 2u;
    uint32_t wo[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) wo[i] = (uint32_t) (wrow(16 * i) + sr) * K * 2u + col * 2u;
    uint4 a[8], b[6];
    const auto load = [&](int k) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = fetch(xr, xo + 16u * i * ldx * 2u, k);
            if (i < 6) b[i] = fetch(wr, wo[i], k);
        }
    };
    const auto store = [&] {
#pragma unroll
        for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(&sA[sr + 16 * i][col]) = a[i];
#pragma unroll
        for (int i = 0; i < 6; ++i) *reinterpret_cast<uint4*>(&sB[sr + 16 * i][col]) = b[i];
    };
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = 64 * wm + (lane & 15), br = 48 * wn + (lane & 15);
    for (int k0 = 0; k0 < K; k0 += 64) {
        const bool more = k0 + 64 < K;
        if (more) load(k0 + 64);
        // Each step first loads the fragments of the next one, so that the matrix unit does not wait for LDS.
        h16 av[2], bv[3];
        av[0] = load_h16(&sA[ar][0]);
        bv[0] = load_h16(&sB[br][0]);
        constant_steps(std::make_integer_sequence<int, 48>{}, [&](auto at) {
            constexpr int step = decltype(at)::value, i = step % 12 / 3, j = step % 3, next = step + 1, ns = next / 12, ni = next % 12 / 3, nj = next % 3;
            if constexpr (next < 48 && nj == 0) av[ni & 1] = load_h16(&sA[ar + 16 * ni][16 * ns]);
            if constexpr (next < 48 && ni == 0) bv[nj] = load_h16(&sB[br + 16 * nj][16 * ns]);
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av[i & 1], bv[j], acc[i][j]);
        });
        if (more) { __syncthreads(); store(); __syncthreads(); }
    }
}
#endif
// Tile `block` of a grid of (rows of 128) x (nn tiles of weights): eight tiles of rows sweep the weights together, so that these
// come from memory once per 1024 rows.
__device__ __forceinline__ void prompt_place(int block, int M, int nn, int& tile_m, int& tile_n) {
    const int nm = (M + PT_ROWS - 1) / PT_ROWS, group = block / (8 * nn), first = group * 8, size = min(8, nm - first), at = block % (8 * nn);
    tile_m = first + at % size;
    tile_n = at / size;
}

// out[i] = W_i x for up to 4 matrices whose unpacked rows follow each other in W. set.tiles: running count of rows. The results
// are floats, or FP16 in the same place.
// Grid: ceil(M / 128) * ceil(rows / 96), Block: 128
template <typename Out>
__global__ void __launch_bounds__(128) k_prompt_gemm(TiledSet set, const __half* __restrict__ X, const __half* __restrict__ W, int M, int N, int K, int ldx) {
#if defined(GL_WMMA_DEVICE)
    __shared__ __align__(16) __half sA[PT_ROWS][PT_LD], sB[PT_COLS][PT_LD];
    int tm, tn;
    prompt_place(blockIdx.x, M, (N + PT_COLS - 1) / PT_COLS, tm, tn);
    const int m0 = tm * PT_ROWS, n0 = tn * PT_COLS;
    f8 acc[4][3];
    prompt_tile(X, W, N, M, K, ldx, m0, [&](int r) { return n0 + r; }, sA, sB, acc);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int n = n0 + 48 * (wave >> 1) + 16 * j + (lane & 15);
        if (n >= N) continue;
        int mat = 0;
        while (n >= set.tiles[mat]) ++mat;
        Out* y = reinterpret_cast<Out*>(set.out[mat]) + (n - (mat ? set.tiles[mat - 1] : 0));
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * (wave & 1) + 16 * i + 2 * e + (lane >> 4);
                if (m >= M) continue;
                if constexpr (std::is_same_v<Out, float>) y[(size_t) m * set.n_out[mat]] = acc[i][j][e];
                else                                      y[(size_t) m * set.n_out[mat]] = f32_to_half_sat(acc[i][j][e]);
            }
    }
#else
    __builtin_trap();
#endif
}

// out = silu(Wg x) * (Wu x) as FP16; the N rows of Wu follow those of Wg in W. Half of a tile's columns are the gate's, the other
// half the same rows of up; the waves swap half of their results through LDS. Grid: ceil(M / 128) * N / 48, Block: 128
__global__ void __launch_bounds__(128) k_prompt_swiglu(const __half* __restrict__ X, const __half* __restrict__ W, __half* __restrict__ out, int M, int N, int K, int ldx) {
#if defined(GL_WMMA_DEVICE)
    __shared__ __align__(16) __half sA[PT_ROWS][PT_LD], sB[PT_COLS][PT_LD];
    int tm, tn;
    prompt_place(blockIdx.x, M, N / 48, tm, tn);
    const int m0 = tm * PT_ROWS, n0 = tn * 48;
    f8 acc[4][3];
    prompt_tile(X, W, 2 * N, M, K, ldx, m0, [&](int r) { return n0 + r + (r >= 48 ? N - 48 : 0); }, sA, sB, acc);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, up = wave >> 1;
    // Gate waves finish tile rows 0, 1 of their four, up waves 2, 3. 2 * 2 * 32 lanes * 6 * 8 values: 24 KiB of the 31.5.
    __syncthreads();
    float* swap = reinterpret_cast<float*>(sA);
    static_assert(sizeof(sA) >= 2 * 32 * 6 * 8 * 4 && sizeof(sB) >= 2 * 32 * 6 * 8 * 4);
    float* theirs = up ? reinterpret_cast<float*>(sB) : swap;
    float* mine   = up ? swap : reinterpret_cast<float*>(sB);
    const int cell = (wave & 1) * 32 + lane;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) mine[((i * 3 + j) * 8 + e) * 64 + cell] = acc[up ? i : i + 2][j][e];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float a = acc[up ? i + 2 : i][j][e], b = theirs[((i * 3 + j) * 8 + e) * 64 + cell];
                const float g = up ? b : a, u = up ? a : b;
                const int m = m0 + 64 * (wave & 1) + 16 * (up ? i + 2 : i) + 2 * e + (lane >> 4), n = n0 + 16 * j + (lane & 15);
                if (m < M) out[(size_t) m * N + n] = f32_to_half_sat(g / (1.0f + expf(-g)) * u);
            }
#else
    __builtin_trap();
#endif
}

// WMMA attention. One wave32 owns 16 query rows of one head over one split of the keys and keeps everything in registers.
// Per tile of 16 keys: S = K Q^T in 8 matrix ops (lane l holds query row l&15 and 8 of the 16 keys, its twin lane l^16 the
// other 8), the online softmax per row, then O = V^T P in 8 matrix ops. cache_v is stored key-transposed (kv_v_index).
// NW > 1: a block's waves are NW neighbouring splits, which add up in LDS. A block with all splits leaves the finished rows, times
// sigmoid(gate) if there is a gate, in out_f16; otherwise k_gqa_split_reduce puts the blocks' parts together.
// Grid: (n_head, ceil(T / 16), n_splits / NW), Block: 32 * NW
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
    const int wv = threadIdx.x >> 5, split = blockIdx.z * NW + wv;
    const int kv_h = h / (n_head / n_kv);
    const int last = min(T, t0 + 16) - 1;
    const bool live = t0 + lo <= last;

    const int row   = live ? t0 + lo : last;
    // This row's keys: [k_beg, k_end), and in a tree of drafts those of the pass itself that lie on its path.
    const int k_end = !causal ? kv_len : map.identity ? pos0 + row + 1 : pos0;
    const int k_beg = sw_win > 0 ? max(0, pos0 + map[row] + 1 - sw_win) : 0;
    const int tile0 = (sw_win > 0 ? max(0, pos0 + (map.identity ? t0 : 0) + 1 - sw_win) : 0) >> 4;   // in a tree, a late row may stand early
    const int tile1 = ((causal ? pos0 + last + 1 : kv_len) + 15) >> 4;
    const int chunk = (tile1 - tile0 + n_splits - 1) / n_splits;
    const int ta    = tile0 + split * chunk;
    const int tb    = min(tile1, ta + chunk);

    const float qs = scale * 1.44269504f;      // scores are base-2 logarithms from here on
    h16 qf[8];
    const float* qr = q + ((size_t) row * n_head + h) * 128;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            float4 v = *reinterpret_cast<const float4*>(qr + j * 16 + i);
            v.x *= qs; v.y *= qs; v.z *= qs; v.w *= qs;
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
            const int key = s0 + 2 * i + hi;
            if (edge && (key < k_beg || key >= k_end) && !(key >= pos0 && causal && !map.identity && map.sees(row, key - pos0))) s[i] = -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float m_new = fmaxf(m, mx);
        const float alpha = __builtin_amdgcn_exp2f(m - m_new);
        m = m_new;

        uint32_t own[4], pw[8];
        float ps = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 p = __floats2half2_rn(__builtin_amdgcn_exp2f(s[2 * i] - m), __builtin_amdgcn_exp2f(s[2 * i + 1] - m));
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
        if (hi == 0) { s_ml[wv][lo][0] = m; s_ml[wv][lo][1] = l; }
        __syncthreads();
        float top = -1e30f, sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) top = fmaxf(top, s_ml[w][lo][0]);
#pragma unroll
        for (int w = 0; w < NW; ++w) sum += s_ml[w][lo][1] * __builtin_amdgcn_exp2f(s_ml[w][lo][0] - top);
        const bool  whole = n_splits == NW;
        const float part = whole ? (sum > 0.0f ? __builtin_amdgcn_exp2f(m - top) / sum : 0.0f) : __builtin_amdgcn_exp2f(m - top);
        float* sb = split_buf + (((size_t) row * n_head + h) * (n_splits / NW) + blockIdx.z) * 130;
        if (!whole && wv == 0 && hi == 0 && live) { sb[128] = top * 0.693147181f; sb[129] = sum; }
        // 16 rows x 128 dims in rounds of 128 / ROUNDS dims, so the waves' parts fit in LDS. A thread sums whole pairs of dims.
        constexpr int ROUNDS = NW / 4, TILES = 8 / ROUNDS, PAIRS = TILES * 128;
        __shared__ __align__(16) float s_o[NW][32][TILES * 8];
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            if (r > 0) __syncthreads();
#pragma unroll
            for (int j = 0; j < TILES; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) s_o[wv][lane][j * 8 + i] = o[r * TILES + j][i] * part;
            __syncthreads();
            for (int p = threadIdx.x; p < PAIRS; p += 32 * NW) {
                const int qrow = p & 15, cell = p >> 4, t = t0 + qrow;
                if (t >= T) continue;
                float a = 0.0f, b = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) { a += s_o[w][qrow][cell]; b += s_o[w][qrow + 16][cell]; }
                if (!whole) {
                    float* to = split_buf + (((size_t) t * n_head + h) * (n_splits / NW) + blockIdx.z) * 130 + (r * TILES + (cell >> 3)) * 16 + 2 * (cell & 7);
                    to[0] = a; to[1] = b;
                    continue;
                }
                const size_t at = ((size_t) t * n_head + h) * 128 + (r * TILES + (cell >> 3)) * 16 + 2 * (cell & 7);
                if (gate) {
                    const float2 g = *reinterpret_cast<const float2*>(gate + at);
                    a /= 1.0f + expf(-g.x);
                    b /= 1.0f + expf(-g.y);
                }
                *reinterpret_cast<__half2*>(out_f16 + at) = floats2half2_sat(a, b);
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
        if (hi == 0) { dst[128] = m * 0.693147181f; dst[129] = l; }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[j * 16 + 2 * i + hi] = o[j][i] * inv;
#else
    __builtin_trap();   // the engine starts this kernel on gfx11 cards only
#endif
}

#if defined(GL_WMMA_DEVICE)
__device__ __forceinline__ h16 load_i8_h16(const int8_t* p) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    int8_t b[16];
    __builtin_memcpy(b, &raw, 16);
    h16 v;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = (_Float16) (int) b[i];
    return v;
}
#endif

// WMMA attention for Hybrid Q8 full-attention layers (NoPE, HD=128, 4 blocks of 32 int8 + fp16 scale per head).
// cache_v_q8 uses the same 16-key transposed tile layout (kv_v_index) as FP16 cache_v.
// Supports RowMap tree verification, split-KV, and fused sigmoid gate -> out_f16.
// Grid: (n_head, ceil(T / 16), n_splits / NW), Block: 32 * NW
template <int NW>
__global__ void __launch_bounds__(32 * NW) k_attention_wmma_q8(const float* __restrict__ q,
                                                               const int8_t* __restrict__ cache_k_q8,
                                                               const __half* __restrict__ cache_k_s,
                                                               const int8_t* __restrict__ cache_v_q8,
                                                               const __half* __restrict__ cache_v_s,
                                                               float* __restrict__ out, float* __restrict__ split_buf,
                                                               int pos0, int T, int kv_len, int n_head, int n_kv,
                                                               bool causal, float scale, int n_splits,
                                                               const float* __restrict__ gate, __half* __restrict__ out_f16, RowMap map) {
#if defined(GL_WMMA_DEVICE)
    const int h    = blockIdx.x;
    const int t0   = blockIdx.y * 16;
    const int lane = threadIdx.x & 31, lo = lane & 15, hi = lane >> 4;
    const int wv = threadIdx.x >> 5, split = blockIdx.z * NW + wv;
    const int kv_h = h / (n_head / n_kv);
    const int last = min(T, t0 + 16) - 1;
    const bool live = t0 + lo <= last;

    const int row   = live ? t0 + lo : last;
    const int k_end = !causal ? kv_len : map.identity ? pos0 + row + 1 : pos0;
    const int tile1 = ((causal ? pos0 + last + 1 : kv_len) + 15) >> 4;
    const int chunk = (tile1 + n_splits - 1) / n_splits;
    const int ta    = split * chunk;
    const int tb    = min(tile1, ta + chunk);

    const float qs = scale * 1.44269504f;
    h16 qf[8];
    const float* qr = q + ((size_t) row * n_head + h) * 128;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            float4 v = *reinterpret_cast<const float4*>(qr + j * 16 + i);
            v.x *= qs; v.y *= qs; v.z *= qs; v.w *= qs;
            qf[j][i] = (_Float16) v.x; qf[j][i + 1] = (_Float16) v.y; qf[j][i + 2] = (_Float16) v.z; qf[j][i + 3] = (_Float16) v.w;
        }

    f8 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    float m = -1e30f, l = 0.0f;

    for (int t = ta; t < tb; ++t) {
        const int s0 = t << 4;
        const size_t kbase = (size_t) (s0 + lo) * n_kv + kv_h;
        const int8_t* kr = cache_k_q8 + kbase * 128;
        const __half* ks_p = cache_k_s + kbase * 4;
        f8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const _Float16 ks = __builtin_bit_cast(_Float16, ks_p[j >> 1]);
            const h16 kf = load_i8_h16(kr + j * 16) * ks;
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[j], s);
        }
        const bool edge = s0 + 16 > k_end;
        float mx = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = s0 + 2 * i + hi;
            if (edge && key >= k_end && !(key >= pos0 && causal && !map.identity && map.sees(row, key - pos0))) s[i] = -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float m_new = fmaxf(m, mx);
        const float alpha = __builtin_amdgcn_exp2f(m - m_new);
        m = m_new;

        uint32_t own[4], pw[8];
        float ps = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 p = __floats2half2_rn(__builtin_amdgcn_exp2f(s[2 * i] - m), __builtin_amdgcn_exp2f(s[2 * i + 1] - m));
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
        const int8_t* vt = cache_v_q8 + ((size_t) t * n_kv + kv_h) * 2048 + lo * 16;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            h16 sv;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                sv[k] = __builtin_bit_cast(_Float16, cache_v_s[((size_t) (s0 + k) * n_kv + kv_h) * 4 + sb]);
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int j = sb * 2 + sub;
                const h16 vf = load_i8_h16(vt + j * 256) * sv;
                o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, o[j]);
            }
        }
    }
    if constexpr (NW > 1) {
        __shared__ float s_ml[NW][16][2];
        if (hi == 0) { s_ml[wv][lo][0] = m; s_ml[wv][lo][1] = l; }
        __syncthreads();
        float top = -1e30f, sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) top = fmaxf(top, s_ml[w][lo][0]);
#pragma unroll
        for (int w = 0; w < NW; ++w) sum += s_ml[w][lo][1] * __builtin_amdgcn_exp2f(s_ml[w][lo][0] - top);
        const bool  whole = n_splits == NW;
        const float part = whole ? (sum > 0.0f ? __builtin_amdgcn_exp2f(m - top) / sum : 0.0f) : __builtin_amdgcn_exp2f(m - top);
        float* sb = split_buf + (((size_t) row * n_head + h) * (n_splits / NW) + blockIdx.z) * 130;
        if (!whole && wv == 0 && hi == 0 && live) { sb[128] = top * 0.693147181f; sb[129] = sum; }
        constexpr int ROUNDS = NW / 4, TILES = 8 / ROUNDS, PAIRS = TILES * 128;
        __shared__ __align__(16) float s_o[NW][32][TILES * 8];
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            if (r > 0) __syncthreads();
#pragma unroll
            for (int j = 0; j < TILES; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) s_o[wv][lane][j * 8 + i] = o[r * TILES + j][i] * part;
            __syncthreads();
            for (int p = threadIdx.x; p < PAIRS; p += 32 * NW) {
                const int qrow = p & 15, cell = p >> 4, t = t0 + qrow;
                if (t >= T) continue;
                float a = 0.0f, b = 0.0f;
#pragma unroll
                for (int w = 0; w < NW; ++w) { a += s_o[w][qrow][cell]; b += s_o[w][qrow + 16][cell]; }
                if (!whole) {
                    float* to = split_buf + (((size_t) t * n_head + h) * (n_splits / NW) + blockIdx.z) * 130 + (r * TILES + (cell >> 3)) * 16 + 2 * (cell & 7);
                    to[0] = a; to[1] = b;
                    continue;
                }
                const size_t at = ((size_t) t * n_head + h) * 128 + (r * TILES + (cell >> 3)) * 16 + 2 * (cell & 7);
                if (gate) {
                    const float2 g = *reinterpret_cast<const float2*>(gate + at);
                    a /= 1.0f + expf(-g.x);
                    b /= 1.0f + expf(-g.y);
                }
                *reinterpret_cast<__half2*>(out_f16 + at) = floats2half2_sat(a, b);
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
        if (hi == 0) { dst[128] = m * 0.693147181f; dst[129] = l; }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[j * 16 + 2 * i + hi] = o[j][i] * inv;
#else
    __builtin_trap();
#endif
}

#endif  // FNX_HIP

}  // namespace fnx::gl::kernels
