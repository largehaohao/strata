// Muse-Glimmer-1.5-30B (+ DFlash-2) HIP (gfx1100 wave32) & CUDA kernels.
// Uses fnx::qdot.cuh (RDNA3 __builtin_amdgcn_sudot4 / CUDA __dp4a) for 13 quantized GGUF types.
// Features:
//   - float4-vectorized RMSNorm, fused residual+post_norm+next_norm, SwiGLU, Gate, Softcap
//   - BM=1/4/8/16 tiled quantized & dense GEMM (halves HBM weight traffic on 16-token DFlash-2 verify & prefill)
//   - Barrier-free wave32 Flash-Decoding + Split-KV GQA attention (FP16 KV & Hybrid Q8 full-layer KV)
//   - Single-pass exact local Top-16 + DFlash-2 dynamic conv & chain-15 selector
// Zero peer-to-peer GPU APIs.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../src/qdot.cuh"
#include "gl_config.hpp"

namespace fnx::gl::kernels {

struct DraftCand {
    float   score;
    int32_t id;
};

// The tree of a verify pass (VerifyPlan), passed to the kernels by value. identity: row r stands at r and sees all rows before it.
struct RowMap {
    bool     identity = true;
    int8_t   at[MAX_VERIFY_B]{};
    uint32_t path[MAX_VERIFY_B]{};
    __host__ __device__ int operator[](int row) const { return identity ? row : at[row]; }
    // Whether `row` sees row `r` of the pass itself.
    __host__ __device__ bool sees(int row, int r) const { return identity ? r <= row : r >= 0 && r < MAX_VERIFY_B && (path[row] >> r & 1u); }
};

constexpr int GQA_MAX_SPLITS   = 64;
constexpr int GQA_TARGET_WAVES = 768;   // waves per attention call that fill the card
constexpr int GQA_SPLIT_FLOATS = GQA_TARGET_WAVES * 16 * 130;

// cache_v layout: tiles of 16 keys, key-transposed inside the tile ([tile][kv head][dim][key & 15]), so the matrix attention
// reads V^T with contiguous loads. cache_k is plain [key][kv head][dim].
__device__ __forceinline__ size_t kv_v_index(int key, int n_kv, int kv_h, int dim) {
    return ((size_t) (key >> 4) * n_kv + kv_h) * 2048 + (size_t) dim * 16 + (key & 15);
}

// Wave32 warp reductions (fnx_hip.h maps __shfl_xor_sync to DPP on RDNA3)
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

// NaN-preserving FP16 finite saturation: prevents large intermediate activations (e.g. SwiGLU / col-split partial sums)
// from overflowing to +-Inf in FP16 and turning into NaN on subsequent RMSNorm / matmul, while keeping genuine NaNs intact.
__device__ __forceinline__ float clamp_f16(float x) {
    return (x > 65504.0f) ? 65504.0f : ((x < -65504.0f) ? -65504.0f : x);
}
__device__ __forceinline__ __half f32_to_half_sat(float x) {
    return __float2half(clamp_f16(x));
}
__device__ __forceinline__ __half2 floats2half2_sat(float a, float b) {
    return __floats2half2_rn(clamp_f16(a), clamp_f16(b));
}

// Optional fused DFlash-2 tap slice written directly from the residual update (all indices in float4 units).
struct TapSlice {
    float* dst      = nullptr;
    int    res_i0   = 0;
    int    res_i1   = 0;
    int    dst_off4 = 0;
};

// The next projection's input leaves its producer as FP32 (quantized dot products) or directly as FP16 (matrix kernels).
__device__ __forceinline__ void store4(float* p, size_t i4, const float4& v) { reinterpret_cast<float4*>(p)[i4] = v; }
__device__ __forceinline__ float4 load4(const float* p, size_t i4) { return reinterpret_cast<const float4*>(p)[i4]; }
__device__ __forceinline__ float4 load4(const __half* p, size_t i4) {
    const __half2* h = reinterpret_cast<const __half2*>(reinterpret_cast<const uint2*>(p) + i4);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store4(__half* p, size_t i4, const float4& v) {
    const __half2 h[2] = {floats2half2_sat(v.x, v.y), floats2half2_sat(v.z, v.w)};
    uint2 u;
    __builtin_memcpy(&u, h, 8);
    reinterpret_cast<uint2*>(p)[i4] = u;
}

// ---------------------------------------------------------------------------
// Vectorized Elementwise & Normalization Kernels
// ---------------------------------------------------------------------------

// Q8_0 token embeddings -> y = the rows through the target's weightless RMSNorm. Grid: rows, Block: 256
constexpr int Q8_0_ROW = N / 32 * 34;
__global__ void k_embed_q8_0(const uint8_t* __restrict__ rows, float* __restrict__ y, float eps) {
    static_assert(N / 32 <= 256);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool live = tid < N / 32;
    const uint8_t* b = rows + (size_t) blockIdx.x * Q8_0_ROW + (live ? tid : 0) * 34;
    const float d = fp16_to_f32((uint16_t) (b[0] | b[1] << 8));
    int8_t q[32];
    __builtin_memcpy(q, b + 2, 32);
    int sq = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) sq += (int) q[i] * q[i];
    const float sum = warp_sum(live ? d * d * (float) sq : 0.0f);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += s_w[i];
    if (!live) return;
    const float s = d * rsqrtf(tot / (float) N + eps);
    float* out = y + (size_t) blockIdx.x * N + tid * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) out[i] = s * (float) q[i];
}

// Note: y may alias x (in-place norm on df_ctx), so neither x nor y is marked __restrict__.
template <typename Out = float>
__global__ void k_rmsnorm(const float* x, const float* __restrict__ w,
                          Out* y, int n_embd, float eps) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    const float* xr = x + (size_t) row * n_embd;
    Out*         yr = y + (size_t) row * n_embd;

    float sq = 0.0f;
    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = xr4[i];
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const float v = xr[i];
            sq += v * v;
        }
    }
    sq = warp_sum(sq);
    __shared__ float s_w[32];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();
    const float inv = s_w[0];

    if ((n_embd & 3) == 0) {
        const int n4 = n_embd >> 2;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const float4* w4  = reinterpret_cast<const float4*>(w);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 xv = xr4[i];
            const float4 wv = w4[i];
            store4(yr, i, make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                      xv.z * inv * wv.z, xv.w * inv * wv.w));
        }
    } else {
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const float v = xr[i] * inv * w[i];
            if constexpr (std::is_same_v<Out, __half>) yr[i] = f32_to_half_sat(v);
            else                                       yr[i] = v;
        }
    }
}

// Writes RMSNorm(x) * w simultaneously as FP32 (for conv) and FP16 (for tiled matmul). n_embd is a multiple of 4.
__global__ void k_rmsnorm_dual(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, __half* __restrict__ y_f16,
                               int n_embd, float eps) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    const int n4   = n_embd >> 2;
    const size_t base = (size_t) row * n_embd;
    const float4* xr4 = reinterpret_cast<const float4*>(x + base);
    const float4* w4  = reinterpret_cast<const float4*>(w);
    float4*       yr4 = reinterpret_cast<float4*>(y + base);
    __half*       yh  = y_f16 + base;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = xr4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sq = warp_sum(sq);
    __shared__ float s_w[32];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();
    const float inv = s_w[0];
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 xv = xr4[i], wv = w4[i];
        const float4 u = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                     xv.z * inv * wv.z, xv.w * inv * wv.w);
        yr4[i] = u;
        store4(yh, i, u);
    }
}

// res += RMSNorm(branch, post_eps) * post_w, then out_norm = RMSNorm(res, next_eps) * next_w. n_embd is a multiple of 4.
// If tap.dst is set, also writes this card's DFlash-2 tap slice directly from registers.
template <typename Out, typename Branch>
__global__ void k_residual_post_rmsnorm(float* __restrict__ res,
                                        const Branch* __restrict__ branch,
                                        const float* __restrict__ post_w,
                                        const float* __restrict__ next_w,
                                        Out* __restrict__ out_norm,
                                        int n_embd, float post_eps, float next_eps,
                                        TapSlice tap = {}) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    const int n4   = n_embd >> 2;
    const size_t row = (size_t) blockIdx.x * n_embd;

    float4*       rr = reinterpret_cast<float4*>(res + row);
    const Branch* br = branch + row;
    const float4* pw = reinterpret_cast<const float4*>(post_w);
    const float4* xw = reinterpret_cast<const float4*>(next_w);
    float4*       tr = tap.dst ? reinterpret_cast<float4*>(tap.dst + (size_t) blockIdx.x * DF_TAP_CARD) : nullptr;

    __shared__ float s_sum[32];
    auto inv_rms = [&](float sq, float eps) {
        sq = warp_sum(sq);
        if (lane == 0) s_sum[warp] = sq;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < nw; ++w) tot += s_sum[w];
        __syncthreads();
        return rsqrtf(tot / (float) n_embd + eps);
    };

    float sq = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = load4(br, i);
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float binv = inv_rms(sq, post_eps);

    sq = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 r = rr[i], b = load4(br, i), p = pw[i];
        const float4 u = make_float4(r.x + b.x * binv * p.x, r.y + b.y * binv * p.y, r.z + b.z * binv * p.z, r.w + b.w * binv * p.w);
        rr[i] = u;
        if (tr && i >= tap.res_i0 && i < tap.res_i1) tr[tap.dst_off4 + (i - tap.res_i0)] = u;
        sq += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    }
    const float rinv = inv_rms(sq, next_eps);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 r = rr[i], n = xw[i];
        store4(out_norm + row, i, make_float4(r.x * rinv * n.x, r.y * rinv * n.y, r.z * rinv * n.z, r.w * rinv * n.w));
    }
}

__global__ void k_add(float* __restrict__ a, const float* __restrict__ b, int total) {
    const int n4 = total >> 2;
    const int i  = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4*       a4 = reinterpret_cast<float4*>(a);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        const float4 av = a4[i];
        const float4 bv = b4[i];
        a4[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    } else {
        const int tail = (n4 << 2) + (i - n4);
        if (tail < total) a[tail] += b[tail];
    }
}

// out = attn * sigmoid(gate). total is a multiple of 4.
template <typename Out>
__global__ void k_attn_gate(const float* __restrict__ attn, const float* __restrict__ gate, Out* out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total >> 2) return;
    const float4 a = reinterpret_cast<const float4*>(attn)[i];
    const float4 g = reinterpret_cast<const float4*>(gate)[i];
    store4(out, i, make_float4(a.x / (1.0f + expf(-g.x)), a.y / (1.0f + expf(-g.y)),
                               a.z / (1.0f + expf(-g.z)), a.w / (1.0f + expf(-g.w))));
}

// out = silu(gate) * up. total is a multiple of 4.
template <typename Out>
__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up, Out* out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total >> 2) return;
    const float4 g = reinterpret_cast<const float4*>(gate)[i];
    const float4 u = reinterpret_cast<const float4*>(up)[i];
    store4(out, i, make_float4(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y,
                               g.z / (1.0f + expf(-g.z)) * u.z, g.w / (1.0f + expf(-g.w)) * u.w));
}

__global__ void k_softcap_scale(float* __restrict__ logits, int total, float scale, float softcap) {
    const int n4 = total >> 2;
    const int i  = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4* l4 = reinterpret_cast<float4*>(logits);
        float4  v  = l4[i];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        if (softcap > 0.0f) {
            const float inv_sc = 1.0f / softcap;
            v.x = softcap * tanhf(v.x * inv_sc);
            v.y = softcap * tanhf(v.y * inv_sc);
            v.z = softcap * tanhf(v.z * inv_sc);
            v.w = softcap * tanhf(v.w * inv_sc);
        }
        l4[i] = v;
    } else {
        const int tail = (n4 << 2) + (i - n4);
        if (tail < total) {
            float v = logits[tail] * scale;
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            logits[tail] = v;
        }
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
    const int n2 = total >> 1;
    const int i  = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) {
        const float2 v = reinterpret_cast<const float2*>(src)[i];
        reinterpret_cast<__half2*>(dst)[i] = floats2half2_sat(v.x, v.y);
    } else {
        const int tail = (n2 << 1) + (i - n2);
        if (tail < total) dst[tail] = f32_to_half_sat(src[tail]);
    }
}

__global__ void k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int total) {
    const int n2 = total >> 1;
    const int i  = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) {
        const __half2 h = reinterpret_cast<const __half2*>(src)[i];
        reinterpret_cast<float2*>(dst)[i] = __half22float2(h);
    } else {
        const int tail = (n2 << 1) + (i - n2);
        if (tail < total) dst[tail] = __half2float(src[tail]);
    }
}

__global__ void k_fill_mask_rows(float* __restrict__ df_x, const float* __restrict__ mask_emb,
                                 int M, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    const float v = mask_emb[c];
    for (int r = 1; r < M; ++r) {
        df_x[(size_t) r * H + c] = v;
    }
}

// ---------------------------------------------------------------------------
// Q8_1 Activation Quantization + Quantized GEMM (13 qdot types + BF16 / F16 / F32)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int8_t quant_i8_clamped(float x, float d) {
    if (!(d > 0.0f)) return 0;
    const int q = (int) roundf(x / d);
    return (int8_t) (q > 127 ? 127 : (q < -127 ? -127 : q));
}

__global__ void k_quantize_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ q,
                                int rows, int cols) {
    const int nb = cols >> 5;
    const int g_blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g_blk >= rows * nb) return;
    const int lane = threadIdx.x & 31;
    const int row  = g_blk / nb;
    const int b    = g_blk - row * nb;

    const float xi = x[(size_t) row * cols + b * 32 + lane];
    const float amax = warp_max(fabsf(xi));
    const float sum  = warp_sum(xi);
    const float d    = amax / 127.0f;
    const int8_t qv  = quant_i8_clamped(xi, d);
    block_q8_1& out  = q[(size_t) row * nb + b];
    out.qs[lane]     = qv;
    if (lane == 0) out.ds = make_half2(f32_to_half_sat(d), f32_to_half_sat(sum));
}

// Strided Q8_1 quantization: quantizes [rows, cols] from src (stride `src_stride`, offset `col_offset`)
__global__ void k_quantize_q8_1_strided(const float* __restrict__ x, block_q8_1* __restrict__ q,
                                        int rows, int cols, int src_stride, int col_offset) {
    const int nb = cols >> 5;
    const int g_blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g_blk >= rows * nb) return;
    const int lane = threadIdx.x & 31;
    const int row  = g_blk / nb;
    const int b    = g_blk - row * nb;

    const float xi = x[(size_t) row * src_stride + col_offset + b * 32 + lane];
    const float amax = warp_max(fabsf(xi));
    const float sum  = warp_sum(xi);
    const float d    = amax / 127.0f;
    const int8_t qv  = quant_i8_clamped(xi, d);
    block_q8_1& out  = q[(size_t) row * nb + b];
    out.qs[lane]     = qv;
    if (lane == 0) out.ds = make_half2(f32_to_half_sat(d), f32_to_half_sat(sum));
}

template <fnx::GgmlType type>
__device__ __forceinline__ float gl_vdot(const void* v, const block_q8_1* y, int kbx, int iqs) {
    if constexpr (type == fnx::T_Q4_0)         return fnx::vec_dot_q4_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q5_0)    return fnx::vec_dot_q5_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q5_1)    return fnx::vec_dot_q5_1_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q8_0)    return fnx::vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q4_K)    return fnx::vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q5_K)    return fnx::vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q6_K)    return fnx::vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_IQ2_XXS) return fnx::vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_IQ2_S)   return fnx::vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_IQ3_XXS) return fnx::vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_IQ3_S)   return fnx::vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_IQ4_NL)  return fnx::vec_dot_iq4_nl_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_IQ4_XS)  return fnx::vec_dot_iq4_xs_q8_1(v, y, kbx, iqs);
    else return 0.0f;
}

template <fnx::GgmlType type>
constexpr int gl_vdr() {
    if constexpr (type == fnx::T_Q4_0)         return fnx::VDR_Q4_0;
    else if constexpr (type == fnx::T_Q5_0)    return fnx::VDR_Q5_0;
    else if constexpr (type == fnx::T_Q5_1)    return fnx::VDR_Q5_1;
    else if constexpr (type == fnx::T_Q8_0)    return fnx::VDR_Q8_0;
    else if constexpr (type == fnx::T_Q4_K)    return fnx::VDR_Q4_K;
    else if constexpr (type == fnx::T_Q5_K)    return fnx::VDR_Q5_K;
    else if constexpr (type == fnx::T_Q6_K)    return fnx::VDR_Q6_K;
    else if constexpr (type == fnx::T_IQ2_XXS) return fnx::VDR_IQ2_XXS;
    else if constexpr (type == fnx::T_IQ2_S)   return fnx::VDR_IQ2_S;
    else if constexpr (type == fnx::T_IQ3_XXS) return fnx::VDR_IQ3_XXS;
    else if constexpr (type == fnx::T_IQ3_S)   return fnx::VDR_IQ3_S;
    else if constexpr (type == fnx::T_IQ4_NL)  return fnx::VDR_IQ4_NL;
    else if constexpr (type == fnx::T_IQ4_XS)  return fnx::VDR_IQ4_XS;
    else return 1;
}

// Batched quantized matmul: out[b, row] = dot(W[row, :], X[b, :]), for b in [0, B_tile)
// One wave32 (32 threads) computes 1 output row across up to BM tokens simultaneously.
template <fnx::GgmlType type, int BM>
__global__ void __launch_bounds__(128) k_gemm_qdot(const uint8_t* __restrict__ w,
                                                   size_t row_bytes,
                                                   const block_q8_1* __restrict__ y,
                                                   int y_stride_blk,
                                                   float* __restrict__ out,
                                                   int n_out, int n_in, int B) {
    constexpr int qk        = fnx::qtraits<type>::qk;
    constexpr int qi        = fnx::qtraits<type>::qi;
    constexpr int vdr       = gl_vdr<type>();
    constexpr int per_block = qi / vdr;
    constexpr int bpi       = 32 / per_block;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const int b0 = blockIdx.y * BM;
    const int b_cnt = min(BM, B - b0);
    if (b_cnt <= 0) return;

    const uint8_t* wr = w + (size_t) row * row_bytes;
    const int bpr = n_in / qk;
    const int kqs = vdr * (lane % per_block);

    float acc[BM];
#pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    if (b_cnt == BM) {
        for (int kbx = lane / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int t = 0; t < BM; ++t) {
                acc[t] += gl_vdot<type>(wr, y + (size_t) (b0 + t) * y_stride_blk + kby, kbx, kqs);
            }
        }
    } else {
        for (int kbx = lane / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int t = 0; t < BM; ++t) {
                if (t < b_cnt) {
                    acc[t] += gl_vdot<type>(wr, y + (size_t) (b0 + t) * y_stride_blk + kby, kbx, kqs);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (t < b_cnt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) out[(size_t) (b0 + t) * n_out + row] = s;
        }
    }
}

// BF16 / F16 / F32 matmul (used for DFlash-2 conv_proj, selector_hidden, or non-quantized weights)
template <int KIND, int BM>
__global__ void __launch_bounds__(128) k_gemm_dense(const void* __restrict__ w,
                                                    const float* __restrict__ x,
                                                    float* __restrict__ out,
                                                    int n_out, int n_in, int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const int b0    = blockIdx.y * BM;
    const int b_cnt = min(BM, B - b0);
    if (b_cnt <= 0) return;

    float acc[BM];
#pragma unroll
    for (int t = 0; t < BM; ++t) acc[t] = 0.0f;

    for (int k = lane; k < n_in; k += 32) {
        float wv = 0.0f;
        const size_t wi = (size_t) row * n_in + k;
        if constexpr (KIND == 30) { // BF16
            wv = bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[wi]);
        } else if constexpr (KIND == 1) { // F16
            wv = __half2float(reinterpret_cast<const __half*>(w)[wi]);
        } else { // F32
            wv = reinterpret_cast<const float*>(w)[wi];
        }
#pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < b_cnt) {
                acc[t] += wv * x[(size_t) (b0 + t) * n_in + k];
            }
        }
    }

#pragma unroll
    for (int t = 0; t < BM; ++t) {
        if (t < b_cnt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) out[(size_t) (b0 + t) * n_out + row] = s;
        }
    }
}

inline void launch_gemm(const void* w_ptr, uint32_t ggml_type,
                        const float* x_f32, const block_q8_1* x_q8,
                        float* out, int n_out, int n_in, int B, cudaStream_t s) {
    auto dispatch_q = [&](auto tag) {
        constexpr fnx::GgmlType T = decltype(tag)::value;
        const size_t rb = (size_t) (n_in / fnx::qtraits<T>::qk) * fnx::qtraits<T>::bs;
        const int y_stride = n_in >> 5;
        const int gx = (n_out + 3) >> 2;
        if (B == 1) {
            k_gemm_qdot<T, 1><<<dim3(gx, 1), 128, 0, s>>>(
                reinterpret_cast<const uint8_t*>(w_ptr), rb, x_q8, y_stride, out, n_out, n_in, B);
        } else if (B <= 4) {
            k_gemm_qdot<T, 4><<<dim3(gx, 1), 128, 0, s>>>(
                reinterpret_cast<const uint8_t*>(w_ptr), rb, x_q8, y_stride, out, n_out, n_in, B);
        } else if (B < 16) {
            const int gy = (B + 7) >> 3;
            k_gemm_qdot<T, 8><<<dim3(gx, gy), 128, 0, s>>>(
                reinterpret_cast<const uint8_t*>(w_ptr), rb, x_q8, y_stride, out, n_out, n_in, B);
        } else {
            // BM=16: halves HBM weight traffic during 16-token DFlash-2 verify and 128-token prefill
            const int gy = (B + 15) >> 4;
            k_gemm_qdot<T, 16><<<dim3(gx, gy), 128, 0, s>>>(
                reinterpret_cast<const uint8_t*>(w_ptr), rb, x_q8, y_stride, out, n_out, n_in, B);
        }
    };

    switch (ggml_type) {
        case fnx::T_Q4_0:    dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q4_0>{});    return;
        case fnx::T_Q5_0:    dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q5_0>{});    return;
        case fnx::T_Q5_1:    dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q5_1>{});    return;
        case fnx::T_Q8_0:    dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q8_0>{});    return;
        case fnx::T_Q4_K:    dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q4_K>{});    return;
        case fnx::T_Q5_K:    dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q5_K>{});    return;
        case fnx::T_Q6_K:    dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q6_K>{});    return;
        case fnx::T_IQ2_XXS: dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_IQ2_XXS>{}); return;
        case fnx::T_IQ2_S:   dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_IQ2_S>{});   return;
        case fnx::T_IQ3_XXS: dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_IQ3_XXS>{}); return;
        case fnx::T_IQ3_S:   dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_IQ3_S>{});   return;
        case fnx::T_IQ4_NL:  dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_IQ4_NL>{});  return;
        case fnx::T_IQ4_XS:  dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_IQ4_XS>{});  return;
        case fnx::T_BF16: {
            const int gx = (n_out + 3) >> 2;
            if (B == 1)      k_gemm_dense<30, 1><<<dim3(gx, 1), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            else if (B < 16) k_gemm_dense<30, 8><<<dim3(gx, (B + 7) >> 3), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            else             k_gemm_dense<30, 16><<<dim3(gx, (B + 15) >> 4), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            return;
        }
        case fnx::T_F16: {
            const int gx = (n_out + 3) >> 2;
            if (B == 1)      k_gemm_dense<1, 1><<<dim3(gx, 1), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            else if (B < 16) k_gemm_dense<1, 8><<<dim3(gx, (B + 7) >> 3), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            else             k_gemm_dense<1, 16><<<dim3(gx, (B + 15) >> 4), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            return;
        }
        case fnx::T_F32: {
            const int gx = (n_out + 3) >> 2;
            if (B == 1)      k_gemm_dense<0, 1><<<dim3(gx, 1), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            else if (B < 16) k_gemm_dense<0, 8><<<dim3(gx, (B + 7) >> 3), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            else             k_gemm_dense<0, 16><<<dim3(gx, (B + 15) >> 4), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
            return;
        }
        default:
            throw std::runtime_error("gl_kernels: unsupported matrix ggml_type=" + std::to_string(ggml_type));
    }
}

// ---------------------------------------------------------------------------
// QK-Norm + RoPE (Interleaved for Target Sliding, NoPE for Target Full, NeoX for DFlash-2)
// + KV Write (FP16 or Q8 per-32-elem block for full-attention layers)
// ---------------------------------------------------------------------------

__global__ void k_qk_norm_rope_kv(float* __restrict__ q,
                                  const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  const float* __restrict__ q_norm,
                                  const float* __restrict__ k_norm,
                                  __half* __restrict__ cache_k,
                                  __half* __restrict__ cache_v,
                                  int pos0, int slot0,
                                  int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base,
                                  bool use_rope, bool interleaved_rope, RowMap map) {
    const int h      = blockIdx.x;
    const int row    = blockIdx.y;
    const int tid    = threadIdx.x; // 0 .. head_dim/2 - 1 (64 threads for HD=128)
    const bool is_q  = (q != nullptr && h < n_head);
    const int kv_h   = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0     = interleaved_rope ? (2 * tid) : tid;
    const int i1     = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        const float* qr = q + ((size_t) row * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + ((size_t) row * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    // RMSNorm across head_dim (64 threads = 2 wave32 warps)
    float sq = x0 * x0 + x1 * x1;
    sq = warp_sum(sq);
    __shared__ float s_w[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) / (float) head_dim + eps);

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float freq  = exp2f((-2.0f * log2f(rope_base) / (float) head_dim) * (float) tid);
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        // CUDA builds enable --use_fast_math, which lowers sinf/cosf to low-range __sinf/__cosf;
        // wrap theta into [-pi, pi] in double so 262K positions stay phase-accurate.
        const double turns = (double) (pos0 + map[row]) * ((double) freq * 0.15915494309189533577);
        const float  theta = (float) ((turns - floor(turns)) * 6.2831853071795864769);
#else
        const float theta = (float) (pos0 + map[row]) * freq;
#endif
        const float cs    = cosf(theta);
        const float sn    = sinf(theta);
        const float r0    = x0 * cs - x1 * sn;
        const float r1    = x0 * sn + x1 * cs;
        x0 = r0;
        x1 = r1;
    }

    if (is_q) {
        float* qr = q + ((size_t) row * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        const int slot = slot0 + row;
        __half* ck = cache_k + ((size_t) slot * n_kv + kv_h) * head_dim;
        const float* vr = v + ((size_t) row * n_kv + kv_h) * head_dim;
        ck[i0] = f32_to_half_sat(x0);
        ck[i1] = f32_to_half_sat(x1);
        cache_v[kv_v_index(slot, n_kv, kv_h, i0)] = f32_to_half_sat(vr[i0]);
        cache_v[kv_v_index(slot, n_kv, kv_h, i1)] = f32_to_half_sat(vr[i1]);
    }
}

// Hybrid Q8 KV writer for NoPE full-attention layers (head_dim == 128):
// Quantizes K (after K-Norm) and V into 4 blocks of 32 int8_t + 4 fp16 scales per head.
// cache_v_q8 is stored in 16-key transposed tile layout (kv_v_index) so WMMA Q8 attention reads contiguous V^T tiles.
// Grid: (n_head + n_kv, B), Block: 128 (4 wave32 warps, 1 warp = 32 elements = 1 Q8 block).
__global__ void k_qk_norm_nope_kv_q8(float* __restrict__ q,
                                     const float* __restrict__ k,
                                     const float* __restrict__ v,
                                     const float* __restrict__ q_norm,
                                     const float* __restrict__ k_norm,
                                     int8_t* __restrict__ cache_k_q8,
                                     __half* __restrict__ cache_k_s,
                                     int8_t* __restrict__ cache_v_q8,
                                     __half* __restrict__ cache_v_s,
                                     int pos0,
                                     int n_head, int n_kv, float eps) {
    const int h    = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..3 (4 Q8 sub-blocks of 32 elems each)
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h  = (q != nullptr) ? (h - n_head) : h;

    float x = is_q ? q[((size_t) row * n_head + h) * 128 + tid]
                   : k[((size_t) row * n_kv + kv_h) * 128 + tid];

    float sq = warp_sum(x * x);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    x = x * inv * (is_q ? q_norm[tid] : k_norm[tid]);

    if (is_q) {
        q[((size_t) row * n_head + h) * 128 + tid] = x;
        return;
    }

    const int    slot = pos0 + row;
    const size_t base = (size_t) slot * n_kv + kv_h;
    // Quantize K (32 elems per warp)
    const float k_amax = warp_max(fabsf(x));
    const float k_d    = k_amax / 127.0f;
    cache_k_q8[base * 128 + tid] = quant_i8_clamped(x, k_d);
    if (lane == 0) cache_k_s[base * 4 + warp] = f32_to_half_sat(k_d);

    // Quantize V (32 elems per warp) in key-transposed 16-key tile layout
    const float vv     = v[((size_t) row * n_kv + kv_h) * 128 + tid];
    const float v_amax = warp_max(fabsf(vv));
    const float v_d    = v_amax / 127.0f;
    cache_v_q8[kv_v_index(slot, n_kv, kv_h, tid)] = quant_i8_clamped(vv, v_d);
    if (lane == 0) cache_v_s[base * 4 + warp] = f32_to_half_sat(v_d);
}

// ---------------------------------------------------------------------------
// Barrier-Free Wave32 Flash-Decoding + Split-KV GQA Attention (FP16 & Hybrid Q8)
// ---------------------------------------------------------------------------

// Single-wave32 (32 threads, 4 elements/thread = HD 128) barrier-free GQA attention (FP16 KV).
// Supports both single-split (writes directly to `out`) and Split-KV (`n_splits > 1`, writes
// partial `(acc[128], m, l)` to `split_buf` for `k_gqa_split_reduce`).
// Grid: (n_head, B, n_splits), Block: 32
__global__ void __launch_bounds__(32)
k_gqa_attention_fp16_w32(const float* __restrict__ q,
                         const __half* __restrict__ cache_k,
                         const __half* __restrict__ cache_v,
                         float* __restrict__ out,
                         float* __restrict__ split_buf,
                         int pos0, int kv_total_len,
                         int n_head, int n_kv,
                         int sw_win,
                         bool causal, float scale, int n_splits) {
    const int h     = blockIdx.x;
    const int row   = blockIdx.y;
    const int split = blockIdx.z;
    const int lane  = threadIdx.x; // 0..31 (each lane owns 4 contiguous dims: lane*4 .. lane*4+3)
    const int kv_h  = h / (n_head / n_kv);

    const int q_pos   = pos0 + row;
    const int k_end   = causal ? (q_pos + 1) : kv_total_len;
    const int k_start = sw_win > 0 ? max(0, q_pos + 1 - sw_win) : 0;
    const int k_len   = k_end - k_start;

    const int chunk = (k_len + n_splits - 1) / n_splits;
    const int p0    = k_start + split * chunk;
    const int p1    = min(k_end, p0 + chunk);

    const float4 qv = reinterpret_cast<const float4*>(q + ((size_t) row * n_head + h) * 128)[lane];

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int p = p0; p < p1; ++p) {
        const size_t kv_off = ((size_t) p * n_kv + kv_h) * 128;
        const uint2 k_raw = reinterpret_cast<const uint2*>(cache_k + kv_off)[lane];
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&k_raw.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&k_raw.y);
        const float2  kf0 = __half22float2(kh0);
        const float2  kf1 = __half22float2(kh1);

        float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
        const float score = warp_sum(dot) * scale;

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float pr    = expf(score - m_new);
        m = m_new;
        l = l * alpha + pr;

        const __half* vp = cache_v + kv_v_index(p, n_kv, kv_h, lane * 4);
        a0 = a0 * alpha + pr * __half2float(vp[0]);
        a1 = a1 * alpha + pr * __half2float(vp[16]);
        a2 = a2 * alpha + pr * __half2float(vp[32]);
        a3 = a3 * alpha + pr * __half2float(vp[48]);
    }

    if (n_splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float4* orow4 = reinterpret_cast<float4*>(out + ((size_t) row * n_head + h) * 128);
        orow4[lane] = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
    } else {
        // Layout: [row, h, split, 130] -> 128 acc floats + m + l
        float* dst = split_buf + (((size_t) row * n_head + h) * n_splits + split) * 130;
        reinterpret_cast<float4*>(dst)[lane] = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            dst[128] = m;
            dst[129] = l;
        }
    }
}

// Single-wave32 barrier-free GQA attention for Hybrid Q8 Full-Attention KV.
// Each lane loads 4 int8_t (1 uint32_t) + 1 fp16 scale (lane >> 3 in 0..3).
// Grid: (n_head, B, n_splits), Block: 32
__global__ void __launch_bounds__(32)
k_gqa_attention_q8_w32(const float* __restrict__ q,
                       const int8_t* __restrict__ cache_k_q8,
                       const __half* __restrict__ cache_k_s,
                       const int8_t* __restrict__ cache_v_q8,
                       const __half* __restrict__ cache_v_s,
                       float* __restrict__ out,
                       float* __restrict__ split_buf,
                       int pos0, int kv_total_len,
                       int n_head, int n_kv,
                       bool causal, float scale, int n_splits) {
    const int h     = blockIdx.x;
    const int row   = blockIdx.y;
    const int split = blockIdx.z;
    const int lane  = threadIdx.x; // 0..31
    const int sb    = lane >> 3;   // 0..3 (which of the 4 Q8 sub-blocks of 32 dims)
    const int kv_h  = h / (n_head / n_kv);

    const int q_pos = pos0 + row;
    const int k_end = causal ? (q_pos + 1) : kv_total_len;
    const int chunk = (k_end + n_splits - 1) / n_splits;
    const int p0    = split * chunk;
    const int p1    = min(k_end, p0 + chunk);

    const float4 qv = reinterpret_cast<const float4*>(q + ((size_t) row * n_head + h) * 128)[lane];

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int p = p0; p < p1; ++p) {
        const size_t base = (size_t) p * n_kv + kv_h;
        const uint32_t k_pk = reinterpret_cast<const uint32_t*>(cache_k_q8 + base * 128)[lane];
        const float    ks   = __half2float(cache_k_s[base * 4 + sb]);
        const float k0 = (float) static_cast<int8_t>(k_pk & 0xFFu);
        const float k1 = (float) static_cast<int8_t>((k_pk >> 8) & 0xFFu);
        const float k2 = (float) static_cast<int8_t>((k_pk >> 16) & 0xFFu);
        const float k3 = (float) static_cast<int8_t>((k_pk >> 24) & 0xFFu);

        float dot = (qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3) * ks;
        const float score = warp_sum(dot) * scale;

        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float pr    = expf(score - m_new);
        m = m_new;
        l = l * alpha + pr;

        const int8_t* vp = cache_v_q8 + kv_v_index(p, n_kv, kv_h, lane * 4);
        const float   vs = pr * __half2float(cache_v_s[base * 4 + sb]);
        a0 = a0 * alpha + vs * (float) vp[0];
        a1 = a1 * alpha + vs * (float) vp[16];
        a2 = a2 * alpha + vs * (float) vp[32];
        a3 = a3 * alpha + vs * (float) vp[48];
    }

    if (n_splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float4* orow4 = reinterpret_cast<float4*>(out + ((size_t) row * n_head + h) * 128);
        orow4[lane] = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
    } else {
        float* dst = split_buf + (((size_t) row * n_head + h) * n_splits + split) * 130;
        reinterpret_cast<float4*>(dst)[lane] = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            dst[128] = m;
            dst[129] = l;
        }
    }
}

// Numerically exact Split-KV online-softmax reducer, times sigmoid(gate) if there is a gate: Grid(n_head, B), Block(128)
template <typename Out>
__global__ void __launch_bounds__(128)
k_gqa_split_reduce(const float* __restrict__ split_buf,
                   Out* __restrict__ out,
                   int n_head, int n_splits, const float* __restrict__ gate) {
    const int h   = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..127

    const float* base = split_buf + ((size_t) row * n_head + h) * n_splits * 130;

    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = base[s * 130 + 129];
        if (ls > 0.0f) {
            const float ms = base[s * 130 + 128];
            if (ms > m_max) m_max = ms;
        }
    }

    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = base[s * 130 + 129];
        if (ls > 0.0f) {
            const float w = expf(base[s * 130 + 128] - m_max);
            l_sum += ls * w;
            acc   += base[s * 130 + tid] * w;
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const size_t at = ((size_t) row * n_head + h) * 128 + tid;
    float y = acc * inv_l;
    if (gate) y /= 1.0f + expf(-gate[at]);
    if constexpr (std::is_same_v<Out, float>) out[at] = y;
    else                                      out[at] = f32_to_half_sat(y);
}

// Splits of the key range so that a small batch still fills the card. rows_per_wave: 16 (matrix attention) or 1.
inline int choose_gqa_splits(int kv_len, int T, int n_head, int rows_per_wave) {
    const int waves = n_head * ((T + rows_per_wave - 1) / rows_per_wave);
    const int sp = std::min({GQA_TARGET_WAVES / waves, kv_len / 64, GQA_MAX_SPLITS});
    return std::max(sp, 1);
}

// ---------------------------------------------------------------------------
// DFlash-2 Kernels: Dynamic Conv, Single-Pass Local Top-16, Selector Chain-15
// ---------------------------------------------------------------------------

template <typename Out>
__global__ void k_dflash_conv(const float* __restrict__ x,
                              const float* __restrict__ delta,
                              const float* __restrict__ base,
                              Out* __restrict__ y,
                              int rows, int H, int side) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= rows || c >= H) return;
    const size_t i  = (size_t) b * H + c;
    const float* d  = delta + (size_t) b * DF_CONV_PROJ + side * 832 + (c >> 4);
    const float* bk = base + side * 2 * H + c;
    const float a = (bk[0] + d[0]) * x[i];
    const float p = (b == 0) ? 0.0f : ((bk[H] + d[416]) * x[i - H]);
    if constexpr (std::is_same_v<Out, __half>) y[i] = f32_to_half_sat(a + p);
    else                                        y[i] = a + p;
}

// The SAMPLE_TOPK best of this card's logits per row, best first, for the CPU to sample from. Each thread takes the maximum of its part
// of the row; the 64th best of these 256 bounds the row's 64th best from below, and few logits reach it. A row where more than CAP do
// gets id -1 in its first place: the CPU then reads the row itself. Grid: rows, Block: 256
__global__ void __launch_bounds__(256) k_sample_candidates(const float* __restrict__ logits, DraftCand* __restrict__ out, int vocab_card, int vocab_offset) {
    static_assert(SAMPLE_TOPK <= 256 && VOCAB_CARD % 4 == 0);
    constexpr int CAP = 1024;
    __shared__ float     s_part[256];
    __shared__ float     s_bound;
    __shared__ int32_t   s_n;
    __shared__ DraftCand s_cand[CAP];
    const int row = blockIdx.x, tid = threadIdx.x, n4 = vocab_card / 4;
    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t) row * vocab_card);
    const auto best_of = [](const float4& v) { return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); };
    float top = -1e30f;
    for (int i = tid; i < n4; i += 256) top = fmaxf(top, best_of(l4[i]));
    s_part[tid] = top;
    if (tid == 0) s_n = 0;
    __syncthreads();
    int place = 0;
    for (int j = 0; j < 256; ++j) place += s_part[j] > top || (s_part[j] == top && j < tid);
    if (place == SAMPLE_TOPK - 1) s_bound = top;
    __syncthreads();
    const float bound = s_bound;
    for (int i = tid; i < n4; i += 256) {
        const float4 v = l4[i];
        if (!(best_of(v) >= bound)) continue;
        const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(f[j] >= bound)) continue;
            const int at = atomicAdd(&s_n, 1);
            if (at < CAP) s_cand[at] = DraftCand{f[j], 4 * i + j};
        }
    }
    __syncthreads();
    const int n = s_n;
    if (n < SAMPLE_TOPK || n > CAP) {
        if (tid == 0) out[row * SAMPLE_TOPK].id = -1;
        return;
    }
    for (int i = tid; i < n; i += 256) {
        const DraftCand me = s_cand[i];
        int rank = 0;
        for (int j = 0; j < n && rank < SAMPLE_TOPK; ++j) {
            const DraftCand o = s_cand[j];
            rank += o.score > me.score || (o.score == me.score && o.id < me.id);
        }
        if (rank < SAMPLE_TOPK) out[row * SAMPLE_TOPK + rank] = DraftCand{me.score, vocab_offset + me.id};
    }
}

// Adds the noise of position pos + row to the logits. ids: the tokens of a card's `width` logits; none: they follow `offset`.
// Grid: width / 256 x rows, Block: 256
__global__ void k_add_noise(float* __restrict__ logits, const int32_t* __restrict__ ids, TokenNoise noise, size_t pos, float weight, int width, int offset) {
    const int row = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i < width) logits[(size_t) row * width + i] += weight * TokenNoise::behind(noise.at(pos + row), ids ? ids[i] : offset + i);
}

// Exact per-card local Top-16 over [vocab_card] logits for each draft row, best first, equal scores by id.
// The smallest of the maxima of 16 disjoint parts of the row bounds the 16th best from below. Few logits reach it: a second
// pass collects those, and each one's rank among them is its place in the result. When too many reach it (equal logits), every
// thread scans vocab_card ONCE, maintaining an exact sorted top-16 in registers
// (99.98% of elements rejected by a single `v <= tv[15]` compare), then merges across
// the block in shared memory without touching HBM again (16x less HBM traffic).
// Grid: (rows), Block: (256)
__global__ void __launch_bounds__(256)
k_topk16_local(const float* __restrict__ logits,
               DraftCand* __restrict__ out_cands,
               int vocab_card, int vocab_offset) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + (size_t) row * vocab_card;

    constexpr int CAP = 512;
    __shared__ float     s_part[16];
    __shared__ int32_t   s_n;
    __shared__ DraftCand s_cand[CAP];
    if (vocab_card >= 256) {
        const float4* l4 = reinterpret_cast<const float4*>(lr);
        const int     n4 = vocab_card / 4;
        float top = -1e30f;
        for (int i = tid; i < n4; i += 256) {
            const float4 v = l4[i];
            top = fmaxf(top, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off));
        if ((tid & 15) == 0) s_part[tid >> 4] = top;
        if (tid == 0) s_n = 0;
        __syncthreads();
        float bound = s_part[0];
#pragma unroll
        for (int j = 1; j < 16; ++j) bound = fminf(bound, s_part[j]);
        const auto collect = [&](float v, int id) {
            if (!(v >= bound)) return;
            const int at = atomicAdd(&s_n, 1);
            if (at < CAP) s_cand[at] = DraftCand{v, id};
        };
        for (int i = tid; i < n4; i += 256) {
            const float4 v = l4[i];
            if (fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) < bound) continue;
            collect(v.x, 4 * i);
            collect(v.y, 4 * i + 1);
            collect(v.z, 4 * i + 2);
            collect(v.w, 4 * i + 3);
        }
        if (4 * n4 + tid < vocab_card) collect(lr[4 * n4 + tid], 4 * n4 + tid);
        __syncthreads();
        const int n = s_n;
        if (n >= 16 && n <= CAP) {
            for (int i = tid; i < n; i += 256) {
                const DraftCand me = s_cand[i];
                int rank = 0;
                for (int j = 0; j < n && rank < 16; ++j) {
                    const DraftCand o = s_cand[j];
                    rank += o.score > me.score || (o.score == me.score && o.id < me.id);
                }
                if (rank < 16) out_cands[row * 16 + rank] = DraftCand{me.score, vocab_offset + me.id};
            }
            return;
        }
    }

    float   tv[16];
    int32_t ti[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        tv[k] = -1e30f;
        ti[k] = -1;
    }

    // Single pass over HBM logits
    for (int i = tid; i < vocab_card; i += blockDim.x) {
        const float v = lr[i];
        if (v > tv[15]) {
            int pos = 15;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }

    // Exact block-level merge of the 256 per-thread sorted top-16 lists (0 HBM reads)
    int ptr = 0;
    __shared__ DraftCand s_w[8];
    __shared__ DraftCand s_res[16];
    __shared__ int32_t   s_win_tid;

    for (int k = 0; k < 16; ++k) {
        float   best_v = (ptr < 16) ? tv[ptr] : -1e30f;
        int32_t best_i = (ptr < 16) ? ti[ptr] : -1;
        int32_t best_t = tid;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            const int32_t ot = __shfl_xor_sync(0xffffffffu, best_t, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov;
                best_i = oi;
                best_t = ot;
            }
        }
        __shared__ int32_t s_wt[8];
        if (lane == 0) {
            s_w[warp]  = DraftCand{best_v, best_i};
            s_wt[warp] = best_t;
        }
        __syncthreads();
        if (tid == 0) {
            DraftCand w = s_w[0];
            int32_t  wt = s_wt[0];
            for (int j = 1; j < 8; ++j) {
                if (s_w[j].score > w.score ||
                    (s_w[j].score == w.score && s_w[j].id >= 0 && (w.id < 0 || s_w[j].id < w.id))) {
                    w  = s_w[j];
                    wt = s_wt[j];
                }
            }
            s_win_tid = wt;
            s_res[k]  = DraftCand{w.score, (w.id >= 0) ? (vocab_offset + w.id) : -1};
        }
        __syncthreads();
        if (tid == s_win_tid && ptr < 16) ++ptr;
    }

    if (tid < 16) {
        out_cands[row * 16 + tid] = s_res[tid];
    }
}

// DraftTable::score. BF16 codebooks as uint16_t (portable across HIP and CUDA).
// Caches pred_cb[s_prev[i]] in LDS (16x fewer HBM reads) and stages scores in LDS for coalesced float4 PCIe writes.
// Grid: DF_DRAFT_K, Block: 512, a wave per candidate.
__global__ void k_dflash_pairs(const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, const DraftCand* __restrict__ cand,
                               const float* __restrict__ gate, float* __restrict__ score, int32_t anchor) {
    constexpr int PER = DF_SEL_RANK / 32;
    const int r = blockIdx.x, j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ int32_t   s_prev[DF_SEL_TOPK];
    __shared__ DraftCand s_cand[DF_SEL_TOPK];
    __shared__ uint16_t  s_pred[DF_SEL_RANK];
    __shared__ float     s_out[DF_SEL_TOPK][DF_SEL_TOPK];
    if (threadIdx.x < DF_SEL_TOPK) {
        s_cand[threadIdx.x] = cand[r * DF_SEL_TOPK + threadIdx.x];
        s_prev[threadIdx.x] = r ? cand[(r - 1) * DF_SEL_TOPK + threadIdx.x].id : anchor;
    }
    __syncthreads();
    const DraftCand succ = s_cand[j];
    const bool ok = succ.id >= 0 && succ.id < VOCAB && !isnan(succ.score);
    float g[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int at = k * 32 + lane;
        g[k] = ok ? gate[r * DF_SEL_RANK + at] * bf16_to_f32(succ_cb[(size_t) succ.id * DF_SEL_RANK + at]) : 0.0f;
    }
    const int n_prev = r ? DF_SEL_TOPK : 1;
    for (int i = 0; i < n_prev; ++i) {
        const int32_t id = s_prev[i];
        const uint16_t* pred = pred_cb + (size_t) (id >= 0 && id < VOCAB ? id : 0) * DF_SEL_RANK;
        if (threadIdx.x < DF_SEL_RANK) s_pred[threadIdx.x] = pred[threadIdx.x];
        __syncthreads();
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) v += g[k] * bf16_to_f32(s_pred[k * 32 + lane]);
        v = warp_sum(v);
        if (lane == 0) s_out[i][j] = ok ? succ.score + v : -1e30f;
        __syncthreads();
    }
    // Coalesced 16-byte writes of the finished score block to host-pinned memory.
    const int n4 = (n_prev * DF_SEL_TOPK) >> 2;
    if ((int) threadIdx.x < n4) {
        reinterpret_cast<float4*>(score + (size_t) r * DF_SEL_TOPK * DF_SEL_TOPK)[threadIdx.x] =
            reinterpret_cast<const float4*>(&s_out[0][0])[threadIdx.x];
    }
}

// The accepted rows of a verify pass, in order: row from[i] goes to place i. from[i] >= i, and it grows with i.
struct RowMoves {
    int    n = 0;
    int8_t from[MAX_VERIFY_B]{};
};
// Closes the gaps between the accepted rows' keys and values in every layer. k0 / v0: layer 0's caches; the next layer's lie
// `stride` values further. A thread reads all its values before it writes any. Grid: layers x n_kv, Block: 128
__global__ void k_move_kv_rows(__half* __restrict__ k0, __half* __restrict__ v0, size_t stride, int n_kv, int pos0, RowMoves m) {
    const int l = blockIdx.x / n_kv, kv_h = blockIdx.x % n_kv, d = threadIdx.x;
    __half* k = k0 + l * stride;
    __half* v = v0 + l * stride;
    __half kr[MAX_VERIFY_B], vr[MAX_VERIFY_B];
    for (int i = 0; i < m.n; ++i) {
        const int from = pos0 + m.from[i];
        kr[i] = k[((size_t) from * n_kv + kv_h) * 128 + d];
        vr[i] = v[kv_v_index(from, n_kv, kv_h, d)];
    }
    for (int i = 0; i < m.n; ++i) {
        if (m.from[i] == i) continue;
        k[((size_t) (pos0 + i) * n_kv + kv_h) * 128 + d] = kr[i];
        v[kv_v_index(pos0 + i, n_kv, kv_h, d)] = vr[i];
    }
}

// Same row compaction for Hybrid Q8 full-attention layers (contiguous byte stride `layer_bytes` between full layers).
// Grid: n_full_layers x n_kv, Block: 128
__global__ void k_move_kv_rows_q8(char* __restrict__ base0, size_t ks_off, size_t v_off, size_t vs_off,
                                  size_t layer_bytes, int n_kv, int pos0, RowMoves m) {
    const int l = blockIdx.x / n_kv, kv_h = blockIdx.x % n_kv, d = threadIdx.x;
    char*   lb = base0 + (size_t) l * layer_bytes;
    int8_t* k  = reinterpret_cast<int8_t*>(lb);
    __half* ks = reinterpret_cast<__half*>(lb + ks_off);
    int8_t* v  = reinterpret_cast<int8_t*>(lb + v_off);
    __half* vs = reinterpret_cast<__half*>(lb + vs_off);
    int8_t kr[MAX_VERIFY_B], vr[MAX_VERIFY_B];
    __half ksr[MAX_VERIFY_B], vsr[MAX_VERIFY_B];
    for (int i = 0; i < m.n; ++i) {
        const int from = pos0 + m.from[i];
        kr[i] = k[((size_t) from * n_kv + kv_h) * 128 + d];
        vr[i] = v[kv_v_index(from, n_kv, kv_h, d)];
        if (d < 4) {
            ksr[i] = ks[((size_t) from * n_kv + kv_h) * 4 + d];
            vsr[i] = vs[((size_t) from * n_kv + kv_h) * 4 + d];
        }
    }
    for (int i = 0; i < m.n; ++i) {
        if (m.from[i] == i) continue;
        const int dst = pos0 + i;
        k[((size_t) dst * n_kv + kv_h) * 128 + d] = kr[i];
        v[kv_v_index(dst, n_kv, kv_h, d)] = vr[i];
        if (d < 4) {
            ks[((size_t) dst * n_kv + kv_h) * 4 + d] = ksr[i];
            vs[((size_t) dst * n_kv + kv_h) * 4 + d] = vsr[i];
        }
    }
}

// The same for rows of `width` floats, a multiple of 4. Grid: ceil(width / 1024), Block: 256
__global__ void k_move_rows(float* __restrict__ x, int width, RowMoves m) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= width / 4) return;
    float4* x4 = reinterpret_cast<float4*>(x) + c;
    float4 r[MAX_VERIFY_B];
    for (int i = 0; i < m.n; ++i) r[i] = x4[(size_t) m.from[i] * (width / 4)];
    for (int i = 0; i < m.n; ++i) if (m.from[i] != i) x4[(size_t) i * (width / 4)] = r[i];
}

// GPU-side repeat / presence / frequency penalty application over s.logits[B, vocab_card].
// Keeps penalized verify passes on the fast Logits::Candidates path (avoids 25.8 MB D2H copy and keeps DraftHints::saw active).
// Grid: B, Block: 256
constexpr int PEN_MAX_HIST = 512;
struct PenPlan {
    int32_t token[MAX_VERIFY_B];
    int8_t  parent[MAX_VERIFY_B];
    int8_t  at[MAX_VERIFY_B];
};
__global__ void __launch_bounds__(256)
k_apply_penalties(float* __restrict__ logits, const int32_t* __restrict__ prefix_ids, int n_prefix,
                  PenPlan plan, int repeat_last_n,
                  float repeat_penalty, float presence_penalty, float frequency_penalty,
                  int vocab_card, int vocab_offset) {
    const int row = blockIdx.x, tid = threadIdx.x;
    __shared__ int32_t s_path[MAX_VERIFY_B];
    __shared__ int32_t s_tok[PEN_MAX_HIST];
    const int depth = plan.at[row];
    const int p_len = depth + 1;
    if (tid == 0) {
        for (int r = row, k = depth; k >= 0; r = plan.parent[r], --k) s_path[k] = plan.token[r];
    }
    __syncthreads();
    const int cap       = repeat_last_n < PEN_MAX_HIST ? repeat_last_n : PEN_MAX_HIST;
    const int total     = n_prefix + p_len;
    const int L         = total < cap ? total : cap;
    const int take_path = L < p_len ? L : p_len;
    const int take_pref = L - take_path;
    const int pref0     = n_prefix - take_pref;
    const int path0     = p_len - take_path;
    for (int i = tid; i < L; i += 256) {
        s_tok[i] = (i < take_pref) ? prefix_ids[pref0 + i] : s_path[path0 + (i - take_pref)];
    }
    __syncthreads();
    float* lr = logits + (size_t) row * vocab_card;
    for (int i = tid; i < L; i += 256) {
        const int32_t id = s_tok[i];
        if (id < vocab_offset || id >= vocab_offset + vocab_card) continue;
        bool first = true;
        for (int j = 0; j < i; ++j) {
            if (s_tok[j] == id) { first = false; break; }
        }
        if (!first) continue;
        int cnt = 1;
        for (int j = i + 1; j < L; ++j) {
            if (s_tok[j] == id) ++cnt;
        }
        float v = lr[id - vocab_offset];
        if (repeat_penalty != 1.0f) v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
        v -= presence_penalty + frequency_penalty * (float) cnt;
        lr[id - vocab_offset] = v;
    }
}

// Fast per-card local argmax over [vocab_card] logits for each row in [0, B)
__global__ void k_argmax_local(const float* __restrict__ logits,
                               DraftCand* __restrict__ out_best,
                               int vocab_card, int vocab_offset) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + (size_t) row * vocab_card;

    float best_v = NO_LOGIT;
    int32_t best_i = 0;
    const int n4 = vocab_card / 4;
    for (int i = tid; i < n4; i += 256) {
        const float4 v = reinterpret_cast<const float4*>(lr)[i];
        const float top = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (top > best_v) {
            best_v = top;
            best_i = 4 * i + (v.x == top ? 0 : v.y == top ? 1 : v.z == top ? 2 : 3);
        }
    }
    if (4 * n4 + tid < vocab_card && lr[4 * n4 + tid] > best_v) {
        best_v = lr[4 * n4 + tid];
        best_i = 4 * n4 + tid;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov   = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ DraftCand s_w[8];
    if (lane == 0) s_w[warp] = DraftCand{best_v, best_i};
    __syncthreads();
    if (tid == 0) {
        DraftCand w = s_w[0];
        for (int j = 1; j < 8; ++j) {
            if (s_w[j].score > w.score || (s_w[j].score == w.score && s_w[j].id < w.id)) {
                w = s_w[j];
            }
        }
        out_best[row] = DraftCand{w.score, vocab_offset + w.id};
    }
}

}  // namespace fnx::gl::kernels
