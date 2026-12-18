// GPU kernels for NemoChonk-Nano-95B-A7B (Mistral 5 Nano Preview, MXFP4_MOE) dual-GPU split engine.
// Portable across AMD HIP (gfx1100/gfx1201, wave32) and NVIDIA CUDA (sm_86/sm_120, warp32).
// Includes vectorized decode kernels and batched prefill kernels (B <= PREFILL_MAX_B).
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

#include "nc_config.hpp"

namespace fnx::nc {

struct nc_shfl_unused_tag {};

static __device__ __forceinline__ float nc_shfl_down(float val, int delta) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __shfl_down(val, delta, 32);
#else
    return __shfl_down_sync(0xffffffffu, val, delta);
#endif
}

static __device__ __forceinline__ int nc_shfl_down_i(int val, int delta) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __shfl_down(val, delta, 32);
#else
    return __shfl_down_sync(0xffffffffu, val, delta);
#endif
}

static __device__ __forceinline__ float nc_warp_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#else
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
#endif
}

static __device__ __forceinline__ float nc_block_sum_256(float v) {
    __shared__ float smem[8];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = nc_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) {
        out += nc_shfl_down(out, 4);
        out += nc_shfl_down(out, 2);
        out += nc_shfl_down(out, 1);
        if (tid == 0) smem[0] = out;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();  // prevent warp 0 from overwriting smem[0] in a subsequent call before warps 1..7 read it
    return res;
}

static __device__ __forceinline__ float nc_block_sum_512(float v) {
    __shared__ float smem[16];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = nc_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (tid < 16) ? smem[tid] : 0.0f;
    if (warp == 0) {
        out += nc_shfl_down(out, 8);
        out += nc_shfl_down(out, 4);
        out += nc_shfl_down(out, 2);
        out += nc_shfl_down(out, 1);
        if (tid == 0) smem[0] = out;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float2 nc_block_sum_512_pair(float v0, float v1) {
    __shared__ float2 smem[16];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v0 = nc_warp_sum(v0);
    v1 = nc_warp_sum(v1);
    if (lane == 0) smem[warp] = make_float2(v0, v1);
    __syncthreads();
    float2 out = (tid < 16) ? smem[tid] : make_float2(0.0f, 0.0f);
    if (warp == 0) {
        out.x += nc_shfl_down(out.x, 8); out.y += nc_shfl_down(out.y, 8);
        out.x += nc_shfl_down(out.x, 4); out.y += nc_shfl_down(out.y, 4);
        out.x += nc_shfl_down(out.x, 2); out.y += nc_shfl_down(out.y, 2);
        out.x += nc_shfl_down(out.x, 1); out.y += nc_shfl_down(out.y, 1);
        if (tid == 0) smem[0] = out;
    }
    __syncthreads();
    const float2 res = smem[0];
    __syncthreads();
    return res;
}

static __device__ __forceinline__ uint64_t nc_sys_load_u64(const uint64_t* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile uint64_t*>(p);
#endif
}

static __device__ __forceinline__ void nc_sys_store_u64(uint64_t* p, uint64_t v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *reinterpret_cast<volatile uint64_t*>(p) = v;
#endif
}

static __device__ __forceinline__ int nc_dp4a(int a, int b, int c) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__) || defined(__gfx906__) || \
      defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif
#else
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* a8 = reinterpret_cast<const int8_t*>(&a);
    const int8_t* b8 = reinterpret_cast<const int8_t*>(&b);
    return c + a8[0]*b8[0] + a8[1]*b8[1] + a8[2]*b8[2] + a8[3]*b8[3];
#endif
#endif
}

// Fast device helper: unpack uint16_t IEEE fp16 to float
static __device__ __forceinline__ float nc_fp16_bits_to_f32(uint16_t bits) {
    __half h;
    __builtin_memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

// Vectorized Split-Q8_0 block dot with 32 floats (int4 16B weight loads + 8 x float4 activation loads)
static __device__ __forceinline__ float nc_dot_q8_split_blk(const int8_t* qp, uint16_t d16, const float* xp) {
    const float d = nc_fp16_bits_to_f32(d16);
    const int4* q4 = reinterpret_cast<const int4*>(qp);
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    float acc = 0.0f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int4 qw = q4[half];
        const int ws[4] = {qw.x, qw.y, qw.z, qw.w};
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w = (uint32_t) ws[g];
            const float4 xv = x4[half * 4 + g];
            const int8_t q0 = (int8_t) (w & 0xFFu);
            const int8_t q1 = (int8_t) ((w >> 8) & 0xFFu);
            const int8_t q2 = (int8_t) ((w >> 16) & 0xFFu);
            const int8_t q3 = (int8_t) (w >> 24);
            acc += (float) q0 * xv.x + (float) q1 * xv.y + (float) q2 * xv.z + (float) q3 * xv.w;
        }
    }
    return d * acc;
}

// Vectorized Split-MXFP4 block dot with 32 floats (uint4 16B nibble loads + 8 x float4 loads)
static __device__ __forceinline__ float nc_dot_mxfp4_split_blk(const uint8_t* qp, uint8_t sc, const float* xp) {
    const float d = e8m0_to_fp32_half(sc);
    const uint4 qw = *reinterpret_cast<const uint4*>(qp);
    const uint32_t ws[4] = {qw.x, qw.y, qw.z, qw.w};
    const float4* x4_lo = reinterpret_cast<const float4*>(xp);
    const float4* x4_hi = reinterpret_cast<const float4*>(xp + 16);
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = ws[g];
        const float4 xl = x4_lo[g];
        const float4 xh = x4_hi[g];
        const uint8_t b0 = (uint8_t) (w & 0xFFu);
        const uint8_t b1 = (uint8_t) ((w >> 8) & 0xFFu);
        const uint8_t b2 = (uint8_t) ((w >> 16) & 0xFFu);
        const uint8_t b3 = (uint8_t) (w >> 24);
        acc += (float) mxfp4_kval(b0 & 0x0Fu) * xl.x + (float) mxfp4_kval(b0 >> 4) * xh.x
             + (float) mxfp4_kval(b1 & 0x0Fu) * xl.y + (float) mxfp4_kval(b1 >> 4) * xh.y
             + (float) mxfp4_kval(b2 & 0x0Fu) * xl.z + (float) mxfp4_kval(b2 >> 4) * xh.z
             + (float) mxfp4_kval(b3 & 0x0Fu) * xl.w + (float) mxfp4_kval(b3 >> 4) * xh.w;
    }
    return d * acc;
}

// -----------------------------------------------------------------------------
// 1. Token embedding lookup (Q8_0 row -> broadcast to 3 HC streams [B, 3, N])
//    Grid: (grid_256(N), B), Block: 256
// -----------------------------------------------------------------------------
static __global__ void k_embd_init_streams_batch(
    const uint8_t* __restrict__ embd_q8,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= N) return;
    const int token_id = token_ids[t];
    const size_t row_bytes = (size_t) (N / 32) * 34;
    const uint8_t* row = embd_q8 + (size_t) token_id * row_bytes;
    const int blk = i >> 5;
    const int off = i & 31;
    const uint8_t* bp = row + (size_t) blk * 34;
    uint16_t d16;
    __builtin_memcpy(&d16, bp, 2);
    const float d = nc_fp16_bits_to_f32(d16);
    const int8_t q = reinterpret_cast<const int8_t*>(bp + 2)[off];
    const float v = d * (float) q;
    float* dst = streams + (size_t) t * (HC * N);
    dst[0 * N + i] = v;
    dst[1 * N + i] = v;
    dst[2 * N + i] = v;
}

// -----------------------------------------------------------------------------
// 2. Hyper-Connection read + RMSNorm (batched: Grid = B, Block = 256)
// -----------------------------------------------------------------------------
static __global__ void k_hc_read_rmsnorm_batch(
    const float* __restrict__ streams,  // [B, HC, N]
    HcVec3 w,
    const float* __restrict__ norm,     // [N]
    float eps,
    float* __restrict__ out) {          // [B, N]
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* st = streams + (size_t) t * (HC * N);
    float* dst = out + (size_t) t * N;
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = w.v[0] * st[0 * N + i]
                      + w.v[1] * st[1 * N + i]
                      + w.v[2] * st[2 * N + i];
        dst[i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(nc_block_sum_256(ss) / (float) N + eps);
    for (int i = tid; i < N; i += 256) {
        dst[i] = dst[i] * inv * norm[i];
    }
}

// -----------------------------------------------------------------------------
// 3. Hyper-Connection write (batched: Grid = (grid_256(N), B), Block = 256)
//    upd_stride allows reading from packed [B, N] or [B, N + MOE_LATENT]
// -----------------------------------------------------------------------------
static __global__ void k_hc_write_batch(
    float* __restrict__ streams,  // [B, HC, N]
    HcMix9 mix,
    HcVec3 w,
    const float* __restrict__ upd,
    int upd_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= N) return;
    float* st = streams + (size_t) t * (HC * N);
    const float s0 = st[0 * N + i];
    const float s1 = st[1 * N + i];
    const float s2 = st[2 * N + i];
    const float u  = upd[(size_t) t * upd_stride + i];
    st[0 * N + i] = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + w.v[0] * u;
    st[1 * N + i] = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + w.v[1] * u;
    st[2 * N + i] = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + w.v[2] * u;
}

// -----------------------------------------------------------------------------
// 4. Standalone RMSNorm (batched: Grid = B, Block = 256)
// -----------------------------------------------------------------------------
static __global__ void k_rmsnorm_batch(
    const float* __restrict__ x,
    int x_stride,
    int x_offset,
    const float* __restrict__ norm,
    int dim,
    float eps,
    float* __restrict__ out) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = x + (size_t) t * x_stride + x_offset;
    float* dst = out + (size_t) t * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(nc_block_sum_256(ss) / (float) dim + eps);
    for (int i = tid; i < dim; i += 256) {
        dst[i] = src[i] * inv * norm[i];
    }
}

// -----------------------------------------------------------------------------
// 5. Full LayerNorm with affine weight & bias (batched: Grid = B, Block = 256)
// -----------------------------------------------------------------------------
static __global__ void k_layernorm_affine_batch(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int dim,
    float eps,
    float* __restrict__ out) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = x + (size_t) t * dim;
    float* dst = out + (size_t) t * dim;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) sum += src[i];
    const float mean = nc_block_sum_256(sum) / (float) dim;
    float var = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float d = src[i] - mean;
        var += d * d;
    }
    const float inv = rsqrtf(nc_block_sum_256(var) / (float) dim + eps);
    for (int i = tid; i < dim; i += 256) {
        dst[i] = (src[i] - mean) * inv * weight[i] + bias[i];
    }
}

// -----------------------------------------------------------------------------
// 6. Vectorized Split-Q8_0 x F32 GEMV (B=1) & Weight-Reusing Batched GEMM (B>1)
//    - Decode (B=1): 4 warps/block = 128 threads, 1 warp per output row
//    - Prefill (B>1): each warp processes up to 4 tokens per weight load (4x VRAM BW savings!)
//    - Optional fused clamped ReLU^2, optional scale, optional accumulate into y
// -----------------------------------------------------------------------------
static __global__ void k_q8_0_gemm(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const float* __restrict__ x,  // [B, n_in]
    float* __restrict__ y,        // [B, y_stride]
    int n_in,
    int n_out,
    int B,
    int y_stride,
    int y_offset,
    float scale,
    bool add_to_y,
    bool apply_relu2) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const int nb = n_in >> 5;
    const int8_t*   qrow = W_q + (size_t) row * (size_t) n_in;
    const uint16_t* drow = W_d + (size_t) row * (size_t) nb;

    if (B == 1) {
        float sum = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            sum += nc_dot_q8_split_blk(qrow + (size_t) b * 32, drow[b], x + b * 32);
        }
        sum = nc_warp_sum(sum);
        if (lane == 0) {
            float v = sum * scale;
            if (apply_relu2) v = clamped_relu_sqr(v);
            float& dst = y[y_offset + row];
            dst = add_to_y ? (dst + v) : v;
        }
        return;
    }

    // Batched path: blockIdx.y selects a tile of 4 tokens (reuses each weight block 4x in registers)
    const int t0 = blockIdx.y * 4;
    const int nt = (t0 + 4 <= B) ? 4 : (B - t0);
    if (nt <= 0) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const float* x0 = x + (size_t) (t0 + 0) * n_in;
    const float* x1 = (nt > 1) ? (x + (size_t) (t0 + 1) * n_in) : x0;
    const float* x2 = (nt > 2) ? (x + (size_t) (t0 + 2) * n_in) : x0;
    const float* x3 = (nt > 3) ? (x + (size_t) (t0 + 3) * n_in) : x0;

    for (int b = lane; b < nb; b += 32) {
        const float d = nc_fp16_bits_to_f32(drow[b]);
        const int4* q4 = reinterpret_cast<const int4*>(qrow + (size_t) b * 32);
        const float4* a0 = reinterpret_cast<const float4*>(x0 + b * 32);
        const float4* a1 = reinterpret_cast<const float4*>(x1 + b * 32);
        const float4* a2 = reinterpret_cast<const float4*>(x2 + b * 32);
        const float4* a3 = reinterpret_cast<const float4*>(x3 + b * 32);
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int4 qw = q4[half];
            const int ws[4] = {qw.x, qw.y, qw.z, qw.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t w = (uint32_t) ws[g];
                const int idx = half * 4 + g;
                const float q0 = (float) (int8_t) (w & 0xFFu);
                const float q1 = (float) (int8_t) ((w >> 8) & 0xFFu);
                const float q2 = (float) (int8_t) ((w >> 16) & 0xFFu);
                const float q3 = (float) (int8_t) (w >> 24);
                const float4 v0 = a0[idx];
                c0 += q0 * v0.x + q1 * v0.y + q2 * v0.z + q3 * v0.w;
                if (nt > 1) {
                    const float4 v1 = a1[idx];
                    c1 += q0 * v1.x + q1 * v1.y + q2 * v1.z + q3 * v1.w;
                }
                if (nt > 2) {
                    const float4 v2 = a2[idx];
                    c2 += q0 * v2.x + q1 * v2.y + q2 * v2.z + q3 * v2.w;
                }
                if (nt > 3) {
                    const float4 v3 = a3[idx];
                    c3 += q0 * v3.x + q1 * v3.y + q2 * v3.z + q3 * v3.w;
                }
            }
        }
        s0 += d * c0;
        if (nt > 1) s1 += d * c1;
        if (nt > 2) s2 += d * c2;
        if (nt > 3) s3 += d * c3;
    }

    s0 = nc_warp_sum(s0);
    if (nt > 1) s1 = nc_warp_sum(s1);
    if (nt > 2) s2 = nc_warp_sum(s2);
    if (nt > 3) s3 = nc_warp_sum(s3);

    if (lane == 0) {
        float vals[4] = {s0, s1, s2, s3};
        for (int k = 0; k < nt; ++k) {
            float v = vals[k] * scale;
            if (apply_relu2) v = clamped_relu_sqr(v);
            float& dst = y[(size_t) (t0 + k) * y_stride + y_offset + row];
            dst = add_to_y ? (dst + v) : v;
        }
    }
}

// -----------------------------------------------------------------------------
// 6b. Fast Split-Q8_1 Activation Quantizer & sudot4 Multi-Row GEMV (B=1) + FP16 Dequant
// -----------------------------------------------------------------------------
// Grid: ((nb + 3) / 4, B), Block: 128 (4 warps/block, 1 warp per 32-element block)
static __global__ void k_quantize_q8_1_batch(
    const float* __restrict__ x,      // [B, n_in]
    int8_t*      __restrict__ xq,     // [B, n_in]
    float*       __restrict__ xd,     // [B, nb]
    int n_in,
    int nb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (b >= nb) return;

    const float v = x[(size_t) t * n_in + b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, o);
        if (other > amax) amax = other;
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    xq[(size_t) t * n_in + b * 32 + lane] = (int8_t) __float2int_rn(v * inv_d);
    if (lane == 0) xd[(size_t) t * nb + b] = d;
}

// Single-matrix Split-Q8_0 x Q8_1 sudot4 GEMV (B=1, 2 rows/warp, 8 warps/block = 16 rows/block)
template <int ROWS_W = 2>
static __global__ void k_q8s_gemv_sudot4(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    float*          __restrict__ y,
    int n_in,
    int n_out,
    int y_offset,
    float scale,
    bool add_to_y,
    bool apply_relu2) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * ROWS_W;
    if (row0 >= n_out) return;

    const int nb = n_in >> 5;
    float acc[ROWS_W];
    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) acc[r] = 0.0f;

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 av = __ldg(reinterpret_cast<const int4*>(xq + c));
        const float da = __ldg(xd + b);
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            if (row >= n_out) break;
            const int4 wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) {
        const float sum = nc_warp_sum(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            float v = sum * scale;
            if (apply_relu2) v = clamped_relu_sqr(v);
            float& dst = y[y_offset + row];
            dst = add_to_y ? (dst + v) : v;
        }
    }
}

// High-reuse LDS-cached Split-Q8_0 x Q8_1 sudot4 GEMV (B=1, 4 warps/block = 128 threads, 4 rows/warp = 16 rows/block)
template <int ROWS_W = 4>
static __global__ void k_q8s_gemv_sudot4_lds(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    float*          __restrict__ y,
    int n_in,
    int n_out,
    int y_offset,
    float scale,
    bool add_to_y,
    bool apply_relu2) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * ROWS_W;

    const int nb = n_in >> 5;
    alignas(16) __shared__ int8_t s_xq[6144];
    __shared__ float s_xd[192];
    const bool use_lds = (n_in <= 6144);
    if (use_lds) {
        for (int i = tid; i < (n_in >> 4); i += 128) {
            reinterpret_cast<int4*>(s_xq)[i] = reinterpret_cast<const int4*>(xq)[i];
        }
        for (int i = tid; i < nb; i += 128) {
            s_xd[i] = xd[i];
        }
        __syncthreads();
    }
    if (row0 >= n_out) return;
    const int8_t* __restrict__ axq = use_lds ? s_xq : xq;
    const float*  __restrict__ axd = use_lds ? s_xd : xd;

    float acc[ROWS_W];
    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) acc[r] = 0.0f;

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 av = *reinterpret_cast<const int4*>(axq + c);
        const float da = axd[b];
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            if (row >= n_out) break;
            const int4 wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) {
        const float sum = nc_warp_sum(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < n_out) {
            float v = sum * scale;
            if (apply_relu2) v = clamped_relu_sqr(v);
            float& dst = y[y_offset + row];
            dst = add_to_y ? (dst + v) : v;
        }
    }
}

// Fused HC-Read + RMSNorm + Split-Q8_1 Quantize for B=1 Decode (Grid = 1, Block = 512, N=3072 -> 6 blks/warp)
static __global__ void k_hc_read_rmsnorm_q8_decode(
    const float* __restrict__ streams,  // [HC, N]
    HcVec3 w,
    const float* __restrict__ norm,     // [N]
    float eps,
    float*       __restrict__ out_f32,  // [N]
    int8_t*      __restrict__ out_xq,   // [N]
    float*       __restrict__ out_xd) { // [N / 32]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float rv[6];
    float ss = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int i = (warp + bi * 16) * 32 + lane;
        const float v = w.v[0] * streams[0 * N + i]
                      + w.v[1] * streams[1 * N + i]
                      + w.v[2] * streams[2 * N + i];
        rv[bi] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(nc_block_sum_512(ss) / (float) N + eps);
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int b = warp + bi * 16;
        const int i = b * 32 + lane;
        const float val = rv[bi] * inv * norm[i];
        out_f32[i] = val;
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float d     = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[i] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[b] = d;
    }
}

// Fused LayerNorm (affine) + Split-Q8_1 Quantize for B=1 Decode (Grid = 1, Block = 512, N=3072 -> 6 blks/warp)
static __global__ void k_layernorm_q8_decode(
    const float* __restrict__ x,        // [N]
    const float* __restrict__ ln_w,     // [N]
    const float* __restrict__ ln_b,     // [N]
    float ln_eps,
    int8_t*      __restrict__ out_xq,   // [N]
    float*       __restrict__ out_xd) { // [N / 32]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float rv[6];
    float s = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int i = (warp + bi * 16) * 32 + lane;
        const float v = x[i];
        rv[bi] = v;
        s += v;
    }
    const float mean = nc_block_sum_512(s) / (float) N;
    float sv = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const float d = rv[bi] - mean;
        rv[bi] = d;
        sv += d * d;
    }
    const float inv = rsqrtf(nc_block_sum_512(sv) / (float) N + ln_eps);
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int b = warp + bi * 16;
        const int i = b * 32 + lane;
        const float val = rv[bi] * inv * ln_w[i] + ln_b[i];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[i] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[b] = dq;
    }
}

// Fused RMSNorm + Split-Q8_1 Quantize for MOE_LATENT=768 B=1 Decode (Grid = 1, Block = 256 -> 3 blks/warp)
static __global__ void k_rmsnorm_q8_latent_decode(
    const float* __restrict__ x,
    int x_offset,
    const float* __restrict__ norm,
    float eps,
    int8_t*      __restrict__ out_xq,
    float*       __restrict__ out_xd) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* src = x + x_offset;
    float rv[3];
    float ss = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 3; ++bi) {
        const int i = (warp + bi * 8) * 32 + lane;
        const float v = src[i];
        rv[bi] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(nc_block_sum_256(ss) / (float) MOE_LATENT + eps);
    #pragma unroll
    for (int bi = 0; bi < 3; ++bi) {
        const int b = warp + bi * 8;
        const int i = b * 32 + lane;
        const float val = rv[bi] * inv * norm[i];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float d     = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[i] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[b] = d;
    }
}

// Fused PAIR HC-Read + RMSNorm + Split-Q8_1 Quantize for MoE layers B=1 Decode (reads streams ONCE!)
// Computes (cur, act_xq, act_xd) AND (shortcut, shortcut_xq, shortcut_xd) in one launch.
// Grid: 1, Block: 512 (N=3072 -> 6 blocks/warp)
static __global__ void k_hc_read_rmsnorm_q8_pair_decode(
    const float* __restrict__ streams,     // [HC, N]
    HcVec3 w0, const float* __restrict__ norm0,
    HcVec3 w1, const float* __restrict__ norm1,
    float eps,
    float* __restrict__ out0_f32, int8_t* __restrict__ out0_xq, float* __restrict__ out0_xd,
    float* __restrict__ out1_f32, int8_t* __restrict__ out1_xq, float* __restrict__ out1_xd) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float r0[6], r1[6];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int i = (warp + bi * 16) * 32 + lane;
        const float s0 = streams[0 * N + i];
        const float s1 = streams[1 * N + i];
        const float s2 = streams[2 * N + i];
        const float v0 = w0.v[0] * s0 + w0.v[1] * s1 + w0.v[2] * s2;
        const float v1 = w1.v[0] * s0 + w1.v[1] * s1 + w1.v[2] * s2;
        r0[bi] = v0; ss0 += v0 * v0;
        r1[bi] = v1; ss1 += v1 * v1;
    }
    const float2 ss01 = nc_block_sum_512_pair(ss0, ss1);
    const float inv0 = rsqrtf(ss01.x / (float) N + eps);
    const float inv1 = rsqrtf(ss01.y / (float) N + eps);
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int b = warp + bi * 16;
        const int i = b * 32 + lane;
        {
            const float val = r0[bi] * inv0 * norm0[i];
            out0_f32[i] = val;
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, amax, o);
                if (other > amax) amax = other;
            }
            const float d     = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out0_xq[i] = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) out0_xd[b] = d;
        }
        {
            const float val = r1[bi] * inv1 * norm1[i];
            out1_f32[i] = val;
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, amax, o);
                if (other > amax) amax = other;
            }
            const float d     = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out1_xq[i] = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) out1_xd[b] = d;
        }
    }
}

// Fused Split-Q8_0 x Q8_1 sudot4 GEMV (+ optional ReLU^2) -> direct Q8_1 output (B=1)
// Grid: (n_out / 32), Block: 256 (8 warps, 4 rows/warp = 32 rows/block = 1 Q8_1 block)
template <bool APPLY_RELU2 = false>
static __global__ void k_q8s_gemv_q8_out_decode(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    int8_t*         __restrict__ y_xq,
    float*          __restrict__ y_xd) {
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int blk32 = blockIdx.x;
    const int row0  = blk32 * 32 + warp * 4;
    const int nb    = n_in >> 5;

    float acc[4] = {0, 0, 0, 0};
    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 av = __ldg(reinterpret_cast<const int4*>(xq + c));
        const float da = __ldg(xd + b);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            const int4 wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }
    __shared__ float s_out[32];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = nc_warp_sum(acc[r]);
        if (lane == 0) s_out[warp * 4 + r] = APPLY_RELU2 ? clamped_relu_sqr(sum) : sum;
    }
    __syncthreads();
    if (tid < 32) {
        const float v = s_out[tid];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float d     = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        y_xq[blk32 * 32 + tid] = (int8_t) __float2int_rn(v * inv_d);
        if (tid == 0) y_xd[blk32] = d;
    }
}

// Fused Split-Q8_0 x Q8_1 sudot4 GEMV + Add upd[0..N-1] + HC Residual Write (ffn_latent_up B=1)
// Grid: (N / 16) = 192, Block: 256 (8 warps, 2 rows/warp = 16 rows/block)
static __global__ void k_q8s_gemv_add_hc_write_decode(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    float*          __restrict__ streams,
    HcMix9 mix,
    HcVec3 hw,
    const float*    __restrict__ upd) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= N) return;
    const int nb = n_in >> 5;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 av = *reinterpret_cast<const int4*>(xq + c);
        const float da = xd[b];
        {
            const int4 wv = *reinterpret_cast<const int4*>(W_q + (size_t) row0 * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row0 * nb + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc0 = fmaf(dw * da, (float) s, acc0);
        }
        {
            const int row = row0 + 1;
            const int4 wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc1 = fmaf(dw * da, (float) s, acc1);
        }
    }
    const float sum0 = nc_warp_sum(acc0);
    const float sum1 = nc_warp_sum(acc1);
    if (lane < 2) {
        const int i = row0 + lane;
        const float u = upd[i] + ((lane == 0) ? sum0 : sum1);
        const float s0 = streams[0 * N + i];
        const float s1 = streams[1 * N + i];
        const float s2 = streams[2 * N + i];
        streams[0 * N + i] = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * u;
        streams[1 * N + i] = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * u;
        streams[2 * N + i] = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * u;
    }
}

// Fused Split-Q8_0 x Q8_1 sudot4 GEMV + P2P AllReduce Push + HC Residual Write (mqa_wo, gdp_wo, ffn_down B=1)
// Grid: 96 blocks (<= P2P_AR_BLKS=96, 32 rows/block = 3072 = N -> 100% CU occupancy on XTX!), Block: 256 (8 warps, 4 rows/warp)
static __global__ void k_q8s_gemv_p2p_hc_write_decode(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    float*          __restrict__ streams,
    HcMix9 mix,
    HcVec3 hw,
    int card,
    float*          __restrict__ my_buf,
    float*          __restrict__ peer_buf,
    uint64_t*       __restrict__ my_fl,
    uint64_t*       __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t*       __restrict__ d_err) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx   = blockIdx.x;
    const int row0 = bx * 32 + warp * 4;
    const int nb   = n_in >> 5;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 av = *reinterpret_cast<const int4*>(xq + c);
        const float da = xd[b];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            const int4 wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }

    __shared__ float s_lv[32];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = nc_warp_sum(acc[r]);
        if (lane == 0) s_lv[warp * 4 + r] = sum;
    }
    __syncthreads();

    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    float* p_dst = peer_buf + slot * (size_t) slot_stride + bx * 32;
    const float* m_src = my_buf + slot * (size_t) slot_stride + bx * 32;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    if (tid < 32) {
        *reinterpret_cast<volatile float*>(p_dst + tid) = s_lv[tid];
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    if (tid < 32) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + tid);
#endif
        const float lv = s_lv[tid];
        const float u  = (card == 0) ? (lv + rp) : (rp + lv);
        const int   i  = bx * 32 + tid;
        const float s0 = streams[0 * N + i];
        const float s1 = streams[1 * N + i];
        const float s2 = streams[2 * N + i];
        streams[0 * N + i] = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * u;
        streams[1 * N + i] = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * u;
        streams[2 * N + i] = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * u;
    }
}

// Fused multi-segment Split-Q8_0 x Q8_1 sudot4 GEMV sharing one activation vector (B=1)
template <int NSEGS, int ROWS_W = 2>
struct NcQ8SegDesc {
    const int8_t*   q[NSEGS];
    const uint16_t* d[NSEGS];
    float*          out[NSEGS];
    int             end[NSEGS];
};

template <int NSEGS, int ROWS_W = 2>
static __global__ void k_q8s_gemv_segs_sudot4(
    NcQ8SegDesc<NSEGS, ROWS_W> desc,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    int n_in,
    float last_scale = 1.0f) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_rows = desc.end[NSEGS - 1];
    const int row0 = (blockIdx.x * 8 + warp) * ROWS_W;
    if (row0 >= total_rows) return;

    const int nb = n_in >> 5;
    const int8_t*   qr[ROWS_W];
    const uint16_t* dr[ROWS_W];
    float*          dst_ptr[ROWS_W];
    bool            is_last[ROWS_W];
    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) {
        const int row = row0 + r;
        if (row < total_rows) {
            int seg = 0;
            int base = 0;
            #pragma unroll
            for (int s = 0; s < NSEGS; ++s) {
                if (row >= desc.end[s]) { seg = s + 1; base = desc.end[s]; }
            }
            const int lr = row - base;
            qr[r]      = desc.q[seg] + (size_t) lr * n_in;
            dr[r]      = desc.d[seg] + (size_t) lr * nb;
            dst_ptr[r] = desc.out[seg] + lr;
            is_last[r] = (seg == NSEGS - 1);
        } else {
            qr[r] = nullptr; dr[r] = nullptr; dst_ptr[r] = nullptr; is_last[r] = false;
        }
    }

    float acc[ROWS_W];
    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) acc[r] = 0.0f;

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4 av = __ldg(reinterpret_cast<const int4*>(xq + c));
        const float da = __ldg(xd + b);
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            if (!qr[r]) break;
            const int4 wv = *reinterpret_cast<const int4*>(qr[r] + c);
            const float dw = nc_fp16_bits_to_f32(dr[r][b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) {
        const float sum = nc_warp_sum(acc[r]);
        if (lane == 0 && dst_ptr[r]) {
            *dst_ptr[r] = is_last[r] ? (sum * last_scale) : sum;
        }
    }
}

// Fast 16B/8B-vectorized Split-Q8_0 -> FP16 dequantizer for hipBLAS prefill GEMM:
// 32 blocks/block (8 threads per 32-element block -> int32 load -> 2 x half2 store)
// Grid: (total_blocks + 31) / 32, Block: 256
static __global__ void k_dequant_q8s_to_f16(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    __half*         __restrict__ W_f16,
    int total_blocks) {
    const int grp = threadIdx.x >> 3;
    const int sub = threadIdx.x & 7;
    const int blk = blockIdx.x * 32 + grp;
    if (blk >= total_blocks) return;

    const float d = nc_fp16_bits_to_f32(W_d[blk]);
    const int32_t qw = reinterpret_cast<const int32_t*>(W_q)[(size_t) blk * 8 + sub];
    const __half2 h0 = __floats2half2_rn(
        d * (float) (int8_t) (qw & 0xFF),
        d * (float) (int8_t) ((qw >> 8) & 0xFF));
    const __half2 h1 = __floats2half2_rn(
        d * (float) (int8_t) ((qw >> 16) & 0xFF),
        d * (float) (int8_t) (qw >> 24));
    __half2* dst2 = reinterpret_cast<__half2*>(W_f16 + (size_t) blk * 32 + sub * 4);
    dst2[0] = h0;
    dst2[1] = h1;
}

// Convert F32 matrix/vector to FP16: Grid = ceil(count / 256), Block = 256
static __global__ void k_f32_to_f16_batch(
    const float* __restrict__ src,
    __half*      __restrict__ dst,
    int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __float2half(src[i]);
}

// In-place clamped ReLU^2: Grid = ceil(count / 256), Block = 256
static __global__ void k_relu2_inplace(float* __restrict__ x, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = clamped_relu_sqr(x[i]);
}

// -----------------------------------------------------------------------------
// 7. Vectorized F32 Router GEMM + Parallel Wave32 Top-10
//    ffn_gate_inp: [NEXP=512, N=3072] F32; exp_probs_b: [512] F32
// -----------------------------------------------------------------------------
static __global__ void k_f32_router_logits_batch(
    const float* __restrict__ W,
    const float* __restrict__ x,       // [B, N]
    float* __restrict__ logits,        // [B, NEXP]
    int n_in,
    int n_out,
    int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const int n4 = n_in >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * n_in);
    const int t0 = blockIdx.y * 4;
    const int nt = (t0 + 4 <= B) ? 4 : (B - t0);
    if (nt <= 0) return;

    const float4* x0 = reinterpret_cast<const float4*>(x + (size_t) (t0 + 0) * n_in);
    const float4* x1 = (nt > 1) ? reinterpret_cast<const float4*>(x + (size_t) (t0 + 1) * n_in) : x0;
    const float4* x2 = (nt > 2) ? reinterpret_cast<const float4*>(x + (size_t) (t0 + 2) * n_in) : x0;
    const float4* x3 = (nt > 3) ? reinterpret_cast<const float4*>(x + (size_t) (t0 + 3) * n_in) : x0;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        const float4 wv = w4[i];
        const float4 v0 = x0[i];
        s0 += wv.x * v0.x + wv.y * v0.y + wv.z * v0.z + wv.w * v0.w;
        if (nt > 1) {
            const float4 v1 = x1[i];
            s1 += wv.x * v1.x + wv.y * v1.y + wv.z * v1.z + wv.w * v1.w;
        }
        if (nt > 2) {
            const float4 v2 = x2[i];
            s2 += wv.x * v2.x + wv.y * v2.y + wv.z * v2.z + wv.w * v2.w;
        }
        if (nt > 3) {
            const float4 v3 = x3[i];
            s3 += wv.x * v3.x + wv.y * v3.y + wv.z * v3.z + wv.w * v3.w;
        }
    }
    s0 = nc_warp_sum(s0);
    if (nt > 1) s1 = nc_warp_sum(s1);
    if (nt > 2) s2 = nc_warp_sum(s2);
    if (nt > 3) s3 = nc_warp_sum(s3);
    if (lane == 0) {
        logits[(size_t) (t0 + 0) * n_out + row] = s0;
        if (nt > 1) logits[(size_t) (t0 + 1) * n_out + row] = s1;
        if (nt > 2) logits[(size_t) (t0 + 2) * n_out + row] = s2;
        if (nt > 3) logits[(size_t) (t0 + 3) * n_out + row] = s3;
    }
}

// Parallel wave32 top-10 router: Grid = B, Block = 32 (1 warp per token, 16 experts per lane)
static __global__ void k_router_topk_batch(
    const float* __restrict__ logits,  // [B, NEXP]
    const float* __restrict__ bias,    // [NEXP]
    bool bias_on_logits,
    bool norm_weights,
    float scale,
    int32_t* __restrict__ out_ids,     // [B, TOPK]
    float* __restrict__ out_w) {       // [B, TOPK]
    const int t    = blockIdx.x;
    const int lane = threadIdx.x;  // 0..31
    constexpr int PER_LANE = NEXP / 32;  // 16

    const float* lg_row = logits + (size_t) t * NEXP;
    float l_probs[PER_LANE];
    float l_scores[PER_LANE];
    uint8_t l_picked[PER_LANE];

    #pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
        const int e = lane * PER_LANE + i;
        const float lg = lg_row[e];
        const float p  = sigmoid_f(lg);
        l_probs[i]  = p;
        l_scores[i] = (bias_on_logits ? lg : p) + bias[e];
        l_picked[i] = 0;
    }

    __shared__ int32_t s_ids[TOPK];
    __shared__ float   s_ws[TOPK];
    const int _unused = 0; (void) _unused;

    for (int k = 0; k < TOPK; ++k) {
        int best_e = -1;
        float best_s = -INFINITY;
        float best_p = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            if (l_picked[i]) continue;
            const int e = lane * PER_LANE + i;
            if (best_e < 0 || l_scores[i] > best_s) {
                best_s = l_scores[i];
                best_e = e;
                best_p = l_probs[i];
            }
        }
        // Wave32 argmax reduction (lockstep warp32 — zero barriers needed!)
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const float os = nc_shfl_down(best_s, delta);
            const int   oe = nc_shfl_down_i(best_e, delta);
            const float op = nc_shfl_down(best_p, delta);
            if (oe >= 0 && (best_e < 0 || os > best_s || (os == best_s && oe < best_e))) {
                best_s = os;
                best_e = oe;
                best_p = op;
            }
        }
        if (lane == 0 && best_e < 0) best_e = k;
        const int win = __shfl_sync(0xffffffffu, best_e, 0);
        if (lane == 0) {
            s_ids[k] = win;
            s_ws[k]  = best_p;
        }
        if (win >= lane * PER_LANE && win < (lane + 1) * PER_LANE) {
            l_picked[win - lane * PER_LANE] = 1;
        }
    }

    if (lane == 0) {
        float denom = 0.0f;
        if (norm_weights) {
            for (int k = 0; k < TOPK; ++k) denom += s_ws[k];
            if (!(denom > 6.103515625e-5f)) denom = 6.103515625e-5f;
        } else {
            denom = 1.0f;
        }
        int32_t* dst_id = out_ids + (size_t) t * TOPK;
        float*   dst_w  = out_w   + (size_t) t * TOPK;
        for (int k = 0; k < TOPK; ++k) {
            dst_id[k] = s_ids[k];
            dst_w[k]  = (s_ws[k] / denom) * scale;
        }
    }
}

// Co-scheduled 3-way MoE Prep for B=1 Decode:
// - Blocks [0..127]:   router_logits (ffn_gate_inp x shortcut) -> precomputed prob + score (4 warps/block)
// - Blocks [128..191]: ffn_up_shexp + ReLU^2 -> direct Q8_1 (st.sh_xq, st.sh_xd) (8 warps, 4 rows/warp = 32 rows/blk)
// - Blocks [192..215]: ffn_latent_down -> direct Q8_1 (st.moe_lat_xq, st.moe_lat_xd) (8 warps, 4 rows/warp = 32 rows/blk)
// Grid = 128 + (FF_SH_CARD/32) + (MOE_LATENT/32) = 216, Block = 256
static __global__ void k_moe_prep_3way_decode(
    const float*    __restrict__ gate_w,       // [NEXP=512, N]
    const float*    __restrict__ gate_bias,    // [NEXP=512]
    const float*    __restrict__ shortcut,     // [N]
    bool bias_on_logits,
    float*          __restrict__ out_sc,       // [NEXP]
    float*          __restrict__ out_prob,     // [NEXP]
    const int8_t*   __restrict__ sh_wq,
    const uint16_t* __restrict__ sh_wd,
    const int8_t*   __restrict__ act_xq,       // [N]
    const float*    __restrict__ act_xd,       // [N / 32]
    int8_t*         __restrict__ sh_xq,        // [FF_SH_CARD]
    float*          __restrict__ sh_xd,        // [FF_SH_CARD / 32]
    const int8_t*   __restrict__ lat_wq,
    const uint16_t* __restrict__ lat_wd,
    const int8_t*   __restrict__ sc_xq,        // [N]
    const float*    __restrict__ sc_xd,        // [N / 32]
    int8_t*         __restrict__ lat_xq,       // [MOE_LATENT]
    float*          __restrict__ lat_xd) {     // [MOE_LATENT / 32]
    const int bx   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int ROUTER_BLKS = (NEXP + 7) / 8;          // 64
    constexpr int SHEXP_BLKS  = FF_SH_CARD / 32;         // 64
    if (bx < ROUTER_BLKS) {
        const int row = bx * 8 + warp;
        if (row >= NEXP) return;
        constexpr int N4 = N >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(gate_w + (size_t) row * N);
        const float4* x4 = reinterpret_cast<const float4*>(shortcut);
        float s0 = 0.0f;
        for (int i = lane; i < N4; i += 32) {
            const float4 wv = w4[i];
            const float4 xv = __ldg(x4 + i);
            s0 += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        s0 = nc_warp_sum(s0);
        if (lane == 0) {
            const float p = sigmoid_f(s0);
            out_prob[row] = p;
            out_sc[row]   = (bias_on_logits ? s0 : p) + gate_bias[row];
        }
        return;
    }

    const bool is_sh = (bx < ROUTER_BLKS + SHEXP_BLKS);
    const int blk32  = is_sh ? (bx - ROUTER_BLKS) : (bx - ROUTER_BLKS - SHEXP_BLKS);
    const int8_t*   Wq = is_sh ? sh_wq  : lat_wq;
    const uint16_t* Wd = is_sh ? sh_wd  : lat_wd;
    const int8_t*   xq = is_sh ? act_xq : sc_xq;
    const float*    xd = is_sh ? act_xd : sc_xd;
    int8_t*         yq = is_sh ? sh_xq  : lat_xq;
    float*          yd = is_sh ? sh_xd  : lat_xd;

    constexpr int NB = N >> 5;
    const int row0 = blk32 * 32 + warp * 4;
    float acc[4] = {0, 0, 0, 0};
    for (int c = lane * 16; c < N; c += 512) {
        const int b = c >> 5;
        const int4 av = __ldg(reinterpret_cast<const int4*>(xq + c));
        const float da = __ldg(xd + b);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            const int4 wv = *reinterpret_cast<const int4*>(Wq + (size_t) row * N + c);
            const float dw = nc_fp16_bits_to_f32(Wd[(size_t) row * NB + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc[r] = fmaf(dw * da, (float) s, acc[r]);
        }
    }
    __shared__ float s_out[32];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = nc_warp_sum(acc[r]);
        if (lane == 0) s_out[warp * 4 + r] = is_sh ? clamped_relu_sqr(sum) : sum;
    }
    __syncthreads();
    if (tid < 32) {
        const float v = s_out[tid];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        yq[blk32 * 32 + tid] = (int8_t) __float2int_rn(v * inv_d);
        if (tid == 0) yd[blk32] = dq;
    }
}

// Co-scheduled Router Top-10 (bx==0, 4 warps, precomputed sc/prob -> zero expf!) + Shared-Expert Down GEMV (bx>=1, 192 blocks)
// Grid = 1 + (N / 16) = 193, Block = 256
static __global__ void k_router_topk_and_shexp_down_decode(
    const float*    __restrict__ in_sc,
    const float*    __restrict__ in_prob,
    bool norm_weights,
    float scale,
    int32_t*        __restrict__ out_ids,
    float*          __restrict__ out_w,
    const int8_t*   __restrict__ dn_wq,
    const uint16_t* __restrict__ dn_wd,
    const int8_t*   __restrict__ sh_xq,
    const float*    __restrict__ sh_xd,
    float*          __restrict__ upd) {
    const int bx   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (bx == 0) {
        __shared__ float   s_wval[8];
        __shared__ float   s_wp[8];
        __shared__ int     s_we[8];
        __shared__ int     s_win;
        __shared__ int32_t s_ids[TOPK];
        __shared__ float   s_w[TOPK];

        const int e0 = tid * 2;
        const int e1 = e0 + 1;
        const float ls0 = in_sc[e0], ls1 = in_sc[e1];
        const float lp0 = in_prob[e0], lp1 = in_prob[e1];
        bool act0 = true, act1 = true;

        for (int k = 0; k < TOPK; ++k) {
            float best_s = act0 ? ls0 : -INFINITY;
            int   best_e = act0 ? e0 : NEXP;
            float best_p = lp0;
            if (act1 && (best_e >= NEXP || ls1 > best_s || (ls1 == best_s && e1 < best_e))) {
                best_s = ls1;
                best_e = e1;
                best_p = lp1;
            }
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                const float os = nc_shfl_down(best_s, delta);
                const int   oe = nc_shfl_down_i(best_e, delta);
                const float op = nc_shfl_down(best_p, delta);
                if (oe < NEXP && (best_e >= NEXP || os > best_s || (os == best_s && oe < best_e))) {
                    best_s = os;
                    best_e = oe;
                    best_p = op;
                }
            }
            if (lane == 0) {
                s_wval[warp] = best_s;
                s_we[warp]   = best_e;
                s_wp[warp]   = best_p;
            }
            __syncthreads();
            if (warp == 0) {
                float ws = (lane < 8) ? s_wval[lane] : -INFINITY;
                int   we = (lane < 8) ? s_we[lane]   : NEXP;
                float wp = (lane < 8) ? s_wp[lane]   : 0.0f;
                #pragma unroll
                for (int delta = 4; delta > 0; delta >>= 1) {
                    const float os = nc_shfl_down(ws, delta);
                    const int   oe = nc_shfl_down_i(we, delta);
                    const float op = nc_shfl_down(wp, delta);
                    if (oe < NEXP && (we >= NEXP || os > ws || (os == ws && oe < we))) {
                        ws = os;
                        we = oe;
                        wp = op;
                    }
                }
                if (lane == 0) {
                    if (we >= NEXP) we = k;
                    s_win    = we;
                    s_ids[k] = we;
                    s_w[k]   = wp;
                }
            }
            __syncthreads();
            if (e0 == s_win) act0 = false;
            if (e1 == s_win) act1 = false;
        }

        if (warp == 0) {
            const float wv = (lane < TOPK) ? s_w[lane] : 0.0f;
            float denom = nc_warp_sum(wv);
            if (norm_weights) {
                if (!(denom > 6.103515625e-5f)) denom = 6.103515625e-5f;
            } else {
                denom = 1.0f;
            }
            if (lane < TOPK) {
                out_ids[lane] = s_ids[lane];
                out_w[lane]   = (wv / denom) * scale;
            }
        }
        return;
    }

    const int blk = bx - 1;
    const int row = blk * 8 + warp;
    if (row >= N) return;
    constexpr int NB_SH = FF_SH_CARD >> 5;
    float acc0 = 0.0f;
    #pragma unroll
    for (int c = lane * 16; c < FF_SH_CARD; c += 512) {
        const int b = c >> 5;
        const int4 av = __ldg(reinterpret_cast<const int4*>(sh_xq + c));
        const float da = __ldg(sh_xd + b);
        const int4 wv = *reinterpret_cast<const int4*>(dn_wq + (size_t) row * FF_SH_CARD + c);
        const float dw = nc_fp16_bits_to_f32(dn_wd[(size_t) row * NB_SH + b]);
        int s = nc_dp4a(wv.x, av.x, 0);
        s = nc_dp4a(wv.y, av.y, s);
        s = nc_dp4a(wv.z, av.z, s);
        s = nc_dp4a(wv.w, av.w, s);
        acc0 = fmaf(dw * da, (float) s, acc0);
    }
    const float sum0 = nc_warp_sum(acc0);
    if (lane == 0) {
        upd[row] = sum0;
    }
}

// Fast 512-thread top-10 router for B=1 Decode (retained for unit test & fallback): Grid = 1, Block = 512
static __global__ void k_router_topk_decode(
    const float* __restrict__ logits,  // [NEXP]
    const float* __restrict__ bias,    // [NEXP]
    bool bias_on_logits,
    bool norm_weights,
    float scale,
    int32_t* __restrict__ out_ids,     // [TOPK]
    float* __restrict__ out_w) {       // [TOPK]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float lg = logits[tid];
    const float p  = sigmoid_f(lg);
    const float sc = (bias_on_logits ? lg : p) + bias[tid];
    bool active = true;

    __shared__ float s_wval[16];
    __shared__ float s_wp[16];
    __shared__ int   s_we[16];
    __shared__ int   s_win;
    __shared__ int32_t s_ids[TOPK];
    __shared__ float   s_w[TOPK];

    for (int k = 0; k < TOPK; ++k) {
        float best_s = active ? sc : -INFINITY;
        int   best_e = active ? tid : NEXP;
        float best_p = p;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const float os = nc_shfl_down(best_s, delta);
            const int   oe = nc_shfl_down_i(best_e, delta);
            const float op = nc_shfl_down(best_p, delta);
            if (oe < NEXP && (best_e >= NEXP || os > best_s || (os == best_s && oe < best_e))) {
                best_s = os;
                best_e = oe;
                best_p = op;
            }
        }
        if (lane == 0) {
            s_wval[warp] = best_s;
            s_we[warp]   = best_e;
            s_wp[warp]   = best_p;
        }
        __syncthreads();
        if (warp == 0) {
            float ws = (lane < 16) ? s_wval[lane] : -INFINITY;
            int   we = (lane < 16) ? s_we[lane]   : NEXP;
            float wp = (lane < 16) ? s_wp[lane]   : 0.0f;
            #pragma unroll
            for (int delta = 8; delta > 0; delta >>= 1) {
                const float os = nc_shfl_down(ws, delta);
                const int   oe = nc_shfl_down_i(we, delta);
                const float op = nc_shfl_down(wp, delta);
                if (oe < NEXP && (we >= NEXP || os > ws || (os == ws && oe < we))) {
                    ws = os;
                    we = oe;
                    wp = op;
                }
            }
            if (lane == 0) {
                if (we >= NEXP) we = k;
                s_win    = we;
                s_ids[k] = we;
                s_w[k]   = wp;
            }
        }
        __syncthreads();
        if (tid == s_win) active = false;
    }

    if (warp == 0) {
        const float wv = (lane < TOPK) ? s_w[lane] : 0.0f;
        float denom = nc_warp_sum(wv);
        if (norm_weights) {
            if (!(denom > 6.103515625e-5f)) denom = 6.103515625e-5f;
        } else {
            denom = 1.0f;
        }
        if (lane < TOPK) {
            out_ids[lane] = s_ids[lane];
            out_w[lane]   = (wv / denom) * scale;
        }
    }
}

// -----------------------------------------------------------------------------
// 8. GDP (Gated Delta Product, Householder r=3, d=128, v=64) kernels
//    Batched causal Conv1D + SiLU: 1 thread per channel, loops over t=0..B-1
//    keeping the 3-tap shift register in registers!
// -----------------------------------------------------------------------------
static __global__ void k_gdp_conv1d_silu_batch(
    float* __restrict__ conv_state,       // [3, GDP_C_CARD]
    const float* __restrict__ conv_w,     // [GDP_C_CARD, 4]
    const float* __restrict__ qkv_in,     // [B, GDP_C_CARD]
    float* __restrict__ mixed_out,        // [B, GDP_C_CARD]
    int channels,
    int B) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float s0 = conv_state[0 * channels + c];
    float s1 = conv_state[1 * channels + c];
    float s2 = conv_state[2 * channels + c];
    const float4 w = *reinterpret_cast<const float4*>(conv_w + (size_t) c * 4);
    for (int t = 0; t < B; ++t) {
        const float s3 = qkv_in[(size_t) t * channels + c];
        const float acc = s0 * w.x + s1 * w.y + s2 * w.z + s3 * w.w;
        mixed_out[(size_t) t * channels + c] = silu_f(acc);
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }
    conv_state[0 * channels + c] = s0;
    conv_state[1 * channels + c] = s1;
    conv_state[2 * channels + c] = s2;
}

// Register-resident GDP recurrent scan (handles both decode B=1 and prefill B>1!):
// Grid = GDP_H_CARD (12), Block = (64, 4) = 256 threads.
// Thread (col, rg) owns 32 rows of state S[(rg*32 .. rg*32+31), col] in registers `s_reg[32]`:
//   - Only 1 global load of S at t=0 and 1 global store of S at t=B-1 (3x less traffic for decode, 3*B x less for prefill!)
//   - 100% coalesced across col = 0..63.
static __global__ void k_gdp_step_batch(
    const float* __restrict__ mixed_all,  // [B, GDP_C_CARD]
    const float* __restrict__ alpha_all,  // [B, GDP_H_CARD]
    const float* __restrict__ beta_all,   // [B, GDP_R * GDP_H_CARD]
    const float* __restrict__ gate_all,   // [B, GDP_H_CARD * GDP_V]
    const float* __restrict__ ssm_a,      // [GDP_H_CARD]
    const float* __restrict__ ssm_dt_b,   // [GDP_H_CARD]
    const float* __restrict__ ssm_norm,   // [GDP_H_CARD * GDP_V]
    float rms_eps,
    float decay_min,
    float* __restrict__ state_all,        // [GDP_H_CARD * GDP_D * GDP_V]
    float* __restrict__ out_all,          // [B, GDP_H_CARD * GDP_V]
    int B) {
    const int h   = blockIdx.x;
    const int col = threadIdx.x;  // 0..63
    const int rg  = threadIdx.y;  // 0..3 (each owns 32 of the 128 rows)
    const int row0 = rg * 32;

    __shared__ float sq[GDP_D];
    __shared__ float sk[GDP_R][GDP_D];
    __shared__ float s_part[4][64];  // 4-way row-group reduction for each col
    __shared__ float s_warp[2];
    __shared__ float s_red;

    const float a_val  = ssm_a[h];
    const float dt_val = ssm_dt_b[h];
    const float sn_val = ssm_norm[h * GDP_V + col];

    // Load 32 state rows into registers ONCE
    float* S = state_all + (size_t) h * GDP_D * GDP_V;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = S[(row0 + r) * GDP_V + col];
    }

    const int off_q  = h * GDP_D;
    const int base_k = GDP_H_CARD * GDP_D;
    const int base_v = base_k + GDP_R * GDP_H_CARD * GDP_D;

    for (int t = 0; t < B; ++t) {
        const float* mixed = mixed_all + (size_t) t * GDP_C_CARD;
        const float* alpha_raw = alpha_all + (size_t) t * GDP_H_CARD;
        const float* beta_raw  = beta_all  + (size_t) t * (GDP_R * GDP_H_CARD);
        const float* gate_raw  = gate_all  + (size_t) t * (GDP_H_CARD * GDP_V);

        // Cooperatively load Q and K[0..2] (256 threads load 128 floats -> rg < 2 loads 64 each)
        if (rg < 2) {
            const int idx = rg * 64 + col;
            sq[idx] = mixed[off_q + idx];
            #pragma unroll
            for (int j = 0; j < GDP_R; ++j) {
                sk[j][idx] = mixed[base_k + (j * GDP_H_CARD + h) * GDP_D + idx];
            }
        }
        __syncthreads();

        // L2 normalize Q (+ scale 1/sqrt(128)) and K[0..2] using rg==0 (2 warps, 1 barrier per vector)
        if (rg == 0) {
            const float q0 = sq[col], q1 = sq[col + 64];
            float ws = nc_warp_sum(q0 * q0 + q1 * q1);
            if ((col & 31) == 0) s_warp[col >> 5] = ws;
        }
        __syncthreads();
        if (rg == 0 && col == 0) {
            s_red = rsqrtf((s_warp[0] + s_warp[1]) + GDP_L2_EPS) * 0.08838834764831845f;
        }
        __syncthreads();
        if (rg == 0) {
            const float inv_q = s_red;
            sq[col]      *= inv_q;
            sq[col + 64] *= inv_q;
        }

        #pragma unroll
        for (int j = 0; j < GDP_R; ++j) {
            if (rg == 0) {
                const float k0 = sk[j][col], k1 = sk[j][col + 64];
                float ws = nc_warp_sum(k0 * k0 + k1 * k1);
                if ((col & 31) == 0) s_warp[col >> 5] = ws;
            }
            __syncthreads();
            if (rg == 0 && col == 0) {
                s_red = rsqrtf((s_warp[0] + s_warp[1]) + GDP_L2_EPS);
            }
            __syncthreads();
            if (rg == 0) {
                const float inv_k = s_red;
                sk[j][col]      *= inv_k;
                sk[j][col + 64] *= inv_k;
            }
        }
        __syncthreads();

        float g = softplus_f(alpha_raw[h] + dt_val) * a_val;
        if (decay_min < 0.0f) {
            if (g < decay_min) g = decay_min;
            if (g > 0.0f) g = 0.0f;
        }
        const float decay = expf(g);

        // Step j = 0 (with decay on s_reg)
        {
            const float b0 = sigmoid_f(beta_raw[0 * GDP_H_CARD + h]);
            const float v0 = mixed[base_v + (0 * GDP_H_CARD + h) * GDP_V + col];
            float p = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] *= decay;
                p += s_reg[r] * sk[0][row0 + r];
            }
            s_part[rg][col] = p;
            __syncthreads();
            const float pred  = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
            const float delta = b0 * (v0 - pred);
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] += sk[0][row0 + r] * delta;
            }
            __syncthreads();
        }
        // Step j = 1 (no decay)
        {
            const float b1 = sigmoid_f(beta_raw[1 * GDP_H_CARD + h]);
            const float v1 = mixed[base_v + (1 * GDP_H_CARD + h) * GDP_V + col];
            float p = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                p += s_reg[r] * sk[1][row0 + r];
            }
            s_part[rg][col] = p;
            __syncthreads();
            const float pred  = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
            const float delta = b1 * (v1 - pred);
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] += sk[1][row0 + r] * delta;
            }
            __syncthreads();
        }
        // Step j = 2 (no decay, then read out = S^T @ q)
        {
            const float b2 = sigmoid_f(beta_raw[2 * GDP_H_CARD + h]);
            const float v2 = mixed[base_v + (2 * GDP_H_CARD + h) * GDP_V + col];
            float p = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                p += s_reg[r] * sk[2][row0 + r];
            }
            s_part[rg][col] = p;
            __syncthreads();
            const float pred  = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
            const float delta = b2 * (v2 - pred);
            float op = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] += sk[2][row0 + r] * delta;
                op += s_reg[r] * sq[row0 + r];
            }
            __syncthreads();
            s_part[rg][col] = op;
            __syncthreads();
        }

        // Gate * SiLU, per-head RMSNorm over v=64, * ssm_norm (rg == 0, 2-warp DPP)
        float gated = 0.0f;
        if (rg == 0) {
            const float out_v = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
            gated = out_v * silu_f(gate_raw[h * GDP_V + col]);
            float ws = nc_warp_sum(gated * gated);
            if ((col & 31) == 0) s_warp[col >> 5] = ws;
        }
        __syncthreads();
        if (rg == 0) {
            const float inv_rms = rsqrtf((s_warp[0] + s_warp[1]) / (float) GDP_V + rms_eps);
            out_all[(size_t) t * (GDP_H_CARD * GDP_V) + h * GDP_V + col] = gated * inv_rms * sn_val;
        }
        __syncthreads();
    }

    // Store updated state ONCE
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        S[(row0 + r) * GDP_V + col] = s_reg[r];
    }
}

// -----------------------------------------------------------------------------
// 8b. Wave32 Barrier-Free 192-Block GDP Pipeline (zero intra-loop __syncthreads)
//     gdp_state layout: [GDP_H_CARD=12, GDP_V=64, GDP_D=128] (16B coalesced float4)
// -----------------------------------------------------------------------------
// Step A: L2-normalize Q (with 1/sqrt(128)) and K[0..2] inside mixed[B, GDP_C_CARD]
// Grid: (GDP_H_CARD * 4, B), Block: 128 (GDP_D = 128 -> 1 element/thread)
static __global__ void k_gdp_l2norm_batch(float* __restrict__ mixed, int B) {
    (void) B;
    const int tid   = threadIdx.x;  // 0..127 (== d)
    const int vtype = blockIdx.x & 3;
    const int h     = blockIdx.x >> 2;
    const int t     = blockIdx.y;

    const size_t base = (size_t) t * GDP_C_CARD;
    float* vec = (vtype == 0)
        ? (mixed + base + (size_t) h * GDP_D)
        : (mixed + base + (size_t) GDP_H_CARD * GDP_D + (size_t) ((vtype - 1) * GDP_H_CARD + h) * GDP_D);

    const float val = vec[tid];
    float ws = nc_warp_sum(val * val);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();

    float sum_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    float scale  = rsqrtf(sum_sq + GDP_L2_EPS);
    if (vtype == 0) scale *= 0.08838834764831845f;  // 1 / sqrt(128)
    vec[tid] = val * scale;
}

// Step B: Recurrent rank-3 Householder Delta scan across B tokens
// Grid: (GDP_H_CARD=12, GDP_V/4=16) -> 192 blocks, Block: 128 (4 warps = 4 columns/block)
// Each warp (32 lanes) owns (h, col); each lane holds 4 floats S[h, col, lane*4..lane*4+3].
// ZERO __syncthreads() across all B tokens!
static __global__ void k_gdp_scan_wave32(
    const float* __restrict__ mixed,      // [B, GDP_C_CARD] (Q, K already L2-normalized)
    const float* __restrict__ alpha_raw,  // [B, GDP_H_CARD]
    const float* __restrict__ beta_raw,   // [B, GDP_R, GDP_H_CARD]
    const float* __restrict__ ssm_a,      // [GDP_H_CARD]
    const float* __restrict__ dt_b,       // [GDP_H_CARD]
    float decay_min,
    float* __restrict__ state,            // [GDP_H_CARD, GDP_V, GDP_D]
    float* __restrict__ out_raw,          // [B, GDP_H_CARD, GDP_V]
    int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h    = blockIdx.x;
    const int col  = blockIdx.y * 4 + warp;

    const float a_val  = ssm_a[h];
    const float dt_val = dt_b[h];
    float4* state_ptr = reinterpret_cast<float4*>(
        state + ((size_t) h * GDP_V + col) * GDP_D + lane * 4);
    float4 s = *state_ptr;

    const float4* __restrict__ mixed4 = reinterpret_cast<const float4*>(mixed);
    constexpr int K_OFF4 = (GDP_H_CARD * GDP_D) >> 2;
    constexpr int V_OFF  = GDP_H_CARD * GDP_D + GDP_R * GDP_H_CARD * GDP_D;

    for (int t = 0; t < B; ++t) {
        const size_t t_base4 = (size_t) t * (GDP_C_CARD >> 2);
        const float4 qv  = mixed4[t_base4 + h * (GDP_D >> 2) + lane];
        const float4 k0  = mixed4[t_base4 + K_OFF4 + (0 * GDP_H_CARD + h) * (GDP_D >> 2) + lane];
        const float4 k1  = mixed4[t_base4 + K_OFF4 + (1 * GDP_H_CARD + h) * (GDP_D >> 2) + lane];
        const float4 k2  = mixed4[t_base4 + K_OFF4 + (2 * GDP_H_CARD + h) * (GDP_D >> 2) + lane];

        const float* v_base = mixed + (size_t) t * GDP_C_CARD + V_OFF;
        const float v0 = v_base[(0 * GDP_H_CARD + h) * GDP_V + col];
        const float v1 = v_base[(1 * GDP_H_CARD + h) * GDP_V + col];
        const float v2 = v_base[(2 * GDP_H_CARD + h) * GDP_V + col];

        const float b0 = sigmoid_f(beta_raw[(size_t) t * (GDP_R * GDP_H_CARD) + 0 * GDP_H_CARD + h]);
        const float b1 = sigmoid_f(beta_raw[(size_t) t * (GDP_R * GDP_H_CARD) + 1 * GDP_H_CARD + h]);
        const float b2 = sigmoid_f(beta_raw[(size_t) t * (GDP_R * GDP_H_CARD) + 2 * GDP_H_CARD + h]);

        float g = softplus_f(alpha_raw[(size_t) t * GDP_H_CARD + h] + dt_val) * a_val;
        if (decay_min < 0.0f) {
            if (g < decay_min) g = decay_min;
            if (g > 0.0f) g = 0.0f;
        }
        const float decay = expf(g);

        s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
        {
            const float pred = nc_warp_sum(s.x * k0.x + s.y * k0.y + s.z * k0.z + s.w * k0.w);
            const float d = b0 * (v0 - pred);
            s.x = fmaf(k0.x, d, s.x); s.y = fmaf(k0.y, d, s.y);
            s.z = fmaf(k0.z, d, s.z); s.w = fmaf(k0.w, d, s.w);
        }
        {
            const float pred = nc_warp_sum(s.x * k1.x + s.y * k1.y + s.z * k1.z + s.w * k1.w);
            const float d = b1 * (v1 - pred);
            s.x = fmaf(k1.x, d, s.x); s.y = fmaf(k1.y, d, s.y);
            s.z = fmaf(k1.z, d, s.z); s.w = fmaf(k1.w, d, s.w);
        }
        {
            const float pred = nc_warp_sum(s.x * k2.x + s.y * k2.y + s.z * k2.z + s.w * k2.w);
            const float d = b2 * (v2 - pred);
            s.x = fmaf(k2.x, d, s.x); s.y = fmaf(k2.y, d, s.y);
            s.z = fmaf(k2.z, d, s.z); s.w = fmaf(k2.w, d, s.w);
        }
        const float ov = nc_warp_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) {
            out_raw[((size_t) t * GDP_H_CARD + h) * GDP_V + col] = ov;
        }
    }
    *state_ptr = s;
}

// Step C: Gate * SiLU + Per-Head RMSNorm over GDP_V=64 + ssm_norm
// Grid: (GDP_H_CARD=12, B), Block: 64 (GDP_V = 64 -> 2 warps)
static __global__ void k_gdp_out_norm_silu_batch(
    float* __restrict__ out,              // [B, GDP_H_CARD, GDP_V] (in/out)
    const float* __restrict__ gate_raw,   // [B, GDP_H_CARD, GDP_V]
    const float* __restrict__ ssm_norm,   // [GDP_H_CARD, GDP_V]
    float rms_eps) {
    const int tid = threadIdx.x;  // 0..63 (== col)
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const size_t idx = ((size_t) t * GDP_H_CARD + h) * GDP_V + tid;

    const float gated = out[idx] * silu_f(gate_raw[idx]);
    float ws = nc_warp_sum(gated * gated);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float) GDP_V + rms_eps);
    out[idx] = gated * inv_rms * ssm_norm[h * GDP_V + tid];
}

// Fused Step C for B=1 Decode: Gate * SiLU + RMSNorm + direct Q8_1 quantize (2 warps = 2 blocks/head)
// Grid: GDP_H_CARD (12), Block: GDP_V (64) -> eliminates 32 k_quantize_q8_1_batch launches!
static __global__ void k_gdp_out_norm_silu_q8_decode(
    const float* __restrict__ out,        // [GDP_H_CARD, GDP_V]
    const float* __restrict__ gate_raw,   // [GDP_H_CARD, GDP_V]
    const float* __restrict__ ssm_norm,   // [GDP_H_CARD, GDP_V]
    float rms_eps,
    int8_t*      __restrict__ out_xq,     // [GDP_H_CARD * GDP_V]
    float*       __restrict__ out_xd) {   // [GDP_H_CARD * 2]
    const int tid  = threadIdx.x;  // 0..63
    const int warp = tid >> 5;     // 0..1
    const int lane = tid & 31;
    const int h    = blockIdx.x;
    const int idx  = h * GDP_V + tid;

    const float gated = out[idx] * silu_f(gate_raw[idx]);
    float ws = nc_warp_sum(gated * gated);
    __shared__ float s_w[2];
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float) GDP_V + rms_eps);
    const float val = gated * inv_rms * ssm_norm[idx];

    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, o);
        if (other > amax) amax = other;
    }
    const float d     = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_xq[idx] = (int8_t) __float2int_rn(val * inv_d);
    if (lane == 0) out_xd[h * 2 + warp] = d;
}

// Mega-Fused GDP Conv1D+SiLU + Q/K L2-norm + Wave32 r=3 Recurrent Scan + Gate*SiLU + RMSNorm + Q8_1 Quantize (B=1 Decode)
// Eliminates 64 kernel launches & all global gdp_mixed/gdp_out traffic across 32 GDP layers!
// Grid: GDP_H_CARD (12), Block: 512 (16 warps: 4 V-cols/warp, 8 lanes/col -> 4x32-bit coalesced state loads)
static __global__ void k_gdp_fused_decode(
    float*       __restrict__ conv_state,   // [3, GDP_C_CARD]
    const float* __restrict__ conv_w,       // [GDP_C_CARD, 4]
    const float* __restrict__ in_qkv,       // [GDP_C_CARD]
    const float* __restrict__ alpha_raw,    // [GDP_H_CARD]
    const float* __restrict__ beta_raw,     // [GDP_R, GDP_H_CARD]
    const float* __restrict__ ssm_a,        // [GDP_H_CARD]
    const float* __restrict__ dt_b,         // [GDP_H_CARD]
    float decay_min,
    float*       __restrict__ state,        // [GDP_H_CARD, GDP_V, GDP_D]
    const float* __restrict__ gate_raw,     // [GDP_H_CARD, GDP_V]
    const float* __restrict__ ssm_norm,     // [GDP_H_CARD, GDP_V]
    float rms_eps,
    int8_t*      __restrict__ out_xq,       // [GDP_H_CARD, GDP_V]
    float*       __restrict__ out_xd) {     // [GDP_H_CARD, 2]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int h    = blockIdx.x;

    __shared__ float s_qk[4][GDP_D];
    __shared__ float s_v[GDP_R][GDP_V];
    __shared__ float s_l2w[16];
    __shared__ float s_out[GDP_V];

    // Step 1: Conv1D + SiLU on Q(0), K0..K2(1..3) across 512 threads + V0..V2 across tids 0..191
    constexpr int BASE_K = GDP_H_CARD * GDP_D;
    constexpr int BASE_V = BASE_K + GDP_R * GDP_H_CARD * GDP_D;
    const int kind_qk = tid >> 7;  // 0..3
    const int d_qk    = tid & 127; // 0..127
    const int c_qk    = (kind_qk == 0)
                      ? (h * GDP_D + d_qk)
                      : (BASE_K + ((kind_qk - 1) * GDP_H_CARD + h) * GDP_D + d_qk);
    float qk_val;
    {
        const float s0 = conv_state[0 * GDP_C_CARD + c_qk];
        const float s1 = conv_state[1 * GDP_C_CARD + c_qk];
        const float s2 = conv_state[2 * GDP_C_CARD + c_qk];
        const float s3 = in_qkv[c_qk];
        const float acc = s0 * conv_w[c_qk * 4 + 0]
                        + s1 * conv_w[c_qk * 4 + 1]
                        + s2 * conv_w[c_qk * 4 + 2]
                        + s3 * conv_w[c_qk * 4 + 3];
        qk_val = silu_f(acc);
        conv_state[0 * GDP_C_CARD + c_qk] = s1;
        conv_state[1 * GDP_C_CARD + c_qk] = s2;
        conv_state[2 * GDP_C_CARD + c_qk] = s3;
    }
    const float ws_qk = nc_warp_sum(qk_val * qk_val);
    if (lane == 0) s_l2w[warp] = ws_qk;

    if (tid < GDP_R * GDP_V) {
        const int r  = tid >> 6;  // 0..2
        const int vc = tid & 63;  // 0..63
        const int cv = BASE_V + (r * GDP_H_CARD + h) * GDP_V + vc;
        const float s0 = conv_state[0 * GDP_C_CARD + cv];
        const float s1 = conv_state[1 * GDP_C_CARD + cv];
        const float s2 = conv_state[2 * GDP_C_CARD + cv];
        const float s3 = in_qkv[cv];
        const float acc = s0 * conv_w[cv * 4 + 0]
                        + s1 * conv_w[cv * 4 + 1]
                        + s2 * conv_w[cv * 4 + 2]
                        + s3 * conv_w[cv * 4 + 3];
        s_v[r][vc] = silu_f(acc);
        conv_state[0 * GDP_C_CARD + cv] = s1;
        conv_state[1 * GDP_C_CARD + cv] = s2;
        conv_state[2 * GDP_C_CARD + cv] = s3;
    }
    __syncthreads();

    {
        const int wbase = kind_qk * 4;
        const float ss = s_l2w[wbase + 0] + s_l2w[wbase + 1] + s_l2w[wbase + 2] + s_l2w[wbase + 3];
        float scale = rsqrtf(ss + GDP_L2_EPS);
        if (kind_qk == 0) scale *= 0.08838834764831845f;
        s_qk[kind_qk][d_qk] = qk_val * scale;
    }
    __syncthreads();

    // Step 2: Scan [V=64, D=128]: 16 warps x 4 V-cols/warp, 8 lanes/col (d = sub*4 + j*32, 4x float4/thread)
    const int sub = lane & 7;    // 0..7
    const int vc  = lane >> 3;   // 0..3
    const int col = warp * 4 + vc;
    auto sub8_sum = [&](float x) -> float {
        x += __shfl_xor_sync(0xffffffffu, x, 4);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        return x;
    };

    const float b0 = sigmoid_f(beta_raw[0 * GDP_H_CARD + h]);
    const float b1 = sigmoid_f(beta_raw[1 * GDP_H_CARD + h]);
    const float b2 = sigmoid_f(beta_raw[2 * GDP_H_CARD + h]);
    float g = softplus_f(alpha_raw[h] + dt_b[h]) * ssm_a[h];
    if (decay_min < 0.0f) {
        if (g < decay_min) g = decay_min;
        if (g > 0.0f) g = 0.0f;
    }
    const float decay = expf(g);

    float4* st4 = reinterpret_cast<float4*>(state + ((size_t) h * GDP_V + col) * GDP_D);
    float4 s[4];
    float4 q[4], k0[4], k1[4], k2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx4 = sub + j * 8;
        s[j]  = st4[idx4];
        q[j]  = reinterpret_cast<const float4*>(&s_qk[0][0])[idx4];
        k0[j] = reinterpret_cast<const float4*>(&s_qk[1][0])[idx4];
        k1[j] = reinterpret_cast<const float4*>(&s_qk[2][0])[idx4];
        k2[j] = reinterpret_cast<const float4*>(&s_qk[3][0])[idx4];
        s[j].x *= decay; s[j].y *= decay; s[j].z *= decay; s[j].w *= decay;
    }
    {
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot += s[j].x * k0[j].x + s[j].y * k0[j].y + s[j].z * k0[j].z + s[j].w * k0[j].w;
        const float dv = b0 * (s_v[0][col] - sub8_sum(dot));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j].x = fmaf(k0[j].x, dv, s[j].x); s[j].y = fmaf(k0[j].y, dv, s[j].y);
            s[j].z = fmaf(k0[j].z, dv, s[j].z); s[j].w = fmaf(k0[j].w, dv, s[j].w);
        }
    }
    {
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot += s[j].x * k1[j].x + s[j].y * k1[j].y + s[j].z * k1[j].z + s[j].w * k1[j].w;
        const float dv = b1 * (s_v[1][col] - sub8_sum(dot));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j].x = fmaf(k1[j].x, dv, s[j].x); s[j].y = fmaf(k1[j].y, dv, s[j].y);
            s[j].z = fmaf(k1[j].z, dv, s[j].z); s[j].w = fmaf(k1[j].w, dv, s[j].w);
        }
    }
    {
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dot += s[j].x * k2[j].x + s[j].y * k2[j].y + s[j].z * k2[j].z + s[j].w * k2[j].w;
        const float dv = b2 * (s_v[2][col] - sub8_sum(dot));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s[j].x = fmaf(k2[j].x, dv, s[j].x); s[j].y = fmaf(k2[j].y, dv, s[j].y);
            s[j].z = fmaf(k2[j].z, dv, s[j].z); s[j].w = fmaf(k2[j].w, dv, s[j].w);
        }
    }
    float ov_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        st4[sub + j * 8] = s[j];
        ov_dot += s[j].x * q[j].x + s[j].y * q[j].y + s[j].z * q[j].z + s[j].w * q[j].w;
    }
    const float ov = sub8_sum(ov_dot);
    if (sub == 0) {
        const int gidx = h * GDP_V + col;
        s_out[col] = ov * silu_f(gate_raw[gidx]);
    }
    __syncthreads();

    // Step 3: Per-Head RMSNorm + direct Q8_1 Quantize (tids 0..63 = 2 exact warps = 2 Q8_1 blocks)
    __shared__ float s_nw[2];
    float gated = 0.0f;
    if (tid < GDP_V) {
        gated = s_out[tid];
        const float wgs = nc_warp_sum(gated * gated);
        if (lane == 0) s_nw[warp] = wgs;
    }
    __syncthreads();
    if (tid < GDP_V) {
        const float inv_rms = rsqrtf((s_nw[0] + s_nw[1]) / (float) GDP_V + rms_eps);
        const int gidx = h * GDP_V + tid;
        const float val = gated * inv_rms * ssm_norm[gidx];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[gidx] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[h * 2 + warp] = dq;
    }
}

// Fused GDP Conv1D+SiLU + Q/K L2-norm for B=1 Decode (eliminates separate k_gdp_l2norm_batch!)
// Grid: GDP_H_CARD * 7 = 84 blocks, Block: 128 (0..47 -> Q & K[0..2] norm; 48..83 -> V[0..2] 64-dim)
static __global__ void k_gdp_conv1d_l2norm_decode(
    float*       __restrict__ conv_state,
    const float* __restrict__ conv_w,
    const float* __restrict__ in_qkv,
    float*       __restrict__ out_mixed) {
    const int tid  = threadIdx.x;
    const int h    = blockIdx.x % GDP_H_CARD;
    const int kind = blockIdx.x / GDP_H_CARD;
    if (kind >= 4 && tid >= GDP_V) return;

    const int base_k = GDP_H_CARD * GDP_D;
    const int base_v = base_k + GDP_R * GDP_H_CARD * GDP_D;
    const int c = (kind == 0) ? (h * GDP_D + tid)
                : (kind < 4)  ? (base_k + ((kind - 1) * GDP_H_CARD + h) * GDP_D + tid)
                              : (base_v + ((kind - 4) * GDP_H_CARD + h) * GDP_V + tid);

    const float s0 = conv_state[0 * GDP_C_CARD + c];
    const float s1 = conv_state[1 * GDP_C_CARD + c];
    const float s2 = conv_state[2 * GDP_C_CARD + c];
    const float s3 = in_qkv[c];
    const float acc = s0 * conv_w[c * 4 + 0]
                    + s1 * conv_w[c * 4 + 1]
                    + s2 * conv_w[c * 4 + 2]
                    + s3 * conv_w[c * 4 + 3];
    const float val = silu_f(acc);
    conv_state[0 * GDP_C_CARD + c] = s1;
    conv_state[1 * GDP_C_CARD + c] = s2;
    conv_state[2 * GDP_C_CARD + c] = s3;

    if (kind >= 4) {
        out_mixed[c] = val;
        return;
    }

    float ws = nc_warp_sum(val * val);
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = ws;
    __syncthreads();
    float scale = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) + GDP_L2_EPS);
    if (kind == 0) scale *= 0.08838834764831845f;
    out_mixed[c] = val * scale;
}

// Fused P2P Push AllReduce reducing [0..N-1] upd and 5-part MoE down [N..N+MOE_LATENT-1] (eliminates k_mxfp4_moe_down_reduce!)
// Grid: 15 blocks (15 * 256 = 3840 == N + MOE_LATENT), Block: 256
static __global__ void k_p2p_allreduce_f32_moe_decode(
    float*          __restrict__ upd,
    const float*    __restrict__ part_dn,
    int card,
    float*          __restrict__ my_buf,
    float*          __restrict__ peer_buf,
    uint64_t*       __restrict__ my_fl,
    uint64_t*       __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t*       __restrict__ d_err) {
    const int bx = blockIdx.x;
    const int i  = bx * 256 + threadIdx.x;
    float lv = 0.0f;
    if (i < N) {
        lv = upd[i];
    } else if (i < N + MOE_LATENT) {
        const int r = i - N;
        lv = part_dn[0 * MOE_LATENT + r]
           + part_dn[1 * MOE_LATENT + r]
           + part_dn[2 * MOE_LATENT + r]
           + part_dn[3 * MOE_LATENT + r]
           + part_dn[4 * MOE_LATENT + r];
    }

    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    if (i < N + MOE_LATENT) {
        *reinterpret_cast<volatile float*>(p_dst + i) = lv;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if ((*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) || i >= N + MOE_LATENT) return;

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
    upd[i] = (card == 0) ? (lv + rp) : (rp + lv);
}

// Fused P2P Push AllReduce for MoE layers + RMSNorm + Direct Q8_1 Quantize for MOE_LATENT=768
// Grid: 1 block, Block: 1024 (SINGLE __threadfence_system & SINGLE PCIe flag roundtrip!)
// - Threads 0..1023 handle upd[0..3071] (3 elements/thread)
// - Threads 0..767 (24 full warps = 24 Q8_1 blocks) reduce part_dn[0..4][768], RMSNorm, and quantize into lat_xq/lat_xd
static __global__ void k_p2p_allreduce_f32_moe_latent_q8_decode(
    float*          __restrict__ upd,
    const float*    __restrict__ part_dn,
    const float*    __restrict__ routed_norm,
    float eps,
    int8_t*         __restrict__ lat_xq,
    float*          __restrict__ lat_xd,
    int card,
    float*          __restrict__ my_buf,
    float*          __restrict__ peer_buf,
    uint64_t*       __restrict__ my_fl,
    uint64_t*       __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t*       __restrict__ d_err) {
    const int tid  = threadIdx.x;
    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride;

    float lv_u[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 1024;
        const float v = upd[i];
        lv_u[k] = v;
        *reinterpret_cast<volatile float*>(p_dst + i) = v;
    }
    float lv_m = 0.0f;
    if (tid < MOE_LATENT) {
        lv_m = part_dn[0 * MOE_LATENT + tid]
             + part_dn[1 * MOE_LATENT + tid]
             + part_dn[2 * MOE_LATENT + tid]
             + part_dn[3 * MOE_LATENT + tid]
             + part_dn[4 * MOE_LATENT + tid];
        *reinterpret_cast<volatile float*>(p_dst + N + tid) = lv_m;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 1024;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
        upd[i] = (card == 0) ? (lv_u[k] + rp) : (rp + lv_u[k]);
    }

    __shared__ float s_ss[24];
    __shared__ float s_inv;
    float val_m = 0.0f;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < MOE_LATENT) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + N + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + N + tid);
#endif
        val_m = (card == 0) ? (lv_m + rp) : (rp + lv_m);
        const float ws = nc_warp_sum(val_m * val_m);
        if (lane == 0) s_ss[warp] = ws;
    }
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 24; ++w) ss += s_ss[w];
        s_inv = rsqrtf(ss / (float) MOE_LATENT + eps);
    }
    __syncthreads();

    if (tid < MOE_LATENT) {
        const float qv = val_m * s_inv * routed_norm[tid];
        float amax = fabsf(qv);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        lat_xq[tid] = (int8_t) __float2int_rn(qv * inv_d);
        if (lane == 0) lat_xd[warp] = dq;
    }
}

// -----------------------------------------------------------------------------
// 8c. Zero-CPU-Sync GPU-to-GPU P2P Push AllReduce (dual-card HIP, double-buffered)
// -----------------------------------------------------------------------------
static __global__ void k_inc_u64(uint64_t* __restrict__ seq) {
    if (threadIdx.x == 0) ++(*seq);
}

// Exact FP32 P2P Push AllReduce (used for B <= 8 decode / tiny batch)
static __global__ void k_p2p_allreduce_f32(
    float* __restrict__ x,
    int count,
    int card,
    float* __restrict__ my_buf,
    float* __restrict__ peer_buf,
    uint64_t* __restrict__ my_fl,
    uint64_t* __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t* __restrict__ d_err) {
    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int bx = blockIdx.x;
    const int nb = gridDim.x;
    const int chunk = (count + nb - 1) / nb;
    const int e0 = bx * chunk;
    const int e1 = (e0 + chunk < count) ? (e0 + chunk) : count;

    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        *reinterpret_cast<volatile float*>(p_dst + e) = x[e];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + e);
#endif
        const float lv = x[e];
        x[e] = (card == 0) ? (lv + rp) : (rp + lv);
    }
}

// Fused FP32 P2P Push AllReduce + HC residual write (B=1 decode Attn/GDP/dense: Grid = 12, Block = 256, N=3072)
static __global__ void k_p2p_allreduce_f32_hc_write(
    float* __restrict__ streams,          // [HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float* __restrict__ upd,        // [N] partial card contribution
    int card,
    float* __restrict__ my_buf,
    float* __restrict__ peer_buf,
    uint64_t* __restrict__ my_fl,
    uint64_t* __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t* __restrict__ d_err) {
    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int bx = blockIdx.x;
    const int i  = bx * blockDim.x + threadIdx.x;

    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    float lv = 0.0f;
    if (i < N) {
        lv = upd[i];
        *reinterpret_cast<volatile float*>(p_dst + i) = lv;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if ((*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) || i >= N) return;

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
    const float u  = (card == 0) ? (lv + rp) : (rp + lv);
    const float s0 = streams[0 * N + i];
    const float s1 = streams[1 * N + i];
    const float s2 = streams[2 * N + i];
    streams[0 * N + i] = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * u;
    streams[1 * N + i] = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * u;
    streams[2 * N + i] = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * u;
}

// Single-Block Single-Flag FP32 P2P Push AllReduce + HC residual write (B=1 decode: Grid = 1, Block = 1024, N=3072 -> 3 elems/thread)
static __global__ void k_p2p_allreduce_f32_hc_write_1blk(
    float* __restrict__ streams,          // [HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float* __restrict__ upd,        // [N] partial card contribution
    int card,
    float* __restrict__ my_buf,
    float* __restrict__ peer_buf,
    uint64_t* __restrict__ my_fl,
    uint64_t* __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t* __restrict__ d_err) {
    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int tid = threadIdx.x;

    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride;

    float lv[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 1024;
        const float v = upd[i];
        lv[k] = v;
        *reinterpret_cast<volatile float*>(p_dst + i) = v;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 1024;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
        const float u  = (card == 0) ? (lv[k] + rp) : (rp + lv[k]);
        const float s0 = streams[0 * N + i];
        const float s1 = streams[1 * N + i];
        const float s2 = streams[2 * N + i];
        streams[0 * N + i] = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * u;
        streams[1 * N + i] = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * u;
        streams[2 * N + i] = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * u;
    }
}

// Ultra-Fused P2P Push AllReduce + HC residual write + NEXT HC-Read + RMSNorm + Q8_1 Quantize (B=1 Decode, Grid=1, Block=1024)
// Eliminates separate k_hc_read_rmsnorm_q8_decode kernel launch + global streams re-read after Attn/GDP/Dense FFN!
static __global__ void k_p2p_allreduce_f32_hc_write_rmsnorm_1blk(
    float*       __restrict__ streams,    // [HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float* __restrict__ upd,        // [N]
    HcVec3 rd_w,
    const float* __restrict__ norm,       // [N]
    float eps,
    float*       __restrict__ out_f32,    // [N]
    int8_t*      __restrict__ out_xq,     // [N]
    float*       __restrict__ out_xd,     // [N / 32]
    int card,
    float*       __restrict__ my_buf,
    float*       __restrict__ peer_buf,
    uint64_t*    __restrict__ my_fl,
    uint64_t*    __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t*    __restrict__ d_err) {
    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..31
    const int lane = tid & 31;   // 0..31

    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride;

    float lv[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = (k * 32 + warp) * 32 + lane;
        const float v = upd[i];
        lv[k] = v;
        *reinterpret_cast<volatile float*>(p_dst + i) = v;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    float rv[3];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = (k * 32 + warp) * 32 + lane;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
        const float u  = (card == 0) ? (lv[k] + rp) : (rp + lv[k]);
        const float s0 = streams[0 * N + i];
        const float s1 = streams[1 * N + i];
        const float s2 = streams[2 * N + i];
        const float n0 = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * u;
        const float n1 = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * u;
        const float n2 = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * u;
        streams[0 * N + i] = n0;
        streams[1 * N + i] = n1;
        streams[2 * N + i] = n2;
        const float r = rd_w.v[0] * n0 + rd_w.v[1] * n1 + rd_w.v[2] * n2;
        rv[k] = r;
        ss += r * r;
    }

    __shared__ float s_ss[32];
    const float wsum = nc_warp_sum(ss);
    if (lane == 0) s_ss[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        const float tot = nc_warp_sum(s_ss[lane]);
        if (lane == 0) s_ss[0] = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float inv = s_ss[0];

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int b = k * 32 + warp;
        const int i = b * 32 + lane;
        const float val = rv[k] * inv * norm[i];
        out_f32[i] = val;
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[i] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[b] = dq;
    }
}

// Ultra-Fused P2P Push AllReduce + HC residual write + NEXT LAYER PAIR HC-Read (attn + moe shortcut) + RMSNorm + Q8_1 (Grid=1, Block=1024)
static __global__ void k_p2p_allreduce_f32_hc_write_rmsnorm_pair_1blk(
    float*       __restrict__ streams,    // [HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float* __restrict__ upd,        // [N]
    HcVec3 rd_w0,
    const float* __restrict__ norm0,      // [N]
    float*       __restrict__ out0_f32,   // [N]
    int8_t*      __restrict__ out0_xq,    // [N]
    float*       __restrict__ out0_xd,    // [N / 32]
    HcVec3 rd_w1,
    const float* __restrict__ norm1,      // [N]
    float*       __restrict__ out1_f32,   // [N]
    int8_t*      __restrict__ out1_xq,    // [N]
    float*       __restrict__ out1_xd,    // [N / 32]
    float eps,
    int card,
    float*       __restrict__ my_buf,
    float*       __restrict__ peer_buf,
    uint64_t*    __restrict__ my_fl,
    uint64_t*    __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t*    __restrict__ d_err) {
    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride;

    float lv[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = (k * 32 + warp) * 32 + lane;
        const float v = upd[i];
        lv[k] = v;
        *reinterpret_cast<volatile float*>(p_dst + i) = v;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    float rv0[3], rv1[3];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = (k * 32 + warp) * 32 + lane;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
        const float u  = (card == 0) ? (lv[k] + rp) : (rp + lv[k]);
        const float s0 = streams[0 * N + i];
        const float s1 = streams[1 * N + i];
        const float s2 = streams[2 * N + i];
        const float n0 = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * u;
        const float n1 = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * u;
        const float n2 = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * u;
        streams[0 * N + i] = n0;
        streams[1 * N + i] = n1;
        streams[2 * N + i] = n2;
        const float r0 = rd_w0.v[0] * n0 + rd_w0.v[1] * n1 + rd_w0.v[2] * n2;
        const float r1 = rd_w1.v[0] * n0 + rd_w1.v[1] * n1 + rd_w1.v[2] * n2;
        rv0[k] = r0;
        rv1[k] = r1;
        ss0 += r0 * r0;
        ss1 += r1 * r1;
    }

    __shared__ float2 s_ss[32];
    const float w0 = nc_warp_sum(ss0);
    const float w1 = nc_warp_sum(ss1);
    if (lane == 0) s_ss[warp] = make_float2(w0, w1);
    __syncthreads();
    if (warp == 0) {
        const float2 wv = s_ss[lane];
        const float tot0 = nc_warp_sum(wv.x);
        const float tot1 = nc_warp_sum(wv.y);
        if (lane == 0) s_ss[0] = make_float2(rsqrtf(tot0 / (float) N + eps), rsqrtf(tot1 / (float) N + eps));
    }
    __syncthreads();
    const float2 inv = s_ss[0];

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int b = k * 32 + warp;
        const int i = b * 32 + lane;
        const float v0 = rv0[k] * inv.x * norm0[i];
        const float v1 = rv1[k] * inv.y * norm1[i];
        out0_f32[i] = v0;
        out1_f32[i] = v1;
        float a0 = fabsf(v0), a1 = fabsf(v1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        out0_xq[i] = (int8_t) __float2int_rn(v0 * ((a0 > 0.0f) ? (127.0f / a0) : 0.0f));
        out1_xq[i] = (int8_t) __float2int_rn(v1 * ((a1 > 0.0f) ? (127.0f / a1) : 0.0f));
        if (lane == 0) {
            out0_xd[b] = a0 * (1.0f / 127.0f);
            out1_xd[b] = a1 * (1.0f / 127.0f);
        }
    }
}

// Packed __half2 P2P Push AllReduce (Prefill B >= 8: halves PCIe payload)
static __global__ void k_p2p_allreduce_f16(
    float* __restrict__ x,
    int count,  // must be even
    int card,
    float* __restrict__ my_buf,
    float* __restrict__ peer_buf,
    uint64_t* __restrict__ my_fl,
    uint64_t* __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t* __restrict__ d_err) {
    const uint64_t tag  = (*d_seq) * 256ULL + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int n2    = count >> 1;
    const int bx    = blockIdx.x;
    const int nb    = gridDim.x;
    const int chunk = (n2 + nb - 1) / nb;
    const int e0    = bx * chunk;
    const int e1    = (e0 + chunk < n2) ? (e0 + chunk) : n2;

    uint32_t* p_dst = reinterpret_cast<uint32_t*>(peer_buf + slot * (size_t) slot_stride);
    const uint32_t* m_src = reinterpret_cast<const uint32_t*>(my_buf + slot * (size_t) slot_stride);
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    float2* x2 = reinterpret_cast<float2*>(x);
    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        const float2 v = x2[e];
        const __half2 h = __floats2half2_rn(v.x, v.y);
        uint32_t bits;
        __builtin_memcpy(&bits, &h, 4);
        *reinterpret_cast<volatile uint32_t*>(p_dst + e) = bits;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 200000000LL) {
                atomicOr(d_err, 1u);
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const uint32_t rb = __hip_atomic_load(m_src + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const uint32_t rb = *reinterpret_cast<const volatile uint32_t*>(m_src + e);
#endif
        __half2 rh;
        __builtin_memcpy(&rh, &rb, 4);
        const float2 vp = __half22float2(rh);
        const float2 vs = x2[e];
        x2[e] = (card == 0) ? make_float2(vs.x + vp.x, vs.y + vp.y) : make_float2(vp.x + vs.x, vp.y + vs.y);
    }
}

// -----------------------------------------------------------------------------
// 9. NoPE MQA + Lightning Indexer (DSA) kernels (batched store + causal attn)
// -----------------------------------------------------------------------------
static __global__ void k_mqa_store_kv_batch(
    const float* __restrict__ k_cur,      // [B, HD=256]
    const float* __restrict__ v_cur,      // [B, HD=256]
    const float* __restrict__ k_idx_cur,  // [B, IDX_DIM=128]
    __half* __restrict__ k_cache,         // [max_ctx, HD]
    __half* __restrict__ v_cache,         // [max_ctx, HD]
    __half* __restrict__ k_idx_cache,     // [max_ctx, IDX_DIM]
    int pos0) {
    const int t = blockIdx.x;
    const int i = threadIdx.x;
    const int pos = pos0 + t;
    if (i < HD) {
        k_cache[(size_t) pos * HD + i] = __float2half(k_cur[(size_t) t * HD + i]);
        v_cache[(size_t) pos * HD + i] = __float2half(v_cur[(size_t) t * HD + i]);
    }
    if (i < IDX_DIM) {
        k_idx_cache[(size_t) pos * IDX_DIM + i] = __float2half(k_idx_cur[(size_t) t * IDX_DIM + i]);
    }
}

// Device-pos Decode KV store (HIP Graph invariant): Grid = 1, Block = 256
static __global__ void k_mqa_store_kv_decode(
    const float* __restrict__ k_cur,
    const float* __restrict__ v_cur,
    const float* __restrict__ k_idx_cur,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    __half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ d_pos) {
    const int i   = threadIdx.x;
    const int pos = *d_pos;
    if (i < HD) {
        k_cache[(size_t) pos * HD + i] = __float2half(k_cur[i]);
        v_cache[(size_t) pos * HD + i] = __float2half(v_cur[i]);
    }
    if (i < IDX_DIM) {
        k_idx_cache[(size_t) pos * IDX_DIM + i] = __float2half(k_idx_cur[i]);
    }
}

// Fused idx_k LayerNorm (128 dim) + KV + K_idx store for B=1 Decode: Grid = 1, Block = 256
static __global__ void k_mqa_ln_store_kv_decode(
    const float* __restrict__ k_cur,      // [HD=256]
    const float* __restrict__ v_cur,      // [HD=256]
    const float* __restrict__ idx_k_raw,  // [IDX_DIM=128]
    const float* __restrict__ ln_w,       // [IDX_DIM=128]
    const float* __restrict__ ln_b,       // [IDX_DIM=128]
    float ln_eps,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    __half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ d_pos) {
    const int i    = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;
    const int pos  = *d_pos;

    k_cache[(size_t) pos * HD + i] = __float2half(k_cur[i]);
    v_cache[(size_t) pos * HD + i] = __float2half(v_cur[i]);

    const float xv = (i < IDX_DIM) ? idx_k_raw[i] : 0.0f;
    const float ws_sum = nc_warp_sum(xv);
    __shared__ float s_w[4];
    if (i < IDX_DIM && lane == 0) s_w[warp] = ws_sum;
    __syncthreads();

    float d = 0.0f;
    if (i < IDX_DIM) {
        const float mean = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float) IDX_DIM;
        d = xv - mean;
    }
    const float ws_var = nc_warp_sum(d * d);
    if (i < IDX_DIM && lane == 0) s_w[warp] = ws_var;
    __syncthreads();

    if (i < IDX_DIM) {
        const float var = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float) IDX_DIM;
        const float inv = rsqrtf(var + ln_eps);
        k_idx_cache[(size_t) pos * IDX_DIM + i] = __float2half(d * inv * ln_w[i] + ln_b[i]);
    }
}

// Co-launched long_ctx KV+K_idx LN store (bx==0) & idx_q LayerNorm+Q8_1 (bx==1): Grid = 2, Block = 512
static __global__ void k_mqa_ln_store_kv_and_idx_q_ln_q8_decode(
    const float* __restrict__ k_cur,      // [HD=256]
    const float* __restrict__ v_cur,      // [HD=256]
    const float* __restrict__ idx_k_raw,  // [IDX_DIM=128]
    const float* __restrict__ ik_ln_w,    // [IDX_DIM=128]
    const float* __restrict__ ik_ln_b,    // [IDX_DIM=128]
    __half*      __restrict__ k_cache,
    __half*      __restrict__ v_cache,
    __half*      __restrict__ k_idx_cache,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ x,          // [N]
    const float* __restrict__ iq_ln_w,    // [N]
    const float* __restrict__ iq_ln_b,    // [N]
    float ln_eps,
    int8_t*      __restrict__ out_xq,     // [N]
    float*       __restrict__ out_xd,     // [N / 32]
    uint32_t*    __restrict__ idx_hist = nullptr,
    uint32_t*    __restrict__ idx_meta = nullptr) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == 0) {
        const int pos = *d_pos;
        if (tid < HD) {
            k_cache[(size_t) pos * HD + tid] = __float2half(k_cur[tid]);
            v_cache[(size_t) pos * HD + tid] = __float2half(v_cur[tid]);
        }
        if (idx_hist) {
            #pragma unroll
            for (int b = tid; b < 2048; b += 512) idx_hist[b] = 0u;
        }
        if (idx_meta && tid < 4) idx_meta[tid] = 0u;
        const float xv = (tid < IDX_DIM) ? idx_k_raw[tid] : 0.0f;
        const float ws_sum = nc_warp_sum(xv);
        __shared__ float s_w[4];
        if (tid < IDX_DIM && lane == 0) s_w[warp] = ws_sum;
        __syncthreads();

        float d = 0.0f;
        if (tid < IDX_DIM) {
            const float mean = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float) IDX_DIM;
            d = xv - mean;
        }
        const float ws_var = nc_warp_sum(d * d);
        if (tid < IDX_DIM && lane == 0) s_w[warp] = ws_var;
        __syncthreads();

        if (tid < IDX_DIM) {
            const float var = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) / (float) IDX_DIM;
            const float inv = rsqrtf(var + ln_eps);
            k_idx_cache[(size_t) pos * IDX_DIM + tid] = __float2half(d * inv * ik_ln_w[tid] + ik_ln_b[tid]);
        }
        return;
    }

    float rv[6];
    float s = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int i = (warp + bi * 16) * 32 + lane;
        const float v = x[i];
        rv[bi] = v;
        s += v;
    }
    const float mean = nc_block_sum_512(s) / (float) N;
    float sv = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const float d = rv[bi] - mean;
        rv[bi] = d;
        sv += d * d;
    }
    const float inv = rsqrtf(nc_block_sum_512(sv) / (float) N + ln_eps);
    #pragma unroll
    for (int bi = 0; bi < 6; ++bi) {
        const int b = warp + bi * 16;
        const int i = b * 32 + lane;
        const float val = rv[bi] * inv * iq_ln_w[i] + iq_ln_b[i];
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[i] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[b] = dq;
    }
}

// Persistent-grid Lightning Indexer scores for B=1 Decode (HIP Graph invariant, reads *d_pos):
// Grid = 256, Block = 128 (4 warps/block = 1024 persistent warps)
static __global__ void k_indexer_scores_decode(
    const float* __restrict__ q_idx,      // [IDX_HEADS=4, IDX_DIM=128]
    const float* __restrict__ w_idx,      // [IDX_HEADS=4]
    const __half* __restrict__ k_idx_cache,
    float* __restrict__ scores,
    const int32_t* __restrict__ d_pos) {
    const int n_kv = *d_pos + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s0   = blockIdx.x * 4 + warp;
    const int step = gridDim.x * 4;
    if (s0 >= n_kv) return;

    float q0[IDX_HEADS], q1[IDX_HEADS], q2[IDX_HEADS], q3[IDX_HEADS], wi[IDX_HEADS];
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float* qh = q_idx + (size_t) h * IDX_DIM;
        q0[h] = qh[lane + 0];
        q1[h] = qh[lane + 32];
        q2[h] = qh[lane + 64];
        q3[h] = qh[lane + 96];
        wi[h] = w_idx[h];
    }
    for (int s = s0; s < n_kv; s += step) {
        const __half* ks = k_idx_cache + (size_t) s * IDX_DIM;
        const float k0 = __half2float(ks[lane + 0]);
        const float k1 = __half2float(ks[lane + 32]);
        const float k2 = __half2float(ks[lane + 64]);
        const float k3 = __half2float(ks[lane + 96]);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float dot = q0[h] * k0 + q1[h] * k1 + q2[h] * k2 + q3[h] * k3;
            dot = nc_warp_sum(dot);
            total += wi[h] * ((dot > 0.0f) ? dot : 0.0f);
        }
        if (lane == 0) scores[s] = total;
    }
}

static __device__ __forceinline__ uint32_t nc_float_to_ord_u32(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, 4);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN sorts lowest
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Fast 1024-thread Device-pos Radix Top-2048 for B=1 Decode (4-way striped histogram + parallel scan):
// Grid = 1, Block = 1024
static __global__ void k_indexer_topk_decode(
    const float* __restrict__ scores_all,
    const int32_t* __restrict__ d_pos,
    int32_t* __restrict__ out_topk) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int stripe = tid & 3;
    const int n_kv   = *d_pos + 1;
    if (n_kv <= IDX_TOP_K) {
        for (int i = tid; i < n_kv; i += 1024) out_topk[i] = i;
        return;
    }
    __shared__ uint32_t s_hist[4][256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_warp_off[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_krem;
    __shared__ uint32_t s_wpos;
    if (tid == 0) {
        s_prefix = 0u;
        s_krem   = (uint32_t) IDX_TOP_K;
        s_wpos   = 0u;
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid >> 8][tid & 255] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (int base = 0; base < n_kv; base += 1024) {
            const int i = base + tid;
            const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(scores_all[i]) : 0u;
            const bool active = (i < n_kv) && ((u & mask) == pref);
            const uint32_t act_m = __ballot_sync(0xffffffffu, active);
            if (act_m) {
                const int first_lane = __ffs(act_m) - 1;
                const uint32_t bkt = (u >> shift) & 0xFFu;
                const uint32_t b0  = __shfl_sync(0xffffffffu, bkt, first_lane);
                if (__ballot_sync(0xffffffffu, active && (bkt != b0)) == 0u) {
                    if (lane == first_lane) atomicAdd(&s_hist[stripe][b0], (uint32_t) __popc(act_m));
                } else if (active) {
                    atomicAdd(&s_hist[stripe][bkt], 1u);
                }
            }
        }
        __syncthreads();
        uint32_t val = 0u, b_cnt = 0u, b_rev = 0u;
        const int w  = tid >> 5;
        const int ln = tid & 31;
        if (tid < 256) {
            b_rev = (uint32_t) (255 - tid);
            b_cnt = s_hist[0][b_rev] + s_hist[1][b_rev] + s_hist[2][b_rev] + s_hist[3][b_rev];
            val   = b_cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, val, off);
                if (ln >= off) val += up;
            }
            if (ln == 31) s_warp_tot[w] = val;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ex = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_warp_off[k] = ex;
                ex += s_warp_tot[k];
            }
        }
        __syncthreads();
        if (tid < 256) {
            const uint32_t cum      = val + s_warp_off[w];
            const uint32_t prev_cum = cum - b_cnt;
            const uint32_t rem      = s_krem;
            if (prev_cum < rem && cum >= rem) {
                s_prefix = pref | (b_rev << shift);
                s_krem   = rem - prev_cum;
            }
        }
        __syncthreads();
    mask |= (0xFFu << shift);
    }
    const uint32_t thresh = s_prefix;
    for (int base = 0; base < n_kv; base += 1024) {
        const int i = base + tid;
        const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(scores_all[i]) : 0u;
        const bool match = (i < n_kv) && (u > thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) out_topk[p] = i;
            }
        }
    }
    __syncthreads();
    for (int base = 0; base < n_kv; base += 1024) {
        int stop = 0;
        if (lane == 0) stop = (*reinterpret_cast<const volatile uint32_t*>(&s_wpos) >= (uint32_t) IDX_TOP_K) ? 1 : 0;
        if (__shfl_sync(0xffffffffu, stop, 0)) break;
        const int i = base + tid;
        const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(scores_all[i]) : 0u;
        const bool match = (i < n_kv) && (u == thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) out_topk[p] = i;
            }
        }
    }
}

constexpr int IDX_HIST_BINS = 2048;
constexpr int IDX_CAND_CAP  = 32768;

// 256K Decode Step 1: Coalesced uint2 Lightning Indexer scores + 2048-bin shared histogram:
// Grid = 512, Block = 128 (4 warps/block = 2048 warps across 512 CUs/waves)
static __global__ void k_indexer_scores_and_hist_decode(
    const float*  __restrict__ q_idx,       // [IDX_HEADS=4, IDX_DIM=128]
    const float*  __restrict__ w_idx,       // [IDX_HEADS=4]
    const __half* __restrict__ k_idx_cache, // [max_ctx, IDX_DIM=128]
    float*        __restrict__ scores,      // [max_ctx]
    const int32_t* __restrict__ d_pos,
    uint32_t*     __restrict__ idx_hist) {  // [IDX_HIST_BINS]
    const int n_kv   = *d_pos + 1;
    const int blk_s0 = blockIdx.x * 4;
    if (blk_s0 >= n_kv) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s0   = blk_s0 + warp;
    const int step = gridDim.x * 4;

    __shared__ uint32_t s_h[IDX_HIST_BINS];
    #pragma unroll
    for (int b = tid; b < IDX_HIST_BINS; b += 128) s_h[b] = 0u;
    __syncthreads();

    float4 qv[IDX_HEADS];
    float  wi[IDX_HEADS];
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        qv[h] = *reinterpret_cast<const float4*>(q_idx + (size_t) h * IDX_DIM + lane * 4);
        wi[h] = w_idx[h];
    }

    for (int s = s0; s < n_kv; s += step) {
        const uint2 pk = __ldg(reinterpret_cast<const uint2*>(k_idx_cache + (size_t) s * IDX_DIM + lane * 4));
        const __half2 h01 = *reinterpret_cast<const __half2*>(&pk.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&pk.y);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float dot = qv[h].x * f01.x + qv[h].y * f01.y + qv[h].z * f23.x + qv[h].w * f23.y;
            dot = nc_warp_sum(dot);
            total += wi[h] * ((dot > 0.0f) ? dot : 0.0f);
        }
        if (lane == 0) {
            scores[s] = total;
            atomicAdd(&s_h[nc_float_to_ord_u32(total) >> 21], 1u);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int b = tid; b < IDX_HIST_BINS; b += 128) {
        const uint32_t c = s_h[b];
        if (c) atomicAdd(&idx_hist[b], c);
    }
}

// 256K Decode Step 2: Parallel 2048-bin reverse scan for top-11-bit threshold:
// Grid = 1, Block = 1024; idx_meta = {T11, n_gt, n_eq, flag (0=normal, 1=fallback, 2=trivial <= 2048)}
static __global__ void k_indexer_hist_thresh_decode(
    const uint32_t* __restrict__ idx_hist, // [IDX_HIST_BINS]
    const int32_t*  __restrict__ d_pos,
    uint32_t*       __restrict__ idx_meta) { // [4]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_kv = *d_pos + 1;
    if (n_kv <= IDX_TOP_K) {
        if (tid == 0) {
            idx_meta[0] = 0u; idx_meta[1] = 0u; idx_meta[2] = 0u; idx_meta[3] = 2u;
        }
        return;
    }

    const int b0 = (IDX_HIST_BINS - 1) - tid * 2;
    const int b1 = b0 - 1;
    const uint32_t c0 = idx_hist[b0];
    const uint32_t c1 = idx_hist[b1];

    __shared__ uint32_t s_wtot[32];
    __shared__ uint32_t s_woff[32];

    uint32_t psum = c0 + c1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, psum, off);
        if (lane >= off) psum += up;
    }
    if (lane == 31) s_wtot[warp] = psum;
    __syncthreads();

    if (warp == 0) {
        uint32_t wt = s_wtot[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += up;
        }
        s_woff[lane] = wt - s_wtot[lane];
    }
    __syncthreads();

    const uint32_t end_pair   = psum + s_woff[warp];
    const uint32_t start_pair = end_pair - (c0 + c1);
    const uint32_t mid_pair   = start_pair + c0;
    if (start_pair < (uint32_t) IDX_TOP_K && mid_pair >= (uint32_t) IDX_TOP_K) {
        idx_meta[0] = (uint32_t) b0;
        idx_meta[1] = 0u;
        idx_meta[2] = 0u;
        idx_meta[3] = (c0 > (uint32_t) IDX_CAND_CAP) ? 1u : 0u;
    } else if (mid_pair < (uint32_t) IDX_TOP_K && end_pair >= (uint32_t) IDX_TOP_K) {
        idx_meta[0] = (uint32_t) b1;
        idx_meta[1] = 0u;
        idx_meta[2] = 0u;
        idx_meta[3] = (c1 > (uint32_t) IDX_CAND_CAP) ? 1u : 0u;
    }
}

// 256K Decode Step 3: Multi-block warp-coalesced filter into out_topk (>) and cand (=):
// Grid = 64, Block = 256
static __global__ void k_indexer_filter_decode(
    const float*   __restrict__ scores_all, // [max_ctx]
    const int32_t* __restrict__ d_pos,
    uint32_t*      __restrict__ idx_meta,   // [4]
    int32_t*       __restrict__ out_topk,   // [IDX_TOP_K]
    int32_t*       __restrict__ cand_i,     // [IDX_CAND_CAP]
    uint32_t*      __restrict__ cand_u) {   // [IDX_CAND_CAP]
    const uint32_t flag = idx_meta[3];
    if (flag == 1u) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int n_kv = *d_pos + 1;
    if (flag == 2u) {
        const int gtid    = blockIdx.x * 256 + tid;
        const int gstride = gridDim.x * 256;
        for (int i = gtid; i < n_kv; i += gstride) out_topk[i] = i;
        return;
    }

    const uint32_t T11 = idx_meta[0];
    for (int base = blockIdx.x * 256; base < n_kv; base += gridDim.x * 256) {
        const int i = base + tid;
        const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(scores_all[i]) : 0u;
        const uint32_t b11 = u >> 21;
        const bool is_gt = (i < n_kv) && (b11 > T11);
        const bool is_eq = (i < n_kv) && (b11 == T11);

        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        if (m_gt) {
            uint32_t wb = 0u;
            if (lane == 0) wb = atomicAdd(&idx_meta[1], (uint32_t) __popc(m_gt));
            wb = __shfl_sync(0xffffffffu, wb, 0);
            if (is_gt) {
                const uint32_t p = wb + (uint32_t) __popc(m_gt & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) out_topk[p] = i;
            }
        }
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        if (m_eq) {
            uint32_t wb = 0u;
            if (lane == 0) wb = atomicAdd(&idx_meta[2], (uint32_t) __popc(m_eq));
            wb = __shfl_sync(0xffffffffu, wb, 0);
            if (is_eq) {
                const uint32_t p = wb + (uint32_t) __popc(m_eq & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_CAND_CAP) {
                    cand_i[p] = i;
                    cand_u[p] = u;
                } else {
                    atomicExch(&idx_meta[3], 1u);
                }
            }
        }
    }
}

// 256K Decode Step 4: Fast radix finish on <= 32K boundary candidates (or 4-pass full fallback if flag == 1):
// Grid = 1, Block = 1024
static __global__ void k_indexer_finish_decode(
    const float*    __restrict__ scores_all,
    const int32_t*  __restrict__ d_pos,
    const uint32_t* __restrict__ idx_meta,
    const int32_t*  __restrict__ cand_i,
    const uint32_t* __restrict__ cand_u,
    int32_t*        __restrict__ out_topk) {
    const uint32_t flag = idx_meta[3];
    if (flag == 2u) return;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int stripe = tid & 3;
    const bool fallback = (flag == 1u);
    const uint32_t n_gt = idx_meta[1];
    const uint32_t n_eq = idx_meta[2];

    if (!fallback) {
        if (n_gt >= (uint32_t) IDX_TOP_K) return;
        const uint32_t krem = (uint32_t) IDX_TOP_K - n_gt;
        if (n_eq <= krem) {
            for (uint32_t i = (uint32_t) tid; i < n_eq; i += 1024u) {
                out_topk[n_gt + i] = cand_i[i];
            }
            return;
        }
    }

    const int n_kv = *d_pos + 1;
    const int total_n = fallback ? n_kv : (int) n_eq;
    const int n_passes = fallback ? 4 : 3;

    __shared__ uint32_t s_hist[4][256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_warp_off[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_krem;
    __shared__ uint32_t s_wpos;

    if (tid == 0) {
        s_prefix = fallback ? 0u : (idx_meta[0] << 21);
        s_krem   = fallback ? (uint32_t) IDX_TOP_K : ((uint32_t) IDX_TOP_K - n_gt);
        s_wpos   = fallback ? 0u : n_gt;
    }
    __syncthreads();

    uint32_t mask = fallback ? 0u : 0xFFE00000u;
    static constexpr int      SH_FULL[4] = {24, 16, 8, 0};
    static constexpr int      SH_SUB[3]  = {13, 5, 0};
    static constexpr uint32_t BM_FULL[4] = {0xFFu, 0xFFu, 0xFFu, 0xFFu};
    static constexpr uint32_t BM_SUB[3]  = {0xFFu, 0xFFu, 0x1Fu};

    for (int pass = 0; pass < n_passes; ++pass) {
        const int      shift = fallback ? SH_FULL[pass] : SH_SUB[pass];
        const uint32_t bmask = fallback ? BM_FULL[pass] : BM_SUB[pass];
        s_hist[tid >> 8][tid & 255] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (int base = 0; base < total_n; base += 1024) {
            const int i = base + tid;
            const uint32_t u = (i < total_n) ? (fallback ? nc_float_to_ord_u32(scores_all[i]) : cand_u[i]) : 0u;
            const bool active = (i < total_n) && ((u & mask) == pref);
            const uint32_t act_m = __ballot_sync(0xffffffffu, active);
            if (act_m) {
                const int first_lane = __ffs(act_m) - 1;
                const uint32_t bkt = (u >> shift) & bmask;
                const uint32_t b0  = __shfl_sync(0xffffffffu, bkt, first_lane);
                if (__ballot_sync(0xffffffffu, active && (bkt != b0)) == 0u) {
                    if (lane == first_lane) atomicAdd(&s_hist[stripe][b0], (uint32_t) __popc(act_m));
                } else if (active) {
                    atomicAdd(&s_hist[stripe][bkt], 1u);
                }
            }
        }
        __syncthreads();
        uint32_t val = 0u, b_cnt = 0u, b_rev = 0u;
        const int w  = tid >> 5;
        const int ln = tid & 31;
        if (tid < 256) {
            b_rev = (uint32_t) (255 - tid);
            b_cnt = s_hist[0][b_rev] + s_hist[1][b_rev] + s_hist[2][b_rev] + s_hist[3][b_rev];
            val   = b_cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, val, off);
                if (ln >= off) val += up;
            }
            if (ln == 31) s_warp_tot[w] = val;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ex = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_warp_off[k] = ex;
                ex += s_warp_tot[k];
            }
        }
        __syncthreads();
        if (tid < 256) {
            const uint32_t cum      = val + s_warp_off[w];
            const uint32_t prev_cum = cum - b_cnt;
            const uint32_t rem      = s_krem;
            if (prev_cum < rem && cum >= rem) {
                s_prefix = pref | (b_rev << shift);
                s_krem   = rem - prev_cum;
            }
        }
        __syncthreads();
        mask |= (bmask << shift);
    }

    const uint32_t thresh = s_prefix;
    for (int base = 0; base < total_n; base += 1024) {
        const int i = base + tid;
        const uint32_t u = (i < total_n) ? (fallback ? nc_float_to_ord_u32(scores_all[i]) : cand_u[i]) : 0u;
        const bool match = (i < total_n) && (u > thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) out_topk[p] = fallback ? i : cand_i[i];
            }
        }
    }
    __syncthreads();
    for (int base = 0; base < total_n; base += 1024) {
        int stop = 0;
        if (lane == 0) stop = (*reinterpret_cast<const volatile uint32_t*>(&s_wpos) >= (uint32_t) IDX_TOP_K) ? 1 : 0;
        if (__shfl_sync(0xffffffffu, stop, 0)) break;
        const int i = base + tid;
        const uint32_t u = (i < total_n) ? (fallback ? nc_float_to_ord_u32(scores_all[i]) : cand_u[i]) : 0u;
        const bool match = (i < total_n) && (u == thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) out_topk[p] = fallback ? i : cand_i[i];
            }
        }
    }
}

// Compute Lightning Indexer scores for all s in [0, n_kv) for a single token's q_idx/w_idx
static __global__ void k_indexer_scores(
    const float* __restrict__ q_idx,      // [IDX_HEADS=4, IDX_DIM=128]
    const float* __restrict__ w_idx,      // [IDX_HEADS=4] (already scaled by 1/sqrt(512))
    const __half* __restrict__ k_idx_cache,
    float* __restrict__ scores,
    int n_kv) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s    = blockIdx.x * 4 + warp;
    if (s >= n_kv) return;

    const __half* ks = k_idx_cache + (size_t) s * IDX_DIM;
    float k0 = __half2float(ks[lane + 0]);
    float k1 = __half2float(ks[lane + 32]);
    float k2 = __half2float(ks[lane + 64]);
    float k3 = __half2float(ks[lane + 96]);

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float* qh = q_idx + h * IDX_DIM;
        float dot = qh[lane + 0] * k0 + qh[lane + 32] * k1
                  + qh[lane + 64] * k2 + qh[lane + 96] * k3;
        dot = nc_warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * w_idx[h];
    }
    if (lane == 0) scores[s] = total;
}

// Batched causal Lightning Indexer scores: Grid = (ceil(max_nkv / 4), B), Block = 128
static __global__ void k_indexer_scores_batch(
    const float* __restrict__ q_idx_all,  // [B, IDX_HEADS, IDX_DIM]
    const float* __restrict__ w_idx_all,  // [B, IDX_HEADS]
    const __half* __restrict__ k_idx_cache,
    float* __restrict__ scores_all,       // [B, max_nkv]
    int pos0,
    int max_nkv) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s    = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (s >= max_nkv) return;
    const int n_kv_t = pos0 + t + 1;
    if (s >= n_kv_t) {
        if (lane == 0) scores_all[(size_t) t * max_nkv + s] = -INFINITY;
        return;
    }

    const __half* ks = k_idx_cache + (size_t) s * IDX_DIM;
    const float k0 = __half2float(ks[lane + 0]);
    const float k1 = __half2float(ks[lane + 32]);
    const float k2 = __half2float(ks[lane + 64]);
    const float k3 = __half2float(ks[lane + 96]);

    const float* q_idx = q_idx_all + (size_t) t * (IDX_HEADS * IDX_DIM);
    const float* w_idx = w_idx_all + (size_t) t * IDX_HEADS;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float* qh = q_idx + h * IDX_DIM;
        float dot = qh[lane + 0] * k0 + qh[lane + 32] * k1
                  + qh[lane + 64] * k2 + qh[lane + 96] * k3;
        dot = nc_warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * w_idx[h];
    }
    if (lane == 0) scores_all[(size_t) t * max_nkv + s] = total;
}

// RDNA3 Wave32 WMMA Batched causal Lightning Indexer scores:
// Cooperatively tiles K_idx [BN=32, 128] and Q_idx_h [BM=64, 128] in LDS to eliminate redundant DRAM reads!
// Grid = (ceil(max_nkv / 32), ceil(sub / 64)), Block = 256 (8 warps: 4 M-tiles x 2 N-tiles of 16x16 WMMA)
static __global__ void __launch_bounds__(256) k_indexer_scores_wmma_batch(
    const float*  __restrict__ q_idx_all,   // [sub, IDX_HEADS=4, IDX_DIM=128]
    const float*  __restrict__ w_idx_all,   // [sub, IDX_HEADS=4]
    const __half* __restrict__ k_idx_cache, // [max_nkv, IDX_DIM=128]
    float*        __restrict__ scores_all,  // [sub, max_nkv]
    int pos0,
    int sub,
    int max_nkv) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int tid = threadIdx.x;
    const int t0  = blockIdx.y * 64;
    const int s0  = blockIdx.x * 32;
    const int m_lim = (sub - t0 < 64) ? (sub - t0) : 64;
    if (m_lim <= 0 || s0 >= max_nkv) return;

    if (s0 >= pos0 + t0 + m_lim) {
        const int s = s0 + (tid & 31);
        if (s < max_nkv) {
            const int r0 = tid >> 5;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int t = t0 + r0 + it * 8;
                if (t < sub) scores_all[(size_t) t * max_nkv + s] = -INFINITY;
            }
        }
        return;
    }

    constexpr int LDK = 136;
    __shared__ __align__(16) _Float16 sK[32][LDK];
    __shared__ __align__(16) _Float16 sQ[64][LDK];
    __shared__ float sW[64][IDX_HEADS];

    using nc_h16 = _Float16 __attribute__((ext_vector_type(16)));
    using nc_h8  = _Float16 __attribute__((ext_vector_type(8)));
    using nc_f8  = float __attribute__((ext_vector_type(8)));

    // Load K_idx tile [32, 128] once per block
    {
        const int r = tid >> 3;  // 0..31
        const int q = tid & 7;   // 0..7
        uint4 v0 = {0, 0, 0, 0}, v1 = {0, 0, 0, 0};
        if (s0 + r < max_nkv) {
            const __half* kp = k_idx_cache + (size_t) (s0 + r) * IDX_DIM;
            v0 = *reinterpret_cast<const uint4*>(kp + q * 8);
            v1 = *reinterpret_cast<const uint4*>(kp + 64 + q * 8);
        }
        *reinterpret_cast<uint4*>(&sK[r][q * 8])      = v0;
        *reinterpret_cast<uint4*>(&sK[r][64 + q * 8]) = v1;
    }
    // Load weights sW[64][4]
    {
        const int m  = tid >> 2;
        const int hh = tid & 3;
        sW[m][hh] = (t0 + m < sub) ? w_idx_all[(size_t) (t0 + m) * IDX_HEADS + hh] : 0.0f;
    }

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 1;  // 0..3
    const int warp_n = warp & 1;   // 0..1
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    nc_f8 total = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_base   = tid >> 2;         // 0..63
    const int k_base   = (tid & 3) * 32;   // 0, 32, 64, 96
    const bool valid_m = (t0 + m_base < sub);

    for (int h = 0; h < IDX_HEADS; ++h) {
        const float* qp = q_idx_all + ((size_t) (t0 + m_base) * IDX_HEADS + h) * IDX_DIM + k_base;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            nc_h8 hv = {0, 0, 0, 0, 0, 0, 0, 0};
            if (valid_m) {
                const float4 f0 = *reinterpret_cast<const float4*>(qp + c * 8);
                const float4 f1 = *reinterpret_cast<const float4*>(qp + c * 8 + 4);
                hv[0] = (_Float16) f0.x; hv[1] = (_Float16) f0.y; hv[2] = (_Float16) f0.z; hv[3] = (_Float16) f0.w;
                hv[4] = (_Float16) f1.x; hv[5] = (_Float16) f1.y; hv[6] = (_Float16) f1.z; hv[7] = (_Float16) f1.w;
            }
            *reinterpret_cast<uint4*>(&sQ[m_base][k_base + c * 8]) = __builtin_bit_cast(uint4, hv);
        }
        __syncthreads();

        nc_f8 dot = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k0 = 0; k0 < IDX_DIM; k0 += 16) {
            nc_h16 a, b;
            __builtin_memcpy(&a, &sQ[warp_m * 16 + l16][k0], sizeof(a));
            __builtin_memcpy(&b, &sK[warp_n * 16 + l16][k0], sizeof(b));
            dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, dot);
        }
        #pragma unroll
        for (int e_i = 0; e_i < 8; ++e_i) {
            const int m = warp_m * 16 + 2 * e_i + hi;
            if (dot[e_i] > 0.0f) total[e_i] = fmaf(sW[m][h], dot[e_i], total[e_i]);
        }
        if (h + 1 < IDX_HEADS) __syncthreads();
    }

    const int s = s0 + warp_n * 16 + l16;
    if (s < max_nkv) {
        #pragma unroll
        for (int e_i = 0; e_i < 8; ++e_i) {
            const int m = warp_m * 16 + 2 * e_i + hi;
            const int t = t0 + m;
            if (t < sub) {
                scores_all[(size_t) t * max_nkv + s] = (s < pos0 + t + 1) ? total[e_i] : -INFINITY;
            }
        }
    }
#else
    (void) q_idx_all; (void) w_idx_all; (void) k_idx_cache; (void) scores_all;
    (void) pos0; (void) sub; (void) max_nkv;
#endif
}

// Zero-sync GPU 4-pass 8-bit Radix Top-2048 selector: Grid = B, Block = 512 (4-way striped LDS + warp-coalesced ballot)
static __global__ void k_indexer_topk_batch(
    const float* __restrict__ scores_all,  // [B, max_nkv]
    int pos0,
    int max_nkv,
    int32_t* __restrict__ out_topk) {      // [B, IDX_TOP_K]
    const int t      = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int stripe = tid & 3;
    const int n_kv   = pos0 + t + 1;
    int32_t* dst = out_topk + (size_t) t * IDX_TOP_K;
    if (n_kv <= IDX_TOP_K) {
        for (int i = tid; i < n_kv; i += 512) dst[i] = i;
        return;
    }

    const float* sc = scores_all + (size_t) t * max_nkv;
    __shared__ uint32_t s_hist[4][256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_warp_off[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_krem;
    __shared__ uint32_t s_wpos;

    if (tid == 0) {
        s_prefix = 0u;
        s_krem   = (uint32_t) IDX_TOP_K;
        s_wpos   = 0u;
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid >> 8][tid & 255] = 0u;
        s_hist[(tid >> 8) + 2][tid & 255] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        for (int base = 0; base < n_kv; base += 512) {
            const int i = base + tid;
            const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(sc[i]) : 0u;
            const bool active = (i < n_kv) && ((u & mask) == pref);
            const uint32_t act_m = __ballot_sync(0xffffffffu, active);
            if (act_m) {
                const int first_lane = __ffs(act_m) - 1;
                const uint32_t bkt = (u >> shift) & 0xFFu;
                const uint32_t b0  = __shfl_sync(0xffffffffu, bkt, first_lane);
                if (__ballot_sync(0xffffffffu, active && (bkt != b0)) == 0u) {
                    if (lane == first_lane) atomicAdd(&s_hist[stripe][b0], (uint32_t) __popc(act_m));
                } else if (active) {
                    atomicAdd(&s_hist[stripe][bkt], 1u);
                }
            }
        }
        __syncthreads();

        uint32_t val = 0u, b_cnt = 0u, b_rev = 0u;
        const int w  = tid >> 5;
        const int ln = tid & 31;
        if (tid < 256) {
            b_rev = (uint32_t) (255 - tid);
            b_cnt = s_hist[0][b_rev] + s_hist[1][b_rev] + s_hist[2][b_rev] + s_hist[3][b_rev];
            val   = b_cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, val, off);
                if (ln >= off) val += up;
            }
            if (ln == 31) s_warp_tot[w] = val;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ex = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_warp_off[k] = ex;
                ex += s_warp_tot[k];
            }
        }
        __syncthreads();
        if (tid < 256) {
            const uint32_t cum      = val + s_warp_off[w];
            const uint32_t prev_cum = cum - b_cnt;
            const uint32_t rem      = s_krem;
            if (prev_cum < rem && cum >= rem) {
                s_prefix = pref | (b_rev << shift);
                s_krem   = rem - prev_cum;
            }
        }
        __syncthreads();
        mask |= (0xFFu << shift);
    }

    const uint32_t thresh = s_prefix;
    for (int base = 0; base < n_kv; base += 512) {
        const int i = base + tid;
        const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(sc[i]) : 0u;
        const bool match = (i < n_kv) && (u > thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) dst[p] = i;
            }
        }
    }
    __syncthreads();
    for (int base = 0; base < n_kv; base += 512) {
        int stop = 0;
        if (lane == 0) stop = (*reinterpret_cast<const volatile uint32_t*>(&s_wpos) >= (uint32_t) IDX_TOP_K) ? 1 : 0;
        if (__shfl_sync(0xffffffffu, stop, 0)) break;
        const int i = base + tid;
        const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(sc[i]) : 0u;
        const bool match = (i < n_kv) && (u == thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) dst[p] = i;
            }
        }
    }
}

// Wave32 barrier-free NoPE MQA attention: Grid = (N_HEAD_CARD, B), Block = 32
// Each lane holds 8 elements of Q/acc via coalesced half2 loads (4 x half2 = 128B per transaction)
static __global__ void k_mqa_attn(
    const float* __restrict__ q_all,      // [B, N_HEAD_CARD, HD=256]
    const __half* __restrict__ k_cache,   // [max_ctx, HD]
    const __half* __restrict__ v_cache,   // [max_ctx, HD]
    const int32_t* __restrict__ topk_all, // nullable: [B, IDX_TOP_K]
    int pos0,
    int n_sel_override,
    float* __restrict__ out_all) {        // [B, N_HEAD_CARD, HD=256]
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31

    const float2* q2 = reinterpret_cast<const float2*>(q_all + ((size_t) t * N_HEAD_CARD + h) * HD);
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 qf = q2[lane + j * 32];
        qv[j * 2 + 0] = qf.x * 0.0625f;
        qv[j * 2 + 1] = qf.y * 0.0625f;
    }

    const int n_kv_t = pos0 + t + 1;
    const bool use_topk = (topk_all != nullptr) && (n_kv_t > IDX_TOP_K);
    const int n_sel = use_topk ? n_sel_override : n_kv_t;
    const int32_t* tk = use_topk ? (topk_all + (size_t) t * IDX_TOP_K) : nullptr;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int idx = 0; idx < n_sel; ++idx) {
        const int pos = tk ? tk[idx] : idx;
        const __half2* k2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * HD);
        const __half2* v2 = reinterpret_cast<const __half2*>(v_cache + (size_t) pos * HD);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 kf = __half22float2(k2[lane + j * 32]);
            dot += qv[j * 2 + 0] * kf.x + qv[j * 2 + 1] * kf.y;
        }
        const float score = nc_warp_sum(dot);
        float vv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 vf = __half22float2(v2[lane + j * 32]);
            vv[j * 2 + 0] = vf.x;
            vv[j * 2 + 1] = vf.y;
        }
        if (idx == 0) {
            m_max = score;
            l_sum = 1.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = vv[j];
        } else if (score > m_max) {
            const float rescale = expf(m_max - score);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * rescale + vv[j];
            l_sum = l_sum * rescale + 1.0f;
            m_max = score;
        } else {
            const float w = expf(score - m_max);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += w * vv[j];
            l_sum += w;
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float2* o2 = reinterpret_cast<float2*>(out_all + ((size_t) t * N_HEAD_CARD + h) * HD);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[lane + j * 32] = make_float2(acc[j * 2 + 0] * inv_l, acc[j * 2 + 1] * inv_l);
    }
}

// Head-Shared Prefill/Batch NoPE MQA attention: Grid = B, Block = 256 (8 warps = 8 Q-heads)
// Cooperatively loads TILE_KV = 8 KV rows into LDS (8x less KV DRAM bandwidth than per-head k_mqa_attn!)
static __global__ void k_mqa_attn_shared(
    const float* __restrict__ q_all,      // [B, N_HEAD_CARD=8, HD=256]
    const __half* __restrict__ k_cache,   // [max_ctx, HD]
    const __half* __restrict__ v_cache,   // [max_ctx, HD]
    const int32_t* __restrict__ topk_all, // nullable: [B, IDX_TOP_K]
    int pos0,
    int n_sel_override,
    float* __restrict__ out_all) {        // [B, N_HEAD_CARD=8, HD=256]
    const int tid   = threadIdx.x;
    const int h     = tid >> 5;
    const int lane  = tid & 31;
    const int t     = blockIdx.x;
    const int n_sel = topk_all ? n_sel_override : (pos0 + t + 1);
    const int32_t* t_topk = topk_all ? (topk_all + (size_t) t * IDX_TOP_K) : nullptr;

    float4* o4 = reinterpret_cast<float4*>(out_all + ((size_t) t * N_HEAD_CARD + h) * HD);
    if (n_sel <= 0) {
        o4[lane * 2 + 0] = make_float4(0, 0, 0, 0);
        o4[lane * 2 + 1] = make_float4(0, 0, 0, 0);
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q_all + ((size_t) t * N_HEAD_CARD + h) * HD);
    const float4 ql = q4[lane * 2 + 0];
    const float4 qh = q4[lane * 2 + 1];
    constexpr float Q_LOG2_SCALE = 0.0625f * 1.4426950408889634f;
    const float qv[8] = {
        ql.x * Q_LOG2_SCALE, ql.y * Q_LOG2_SCALE, ql.z * Q_LOG2_SCALE, ql.w * Q_LOG2_SCALE,
        qh.x * Q_LOG2_SCALE, qh.y * Q_LOG2_SCALE, qh.z * Q_LOG2_SCALE, qh.w * Q_LOG2_SCALE
    };

    __shared__ __align__(16) __half s_k[8][HD];
    __shared__ __align__(16) __half s_v[8][HD];

    const int p_off   = tid >> 5;
    const int lane_ld = tid & 31;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int base = 0; base < n_sel; base += 8) {
        const int idx_ld = base + p_off;
        if (idx_ld < n_sel) {
            const int pos = t_topk ? t_topk[idx_ld] : idx_ld;
            *reinterpret_cast<uint4*>(&s_k[p_off][lane_ld * 8]) =
                reinterpret_cast<const uint4*>(k_cache + (size_t) pos * HD)[lane_ld];
            *reinterpret_cast<uint4*>(&s_v[p_off][lane_ld * 8]) =
                reinterpret_cast<const uint4*>(v_cache + (size_t) pos * HD)[lane_ld];
        }
        __syncthreads();

        const int n_tile = (base + 8 <= n_sel) ? 8 : (n_sel - base);
        for (int m = 0; m < n_tile; ++m) {
            const uint4 kv16 = *reinterpret_cast<const uint4*>(&s_k[m][lane * 8]);
            const uint4 vv16 = *reinterpret_cast<const uint4*>(&s_v[m][lane * 8]);
            const __half2* k2 = reinterpret_cast<const __half2*>(&kv16);
            const __half2* v2 = reinterpret_cast<const __half2*>(&vv16);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __half22float2(k2[j]);
                dot += qv[j * 2 + 0] * kf.x + qv[j * 2 + 1] * kf.y;
            }
            const float score = nc_warp_sum(dot);
            float vv[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 vf = __half22float2(v2[j]);
                vv[j * 2 + 0] = vf.x;
                vv[j * 2 + 1] = vf.y;
            }
            if (base == 0 && m == 0) {
                m_max = score;
                l_sum = 1.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = vv[j];
            } else if (score > m_max) {
                const float rescale = exp2f(m_max - score);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = acc[j] * rescale + vv[j];
                l_sum = l_sum * rescale + 1.0f;
                m_max = score;
            } else {
                const float w = exp2f(score - m_max);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] += w * vv[j];
                l_sum += w;
            }
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= inv_l;
    o4[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    o4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Split-KV FlashDecoding for B=1 decode: Grid = (N_HEAD_CARD, n_splits), Block = 32
constexpr int MQA_SPLIT_K = 64;
static __global__ void k_mqa_split_kv(
    const float* __restrict__ q_all,      // [N_HEAD_CARD, HD=256]
    const __half* __restrict__ k_cache,   // [max_ctx, HD]
    const __half* __restrict__ v_cache,   // [max_ctx, HD]
    const int32_t* __restrict__ topk_idx, // nullable [IDX_TOP_K]
    int n_sel,
    float* __restrict__ part_out,         // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    float* __restrict__ part_m,           // [N_HEAD_CARD, MQA_SPLIT_K]
    float* __restrict__ part_l) {         // [N_HEAD_CARD, MQA_SPLIT_K]
    const int h    = blockIdx.x;
    const int sp   = blockIdx.y;
    const int lane = threadIdx.x;

    const int chunk = (n_sel + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_sel) ? (i0 + chunk) : n_sel;

    if (i0 >= i1) {
        if (lane == 0) {
            part_m[h * MQA_SPLIT_K + sp] = -INFINITY;
            part_l[h * MQA_SPLIT_K + sp] = 0.0f;
        }
        return;
    }

    const float2* q2 = reinterpret_cast<const float2*>(q_all + (size_t) h * HD);
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 qf = q2[lane + j * 32];
        qv[j * 2 + 0] = qf.x * 0.0625f;
        qv[j * 2 + 1] = qf.y * 0.0625f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int idx = i0; idx < i1; ++idx) {
        const int pos = topk_idx ? topk_idx[idx] : idx;
        const __half2* k2 = reinterpret_cast<const __half2*>(k_cache + (size_t) pos * HD);
        const __half2* v2 = reinterpret_cast<const __half2*>(v_cache + (size_t) pos * HD);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 kf = __half22float2(k2[lane + j * 32]);
            dot += qv[j * 2 + 0] * kf.x + qv[j * 2 + 1] * kf.y;
        }
        const float score = nc_warp_sum(dot);
        float vv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 vf = __half22float2(v2[lane + j * 32]);
            vv[j * 2 + 0] = vf.x;
            vv[j * 2 + 1] = vf.y;
        }
        if (idx == i0) {
            m_max = score;
            l_sum = 1.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = vv[j];
        } else if (score > m_max) {
            const float rescale = expf(m_max - score);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * rescale + vv[j];
            l_sum = l_sum * rescale + 1.0f;
            m_max = score;
        } else {
            const float w = expf(score - m_max);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += w * vv[j];
            l_sum += w;
        }
    }

    float2* po2 = reinterpret_cast<float2*>(part_out + ((size_t) h * MQA_SPLIT_K + sp) * HD);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        po2[lane + j * 32] = make_float2(acc[j * 2 + 0], acc[j * 2 + 1]);
    }
    if (lane == 0) {
        part_m[h * MQA_SPLIT_K + sp] = m_max;
        part_l[h * MQA_SPLIT_K + sp] = l_sum;
    }
}

// Combine Split-KV partials: Grid = N_HEAD_CARD, Block = 256
static __global__ void k_mqa_combine(
    const float* __restrict__ part_out,   // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    const float* __restrict__ part_m,     // [N_HEAD_CARD, MQA_SPLIT_K]
    const float* __restrict__ part_l,     // [N_HEAD_CARD, MQA_SPLIT_K]
    float* __restrict__ out) {            // [N_HEAD_CARD, HD]
    const int h = blockIdx.x;
    const int d = threadIdx.x;

    float g_max = -INFINITY;
    #pragma unroll
    for (int sp = 0; sp < MQA_SPLIT_K; ++sp) {
        const float m = part_m[h * MQA_SPLIT_K + sp];
        if (m > g_max) g_max = m;
    }
    float g_l = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < MQA_SPLIT_K; ++sp) {
        const float l = part_l[h * MQA_SPLIT_K + sp];
        if (l > 0.0f) {
            const float w = expf(part_m[h * MQA_SPLIT_K + sp] - g_max);
            g_l += l * w;
            acc += part_out[((size_t) h * MQA_SPLIT_K + sp) * HD + d] * w;
        }
    }
    out[(size_t) h * HD + d] = (g_l > 0.0f) ? (acc / g_l) : 0.0f;
}

// Fused Combine Split-KV partials -> direct Q8_1 quantize for B=1 Decode (Grid = N_HEAD_CARD, Block = 256 -> 8 warps = 8 Q8_1 blks)
static __global__ void k_mqa_combine_q8_decode(
    const float* __restrict__ part_out,   // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    const float* __restrict__ part_m,     // [N_HEAD_CARD, MQA_SPLIT_K]
    const float* __restrict__ part_l,     // [N_HEAD_CARD, MQA_SPLIT_K]
    int8_t*      __restrict__ out_xq,     // [N_HEAD_CARD, HD]
    float*       __restrict__ out_xd) {   // [N_HEAD_CARD, 8]
    const int h    = blockIdx.x;
    const int d    = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    __shared__ float s_w[MQA_SPLIT_K];
    __shared__ int   s_sp[MQA_SPLIT_K];
    __shared__ int   s_nact;
    if (warp == 0) {
        const int sp0 = lane;
        const int sp1 = lane + 32;
        const float l0 = (sp0 < MQA_SPLIT_K) ? part_l[h * MQA_SPLIT_K + sp0] : 0.0f;
        const float l1 = (sp1 < MQA_SPLIT_K) ? part_l[h * MQA_SPLIT_K + sp1] : 0.0f;
        const float m0 = (l0 > 0.0f) ? part_m[h * MQA_SPLIT_K + sp0] : -INFINITY;
        const float m1 = (l1 > 0.0f) ? part_m[h * MQA_SPLIT_K + sp1] : -INFINITY;
        float mx = fmaxf(m0, m1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        const float w0 = (l0 > 0.0f) ? (l0 * expf(m0 - mx)) : 0.0f;
        const float w1 = (l1 > 0.0f) ? (l1 * expf(m1 - mx)) : 0.0f;
        const float gl = nc_warp_sum(w0 + w1);
        const float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float aw0 = (l0 > 0.0f) ? (expf(m0 - mx) * inv_gl) : 0.0f;
        const float aw1 = (l1 > 0.0f) ? (expf(m1 - mx) * inv_gl) : 0.0f;
        const uint32_t mask0 = __ballot_sync(0xffffffffu, aw0 != 0.0f);
        const uint32_t mask1 = __ballot_sync(0xffffffffu, aw1 != 0.0f);
        const int n0 = __popc(mask0);
        const int n1 = __popc(mask1);
        if (aw0 != 0.0f) {
            const int idx = __popc(mask0 & ((1u << lane) - 1u));
            s_sp[idx] = sp0;
            s_w[idx]  = aw0;
        }
        if (aw1 != 0.0f) {
            const int idx = n0 + __popc(mask1 & ((1u << lane) - 1u));
            s_sp[idx] = sp1;
            s_w[idx]  = aw1;
        }
        if (lane == 0) s_nact = n0 + n1;
    }
    __syncthreads();

    const float* po = part_out + (size_t) h * MQA_SPLIT_K * HD + d;
    const int nact = s_nact;
    float val = 0.0f;
    for (int i = 0; i < nact; ++i) {
        val = fmaf(po[(size_t) s_sp[i] * HD], s_w[i], val);
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, o);
        if (other > amax) amax = other;
    }
    const float dq    = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_xq[(size_t) h * HD + d] = (int8_t) __float2int_rn(val * inv_d);
    if (lane == 0) out_xd[h * 8 + warp] = dq;
}

// High-occupancy Device-pos Split-KV Attention for B=1 Decode (HIP Graph invariant, uint4 16B KV loads):
// Grid = (N_HEAD_CARD=8, MQA_SPLIT_K=32) -> 256 blocks, Block = 32 (wave32)
template <bool USE_TOPK>
static __global__ void k_mqa_split_kv_decode(
    const float* __restrict__ q_all,      // [N_HEAD_CARD, HD=256]
    const __half* __restrict__ k_cache,   // [max_ctx, HD]
    const __half* __restrict__ v_cache,   // [max_ctx, HD]
    const int32_t* __restrict__ topk_idx, // nullable [IDX_TOP_K]
    const int32_t* __restrict__ d_pos,
    float* __restrict__ part_out,         // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    float* __restrict__ part_m,           // [N_HEAD_CARD, MQA_SPLIT_K]
    float* __restrict__ part_l) {         // [N_HEAD_CARD, MQA_SPLIT_K]
    const int h     = blockIdx.x;
    const int sp    = blockIdx.y;
    const int lane  = threadIdx.x;
    const int n_sel = USE_TOPK ? IDX_TOP_K : (*d_pos + 1);

    const int chunk = (n_sel + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_sel) ? (i0 + chunk) : n_sel;

    if (i0 >= i1) {
        if (lane == 0) {
            part_m[h * MQA_SPLIT_K + sp] = -INFINITY;
            part_l[h * MQA_SPLIT_K + sp] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q_all + (size_t) h * HD);
    const float4 ql = q4[lane * 2 + 0];
    const float4 qh = q4[lane * 2 + 1];
    const float qv[8] = {
        ql.x * 0.0625f, ql.y * 0.0625f, ql.z * 0.0625f, ql.w * 0.0625f,
        qh.x * 0.0625f, qh.y * 0.0625f, qh.z * 0.0625f, qh.w * 0.0625f
    };

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int idx = i0; idx < i1; ++idx) {
        const int pos = USE_TOPK ? topk_idx[idx] : idx;
        const uint4 kv16 = reinterpret_cast<const uint4*>(k_cache + (size_t) pos * HD)[lane];
        const uint4 vv16 = reinterpret_cast<const uint4*>(v_cache + (size_t) pos * HD)[lane];
        const __half2* k2 = reinterpret_cast<const __half2*>(&kv16);
        const __half2* v2 = reinterpret_cast<const __half2*>(&vv16);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 kf = __half22float2(k2[j]);
            dot += qv[j * 2 + 0] * kf.x + qv[j * 2 + 1] * kf.y;
        }
        const float score = nc_warp_sum(dot);
        float vv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 vf = __half22float2(v2[j]);
            vv[j * 2 + 0] = vf.x;
            vv[j * 2 + 1] = vf.y;
        }
        if (idx == i0) {
            m_max = score;
            l_sum = 1.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = vv[j];
        } else if (score > m_max) {
            const float rescale = expf(m_max - score);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * rescale + vv[j];
            l_sum = l_sum * rescale + 1.0f;
            m_max = score;
        } else {
            const float w = expf(score - m_max);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += w * vv[j];
            l_sum += w;
        }
    }

    float4* po4 = reinterpret_cast<float4*>(part_out + ((size_t) h * MQA_SPLIT_K + sp) * HD);
    po4[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    po4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        part_m[h * MQA_SPLIT_K + sp] = m_max;
        part_l[h * MQA_SPLIT_K + sp] = l_sum;
    }
}

// Head-Shared Split-KV Decode (Grid = MQA_SPLIT_K = 32, Block = 256 = 8 warps = 8 Q-heads -> 8x less KV DRAM traffic!)
template <bool USE_TOPK>
static __global__ void k_mqa_split_kv_shared_decode(
    const float* __restrict__ q_all,      // [N_HEAD_CARD=8, HD=256]
    const __half* __restrict__ k_cache,   // [max_ctx, HD]
    const __half* __restrict__ v_cache,   // [max_ctx, HD]
    const int32_t* __restrict__ topk_idx, // nullable [IDX_TOP_K]
    const int32_t* __restrict__ d_pos,
    float* __restrict__ part_out,         // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    float* __restrict__ part_m,           // [N_HEAD_CARD, MQA_SPLIT_K]
    float* __restrict__ part_l) {         // [N_HEAD_CARD, MQA_SPLIT_K]
    const int tid   = threadIdx.x;
    const int h     = tid >> 5;  // 0..7 (8 Q-heads share K/V cache loads!)
    const int lane  = tid & 31;  // 0..31
    const int sp    = blockIdx.x;
    const int n_sel = USE_TOPK ? IDX_TOP_K : (*d_pos + 1);

    const int chunk = (n_sel + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_sel) ? (i0 + chunk) : n_sel;

    if (i0 >= i1) {
        if (lane == 0) {
            part_m[h * MQA_SPLIT_K + sp] = -INFINITY;
            part_l[h * MQA_SPLIT_K + sp] = 0.0f;
        }
        return;
    }

    const float4* q4 = reinterpret_cast<const float4*>(q_all + (size_t) h * HD);
    const float4 ql = q4[lane * 2 + 0];
    const float4 qh = q4[lane * 2 + 1];
    constexpr float Q_LOG2_SCALE = 0.0625f * 1.4426950408889634f;
    const float qv[8] = {
        ql.x * Q_LOG2_SCALE, ql.y * Q_LOG2_SCALE, ql.z * Q_LOG2_SCALE, ql.w * Q_LOG2_SCALE,
        qh.x * Q_LOG2_SCALE, qh.y * Q_LOG2_SCALE, qh.z * Q_LOG2_SCALE, qh.w * Q_LOG2_SCALE
    };

    __shared__ __align__(16) __half s_k[8][HD];
    __shared__ __align__(16) __half s_v[8][HD];

    const int p_off   = tid >> 5;        // 0..7 KV positions per cooperative load
    const int lane_ld = tid & 31;        // 0..31 -> 8 halfs = 1 uint4

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int base = i0; base < i1; base += 8) {
        const int idx_ld = base + p_off;
        if (idx_ld < i1) {
            const int pos = USE_TOPK ? topk_idx[idx_ld] : idx_ld;
            *reinterpret_cast<uint4*>(&s_k[p_off][lane_ld * 8]) =
                reinterpret_cast<const uint4*>(k_cache + (size_t) pos * HD)[lane_ld];
            *reinterpret_cast<uint4*>(&s_v[p_off][lane_ld * 8]) =
                reinterpret_cast<const uint4*>(v_cache + (size_t) pos * HD)[lane_ld];
        }
        __syncthreads();

        const int n_tile = (base + 8 <= i1) ? 8 : (i1 - base);
        for (int m = 0; m < n_tile; ++m) {
            const uint4 kv16 = *reinterpret_cast<const uint4*>(&s_k[m][lane * 8]);
            const uint4 vv16 = *reinterpret_cast<const uint4*>(&s_v[m][lane * 8]);
            const __half2* k2 = reinterpret_cast<const __half2*>(&kv16);
            const __half2* v2 = reinterpret_cast<const __half2*>(&vv16);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __half22float2(k2[j]);
                dot += qv[j * 2 + 0] * kf.x + qv[j * 2 + 1] * kf.y;
            }
            const float score = nc_warp_sum(dot);
            float vv[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 vf = __half22float2(v2[j]);
                vv[j * 2 + 0] = vf.x;
                vv[j * 2 + 1] = vf.y;
            }
            if (base == i0 && m == 0) {
                m_max = score;
                l_sum = 1.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = vv[j];
            } else if (score > m_max) {
                const float rescale = exp2f(m_max - score);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = acc[j] * rescale + vv[j];
                l_sum = l_sum * rescale + 1.0f;
                m_max = score;
            } else {
                const float w = exp2f(score - m_max);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] += w * vv[j];
                l_sum += w;
            }
        }
        __syncthreads();
    }

    float4* po4 = reinterpret_cast<float4*>(part_out + ((size_t) h * MQA_SPLIT_K + sp) * HD);
    po4[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    po4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        part_m[h * MQA_SPLIT_K + sp] = m_max * 0.6931471805599453f;
        part_l[h * MQA_SPLIT_K + sp] = l_sum;
    }
}

// -----------------------------------------------------------------------------
// 10. MXFP4 Routed MoE kernels (batched across B tokens, with ExpertCache pointer table)
// -----------------------------------------------------------------------------
// Up projection: [FF_EXP_CARD=2048, MOE_LATENT=768] MXFP4 + fused clamped ReLU^2
// Grid: (FF_EXP_CARD / 4, TOPK, B), Block: 128 threads (4 warps, 1 warp per output row)
static __global__ void k_mxfp4_moe_up_relu2_batch(
    const char* const* __restrict__ ep_up,  // [NEXP] pointers (VRAM slot or mapped host RAM)
    const int32_t* __restrict__ topk_ids,   // [B, TOPK]
    const float* __restrict__ latent,       // [B, MOE_LATENT=768]
    float* __restrict__ moe_h) {            // [B, TOPK, FF_EXP_CARD=2048]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int k    = blockIdx.y;
    const int t    = blockIdx.z;
    if (row >= FF_EXP_CARD) return;

    const int e = topk_ids[(size_t) t * TOPK + k];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);
    const uint8_t* qs_row = exp_base + (size_t) row * EXP_UP_QS_ROW_BYTES;
    const uint8_t* sc_row = exp_base + EXP_UP_QS_BYTES + (size_t) row * EXP_UP_NB;
    const float* lat = latent + (size_t) t * MOE_LATENT;
    float sum = 0.0f;
    if (lane < EXP_UP_NB) {
        sum = nc_dot_mxfp4_split_blk(qs_row + (size_t) lane * 16, sc_row[lane], lat + lane * 32);
    }
    sum = nc_warp_sum(sum);
    if (lane == 0) {
        moe_h[((size_t) t * TOPK + k) * FF_EXP_CARD + row] = clamped_relu_sqr(sum);
    }
}

// Down projection: [MOE_LATENT=768, FF_EXP_CARD=2048] MXFP4 + weighted sum over TOPK=10 experts
// Writes into upd[t * upd_stride + N + row] for combined AllReduce #2!
// Grid: (MOE_LATENT / 4, B), Block: 128 threads (4 warps, 1 warp per output row)
static __global__ void k_mxfp4_moe_down_accum_batch(
    const char* const* __restrict__ ep_dn,  // [NEXP] pointers
    const int32_t* __restrict__ topk_ids,   // [B, TOPK]
    const float* __restrict__ topk_w,       // [B, TOPK]
    const float* __restrict__ moe_h,        // [B, TOPK, FF_EXP_CARD=2048]
    float* __restrict__ upd,                // [B, upd_stride]
    int upd_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    __shared__ int32_t s_ids[TOPK];
    __shared__ float   s_ws[TOPK];
    if (threadIdx.x < TOPK) {
        s_ids[threadIdx.x] = topk_ids[(size_t) t * TOPK + threadIdx.x];
        s_ws[threadIdx.x]  = topk_w[(size_t) t * TOPK + threadIdx.x];
    }
    __syncthreads();
    if (row >= MOE_LATENT) return;

    float total = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        const int e = s_ids[k];
        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);
        const uint8_t* qs_row = exp_base + (size_t) row * EXP_DN_QS_ROW_BYTES;
        const uint8_t* sc_row = exp_base + EXP_DN_QS_BYTES + (size_t) row * EXP_DN_NB;
        const float* hk = moe_h + ((size_t) t * TOPK + k) * FF_EXP_CARD;
        float sum = 0.0f;
        for (int b = lane; b < EXP_DN_NB; b += 32) {
            sum += nc_dot_mxfp4_split_blk(qs_row + (size_t) b * 16, sc_row[b], hk + b * 32);
        }
        sum = nc_warp_sum(sum);
        if (lane == 0) total += s_ws[k] * sum;
    }
    if (lane == 0) upd[(size_t) t * upd_stride + N + row] = total;
}

// Vectorized Split-MXFP4 block lookup via v_perm_b32 (HIP) / __byte_perm (CUDA) + sudot4 (nc_dp4a)
static __device__ __forceinline__ int2 nc_mxfp4_perm16(int q4) {
    // 2x MXFP4 table: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
    constexpr uint32_t tbl0 = 0x03020100u;
    constexpr uint32_t tbl1 = 0x0C080604u;
    constexpr uint32_t tbl2 = 0xFDFEFF00u;
    constexpr uint32_t tbl3 = 0xF4F8FAFCu;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    const uint32_t q_lo = (uint32_t) q4;
    const uint32_t q_hi = ((uint32_t) q4) >> 4;
    const uint32_t lo_a = __builtin_amdgcn_perm(tbl1, tbl0, q_lo & 0x07070707u);
    const uint32_t lo_b = __builtin_amdgcn_perm(tbl3, tbl2, q_lo & 0x07070707u);
    const uint32_t hi_a = __builtin_amdgcn_perm(tbl1, tbl0, q_hi & 0x07070707u);
    const uint32_t hi_b = __builtin_amdgcn_perm(tbl3, tbl2, q_hi & 0x07070707u);
    const uint32_t rx   = __builtin_amdgcn_perm(lo_b, lo_a, 0x03020100u | ((q_lo & 0x08080808u) >> 1));
    const uint32_t ry   = __builtin_amdgcn_perm(hi_b, hi_a, 0x03020100u | ((q_hi & 0x08080808u) >> 1));
    return make_int2((int) rx, (int) ry);
#else
    const uint32_t sel = 0x32103210u | (((uint32_t) q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16u * (uint32_t) i;
        const uint32_t l  = __byte_perm(tbl0, tbl1, ((uint32_t) q4) >> sh);
        const uint32_t h  = __byte_perm(tbl2, tbl3, ((uint32_t) q4) >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420u),
                     (int) __byte_perm(tmp[0], tmp[1], 0x7531u));
#endif
}

static __device__ __forceinline__ float nc_dot_mxfp4_q8_1_blk(
    const uint8_t* qp, uint8_t sc, const int8_t* xq_blk, float xd) {
    const float d = e8m0_to_fp32_half(sc) * xd;
    const uint4 qw  = *reinterpret_cast<const uint4*>(qp);
    const int4  ax0 = *reinterpret_cast<const int4*>(xq_blk);
    const int4  ax1 = *reinterpret_cast<const int4*>(xq_blk + 16);
    const int2 w0 = nc_mxfp4_perm16((int) qw.x);
    const int2 w1 = nc_mxfp4_perm16((int) qw.y);
    const int2 w2 = nc_mxfp4_perm16((int) qw.z);
    const int2 w3 = nc_mxfp4_perm16((int) qw.w);
    int acc = nc_dp4a(w0.x, ax0.x, 0);
    acc = nc_dp4a(w0.y, ax1.x, acc);
    acc = nc_dp4a(w1.x, ax0.y, acc);
    acc = nc_dp4a(w1.y, ax1.y, acc);
    acc = nc_dp4a(w2.x, ax0.z, acc);
    acc = nc_dp4a(w2.y, ax1.z, acc);
    acc = nc_dp4a(w3.x, ax0.w, acc);
    acc = nc_dp4a(w3.y, ax1.w, acc);
    return d * (float) acc;
}

// Fast Decode (B=1) Split-MXFP4 x Q8_1 sudot4 Up + ReLU^2:
// Grid: (FF_EXP_CARD / 16, TOPK), Block: 256 (8 warps, 2 rows/warp = 16 rows/block)
static __global__ void k_mxfp4_moe_up_relu2_q8_decode(
    const char* const* __restrict__ ep_up,
    const int32_t* __restrict__ topk_ids,  // [TOPK]
    const int8_t*  __restrict__ lat_xq,    // [MOE_LATENT=768]
    const float*   __restrict__ lat_xd,    // [EXP_UP_NB=24]
    float* __restrict__ moe_h) {           // [TOPK, FF_EXP_CARD=2048]
    alignas(16) __shared__ int8_t s_xq[MOE_LATENT];
    __shared__ float  s_xd[EXP_UP_NB];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 768 bytes = 192 int32 loads across 256 threads
    for (int i = tid; i < (MOE_LATENT >> 2); i += blockDim.x) {
        reinterpret_cast<int32_t*>(s_xq)[i] = reinterpret_cast<const int32_t*>(lat_xq)[i];
    }
    if (tid < EXP_UP_NB) {
        s_xd[tid] = lat_xd[tid];
    }
    __syncthreads();

    const int k    = blockIdx.y;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= FF_EXP_CARD) return;

    const int e = topk_ids[k];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);

    int4 ax0{}, ax1{};
    float xd = 0.0f;
    if (lane < EXP_UP_NB) {
        ax0 = *reinterpret_cast<const int4*>(s_xq + lane * 32);
        ax1 = *reinterpret_cast<const int4*>(s_xq + lane * 32 + 16);
        xd  = s_xd[lane];
    }

    float sum0 = 0.0f, sum1 = 0.0f;
    if (lane < EXP_UP_NB) {
        {
            const uint8_t* qp = exp_base + (size_t) row0 * EXP_UP_QS_ROW_BYTES + (size_t) lane * 16;
            const uint8_t  sc = exp_base[EXP_UP_QS_BYTES + (size_t) row0 * EXP_UP_NB + lane];
            const uint4 qw = *reinterpret_cast<const uint4*>(qp);
            const int2 w0 = nc_mxfp4_perm16((int) qw.x);
            const int2 w1 = nc_mxfp4_perm16((int) qw.y);
            const int2 w2 = nc_mxfp4_perm16((int) qw.z);
            const int2 w3 = nc_mxfp4_perm16((int) qw.w);
            int acc = nc_dp4a(w0.x, ax0.x, 0);
            acc = nc_dp4a(w0.y, ax1.x, acc);
            acc = nc_dp4a(w1.x, ax0.y, acc);
            acc = nc_dp4a(w1.y, ax1.y, acc);
            acc = nc_dp4a(w2.x, ax0.z, acc);
            acc = nc_dp4a(w2.y, ax1.z, acc);
            acc = nc_dp4a(w3.x, ax0.w, acc);
            acc = nc_dp4a(w3.y, ax1.w, acc);
            sum0 = e8m0_to_fp32_half(sc) * xd * (float) acc;
        }
        if (row0 + 1 < FF_EXP_CARD) {
            const uint8_t* qp = exp_base + (size_t) (row0 + 1) * EXP_UP_QS_ROW_BYTES + (size_t) lane * 16;
            const uint8_t  sc = exp_base[EXP_UP_QS_BYTES + (size_t) (row0 + 1) * EXP_UP_NB + lane];
            const uint4 qw = *reinterpret_cast<const uint4*>(qp);
            const int2 w0 = nc_mxfp4_perm16((int) qw.x);
            const int2 w1 = nc_mxfp4_perm16((int) qw.y);
            const int2 w2 = nc_mxfp4_perm16((int) qw.z);
            const int2 w3 = nc_mxfp4_perm16((int) qw.w);
            int acc = nc_dp4a(w0.x, ax0.x, 0);
            acc = nc_dp4a(w0.y, ax1.x, acc);
            acc = nc_dp4a(w1.x, ax0.y, acc);
            acc = nc_dp4a(w1.y, ax1.y, acc);
            acc = nc_dp4a(w2.x, ax0.z, acc);
            acc = nc_dp4a(w2.y, ax1.z, acc);
            acc = nc_dp4a(w3.x, ax0.w, acc);
            acc = nc_dp4a(w3.y, ax1.w, acc);
            sum1 = e8m0_to_fp32_half(sc) * xd * (float) acc;
        }
    }
    sum0 = nc_warp_sum(sum0);
    sum1 = nc_warp_sum(sum1);
    if (lane == 0) {
        moe_h[(size_t) k * FF_EXP_CARD + row0] = clamped_relu_sqr(sum0);
        if (row0 + 1 < FF_EXP_CARD) moe_h[(size_t) k * FF_EXP_CARD + row0 + 1] = clamped_relu_sqr(sum1);
    }
}

// Fused Decode (B=1) Split-MXFP4 x Q8_1 sudot4 Up + ReLU^2 -> DIRECT Q8_1 output (zero FP32 moe_h write/quantize!)
// Grid: (FF_EXP_CARD / 32, TOPK) = (64, 10), Block: 256 (8 warps, 4 rows/warp = 32 rows/block == 1 Q8_1 block!)
static __global__ void k_mxfp4_moe_up_relu2_q8_out_decode(
    const char* const* __restrict__ ep_up,
    const int32_t* __restrict__ topk_ids,  // [TOPK]
    const int8_t*  __restrict__ lat_xq,    // [MOE_LATENT=768]
    const float*   __restrict__ lat_xd,    // [EXP_UP_NB=24]
    int8_t*        __restrict__ moe_h_xq,  // [TOPK, FF_EXP_CARD=2048]
    float*         __restrict__ moe_h_xd) { // [TOPK, EXP_DN_NB=64]
    __shared__ float  s_out[32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int k     = blockIdx.y;
    const int blk32 = blockIdx.x;
    const int row0  = blk32 * 32 + warp * 4;
    const int e     = topk_ids[k];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);

    int4 ax0{}, ax1{};
    float xd = 0.0f;
    if (lane < EXP_UP_NB) {
        ax0 = __ldg(reinterpret_cast<const int4*>(lat_xq + lane * 32));
        ax1 = __ldg(reinterpret_cast<const int4*>(lat_xq + lane * 32 + 16));
        xd  = __ldg(lat_xd + lane);
    }

    float acc[4] = {0, 0, 0, 0};
    if (lane < EXP_UP_NB) {
        uint4 qw[4];
        uint8_t sc[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            qw[r] = *reinterpret_cast<const uint4*>(exp_base + (size_t) row * EXP_UP_QS_ROW_BYTES + (size_t) lane * 16);
            sc[r] = exp_base[EXP_UP_QS_BYTES + (size_t) row * EXP_UP_NB + lane];
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int s = 0;
            { const int2 w = nc_mxfp4_perm16((int) qw[r].x); s = nc_dp4a(w.x, ax0.x, s); s = nc_dp4a(w.y, ax1.x, s); }
            { const int2 w = nc_mxfp4_perm16((int) qw[r].y); s = nc_dp4a(w.x, ax0.y, s); s = nc_dp4a(w.y, ax1.y, s); }
            { const int2 w = nc_mxfp4_perm16((int) qw[r].z); s = nc_dp4a(w.x, ax0.z, s); s = nc_dp4a(w.y, ax1.z, s); }
            { const int2 w = nc_mxfp4_perm16((int) qw[r].w); s = nc_dp4a(w.x, ax0.w, s); s = nc_dp4a(w.y, ax1.w, s); }
            acc[r] = e8m0_to_fp32_half(sc[r]) * xd * (float) s;
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = nc_warp_sum(acc[r]);
        if (lane == 0) s_out[warp * 4 + r] = clamped_relu_sqr(sum);
    }
    __syncthreads();

    if (tid < 32) {
        const float v = s_out[tid];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            if (other > amax) amax = other;
        }
        const float d     = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        moe_h_xq[(size_t) k * FF_EXP_CARD + blk32 * 32 + tid] = (int8_t) __float2int_rn(v * inv_d);
        if (tid == 0) moe_h_xd[(size_t) k * EXP_DN_NB + blk32] = d;
    }
}

// High-parallelism Decode (B=1) Split-MXFP4 x Q8_1 sudot4 Down: 1 expert per block (Grid = (MOE_LATENT/8, TOPK) = 960 blocks, Block = 128)
static __global__ void k_mxfp4_moe_down_q8_decode_10(
    const char* const* __restrict__ ep_dn,
    const int32_t* __restrict__ topk_ids,  // [TOPK=10]
    const float*   __restrict__ topk_w,    // [TOPK=10]
    const int8_t*  __restrict__ moe_h_xq,  // [TOPK, FF_EXP_CARD=2048]
    const float*   __restrict__ moe_h_xd,  // [TOPK, EXP_DN_NB=64]
    float* __restrict__ part_dn) {         // [TOPK, MOE_LATENT=768]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    const int k    = blockIdx.y;  // 0..9
    if (row0 >= MOE_LATENT) return;

    const int e  = topk_ids[k];
    const float kw = topk_w[k];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);
    const int8_t* xqk = moe_h_xq + (size_t) k * FF_EXP_CARD;
    const float*  xdk = moe_h_xd + (size_t) k * EXP_DN_NB;
    float s0 = 0.0f, s1 = 0.0f;
    for (int b = lane; b < EXP_DN_NB; b += 32) {
        const float xd = xdk[b];
        const int8_t* xp = xqk + b * 32;
        s0 += nc_dot_mxfp4_q8_1_blk(
            exp_base + (size_t) row0 * EXP_DN_QS_ROW_BYTES + (size_t) b * 16,
            exp_base[EXP_DN_QS_BYTES + (size_t) row0 * EXP_DN_NB + b],
            xp, xd);
        s1 += nc_dot_mxfp4_q8_1_blk(
            exp_base + (size_t) (row0 + 1) * EXP_DN_QS_ROW_BYTES + (size_t) b * 16,
            exp_base[EXP_DN_QS_BYTES + (size_t) (row0 + 1) * EXP_DN_NB + b],
            xp, xd);
    }
    const float t0 = kw * nc_warp_sum(s0);
    const float t1 = kw * nc_warp_sum(s1);
    if (lane == 0) {
        part_dn[(size_t) k * MOE_LATENT + row0]     = t0;
        part_dn[(size_t) k * MOE_LATENT + row0 + 1] = t1;
    }
}

// Fast Decode (B=1) Split-MXFP4 x Q8_1 sudot4 Down split across 5 expert groups (deterministic):
// Grid: (MOE_LATENT / 8, 5), Block: 128 (4 warps, 2 rows/warp = 8 rows/block)
static __global__ void k_mxfp4_moe_down_q8_decode_parts(
    const char* const* __restrict__ ep_dn,
    const int32_t* __restrict__ topk_ids,  // [TOPK=10]
    const float*   __restrict__ topk_w,    // [TOPK=10]
    const int8_t*  __restrict__ moe_h_xq,  // [TOPK, FF_EXP_CARD=2048]
    const float*   __restrict__ moe_h_xd,  // [TOPK, EXP_DN_NB=64]
    float* __restrict__ part_dn) {         // [5, MOE_LATENT=768]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    const int grp  = blockIdx.y;  // 0..4 (2 experts per group)
    if (row0 >= MOE_LATENT) return;

    float tot0 = 0.0f, tot1 = 0.0f;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int k = grp * 2 + m;
        const int e = topk_ids[k];
        const float kw = topk_w[k];
        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);
        const int8_t* xqk = moe_h_xq + (size_t) k * FF_EXP_CARD;
        const float*  xdk = moe_h_xd + (size_t) k * EXP_DN_NB;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int b = it * 32 + lane;
            const float xd = __ldg(xdk + b);
            const int8_t* xp = xqk + b * 32;
            const float d0 = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) row0 * EXP_DN_NB + b]) * xd;
            const float d1 = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) (row0 + 1) * EXP_DN_NB + b]) * xd;
            const int4 ax0 = __ldg(reinterpret_cast<const int4*>(xp));
            const int4 ax1 = __ldg(reinterpret_cast<const int4*>(xp + 16));
            const uint4 qw = *reinterpret_cast<const uint4*>(exp_base + (size_t) row0 * EXP_DN_QS_ROW_BYTES + (size_t) b * 16);
            const uint4 qw1 = *reinterpret_cast<const uint4*>(exp_base + (size_t) (row0 + 1) * EXP_DN_QS_ROW_BYTES + (size_t) b * 16);
            int acc0 = 0;
            { const int2 w = nc_mxfp4_perm16((int) qw.x); acc0 = nc_dp4a(w.x, ax0.x, acc0); acc0 = nc_dp4a(w.y, ax1.x, acc0); }
            { const int2 w = nc_mxfp4_perm16((int) qw.y); acc0 = nc_dp4a(w.x, ax0.y, acc0); acc0 = nc_dp4a(w.y, ax1.y, acc0); }
            { const int2 w = nc_mxfp4_perm16((int) qw.z); acc0 = nc_dp4a(w.x, ax0.z, acc0); acc0 = nc_dp4a(w.y, ax1.z, acc0); }
            { const int2 w = nc_mxfp4_perm16((int) qw.w); acc0 = nc_dp4a(w.x, ax0.w, acc0); acc0 = nc_dp4a(w.y, ax1.w, acc0); }
            s0 += d0 * (float) acc0;

            int acc1 = 0;
            { const int2 w = nc_mxfp4_perm16((int) qw1.x); acc1 = nc_dp4a(w.x, ax0.x, acc1); acc1 = nc_dp4a(w.y, ax1.x, acc1); }
            { const int2 w = nc_mxfp4_perm16((int) qw1.y); acc1 = nc_dp4a(w.x, ax0.y, acc1); acc1 = nc_dp4a(w.y, ax1.y, acc1); }
            { const int2 w = nc_mxfp4_perm16((int) qw1.z); acc1 = nc_dp4a(w.x, ax0.z, acc1); acc1 = nc_dp4a(w.y, ax1.z, acc1); }
            { const int2 w = nc_mxfp4_perm16((int) qw1.w); acc1 = nc_dp4a(w.x, ax0.w, acc1); acc1 = nc_dp4a(w.y, ax1.w, acc1); }
            s1 += d1 * (float) acc1;
        }
        tot0 += kw * s0;
        tot1 += kw * s1;
    }
    tot0 = nc_warp_sum(tot0);
    tot1 = nc_warp_sum(tot1);
    if (lane == 0) {
        part_dn[(size_t) grp * MOE_LATENT + row0]     = tot0;
        part_dn[(size_t) grp * MOE_LATENT + row0 + 1] = tot1;
    }
}

// Reduce [5, MOE_LATENT] partials -> upd[N .. N + MOE_LATENT - 1]: Grid = 3, Block = 256
static __global__ void k_mxfp4_moe_down_reduce(
    const float* __restrict__ part_dn,
    float* __restrict__ upd,
    int upd_stride) {
    (void) upd_stride;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= MOE_LATENT) return;
    upd[N + r] = part_dn[0 * MOE_LATENT + r]
               + part_dn[1 * MOE_LATENT + r]
               + part_dn[2 * MOE_LATENT + r]
               + part_dn[3 * MOE_LATENT + r]
               + part_dn[4 * MOE_LATENT + r];
}

// Zero MoE output slice upd[t, N .. N + MOE_LATENT - 1] before grouped atomic accumulation
// Grid: (MOE_LATENT / 256, B), Block: 256
static __global__ void k_zero_moe_upd(float* __restrict__ upd, int upd_stride) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (r < MOE_LATENT) upd[(size_t) t * upd_stride + N + r] = 0.0f;
}

// Zero-sync GPU expert bucketing for prefill (B > 1, M = B * TOPK <= PREFILL_MAX_B * TOPK):
// Grid: 1, Block: 512 (== NEXP)
static __global__ void k_moe_group_tokens(
    const int32_t* __restrict__ topk_ids,  // [B * TOPK]
    const float*   __restrict__ topk_w,    // [B * TOPK]
    int M,
    int32_t* __restrict__ out_n_act,       // [1]
    int32_t* __restrict__ act_exp,         // [NEXP]
    int32_t* __restrict__ act_off,         // [NEXP]
    int32_t* __restrict__ act_cnt,         // [NEXP]
    int32_t* __restrict__ grp_tk,          // [M]
    float*   __restrict__ grp_w) {         // [M]
    const int tid = threadIdx.x;
    __shared__ int32_t s_cnt[NEXP];
    __shared__ int32_t s_cur[NEXP];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < M; i += NEXP) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int run = 0;
        int n_act = 0;
        for (int e = 0; e < NEXP; ++e) {
            const int c = s_cnt[e];
            s_cur[e] = run;
            if (c > 0) {
                act_exp[n_act] = e;
                act_off[n_act] = run;
                act_cnt[n_act] = c;
                ++n_act;
            }
            run += c;
        }
        *out_n_act = n_act;
    }
    __syncthreads();

    for (int i = tid; i < M; i += NEXP) {
        const int e = topk_ids[i];
        const int p = atomicAdd(&s_cur[e], 1);
        grp_tk[p] = i;
        grp_w[p]  = topk_w[i];
    }
}

// Expert-Grouped Prefill Split-MXFP4 x Q8_1 sudot4 Up + ReLU^2:
// Grid: (FF_EXP_CARD / 8, NEXP), Block: 128 (4 warps, 2 rows/warp = 8 rows/block)
// Loads each expert's MXFP4 weight once for up to 4 tokens in the expert's bucket!
static __global__ void k_mxfp4_moe_up_grouped(
    const char* const* __restrict__ ep_up,
    const int32_t* __restrict__ d_n_act,
    const int32_t* __restrict__ act_exp,
    const int32_t* __restrict__ act_off,
    const int32_t* __restrict__ act_cnt,
    const int32_t* __restrict__ grp_tk,
    const int8_t*  __restrict__ lat_xq,    // [B, MOE_LATENT]
    const float*   __restrict__ lat_xd,    // [B, EXP_UP_NB]
    float*         __restrict__ moe_h) {   // [B * TOPK, FF_EXP_CARD]
    const int ai = blockIdx.y;
    if (ai >= *d_n_act) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= FF_EXP_CARD) return;

    const int e   = act_exp[ai];
    const int off = act_off[ai];
    const int cnt = act_cnt[ai];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);

    int2 r0w0{}, r0w1{}, r0w2{}, r0w3{};
    int2 r1w0{}, r1w1{}, r1w2{}, r1w3{};
    float sc0 = 0.0f, sc1 = 0.0f;
    if (lane < EXP_UP_NB) {
        {
            const uint4 qw = *reinterpret_cast<const uint4*>(exp_base + (size_t) row0 * EXP_UP_QS_ROW_BYTES + (size_t) lane * 16);
            r0w0 = nc_mxfp4_perm16((int) qw.x);
            r0w1 = nc_mxfp4_perm16((int) qw.y);
            r0w2 = nc_mxfp4_perm16((int) qw.z);
            r0w3 = nc_mxfp4_perm16((int) qw.w);
            sc0  = e8m0_to_fp32_half(exp_base[EXP_UP_QS_BYTES + (size_t) row0 * EXP_UP_NB + lane]);
        }
        if (row0 + 1 < FF_EXP_CARD) {
            const uint4 qw = *reinterpret_cast<const uint4*>(exp_base + (size_t) (row0 + 1) * EXP_UP_QS_ROW_BYTES + (size_t) lane * 16);
            r1w0 = nc_mxfp4_perm16((int) qw.x);
            r1w1 = nc_mxfp4_perm16((int) qw.y);
            r1w2 = nc_mxfp4_perm16((int) qw.z);
            r1w3 = nc_mxfp4_perm16((int) qw.w);
            sc1  = e8m0_to_fp32_half(exp_base[EXP_UP_QS_BYTES + (size_t) (row0 + 1) * EXP_UP_NB + lane]);
        }
    }

    for (int p0 = 0; p0 < cnt; p0 += 4) {
        const int nt = (p0 + 4 <= cnt) ? 4 : (cnt - p0);
        int32_t tk[4] = {};
        float s0[4] = {}, s1[4] = {};
        for (int m = 0; m < nt; ++m) {
            tk[m] = grp_tk[off + p0 + m];
            if (lane < EXP_UP_NB) {
                const int tok = tk[m] / TOPK;
                const int8_t* xp = lat_xq + (size_t) tok * MOE_LATENT + lane * 32;
                const float xd   = __ldg(lat_xd + (size_t) tok * EXP_UP_NB + lane);
                const int4 ax0 = __ldg(reinterpret_cast<const int4*>(xp));
                const int4 ax1 = __ldg(reinterpret_cast<const int4*>(xp + 16));

                int a0 = nc_dp4a(r0w0.x, ax0.x, 0);
                a0 = nc_dp4a(r0w0.y, ax1.x, a0);
                a0 = nc_dp4a(r0w1.x, ax0.y, a0);
                a0 = nc_dp4a(r0w1.y, ax1.y, a0);
                a0 = nc_dp4a(r0w2.x, ax0.z, a0);
                a0 = nc_dp4a(r0w2.y, ax1.z, a0);
                a0 = nc_dp4a(r0w3.x, ax0.w, a0);
                a0 = nc_dp4a(r0w3.y, ax1.w, a0);
                s0[m] = sc0 * xd * (float) a0;

                if (row0 + 1 < FF_EXP_CARD) {
                    int a1 = nc_dp4a(r1w0.x, ax0.x, 0);
                    a1 = nc_dp4a(r1w0.y, ax1.x, a1);
                    a1 = nc_dp4a(r1w1.x, ax0.y, a1);
                    a1 = nc_dp4a(r1w1.y, ax1.y, a1);
                    a1 = nc_dp4a(r1w2.x, ax0.z, a1);
                    a1 = nc_dp4a(r1w2.y, ax1.z, a1);
                    a1 = nc_dp4a(r1w3.x, ax0.w, a1);
                    a1 = nc_dp4a(r1w3.y, ax1.w, a1);
                    s1[m] = sc1 * xd * (float) a1;
                }
            }
        }
        for (int m = 0; m < nt; ++m) {
            const float v0 = nc_warp_sum(s0[m]);
            const float v1 = nc_warp_sum(s1[m]);
            if (lane == 0) {
                moe_h[(size_t) tk[m] * FF_EXP_CARD + row0] = clamped_relu_sqr(v0);
                if (row0 + 1 < FF_EXP_CARD) moe_h[(size_t) tk[m] * FF_EXP_CARD + row0 + 1] = clamped_relu_sqr(v1);
            }
        }
    }
}

// Expert-Grouped Prefill Split-MXFP4 x Q8_1 sudot4 Down + Weighted Accum:
// Grid: (MOE_LATENT / 8, NEXP), Block: 128 (4 warps, 2 rows/warp = 8 rows/block)
// Note: EXP_DN_NB = 64 blocks -> each lane holds 2 blocks in registers across up to 4 tokens/tile!
static __global__ void k_mxfp4_moe_down_grouped(
    const char* const* __restrict__ ep_dn,
    const int32_t* __restrict__ d_n_act,
    const int32_t* __restrict__ act_exp,
    const int32_t* __restrict__ act_off,
    const int32_t* __restrict__ act_cnt,
    const int32_t* __restrict__ grp_tk,
    const float*   __restrict__ grp_w,
    const int8_t*  __restrict__ moe_h_xq,  // [B * TOPK, FF_EXP_CARD]
    const float*   __restrict__ moe_h_xd,  // [B * TOPK, EXP_DN_NB=64]
    float*         __restrict__ upd,       // [B, upd_stride]
    int upd_stride) {
    const int ai = blockIdx.y;
    if (ai >= *d_n_act) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= MOE_LATENT) return;

    const int e   = act_exp[ai];
    const int off = act_off[ai];
    const int cnt = act_cnt[ai];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);

    // Preload 2 weight blocks per lane (b = lane, b = lane + 32) ONCE for the entire expert bucket!
    int2 r0w[2][4]{}, r1w[2][4]{};
    float sc0[2]{}, sc1[2]{};
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int b = lane + it * 32;
        const uint4 qw0 = *reinterpret_cast<const uint4*>(exp_base + (size_t) row0 * EXP_DN_QS_ROW_BYTES + (size_t) b * 16);
        r0w[it][0] = nc_mxfp4_perm16((int) qw0.x);
        r0w[it][1] = nc_mxfp4_perm16((int) qw0.y);
        r0w[it][2] = nc_mxfp4_perm16((int) qw0.z);
        r0w[it][3] = nc_mxfp4_perm16((int) qw0.w);
        sc0[it]    = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) row0 * EXP_DN_NB + b]);
        if (row0 + 1 < MOE_LATENT) {
            const uint4 qw1 = *reinterpret_cast<const uint4*>(exp_base + (size_t) (row0 + 1) * EXP_DN_QS_ROW_BYTES + (size_t) b * 16);
            r1w[it][0] = nc_mxfp4_perm16((int) qw1.x);
            r1w[it][1] = nc_mxfp4_perm16((int) qw1.y);
            r1w[it][2] = nc_mxfp4_perm16((int) qw1.z);
            r1w[it][3] = nc_mxfp4_perm16((int) qw1.w);
            sc1[it]    = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) (row0 + 1) * EXP_DN_NB + b]);
        }
    }

    for (int p0 = 0; p0 < cnt; p0 += 4) {
        const int nt = (p0 + 4 <= cnt) ? 4 : (cnt - p0);
        int32_t tk[4] = {};
        float gw[4] = {}, s0[4] = {}, s1[4] = {};
        for (int m = 0; m < nt; ++m) {
            tk[m] = grp_tk[off + p0 + m];
            gw[m] = grp_w[off + p0 + m];
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int b = lane + it * 32;
                const int8_t* xp = moe_h_xq + (size_t) tk[m] * FF_EXP_CARD + b * 32;
                const float xd   = __ldg(moe_h_xd + (size_t) tk[m] * EXP_DN_NB + b);
                const int4 ax0 = __ldg(reinterpret_cast<const int4*>(xp));
                const int4 ax1 = __ldg(reinterpret_cast<const int4*>(xp + 16));

                int a0 = nc_dp4a(r0w[it][0].x, ax0.x, 0);
                a0 = nc_dp4a(r0w[it][0].y, ax1.x, a0);
                a0 = nc_dp4a(r0w[it][1].x, ax0.y, a0);
                a0 = nc_dp4a(r0w[it][1].y, ax1.y, a0);
                a0 = nc_dp4a(r0w[it][2].x, ax0.z, a0);
                a0 = nc_dp4a(r0w[it][2].y, ax1.z, a0);
                a0 = nc_dp4a(r0w[it][3].x, ax0.w, a0);
                a0 = nc_dp4a(r0w[it][3].y, ax1.w, a0);
                acc0 += sc0[it] * xd * (float) a0;

                if (row0 + 1 < MOE_LATENT) {
                    int a1 = nc_dp4a(r1w[it][0].x, ax0.x, 0);
                    a1 = nc_dp4a(r1w[it][0].y, ax1.x, a1);
                    a1 = nc_dp4a(r1w[it][1].x, ax0.y, a1);
                    a1 = nc_dp4a(r1w[it][1].y, ax1.y, a1);
                    a1 = nc_dp4a(r1w[it][2].x, ax0.z, a1);
                    a1 = nc_dp4a(r1w[it][2].y, ax1.z, a1);
                    a1 = nc_dp4a(r1w[it][3].x, ax0.w, a1);
                    a1 = nc_dp4a(r1w[it][3].y, ax1.w, a1);
                    acc1 += sc1[it] * xd * (float) a1;
                }
            }
            s0[m] = acc0;
            s1[m] = acc1;
        }
        for (int m = 0; m < nt; ++m) {
            const float v0 = nc_warp_sum(s0[m]);
            const float v1 = nc_warp_sum(s1[m]);
            if (lane == 0) {
                const int tok = tk[m] / TOPK;
                atomicAdd(&upd[(size_t) tok * upd_stride + N + row0], gw[m] * v0);
                if (row0 + 1 < MOE_LATENT) atomicAdd(&upd[(size_t) tok * upd_stride + N + row0 + 1], gw[m] * v1);
            }
        }
    }
}

}  // namespace fnx::nc
