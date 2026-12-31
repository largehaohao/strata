// GPU kernels for NemoChonk-Nano-95B-A7B (Mistral 5 Nano Preview, MXFP4_MOE) dual-GPU split engine.
// Portable across AMD HIP (gfx1100/gfx1201, wave32) and NVIDIA CUDA (sm_86/sm_120, warp32).
// Includes vectorized decode kernels and batched prefill kernels (B <= PREFILL_MAX_B).
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"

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

// v of the lane whose number differs by the one bit o (16, 8, 4, 2 or 1). A lane permute in the vector unit: HIP's own
// __shfl_xor goes through the LDS permute. An inactive lane reads as 0 in both.
template <typename T>
static __device__ __forceinline__ T nc_shfl_xor(T v, int o) {
    static_assert(sizeof(T) == 4, "32-bit values only");
#if (defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t r;
    switch (o) {
        case 16: r = __builtin_amdgcn_permlanex16(0u, u, 0x76543210u, 0xfedcba98u, false, true); break;
        case 8:  r = __builtin_amdgcn_update_dpp(0u, u, 0x168, 0xf, 0xf, true); break;   // row_xmask:8
        case 4:  r = __builtin_amdgcn_update_dpp(0u, u, 0x164, 0xf, 0xf, true); break;
        case 2:  r = __builtin_amdgcn_update_dpp(0u, u, 0x162, 0xf, 0xf, true); break;
        default: r = __builtin_amdgcn_update_dpp(0u, u, 0x161, 0xf, 0xf, true); break;
    }
    return __builtin_bit_cast(T, r);
#else
    return __shfl_xor_sync(0xffffffffu, v, o);
#endif
}

static __device__ __forceinline__ float nc_warp_sum(float v) {
    v += nc_shfl_xor(v, 16);
    v += nc_shfl_xor(v, 8);
    v += nc_shfl_xor(v, 4);
    v += nc_shfl_xor(v, 2);
    v += nc_shfl_xor(v, 1);
    return v;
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

static __device__ __forceinline__ void nc_sys_store_u64_rlx(uint64_t* p, uint64_t v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *reinterpret_cast<volatile uint64_t*>(p) = v;
#endif
}

static __device__ __forceinline__ void nc_sys_store_u32_rlx(uint32_t* p, uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

static __device__ __forceinline__ void nc_sys_store_i32_rlx(int32_t* p, int32_t v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *reinterpret_cast<volatile int32_t*>(p) = v;
#endif
}

static __device__ __forceinline__ int32_t nc_sys_load_i32_rlx(const int32_t* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile int32_t*>(p);
#endif
}

static __device__ __forceinline__ void nc_sys_store_f32_rlx(float* p, float v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *reinterpret_cast<volatile float*>(p) = v;
#endif
}

static __device__ __forceinline__ float nc_sys_load_f32_rlx(const float* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

static __device__ __forceinline__ void nc_sys_store_f4_rlx(float* p, const float4& v) {
    uint64_t w[2];
    __builtin_memcpy(w, &v, sizeof(w));
    uint64_t* p64 = reinterpret_cast<uint64_t*>(p);
    nc_sys_store_u64_rlx(p64 + 0, w[0]);
    nc_sys_store_u64_rlx(p64 + 1, w[1]);
}

static __device__ __forceinline__ void nc_sys_store_u4_rlx(uint4* p, const uint4& v) {
    uint64_t w[2];
    __builtin_memcpy(w, &v, sizeof(w));
    uint64_t* p64 = reinterpret_cast<uint64_t*>(p);
    nc_sys_store_u64_rlx(p64 + 0, w[0]);
    nc_sys_store_u64_rlx(p64 + 1, w[1]);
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

// Fast device helper: pack float to uint16_t IEEE fp16
static __device__ __forceinline__ uint16_t nc_f32_to_fp16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// Quantize one value per lane in a 32-lane warp to Split-Q8 (int8 + uint16_t fp16 block scale)
static __device__ __forceinline__ int8_t nc_warp_quant_q8(float val, int lane, uint16_t& out_d16) {
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = nc_shfl_xor(amax, o);
        if (other > amax) amax = other;
    }
    const uint16_t d16 = nc_f32_to_fp16_bits(amax * (1.0f / 127.0f));
    const float d      = nc_fp16_bits_to_f32(d16);
    const float inv    = (d > 0.0f) ? (1.0f / d) : 0.0f;
    if (lane == 0) out_d16 = d16;
    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t) q;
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
//    PICTURES: an id below 0 stands for row ~id of `picture_rows` (bf16)
// -----------------------------------------------------------------------------
template <bool PICTURES>
static __global__ void k_embd_init_streams_batch(
    const uint8_t* __restrict__ embd_q8,
    const uint16_t* __restrict__ picture_rows,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= N) return;
    const int token_id = token_ids[t];
    if constexpr (PICTURES) {
        if (token_id < 0) {
            const float v = __uint_as_float((uint32_t) picture_rows[(size_t) (~token_id) * N + i] << 16);
            float* dst = streams + (size_t) t * (HC * N);
            dst[0 * N + i] = v;
            dst[1 * N + i] = v;
            dst[2 * N + i] = v;
            return;
        }
    }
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
        const float other = nc_shfl_xor(amax, o);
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

// Multi-token Split-Q8_0 x Q8_1 sudot4 GEMM for B=2..8 (reads weights ONCE across all B tokens; ROWS_W=2 for B<=4)
// Grid: (n_out + 8 * ROWS_W - 1) / (8 * ROWS_W), Block: 256 (8 warps, ROWS_W rows/warp)
template <int MAX_T>
static __global__ void k_q8s_gemm_small_b_sudot4(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    float*          __restrict__ y,
    int n_in,
    int n_out,
    int B,
    int y_stride,
    int y_offset,
    float scale,
    bool add_to_y,
    bool apply_relu2) {
    constexpr int ROWS_W = (MAX_T <= 4) ? 2 : 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * ROWS_W;
    if (row0 >= n_out) return;

    const int nb = n_in >> 5;
    float acc[ROWS_W][MAX_T];
    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[r][t] = 0.0f;
    }

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        int4  av[MAX_T];
        float da[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < B) {
                av[t] = __ldg(reinterpret_cast<const int4*>(xq + (size_t) t * n_in + c));
                da[t] = __ldg(xd + (size_t) t * nb + b);
            } else {
                av[t] = make_int4(0, 0, 0, 0);
                da[t] = 0.0f;
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            if (row >= n_out) break;
            const int4  wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= B) break;
                int s = nc_dp4a(wv.x, av[t].x, 0);
                s = nc_dp4a(wv.y, av[t].y, s);
                s = nc_dp4a(wv.z, av[t].z, s);
                s = nc_dp4a(wv.w, av[t].w, s);
                acc[r][t] = fmaf(dw * da[t], (float) s, acc[r][t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= B) break;
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const float sum = nc_warp_sum(acc[r][t]);
            const int row = row0 + r;
            if (lane == 0 && row < n_out) {
                float v = sum * scale;
                if (apply_relu2) v = clamped_relu_sqr(v);
                float& dst = y[(size_t) t * y_stride + y_offset + row];
                dst = add_to_y ? (dst + v) : v;
            }
        }
    }
}

// Per-row GPU Argmax for fast greedy speculative verification (smallest index breaks ties)
// Grid: B, Block: 256
static __global__ void k_argmax_rows(
    const float* __restrict__ logits, // [B, n_cols]
    int n_cols,
    int32_t* __restrict__ out_id,     // [B]
    float*   __restrict__ out_val) {  // [B]
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + (size_t) t * n_cols;

    float   bv = -INFINITY;
    int32_t bi = -1;
    for (int i = tid; i < n_cols; i += 256) {
        const float v = row[i];
        if (isfinite(v) && (bi < 0 || v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) {
        s_val[warp] = bv;
        s_idx[warp] = bi;
    }
    __syncthreads();

    if (warp == 0) {
        float   wv = (tid < 8) ? s_val[tid] : -INFINITY;
        int32_t wi = (tid < 8) ? s_idx[tid] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_down_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (tid == 0) {
            out_id[t]  = (wi >= 0) ? wi : 0;
            out_val[t] = (wi >= 0) ? wv : -INFINITY;
        }
    }
}

static __device__ __forceinline__ void nc_top2_update(
    float& v1, int32_t& i1, float& v2, float cv, int32_t ci, float cv2 = -INFINITY) {
    if (ci >= 0 && isfinite(cv)) {
        if (i1 < 0 || cv > v1 || (cv == v1 && ci < i1)) {
            if (i1 >= 0 && v1 > v2) v2 = v1;
            v1 = cv;
            i1 = ci;
        } else if (cv > v2) {
            v2 = cv;
        }
    }
    if (isfinite(cv2) && cv2 > v2) v2 = cv2;
}

// Fused LM-Head + Stage-1 Parallel Top-2 Argmax (B=1, ROWS_W rows/warp)
// Grid: (n_out + 8 * ROWS_W - 1) / (8 * ROWS_W), Block: 256
template <int ROWS_W = 4>
static __global__ void k_q8s_gemv_argmax_part_sudot4(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    int n_out,
    float*          __restrict__ part_val,
    int32_t*        __restrict__ part_id,
    float*          __restrict__ part_val2 = nullptr) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * ROWS_W;
    const int nb   = n_in >> 5;

    float   wv = -INFINITY, wv2 = -INFINITY;
    int32_t wi = -1;
    if (row0 < n_out) {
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
                const int4 wv4 = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
                const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
                int s = nc_dp4a(wv4.x, av.x, 0);
                s = nc_dp4a(wv4.y, av.y, s);
                s = nc_dp4a(wv4.z, av.z, s);
                s = nc_dp4a(wv4.w, av.w, s);
                acc[r] = fmaf(dw * da, (float) s, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const float sum = nc_warp_sum(acc[r]);
            const int row = row0 + r;
            if (lane == 0 && row < n_out) {
                nc_top2_update(wv, wi, wv2, sum, row);
            }
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_val2[8];
    if (lane == 0) {
        s_val[warp]  = wv;
        s_idx[warp]  = wi;
        s_val2[warp] = wv2;
    }
    __syncthreads();
    if (warp == 0) {
        float   bv  = (lane < 8) ? s_val[lane]  : -INFINITY;
        int32_t bi  = (lane < 8) ? s_idx[lane]  : -1;
        float   bv2 = (lane < 8) ? s_val2[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov  = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi  = __shfl_down_sync(0xffffffffu, bi, off);
            const float   ov2 = __shfl_down_sync(0xffffffffu, bv2, off);
            nc_top2_update(bv, bi, bv2, ov, oi, ov2);
        }
        if (lane == 0) {
            part_val[blockIdx.x] = bv;
            part_id[blockIdx.x]  = bi;
            if (part_val2) part_val2[blockIdx.x] = bv2;
        }
    }
}

// Indexed Dynamic-Vocab LM-Head + Stage-1 Parallel Top-2 Argmax (B=1 MTP draft, skips row < 0)
// Grid: (n_rows + 8 * ROWS_W - 1) / (8 * ROWS_W), Block: 256
template <int ROWS_W = 4>
static __global__ void k_q8s_gemv_argmax_indexed_part_sudot4(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    const int32_t*  __restrict__ d_rows,
    int n_rows,
    float*          __restrict__ part_val,
    int32_t*        __restrict__ part_id,
    float*          __restrict__ part_val2 = nullptr,
    int32_t id_off = 0,                  // d_rows == nullptr: rows 0..n_rows-1; id_off is added to the ids
    float*          __restrict__ row_logits = nullptr) {   // [n_rows], -INFINITY for a row id below 0
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos0 = (blockIdx.x * 8 + warp) * ROWS_W;
    const int nb   = n_in >> 5;

    int32_t rows[ROWS_W];
    bool any_valid = false;
    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) {
        const int p = pos0 + r;
        const int row = (p < n_rows) ? (d_rows ? d_rows[p] : p) : -1;
        rows[r] = row;
        if (row >= 0) any_valid = true;
    }

    float   wv = -INFINITY, wv2 = -INFINITY;
    int32_t wi = -1;
    if (any_valid) {
        float acc[ROWS_W];
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) acc[r] = 0.0f;

        for (int c = lane * 16; c < n_in; c += 512) {
            const int b = c >> 5;
            const int4 av = __ldg(reinterpret_cast<const int4*>(xq + c));
            const float da = __ldg(xd + b);
            #pragma unroll
            for (int r = 0; r < ROWS_W; ++r) {
                const int row = rows[r];
                if (row < 0) continue;
                const int4 wv4 = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
                const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
                int s = nc_dp4a(wv4.x, av.x, 0);
                s = nc_dp4a(wv4.y, av.y, s);
                s = nc_dp4a(wv4.z, av.z, s);
                s = nc_dp4a(wv4.w, av.w, s);
                acc[r] = fmaf(dw * da, (float) s, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = rows[r];
            if (row < 0) continue;
            const float sum = nc_warp_sum(acc[r]);
            if (lane == 0) {
                nc_top2_update(wv, wi, wv2, sum, row + id_off);
                if (row_logits) row_logits[pos0 + r] = sum;
            }
        }
    }
    if (row_logits && lane < ROWS_W && pos0 + lane < n_rows && rows[lane] < 0) row_logits[pos0 + lane] = -INFINITY;

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_val2[8];
    if (lane == 0) {
        s_val[warp]  = wv;
        s_idx[warp]  = wi;
        s_val2[warp] = wv2;
    }
    __syncthreads();
    if (warp == 0) {
        float   bv  = (lane < 8) ? s_val[lane]  : -INFINITY;
        int32_t bi  = (lane < 8) ? s_idx[lane]  : -1;
        float   bv2 = (lane < 8) ? s_val2[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov  = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi  = __shfl_down_sync(0xffffffffu, bi, off);
            const float   ov2 = __shfl_down_sync(0xffffffffu, bv2, off);
            nc_top2_update(bv, bi, bv2, ov, oi, ov2);
        }
        if (lane == 0) {
            part_val[blockIdx.x] = bv;
            part_id[blockIdx.x]  = bi;
            if (part_val2) part_val2[blockIdx.x] = bv2;
        }
    }
}

// Fused LM-Head + Stage-1 Parallel Argmax for small verify batches B=2..8
// ROWS_W=2 for B<=4 (2-row ILP, 8192 blocks for 131072), ROWS_W=1 for B>4 (low VGPR, 16384 blocks)
template <int MAX_T>
static __global__ void k_q8s_gemm_small_b_argmax_part_sudot4(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    int n_out,
    float*          __restrict__ part_val,  // [MAX_T, n_parts]
    int32_t*        __restrict__ part_id,   // [MAX_T, n_parts]
    float*          __restrict__ logits = nullptr) { // optional [MAX_T, n_out]
    constexpr int ROWS_W = (MAX_T <= 4) ? 2 : 1;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 8 + warp) * ROWS_W;
    const int n_parts = gridDim.x;
    const int nb      = n_in >> 5;

    float   wv[MAX_T];
    int32_t wi[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) { wv[t] = -INFINITY; wi[t] = -1; }

    if (row0 < n_out) {
        float acc[ROWS_W][MAX_T];
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[r][t] = 0.0f;
        }
        for (int c = lane * 16; c < n_in; c += 512) {
            const int b = c >> 5;
            int4  av[MAX_T];
            float da[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                av[t] = __ldg(reinterpret_cast<const int4*>(xq + (size_t) t * n_in + c));
                da[t] = __ldg(xd + (size_t) t * nb + b);
            }
            #pragma unroll
            for (int r = 0; r < ROWS_W; ++r) {
                const int row = row0 + r;
                if (row >= n_out) break;
                const int4  wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
                const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    int s = nc_dp4a(wv.x, av[t].x, 0);
                    s = nc_dp4a(wv.y, av[t].y, s);
                    s = nc_dp4a(wv.z, av[t].z, s);
                    s = nc_dp4a(wv.w, av[t].w, s);
                    acc[r][t] = fmaf(dw * da[t], (float) s, acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            #pragma unroll
            for (int r = 0; r < ROWS_W; ++r) {
                const float sum = nc_warp_sum(acc[r][t]);
                const int row = row0 + r;
                if (logits && lane == 0 && row < n_out) logits[(size_t) t * n_out + row] = sum;
                if (lane == 0 && row < n_out && isfinite(sum) && (wi[t] < 0 || sum > wv[t] || (sum == wv[t] && row < wi[t]))) {
                    wv[t] = sum;
                    wi[t] = row;
                }
            }
        }
    }

    __shared__ float   s_val[MAX_T][8];
    __shared__ int32_t s_idx[MAX_T][8];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_val[t][warp] = wv[t];
            s_idx[t][warp] = wi[t];
        }
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            float   bv = (lane < 8) ? s_val[t][lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_idx[t][lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                part_val[(size_t) t * n_parts + blockIdx.x] = bv;
                part_id[(size_t) t * n_parts + blockIdx.x]  = bi;
            }
        }
    }
}

// The tokens of each row whose logit is at most *range below the row's best, after k_q8s_gemm_small_b_argmax_part_sudot4
// Grid: (CAND_BLOCKS, B), Block: 256
static __global__ void k_select_candidates(
    const float* __restrict__ logits,   // [B, n]
    int n,
    const float* __restrict__ part_val, // [B, n_parts]
    int n_parts,
    const float* __restrict__ range,
    CandBlock*   __restrict__ out) {    // [B, CAND_BLOCKS]
    __shared__ float s_max[8];
    __shared__ int   s_n;
    const int tid = threadIdx.x, t = blockIdx.y;

    float best = -INFINITY;
    for (int i = tid; i < n_parts; i += 256) best = fmaxf(best, part_val[(size_t) t * n_parts + i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) best = fmaxf(best, __shfl_down_sync(0xffffffffu, best, off));
    if ((tid & 31) == 0) s_max[tid >> 5] = best;
    if (tid == 0) s_n = 0;
    __syncthreads();
    best = s_max[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) best = fmaxf(best, s_max[w]);

    CandBlock& o = out[(size_t) t * CAND_BLOCKS + blockIdx.x];
    const float floor = best - *range;
    for (int i = blockIdx.x * 256 + tid; i < n; i += CAND_BLOCKS * 256) {
        const float v = logits[(size_t) t * n + i];
        if (!(v >= floor && v < INFINITY)) continue;
        const int slot = atomicAdd(&s_n, 1);
        if (slot >= CandBlock::CAP) continue;
        o.id[slot]    = i;
        o.logit[slot] = v;
    }
    __syncthreads();
    if (tid == 0) {
        o.row_max = best;
        o.n       = s_n;
    }
}

// Stage-2 Parallel Argmax (with optional Top-2) reducer over partial (val, id[, val2]) arrays
// Grid: B, Block: 256
static __global__ void k_argmax_reduce_part(
    const float*   __restrict__ part_val, // [B, n_parts]
    const int32_t* __restrict__ part_id,  // [B, n_parts]
    int n_parts,
    int32_t*       __restrict__ out_id,   // [B]
    float*         __restrict__ out_val,  // [B]
    const float*   __restrict__ part_val2 = nullptr, // optional [B, n_parts]
    float*         __restrict__ out_val2  = nullptr) {// optional [B]
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float*   vp  = part_val + (size_t) t * n_parts;
    const int32_t* ip  = part_id  + (size_t) t * n_parts;
    const float*   vp2 = part_val2 ? (part_val2 + (size_t) t * n_parts) : nullptr;

    float   bv = -INFINITY, bv2 = -INFINITY;
    int32_t bi = -1;
    for (int i = tid; i < n_parts; i += 256) {
        nc_top2_update(bv, bi, bv2, vp[i], ip[i], vp2 ? vp2[i] : -INFINITY);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov  = __shfl_down_sync(0xffffffffu, bv, off);
        const int32_t oi  = __shfl_down_sync(0xffffffffu, bi, off);
        const float   ov2 = __shfl_down_sync(0xffffffffu, bv2, off);
        nc_top2_update(bv, bi, bv2, ov, oi, ov2);
    }
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_val2[8];
    if (lane == 0) {
        s_val[warp]  = bv;
        s_idx[warp]  = bi;
        s_val2[warp] = bv2;
    }
    __syncthreads();
    if (warp == 0) {
        float   wv  = (tid < 8) ? s_val[tid]  : -INFINITY;
        int32_t wi  = (tid < 8) ? s_idx[tid]  : -1;
        float   wv2 = (tid < 8) ? s_val2[tid] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov  = __shfl_down_sync(0xffffffffu, wv, off);
            const int32_t oi  = __shfl_down_sync(0xffffffffu, wi, off);
            const float   ov2 = __shfl_down_sync(0xffffffffu, wv2, off);
            nc_top2_update(wv, wi, wv2, ov, oi, ov2);
        }
        if (tid == 0) {
            out_id[t]  = (wi >= 0) ? wi : 0;
            out_val[t] = (wi >= 0) ? wv : -INFINITY;
            if (out_val2) out_val2[t] = wv2;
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
            const float other = nc_shfl_xor(amax, o);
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
            const float other = nc_shfl_xor(amax, o);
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
            const float other = nc_shfl_xor(amax, o);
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
                const float other = nc_shfl_xor(amax, o);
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
                const float other = nc_shfl_xor(amax, o);
                if (other > amax) amax = other;
            }
            const float d     = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out1_xq[i] = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) out1_xd[b] = d;
        }
    }
}

// Batched HC-Read + RMSNorm + Split-Q8_1 Quantize (Grid = B, Block = 512, float2 + 16-lane sub-warp)
static __global__ void k_hc_read_rmsnorm_q8_batch(
    const float* __restrict__ streams,  // [B, HC, N]
    HcVec3 w,
    const float* __restrict__ norm,     // [N]
    float eps,
    float*       __restrict__ out_f32,  // [B, N]
    int8_t*      __restrict__ out_xq,   // [B, N]
    float*       __restrict__ out_xd) { // [B, N / 32]
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const float* st = streams + (size_t) t * (HC * N);
    float*  dst_f = out_f32 + (size_t) t * N;
    int8_t* dst_q = out_xq  + (size_t) t * N;
    float*  dst_d = out_xd  + (size_t) t * (N >> 5);
    float2 rv[3];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        const float2 s0 = *reinterpret_cast<const float2*>(st + 0 * N + i0);
        const float2 s1 = *reinterpret_cast<const float2*>(st + 1 * N + i0);
        const float2 s2 = *reinterpret_cast<const float2*>(st + 2 * N + i0);
        const float2 v = make_float2(
            w.v[0] * s0.x + w.v[1] * s1.x + w.v[2] * s2.x,
            w.v[0] * s0.y + w.v[1] * s1.y + w.v[2] * s2.y);
        rv[k] = v;
        ss += v.x * v.x + v.y * v.y;
    }
    const float inv = rsqrtf(nc_block_sum_512(ss) / (float) N + eps);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int b  = (k * 16 + warp) * 2 + half;
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        const float2 nw = *reinterpret_cast<const float2*>(norm + i0);
        const float vx = rv[k].x * inv * nw.x;
        const float vy = rv[k].y * inv * nw.y;
        *reinterpret_cast<float2*>(dst_f + i0) = make_float2(vx, vy);
        float a = fmaxf(fabsf(vx), fabsf(vy));
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, nc_shfl_xor(a, o));
        const float sc = (a > 0.0f) ? (127.0f / a) : 0.0f;
        dst_q[i0]     = (int8_t) __float2int_rn(vx * sc);
        dst_q[i0 + 1] = (int8_t) __float2int_rn(vy * sc);
        if ((lane & 15) == 0) dst_d[b] = a * (1.0f / 127.0f);
    }
}

// Batched PAIR HC-Read + RMSNorm + Split-Q8_1 Quantize for MoE layers (Grid = B, Block = 512, float2 + 16-lane sub-warp)
static __global__ void k_hc_read_rmsnorm_q8_pair_batch(
    const float* __restrict__ streams,     // [B, HC, N]
    HcVec3 w0, const float* __restrict__ norm0,
    HcVec3 w1, const float* __restrict__ norm1,
    float eps,
    float* __restrict__ out0_f32, int8_t* __restrict__ out0_xq, float* __restrict__ out0_xd,
    float* __restrict__ out1_f32, int8_t* __restrict__ out1_xq, float* __restrict__ out1_xd) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const float* st = streams + (size_t) t * (HC * N);
    float*  df0 = out0_f32 + (size_t) t * N; int8_t* dq0 = out0_xq + (size_t) t * N; float* dd0 = out0_xd + (size_t) t * (N >> 5);
    float*  df1 = out1_f32 + (size_t) t * N; int8_t* dq1 = out1_xq + (size_t) t * N; float* dd1 = out1_xd + (size_t) t * (N >> 5);
    float2 r0[3], r1[3];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        const float2 s0 = *reinterpret_cast<const float2*>(st + 0 * N + i0);
        const float2 s1 = *reinterpret_cast<const float2*>(st + 1 * N + i0);
        const float2 s2 = *reinterpret_cast<const float2*>(st + 2 * N + i0);
        const float2 v0 = make_float2(
            w0.v[0] * s0.x + w0.v[1] * s1.x + w0.v[2] * s2.x,
            w0.v[0] * s0.y + w0.v[1] * s1.y + w0.v[2] * s2.y);
        const float2 v1 = make_float2(
            w1.v[0] * s0.x + w1.v[1] * s1.x + w1.v[2] * s2.x,
            w1.v[0] * s0.y + w1.v[1] * s1.y + w1.v[2] * s2.y);
        r0[k] = v0; ss0 += v0.x * v0.x + v0.y * v0.y;
        r1[k] = v1; ss1 += v1.x * v1.x + v1.y * v1.y;
    }
    const float2 ss01 = nc_block_sum_512_pair(ss0, ss1);
    const float inv0 = rsqrtf(ss01.x / (float) N + eps);
    const float inv1 = rsqrtf(ss01.y / (float) N + eps);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int b  = (k * 16 + warp) * 2 + half;
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        {
            const float2 nw0 = *reinterpret_cast<const float2*>(norm0 + i0);
            const float vx = r0[k].x * inv0 * nw0.x;
            const float vy = r0[k].y * inv0 * nw0.y;
            *reinterpret_cast<float2*>(df0 + i0) = make_float2(vx, vy);
            float a = fmaxf(fabsf(vx), fabsf(vy));
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, nc_shfl_xor(a, o));
            const float sc = (a > 0.0f) ? (127.0f / a) : 0.0f;
            dq0[i0]     = (int8_t) __float2int_rn(vx * sc);
            dq0[i0 + 1] = (int8_t) __float2int_rn(vy * sc);
            if ((lane & 15) == 0) dd0[b] = a * (1.0f / 127.0f);
        }
        {
            const float2 nw1 = *reinterpret_cast<const float2*>(norm1 + i0);
            const float vx = r1[k].x * inv1 * nw1.x;
            const float vy = r1[k].y * inv1 * nw1.y;
            *reinterpret_cast<float2*>(df1 + i0) = make_float2(vx, vy);
            float a = fmaxf(fabsf(vx), fabsf(vy));
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, nc_shfl_xor(a, o));
            const float sc = (a > 0.0f) ? (127.0f / a) : 0.0f;
            dq1[i0]     = (int8_t) __float2int_rn(vx * sc);
            dq1[i0 + 1] = (int8_t) __float2int_rn(vy * sc);
            if ((lane & 15) == 0) dd1[b] = a * (1.0f / 127.0f);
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
            const float other = nc_shfl_xor(amax, o);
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

static __device__ __forceinline__ void nc_gl2_store_f32(float* p, float v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *p = v;
#endif
}

static __device__ __forceinline__ float nc_gl2_load_f32(const float* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

static __device__ __forceinline__ void nc_gl2_store_i32(int32_t* p, int32_t v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *reinterpret_cast<volatile int32_t*>(p) = v;
#endif
}

static __device__ __forceinline__ int32_t nc_gl2_load_i32(const int32_t* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile int32_t*>(p);
#endif
}

static __device__ __forceinline__ void nc_gl2_store_u32(uint32_t* p, uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

static __device__ __forceinline__ uint32_t nc_atomic_inc_agent(uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    return __hip_atomic_fetch_add(p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(p, 1u);
#endif
}

// Fused Split-Q8_0 x Q8_1 GEMV + Add upd + HC Write + Atomic Last-Block Next-Branch HC-Read/RMSNorm/Q8_1
// Grid: (N / 16) = 192, Block: 256 (eliminates separate k_hc_read_rmsnorm_q8(_pair)_decode launch!)
template <bool PAIR = false>
static __global__ void k_q8s_gemv_add_hc_write_rmsnorm_decode(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    float*          __restrict__ streams,
    HcMix9 mix,
    HcVec3 hw,
    const float*    __restrict__ upd,
    HcVec3 rd_w0, const float* __restrict__ norm0, float* __restrict__ out0_f32, int8_t* __restrict__ out0_xq, float* __restrict__ out0_xd,
    HcVec3 rd_w1, const float* __restrict__ norm1, float* __restrict__ out1_f32, int8_t* __restrict__ out1_xq, float* __restrict__ out1_xd,
    float eps,
    uint32_t*       __restrict__ d_hc_done,
    float*          __restrict__ d_hc_ss) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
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

    float sq0 = 0.0f, sq1 = 0.0f;
    if (lane < 2) {
        const int i = row0 + lane;
        const float u = upd[i] + ((lane == 0) ? sum0 : sum1);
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
        nc_gl2_store_f32(out0_f32 + i, r0);
        sq0 = r0 * r0;
        if (PAIR) {
            const float r1 = rd_w1.v[0] * n0 + rd_w1.v[1] * n1 + rd_w1.v[2] * n2;
            nc_gl2_store_f32(out1_f32 + i, r1);
            sq1 = r1 * r1;
        }
    }
    const float w0 = nc_warp_sum(sq0);
    const float w1 = PAIR ? nc_warp_sum(sq1) : 0.0f;
    __shared__ float2 s_w[8];
    __shared__ int s_last;
    if (lane == 0) s_w[warp] = make_float2(w0, w1);
    __syncthreads();
    if (warp == 0) {
        float b0 = (tid < 8) ? s_w[tid].x : 0.0f;
        float b1 = (PAIR && tid < 8) ? s_w[tid].y : 0.0f;
        b0 += nc_shfl_down(b0, 4); b0 += nc_shfl_down(b0, 2); b0 += nc_shfl_down(b0, 1);
        if (PAIR) {
            b1 += nc_shfl_down(b1, 4); b1 += nc_shfl_down(b1, 2); b1 += nc_shfl_down(b1, 1);
        }
        if (tid == 0) {
            atomicAdd(&d_hc_ss[0], b0);
            if (PAIR) atomicAdd(&d_hc_ss[1], b1);
            __threadfence();
            const uint32_t prev = nc_atomic_inc_agent(d_hc_done);
            s_last = (prev == (uint32_t) (gridDim.x - 1)) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!s_last) return;

    const float inv0 = rsqrtf(nc_gl2_load_f32(&d_hc_ss[0]) / (float) N + eps);
    const float inv1 = PAIR ? rsqrtf(nc_gl2_load_f32(&d_hc_ss[1]) / (float) N + eps) : 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 12; ++bi) {
        const int b = warp + bi * 8;
        const int i = b * 32 + lane;
        {
            const float val = nc_gl2_load_f32(out0_f32 + i) * inv0 * norm0[i];
            out0_f32[i] = val;
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
            out0_xq[i] = (int8_t) __float2int_rn(val * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
            if (lane == 0) out0_xd[b] = amax * (1.0f / 127.0f);
        }
        if (PAIR) {
            const float val = nc_gl2_load_f32(out1_f32 + i) * inv1 * norm1[i];
            out1_f32[i] = val;
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
            out1_xq[i] = (int8_t) __float2int_rn(val * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
            if (lane == 0) out1_xd[b] = amax * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        __hip_atomic_store(d_hc_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        *d_hc_done = 0u;
#endif
        nc_gl2_store_f32(&d_hc_ss[0], 0.0f);
        if (PAIR) nc_gl2_store_f32(&d_hc_ss[1], 0.0f);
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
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

    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    float* p_dst = peer_buf + slot * (size_t) slot_stride + bx * 32;
    const float* m_src = my_buf + slot * (size_t) slot_stride + bx * 32;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    if (tid < 32) {
        nc_sys_store_f32_rlx(p_dst + tid, s_lv[tid]);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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

// The big kernels of a verify pass launch only this many groups, two per compute unit, and each group takes one piece of the work
// after the other. That reads the weights as fast as one group per piece, and a small kernel of another stream starts at once:
// thousands of queued groups would keep every wave slot taken until the last of them has started.
constexpr int SMALL_B_GROUPS = 192;

template <int NSEGS>
struct NcQ8BatchSegDesc {
    const int8_t*   q[NSEGS];
    const uint16_t* d[NSEGS];
    float*          out[NSEGS];
    int             out_stride[NSEGS];
    int             end[NSEGS];
};

// Multi-segment small-B Split-Q8_0 x Q8_1 sudot4 GEMM (reads weights ONCE across B_VAL tokens; flipped av-outer loop)
// Grid: SMALL_B_GROUPS (any number works), Block: 128 (4 warps, ROWS_W rows/warp at a time)
template <int NSEGS, int B_VAL>
static __global__ void k_q8s_gemm_segs_small_b_sudot4(
    NcQ8BatchSegDesc<NSEGS> desc,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    int n_in,
    float last_scale = 1.0f) {
    constexpr int ROWS_W = (B_VAL <= 4) ? 2 : 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_rows = desc.end[NSEGS - 1];
    const int nb = n_in >> 5;
    for (int bx = blockIdx.x; (bx * 4 + warp) * ROWS_W < total_rows; bx += gridDim.x) {
        const int row0 = (bx * 4 + warp) * ROWS_W;
        const int8_t*   qr[ROWS_W];
        const uint16_t* dr[ROWS_W];
        float*          dst[ROWS_W];
        int             y_stride[ROWS_W];
        float           sc[ROWS_W];
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            const int safe_row = (row < total_rows) ? row : (total_rows - 1);
            int seg = 0, base = 0;
            #pragma unroll
            for (int s = 0; s < NSEGS; ++s) {
                if (safe_row >= desc.end[s]) { seg = s + 1; base = desc.end[s]; }
            }
            const int lr = safe_row - base;
            qr[r]       = desc.q[seg] + (size_t) lr * n_in;
            dr[r]       = desc.d[seg] + (size_t) lr * nb;
            dst[r]      = desc.out[seg] + lr;
            y_stride[r] = desc.out_stride[seg];
            sc[r]       = (seg == NSEGS - 1) ? last_scale : 1.0f;
        }

        float acc[ROWS_W][B_VAL];
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) acc[r][t] = 0.0f;
        }

        for (int c = lane * 16; c < n_in; c += 512) {
            const int b = c >> 5;
            int4  wvec[ROWS_W];
            float dw[ROWS_W];
            #pragma unroll
            for (int r = 0; r < ROWS_W; ++r) {
                wvec[r] = *reinterpret_cast<const int4*>(qr[r] + c);
                dw[r]   = nc_fp16_bits_to_f32(dr[r][b]);
            }
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) {
                const int4  av = __ldg(reinterpret_cast<const int4*>(xq + (size_t) t * n_in + c));
                const float da = __ldg(xd + (size_t) t * nb + b);
                #pragma unroll
                for (int r = 0; r < ROWS_W; ++r) {
                    int s = nc_dp4a(wvec[r].x, av.x, 0);
                    s = nc_dp4a(wvec[r].y, av.y, s);
                    s = nc_dp4a(wvec[r].z, av.z, s);
                    s = nc_dp4a(wvec[r].w, av.w, s);
                    acc[r][t] = fmaf(dw[r] * da, (float) s, acc[r][t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            #pragma unroll
            for (int r = 0; r < ROWS_W; ++r) {
                const float sum = nc_warp_sum(acc[r][t]);
                if (lane == 0 && row0 + r < total_rows) dst[r][(size_t) t * y_stride[r]] = sum * sc[r];
            }
        }
    }
}

// Small-B Split-Q8_0 x Q8_1 sudot4 GEMM -> direct Q8_1 output (+ optional ReLU^2)
// Grid: (n_out / 32), Block: 256 (8 warps, 4 rows/warp = 32 rows/block = 1 Q8_1 block)
template <int B_VAL, bool APPLY_RELU2 = false>
static __global__ void k_q8s_gemm_q8_out_small_b_sudot4(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    int n_out,
    int8_t*         __restrict__ y_xq,
    float*          __restrict__ y_xd) {
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int blk32 = blockIdx.x;
    const int row0  = blk32 * 32 + warp * 4;
    if (row0 >= n_out) return;
    const int nb = n_in >> 5;
    const int out_nb = n_out >> 5;

    float acc[B_VAL][4];
    #pragma unroll
    for (int t = 0; t < B_VAL; ++t)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        int4  av[B_VAL];
        float da[B_VAL];
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            av[t] = __ldg(reinterpret_cast<const int4*>(xq + (size_t) t * n_in + c));
            da[t] = __ldg(xd + (size_t) t * nb + b);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            const int4  wv = *reinterpret_cast<const int4*>(W_q + (size_t) row * n_in + c);
            const float dw = nc_fp16_bits_to_f32(W_d[(size_t) row * nb + b]);
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) {
                int s = nc_dp4a(wv.x, av[t].x, 0);
                s = nc_dp4a(wv.y, av[t].y, s);
                s = nc_dp4a(wv.z, av[t].z, s);
                s = nc_dp4a(wv.w, av[t].w, s);
                acc[t][r] = fmaf(dw * da[t], (float) s, acc[t][r]);
            }
        }
    }

    __shared__ float s_out[B_VAL][32];
    #pragma unroll
    for (int t = 0; t < B_VAL; ++t) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sum = nc_warp_sum(acc[t][r]);
            if (lane == 0) s_out[t][warp * 4 + r] = APPLY_RELU2 ? clamped_relu_sqr(sum) : sum;
        }
    }
    __syncthreads();

    if (warp < B_VAL) {
        const int t = warp;
        const float v = s_out[t][lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        y_xq[(size_t) t * n_out + blk32 * 32 + lane] = (int8_t) __float2int_rn(v * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
        if (lane == 0) y_xd[(size_t) t * out_nb + blk32] = amax * (1.0f / 127.0f);
    }
}

// Fused Small-B Split-Q8_0 x Q8_1 GEMM + Add upd + HC Residual Write (ffn_latent_up B=2..8)
// Grid: (N / 8), Block: 256 (8 warps, 1 row/warp)
template <int B_VAL>
static __global__ void k_q8s_gemm_add_hc_write_batch(
    const int8_t*   __restrict__ W_q,
    const uint16_t* __restrict__ W_d,
    const int8_t*   __restrict__ xq,
    const float*    __restrict__ xd,
    int n_in,
    float*          __restrict__ streams,   // [B_VAL, HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float*    __restrict__ upd,       // [B_VAL, upd_stride]
    int upd_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i    = blockIdx.x * 8 + warp;
    if (i >= N) return;
    const int nb = n_in >> 5;

    float acc[B_VAL];
    #pragma unroll
    for (int t = 0; t < B_VAL; ++t) acc[t] = 0.0f;

    for (int c = lane * 16; c < n_in; c += 512) {
        const int b = c >> 5;
        const int4  wv = *reinterpret_cast<const int4*>(W_q + (size_t) i * n_in + c);
        const float dw = nc_fp16_bits_to_f32(W_d[(size_t) i * nb + b]);
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            const int4  av = __ldg(reinterpret_cast<const int4*>(xq + (size_t) t * n_in + c));
            const float da = __ldg(xd + (size_t) t * nb + b);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc[t] = fmaf(dw * da, (float) s, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < B_VAL; ++t) {
        const float sum = nc_warp_sum(acc[t]);
        if (lane == 0) {
            const float u = upd[(size_t) t * upd_stride + i] + sum;
            float* st = streams + (size_t) t * (HC * N);
            const float s0 = st[0 * N + i];
            const float s1 = st[1 * N + i];
            const float s2 = st[2 * N + i];
            st[0 * N + i] = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * u;
            st[1 * N + i] = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * u;
            st[2 * N + i] = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * u;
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

// k_hc_write_batch, then one or two k_hc_read_rmsnorm_batch with their fp16 copy, in one pass over the streams (prefill).
// Same arithmetic. Null upd: no write. Null out_f32, w2: not wanted. Grid = B, Block = 256
static __global__ void __launch_bounds__(256) k_hc_write_read_f16_batch(
    float* __restrict__ streams,        // [B, HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float* __restrict__ upd,      // [B, upd_stride]
    int upd_stride,
    HcVec3 r1,
    const float* __restrict__ norm1,    // [N]
    float* __restrict__ out1_f32,       // [B, N]
    __half* __restrict__ out1,          // [B, N]
    HcVec3 r2,
    const float* __restrict__ norm2,
    __half* __restrict__ out2,          // [B, N]
    float eps) {
    constexpr int PER = N / 256;
    static_assert(N % 256 == 0, "whole blocks");
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    float* st = streams + (size_t) t * (HC * N);
    const float* u = upd ? upd + (size_t) t * upd_stride : nullptr;
    float v1[PER], v2[PER];
    float ss1 = 0.0f, ss2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = j * 256 + tid;
        float s0 = st[0 * N + i], s1 = st[1 * N + i], s2 = st[2 * N + i];
        if (u) {
            const float ui = u[i];
            const float n0 = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + hw.v[0] * ui;
            const float n1 = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + hw.v[1] * ui;
            const float n2 = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + hw.v[2] * ui;
            st[0 * N + i] = n0;
            st[1 * N + i] = n1;
            st[2 * N + i] = n2;
            s0 = n0; s1 = n1; s2 = n2;
        }
        v1[j] = r1.v[0] * s0 + r1.v[1] * s1 + r1.v[2] * s2;
        ss1 += v1[j] * v1[j];
        if (out2) {
            v2[j] = r2.v[0] * s0 + r2.v[1] * s1 + r2.v[2] * s2;
            ss2 += v2[j] * v2[j];
        }
    }
    const float inv1 = rsqrtf(nc_block_sum_256(ss1) / (float) N + eps);
    const float inv2 = out2 ? rsqrtf(nc_block_sum_256(ss2) / (float) N + eps) : 0.0f;
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = j * 256 + tid;
        const float a = v1[j] * inv1 * norm1[i];
        out1[(size_t) t * N + i] = __float2half(a);
        if (out1_f32) out1_f32[(size_t) t * N + i] = a;
        if (out2) out2[(size_t) t * N + i] = __float2half(v2[j] * inv2 * norm2[i]);
    }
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
// 7. Vectorized F16 Router GEMM + Parallel Wave32 Top-10
//    ffn_gate_inp: [NEXP=512, N=3072] F16; exp_probs_b: [512] F32
// -----------------------------------------------------------------------------
static __global__ void k_f32_router_logits_batch(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,       // [B, N]
    float* __restrict__ logits,        // [B, NEXP]
    int n_in,
    int n_out,
    int B) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const int n8 = n_in >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t) row * n_in);
    const int t0 = blockIdx.y * 4;
    const int nt = (t0 + 4 <= B) ? 4 : (B - t0);
    if (nt <= 0) return;

    const float4* x0 = reinterpret_cast<const float4*>(x + (size_t) (t0 + 0) * n_in);
    const float4* x1 = (nt > 1) ? reinterpret_cast<const float4*>(x + (size_t) (t0 + 1) * n_in) : x0;
    const float4* x2 = (nt > 2) ? reinterpret_cast<const float4*>(x + (size_t) (t0 + 2) * n_in) : x0;
    const float4* x3 = (nt > 3) ? reinterpret_cast<const float4*>(x + (size_t) (t0 + 3) * n_in) : x0;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w8 + i);
        const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
        {
            const float4 v0a = x0[i * 2 + 0], v0b = x0[i * 2 + 1];
            s0 += w01.x * v0a.x + w01.y * v0a.y + w23.x * v0a.z + w23.y * v0a.w
                + w45.x * v0b.x + w45.y * v0b.y + w67.x * v0b.z + w67.y * v0b.w;
        }
        if (nt > 1) {
            const float4 v1a = x1[i * 2 + 0], v1b = x1[i * 2 + 1];
            s1 += w01.x * v1a.x + w01.y * v1a.y + w23.x * v1a.z + w23.y * v1a.w
                + w45.x * v1b.x + w45.y * v1b.y + w67.x * v1b.z + w67.y * v1b.w;
        }
        if (nt > 2) {
            const float4 v2a = x2[i * 2 + 0], v2b = x2[i * 2 + 1];
            s2 += w01.x * v2a.x + w01.y * v2a.y + w23.x * v2a.z + w23.y * v2a.w
                + w45.x * v2b.x + w45.y * v2b.y + w67.x * v2b.z + w67.y * v2b.w;
        }
        if (nt > 3) {
            const float4 v3a = x3[i * 2 + 0], v3b = x3[i * 2 + 1];
            s3 += w01.x * v3a.x + w01.y * v3a.y + w23.x * v3a.z + w23.y * v3a.w
                + w45.x * v3b.x + w45.y * v3b.y + w67.x * v3b.z + w67.y * v3b.w;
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
// Co-scheduled Router F16 GEMV (bx < 32, 2 rows/warp = 16 rows/blk) + shexp_up + latent_down -> direct Q8_1
// Grid = ((NEXP + 15) / 16) + (FF_SH_CARD / 32) + (MOE_LATENT / 32) = 120, Block = 256
static __global__ void k_moe_prep_3way_decode(
    const uint16_t* __restrict__ gate_w,       // [NEXP=512, N] F16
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

    constexpr int ROUTER_BLKS = (NEXP + 15) / 16;        // 32
    constexpr int SHEXP_BLKS  = FF_SH_CARD / 32;         // 64
    if (bx < ROUTER_BLKS) {
        const int row0 = (bx * 8 + warp) * 2;
        if (row0 >= NEXP) return;
        constexpr int N8 = N >> 3;
        const uint4*  w8_0 = reinterpret_cast<const uint4*>(gate_w + (size_t) row0 * N);
        const uint4*  w8_1 = reinterpret_cast<const uint4*>(gate_w + (size_t) (row0 + 1) * N);
        const float4* x4 = reinterpret_cast<const float4*>(shortcut);
        float s0 = 0.0f, s1 = 0.0f;
        for (int i = lane; i < N8; i += 32) {
            const float4 x0  = __ldg(x4 + i * 2 + 0);
            const float4 x1  = __ldg(x4 + i * 2 + 1);
            {
                const uint4  wv  = __ldg(w8_0 + i);
                const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
                const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
                const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
                const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
                s0 += w01.x * x0.x + w01.y * x0.y + w23.x * x0.z + w23.y * x0.w
                    + w45.x * x1.x + w45.y * x1.y + w67.x * x1.z + w67.y * x1.w;
            }
            if (row0 + 1 < NEXP) {
                const uint4  wv  = __ldg(w8_1 + i);
                const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
                const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
                const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
                const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
                s1 += w01.x * x0.x + w01.y * x0.y + w23.x * x0.z + w23.y * x0.w
                    + w45.x * x1.x + w45.y * x1.y + w67.x * x1.z + w67.y * x1.w;
            }
        }
        s0 = nc_warp_sum(s0);
        s1 = nc_warp_sum(s1);
        if (lane == 0) {
            const float p0 = sigmoid_f(s0);
            out_prob[row0] = p0;
            out_sc[row0]   = (bias_on_logits ? s0 : p0) + gate_bias[row0];
            if (row0 + 1 < NEXP) {
                const float p1 = sigmoid_f(s1);
                out_prob[row0 + 1] = p1;
                out_sc[row0 + 1]   = (bias_on_logits ? s1 : p1) + gate_bias[row0 + 1];
            }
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
            const float other = nc_shfl_xor(amax, o);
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
    const int row0 = (blk * 8 + warp) * 2;
    if (row0 >= N) return;
    constexpr int NB_SH = FF_SH_CARD >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int c = lane * 16; c < FF_SH_CARD; c += 512) {
        const int b = c >> 5;
        const int4 av = __ldg(reinterpret_cast<const int4*>(sh_xq + c));
        const float da = __ldg(sh_xd + b);
        {
            const int4 wv = *reinterpret_cast<const int4*>(dn_wq + (size_t) row0 * FF_SH_CARD + c);
            const float dw = nc_fp16_bits_to_f32(dn_wd[(size_t) row0 * NB_SH + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc0 = fmaf(dw * da, (float) s, acc0);
        }
        {
            const int row = row0 + 1;
            const int4 wv = *reinterpret_cast<const int4*>(dn_wq + (size_t) row * FF_SH_CARD + c);
            const float dw = nc_fp16_bits_to_f32(dn_wd[(size_t) row * NB_SH + b]);
            int s = nc_dp4a(wv.x, av.x, 0);
            s = nc_dp4a(wv.y, av.y, s);
            s = nc_dp4a(wv.z, av.z, s);
            s = nc_dp4a(wv.w, av.w, s);
            acc1 = fmaf(dw * da, (float) s, acc1);
        }
    }
    const float sum0 = nc_warp_sum(acc0);
    const float sum1 = nc_warp_sum(acc1);
    if (lane == 0) {
        upd[row0]     = sum0;
        upd[row0 + 1] = sum1;
    }
}

// Batched Co-scheduled MoE Prep (B=2..8): Router F16 GEMM (bx<64) + shexp_up -> Q8_1 (64..127) + latent_down -> Q8_1 (128..151)
// Grid = ((NEXP + 7) / 8) + (FF_SH_CARD / 32) + (MOE_LATENT / 32) = 152, Block = 256
// PART 1: the router and latent_down only (grid without shexp_up). PART 2: shexp_up only.
template <int B_VAL, int PART = 0>
static __global__ void k_moe_prep_3way_batch(
    const uint16_t* __restrict__ gate_w,       // [NEXP=512, N] F16
    const float*    __restrict__ gate_bias,    // [NEXP=512]
    const float*    __restrict__ shortcut,     // [B_VAL, N]
    bool bias_on_logits,
    float*          __restrict__ out_sc,       // [B_VAL, NEXP]
    float*          __restrict__ out_prob,     // [B_VAL, NEXP]
    const int8_t*   __restrict__ sh_wq,
    const uint16_t* __restrict__ sh_wd,
    const int8_t*   __restrict__ act_xq,       // [B_VAL, N]
    const float*    __restrict__ act_xd,       // [B_VAL, N / 32]
    int8_t*         __restrict__ sh_xq,        // [B_VAL, FF_SH_CARD]
    float*          __restrict__ sh_xd,        // [B_VAL, FF_SH_CARD / 32]
    const int8_t*   __restrict__ lat_wq,
    const uint16_t* __restrict__ lat_wd,
    const int8_t*   __restrict__ sc_xq,        // [B_VAL, N]
    const float*    __restrict__ sc_xd,        // [B_VAL, N / 32]
    int8_t*         __restrict__ lat_xq,       // [B_VAL, MOE_LATENT]
    float*          __restrict__ lat_xd) {     // [B_VAL, EXP_UP_NB]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int ROUTER_BLKS = (NEXP + 7) / 8;      // 64
    constexpr int SHEXP_BLKS  = FF_SH_CARD / 32;     // 64
    const int bx = blockIdx.x + ((PART == 2) ? ROUTER_BLKS : (PART == 1 && blockIdx.x >= ROUTER_BLKS) ? SHEXP_BLKS : 0);
    if (PART != 2 && bx < ROUTER_BLKS) {
        const int row = bx * 8 + warp;
        if (row >= NEXP) return;
        constexpr int N8 = N >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(gate_w + (size_t) row * N);
        float acc[B_VAL];
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) acc[t] = 0.0f;
        for (int i = lane; i < N8; i += 32) {
            const uint4 wv = __ldg(w8 + i);
            const float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
            const float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
            const float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
            const float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) {
                const float4* x4 = reinterpret_cast<const float4*>(shortcut + (size_t) t * N);
                const float4 x0  = __ldg(x4 + i * 2 + 0);
                const float4 x1  = __ldg(x4 + i * 2 + 1);
                acc[t] += w01.x * x0.x + w01.y * x0.y + w23.x * x0.z + w23.y * x0.w
                        + w45.x * x1.x + w45.y * x1.y + w67.x * x1.z + w67.y * x1.w;
            }
        }
        const float gb = gate_bias[row];
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            const float s = nc_warp_sum(acc[t]);
            if (lane == 0) {
                const float p = sigmoid_f(s);
                out_prob[(size_t) t * NEXP + row] = p;
                out_sc[(size_t) t * NEXP + row]   = (bias_on_logits ? s : p) + gb;
            }
        }
        return;
    }

    const bool is_sh = (bx < ROUTER_BLKS + SHEXP_BLKS);
    const int blk32  = is_sh ? (bx - ROUTER_BLKS) : (bx - ROUTER_BLKS - SHEXP_BLKS);
    const int y_dim  = is_sh ? FF_SH_CARD : MOE_LATENT;
    const int y_nb   = y_dim >> 5;
    const int8_t*   Wq = is_sh ? sh_wq  : lat_wq;
    const uint16_t* Wd = is_sh ? sh_wd  : lat_wd;
    const int8_t*   xq = is_sh ? act_xq : sc_xq;
    const float*    xd = is_sh ? act_xd : sc_xd;
    int8_t*         yq = is_sh ? sh_xq  : lat_xq;
    float*          yd = is_sh ? sh_xd  : lat_xd;

    constexpr int NB = N >> 5;
    const int row0 = blk32 * 32 + warp * 4;
    float acc[B_VAL][4];
    #pragma unroll
    for (int t = 0; t < B_VAL; ++t)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[t][r] = 0.0f;

    for (int c = lane * 16; c < N; c += 512) {
        const int b = c >> 5;
        int4  av[B_VAL];
        float da[B_VAL];
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            av[t] = __ldg(reinterpret_cast<const int4*>(xq + (size_t) t * N + c));
            da[t] = __ldg(xd + (size_t) t * NB + b);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            const int4  wv = *reinterpret_cast<const int4*>(Wq + (size_t) row * N + c);
            const float dw = nc_fp16_bits_to_f32(Wd[(size_t) row * NB + b]);
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) {
                int s = nc_dp4a(wv.x, av[t].x, 0);
                s = nc_dp4a(wv.y, av[t].y, s);
                s = nc_dp4a(wv.z, av[t].z, s);
                s = nc_dp4a(wv.w, av[t].w, s);
                acc[t][r] = fmaf(dw * da[t], (float) s, acc[t][r]);
            }
        }
    }

    __shared__ float s_out[B_VAL][32];
    #pragma unroll
    for (int t = 0; t < B_VAL; ++t) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sum = nc_warp_sum(acc[t][r]);
            if (lane == 0) s_out[t][warp * 4 + r] = is_sh ? clamped_relu_sqr(sum) : sum;
        }
    }
    __syncthreads();

    if (warp < B_VAL) {
        const int t = warp;
        const float v = s_out[t][lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        yq[(size_t) t * y_dim + blk32 * 32 + lane] = (int8_t) __float2int_rn(v * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
        if (lane == 0) yd[(size_t) t * y_nb + blk32] = amax * (1.0f / 127.0f);
    }
}

// Batched Router Top-10 (bx < B_VAL) + Small-B Shared-Expert Down GEMM (bx >= B_VAL)
// Grid = B_VAL + (N / (4 * ROWS_W)), Block = 128 (4 warps; eliminates tail wave on 96 CUs!)
// PART 2: the GEMM only (grid without B_VAL).
template <int B_VAL, int PART = 0>
static __global__ void k_router_topk_and_shexp_down_batch(
    const float*    __restrict__ in_sc,       // [B_VAL, NEXP]
    const float*    __restrict__ in_prob,     // [B_VAL, NEXP]
    bool norm_weights,
    float scale,
    int32_t*        __restrict__ out_ids,     // [B_VAL, TOPK]
    float*          __restrict__ out_w,       // [B_VAL, TOPK]
    const int8_t*   __restrict__ dn_wq,
    const uint16_t* __restrict__ dn_wd,
    const int8_t*   __restrict__ sh_xq,       // [B_VAL, FF_SH_CARD]
    const float*    __restrict__ sh_xd,       // [B_VAL, FF_SH_CARD / 32]
    float*          __restrict__ upd,         // [B_VAL, upd_stride]
    int upd_stride,
    int32_t*        __restrict__ step_topk0 = nullptr) { // optional [TOPK] token-0 topk mirror
    const int bx   = blockIdx.x + ((PART == 2) ? B_VAL : 0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (PART != 2 && bx < B_VAL) {
        const int t = bx;
        const float* sc_row = in_sc   + (size_t) t * NEXP;
        const float* pr_row = in_prob + (size_t) t * NEXP;
        __shared__ float   s_wval[4];
        __shared__ float   s_wp[4];
        __shared__ int     s_we[4];
        __shared__ int     s_win;
        __shared__ int32_t s_ids[TOPK];
        __shared__ float   s_w[TOPK];

        int   ee[4];
        float ls[4], lp[4];
        bool  act[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ee[j]  = tid * 4 + j;
            ls[j]  = sc_row[ee[j]];
            lp[j]  = pr_row[ee[j]];
            act[j] = true;
        }

        for (int k = 0; k < TOPK; ++k) {
            float best_s = -INFINITY;
            int   best_e = NEXP;
            float best_p = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (act[j] && (best_e >= NEXP || ls[j] > best_s || (ls[j] == best_s && ee[j] < best_e))) {
                    best_s = ls[j]; best_e = ee[j]; best_p = lp[j];
                }
            }
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                const float os = nc_shfl_down(best_s, delta);
                const int   oe = nc_shfl_down_i(best_e, delta);
                const float op = nc_shfl_down(best_p, delta);
                if (oe < NEXP && (best_e >= NEXP || os > best_s || (os == best_s && oe < best_e))) {
                    best_s = os; best_e = oe; best_p = op;
                }
            }
            if (lane == 0) { s_wval[warp] = best_s; s_we[warp] = best_e; s_wp[warp] = best_p; }
            __syncthreads();
            if (warp == 0) {
                float ws = (lane < 4) ? s_wval[lane] : -INFINITY;
                int   we = (lane < 4) ? s_we[lane]   : NEXP;
                float wp = (lane < 4) ? s_wp[lane]   : 0.0f;
                #pragma unroll
                for (int delta = 2; delta > 0; delta >>= 1) {
                    const float os = nc_shfl_down(ws, delta);
                    const int   oe = nc_shfl_down_i(we, delta);
                    const float op = nc_shfl_down(wp, delta);
                    if (oe < NEXP && (we >= NEXP || os > ws || (os == ws && oe < we))) {
                        ws = os; we = oe; wp = op;
                    }
                }
                if (lane == 0) {
                    if (we >= NEXP) we = k;
                    s_win = we; s_ids[k] = we; s_w[k] = wp;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ee[j] == s_win) act[j] = false;
            }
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
                out_ids[(size_t) t * TOPK + lane] = s_ids[lane];
                out_w[(size_t) t * TOPK + lane]   = (wv / denom) * scale;
                if (step_topk0) step_topk0[(size_t) t * TOPK + lane] = s_ids[lane];
            }
        }
        return;
    }

    constexpr int ROWS_W = (B_VAL <= 4) ? 2 : 1;
    const int row0 = ((bx - B_VAL) * 4 + warp) * ROWS_W;
    if (row0 >= N) return;
    constexpr int NB_SH = FF_SH_CARD >> 5;
    float acc[ROWS_W][B_VAL];
    #pragma unroll
    for (int r = 0; r < ROWS_W; ++r) {
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) acc[r][t] = 0.0f;
    }
    #pragma unroll
    for (int c = lane * 16; c < FF_SH_CARD; c += 512) {
        const int b = c >> 5;
        int4  wv[ROWS_W];
        float dw[ROWS_W];
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            wv[r] = *reinterpret_cast<const int4*>(dn_wq + (size_t) row * FF_SH_CARD + c);
            dw[r] = nc_fp16_bits_to_f32(dn_wd[(size_t) row * NB_SH + b]);
        }
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            const int4  av = __ldg(reinterpret_cast<const int4*>(sh_xq + (size_t) t * FF_SH_CARD + c));
            const float da = __ldg(sh_xd + (size_t) t * NB_SH + b);
            #pragma unroll
            for (int r = 0; r < ROWS_W; ++r) {
                int s = nc_dp4a(wv[r].x, av.x, 0);
                s = nc_dp4a(wv[r].y, av.y, s);
                s = nc_dp4a(wv[r].z, av.z, s);
                s = nc_dp4a(wv[r].w, av.w, s);
                acc[r][t] = fmaf(dw[r] * da, (float) s, acc[r][t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_VAL; ++t) {
        #pragma unroll
        for (int r = 0; r < ROWS_W; ++r) {
            const int row = row0 + r;
            const float sum = nc_warp_sum(acc[r][t]);
            if (lane == 0 && row < N) upd[(size_t) t * upd_stride + row] = sum;
        }
    }
}

// Hands the pairs whose expert is in host memory to the CPU. All threads of one block (>= B_VAL * TOPK of them).
template <int B_VAL>
static __device__ __forceinline__ void nc_cpu_moe_kick(
    const char* const* __restrict__ ep_up,
    const int32_t*     __restrict__ topk_ids,  // [B_VAL * TOPK]
    const float*       __restrict__ topk_w,    // [B_VAL * TOPK]
    const int8_t*      __restrict__ lat_xq,    // [B_VAL, MOE_LATENT]
    const float*       __restrict__ lat_xd,    // [B_VAL, EXP_UP_NB]
    uintptr_t h_pool_dev,
    size_t h_pool_bytes,
    CpuMoeMailbox*     __restrict__ mb,
    uint64_t*          __restrict__ d_cpu_seq,
    int32_t*           __restrict__ d_last_n_miss) {
    const int tid = threadIdx.x;
    constexpr int TOTAL = B_VAL * TOPK;
    // most layers miss nothing: then the inputs stay on the card
    __shared__ uint64_t s_off[TOTAL];
    __shared__ int s_n_miss;
    if (tid < TOTAL) s_off[tid] = (uint64_t) ((uintptr_t) ep_up[nc_gl2_load_i32(topk_ids + tid)] - h_pool_dev);
    __syncthreads();
    if (tid == 0) {
        int n_miss = 0;
        for (int p = 0; p < TOTAL; ++p) {
            if (s_off[p] < (uint64_t) h_pool_bytes) {
                nc_sys_store_i32_rlx(mb->miss_pair + n_miss, p);
                nc_sys_store_u64_rlx(mb->miss_off + n_miss, s_off[p]);
                nc_sys_store_f32_rlx(mb->miss_w + n_miss, nc_gl2_load_f32(topk_w + p));
                ++n_miss;
            }
        }
        *d_last_n_miss = n_miss;
        s_n_miss = n_miss;
    }
    __syncthreads();
    if (s_n_miss == 0) return;
    for (int i = tid; i < B_VAL * (MOE_LATENT / 4); i += blockDim.x) {
        nc_sys_store_i32_rlx(reinterpret_cast<int32_t*>(mb->lat_xq) + i,
                             reinterpret_cast<const int32_t*>(lat_xq)[i]);
    }
    for (int i = tid; i < B_VAL * EXP_UP_NB; i += blockDim.x) {
        nc_sys_store_f32_rlx(mb->lat_xd + i, lat_xd[i]);
    }
    __syncthreads();
    if (tid == 0) {
        nc_sys_store_i32_rlx(&mb->batch_b, B_VAL);
        nc_sys_store_i32_rlx(&mb->n_miss, s_n_miss);
        const uint64_t seq = (*d_cpu_seq) + 1ULL;
        *d_cpu_seq = seq;
        __threadfence_system();
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        __hip_atomic_store(&mb->req_seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        atomicExch(reinterpret_cast<unsigned long long*>(&mb->req_seq), (unsigned long long) seq);
        __threadfence_system();
#endif
    }
}

// Waits for the CPU's answer and puts the results of the pairs [pair0, pair1) in their places. All threads of one block.
static __device__ __forceinline__ void nc_cpu_moe_collect(
    const CpuMoeMailbox* __restrict__ mb,
    const uint64_t*      __restrict__ d_cpu_seq,
    const int32_t*       __restrict__ d_last_n_miss,
    float*               __restrict__ part_dn,    // [B_VAL * TOPK, MOE_LATENT]
    int pair0, int pair1,
    uint32_t*            __restrict__ d_err) {    // bit 1: the CPU experts did not answer; bit 0 ends the pass's exchanges
    const int tid = threadIdx.x;
    __shared__ int s_n_miss;
    if (tid == 0) {
        const int n_miss = *d_last_n_miss;
        s_n_miss = n_miss;
        if (n_miss > 0) {
            const uint64_t want = *d_cpu_seq;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            const long long t0 = wall_clock64();
            while (__hip_atomic_load(&mb->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                // An earlier error already failed this pass, so its later layers need not wait 10 s each.
                if ((*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) || wall_clock64() - t0 > 1000000000LL) {
                    atomicCAS(d_err, 0u, 3u);
                    s_n_miss = 0;
                    break;
                }
            }
#else
            const long long t0 = clock64();
            while (*reinterpret_cast<const volatile uint64_t*>(&mb->done_seq) < want) {
                if ((*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) || clock64() - t0 > 30000000000LL) {
                    atomicCAS(d_err, 0u, 3u);
                    s_n_miss = 0;
                    break;
                }
            }
#endif
            __threadfence_system();
        }
    }
    __syncthreads();
    const int n_miss = s_n_miss;
    for (int mi = 0; mi < n_miss; ++mi) {
        const int pair = nc_sys_load_i32_rlx(mb->miss_pair + mi);
        if (pair < pair0 || pair >= pair1) continue;
        const float* src = mb->out_y + (size_t) mi * MOE_LATENT;
        float* dst = part_dn + (size_t) pair * MOE_LATENT;
        for (int r = tid; r < MOE_LATENT; r += blockDim.x) {
            dst[r] = nc_sys_load_f32_rlx(src + r);
        }
    }
}

// Router top-10 of B=2..8 tokens; the block that finishes last hands the host experts to the CPU (mb, nullable).
// A thread holds one expert and counts those that beat it, first in its wave, then among the few that are left. Grid = B_VAL, Block = 512 (== NEXP)
template <int B_VAL>
static __global__ void k_router_topk_kick_batch(
    const float*    __restrict__ in_sc,       // [B_VAL, NEXP]
    const float*    __restrict__ in_prob,     // [B_VAL, NEXP]
    bool norm_weights,
    float scale,
    int32_t*        __restrict__ out_ids,     // [B_VAL, TOPK]
    float*          __restrict__ out_w,       // [B_VAL, TOPK]
    int32_t*        __restrict__ step_topk,   // [B_VAL, TOPK] mirror
    uint32_t*       __restrict__ d_done,      // blocks that have finished; 0 between launches
    const char* const* __restrict__ ep_up,
    const int8_t*   __restrict__ lat_xq,
    const float*    __restrict__ lat_xd,
    uintptr_t h_pool_dev,
    size_t h_pool_bytes,
    CpuMoeMailbox*  __restrict__ mb,
    uint64_t*       __restrict__ d_cpu_seq,
    int32_t*        __restrict__ d_last_n_miss) {
    __shared__ __align__(16) float s_sc[NEXP];
    __shared__ float   s_min[NEXP / 32];
    __shared__ int     s_cand[NEXP / 32 * TOPK];
    __shared__ int     s_n;
    __shared__ int32_t s_ids[TOPK];
    __shared__ float   s_w[TOPK];
    __shared__ int     s_last;
    const int t = blockIdx.x, tid = threadIdx.x, wave0 = tid & ~31;
    const float v = in_sc[(size_t) t * NEXP + tid];
    s_sc[tid] = v;
    if (tid < TOPK) { s_ids[tid] = tid; s_w[tid] = 0.0f; }
    if (tid == 0) s_n = 0;
    if (tid < NEXP / 32) s_min[tid] = -INFINITY;
    __syncthreads();
    auto beats = [&](float o, int e) { return o > v || (o == v && e < tid); };
    // rank among the 32 of this wave; the 10th of any wave is a lower bound for the 10th of all
    int rank = 0;
    #pragma unroll
    for (int k = 0; k < 32; k += 4) {
        const float4 o = *reinterpret_cast<const float4*>(s_sc + wave0 + k);
        rank += beats(o.x, wave0 + k) + beats(o.y, wave0 + k + 1) + beats(o.z, wave0 + k + 2) + beats(o.w, wave0 + k + 3);
    }
    if (rank == TOPK - 1) s_min[tid >> 5] = v;
    __syncthreads();
    float bound = -INFINITY;
    #pragma unroll
    for (int k = 0; k < NEXP / 32; ++k) bound = fmaxf(bound, s_min[k]);
    const bool cand = rank < TOPK && v >= bound;
    if (cand) s_cand[atomicAdd(&s_n, 1)] = tid;
    __syncthreads();
    if (cand) {
        const int n = s_n;
        rank = 0;
        for (int k = 0; k < n; ++k) rank += beats(s_sc[s_cand[k]], s_cand[k]);
        if (rank < TOPK) {
            s_ids[rank] = tid;
            s_w[rank]   = in_prob[(size_t) t * NEXP + tid];
        }
    }
    __syncthreads();
    if (tid < 32) {
        const float wv = (tid < TOPK) ? s_w[tid] : 0.0f;
        float denom = nc_warp_sum(wv);
        if (norm_weights) {
            if (!(denom > 6.103515625e-5f)) denom = 6.103515625e-5f;
        } else {
            denom = 1.0f;
        }
        if (tid < TOPK) {
            nc_gl2_store_i32(out_ids + (size_t) t * TOPK + tid, s_ids[tid]);
            nc_gl2_store_f32(out_w + (size_t) t * TOPK + tid, (wv / denom) * scale);
            step_topk[(size_t) t * TOPK + tid] = s_ids[tid];
        }
    }
    __syncthreads();
    if (!mb) return;
    if (tid == 0) {
        __threadfence();
        s_last = nc_atomic_inc_agent(d_done) == (uint32_t) (B_VAL - 1);
        if (s_last) nc_gl2_store_u32(d_done, 0u);
        __threadfence();
    }
    __syncthreads();
    if (s_last) nc_cpu_moe_kick<B_VAL>(ep_up, out_ids, out_w, lat_xq, lat_xd, h_pool_dev, h_pool_bytes, mb, d_cpu_seq, d_last_n_miss);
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

// Sequence-parallel Conv1D+SiLU over [B, channels] chunks of 32 tokens (zero state write)
// Grid: (grid_256(channels), (B + 31) / 32), Block: 256
static __global__ void k_gdp_conv1d_silu_par(
    const float* __restrict__ conv_state, // [3, channels]
    const float* __restrict__ conv_w,     // [channels, 4]
    const float* __restrict__ qkv_in,     // [B, channels]
    float*       __restrict__ mixed_out,  // [B, channels]
    int channels,
    int B) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t0 = blockIdx.y * 32;
    const int t1 = (t0 + 32 < B) ? (t0 + 32) : B;
    if (t0 >= t1) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + (size_t) c * 4);
    auto get_x = [&](int t) -> float {
        return (t < 0) ? conv_state[(size_t) (t + 3) * channels + c]
                       : qkv_in[(size_t) t * channels + c];
    };
    float s0 = get_x(t0 - 3);
    float s1 = get_x(t0 - 2);
    float s2 = get_x(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const float s3 = qkv_in[(size_t) t * channels + c];
        mixed_out[(size_t) t * channels + c] = silu_f(s0 * w.x + s1 * w.y + s2 * w.z + s3 * w.w);
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }
}

// Persist last 3 time steps of qkv_in into conv_state after k_gdp_conv1d_silu_par
// Grid: grid_256(channels), Block: 256
static __global__ void k_gdp_conv_state_update(
    float*       __restrict__ conv_state, // [3, channels]
    const float* __restrict__ qkv_in,     // [B, channels]
    int channels,
    int B) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float s0 = conv_state[0 * channels + c];
    float s1 = conv_state[1 * channels + c];
    float s2 = conv_state[2 * channels + c];
    auto get_x = [&](int t) -> float {
        if (t >= 0) return qkv_in[(size_t) t * channels + c];
        if (t == -3) return s0;
        if (t == -2) return s1;
        return s2;
    };
    const float n0 = get_x(B - 3);
    const float n1 = get_x(B - 2);
    const float n2 = get_x(B - 1);
    conv_state[0 * channels + c] = n0;
    conv_state[1 * channels + c] = n1;
    conv_state[2 * channels + c] = n2;
}

// Phase 1 of in-place tiled Conv1D+SiLU: snapshot 3-tap tile boundary halos [n_tiles, 3, channels]
// and update live conv_state [3, channels] before tiles overwrite qkv_buf in-place.
// Grid: grid_256(channels), Block: 256
static __global__ void k_gdp_save_halos(
    const float* __restrict__ qkv_in,     // [B, channels]
    int B,
    int n_tiles,
    float*       __restrict__ conv_state, // [3, channels]
    float*       __restrict__ halo,       // [n_tiles, 3, channels]
    int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float s0 = conv_state[0 * channels + c];
    const float s1 = conv_state[1 * channels + c];
    const float s2 = conv_state[2 * channels + c];

    halo[(size_t) 0 * channels + c] = s0;
    halo[(size_t) 1 * channels + c] = s1;
    halo[(size_t) 2 * channels + c] = s2;

    for (int tb = 1; tb < n_tiles; ++tb) {
        const int base = tb * GDP_CONV_BT;
        halo[((size_t) tb * 3 + 0) * channels + c] = qkv_in[(size_t) (base - 3) * channels + c];
        halo[((size_t) tb * 3 + 1) * channels + c] = qkv_in[(size_t) (base - 2) * channels + c];
        halo[((size_t) tb * 3 + 2) * channels + c] = qkv_in[(size_t) (base - 1) * channels + c];
    }

    auto get_x = [&](int t) -> float {
        if (t >= 0) return qkv_in[(size_t) t * channels + c];
        if (t == -3) return s0;
        if (t == -2) return s1;
        return s2;
    };
    const float n0 = get_x(B - 3);
    const float n1 = get_x(B - 2);
    const float n2 = get_x(B - 1);
    conv_state[0 * channels + c] = n0;
    conv_state[1 * channels + c] = n1;
    conv_state[2 * channels + c] = n2;
}

// Phase 2 of in-place tiled Conv1D+SiLU: read/write qkv_buf[B, channels] in-place (zero gdp_mixed buffer).
// Grid: ((channels + 127) / 128, n_tiles), Block: 128
static __global__ void __launch_bounds__(128) k_gdp_conv1d_silu_tiled_inplace(
    float*       __restrict__ qkv_buf,    // [B, channels]
    const float* __restrict__ conv_w,     // [channels, 4]
    const float* __restrict__ halo,       // [n_tiles, 3, channels]
    int channels,
    int B) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int tb = blockIdx.y;
    const int t0 = tb * GDP_CONV_BT;
    const int t1 = (t0 + GDP_CONV_BT < B) ? (t0 + GDP_CONV_BT) : B;
    if (t0 >= t1) return;

    const float4 w = *reinterpret_cast<const float4*>(conv_w + (size_t) c * 4);
    float s0 = halo[((size_t) tb * 3 + 0) * channels + c];
    float s1 = halo[((size_t) tb * 3 + 1) * channels + c];
    float s2 = halo[((size_t) tb * 3 + 2) * channels + c];

    for (int t = t0; t < t1; ++t) {
        float* p = qkv_buf + (size_t) t * channels + c;
        const float s3 = *p;
        *p = silu_f(fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, s3 * w.w))));
        s0 = s1;
        s1 = s2;
        s2 = s3;
    }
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

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
// The scan's scalars, one (decay, b0, b1, b2) per token and head. Grid: ceil(B * GDP_H_CARD / 256), Block: 256
static __global__ void k_gdp_scan_coef(
    const float* __restrict__ alpha_raw,  // [B, GDP_H_CARD]
    const float* __restrict__ beta_raw,   // [B, GDP_R, GDP_H_CARD]
    const float* __restrict__ ssm_a,      // [GDP_H_CARD]
    const float* __restrict__ dt_b,       // [GDP_H_CARD]
    float decay_min,
    float4* __restrict__ coef,            // [B, GDP_H_CARD]
    int B) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * GDP_H_CARD) return;
    const int t = i / GDP_H_CARD, h = i % GDP_H_CARD;
    const float* beta = beta_raw + (size_t) t * (GDP_R * GDP_H_CARD) + h;
    float g = softplus_f(alpha_raw[i] + dt_b[h]) * ssm_a[h];
    if (decay_min < 0.0f) {
        if (g < decay_min) g = decay_min;
        if (g > 0.0f) g = 0.0f;
    }
    coef[i] = make_float4(expf(g), sigmoid_f(beta[0]), sigmoid_f(beta[GDP_H_CARD]), sigmoid_f(beta[2 * GDP_H_CARD]));
}

// k_gdp_scan_wave32 with the same arithmetic in the same order. A wave owns two columns, so half as many waves read Q and K,
// it reads two tokens ahead, and the per-token scalars come from k_gdp_scan_coef. 1.9 ms -> 0.49 ms for 2048 tokens (RX 7900 XTX).
// Grid: (GDP_H_CARD, GDP_V / 8), Block: 128 (4 waves)
static __global__ void k_gdp_scan_cols2(
    const float*  __restrict__ mixed,     // [B, GDP_C_CARD] (Q, K already L2-normalized)
    const float4* __restrict__ coef,      // [B, GDP_H_CARD]
    float* __restrict__ state,            // [GDP_H_CARD, GDP_V, GDP_D]
    float* __restrict__ out_raw,          // [B, GDP_H_CARD, GDP_V]
    int B) {
    constexpr int C = 2, AHEAD = 2;
    constexpr int D4 = GDP_D >> 2, K_OFF4 = (GDP_H_CARD * GDP_D) >> 2;
    constexpr int V_OFF = GDP_H_CARD * GDP_D + GDP_R * GDP_H_CARD * GDP_D;
    const int lane = threadIdx.x & 31;
    const int h    = blockIdx.x;
    const int col  = (blockIdx.y * 4 + (threadIdx.x >> 5)) * C;
    float4* state4 = reinterpret_cast<float4*>(state + ((size_t) h * GDP_V + col) * GDP_D + lane * 4);
    float4 s[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) s[c] = state4[c * D4];

    struct Token { float4 q, k[GDP_R], coef; float v[GDP_R][C]; };
    const float4* qk = reinterpret_cast<const float4*>(mixed) + h * D4 + lane;
#if defined(__HIP_DEVICE_COMPILE__)
    // the same address in all lanes and never written here: scalar loads
    using uniform_ptr = const __attribute__((address_space(4))) float*;
    const int ucol = (int) __builtin_amdgcn_readfirstlane((uint32_t) col);
#else
    using uniform_ptr = const float*;
    const int ucol = col;
#endif
    auto load = [&](int t) {
        if (t >= B) t = B - 1;
        Token r;
        const float4* p = qk + (size_t) t * (GDP_C_CARD >> 2);
        r.q = p[0];
        const uniform_ptr cf = (uniform_ptr) (uintptr_t) (coef + (size_t) t * GDP_H_CARD + h);
        r.coef = make_float4(cf[0], cf[1], cf[2], cf[3]);
        const uniform_ptr v = (uniform_ptr) (uintptr_t) (mixed + (size_t) t * GDP_C_CARD + V_OFF + h * GDP_V + ucol);
        #pragma unroll
        for (int i = 0; i < GDP_R; ++i) {
            r.k[i] = p[K_OFF4 + i * GDP_H_CARD * D4];
            #pragma unroll
            for (int c = 0; c < C; ++c) r.v[i][c] = v[i * GDP_H_CARD * GDP_V + c];
        }
        return r;
    };
    auto step = [&](const Token& k, int t) {
        const float b[GDP_R] = {k.coef.y, k.coef.z, k.coef.w};
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            s[c].x *= k.coef.x; s[c].y *= k.coef.x; s[c].z *= k.coef.x; s[c].w *= k.coef.x;
        }
        #pragma unroll
        for (int i = 0; i < GDP_R; ++i) {
            const float4 kk = k.k[i];
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                const float pred = nc_warp_sum(s[c].x * kk.x + s[c].y * kk.y + s[c].z * kk.z + s[c].w * kk.w);
                const float d = b[i] * (k.v[i][c] - pred);
                s[c].x = fmaf(kk.x, d, s[c].x); s[c].y = fmaf(kk.y, d, s[c].y);
                s[c].z = fmaf(kk.z, d, s[c].z); s[c].w = fmaf(kk.w, d, s[c].w);
            }
        }
        const float o0 = nc_warp_sum(s[0].x * k.q.x + s[0].y * k.q.y + s[0].z * k.q.z + s[0].w * k.q.w);
        const float o1 = nc_warp_sum(s[1].x * k.q.x + s[1].y * k.q.y + s[1].z * k.q.z + s[1].w * k.q.w);
        if (lane < C) out_raw[((size_t) t * GDP_H_CARD + h) * GDP_V + col + lane] = lane ? o1 : o0;
    };
    Token next[AHEAD] = {load(0), load(1)};
    for (int t = 0; t < B; t += AHEAD) {
        const Token now[AHEAD] = {next[0], next[1]};
        if (t + AHEAD < B) {
            next[0] = load(t + 2);
            next[1] = load(t + 3);
        }
        step(now[0], t);
        if (t + 1 < B) step(now[1], t + 1);
    }
    #pragma unroll
    for (int c = 0; c < C; ++c) state4[c * D4] = s[c];
}
#endif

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
        const float other = nc_shfl_xor(amax, o);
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
        x += nc_shfl_xor(x, 4);
        x += nc_shfl_xor(x, 2);
        x += nc_shfl_xor(x, 1);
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
            const float other = nc_shfl_xor(amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[gidx] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[h * 2 + warp] = dq;
    }
}

// Fused 4-in-1 Verify GDP (inline state backup + Conv1D+SiLU + L2Norm + r=3 Scan + Gate*SiLU + RMSNorm -> Q8_1)
// Replaces 4 separate kernels x 32 layers (128 launches) + 2 upfront D2D backup memcpys (14 MiB) with 32 launches!
// Grid: GDP_H_CARD (12), Block: 512
template <int B_VAL>
static __global__ void k_gdp_fused_verify(
    float*       __restrict__ conv_state,   // [3, GDP_C_CARD]
    float*       __restrict__ conv_bak,     // [3, GDP_C_CARD]
    const float* __restrict__ conv_w,       // [GDP_C_CARD, 4]
    const float* __restrict__ in_qkv,       // [B_VAL, GDP_C_CARD]
    const float* __restrict__ alpha_raw,    // [B_VAL, GDP_H_CARD]
    const float* __restrict__ beta_raw,     // [B_VAL, GDP_R, GDP_H_CARD]
    const float* __restrict__ ssm_a,        // [GDP_H_CARD]
    const float* __restrict__ dt_b,         // [GDP_H_CARD]
    float decay_min,
    float*       __restrict__ state,        // [GDP_H_CARD, GDP_V, GDP_D]
    float*       __restrict__ state_bak,    // [GDP_H_CARD, GDP_V, GDP_D]
    const float* __restrict__ gate_raw,     // [B_VAL, GDP_H_CARD, GDP_V]
    const float* __restrict__ ssm_norm,     // [GDP_H_CARD, GDP_V]
    float rms_eps,
    int8_t*      __restrict__ out_xq,       // [B_VAL, GDP_H_CARD * GDP_V]
    float*       __restrict__ out_xd) {     // [B_VAL, GDP_H_CARD * 2]
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int h    = blockIdx.x;

    __shared__ float s_qk[4][GDP_D];
    __shared__ float s_v[GDP_R][GDP_V];
    __shared__ float s_l2w[16];
    __shared__ float s_out[GDP_V];
    __shared__ float s_nw[2];

    constexpr int BASE_K = GDP_H_CARD * GDP_D;
    constexpr int BASE_V = BASE_K + GDP_R * GDP_H_CARD * GDP_D;
    const int kind_qk = tid >> 7;
    const int d_qk    = tid & 127;
    const int c_qk    = (kind_qk == 0)
                      ? (h * GDP_D + d_qk)
                      : (BASE_K + ((kind_qk - 1) * GDP_H_CARD + h) * GDP_D + d_qk);
    float qk_s0 = conv_state[0 * GDP_C_CARD + c_qk];
    float qk_s1 = conv_state[1 * GDP_C_CARD + c_qk];
    float qk_s2 = conv_state[2 * GDP_C_CARD + c_qk];
    conv_bak[0 * GDP_C_CARD + c_qk] = qk_s0;
    conv_bak[1 * GDP_C_CARD + c_qk] = qk_s1;
    conv_bak[2 * GDP_C_CARD + c_qk] = qk_s2;
    const float4 qk_w = *reinterpret_cast<const float4*>(conv_w + (size_t) c_qk * 4);

    int cv = 0;
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    float4 v_w = make_float4(0, 0, 0, 0);
    const int r_v  = tid >> 6;
    const int vc_v = tid & 63;
    if (tid < GDP_R * GDP_V) {
        cv   = BASE_V + (r_v * GDP_H_CARD + h) * GDP_V + vc_v;
        v_s0 = conv_state[0 * GDP_C_CARD + cv];
        v_s1 = conv_state[1 * GDP_C_CARD + cv];
        v_s2 = conv_state[2 * GDP_C_CARD + cv];
        conv_bak[0 * GDP_C_CARD + cv] = v_s0;
        conv_bak[1 * GDP_C_CARD + cv] = v_s1;
        conv_bak[2 * GDP_C_CARD + cv] = v_s2;
        v_w  = *reinterpret_cast<const float4*>(conv_w + (size_t) cv * 4);
    }

    const int sub = lane & 7;
    const int vc  = lane >> 3;
    const int col = warp * 4 + vc;
    auto sub8_sum = [&](float x) -> float {
        x += nc_shfl_xor(x, 4);
        x += nc_shfl_xor(x, 2);
        x += nc_shfl_xor(x, 1);
        return x;
    };

    float4* st4 = reinterpret_cast<float4*>(state     + ((size_t) h * GDP_V + col) * GDP_D);
    float4* sb4 = reinterpret_cast<float4*>(state_bak + ((size_t) h * GDP_V + col) * GDP_D);
    float4 s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx4 = sub + j * 8;
        s[j] = st4[idx4];
        sb4[idx4] = s[j];
    }
    const float a_val  = ssm_a[h];
    const float dt_val = dt_b[h];

    #pragma unroll
    for (int t = 0; t < B_VAL; ++t) {
        const float* qkv_t   = in_qkv    + (size_t) t * GDP_C_CARD;
        const float* alpha_t = alpha_raw + (size_t) t * GDP_H_CARD;
        const float* beta_t  = beta_raw  + (size_t) t * (GDP_R * GDP_H_CARD);
        const float* gate_t  = gate_raw  + (size_t) t * (GDP_H_CARD * GDP_V);

        const float qk_s3  = qkv_t[c_qk];
        const float qk_val = silu_f(qk_s0 * qk_w.x + qk_s1 * qk_w.y + qk_s2 * qk_w.z + qk_s3 * qk_w.w);
        qk_s0 = qk_s1; qk_s1 = qk_s2; qk_s2 = qk_s3;
        const float ws_qk = nc_warp_sum(qk_val * qk_val);
        if (lane == 0) s_l2w[warp] = ws_qk;

        if (tid < GDP_R * GDP_V) {
            const float vs3 = qkv_t[cv];
            s_v[r_v][vc_v] = silu_f(v_s0 * v_w.x + v_s1 * v_w.y + v_s2 * v_w.z + vs3 * v_w.w);
            v_s0 = v_s1; v_s1 = v_s2; v_s2 = vs3;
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

        const float b0 = sigmoid_f(beta_t[0 * GDP_H_CARD + h]);
        const float b1 = sigmoid_f(beta_t[1 * GDP_H_CARD + h]);
        const float b2 = sigmoid_f(beta_t[2 * GDP_H_CARD + h]);
        float g = softplus_f(alpha_t[h] + dt_val) * a_val;
        if (decay_min < 0.0f) {
            if (g < decay_min) g = decay_min;
            if (g > 0.0f) g = 0.0f;
        }
        const float decay = expf(g);

        float4 q[4], k0[4], k1[4], k2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx4 = sub + j * 8;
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
            ov_dot += s[j].x * q[j].x + s[j].y * q[j].y + s[j].z * q[j].z + s[j].w * q[j].w;
        }
        const float ov = sub8_sum(ov_dot);
        if (sub == 0) {
            const int gidx = h * GDP_V + col;
            s_out[col] = ov * silu_f(gate_t[gidx]);
        }
        __syncthreads();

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
                const float other = nc_shfl_xor(amax, o);
                if (other > amax) amax = other;
            }
            const float dq    = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out_xq[(size_t) t * (GDP_H_CARD * GDP_V) + gidx] = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) out_xd[(size_t) t * (GDP_H_CARD * 2) + h * 2 + warp] = dq;
        }
        if (t + 1 < B_VAL) __syncthreads();
    }

    conv_state[0 * GDP_C_CARD + c_qk] = qk_s0;
    conv_state[1 * GDP_C_CARD + c_qk] = qk_s1;
    conv_state[2 * GDP_C_CARD + c_qk] = qk_s2;
    if (tid < GDP_R * GDP_V) {
        conv_state[0 * GDP_C_CARD + cv] = v_s0;
        conv_state[1 * GDP_C_CARD + cv] = v_s1;
        conv_state[2 * GDP_C_CARD + cv] = v_s2;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) st4[sub + j * 8] = s[j];
}

// Batched Step C for Verify (B=2..8): Gate * SiLU + RMSNorm + direct Q8_1 quantize
// Grid: (GDP_H_CARD=12, B_VAL), Block: GDP_V (64)
static __global__ void k_gdp_out_norm_silu_q8_batch(
    const float* __restrict__ out,        // [B, GDP_H_CARD, GDP_V]
    const float* __restrict__ gate_raw,   // [B, GDP_H_CARD, GDP_V]
    const float* __restrict__ ssm_norm,   // [GDP_H_CARD, GDP_V]
    float rms_eps,
    int8_t*      __restrict__ out_xq,     // [B, GDP_H_CARD * GDP_V]
    float*       __restrict__ out_xd) {   // [B, GDP_H_CARD * 2]
    const int tid  = threadIdx.x;  // 0..63
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int gidx = h * GDP_V + tid;
    const size_t idx = (size_t) t * (GDP_H_CARD * GDP_V) + (size_t) gidx;

    const float gated = out[idx] * silu_f(gate_raw[idx]);
    const float ws = nc_warp_sum(gated * gated);
    __shared__ float s_w[2];
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float) GDP_V + rms_eps);
    const float val = gated * inv_rms * ssm_norm[gidx];

    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
    out_xq[idx] = (int8_t) __float2int_rn(val * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
    if (lane == 0) out_xd[(size_t) t * (GDP_H_CARD * 2) + h * 2 + warp] = amax * (1.0f / 127.0f);
}

struct NcGdpLayerPtrs {
    const float* conv1d;
    const float* ssm_a;
    const float* dt_b;
};

// Single-launch multi-layer GDP state replay for speculative rollback across ALL GDP layers
// Grid: (GDP_H_CARD=12, n_gdp), Block: 512
static __global__ void k_gdp_fused_replay_all(
    float*       __restrict__ conv_state_all, // [n_gdp, 3, GDP_C_CARD]
    float*       __restrict__ state_all,      // [n_gdp, GDP_H_CARD, GDP_V, GDP_D]
    const float* __restrict__ conv_bak_all,   // [n_gdp, 3, GDP_C_CARD]
    const float* __restrict__ state_bak_all,  // [n_gdp, GDP_H_CARD, GDP_V, GDP_D]
    const NcGdpLayerPtrs* __restrict__ ptrs,  // [n_gdp]
    const float* __restrict__ qkv_save,       // [n_gdp, MAX_VERIFY_B, GDP_C_CARD]
    const float* __restrict__ alpha_save,     // [n_gdp, MAX_VERIFY_B, GDP_H_CARD]
    const float* __restrict__ beta_save,      // [n_gdp, MAX_VERIFY_B, GDP_R, GDP_H_CARD]
    float decay_min,
    int n_keep) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = blockIdx.x;
    const int gi   = blockIdx.y;

    const NcGdpLayerPtrs lp = ptrs[gi];
    float*       conv_state = conv_state_all + (size_t) gi * (3 * GDP_C_CARD);
    float*       state      = state_all      + (size_t) gi * (GDP_H_CARD * GDP_V * GDP_D);
    const float* conv_bak   = conv_bak_all   + (size_t) gi * (3 * GDP_C_CARD);
    const float* state_bak  = state_bak_all  + (size_t) gi * (GDP_H_CARD * GDP_V * GDP_D);

    __shared__ float s_qk[4][GDP_D];
    __shared__ float s_v[GDP_R][GDP_V];
    __shared__ float s_l2w[16];

    constexpr int BASE_K = GDP_H_CARD * GDP_D;
    constexpr int BASE_V = BASE_K + GDP_R * GDP_H_CARD * GDP_D;
    const int kind_qk = tid >> 7;
    const int d_qk    = tid & 127;
    const int c_qk    = (kind_qk == 0)
                      ? (h * GDP_D + d_qk)
                      : (BASE_K + ((kind_qk - 1) * GDP_H_CARD + h) * GDP_D + d_qk);
    float qk_s0 = conv_bak[0 * GDP_C_CARD + c_qk];
    float qk_s1 = conv_bak[1 * GDP_C_CARD + c_qk];
    float qk_s2 = conv_bak[2 * GDP_C_CARD + c_qk];
    const float4 qk_w = *reinterpret_cast<const float4*>(lp.conv1d + (size_t) c_qk * 4);

    int cv = 0;
    float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
    float4 v_w = make_float4(0, 0, 0, 0);
    const int r_v  = tid >> 6;
    const int vc_v = tid & 63;
    if (tid < GDP_R * GDP_V) {
        cv = BASE_V + (r_v * GDP_H_CARD + h) * GDP_V + vc_v;
        v_s0 = conv_bak[0 * GDP_C_CARD + cv];
        v_s1 = conv_bak[1 * GDP_C_CARD + cv];
        v_s2 = conv_bak[2 * GDP_C_CARD + cv];
        v_w  = *reinterpret_cast<const float4*>(lp.conv1d + (size_t) cv * 4);
    }

    const int sub = lane & 7;
    const int vc  = lane >> 3;
    const int col = warp * 4 + vc;
    auto sub8_sum = [&](float x) -> float {
        x += nc_shfl_xor(x, 4);
        x += nc_shfl_xor(x, 2);
        x += nc_shfl_xor(x, 1);
        return x;
    };

    const float4* sb4 = reinterpret_cast<const float4*>(state_bak + ((size_t) h * GDP_V + col) * GDP_D);
    float4*       st4 = reinterpret_cast<float4*>(state + ((size_t) h * GDP_V + col) * GDP_D);
    float4 s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = sb4[sub + j * 8];
    const float a_val  = lp.ssm_a[h];
    const float dt_val = lp.dt_b[h];

    for (int t = 0; t < n_keep; ++t) {
        const float* in_qkv   = qkv_save   + ((size_t) gi * MAX_VERIFY_B + t) * GDP_C_CARD;
        const float* alpha_in = alpha_save + ((size_t) gi * MAX_VERIFY_B + t) * GDP_H_CARD;
        const float* beta_in  = beta_save  + ((size_t) gi * MAX_VERIFY_B + t) * (GDP_R * GDP_H_CARD);

        const float qk_s3 = in_qkv[c_qk];
        const float qk_val = silu_f(qk_s0 * qk_w.x + qk_s1 * qk_w.y + qk_s2 * qk_w.z + qk_s3 * qk_w.w);
        qk_s0 = qk_s1; qk_s1 = qk_s2; qk_s2 = qk_s3;
        const float ws_qk = nc_warp_sum(qk_val * qk_val);
        if (lane == 0) s_l2w[warp] = ws_qk;

        if (tid < GDP_R * GDP_V) {
            const float vs3 = in_qkv[cv];
            s_v[r_v][vc_v] = silu_f(v_s0 * v_w.x + v_s1 * v_w.y + v_s2 * v_w.z + vs3 * v_w.w);
            v_s0 = v_s1; v_s1 = v_s2; v_s2 = vs3;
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

        const float b0 = sigmoid_f(beta_in[0 * GDP_H_CARD + h]);
        const float b1 = sigmoid_f(beta_in[1 * GDP_H_CARD + h]);
        const float b2 = sigmoid_f(beta_in[2 * GDP_H_CARD + h]);
        float g = softplus_f(alpha_in[h] + dt_val) * a_val;
        if (decay_min < 0.0f) {
            if (g < decay_min) g = decay_min;
            if (g > 0.0f) g = 0.0f;
        }
        const float decay = expf(g);

        float4 k0[4], k1[4], k2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx4 = sub + j * 8;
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
        __syncthreads();
    }

    conv_state[0 * GDP_C_CARD + c_qk] = qk_s0;
    conv_state[1 * GDP_C_CARD + c_qk] = qk_s1;
    conv_state[2 * GDP_C_CARD + c_qk] = qk_s2;
    if (tid < GDP_R * GDP_V) {
        conv_state[0 * GDP_C_CARD + cv] = v_s0;
        conv_state[1 * GDP_C_CARD + cv] = v_s1;
        conv_state[2 * GDP_C_CARD + cv] = v_s2;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) st4[sub + j * 8] = s[j];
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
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

    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    if (i < N + MOE_LATENT) {
        nc_sys_store_f32_rlx(p_dst + i, lv);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
template <int N_PARTS = TOPK>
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const int tid  = threadIdx.x;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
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
        nc_sys_store_f32_rlx(p_dst + i, v);
    }
    float lv_m = 0.0f;
    if (tid < MOE_LATENT) {
        #pragma unroll
        for (int p = 0; p < N_PARTS; ++p) {
            lv_m += part_dn[(size_t) p * MOE_LATENT + tid];
        }
        nc_sys_store_f32_rlx(p_dst + N + tid, lv_m);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
            const float other = nc_shfl_xor(amax, o);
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

// The host's copy of the error word. The exchanges read the word itself several times each, so it stays in VRAM.
static __global__ void k_report_err(const uint32_t* __restrict__ d_err, uint32_t* __restrict__ host_err) {
    const uint32_t e = *reinterpret_cast<const volatile uint32_t*>(d_err);
    if (threadIdx.x == 0 && e != 0) *reinterpret_cast<volatile uint32_t*>(host_err) = e;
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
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
        nc_sys_store_f32_rlx(p_dst + e, x[e]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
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
        nc_sys_store_f32_rlx(p_dst + i, lv);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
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
        nc_sys_store_f32_rlx(p_dst + i, v);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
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
        nc_sys_store_f32_rlx(p_dst + i, v);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
            const float other = nc_shfl_xor(amax, o);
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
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
        nc_sys_store_f32_rlx(p_dst + i, v);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
            a0 = fmaxf(a0, nc_shfl_xor(a0, o));
            a1 = fmaxf(a1, nc_shfl_xor(a1, o));
        }
        out0_xq[i] = (int8_t) __float2int_rn(v0 * ((a0 > 0.0f) ? (127.0f / a0) : 0.0f));
        out1_xq[i] = (int8_t) __float2int_rn(v1 * ((a1 > 0.0f) ? (127.0f / a1) : 0.0f));
        if (lane == 0) {
            out0_xd[b] = a0 * (1.0f / 127.0f);
            out1_xd[b] = a1 * (1.0f / 127.0f);
        }
    }
}

// B-Block Parallel FP32 P2P Push AllReduce + HC Write for Verify Batch B=2..8
// Grid: B_VAL (1 block per token, independent p_flag[t]/m_flag[t]), Block: 512 (uint64_t 8B vectorized system loads)
static __global__ void k_p2p_allreduce_f32_hc_write_batch_bblk(
    float*       __restrict__ streams,    // [B_VAL, HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float* __restrict__ upd,        // [B_VAL, N]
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* p_dst = peer_buf + slot * (size_t) slot_stride + (size_t) t * N;
    const float* m_src = my_buf + slot * (size_t) slot_stride + (size_t) t * N;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + t;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + t;

    const float* u_tok = upd + (size_t) t * N;
    nc_sys_store_f4_rlx(p_dst + (tid << 2), *reinterpret_cast<const float4*>(u_tok + (tid << 2)));
    if (tid < 256) nc_sys_store_f4_rlx(p_dst + ((512 + tid) << 2), *reinterpret_cast<const float4*>(u_tok + ((512 + tid) << 2)));
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    float* st = streams + (size_t) t * (HC * N);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        const float2 lv = *reinterpret_cast<const float2*>(u_tok + i0);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const uint64_t rbits = __hip_atomic_load(reinterpret_cast<const uint64_t*>(m_src + i0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const uint64_t rbits = *reinterpret_cast<const volatile uint64_t*>(m_src + i0);
#endif
        float2 rp;
        __builtin_memcpy(&rp, &rbits, 8);
        const float ux = (card == 0) ? (lv.x + rp.x) : (rp.x + lv.x);
        const float uy = (card == 0) ? (lv.y + rp.y) : (rp.y + lv.y);
        const float2 s0 = *reinterpret_cast<const float2*>(st + 0 * N + i0);
        const float2 s1 = *reinterpret_cast<const float2*>(st + 1 * N + i0);
        const float2 s2 = *reinterpret_cast<const float2*>(st + 2 * N + i0);
        *reinterpret_cast<float2*>(st + 0 * N + i0) = make_float2(
            mix.m[0] * s0.x + mix.m[1] * s1.x + mix.m[2] * s2.x + hw.v[0] * ux,
            mix.m[0] * s0.y + mix.m[1] * s1.y + mix.m[2] * s2.y + hw.v[0] * uy);
        *reinterpret_cast<float2*>(st + 1 * N + i0) = make_float2(
            mix.m[3] * s0.x + mix.m[4] * s1.x + mix.m[5] * s2.x + hw.v[1] * ux,
            mix.m[3] * s0.y + mix.m[4] * s1.y + mix.m[5] * s2.y + hw.v[1] * uy);
        *reinterpret_cast<float2*>(st + 2 * N + i0) = make_float2(
            mix.m[6] * s0.x + mix.m[7] * s1.x + mix.m[8] * s2.x + hw.v[2] * ux,
            mix.m[6] * s0.y + mix.m[7] * s1.y + mix.m[8] * s2.y + hw.v[2] * uy);
    }
}

// B-Block Parallel FP32 P2P Push AllReduce + HC Write + Next-Branch (or Pair) HC-Read/RMSNorm/Q8_1 (B=2..8, Block=512)
template <bool PAIR = false>
static __global__ void k_p2p_allreduce_f32_hc_write_rmsnorm_batch_bblk(
    float*       __restrict__ streams,    // [B_VAL, HC, N]
    HcMix9 mix,
    HcVec3 hw,
    const float* __restrict__ upd,        // [B_VAL, N]
    HcVec3 rd_w0, const float* __restrict__ norm0, float* __restrict__ out0_f32, int8_t* __restrict__ out0_xq, float* __restrict__ out0_xd,
    HcVec3 rd_w1, const float* __restrict__ norm1, float* __restrict__ out1_f32, int8_t* __restrict__ out1_xq, float* __restrict__ out1_xd,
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* p_dst = peer_buf + slot * (size_t) slot_stride + (size_t) t * N;
    const float* m_src = my_buf + slot * (size_t) slot_stride + (size_t) t * N;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + t;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + t;

    const float* u_tok = upd + (size_t) t * N;
    nc_sys_store_f4_rlx(p_dst + (tid << 2), *reinterpret_cast<const float4*>(u_tok + (tid << 2)));
    if (tid < 256) nc_sys_store_f4_rlx(p_dst + ((512 + tid) << 2), *reinterpret_cast<const float4*>(u_tok + ((512 + tid) << 2)));
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    __shared__ float2 s_ss[16];
    float* st = streams + (size_t) t * (HC * N);
    float2 rv0[3], rv1[3];
    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        const float2 lv = *reinterpret_cast<const float2*>(u_tok + i0);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const uint64_t rbits = __hip_atomic_load(reinterpret_cast<const uint64_t*>(m_src + i0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const uint64_t rbits = *reinterpret_cast<const volatile uint64_t*>(m_src + i0);
#endif
        float2 rp;
        __builtin_memcpy(&rp, &rbits, 8);
        const float ux = (card == 0) ? (lv.x + rp.x) : (rp.x + lv.x);
        const float uy = (card == 0) ? (lv.y + rp.y) : (rp.y + lv.y);
        const float2 s0 = *reinterpret_cast<const float2*>(st + 0 * N + i0);
        const float2 s1 = *reinterpret_cast<const float2*>(st + 1 * N + i0);
        const float2 s2 = *reinterpret_cast<const float2*>(st + 2 * N + i0);
        const float2 n0 = make_float2(
            mix.m[0] * s0.x + mix.m[1] * s1.x + mix.m[2] * s2.x + hw.v[0] * ux,
            mix.m[0] * s0.y + mix.m[1] * s1.y + mix.m[2] * s2.y + hw.v[0] * uy);
        const float2 n1 = make_float2(
            mix.m[3] * s0.x + mix.m[4] * s1.x + mix.m[5] * s2.x + hw.v[1] * ux,
            mix.m[3] * s0.y + mix.m[4] * s1.y + mix.m[5] * s2.y + hw.v[1] * uy);
        const float2 n2 = make_float2(
            mix.m[6] * s0.x + mix.m[7] * s1.x + mix.m[8] * s2.x + hw.v[2] * ux,
            mix.m[6] * s0.y + mix.m[7] * s1.y + mix.m[8] * s2.y + hw.v[2] * uy);
        *reinterpret_cast<float2*>(st + 0 * N + i0) = n0;
        *reinterpret_cast<float2*>(st + 1 * N + i0) = n1;
        *reinterpret_cast<float2*>(st + 2 * N + i0) = n2;
        const float2 r0 = make_float2(
            rd_w0.v[0] * n0.x + rd_w0.v[1] * n1.x + rd_w0.v[2] * n2.x,
            rd_w0.v[0] * n0.y + rd_w0.v[1] * n1.y + rd_w0.v[2] * n2.y);
        rv0[k] = r0; ss0 += r0.x * r0.x + r0.y * r0.y;
        if (PAIR) {
            const float2 r1 = make_float2(
                rd_w1.v[0] * n0.x + rd_w1.v[1] * n1.x + rd_w1.v[2] * n2.x,
                rd_w1.v[0] * n0.y + rd_w1.v[1] * n1.y + rd_w1.v[2] * n2.y);
            rv1[k] = r1; ss1 += r1.x * r1.x + r1.y * r1.y;
        }
    }
    const float w0 = nc_warp_sum(ss0);
    const float w1 = PAIR ? nc_warp_sum(ss1) : 0.0f;
    if (lane == 0) s_ss[warp] = make_float2(w0, w1);
    __syncthreads();
    if (warp == 0) {
        float tx = (lane < 16) ? s_ss[lane].x : 0.0f;
        float ty = (PAIR && lane < 16) ? s_ss[lane].y : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            tx += nc_shfl_xor(tx, o);
            if (PAIR) ty += nc_shfl_xor(ty, o);
        }
        if (lane == 0) s_ss[0] = make_float2(rsqrtf(tx / (float) N + eps), PAIR ? rsqrtf(ty / (float) N + eps) : 0.0f);
    }
    __syncthreads();
    const float2 inv = s_ss[0];
    float*  df0 = out0_f32 + (size_t) t * N; int8_t* dq0 = out0_xq + (size_t) t * N; float* dd0 = out0_xd + (size_t) t * (N >> 5);
    float*  df1 = PAIR ? (out1_f32 + (size_t) t * N) : nullptr;
    int8_t* dq1 = PAIR ? (out1_xq  + (size_t) t * N) : nullptr;
    float*  dd1 = PAIR ? (out1_xd  + (size_t) t * (N >> 5)) : nullptr;
    const int half = lane >> 4;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int b  = (k * 16 + warp) * 2 + half;
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        {
            const float2 nw0 = *reinterpret_cast<const float2*>(norm0 + i0);
            const float vx = rv0[k].x * inv.x * nw0.x;
            const float vy = rv0[k].y * inv.x * nw0.y;
            *reinterpret_cast<float2*>(df0 + i0) = make_float2(vx, vy);
            float a0 = fmaxf(fabsf(vx), fabsf(vy));
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) a0 = fmaxf(a0, nc_shfl_xor(a0, o));
            const float sc0 = (a0 > 0.0f) ? (127.0f / a0) : 0.0f;
            dq0[i0]     = (int8_t) __float2int_rn(vx * sc0);
            dq0[i0 + 1] = (int8_t) __float2int_rn(vy * sc0);
            if ((lane & 15) == 0) dd0[b] = a0 * (1.0f / 127.0f);
        }
        if (PAIR) {
            const float2 nw1 = *reinterpret_cast<const float2*>(norm1 + i0);
            const float vx = rv1[k].x * inv.y * nw1.x;
            const float vy = rv1[k].y * inv.y * nw1.y;
            *reinterpret_cast<float2*>(df1 + i0) = make_float2(vx, vy);
            float a1 = fmaxf(fabsf(vx), fabsf(vy));
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) a1 = fmaxf(a1, nc_shfl_xor(a1, o));
            const float sc1 = (a1 > 0.0f) ? (127.0f / a1) : 0.0f;
            dq1[i0]     = (int8_t) __float2int_rn(vx * sc1);
            dq1[i0 + 1] = (int8_t) __float2int_rn(vy * sc1);
            if ((lane & 15) == 0) dd1[b] = a1 * (1.0f / 127.0f);
        }
    }
}

// B-Block Parallel FP32 P2P Push AllReduce for MoE batch B=2..8 (Block=512, uint64_t 8B system loads)
template <int N_PARTS = 0>
static __global__ void k_p2p_allreduce_f32_moe_latent_q8_batch_bblk(
    float*          __restrict__ upd,         // [B_VAL, MOE_UPD_STRIDE]
    const float*    __restrict__ routed_norm, // [MOE_LATENT]
    float eps,
    int8_t*         __restrict__ lat_xq,      // [B_VAL, MOE_LATENT]
    float*          __restrict__ lat_xd,      // [B_VAL, EXP_UP_NB]
    int card,
    float*          __restrict__ my_buf,
    float*          __restrict__ peer_buf,
    uint64_t*       __restrict__ my_fl,
    uint64_t*       __restrict__ peer_fl,
    int slot_stride,
    int fl_stride,
    const uint64_t* __restrict__ d_seq,
    int call_id,
    uint32_t*       __restrict__ d_err,
    float*          __restrict__ part_dn = nullptr,   // optional [B_VAL * TOPK, MOE_LATENT]
    const CpuMoeMailbox* __restrict__ mb = nullptr,   // optional: the experts that the CPU still computes for part_dn
    const uint64_t* __restrict__ d_cpu_seq = nullptr,
    const int32_t*  __restrict__ d_last_n_miss = nullptr) {
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const int t    = blockIdx.x;
    if constexpr (N_PARTS > 0) {
        if (mb) nc_cpu_moe_collect(mb, d_cpu_seq, d_last_n_miss, part_dn, t * N_PARTS, (t + 1) * N_PARTS, d_err);
        __syncthreads();
        if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    constexpr int STRIDE = N + MOE_LATENT;
    float* p_dst = peer_buf + slot * (size_t) slot_stride + (size_t) t * STRIDE;
    const float* m_src = my_buf + slot * (size_t) slot_stride + (size_t) t * STRIDE;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + t;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + t;

    __shared__ float s_lvm[MOE_LATENT];

    float* u_tok = upd + (size_t) t * STRIDE;
    nc_sys_store_f4_rlx(p_dst + (tid << 2), *reinterpret_cast<const float4*>(u_tok + (tid << 2)));
    if (tid < 256) nc_sys_store_f4_rlx(p_dst + ((512 + tid) << 2), *reinterpret_cast<const float4*>(u_tok + ((512 + tid) << 2)));
    float2 lv_m = make_float2(0.0f, 0.0f);
    if constexpr (N_PARTS > 0) {
        if (tid < (MOE_LATENT >> 1)) {
            const float* pd = part_dn + (size_t) (t * N_PARTS) * MOE_LATENT + tid * 2;
            #pragma unroll
            for (int p = 0; p < N_PARTS; ++p) {
                const float2 pv = *reinterpret_cast<const float2*>(pd + (size_t) p * MOE_LATENT);
                lv_m.x += pv.x;
                lv_m.y += pv.y;
            }
            *reinterpret_cast<float2*>(s_lvm + tid * 2) = lv_m;
        }
        __syncthreads();
        if (tid < (MOE_LATENT >> 2)) {
            nc_sys_store_f4_rlx(p_dst + N + (tid << 2), *reinterpret_cast<const float4*>(s_lvm + (tid << 2)));
        }
    } else {
        if (tid < (MOE_LATENT >> 2)) {
            nc_sys_store_f4_rlx(p_dst + N + (tid << 2), *reinterpret_cast<const float4*>(u_tok + N + (tid << 2)));
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    __shared__ float s_ss[12];
    __shared__ float s_inv;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i0 = (k * 16 + warp) * 64 + lane * 2;
        const float2 lv = *reinterpret_cast<const float2*>(u_tok + i0);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const uint64_t rbits = __hip_atomic_load(reinterpret_cast<const uint64_t*>(m_src + i0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const uint64_t rbits = *reinterpret_cast<const volatile uint64_t*>(m_src + i0);
#endif
        float2 rp;
        __builtin_memcpy(&rp, &rbits, 8);
        *reinterpret_cast<float2*>(u_tok + i0) = make_float2(
            (card == 0) ? (lv.x + rp.x) : (rp.x + lv.x),
            (card == 0) ? (lv.y + rp.y) : (rp.y + lv.y));
    }
    float2 val_m = make_float2(0.0f, 0.0f);
    if (tid < (MOE_LATENT >> 1)) {
        const int m0 = tid * 2;
        const float2 lv = (N_PARTS > 0) ? lv_m : *reinterpret_cast<const float2*>(u_tok + N + m0);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const uint64_t rbits = __hip_atomic_load(reinterpret_cast<const uint64_t*>(m_src + N + m0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const uint64_t rbits = *reinterpret_cast<const volatile uint64_t*>(m_src + N + m0);
#endif
        float2 rp;
        __builtin_memcpy(&rp, &rbits, 8);
        val_m = make_float2(
            (card == 0) ? (lv.x + rp.x) : (rp.x + lv.x),
            (card == 0) ? (lv.y + rp.y) : (rp.y + lv.y));
        const float ws = nc_warp_sum(val_m.x * val_m.x + val_m.y * val_m.y);
        if (lane == 0) s_ss[warp] = ws;
    }
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 12; ++w) ss += s_ss[w];
        s_inv = rsqrtf(ss / (float) MOE_LATENT + eps);
    }
    __syncthreads();
    if (tid < (MOE_LATENT >> 1)) {
        const int m0 = tid * 2;
        const int b  = warp * 2 + (lane >> 4);
        const float2 rn = *reinterpret_cast<const float2*>(routed_norm + m0);
        const float qx = val_m.x * s_inv * rn.x;
        const float qy = val_m.y * s_inv * rn.y;
        float amax = fmaxf(fabsf(qx), fabsf(qy));
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        const float sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        lat_xq[(size_t) t * MOE_LATENT + m0]     = (int8_t) __float2int_rn(qx * sc);
        lat_xq[(size_t) t * MOE_LATENT + m0 + 1] = (int8_t) __float2int_rn(qy * sc);
        if ((lane & 15) == 0) lat_xd[(size_t) t * EXP_UP_NB + b] = amax * (1.0f / 127.0f);
    }
}

static __device__ __forceinline__ float nc_clamp_f16(float v) {
    // Saturate finite FP32 values to max finite IEEE-754 binary16 (+/-65504)
    // so outlier partials cannot overflow to +/-Inf and yield (+Inf)+(-Inf)=NaN.
    if (v > 65504.0f) return 65504.0f;
    if (v < -65504.0f) return -65504.0f;
    return v;
}

static __device__ __forceinline__ float4 nc_round_f16(const float4& v) {
    const float2 a = __half22float2(__floats2half2_rn(nc_clamp_f16(v.x), nc_clamp_f16(v.y)));
    const float2 b = __half22float2(__floats2half2_rn(nc_clamp_f16(v.z), nc_clamp_f16(v.w)));
    return make_float4(a.x, a.y, b.x, b.y);
}

// Packed __half2 P2P Push AllReduce (Prefill B >= 8: halves PCIe payload, 8B system-scope writes)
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int bx    = blockIdx.x;
    const int nb    = gridDim.x;

    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + bx;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + bx;

    if ((count & 7) == 0) {
        const int n8    = count >> 3;
        const int chunk = (n8 + nb - 1) / nb;
        const int e0    = bx * chunk;
        const int e1    = (e0 + chunk < n8) ? (e0 + chunk) : n8;

        uint4* p_dst4 = reinterpret_cast<uint4*>(peer_buf + slot * (size_t) slot_stride);
        const uint64_t* m_src64 = reinterpret_cast<const uint64_t*>(my_buf + slot * (size_t) slot_stride);
        float4* x4 = reinterpret_cast<float4*>(x);

        for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
            const float4 va = x4[e * 2 + 0];
            const float4 vb = x4[e * 2 + 1];
            const __half2 h0 = __floats2half2_rn(nc_clamp_f16(va.x), nc_clamp_f16(va.y));
            const __half2 h1 = __floats2half2_rn(nc_clamp_f16(va.z), nc_clamp_f16(va.w));
            const __half2 h2 = __floats2half2_rn(nc_clamp_f16(vb.x), nc_clamp_f16(vb.y));
            const __half2 h3 = __floats2half2_rn(nc_clamp_f16(vb.z), nc_clamp_f16(vb.w));
            uint4 pkt;
            __builtin_memcpy(&pkt.x, &h0, 4);
            __builtin_memcpy(&pkt.y, &h1, 4);
            __builtin_memcpy(&pkt.z, &h2, 4);
            __builtin_memcpy(&pkt.w, &h3, 4);
            nc_sys_store_u4_rlx(p_dst4 + e, pkt);
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            __threadfence_system();
            nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            const long long t0 = wall_clock64();
            while (nc_sys_load_u64(m_flag) != tag) {
                if (wall_clock64() - t0 > 1000000000LL) {
                    atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
                    break;
                }
            }
#endif
        }
        __syncthreads();
        if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

        for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            const uint64_t rlo = __hip_atomic_load(m_src64 + e * 2 + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint64_t rhi = __hip_atomic_load(m_src64 + e * 2 + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            const uint64_t rlo = *reinterpret_cast<const volatile uint64_t*>(m_src64 + e * 2 + 0);
            const uint64_t rhi = *reinterpret_cast<const volatile uint64_t*>(m_src64 + e * 2 + 1);
#endif
            __half2 rh0, rh1, rh2, rh3;
            __builtin_memcpy(&rh0, reinterpret_cast<const uint32_t*>(&rlo) + 0, 4);
            __builtin_memcpy(&rh1, reinterpret_cast<const uint32_t*>(&rlo) + 1, 4);
            __builtin_memcpy(&rh2, reinterpret_cast<const uint32_t*>(&rhi) + 0, 4);
            __builtin_memcpy(&rh3, reinterpret_cast<const uint32_t*>(&rhi) + 1, 4);
            const float2 vp0 = __half22float2(rh0);
            const float2 vp1 = __half22float2(rh1);
            const float2 vp2 = __half22float2(rh2);
            const float2 vp3 = __half22float2(rh3);
            // Both cards add the two rounded halves, so they get the same sum. With the own half unrounded they drift apart
            // and pick different experts.
            const float4 vs0 = nc_round_f16(x4[e * 2 + 0]);
            const float4 vs1 = nc_round_f16(x4[e * 2 + 1]);
            x4[e * 2 + 0] = (card == 0)
                ? make_float4(vs0.x + vp0.x, vs0.y + vp0.y, vs0.z + vp1.x, vs0.w + vp1.y)
                : make_float4(vp0.x + vs0.x, vp0.y + vs0.y, vp1.x + vs0.z, vp1.y + vs0.w);
            x4[e * 2 + 1] = (card == 0)
                ? make_float4(vs1.x + vp2.x, vs1.y + vp2.y, vs1.z + vp3.x, vs1.w + vp3.y)
                : make_float4(vp2.x + vs1.x, vp2.y + vs1.y, vp3.x + vs1.z, vp3.y + vs1.w);
        }
        return;
    }

    const int n2    = count >> 1;
    const int chunk = (n2 + nb - 1) / nb;
    const int e0    = bx * chunk;
    const int e1    = (e0 + chunk < n2) ? (e0 + chunk) : n2;

    uint32_t* p_dst = reinterpret_cast<uint32_t*>(peer_buf + slot * (size_t) slot_stride);
    const uint32_t* m_src = reinterpret_cast<const uint32_t*>(my_buf + slot * (size_t) slot_stride);

    float2* x2 = reinterpret_cast<float2*>(x);
    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x) {
        const float2 v = x2[e];
        const __half2 h = __floats2half2_rn(nc_clamp_f16(v.x), nc_clamp_f16(v.y));
        uint32_t bits;
        __builtin_memcpy(&bits, &h, 4);
        nc_sys_store_u32_rlx(p_dst + e, bits);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
        const float2 vs = __half22float2(__floats2half2_rn(nc_clamp_f16(x2[e].x), nc_clamp_f16(x2[e].y)));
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
            const float other = nc_shfl_xor(amax, o);
            if (other > amax) amax = other;
        }
        const float dq    = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_xq[i] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) out_xd[b] = dq;
    }
}

// Split-Q8 Batched KV + Indexer K store: Grid = B, Block = 256 (8 warps = 8 32-elem Q8 blocks)
static __global__ void k_mqa_store_kv_q8_batch(
    const float* __restrict__ k_cur,     // [B, HD]
    const float* __restrict__ v_cur,     // [B, HD]
    const float* __restrict__ k_idx_cur, // [B, IDX_DIM]
    int8_t*      __restrict__ k_q,       // [max_ctx, HD]
    uint16_t*    __restrict__ k_d,       // [max_ctx, HD/32]
    int8_t*      __restrict__ v_q,       // [max_ctx, HD]
    uint16_t*    __restrict__ v_d,       // [max_ctx, HD/32]
    int8_t*      __restrict__ ki_q,      // [max_ctx, IDX_DIM]
    uint16_t*    __restrict__ ki_d,      // [max_ctx, IDX_DIM/32]
    int pos0) {
    const int t    = blockIdx.x;
    const int i    = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;
    const int pos  = pos0 + t;

    uint16_t kd16 = 0, vd16 = 0;
    const int8_t kq = nc_warp_quant_q8(k_cur[(size_t) t * HD + i], lane, kd16);
    const int8_t vq = nc_warp_quant_q8(v_cur[(size_t) t * HD + i], lane, vd16);
    k_q[(size_t) pos * HD + i] = kq;
    v_q[(size_t) pos * HD + i] = vq;
    if (lane == 0) {
        k_d[(size_t) pos * (HD / 32) + warp] = kd16;
        v_d[(size_t) pos * (HD / 32) + warp] = vd16;
    }

    if (i < IDX_DIM) {
        uint16_t kid16 = 0;
        const int8_t kiq = nc_warp_quant_q8(k_idx_cur[(size_t) t * IDX_DIM + i], lane, kid16);
        ki_q[(size_t) pos * IDX_DIM + i] = kiq;
        if (lane == 0) ki_d[(size_t) pos * (IDX_DIM / 32) + warp] = kid16;
    }
}

// Split-Q8 Fused idx_k LayerNorm + KV + K_idx store for B=1 short_ctx Decode: Grid = 1, Block = 256
static __global__ void k_mqa_ln_store_kv_q8_decode(
    const float*   __restrict__ k_cur,
    const float*   __restrict__ v_cur,
    const float*   __restrict__ idx_k_raw,
    const float*   __restrict__ ln_w,
    const float*   __restrict__ ln_b,
    float ln_eps,
    int8_t*        __restrict__ k_q,
    uint16_t*      __restrict__ k_d,
    int8_t*        __restrict__ v_q,
    uint16_t*      __restrict__ v_d,
    int8_t*        __restrict__ ki_q,
    uint16_t*      __restrict__ ki_d,
    const int32_t* __restrict__ d_pos) {
    const int i    = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;
    const int pos  = *d_pos;

    uint16_t kd16 = 0, vd16 = 0;
    const int8_t kqv = nc_warp_quant_q8(k_cur[i], lane, kd16);
    const int8_t vqv = nc_warp_quant_q8(v_cur[i], lane, vd16);
    k_q[(size_t) pos * HD + i] = kqv;
    v_q[(size_t) pos * HD + i] = vqv;
    if (lane == 0) {
        k_d[(size_t) pos * (HD / 32) + warp] = kd16;
        v_d[(size_t) pos * (HD / 32) + warp] = vd16;
    }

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
        uint16_t kid16 = 0;
        const int8_t kiqv = nc_warp_quant_q8(d * inv * ln_w[i] + ln_b[i], lane, kid16);
        ki_q[(size_t) pos * IDX_DIM + i] = kiqv;
        if (lane == 0) ki_d[(size_t) pos * (IDX_DIM / 32) + warp] = kid16;
    }
}

// Co-launched long_ctx Split-Q8 KV+K_idx LN store + hist zeroing (bx==0) & idx_q LayerNorm+Q8_1 (bx==1): Grid = 2, Block = 512
static __global__ void k_mqa_ln_store_kv_q8_and_idx_q_ln_q8_decode(
    const float*   __restrict__ k_cur,
    const float*   __restrict__ v_cur,
    const float*   __restrict__ idx_k_raw,
    const float*   __restrict__ ik_ln_w,
    const float*   __restrict__ ik_ln_b,
    int8_t*        __restrict__ k_q,
    uint16_t*      __restrict__ k_d,
    int8_t*        __restrict__ v_q,
    uint16_t*      __restrict__ v_d,
    int8_t*        __restrict__ ki_q,
    uint16_t*      __restrict__ ki_d,
    const int32_t* __restrict__ d_pos,
    const float*   __restrict__ x,
    const float*   __restrict__ iq_ln_w,
    const float*   __restrict__ iq_ln_b,
    float ln_eps,
    int8_t*        __restrict__ out_xq,
    float*         __restrict__ out_xd,
    uint32_t*      __restrict__ idx_hist = nullptr,
    uint32_t*      __restrict__ idx_meta = nullptr) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == 0) {
        const int pos = *d_pos;
        if (tid < HD) {
            uint16_t kd16 = 0, vd16 = 0;
            const int8_t kqv = nc_warp_quant_q8(k_cur[tid], lane, kd16);
            const int8_t vqv = nc_warp_quant_q8(v_cur[tid], lane, vd16);
            k_q[(size_t) pos * HD + tid] = kqv;
            v_q[(size_t) pos * HD + tid] = vqv;
            if (lane == 0) {
                k_d[(size_t) pos * (HD / 32) + warp] = kd16;
                v_d[(size_t) pos * (HD / 32) + warp] = vd16;
            }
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
            uint16_t kid16 = 0;
            const int8_t kiqv = nc_warp_quant_q8(d * inv * ik_ln_w[tid] + ik_ln_b[tid], lane, kid16);
            ki_q[(size_t) pos * IDX_DIM + tid] = kiqv;
            if (lane == 0) ki_d[(size_t) pos * (IDX_DIM / 32) + warp] = kid16;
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
            const float other = nc_shfl_xor(amax, o);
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
        const uint32_t rem = s_krem;
        __syncthreads();
        if (tid < 256) {
            const uint32_t cum      = val + s_warp_off[w];
            const uint32_t prev_cum = cum - b_cnt;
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

// 256K Decode Step 1 (Split-Q8): Q8_1 dp4a + 16B int4 8-lane (4 KV tokens/warp) Indexer scores + 2048-bin histogram
static __global__ void k_indexer_scores_and_hist_q8_decode(
    const float*    __restrict__ q_idx,   // [IDX_HEADS=4, IDX_DIM=128]
    const float*    __restrict__ w_idx,   // [IDX_HEADS=4]
    const int8_t*   __restrict__ ki_q,    // [max_ctx, IDX_DIM=128]
    const uint16_t* __restrict__ ki_d,    // [max_ctx, IDX_DIM/32=4]
    float*          __restrict__ scores,  // [max_ctx]
    const int32_t*  __restrict__ d_pos,
    uint32_t*       __restrict__ idx_hist) {
    const int n_kv   = *d_pos + 1;
    const int blk_s0 = blockIdx.x * 16;
    if (blk_s0 >= n_kv) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_h[IDX_HIST_BINS];
    __shared__ int4     s_qq[IDX_HEADS][8];
    __shared__ float    s_qd[IDX_HEADS][4];
    __shared__ float    s_w[IDX_HEADS];
    #pragma unroll
    for (int b = tid; b < IDX_HIST_BINS; b += 128) s_h[b] = 0u;
    if (tid < IDX_HEADS) s_w[tid] = w_idx[tid];
    #pragma unroll
    for (int blk = warp; blk < IDX_HEADS * 4; blk += 4) {
        const int h = blk >> 2;
        const int b = blk & 3;
        const int col = b * 32 + lane;
        const float v = __ldg(q_idx + (size_t) h * IDX_DIM + col);
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<int8_t*>(&s_qq[h][0])[col] = (int8_t) __float2int_rn(v * inv_d);
        if (lane == 0) s_qd[h][b] = amax * (1.0f / 127.0f);
    }
    __syncthreads();

    const int sub  = lane & 7;
    const int tw   = lane >> 3;
    const int s0   = blk_s0 + warp * 4 + tw;
    const int step = gridDim.x * 16;

    int4  qv[IDX_HEADS];
    float qd[IDX_HEADS];
    float wi[IDX_HEADS];
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        qv[h] = s_qq[h][sub];
        qd[h] = s_qd[h][sub >> 1];
        wi[h] = s_w[h];
    }

    for (int s = s0; s < n_kv; s += step) {
        const int4  kv = __ldg(reinterpret_cast<const int4*>(ki_q + (size_t) s * IDX_DIM + sub * 16));
        const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + (sub >> 1)));
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            int ip = nc_dp4a(qv[h].x, kv.x, 0);
            ip = nc_dp4a(qv[h].y, kv.y, ip);
            ip = nc_dp4a(qv[h].z, kv.z, ip);
            ip = nc_dp4a(qv[h].w, kv.w, ip);
            float dot = (qd[h] * kd) * (float) ip;
            dot += nc_shfl_xor(dot, 4);
            dot += nc_shfl_xor(dot, 2);
            dot += nc_shfl_xor(dot, 1);
            total += wi[h] * ((dot > 0.0f) ? dot : 0.0f);
        }
        if (sub == 0) {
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
        if (lane == 31 && wt < (uint32_t) IDX_TOP_K) {
            idx_meta[0] = 0u;
            idx_meta[1] = 0u;
            idx_meta[2] = 0u;
            idx_meta[3] = 1u;
        }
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
        const uint32_t rem = s_krem;
        __syncthreads();
        if (tid < 256) {
            const uint32_t cum      = val + s_warp_off[w];
            const uint32_t prev_cum = cum - b_cnt;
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

// Verify Batch (B=2..8, graph-invariant d_pos) MQA KV + K_idx store & optional idx_q LayerNorm+Q8_1 + hist zero
// Grid: B_VAL, Block: 512
template <bool LONG_CTX>
static __global__ void k_mqa_ln_store_kv_q8_batch_dpos(
    const float*   __restrict__ k_cur,      // [B, HD]
    const float*   __restrict__ v_cur,      // [B, HD]
    const float*   __restrict__ idx_k_raw,  // [B, IDX_DIM]
    const float*   __restrict__ ik_ln_w,
    const float*   __restrict__ ik_ln_b,
    int8_t*        __restrict__ k_q,
    uint16_t*      __restrict__ k_d,
    int8_t*        __restrict__ v_q,
    uint16_t*      __restrict__ v_d,
    int8_t*        __restrict__ ki_q,
    uint16_t*      __restrict__ ki_d,
    const int32_t* __restrict__ d_pos,
    const float*   __restrict__ x,          // [B, N]
    const float*   __restrict__ iq_ln_w,
    const float*   __restrict__ iq_ln_b,
    float ln_eps,
    int8_t*        __restrict__ out_xq,     // [B, N]
    float*         __restrict__ out_xd,     // [B, N / 32]
    uint32_t*      __restrict__ v_idx_hist, // [B, IDX_VERIFY_HIST_BINS]
    uint32_t*      __restrict__ v_idx_meta) { // [B, 4]
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos  = *d_pos + t;

    if (tid < HD) {
        uint16_t kd16 = 0, vd16 = 0;
        const int8_t kqv = nc_warp_quant_q8(k_cur[(size_t) t * HD + tid], lane, kd16);
        const int8_t vqv = nc_warp_quant_q8(v_cur[(size_t) t * HD + tid], lane, vd16);
        k_q[(size_t) pos * HD + tid] = kqv;
        v_q[(size_t) pos * HD + tid] = vqv;
        if (lane == 0) {
            k_d[(size_t) pos * (HD / 32) + warp] = kd16;
            v_d[(size_t) pos * (HD / 32) + warp] = vd16;
        }
    }
    if (LONG_CTX) {
        if (v_idx_hist) {
            uint32_t* hb = v_idx_hist + (size_t) t * IDX_VERIFY_HIST_BINS;
            for (int b = tid; b < IDX_VERIFY_HIST_BINS; b += 512) hb[b] = 0u;
        }
        if (v_idx_meta && tid < 4) v_idx_meta[(size_t) t * 4 + tid] = 0u;
    }

    const float xv = (tid < IDX_DIM) ? idx_k_raw[(size_t) t * IDX_DIM + tid] : 0.0f;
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
        uint16_t kid16 = 0;
        const int8_t kiqv = nc_warp_quant_q8(d * inv * ik_ln_w[tid] + ik_ln_b[tid], lane, kid16);
        ki_q[(size_t) pos * IDX_DIM + tid] = kiqv;
        if (lane == 0) ki_d[(size_t) pos * (IDX_DIM / 32) + warp] = kid16;
    }

    if (LONG_CTX && x && out_xq && out_xd) {
        const float* xt = x + (size_t) t * N;
        int8_t* xqt = out_xq + (size_t) t * N;
        float*  xdt = out_xd + (size_t) t * (N >> 5);
        float rv[6];
        float s = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 6; ++bi) {
            const int i = (warp + bi * 16) * 32 + lane;
            const float v = xt[i];
            rv[bi] = v;
            s += v;
        }
        const float mean = nc_block_sum_512(s) / (float) N;
        float sv = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 6; ++bi) {
            const float dv = rv[bi] - mean;
            rv[bi] = dv;
            sv += dv * dv;
        }
        const float inv = rsqrtf(nc_block_sum_512(sv) / (float) N + ln_eps);
        #pragma unroll
        for (int bi = 0; bi < 6; ++bi) {
            const int b = warp + bi * 16;
            const int i = b * 32 + lane;
            const float val = rv[bi] * inv * iq_ln_w[i] + iq_ln_b[i];
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
            xqt[i] = (int8_t) __float2int_rn(val * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
            if (lane == 0) xdt[b] = amax * (1.0f / 127.0f);
        }
    }
}

// Verify Batch Lightning Indexer Step 1: reads K_idx ONCE across B_VAL tokens + builds per-token 1024-bin hist
// Grid = 256, Block = 256 (8 warps/block -> 2x fewer global histogram flushes; register q/w for B_VAL<=4)
template <int B_VAL>
static __global__ void k_indexer_scores_and_hist_q8_batch(
    const float*    __restrict__ q_idx,      // [B_VAL, IDX_HEADS=4, IDX_DIM=128]
    const float*    __restrict__ w_idx,      // [B_VAL, IDX_HEADS=4]
    const int8_t*   __restrict__ ki_q,       // [max_ctx, IDX_DIM=128]
    const uint16_t* __restrict__ ki_d,       // [max_ctx, 4]
    float*          __restrict__ scores_all, // [B_VAL, max_ctx]
    int max_ctx,
    const int32_t*  __restrict__ d_pos,
    uint32_t*       __restrict__ v_idx_hist) { // [B_VAL, IDX_VERIFY_HIST_BINS]
    const int pos0    = *d_pos;
    const int max_nkv = pos0 + B_VAL;
    const int blk_s0  = blockIdx.x * 32;
    if (blk_s0 >= max_nkv) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_h[B_VAL][IDX_VERIFY_HIST_BINS];
    __shared__ int4     s_qq[B_VAL][IDX_HEADS][8];
    __shared__ float    s_qd[B_VAL][IDX_HEADS][4];
    __shared__ float    s_w[B_VAL][IDX_HEADS];
    for (int i = tid; i < B_VAL * IDX_VERIFY_HIST_BINS; i += 256) {
        (&s_h[0][0])[i] = 0u;
    }
    for (int i = tid; i < B_VAL * IDX_HEADS; i += 256) {
        (&s_w[0][0])[i] = __ldg(w_idx + i);
    }
    for (int blk = warp; blk < B_VAL * IDX_HEADS * 4; blk += 8) {
        const int t = blk >> 4;
        const int h = (blk >> 2) & 3;
        const int b = blk & 3;
        const int col = b * 32 + lane;
        const float v = __ldg(q_idx + ((size_t) t * IDX_HEADS + h) * IDX_DIM + col);
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<int8_t*>(&s_qq[t][h][0])[col] = (int8_t) __float2int_rn(v * inv_d);
        if (lane == 0) s_qd[t][h][b] = amax * (1.0f / 127.0f);
    }
    __syncthreads();

    const int sub  = lane & 7;
    const int tw   = lane >> 3;
    const int s0   = blk_s0 + warp * 4 + tw;
    const int step = gridDim.x * 32;

    if constexpr (B_VAL <= 4) {
        int4  qv[B_VAL][IDX_HEADS];
        float qd[B_VAL][IDX_HEADS];
        float wv[B_VAL][IDX_HEADS];
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            #pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                qv[t][h] = s_qq[t][h][sub];
                qd[t][h] = s_qd[t][h][sub >> 1];
                wv[t][h] = s_w[t][h];
            }
        }
        for (int s = s0; s < max_nkv; s += step) {
            const int4  kv = __ldg(reinterpret_cast<const int4*>(ki_q + (size_t) s * IDX_DIM + sub * 16));
            const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + (sub >> 1)));
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) {
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const int4 qf = qv[t][h];
                    int ip = nc_dp4a(qf.x, kv.x, 0);
                    ip = nc_dp4a(qf.y, kv.y, ip);
                    ip = nc_dp4a(qf.z, kv.z, ip);
                    ip = nc_dp4a(qf.w, kv.w, ip);
                    float dot = (qd[t][h] * kd) * (float) ip;
                    dot += nc_shfl_xor(dot, 4);
                    dot += nc_shfl_xor(dot, 2);
                    dot += nc_shfl_xor(dot, 1);
                    total += wv[t][h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                if (sub == 0 && s <= pos0 + t) {
                    scores_all[(size_t) t * max_ctx + s] = total;
                    atomicAdd(&s_h[t][nc_float_to_ord_u32(total) >> 22], 1u);
                }
            }
        }
    } else {
        for (int s = s0; s < max_nkv; s += step) {
            const int4  kv = __ldg(reinterpret_cast<const int4*>(ki_q + (size_t) s * IDX_DIM + sub * 16));
            const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + (sub >> 1)));
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) {
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const int4  qf = s_qq[t][h][sub];
                    const float qd = s_qd[t][h][sub >> 1];
                    const float wi = s_w[t][h];
                    int ip = nc_dp4a(qf.x, kv.x, 0);
                    ip = nc_dp4a(qf.y, kv.y, ip);
                    ip = nc_dp4a(qf.z, kv.z, ip);
                    ip = nc_dp4a(qf.w, kv.w, ip);
                    float dot = (qd * kd) * (float) ip;
                    dot += nc_shfl_xor(dot, 4);
                    dot += nc_shfl_xor(dot, 2);
                    dot += nc_shfl_xor(dot, 1);
                    total += wi * ((dot > 0.0f) ? dot : 0.0f);
                }
                if (sub == 0 && s <= pos0 + t) {
                    scores_all[(size_t) t * max_ctx + s] = total;
                    atomicAdd(&s_h[t][nc_float_to_ord_u32(total) >> 22], 1u);
                }
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < B_VAL; ++t) {
        uint32_t* gh = v_idx_hist + (size_t) t * IDX_VERIFY_HIST_BINS;
        for (int b = tid; b < IDX_VERIFY_HIST_BINS; b += 256) {
            const uint32_t c = s_h[t][b];
            if (c) atomicAdd(&gh[b], c);
        }
    }
}

// Verify Batch Step 2: Parallel 1024-bin reverse scan per token -> {T10, 0, 0, flag}
// Grid = B, Block = 512
static __global__ void k_indexer_hist_thresh_batch(
    const uint32_t* __restrict__ v_idx_hist, // [B, IDX_VERIFY_HIST_BINS]
    const int32_t*  __restrict__ d_pos,
    uint32_t*       __restrict__ v_idx_meta) { // [B, 4]
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_kv = *d_pos + t + 1;
    uint32_t* meta = v_idx_meta + (size_t) t * 4;
    if (n_kv <= IDX_TOP_K) {
        if (tid == 0) { meta[0] = 0u; meta[1] = 0u; meta[2] = 0u; meta[3] = 2u; }
        return;
    }

    const uint32_t* hist = v_idx_hist + (size_t) t * IDX_VERIFY_HIST_BINS;
    const int b0 = (IDX_VERIFY_HIST_BINS - 1) - tid * 2;
    const int b1 = b0 - 1;
    const uint32_t c0 = hist[b0];
    const uint32_t c1 = hist[b1];

    __shared__ uint32_t s_wtot[16];
    __shared__ uint32_t s_woff[16];
    uint32_t psum = c0 + c1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, psum, off);
        if (lane >= off) psum += up;
    }
    if (lane == 31) s_wtot[warp] = psum;
    __syncthreads();
    if (tid == 0) {
        uint32_t ex = 0u;
        #pragma unroll
        for (int k = 0; k < 16; ++k) { s_woff[k] = ex; ex += s_wtot[k]; }
        if (ex < (uint32_t) IDX_TOP_K) {
            meta[0] = 0u; meta[1] = 0u; meta[2] = 0u; meta[3] = 1u;
        }
    }
    __syncthreads();

    const uint32_t end_pair   = psum + s_woff[warp];
    const uint32_t start_pair = end_pair - (c0 + c1);
    const uint32_t mid_pair   = start_pair + c0;
    if (start_pair < (uint32_t) IDX_TOP_K && mid_pair >= (uint32_t) IDX_TOP_K) {
        meta[0] = (uint32_t) b0; meta[1] = 0u; meta[2] = 0u;
        meta[3] = (c0 > (uint32_t) IDX_CAND_CAP) ? 1u : 0u;
    } else if (mid_pair < (uint32_t) IDX_TOP_K && end_pair >= (uint32_t) IDX_TOP_K) {
        meta[0] = (uint32_t) b1; meta[1] = 0u; meta[2] = 0u;
        meta[3] = (c1 > (uint32_t) IDX_CAND_CAP) ? 1u : 0u;
    }
}

// Verify Batch Step 3: Multi-block warp-coalesced filter into out_topk[t] and cand[t]
// Grid = (64, B), Block = 256
static __global__ void k_indexer_filter_batch(
    const float*   __restrict__ scores_all,   // [B, max_ctx]
    int max_ctx,
    const int32_t* __restrict__ d_pos,
    uint32_t*      __restrict__ v_idx_meta,   // [B, 4]
    int32_t*       __restrict__ out_topk,     // [B, IDX_TOP_K]
    int32_t*       __restrict__ v_cand_i,     // [B, IDX_CAND_CAP]
    uint32_t*      __restrict__ v_cand_u) {   // [B, IDX_CAND_CAP]
    const int t = blockIdx.y;
    uint32_t* meta = v_idx_meta + (size_t) t * 4;
    const uint32_t flag = meta[3];
    if (flag == 1u) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int n_kv = *d_pos + t + 1;
    int32_t* dst = out_topk + (size_t) t * IDX_TOP_K;
    if (flag == 2u) {
        const int gtid = blockIdx.x * 256 + tid;
        const int gstride = gridDim.x * 256;
        for (int i = gtid; i < n_kv; i += gstride) dst[i] = i;
        return;
    }

    const float* sc = scores_all + (size_t) t * max_ctx;
    int32_t*  ci = v_cand_i + (size_t) t * IDX_CAND_CAP;
    uint32_t* cu = v_cand_u + (size_t) t * IDX_CAND_CAP;
    const uint32_t T10 = meta[0];
    for (int base = blockIdx.x * 1024; base < n_kv; base += gridDim.x * 1024) {
        const int i0 = base + tid * 4;
        float sv[4];
        if (i0 + 3 < n_kv) {
            const float4 v = *reinterpret_cast<const float4*>(sc + i0);
            sv[0] = v.x; sv[1] = v.y; sv[2] = v.z; sv[3] = v.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = i0 + k;
                sv[k] = (idx < n_kv) ? sc[idx] : 0.0f;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = i0 + k;
            const uint32_t u = (i < n_kv) ? nc_float_to_ord_u32(sv[k]) : 0u;
            const uint32_t b10 = u >> 22;
            const bool is_gt = (i < n_kv) && (b10 > T10);
            const bool is_eq = (i < n_kv) && (b10 == T10);

            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            if (m_gt) {
                uint32_t wb = 0u;
                if (lane == 0) wb = atomicAdd(&meta[1], (uint32_t) __popc(m_gt));
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_gt) {
                    const uint32_t p = wb + (uint32_t) __popc(m_gt & ((1u << lane) - 1u));
                    if (p < (uint32_t) IDX_TOP_K) dst[p] = i;
                }
            }
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            if (m_eq) {
                uint32_t wb = 0u;
                if (lane == 0) wb = atomicAdd(&meta[2], (uint32_t) __popc(m_eq));
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_eq) {
                    const uint32_t p = wb + (uint32_t) __popc(m_eq & ((1u << lane) - 1u));
                    if (p < (uint32_t) IDX_CAND_CAP) {
                        ci[p] = i; cu[p] = u;
                    } else {
                        atomicExch(&meta[3], 1u);
                    }
                }
            }
        }
    }
}

// Verify Batch Step 4: Radix finish per token on ==T10 candidates (or 4-pass full fallback)
// Grid = B, Block = 1024
static __global__ void k_indexer_finish_batch(
    const float*    __restrict__ scores_all,  // [B, max_ctx]
    int max_ctx,
    const int32_t*  __restrict__ d_pos,
    const uint32_t* __restrict__ v_idx_meta,  // [B, 4]
    const int32_t*  __restrict__ v_cand_i,    // [B, IDX_CAND_CAP]
    const uint32_t* __restrict__ v_cand_u,    // [B, IDX_CAND_CAP]
    int32_t*        __restrict__ out_topk,    // [B, IDX_TOP_K]
    const float*    __restrict__ page_ub = nullptr,  // two-stage: [B, max_pages]; pages below tau_lb have no scores
    const float*    __restrict__ tau_lb = nullptr,   // [B]
    int max_pages = 0) {
    const int t = blockIdx.x;
    const uint32_t* meta = v_idx_meta + (size_t) t * 4;
    const uint32_t flag = meta[3];
    if (flag == 2u) return;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int stripe = tid & 3;
    const bool fallback = (flag == 1u);
    const uint32_t n_gt = meta[1];
    const uint32_t n_eq = meta[2];
    int32_t* dst = out_topk + (size_t) t * IDX_TOP_K;
    const int32_t*  ci = v_cand_i + (size_t) t * IDX_CAND_CAP;
    const uint32_t* cu = v_cand_u + (size_t) t * IDX_CAND_CAP;

    if (!fallback) {
        if (n_gt >= (uint32_t) IDX_TOP_K) return;
        const uint32_t krem = (uint32_t) IDX_TOP_K - n_gt;
        if (n_eq <= krem) {
            for (uint32_t i = (uint32_t) tid; i < n_eq; i += 1024u) dst[n_gt + i] = ci[i];
            return;
        }
    }

    const float* sc = scores_all + (size_t) t * max_ctx;
    const int n_kv = *d_pos + t + 1;
    const int total_n = fallback ? n_kv : (int) n_eq;
    const int n_passes = fallback ? 4 : 3;
    auto scored = [&](int i) {
        return !fallback || !page_ub || page_ub[(size_t) t * max_pages + i / IDX_ENV_PAGE] >= tau_lb[t];
    };

    __shared__ uint32_t s_hist[4][256];
    __shared__ uint32_t s_warp_tot[8];
    __shared__ uint32_t s_warp_off[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_krem;
    __shared__ uint32_t s_wpos;

    if (tid == 0) {
        s_prefix = fallback ? 0u : (meta[0] << 22);
        s_krem   = fallback ? (uint32_t) IDX_TOP_K : ((uint32_t) IDX_TOP_K - n_gt);
        s_wpos   = fallback ? 0u : n_gt;
    }
    __syncthreads();

    uint32_t mask = fallback ? 0u : 0xFFC00000u;
    static constexpr int      SH_FULL[4] = {24, 16, 8, 0};
    static constexpr int      SH_SUB[3]  = {14, 6, 0};
    static constexpr uint32_t BM_FULL[4] = {0xFFu, 0xFFu, 0xFFu, 0xFFu};
    static constexpr uint32_t BM_SUB[3]  = {0xFFu, 0xFFu, 0x3Fu};
    static constexpr int      NB_SUB[3]  = {256, 256, 64};

    for (int pass = 0; pass < n_passes; ++pass) {
        const int      shift = fallback ? SH_FULL[pass] : SH_SUB[pass];
        const uint32_t bmask = fallback ? BM_FULL[pass] : BM_SUB[pass];
        const int      nb    = fallback ? 256 : NB_SUB[pass];
        s_hist[tid >> 8][tid & 255] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (int base = 0; base < total_n; base += 1024) {
            const int i = base + tid;
            const uint32_t u = (i < total_n) ? (fallback ? nc_float_to_ord_u32(sc[i]) : cu[i]) : 0u;
            const bool active = (i < total_n) && scored(i) && ((u & mask) == pref);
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
        if (tid < nb) {
            b_rev = (uint32_t) (nb - 1 - tid);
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
            for (int k = 0; k < 8; ++k) { s_warp_off[k] = ex; ex += s_warp_tot[k]; }
        }
        const uint32_t rem = s_krem;
        __syncthreads();
        if (tid < nb) {
            const uint32_t cum      = val + s_warp_off[w];
            const uint32_t prev_cum = cum - b_cnt;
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
        const uint32_t u = (i < total_n) ? (fallback ? nc_float_to_ord_u32(sc[i]) : cu[i]) : 0u;
        const bool match = (i < total_n) && scored(i) && (u > thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) dst[p] = fallback ? i : ci[i];
            }
        }
    }
    __syncthreads();
    for (int base = 0; base < total_n; base += 1024) {
        int stop = 0;
        if (lane == 0) stop = (*reinterpret_cast<const volatile uint32_t*>(&s_wpos) >= (uint32_t) IDX_TOP_K) ? 1 : 0;
        if (__shfl_sync(0xffffffffu, stop, 0)) break;
        const int i = base + tid;
        const uint32_t u = (i < total_n) ? (fallback ? nc_float_to_ord_u32(sc[i]) : cu[i]) : 0u;
        const bool match = (i < total_n) && scored(i) && (u == thresh);
        const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
        if (mask_w) {
            uint32_t wbase = 0u;
            if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (match) {
                const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                if (p < (uint32_t) IDX_TOP_K) dst[p] = fallback ? i : ci[i];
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

// Split-Q8 Batched causal Lightning Indexer fallback: Grid = (ceil(max_nkv / 4), B), Block = 128
static __global__ void k_indexer_scores_q8_batch(
    const float*    __restrict__ q_idx_all,
    const float*    __restrict__ w_idx_all,
    const int8_t*   __restrict__ ki_q,
    const uint16_t* __restrict__ ki_d,
    float*          __restrict__ scores_all,
    int pos0,
    int max_nkv) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s    = blockIdx.x * 4 + warp;
    const int t    = blockIdx.y;
    if (s >= max_nkv) return;
    if (s >= pos0 + t + 1) {
        if (lane == 0) scores_all[(size_t) t * max_nkv + s] = -INFINITY;
        return;
    }
    const int32_t pk = __ldg(reinterpret_cast<const int32_t*>(ki_q + (size_t) s * IDX_DIM + lane * 4));
    const float   kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + (lane >> 3)));
    const float   k0 = (float) (int8_t) (pk & 0xFF) * kd;
    const float   k1 = (float) (int8_t) ((pk >> 8) & 0xFF) * kd;
    const float   k2 = (float) (int8_t) ((pk >> 16) & 0xFF) * kd;
    const float   k3 = (float) (int8_t) (pk >> 24) * kd;

    const float* q_idx = q_idx_all + (size_t) t * (IDX_HEADS * IDX_DIM);
    const float* w_idx = w_idx_all + (size_t) t * IDX_HEADS;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(q_idx + (size_t) h * IDX_DIM + lane * 4);
        float dot = qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
        dot = nc_warp_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * w_idx[h];
    }
    if (lane == 0) scores_all[(size_t) t * max_nkv + s] = total;
}

// Split-Q8 RDNA3 Wave32 WMMA Batched causal Lightning Indexer scores (2x less K_idx cache DRAM traffic!)
static __global__ void __launch_bounds__(256) k_indexer_scores_wmma_q8_batch(
    const float*    __restrict__ q_idx_all,  // [sub, IDX_HEADS=4, IDX_DIM=128]
    const float*    __restrict__ w_idx_all,  // [sub, IDX_HEADS=4]
    const int8_t*   __restrict__ ki_q,       // [max_nkv, IDX_DIM=128]
    const uint16_t* __restrict__ ki_d,       // [max_nkv, IDX_DIM/32=4]
    float*          __restrict__ scores_all, // [sub, max_nkv]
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

    // Dequantize Split-Q8 K_idx [32, 128] into LDS sK ONCE per block
    {
        const int r = tid >> 3;  // 0..31 row
        const int q = tid & 7;   // 0..7 (16 int8s each -> 16*8 = 128 elems)
        nc_h8 vlo = {0, 0, 0, 0, 0, 0, 0, 0}, vhi = {0, 0, 0, 0, 0, 0, 0, 0};
        if (s0 + r < max_nkv) {
            const int4  qk = __ldg(reinterpret_cast<const int4*>(ki_q + (size_t) (s0 + r) * IDX_DIM + q * 16));
            const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) (s0 + r) * 4 + (q >> 1)));
            const int32_t ws[4] = {qk.x, qk.y, qk.z, qk.w};
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                vlo[w * 4 + 0] = (_Float16) ((float) (int8_t) (ws[w] & 0xFF) * kd);
                vlo[w * 4 + 1] = (_Float16) ((float) (int8_t) ((ws[w] >> 8) & 0xFF) * kd);
                vlo[w * 4 + 2] = (_Float16) ((float) (int8_t) ((ws[w] >> 16) & 0xFF) * kd);
                vlo[w * 4 + 3] = (_Float16) ((float) (int8_t) (ws[w] >> 24) * kd);
            }
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                vhi[w * 4 + 0] = (_Float16) ((float) (int8_t) (ws[2 + w] & 0xFF) * kd);
                vhi[w * 4 + 1] = (_Float16) ((float) (int8_t) ((ws[2 + w] >> 8) & 0xFF) * kd);
                vhi[w * 4 + 2] = (_Float16) ((float) (int8_t) ((ws[2 + w] >> 16) & 0xFF) * kd);
                vhi[w * 4 + 3] = (_Float16) ((float) (int8_t) (ws[2 + w] >> 24) * kd);
            }
        }
        *reinterpret_cast<uint4*>(&sK[r][q * 16 + 0]) = __builtin_bit_cast(uint4, vlo);
        *reinterpret_cast<uint4*>(&sK[r][q * 16 + 8]) = __builtin_bit_cast(uint4, vhi);
    }
    {
        const int m  = tid >> 2;
        const int hh = tid & 3;
        sW[m][hh] = (t0 + m < sub) ? w_idx_all[(size_t) (t0 + m) * IDX_HEADS + hh] : 0.0f;
    }

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    nc_f8 total = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_base   = tid >> 2;
    const int k_base   = (tid & 3) * 32;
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
    (void) q_idx_all; (void) w_idx_all; (void) ki_q; (void) ki_d; (void) scores_all;
    (void) pos0; (void) sub; (void) max_nkv;
#endif
}

// 2-Pass float4 10-bit Histogram + LDS Radix Top-2048 selector (exact fallback when c_eq > 3072)
// Grid = B, Block = 512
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
    __shared__ uint32_t s_h10[1024];
    __shared__ int32_t  s_ci[3072];
    __shared__ uint32_t s_cu[3072];
    __shared__ uint32_t s_wtot[16];
    __shared__ uint32_t s_woff[16];
    __shared__ uint32_t s_t10;
    __shared__ uint32_t s_ceq;
    __shared__ uint32_t s_cgt;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_krem;
    __shared__ uint32_t s_wpos;
    __shared__ uint32_t s_ncand;

    s_h10[tid]       = 0u;
    s_h10[tid + 512] = 0u;
    if (tid == 0) {
        s_wpos  = 0u;
        s_ncand = 0u;
        s_t10   = 0u;
        s_ceq   = 0u;
        s_cgt   = 0u;
    }
    __syncthreads();

    // Pass 1: Vectorized float4 10-bit top-level histogram
    const int n4 = n_kv >> 2;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    for (int q = tid; q < n4; q += 512) {
        const float4 fv = sc4[q];
        atomicAdd(&s_h10[nc_float_to_ord_u32(fv.x) >> 22], 1u);
        atomicAdd(&s_h10[nc_float_to_ord_u32(fv.y) >> 22], 1u);
        atomicAdd(&s_h10[nc_float_to_ord_u32(fv.z) >> 22], 1u);
        atomicAdd(&s_h10[nc_float_to_ord_u32(fv.w) >> 22], 1u);
    }
    for (int i = n4 * 4 + tid; i < n_kv; i += 512) {
        atomicAdd(&s_h10[nc_float_to_ord_u32(sc[i]) >> 22], 1u);
    }
    __syncthreads();

    // Reverse prefix sum over 1024 bins (2 bins per thread across 512 threads)
    {
        const int w  = tid >> 5;
        const int ln = tid & 31;
        const int b0 = 1023 - tid * 2;
        const int b1 = b0 - 1;
        const uint32_t c0 = s_h10[b0];
        const uint32_t c1 = s_h10[b1];
        uint32_t psum = c0 + c1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, psum, off);
            if (ln >= off) psum += up;
        }
        if (ln == 31) s_wtot[w] = psum;
        __syncthreads();
        if (tid == 0) {
            uint32_t ex = 0u;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                s_woff[k] = ex;
                ex += s_wtot[k];
            }
        }
        __syncthreads();
        const uint32_t end_pair   = psum + s_woff[w];
        const uint32_t start_pair = end_pair - (c0 + c1);
        const uint32_t mid_pair   = start_pair + c0;
        if (start_pair < (uint32_t) IDX_TOP_K && mid_pair >= (uint32_t) IDX_TOP_K) {
            s_t10 = (uint32_t) b0;
            s_cgt = start_pair;
            s_ceq = c0;
        } else if (mid_pair < (uint32_t) IDX_TOP_K && end_pair >= (uint32_t) IDX_TOP_K) {
            s_t10 = (uint32_t) b1;
            s_cgt = mid_pair;
            s_ceq = c1;
        }
    }
    __syncthreads();

    const uint32_t T10  = s_t10;
    const uint32_t c_gt = s_cgt;
    const uint32_t c_eq = s_ceq;

    if (c_eq <= 3072u) {
        // Pass 2: Single vectorized float4 gather (> T10 directly to dst, == T10 into LDS candidate buffer)
        auto emit_elem = [&](int i, float f, bool valid) {
            const uint32_t u   = valid ? nc_float_to_ord_u32(f) : 0u;
            const uint32_t b10 = u >> 22;
            const bool is_gt   = valid && (b10 > T10);
            const bool is_eq   = valid && (b10 == T10);
            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            if (m_gt) {
                uint32_t wb = 0u;
                if (lane == 0) wb = atomicAdd(&s_wpos, (uint32_t) __popc(m_gt));
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_gt) {
                    const uint32_t p = wb + (uint32_t) __popc(m_gt & ((1u << lane) - 1u));
                    if (p < (uint32_t) IDX_TOP_K) dst[p] = i;
                }
            }
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            if (m_eq) {
                uint32_t cb = 0u;
                if (lane == 0) cb = atomicAdd(&s_ncand, (uint32_t) __popc(m_eq));
                cb = __shfl_sync(0xffffffffu, cb, 0);
                if (is_eq) {
                    const uint32_t p = cb + (uint32_t) __popc(m_eq & ((1u << lane) - 1u));
                    if (p < 3072u) {
                        s_ci[p] = i;
                        s_cu[p] = u;
                    }
                }
            }
        };

        const int q_lim = (n4 + 511) & ~511;
        for (int q = tid; q < q_lim; q += 512) {
            const bool v = (q < n4);
            const float4 fv = v ? sc4[q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int base_i = q * 4;
            emit_elem(base_i + 0, fv.x, v);
            emit_elem(base_i + 1, fv.y, v);
            emit_elem(base_i + 2, fv.z, v);
            emit_elem(base_i + 3, fv.w, v);
        }
        const int tail_n = n_kv - n4 * 4;
        if (tail_n > 0) {
            const int i = n4 * 4 + tid;
            const bool v = (i < n_kv);
            emit_elem(i, v ? sc[i] : 0.0f, v);
        }
        if (tid == 0) {
            s_prefix = (T10 << 22);
            s_krem   = (uint32_t) IDX_TOP_K - c_gt;
        }
        __syncthreads();

        const int total_n = (int) s_ncand;
        uint32_t mask = (0x3FFu << 22);
        uint32_t (*s_hist)[256] = reinterpret_cast<uint32_t (*)[256]>(s_h10);
        constexpr int shifts[3] = {14, 6, 0};
        constexpr int nbins[3]  = {256, 256, 64};

        for (int pass = 0; pass < 3; ++pass) {
            const int shift = shifts[pass];
            const int nb    = nbins[pass];
            const uint32_t bmask = (uint32_t) (nb - 1);
            s_hist[tid >> 8][tid & 255]       = 0u;
            s_hist[(tid >> 8) + 2][tid & 255] = 0u;
            __syncthreads();

            const uint32_t pref = s_prefix;
            for (int base = 0; base < total_n; base += 512) {
                const int i = base + tid;
                const uint32_t u = (i < total_n) ? s_cu[i] : 0u;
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
            if (tid < nb) {
                b_rev = (uint32_t) (nb - 1 - tid);
                b_cnt = s_hist[0][b_rev] + s_hist[1][b_rev] + s_hist[2][b_rev] + s_hist[3][b_rev];
                val   = b_cnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t up = __shfl_up_sync(0xffffffffu, val, off);
                    if (ln >= off) val += up;
                }
                if (ln == 31) s_wtot[w] = val;
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t ex = 0u;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s_woff[k] = ex;
                    ex += s_wtot[k];
                }
            }
            const uint32_t rem = s_krem;
            __syncthreads();
            if (tid < nb) {
                const uint32_t cum      = val + s_woff[w];
                const uint32_t prev_cum = cum - b_cnt;
                if (prev_cum < rem && cum >= rem) {
                    s_prefix = pref | (b_rev << shift);
                    s_krem   = rem - prev_cum;
                }
            }
            __syncthreads();
            mask |= (bmask << shift);
        }

        const uint32_t thresh = s_prefix;
        for (int base = 0; base < total_n; base += 512) {
            const int i = base + tid;
            const bool match = (i < total_n) && (s_cu[i] > thresh);
            const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
            if (mask_w) {
                uint32_t wbase = 0u;
                if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (match) {
                    const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                    if (p < (uint32_t) IDX_TOP_K) dst[p] = s_ci[i];
                }
            }
        }
        __syncthreads();
        for (int base = 0; base < total_n; base += 512) {
            int stop = 0;
            if (lane == 0) stop = (*reinterpret_cast<const volatile uint32_t*>(&s_wpos) >= (uint32_t) IDX_TOP_K) ? 1 : 0;
            if (__shfl_sync(0xffffffffu, stop, 0)) break;
            const int i = base + tid;
            const bool match = (i < total_n) && (s_cu[i] == thresh);
            const uint32_t mask_w = __ballot_sync(0xffffffffu, match);
            if (mask_w) {
                uint32_t wbase = 0u;
                if (lane == 0) wbase = atomicAdd(&s_wpos, (uint32_t) __popc(mask_w));
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (match) {
                    const uint32_t p = wbase + (uint32_t) __popc(mask_w & ((1u << lane) - 1u));
                    if (p < (uint32_t) IDX_TOP_K) dst[p] = s_ci[i];
                }
            }
        }
        return;
    }

    // Exact 4-pass 8-bit radix fallback when >3072 items tie in threshold 10-bit bucket
    if (tid == 0) {
        s_prefix = 0u;
        s_krem   = (uint32_t) IDX_TOP_K;
    }
    __syncthreads();
    uint32_t (*s_hist)[256] = reinterpret_cast<uint32_t (*)[256]>(s_h10);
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
            if (ln == 31) s_wtot[w] = val;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ex = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_woff[k] = ex;
                ex += s_wtot[k];
            }
        }
        const uint32_t rem = s_krem;
        __syncthreads();
        if (tid < 256) {
            const uint32_t cum      = val + s_woff[w];
            const uint32_t prev_cum = cum - b_cnt;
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

// Direct-int8-LDS Split-Q8 Head-Shared Prefill/Batch NoPE MQA attention: Grid = B, Block = 256
static __global__ void k_mqa_attn_shared_q8(
    const float*    __restrict__ q_all,    // [B, N_HEAD_CARD=8, HD=256]
    const int8_t*   __restrict__ k_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ k_d,      // [max_ctx, HD/32=8]
    const int8_t*   __restrict__ v_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ v_d,      // [max_ctx, HD/32=8]
    const int32_t*  __restrict__ topk_all, // nullable: [B, IDX_TOP_K]
    int pos0,
    int n_sel_override,
    float*          __restrict__ out_all) {
    const int tid   = threadIdx.x;
    const int h     = tid >> 5;
    const int lane  = tid & 31;
    const int t     = blockIdx.x;
    // a row that sees fewer than n_sel_override tokens has -1 in the rest of its list
    const int n_sel = topk_all ? min(n_sel_override, pos0 + t + 1) : (pos0 + t + 1);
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

    __shared__ __align__(8) int8_t s_k[8][HD];
    __shared__ __align__(8) int8_t s_v[8][HD];
    __shared__ float s_kd[8][8];
    __shared__ float s_vd[8][8];

    const int p_off   = tid >> 5;
    const int lane_ld = tid & 31;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int base = 0; base < n_sel; base += 8) {
        const int idx_ld = base + p_off;
        if (idx_ld < n_sel) {
            const int pos = t_topk ? t_topk[idx_ld] : idx_ld;
            *reinterpret_cast<int2*>(&s_k[p_off][lane_ld * 8]) =
                __ldg(reinterpret_cast<const int2*>(k_q + (size_t) pos * HD + lane_ld * 8));
            *reinterpret_cast<int2*>(&s_v[p_off][lane_ld * 8]) =
                __ldg(reinterpret_cast<const int2*>(v_q + (size_t) pos * HD + lane_ld * 8));
            if ((lane_ld & 3) == 0) {
                const int blk = lane_ld >> 2;
                s_kd[p_off][blk] = nc_fp16_bits_to_f32(__ldg(k_d + (size_t) pos * 8 + blk));
                s_vd[p_off][blk] = nc_fp16_bits_to_f32(__ldg(v_d + (size_t) pos * 8 + blk));
            }
        }
        __syncthreads();

        const int n_tile = (base + 8 <= n_sel) ? 8 : (n_sel - base);
        const int blk_l  = lane >> 2;
        for (int m = 0; m < n_tile; ++m) {
            const int2 k2 = *reinterpret_cast<const int2*>(&s_k[m][lane * 8]);
            const int2 v2 = *reinterpret_cast<const int2*>(&s_v[m][lane * 8]);
            const float kd = s_kd[m][blk_l];
            const float vd = s_vd[m][blk_l];

            const int32_t k0 = k2.x, k1 = k2.y;
            float dot = kd * (qv[0] * (float) (int8_t) (k0 & 0xFF)
                            + qv[1] * (float) (int8_t) ((k0 >> 8) & 0xFF)
                            + qv[2] * (float) (int8_t) ((k0 >> 16) & 0xFF)
                            + qv[3] * (float) (int8_t) (k0 >> 24)
                            + qv[4] * (float) (int8_t) (k1 & 0xFF)
                            + qv[5] * (float) (int8_t) ((k1 >> 8) & 0xFF)
                            + qv[6] * (float) (int8_t) ((k1 >> 16) & 0xFF)
                            + qv[7] * (float) (int8_t) (k1 >> 24));
            const float score = nc_warp_sum(dot);

            const int32_t v0 = v2.x, v1 = v2.y;
            const float vv[8] = {
                vd * (float) (int8_t) (v0 & 0xFF),
                vd * (float) (int8_t) ((v0 >> 8) & 0xFF),
                vd * (float) (int8_t) ((v0 >> 16) & 0xFF),
                vd * (float) (int8_t) (v0 >> 24),
                vd * (float) (int8_t) (v1 & 0xFF),
                vd * (float) (int8_t) ((v1 >> 8) & 0xFF),
                vd * (float) (int8_t) ((v1 >> 16) & 0xFF),
                vd * (float) (int8_t) (v1 >> 24)
            };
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

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
using nc_half2v  = _Float16 __attribute__((ext_vector_type(2)));
using nc_half16v = _Float16 __attribute__((ext_vector_type(16)));
using nc_float8v = float __attribute__((ext_vector_type(8)));
#endif
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
// 4 signed bytes times d as fp16. 0x6400 | b is 1024 + b in fp16, so taking the offset off is exact and only the product rounds.
static __device__ __forceinline__ void nc_i8x4_to_half(uint32_t b, nc_half2v d, nc_half2v& lo, nc_half2v& hi) {
    b ^= 0x80808080u;
    const nc_half2v off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    lo = (__builtin_bit_cast(nc_half2v, __builtin_amdgcn_perm(0x64646464u, b, 0x04010400u)) + off) * d;
    hi = (__builtin_bit_cast(nc_half2v, __builtin_amdgcn_perm(0x64646464u, b, 0x04030402u)) + off) * d;
}
static __device__ __forceinline__ float nc_lane_value(float v, uint32_t lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(uint32_t, v), lane));
}
#endif

// GEMM for a short prompt on RDNA3: fp16 x by split-Q8_0 or fp16 weights, with fp16 WMMA and fp32 sums. The tiles of the
// long-prompt kernels walk all of K alone, one memory round trip per 64 columns, so a call costs the same for 32 tokens as for
// 128. Here the 8 waves of a block take an eighth of K each and add up in K order, and a weight row is read once for all tokens.
// 3072 x 4608, 26 tokens: 246 -> 27 us; 64: 179 -> 46 us; 275: 256 -> 165 us; no gain from about 512 (RX 7900 XTX).
// Grid: (tokens / BM, rows / SHORT_GEMM_ROWS), Block: 256
constexpr int SHORT_GEMM_ROWS = 32;
template <int BM, bool Q8>
static __global__ void __launch_bounds__(256) k_short_gemm_wmma(
    const __half*   __restrict__ x,      // [B, n_in]
    const void*     __restrict__ W,      // [n_out, n_in] int8 or fp16
    const uint16_t* __restrict__ W_d,    // Q8: one fp16 scale per 32 weights
    float*          __restrict__ y,      // [B, y_stride]
    int B, int n_out, int n_in, int y_stride, float scale, bool add_to_y, bool apply_relu2) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int WAVES = 8, BK = 32, NM = BM / 16, NR = SHORT_GEMM_ROWS / 16;
    __shared__ float part[NM][NR][8][32];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int m0 = blockIdx.x * BM, row0 = blockIdx.y * SHORT_GEMM_ROWS;
    const int nk = n_in / BK, k_begin = nk * wave / WAVES * BK, k_end = nk * (wave + 1) / WAVES * BK;

    struct Cols {   // 32 columns of this lane's tokens and rows
        nc_half16v x[NM][2];
        nc_half16v w[NR][Q8 ? 1 : 2];
        uint16_t   d[NR];
    };
    auto load = [&](Cols& c, int k) {
        #pragma unroll
        for (int i = 0; i < NM; ++i) {
            const __half* p = x + (size_t) min(m0 + 16 * i + l16, B - 1) * n_in + k;
            c.x[i][0] = *reinterpret_cast<const nc_half16v*>(p);
            c.x[i][1] = *reinterpret_cast<const nc_half16v*>(p + 16);
        }
        #pragma unroll
        for (int j = 0; j < NR; ++j) {
            const size_t at = (size_t) min(row0 + 16 * j + l16, n_out - 1) * n_in + k;
            if constexpr (Q8) {
                c.w[j][0] = *reinterpret_cast<const nc_half16v*>(static_cast<const int8_t*>(W) + at);
                c.d[j]    = W_d[at / 32];
            } else {
                c.w[j][0] = *reinterpret_cast<const nc_half16v*>(static_cast<const __half*>(W) + at);
                c.w[j][1] = *reinterpret_cast<const nc_half16v*>(static_cast<const __half*>(W) + at + 16);
            }
        }
    };
    nc_float8v acc[NM][NR];
    #pragma unroll
    for (int i = 0; i < NM * NR; ++i) acc[i / NR][i % NR] = nc_float8v{0, 0, 0, 0, 0, 0, 0, 0};
    Cols cur, next;
    if (k_begin < k_end) load(cur, k_begin);
    for (int k = k_begin; k < k_end; k += BK) {
        if (k + BK < k_end) load(next, k + BK);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            nc_half16v w[NR];
            #pragma unroll
            for (int j = 0; j < NR; ++j) {
                if constexpr (Q8) {
                    uint32_t q[8];
                    __builtin_memcpy(q, &cur.w[j][0], sizeof(q));
                    const _Float16 s = __builtin_bit_cast(_Float16, cur.d[j]);
                    const nc_half2v d = {s, s};
                    nc_half2v v[8];
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) nc_i8x4_to_half(q[4 * h + g], d, v[2 * g], v[2 * g + 1]);
                    __builtin_memcpy(&w[j], v, sizeof(w[j]));
                } else {
                    w[j] = cur.w[j][h];
                }
            }
            #pragma unroll
            for (int i = 0; i < NM; ++i) {
                #pragma unroll
                for (int j = 0; j < NR; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur.x[i][h], w[j], acc[i][j]);
            }
        }
        cur = next;
    }
    for (int turn = 0; turn < WAVES; ++turn) {   // K order, so that a repeated call gives the same bits
        if (wave == turn) {
            #pragma unroll
            for (int i = 0; i < NM * NR; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float& sum = part[i / NR][i % NR][e][lane];
                    sum = (turn ? sum : 0.0f) + acc[i / NR][i % NR][e];
                }
            }
        }
        __syncthreads();
    }
    if (wave != 0) return;
    #pragma unroll
    for (int j = 0; j < NR; ++j) {
        const int row = row0 + 16 * j + l16;
        if (row >= n_out) continue;
        #pragma unroll
        for (int i = 0; i < NM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = m0 + 16 * i + 2 * e + hi;
                if (t >= B) continue;
                float v = part[i][j][e][lane] * scale;
                if (apply_relu2) v = clamped_relu_sqr(v);
                float& out = y[(size_t) t * y_stride + row];
                out = add_to_y ? out + v : v;
            }
        }
    }
#else
    (void) x; (void) W; (void) W_d; (void) y; (void) B; (void) n_out; (void) n_in; (void) y_stride; (void) scale; (void) add_to_y; (void) apply_relu2;
#endif
}

// k_mqa_attn_shared_q8 for a prefill on RDNA3: Q x K^T with fp16 WMMA (fp32 sums), softmax and V in fp32. Each of the 4 waves
// takes a quarter of a token's keys for all 8 heads, 16 keys at a time, and the quarters are joined at the end. Q and K are
// rounded to fp16. 7.5 ms -> 2.4 ms for 2048 tokens x 2048 keys (RX 7900 XTX). Grid = B, Block = 128
static __global__ void __launch_bounds__(128) k_mqa_attn_wmma_q8(
    const float*    __restrict__ q_all,    // [B, N_HEAD_CARD=8, HD=256]
    const int8_t*   __restrict__ k_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ k_d,      // [max_ctx, HD/32=8]
    const int8_t*   __restrict__ v_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ v_d,      // [max_ctx, HD/32=8]
    const int32_t*  __restrict__ topk_all, // nullable: [B, IDX_TOP_K]
    int pos0,
    int n_sel_override,
    float*          __restrict__ out_all) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(N_HEAD_CARD == 8 && HD == 256, "tile layout");
    constexpr int WAVES = 4, TILE = 16, ROW = HD + 16;
    const int tid  = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int l16  = lane & 15, hi = lane >> 4;
    const int t    = blockIdx.x;
    const int n_sel = topk_all ? min(n_sel_override, pos0 + t + 1) : (pos0 + t + 1);
    const int32_t* sel = topk_all ? (topk_all + (size_t) t * IDX_TOP_K) : nullptr;
    const float* q = q_all + (size_t) t * N_HEAD_CARD * HD;
    float* out     = out_all + (size_t) t * N_HEAD_CARD * HD;

    __shared__ __align__(16) _Float16 s_q[16][HD + 8];
    __shared__ __align__(16) uint8_t  s_pool[WAVES][TILE * ROW];   // each wave's own key tile, then the joined sums
    __shared__ float s_max[WAVES][8], s_sum[WAVES][8];
    float (*s_part)[WAVES][HD] = reinterpret_cast<float (*)[WAVES][HD]>(&s_pool[0][0]);
    uint8_t* s_k = s_pool[wave];

    constexpr float Q_LOG2_SCALE = 0.0625f * 1.4426950408889634f;
    for (int i = tid; i < 16 * HD / 4; i += blockDim.x) {   // rows 8..15 of the WMMA tile stay zero
        const int r = i >> 6, c = (i & 63) * 4;
        uint2 bits = {0, 0};
        if (r < N_HEAD_CARD) {
            const float4 v = *reinterpret_cast<const float4*>(q + r * HD + c);
            const nc_half2v a = {(_Float16) (v.x * Q_LOG2_SCALE), (_Float16) (v.y * Q_LOG2_SCALE)};
            const nc_half2v b = {(_Float16) (v.z * Q_LOG2_SCALE), (_Float16) (v.w * Q_LOG2_SCALE)};
            bits.x = __builtin_bit_cast(uint32_t, a);
            bits.y = __builtin_bit_cast(uint32_t, b);
        }
        *reinterpret_cast<uint2*>(&s_q[r][c]) = bits;
    }
    __syncthreads();

    const int per = ((n_sel + WAVES * TILE - 1) / (WAVES * TILE)) * TILE;
    const int i0 = wave * per, i1 = min(i0 + per, n_sel);
    float acc[8][8], m_max[8], l_sum[8];   // acc[head][j]: column lane * 8 + j
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        m_max[h] = -INFINITY;
        l_sum[h] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    }
    for (int base = i0; base < i1; base += TILE) {
        const int nk = min(TILE, i1 - base);   // a short tile repeats its last key with weight 0
        uint2 kv[TILE], vv[TILE];
        uint16_t vs[TILE];
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const int i = min(base + k, i1 - 1);
            const size_t pos = (size_t) (sel ? sel[i] : i);
            kv[k] = *reinterpret_cast<const uint2*>(k_q + pos * HD + lane * 8);
            vv[k] = *reinterpret_cast<const uint2*>(v_q + pos * HD + lane * 8);
            vs[k] = v_d[pos * 8 + (lane >> 2)];
        }
        const int mine = min(base + l16, i1 - 1);
        const uint4 kd4 = *reinterpret_cast<const uint4*>(k_d + (size_t) (sel ? sel[mine] : mine) * 8);
        const uint32_t kd[4] = {kd4.x, kd4.y, kd4.z, kd4.w};
        #pragma unroll
        for (int k = 0; k < TILE; ++k) *reinterpret_cast<uint2*>(s_k + k * ROW + lane * 8) = kv[k];
        __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");   // only this wave reads its tile

        nc_float8v score = {0, 0, 0, 0, 0, 0, 0, 0};   // [e] = head 2 * e + hi with key l16
        #pragma unroll
        for (int s = 0; s < HD / 16; ++s) {
            const uint32_t two = kd[s >> 2];
            const uint32_t d16 = ((s >> 1) & 1) ? (two >> 16) : (two & 0xFFFFu);
            const nc_half2v d  = __builtin_bit_cast(nc_half2v, d16 | (d16 << 16));
            const uint4 b = *reinterpret_cast<const uint4*>(s_k + l16 * ROW + s * 16);
            nc_half2v x[8];
            nc_i8x4_to_half(b.x, d, x[0], x[1]);
            nc_i8x4_to_half(b.y, d, x[2], x[3]);
            nc_i8x4_to_half(b.z, d, x[4], x[5]);
            nc_i8x4_to_half(b.w, d, x[6], x[7]);
            nc_half16v kf, qf;
            __builtin_memcpy(&kf, x, sizeof(kf));
            __builtin_memcpy(&qf, &s_q[l16][s * 16], sizeof(qf));
            score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, score);
        }
        __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");

        float w[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float s = (l16 < nk) ? score[e] : -INFINITY;
            float m = s;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, nc_shfl_xor(m, o));
            #pragma unroll
            for (int odd = 0; odd < 2; ++odd) {
                const int h = 2 * e + odd;
                const float tile_max = nc_lane_value(m, 16u * odd);
                if (tile_max > m_max[h]) {
                    const float rescale = exp2f(m_max[h] - tile_max);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[h][j] *= rescale;
                    l_sum[h] *= rescale;
                    m_max[h] = tile_max;
                }
            }
            w[e] = exp2f(s - (hi ? m_max[2 * e + 1] : m_max[2 * e]));
        }
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const float vd = nc_fp16_bits_to_f32(vs[k]);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = vd * (float) (int8_t) (((j < 4 ? vv[k].x : vv[k].y) >> (8 * (j & 3))) & 0xFF);
            }
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float wk = nc_lane_value(w[h >> 1], (uint32_t) (k + 16 * (h & 1)));
                l_sum[h] += wk;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] += wk * v[j];
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (lane == h) {
            s_max[wave][h] = m_max[h];
            s_sum[wave][h] = l_sum[h];
        }
    }
    __syncthreads();
    float scale[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        float m = -INFINITY, l = 0.0f;
        #pragma unroll
        for (int i = 0; i < WAVES; ++i) m = fmaxf(m, s_max[i][h]);
        #pragma unroll
        for (int i = 0; i < WAVES; ++i) l += (s_sum[i][h] > 0.0f) ? s_sum[i][h] * exp2f(s_max[i][h] - m) : 0.0f;
        scale[h] = (l_sum[h] > 0.0f) ? exp2f(m_max[h] - m) / l : 0.0f;
    }
    #pragma unroll
    for (int h0 = 0; h0 < 8; h0 += 2) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_part[u][wave][lane * 8 + j] = acc[h0 + u][j] * scale[h0 + u];
        }
        __syncthreads();
        for (int i = tid; i < 2 * HD; i += blockDim.x) {
            const int u = i >> 8, c = i & 255;
            out[(h0 + u) * HD + c] = s_part[u][0][c] + s_part[u][1][c] + s_part[u][2][c] + s_part[u][3][c];
        }
        __syncthreads();
    }
#else
    (void) q_all; (void) k_q; (void) k_d; (void) v_q; (void) v_d; (void) topk_all; (void) pos0; (void) n_sel_override; (void) out_all;
#endif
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
            mx = fmaxf(mx, nc_shfl_xor(mx, o));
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
        const float other = nc_shfl_xor(amax, o);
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

// Split-Q8 Head-Shared Split-KV Decode (Grid = MQA_SPLIT_K = 64, Block = 256)
template <bool USE_TOPK>
static __global__ void k_mqa_split_kv_shared_q8_decode(
    const float*    __restrict__ q_all,    // [N_HEAD_CARD=8, HD=256]
    const int8_t*   __restrict__ k_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ k_d,      // [max_ctx, HD/32=8]
    const int8_t*   __restrict__ v_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ v_d,      // [max_ctx, HD/32=8]
    const int32_t*  __restrict__ topk_idx, // nullable [IDX_TOP_K]
    const int32_t*  __restrict__ d_pos,
    float*          __restrict__ part_out, // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    float*          __restrict__ part_m,   // [N_HEAD_CARD, MQA_SPLIT_K]
    float*          __restrict__ part_l) { // [N_HEAD_CARD, MQA_SPLIT_K]
    const int tid   = threadIdx.x;
    const int h     = tid >> 5;
    const int lane  = tid & 31;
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

    const int p_off   = tid >> 5;
    const int lane_ld = tid & 31;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int base = i0; base < i1; base += 8) {
        const int idx_ld = base + p_off;
        if (idx_ld < i1) {
            const int pos = USE_TOPK ? topk_idx[idx_ld] : idx_ld;
            const int blk = lane_ld >> 2;
            const int2 kq2 = __ldg(reinterpret_cast<const int2*>(k_q + (size_t) pos * HD + lane_ld * 8));
            const float kd = nc_fp16_bits_to_f32(__ldg(k_d + (size_t) pos * 8 + blk));
            const int2 vq2 = __ldg(reinterpret_cast<const int2*>(v_q + (size_t) pos * HD + lane_ld * 8));
            const float vd = nc_fp16_bits_to_f32(__ldg(v_d + (size_t) pos * 8 + blk));
            __half2 kh[4], vh[4];
            const int32_t kp[2] = {kq2.x, kq2.y};
            const int32_t vp[2] = {vq2.x, vq2.y};
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                kh[w * 2 + 0] = __floats2half2_rn((float) (int8_t) (kp[w] & 0xFF) * kd, (float) (int8_t) ((kp[w] >> 8) & 0xFF) * kd);
                kh[w * 2 + 1] = __floats2half2_rn((float) (int8_t) ((kp[w] >> 16) & 0xFF) * kd, (float) (int8_t) (kp[w] >> 24) * kd);
                vh[w * 2 + 0] = __floats2half2_rn((float) (int8_t) (vp[w] & 0xFF) * vd, (float) (int8_t) ((vp[w] >> 8) & 0xFF) * vd);
                vh[w * 2 + 1] = __floats2half2_rn((float) (int8_t) ((vp[w] >> 16) & 0xFF) * vd, (float) (int8_t) (vp[w] >> 24) * vd);
            }
            *reinterpret_cast<uint4*>(&s_k[p_off][lane_ld * 8]) = *reinterpret_cast<const uint4*>(kh);
            *reinterpret_cast<uint4*>(&s_v[p_off][lane_ld * 8]) = *reinterpret_cast<const uint4*>(vh);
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

// Fused Split-KV + Atomic Last-Block Combine -> Direct Q8_1 (eliminates k_mqa_combine_q8_decode launch!)
// Grid = MQA_SPLIT_K (64), Block = 256 (8 warps = 8 Q-heads -> all 8 heads combined by winning block's 8 warps)
template <bool USE_TOPK>
static __global__ void k_mqa_split_kv_combine_q8_decode(
    const float*    __restrict__ q_all,    // [N_HEAD_CARD=8, HD=256]
    const int8_t*   __restrict__ k_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ k_d,      // [max_ctx, HD/32=8]
    const int8_t*   __restrict__ v_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ v_d,      // [max_ctx, HD/32=8]
    const int32_t*  __restrict__ topk_idx, // nullable [IDX_TOP_K]
    const int32_t*  __restrict__ d_pos,
    float*          __restrict__ part_out, // [N_HEAD_CARD, MQA_SPLIT_K, HD]
    float*          __restrict__ part_m,   // [N_HEAD_CARD, MQA_SPLIT_K]
    float*          __restrict__ part_l,   // [N_HEAD_CARD, MQA_SPLIT_K]
    int8_t*         __restrict__ out_xq,   // [N_HEAD_CARD, HD]
    float*          __restrict__ out_xd,   // [N_HEAD_CARD, 8]
    uint32_t*       __restrict__ d_done) { // [1] zero-initialized
    const int tid   = threadIdx.x;
    const int h     = tid >> 5;
    const int lane  = tid & 31;
    const int sp    = blockIdx.x;
    const int n_sel = USE_TOPK ? IDX_TOP_K : (*d_pos + 1);

    const int chunk = (n_sel + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_sel) ? (i0 + chunk) : n_sel;

    if (i0 >= i1) {
        if (lane == 0) {
            nc_gl2_store_f32(&part_m[h * MQA_SPLIT_K + sp], -INFINITY);
            nc_gl2_store_f32(&part_l[h * MQA_SPLIT_K + sp], 0.0f);
        }
    } else {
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

        const int p_off   = tid >> 5;
        const int lane_ld = tid & 31;

        float m_max = -INFINITY;
        float l_sum = 0.0f;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int base = i0; base < i1; base += 8) {
            const int idx_ld = base + p_off;
            if (idx_ld < i1) {
                const int pos = USE_TOPK ? topk_idx[idx_ld] : idx_ld;
                const int blk = lane_ld >> 2;
                const int2 kq2 = __ldg(reinterpret_cast<const int2*>(k_q + (size_t) pos * HD + lane_ld * 8));
                const float kd = nc_fp16_bits_to_f32(__ldg(k_d + (size_t) pos * 8 + blk));
                const int2 vq2 = __ldg(reinterpret_cast<const int2*>(v_q + (size_t) pos * HD + lane_ld * 8));
                const float vd = nc_fp16_bits_to_f32(__ldg(v_d + (size_t) pos * 8 + blk));
                __half2 kh[4], vh[4];
                const int32_t kp[2] = {kq2.x, kq2.y};
                const int32_t vp[2] = {vq2.x, vq2.y};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    kh[w * 2 + 0] = __floats2half2_rn((float) (int8_t) (kp[w] & 0xFF) * kd, (float) (int8_t) ((kp[w] >> 8) & 0xFF) * kd);
                    kh[w * 2 + 1] = __floats2half2_rn((float) (int8_t) ((kp[w] >> 16) & 0xFF) * kd, (float) (int8_t) (kp[w] >> 24) * kd);
                    vh[w * 2 + 0] = __floats2half2_rn((float) (int8_t) (vp[w] & 0xFF) * vd, (float) (int8_t) ((vp[w] >> 8) & 0xFF) * vd);
                    vh[w * 2 + 1] = __floats2half2_rn((float) (int8_t) ((vp[w] >> 16) & 0xFF) * vd, (float) (int8_t) (vp[w] >> 24) * vd);
                }
                *reinterpret_cast<uint4*>(&s_k[p_off][lane_ld * 8]) = *reinterpret_cast<const uint4*>(kh);
                *reinterpret_cast<uint4*>(&s_v[p_off][lane_ld * 8]) = *reinterpret_cast<const uint4*>(vh);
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

        float* po = part_out + ((size_t) h * MQA_SPLIT_K + sp) * HD;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            nc_gl2_store_f32(&po[lane * 8 + j], acc[j]);
        }
        if (lane == 0) {
            nc_gl2_store_f32(&part_m[h * MQA_SPLIT_K + sp], m_max * 0.6931471805599453f);
            nc_gl2_store_f32(&part_l[h * MQA_SPLIT_K + sp], l_sum);
        }
    }

    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        const uint32_t prev = nc_atomic_inc_agent(d_done);
        s_last = (prev == (uint32_t) (MQA_SPLIT_K - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    __shared__ float s_cw[N_HEAD_CARD][MQA_SPLIT_K];
    __shared__ int   s_csp[N_HEAD_CARD][MQA_SPLIT_K];
    __shared__ int   s_cnact[N_HEAD_CARD];
    {
        const int sp0 = lane;
        const int sp1 = lane + 32;
        const float l0 = nc_gl2_load_f32(&part_l[h * MQA_SPLIT_K + sp0]);
        const float l1 = nc_gl2_load_f32(&part_l[h * MQA_SPLIT_K + sp1]);
        const float m0 = (l0 > 0.0f) ? nc_gl2_load_f32(&part_m[h * MQA_SPLIT_K + sp0]) : -INFINITY;
        const float m1 = (l1 > 0.0f) ? nc_gl2_load_f32(&part_m[h * MQA_SPLIT_K + sp1]) : -INFINITY;
        float mx = fmaxf(m0, m1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, nc_shfl_xor(mx, o));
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
            s_csp[h][idx] = sp0;
            s_cw[h][idx]  = aw0;
        }
        if (aw1 != 0.0f) {
            const int idx = n0 + __popc(mask1 & ((1u << lane) - 1u));
            s_csp[h][idx] = sp1;
            s_cw[h][idx]  = aw1;
        }
        if (lane == 0) s_cnact[h] = n0 + n1;
    }
    __syncthreads();
    const int nact = s_cnact[h];
    const float* po_h = part_out + (size_t) h * MQA_SPLIT_K * HD;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        const int d = blk * 32 + lane;
        float val = 0.0f;
        for (int i = 0; i < nact; ++i) {
            val = fmaf(nc_gl2_load_f32(po_h + (size_t) s_csp[h][i] * HD + d), s_cw[h][i], val);
        }
        float amax = fabsf(val);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        out_xq[(size_t) h * HD + d] = (int8_t) __float2int_rn(val * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
        if (lane == 0) out_xd[h * 8 + blk] = amax * (1.0f / 127.0f);
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        __hip_atomic_store(d_done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        *d_done = 0u;
#endif
    }
}

// Split-Q8 2D Head-Shared Split-KV for Verify Batch B=2..8 (Grid = (MQA_SPLIT_K_V, B), Block = 256)
template <bool USE_TOPK>
static __global__ void k_mqa_split_kv_shared_q8_batch(
    const float*    __restrict__ q_all,    // [B, N_HEAD_CARD=8, HD=256]
    const int8_t*   __restrict__ k_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ k_d,      // [max_ctx, HD/32=8]
    const int8_t*   __restrict__ v_q,      // [max_ctx, HD]
    const uint16_t* __restrict__ v_d,      // [max_ctx, HD/32=8]
    const int32_t*  __restrict__ topk_all, // nullable [B, IDX_TOP_K]
    const int32_t*  __restrict__ d_pos,
    float*          __restrict__ part_out, // [B, N_HEAD_CARD, MQA_SPLIT_K_V, HD]
    float*          __restrict__ part_m,   // [B, N_HEAD_CARD, MQA_SPLIT_K_V]
    float*          __restrict__ part_l) { // [B, N_HEAD_CARD, MQA_SPLIT_K_V]
    const int tid   = threadIdx.x;
    const int h     = tid >> 5;
    const int lane  = tid & 31;
    const int sp    = blockIdx.x;
    const int t     = blockIdx.y;
    const int n_sel = USE_TOPK ? IDX_TOP_K : (*d_pos + t + 1);
    const int32_t* topk_idx = USE_TOPK ? (topk_all + (size_t) t * IDX_TOP_K) : nullptr;

    const int chunk = (n_sel + MQA_SPLIT_K_V - 1) / MQA_SPLIT_K_V;
    const int i0 = sp * chunk;
    const int i1 = (i0 + chunk < n_sel) ? (i0 + chunk) : n_sel;

    const size_t ml_idx = ((size_t) t * N_HEAD_CARD + h) * MQA_SPLIT_K_V + sp;
    if (i0 >= i1) {
        if (lane == 0) { part_m[ml_idx] = -INFINITY; part_l[ml_idx] = 0.0f; }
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

    for (int base = i0; base < i1; base += 8) {
        const int idx_ld = base + p_off;
        if (idx_ld < i1) {
            const int pos = USE_TOPK ? topk_idx[idx_ld] : idx_ld;
            const int blk = lane_ld >> 2;
            const int2 kq2 = __ldg(reinterpret_cast<const int2*>(k_q + (size_t) pos * HD + lane_ld * 8));
            const float kd = nc_fp16_bits_to_f32(__ldg(k_d + (size_t) pos * 8 + blk));
            const int2 vq2 = __ldg(reinterpret_cast<const int2*>(v_q + (size_t) pos * HD + lane_ld * 8));
            const float vd = nc_fp16_bits_to_f32(__ldg(v_d + (size_t) pos * 8 + blk));
            __half2 kh[4], vh[4];
            const int32_t kp[2] = {kq2.x, kq2.y};
            const int32_t vp[2] = {vq2.x, vq2.y};
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                kh[w * 2 + 0] = __floats2half2_rn((float) (int8_t) (kp[w] & 0xFF) * kd, (float) (int8_t) ((kp[w] >> 8) & 0xFF) * kd);
                kh[w * 2 + 1] = __floats2half2_rn((float) (int8_t) ((kp[w] >> 16) & 0xFF) * kd, (float) (int8_t) (kp[w] >> 24) * kd);
                vh[w * 2 + 0] = __floats2half2_rn((float) (int8_t) (vp[w] & 0xFF) * vd, (float) (int8_t) ((vp[w] >> 8) & 0xFF) * vd);
                vh[w * 2 + 1] = __floats2half2_rn((float) (int8_t) ((vp[w] >> 16) & 0xFF) * vd, (float) (int8_t) (vp[w] >> 24) * vd);
            }
            *reinterpret_cast<uint4*>(&s_k[p_off][lane_ld * 8]) = *reinterpret_cast<const uint4*>(kh);
            *reinterpret_cast<uint4*>(&s_v[p_off][lane_ld * 8]) = *reinterpret_cast<const uint4*>(vh);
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
                vv[j * 2 + 0] = vf.x; vv[j * 2 + 1] = vf.y;
            }
            if (base == i0 && m == 0) {
                m_max = score; l_sum = 1.0f;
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

    float4* po4 = reinterpret_cast<float4*>(part_out + ml_idx * HD);
    po4[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    po4[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        part_m[ml_idx] = m_max * 0.6931471805599453f;
        part_l[ml_idx] = l_sum;
    }
}

// Combine 2D Split-KV partials -> direct Q8_1 quantize for Verify Batch B=2..8
// Grid = (N_HEAD_CARD, B), Block = 256 (8 warps = 8 Q8_1 blks)
static __global__ void k_mqa_combine_q8_batch(
    const float* __restrict__ part_out,   // [B, N_HEAD_CARD, MQA_SPLIT_K_V, HD]
    const float* __restrict__ part_m,     // [B, N_HEAD_CARD, MQA_SPLIT_K_V]
    const float* __restrict__ part_l,     // [B, N_HEAD_CARD, MQA_SPLIT_K_V]
    int8_t*      __restrict__ out_xq,     // [B, N_HEAD_CARD * HD]
    float*       __restrict__ out_xd) {   // [B, N_HEAD_CARD * 8]
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const size_t ml_base = ((size_t) t * N_HEAD_CARD + h) * MQA_SPLIT_K_V;

    __shared__ float s_w[MQA_SPLIT_K_V];
    __shared__ int   s_sp[MQA_SPLIT_K_V];
    __shared__ int   s_nact;
    if (warp == 0) {
        const float l0 = part_l[ml_base + lane];
        const float m0 = (l0 > 0.0f) ? part_m[ml_base + lane] : -INFINITY;
        float mx = m0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, nc_shfl_xor(mx, o));
        const float w0 = (l0 > 0.0f) ? (l0 * expf(m0 - mx)) : 0.0f;
        const float gl = nc_warp_sum(w0);
        const float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const float aw0 = (l0 > 0.0f) ? (expf(m0 - mx) * inv_gl) : 0.0f;
        const uint32_t mask0 = __ballot_sync(0xffffffffu, aw0 != 0.0f);
        if (aw0 != 0.0f) {
            const int idx = __popc(mask0 & ((1u << lane) - 1u));
            s_sp[idx] = lane; s_w[idx] = aw0;
        }
        if (lane == 0) s_nact = __popc(mask0);
    }
    __syncthreads();

    const float* po = part_out + ml_base * HD + d;
    const int nact = s_nact;
    float val = 0.0f;
    for (int i = 0; i < nact; ++i) {
        val = fmaf(po[(size_t) s_sp[i] * HD], s_w[i], val);
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
    out_xq[((size_t) t * N_HEAD_CARD + h) * HD + d] = (int8_t) __float2int_rn(val * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
    if (lane == 0) out_xd[((size_t) t * N_HEAD_CARD + h) * 8 + warp] = amax * (1.0f / 127.0f);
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
    float*         __restrict__ moe_h_xd,  // [TOPK, EXP_DN_NB=64]
    uintptr_t h_pool_dev = 0,
    size_t h_pool_bytes = 0) {
    __shared__ float  s_out[32];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int k     = blockIdx.y;
    const int blk32 = blockIdx.x;
    const int row0  = blk32 * 32 + warp * 4;
    const int e     = topk_ids[k];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);
    if (h_pool_bytes > 0 && (uint64_t) ((uintptr_t) exp_base - h_pool_dev) < (uint64_t) h_pool_bytes) return;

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
            const float other = nc_shfl_xor(amax, o);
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
    float* __restrict__ part_dn,           // [TOPK, MOE_LATENT=768]
    uintptr_t h_pool_dn_dev = 0,
    size_t h_pool_bytes = 0) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    const int k    = blockIdx.y;  // 0..9
    if (row0 >= MOE_LATENT) return;

    const int e  = topk_ids[k];
    const float kw = topk_w[k];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);
    if (h_pool_bytes > 0 && (uint64_t) ((uintptr_t) exp_base - h_pool_dn_dev) < (uint64_t) h_pool_bytes) return;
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

// Direct zero-group, in-kernel deduplicated, 4-row-ILP Verify Batch (B=2..8) Split-MXFP4 Up + ReLU^2 -> Q8_1
// Grid: SMALL_B_GROUPS (any number works), Block: 256 (8 warps, 4 rows/warp == 1 Q8_1 block)
template <int B_VAL>
static __global__ void k_mxfp4_moe_up_relu2_q8_out_batch(
    const char* const* __restrict__ ep_up,
    const int32_t* __restrict__ topk_ids,  // [B_VAL * TOPK]
    const int8_t*  __restrict__ lat_xq,    // [B_VAL, MOE_LATENT=768]
    const float*   __restrict__ lat_xd,    // [B_VAL, EXP_UP_NB=24]
    int8_t*        __restrict__ moe_h_xq,  // [B_VAL * TOPK, FF_EXP_CARD=2048]
    float*         __restrict__ moe_h_xd,  // [B_VAL * TOPK, EXP_DN_NB=64]
    uintptr_t h_pool_dev = 0,
    size_t h_pool_bytes = 0) {
    __shared__ float s_out[32];
    __shared__ int s_match[B_VAL];
    __shared__ int s_cnt;
    __shared__ int s_list[B_VAL * TOPK];   // the pairs whose expert is on the card and not in an earlier token's list
    __shared__ int s_n;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    constexpr int ITEMS = FF_EXP_CARD / 32;
    if (tid < B_VAL * TOPK) {
        const int e = topk_ids[tid];
        bool skip = h_pool_bytes > 0 && (uint64_t) ((uintptr_t) ep_up[e] - h_pool_dev) < (uint64_t) h_pool_bytes;
        for (int j = 0; j < tid / TOPK * TOPK; ++j) skip |= topk_ids[j] == e;
        s_list[tid] = skip ? -1 : tid;
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int p = 0; p < B_VAL * TOPK; ++p) {
            if (s_list[p] >= 0) s_list[n++] = s_list[p];
        }
        s_n = n;
    }
    __syncthreads();
    const int n_items = s_n * ITEMS;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int tk    = s_list[item / ITEMS];
        const int tok0  = tk / TOPK;
        const int blk32 = (item % ITEMS);
        const int row0  = blk32 * 32 + warp * 4;
        const int e     = topk_ids[tk];
        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);

        if (tid == 0) {
            s_match[0] = tk;
            int cnt = 1;
            for (int j = (tok0 + 1) * TOPK; j < B_VAL * TOPK; ++j) {
                if (topk_ids[j] == e) s_match[cnt++] = j;
            }
            s_cnt = cnt;
        }
        __syncthreads();
        const int cnt = s_cnt;

        uint4 qw[4];
        float sw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < EXP_UP_NB) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = row0 + r;
                qw[r] = *reinterpret_cast<const uint4*>(exp_base + (size_t) row * EXP_UP_QS_ROW_BYTES + (size_t) lane * 16);
                sw[r] = e8m0_to_fp32_half(exp_base[EXP_UP_QS_BYTES + (size_t) row * EXP_UP_NB + lane]);
            }
        }

        for (int m = 0; m < cnt; ++m) {
            const int tk_m  = s_match[m];
            const int tok_m = tk_m / TOPK;
            float acc[4] = {0, 0, 0, 0};
            if (lane < EXP_UP_NB) {
                const int8_t* xp = lat_xq + (size_t) tok_m * MOE_LATENT + lane * 32;
                const int4 ax0 = __ldg(reinterpret_cast<const int4*>(xp));
                const int4 ax1 = __ldg(reinterpret_cast<const int4*>(xp + 16));
                const float xd = __ldg(lat_xd + (size_t) tok_m * EXP_UP_NB + lane);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int s = 0;
                    { const int2 w = nc_mxfp4_perm16((int) qw[r].x); s = nc_dp4a(w.x, ax0.x, s); s = nc_dp4a(w.y, ax1.x, s); }
                    { const int2 w = nc_mxfp4_perm16((int) qw[r].y); s = nc_dp4a(w.x, ax0.y, s); s = nc_dp4a(w.y, ax1.y, s); }
                    { const int2 w = nc_mxfp4_perm16((int) qw[r].z); s = nc_dp4a(w.x, ax0.z, s); s = nc_dp4a(w.y, ax1.z, s); }
                    { const int2 w = nc_mxfp4_perm16((int) qw[r].w); s = nc_dp4a(w.x, ax0.w, s); s = nc_dp4a(w.y, ax1.w, s); }
                    acc[r] = sw[r] * xd * (float) s;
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
                    const float other = nc_shfl_xor(amax, o);
                    if (other > amax) amax = other;
                }
                const float d     = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                moe_h_xq[(size_t) tk_m * FF_EXP_CARD + blk32 * 32 + tid] = (int8_t) __float2int_rn(v * inv_d);
                if (tid == 0) moe_h_xd[(size_t) tk_m * EXP_DN_NB + blk32] = d;
            }
            if (m + 1 < cnt) __syncthreads();
        }
        __syncthreads();   // the next piece reuses the shared arrays
    }
}

// Direct zero-atomicAdd, in-kernel deduplicated Verify Batch (B=2..8) Split-MXFP4 Down -> part_dn[B_VAL*TOPK, MOE_LATENT]
// Grid: SMALL_B_GROUPS (any number works), Block: 128 (4 warps, 2 rows/warp = 8 rows/block)
template <int B_VAL>
static __global__ void k_mxfp4_moe_down_q8_batch_10(
    const char* const* __restrict__ ep_dn,
    const int32_t* __restrict__ topk_ids,  // [B_VAL * TOPK]
    const float*   __restrict__ topk_w,    // [B_VAL * TOPK]
    const int8_t*  __restrict__ moe_h_xq,  // [B_VAL * TOPK, FF_EXP_CARD=2048]
    const float*   __restrict__ moe_h_xd,  // [B_VAL * TOPK, EXP_DN_NB=64]
    float* __restrict__ part_dn,           // [B_VAL * TOPK, MOE_LATENT=768]
    uintptr_t h_pool_dn_dev = 0,
    size_t h_pool_bytes = 0) {
    __shared__ int s_match[B_VAL];
    __shared__ int s_cnt;
    __shared__ int s_list[B_VAL * TOPK];   // the pairs whose expert is on the card and not in an earlier token's list
    __shared__ int s_n;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int ITEMS = MOE_LATENT / 8;
    if (tid < B_VAL * TOPK) {
        const int e = topk_ids[tid];
        bool skip = h_pool_bytes > 0 && (uint64_t) ((uintptr_t) ep_dn[e] - h_pool_dn_dev) < (uint64_t) h_pool_bytes;
        for (int j = 0; j < tid / TOPK * TOPK; ++j) skip |= topk_ids[j] == e;
        s_list[tid] = skip ? -1 : tid;
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int p = 0; p < B_VAL * TOPK; ++p) {
            if (s_list[p] >= 0) s_list[n++] = s_list[p];
        }
        s_n = n;
    }
    __syncthreads();
    const int n_items = s_n * ITEMS;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int row0 = ((item % ITEMS) * 4 + warp) * 2;
        const int tk   = s_list[item / ITEMS];
        const int tok0 = tk / TOPK;
        const int e    = topk_ids[tk];
        if (tid == 0) {
            s_match[0] = tk;
            int cnt = 1;
            for (int j = (tok0 + 1) * TOPK; j < B_VAL * TOPK; ++j) {
                if (topk_ids[j] == e) s_match[cnt++] = j;
            }
            s_cnt = cnt;
        }
        __syncthreads();
        const int cnt = s_cnt;

        const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);
        float s0[B_VAL], s1[B_VAL];
        #pragma unroll
        for (int m = 0; m < B_VAL; ++m) { s0[m] = 0.0f; s1[m] = 0.0f; }

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int b = lane + it * 32;
            const uint4 qw0 = *reinterpret_cast<const uint4*>(exp_base + (size_t) row0 * EXP_DN_QS_ROW_BYTES + (size_t) b * 16);
            const float sw0 = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) row0 * EXP_DN_NB + b]);
            const uint4 qw1 = *reinterpret_cast<const uint4*>(exp_base + (size_t) (row0 + 1) * EXP_DN_QS_ROW_BYTES + (size_t) b * 16);
            const float sw1 = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) (row0 + 1) * EXP_DN_NB + b]);
            const int2 w0_0 = nc_mxfp4_perm16((int) qw0.x);
            const int2 w0_1 = nc_mxfp4_perm16((int) qw0.y);
            const int2 w0_2 = nc_mxfp4_perm16((int) qw0.z);
            const int2 w0_3 = nc_mxfp4_perm16((int) qw0.w);
            const int2 w1_0 = nc_mxfp4_perm16((int) qw1.x);
            const int2 w1_1 = nc_mxfp4_perm16((int) qw1.y);
            const int2 w1_2 = nc_mxfp4_perm16((int) qw1.z);
            const int2 w1_3 = nc_mxfp4_perm16((int) qw1.w);
            #pragma unroll
            for (int m = 0; m < B_VAL; ++m) {
                if (m >= cnt) break;
                const int tk_m = s_match[m];
                const float xd = __ldg(moe_h_xd + (size_t) tk_m * EXP_DN_NB + b);
                const int8_t* xp = moe_h_xq + (size_t) tk_m * FF_EXP_CARD + b * 32;
                const int4 ax0 = __ldg(reinterpret_cast<const int4*>(xp));
                const int4 ax1 = __ldg(reinterpret_cast<const int4*>(xp + 16));
                int a0 = nc_dp4a(w0_0.x, ax0.x, 0);
                a0 = nc_dp4a(w0_0.y, ax1.x, a0);
                a0 = nc_dp4a(w0_1.x, ax0.y, a0);
                a0 = nc_dp4a(w0_1.y, ax1.y, a0);
                a0 = nc_dp4a(w0_2.x, ax0.z, a0);
                a0 = nc_dp4a(w0_2.y, ax1.z, a0);
                a0 = nc_dp4a(w0_3.x, ax0.w, a0);
                a0 = nc_dp4a(w0_3.y, ax1.w, a0);
                s0[m] += (sw0 * xd) * (float) a0;

                int a1 = nc_dp4a(w1_0.x, ax0.x, 0);
                a1 = nc_dp4a(w1_0.y, ax1.x, a1);
                a1 = nc_dp4a(w1_1.x, ax0.y, a1);
                a1 = nc_dp4a(w1_1.y, ax1.y, a1);
                a1 = nc_dp4a(w1_2.x, ax0.z, a1);
                a1 = nc_dp4a(w1_2.y, ax1.z, a1);
                a1 = nc_dp4a(w1_3.x, ax0.w, a1);
                a1 = nc_dp4a(w1_3.y, ax1.w, a1);
                s1[m] += (sw1 * xd) * (float) a1;
            }
        }
        #pragma unroll
        for (int m = 0; m < B_VAL; ++m) {
            if (m >= cnt) break;
            const int tk_m = s_match[m];
            const float kw = topk_w[tk_m];
            const float t0 = kw * nc_warp_sum(s0[m]);
            const float t1 = kw * nc_warp_sum(s1[m]);
            if (lane == 0) {
                part_dn[(size_t) tk_m * MOE_LATENT + row0]     = t0;
                part_dn[(size_t) tk_m * MOE_LATENT + row0 + 1] = t1;
            }
        }
        __syncthreads();   // the next piece reuses the shared arrays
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

// Reduce [N_PARTS, MOE_LATENT] partials -> upd[N .. N + MOE_LATENT - 1]: Grid = 3, Block = 256
// N_PARTS is what the down kernel before it wrote: 5 (two experts a part) or TOPK (one).
template <int N_PARTS>
static __global__ void k_mxfp4_moe_down_reduce(
    const float* __restrict__ part_dn,
    float* __restrict__ upd,
    int upd_stride) {
    (void) upd_stride;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= MOE_LATENT) return;
    float sum = part_dn[r];
    #pragma unroll
    for (int p = 1; p < N_PARTS; ++p) sum += part_dn[(size_t) p * MOE_LATENT + r];
    upd[N + r] = sum;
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
    float*   __restrict__ grp_w,           // [M]
    uint32_t* __restrict__ pf_hist = nullptr, // optional [NEXP] prefill activation histogram
    int32_t* __restrict__ out_n_tiles = nullptr,
    int32_t* __restrict__ tile_exp    = nullptr,
    int32_t* __restrict__ tile_off    = nullptr,
    int32_t* __restrict__ tile_cnt    = nullptr) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t s_cnt[NEXP];
    __shared__ int32_t s_cur[NEXP];
    __shared__ int32_t s_wrun[16];
    __shared__ int32_t s_wact[16];
    __shared__ int32_t s_wtile[16];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < M; i += NEXP) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    if (pf_hist) atomicAdd(&pf_hist[tid], (uint32_t) s_cnt[tid]);   // two prefill passes may count at once

    const int c      = s_cnt[tid];
    const int is_act = (c > 0) ? 1 : 0;
    const int nt     = (tile_exp && c > 0) ? ((c + 63) >> 6) : 0;

    int w_run = c, w_act = is_act, w_tile = nt;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const int sr = __shfl_up_sync(0xffffffffu, w_run, off);
        const int sa = __shfl_up_sync(0xffffffffu, w_act, off);
        const int st = __shfl_up_sync(0xffffffffu, w_tile, off);
        if (lane >= off) {
            w_run  += sr;
            w_act  += sa;
            w_tile += st;
        }
    }
    if (lane == 31) {
        s_wrun[warp]  = w_run;
        s_wact[warp]  = w_act;
        s_wtile[warp] = w_tile;
    }
    __syncthreads();

    if (warp == 0) {
        int b_run  = (lane < 16) ? s_wrun[lane]  : 0;
        int b_act  = (lane < 16) ? s_wact[lane]  : 0;
        int b_tile = (lane < 16) ? s_wtile[lane] : 0;
        const int cur_run = b_run, cur_act = b_act, cur_tile = b_tile;
        #pragma unroll
        for (int off = 1; off <= 8; off <<= 1) {
            const int sr = __shfl_up_sync(0xffffffffu, b_run, off);
            const int sa = __shfl_up_sync(0xffffffffu, b_act, off);
            const int st = __shfl_up_sync(0xffffffffu, b_tile, off);
            if (lane >= off) {
                b_run  += sr;
                b_act  += sa;
                b_tile += st;
            }
        }
        if (lane < 16) {
            s_wrun[lane]  = b_run  - cur_run;
            s_wact[lane]  = b_act  - cur_act;
            s_wtile[lane] = b_tile - cur_tile;
        }
        if (lane == 15) {
            *out_n_act = b_act;
            if (out_n_tiles) *out_n_tiles = b_tile;
        }
    }
    __syncthreads();

    const int run_off = s_wrun[warp] + (w_run - c);
    s_cur[tid] = run_off;
    if (c > 0) {
        const int act_idx = s_wact[warp] + (w_act - is_act);
        act_exp[act_idx] = tid;
        act_off[act_idx] = run_off;
        act_cnt[act_idx] = c;
        if (tile_exp) {
            const int t_base = s_wtile[warp] + (w_tile - nt);
            for (int ti = 0; ti < nt; ++ti) {
                const int p0 = ti * 64;
                tile_exp[t_base + ti] = tid;
                tile_off[t_base + ti] = run_off + p0;
                tile_cnt[t_base + ti] = (p0 + 64 <= c) ? 64 : (c - p0);
            }
        }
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
// Note: EXP_DN_NB = 64 blocks -> stream row0 then row0+1 with 1 block in VGPR at a time (~2x lower VGPRs!)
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

    for (int p0 = 0; p0 < cnt; p0 += 4) {
        const int nt = (p0 + 4 <= cnt) ? 4 : (cnt - p0);
        int32_t tk[4] = {};
        float gw[4] = {};
        for (int m = 0; m < nt; ++m) {
            tk[m] = grp_tk[off + p0 + m];
            gw[m] = grp_w[off + p0 + m];
        }

        // Stream row0 and row0+1 sequentially reusing the same 8 VGPRs (int2 w0..w3)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + r;
            if (row >= MOE_LATENT) break;
            float sum[4] = {};
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int b = lane + it * 32;
                const uint4 qw = *reinterpret_cast<const uint4*>(
                    exp_base + (size_t) row * EXP_DN_QS_ROW_BYTES + (size_t) b * 16);
                const float sc = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) row * EXP_DN_NB + b]);
                const int2 w0 = nc_mxfp4_perm16((int) qw.x);
                const int2 w1 = nc_mxfp4_perm16((int) qw.y);
                const int2 w2 = nc_mxfp4_perm16((int) qw.z);
                const int2 w3 = nc_mxfp4_perm16((int) qw.w);
                for (int m = 0; m < nt; ++m) {
                    const int8_t* xp = moe_h_xq + (size_t) tk[m] * FF_EXP_CARD + b * 32;
                    const float xd   = __ldg(moe_h_xd + (size_t) tk[m] * EXP_DN_NB + b);
                    const int4 ax0 = __ldg(reinterpret_cast<const int4*>(xp));
                    const int4 ax1 = __ldg(reinterpret_cast<const int4*>(xp + 16));
                    int a = nc_dp4a(w0.x, ax0.x, 0);
                    a = nc_dp4a(w0.y, ax1.x, a);
                    a = nc_dp4a(w1.x, ax0.y, a);
                    a = nc_dp4a(w1.y, ax1.y, a);
                    a = nc_dp4a(w2.x, ax0.z, a);
                    a = nc_dp4a(w2.y, ax1.z, a);
                    a = nc_dp4a(w3.x, ax0.w, a);
                    a = nc_dp4a(w3.y, ax1.w, a);
                    sum[m] += sc * xd * (float) a;
                }
            }
            for (int m = 0; m < nt; ++m) {
                const float v = nc_warp_sum(sum[m]);
                if (lane == 0) {
                    const int tok = tk[m] / TOPK;
                    atomicAdd(&upd[(size_t) tok * upd_stride + N + row], gw[m] * v);
                }
            }
        }
    }
}

// Direct-Q8 Expert-Grouped Prefill Split-MXFP4 x Q8_1 sudot4 Up + ReLU^2 -> (moe_h_xq, moe_h_xd):
// Low-VGPR 1-row-at-a-time streaming (doubles WGP occupancy & hides GTT latency!)
// Grid: (FF_EXP_CARD / 32, NEXP), Block: 256 (8 warps, 4 rows/warp = 32 rows/block == 1 Q8_1 block)
static __global__ void k_mxfp4_moe_up_q8_grouped(
    const char* const* __restrict__ ep_up,
    const int32_t* __restrict__ d_n_act,
    const int32_t* __restrict__ act_exp,
    const int32_t* __restrict__ act_off,
    const int32_t* __restrict__ act_cnt,
    const int32_t* __restrict__ grp_tk,
    const int8_t*  __restrict__ lat_xq,    // [B, MOE_LATENT]
    const float*   __restrict__ lat_xd,    // [B, EXP_UP_NB]
    int8_t*        __restrict__ moe_h_xq,  // [B * TOPK, FF_EXP_CARD]
    float*         __restrict__ moe_h_xd) {// [B * TOPK, EXP_DN_NB]
    const int ai = blockIdx.y;
    if (ai >= *d_n_act) return;

    const int blk32 = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int row0  = blk32 * 32 + warp * 4;
    if (row0 >= FF_EXP_CARD) return;

    const int e   = act_exp[ai];
    const int off = act_off[ai];
    const int cnt = act_cnt[ai];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);

    __shared__ float   s_out[4][32];
    __shared__ int32_t s_tk[4];

    for (int p0 = 0; p0 < cnt; p0 += 4) {
        const int nt = (p0 + 4 <= cnt) ? 4 : (cnt - p0);
        if (tid < nt) s_tk[tid] = grp_tk[off + p0 + tid];
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int2 w0{}, w1{}, w2{}, w3{};
            float sc = 0.0f;
            if (lane < EXP_UP_NB) {
                const uint4 qw = *reinterpret_cast<const uint4*>(
                    exp_base + (size_t) (row0 + r) * EXP_UP_QS_ROW_BYTES + (size_t) lane * 16);
                w0 = nc_mxfp4_perm16((int) qw.x);
                w1 = nc_mxfp4_perm16((int) qw.y);
                w2 = nc_mxfp4_perm16((int) qw.z);
                w3 = nc_mxfp4_perm16((int) qw.w);
                sc = e8m0_to_fp32_half(exp_base[EXP_UP_QS_BYTES + (size_t) (row0 + r) * EXP_UP_NB + lane]);
            }
            for (int m = 0; m < nt; ++m) {
                float acc = 0.0f;
                if (lane < EXP_UP_NB) {
                    const int tok = s_tk[m] / TOPK;
                    const int8_t* xp = lat_xq + (size_t) tok * MOE_LATENT + lane * 32;
                    const float xd   = __ldg(lat_xd + (size_t) tok * EXP_UP_NB + lane);
                    const int4 ax0   = __ldg(reinterpret_cast<const int4*>(xp));
                    const int4 ax1   = __ldg(reinterpret_cast<const int4*>(xp + 16));
                    int a = nc_dp4a(w0.x, ax0.x, 0);
                    a = nc_dp4a(w0.y, ax1.x, a);
                    a = nc_dp4a(w1.x, ax0.y, a);
                    a = nc_dp4a(w1.y, ax1.y, a);
                    a = nc_dp4a(w2.x, ax0.z, a);
                    a = nc_dp4a(w2.y, ax1.z, a);
                    a = nc_dp4a(w3.x, ax0.w, a);
                    a = nc_dp4a(w3.y, ax1.w, a);
                    acc = sc * xd * (float) a;
                }
                const float v = nc_warp_sum(acc);
                if (lane == 0) s_out[m][warp * 4 + r] = clamped_relu_sqr(v);
            }
        }
        __syncthreads();

        if (warp < nt) {
            const int32_t tk = s_tk[warp];
            const float val = s_out[warp][lane];
            float amax = fabsf(val);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = nc_shfl_xor(amax, o);
                if (other > amax) amax = other;
            }
            const float dq    = amax * (1.0f / 127.0f);
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            moe_h_xq[(size_t) tk * FF_EXP_CARD + blk32 * 32 + lane] = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) moe_h_xd[(size_t) tk * EXP_DN_NB + blk32] = dq;
        }
        __syncthreads();
    }
}

// Experts of one prefill layer that live in host memory: give up to `cap` of them a staging slot in VRAM. ep_up / ep_dn receive
// the layer's pointer tables with those experts at their slots, src the host slots to copy. Grid = 1, Block = 512 (== NEXP)
static __global__ void k_moe_fetch_plan(
    const int32_t* __restrict__ topk_ids,   // [M]
    int M,
    const char* const* __restrict__ all_up, // [NEXP]
    const char* const* __restrict__ all_dn,
    const char* host_lo,
    const char* host_hi,
    char* stage,                            // [cap, EXP_SLOT_BYTES]
    int cap,
    const char** __restrict__ ep_up,        // [NEXP]
    const char** __restrict__ ep_dn,
    const char** __restrict__ src,          // [cap]
    int32_t* __restrict__ n_src) {
    __shared__ int32_t s_used[NEXP];
    __shared__ int32_t s_n;
    const int e = threadIdx.x;
    s_used[e] = 0;
    if (e == 0) s_n = 0;
    __syncthreads();
    for (int i = e; i < M; i += NEXP) s_used[topk_ids[i]] = 1;
    __syncthreads();
    const char* up = all_up[e];
    const char* dn = all_dn[e];
    if (s_used[e] && up >= host_lo && up < host_hi && dn == up + EXP_UP_BYTES) {
        const int slot = atomicAdd(&s_n, 1);
        if (slot < cap) {
            src[slot] = up;
            up = stage + (size_t) slot * EXP_SLOT_BYTES;
            dn = up + EXP_UP_BYTES;
        }
    }
    ep_up[e] = up;
    ep_dn[e] = dn;
    __syncthreads();
    if (e == 0) *n_src = (s_n < cap) ? s_n : cap;
}

// Copies the planned experts. Few waves and no LDS: while they wait for PCIe the rest of the card stays free.
// Grid = any, Block = 64
static __global__ void k_moe_fetch_copy(
    const char* const* __restrict__ src,
    const int32_t* __restrict__ n_src,
    char* __restrict__ stage) {
    constexpr int UNROLL = 8;
    static_assert(EXP_SLOT_BYTES % 128 == 0, "whole lines");
    constexpr size_t PER_SLOT = EXP_SLOT_BYTES / sizeof(uint4);
    const size_t threads = (size_t) gridDim.x * blockDim.x;
    const size_t me      = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int n = *n_src;
    for (int k = 0; k < n; ++k) {
        const uint4* from = reinterpret_cast<const uint4*>(src[k]);
        uint4* to = reinterpret_cast<uint4*>(stage + (size_t) k * EXP_SLOT_BYTES);
        for (size_t i = me; i < PER_SLOT; i += threads * UNROLL) {
            uint4 v[UNROLL];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const size_t j = i + u * threads;
                if (j < PER_SLOT) v[u] = from[j];
            }
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const size_t j = i + u * threads;
                if (j < PER_SLOT) to[j] = v[u];
            }
        }
    }
}

// 8 MXFP4 values (4 low nibbles, then 4 high ones) times the block scale as fp16. The table holds the high byte of
// (2 * value) / 64 in fp16, whose low byte is always 0, and the scale carries the 64. -0 becomes +0, as in nc_mxfp4_perm16.
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
static __device__ __forceinline__ uint32_t nc_mxfp4_half_hi(uint32_t nib) {
    const uint32_t mag = __builtin_amdgcn_perm(0x32302E2Cu, 0x2A282400u, nib & 0x07070707u);
    return mag | ((nib << 4) & (mag << 2) & 0x80808080u);
}
static __device__ __forceinline__ void nc_mxfp4x8_to_half(uint32_t w, nc_half2v d, uint32_t* out) {
    const uint32_t lo = nc_mxfp4_half_hi(w), hi = nc_mxfp4_half_hi(w >> 4);
    out[0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nc_half2v, __builtin_amdgcn_perm(0u, lo, 0x010C000Cu)) * d);
    out[1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nc_half2v, __builtin_amdgcn_perm(0u, lo, 0x030C020Cu)) * d);
    out[2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nc_half2v, __builtin_amdgcn_perm(0u, hi, 0x010C000Cu)) * d);
    out[3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nc_half2v, __builtin_amdgcn_perm(0u, hi, 0x030C020Cu)) * d);
}

// RDNA3 Wave32 FP16 WMMA Expert-Grouped Split-MXFP4 Up + Clamped ReLU^2:
// Grid: (FF_EXP_CARD / 64, NEXP) = (32, 512), Block: 256 (BM=64, BN=64, BK=64)
static __global__ void __launch_bounds__(256) k_mxfp4_moe_up_wmma_f16_grouped(
    const char* const* __restrict__ ep_up,
    const int32_t*     __restrict__ d_n_act,
    const int32_t*     __restrict__ act_exp,
    const int32_t*     __restrict__ act_off,
    const int32_t*     __restrict__ act_cnt,
    const int32_t*     __restrict__ grp_tk,
    const __half*      __restrict__ lat_f16,    // [B, MOE_LATENT]
    __half*            __restrict__ moe_h_f16) {// [B * TOPK, FF_EXP_CARD]
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int ai = blockIdx.y;
    if (ai >= *d_n_act) return;

    const int tid = threadIdx.x;
    const int e   = act_exp[ai];
    const int off = act_off[ai];
    const int cnt = act_cnt[ai];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);
    const int col0 = blockIdx.x * 64;

    constexpr int LDK = 72;
    __shared__ __align__(16) _Float16 sA[64][LDK];
    __shared__ __align__(16) _Float16 sB[64][LDK];
    __shared__ int32_t s_tk[64];

    using nc_h16 = _Float16 __attribute__((ext_vector_type(16)));
    using nc_h8  = _Float16 __attribute__((ext_vector_type(8)));
    using nc_f8  = float __attribute__((ext_vector_type(8)));

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 1;  // 0..3
    const int warp_n = warp & 1;   // 0..1 (each covers 32 cols = 2 x 16)
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int rq     = tid >> 2;   // 0..63
    const int q4     = tid & 3;    // 0..3
    const int bk_q   = q4 >> 1;    // 0..1 (2 blocks of 32 along BK=64)
    const int hq_q   = q4 & 1;     // 0..1 (half of a 16B MXFP4 block = 8 bytes = 16 elements)

    for (int p0 = 0; p0 < cnt; p0 += 64) {
        const int nt = (p0 + 64 <= cnt) ? 64 : (cnt - p0);
        if (tid < nt) s_tk[tid] = grp_tk[off + p0 + tid];
        __syncthreads();

        nc_f8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < MOE_LATENT; k0 += 64) {
            uint4 a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
            if (rq < nt) {
                const int tok = s_tk[rq] / TOPK;
                const __half* ap = lat_f16 + (size_t) tok * MOE_LATENT + k0 + q4 * 16;
                a0 = *reinterpret_cast<const uint4*>(ap);
                a1 = *reinterpret_cast<const uint4*>(ap + 8);
            }
            *reinterpret_cast<uint4*>(&sA[rq][q4 * 16 + 0]) = a0;
            *reinterpret_cast<uint4*>(&sA[rq][q4 * 16 + 8]) = a1;

            const int blk = (k0 >> 5) + bk_q;
            const int row = col0 + rq;
            uint2 qw;
            __builtin_memcpy(&qw, exp_base + (size_t) row * EXP_UP_QS_ROW_BYTES + (size_t) blk * 16 + hq_q * 8, 8);
            const float sc = e8m0_to_fp32_half(exp_base[EXP_UP_QS_BYTES + (size_t) row * EXP_UP_NB + blk]);
            const int2 w0 = nc_mxfp4_perm16((int) qw.x);
            const int2 w1 = nc_mxfp4_perm16((int) qw.y);
            nc_h8 vlo, vhi;
            vlo[0] = (_Float16) ((float) (int8_t) (w0.x & 0xFF) * sc);
            vlo[1] = (_Float16) ((float) (int8_t) ((w0.x >> 8) & 0xFF) * sc);
            vlo[2] = (_Float16) ((float) (int8_t) ((w0.x >> 16) & 0xFF) * sc);
            vlo[3] = (_Float16) ((float) (int8_t) (w0.x >> 24) * sc);
            vlo[4] = (_Float16) ((float) (int8_t) (w1.x & 0xFF) * sc);
            vlo[5] = (_Float16) ((float) (int8_t) ((w1.x >> 8) & 0xFF) * sc);
            vlo[6] = (_Float16) ((float) (int8_t) ((w1.x >> 16) & 0xFF) * sc);
            vlo[7] = (_Float16) ((float) (int8_t) (w1.x >> 24) * sc);
            vhi[0] = (_Float16) ((float) (int8_t) (w0.y & 0xFF) * sc);
            vhi[1] = (_Float16) ((float) (int8_t) ((w0.y >> 8) & 0xFF) * sc);
            vhi[2] = (_Float16) ((float) (int8_t) ((w0.y >> 16) & 0xFF) * sc);
            vhi[3] = (_Float16) ((float) (int8_t) (w0.y >> 24) * sc);
            vhi[4] = (_Float16) ((float) (int8_t) (w1.y & 0xFF) * sc);
            vhi[5] = (_Float16) ((float) (int8_t) ((w1.y >> 8) & 0xFF) * sc);
            vhi[6] = (_Float16) ((float) (int8_t) ((w1.y >> 16) & 0xFF) * sc);
            vhi[7] = (_Float16) ((float) (int8_t) (w1.y >> 24) * sc);
            *reinterpret_cast<uint4*>(&sB[rq][bk_q * 32 + hq_q * 8])      = __builtin_bit_cast(uint4, vlo);
            *reinterpret_cast<uint4*>(&sB[rq][bk_q * 32 + 16 + hq_q * 8]) = __builtin_bit_cast(uint4, vhi);
            __syncthreads();

            if (warp_m * 16 < nt) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    nc_h16 a, b0, b1;
                    __builtin_memcpy(&a,  &sA[warp_m * 16 + l16][kk], sizeof(a));
                    __builtin_memcpy(&b0, &sB[warp_n * 32 + l16][kk], sizeof(b0));
                    __builtin_memcpy(&b1, &sB[warp_n * 32 + 16 + l16][kk], sizeof(b1));
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc1);
                }
            }
            __syncthreads();
        }

        const int c0 = col0 + warp_n * 32 + l16;
        const int c1 = c0 + 16;
        #pragma unroll
        for (int e_i = 0; e_i < 8; ++e_i) {
            const int m = warp_m * 16 + 2 * e_i + hi;
            if (m < nt) {
                const int32_t tk = s_tk[m];
                const _Float16 h0 = (_Float16) clamped_relu_sqr(acc0[e_i]);
                const _Float16 h1 = (_Float16) clamped_relu_sqr(acc1[e_i]);
                moe_h_f16[(size_t) tk * FF_EXP_CARD + c0] = *reinterpret_cast<const __half*>(&h0);
                moe_h_f16[(size_t) tk * FF_EXP_CARD + c1] = *reinterpret_cast<const __half*>(&h1);
            }
        }
        if (p0 + 64 < cnt) __syncthreads();
    }
#else
    (void) ep_up; (void) d_n_act; (void) act_exp; (void) act_off; (void) act_cnt;
    (void) grp_tk; (void) lat_f16; (void) moe_h_f16;
#endif
}

// RDNA3 Wave32 FP16 WMMA Expert-Grouped Split-MXFP4 Down + Weighted Accum:
// Grid: (MOE_LATENT / 64, NEXP) = (12, 512), Block: 256 (BM=64, BN=64, BK=64)
static __global__ void __launch_bounds__(256) k_mxfp4_moe_down_wmma_f16_grouped(
    const char* const* __restrict__ ep_dn,
    const int32_t*     __restrict__ d_n_act,
    const int32_t*     __restrict__ act_exp,
    const int32_t*     __restrict__ act_off,
    const int32_t*     __restrict__ act_cnt,
    const int32_t*     __restrict__ grp_tk,
    const float*       __restrict__ grp_w,
    const __half*      __restrict__ moe_h_f16,  // [B * TOPK, FF_EXP_CARD]
    float*             __restrict__ upd,        // [B, upd_stride]
    int upd_stride) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int ai = blockIdx.y;
    if (ai >= *d_n_act) return;

    const int tid = threadIdx.x;
    const int e   = act_exp[ai];
    const int off = act_off[ai];
    const int cnt = act_cnt[ai];
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);
    const int col0 = blockIdx.x * 64;

    constexpr int LDK = 72;
    __shared__ __align__(16) _Float16 sA[64][LDK];
    __shared__ __align__(16) _Float16 sB[64][LDK];
    __shared__ int32_t s_tk[64];
    __shared__ float   s_gw[64];

    using nc_h16 = _Float16 __attribute__((ext_vector_type(16)));
    using nc_h8  = _Float16 __attribute__((ext_vector_type(8)));
    using nc_f8  = float __attribute__((ext_vector_type(8)));

    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int rq     = tid >> 2;
    const int q4     = tid & 3;
    const int bk_q   = q4 >> 1;
    const int hq_q   = q4 & 1;

    for (int p0 = 0; p0 < cnt; p0 += 64) {
        const int nt = (p0 + 64 <= cnt) ? 64 : (cnt - p0);
        if (tid < nt) {
            s_tk[tid] = grp_tk[off + p0 + tid];
            s_gw[tid] = grp_w[off + p0 + tid];
        }
        __syncthreads();

        nc_f8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        nc_f8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < FF_EXP_CARD; k0 += 64) {
            uint4 a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
            if (rq < nt) {
                const __half* ap = moe_h_f16 + (size_t) s_tk[rq] * FF_EXP_CARD + k0 + q4 * 16;
                a0 = *reinterpret_cast<const uint4*>(ap);
                a1 = *reinterpret_cast<const uint4*>(ap + 8);
            }
            *reinterpret_cast<uint4*>(&sA[rq][q4 * 16 + 0]) = a0;
            *reinterpret_cast<uint4*>(&sA[rq][q4 * 16 + 8]) = a1;

            const int blk = (k0 >> 5) + bk_q;
            const int row = col0 + rq;
            uint2 qw;
            __builtin_memcpy(&qw, exp_base + (size_t) row * EXP_DN_QS_ROW_BYTES + (size_t) blk * 16 + hq_q * 8, 8);
            const float sc = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) row * EXP_DN_NB + blk]);
            const int2 w0 = nc_mxfp4_perm16((int) qw.x);
            const int2 w1 = nc_mxfp4_perm16((int) qw.y);
            nc_h8 vlo, vhi;
            vlo[0] = (_Float16) ((float) (int8_t) (w0.x & 0xFF) * sc);
            vlo[1] = (_Float16) ((float) (int8_t) ((w0.x >> 8) & 0xFF) * sc);
            vlo[2] = (_Float16) ((float) (int8_t) ((w0.x >> 16) & 0xFF) * sc);
            vlo[3] = (_Float16) ((float) (int8_t) (w0.x >> 24) * sc);
            vlo[4] = (_Float16) ((float) (int8_t) (w1.x & 0xFF) * sc);
            vlo[5] = (_Float16) ((float) (int8_t) ((w1.x >> 8) & 0xFF) * sc);
            vlo[6] = (_Float16) ((float) (int8_t) ((w1.x >> 16) & 0xFF) * sc);
            vlo[7] = (_Float16) ((float) (int8_t) (w1.x >> 24) * sc);
            vhi[0] = (_Float16) ((float) (int8_t) (w0.y & 0xFF) * sc);
            vhi[1] = (_Float16) ((float) (int8_t) ((w0.y >> 8) & 0xFF) * sc);
            vhi[2] = (_Float16) ((float) (int8_t) ((w0.y >> 16) & 0xFF) * sc);
            vhi[3] = (_Float16) ((float) (int8_t) (w0.y >> 24) * sc);
            vhi[4] = (_Float16) ((float) (int8_t) (w1.y & 0xFF) * sc);
            vhi[5] = (_Float16) ((float) (int8_t) ((w1.y >> 8) & 0xFF) * sc);
            vhi[6] = (_Float16) ((float) (int8_t) ((w1.y >> 16) & 0xFF) * sc);
            vhi[7] = (_Float16) ((float) (int8_t) (w1.y >> 24) * sc);
            *reinterpret_cast<uint4*>(&sB[rq][bk_q * 32 + hq_q * 8])      = __builtin_bit_cast(uint4, vlo);
            *reinterpret_cast<uint4*>(&sB[rq][bk_q * 32 + 16 + hq_q * 8]) = __builtin_bit_cast(uint4, vhi);
            __syncthreads();

            if (warp_m * 16 < nt) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    nc_h16 a, b0, b1;
                    __builtin_memcpy(&a,  &sA[warp_m * 16 + l16][kk], sizeof(a));
                    __builtin_memcpy(&b0, &sB[warp_n * 32 + l16][kk], sizeof(b0));
                    __builtin_memcpy(&b1, &sB[warp_n * 32 + 16 + l16][kk], sizeof(b1));
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc1);
                }
            }
            __syncthreads();
        }

        const int c0 = col0 + warp_n * 32 + l16;
        const int c1 = c0 + 16;
        #pragma unroll
        for (int e_i = 0; e_i < 8; ++e_i) {
            const int m = warp_m * 16 + 2 * e_i + hi;
            if (m < nt) {
                const int tok = s_tk[m] / TOPK;
                const float gw = s_gw[m];
                atomicAdd(&upd[(size_t) tok * upd_stride + N + c0], gw * acc0[e_i]);
                atomicAdd(&upd[(size_t) tok * upd_stride + N + c1], gw * acc1[e_i]);
            }
        }
        if (p0 + 64 < cnt) __syncthreads();
    }
#else
    (void) ep_dn; (void) d_n_act; (void) act_exp; (void) act_off; (void) act_cnt;
    (void) grp_tk; (void) grp_w; (void) moe_h_f16; (void) upd; (void) upd_stride;
#endif
}
#endif

// One tile (up to 64 tokens) of one expert on RDNA3, with fp16 WMMA. Up: clamped ReLU^2 into moe_h. Down: weighted sum into upd.
// Each of the 8 waves takes 32 of the 256 weight rows and all tokens, so a tile that is not full keeps every wave equally busy.
// The next 64 columns load while the current ones multiply.
// Grid: (rows / MOE_TILE_ROWS, tiles), Block: 256
constexpr int MOE_TILE_ROWS = 256;
template <bool Up>
static __global__ void __launch_bounds__(256) k_mxfp4_moe_wmma_tile(
    const char* const* __restrict__ ep,        // up or down weights per expert
    const int32_t*     __restrict__ d_n_tiles,
    const int32_t*     __restrict__ tile_exp,
    const int32_t*     __restrict__ tile_off,
    const int32_t*     __restrict__ tile_cnt,
    const int32_t*     __restrict__ grp_tk,
    const float*       __restrict__ grp_w,     // Down
    const __half*      __restrict__ x,         // Up: [B, MOE_LATENT]. Down: [B * TOPK, FF_EXP_CARD]
    __half*            __restrict__ moe_h,     // Up: [B * TOPK, FF_EXP_CARD]
    float*             __restrict__ upd,       // Down: [B, upd_stride]
    int upd_stride) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int ROWS = Up ? FF_EXP_CARD : MOE_LATENT, K = Up ? MOE_LATENT : FF_EXP_CARD;
    constexpr int NB = K / 32, BM = 64, BN = MOE_TILE_ROWS, BK = 64, LDK = BK + 8;
    constexpr size_t ROW_BYTES = (size_t) NB * 16, QS_BYTES = (size_t) ROWS * ROW_BYTES;
    static_assert(ROWS % BN == 0 && K % BK == 0, "tile layout");
    const int ti = blockIdx.y;
    if (ti >= *d_n_tiles) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int off = tile_off[ti], nt = tile_cnt[ti], row0 = blockIdx.x * BN;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(ep[tile_exp[ti]]);

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];
    __shared__ int32_t s_tk[BM];
    if (tid < nt) s_tk[tid] = grp_tk[off + tid];
    __syncthreads();

    // a thread holds 32 weights of two rows, and one of the first 128 threads 32 inputs of a token as well
    const int r = tid >> 1, half = tid & 1;
    const bool loads_x = r < nt;
    const uint4*   xp = loads_x ? reinterpret_cast<const uint4*>(x + (size_t) (Up ? s_tk[r] / TOPK : s_tk[r]) * K + half * 32) : nullptr;
    const uint8_t* qp = W + (size_t) (row0 + r) * ROW_BYTES + half * 16;
    const uint8_t* sp = W + QS_BYTES + (size_t) (row0 + r) * NB + half;
    uint4 a[4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}, qw[2];
    uint8_t sc[2];
    auto load = [&](int k0) {
        if (loads_x) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = xp[(k0 >> 3) + i];
        }
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            qw[z] = *reinterpret_cast<const uint4*>(qp + z * 128 * ROW_BYTES + (k0 >> 1));
            sc[z] = sp[z * 128 * NB + (k0 >> 5)];
        }
    };
    auto store = [&]() {
        if (r < BM) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(&sA[r][half * 32 + i * 8]) = a[i];
        }
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            const _Float16 s64 = (_Float16) (e8m0_to_fp32_half(sc[z]) * 64.0f);
            const nc_half2v d = {s64, s64};
            uint32_t o[4][4];
            nc_mxfp4x8_to_half(qw[z].x, d, o[0]);
            nc_mxfp4x8_to_half(qw[z].y, d, o[1]);
            nc_mxfp4x8_to_half(qw[z].z, d, o[2]);
            nc_mxfp4x8_to_half(qw[z].w, d, o[3]);
            uint4* p = reinterpret_cast<uint4*>(&sB[z * 128 + r][half * 32]);
            p[0] = make_uint4(o[0][0], o[0][1], o[1][0], o[1][1]);
            p[1] = make_uint4(o[2][0], o[2][1], o[3][0], o[3][1]);
            p[2] = make_uint4(o[0][2], o[0][3], o[1][2], o[1][3]);
            p[3] = make_uint4(o[2][2], o[2][3], o[3][2], o[3][3]);
        }
    };
    auto run = [&](auto pieces) {
        constexpr int NM = decltype(pieces)::value;   // 16-token pieces in this tile
        nc_float8v acc[NM][2];
        #pragma unroll
        for (int i = 0; i < 2 * NM; ++i) acc[i >> 1][i & 1] = nc_float8v{0, 0, 0, 0, 0, 0, 0, 0};
        load(0);
        store();
        __syncthreads();
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool more = k0 + BK < K;
            if (more) load(k0 + BK);
            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                nc_half16v b[2];
                __builtin_memcpy(&b[0], &sB[wave * 32 + l16][ks], sizeof(b[0]));
                __builtin_memcpy(&b[1], &sB[wave * 32 + 16 + l16][ks], sizeof(b[1]));
                #pragma unroll
                for (int i = 0; i < NM; ++i) {
                    nc_half16v af;
                    __builtin_memcpy(&af, &sA[i * 16 + l16][ks], sizeof(af));
                    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b[0], acc[i][0]);
                    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b[1], acc[i][1]);
                }
            }
            if (more) {
                __syncthreads();
                store();
                __syncthreads();
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = row0 + (wave * 2 + j) * 16 + l16;
            #pragma unroll
            for (int i = 0; i < NM; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = i * 16 + 2 * e + hi;
                    if (m >= nt) continue;
                    if constexpr (Up) {
                        const _Float16 h = (_Float16) clamped_relu_sqr(acc[i][j][e]);
                        moe_h[(size_t) s_tk[m] * FF_EXP_CARD + row] = *reinterpret_cast<const __half*>(&h);
                    } else {
                        atomicAdd(&upd[(size_t) (s_tk[m] / TOPK) * upd_stride + N + row], grp_w[off + m] * acc[i][j][e]);
                    }
                }
            }
        }
    };
    const int pieces = (nt + 15) >> 4;
    if (pieces <= 1)      run(std::integral_constant<int, 1>{});
    else if (pieces == 2) run(std::integral_constant<int, 2>{});
    else if (pieces == 3) run(std::integral_constant<int, 3>{});
    else                  run(std::integral_constant<int, 4>{});
#else
    (void) ep; (void) d_n_tiles; (void) tile_exp; (void) tile_off; (void) tile_cnt; (void) grp_tk; (void) grp_w;
    (void) x; (void) moe_h; (void) upd; (void) upd_stride;
#endif
}

// The down half of k_mxfp4_moe_wmma_tile for a short prompt, whose experts have a few tokens each. That kernel keeps 256 weight
// rows of a tile in 46 KB of LDS, so few tiles run at once. Here a wave reads 32 rows and a quarter of the columns itself.
// Per layer, 65 tokens: 507 -> 308 us; 275: 742 -> 618 us; no gain from about 512 (RX 7900 XTX).
// Grid: (MOE_LATENT / 64, tiles), Block: 256
static __global__ void __launch_bounds__(256) k_mxfp4_moe_down_short(
    const char* const* __restrict__ ep_dn,
    const int32_t*     __restrict__ d_n_tiles,
    const int32_t*     __restrict__ tile_exp,
    const int32_t*     __restrict__ tile_off,
    const int32_t*     __restrict__ tile_cnt,
    const int32_t*     __restrict__ grp_tk,
    const float*       __restrict__ grp_w,
    const __half*      __restrict__ moe_h,     // [B * TOPK, FF_EXP_CARD]
    float*             __restrict__ upd,       // [B, upd_stride]
    int upd_stride) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int K = FF_EXP_CARD, BK = 32, KW = 4, RW = 2, NR = 2;   // waves over the columns and over the rows, 16-row pieces of a wave
    constexpr size_t ROW_BYTES = (size_t) EXP_DN_NB * 16;
    static_assert(MOE_LATENT % (RW * NR * 16) == 0 && K % (KW * BK) == 0, "tile layout");
    const int ti = blockIdx.y;
    if (ti >= *d_n_tiles) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int rw = wave / KW, kw = wave % KW, k_begin = K / KW * kw, k_end = k_begin + K / KW;
    const int off = tile_off[ti], nt = tile_cnt[ti], row0 = (blockIdx.x * RW + rw) * NR * 16;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(ep_dn[tile_exp[ti]]);
    __shared__ float part[RW][4][NR][8][32];

    auto run = [&](auto pieces) {
        constexpr int NM = decltype(pieces)::value;   // 16-token pieces in this tile
        const __half* xp[NM];
        #pragma unroll
        for (int i = 0; i < NM; ++i) xp[i] = moe_h + (size_t) grp_tk[off + min(16 * i + l16, nt - 1)] * K;
        struct Cols {   // 32 columns of this lane's tokens and rows
            nc_half16v x[NM][2];
            uint4      q[NR];
            uint8_t    e[NR];
        };
        auto load = [&](Cols& c, int k) {
            #pragma unroll
            for (int i = 0; i < NM; ++i) {
                c.x[i][0] = *reinterpret_cast<const nc_half16v*>(xp[i] + k);
                c.x[i][1] = *reinterpret_cast<const nc_half16v*>(xp[i] + k + 16);
            }
            #pragma unroll
            for (int j = 0; j < NR; ++j) {
                const size_t row = (size_t) (row0 + 16 * j + l16);
                c.q[j] = *reinterpret_cast<const uint4*>(W + row * ROW_BYTES + (k >> 1));
                c.e[j] = W[EXP_DN_QS_BYTES + row * EXP_DN_NB + (k >> 5)];
            }
        };
        nc_float8v acc[NM][NR];
        #pragma unroll
        for (int i = 0; i < NM * NR; ++i) acc[i / NR][i % NR] = nc_float8v{0, 0, 0, 0, 0, 0, 0, 0};
        Cols cur, next;
        load(cur, k_begin);
        for (int k = k_begin; k < k_end; k += BK) {
            if (k + BK < k_end) load(next, k + BK);
            uint32_t w[2][NR][8];   // columns 0..15 are the low nibbles, 16..31 the high ones
            #pragma unroll
            for (int j = 0; j < NR; ++j) {
                const _Float16 s64 = (_Float16) (e8m0_to_fp32_half(cur.e[j]) * 64.0f);
                const nc_half2v d = {s64, s64};
                const uint32_t q[4] = {cur.q[j].x, cur.q[j].y, cur.q[j].z, cur.q[j].w};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t o[4];
                    nc_mxfp4x8_to_half(q[g], d, o);
                    w[0][j][2 * g] = o[0]; w[0][j][2 * g + 1] = o[1];
                    w[1][j][2 * g] = o[2]; w[1][j][2 * g + 1] = o[3];
                }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int j = 0; j < NR; ++j) {
                    nc_half16v b;
                    __builtin_memcpy(&b, w[h][j], sizeof(b));
                    #pragma unroll
                    for (int i = 0; i < NM; ++i) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur.x[i][h], b, acc[i][j]);
                }
            }
            cur = next;
        }
        for (int turn = 0; turn < KW; ++turn) {
            if (kw == turn) {
                #pragma unroll
                for (int i = 0; i < NM * NR; ++i) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float& sum = part[rw][i / NR][i % NR][e][lane];
                        sum = (turn ? sum : 0.0f) + acc[i / NR][i % NR][e];
                    }
                }
            }
            __syncthreads();
        }
        if (kw != 0) return;
        #pragma unroll
        for (int i = 0; i < NM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = 16 * i + 2 * e + hi;
                if (m >= nt) continue;
                float* out = upd + (size_t) (grp_tk[off + m] / TOPK) * upd_stride + N + row0 + l16;
                #pragma unroll
                for (int j = 0; j < NR; ++j) atomicAdd(out + 16 * j, grp_w[off + m] * part[rw][i][j][e][lane]);
            }
        }
    };
    const int pieces = (nt + 15) >> 4;
    if (pieces <= 1)      run(std::integral_constant<int, 1>{});
    else if (pieces == 2) run(std::integral_constant<int, 2>{});
    else if (pieces == 3) run(std::integral_constant<int, 3>{});
    else                  run(std::integral_constant<int, 4>{});
#else
    (void) ep_dn; (void) d_n_tiles; (void) tile_exp; (void) tile_off; (void) tile_cnt; (void) grp_tk; (void) grp_w;
    (void) moe_h; (void) upd; (void) upd_stride;
#endif
}

// =============================================================================
// Native NemoChonk MTP (MistralLarge5MTP, 1 single-stream layer) Helper Kernels
// =============================================================================

// Grid: B, Block: 512 (6 elements/thread = 3072 == N; 16 warps x 2 blks/warp = 96 Q8_1 blks)
template <bool IS_EMBD>
static __global__ void k_mtp_prep_in_batch(
    const uint8_t* __restrict__ embd_q8,   // [VOCAB, N] raw Q8_0 (used when IS_EMBD)
    const int32_t* __restrict__ token_ids, // [B] (used when IS_EMBD)
    const float*   __restrict__ h_in,      // [B, N] (used when !IS_EMBD)
    const float*   __restrict__ norm_w,    // [N] norm_e or norm_h
    float eps,
    float*         __restrict__ out_f32,   // nullable [B, N]
    int8_t*        __restrict__ out_xq,    // [B, N]
    float*         __restrict__ out_xd) {  // [B, N / 32]
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v[6];
    float ss = 0.0f;
    if constexpr (IS_EMBD) {
        const int tok = token_ids[t];
        const uint8_t* row = embd_q8 + (size_t) tok * ((size_t) (N / 32) * 34);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int b = k * 16 + warp;
            const int i = b * 32 + lane;
            const uint8_t* bp = row + (size_t) b * 34;
            uint16_t d16;
            __builtin_memcpy(&d16, bp, 2);
            const float d = nc_fp16_bits_to_f32(d16);
            const int8_t q = reinterpret_cast<const int8_t*>(bp + 2)[lane];
            const float x = d * (float) q;
            v[k] = x;
            ss += x * x;
        }
    } else {
        const float* hp = h_in + (size_t) t * N;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int b = k * 16 + warp;
            const int i = b * 32 + lane;
            const float x = hp[i];
            v[k] = x;
            ss += x * x;
        }
    }

    const float inv = rsqrtf(nc_block_sum_512(ss) / (float) N + eps);
    float*  dst_f = out_f32 ? (out_f32 + (size_t) t * N) : nullptr;
    int8_t* dst_q = out_xq + (size_t) t * N;
    float*  dst_d = out_xd + (size_t) t * (N >> 5);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int b = k * 16 + warp;
        const int i = b * 32 + lane;
        const float y = v[k] * inv * norm_w[i];
        if (dst_f) dst_f[i] = y;
        float amax = fabsf(y);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        dst_q[i] = (int8_t) __float2int_rn(y * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
        if (lane == 0) dst_d[b] = amax * (1.0f / 127.0f);
    }
}

// Gather shifted (token, hidden) pairs for MTP prefill chunk without redundant D2D copies.
// If p0 == 0: out_h[t] = pf_h[t] for t in [0, B_mtp).
// If p0 > 0:  out_h[0] = h_prev; out_h[t] = pf_h[t - 1] for t in [1, B_mtp).
static __global__ void k_mtp_gather_shifted_h(
    const float* __restrict__ h_prev,
    const float* __restrict__ pf_h,
    float*       __restrict__ out_h,
    bool has_prev) {
    const int t = blockIdx.x;
    const float* src = has_prev ? ((t == 0) ? h_prev : (pf_h + (size_t) (t - 1) * N))
                                : (pf_h + (size_t) t * N);
    float* dst = out_h + (size_t) t * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// B-Block Parallel FP32 P2P Sum of mtp_linear halves -> attn_norm + Q8_1 (KV-only batched MTP sync)
// Grid: B_sync, Block: 1024
static __global__ void k_p2p_allreduce_f32_mtp_init_kv_batch_bblk(
    const float* __restrict__ upd,
    const float* __restrict__ norm0,
    int8_t*      __restrict__ out0_xq,
    float*       __restrict__ out0_xd,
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* p_dst = peer_buf + slot * (size_t) slot_stride + (size_t) t * N;
    const float* m_src = my_buf + slot * (size_t) slot_stride + (size_t) t * N;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride + t;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride + t;

    const float* u_tok = upd + (size_t) t * N;
    if (tid < (N >> 2)) {
        nc_sys_store_f4_rlx(p_dst + (tid << 2), *reinterpret_cast<const float4*>(u_tok + (tid << 2)));
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
        const float lv = u_tok[i];
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
        const float u = (card == 0) ? (lv + rp) : (rp + lv);
        rv[k] = u;
        ss += u * u;
    }

    __shared__ float s_ss[32];
    const float w = nc_warp_sum(ss);
    if (lane == 0) s_ss[warp] = w;
    __syncthreads();
    if (warp == 0) {
        const float tot = nc_warp_sum(s_ss[lane]);
        if (lane == 0) s_ss[0] = rsqrtf(tot / (float) N + eps);
    }
    __syncthreads();
    const float inv = s_ss[0];

    int8_t* dq0 = out0_xq + (size_t) t * N;
    float*  dd0 = out0_xd + (size_t) t * (N >> 5);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int b = k * 32 + warp;
        const int i = b * 32 + lane;
        const float v0 = rv[k] * inv * norm0[i];
        float a0 = fabsf(v0);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a0 = fmaxf(a0, nc_shfl_xor(a0, o));
        dq0[i] = (int8_t) __float2int_rn(v0 * ((a0 > 0.0f) ? (127.0f / a0) : 0.0f));
        if (lane == 0) dd0[b] = a0 * (1.0f / 127.0f);
    }
}

// 1-Block P2P Sum of mtp_linear halves -> mtp_res[N] + BOTH attn_norm and pre_exp_norm (B=1)
static __global__ void k_p2p_allreduce_f32_mtp_init_1blk(
    float*       __restrict__ res,
    const float* __restrict__ upd,
    const float* __restrict__ norm0,
    float*       __restrict__ out0_f32,
    int8_t*      __restrict__ out0_xq,
    float*       __restrict__ out0_xd,
    const float* __restrict__ norm1,
    float*       __restrict__ out1_f32,
    int8_t*      __restrict__ out1_xq,
    float*       __restrict__ out1_xd,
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
    const uint64_t slot = tag & 1ULL;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* p_dst = peer_buf + slot * (size_t) slot_stride;
    const float* m_src = my_buf + slot * (size_t) slot_stride;
    uint64_t* p_flag = peer_fl + slot * (size_t) fl_stride;
    const uint64_t* m_flag = my_fl + slot * (size_t) fl_stride;

    float rv[3];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = (k * 32 + warp) * 32 + lane;
        const float v = upd[i];
        rv[k] = v;
        nc_sys_store_f32_rlx(p_dst + i, v);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
                break;
            }
        }
#endif
    }
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = (k * 32 + warp) * 32 + lane;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const float rp = __hip_atomic_load(m_src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const float rp = *reinterpret_cast<const volatile float*>(m_src + i);
#endif
        const float u = (card == 0) ? (rv[k] + rp) : (rp + rv[k]);
        res[i] = u;
        rv[k] = u;
        ss += u * u;
    }

    __shared__ float s_ss[32];
    const float w = nc_warp_sum(ss);
    if (lane == 0) s_ss[warp] = w;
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
        const float base = rv[k] * inv;
        const float v0 = base * norm0[i];
        const float v1 = base * norm1[i];
        out0_f32[i] = v0;
        out1_f32[i] = v1;
        float a0 = fabsf(v0), a1 = fabsf(v1);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, nc_shfl_xor(a0, o));
            a1 = fmaxf(a1, nc_shfl_xor(a1, o));
        }
        out0_xq[i] = (int8_t) __float2int_rn(v0 * ((a0 > 0.0f) ? (127.0f / a0) : 0.0f));
        out1_xq[i] = (int8_t) __float2int_rn(v1 * ((a1 > 0.0f) ? (127.0f / a1) : 0.0f));
        if (lane == 0) {
            out0_xd[b] = a0 * (1.0f / 127.0f);
            out1_xd[b] = a1 * (1.0f / 127.0f);
        }
    }
}

// Batched init from allreduced upd -> res + BOTH attn_norm and pre_exp_norm (Grid = B, Block = 512)
static __global__ void k_mtp_init_norms_batch(
    float*       __restrict__ res,
    const float* __restrict__ upd,
    const float* __restrict__ norm0,
    float*       __restrict__ out0_f32,
    int8_t*      __restrict__ out0_xq,
    float*       __restrict__ out0_xd,
    const float* __restrict__ norm1,
    float*       __restrict__ out1_f32,
    int8_t*      __restrict__ out1_xq,
    float*       __restrict__ out1_xd,
    float eps) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* dst_r = res + (size_t) t * N;
    const float* src_u = upd + (size_t) t * N;
    float rv[6];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int b = k * 16 + warp;
        const int i = b * 32 + lane;
        const float u = src_u[i];
        dst_r[i] = u;
        rv[k] = u;
        ss += u * u;
    }
    const float inv = rsqrtf(nc_block_sum_512(ss) / (float) N + eps);
    float*  df0 = out0_f32 + (size_t) t * N; int8_t* dq0 = out0_xq ? (out0_xq + (size_t) t * N) : nullptr; float* dd0 = out0_xd ? (out0_xd + (size_t) t * (N >> 5)) : nullptr;
    float*  df1 = out1_f32 + (size_t) t * N; int8_t* dq1 = out1_xq ? (out1_xq + (size_t) t * N) : nullptr; float* dd1 = out1_xd ? (out1_xd + (size_t) t * (N >> 5)) : nullptr;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int b = k * 16 + warp;
        const int i = b * 32 + lane;
        const float base = rv[k] * inv;
        const float v0 = base * norm0[i];
        const float v1 = base * norm1[i];
        df0[i] = v0; df1[i] = v1;
        if (dq0) {
            float a0 = fabsf(v0);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a0 = fmaxf(a0, nc_shfl_xor(a0, o));
            dq0[i] = (int8_t) __float2int_rn(v0 * ((a0 > 0.0f) ? (127.0f / a0) : 0.0f));
            if (lane == 0) dd0[b] = a0 * (1.0f / 127.0f);
        }
        if (dq1) {
            float a1 = fabsf(v1);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a1 = fmaxf(a1, nc_shfl_xor(a1, o));
            dq1[i] = (int8_t) __float2int_rn(v1 * ((a1 > 0.0f) ? (127.0f / a1) : 0.0f));
            if (lane == 0) dd1[b] = a1 * (1.0f / 127.0f);
        }
    }
}

// 1-Block P2P Sum of upd -> res[i] += u + RMSNorm(res, norm_w) -> out_f32 + Q8_1 (B=1)
static __global__ void k_p2p_allreduce_f32_res_rmsnorm_1blk(
    float*       __restrict__ res,
    const float* __restrict__ upd,
    const float* __restrict__ norm_w,
    float eps,
    float*       __restrict__ out_f32,
    int8_t*      __restrict__ out_xq,
    float*       __restrict__ out_xd,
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
    if (*reinterpret_cast<const volatile uint32_t*>(d_err) & 1u) return;
    const uint64_t tag  = (*d_seq) * P2P_AR_TAG_STRIDE + (uint64_t) call_id + 1ULL;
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
        nc_sys_store_f32_rlx(p_dst + i, v);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        nc_sys_store_u64(p_flag, tag);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        const long long t0 = wall_clock64();
        while (nc_sys_load_u64(m_flag) != tag) {
            if (wall_clock64() - t0 > 1000000000LL) {
                atomicCAS(d_err, 0u, 1u | ((uint32_t) (call_id + 1) << 8));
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
        const float r  = res[i] + u;
        res[i] = r;
        rv[k]  = r;
        ss += r * r;
    }

    __shared__ float s_ss[32];
    const float w = nc_warp_sum(ss);
    if (lane == 0) s_ss[warp] = w;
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
        const float y = rv[k] * inv * norm_w[i];
        out_f32[i] = y;
        float amax = fabsf(y);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        out_xq[i] = (int8_t) __float2int_rn(y * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
        if (lane == 0) out_xd[b] = amax * (1.0f / 127.0f);
    }
}

// Single-stream Residual Add + RMSNorm + Q8_1 (Grid = B, Block = 512)
static __global__ void k_res_add_rmsnorm_q8_batch(
    float*       __restrict__ res,        // [B, N]
    const float* __restrict__ upd,        // [B, upd_stride]
    int upd_stride,
    const float* __restrict__ norm_w,     // [N]
    float eps,
    float*       __restrict__ out_f32,    // [B, N]
    int8_t*      __restrict__ out_xq,     // nullable [B, N]
    float*       __restrict__ out_xd) {   // nullable [B, N / 32]
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* dst_r = res + (size_t) t * N;
    const float* src_u = upd + (size_t) t * upd_stride;
    float rv[6];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int b = k * 16 + warp;
        const int i = b * 32 + lane;
        const float r = dst_r[i] + src_u[i];
        dst_r[i] = r;
        rv[k] = r;
        ss += r * r;
    }
    const float inv = rsqrtf(nc_block_sum_512(ss) / (float) N + eps);
    float*  df = out_f32 + (size_t) t * N;
    int8_t* dq = out_xq ? (out_xq + (size_t) t * N) : nullptr;
    float*  dd = out_xd ? (out_xd + (size_t) t * (N >> 5)) : nullptr;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int b = k * 16 + warp;
        const int i = b * 32 + lane;
        const float y = rv[k] * inv * norm_w[i];
        df[i] = y;
        if (dq) {
            float amax = fabsf(y);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
            dq[i] = (int8_t) __float2int_rn(y * ((amax > 0.0f) ? (127.0f / amax) : 0.0f));
            if (lane == 0) dd[b] = amax * (1.0f / 127.0f);
        }
    }
}

// ============================================================================
// Phase 2A: Deterministic Fast 11+11+10-bit Radix Top-2048 (float4 + SMEM cache)
// ============================================================================
template <int N_BINS>
__device__ __forceinline__ void nc_find_bin_desc(
    const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in,
    uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) { chosen = (uint32_t) (bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t nc_warp_inc_scan32(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// Grid = B, Block = 256 -> deterministic ascending index order, lowest-index tie-breaking
static __global__ void __launch_bounds__(256, 4) k_indexer_topk_det_fast(
    const float* __restrict__ scores_all,  // [B, max_nkv]
    int pos0,
    int max_nkv,
    int32_t* __restrict__ out_topk) {      // [B, IDX_TOP_K]
    const int t      = blockIdx.x;
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int kv_len = pos0 + t + 1;
    int32_t* dst = out_topk + (size_t) t * IDX_TOP_K;

    if (kv_len <= IDX_TOP_K) {
        for (int i = tid; i < IDX_TOP_K; i += 256) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores_all + (size_t) t * max_nkv;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t) s_row & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[nc_float_to_ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[nc_float_to_ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[nc_float_to_ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[nc_float_to_ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[nc_float_to_ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[nc_float_to_ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();

    nc_find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t) IDX_TOP_K, s_bin, s_rem, s_cnt);
    const uint32_t b1     = s_bin;
    const uint32_t b1_cnt = s_cnt;
    const uint32_t rem1   = s_rem;
    uint32_t thresh       = b1 << 21;
    uint32_t need_ties    = rem1;

    if (b1_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        if (tid == 0) { s_ccnt = 0u; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();

        const bool cache_cand = (b1_cnt <= 1024u);
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto proc_p2 = [&](float fv) {
            const uint32_t k = nc_float_to_ord_u32(fv);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_cand) {
                    const uint32_t ci = atomicAdd(&s_ccnt, 1u);
                    if (ci < 1024u) s_cand[ci] = k;
                }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            nc_find_bin_desc<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const uint32_t b2     = s_bin;
            const uint32_t b2_cnt = s_cnt;
            const uint32_t rem2   = s_rem;
            const uint32_t pref2  = (b1 << 21) | (b2 << 10);
            thresh    = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = (s_ccnt < 1024u) ? s_ccnt : 1024u;
                    for (uint32_t ci = (uint32_t) tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    auto proc_p3 = [&](float fv) {
                        const uint32_t k = nc_float_to_ord_u32(fv);
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    };
                    if (aligned4) {
                        const float4* r4 = reinterpret_cast<const float4*>(s_row);
                        for (int j4 = tid; j4 < n4; j4 += 256) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    }
                }
                __syncthreads();
                nc_find_bin_desc<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh    = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = (s_ccnt < 1024u) ? s_ccnt : 1024u;
                    for (uint32_t ci = (uint32_t) tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < kv_len; j += 256) {
                        const uint32_t k = nc_float_to_ord_u32(__ldg(s_row + j));
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                }
                __syncthreads();
                thresh    = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = 0u;
        __syncthreads();
        for (int j = tid; j < kv_len; j += 256) {
            const uint32_t k = nc_float_to_ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) s_pref = k;
        }
        __syncthreads();
        thresh    = s_pref;
        need_ties = 1u;
    }

    // Deterministic 1-pass ascending-index emit (exact gt/eq partition using n_gt = IDX_TOP_K - need_ties)
    const uint32_t total_gt_need = (need_ties <= (uint32_t) IDX_TOP_K) ? ((uint32_t) IDX_TOP_K - need_ties) : 0u;
    if (tid == 0) { s_out = 0u; s_ties = 0u; }
    __syncthreads();
    const int n_chunks = (kv_len + 1023) >> 10;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const uint32_t gt_base = s_out;
        const uint32_t eq_base = s_ties;
        if (gt_base >= total_gt_need && eq_base >= need_ties) break;
        const int j0 = (ch << 10) + (tid << 2);
        uint32_t m_gt = 0u, m_eq = 0u;
        uint32_t c_gt = 0u, c_eq = 0u;
        if (j0 + 3 < kv_len && aligned4) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = nc_float_to_ord_u32(v.x);
            const uint32_t k1 = nc_float_to_ord_u32(v.y);
            const uint32_t k2 = nc_float_to_ord_u32(v.z);
            const uint32_t k3 = nc_float_to_ord_u32(v.w);
            if (k0 > thresh) { m_gt |= 1u; ++c_gt; } else if (k0 == thresh) { m_eq |= 1u; ++c_eq; }
            if (k1 > thresh) { m_gt |= 2u; ++c_gt; } else if (k1 == thresh) { m_eq |= 2u; ++c_eq; }
            if (k2 > thresh) { m_gt |= 4u; ++c_gt; } else if (k2 == thresh) { m_eq |= 4u; ++c_eq; }
            if (k3 > thresh) { m_gt |= 8u; ++c_gt; } else if (k3 == thresh) { m_eq |= 8u; ++c_eq; }
        } else {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = j0 + e;
                if (j < kv_len) {
                    const uint32_t k = nc_float_to_ord_u32(__ldg(s_row + j));
                    if (k > thresh) { m_gt |= (1u << e); ++c_gt; }
                    else if (k == thresh) { m_eq |= (1u << e); ++c_eq; }
                }
            }
        }
        const uint32_t pgt_inc = nc_warp_inc_scan32(c_gt, lane);
        const uint32_t peq_inc = nc_warp_inc_scan32(c_eq, lane);
        if (lane == 31) {
            s_wgt[warp] = pgt_inc;
            s_weq[warp] = peq_inc;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ogt = 0u, oeq = 0u;
            for (int w = 0; w < 8; ++w) {
                const uint32_t wg = s_wgt[w];
                const uint32_t we = s_weq[w];
                s_wgt[w] = ogt;
                s_weq[w] = oeq;
                ogt += wg;
                oeq += we;
            }
            s_out  = gt_base + ogt;
            s_ties = eq_base + oeq;
        }
        __syncthreads();
        const uint32_t my_gt = gt_base + s_wgt[warp] + (pgt_inc - c_gt);
        const uint32_t my_eq = eq_base + s_weq[warp] + (peq_inc - c_eq);
        uint32_t w_gt = 0u, w_eq = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (m_gt & (1u << e)) {
                const uint32_t pos = my_gt + w_gt++;
                if (pos < total_gt_need) dst[pos] = j0 + e;
            } else if (m_eq & (1u << e)) {
                const uint32_t rank = my_eq + w_eq++;
                if (rank < need_ties) dst[total_gt_need + rank] = j0 + e;
            }
        }
    }
}

// ============================================================================
// Phase 2B: Two-Stage 64-Token Envelope-Pruned Lightning Indexer (0-FN UB)
// ============================================================================
__device__ __forceinline__ uint16_t nc_f32_to_fp16_floor(float x) {
    __half h = __float2half_rn(x);
    if (__half2float(h) > x) {
        uint16_t bits = __half_as_ushort(h);
        if (bits == 0x0000u) bits = 0x8001u;
        else if (bits == 0x8000u) bits = 0x8001u;
        else if ((bits & 0x8000u) == 0u) bits -= 1u;
        else bits += 1u;
        return bits;
    }
    return __half_as_ushort(h);
}

__device__ __forceinline__ uint16_t nc_f32_to_fp16_ceil(float x) {
    __half h = __float2half_rn(x);
    if (__half2float(h) < x) {
        uint16_t bits = __half_as_ushort(h);
        if (bits == 0x8000u) bits = 0x0001u;
        else if ((bits & 0x8000u) == 0u) bits += 1u;
        else bits -= 1u;
        return bits;
    }
    return __half_as_ushort(h);
}

// Rebuild exact outward-rounded FP16 [min, max] envelopes for pages [page0 .. page1]
// Grid: (page1 - page0 + 1), Block: 128 (1 thread per IDX_DIM=128 dim)
static __global__ void k_idx_env_update_range(
    const int8_t*   __restrict__ ki_q,     // [max_ctx, IDX_DIM=128]
    const uint16_t* __restrict__ ki_d,     // [max_ctx, 4]
    uint16_t*       __restrict__ env_min,  // [max_pages, IDX_DIM]
    uint16_t*       __restrict__ env_max,  // [max_pages, IDX_DIM]
    int page0,
    int n_kv_valid) {
    const int p   = page0 + blockIdx.x;
    const int d   = threadIdx.x;
    const int s0  = p * IDX_ENV_PAGE;
    const int s1  = min(n_kv_valid, s0 + IDX_ENV_PAGE);
    if (s0 >= s1) return;
    const int blk = d >> 5;
    float mn = 1e30f;
    float mx = -1e30f;
    for (int s = s0; s < s1; ++s) {
        const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + blk));
        const float kv = (float) __ldg(ki_q + (size_t) s * IDX_DIM + d) * kd;
        if (kv < mn) mn = kv;
        if (kv > mx) mx = kv;
    }
    env_min[(size_t) p * IDX_DIM + d] = nc_f32_to_fp16_floor(mn);
    env_max[(size_t) p * IDX_DIM + d] = nc_f32_to_fp16_ceil(mx);
}

// Device-pos (HIP-Graph safe) envelope update for newly appended tokens [pos0 .. pos0 + B_VAL - 1]
// Grid: 1 or 2 blocks covering at most 2 pages, Block: 128
template <int B_VAL>
static __global__ void k_idx_env_update_dpos(
    const int8_t*   __restrict__ ki_q,     // [max_ctx, IDX_DIM=128]
    const uint16_t* __restrict__ ki_d,     // [max_ctx, 4]
    uint16_t*       __restrict__ env_min,  // [max_pages, IDX_DIM]
    uint16_t*       __restrict__ env_max,  // [max_pages, IDX_DIM]
    const int32_t*  __restrict__ d_pos) {
    const int pos0 = *d_pos;
    const int p0   = pos0 / IDX_ENV_PAGE;
    const int p    = p0 + blockIdx.x;
    const int s_hi = pos0 + B_VAL;
    const int p_hi = (s_hi - 1) / IDX_ENV_PAGE;
    if (p > p_hi) return;
    const int d   = threadIdx.x;
    const int blk = d >> 5;
    const int tok_lo = max(pos0, p * IDX_ENV_PAGE);
    const int tok_hi = min(s_hi, (p + 1) * IDX_ENV_PAGE);
    float mn, mx;
    if (tok_lo == p * IDX_ENV_PAGE) {
        mn = 1e30f;
        mx = -1e30f;
    } else {
        mn = nc_fp16_bits_to_f32(env_min[(size_t) p * IDX_DIM + d]);
        mx = nc_fp16_bits_to_f32(env_max[(size_t) p * IDX_DIM + d]);
    }
    for (int s = tok_lo; s < tok_hi; ++s) {
        const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + blk));
        const float kv = (float) __ldg(ki_q + (size_t) s * IDX_DIM + d) * kd;
        if (kv < mn) mn = kv;
        if (kv > mx) mx = kv;
    }
    env_min[(size_t) p * IDX_DIM + d] = nc_f32_to_fp16_floor(mn);
    env_max[(size_t) p * IDX_DIM + d] = nc_f32_to_fp16_ceil(mx);
}

// Stage 1a: Exact 0-false-negative page upper bounds UB(t, p)
// Grid: (ceil(max_pages / 8), B_VAL), Block: 256 (1 warp = 1 page, 4 dims/lane)
template <int B_VAL>
static __global__ void k_idx_page_ub_batch(
    const float*    __restrict__ q_idx,    // [B_VAL, IDX_HEADS=4, IDX_DIM=128]
    const float*    __restrict__ w_idx,    // [B_VAL, IDX_HEADS=4]
    const uint16_t* __restrict__ env_min,  // [max_pages, IDX_DIM]
    const uint16_t* __restrict__ env_max,  // [max_pages, IDX_DIM]
    const int32_t*  __restrict__ d_pos,
    int max_pages,
    float*          __restrict__ page_ub) {// [B_VAL, max_pages]
    const int t       = blockIdx.y;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int p       = blockIdx.x * 8 + warp;
    const int n_kv    = *d_pos + t + 1;
    const int n_pages = (n_kv + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
    if (p >= n_pages) return;

    const int d0 = lane * 4;
    const uint2 mn2 = *reinterpret_cast<const uint2*>(env_min + (size_t) p * IDX_DIM + d0);
    const uint2 mx2 = *reinterpret_cast<const uint2*>(env_max + (size_t) p * IDX_DIM + d0);
    const float mn[4] = {
        nc_fp16_bits_to_f32((uint16_t) (mn2.x & 0xFFFFu)),
        nc_fp16_bits_to_f32((uint16_t) (mn2.x >> 16)),
        nc_fp16_bits_to_f32((uint16_t) (mn2.y & 0xFFFFu)),
        nc_fp16_bits_to_f32((uint16_t) (mn2.y >> 16))
    };
    const float mx[4] = {
        nc_fp16_bits_to_f32((uint16_t) (mx2.x & 0xFFFFu)),
        nc_fp16_bits_to_f32((uint16_t) (mx2.x >> 16)),
        nc_fp16_bits_to_f32((uint16_t) (mx2.y & 0xFFFFu)),
        nc_fp16_bits_to_f32((uint16_t) (mx2.y >> 16))
    };

    float k_abs = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) k_abs += fmaxf(fabsf(mn[i]), fabsf(mx[i]));
    float ub = 0.0f;
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float w = __ldg(w_idx + (size_t) t * IDX_HEADS + h);
        if (w <= 0.0f) continue;
        const float4 qv = __ldg(reinterpret_cast<const float4*>(q_idx + ((size_t) t * IDX_HEADS + h) * IDX_DIM + d0));
        // The scores use q in Q8_1: each value is off by up to half a step of its 32-value block (8 lanes).
        float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        float dot = fmaxf(qv.x * mn[0], qv.x * mx[0]) +
                    fmaxf(qv.y * mn[1], qv.y * mx[1]) +
                    fmaxf(qv.z * mn[2], qv.z * mx[2]) +
                    fmaxf(qv.w * mn[3], qv.w * mx[3]) + k_abs * amax * (0.5f / 127.0f);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += nc_shfl_xor(dot, o);
        if (dot > 0.0f) ub += w * dot;
    }
    if (lane == 0) {
        // Slack for the FP32 sums; the rounding of q is in the bound itself
        page_ub[(size_t) t * max_pages + p] = ub * 1.015f + 0.05f;
    }
}

// Stage 1b: Pick top 64 pages by UB (4096 tokens >= 2048), score them with exact Q8_1 dp4a,
// and extract guaranteed lower-bound tau_lb (lower edge of 1024-bin containing 2048th largest score).
// Grid: B_VAL, Block: 256 (8 warps)
template <int B_VAL>
static __global__ void k_idx_seed_tau_batch(
    const float*    __restrict__ q_idx,      // [B_VAL, IDX_HEADS=4, IDX_DIM=128]
    const float*    __restrict__ w_idx,      // [B_VAL, IDX_HEADS=4]
    const int8_t*   __restrict__ ki_q,       // [max_ctx, IDX_DIM=128]
    const uint16_t* __restrict__ ki_d,       // [max_ctx, 4]
    const int32_t*  __restrict__ d_pos,
    int max_pages,
    const float*    __restrict__ page_ub,    // [B_VAL, max_pages]
    float*          __restrict__ tau_lb_out) {// [B_VAL]
    const int t       = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n_kv    = *d_pos + t + 1;
    const int n_pages = (n_kv + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
    if (n_pages <= 64) {
        if (tid == 0) tau_lb_out[t] = -1e30f;
        return;
    }

    const float* ub_row = page_ub + (size_t) t * max_pages;
    __shared__ uint32_t s_ph[1024];
    __shared__ int32_t  s_seed[64];
    __shared__ uint32_t s_ns;
    __shared__ uint32_t s_pt;
    __shared__ uint32_t s_sh[1024];
    __shared__ int4     s_qq[IDX_HEADS][8];
    __shared__ float    s_qd[IDX_HEADS][4];
    __shared__ float    s_w[IDX_HEADS];

    for (int i = tid; i < 1024; i += 256) { s_ph[i] = 0u; s_sh[i] = 0u; }
    if (tid == 0) { s_ns = 0u; s_pt = 0u; }
    if (tid < IDX_HEADS) s_w[tid] = __ldg(w_idx + (size_t) t * IDX_HEADS + tid);
    for (int blk = warp; blk < IDX_HEADS * 4; blk += 8) {
        const int h = blk >> 2;
        const int b = blk & 3;
        const int col = b * 32 + lane;
        const float v = __ldg(q_idx + ((size_t) t * IDX_HEADS + h) * IDX_DIM + col);
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<int8_t*>(&s_qq[h][0])[col] = (int8_t) __float2int_rn(v * inv_d);
        if (lane == 0) s_qd[h][b] = amax * (1.0f / 127.0f);
    }
    __syncthreads();

    // Histogram page UBs to pick top-64 full pages (exclude last partial page to guarantee >= 4096 valid tokens)
    const int n_full = n_kv / IDX_ENV_PAGE;
    for (int p = tid; p < n_full; p += 256) {
        atomicAdd(&s_ph[nc_float_to_ord_u32(__ldg(ub_row + p)) >> 22], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t b_thr = 0u;
        for (int b = 1023; b >= 0; --b) {
            acc += s_ph[b];
            if (acc >= 64u) { b_thr = (uint32_t) b; break; }
        }
        s_pt = b_thr;
    }
    __syncthreads();
    const uint32_t pt = s_pt;
    for (int p = tid; p < n_full; p += 256) {
        if ((nc_float_to_ord_u32(__ldg(ub_row + p)) >> 22) > pt) {
            const uint32_t idx = atomicAdd(&s_ns, 1u);
            if (idx < 64u) s_seed[idx] = p;
        }
    }
    __syncthreads();
    for (int p = tid; p < n_full; p += 256) {
        if ((nc_float_to_ord_u32(__ldg(ub_row + p)) >> 22) == pt) {
            const uint32_t idx = atomicAdd(&s_ns, 1u);
            if (idx < 64u) s_seed[idx] = p;
        }
    }
    __syncthreads();

    const int n_seed = (int) min(s_ns, 64u);
    if (n_seed < 33) {
        if (tid == 0) tau_lb_out[t] = -1e30f;
        return;
    }

    // Score all tokens inside the selected seed pages (exact same Q8_1 dp4a math as main indexer)
    const int sub = lane & 7;
    const int tw  = lane >> 3;
    int4 qv[IDX_HEADS];
    float qd[IDX_HEADS], wv[IDX_HEADS];
    #pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        qv[h] = s_qq[h][sub];
        qd[h] = s_qd[h][sub >> 1];
        wv[h] = s_w[h];
    }
    for (int sp = warp; sp < n_seed; sp += 8) {
        const int p = s_seed[sp];
        const int base = p * IDX_ENV_PAGE;
        for (int off = tw; off < IDX_ENV_PAGE; off += 4) {
            const int s = base + off;
            const int4 kv = __ldg(reinterpret_cast<const int4*>(ki_q + (size_t) s * IDX_DIM + sub * 16));
            const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + (sub >> 1)));
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                int ip = nc_dp4a(qv[h].x, kv.x, 0);
                ip = nc_dp4a(qv[h].y, kv.y, ip);
                ip = nc_dp4a(qv[h].z, kv.z, ip);
                ip = nc_dp4a(qv[h].w, kv.w, ip);
                float dot = (qd[h] * kd) * (float) ip;
                dot += nc_shfl_xor(dot, 4);
                dot += nc_shfl_xor(dot, 2);
                dot += nc_shfl_xor(dot, 1);
                total += wv[h] * ((dot > 0.0f) ? dot : 0.0f);
            }
            if (sub == 0) atomicAdd(&s_sh[nc_float_to_ord_u32(total) >> 22], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t b_lb = 0u;
        for (int b = 1023; b >= 0; --b) {
            acc += s_sh[b];
            if (acc >= (uint32_t) IDX_TOP_K) { b_lb = (uint32_t) b; break; }
        }
        if (b_lb <= 1u || b_lb >= 1022u) {
            // Bins 0..1 map to -NaN/-Inf and bins 1022..1023 map to +Inf/+NaN; fall back to -1e30f so valid pages are never dropped.
            tau_lb_out[t] = -1e30f;
        } else {
            // Lower bound float corresponding to bin b_lb (smallest ordered uint32 in bin b_lb)
            const uint32_t ord_lo = b_lb << 22;
            const uint32_t raw_u  = (ord_lo & 0x80000000u) ? (ord_lo ^ 0x80000000u) : ~ord_lo;
            tau_lb_out[t] = __uint_as_float(raw_u);
        }
    }
}

// Stage 2: Pruned exact Q8_1 dp4a scoring + histogram (skips every 64-token page with UB < tau_lb!)
// Grid: 256, Block: 256 (8 warps/block -> 1 page = 64 tokens processed per warp step)
template <int B_VAL>
static __global__ void k_idx_scores_pruned_and_hist_q8_batch(
    const float*    __restrict__ q_idx,      // [B_VAL, IDX_HEADS=4, IDX_DIM=128]
    const float*    __restrict__ w_idx,      // [B_VAL, IDX_HEADS=4]
    const int8_t*   __restrict__ ki_q,       // [max_ctx, IDX_DIM=128]
    const uint16_t* __restrict__ ki_d,       // [max_ctx, 4]
    const float*    __restrict__ page_ub,    // [B_VAL, max_pages]
    const float*    __restrict__ tau_lb,     // [B_VAL]
    int max_pages,
    float*          __restrict__ scores_all, // [B_VAL, max_ctx]
    int max_ctx,
    const int32_t*  __restrict__ d_pos,
    uint32_t*       __restrict__ v_idx_hist) {// [B_VAL, IDX_VERIFY_HIST_BINS]
    const int pos0    = *d_pos;
    const int max_nkv = pos0 + B_VAL;
    const int n_pages = (max_nkv + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_h[B_VAL][IDX_VERIFY_HIST_BINS];
    __shared__ int4     s_qq[B_VAL][IDX_HEADS][8];
    __shared__ float    s_qd[B_VAL][IDX_HEADS][4];
    __shared__ float    s_w[B_VAL][IDX_HEADS];
    __shared__ float    s_tau[B_VAL];
    for (int i = tid; i < B_VAL * IDX_VERIFY_HIST_BINS; i += 256) (&s_h[0][0])[i] = 0u;
    for (int i = tid; i < B_VAL * IDX_HEADS; i += 256) (&s_w[0][0])[i] = __ldg(w_idx + i);
    if (tid < B_VAL) s_tau[tid] = __ldg(tau_lb + tid);
    for (int blk = warp; blk < B_VAL * IDX_HEADS * 4; blk += 8) {
        const int t = blk >> 4;
        const int h = (blk >> 2) & 3;
        const int b = blk & 3;
        const int col = b * 32 + lane;
        const float v = __ldg(q_idx + ((size_t) t * IDX_HEADS + h) * IDX_DIM + col);
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<int8_t*>(&s_qq[t][h][0])[col] = (int8_t) __float2int_rn(v * inv_d);
        if (lane == 0) s_qd[t][h][b] = amax * (1.0f / 127.0f);
    }
    __syncthreads();

    const int sub = lane & 7;
    const int tw  = lane >> 3;
    const int p0  = blockIdx.x * 8 + warp;
    const int p_step = gridDim.x * 8;

    for (int p = p0; p < n_pages; p += p_step) {
        uint32_t live_mask = 0u;
        #pragma unroll
        for (int t = 0; t < B_VAL; ++t) {
            const int p_hi = (pos0 + t) / IDX_ENV_PAGE;
            if (p <= p_hi && __ldg(page_ub + (size_t) t * max_pages + p) >= s_tau[t]) {
                live_mask |= (1u << t);
            }
        }
        if (live_mask == 0u) continue;
        const int base = p * IDX_ENV_PAGE;
        const int lim  = min(max_nkv - base, IDX_ENV_PAGE);
        for (int off = tw; off < lim; off += 4) {
            const int s = base + off;
            const int4 kv = __ldg(reinterpret_cast<const int4*>(ki_q + (size_t) s * IDX_DIM + sub * 16));
            const float kd = nc_fp16_bits_to_f32(__ldg(ki_d + (size_t) s * 4 + (sub >> 1)));
            #pragma unroll
            for (int t = 0; t < B_VAL; ++t) {
                if (!(live_mask & (1u << t)) || s > pos0 + t) continue;
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const int4 qf = s_qq[t][h][sub];
                    int ip = nc_dp4a(qf.x, kv.x, 0);
                    ip = nc_dp4a(qf.y, kv.y, ip);
                    ip = nc_dp4a(qf.z, kv.z, ip);
                    ip = nc_dp4a(qf.w, kv.w, ip);
                    float dot = (s_qd[t][h][sub >> 1] * kd) * (float) ip;
                    dot += nc_shfl_xor(dot, 4);
                    dot += nc_shfl_xor(dot, 2);
                    dot += nc_shfl_xor(dot, 1);
                    total += s_w[t][h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                if (sub == 0) {
                    scores_all[(size_t) t * max_ctx + s] = total;
                    atomicAdd(&s_h[t][nc_float_to_ord_u32(total) >> 22], 1u);
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < B_VAL * IDX_VERIFY_HIST_BINS; i += 256) {
        const uint32_t v = (&s_h[0][0])[i];
        if (v) atomicAdd(v_idx_hist + i, v);
    }
}

// Stage 3: Pruned filter (skips cold pages where UB < tau_lb without reading scores_all!)
// Grid: (64, B_VAL), Block: 256
static __global__ void k_idx_filter_pruned_batch(
    const float*    __restrict__ scores_all,
    const float*    __restrict__ page_ub,
    const float*    __restrict__ tau_lb,
    int max_pages,
    int max_ctx,
    const int32_t*  __restrict__ d_pos,
    uint32_t*       __restrict__ v_idx_meta,
    int32_t*        __restrict__ out_topk,
    int32_t*        __restrict__ v_cand_i,
    uint32_t*       __restrict__ v_cand_u) {
    const int t = blockIdx.y;
    uint32_t* meta = v_idx_meta + (size_t) t * 4;
    const uint32_t flag = meta[3];
    if (flag == 1u) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int n_kv = *d_pos + t + 1;
    int32_t* dst = out_topk + (size_t) t * IDX_TOP_K;
    if (flag == 2u) {
        const int gtid = blockIdx.x * 256 + tid;
        const int gstride = gridDim.x * 256;
        for (int i = gtid; i < n_kv; i += gstride) dst[i] = i;
        return;
    }

    const int n_pages = (n_kv + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
    const float* ub_row = page_ub + (size_t) t * max_pages;
    const float  tlb    = __ldg(tau_lb + t);
    const float* sc     = scores_all + (size_t) t * max_ctx;
    int32_t*  ci = v_cand_i + (size_t) t * IDX_CAND_CAP;
    uint32_t* cu = v_cand_u + (size_t) t * IDX_CAND_CAP;
    const uint32_t T10 = meta[0];
    const int warp = tid >> 5;
    for (int p = blockIdx.x * 8 + warp; p < n_pages; p += gridDim.x * 8) {
        if (__ldg(ub_row + p) < tlb) continue;
        const int base = p * IDX_ENV_PAGE;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = base + pass * 32 + lane;
            const bool valid = (i < n_kv);
            const uint32_t u = valid ? nc_float_to_ord_u32(__ldg(sc + i)) : 0u;
            const uint32_t b10 = u >> 22;
            const bool is_gt = valid && (b10 > T10);
            const bool is_eq = valid && (b10 == T10);

            const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
            if (m_gt) {
                uint32_t wb = 0u;
                if (lane == 0) wb = atomicAdd(&meta[1], (uint32_t) __popc(m_gt));
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_gt) {
                    const uint32_t pos = wb + (uint32_t) __popc(m_gt & ((1u << lane) - 1u));
                    if (pos < (uint32_t) IDX_TOP_K) dst[pos] = i;
                }
            }
            const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
            if (m_eq) {
                uint32_t wb = 0u;
                if (lane == 0) wb = atomicAdd(&meta[2], (uint32_t) __popc(m_eq));
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_eq) {
                    const uint32_t pos = wb + (uint32_t) __popc(m_eq & ((1u << lane) - 1u));
                    if (pos < (uint32_t) IDX_CAND_CAP) {
                        ci[pos] = i; cu[pos] = u;
                    } else {
                        atomicExch(&meta[3], 1u);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Phase 2C: RDNA3 Wave32 Native INT8 WMMA 3-Bucket Grouped MXFP4 MoE Prefill
// ============================================================================
// Groups tokens into 3 buckets: 0 (cnt <= 16 -> BM=16), 1 (17..32 -> BM=32), 2 (>32 chunks of 64 -> BM=64)
// Grid: 1, Block: 512 (== NEXP)
static __global__ void k_moe_group_tokens_bucket(
    const int32_t*  __restrict__ topk_ids,    // [B * TOPK]
    const float*    __restrict__ topk_w,      // [B * TOPK]
    int M,
    int tile_stride,
    int32_t*        __restrict__ b_n3,        // [3]
    int32_t*        __restrict__ b_exp,       // [3 * tile_stride]
    int32_t*        __restrict__ b_off,       // [3 * tile_stride]
    int32_t*        __restrict__ b_cnt,       // [3 * tile_stride]
    int32_t*        __restrict__ grp_tk,      // [M]
    float*          __restrict__ grp_w,       // [M]
    uint32_t*       __restrict__ pf_hist = nullptr) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_cnt[NEXP];
    __shared__ int32_t s_start[NEXP];
    __shared__ int32_t s_cur[NEXP];
    s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < M; i += NEXP) atomicAdd(&s_cnt[topk_ids[i]], 1);
    __syncthreads();
    if (pf_hist) atomicAdd(&pf_hist[tid], (uint32_t) s_cnt[tid]);   // two prefill passes may count at once

    if (tid == 0) {
        int s = 0, n0 = 0, n1 = 0, n2 = 0;
        for (int e = 0; e < NEXP; ++e) {
            const int c = s_cnt[e];
            s_start[e] = s;
            s_cur[e]   = s;
            int off = s;
            int rem = c;
            while (rem > 32) {
                const int take = (rem > 64) ? 64 : rem;
                const int idx = 2 * tile_stride + n2++;
                b_exp[idx] = e; b_off[idx] = off; b_cnt[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 16) {
                const int idx = tile_stride + n1++;
                b_exp[idx] = e; b_off[idx] = off; b_cnt[idx] = rem;
            } else if (rem > 0) {
                const int idx = n0++;
                b_exp[idx] = e; b_off[idx] = off; b_cnt[idx] = rem;
            }
            s += c;
        }
        b_n3[0] = n0;
        b_n3[1] = n1;
        b_n3[2] = n2;
    }
    __syncthreads();
    for (int i = tid; i < M; i += NEXP) {
        const int e = topk_ids[i];
        const int dst = atomicAdd(&s_cur[e], 1);
        grp_tk[dst] = i;
        grp_w[dst]  = topk_w[i];
    }
}

// Native Wave32 INT8 WMMA Grouped Split-MXFP4 Up + Clamped ReLU^2 -> Q8_1
// BM in {16, 32, 64}, BN=64, BK=32 (exact match to Q8_1 & MXFP4 32-element block!)
// Grid: (FF_EXP_CARD / 64, max_tiles_b), Block: 256 (8 warps)
template <int BM>
static __global__ void __launch_bounds__(256) k_mxfp4_moe_up_wmma_i8_bucket(
    const char* const* __restrict__ ep_up,
    const int32_t*     __restrict__ b_n,
    const int32_t*     __restrict__ b_exp,
    const int32_t*     __restrict__ b_off,
    const int32_t*     __restrict__ b_cnt,
    const int32_t*     __restrict__ grp_tk,
    const int8_t*      __restrict__ lat_xq,    // [B, MOE_LATENT]
    const float*       __restrict__ lat_xd,    // [B, EXP_UP_NB]
    int8_t*            __restrict__ moe_h_xq,  // [B * TOPK, FF_EXP_CARD]
    float*             __restrict__ moe_h_xd) {// [B * TOPK, EXP_DN_NB]
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int ti = blockIdx.y;
    if (ti >= *b_n) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int e    = b_exp[ti];
    const int off  = b_off[ti];
    const int nt   = b_cnt[ti];
    const int col0 = blockIdx.x * 64;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_up[e]);

    using nc_i4 = int32_t __attribute__((ext_vector_type(4)));
    using nc_i8 = int32_t __attribute__((ext_vector_type(8)));

    constexpr int WM = BM / 16;  // 1, 2, or 4
    constexpr int WN = 4;        // BN=64 / 16
    constexpr int NT_TOTAL = WM * WN;
    constexpr int K_STEP = 32;

    __shared__ __align__(16) int8_t  sA[BM][K_STEP];
    __shared__ float                 sA_d[BM];
    __shared__ __align__(16) int8_t  sB[64][K_STEP];
    __shared__ float                 sB_d[64];
    __shared__ int32_t               s_tk[BM];
    __shared__ float                 s_out[BM][64];

    if (tid < nt) s_tk[tid] = grp_tk[off + tid];
    __syncthreads();

    // Distribute (WM * WN) 16x16 output tiles across 8 warps
    constexpr int TPW = (NT_TOTAL + 7) / 8;
    float acc_f[TPW][8];
    #pragma unroll
    for (int t = 0; t < TPW; ++t) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_f[t][r] = 0.0f;
    }

    for (int blk = 0; blk < EXP_UP_NB; ++blk) {
        const int k0 = blk * 32;
        if (tid < BM) {
            if (tid < nt) {
                const int tok = s_tk[tid] / TOPK;
                const int4 a0 = *reinterpret_cast<const int4*>(lat_xq + (size_t) tok * MOE_LATENT + k0);
                const int4 a1 = *reinterpret_cast<const int4*>(lat_xq + (size_t) tok * MOE_LATENT + k0 + 16);
                *reinterpret_cast<int4*>(&sA[tid][0])  = a0;
                *reinterpret_cast<int4*>(&sA[tid][16]) = a1;
                sA_d[tid] = lat_xd[(size_t) tok * EXP_UP_NB + blk];
            } else {
                *reinterpret_cast<int4*>(&sA[tid][0])  = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sA[tid][16]) = make_int4(0, 0, 0, 0);
                sA_d[tid] = 0.0f;
            }
        }
        if (tid < 64) {
            const int row = col0 + tid;
            uint4 qw;
            __builtin_memcpy(&qw, exp_base + (size_t) row * EXP_UP_QS_ROW_BYTES + (size_t) blk * 16, 16);
            const int2 p0 = nc_mxfp4_perm16((int) qw.x);
            const int2 p1 = nc_mxfp4_perm16((int) qw.y);
            const int2 p2 = nc_mxfp4_perm16((int) qw.z);
            const int2 p3 = nc_mxfp4_perm16((int) qw.w);
            *reinterpret_cast<int4*>(&sB[tid][0])  = make_int4(p0.x, p1.x, p2.x, p3.x);
            *reinterpret_cast<int4*>(&sB[tid][16]) = make_int4(p0.y, p1.y, p2.y, p3.y);
            sB_d[tid] = e8m0_to_fp32_half(exp_base[EXP_UP_QS_BYTES + (size_t) row * EXP_UP_NB + blk]);
        }
        __syncthreads();

        #pragma unroll
        for (int tw = 0; tw < TPW; ++tw) {
            const int tile_id = warp + tw * 8;
            if (tile_id >= NT_TOTAL) continue;
            const int wm = tile_id / WN;
            const int wn = tile_id % WN;
            const int m_base = wm * 16;
            const int n_base = wn * 16;
            const float ad = sA_d[m_base + l16];
            const nc_i4 a0 = *reinterpret_cast<const nc_i4*>(&sA[m_base + l16][0]);
            const nc_i4 a1 = *reinterpret_cast<const nc_i4*>(&sA[m_base + l16][16]);
            const nc_i4 b0 = *reinterpret_cast<const nc_i4*>(&sB[n_base + l16][0]);
            const nc_i4 b1 = *reinterpret_cast<const nc_i4*>(&sB[n_base + l16][16]);
            nc_i8 acc_i = {0, 0, 0, 0, 0, 0, 0, 0};
            acc_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc_i, false);
            acc_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc_i, false);
            const float bd = sB_d[n_base + l16];
            (void) ad;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m_loc = 2 * r + hi;
                acc_f[tw][r] = fmaf(sA_d[m_base + m_loc] * bd, (float) acc_i[r], acc_f[tw][r]);
            }
        }
        __syncthreads();
    }

    // Store clamped ReLU^2 into LDS then quantize 32-element Q8_1 blocks directly
    #pragma unroll
    for (int tw = 0; tw < TPW; ++tw) {
        const int tile_id = warp + tw * 8;
        if (tile_id >= NT_TOTAL) continue;
        const int wm = tile_id / WN;
        const int wn = tile_id % WN;
        const int n_loc = wn * 16 + l16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m_loc = wm * 16 + 2 * r + hi;
            s_out[m_loc][n_loc] = clamped_relu_sqr(acc_f[tw][r]);
        }
    }
    __syncthreads();

    // 1 warp quantizes 1 non-negative row x 32 elems to unsigned uint8 [0..255] (2x precision vs signed int8)
    const int nb_col = col0 >> 5;
    for (int idx = warp; idx < nt * 2; idx += 8) {
        const int m_loc = idx >> 1;
        const int bh    = idx & 1;
        const int pair  = off + m_loc;
        const float v   = s_out[m_loc][bh * 32 + lane];
        float amax = v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, nc_shfl_xor(amax, o));
        const float inv_d = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
        const int qv = min(255, max(0, __float2int_rn(v * inv_d)));
        reinterpret_cast<uint8_t*>(moe_h_xq)[(size_t) pair * FF_EXP_CARD + col0 + bh * 32 + lane] = (uint8_t) qv;
        if (lane == 0) moe_h_xd[(size_t) pair * EXP_DN_NB + nb_col + bh] = amax * (1.0f / 255.0f);
    }
#else
    (void) ep_up; (void) b_n; (void) b_exp; (void) b_off; (void) b_cnt;
    (void) grp_tk; (void) lat_xq; (void) lat_xd; (void) moe_h_xq; (void) moe_h_xd;
#endif
}

// Native Wave32 INT8 WMMA Grouped Split-MXFP4 Down + Weighted atomicAdd
// Grid: (MOE_LATENT / 64, max_tiles_b), Block: 256 (8 warps)
template <int BM>
static __global__ void __launch_bounds__(256) k_mxfp4_moe_down_wmma_i8_bucket(
    const char* const* __restrict__ ep_dn,
    const int32_t*     __restrict__ b_n,
    const int32_t*     __restrict__ b_exp,
    const int32_t*     __restrict__ b_off,
    const int32_t*     __restrict__ b_cnt,
    const int32_t*     __restrict__ grp_tk,
    const float*       __restrict__ grp_w,
    const int8_t*      __restrict__ moe_h_xq,  // [B * TOPK, FF_EXP_CARD]
    const float*       __restrict__ moe_h_xd,  // [B * TOPK, EXP_DN_NB]
    float*             __restrict__ upd,
    int upd_stride) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int ti = blockIdx.y;
    if (ti >= *b_n) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int e    = b_exp[ti];
    const int off  = b_off[ti];
    const int nt   = b_cnt[ti];
    const int col0 = blockIdx.x * 64;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(ep_dn[e]);

    using nc_i4 = int32_t __attribute__((ext_vector_type(4)));
    using nc_i8 = int32_t __attribute__((ext_vector_type(8)));

    constexpr int WM = BM / 16;
    constexpr int WN = 4;
    constexpr int NT_TOTAL = WM * WN;
    constexpr int K_STEP = 32;

    __shared__ __align__(16) int8_t  sA[BM][K_STEP];
    __shared__ float                 sA_d[BM];
    __shared__ __align__(16) int8_t  sB[64][K_STEP];
    __shared__ float                 sB_d[64];
    __shared__ int32_t               s_tok[BM];
    __shared__ float                 s_w[BM];

    if (tid < nt) {
        s_tok[tid] = grp_tk[off + tid] / TOPK;
        s_w[tid]   = grp_w[off + tid];
    }
    __syncthreads();

    constexpr int TPW = (NT_TOTAL + 7) / 8;
    float acc_f[TPW][8];
    #pragma unroll
    for (int t = 0; t < TPW; ++t) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_f[t][r] = 0.0f;
    }

    for (int blk = 0; blk < EXP_DN_NB; ++blk) {
        const int k0 = blk * 32;
        if (tid < BM) {
            if (tid < nt) {
                const int pair = off + tid;
                const int4 a0 = *reinterpret_cast<const int4*>(moe_h_xq + (size_t) pair * FF_EXP_CARD + k0);
                const int4 a1 = *reinterpret_cast<const int4*>(moe_h_xq + (size_t) pair * FF_EXP_CARD + k0 + 16);
                *reinterpret_cast<int4*>(&sA[tid][0])  = a0;
                *reinterpret_cast<int4*>(&sA[tid][16]) = a1;
                sA_d[tid] = moe_h_xd[(size_t) pair * EXP_DN_NB + blk];
            } else {
                *reinterpret_cast<int4*>(&sA[tid][0])  = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&sA[tid][16]) = make_int4(0, 0, 0, 0);
                sA_d[tid] = 0.0f;
            }
        }
        if (tid < 64) {
            const int row = col0 + tid;
            uint4 qw;
            __builtin_memcpy(&qw, exp_base + (size_t) row * EXP_DN_QS_ROW_BYTES + (size_t) blk * 16, 16);
            const int2 p0 = nc_mxfp4_perm16((int) qw.x);
            const int2 p1 = nc_mxfp4_perm16((int) qw.y);
            const int2 p2 = nc_mxfp4_perm16((int) qw.z);
            const int2 p3 = nc_mxfp4_perm16((int) qw.w);
            *reinterpret_cast<int4*>(&sB[tid][0])  = make_int4(p0.x, p1.x, p2.x, p3.x);
            *reinterpret_cast<int4*>(&sB[tid][16]) = make_int4(p0.y, p1.y, p2.y, p3.y);
            sB_d[tid] = e8m0_to_fp32_half(exp_base[EXP_DN_QS_BYTES + (size_t) row * EXP_DN_NB + blk]);
        }
        __syncthreads();

        #pragma unroll
        for (int tw = 0; tw < TPW; ++tw) {
            const int tile_id = warp + tw * 8;
            if (tile_id >= NT_TOTAL) continue;
            const int wm = tile_id / WN;
            const int wn = tile_id % WN;
            const int m_base = wm * 16;
            const int n_base = wn * 16;
            const nc_i4 a0 = *reinterpret_cast<const nc_i4*>(&sA[m_base + l16][0]);
            const nc_i4 a1 = *reinterpret_cast<const nc_i4*>(&sA[m_base + l16][16]);
            const nc_i4 b0 = *reinterpret_cast<const nc_i4*>(&sB[n_base + l16][0]);
            const nc_i4 b1 = *reinterpret_cast<const nc_i4*>(&sB[n_base + l16][16]);
            nc_i8 acc_i = {0, 0, 0, 0, 0, 0, 0, 0};
            // a is unsigned uint8 [0..255] (clamped relu^2), b is signed int8 MXFP4
            acc_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a0, true, b0, acc_i, false);
            acc_i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a1, true, b1, acc_i, false);
            const float bd = sB_d[n_base + l16];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m_loc = 2 * r + hi;
                acc_f[tw][r] = fmaf(sA_d[m_base + m_loc] * bd, (float) acc_i[r], acc_f[tw][r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tw = 0; tw < TPW; ++tw) {
        const int tile_id = warp + tw * 8;
        if (tile_id >= NT_TOTAL) continue;
        const int wm = tile_id / WN;
        const int wn = tile_id % WN;
        const int col = col0 + wn * 16 + l16;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int m_loc = wm * 16 + 2 * r + hi;
            if (m_loc < nt) {
                atomicAdd(upd + (size_t) s_tok[m_loc] * upd_stride + N + col, acc_f[tw][r] * s_w[m_loc]);
            }
        }
    }
#else
    (void) ep_dn; (void) b_n; (void) b_exp; (void) b_off; (void) b_cnt;
    (void) grp_tk; (void) grp_w; (void) moe_h_xq; (void) moe_h_xd; (void) upd; (void) upd_stride;
#endif
}

// ============================================================================
// Phase 3: Lock-free GPU <-> CPU AVX-512 VNNI Mailbox Kernels (HIP-Graph safe)
// Uses system-scope atomics on gfx1100 so spin-waits never read stale L1/L2 cache.
// ============================================================================
template <int B_VAL>
static __global__ void k_cpu_moe_kick(
    const char* const* __restrict__ ep_up,
    const int32_t*     __restrict__ topk_ids,  // [B_VAL * TOPK]
    const float*       __restrict__ topk_w,    // [B_VAL * TOPK]
    const int8_t*      __restrict__ lat_xq,    // [B_VAL, MOE_LATENT]
    const float*       __restrict__ lat_xd,    // [B_VAL, EXP_UP_NB]
    uintptr_t h_pool_dev,
    size_t h_pool_bytes,
    CpuMoeMailbox*     __restrict__ mb,
    uint64_t*          __restrict__ d_cpu_seq,
    int32_t*           __restrict__ d_last_n_miss) {
    nc_cpu_moe_kick<B_VAL>(ep_up, topk_ids, topk_w, lat_xq, lat_xd, h_pool_dev, h_pool_bytes, mb, d_cpu_seq, d_last_n_miss);
}

static __global__ void k_cpu_moe_wait_accum(
    const CpuMoeMailbox* __restrict__ mb,
    const uint64_t*      __restrict__ d_cpu_seq,
    const int32_t*       __restrict__ d_last_n_miss,
    float*               __restrict__ part_dn,
    uint32_t*            __restrict__ d_err) {
    nc_cpu_moe_collect(mb, d_cpu_seq, d_last_n_miss, part_dn, 0, CpuMoeMailbox::MAX_PAIRS, d_err);
}

}  // namespace fnx::nc
