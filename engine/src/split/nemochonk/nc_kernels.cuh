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

constexpr int PREFILL_MAX_B = 32;

struct HcMix9 {
    float m[9];  // row-major [s_out * 3 + s_in]
};

struct HcVec3 {
    float v[3];
};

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
    v += nc_shfl_down(v, 16);
    v += nc_shfl_down(v, 8);
    v += nc_shfl_down(v, 4);
    v += nc_shfl_down(v, 2);
    v += nc_shfl_down(v, 1);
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

// Fast device helper: unpack uint16_t IEEE fp16 to float
static __device__ __forceinline__ float nc_fp16_bits_to_f32(uint16_t bits) {
    __half h;
    __builtin_memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

// Vectorized Q8_0 block dot with 32 floats (8 x float4 loads + 8 x uint32_t packed int8 loads)
static __device__ __forceinline__ float nc_dot_q8_0_blk(const uint8_t* bp, const float* xp) {
    uint16_t d16;
    __builtin_memcpy(&d16, bp, 2);
    const float d = nc_fp16_bits_to_f32(d16);
    const uint8_t* qp = bp + 2;
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t w;
        __builtin_memcpy(&w, qp + g * 4, 4);
        const float4 xv = x4[g];
        const int8_t q0 = (int8_t) (w & 0xFFu);
        const int8_t q1 = (int8_t) ((w >> 8) & 0xFFu);
        const int8_t q2 = (int8_t) ((w >> 16) & 0xFFu);
        const int8_t q3 = (int8_t) (w >> 24);
        acc += (float) q0 * xv.x + (float) q1 * xv.y + (float) q2 * xv.z + (float) q3 * xv.w;
    }
    return d * acc;
}

// Vectorized MXFP4 block dot with 32 floats (4 x uint32_t nibble loads + 8 x float4 loads)
static __device__ __forceinline__ float nc_dot_mxfp4_blk(const uint8_t* bp, const float* xp) {
    const float d = e8m0_to_fp32_half(bp[0]);
    const uint8_t* qp = bp + 1;
    const float4* x4_lo = reinterpret_cast<const float4*>(xp);
    const float4* x4_hi = reinterpret_cast<const float4*>(xp + 16);
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t w;
        __builtin_memcpy(&w, qp + g * 4, 4);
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
__global__ void k_embd_init_streams_batch(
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
__global__ void k_hc_read_rmsnorm_batch(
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
__global__ void k_hc_write_batch(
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
__global__ void k_rmsnorm_batch(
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
__global__ void k_layernorm_affine_batch(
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
// 6. Vectorized Q8_0 x F32 GEMV (B=1) & Weight-Reusing Batched GEMM (B>1)
//    - Decode (B=1): 4 warps/block = 128 threads, 1 warp per output row
//    - Prefill (B>1): each warp processes up to 4 tokens per weight load (4x VRAM BW savings!)
//    - Optional fused clamped ReLU^2, optional scale, optional accumulate into y
// -----------------------------------------------------------------------------
__global__ void k_q8_0_gemm(
    const uint8_t* __restrict__ W,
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
    const uint8_t* wrow = W + (size_t) row * (size_t) nb * 34;

    if (B == 1) {
        float sum = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            sum += nc_dot_q8_0_blk(wrow + (size_t) b * 34, x + b * 32);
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
        const uint8_t* bp = wrow + (size_t) b * 34;
        uint16_t d16;
        __builtin_memcpy(&d16, bp, 2);
        const float d = nc_fp16_bits_to_f32(d16);
        const uint8_t* qp = bp + 2;
        const float4* a0 = reinterpret_cast<const float4*>(x0 + b * 32);
        const float4* a1 = reinterpret_cast<const float4*>(x1 + b * 32);
        const float4* a2 = reinterpret_cast<const float4*>(x2 + b * 32);
        const float4* a3 = reinterpret_cast<const float4*>(x3 + b * 32);
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t w;
            __builtin_memcpy(&w, qp + g * 4, 4);
            const float q0 = (float) (int8_t) (w & 0xFFu);
            const float q1 = (float) (int8_t) ((w >> 8) & 0xFFu);
            const float q2 = (float) (int8_t) ((w >> 16) & 0xFFu);
            const float q3 = (float) (int8_t) (w >> 24);
            const float4 v0 = a0[g];
            c0 += q0 * v0.x + q1 * v0.y + q2 * v0.z + q3 * v0.w;
            if (nt > 1) {
                const float4 v1 = a1[g];
                c1 += q0 * v1.x + q1 * v1.y + q2 * v1.z + q3 * v1.w;
            }
            if (nt > 2) {
                const float4 v2 = a2[g];
                c2 += q0 * v2.x + q1 * v2.y + q2 * v2.z + q3 * v2.w;
            }
            if (nt > 3) {
                const float4 v3 = a3[g];
                c3 += q0 * v3.x + q1 * v3.y + q2 * v3.z + q3 * v3.w;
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
// 7. Vectorized F32 Router GEMM + Parallel Wave32 Top-10
//    ffn_gate_inp: [NEXP=512, N=3072] F32; exp_probs_b: [512] F32
// -----------------------------------------------------------------------------
__global__ void k_f32_router_logits_batch(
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
__global__ void k_router_topk_batch(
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
    __shared__ int32_t s_win_id;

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
        // Wave32 argmax reduction (deterministic lowest-id tie-break)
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
        if (lane == 0) {
            if (best_e < 0) best_e = k;
            s_ids[k] = best_e;
            s_ws[k]  = best_p;
            s_win_id = best_e;
        }
        __syncthreads();
        const int win = s_win_id;
        if (win >= lane * PER_LANE && win < (lane + 1) * PER_LANE) {
            l_picked[win - lane * PER_LANE] = 1;
        }
        __syncthreads();
    }

    if (lane == 0) {
        float denom = 0.0f;
        if (norm_weights) {
            for (int k = 0; k < TOPK; ++k) denom += s_ws[k];
            if (!(denom > 1e-20f)) denom = 1.0f;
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

// -----------------------------------------------------------------------------
// 8. GDP (Gated Delta Product, Householder r=3, d=128, v=64) kernels
//    Batched causal Conv1D + SiLU: 1 thread per channel, loops over t=0..B-1
//    keeping the 3-tap shift register in registers!
// -----------------------------------------------------------------------------
__global__ void k_gdp_conv1d_silu_batch(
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
__global__ void k_gdp_step_batch(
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
    __shared__ float s_norm[64];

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

        // L2 normalize Q (+ scale 1/sqrt(128)) and K[0..2] using rg==0 (64 threads)
        if (rg == 0) {
            const float q0 = sq[col], q1 = sq[col + 64];
            s_norm[col] = q0 * q0 + q1 * q1;
        }
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (rg == 0 && col < s) s_norm[col] += s_norm[col + s];
            __syncthreads();
        }
        if (rg == 0) {
            const float inv_q = rsqrtf(s_norm[0] + GDP_L2_EPS) * 0.08838834764831845f;
            sq[col]      *= inv_q;
            sq[col + 64] *= inv_q;
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < GDP_R; ++j) {
            if (rg == 0) {
                const float k0 = sk[j][col], k1 = sk[j][col + 64];
                s_norm[col] = k0 * k0 + k1 * k1;
            }
            __syncthreads();
            for (int s = 32; s > 0; s >>= 1) {
                if (rg == 0 && col < s) s_norm[col] += s_norm[col + s];
                __syncthreads();
            }
            if (rg == 0) {
                const float inv_k = rsqrtf(s_norm[0] + GDP_L2_EPS);
                sk[j][col]      *= inv_k;
                sk[j][col + 64] *= inv_k;
            }
            __syncthreads();
        }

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

        // Gate * SiLU, per-head RMSNorm over v=64, * ssm_norm (rg == 0)
        float gated = 0.0f;
        if (rg == 0) {
            const float out_v = s_part[0][col] + s_part[1][col] + s_part[2][col] + s_part[3][col];
            gated = out_v * silu_f(gate_raw[h * GDP_V + col]);
            s_norm[col] = gated * gated;
        }
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (rg == 0 && col < s) s_norm[col] += s_norm[col + s];
            __syncthreads();
        }
        if (rg == 0) {
            const float inv_rms = rsqrtf(s_norm[0] / (float) GDP_V + rms_eps);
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
// 9. NoPE MQA + Lightning Indexer (DSA) kernels (batched store + causal attn)
// -----------------------------------------------------------------------------
__global__ void k_mqa_store_kv_batch(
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

// Compute Lightning Indexer scores for all s in [0, n_kv) for a single token's q_idx/w_idx
__global__ void k_indexer_scores(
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

// NoPE MQA attention: Grid = (N_HEAD_CARD, B_attn), Block = 256.
// If topk_idx == nullptr: token t attends causally to [0, pos0 + t + 1).
// If topk_idx != nullptr: B_attn == 1 and attends to topk_idx[0..n_sel-1].
__global__ void k_mqa_attn(
    const float* __restrict__ q_all,      // [B_attn, N_HEAD_CARD, HD=256]
    const __half* __restrict__ k_cache,   // [max_ctx, HD]
    const __half* __restrict__ v_cache,   // [max_ctx, HD]
    const int32_t* __restrict__ topk_idx, // nullable
    int pos0,
    int n_sel_override,
    float* __restrict__ out_all) {        // [B_attn, N_HEAD_CARD, HD=256]
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;  // 0..255
    const float qv = q_all[(size_t) t * (N_HEAD_CARD * HD) + h * HD + d] * 0.0625f; // 1 / sqrt(256)
    const int n_sel = topk_idx ? n_sel_override : (pos0 + t + 1);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    for (int idx = 0; idx < n_sel; ++idx) {
        const int pos = topk_idx ? topk_idx[idx] : idx;
        const float kv = __half2float(k_cache[(size_t) pos * HD + d]);
        const float score = nc_block_sum_256(qv * kv);
        const float vv = __half2float(v_cache[(size_t) pos * HD + d]);
        if (idx == 0) {
            m_max = score;
            l_sum = 1.0f;
            acc   = vv;
        } else if (score > m_max) {
            const float rescale = expf(m_max - score);
            acc   = acc * rescale + vv;
            l_sum = l_sum * rescale + 1.0f;
            m_max = score;
        } else {
            const float w = expf(score - m_max);
            acc   += w * vv;
            l_sum += w;
        }
    }
    out_all[(size_t) t * (N_HEAD_CARD * HD) + h * HD + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// -----------------------------------------------------------------------------
// 10. MXFP4 Routed MoE kernels (batched across B tokens, with ExpertCache pointer table)
// -----------------------------------------------------------------------------
// Up projection: [FF_EXP_CARD=2048, MOE_LATENT=768] MXFP4 + fused clamped ReLU^2
// Grid: (FF_EXP_CARD / 4, TOPK, B), Block: 128 threads (4 warps, 1 warp per output row)
__global__ void k_mxfp4_moe_up_relu2_batch(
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
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ep_up[e]) + (size_t) row * EXP_UP_ROW_BYTES;
    const float* lat = latent + (size_t) t * MOE_LATENT;
    constexpr int NB = MOE_LATENT / 32;  // 24 blocks
    float sum = 0.0f;
    if (lane < NB) {
        sum = nc_dot_mxfp4_blk(wrow + (size_t) lane * MXFP4_BLOCK_SIZE, lat + lane * 32);
    }
    sum = nc_warp_sum(sum);
    if (lane == 0) {
        moe_h[((size_t) t * TOPK + k) * FF_EXP_CARD + row] = clamped_relu_sqr(sum);
    }
}

// Down projection: [MOE_LATENT=768, FF_EXP_CARD=2048] MXFP4 + weighted sum over TOPK=10 experts
// Writes into upd[t * upd_stride + N + row] for combined AllReduce #2!
// Grid: (MOE_LATENT / 4, B), Block: 128 threads (4 warps, 1 warp per output row)
__global__ void k_mxfp4_moe_down_accum_batch(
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

    constexpr int NB = FF_EXP_CARD / 32;  // 64 blocks (2 per lane for 2 cards)
    float total = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        const int e = s_ids[k];
        const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ep_dn[e]) + (size_t) row * EXP_DN_ROW_BYTES;
        const float* hk = moe_h + ((size_t) t * TOPK + k) * FF_EXP_CARD;
        float sum = 0.0f;
        for (int b = lane; b < NB; b += 32) {
            sum += nc_dot_mxfp4_blk(wrow + (size_t) b * MXFP4_BLOCK_SIZE, hk + b * 32);
        }
        sum = nc_warp_sum(sum);
        if (lane == 0) total += s_ws[k] * sum;
    }
    if (lane == 0) upd[(size_t) t * upd_stride + N + row] = total;
}

}  // namespace fnx::nc
