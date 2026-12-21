// Muse-Glimmer-1.5-30B (+ DFlash-2) HIP (gfx1100 wave32) & CUDA kernels.
// Uses fnx::qdot.cuh (RDNA3 __builtin_amdgcn_sudot4 / CUDA __dp4a) for Q4_K/Q5_K/Q6_K/Q8_0.
// Zero peer-to-peer GPU APIs.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "../src/qdot.cuh"
#include "gl_config.hpp"

namespace fnx::gl::kernels {

struct DraftCand {
    float   score;
    int32_t id;
};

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

// ---------------------------------------------------------------------------
// Elementwise & Normalization Kernels
// ---------------------------------------------------------------------------

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ y, int n_embd, float eps) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    const float* xr = x + (size_t) row * n_embd;
    float*       yr = y + (size_t) row * n_embd;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sq += v * v;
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
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// Muse-Glimmer residual + post-norm + optional next-layer pre-norm:
//   1. res[i] += RMSNorm(branch, eps)[i] * post_w[i]
//   2. if (out_norm != nullptr && next_w != nullptr):
//        out_norm[i] = RMSNorm(res, eps)[i] * next_w[i]
__global__ void k_residual_post_rmsnorm(float* __restrict__ res,
                                        const float* __restrict__ branch,
                                        const float* __restrict__ post_w,
                                        const float* __restrict__ next_w,
                                        float* __restrict__ out_norm,
                                        int n_embd, float eps) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    float*       rr = res + (size_t) row * n_embd;
    const float* br = branch + (size_t) row * n_embd;

    __shared__ float s_b[32];
    __shared__ float s_r[32];

    // Pass 1: branch sum of squares
    float bsq = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = br[i];
        bsq += v * v;
    }
    bsq = warp_sum(bsq);
    if (lane == 0) s_b[warp] = bsq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? s_b[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_b[0] = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();
    const float binv = s_b[0];

    // Pass 2: update res and accumulate res sum of squares
    float rsq = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float u = rr[i] + br[i] * binv * post_w[i];
        rr[i] = u;
        rsq += u * u;
    }
    if (out_norm == nullptr || next_w == nullptr) return;

    rsq = warp_sum(rsq);
    if (lane == 0) s_r[warp] = rsq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? s_r[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_r[0] = rsqrtf(tot / (float) n_embd + eps);
    }
    __syncthreads();
    const float rinv = s_r[0];
    float* yr = out_norm + (size_t) row * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = rr[i] * rinv * next_w[i];
    }
}

__global__ void k_add(float* __restrict__ a, const float* __restrict__ b, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) a[i] += b[i];
}

__global__ void k_attn_gate(float* __restrict__ attn_out, const float* __restrict__ gate, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        attn_out[i] *= 1.0f / (1.0f + expf(-g));
    }
}

__global__ void k_swiglu(float* __restrict__ gate, const float* __restrict__ up, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        const float silu = g / (1.0f + expf(-g));
        gate[i] = silu * up[i];
    }
}

__global__ void k_softcap_scale(float* __restrict__ logits, int total, float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half(src[i]);
}

__global__ void k_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __half2float(src[i]);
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
// Q8_1 Activation Quantization + Quantized GEMM (Q4_K / Q5_K / Q6_K / Q8_0 / BF16 / F16 / F32)
// ---------------------------------------------------------------------------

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
    const int8_t qv  = (amax == 0.0f) ? 0 : (int8_t) roundf(xi / d);
    block_q8_1& out  = q[(size_t) row * nb + b];
    out.qs[lane]     = qv;
    if (lane == 0) out.ds = make_half2(__float2half(d), __float2half(sum));
}

template <fnx::GgmlType type>
__device__ __forceinline__ float gl_vdot(const void* v, const block_q8_1* y, int kbx, int iqs) {
    if constexpr (type == fnx::T_Q4_K)      return fnx::vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q5_K) return fnx::vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q6_K) return fnx::vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == fnx::T_Q8_0) return fnx::vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    else return 0.0f;
}

template <fnx::GgmlType type>
constexpr int gl_vdr() {
    if constexpr (type == fnx::T_Q4_K)      return fnx::VDR_Q4_K;
    else if constexpr (type == fnx::T_Q5_K) return fnx::VDR_Q5_K;
    else if constexpr (type == fnx::T_Q6_K) return fnx::VDR_Q6_K;
    else if constexpr (type == fnx::T_Q8_0) return fnx::VDR_Q8_0;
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
    constexpr int per_block = qi / vdr;     // 16 for Q4_K/Q5_K/Q6_K, 4 for Q8_0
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

    for (int kbx = lane / per_block; kbx < bpr; kbx += bpi) {
        const int kby = kbx * (qk / QK8_1);
#pragma unroll
        for (int t = 0; t < BM; ++t) {
            if (t < b_cnt) {
                acc[t] += gl_vdot<type>(wr, y + (size_t) (b0 + t) * y_stride_blk + kby, kbx, kqs);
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
        } else {
            const int gy = (B + 7) >> 3;
            k_gemm_qdot<T, 8><<<dim3(gx, gy), 128, 0, s>>>(
                reinterpret_cast<const uint8_t*>(w_ptr), rb, x_q8, y_stride, out, n_out, n_in, B);
        }
    };

    if (ggml_type == fnx::T_Q4_K) {
        dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q4_K>{});
    } else if (ggml_type == fnx::T_Q5_K) {
        dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q5_K>{});
    } else if (ggml_type == fnx::T_Q6_K) {
        dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q6_K>{});
    } else if (ggml_type == fnx::T_Q8_0) {
        dispatch_q(std::integral_constant<fnx::GgmlType, fnx::T_Q8_0>{});
    } else if (ggml_type == fnx::T_BF16) {
        const int gx = (n_out + 3) >> 2;
        if (B == 1) k_gemm_dense<30, 1><<<dim3(gx, 1), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
        else        k_gemm_dense<30, 8><<<dim3(gx, (B + 7) >> 3), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
    } else if (ggml_type == fnx::T_F16) {
        const int gx = (n_out + 3) >> 2;
        if (B == 1) k_gemm_dense<1, 1><<<dim3(gx, 1), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
        else        k_gemm_dense<1, 8><<<dim3(gx, (B + 7) >> 3), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
    } else {
        const int gx = (n_out + 3) >> 2;
        if (B == 1) k_gemm_dense<0, 1><<<dim3(gx, 1), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
        else        k_gemm_dense<0, 8><<<dim3(gx, (B + 7) >> 3), 128, 0, s>>>(w_ptr, x_f32, out, n_out, n_in, B);
    }
}

// ---------------------------------------------------------------------------
// QK-Norm + RoPE (Interleaved for Target Sliding, NoPE for Target Full, NeoX for DFlash-2) + KV Write
// ---------------------------------------------------------------------------

__global__ void k_qk_norm_rope_kv(float* __restrict__ q,
                                  const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  const float* __restrict__ q_norm,
                                  const float* __restrict__ k_norm,
                                  __half* __restrict__ cache_k,
                                  __half* __restrict__ cache_v,
                                  int pos0, int kv_cap,
                                  int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base,
                                  bool use_rope, bool interleaved_rope) {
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
        const float freq  = powf(rope_base, -2.0f * (float) tid / (float) head_dim);
        const float theta = (float) (pos0 + row) * freq;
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
        const int slot = (pos0 + row) % kv_cap;
        // Cache layout: [kv_cap, n_kv, head_dim]
        __half* ck = cache_k + ((size_t) slot * n_kv + kv_h) * head_dim;
        __half* cv = cache_v + ((size_t) slot * n_kv + kv_h) * head_dim;
        const float* vr = v + ((size_t) row * n_kv + kv_h) * head_dim;
        ck[i0] = __float2half(x0);
        ck[i1] = __float2half(x1);
        cv[i0] = __float2half(vr[i0]);
        cv[i1] = __float2half(vr[i1]);
    }
}

// ---------------------------------------------------------------------------
// GQA Attention (FP16 KV, Causal for Target, Non-Causal for DFlash-2, SWA Ring Safe)
// ---------------------------------------------------------------------------

// Single-stage online-softmax GQA kernel: grid(n_head, T), block(128) (4 warps per head)
__global__ void k_gqa_attention_fp16(const float* __restrict__ q,
                                     const __half* __restrict__ cache_k,
                                     const __half* __restrict__ cache_v,
                                     float* __restrict__ out,
                                     int pos0, int kv_total_len,
                                     int n_head, int n_kv, int head_dim,
                                     int sw_win, int kv_cap,
                                     bool causal, float scale) {
    const int h   = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (for head_dim == 128)
    const int kv_h = h / (n_head / n_kv);

    const int q_pos  = pos0 + row;
    const int k_end  = causal ? (q_pos + 1) : kv_total_len;
    const int k_start = (sw_win > 0 && k_end > sw_win) ? (k_end - sw_win) : 0;

    const float* qr = q + ((size_t) row * n_head + h) * head_dim;
    const float qv = qr[tid];

    // 128 threads = 4 wave32 warps; use shared memory to reduce dot products across all 128 threads
    __shared__ float s_dot[4];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;
    __shared__ float s_p;

    const int lane = tid & 31;
    const int warp = tid >> 5;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int p = k_start; p < k_end; ++p) {
        const int slot = p % kv_cap;
        const __half* ck = cache_k + ((size_t) slot * n_kv + kv_h) * head_dim;
        const __half* cv = cache_v + ((size_t) slot * n_kv + kv_h) * head_dim;

        float d = warp_sum(qv * __half2float(ck[tid]));
        if (lane == 0) s_dot[warp] = d;
        __syncthreads();
        if (tid == 0) {
            const float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float pr    = expf(score - m_new);
            s_alpha = alpha;
            s_p     = pr;
            m       = m_new;
            l       = l * alpha + pr;
            s_m     = m;
            s_l     = l;
        }
        __syncthreads();
        acc = acc * s_alpha + s_p * __half2float(cv[tid]);
    }

    float* orow = out + ((size_t) row * n_head + h) * head_dim;
    const float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
    orow[tid] = acc * inv_l;
}

// ---------------------------------------------------------------------------
// DFlash-2 Kernels: Dynamic Conv, Local Top-16, Selector Chain-15
// ---------------------------------------------------------------------------

__global__ void k_dflash_conv(const float* __restrict__ x,
                              const float* __restrict__ delta,
                              const float* __restrict__ base,
                              float* __restrict__ y,
                              int rows, int H, int side) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= rows || c >= H) return;
    const size_t i  = (size_t) b * H + c;
    const float* d  = delta + (size_t) b * DF_CONV_PROJ + side * 832 + (c >> 4);
    const float* bk = base + side * 2 * H + c;
    const float a = (bk[0] + d[0]) * x[i];
    const float p = (b == 0) ? 0.0f : ((bk[H] + d[416]) * x[i - H]);
    y[i] = a + p;
}

// Per-card local Top-16 over [vocab_card] logits for each of the 15 draft rows.
// Stores global token IDs (vocab_offset + local_idx).
// Grid: (rows), Block: (256)
__global__ void k_topk16_local(const float* __restrict__ logits,
                               DraftCand* __restrict__ out_cands,
                               int vocab_card, int vocab_offset) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* lr = logits + (size_t) row * vocab_card;

    __shared__ DraftCand s_w[8];
    __shared__ DraftCand s_res[16];
    __shared__ int32_t   picked[16];

    for (int k = 0; k < 16; ++k) {
        float best_v = -1e30f;
        int32_t best_i = -1;
        for (int i = tid; i < vocab_card; i += blockDim.x) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (picked[p] == i) { skip = true; break; }
            }
            if (!skip) {
                const float v = lr[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov   = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i && oi >= 0)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) s_w[warp] = DraftCand{best_v, best_i};
        __syncthreads();
        if (tid == 0) {
            DraftCand w = s_w[0];
            for (int j = 1; j < 8; ++j) {
                if (s_w[j].score > w.score ||
                    (s_w[j].score == w.score && s_w[j].id < w.id && s_w[j].id >= 0)) {
                    w = s_w[j];
                }
            }
            picked[k] = w.id;
            s_res[k]  = DraftCand{w.score, (w.id >= 0) ? (vocab_offset + w.id) : 0};
        }
        __syncthreads();
    }

    if (tid < 16) {
        out_cands[row * 16 + tid] = s_res[tid];
    }
}

// DFlash-2 autoregressive 15-step selector chain on Card 0 (1 block of 512 threads = 16 warps).
// Uses uint16_t BF16 codebooks (portable across HIP & CUDA without CUDA-specific bfloat16 headers).
__global__ void k_dflash_selector_chain15(const uint16_t* __restrict__ pred_cb,
                                          const uint16_t* __restrict__ succ_cb,
                                          const DraftCand* __restrict__ cand,
                                          const float* __restrict__ gate,
                                          int32_t* __restrict__ out_ids,
                                          int32_t anchor_id,
                                          int rank, int vocab) {
    const int warp = threadIdx.x >> 5; // 0..15 (one warp per top-16 candidate)
    const int lane = threadIdx.x & 31;
    __shared__ float   s_scores[16];
    __shared__ int32_t s_next_id;

    int32_t pred_id = (anchor_id >= 0 && anchor_id < vocab) ? anchor_id : 0;
    if (warp == 0 && lane == 0) out_ids[0] = pred_id;

    for (int r = 0; r < 15; ++r) {
        const DraftCand succ = cand[r * 16 + warp];
        const bool ok = (succ.id >= 0 && succ.id < vocab && !isnan(succ.score));
        float v = 0.0f;
        if (ok) {
            for (int k = lane; k < rank; k += 32) {
                const float a = bf16_to_f32(pred_cb[(size_t) pred_id * rank + k]) * gate[r * rank + k];
                v += a * bf16_to_f32(succ_cb[(size_t) succ.id * rank + k]);
            }
            v = warp_sum(v);
        }
        if (lane == 0) s_scores[warp] = ok ? (succ.score + v) : -1e30f;
        __syncthreads();

        if (warp == 0 && lane == 0) {
            float best_s = -1e30f;
            int32_t best_id = cand[r * 16].id;
            for (int j = 0; j < 16; ++j) {
                const DraftCand c = cand[r * 16 + j];
                if (c.id >= 0 && c.id < vocab && s_scores[j] > best_s) {
                    best_s  = s_scores[j];
                    best_id = c.id;
                }
            }
            s_next_id = best_id;
            out_ids[r + 1] = best_id;
        }
        __syncthreads();
        pred_id = s_next_id;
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

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_card; i += blockDim.x) {
        const float v = lr[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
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
