// GPU kernels for NemoChonk-Nano-95B-A7B (Mistral 5 Nano Preview, MXFP4_MOE) dual-GPU split engine.
// Portable across AMD HIP (gfx1100/gfx1201, wave32) and NVIDIA CUDA (sm_86/sm_120, warp32).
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
    return smem[0];
}

// Fast device helper: unpack uint16_t IEEE fp16 to float
static __device__ __forceinline__ float nc_fp16_bits_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

// -----------------------------------------------------------------------------
// 1. Token embedding lookup (Q8_0 row -> broadcast to 3 HC streams [3, N])
// -----------------------------------------------------------------------------
__global__ void k_embd_init_streams(
    const uint8_t* __restrict__ embd_q8,
    int token_id,
    float* __restrict__ streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const size_t row_bytes = (size_t) (N / 32) * 34;
    const uint8_t* row = embd_q8 + (size_t) token_id * row_bytes;
    const int blk = i >> 5;
    const int off = i & 31;
    const uint8_t* bp = row + (size_t) blk * 34;
    uint16_t d16;
    memcpy(&d16, bp, 2);
    const float d = nc_fp16_bits_to_f32(d16);
    const int8_t q = reinterpret_cast<const int8_t*>(bp + 2)[off];
    const float v = d * (float) q;
    streams[0 * N + i] = v;
    streams[1 * N + i] = v;
    streams[2 * N + i] = v;
}

// -----------------------------------------------------------------------------
// 2. Hyper-Connection read + RMSNorm:
//    sum[i] = w.v[0]*s0[i] + w.v[1]*s1[i] + w.v[2]*s2[i]
//    out[i] = sum[i] * rsqrt(mean(sum^2) + eps) * norm[i]
// -----------------------------------------------------------------------------
__global__ void k_hc_read_rmsnorm(
    const float* __restrict__ streams,
    HcVec3 w,
    const float* __restrict__ norm,
    float eps,
    float* __restrict__ out) {
    const int tid = threadIdx.x;  // 256 threads
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = w.v[0] * streams[0 * N + i]
                      + w.v[1] * streams[1 * N + i]
                      + w.v[2] * streams[2 * N + i];
        out[i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(nc_block_sum_256(ss) / (float) N + eps);
    for (int i = tid; i < N; i += 256) {
        out[i] = out[i] * inv * norm[i];
    }
}

// -----------------------------------------------------------------------------
// 3. Hyper-Connection write:
//    streams_new[s', i] = sum_{s=0..2} mix[s'*3+s] * streams[s, i] + w[s'] * upd[i]
// -----------------------------------------------------------------------------
__global__ void k_hc_write(
    float* __restrict__ streams,
    HcMix9 mix,
    HcVec3 w,
    const float* __restrict__ upd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float s0 = streams[0 * N + i];
    const float s1 = streams[1 * N + i];
    const float s2 = streams[2 * N + i];
    const float u  = upd[i];
    streams[0 * N + i] = mix.m[0] * s0 + mix.m[1] * s1 + mix.m[2] * s2 + w.v[0] * u;
    streams[1 * N + i] = mix.m[3] * s0 + mix.m[4] * s1 + mix.m[5] * s2 + w.v[1] * u;
    streams[2 * N + i] = mix.m[6] * s0 + mix.m[7] * s1 + mix.m[8] * s2 + w.v[2] * u;
}

// -----------------------------------------------------------------------------
// 4. Standalone RMSNorm (e.g., ffn_routed_norm [768])
// -----------------------------------------------------------------------------
__global__ void k_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ norm,
    int dim,
    float eps,
    float* __restrict__ out) {
    const int tid = threadIdx.x;  // 256 threads
    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = x[i];
        ss += v * v;
    }
    const float inv = rsqrtf(nc_block_sum_256(ss) / (float) dim + eps);
    for (int i = tid; i < dim; i += 256) {
        out[i] = x[i] * inv * norm[i];
    }
}

// -----------------------------------------------------------------------------
// 5. Full LayerNorm with affine weight & bias (indexer.q_norm [3072], k_norm [128])
// -----------------------------------------------------------------------------
__global__ void k_layernorm_affine(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int dim,
    float eps,
    float* __restrict__ out) {
    const int tid = threadIdx.x;  // 256 threads
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) sum += x[i];
    const float mean = nc_block_sum_256(sum) / (float) dim;
    float var = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv = rsqrtf(nc_block_sum_256(var) / (float) dim + eps);
    for (int i = tid; i < dim; i += 256) {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

// -----------------------------------------------------------------------------
// 6. Clamped ReLU^2: max(0, 16 * tanh(x / 16))^2
// -----------------------------------------------------------------------------
__global__ void k_clamped_relu_sqr(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = clamped_relu_sqr(x[i]);
}

__global__ void k_add_vec(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// -----------------------------------------------------------------------------
// 7. Q8_0 x F32 GEMV (4 warps per block = 128 threads, 1 warp per output row)
//    Optional scale and optional accumulate into dst.
// -----------------------------------------------------------------------------
__global__ void k_q8_0_gemv(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_in,
    int n_out,
    float scale,
    bool add_to_y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const int nb = n_in >> 5;
    const uint8_t* wrow = W + (size_t) row * (size_t) nb * 34;
    float sum = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bp = wrow + (size_t) b * 34;
        uint16_t d16;
        memcpy(&d16, bp, 2);
        const float d = nc_fp16_bits_to_f32(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        const float* xp = x + b * 32;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j += 4) {
            acc += (float) qs[j + 0] * xp[j + 0]
                 + (float) qs[j + 1] * xp[j + 1]
                 + (float) qs[j + 2] * xp[j + 2]
                 + (float) qs[j + 3] * xp[j + 3];
        }
        sum += d * acc;
    }
    sum = nc_warp_sum(sum);
    if (lane == 0) {
        const float v = sum * scale;
        y[row] = add_to_y ? (y[row] + v) : v;
    }
}

// -----------------------------------------------------------------------------
// 8. F32 Router GEMV + Sigmoid + Bias + Top-10 + Normalization * scale
//    ffn_gate_inp: [NEXP=512, N=3072] F32; exp_probs_b: [512] F32
// -----------------------------------------------------------------------------
__global__ void k_f32_router_logits(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int n_in,
    int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const float* wrow = W + (size_t) row * n_in;
    float sum = 0.0f;
    for (int i = lane; i < n_in; i += 32) sum += wrow[i] * x[i];
    sum = nc_warp_sum(sum);
    if (lane == 0) logits[row] = sum;
}

__global__ void k_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    bool bias_on_logits,
    bool norm_weights,
    float scale,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w) {
    if (threadIdx.x != 0) return;
    float probs[NEXP];
    float scores[NEXP];
    for (int e = 0; e < NEXP; ++e) {
        const float lg = logits[e];
        const float p  = sigmoid_f(lg);
        probs[e]  = p;
        scores[e] = (bias_on_logits ? lg : p) + bias[e];
    }
    // Select top-K (K = 10)
    int32_t ids[TOPK];
    float ws[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        int best = -1;
        float best_s = -1e30f;
        for (int e = 0; e < NEXP; ++e) {
            if (scores[e] > best_s) {
                best_s = scores[e];
                best = e;
            }
        }
        ids[k] = best;
        ws[k]  = probs[best];
        scores[best] = -1e30f;
    }
    float denom = 0.0f;
    if (norm_weights) {
        for (int k = 0; k < TOPK; ++k) denom += ws[k];
        if (denom < 1e-20f) denom = 1.0f;
    } else {
        denom = 1.0f;
    }
    for (int k = 0; k < TOPK; ++k) {
        out_ids[k] = ids[k];
        out_w[k]   = (ws[k] / denom) * scale;
    }
}

// -----------------------------------------------------------------------------
// 9. GDP (Gated Delta Product, Householder r=3, d=128, v=64) kernels
//    conv_state: [3, GDP_C_CARD] (rolling history of previous 3 inputs)
//    conv_w:     [GDP_C_CARD, 4] (row-major: channel c has 4 weights w0..w3)
//    qkv_in:     [GDP_C_CARD] (concatenated local Q, K[0..2], V[0..2])
// -----------------------------------------------------------------------------
__global__ void k_gdp_conv1d_silu(
    float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    const float* __restrict__ qkv_in,
    float* __restrict__ mixed_out,
    int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float s0 = conv_state[0 * channels + c];
    const float s1 = conv_state[1 * channels + c];
    const float s2 = conv_state[2 * channels + c];
    const float s3 = qkv_in[c];
    const float* w = conv_w + (size_t) c * 4;
    const float acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
    conv_state[0 * channels + c] = s1;
    conv_state[1 * channels + c] = s2;
    conv_state[2 * channels + c] = s3;
    mixed_out[c] = silu_f(acc);
}

// 1 block per local head (grid = GDP_H_CARD = 12), 64 threads per block (tid = col in 0..63).
// State S for head h: [GDP_D=128, GDP_V=64] row-major, so thread `col` owns S[i*64 + col] (100% coalesced).
__global__ void k_gdp_step(
    const float* __restrict__ mixed,      // [GDP_C_CARD]
    const float* __restrict__ alpha_raw,  // [GDP_H_CARD]
    const float* __restrict__ beta_raw,   // [GDP_R * GDP_H_CARD] ordered (step j, head h)
    const float* __restrict__ gate_raw,   // [GDP_H_CARD * GDP_V]
    const float* __restrict__ ssm_a,      // [GDP_H_CARD]
    const float* __restrict__ ssm_dt_b,   // [GDP_H_CARD]
    const float* __restrict__ ssm_norm,   // [GDP_H_CARD * GDP_V]
    float rms_eps,
    float decay_min,
    float* __restrict__ state_all,        // [GDP_H_CARD * GDP_D * GDP_V]
    float* __restrict__ out_all) {        // [GDP_H_CARD * GDP_V]
    const int h   = blockIdx.x;
    const int col = threadIdx.x;  // 0..63

    __shared__ float sq[GDP_D];
    __shared__ float sk[GDP_R][GDP_D];
    __shared__ float s_reduce[64];

    // Offsets into local `mixed`:
    // Q: [GDP_H_CARD, 128]
    // K: [GDP_R, GDP_H_CARD, 128]
    // V: [GDP_R, GDP_H_CARD, 64]
    const int off_q = h * GDP_D;
    const int base_k = GDP_H_CARD * GDP_D;
    const int base_v = base_k + GDP_R * GDP_H_CARD * GDP_D;

    // Load Q and K[0..2] into shared memory (each of 64 threads loads 2 elements)
    sq[col]          = mixed[off_q + col];
    sq[col + 64]     = mixed[off_q + col + 64];
    #pragma unroll
    for (int j = 0; j < GDP_R; ++j) {
        const int ok = base_k + (j * GDP_H_CARD + h) * GDP_D;
        sk[j][col]      = mixed[ok + col];
        sk[j][col + 64] = mixed[ok + col + 64];
    }
    __syncthreads();

    // L2 normalize Q (+ scale by 1/sqrt(128)) and K[0..2]
    {
        const float q0 = sq[col], q1 = sq[col + 64];
        s_reduce[col] = q0 * q0 + q1 * q1;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (col < s) s_reduce[col] += s_reduce[col + s];
            __syncthreads();
        }
        const float inv_q = rsqrtf(s_reduce[0] + GDP_L2_EPS) * 0.08838834764831845f; // 1/sqrt(128)
        sq[col]      = q0 * inv_q;
        sq[col + 64] = q1 * inv_q;
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < GDP_R; ++j) {
        const float k0 = sk[j][col], k1 = sk[j][col + 64];
        s_reduce[col] = k0 * k0 + k1 * k1;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (col < s) s_reduce[col] += s_reduce[col + s];
            __syncthreads();
        }
        const float inv_k = rsqrtf(s_reduce[0] + GDP_L2_EPS);
        sk[j][col]      = k0 * inv_k;
        sk[j][col + 64] = k1 * inv_k;
        __syncthreads();
    }

    float g = softplus_f(alpha_raw[h] + ssm_dt_b[h]) * ssm_a[h];
    if (decay_min < 0.0f) {
        if (g < decay_min) g = decay_min;
        if (g > 0.0f) g = 0.0f;
    }
    const float decay = expf(g);

    float* S = state_all + (size_t) h * GDP_D * GDP_V;

    // Step j = 0 (with decay on S)
    {
        const float b0 = sigmoid_f(beta_raw[0 * GDP_H_CARD + h]);
        const float v0 = mixed[base_v + (0 * GDP_H_CARD + h) * GDP_V + col];
        float pred = 0.0f;
        for (int i = 0; i < GDP_D; ++i) {
            const float si = S[i * GDP_V + col] * decay;
            S[i * GDP_V + col] = si;
            pred += si * sk[0][i];
        }
        const float delta = b0 * (v0 - pred);
        for (int i = 0; i < GDP_D; ++i) {
            S[i * GDP_V + col] += sk[0][i] * delta;
        }
    }
    // Step j = 1 (no decay)
    {
        const float b1 = sigmoid_f(beta_raw[1 * GDP_H_CARD + h]);
        const float v1 = mixed[base_v + (1 * GDP_H_CARD + h) * GDP_V + col];
        float pred = 0.0f;
        for (int i = 0; i < GDP_D; ++i) {
            pred += S[i * GDP_V + col] * sk[1][i];
        }
        const float delta = b1 * (v1 - pred);
        for (int i = 0; i < GDP_D; ++i) {
            S[i * GDP_V + col] += sk[1][i] * delta;
        }
    }
    // Step j = 2 (no decay, then read out = S^T @ q)
    float out_v = 0.0f;
    {
        const float b2 = sigmoid_f(beta_raw[2 * GDP_H_CARD + h]);
        const float v2 = mixed[base_v + (2 * GDP_H_CARD + h) * GDP_V + col];
        float pred = 0.0f;
        for (int i = 0; i < GDP_D; ++i) {
            pred += S[i * GDP_V + col] * sk[2][i];
        }
        const float delta = b2 * (v2 - pred);
        for (int i = 0; i < GDP_D; ++i) {
            const float si = S[i * GDP_V + col] + sk[2][i] * delta;
            S[i * GDP_V + col] = si;
            out_v += si * sq[i];
        }
    }

    // Gate * SiLU, per-head RMSNorm over v=64, * ssm_norm
    const float gated = out_v * silu_f(gate_raw[h * GDP_V + col]);
    s_reduce[col] = gated * gated;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (col < s) s_reduce[col] += s_reduce[col + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_reduce[0] / (float) GDP_V + rms_eps);
    out_all[h * GDP_V + col] = gated * inv_rms * ssm_norm[h * GDP_V + col];
}

// -----------------------------------------------------------------------------
// 10. NoPE MQA + Lightning Indexer (DSA) kernels
// -----------------------------------------------------------------------------
__global__ void k_mqa_store_kv(
    const float* __restrict__ k_cur,      // [HD=256]
    const float* __restrict__ v_cur,      // [HD=256]
    const float* __restrict__ k_idx_cur,  // [IDX_DIM=128]
    __half* __restrict__ k_cache,         // [max_ctx, HD]
    __half* __restrict__ v_cache,         // [max_ctx, HD]
    __half* __restrict__ k_idx_cache,     // [max_ctx, IDX_DIM]
    int pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HD) {
        k_cache[(size_t) pos * HD + i] = __float2half(k_cur[i]);
        v_cache[(size_t) pos * HD + i] = __float2half(v_cur[i]);
    }
    if (i < IDX_DIM) {
        k_idx_cache[(size_t) pos * IDX_DIM + i] = __float2half(k_idx_cur[i]);
    }
}

// Compute Lightning Indexer scores for all s in [0, n_kv)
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

// NoPE MQA attention: 1 block per local query head (N_HEAD_CARD = 8), 256 threads per block (tid = d in 0..255).
// If topk_idx == nullptr: attends to all positions [0, n_kv).
// Otherwise: attends to the `n_sel` positions listed in `topk_idx[0..n_sel-1]`.
__global__ void k_mqa_attn(
    const float* __restrict__ q_all,      // [N_HEAD_CARD, HD=256]
    const __half* __restrict__ k_cache,   // [max_ctx, HD]
    const __half* __restrict__ v_cache,   // [max_ctx, HD]
    const int32_t* __restrict__ topk_idx, // nullable
    int n_sel,
    float* __restrict__ out_all) {        // [N_HEAD_CARD, HD=256]
    const int h = blockIdx.x;
    const int d = threadIdx.x;  // 0..255
    const float qv = q_all[h * HD + d] * 0.0625f; // 1 / sqrt(256)

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    for (int idx = 0; idx < n_sel; ++idx) {
        const int pos = topk_idx ? topk_idx[idx] : idx;
        const float kv = __half2float(k_cache[(size_t) pos * HD + d]);
        const float score = nc_block_sum_256(qv * kv);
        const float vv = __half2float(v_cache[(size_t) pos * HD + d]);
        if (score > m_max) {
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
    out_all[h * HD + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// -----------------------------------------------------------------------------
// 11. MXFP4 Routed MoE kernels (with per-expert pointer table for ExpertCache!)
// -----------------------------------------------------------------------------
static __device__ __forceinline__ float nc_dot_mxfp4_blk(const uint8_t* bp, const float* xp) {
    const float d = e8m0_to_fp32_half(bp[0]);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = bp[1 + j];
        acc += (float) mxfp4_kval(q & 0x0Fu) * xp[j]
             + (float) mxfp4_kval(q >> 4)    * xp[j + 16];
    }
    return d * acc;
}

// Up projection: [FF_EXP_CARD=2048, MOE_LATENT=768] MXFP4 + fused clamped ReLU^2
// Grid: (FF_EXP_CARD / 4, TOPK), Block: 128 threads (4 warps, 1 warp per output row)
__global__ void k_mxfp4_moe_up_relu2(
    const char* const* __restrict__ ep_up,  // [NEXP] pointers (VRAM slot or mapped host RAM)
    const int32_t* __restrict__ topk_ids,   // [TOPK]
    const float* __restrict__ latent,       // [MOE_LATENT=768]
    float* __restrict__ moe_h) {            // [TOPK, FF_EXP_CARD=2048]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    const int k    = blockIdx.y;
    if (row >= FF_EXP_CARD) return;

    const int e = topk_ids[k];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ep_up[e]) + (size_t) row * EXP_UP_ROW_BYTES;
    constexpr int NB = MOE_LATENT / 32;  // 24 blocks
    float sum = 0.0f;
    if (lane < NB) {
        sum = nc_dot_mxfp4_blk(wrow + (size_t) lane * MXFP4_BLOCK_SIZE, latent + lane * 32);
    }
    sum = nc_warp_sum(sum);
    if (lane == 0) {
        moe_h[(size_t) k * FF_EXP_CARD + row] = clamped_relu_sqr(sum);
    }
}

// Down projection: [MOE_LATENT=768, FF_EXP_CARD=2048] MXFP4 + weighted sum over TOPK=10 experts
// Grid: (MOE_LATENT / 4), Block: 128 threads (4 warps, 1 warp per output row)
__global__ void k_mxfp4_moe_down_accum(
    const char* const* __restrict__ ep_dn,  // [NEXP] pointers
    const int32_t* __restrict__ topk_ids,   // [TOPK]
    const float* __restrict__ topk_w,       // [TOPK]
    const float* __restrict__ moe_h,        // [TOPK, FF_EXP_CARD=2048]
    float* __restrict__ latent_out) {       // [MOE_LATENT=768]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= MOE_LATENT) return;

    constexpr int NB = FF_EXP_CARD / 32;  // 64 blocks (2 per lane for 2 cards)
    float total = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        const int e = topk_ids[k];
        const uint8_t* wrow = reinterpret_cast<const uint8_t*>(ep_dn[e]) + (size_t) row * EXP_DN_ROW_BYTES;
        const float* hk = moe_h + (size_t) k * FF_EXP_CARD;
        float sum = 0.0f;
        for (int b = lane; b < NB; b += 32) {
            sum += nc_dot_mxfp4_blk(wrow + (size_t) b * MXFP4_BLOCK_SIZE, hk + b * 32);
        }
        sum = nc_warp_sum(sum);
        if (lane == 0) total += topk_w[k] * sum;
    }
    if (lane == 0) latent_out[row] = total;
}

}  // namespace fnx::nc
