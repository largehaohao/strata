// loop_adapter.cu - HIP/CUDA kernels and device upload for Open-Channel v4 Pure-Recurrence Loop Adapter.
#include "loop_adapter.hpp"

#include <cublas_v2.h>
#include <cstdio>

namespace fnx {
namespace {

__device__ __forceinline__ float loop_bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ float loop_warp_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
    v += __shfl_xor(v, 32, 64);
#endif
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float loop_block_sum(float v, float* sm) {
    v = loop_warp_sum(v);
    const int ws = warpSize;
    const int lane = threadIdx.x & (ws - 1), w = threadIdx.x / ws;
    const int nw = (int) blockDim.x / ws;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < nw ? sm[lane] : 0.0f;
    t = loop_warp_sum(t);
    __syncthreads();
    return t;
}

// Grid: (HC, T), Block: 256
// Computes:
//   cat[t, 0..D-1]   = ns = norm_s(m_prev)  (with (1 + norm_s_w))
//   cat[t, D..2*D-1] = na = norm_a(anchor)  (with (1 + norm_a_w))
//   stats[(t*HC + h)*2 + 0] = rms(anchor_h)
//   stats[(t*HC + h)*2 + 1] = rms(ns_h)
__global__ void k_loop_entry_norm_concat(const float* __restrict__ anchor, const float* __restrict__ m_prev,
                                         const float* __restrict__ norm_a_w, const float* __restrict__ norm_s_w,
                                         float* __restrict__ cat, float* __restrict__ stats,
                                         int HC, int H, float eps) {
    __shared__ float sm[16];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t row_off = (size_t) t * D + (size_t) h * H;
    const float* a = anchor + row_off;
    const float* s = m_prev + row_off;
    const float* wa = norm_a_w + (size_t) h * H;
    const float* ws = norm_s_w + (size_t) h * H;

    float sa = 0.0f, ss = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* s4 = reinterpret_cast<const float4*>(s);
        for (int d = threadIdx.x; d < H4; d += blockDim.x) {
            const float4 av = a4[d], sv = s4[d];
            sa = fmaf(av.x, av.x, sa); sa = fmaf(av.y, av.y, sa);
            sa = fmaf(av.z, av.z, sa); sa = fmaf(av.w, av.w, sa);
            ss = fmaf(sv.x, sv.x, ss); ss = fmaf(sv.y, sv.y, ss);
            ss = fmaf(sv.z, sv.z, ss); ss = fmaf(sv.w, sv.w, ss);
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float av = a[d], sv = s[d];
            sa += av * av;
            ss += sv * sv;
        }
    }
    sa = loop_block_sum(sa, sm);
    ss = loop_block_sum(ss, sm);
    const float rms_a = sqrtf(sa / (float) H + eps);
    const float inv_a = 1.0f / rms_a;
    const float inv_s = rsqrtf(ss / (float) H + eps);

    float* cat_ns = cat + (size_t) t * (2 * D) + (size_t) h * H;
    float* cat_na = cat_ns + D;
    float sns = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* s4 = reinterpret_cast<const float4*>(s);
        const float4* wa4 = reinterpret_cast<const float4*>(wa);
        const float4* ws4 = reinterpret_cast<const float4*>(ws);
        float4* cns4 = reinterpret_cast<float4*>(cat_ns);
        float4* cna4 = reinterpret_cast<float4*>(cat_na);
        for (int d = threadIdx.x; d < H4; d += blockDim.x) {
            const float4 av = a4[d], sv = s4[d], wav = wa4[d], wsv = ws4[d];
            const float4 ns = make_float4(
                sv.x * inv_s * (1.0f + wsv.x), sv.y * inv_s * (1.0f + wsv.y),
                sv.z * inv_s * (1.0f + wsv.z), sv.w * inv_s * (1.0f + wsv.w));
            const float4 na = make_float4(
                av.x * inv_a * (1.0f + wav.x), av.y * inv_a * (1.0f + wav.y),
                av.z * inv_a * (1.0f + wav.z), av.w * inv_a * (1.0f + wav.w));
            cns4[d] = ns;
            cna4[d] = na;
            sns = fmaf(ns.x, ns.x, sns); sns = fmaf(ns.y, ns.y, sns);
            sns = fmaf(ns.z, ns.z, sns); sns = fmaf(ns.w, ns.w, sns);
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float ns = s[d] * inv_s * (1.0f + ws[d]);
            const float na = a[d] * inv_a * (1.0f + wa[d]);
            cat_ns[d] = ns;
            cat_na[d] = na;
            sns += ns * ns;
        }
    }
    sns = loop_block_sum(sns, sm);
    if (threadIdx.x == 0) {
        const size_t si = ((size_t) t * HC + h) * 2;
        stats[si + 0] = rms_a;
        stats[si + 1] = sqrtf(sns / (float) H + eps);
    }
}

// Coalesced multi-token A projection: w is [out_dim, in_dim] BF16 (transposed at upload), x is [T, in_dim] F32.
// Each block owns one output rank row r and loads w once across up to TM <= 8 tokens.
template <int TM>
__global__ void __launch_bounds__(256) k_loop_bf16_gemv_a(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                           float* __restrict__ y, int in_dim, int out_dim, int T) {
    __shared__ float sm[TM][8];
    const int r = blockIdx.x;
    const int ws = warpSize;
    const int lane = threadIdx.x & (ws - 1), warp = threadIdx.x / ws, nw = 256 / ws;
    const uint16_t* wr = w + (size_t) r * in_dim;
    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

    if ((in_dim & 7) == 0) {
        const int n8 = in_dim >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        for (int k8 = threadIdx.x; k8 < n8; k8 += 256) {
            const uint4 wv = w4[k8];
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t < T) {
                    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * in_dim);
                    const float4 x0 = x4[2 * k8 + 0];
                    const float4 x1 = x4[2 * k8 + 1];
                    float a = acc[t];
                    a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a);
                    a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
                    a = fmaf(w4f, x1.x, a); a = fmaf(w5, x1.y, a);
                    a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
                    acc[t] = a;
                }
            }
        }
    } else {
        for (int k = threadIdx.x; k < in_dim; k += 256) {
            const float wf = loop_bf16_to_f32(wr[k]);
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t < T) acc[t] = fmaf(wf, x[(size_t) t * in_dim + k], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < T) {
            const float v = loop_warp_sum(acc[t]);
            if (lane == 0) sm[t][warp] = v;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < T) {
        float s = 0.0f;
        for (int widx = 0; widx < nw; ++widx) s += sm[threadIdx.x][widx];
        y[(size_t) threadIdx.x * out_dim + r] = s;
    }
}

// Coalesced multi-token B projection: w is [in_dim, out_dim] BF16, tmp is [T, in_dim] F32, delta is [T, out_dim] F32.
// 1 wave32 per block, 2 contiguous columns per thread (uint32_t = 4B -> 128B cache line per wave), reusing w across TM <= 8 tokens.
template <int TM>
__global__ void __launch_bounds__(32) k_loop_bf16_gemv_b(const float* __restrict__ tmp, const uint16_t* __restrict__ w,
                                                          float* __restrict__ delta, int in_dim, int out_dim, int T) {
    __shared__ float sm[TM][128];
    const int col2 = blockIdx.x * 32 + threadIdx.x;
    const int col = col2 * 2;
    const int t0 = blockIdx.y * TM;
    const int tr = min(TM, T - t0);
    const bool valid = col + 1 < out_dim;
    float acc0[TM], acc1[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int r0 = 0; r0 < in_dim; r0 += 128) {
        const int rlim = min(128, in_dim - r0);
        for (int t = 0; t < tr; ++t) {
            const float* tr_row = tmp + (size_t) (t0 + t) * in_dim + r0;
            for (int i = threadIdx.x; i < rlim; i += 32) sm[t][i] = tr_row[i];
        }
        __syncthreads();
        if (valid) {
            for (int rr = 0; rr < rlim; ++rr) {
                const uint32_t w2 = reinterpret_cast<const uint32_t*>(w + (size_t) (r0 + rr) * out_dim)[col2];
                const float w0 = __uint_as_float(w2 << 16);
                const float w1 = __uint_as_float(w2 & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < TM; ++t) {
                    if (t < tr) {
                        const float xv = sm[t][rr];
                        acc0[t] = fmaf(xv, w0, acc0[t]);
                        acc1[t] = fmaf(xv, w1, acc1[t]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        for (int t = 0; t < tr; ++t) {
            *reinterpret_cast<float2*>(&delta[(size_t) (t0 + t) * out_dim + col]) = make_float2(acc0[t], acc1[t]);
        }
    }
}

// Fallback for odd out_dim (not divisible by 2)
__global__ void __launch_bounds__(256) k_loop_bf16_mm_small_k(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                              float* __restrict__ y, int in_dim, int out_dim) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (col >= out_dim) return;
    const float* xr = x + (size_t) t * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) {
        acc = fmaf(xr[k], loop_bf16_to_f32(w[(size_t) k * out_dim + col]), acc);
    }
    y[(size_t) t * out_dim + col] = acc;
}

__global__ void k_loop_bf16_to_f32(const uint16_t* __restrict__ src, size_t n, float* __restrict__ dst) {
    if ((n & 7) == 0) {
        const size_t n8 = n >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
            const uint4 v = s4[i];
            d4[2 * i + 0] = make_float4(
                __uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
            d4[2 * i + 1] = make_float4(
                __uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
        }
    } else {
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
            dst[i] = loop_bf16_to_f32(src[i]);
        }
    }
}

// Grid: (HC, T), Block: 256
// out = anchor + gs_eff * (s_hat - anchor) + gm_eff * delta_scaled
__global__ void k_loop_entry_apply(const float* __restrict__ anchor, const float* __restrict__ cat,
                                   const float* __restrict__ delta, const float* __restrict__ stats,
                                   const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                   float* __restrict__ out, int HC, int H,
                                   bool s_hat_rms_match, bool delta_rms_match, float eps) {
    __shared__ float sm[16];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t off = (size_t) t * D + (size_t) h * H;
    const float* a = anchor + off;
    const float* ns = cat + (size_t) t * (2 * D) + (size_t) h * H;
    const float* del = delta + off;
    float* o = out + off;
    const float* gs = gs_eff + (size_t) h * H;
    const float* gm = gm_eff + (size_t) h * H;

    const size_t si = ((size_t) t * HC + h) * 2;
    const float rms_a = stats[si + 0];
    const float rms_ns = stats[si + 1];
    const float s_scale = s_hat_rms_match ? (rms_a / rms_ns) : rms_a;

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sd = 0.0f;
        if ((H & 3) == 0) {
            const int H4 = H >> 2;
            const float4* del4 = reinterpret_cast<const float4*>(del);
            for (int d = threadIdx.x; d < H4; d += blockDim.x) {
                const float4 dv = del4[d];
                sd = fmaf(dv.x, dv.x, sd); sd = fmaf(dv.y, dv.y, sd);
                sd = fmaf(dv.z, dv.z, sd); sd = fmaf(dv.w, dv.w, sd);
            }
        } else {
            for (int d = threadIdx.x; d < H; d += blockDim.x) { const float v = del[d]; sd += v * v; }
        }
        sd = loop_block_sum(sd, sm);
        d_scale = rms_a * rsqrtf(sd / (float) H + eps);
    }
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* ns4 = reinterpret_cast<const float4*>(ns);
        const float4* del4 = reinterpret_cast<const float4*>(del);
        const float4* gs4 = reinterpret_cast<const float4*>(gs);
        const float4* gm4 = reinterpret_cast<const float4*>(gm);
        float4* o4 = reinterpret_cast<float4*>(o);
        for (int d = threadIdx.x; d < H4; d += blockDim.x) {
            const float4 av = a4[d], nsv = ns4[d], dv = del4[d], gsv = gs4[d], gmv = gm4[d];
            o4[d] = make_float4(
                av.x + gsv.x * (nsv.x * s_scale - av.x) + gmv.x * (dv.x * d_scale),
                av.y + gsv.y * (nsv.y * s_scale - av.y) + gmv.y * (dv.y * d_scale),
                av.z + gsv.z * (nsv.z * s_scale - av.z) + gmv.z * (dv.z * d_scale),
                av.w + gsv.w * (nsv.w * s_scale - av.w) + gmv.w * (dv.w * d_scale));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float av = a[d];
            const float s_hat = ns[d] * s_scale;
            o[d] = av + gs[d] * (s_hat - av) + gm[d] * (del[d] * d_scale);
        }
    }
}

// Grid: (HC, T), Block: 256
// u = norm(m_prev)  with (1 + norm_w)
__global__ void k_loop_mixer_norm(const float* __restrict__ m_prev, const float* __restrict__ norm_w,
                                  float* __restrict__ u, int HC, int H, float eps) {
    __shared__ float sm[16];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t off = (size_t) t * D + (size_t) h * H;
    const float* s = m_prev + off;
    const float* w = norm_w + (size_t) h * H;
    float* dst = u + off;

    float ss = 0.0f;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(s);
        for (int d = threadIdx.x; d < H4; d += blockDim.x) {
            const float4 sv = s4[d];
            ss = fmaf(sv.x, sv.x, ss); ss = fmaf(sv.y, sv.y, ss);
            ss = fmaf(sv.z, sv.z, ss); ss = fmaf(sv.w, sv.w, ss);
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) { const float sv = s[d]; ss += sv * sv; }
    }
    ss = loop_block_sum(ss, sm);
    const float inv_s = rsqrtf(ss / (float) H + eps);
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(s);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int d = threadIdx.x; d < H4; d += blockDim.x) {
            const float4 sv = s4[d], wv = w4[d];
            dst4[d] = make_float4(
                sv.x * inv_s * (1.0f + wv.x), sv.y * inv_s * (1.0f + wv.y),
                sv.z * inv_s * (1.0f + wv.z), sv.w * inv_s * (1.0f + wv.w));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] = s[d] * inv_s * (1.0f + w[d]);
    }
}

// Grid: (HC, T), Block: 256
// Optionally folds pending HcPending (bo_f, inj_f) into x_in before mixing:
//   x_eff = x_in + bo_f[t, :] * 2 / (1 + exp(-inj_f[t, h] / HC))
//   out = one_plus_dkappa * x_eff + gamma * delta_scaled
__global__ void k_loop_mixer_apply(const float* __restrict__ x_in, const float* __restrict__ delta,
                                   const float* __restrict__ one_plus_dkappa, const float* __restrict__ gamma,
                                   float* __restrict__ out, int HC, int H, bool delta_rms_match, float eps,
                                   const float* __restrict__ bo_f, const float* __restrict__ inj_f) {
    __shared__ float sm[16];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t off = (size_t) t * D + (size_t) h * H;
    const float* x = x_in + off;
    const float* del = delta + off;
    float* o = out + off;
    const float* dk = one_plus_dkappa + (size_t) h * H;
    const float* g = gamma + (size_t) h * H;
    const float* bo = bo_f ? (bo_f + (size_t) t * H) : nullptr;
    const float gw = bo_f ? (2.0f / (1.0f + __expf(-inj_f[(size_t) t * HC + h] / (float) HC))) : 0.0f;

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sx = 0.0f, sd = 0.0f;
        if ((H & 3) == 0) {
            const int H4 = H >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const float4* del4 = reinterpret_cast<const float4*>(del);
            const float4* bo4 = bo ? reinterpret_cast<const float4*>(bo) : nullptr;
            for (int d = threadIdx.x; d < H4; d += blockDim.x) {
                float4 xv = x4[d];
                if (bo4) {
                    const float4 bv = bo4[d];
                    xv.x = fmaf(bv.x, gw, xv.x); xv.y = fmaf(bv.y, gw, xv.y);
                    xv.z = fmaf(bv.z, gw, xv.z); xv.w = fmaf(bv.w, gw, xv.w);
                }
                const float4 dv = del4[d];
                sx = fmaf(xv.x, xv.x, sx); sx = fmaf(xv.y, xv.y, sx);
                sx = fmaf(xv.z, xv.z, sx); sx = fmaf(xv.w, xv.w, sx);
                sd = fmaf(dv.x, dv.x, sd); sd = fmaf(dv.y, dv.y, sd);
                sd = fmaf(dv.z, dv.z, sd); sd = fmaf(dv.w, dv.w, sd);
            }
        } else {
            for (int d = threadIdx.x; d < H; d += blockDim.x) {
                const float xv = bo ? fmaf(bo[d], gw, x[d]) : x[d];
                const float dv = del[d];
                sx += xv * xv;
                sd += dv * dv;
            }
        }
        sx = loop_block_sum(sx, sm);
        sd = loop_block_sum(sd, sm);
        d_scale = sqrtf(sx / (float) H + eps) * rsqrtf(sd / (float) H + eps);
    }
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* del4 = reinterpret_cast<const float4*>(del);
        const float4* dk4 = reinterpret_cast<const float4*>(dk);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        const float4* bo4 = bo ? reinterpret_cast<const float4*>(bo) : nullptr;
        float4* o4 = reinterpret_cast<float4*>(o);
        for (int d = threadIdx.x; d < H4; d += blockDim.x) {
            float4 xv = x4[d];
            if (bo4) {
                const float4 bv = bo4[d];
                xv.x = fmaf(bv.x, gw, xv.x); xv.y = fmaf(bv.y, gw, xv.y);
                xv.z = fmaf(bv.z, gw, xv.z); xv.w = fmaf(bv.w, gw, xv.w);
            }
            const float4 dv = del4[d], dkv = dk4[d], gv = g4[d];
            o4[d] = make_float4(
                dkv.x * xv.x + gv.x * (dv.x * d_scale),
                dkv.y * xv.y + gv.y * (dv.y * d_scale),
                dkv.z * xv.z + gv.z * (dv.z * d_scale),
                dkv.w * xv.w + gv.w * (dv.w * d_scale));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float xv = bo ? fmaf(bo[d], gw, x[d]) : x[d];
            o[d] = dk[d] * xv + g[d] * (del[d] * d_scale);
        }
    }
}

void launch_proj_pair(const float* x, const uint16_t* w_a, const uint16_t* w_b_t,
                      float* tmp, float* delta, int in_dim, int R, int D, int Tr,
                      cudaStream_t st, void* blas_void, float* w_f32, size_t w_f32_floats,
                      bool w_preconverted = false) {
    const size_t n_a = (size_t) R * in_dim;
    const size_t n_b = (size_t) R * D;
    if (blas_void != nullptr && w_f32 != nullptr && w_preconverted) {
        cublasHandle_t blas = static_cast<cublasHandle_t>(blas_void);
        const float one = 1.0f, zero = 0.0f;
        cublasStatus_t s1 = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, R, Tr, in_dim, &one, w_f32, in_dim, x, in_dim, &zero, tmp, R);
        if (s1 != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("loop_adapter: cublasSgemm A failed: " + std::to_string((int) s1));
        cublasStatus_t s2 = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, Tr, R, &one, w_f32 + n_a, D, tmp, R, &zero, delta, D);
        if (s2 != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("loop_adapter: cublasSgemm B failed: " + std::to_string((int) s2));
        return;
    }
    if (blas_void != nullptr && w_f32 != nullptr && Tr >= 16 &&
        w_f32_floats >= n_a && w_f32_floats >= n_b) {
        cublasHandle_t blas = static_cast<cublasHandle_t>(blas_void);
        const float one = 1.0f, zero = 0.0f;
        const unsigned g_a = (unsigned) std::min<size_t>(4096, ((n_a + 7) / 8 + 255) / 256);
        const unsigned g_b = (unsigned) std::min<size_t>(4096, ((n_b + 7) / 8 + 255) / 256);
        k_loop_bf16_to_f32<<<g_a, 256, 0, st>>>(w_a, n_a, w_f32);
        cublasStatus_t s1 = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, R, Tr, in_dim, &one, w_f32, in_dim, x, in_dim, &zero, tmp, R);
        if (s1 != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("loop_adapter: cublasSgemm A failed: " + std::to_string((int) s1));
        k_loop_bf16_to_f32<<<g_b, 256, 0, st>>>(w_b_t, n_b, w_f32);
        cublasStatus_t s2 = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, Tr, R, &one, w_f32, D, tmp, R, &zero, delta, D);
        if (s2 != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("loop_adapter: cublasSgemm B failed: " + std::to_string((int) s2));
        return;
    }

    for (int t0 = 0; t0 < Tr; t0 += 8) {
        const int sub = std::min(8, Tr - t0);
        const float* xs = x + (size_t) t0 * in_dim;
        float* tmps = tmp + (size_t) t0 * R;
        if (sub == 1) k_loop_bf16_gemv_a<1><<<R, 256, 0, st>>>(xs, w_a, tmps, in_dim, R, sub);
        else if (sub <= 2) k_loop_bf16_gemv_a<2><<<R, 256, 0, st>>>(xs, w_a, tmps, in_dim, R, sub);
        else if (sub <= 4) k_loop_bf16_gemv_a<4><<<R, 256, 0, st>>>(xs, w_a, tmps, in_dim, R, sub);
        else if (sub == 5) k_loop_bf16_gemv_a<5><<<R, 256, 0, st>>>(xs, w_a, tmps, in_dim, R, sub);
        else if (sub == 6) k_loop_bf16_gemv_a<6><<<R, 256, 0, st>>>(xs, w_a, tmps, in_dim, R, sub);
        else k_loop_bf16_gemv_a<8><<<R, 256, 0, st>>>(xs, w_a, tmps, in_dim, R, sub);
    }

    if ((D & 1) == 0) {
        const int gx = (D / 2 + 31) / 32;
        if (Tr == 1) k_loop_bf16_gemv_b<1><<<dim3(gx, 1), 32, 0, st>>>(tmp, w_b_t, delta, R, D, Tr);
        else if (Tr <= 2) k_loop_bf16_gemv_b<2><<<dim3(gx, 1), 32, 0, st>>>(tmp, w_b_t, delta, R, D, Tr);
        else if (Tr <= 4) k_loop_bf16_gemv_b<4><<<dim3(gx, 1), 32, 0, st>>>(tmp, w_b_t, delta, R, D, Tr);
        else if (Tr == 5) k_loop_bf16_gemv_b<5><<<dim3(gx, 1), 32, 0, st>>>(tmp, w_b_t, delta, R, D, Tr);
        else if (Tr == 6) k_loop_bf16_gemv_b<6><<<dim3(gx, 1), 32, 0, st>>>(tmp, w_b_t, delta, R, D, Tr);
        else k_loop_bf16_gemv_b<8><<<dim3(gx, (Tr + 7) / 8), 32, 0, st>>>(tmp, w_b_t, delta, R, D, Tr);
    } else {
        k_loop_bf16_mm_small_k<<<dim3((D + 255) / 256, Tr), 256, 0, st>>>(tmp, w_b_t, delta, R, D);
    }
}

std::vector<uint16_t> transpose_bf16(const std::vector<uint16_t>& src, int rows, int cols) {
    std::vector<uint16_t> dst((size_t) cols * rows);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            dst[(size_t) c * rows + r] = src[(size_t) r * cols + c];
    return dst;
}

template <typename T>
T* up_vec(const std::vector<T>& v, std::vector<void*>& allocs, std::string& err) {
    T* p = nullptr;
    const size_t bytes = v.size() * sizeof(T);
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) { err = std::string("loop_adapter: cudaMalloc: ") + cudaGetErrorString(e); return nullptr; }
    allocs.push_back(p);
    e = cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = std::string("loop_adapter: cudaMemcpy: ") + cudaGetErrorString(e); return nullptr; }
    return p;
}

}  // namespace

bool LoopAdapterDev::upload(const LoopAdapterHost& host, int device, std::string& err) {
    destroy();
    cfg = host.cfg;
    loaded_extra_passes = host.loaded_extra_passes;
    dev = device;
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) { err = std::string("loop_adapter: cudaSetDevice: ") + cudaGetErrorString(e); return false; }

    const int D = cfg.D(), R = cfg.rank;
    norm_a_w = up_vec(host.norm_a_w, allocs, err); if (!norm_a_w) { destroy(); return false; }
    norm_s_w = up_vec(host.norm_s_w, allocs, err); if (!norm_s_w) { destroy(); return false; }
    entry_a = up_vec(transpose_bf16(host.entry_a_t, 2 * D, R), allocs, err); if (!entry_a) { destroy(); return false; }
    entry_b_t = up_vec(host.entry_b_t, allocs, err); if (!entry_b_t) { destroy(); return false; }

    gs_eff.resize((size_t) loaded_extra_passes, nullptr);
    gm_eff.resize((size_t) loaded_extra_passes, nullptr);
    for (int i = 0; i < loaded_extra_passes; ++i) {
        gs_eff[(size_t) i] = up_vec(host.gs_eff[(size_t) i], allocs, err); if (!gs_eff[(size_t) i]) { destroy(); return false; }
        gm_eff[(size_t) i] = up_vec(host.gm_eff[(size_t) i], allocs, err); if (!gm_eff[(size_t) i]) { destroy(); return false; }
    }

    mixers.resize(host.mixers.size());
    for (size_t mi = 0; mi < host.mixers.size(); ++mi) {
        const auto& hm = host.mixers[mi];
        auto& dm = mixers[mi];
        dm.norm_w = up_vec(hm.norm_w, allocs, err); if (!dm.norm_w) { destroy(); return false; }
        dm.mix_a = up_vec(transpose_bf16(hm.mix_a_t, D, R), allocs, err); if (!dm.mix_a) { destroy(); return false; }
        dm.mix_b_t = up_vec(hm.mix_b_t, allocs, err); if (!dm.mix_b_t) { destroy(); return false; }
        dm.gamma_eff.resize((size_t) loaded_extra_passes, nullptr);
        dm.one_plus_dkappa_eff.resize((size_t) loaded_extra_passes, nullptr);
        for (int i = 0; i < loaded_extra_passes; ++i) {
            dm.gamma_eff[(size_t) i] = up_vec(hm.gamma_eff[(size_t) i], allocs, err); if (!dm.gamma_eff[(size_t) i]) { destroy(); return false; }
            dm.one_plus_dkappa_eff[(size_t) i] = up_vec(hm.one_plus_dkappa_eff[(size_t) i], allocs, err); if (!dm.one_plus_dkappa_eff[(size_t) i]) { destroy(); return false; }
        }
    }
    return true;
}

void LoopAdapterDev::destroy() {
    if (dev >= 0) (void) cudaSetDevice(dev);
    for (void* p : allocs) (void) cudaFree(p);
    allocs.clear();
    gs_eff.clear();
    gm_eff.clear();
    mixers.clear();
    norm_a_w = norm_s_w = nullptr;
    entry_a = entry_b_t = nullptr;
    loaded_extra_passes = 0;
}

void LoopAdapterDev::alloc_scratch(Scratch& sc, int max_rows) {
    free_scratch(sc);
    if (dev >= 0) {
        const cudaError_t e = cudaSetDevice(dev);
        if (e != cudaSuccess) throw std::runtime_error(std::string("loop_adapter: alloc_scratch cudaSetDevice: ") + cudaGetErrorString(e));
    }
    const int D = cfg.D();
    sc.max_rows = max_rows;
    auto chk = [&](cudaError_t e) {
        if (e != cudaSuccess) {
            free_scratch(sc);
            throw std::runtime_error(std::string("loop_adapter: alloc_scratch: ") + cudaGetErrorString(e));
        }
    };
    chk(cudaMalloc(&sc.cat, (size_t) max_rows * (2 * D) * sizeof(float)));
    chk(cudaMalloc(&sc.tmp, (size_t) max_rows * cfg.rank * sizeof(float)));
    chk(cudaMalloc(&sc.delta, (size_t) max_rows * D * sizeof(float)));
    chk(cudaMalloc(&sc.stats, (size_t) max_rows * (cfg.hc * 2) * sizeof(float)));
}

void LoopAdapterDev::free_scratch(Scratch& sc) {
    if (dev >= 0) (void) cudaSetDevice(dev);
    if (sc.cat) (void) cudaFree(sc.cat);
    if (sc.tmp) (void) cudaFree(sc.tmp);
    if (sc.delta) (void) cudaFree(sc.delta);
    if (sc.stats) (void) cudaFree(sc.stats);
    sc = Scratch{};
}

void LoopAdapterDev::launch_entry(const float* anchor, const float* m_prev, float* out, int pass, int T,
                                  const Scratch& sc, cudaStream_t st,
                                  void* blas, float* w_f32, size_t w_f32_floats) const {
    const int HC = cfg.hc, H = cfg.hidden, D = cfg.D(), R = cfg.rank;
    const int pslot = std::min(std::max(pass, 1), loaded_extra_passes) - 1;
    const int slice = std::max(1, sc.max_rows);
    const size_t n_a = (size_t) R * (2 * D), n_b = (size_t) R * D;
    const bool hoist_w = (blas != nullptr && w_f32 != nullptr && T >= 16 && w_f32_floats >= n_a + n_b);
    if (hoist_w) {
        const unsigned g_a = (unsigned) std::min<size_t>(4096, ((n_a + 7) / 8 + 255) / 256);
        const unsigned g_b = (unsigned) std::min<size_t>(4096, ((n_b + 7) / 8 + 255) / 256);
        k_loop_bf16_to_f32<<<g_a, 256, 0, st>>>(entry_a, n_a, w_f32);
        k_loop_bf16_to_f32<<<g_b, 256, 0, st>>>(entry_b_t, n_b, w_f32 + n_a);
    }
    for (int t0 = 0; t0 < T; t0 += slice) {
        const int Tr = std::min(slice, T - t0);
        const float* a_s = anchor + (size_t) t0 * D;
        const float* m_s = m_prev + (size_t) t0 * D;
        float* o_s = out + (size_t) t0 * D;
        k_loop_entry_norm_concat<<<dim3(HC, Tr), 256, 0, st>>>(a_s, m_s, norm_a_w, norm_s_w, sc.cat, sc.stats, HC, H, cfg.eps);
        launch_proj_pair(sc.cat, entry_a, entry_b_t, sc.tmp, sc.delta, 2 * D, R, D, Tr, st, blas, w_f32, w_f32_floats, hoist_w);
        k_loop_entry_apply<<<dim3(HC, Tr), 256, 0, st>>>(a_s, sc.cat, sc.delta, sc.stats,
                                                         gs_eff[(size_t) pslot], gm_eff[(size_t) pslot],
                                                         o_s, HC, H, cfg.s_hat_rms_match, cfg.delta_rms_match, cfg.eps);
    }
}

void LoopAdapterDev::launch_mixer(const float* x_in, const float* m_prev, float* out, int pass, int mixer_idx, int T,
                                  const Scratch& sc, cudaStream_t st,
                                  const float* bo_f, const float* inj_f,
                                  void* blas, float* w_f32, size_t w_f32_floats) const {
    const int HC = cfg.hc, H = cfg.hidden, D = cfg.D(), R = cfg.rank;
    const int pslot = std::min(std::max(pass, 1), loaded_extra_passes) - 1;
    const MixerDev& dm = mixers[(size_t) mixer_idx];
    const int slice = std::max(1, sc.max_rows);
    const size_t n_a = (size_t) R * D, n_b = (size_t) R * D;
    const bool hoist_w = (blas != nullptr && w_f32 != nullptr && T >= 16 && w_f32_floats >= n_a + n_b);
    if (hoist_w) {
        const unsigned g_a = (unsigned) std::min<size_t>(4096, ((n_a + 7) / 8 + 255) / 256);
        const unsigned g_b = (unsigned) std::min<size_t>(4096, ((n_b + 7) / 8 + 255) / 256);
        k_loop_bf16_to_f32<<<g_a, 256, 0, st>>>(dm.mix_a, n_a, w_f32);
        k_loop_bf16_to_f32<<<g_b, 256, 0, st>>>(dm.mix_b_t, n_b, w_f32 + n_a);
    }
    for (int t0 = 0; t0 < T; t0 += slice) {
        const int Tr = std::min(slice, T - t0);
        const float* x_s = x_in + (size_t) t0 * D;
        const float* m_s = m_prev + (size_t) t0 * D;
        float* o_s = out + (size_t) t0 * D;
        const float* bo_s = bo_f ? (bo_f + (size_t) t0 * H) : nullptr;
        const float* inj_s = inj_f ? (inj_f + (size_t) t0 * HC) : nullptr;
        k_loop_mixer_norm<<<dim3(HC, Tr), 256, 0, st>>>(m_s, dm.norm_w, sc.cat, HC, H, cfg.eps);
        launch_proj_pair(sc.cat, dm.mix_a, dm.mix_b_t, sc.tmp, sc.delta, D, R, D, Tr, st, blas, w_f32, w_f32_floats, hoist_w);
        k_loop_mixer_apply<<<dim3(HC, Tr), 256, 0, st>>>(x_s, sc.delta,
                                                         dm.one_plus_dkappa_eff[(size_t) pslot], dm.gamma_eff[(size_t) pslot],
                                                         o_s, HC, H, cfg.delta_rms_match, cfg.eps, bo_s, inj_s);
    }
}

}  // namespace fnx
