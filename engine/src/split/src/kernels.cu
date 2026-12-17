// fnx kernels. Quantized dot products are ggml's (vecdotq.cuh) arithmetic in qdot.cuh, the rest follows llama.cpp's qwen4exp graph
// (src/models/qwen4exp.cpp) operation by operation.
#include "kernels.hpp"
#include "env.hpp"
#include "ring_wait.cuh"
#include "owned.hpp"
#include "qsa_query_split.hpp"
#include "attn_head_split.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>   // HIP: src/hip/mma.h (gfx12 WMMA)

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <atomic>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "qdot.cuh"        // the quantized decode dots (ggml vecdotq.cuh's arithmetic, MIT; see the file)
#include "iqdot_hip.cuh"   // HIP: the i-quant dots with a cheaper sign expansion (same integers as ggml's)

// compiled in parts (Makefile: build/kernels_pN.o with -DFNX_KPART=N), each with its share of the launchers below and
// so only the template kernels they instantiate: one file's ~700 kernels took ~7 minutes on one core
#ifndef FNX_KPART
#error "kernels.cu: compile with -DFNX_KPART=0..24 (one object per part)"
#endif
#define FNX_KPART_IS_MOE (FNX_KPART == 2 || (FNX_KPART >= 9 && FNX_KPART <= 24))
#define FNX_KPART_HAS_EXP8 (FNX_KPART == 2 || FNX_KPART == 10 || FNX_KPART == 12 || FNX_KPART == 14 || FNX_KPART == 16 || FNX_KPART == 18 || FNX_KPART == 19 || FNX_KPART == 23 || FNX_KPART == 24 || FNX_KPART == 99)

namespace fnx {

namespace {

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float bf(uint16_t h) { return __uint_as_float((unsigned) h << 16); }
__device__ __forceinline__ float f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// block-wide sum for blockDim.x <= 1024; every thread gets the result
__device__ float block_sum(float v, float* sh) {
    v = wsum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}
__device__ float block_max(float v, float* sh) {
    v = wmax(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = -INFINITY;
    for (int i = 0; i < nw; ++i) s = fmaxf(s, sh[i]);
    return s;
}

// ---------------------------------------------------------------- q8_1 quantization (ggml's rounding)
}  // namespace
// the split twins of q8_1 activation buffers: one registry for the engine (part 0 holds it)
struct Q8Twin {
    const char* q8;
    size_t bytes;
    int8_t* tq;
    float* td;
};
std::vector<Q8Twin>& q8_twins();
#if FNX_KPART == 0 || FNX_KPART_IS_MOE
block_q8_1* moe_hq_ptr();
#endif
#if FNX_KPART_IS_MOE
void moe_launch_h(const float* gu, int ncols, int npairs, cudaStream_t s);
void moe_launch_h_sh(const float* gu, int ncols, int npairs, const float* sh_gu, int sh_ffs,
                     block_q8_1* sh_hq, int8_t* sh_tq, float* sh_td, int T, cudaStream_t s);
#elif FNX_KPART == 99
inline block_q8_1* moe_hq_ptr() { return nullptr; }
#endif
namespace {
// the twin of the q8_1 rows starting at y (rows of n columns), or nulls
void twin_of(const void* y, int n, int8_t*& tq, float*& td) {
    tq = nullptr;
    td = nullptr;
    for (const Q8Twin& w : q8_twins())
        if ((const char*) y >= w.q8 && (const char*) y < w.q8 + w.bytes) {
            const size_t off = (size_t) ((const char*) y - w.q8), rb = (size_t) (n / 32) * 36;
            if (off % rb) throw std::runtime_error("q8 twin: a q8_1 pointer between rows");
            const size_t r = off / rb;
            tq = w.tq + r * n;
            td = w.td + r * (n / 32);
            return;
        }
}

#if FNX_KPART == 0 || FNX_KPART == 99
__global__ void k_quantize(const float* x, block_q8_1* q, int n, int8_t* tq, float* td) {
    const int row = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32) return;
    const float xi = x[(size_t) row * n + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    block_q8_1& y = q[(size_t) row * (n / 32) + b];
    y.qs[lane] = qv;
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
    if (tq) {
        tq[(size_t) row * n + b * 32 + lane] = qv;
        if (lane == 0) td[(size_t) row * (n / 32) + b] = __half2float(__float2half(d));
    }
}
#endif

// ---------------------------------------------------------------- jobs of quantized matrix x vectors
template <GgmlType type> __device__ __forceinline__ float vdot(const void* v, const block_q8_1* y, int kbx, int iqs) {
    if constexpr (type == T_Q8_0) return vec_dot_q8_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q4_K) return vec_dot_q4_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_K) return vec_dot_q5_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_1) return vec_dot_q5_1_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_0) return vec_dot_q5_0_q8_1(v, y, kbx, iqs);
#if FNX_HIP
    else if constexpr (type == T_IQ2_XXS) return fnx_vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == T_IQ2_XXS) return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs);
#endif
    else if constexpr (type == T_Q4_0) return vec_dot_q4_0_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q6_K) return vec_dot_q6_K_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ4_NL) return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs);
    else if constexpr (type == T_IQ4_XS) return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs);
#if FNX_HIP
    else if constexpr (type == T_IQ3_S) return fnx_vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == T_IQ3_S) return vec_dot_iq3_s_q8_1(v, y, kbx, iqs);
#endif
#if FNX_HIP
    else if constexpr (type == T_IQ3_XXS) return fnx_vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == T_IQ3_XXS) return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs);
#endif
#if FNX_HIP
    else if constexpr (type == T_IQ2_S) return fnx_vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
#else
    else if constexpr (type == T_IQ2_S) return vec_dot_iq2_s_q8_1(v, y, kbx, iqs);
#endif
    else return 0.0f;
}
template <GgmlType type> constexpr int vdr_of() {
    if constexpr (type == T_Q8_0) return VDR_Q8_0;
    else if constexpr (type == T_Q4_K) return VDR_Q4_K;
    else if constexpr (type == T_Q5_K) return VDR_Q5_K;
    else if constexpr (type == T_Q5_1) return VDR_Q5_1;
    else if constexpr (type == T_Q5_0) return VDR_Q5_0;
    else if constexpr (type == T_IQ2_XXS) return VDR_IQ2_XXS;
    else if constexpr (type == T_Q4_0) return VDR_Q4_0;
    else if constexpr (type == T_Q6_K) return VDR_Q6_K;
    else if constexpr (type == T_IQ4_NL) return VDR_IQ4_NL;
    else if constexpr (type == T_IQ4_XS) return VDR_IQ4_XS;
    else if constexpr (type == T_IQ3_S) return VDR_IQ3_S;
    else if constexpr (type == T_IQ3_XXS) return VDR_IQ3_XXS;
    else return VDR_IQ2_S;
}

constexpr int MMVQ_THREADS = 128;

// G lanes per weight row; a block covers MMVQ_THREADS / G rows of one job
template <GgmlType type, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_mmvq(const char* __restrict__ wbase, size_t w_stride, size_t row_bytes,
                                                     int nrows, int ncols, const Job* __restrict__ jobs,
                                                     const int* __restrict__ njobs, int njobs_max,
                                                     const block_q8_1* __restrict__ y, int y_stride,
                                                     float* __restrict__ out, int out_stride) {
    const int ji = blockIdx.y;
    if (ji >= (njobs ? *njobs : njobs_max)) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;                  // lanes that share one weight block
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;                   // weight blocks a group advances per step
    const int gl = threadIdx.x % G, row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const int bpr = ncols / qk, n = jb.n;
    const bool live = row < nrows;
    const char* wr = wbase + (size_t) jb.w * w_stride + (size_t) (live ? row : 0) * row_bytes;
    float tmp[MAXT] = {};
    if (live)
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < MAXT; ++j) {
                if (j >= n) break;
                tmp[j] += vdot<type>(wr, y + (size_t) jb.y[j] * y_stride + kby, kbx, kqs);
            }
        }
#pragma unroll
    for (int j = 0; j < MAXT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) jb.out[j] * out_stride + row] = v;
    }
}

#if FNX_KPART == 1 || FNX_KPART == 99
template <int T>
__global__ void __launch_bounds__(256) k_q6k_head(const char* __restrict__ wbase, size_t row_bytes, int nrows,
                                                  const block_q8_1* __restrict__ y, float* __restrict__ out) {
    static_assert(N % QK_K == 0, "k_q6k_head requires N % 256 == 0");
    constexpr int NB8 = N / QK8_1, BPR = N / QK_K;
    __shared__ block_q8_1 sy[T][NB8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int q = tid; q < T * NB8 * 9; q += 256)
        reinterpret_cast<int*>(&sy[0][0])[q] = reinterpret_cast<const int*>(y)[q];
    __syncthreads();
    const int iqs = lane;
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int q8_word = iqs % QI8_1;
    for (int r = 0; r < 2; ++r) {
        const int row = blockIdx.x * 16 + warp * 2 + r;
        if (row >= nrows) break;
        const char* wr = wbase + (size_t) row * row_bytes;
        float acc[T] = {};
#pragma unroll 1
        for (int kbx = 0; kbx < BPR; ++kbx) {
            const block_q6_K* bq6_K = reinterpret_cast<const block_q6_K*>(wr) + kbx;
            const int vl = get_int_b2(bq6_K->ql, iqs);
            const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
            const int8_t* scales = bq6_K->scales + scale_offset;
            int vi[2], sc[2];
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
                sc[i] = scales[4 * i];
                const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
                const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if FNX_HIP
                vi[i] = (int) (((uint32_t) (vil | vih) + 0x60606060u) ^ 0x80808080u);
#else
                vi[i] = qd_vsubss4((vil | vih), 0x20202020);
#endif
            }
            const float d = __half2float(bq6_K->d);
            const block_q8_1* bx_base = &sy[0][kbx * (QK_K / QK8_1) + bq8_offset];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float sumf = 0.0f;
#pragma unroll
                for (int i = 0; i < QR6_K; ++i) {
                    const block_q8_1* bx = bx_base + (size_t) t * NB8 + 2 * i;
                    const int u = get_int_b4(bx->qs, q8_word);
                    const float d8 = __low2float(bx->ds);
                    sumf += d8 * (qd_dp4a(vi[i], u, 0) * sc[i]);
                }
                acc[t] += d * sumf;
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wsum(acc[t]);
            if (lane == 0) out[(size_t) t * nrows + row] = v;
        }
    }
}

// Opt-in Wave32-friendly interleaved Q8_1 LDS staging for Q6_K LM head (FNX_LM_HEAD_Q6K_IL=1, T=2..8).
// Pre-decodes fp16 scales and packs activation ints across T into padded power-of-2 column lanes for int2/int4/float4 reads,
// preserving the exact per-column summation order of k_q6k_head<T>.
template <int T>
__global__ void __launch_bounds__(256) k_q6k_head_il(const char* __restrict__ wbase, size_t row_bytes, int nrows,
                                                     const block_q8_1* __restrict__ y, float* __restrict__ out) {
    static_assert(T >= 2 && T <= 8, "k_q6k_head_il requires T in 2..8");
    static_assert(N % QK_K == 0, "k_q6k_head_il requires N % 256 == 0");
    constexpr int NB8 = N / QK8_1, BPR = N / QK_K;
    constexpr int CP = T <= 2 ? 2 : (T <= 4 ? 4 : 8);
    __shared__ __align__(16) int sq[NB8][8][CP];
    __shared__ __align__(16) float sd[NB8][CP];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int idx = tid; idx < T * NB8 * 8; idx += 256) {
        const int t = idx / (NB8 * 8), rem = idx - t * (NB8 * 8), b = rem >> 3, w = rem & 7;
        sq[b][w][t] = reinterpret_cast<const int*>(y[(size_t) t * NB8 + b].qs)[w];
    }
    for (int idx = tid; idx < T * NB8; idx += 256) {
        const int t = idx / NB8, b = idx - t * NB8;
        sd[b][t] = __low2float(y[(size_t) t * NB8 + b].ds);
    }
    __syncthreads();
    const int iqs = lane;
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int q8_word = iqs % QI8_1;
    for (int r = 0; r < 2; ++r) {
        const int row = blockIdx.x * 16 + warp * 2 + r;
        if (row >= nrows) break;
        const char* wr = wbase + (size_t) row * row_bytes;
        float acc[T] = {};
#pragma unroll 1
        for (int kbx = 0; kbx < BPR; ++kbx) {
            const block_q6_K* bq6_K = reinterpret_cast<const block_q6_K*>(wr) + kbx;
            const int vl = get_int_b2(bq6_K->ql, iqs);
            const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
            const int8_t* scales = bq6_K->scales + scale_offset;
            int vi[2], sc[2];
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
                sc[i] = scales[4 * i];
                const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
                const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if FNX_HIP
                vi[i] = (int) (((uint32_t) (vil | vih) + 0x60606060u) ^ 0x80808080u);
#else
                vi[i] = qd_vsubss4((vil | vih), 0x20202020);
#endif
            }
            const float d = __half2float(bq6_K->d);
            const int b0 = kbx * (QK_K / QK8_1) + bq8_offset;
            float sumf[T] = {};
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
                const int b = b0 + 2 * i;
                int u[T];
                float d8[T];
                if constexpr (CP == 2) {
                    const int2 u2 = *reinterpret_cast<const int2*>(&sq[b][q8_word][0]);
                    const float2 d2 = *reinterpret_cast<const float2*>(&sd[b][0]);
                    u[0] = u2.x; if constexpr (T > 1) u[1] = u2.y;
                    d8[0] = d2.x; if constexpr (T > 1) d8[1] = d2.y;
                } else {
                    const int4 u4 = *reinterpret_cast<const int4*>(&sq[b][q8_word][0]);
                    const float4 d4 = *reinterpret_cast<const float4*>(&sd[b][0]);
                    u[0] = u4.x; u[1] = u4.y;
                    if constexpr (T > 2) u[2] = u4.z;
                    if constexpr (T > 3) u[3] = u4.w;
                    d8[0] = d4.x; d8[1] = d4.y;
                    if constexpr (T > 2) d8[2] = d4.z;
                    if constexpr (T > 3) d8[3] = d4.w;
                    if constexpr (T > 4) {
                        const int4 u4b = *reinterpret_cast<const int4*>(&sq[b][q8_word][4]);
                        const float4 d4b = *reinterpret_cast<const float4*>(&sd[b][4]);
                        u[4] = u4b.x;
                        if constexpr (T > 5) u[5] = u4b.y;
                        if constexpr (T > 6) u[6] = u4b.z;
                        if constexpr (T > 7) u[7] = u4b.w;
                        d8[4] = d4b.x;
                        if constexpr (T > 5) d8[5] = d4b.y;
                        if constexpr (T > 6) d8[6] = d4b.z;
                        if constexpr (T > 7) d8[7] = d4b.w;
                    }
                }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    sumf[t] += d8[t] * (qd_dp4a(vi[i], u[t], 0) * sc[i]);
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += d * sumf[t];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wsum(acc[t]);
            if (lane == 0) out[(size_t) t * nrows + row] = v;
        }
    }
}

#include "mtp_head_gemv.cuh"
#endif
#include "bf16_weight_load.cuh"
#include "dense.cuh"
#if FNX_KPART == 0 || FNX_KPART == 8 || FNX_KPART_IS_MOE || FNX_KPART == 99
#include "moe.cuh"
#endif
#if FNX_KPART == 2 || FNX_KPART == 99
#include "moe_q4k.cuh"
#endif
#if FNX_KPART_HAS_EXP8
#include "moe_exp8.cuh"
#endif

// ---------------------------------------------------------------- f32 matrix x vectors (router, alpha / beta, gates)
// y[t][row] = W[row] . x[t]: a warp per row (WPR = 1) or a block per row (WPR = 4 warps, the columns split), n = N
template <int T, int WPR, bool BF16 = false>
__global__ void __launch_bounds__(256) k_gemv_f32(const void* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                                 int rows) {
    constexpr int NC = N / 4 / (32 * WPR);   // float4 chunks per lane
    static_assert(N % (4 * 32 * WPR) == 0, "chunks per lane");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = WPR == 1 ? blockIdx.x * 8 + warp : blockIdx.x;
    const int part = WPR == 1 ? 0 : warp;     // this warp's share of the columns
    if (row >= rows) return;
    const size_t first4 = (size_t) row * (N / 4) + part * NC * 32;
    float4 wv[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) wv[i] = load_weight4<BF16>(W, first4 + i * 32 + lane);
    float s[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + part * NC * 32;
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const float4 b = x4[i * 32 + lane];
            a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
        }
        s[t] = wsum(a);
    }
    if (WPR == 1) {
        if (lane < T)
#pragma unroll
            for (int t = 0; t < T; ++t)
                if (t == lane) y[(size_t) t * rows + row] = s[t];
        return;
    }
    __shared__ float red[T][WPR];
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) red[t][warp] = s[t];
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WPR; ++k) v += red[threadIdx.x][k];
        y[(size_t) threadIdx.x * rows + row] = v;
    }
}

// k_gemv_f32<T, 4>'s block for `row`, in a block of Q8S_THREADS (warps past the four take no columns), the same sums
template <int T>
__device__ __forceinline__ void gemv4_block(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int rows,
                                            int row) {
    constexpr int WPR = 4, NC = N / 4 / (32 * WPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float red[T][WPR];
    if (warp < WPR) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + warp * NC * 32;
        float4 wv[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + warp * NC * 32;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const float4 b = x4[i * 32 + lane];
                a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
            }
            a = wsum(a);
            if (lane == 0) red[t][warp] = a;
        }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < WPR; ++k) v += red[threadIdx.x][k];
        y[(size_t) threadIdx.x * rows + row] = v;
    }
}

// a Q8_0 matrix (q8s) and a small f32 one (gemv_f32's block-per-row case) in one launch instead of two streams: the
// f32 rows' blocks first (short; they start at once), then the q8s blocks
template <int T, int R, bool SPLIT, int TPB = Q8S_THREADS>
__global__ void __launch_bounds__(TPB) k_q8s_ab(const Q8Segs g, int rows, int cols, const block_q8_1* __restrict__ y,
                                                       const int8_t* __restrict__ tq, const float* __restrict__ td, const float* __restrict__ W,
                                                       const float* __restrict__ x, float* __restrict__ yf, int rf) {
    if ((int) blockIdx.x < rf) gemv4_block<T>(W, x, yf, rf, blockIdx.x);
    else q8s_block<T, R, SPLIT, false, TPB>(g, rows, cols, y, tq, td, blockIdx.x - rf);
}

template <int T, int KS, bool SPLIT>
__global__ void __launch_bounds__(256) k_q8s_ab_ks(const Q8Segs g, int rows, int cols, const block_q8_1* __restrict__ y,
                                                          const int8_t* __restrict__ tq, const float* __restrict__ td, const float* __restrict__ W,
                                                          const float* __restrict__ x, float* __restrict__ yf, int rf) {
    if ((int) blockIdx.x < rf) gemv4_block<T>(W, x, yf, rf, blockIdx.x);
    else q8s_block_ks<T, KS, SPLIT, false>(g, rows, cols, y, tq, td, blockIdx.x - rf);
}

// ---------------------------------------------------------------- hyper-connection read
#if FNX_KPART == 3 || FNX_KPART == 99
#include "hc.cuh"
#endif

// ---------------------------------------------------------------- MoE routing, swiglu, combine
#if FNX_KPART == 0 || FNX_KPART == 99
__global__ void k_topk(const float* logits, int* topi, float* topw) {
    __shared__ float p[NEXP];
    __shared__ float sh[32];
    __shared__ int si[32];
    const int t = blockIdx.x, e = threadIdx.x;
    const float l = logits[(size_t) t * NEXP + e];
    const float m = block_max(l, sh);
    const float ex = __expf(l - m);
    const float z = block_sum(ex, sh);
    p[e] = ex / z;
    __syncthreads();
    float sel_sum = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        // argmax of p over the block (ties: the lower index)
        float v = p[e];
        int idx = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        __syncthreads();
        if ((e & 31) == 0) { sh[e >> 5] = v; si[e >> 5] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = sh[0];
            int bi = si[0];
            for (int w = 1; w < NEXP / 32; ++w)
                if (sh[w] > bv || (sh[w] == bv && si[w] < bi)) { bv = sh[w]; bi = si[w]; }
            topi[t * TOPK + k] = bi;
            topw[t * TOPK + k] = bv;
            p[bi] = -1.0f;
        }
        __syncthreads();
    }
    if (e == 0) {
        for (int k = 0; k < TOPK; ++k) sel_sum += topw[t * TOPK + k];
        for (int k = 0; k < TOPK; ++k) topw[t * TOPK + k] /= sel_sum;
    }
}

// one thread: distinct experts in first-seen order, each with the tokens (and pairs) that picked it
__global__ void k_jobs(const int* topi, int T, Job* gu, Job* dn, int* njobs) {
    int nj = 0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < TOPK; ++k) {
            const int e = topi[t * TOPK + k], pair = t * TOPK + k;
            int j = 0;
            while (j < nj && gu[j].w != e) ++j;
            if (j == nj) { gu[j].w = e; gu[j].n = 0; dn[j].w = e; dn[j].n = 0; ++nj; }
            gu[j].y[gu[j].n] = t;
            gu[j].out[gu[j].n] = pair;
            ++gu[j].n;
            dn[j].y[dn[j].n] = pair;
            dn[j].out[dn[j].n] = pair;
            ++dn[j].n;
        }
    njobs[0] = nj;
    njobs[1] = nj;
}

__global__ void k_swiglu_q8(const float* g, const float* u, block_q8_1* q, int n) {
    const int row = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= n / 32) return;
    const size_t i = (size_t) row * n + b * 32 + lane;
    const float xi = silu_(g[i]) * u[i];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& y = q[(size_t) row * (n / 32) + b];
    y.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
}

__global__ void k_combine(const float* part, const float* topw, const float* sh, const float* sh_logit, float* out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
    out[(size_t) t * N + i] = s + sigm(sh_logit[t]) * sh[(size_t) t * N + i];
}

// ---------------------------------------------------------------- recurrent layer
__global__ void k_gdn_conv(const float* x, float* hist, const float* w, float* out, int ch, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float win[3 + MAXT];
    for (int i = 0; i < 3; ++i) win[i] = hist[i * ch + c];
    for (int t = 0; t < T; ++t) win[3 + t] = x[(size_t) t * ch + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int t = 0; t < T; ++t)
        out[(size_t) t * ch + c] = silu_(w0 * win[t] + w1 * win[t + 1] + w2 * win[t + 2] + w3 * win[t + 3]);
    for (int i = 0; i < 3; ++i) hist[i * ch + c] = win[T + i];
}

// L2 norm of every q and k head: x / sqrt(sum x^2 + eps)
__global__ void k_gdn_qk_norm(float* conv, int nk, int ch, float eps) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;   // 2 * nk heads of HS
    float* x = conv + (size_t) t * ch + h * HS;
    __shared__ float sh[32];
    const float v = x[i];
    const float ss = block_sum(v * v, sh);
    x[i] = v * rsqrtf(ss + eps);
}

__global__ void k_gdn_gates(const float* alpha, const float* beta_raw, const float* dt, const float* a, float* g, float* beta,
                            int nv, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nv * T) return;
    const int h = i % nv;
    const float x = alpha[i] + dt[h];
    const float sp = x > 20.0f ? x : log1pf(__expf(x));
    g[i] = sp * a[h];
    beta[i] = sigm(beta_raw[i]);
}

// one block per value head; thread (col, part) owns rows [part*32, part*32+32) of state column col.
// S is stored transposed: S_T[col][i] = S[i][col].
__global__ void __launch_bounds__(HS * 4) k_gdn_step(float* S, const float* conv, const float* g, const float* beta, float* o,
                                                    int nk, int nv, int ch, int T) {
    const int lv = blockIdx.x, kh = lv % nk, col = threadIdx.x >> 2, part = threadIdx.x & 3;
    float* st = S + ((size_t) lv * HS + col) * HS + part * 32;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = st[r];
    __shared__ float qs[HS], ks[HS];
    const float scale = rsqrtf((float) HS);
    for (int t = 0; t < T; ++t) {
        const float* row = conv + (size_t) t * ch;
        __syncthreads();
        if (threadIdx.x < HS) qs[threadIdx.x] = row[kh * HS + threadIdx.x];
        else if (threadIdx.x < 2 * HS) ks[threadIdx.x - HS] = row[nk * HS + kh * HS + threadIdx.x - HS];
        __syncthreads();
        const float gv = __expf(g[t * nv + lv]), bv = beta[t * nv + lv];
        const float vv = row[2 * nk * HS + lv * HS + col];
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kv += s[r] * ks[part * 32 + r];
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        const float delta = (vv - gv * kv) * bv;
        float at = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            s[r] = gv * s[r] + ks[part * 32 + r] * delta;
            at += s[r] * qs[part * 32 + r];
        }
        at += __shfl_xor_sync(0xffffffffu, at, 1);
        at += __shfl_xor_sync(0xffffffffu, at, 2);
        if (part == 0) o[(size_t) t * nv * HS + lv * HS + col] = at * scale;
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) st[r] = s[r];
}

// rms_norm(o) * w * sigmoid(z), per value head
__global__ void k_gdn_out_norm(const float* o, const float* z, const float* w, float* y, int nv, float eps) {
    const int t = blockIdx.y, h = blockIdx.x, i = threadIdx.x;
    const size_t at = (size_t) t * nv * HS + h * HS + i;
    __shared__ float sh[32];
    const float v = o[at];
    const float ms = block_sum(v * v, sh) / (float) HS;
#if FNX_27B   // the 27B gates with silu(z), Flash-Next with sigmoid(z)
    y[at] = v * rsqrtf(ms + eps) * w[i] * z[at] * sigm(z[at]);
#else
    y[at] = v * rsqrtf(ms + eps) * w[i] * sigm(z[at]);
#endif
}
#endif

#if FNX_KPART == 4 || FNX_KPART == 99
#include "gdn_core.cuh"
#include "gdn_prompt.cuh"
#include "gdn_wmma_prompt.cuh"
#include "gdn_tc_prompt.cuh"
#endif

// ---------------------------------------------------------------- attention
#if FNX_KPART == 0 || FNX_KPART == 5 || FNX_KPART == 99
// per (t, head): RMS norm with the weight, then NEOX rotary on dims [0, NROT): pairs (i, i + NROT/2)
__device__ void norm_rope(float* x, const float* w, int pos, float eps, const Rope& base, float* sh) {
    const int i = threadIdx.x;   // HD threads
    const float v = x[i];
    const float ms = block_sum(v * v, sh) / (float) HD;
    const float y = v * rsqrtf(ms + eps) * w[i];
    __syncthreads();
    x[i] = y;
    __syncthreads();
    if (i < NROT / 2) {
        const float theta = (float) rope_pos(base, pos, i) * rope_unit_freq(base, i, NROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = x[i], x1 = x[i + NROT / 2];
        x[i] = x0 * cs - x1 * sn;
        x[i + NROT / 2] = x0 * sn + x1 * cs;
    }
}
#endif

#if FNX_KPART == 5 || FNX_KPART == 99
__global__ void k_attn_prep(float* qg, float* k, const float* qn, const float* kn, int nq, int nkv, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.y, h = blockIdx.x, pos0 = *pos0p;
    __shared__ float sh[32];
    if (h < nq) norm_rope(qg + ((size_t) t * nq + h) * 2 * HD, qn, pos0 + t, eps, base, sh);
    else norm_rope(k + ((size_t) t * nkv + (h - nq)) * HD, kn, pos0 + t, eps, base, sh);
}

#include "qsa.cuh"
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
#include "qsa_score_tile.cuh"
#include "qsa_query_exchange.cuh"
#endif
#endif

// split-K attention: block (split s, row t, local KV head kvl) takes positions [s * len, (s + 1) * len) of
// [0, pos0 + t] (len: the context over ATT_SPLITS, rounded up to ATT_CH) in chunks of ATT_CH, for the local q heads
// of that KV head, with an online softmax; it writes each head's running max, sum and HD accumulators. The combine
// (block per local head and row) weighs the splits by exp(max_s - max), divides, and applies sigmoid(gate).
#if FNX_KPART == 0 || FNX_KPART == 5 || FNX_KPART == 99
constexpr int ATT_SPLITS = 16, ATT_CH = 32, ATT_QPK = NQH / NKVH, ATT_MAXH = ATT_QPK, ATT_OWN = NQH / NCARD;
constexpr int ATT_ROWS = 64;   // rows the attention's scratch and merge ring hold (a prompt group; windows use MAXT)
struct AttPart {
    float m, z;
};

// positions <= p that card owns (block j on card kv_card(j)): its blocks before p's block whole, then p's up to p
__device__ __forceinline__ int kv_owned(int p, int card) {
    const int b = p / 4;
    const int blocks = (b + NCARD - 1 - card) / NCARD;   // blocks j < b with j % NCARD == card
    return blocks * 4 + (kv_card(b) == card ? p % 4 + 1 : 0);
}
#endif

#if FNX_KPART == 5 || FNX_KPART == 99
__global__ void __launch_bounds__(HD) k_attn_part(const float* qg, const __half* kc, const __half* vc, KvPages g, float* acc_out,
                                                  AttPart* mz_out, int nq, int q0, int nkv, int kv0, const int* pos0p,
                                                  const int* __restrict__ cells, const int* __restrict__ n_cells, int card, LaneRows lr) {
    // t: the window's row; its position and pages: its lane's (lr), or the sequence's *pos0p + t
    const int s = blockIdx.x, t = blockIdx.y, kvl = blockIdx.z, i = threadIdx.x, lane = i & 31, warp = i >> 5;
    g = row_pages(g, lr, t);
    // the attended positions (local indices on this card): the selection's list, or every owned one up to the row's
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : kv_owned(row_pos(lr, pos0p, t), card);
    // the local q heads of KV head kv0 + kvl: global heads [(kv0 + kvl) * QPK, + QPK) within [q0, q0 + nq)
    const int g0 = max(q0, (kv0 + kvl) * ATT_QPK), g1 = min(q0 + nq, (kv0 + kvl + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int len = ((ctx + ATT_SPLITS - 1) / ATT_SPLITS + ATT_CH - 1) / ATT_CH * ATT_CH;
    const int p0 = s * len, p1 = min(ctx, p0 + len);
    __shared__ float q[ATT_MAXH][HD];
    __shared__ float kk[ATT_CH][HD + 1];
    __shared__ float e[ATT_MAXH][ATT_CH];
    __shared__ float scale[ATT_MAXH];
    for (int k = i; k < nh * HD; k += HD) q[k / HD][k % HD] = qg[((size_t) t * nq + h0 + k / HD) * 2 * HD + k % HD];
    constexpr int HPW = (ATT_MAXH + HD / 32 - 1) / (HD / 32);   // heads per warp: warp w keeps heads w, w + 8
    float m[HPW], z[HPW];
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        m[k] = -INFINITY;
        z[k] = 0.f;
    }
    float acc[ATT_MAXH] = {};
    __syncthreads();
#pragma unroll 1
    for (int c0 = p0; c0 < p1; c0 += ATT_CH) {
        const int np = min(ATT_CH, p1 - c0);
        // the chunk's K rows into shared memory and this thread's dimension of its V rows into registers
        float vr[ATT_CH];
#pragma unroll
        for (int pp = 0; pp < ATT_CH; ++pp) {
            const int pos = pp < np ? (list ? list[c0 + pp] : c0 + pp) : 0;
            if (g.q8) {
                const size_t r = kvq_row(g, pos) + (size_t) kvl * HD + i, sc = kvq_scale(g, pos) + ((size_t) kvl * HD + i) / KV8_GROUP;
                kk[pp][i] = pp < np ? reinterpret_cast<const int8_t*>(kc)[r] * __half2float(kc[sc]) : 0.f;
                vr[pp] = pp < np ? reinterpret_cast<const int8_t*>(vc)[r] * __half2float(vc[sc]) : 0.f;
                continue;
            }
            const size_t r = kvp_row(g, pos) + (size_t) kvl * HD + i;   // nkv == NKVH: a row holds both heads
            kk[pp][i] = pp < np ? __half2float(kc[r]) : 0.f;
            vr[pp] = pp < np ? __half2float(vc[r]) : 0.f;
        }
        __syncthreads();
        // head warp + 8 k: lane = position; its score, then the head's online-softmax step
#pragma unroll
        for (int k = 0; k < HPW; ++k) {
            const int hh = warp + k * (HD / 32);
            if (hh >= nh) break;
            float sacc = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) sacc = fmaf(q[hh][d], kk[lane][d], sacc);
            const float sv = lane < np ? sacc * rsqrtf((float) HD) : -INFINITY;
            const float mn = fmaxf(m[k], wmax(sv));
            const float w = sv == -INFINITY ? 0.f : __expf(sv - mn);
            const float sc = m[k] == -INFINITY ? 0.f : __expf(m[k] - mn);
            z[k] = z[k] * sc + wsum(w);
            m[k] = mn;
            e[hh][lane] = w;
            if (lane == 0) scale[hh] = sc;
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < ATT_MAXH; ++hh)
            if (hh < nh) acc[hh] *= scale[hh];
#pragma unroll
        for (int pp = 0; pp < ATT_CH; ++pp)
#pragma unroll
            for (int hh = 0; hh < ATT_MAXH; ++hh)
                if (hh < nh) acc[hh] = fmaf(e[hh][pp], vr[pp], acc[hh]);
    }
#pragma unroll
    for (int hh = 0; hh < ATT_MAXH; ++hh) {
        if (hh >= nh) break;
        const size_t slot = ((size_t) t * nq + h0 + hh) * ATT_SPLITS + s;
        acc_out[slot * HD + i] = acc[hh];
    }
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        const int hh = warp + k * (HD / 32);
        if (hh < nh && lane == 0) mz_out[((size_t) t * nq + h0 + hh) * ATT_SPLITS + s] = AttPart{m[k], z[k]};
    }
}

// this card's splits of head h, row t, as one partial: part[(t * NQH + h) * (HD + 2)] = acc (HD), m, z
__global__ void __launch_bounds__(HD) k_attn_local(const float* acc_in, const AttPart* mz_in, float* part) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) t * NQH + h) * ATT_SPLITS;
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) {
        const AttPart p = mz_in[base + s];
        if (p.m == -INFINITY) continue;
        const float w = __expf(p.m - mx);
        z = fmaf(w, p.z, z);
        acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
    }
    float* o = part + ((size_t) t * NQH + h) * (HD + 2);
    o[i] = acc;
    if (i == 0) {
        o[HD] = mx;
        o[HD + 1] = z;
    }
}

__global__ void __launch_bounds__(HD) k_attn_part_tree(const float* qg, const __half* kc, const __half* vc, KvPages g, float* acc_out,
                                                        AttPart* mz_out, int nq, int q0, int nkv, int kv0, const int* pos0p,
                                                        const int* __restrict__ cells, const int* __restrict__ n_cells, int card,
                                                        TreeSpec ts) {
    const int s = blockIdx.x, t = blockIdx.y, kvl = blockIdx.z, i = threadIdx.x, lane = i & 31, warp = i >> 5;
    const int pos0 = *pos0p;
    const int prefix_ctx = pos0 > 0 ? kv_owned(pos0 - 1, card) : 0;
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int base_len = list ? n_cells[t] : prefix_ctx;

    int anc_pos[MAXT];
    int n_anc = 0;
    const uint16_t m_anc = ts.anc_mask[t];
    for (int u = 0; u < ts.n_nodes; ++u) {
        if (((m_anc >> u) & 1u) && kv_card((pos0 + u) / 4) == card) {
            const int p = pos0 + u;
            anc_pos[n_anc++] = kv_local_block(p / 4) * 4 + p % 4;
        }
    }
    const int ctx = base_len + n_anc;
    const int g0 = max(q0, (kv0 + kvl) * ATT_QPK), g1 = min(q0 + nq, (kv0 + kvl + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int len = ((ctx + ATT_SPLITS - 1) / ATT_SPLITS + ATT_CH - 1) / ATT_CH * ATT_CH;
    const int p0 = s * len, p1 = min(ctx, p0 + len);

    __shared__ float q[ATT_MAXH][HD];
    __shared__ float kk[ATT_CH][HD + 1];
    __shared__ float e[ATT_MAXH][ATT_CH];
    __shared__ float scale[ATT_MAXH];
    __shared__ int s_pos[ATT_CH];
    __shared__ uint8_t s_valid[ATT_CH];
    for (int k = i; k < nh * HD; k += HD) q[k / HD][k % HD] = qg[((size_t) t * nq + h0 + k / HD) * 2 * HD + k % HD];
    constexpr int HPW = (ATT_MAXH + HD / 32 - 1) / (HD / 32);
    float m[HPW], z[HPW];
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        m[k] = -INFINITY;
        z[k] = 0.f;
    }
    float acc[ATT_MAXH] = {};
    __syncthreads();
#pragma unroll 1
    for (int c0 = p0; c0 < p1; c0 += ATT_CH) {
        const int np = min(ATT_CH, p1 - c0);
        if (i < ATT_CH) {
            int pos_i = 0;
            uint8_t val_i = 0;
            if (i < np) {
                const int idx = c0 + i;
                if (idx < base_len) {
                    pos_i = list ? list[idx] : idx;
                    val_i = (pos_i >= 0 && pos_i < prefix_ctx) ? 1 : 0;
                    if (!val_i) pos_i = 0;
                } else {
                    pos_i = anc_pos[idx - base_len];
                    val_i = 1;
                }
            }
            s_pos[i] = pos_i;
            s_valid[i] = val_i;
        }
        __syncthreads();
        float vr[ATT_CH];
#pragma unroll
        for (int pp = 0; pp < ATT_CH; ++pp) {
            const bool vld = (pp < np) && (s_valid[pp] != 0);
            const int pos = vld ? s_pos[pp] : 0;
            if (g.q8) {
                const size_t r = kvq_row(g, pos) + (size_t) kvl * HD + i, sc = kvq_scale(g, pos) + ((size_t) kvl * HD + i) / KV8_GROUP;
                kk[pp][i] = vld ? reinterpret_cast<const int8_t*>(kc)[r] * __half2float(kc[sc]) : 0.f;
                vr[pp] = vld ? reinterpret_cast<const int8_t*>(vc)[r] * __half2float(vc[sc]) : 0.f;
                continue;
            }
            const size_t r = kvp_row(g, pos) + (size_t) kvl * HD + i;
            kk[pp][i] = vld ? __half2float(kc[r]) : 0.f;
            vr[pp] = vld ? __half2float(vc[r]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < HPW; ++k) {
            const int hh = warp + k * (HD / 32);
            if (hh >= nh) break;
            float sacc = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) sacc = fmaf(q[hh][d], kk[lane][d], sacc);
            const float sv = (lane < np && s_valid[lane]) ? sacc * rsqrtf((float) HD) : -INFINITY;
            const float mn = fmaxf(m[k], wmax(sv));
            const float w = sv == -INFINITY ? 0.f : __expf(sv - mn);
            const float sc = m[k] == -INFINITY ? 0.f : __expf(m[k] - mn);
            z[k] = z[k] * sc + wsum(w);
            m[k] = mn;
            e[hh][lane] = w;
            if (lane == 0) scale[hh] = sc;
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < ATT_MAXH; ++hh)
            if (hh < nh) acc[hh] *= scale[hh];
#pragma unroll
        for (int pp = 0; pp < ATT_CH; ++pp)
#pragma unroll
            for (int hh = 0; hh < ATT_MAXH; ++hh)
                if (hh < nh) acc[hh] = fmaf(e[hh][pp], vr[pp], acc[hh]);
    }
#pragma unroll
    for (int hh = 0; hh < ATT_MAXH; ++hh) {
        if (hh >= nh) break;
        const size_t slot = ((size_t) t * nq + h0 + hh) * ATT_SPLITS + s;
        acc_out[slot * HD + i] = acc[hh];
    }
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        const int hh = warp + k * (HD / 32);
        if (hh < nh && lane == 0) mz_out[((size_t) t * nq + h0 + hh) * ATT_SPLITS + s] = AttPart{m[k], z[k]};
    }
}

// (m, z, a) merged with (m2, z2, a2): the softmax of the union of their positions
__device__ __forceinline__ void att_merge(float& m, float& z, float& a, float m2, float z2, float a2) {
    const float mn = fmaxf(m, m2);
    const float w1 = m == -INFINITY ? 0.f : __expf(m - mn), w2 = m2 == -INFINITY ? 0.f : __expf(m2 - mn);
    z = w1 * z + w2 * z2;
    a = w1 * a + w2 * a2;
    m = mn;
}

// the cards' partials reduced onto each head's card (chunk c: heads [ATT_OWN c, ATT_OWN (c + 1))) in NCARD - 1 hops on
// the ring: card g sends its partial of chunk g - 1 to g + 1; each card after merges its own into it and sends it on,
// until the chunk's card, which merges its own last and applies the gate: out[t][h - ATT_OWN g] for its heads. fp32 LL
// words, one receive slot per hop.
__global__ void __launch_bounds__(HD) k_att_merge(AttRing r, const float* qg, const float* part, float* out, int T,
                                                  const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, i = threadIdx.x, hl = blockIdx.x, t = blockIdx.y;   // head hl of a chunk (0..ATT_OWN-1), row t
    constexpr int W = HD + 2;
    const size_t slot_sz = (size_t) ATT_ROWS * ATT_OWN * W, set_sz = (NCARD - 1) * slot_sz;
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * set_sz;
    unsigned long long* nin = (unsigned long long*) r.next_in + (tag & 1) * set_sz;
    auto word = [&](unsigned long long* b, int step, int k) { return b + step * slot_sz + ((size_t) t * ATT_OWN + hl) * W + k; };
    auto mine = [&](int chunk, int k) { return part[((size_t) t * NQH + chunk * ATT_OWN + hl) * W + k]; };
    auto put = [&](unsigned long long* p, float v) {
        *(volatile unsigned long long*) p = (unsigned long long) __float_as_uint(v) | ((unsigned long long) tag << 32);
    };
    auto take = [&](const unsigned long long* p) {
        const auto t0 = ring_clock();
        unsigned long long w;
        for (;;) {
            w = ring_load_sys(p);
            if ((unsigned) (w >> 32) == tag) break;
            if (ring_expired(t0, r.timeout_ticks)) { atomicOr(r.err, 1u); break; }
        }
        return __uint_as_float((unsigned) w);
    };
    // hop 1: my partial of chunk g - 1
    {
        const int c = (g + NCARD - 1) % NCARD;
        put(word(nin, 0, i), mine(c, i));
        if (i == 0) {
            put(word(nin, 0, HD), mine(c, HD));
            put(word(nin, 0, HD + 1), mine(c, HD + 1));
        }
    }
    // hop s + 1: chunk g - 1 - s from g - 1, merged with mine, on towards its card
#pragma unroll
    for (int s = 1; s < NCARD - 1; ++s) {
        const int c = (g + 2 * NCARD - 1 - s) % NCARD;
        float m = take(word(in, s - 1, HD)), z = take(word(in, s - 1, HD + 1)), a = take(word(in, s - 1, i));
        att_merge(m, z, a, mine(c, HD), mine(c, HD + 1), mine(c, i));
        put(word(nin, s, i), a);
        if (i == 0) {
            put(word(nin, s, HD), m);
            put(word(nin, s, HD + 1), z);
        }
    }
    // my chunk: the others' merged partial, then mine; the gate
    {
        float m = take(word(in, NCARD - 2, HD)), z = take(word(in, NCARD - 2, HD + 1)), a = take(word(in, NCARD - 2, i));
        att_merge(m, z, a, mine(g, HD), mine(g, HD + 1), mine(g, i));
        const int hg = g * ATT_OWN + hl;
        out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
    }
}

// The same merge in ONE hop (NCARD > 2): card g pushes its partial of chunk c into owner c's receive slot (slot (g - c - 1) mod NCARD, one per
// sender, the ring's NCARD - 1 slots), then merges the chunk it owns: its own partial and the senders' in card order 0 .. NCARD - 1.
// A hop on HIP costs a cross-card flag round trip (13-20 us); the ring's NCARD - 1 of them were most of the merge's 360 us on four cards.
__global__ void __launch_bounds__(HD) k_att_merge_a2a(AttRing r, const float* qg, const float* part, float* out, int T,
                                                      const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, i = threadIdx.x, hl = blockIdx.x, t = blockIdx.y;
    constexpr int W = HD + 2;
    const size_t slot_sz = (size_t) ATT_ROWS * ATT_OWN * W, set_sz = (NCARD - 1) * slot_sz;
    auto slot_of = [&](int sender, int owner) { return ((sender - owner - 1) % NCARD + NCARD) % NCARD; };   // 0 .. NCARD - 2 for sender != owner
    auto word = [&](unsigned long long* b, int step, int k) { return b + step * slot_sz + ((size_t) t * ATT_OWN + hl) * W + k; };
    auto mine = [&](int chunk, int k) { return part[((size_t) t * NQH + chunk * ATT_OWN + hl) * W + k]; };
    auto put = [&](unsigned long long* p, float v) {
        *(volatile unsigned long long*) p = (unsigned long long) __float_as_uint(v) | ((unsigned long long) tag << 32);
    };
    auto take = [&](const unsigned long long* p) {
        const auto t0 = ring_clock();
        unsigned long long w;
        for (;;) {
            w = ring_load_sys(p);
            if ((unsigned) (w >> 32) == tag) break;
            if (ring_expired(t0, r.timeout_ticks)) { atomicOr(r.err, 1u); break; }
        }
        return __uint_as_float((unsigned) w);
    };
    for (int c = 0; c < NCARD; ++c) {   // push my partial of every other card's chunk to its owner
        if (c == g) continue;
        unsigned long long* in_c = (unsigned long long*) r.peer_in[c] + (tag & 1) * set_sz;
        const int sl = slot_of(g, c);
        put(word(in_c, sl, i), mine(c, i));
        if (i == 0) {
            put(word(in_c, sl, HD), mine(c, HD));
            put(word(in_c, sl, HD + 1), mine(c, HD + 1));
        }
    }
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * set_sz;
    float m = 0.f, z = 0.f, a = 0.f;
    for (int src = 0; src < NCARD; ++src) {   // merge in card order: the same on whichever card owns the chunk
        float m2, z2, a2;
        if (src == g) m2 = mine(g, HD), z2 = mine(g, HD + 1), a2 = mine(g, i);
        else {
            const int sl = slot_of(src, g);
            m2 = take(word(in, sl, HD)), z2 = take(word(in, sl, HD + 1)), a2 = take(word(in, sl, i));
        }
        if (src == 0) m = m2, z = z2, a = a2;
        else att_merge(m, z, a, m2, z2, a2);
    }
    const int hg = g * ATT_OWN + hl;
    out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
}

__global__ void __launch_bounds__(HD) k_attn_combine(const float* qg, const float* acc_in, const AttPart* mz_in, float* out,
                                                     int nq) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) t * nq + h) * ATT_SPLITS;
    float mx = -INFINITY;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) mx = fmaxf(mx, mz_in[base + s].m);
    float z = 0.f, acc = 0.f;
#pragma unroll
    for (int s = 0; s < ATT_SPLITS; ++s) {
        const AttPart p = mz_in[base + s];
        if (p.m == -INFINITY) continue;
        const float w = __expf(p.m - mx);
        z = fmaf(w, p.z, z);
        acc = fmaf(w, acc_in[(base + s) * HD + i], acc);
    }
    out[((size_t) t * nq + h) * HD + i] = acc / z * sigm(qg[((size_t) t * nq + h) * 2 * HD + HD + i]);
}

#include "attn_prompt.cuh"
#include "attn_prompt_i8.cuh"
#endif
#if FNX_KPART == 0 || FNX_KPART == 5 || FNX_KPART == 99
#include "attn_heads.cuh"
#endif
#if FNX_KPART == 5 || FNX_KPART == 99
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
#include "attn_heads_packed.cuh"
#endif

__global__ void __launch_bounds__(256) k_mtp_qsa_sparse_cells(
    const int* __restrict__ l39_cells, const int* __restrict__ l39_ncells,
    const int* __restrict__ src_row_ptr, const int* __restrict__ ctl,
    int T, int max_sparse_total, int local_win_total,
    int* __restrict__ out_cells, int* __restrict__ out_ncells,
    int card, int n_parts) {
    const int t = blockIdx.y;
    const int part_idx = blockIdx.z;
    const int tid = threadIdx.x;
    const int part_card = (n_parts == 2) ? part_idx : card;
    const int p = ctl[0] + t;
    const int owned = kv_owned(p, part_card);
    const int src_row = *src_row_ptr;
    const int src_n = l39_ncells[part_idx * MAXT + src_row];
    int* dst_ncells = out_ncells + part_idx * T + t;
    if (src_n < 0) {
        if (tid == 0) *dst_ncells = -1;
        return;
    }
    const int max_sp = max(1, (max_sparse_total + NCARD - 1) / NCARD);
    const int loc_win = max(1, (local_win_total + NCARD - 1) / NCARD);
    if (owned <= max_sp + loc_win) {
        if (tid == 0) *dst_ncells = -1;
        return;
    }
    const int local_lo = owned - loc_win;
    const int* src_row_cells = l39_cells + ((size_t) part_idx * MAXT + src_row) * QSA_MAXSEL;
    int* dst_row_cells = out_cells + ((size_t) part_idx * T + t) * QSA_MAXSEL;
    const int cap_c = min(src_n, QSA_MAXSEL);
    __shared__ int cand[QSA_MAXSEL];
    __shared__ int s_n_sp;
    for (int i = tid; i < cap_c; i += 256) cand[i] = src_row_cells[i];
    __syncthreads();
    if (tid == 0) {
        int cnt = 0;
        const int sink_end = min(16, local_lo);
        for (int c = 0; c < sink_end && cnt < max_sp; ++c) dst_row_cells[cnt++] = c;
        int n_u = 0;
        int prev = sink_end - 1;
        for (int i = 0; i < cap_c; ++i) {
            const int c = cand[i];
            if (c < sink_end || c >= local_lo) continue;
            if (c != prev) { cand[n_u++] = c; prev = c; }
        }
        const int rem = max_sp - cnt;
        if (n_u <= rem) {
            for (int k = 0; k < n_u; ++k) dst_row_cells[cnt++] = cand[k];
        } else if (rem > 0) {
            const int n_tail = rem / 2;
            const int n_head = rem - n_tail;
            const int head_avail = n_u - n_tail;
            for (int k = 0; k < n_head; ++k) {
                const int idx = (int) (((long long) k * head_avail) / n_head);
                dst_row_cells[cnt++] = cand[idx];
            }
            for (int k = head_avail; k < n_u && cnt < max_sp; ++k) dst_row_cells[cnt++] = cand[k];
        }
        s_n_sp = cnt;
    }
    __syncthreads();
    const int n_sp = s_n_sp;
    for (int j = tid; j < loc_win; j += 256) dst_row_cells[n_sp + j] = local_lo + j;
    __syncthreads();
    if (tid == 0) *dst_ncells = n_sp + loc_win;
}
#endif
#if FNX_KPART == 0 || FNX_KPART == 99
#include "topk.cuh"
#include "topk_parts.cuh"
#endif

// ---------------------------------------------------------------- PLE block
#if FNX_KPART == 0 || FNX_KPART == 99
// part 1 per (row, stream): grouped norms of key and hidden, the gate, the gated value and its grouped norm
__global__ void __launch_bounds__(1024) k_ple_gate(const float* R, const float* key, const float* value, const float* nk,
                                                   const float* nq, const float* nc, float* gated, float* normd, float eps) {
    const int t = blockIdx.y, c = blockIdx.x;
    __shared__ float sh[32];
    float kk[3], qq[3], vv[3];
    float sk = 0.f, sq = 0.f;
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        kk[r] = i < N ? key[(size_t) t * D + c * N + i] : 0.f;
        qq[r] = i < N ? R[(size_t) t * D + c * N + i] : 0.f;
        vv[r] = i < N ? value[(size_t) t * N + i] : 0.f;
        sk += kk[r] * kk[r];
        sq += qq[r] * qq[r];
    }
    const float rk = rsqrtf(block_sum(sk, sh) / (float) N + eps);
    const float rq = rsqrtf(block_sum(sq, sh) / (float) N + eps);
    float dot = 0.f;
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        if (i < N) dot += (kk[r] * rk * nk[c * N + i]) * (qq[r] * rq * nq[c * N + i]);
    }
    const float s = block_sum(dot, sh) / sqrtf((float) N);
    const float gate = sigm((s > 0.f ? 1.f : (s < 0.f ? -1.f : 0.f)) * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    float sg = 0.f;
    for (int r = 0; r < 3; ++r) {
        vv[r] *= gate;
        sg += vv[r] * vv[r];
    }
    const float rg = rsqrtf(block_sum(sg, sh) / (float) N + eps);
    for (int r = 0; r < 3; ++r) {
        const int i = threadIdx.x + r * 1024;
        if (i < N) {
            gated[(size_t) t * D + c * N + i] = vv[r];
            normd[(size_t) t * D + c * N + i] = vv[r] * rg * nc[c * N + i];
        }
    }
}

// part 2 per channel: the dilated causal conv over the history (9 rows) and this window, silu, residual update
// hsnap [MAXT][9][D]: the history kept when only the first n rows are (variant n - 1, n < T)
__global__ void k_ple_conv(float* R, const float* gated, const float* normd, const float* w, float* hist, float* hsnap, int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= D) return;
    constexpr int H = 9, DIL = 3;
    float pad[H + MAXT];
    for (int i = 0; i < H; ++i) pad[i] = hist[i * D + ch];
    for (int t = 0; t < T; ++t) pad[H + t] = normd[(size_t) t * D + ch];
    for (int t = 0; t < T; ++t) {
        float s = 0.f;
        for (int k = 0; k < 4; ++k) s += w[ch * 4 + k] * pad[H + t - (3 - k) * DIL];
        R[(size_t) t * D + ch] += gated[(size_t) t * D + ch] + silu_(s);
    }
    for (int i = 0; i < H; ++i) hist[i * D + ch] = pad[T + i];
    for (int n = 1; n < T; ++n)
        for (int i = 0; i < H; ++i) hsnap[((size_t) (n - 1) * H + i) * D + ch] = pad[n + i];
}

__global__ void k_ple_conv_tree(float* R, const float* gated, const float* normd, const float* w,
                                const float* hist, float* hsnap, TreeSpec ts) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= D) return;
    constexpr int H = 9, DIL = 3;
    float h_in[H], n_in[MAXT];
    for (int i = 0; i < H; ++i) h_in[i] = hist[i * D + ch];
    for (int t = 0; t < ts.n_nodes; ++t) n_in[t] = normd[(size_t) t * D + ch];
    for (int t = 0; t < ts.n_nodes; ++t) {
        float s = 0.f;
        for (int k = 0; k < 4; ++k) {
            int cur = t, rem = (3 - k) * DIL;
            while (rem > 0 && cur >= 0) { cur = ts.parent[cur]; --rem; }
            const float val = (cur >= 0) ? n_in[cur] : h_in[8 - rem];
            s += w[ch * 4 + k] * val;
        }
        R[(size_t) t * D + ch] += gated[(size_t) t * D + ch] + silu_(s);
        for (int i = 0; i < H; ++i) {
            int cur = t, rem = (H - 1) - i;
            while (rem > 0 && cur >= 0) { cur = ts.parent[cur]; --rem; }
            hsnap[((size_t) t * H + i) * D + ch] = (cur >= 0) ? n_in[cur] : h_in[8 - rem];
        }
    }
}

// ---------------------------------------------------------------- ring sum (LL words: two fp16 values | tag << 32)
constexpr int RCH = N / NCARD + 1;     // words per slot row (more than a chunk's pairs)
constexpr int RSTEPS = NCARD - 1;      // receive slots: the reduce hops
constexpr int NP = N / 2;          // pairs per row
// fp32 words: one value | tag per word, pair i at words 2i, 2i + 1
__device__ __forceinline__ void rput32(unsigned long long* p, float2 v, unsigned tag, unsigned* err) {
    if (!(isfinite(v.x) && isfinite(v.y))) atomicOr(err, 2u);
    const unsigned long long t = (unsigned long long) tag << 32;
    *(volatile unsigned long long*) p = (unsigned long long) __float_as_uint(v.x) | t;
    *(volatile unsigned long long*) (p + 1) = (unsigned long long) __float_as_uint(v.y) | t;
}
__device__ __forceinline__ float rtake1(const unsigned long long* p, unsigned tag, unsigned* err, unsigned long long limit) {
    const auto t0 = ring_clock();
    unsigned long long w;
    for (;;) {
        w = ring_load_sys(p);
        if ((unsigned) (w >> 32) == tag) break;
        if (ring_expired(t0, limit)) { atomicOr(err, 1u); break; }
    }
    return __uint_as_float((unsigned) w);
}
__device__ __forceinline__ void rput(unsigned long long* p, float2 v, unsigned tag, unsigned* err) {
    if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);   // out of range (or NaN)
    const __half2 h = __floats2half2_rn(v.x, v.y);
    *(volatile unsigned long long*) p = (unsigned long long) *reinterpret_cast<const unsigned*>(&h) | ((unsigned long long) tag << 32);
}
__device__ __forceinline__ float2 rtake(const unsigned long long* p, unsigned tag, unsigned* err, unsigned long long limit) {
    const auto t0 = ring_clock();
    unsigned long long w;
    for (;;) {
        w = ring_load_sys(p);
        if ((unsigned) (w >> 32) == tag) break;
        if (ring_expired(t0, limit)) { atomicOr(err, 1u); break; }
    }
    const unsigned lo = (unsigned) w;
    return __half22float2(*reinterpret_cast<const __half2*>(&lo));
}
__device__ __forceinline__ int clo(int k) { return k * NP / NCARD; }   // in pairs
__device__ __forceinline__ int chi(int k) { return (k + 1) * NP / NCARD; }
__device__ __forceinline__ float2 add2(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

// this card's addend for element (t, i): x, or the routed experts' weighted rows plus the gated shared row
__device__ __forceinline__ float ring_x(const float* x, const RingMoe& m, int T, int t, int i) {
    if (!m.part) return x[(size_t) t * N + i];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) s = fmaf(m.topw[t * TOPK + k], m.part[((size_t) t * TOPK + k) * N + i], s);
    return fmaf(sigm(m.logits[(size_t) t * (NEXP + 1) + NEXP]), m.part[((size_t) T * TOPK + t) * N + i], s);
}
__device__ __forceinline__ float2 ring_x2(const float* x, const RingMoe& m, int T, int t, int p) {
    return make_float2(ring_x(x, m, T, t, 2 * p), ring_x(x, m, T, t, 2 * p + 1));
}
__device__ __forceinline__ float2 ring_x2_vec(const float* x, const RingMoe& m, int T, int t, int p) {
    if (!m.part) return reinterpret_cast<const float2*>(x + (size_t) t * N)[p];
    float2 s = make_float2(0.f, 0.f);
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const float w = m.topw[t * TOPK + k];
        const float2 pv = reinterpret_cast<const float2*>(m.part + ((size_t) t * TOPK + k) * N)[p];
        s.x = fmaf(w, pv.x, s.x);
        s.y = fmaf(w, pv.y, s.y);
    }
    const float sg = sigm(m.logits[(size_t) t * (NEXP + 1) + NEXP]);
    const float2 sh = reinterpret_cast<const float2*>(m.part + ((size_t) T * TOPK + t) * N)[p];
    return make_float2(fmaf(sg, sh.x, s.x), fmaf(sg, sh.y, s.y));
}

template <bool F32>
__global__ void k_ring(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    constexpr int W = F32 ? 2 : 1;   // words per pair
    auto put = [&](unsigned long long* p, float2 v, unsigned tg) {
        if constexpr (F32) rput32(p, v, tg, r.err);
        else rput(p, v, tg, r.err);
    };
    auto take = [&](const unsigned long long* p, unsigned tg) {
        if constexpr (F32) return make_float2(rtake1(p, tg, r.err, r.timeout_ticks), rtake1(p + 1, tg, r.err, r.timeout_ticks));
        else return rtake(p, tg, r.err, r.timeout_ticks);
    };
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x, g = r.card;
    // two buffer sets, alternating by tag: a card can start sum k+1 before a peer has drained sum k, never k+2
    const size_t in_set = (size_t) RSTEPS * r.rows * RCH * W, ag_set = (size_t) r.rows * N * W;
    unsigned long long* in = (unsigned long long*) r.in + (tag & 1) * in_set;
    unsigned long long* nin = (unsigned long long*) r.next_in + (tag & 1) * in_set;
    unsigned long long* ag = (unsigned long long*) r.ag + (tag & 1) * ag_set;
    unsigned long long* nag = (unsigned long long*) r.next_ag + (tag & 1) * ag_set;
    auto slot = [&](unsigned long long* b, int s, int t, int i) { return b + (((size_t) s * r.rows + t) * RCH + i) * W; };
    {   // step 0: my part of chunk g to g+1
        const int lo = clo(g), len = chi(g) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            put(slot(nin, 0, t, i), ring_x2(x, m, T, t, lo + i), tag);
        }
    }
#pragma unroll
    for (int s = 1; s < RSTEPS; ++s) {   // step s: chunk g-s arrived with s parts; add mine, on to g+1
        const int c = (g + NCARD - s) % NCARD, lo = clo(c), len = chi(c) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float2 a = take(slot(in, s - 1, t, i), tag);
            put(slot(nin, s, t, i), add2(a, ring_x2(x, m, T, t, lo + i)), tag);
        }
    }
    {   // step NCARD - 1: chunk g+1 with the other cards' parts; add mine: finished. Keep it, send it on
        const int c = (g + 1) % NCARD, lo = clo(c), len = chi(c) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            const float2 a = take(slot(in, RSTEPS - 1, t, i), tag);
            const float2 v = add2(a, ring_x2(x, m, T, t, lo + i));
            put(ag + ((size_t) t * NP + lo + i) * W, v, tag);
            put(nag + ((size_t) t * NP + lo + i) * W, v, tag);
        }
    }
#pragma unroll
    for (int f = 1; f < RSTEPS; ++f) {   // chunk g-f+1 arrived finished from g-1: forward it (none on two cards)
        const int c = (g + NCARD - f + 1) % NCARD, lo = clo(c), len = chi(c) - lo;
        for (int e = tid; e < T * len; e += n) {
            const int t = e / len, i = e % len;
            put(nag + ((size_t) t * NP + lo + i) * W, take(ag + ((size_t) t * NP + lo + i) * W, tag), tag);
        }
    }
    // everything: written back into x
    for (int e = tid; e < T * NP; e += n) {
        const float2 v = take(ag + (size_t) e * W, tag);
        x[2 * e] = v.x;
        x[2 * e + 1] = v.y;
    }
}

// The window sum in ONE hop (NCARD > 2, fp16 words): every card writes its addend of every (row, pair) once, as a tagged word, into its own host
// mailbox ([2 sets][MAXT][NP] words, inside the ring's `in` buffer), then reads the other cards' words and adds all NCARD values in card order 0 ..
// NCARD - 1 in fp32 (its own addend rounded to fp16 first, as the others see it): every card gets the same sum, with one fp16 rounding per addend
// instead of the ring's NCARD - 1. A tagged word is its own valid flag, so there is no fence and no flag write; 2 (NCARD - 1) hops of a cross-card
// round trip (13-20 us each on HIP) become one.
__global__ void k_ring_a2a(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    static_assert(NCARD < 3 || NP <= 2 * (NCARD - 1) * RCH, "the one-hop sum's mailbox (2 sets x MAXT x NP words) must fit the ring's receive buffer");
    const size_t set_sz = (size_t) MAXT * NP;
    unsigned long long* mine = (unsigned long long*) r.in + (tag & 1) * set_sz;
    for (int e = tid; e < T * NP; e += n) {
        if (ring_load_agent(r.err) & 1u) return;   // a peer never came: do not wait out every element's timeout
        const int t = e / NP, p = e % NP;
        const float2 v = ring_x2(x, m, T, t, p);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(r.err, 2u);   // out of range (or NaN)
        const __half2 h = __floats2half2_rn(v.x, v.y);
        *(volatile unsigned long long*) (mine + e) = (unsigned long long) *reinterpret_cast<const unsigned*>(&h) | ((unsigned long long) tag << 32);   // volatile: system-coherent, as the ring's words
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const float2 w = src == g ? __half22float2(h) : rtake((const unsigned long long*) r.peer_in[src] + (tag & 1) * set_sz + e, tag, r.err, r.timeout_ticks);
            sum = src == 0 ? w : add2(sum, w);
        }
        x[2 * e] = sum.x;
        x[2 * e + 1] = sum.y;
    }
}

// The window sum in ONE hop with the words PUSHED into the other cards' device memory (FNX_PEER, AMD): every card stores its tagged word of each (row, pair) into
// slot [source = this card] of every other card's mailbox (a posted remote store, 27 GB/s, no cache to go stale), then reads its own mailbox (local memory) for the
// others' words and adds all NCARD values in card order. A flag round trip over peer memory is 2.1-2.3 us against 13-20 us for stream flags; reads FROM a peer are
// slow across the two pairs of this box, which is why nothing here reads remote memory.
__global__ void k_ring_a2a_push(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t slot = (size_t) MAXT * NP, set_sz = (size_t) NCARD * slot;
    const size_t off = (size_t) (tag & 1) * set_sz;
    unsigned long long* mine = (unsigned long long*) r.pk + off;
    for (int e = tid; e < T * NP; e += n) {
        if (ring_load_agent(r.err) & 1u) return;   // a peer never came: do not wait out every element's timeout
        const int t = e / NP, p = e % NP;
        const float2 v = ring_x2(x, m, T, t, p);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(r.err, 2u);   // out of range (or NaN)
        const __half2 h = __floats2half2_rn(v.x, v.y);
        const unsigned long long word = (unsigned long long) *reinterpret_cast<const unsigned*>(&h) | ((unsigned long long) tag << 32);
#pragma unroll
        for (int d = 0; d < NCARD; ++d)
            if (d != g) *(volatile unsigned long long*) ((unsigned long long*) r.peer_pk[d] + off + (size_t) g * slot + e) = word;
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll
        for (int src = 0; src < NCARD; ++src) {
            const float2 w = src == g ? __half22float2(h) : rtake(mine + (size_t) src * slot + e, tag, r.err, r.timeout_ticks);
            sum = src == 0 ? w : add2(sum, w);
        }
        x[2 * e] = sum.x;
        x[2 * e + 1] = sum.y;
    }
}

#if FNX_HIP
// Send both words before waiting for the peer. Each still carries its own tag,
// and the receiver sums the rounded values in the original card order.
__global__ void k_ring_a2a_push_pair(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int card = r.card, step = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t slot = (size_t) MAXT * NP, offset = (size_t) (tag & 1) * NCARD * slot;
    auto* mine = (unsigned long long*) r.pk + offset;
    for (int base = tid; base < T * NP; base += 2 * step) {
        if (ring_load_agent(r.err) & 1u) return;
        __half2 sent[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = base + j * step;
            if (e < T * NP) {
                const float2 v = ring_x2(x, m, T, e / NP, e % NP);
                if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(r.err, 2u);
                sent[j] = __floats2half2_rn(v.x, v.y);
                const unsigned long long word = (unsigned long long) __builtin_bit_cast(unsigned, sent[j]) |
                                                ((unsigned long long) tag << 32);
#pragma unroll
                for (int d = 0; d < NCARD; ++d)
                    if (d != card)
                        *(volatile unsigned long long*) ((unsigned long long*) r.peer_pk[d] + offset + (size_t) card * slot + e) = word;
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = base + j * step;
            if (e < T * NP) {
                float2 sum = make_float2(0.f, 0.f);
#pragma unroll
                for (int src = 0; src < NCARD; ++src) {
                    const float2 v = src == card ? __half22float2(sent[j]) : rtake(mine + (size_t) src * slot + e, tag, r.err, r.timeout_ticks);
                    sum = src == 0 ? v : add2(sum, v);
                }
                x[2 * e] = sum.x;
                x[2 * e + 1] = sum.y;
            }
        }
    }
}

// Block-synchronized coalesced two-card peer push: writes contiguous __half2 payloads into peer memory
// and exchanges one 64-bit tag flag per block instead of one per pair element.
__global__ void k_ring_a2a_push_blk(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, total = T * NP, bx = blockIdx.x, nb = gridDim.x;
    const int chunk = (total + nb - 1) / nb;
    const int e0 = bx * chunk, e1 = min(total, e0 + chunk);
    const size_t slot = (size_t) MAXT * NP, offset = (size_t) (tag & 1) * NCARD * slot;
    const int peer = 1 - g;
    unsigned* peer_data = reinterpret_cast<unsigned*>((unsigned long long*) r.peer_pk[peer] + offset + (size_t) g * slot);
    unsigned* my_data = reinterpret_cast<unsigned*>((unsigned long long*) r.pk + offset + (size_t) peer * slot);
    unsigned long long* peer_flags = (unsigned long long*) r.peer_pk[peer] + offset + (size_t) g * slot + (slot / 2);
    const unsigned long long* my_flags = (const unsigned long long*) r.pk + offset + (size_t) peer * slot + (slot / 2);
    unsigned local_h[16];
    int idx = 0;
    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x, ++idx) {
        const float2 v = ring_x2_vec(x, m, T, e / NP, e % NP);
        if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(r.err, 2u);
        const __half2 h = __floats2half2_rn(v.x, v.y);
        const unsigned bits = __builtin_bit_cast(unsigned, h);
        if (idx < 16) local_h[idx] = bits;
        *(volatile unsigned*) (peer_data + e) = bits;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flags + bx, (unsigned long long) tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const auto t0 = ring_clock();
        while (ring_load_sys(my_flags + bx) != (unsigned long long) tag) {
            if (ring_expired(t0, r.timeout_ticks)) {
                atomicOr(r.err, 1u);
                break;
            }
        }
    }
    __syncthreads();
    if (ring_load_agent(r.err) & 1u) return;
    idx = 0;
    for (int e = e0 + threadIdx.x; e < e1; e += blockDim.x, ++idx) {
        const unsigned peer_bits = __hip_atomic_load(my_data + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const float2 vs = __half22float2(__builtin_bit_cast(__half2, local_h[idx]));
        const float2 vp = __half22float2(__builtin_bit_cast(__half2, peer_bits));
        const float2 sum = g == 0 ? add2(vs, vp) : add2(vp, vs);
        reinterpret_cast<float2*>(x)[e] = sum;
    }
}

// Fused o_proj / ssm_out Q8_0 GEMV + 2-card __half2 block peer push into out.
// Each block computes tiles tile = bx, bx + gridDim.x, ... of 8 rows (one warp per row),
// pushes __half2 payloads into peer_data as each tile completes, then barrier-syncs per block
// and reduces peer payloads into out.
template <int T, bool SPLIT>
__global__ void __launch_bounds__(256) k_q8s_ring_push(Q8S w, int cols, const block_q8_1* __restrict__ y,
                                                        const int8_t* __restrict__ tq, const float* __restrict__ td,
                                                        float* __restrict__ out, Ring r, const unsigned* tagp, int call) {
    constexpr int MAX_TILES = 8;
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nb = cols / 32;
    const int bx = blockIdx.x, nblk = gridDim.x, g = r.card, peer = 1 - g;
    const size_t slot = (size_t) MAXT * NP, offset = (size_t) (tag & 1) * NCARD * slot;
    unsigned* peer_data = reinterpret_cast<unsigned*>((unsigned long long*) r.peer_pk[peer] + offset + (size_t) g * slot);
    unsigned* my_data = reinterpret_cast<unsigned*>((unsigned long long*) r.pk + offset + (size_t) peer * slot);
    unsigned long long* peer_flags = (unsigned long long*) r.peer_pk[peer] + offset + (size_t) g * slot + (slot / 2);
    const unsigned long long* my_flags = (const unsigned long long*) r.pk + offset + (size_t) peer * slot + (slot / 2);
    __shared__ float sh[T][8];
    __shared__ unsigned local_h[MAX_TILES][T][4];
    int ti = 0;
    for (int tile = bx; tile < N / 8; tile += nblk, ++ti) {
        const int row = tile * 8 + warp;
        const int8_t* wq = w.q + (size_t) row * cols;
        const uint16_t* wd = w.d + (size_t) row * nb;
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
#pragma unroll 2
        for (int c = lane * 16; c < cols; c += 512) {
            const int b = c >> 5, half = (c >> 4) & 1;
            int a[T][4];
            float da[T];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if constexpr (SPLIT) {
                    const int4 v = *reinterpret_cast<const int4*>(tq + (size_t) t * cols + c);
                    a[t][0] = v.x;
                    a[t][1] = v.y;
                    a[t][2] = v.z;
                    a[t][3] = v.w;
                    da[t] = td[(size_t) t * nb + b];
                } else {
                    const block_q8_1* yb = y + (size_t) t * nb + b;
                    const int* qs = reinterpret_cast<const int*>(yb->qs) + half * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) a[t][k] = qs[k];
                    da[t] = __low2float(yb->ds);
                }
            }
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int s = __dp4a(wv.x, a[t][0], 0);
                s = __dp4a(wv.y, a[t][1], s);
                s = __dp4a(wv.z, a[t][2], s);
                s = __dp4a(wv.w, a[t][3], s);
                acc[t] = fmaf(dw * da[t], (float) s, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) sh[t][warp] = v;
        }
        __syncthreads();
        for (int i = tid; i < 4 * T; i += 256) {
            const int t = i >> 2, p = i & 3, e = t * NP + tile * 4 + p;
            const float v0 = sh[t][2 * p], v1 = sh[t][2 * p + 1];
            if (!(fabsf(v0) <= RING_MAX && fabsf(v1) <= RING_MAX)) atomicOr(r.err, 2u);
            const unsigned bits = __builtin_bit_cast(unsigned, __floats2half2_rn(v0, v1));
            local_h[ti][t][p] = bits;
            *(volatile unsigned*) (peer_data + e) = bits;
        }
        __syncthreads();
    }
    const int my_nt = ti;
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flags + bx, (unsigned long long) tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const auto t0 = ring_clock();
        while (ring_load_sys(my_flags + bx) != (unsigned long long) tag) {
            if (ring_expired(t0, r.timeout_ticks)) {
                atomicOr(r.err, 1u);
                break;
            }
        }
    }
    __syncthreads();
    if (ring_load_agent(r.err) & 1u) return;
    for (int idx = tid; idx < my_nt * 4 * T; idx += 256) {
        const int t_i = idx / (4 * T), rem = idx - t_i * (4 * T), t = rem >> 2, p = rem & 3;
        const int tile = bx + t_i * nblk, e = t * NP + tile * 4 + p;
        const unsigned peer_bits = __hip_atomic_load(my_data + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const float2 vs = __half22float2(__builtin_bit_cast(__half2, local_h[t_i][t][p]));
        const float2 vp = __half22float2(__builtin_bit_cast(__half2, peer_bits));
        const float2 sum = g == 0 ? add2(vs, vp) : add2(vp, vs);
        out[2 * e] = sum.x;
        out[2 * e + 1] = sum.y;
    }
}

template <int T, int KS, bool SPLIT>
__global__ void __launch_bounds__(256) k_q8s_ring_push_ks(Q8S w, int cols, const block_q8_1* __restrict__ y,
                                                           const int8_t* __restrict__ tq, const float* __restrict__ td,
                                                           float* __restrict__ out, Ring r, const unsigned* tagp, int call) {
    static_assert(KS == 2 || KS == 4, "KS must be 2 or 4");
    constexpr int ROWS_B = 8 / KS, PAIRS_B = ROWS_B / 2, NTILES = N / ROWS_B, MAX_TILES = 8;
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nb = cols / 32;
    const int lr0 = warp / KS, kp = warp % KS;
    const int bx = blockIdx.x, nblk = gridDim.x, g = r.card, peer = 1 - g;
    const size_t slot = (size_t) MAXT * NP, offset = (size_t) (tag & 1) * NCARD * slot;
    unsigned* peer_data = reinterpret_cast<unsigned*>((unsigned long long*) r.peer_pk[peer] + offset + (size_t) g * slot);
    unsigned* my_data = reinterpret_cast<unsigned*>((unsigned long long*) r.pk + offset + (size_t) peer * slot);
    unsigned long long* peer_flags = (unsigned long long*) r.peer_pk[peer] + offset + (size_t) g * slot + (slot / 2);
    const unsigned long long* my_flags = (const unsigned long long*) r.pk + offset + (size_t) peer * slot + (slot / 2);
    __shared__ float sh[T][8];
    __shared__ unsigned local_h[MAX_TILES][T][PAIRS_B];
    int ti = 0;
    for (int tile = bx; tile < NTILES; tile += nblk, ++ti) {
        const int row = tile * ROWS_B + lr0;
        const int8_t* wq = w.q + (size_t) row * cols;
        const uint16_t* wd = w.d + (size_t) row * nb;
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0.f;
        constexpr int STEP_C = 512 * KS;
#pragma unroll 2
        for (int c = kp * 512 + lane * 16; c < cols; c += STEP_C) {
            const int b = c >> 5, half = (c >> 4) & 1;
            const int4 wv = __ldg(reinterpret_cast<const int4*>(wq + c));
            const float dw = __half2float(__ushort_as_half(__ldg(wd + b)));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int a0, a1, a2, a3;
                float da;
                if constexpr (SPLIT) {
                    const int4 v = *reinterpret_cast<const int4*>(tq + (size_t) t * cols + c);
                    a0 = v.x; a1 = v.y; a2 = v.z; a3 = v.w;
                    da = td[(size_t) t * nb + b];
                } else {
                    const block_q8_1* yb = y + (size_t) t * nb + b;
                    const int* qs = reinterpret_cast<const int*>(yb->qs) + half * 4;
                    a0 = qs[0]; a1 = qs[1]; a2 = qs[2]; a3 = qs[3];
                    da = __low2float(yb->ds);
                }
                int s = __dp4a(wv.x, a0, 0);
                s = __dp4a(wv.y, a1, s);
                s = __dp4a(wv.z, a2, s);
                s = __dp4a(wv.w, a3, s);
                acc[t] = fmaf(dw * da, (float) s, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) sh[t][warp] = v;
        }
        __syncthreads();
        for (int i = tid; i < PAIRS_B * T; i += 256) {
            const int t = i / PAIRS_B, p = i % PAIRS_B, e = t * NP + tile * PAIRS_B + p;
            float v0 = sh[t][(2 * p) * KS], v1 = sh[t][(2 * p + 1) * KS];
#pragma unroll
            for (int k = 1; k < KS; ++k) {
                v0 += sh[t][(2 * p) * KS + k];
                v1 += sh[t][(2 * p + 1) * KS + k];
            }
            if (!(fabsf(v0) <= RING_MAX && fabsf(v1) <= RING_MAX)) atomicOr(r.err, 2u);
            const unsigned bits = __builtin_bit_cast(unsigned, __floats2half2_rn(v0, v1));
            local_h[ti][t][p] = bits;
            *(volatile unsigned*) (peer_data + e) = bits;
        }
        __syncthreads();
    }
    const int my_nt = ti;
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(peer_flags + bx, (unsigned long long) tag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const auto t0 = ring_clock();
        while (ring_load_sys(my_flags + bx) != (unsigned long long) tag) {
            if (ring_expired(t0, r.timeout_ticks)) {
                atomicOr(r.err, 1u);
                break;
            }
        }
    }
    __syncthreads();
    if (ring_load_agent(r.err) & 1u) return;
    for (int idx = tid; idx < my_nt * PAIRS_B * T; idx += 256) {
        const int t_i = idx / (PAIRS_B * T), rem = idx - t_i * (PAIRS_B * T), t = rem / PAIRS_B, p = rem % PAIRS_B;
        const int tile = bx + t_i * nblk, e = t * NP + tile * PAIRS_B + p;
        const unsigned peer_bits = __hip_atomic_load(my_data + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const float2 vs = __half22float2(__builtin_bit_cast(__half2, local_h[t_i][t][p]));
        const float2 vp = __half22float2(__builtin_bit_cast(__half2, peer_bits));
        const float2 sum = g == 0 ? add2(vs, vp) : add2(vp, vs);
        reinterpret_cast<float2*>(out)[e] = sum;
    }
}
#endif

// ---------------------------------------------------------------- argmax
// a float's bits made monotone as unsigned (larger float, larger key)
__device__ __forceinline__ unsigned fkey(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float fkey_inv(unsigned k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }

constexpr int AM_BLOCKS = 16, AM_THREADS = 256;
// keys[t] = max over the row of (fkey(value) << 32 | ~index): the largest value, the lower index on a tie. A NaN or
// inf in the row sets err bit 16 (the key order would pick a NaN's token, or skip it, as if it were a logit)
__global__ void __launch_bounds__(AM_THREADS) k_argmax(const float* __restrict__ logits, int rows, unsigned long long* keys, unsigned* err) {
    const int t = blockIdx.y, chunk = (rows + AM_BLOCKS - 1) / AM_BLOCKS, i0 = blockIdx.x * chunk, i1 = min(rows, i0 + chunk);
    const float* r = logits + (size_t) t * rows;
    unsigned long long best = 0;
    bool bad = false;
    for (int i = i0 + threadIdx.x; i < i1; i += AM_THREADS) {
        const float v = r[i];
        bad = bad || !isfinite(v);
        const unsigned long long k = (unsigned long long) fkey(v) << 32 | (unsigned) ~i;
        best = k > best ? k : best;
    }
    if (bad) atomicOr(err, 16u);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const unsigned long long ok = __shfl_xor_sync(0xffffffffu, best, o);
        best = ok > best ? ok : best;
    }
    if ((threadIdx.x & 31) == 0) atomicMax(&keys[t], best);
}
// decodes the keys into (value, index + v0) and leaves them at zero for the next argmax
__global__ void k_argmax_fin(unsigned long long* keys, int T, int v0, float* bv, int* bi) {
    const int t = threadIdx.x;
    if (t >= T) return;
    const unsigned long long k = keys[t];
    const float v = fkey_inv((unsigned) (k >> 32));
    const int i = (int) ~(unsigned) k + v0;
    bv[t] = v;
    bi[t] = i;
    keys[t] = 0ull;
}
__global__ void k_argmax_fin(unsigned long long* keys, int T, int v0, float* bv, int* bi, const unsigned* err, void* greedy_pkt) {
    const int t = threadIdx.x;
    if (t >= T) return;
    const unsigned long long k = keys[t];
    const float v = fkey_inv((unsigned) (k >> 32));
    const int i = (int) ~(unsigned) k + v0;
    bv[t] = v;
    bi[t] = i;
    keys[t] = 0ull;
    if (greedy_pkt && t == T - 1) {
        ((float*) greedy_pkt)[0] = v;
        ((int*) greedy_pkt)[1] = i;
        ((unsigned*) greedy_pkt)[2] = err ? *err : 0u;
    }
}

struct GreedyProbSlot {
    float v;
    int i;
    float s;
};
__device__ __forceinline__ void am_prob_merge(float& bv, unsigned& bfk, int& bi, float& bs,
                                              float ov, unsigned ofk, int oi, float os) {
    if (os == 0.0f) return;
    if (bs == 0.0f) {
        bv = ov;
        bfk = ofk;
        bi = oi;
        bs = os;
        return;
    }
    if (ofk > bfk || (ofk == bfk && oi < bi)) {
        bs = bs * __expf(bv - ov) + os;
        bv = ov;
        bfk = ofk;
        bi = oi;
    } else {
        bs += os * __expf(ov - bv);
    }
}
__global__ void __launch_bounds__(AM_THREADS) k_argmax_prob(const float* __restrict__ logits, int rows, unsigned* err, void* pkt) {
    const int chunk = (rows + AM_BLOCKS - 1) / AM_BLOCKS, i0 = blockIdx.x * chunk, i1 = min(rows, i0 + chunk);
    float best_v = -INFINITY, sum_e = 0.0f;
    unsigned best_fk = 0u;
    int best_i = 0;
    bool bad = false;
    for (int i = i0 + threadIdx.x; i < i1; i += AM_THREADS) {
        const float v = logits[i];
        if (!isfinite(v)) {
            bad = true;
            continue;
        }
        const unsigned fk = fkey(v);
        if (sum_e == 0.0f || fk > best_fk || (fk == best_fk && i < best_i)) {
            sum_e = (sum_e > 0.0f ? sum_e * __expf(best_v - v) : 0.0f) + 1.0f;
            best_v = v;
            best_fk = fk;
            best_i = i;
        } else {
            sum_e += __expf(v - best_v);
        }
    }
    if (bad) atomicOr(err, 16u);
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const unsigned ofk = __shfl_xor_sync(0xffffffffu, best_fk, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        const float os = __shfl_xor_sync(0xffffffffu, sum_e, o);
        am_prob_merge(best_v, best_fk, best_i, sum_e, ov, ofk, oi, os);
    }
    __shared__ float sm_v[8], sm_s[8];
    __shared__ unsigned sm_fk[8];
    __shared__ int sm_i[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_fk[warp] = best_fk;
        sm_i[warp] = best_i;
        sm_s[warp] = sum_e;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = lane < 8 ? sm_v[lane] : -INFINITY;
        best_fk = lane < 8 ? sm_fk[lane] : 0u;
        best_i = lane < 8 ? sm_i[lane] : 0;
        sum_e = lane < 8 ? sm_s[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const unsigned ofk = __shfl_xor_sync(0xffffffffu, best_fk, o);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            const float os = __shfl_xor_sync(0xffffffffu, sum_e, o);
            am_prob_merge(best_v, best_fk, best_i, sum_e, ov, ofk, oi, os);
        }
        if (lane == 0) {
            auto* slots = reinterpret_cast<GreedyProbSlot*>((char*) pkt + 64);
            slots[blockIdx.x] = {best_v, best_i, sum_e};
        }
    }
}
__global__ void k_argmax_prob_fin(int v0, float* bv, int* bi, const unsigned* err, void* pkt) {
    const int lane = threadIdx.x;
    const auto* slots = reinterpret_cast<const GreedyProbSlot*>((const char*) pkt + 64);
    float best_v = lane < AM_BLOCKS ? slots[lane].v : -INFINITY;
    int best_i = lane < AM_BLOCKS ? slots[lane].i : 0;
    float sum_e = lane < AM_BLOCKS ? slots[lane].s : 0.0f;
    unsigned best_fk = sum_e > 0.0f ? fkey(best_v) : 0u;
#pragma unroll
    for (int o = 8; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const unsigned ofk = __shfl_xor_sync(0xffffffffu, best_fk, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        const float os = __shfl_xor_sync(0xffffffffu, sum_e, o);
        am_prob_merge(best_v, best_fk, best_i, sum_e, ov, ofk, oi, os);
    }
    if (lane == 0) {
        bv[0] = best_v;
        bi[0] = best_i + v0;
        ((float*) pkt)[0] = best_v;
        ((int*) pkt)[1] = best_i + v0;
        ((unsigned*) pkt)[2] = err ? *err : 0u;
        ((float*) pkt)[3] = sum_e;
    }
}
#endif

}  // namespace

// ================================================================ launch wrappers
#if FNX_KPART == 0
std::vector<Q8Twin>& q8_twins() {
    static std::vector<Q8Twin> v;
    return v;
}
void q8_twin(const void* q8, size_t bytes, int8_t* tq, float* td) { q8_twins().push_back({(const char*) q8, bytes, tq, td}); }
void q8_untwin(const void* q8) {
    auto& v = q8_twins();
    const auto it = std::find_if(v.begin(), v.end(), [&](const Q8Twin& w) { return w.q8 == (const char*) q8; });
    if (it == v.end()) throw std::runtime_error("q8_untwin: a buffer with no twin");
    v.erase(it);
}

void quantize_q8_1(const float* x, void* q, int n, int rows, void* st) {
    int8_t* tq;
    float* td;
    twin_of(q, n, tq, td);
    k_quantize<<<dim3((n / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) st>>>(x, (block_q8_1*) q, n, tq, td);
    ck_launch("quantize_q8_1");
}

#endif
#if FNX_KPART == 1
namespace {
template <GgmlType type>
void mmvq_t(const DW& W, size_t w_stride, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
            int out_stride, cudaStream_t s) {
    constexpr int qk = qtraits<type>::qk, per_block = qtraits<type>::qi / vdr_of<type>();
    const int lanes = (W.n_in / qk) * per_block;   // lanes that keep every block of a row busy
    int G = per_block;
    while (G < lanes && G < 32) G *= 2;
#if FNX_HIP && !FNX_27B
    // The optional Q4 draft head: more rows in flight for its one-token steps.
    if constexpr (type == T_Q4_0) { if (W.n_out >= 8192) G = 8; }
#endif
    const int ys = W.n_in / 32;
#define FNX_G(g) k_mmvq<type, g><<<dim3((W.n_out + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_max), MMVQ_THREADS, 0, s>>>( \
        (const char*) W.p, w_stride, W.row_bytes, W.n_out, W.n_in, jobs, njobs, njobs_max, (const block_q8_1*) y, ys, out, out_stride)
    if constexpr (per_block <= 2) { if (G == 2) { FNX_G(2); return; } }
    if constexpr (per_block <= 4) { if (G == 4) { FNX_G(4); return; } }
    if constexpr (per_block <= 8) { if (G == 8) { FNX_G(8); return; } }
    if constexpr (per_block <= 16) { if (G == 16) { FNX_G(16); return; } }
    FNX_G(32);
#undef FNX_G
}
}  // namespace

void mmvq(const DW& W, size_t w_stride, const Job* jobs, const int* njobs, int njobs_max, const void* y, float* out,
          int out_stride, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    switch (W.type) {
        case T_Q8_0: mmvq_t<T_Q8_0>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q4_0: mmvq_t<T_Q4_0>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q4_K: mmvq_t<T_Q4_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q5_K: mmvq_t<T_Q5_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q5_1: mmvq_t<T_Q5_1>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        case T_Q6_K: mmvq_t<T_Q6_K>(W, w_stride, jobs, njobs, njobs_max, y, out, out_stride, s); break;
        default: throw std::runtime_error("mmvq: weight type " + std::to_string(W.type) + " not handled");
    }
    ck_launch("mmvq");
}

void q6k_head_gemv(const DW& W, const void* y, float* out, int T, void* st) {
    if (W.type != T_Q6_K || W.n_in != N) throw std::runtime_error("q6k_head_gemv: expected Q6_K of N columns");
    if (T < 1 || T > MAXT) throw std::runtime_error("q6k_head_gemv: T out of range");
    static const bool use_il = [] {
        const long long v = env_int("FNX_LM_HEAD_Q6K_IL", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_LM_HEAD_Q6K_IL: expected 0 or 1");
        return v == 1;
    }();
    const dim3 grid((W.n_out + 15) / 16);
    cudaStream_t s = (cudaStream_t) st;
    const char* wb = (const char*) W.p;
    const block_q8_1* yq = (const block_q8_1*) y;
    constexpr int NB8 = N / QK8_1;
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = std::min(8, T - t0);
        const block_q8_1* yt = yq + (size_t) t0 * NB8;
        float* ot = out + (size_t) t0 * W.n_out;
        if (use_il && tc >= 2) {
            switch (tc) {
                case 2: k_q6k_head_il<2><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
                case 3: k_q6k_head_il<3><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
                case 4: k_q6k_head_il<4><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
                case 5: k_q6k_head_il<5><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
                case 6: k_q6k_head_il<6><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
                case 7: k_q6k_head_il<7><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
                case 8: k_q6k_head_il<8><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
                default: throw std::runtime_error("q6k_head_gemv: T out of range");
            }
            continue;
        }
        switch (tc) {
            case 1: k_q6k_head<1><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            case 2: k_q6k_head<2><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            case 3: k_q6k_head<3><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            case 4: k_q6k_head<4><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            case 5: k_q6k_head<5><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            case 6: k_q6k_head<6><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            case 7: k_q6k_head<7><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            case 8: k_q6k_head<8><<<grid, 256, 0, s>>>(wb, W.row_bytes, W.n_out, yt, ot); break;
            default: throw std::runtime_error("q6k_head_gemv: T out of range");
        }
    }
    ck_launch("q6k_head_gemv");
}


// This wrapper is reserved for the speculative draft head. Mode 1 is exact;
// modes 2/3 screen rows using respectively one/two quarters of the dot.
void mtp_head_gemv(const DW& W, const void* y, float* out, int mode, void* st) {
    if (W.type != T_Q4_0 || W.n_in % 32 || W.row_bytes != (size_t)(W.n_in / 32) * sizeof(block_q4_0))
        throw std::runtime_error("mtp_head_gemv: expected packed Q4_0 rows");
    if (mode < 1 || mode > 3) throw std::runtime_error("mtp_head_gemv: invalid mode");
    if (W.n_out < 1) return;
    const dim3 grid((W.n_out + 15) / 16);
    const auto stream = (cudaStream_t) st;
    const auto weights = (const char*) W.p;
    const auto input = (const block_q8_1*) y;
    if (mode == 1) k_draft_head_full<<<grid, 128, 0, stream>>>(weights, W.row_bytes, W.n_out, W.n_in, input, out);
    else if (mode == 2) k_draft_head_prune<4, 1><<<grid, 128, 0, stream>>>(weights, W.row_bytes, W.n_out, W.n_in, input, out);
    else k_draft_head_prune<4, 2><<<grid, 128, 0, stream>>>(weights, W.row_bytes, W.n_out, W.n_in, input, out);
    ck_launch("mtp_head_gemv");
}

namespace {
template <int T, bool BF16>
void gemv_f32_t(const void* W, const float* x, float* y, int rows, cudaStream_t s) {
    // a block per row while that still gives every SM a block or two; a warp per row beyond
    if (rows <= 160) k_gemv_f32<T, 4, BF16><<<rows, 128, 0, s>>>(W, x, y, rows);
    else k_gemv_f32<T, 1, BF16><<<(rows + 7) / 8, 256, 0, s>>>(W, x, y, rows);
}
}  // namespace

void gemv_f32(const float* W, const float* x, float* y, int rows, int n, int T, void* st, const uint16_t* packed) {
    if (n != N) throw std::runtime_error("gemv_f32: rows of N columns only");
    cudaStream_t s = (cudaStream_t) st;
    switch (T) {
        case 1: if (packed) gemv_f32_t<1, true>(packed, x, y, rows, s); else gemv_f32_t<1, false>(W, x, y, rows, s); break;
        case 2: if (packed) gemv_f32_t<2, true>(packed, x, y, rows, s); else gemv_f32_t<2, false>(W, x, y, rows, s); break;
        case 3: if (packed) gemv_f32_t<3, true>(packed, x, y, rows, s); else gemv_f32_t<3, false>(W, x, y, rows, s); break;
        case 4: if (packed) gemv_f32_t<4, true>(packed, x, y, rows, s); else gemv_f32_t<4, false>(W, x, y, rows, s); break;
        case 5: if (packed) gemv_f32_t<5, true>(packed, x, y, rows, s); else gemv_f32_t<5, false>(W, x, y, rows, s); break;
        case 6: if (packed) gemv_f32_t<6, true>(packed, x, y, rows, s); else gemv_f32_t<6, false>(W, x, y, rows, s); break;
        case 7: if (packed) gemv_f32_t<7, true>(packed, x, y, rows, s); else gemv_f32_t<7, false>(W, x, y, rows, s); break;
        case 8: if (packed) gemv_f32_t<8, true>(packed, x, y, rows, s); else gemv_f32_t<8, false>(W, x, y, rows, s); break;
        case 9: if (packed) gemv_f32_t<9, true>(packed, x, y, rows, s); else gemv_f32_t<9, false>(W, x, y, rows, s); break;
        case 10: if (packed) gemv_f32_t<10, true>(packed, x, y, rows, s); else gemv_f32_t<10, false>(W, x, y, rows, s); break;
        case 11: if (packed) gemv_f32_t<11, true>(packed, x, y, rows, s); else gemv_f32_t<11, false>(W, x, y, rows, s); break;
        case 12: if (packed) gemv_f32_t<12, true>(packed, x, y, rows, s); else gemv_f32_t<12, false>(W, x, y, rows, s); break;
        case 13: if (packed) gemv_f32_t<13, true>(packed, x, y, rows, s); else gemv_f32_t<13, false>(W, x, y, rows, s); break;
        case 14: if (packed) gemv_f32_t<14, true>(packed, x, y, rows, s); else gemv_f32_t<14, false>(W, x, y, rows, s); break;
        case 15: if (packed) gemv_f32_t<15, true>(packed, x, y, rows, s); else gemv_f32_t<15, false>(W, x, y, rows, s); break;
        case 16: if (packed) gemv_f32_t<16, true>(packed, x, y, rows, s); else gemv_f32_t<16, false>(W, x, y, rows, s); break;
        default: throw std::runtime_error("gemv_f32: T out of range");
    }
    ck_launch("gemv_f32");
}

#endif
#if FNX_KPART == 3
size_t hc_scratch_floats(int T) { return (size_t) H_NS * T * H_ROWS + (size_t) T * H_NS + (size_t) T * LR / 4 + (size_t) T * LR / 32 + 2; }

// FNX_HC1=R: windows of up to R rows (at most 8) take k_hc's one-barrier form (default 3: kbench 1-2 us faster a read at
// 1-3 rows, the same at 4-5, slower at 8). Read once; the engine reads it when made, so a bad value fails at start
int hc1_rows() {
    static const int rows = [] {
        const long long r = env_int("FNX_HC1", 3);
        if (r < 0 || r > 8) throw std::runtime_error("FNX_HC1: 0 (off) .. 8 rows, got " + std::to_string(r));
        return (int) r;
    }();
    return rows;
}

int hc_blocks() { return H_BLOCKS; }

// the read's grid on each card (0: hc_prepare not run there)
constexpr int HC_MAXDEV = 64;
int hc_grid_[HC_MAXDEV] = {};
int hc_wide_grid_[HC_MAXDEV] = {};
int hc_rg80_max_t_[HC_MAXDEV] = {};
unsigned long long hc_timeout_[HC_MAXDEV] = {};

int hc_row_group() {
    static const int rg = [] {
        const auto rows = env_int("FNX_HC_ROW_GROUP", H_RPG);
#if FNX_QWEN4_35B
        if (rows != 64) throw std::runtime_error("FNX_HC_ROW_GROUP: Qwen4-35B-A3B uses 64");
#else
        if (rows != 64 && rows != 80 && rows != 96) throw std::runtime_error("FNX_HC_ROW_GROUP: expected 64, 80 or 96");
#if !FNX_HIP
        if (rows != 96) throw std::runtime_error("FNX_HC_ROW_GROUP=64/80 requires HIP gfx1100");
#endif
#endif
        return (int) rows;
    }();
    return rg;
}

#if FNX_HIP
template <int T, int RG, bool WALK = (RG == 64)> int hc_rg_residency() {
    int blocks = 0;
    hipError_t e;
    if constexpr (T <= 8) {
        if (T <= hc1_rows()) e = hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_hc<T, true, WALK, RG>, RG * H_TPRD, 0);
        else e = hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_hc<T, false, WALK, RG>, RG * H_TPRD, 0);
    } else e = hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_hc<T, false, WALK, RG>, RG * H_TPRD, 0);
    if (e != hipSuccess || blocks <= 0)
        throw std::runtime_error("hc_prepare: cannot determine compact kernel residency");
    return blocks;
}
#endif

int hc_dev() {
    int dev = -1;
    const cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc: cudaGetDevice: ") + cudaGetErrorString(e));
    if (dev < 0 || dev >= HC_MAXDEV) throw std::runtime_error("hc: card " + std::to_string(dev) + " past the " + std::to_string(HC_MAXDEV) + " it tracks");
    return dev;
}

int hc_grid() {
    const int dev = hc_dev();
    if (!hc_grid_[dev]) throw std::runtime_error("hc_read: hc_prepare was not run on card " + std::to_string(dev));
    return hc_grid_[dev];
}

int hc_prepare(float* scratch, int cap) {
    const int dev = hc_dev();
    int sms = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc_prepare: SM count: ") + cudaGetErrorString(e));
    if (sms <= 0) throw std::runtime_error("hc_prepare: card " + std::to_string(dev) + " reports " + std::to_string(sms) + " SMs");
    if (cap < 0 || cap > H_BLOCKS) throw std::runtime_error("hc_prepare: cap 1.." + std::to_string(H_BLOCKS) + " (0: none), got " + std::to_string(cap));
    int capacity = sms;
    int walk_capacity = sms;
    hc_timeout_[dev] = 2000000000ULL;
    const int rg = hc_row_group();
    const bool compact = rg != H_RPG;
#if FNX_HIP
    int wall_khz = 0;
    if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || wall_khz <= 0)
        throw std::runtime_error("hc_prepare: cannot determine wall-clock rate");
    hc_timeout_[dev] = (unsigned long long) wall_khz * 1000;   // one second
#if !FNX_QWEN4_35B
    if (compact) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess || std::string(prop.gcnArchName).rfind("gfx1100", 0) != 0)
            throw std::runtime_error("FNX_HC_ROW_GROUP=64/80 has only been validated on gfx1100");
        if (rg == 64) {
            const int per_sm = std::min({hc_rg_residency<1, 64, true>(), hc_rg_residency<2, 64, true>(),
                hc_rg_residency<3, 64, true>(), hc_rg_residency<4, 64, true>(), hc_rg_residency<5, 64, true>(), hc_rg_residency<6, 64, true>(),
                hc_rg_residency<7, 64, true>(), hc_rg_residency<8, 64, true>(), hc_rg_residency<9, 64, true>(), hc_rg_residency<10, 64, true>(),
                hc_rg_residency<11, 64, true>(), hc_rg_residency<12, 64, true>()});
            capacity = walk_capacity = sms * per_sm;
        } else {
            const int per_sm_8 = std::min({hc_rg_residency<1, 80, false>(), hc_rg_residency<2, 80, false>(),
                hc_rg_residency<3, 80, false>(), hc_rg_residency<4, 80, false>(), hc_rg_residency<5, 80, false>(), hc_rg_residency<6, 80, false>(),
                hc_rg_residency<7, 80, false>(), hc_rg_residency<8, 80, false>()});
            const int per_sm_12 = std::min({per_sm_8, hc_rg_residency<9, 80, false>(), hc_rg_residency<10, 80, false>(),
                hc_rg_residency<11, 80, false>(), hc_rg_residency<12, 80, false>()});
            const int per_sm_walk_8 = std::min({hc_rg_residency<1, 80, true>(), hc_rg_residency<2, 80, true>(),
                hc_rg_residency<3, 80, true>(), hc_rg_residency<4, 80, true>(), hc_rg_residency<5, 80, true>(), hc_rg_residency<6, 80, true>(),
                hc_rg_residency<7, 80, true>(), hc_rg_residency<8, 80, true>()});
            const int per_sm_walk_12 = std::min({per_sm_walk_8, hc_rg_residency<9, 80, true>(), hc_rg_residency<10, 80, true>(),
                hc_rg_residency<11, 80, true>(), hc_rg_residency<12, 80, true>()});
            if (sms * per_sm_12 >= H_BLOCKS) {
                hc_rg80_max_t_[dev] = 12;
                capacity = sms * per_sm_12;
                walk_capacity = sms * per_sm_walk_12;
            } else if (sms * per_sm_8 >= H_BLOCKS) {
                hc_rg80_max_t_[dev] = 8;
                capacity = sms * per_sm_8;
                walk_capacity = sms * per_sm_walk_8;
            } else {
                hc_rg80_max_t_[dev] = 8;
                capacity = walk_capacity = sms * per_sm_walk_8;
            }
        }
    }
#endif
#endif
    hc_grid_[dev] = std::min(capacity, cap ? cap : H_BLOCKS);
    hc_wide_grid_[dev] = std::min(sms, cap ? cap : H_BLOCKS);
#if FNX_HIP
    // FNX_HC_GRID=n (screen): n blocks of the read resident at once instead of one per multiprocessor. An R9700 reports 32 (one per WGP of two CUs), so the 80 blocks of work
    // ran in 2-3 turns each; several blocks fit one WGP, and a barrier that waits too long sets err bit 4 rather than hang
    if (const long long g = env_int("FNX_HC_GRID", 0); g > 0) {
        const int requested = (int) std::min<long long>(g, cap ? cap : H_BLOCKS);
        const int eff_cap = (rg == 80 && requested < H_BLOCKS) ? walk_capacity : capacity;
        if (compact && requested > eff_cap)
            throw std::runtime_error("FNX_HC_GRID exceeds compact kernel residency");
        hc_grid_[dev] = requested;
        hc_wide_grid_[dev] = compact ? std::min(requested, sms) : requested;
    }
    if (compact) std::fprintf(stderr, "fnx: HC row group %d, grid %d, resident capacity %d on card %d\n",
                              rg, hc_grid_[dev], capacity, dev);
#endif
    // a counter left by another grid sits mid-generation for this one: its next barrier would let blocks through early
    const unsigned zero[2] = {};
    const cudaError_t z = cudaMemcpy(scratch + hc_scratch_floats(MAXT) - 2, zero, sizeof zero, cudaMemcpyHostToDevice);
    if (z != cudaSuccess) throw std::runtime_error(std::string("hc_prepare: the barrier counter: ") + cudaGetErrorString(z));
    return hc_grid_[dev];
}

void hc_read(float* R, const float* bo, const float* inj_prev, const float* w_norm, const Q8S& w_down, const Q8S& w_up,
             const uint16_t* w_inj, float eps, float* mixed, float* inject, float* scratch, unsigned* err, int T, void* st,
             void* q8) {
    HcArgs a{R, bo, inj_prev, w_norm, w_down, w_up, w_inj, eps, mixed, inject, nullptr, nullptr, nullptr, nullptr, nullptr, err,
             (block_q8_1*) q8};
    a.part = scratch;
    a.ssp = a.part + (size_t) H_NS * T * H_ROWS;
    a.loq = (int8_t*) (a.ssp + (size_t) T * H_NS);
    a.lod = a.ssp + (size_t) T * H_NS + (size_t) T * LR / 4;
    const int dev = hc_dev(), rg = hc_row_group();
#if FNX_QWEN4_35B
    const int active_rg = H_RPG;
    a.bar = (unsigned*) (scratch + hc_scratch_floats(MAXT) - 2);
    if (q8) twin_of(q8, N, a.tq, a.td);
    cudaStream_t s = (cudaStream_t) st;
    const bool one = T <= hc1_rows();
    const int grid = hc_wide_grid_[dev];
#else
    const int max_t = rg == 64 ? 12 : (rg == 80 ? hc_rg80_max_t_[dev] : 0);
    const int active_rg = T <= max_t ? rg : 96;
    // Separate counters keep each grid in its own barrier generation when T changes.
    a.bar = (unsigned*) (scratch + hc_scratch_floats(MAXT) - (active_rg != 96 ? 1 : 2));
    if (q8) twin_of(q8, N, a.tq, a.td);
    cudaStream_t s = (cudaStream_t) st;
    const bool one = T <= hc1_rows();
    const int prepared_grid = hc_grid();
    const int grid = active_rg != 96 ? prepared_grid : hc_wide_grid_[dev];
#endif
    a.timeout_ticks = hc_timeout_[dev];
#if FNX_QWEN4_35B
    static const int hc_split = [] {
        const long long v = env_int("FNX_HC_SPLIT", 0);
        if (v < 0 || v > 2) throw std::runtime_error("FNX_HC_SPLIT: expected 0, 1, or 2");
        return (int) v;
    }();
    if (hc_split > 0) {
        switch (T) {
            case 1: hc_launch_split<1>(a, s, hc_split); break;
            case 2: hc_launch_split<2>(a, s, hc_split); break;
            case 3: hc_launch_split<3>(a, s, hc_split); break;
            case 4: hc_launch_split<4>(a, s, hc_split); break;
            case 5: hc_launch_split<5>(a, s, hc_split); break;
            case 6: hc_launch_split<6>(a, s, hc_split); break;
            case 7: hc_launch_split<7>(a, s, hc_split); break;
            case 8: hc_launch_split<8>(a, s, hc_split); break;
            case 9: hc_launch_split<9>(a, s, hc_split); break;
            case 10: hc_launch_split<10>(a, s, hc_split); break;
            case 11: hc_launch_split<11>(a, s, hc_split); break;
            case 12: hc_launch_split<12>(a, s, hc_split); break;
            case 13: hc_launch_split<13>(a, s, hc_split); break;
            case 14: hc_launch_split<14>(a, s, hc_split); break;
            case 15: hc_launch_split<15>(a, s, hc_split); break;
            case 16: hc_launch_split<16>(a, s, hc_split); break;
            default: throw std::runtime_error("hc_read: T out of range");
        }
        ck_launch("hc_read (split)");
        return;
    }
    static const bool hc_rpg32 = env_flag("FNX_HC_RPG32");
    if (hc_rpg32 && T <= 8 && one) {
        static const int r2_cap = [&]() {
            int sms = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) return 48;
            auto occ = [&]<int TT>(int& out) {
                int ps = 0;
                if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&ps, k_hc_rpg32<TT, true, true>, 256, 0) == cudaSuccess && ps > 0)
                    out = std::min(out, ps);
            };
            int min_ps = 16;
            occ.template operator()<1>(min_ps); occ.template operator()<2>(min_ps);
            occ.template operator()<3>(min_ps); occ.template operator()<4>(min_ps);
            occ.template operator()<5>(min_ps); occ.template operator()<6>(min_ps);
            occ.template operator()<7>(min_ps); occ.template operator()<8>(min_ps);
            return sms * min_ps;
        }();
        const int r2_grid = std::min(128, r2_cap);
        const bool walk = r2_grid < 128;
        auto l32 = [&]<int TT>() {
            if (walk) k_hc_rpg32<TT, true, true><<<r2_grid, 256, 0, s>>>(a);
            else k_hc_rpg32<TT, true, false><<<128, 256, 0, s>>>(a);
        };
        switch (T) {
            case 1: l32.template operator()<1>(); break;
            case 2: l32.template operator()<2>(); break;
            case 3: l32.template operator()<3>(); break;
            case 4: l32.template operator()<4>(); break;
            case 5: l32.template operator()<5>(); break;
            case 6: l32.template operator()<6>(); break;
            case 7: l32.template operator()<7>(); break;
            case 8: l32.template operator()<8>(); break;
        }
        ck_launch("hc_read (rpg32)");
        return;
    }
#endif
    switch (T) {
        case 1: hc_launch<1>(a, s, one, grid, active_rg); break;
        case 2: hc_launch<2>(a, s, one, grid, active_rg); break;
        case 3: hc_launch<3>(a, s, one, grid, active_rg); break;
        case 4: hc_launch<4>(a, s, one, grid, active_rg); break;
        case 5: hc_launch<5>(a, s, one, grid, active_rg); break;
        case 6: hc_launch<6>(a, s, one, grid, active_rg); break;
        case 7: hc_launch<7>(a, s, one, grid, active_rg); break;
        case 8: hc_launch<8>(a, s, one, grid, active_rg); break;
        case 9: hc_launch<9>(a, s, one, grid, active_rg); break;
        case 10: hc_launch<10>(a, s, one, grid, active_rg); break;
        case 11: hc_launch<11>(a, s, one, grid, active_rg); break;
        case 12: hc_launch<12>(a, s, one, grid, active_rg); break;
        case 13: hc_launch<13>(a, s, one, grid, active_rg); break;
        case 14: hc_launch<14>(a, s, one, grid, active_rg); break;
        case 15: hc_launch<15>(a, s, one, grid, active_rg); break;
        case 16: hc_launch<16>(a, s, one, grid, active_rg); break;
        default: throw std::runtime_error("hc_read: T out of range");
    }
    ck_launch("hc_read");
}

void hc_preset_barrier(float* scratch, unsigned barriers_left) {
    const unsigned grids[2] = {(unsigned) hc_wide_grid_[hc_dev()], (unsigned) hc_grid()};
    unsigned values[2];
    for (int i = 0; i < 2; ++i) {
        const unsigned g = grids[i], mod = hc_bar_mod(g);
        if (barriers_left == 0 || barriers_left > mod / g)
            throw std::runtime_error("hc_preset_barrier: barriers_left must be 1.." + std::to_string(mod / g));
        values[i] = mod - barriers_left * g;
    }
    const cudaError_t e = cudaMemcpy(scratch + hc_scratch_floats(MAXT) - 2, values, sizeof values, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) throw std::runtime_error(std::string("hc_preset_barrier: ") + cudaGetErrorString(e));
}

#endif
#if FNX_KPART == 0
void route(const float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_down, int* njobs, void* st) {
    k_topk<<<T, NEXP, 0, (cudaStream_t) st>>>(logits, topi, topw);
    k_jobs<<<1, 1, 0, (cudaStream_t) st>>>(topi, T, jobs_gu, jobs_down, njobs);
    ck_launch("route");
}

void swiglu_q8_1(const float* g, const float* u, void* q, int n, int rows, void* st) {
    k_swiglu_q8<<<dim3((n / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) st>>>(g, u, (block_q8_1*) q, n);
    ck_launch("swiglu_q8_1");
}

void moe_combine(const float* part, const float* topw, const float* sh, const float* sh_logit, float* out, int T, void* st) {
    k_combine<<<dim3((N + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(part, topw, sh, sh_logit, out);
    ck_launch("moe_combine");
}

void gdn_conv(const float* qkv, float* hist, const float* w, float* out, int ch, int T, void* st) {
    k_gdn_conv<<<(ch + 255) / 256, 256, 0, (cudaStream_t) st>>>(qkv, hist, w, out, ch, T);
    ck_launch("gdn_conv");
}
void gdn_qk_norm(float* conv, int nk, int ch, int T, void* st) {
    k_gdn_qk_norm<<<dim3(2 * nk, T), HS, 0, (cudaStream_t) st>>>(conv, nk, ch, 1e-6f);
    ck_launch("gdn_qk_norm");
}
void gdn_gates(const float* alpha, const float* beta_raw, const float* dt_bias, const float* ssm_a, float* g, float* beta, int nv,
               int T, void* st) {
    k_gdn_gates<<<(nv * T + 127) / 128, 128, 0, (cudaStream_t) st>>>(alpha, beta_raw, dt_bias, ssm_a, g, beta, nv, T);
    ck_launch("gdn_gates");
}
void gdn_step(float* S, const float* conv, const float* g, const float* beta, float* o, int nk, int nv, int ch, int T, void* st) {
    k_gdn_step<<<nv, HS * 4, 0, (cudaStream_t) st>>>(S, conv, g, beta, o, nk, nv, ch, T);
    ck_launch("gdn_step");
}
void gdn_out_norm(const float* o, const float* z, const float* w, float* y, int nv, int T, float eps, void* st) {
    k_gdn_out_norm<<<dim3(nv, T), HS, 0, (cudaStream_t) st>>>(o, z, w, y, nv, eps);
    ck_launch("gdn_out_norm");
}

#endif
#if FNX_KPART == 5
void attn_prep(float* qg, float* k, const float* q_norm, const float* k_norm, int nq, int nkv, const int* pos0, int T, float eps,
               Rope base, void* st) {
    k_attn_prep<<<dim3(nq + nkv, T), HD, 0, (cudaStream_t) st>>>(qg, k, q_norm, k_norm, nq, nkv, pos0, eps, base);
    ck_launch("attn_prep");
}
int qsa_maxsel() { return QSA_MAXSEL; }
// the raw-key ring holds a prompt chunk and the block before it (positions mod its rows): twice the chunk, 2048 at least
namespace {
int qsa_ring = 2048;
}
int qsa_ring_rows() { return qsa_ring; }
void set_prompt_rows(int rows) { qsa_ring = std::max(2048, 2 * rows); }

void qsa_index(const float* y, const float* qn, const float* kn, uint16_t* ring, uint16_t* pooled, const KvPages& g, float* q, const int* pos0, int T,
               float eps, Rope base, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (T + QSA_POOL - 1 > qsa_ring) throw std::runtime_error("qsa_index: more rows than the raw-key ring holds");
    __half* r = reinterpret_cast<__half*>(ring);
    __half* pl = reinterpret_cast<__half*>(pooled);
    k_idx_prep<<<dim3(T, QSA_HEADS + 1), QSA_DIM, 0, s>>>(y, qn, r, qsa_ring, q, pos0, eps, base);
    k_idx_pool<<<T, QSA_DIM, 0, s>>>(r, qsa_ring, kn, pl, g, pos0, eps, base);
    ck_launch("qsa_index");
}

void qsa_index_lanes(const float* y, const float* qn, const float* kn, uint16_t* const* rings, uint16_t* pooled, const KvPages& g, float* q,
                     const LaneRows& lr, int T, float eps, Rope base, void* st) {
    if (!lr.pos || !lr.pt || !rings) throw std::runtime_error("qsa_index_lanes: no lane rows");
    cudaStream_t s = (cudaStream_t) st;
    __half* const* r = reinterpret_cast<__half* const*>(rings);
    __half* pl = reinterpret_cast<__half*>(pooled);
    k_idx_prep_lanes<<<dim3(T, QSA_HEADS + 1), QSA_DIM, 0, s>>>(y, qn, r, qsa_ring, q, lr, eps, base);
    k_idx_pool_lanes<<<T, QSA_DIM, 0, s>>>(r, qsa_ring, kn, pl, g, lr, eps, base);
    ck_launch("qsa_index_lanes");
}

static void qsa_select_positions(const float* scores, int* cells, int* n_cells, int max_pools, const int* pos0,
                                 LaneRows lr, int T, int stride, int card, cudaStream_t s) {
    if (!attn_head_split()) {
        k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, card, lr);
        return;
    }
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
    static const bool paired = env_flag("FNX_QSA_PAIRED");
    if (paired && max_pools <= QSA_PAIR_MAX_POOLS) {
        static const bool sample = env_flag("FNX_QSA_SAMPLE_PIVOT");
        static const bool prompt_sample = env_flag("FNX_PF_QSA_SAMPLE");
        // A long prompt still selects in groups of at most 512 queries. Its
        // output stride is the full chunk, not the number of active queries.
        // Sampling only proposes the pivot; the selector counts every key
        // and retains the full-radix fallback and chronological tie order.
        static const bool long_sample = env_flag("FNX_PF_QSA_SAMPLE_LONG");
        static const bool coalesced = env_flag("FNX_QSA_COALESCED");
        if (sample && (T <= 16 || (prompt_sample && (stride <= 512 || (long_sample && T <= 512))))) {
            if (coalesced)
                k_idx_select_pair<true, true><<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, stride, lr);
            else
                k_idx_select_pair<true><<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, stride, lr);
        } else
            k_idx_select_pair<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells, n_cells, max_pools, pos0, stride, lr);
        return;
    }
#endif
    for (int partition = 0; partition < 2; ++partition)
        k_idx_select<<<T, QSA_SEL_THREADS, 0, s>>>(scores, cells + (size_t) partition * stride * QSA_MAXSEL,
            n_cells + partition * stride, max_pools, pos0, partition, lr);
}

#include "qsa_query_split_dispatch.cuh"

void qsa_select(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T,
                int card, void* st, int selection_stride) {
    cudaStream_t s = (cudaStream_t) st;
    const __half* pl = reinterpret_cast<const __half*>(pooled);
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
    static const bool wide = env_flag("FNX_PF_QSA_WIDE");
    if (wide && selection_stride > 512 && T >= 32) {
        k_idx_score_tc_wide<<<dim3((max_pools + 255) / 256, (T + 3) / 4), 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, T);
    } else
#endif
    k_idx_score_tc<<<dim3((max_pools + QSC_KEYS - 1) / QSC_KEYS, (T + QSC_ROWS - 1) / QSC_ROWS), 256, 0, s>>>(q, pl, g, scores, max_pools,
                                                                                                         pos0, T);
    qsa_select_positions(scores, cells, n_cells, max_pools, pos0, {}, T, selection_stride ? selection_stride : T, card, s);
    ck_launch("qsa_select");
}

static int qsa_fdot2_mode() {
    static const int mode = [] {
        const long long v = env_int("FNX_QSA_FDOT2", 0);
        if (v < 0 || v > 2) throw std::runtime_error("FNX_QSA_FDOT2: expected 0, 1 or 2");
#if !FNX_HIP
        if (v != 0) throw std::runtime_error("FNX_QSA_FDOT2 requires HIP");
#endif
        return (int) v;
    }();
    return mode;
}

static void qsa_launch_decode_score(const float* q, const __half* pl, const KvPages& g, float* scores,
                                    int max_pools, const int* pos0, LaneRows lr, int T, int score_budget,
                                    cudaStream_t s) {
    const int mode = qsa_fdot2_mode();
    const int full_blocks = (max_pools + 255) / 256;
    const int blocks = score_budget ? std::min(full_blocks, std::max(1, (score_budget + T - 1) / T)) : full_blocks;
    const dim3 grid(blocks, T);
#if FNX_HIP
    if (mode == 1) {
        if (score_budget) k_idx_score_fdot2<true, false><<<grid, 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, lr);
        else k_idx_score_fdot2<false, false><<<grid, 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, lr);
        return;
    }
    if (mode == 2) {
        if (score_budget) k_idx_score_fdot2<true, true><<<grid, 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, lr);
        else k_idx_score_fdot2<false, true><<<grid, 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, lr);
        return;
    }
#endif
    if (score_budget) k_idx_score_persistent<<<grid, 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, lr);
    else k_idx_score<<<grid, 256, 0, s>>>(q, pl, g, scores, max_pools, pos0, lr);
}

void qsa_select_lanes(const float* q, const uint16_t* pooled, const KvPages& g, float* scores, int* cells, int* n_cells, int max_pools,
                      const LaneRows& lr, int T, int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    if (!lr.pos || !lr.pt) throw std::runtime_error("qsa_select_lanes: no lane rows");
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) attn_position_partitions() * T * sizeof(int), s);   // checked by ck_launch below
        ck_launch("qsa_select_lanes");
        return;
    }
    const __half* pl = reinterpret_cast<const __half*>(pooled);
    qsa_launch_decode_score(q, pl, g, scores, max_pools, nullptr, lr, T, 0, s);
    qsa_select_positions(scores, cells, n_cells, max_pools, nullptr, lr, T, T, card, s);
    ck_launch("qsa_select_lanes");
}
int qsa_rows() { return QSA_ROWS; }

void qsa_proj(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, int T, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int grid = ((wq ? QSA_ROWS : QSA_DIM) + 7) / 8;
#define FNX_QP(t) k_idx_proj<t><<<grid, 256, 0, s>>>(wq, wk, x, y)
    switch (T) {
        case 1: FNX_QP(1); break;
        case 2: FNX_QP(2); break;
        case 3: FNX_QP(3); break;
        case 4: FNX_QP(4); break;
        case 5: FNX_QP(5); break;
        case 6: FNX_QP(6); break;
        case 7: FNX_QP(7); break;
        case 8: FNX_QP(8); break;
        case 9: FNX_QP(9); break;
        case 10: FNX_QP(10); break;
        case 11: FNX_QP(11); break;
        case 12: FNX_QP(12); break;
        case 13: FNX_QP(13); break;
        case 14: FNX_QP(14); break;
        case 15: FNX_QP(15); break;
        case 16: FNX_QP(16); break;
        default: throw std::runtime_error("qsa: T out of range");
    }
#undef FNX_QP
    ck_launch("qsa proj");
}

void qsa(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, const float* qn, const float* kn, uint16_t* ring,
         uint16_t* pooled, const KvPages& g, float* q, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0, int T, float eps,
         Rope base, int card, void* st, bool select) {
    cudaStream_t s = (cudaStream_t) st;
    if (wq) qsa_proj(select ? wq : nullptr, wk, x, y, T, st);
    __half* r = reinterpret_cast<__half*>(ring);
    __half* pl = reinterpret_cast<__half*>(pooled);
    if (T + QSA_POOL > qsa_ring) throw std::runtime_error("qsa: the ring is shorter than a window and a block");
    k_idx_prep_pool<<<dim3(T, select ? QSA_HEADS + 2 : 2), QSA_DIM, 0, s>>>(
        y, qn, kn, r, qsa_ring, select ? q : nullptr, pl, g, pos0, eps, base);
    if (!select) { ck_launch("QSA cache update"); return; }
    // FNX_QSA_DENSE=1 (for comparisons): no selection, every row attends every position
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) attn_position_partitions() * T * sizeof(int), s);   // checked by ck_launch below
        ck_launch("qsa");
        return;
    }
    static const int score_budget = [] {
        const auto n = env_int("FNX_QSA_SCORE_GRID", 0);
        if (n < 0 || n > 1024) throw std::runtime_error("FNX_QSA_SCORE_GRID: expected0..1024");
        return (int)n;
    }();
    qsa_launch_decode_score(q, pl, g, scores, max_pools, pos0, LaneRows{}, T, score_budget, s);
    qsa_select_positions(scores, cells, n_cells, max_pools, pos0, {}, T, T, card, s);
    ck_launch("qsa");
}

void qsa_tree(const uint16_t* wq, const uint16_t* wk, const float* x, float* y, const float* qn, const uint16_t* pooled,
              const KvPages& g, float* q, float* scores, int* cells, int* n_cells, int max_pools, const int* pos0,
              const TreeSpec& ts, int* pos_prev_buf, const int** pos_ptrs, float eps, Rope base, int card, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int T = ts.n_nodes;
    if (T < 1 || T > MAXT) throw std::runtime_error("qsa_tree: T out of range");
    if (wq) qsa_proj(wq, wk, x, y, T, st);
    k_idx_prep_tree<<<dim3(T, QSA_HEADS), QSA_DIM, 0, s>>>(y, qn, q, pos0, ts, eps, base);
    static const bool dense_only = env_flag("FNX_QSA_DENSE");
    if (dense_only) {
        cudaMemsetAsync(n_cells, 0xff, (size_t) attn_position_partitions() * T * sizeof(int), s);
        ck_launch("qsa_tree dense");
        return;
    }
    k_idx_set_tree_pos<<<1, 32, 0, s>>>(pos0, pos_prev_buf, pos_ptrs, T);
    const LaneRows lr{pos_ptrs, nullptr};
    const __half* pl = reinterpret_cast<const __half*>(pooled);
    static const int score_budget = [] {
        const auto n = env_int("FNX_QSA_SCORE_GRID", 0);
        if (n < 0 || n > 1024) throw std::runtime_error("FNX_QSA_SCORE_GRID: expected0..1024");
        return (int) n;
    }();
    qsa_launch_decode_score(q, pl, g, scores, max_pools, nullptr, lr, T, score_budget, s);
    qsa_select_positions(scores, cells, n_cells, max_pools, nullptr, lr, T, T, card, s);
    ck_launch("qsa_tree");
}
#endif
#if FNX_KPART == 5 || FNX_KPART == 99
void mtp_qsa_sparse_cells(const int* l39_cells, const int* l39_ncells, const int* src_row_ptr, const int* ctl,
                          int T, int max_sparse_total, int local_win_total,
                          int* out_cells, int* out_ncells, int card, void* st) {
    const int n_parts = attn_position_partitions();
    k_mtp_qsa_sparse_cells<<<dim3(1u, (unsigned) T, (unsigned) n_parts), 256, 0, (cudaStream_t) st>>>(
        l39_cells, l39_ncells, src_row_ptr, ctl, T, max_sparse_total, local_win_total,
        out_cells, out_ncells, card, n_parts);
    ck_launch("mtp_qsa_sparse_cells");
}
#endif
#if FNX_KPART == 5

size_t attn_scratch_floats(int) { return (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2) + (size_t) ATT_ROWS * NQH * (HD + 2); }
size_t att_ring_words() { return (size_t) 2 * (NCARD - 1) * ATT_ROWS * ATT_OWN * (HD + 2); }
int attn_rows() { return ATT_ROWS; }
int kv_rows_per_card(int n_ctx) { return (n_ctx / 4 + NCARD - 1) / NCARD * 4 + 4; }

static void attn_head_partials(const float* qg, const __half* kc, const __half* vc, const KvPages& g, float* acc,
                               AttPart* mz, const int* pos, const int* cells, const int* counts, int card, int T,
                               LaneRows lr, int stride, cudaStream_t s) {
    const dim3 grid(ATT_SPLITS, T, 2);
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
    static const bool gather = env_flag("FNX_ATTN_HEAD_Q8_GATHER");
    if (gather && g.q8) {
        k_attn_part_head<true><<<grid, HD, 0, s>>>(qg, kc, vc, g, acc, mz, ATT_OWN, card * ATT_OWN, 1, card,
                                                   pos, cells, counts, card, T, lr, stride);
        return;
    }
#endif
    k_attn_part_head<<<grid, HD, 0, s>>>(qg, kc, vc, g, acc, mz, ATT_OWN, card * ATT_OWN, 1, card,
                                         pos, cells, counts, card, T, lr, stride);
}

void attn(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out, const AttRing& ar, const unsigned* tag,
          int call, const int* pos0, int T, float* scratch, void* st, const int* cells, const int* n_cells, int selection_stride,
          void* q8_out) {
    ring_call_check(call, "attn");
    float* acc = scratch;
    if (T > ATT_ROWS) throw std::runtime_error("attn: more rows than its buffers hold");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    float* part = scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2);
    const __half* kc = reinterpret_cast<const __half*>(kc16);
    const __half* vc = reinterpret_cast<const __half*>(vc16);
    cudaStream_t s = (cudaStream_t) st;
    if (attn_head_split()) {
        attn_head_partials(qg, kc, vc, g, acc, mz, pos0, cells, n_cells, ar.card, T, {}, selection_stride ? selection_stride : T, s);
        static const bool fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
        if (fuse_q8) {
            int8_t* tq = nullptr;
            float* td = nullptr;
            if (q8_out) twin_of(q8_out, ATT_OWN * HD, tq, td);
            k_attn_local_merge_q8<<<dim3(ATT_OWN, T), HD, 0, s>>>(acc, mz, qg, out, (block_q8_1*) q8_out, tq, td, T,
                                                                   ar.onehop ? 0 : 1 - ar.card);
            ck_launch("attn head split fused q8");
            return;
        }
        k_attn_local_head<<<dim3(ATT_OWN, T, 2), HD, 0, s>>>(acc, mz, part, T);
        k_attn_merge_head<<<dim3(ATT_OWN, T), HD, 0, s>>>(qg, part, out, T, ar.onehop ? 0 : 1 - ar.card);
        ck_launch("attn head split");
        return;
    }
    k_attn_part<<<dim3(ATT_SPLITS, T, NKVH), HD, 0, s>>>(qg, kc, vc, g, acc, mz, NQH, 0, NKVH, 0, pos0, cells, n_cells, ar.card, LaneRows{});
    k_attn_local<<<dim3(NQH, T), HD, 0, s>>>(acc, mz, part);
    if (ar.onehop) k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    else k_att_merge<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    ck_launch("attn");
}

void attn_tree(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, float* out, const AttRing& ar,
               const unsigned* tag, int call, const int* pos0, const TreeSpec& ts, float* scratch, void* st,
               const int* cells, const int* n_cells, void* q8_out) {
    ring_call_check(call, "attn_tree");
    const int T = ts.n_nodes;
    if (T < 1 || T > MAXT || T > ATT_ROWS) throw std::runtime_error("attn_tree: T out of range");
    float* acc = scratch;
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    float* part = scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2);
    const __half* kc = reinterpret_cast<const __half*>(kc16);
    const __half* vc = reinterpret_cast<const __half*>(vc16);
    cudaStream_t s = (cudaStream_t) st;
    if (attn_head_split()) {
        k_attn_part_head_tree<<<dim3(ATT_SPLITS, T, 2), HD, 0, s>>>(
            qg, kc, vc, g, acc, mz, ATT_OWN, ar.card * ATT_OWN, 1, ar.card, pos0, cells, n_cells, ar.card, ts, T);
        static const bool fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
        if (fuse_q8 && q8_out) {
            int8_t* tq = nullptr;
            float* td = nullptr;
            twin_of(q8_out, ATT_OWN * HD, tq, td);
            k_attn_local_merge_q8<<<dim3(ATT_OWN, T), HD, 0, s>>>(acc, mz, qg, out, (block_q8_1*) q8_out, tq, td, T,
                                                                   ar.onehop ? 0 : 1 - ar.card);
            ck_launch("attn_tree head split fused q8");
            return;
        }
        k_attn_local_head<<<dim3(ATT_OWN, T, 2), HD, 0, s>>>(acc, mz, part, T);
        k_attn_merge_head<<<dim3(ATT_OWN, T), HD, 0, s>>>(qg, part, out, T, ar.onehop ? 0 : 1 - ar.card);
        ck_launch("attn_tree head split");
        return;
    }
    k_attn_part_tree<<<dim3(ATT_SPLITS, T, NKVH), HD, 0, s>>>(qg, kc, vc, g, acc, mz, NQH, 0, NKVH, 0, pos0, cells, n_cells, ar.card, ts);
    k_attn_local<<<dim3(NQH, T), HD, 0, s>>>(acc, mz, part);
    if (ar.onehop) k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    else k_att_merge<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    ck_launch("attn_tree");
}

void attn_part_lanes(const float* qg, const uint16_t* kc16, const uint16_t* vc16, const KvPages& g, const LaneRows& lr, int T,
                     float* scratch, void* st, const int* cells, const int* n_cells, int card) {
    if (T > ATT_ROWS) throw std::runtime_error("attn: more rows than its buffers hold");
    if (!lr.pos || !lr.pt) throw std::runtime_error("attn_part_lanes: no lane rows");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    if (attn_head_split()) {
        attn_head_partials(qg, reinterpret_cast<const __half*>(kc16), reinterpret_cast<const __half*>(vc16),
                           g, scratch, mz, nullptr, cells, n_cells, card, T, lr, T, (cudaStream_t) st);
        ck_launch("attn head lanes");
        return;
    }
    k_attn_part<<<dim3(ATT_SPLITS, T, NKVH), HD, 0, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc16),
                                                                       reinterpret_cast<const __half*>(vc16), g, scratch, mz, NQH, 0,
                                                                       NKVH, 0, nullptr, cells, n_cells, card, lr);
    ck_launch("attn lanes");
}

void attn_finish(const float* qg, float* out, const AttRing& ar, const unsigned* tag, int call, int T, float* scratch, void* st,
                 void* q8_out) {
    ring_call_check(call, "attn_finish");
    AttPart* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    float* part = scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * (HD + 2);
    cudaStream_t s = (cudaStream_t) st;
    if (attn_head_split()) {
        static const bool fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
        if (fuse_q8 && q8_out) {
            int8_t* tq = nullptr;
            float* td = nullptr;
            twin_of(q8_out, ATT_OWN * HD, tq, td);
            k_attn_local_merge_q8<<<dim3(ATT_OWN, T), HD, 0, s>>>(scratch, mz, qg, out, (block_q8_1*) q8_out, tq, td, T,
                                                                   ar.onehop ? 0 : 1 - ar.card);
            ck_launch("attn head finish fused q8");
            return;
        }
        k_attn_local_head<<<dim3(ATT_OWN, T, 2), HD, 0, s>>>(scratch, mz, part, T);
        k_attn_merge_head<<<dim3(ATT_OWN, T), HD, 0, s>>>(qg, part, out, T, ar.onehop ? 0 : 1 - ar.card);
        ck_launch("attn head finish");
        return;
    }
    k_attn_local<<<dim3(NQH, T), HD, 0, s>>>(scratch, mz, part);
    if (ar.onehop) k_att_merge_a2a<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    else k_att_merge<<<dim3(ATT_OWN, T), HD, 0, s>>>(ar, qg, part, out, T, tag, call);
    ck_launch("attn finish");
}

size_t attn_prompt_block_floats(int C) { return (size_t) C * ATT_OWN * AP_W; }

void attn_prompt(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0, const int* cells,
                 const int* n_cells, int card, int C, int r0, int T, float* part, void* st) {
    if (T == 0) return;   // an empty half of a one-row chunk
#if !FNX_HIP && FNX_ARCH >= 80
    // FNX_PFX_ATTN_I8: the INT8 tensor-core kernel (attn_prompt_i8.cuh) on int8 K/V pages, on by default on NVIDIA sm_80+ for the IQ3_S-type files and off for the others (UD-Q4_K_XL lost agent-A8 and A10 with it); FNX_PFX_ATTN_I8=0/1 overrides; HIP keeps the f16 kernel
    static const int i8_env = (int) env_int("FNX_PFX_ATTN_I8", -1);
    const bool i8 = i8_env >= 0 ? i8_env != 0 : attn_i8_default();
    if (i8 && g.q8) {
        static bool attr[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attr[dev]) {
            cudaFuncSetAttribute(k_pf_attn_i8, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // three blocks an SM
            cudaGetLastError();
            attr[dev] = true;
        }
        k_pf_attn_i8<<<dim3(T, NKVH), AI_THREADS, sizeof(AiSmem), (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0,
                                                                                       cells, n_cells, card, C, r0, part);
        ck_launch("attn_prompt (int8)");
        return;
    }
#endif
    // default on (2k prompt 624.9 -> 616.6 ms on 2x RX 7900 XTX, greedy tokens identical); FNX_PF_ATTN_DENSE8=0 keeps the original kernel
    static const bool pf_dense8 = env_int("FNX_PF_ATTN_DENSE8", 1) != 0;
    if (pf_dense8) {
#if !FNX_HIP
        static bool d8_attr[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !d8_attr[dev]) {
            cudaFuncSetAttribute(k_pf_attn_dense8<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) AP_D8_SMEM);
            cudaGetLastError();
            d8_attr[dev] = true;
        }
#endif
        k_pf_attn_dense8<false><<<dim3((T + D8_ROWS - 1) / D8_ROWS, NKVH), AP_THREADS, AP_D8_SMEM, (cudaStream_t) st>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells,
            card, C, r0, T, part);
        ck_launch("attn_prompt (dense8)");
        return;
    }
    k_pf_attn<<<dim3(T, NKVH), AP_THREADS, AP_SMEM, (cudaStream_t) st>>>(qg, reinterpret_cast<const __half*>(kc),
                                                                         reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells,
                                                                         card, C, r0, part);
    ck_launch("attn_prompt");
}

void attn_prompt_heads(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& g, const int* pos0,
                       const int* cells, const int* n_cells, int card, int C, float* part, float* out, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    // default on (2k prompt 624.9 -> 616.6 ms on 2x RX 7900 XTX, greedy tokens identical); FNX_PF_ATTN_DENSE8=0 keeps the original kernel
    static const bool pf_dense8 = env_int("FNX_PF_ATTN_DENSE8", 1) != 0;
#if FNX_HIP
    static const bool direct = env_flag("FNX_PF_ATTN_DIRECT");
    if (direct && g.q8) {
        int dev = -1;
        static thread_local std::vector<bool> checked;
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) throw std::runtime_error("prompt attention: unknown device");
        if ((size_t)dev >= checked.size()) checked.resize(dev + 1);
        if (!checked[dev]) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) != hipSuccess || std::strncmp(prop.gcnArchName, "gfx1100", 7))
                throw std::runtime_error("FNX_PF_ATTN_DIRECT requires gfx1100");
            checked[dev] = true;
        }
#if FNX_NCARD == 2 && !FNX_27B
        static const bool packed=env_flag("FNX_PF_ATTN_Q8_PACKED");
        if (packed && C>=32)
            k_pf_attn_head_packed<3><<<dim3(C, 2), 256, 0, s>>>(qg,reinterpret_cast<const __half*>(kc),
                reinterpret_cast<const __half*>(vc),g,pos0,cells,n_cells,card,C,0,part);
        else
#endif
        k_pf_attn_head_direct<<<dim3(C, 2), 256, 0, s>>>(qg, reinterpret_cast<const __half*>(kc),
            reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, card, C, 0, part);
    } else
#endif
    if (pf_dense8) {
#if !FNX_HIP
        static bool d8h_attr[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !d8h_attr[dev]) {
            cudaFuncSetAttribute(k_pf_attn_dense8<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) AP_D8_SMEM);
            cudaGetLastError();
            d8h_attr[dev] = true;
        }
#endif
        k_pf_attn_dense8<true><<<dim3((C + D8_ROWS - 1) / D8_ROWS, 2), AP_THREADS, AP_D8_SMEM, s>>>(
            qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells,
            card, C, 0, C, part);
    } else
    k_pf_attn_head<<<dim3(C, 2), AP_THREADS, AP_SMEM, s>>>(qg, reinterpret_cast<const __half*>(kc),
        reinterpret_cast<const __half*>(vc), g, pos0, cells, n_cells, card, C, 0, part);
    const size_t block = attn_prompt_block_floats(C);
    k_pf_attn_merge_head<<<dim3(C, ATT_OWN), HD, 0, s>>>(part + card * block, part + (1 - card) * block, qg, out, C, card);
    ck_launch("attn prompt heads");
}

void attn_prompt_merge(const float* own, const float* recv, const float* qg, float* out, int C, int card, void* st) {
    k_pf_attn_merge<<<dim3(C, ATT_OWN), HD, 0, (cudaStream_t) st>>>(own, recv, qg, out, C, card);
    ck_launch("attn_prompt_merge");
}

#endif
#if FNX_KPART == 0
void ple_post(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc, const float* convw,
              float* hist, float* hsnap, int T, float eps, void* st, float* scratch) {
    float* gated = scratch;   // gated, then normalized rows
    float* normd = scratch + (size_t) T * D;
    k_ple_gate<<<dim3(HC, T), 1024, 0, (cudaStream_t) st>>>(R, key, value, nk, nq, nc, gated, normd, eps);
    k_ple_conv<<<(D + 255) / 256, 256, 0, (cudaStream_t) st>>>(R, gated, normd, convw, hist, hsnap, T);
    ck_launch("ple_post");
}

void ple_post_tree(float* R, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
                   const float* convw, const float* hist, float* hsnap, const TreeSpec& ts, float eps, void* st, float* scratch) {
    if (ts.n_nodes < 1 || ts.n_nodes > MAXT) throw std::runtime_error("ple_post_tree: n_nodes out of range");
    float* gated = scratch;
    float* normd = scratch + (size_t) ts.n_nodes * D;
    k_ple_gate<<<dim3(HC, ts.n_nodes), 1024, 0, (cudaStream_t) st>>>(R, key, value, nk, nq, nc, gated, normd, eps);
    k_ple_conv_tree<<<(D + 255) / 256, 256, 0, (cudaStream_t) st>>>(R, gated, normd, convw, hist, hsnap, ts);
    ck_launch("ple_post_tree");
}

// flags: [2 sets][kind: the reduce steps' (in), then the finished chunks' (ag)][block]; on n cards kinds 0..n-2 are in
// steps 0..n-2 and kinds n-1..2n-3 ag steps n-1..2n-3 (three cards: in step 0, in step 1, ag step 2, ag step 3)
constexpr int RB_BLOCKS = 240, RB_KINDS = 2 * NCARD - 2;
size_t ring_flag_words() { return (size_t) 2 * RB_KINDS * RB_BLOCKS; }

// block b's segment of a hop's chunk c: pairs [s0, s1) of the T * len (row, pair) elements, row-major
__device__ __forceinline__ void rb_seg(int T, int c, int& lo, int& len, int& s0, int& s1) {
    lo = clo(c);
    len = chi(c) - lo;
    const int n = T * len, seg = (n + gridDim.x - 1) / gridDim.x;
    s0 = min(n, (int) blockIdx.x * seg);
    s1 = min(n, s0 + seg);
}
__device__ __forceinline__ __half2 rb_pack(float2 v, unsigned* err) {
    if (!(fabsf(v.x) <= RING_MAX && fabsf(v.y) <= RING_MAX)) atomicOr(err, 2u);   // out of range (or NaN)
    return __floats2half2_rn(v.x, v.y);
}
// the block's writes, then its flag on the next card (one fence after the barrier covers the block's writes)
__device__ __forceinline__ void rb_signal(unsigned* flag, unsigned tag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) flag = tag;
    }
}
__device__ __forceinline__ void rb_wait(const unsigned* flag, unsigned tag, unsigned* err, unsigned long long limit) {
    if (threadIdx.x == 0) {
        const auto t0 = ring_clock();
        while (ring_load_sys(flag) != tag)
            if (ring_expired(t0, limit)) { atomicOr(err, 1u); break; }
        __threadfence_system();
    }
    __syncthreads();
}
__device__ __forceinline__ float2 rb_load(const __half2* p) {
    const unsigned w = *reinterpret_cast<const volatile unsigned*>(p);   // FNX_HOSTRING: host memory, no cached read
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

__global__ void k_ring_big(Ring r, float* x, int T, const unsigned* tagp, int call, RingMoe m) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int g = r.card, set = tag & 1, b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const size_t in_set = (size_t) RSTEPS * r.rows * RCH, ag_set = (size_t) r.rows * NP;   // in half2 words
    __half2* in = reinterpret_cast<__half2*>(r.in) + set * 2 * in_set;
    __half2* nin = reinterpret_cast<__half2*>(r.next_in) + set * 2 * in_set;
    __half2* ag = reinterpret_cast<__half2*>(r.ag) + set * ag_set;
    __half2* nag = reinterpret_cast<__half2*>(r.next_ag) + set * ag_set;
    unsigned* fl = r.flags + (size_t) set * RB_KINDS * RB_BLOCKS;
    unsigned* nfl = r.next_flags + (size_t) set * RB_KINDS * RB_BLOCKS;
    auto slot = [&](__half2* base, int s, int t, int i) { return base + ((size_t) s * r.rows + t) * RCH + i; };
    int lo, len, s0, s1;
    {   // step 0: my part of chunk g to g+1
        rb_seg(T, g, lo, len, s0, s1);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            *slot(nin, 0, t, i) = rb_pack(ring_x2(x, m, T, t, lo + i), r.err);
        }
        rb_signal(nfl + 0 * RB_BLOCKS + b, tag);
    }
    for (int s = 1; s < RSTEPS; ++s) {   // step s: chunk g-s arrived; add mine, on to g+1
        rb_seg(T, (g + NCARD - s) % NCARD, lo, len, s0, s1);
        rb_wait(fl + (s - 1) * RB_BLOCKS + b, tag, r.err, r.timeout_ticks);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            *slot(nin, s, t, i) = rb_pack(add2(rb_load(slot(in, s - 1, t, i)), ring_x2(x, m, T, t, lo + i)), r.err);
        }
        rb_signal(nfl + s * RB_BLOCKS + b, tag);
    }
    {   // step NCARD - 1: chunk g+1 with the other cards' parts; add mine: finished. Keep it, send it on
        rb_seg(T, (g + 1) % NCARD, lo, len, s0, s1);
        rb_wait(fl + (RSTEPS - 1) * RB_BLOCKS + b, tag, r.err, r.timeout_ticks);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            const __half2 v = rb_pack(add2(rb_load(slot(in, RSTEPS - 1, t, i)), ring_x2(x, m, T, t, lo + i)), r.err);
            ag[(size_t) t * NP + lo + i] = v;
            nag[(size_t) t * NP + lo + i] = v;
        }
        rb_signal(nfl + RSTEPS * RB_BLOCKS + b, tag);
    }
    for (int f = 1; f < RSTEPS; ++f) {   // step NCARD - 1 + f: chunk g-f+1 arrived finished from g-1: forward it
        rb_seg(T, (g + NCARD - f + 1) % NCARD, lo, len, s0, s1);
        rb_wait(fl + (RSTEPS - 1 + f) * RB_BLOCKS + b, tag, r.err, r.timeout_ticks);
        for (int e = s0 + tid; e < s1; e += nt) {
            const int t = e / len, i = e % len;
            const unsigned w = *reinterpret_cast<const volatile unsigned*>(ag + (size_t) t * NP + lo + i);
            nag[(size_t) t * NP + lo + i] = *reinterpret_cast<const __half2*>(&w);
        }
        rb_signal(nfl + (RSTEPS + f) * RB_BLOCKS + b, tag);
    }
    // the last chunk arrives (finished on two cards, forwarded on three: the previous card's last step); then
    // everything into x. Each block waits for its own segments: every block must see every chunk, so it waits on the
    // flags of the blocks that wrote them
    rb_wait(fl + (RB_KINDS - 1) * RB_BLOCKS + b, tag, r.err, r.timeout_ticks);
    __syncthreads();
}

// after k_ring_big on every block: all chunks are in ag (this card's own chunk g+1, chunk g from the finishing step's
// sender and the rest forwarded); a second launch reads them once every block of the first has passed its waits
__global__ void k_ring_big_out(Ring r, float* x, int T, const unsigned* tagp, int call) {
    const unsigned tag = *tagp * 256u + (unsigned) call + 1u;
    const int set = tag & 1;
    const __half2* ag = reinterpret_cast<const __half2*>(r.ag) + set * (size_t) r.rows * NP;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < T * NP; e += gridDim.x * blockDim.x) {
        const float2 v = rb_load(ag + e);
        x[2 * e] = v.x;
        x[2 * e + 1] = v.y;
    }
}

size_t ring_in_words(int rows) { return (size_t) 2 * RSTEPS * rows * RCH * 2; }
size_t ring_ag_words(int rows) { return (size_t) 2 * rows * N * 2; }

void ring_sum(const Ring& r, float* x, int T, const unsigned* tag, int call, void* st, const RingMoe& m) {
    ring_call_check(call, "ring_sum");
    if (T > r.rows) throw std::runtime_error("ring_sum: more rows than the ring's buffers hold");
    if (r.flags && T > MAXT) {
        if (r.f32) throw std::runtime_error("ring_sum: the chunk ring carries fp16 only");
        const int grid = std::min(RB_BLOCKS, std::max(4, (T * NP / NCARD + 255) / 256));
        k_ring_big<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
        k_ring_big_out<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call);
        ck_launch("ring_sum (chunk)");
        return;
    }
    int grid = std::max(4, std::min(T > MAXT ? 240 : 40, (T * NP / NCARD + 255) / 256));
#if FNX_HIP
    // FNX_RING_GRID=n (screen): the one-hop window sum on n blocks of 256 threads instead of at most 40; at 16 rows the 17 blocks left each thread 3-4 elements to push and then wait for
    // one after the other, a remote round trip each
    if (T <= MAXT) {
        static const int g = (int) env_int("FNX_RING_GRID", 0);
        if (g > 0) grid = std::min(g, (T * NP + 255) / 256);
    }
#endif
    if (r.peer && T <= MAXT) {
#if FNX_HIP
        static const bool blk_push = env_flag("FNX_RING_BLK_PUSH");
        if (blk_push && NCARD == 2) {
            static const int blk_grid = [] {
                const long long v = env_int("FNX_RING_BLK_GRID", 16);
                if (v != 16 && v != 32 && v != 48 && v != 64)
                    throw std::runtime_error("FNX_RING_BLK_GRID: expected 16, 32, 48, or 64");
                return (int) v;
            }();
            static const int blk_tpb = [] {
                const long long v = env_int("FNX_RING_BLK_TPB", 256);
                if (v != 128 && v != 256)
                    throw std::runtime_error("FNX_RING_BLK_TPB: expected 128 or 256");
                return (int) v;
            }();
            const int min_bgrid = (T * NP + 16 * blk_tpb - 1) / (16 * blk_tpb);
            const int bgrid = std::max(min_bgrid, std::min(blk_grid, std::max(4, (T * NP + blk_tpb - 1) / blk_tpb)));
            k_ring_a2a_push_blk<<<bgrid, blk_tpb, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
            ck_launch("ring_sum (one hop, block peer push)");
            return;
        }
        static const auto paired = env_int("FNX_RING_PAIRED_PUSH", 0);
        if (paired != 0 && paired != 1) throw std::runtime_error("FNX_RING_PAIRED_PUSH: expected 0 or 1");
        if (paired) k_ring_a2a_push_pair<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
        else
#endif
            k_ring_a2a_push<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
        ck_launch("ring_sum (one hop, peer push)");
        return;
    }
    if (r.onehop && T <= MAXT) {
        k_ring_a2a<<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
        ck_launch("ring_sum (one hop)");
        return;
    }
    if (r.f32) k_ring<true><<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
    else k_ring<false><<<grid, 256, 0, (cudaStream_t) st>>>(r, x, T, tag, call, m);
    ck_launch("ring_sum");
}

bool q8s_gemv_ring_can(const Ring& r, const Q8S& w, int rows, int cols, int T) {
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
    static const bool on = env_flag("FNX_FUSE_O_RING");
    return on && r.peer && T >= 1 && T <= MAXT && w.q && rows == N && (rows % 8 == 0) && (cols % 16 == 0);
#else
    (void) r; (void) w; (void) rows; (void) cols; (void) T;
    return false;
#endif
}

void q8s_gemv_ring_sum(const Q8S& w, int rows, int cols, const void* y, float* out,
                       const Ring& r, int T, const unsigned* tag, int call, void* st) {
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
    ring_call_check(call, "q8s_gemv_ring_sum");
    if (T < 1 || T > MAXT || T > r.rows) throw std::runtime_error("q8s_gemv_ring_sum: T out of range");
    if (rows != N || (rows % 8) != 0 || (cols % 16) != 0 || !w.q || !r.peer)
        throw std::runtime_error("q8s_gemv_ring_sum: invalid arguments");
    static const int o_ks = [] {
        const long long k = env_int("FNX_FUSE_O_RING_KS", 0);
        if (k != 0 && k != 2 && k != 4)
            throw std::runtime_error("FNX_FUSE_O_RING_KS: expected 0, 2, or 4");
        return (int) k;
    }();
    static const int req_grid = [] {
        const long long g = env_int("FNX_FUSE_O_RING_GRID", 64);
        if (g != 32 && g != 64 && g != 96 && g != 128)
            throw std::runtime_error("FNX_FUSE_O_RING_GRID: expected 32, 64, 96, or 128");
        return (int) g;
    }();
    static int cached_sms[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64)
        throw std::runtime_error("q8s_gemv_ring_sum: device query failed");
    int sms = cached_sms[dev];
    if (sms <= 0) {
        if (hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || sms <= 0)
            throw std::runtime_error("q8s_gemv_ring_sum: device attribute query failed");
        cached_sms[dev] = sms;
    }
    constexpr int MIN_G_PLAIN = (N / 8 + 7) / 8;
    int8_t* tq = nullptr;
    float* td = nullptr;
    twin_of(y, cols, tq, td);
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    if (o_ks > 0 && cols >= 2048 && (cols % (512 * o_ks) == 0)) {
        auto launch_ks = [&]<int TT, int KK, bool SP>() {
            int per_sm = 0;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_q8s_ring_push_ks<TT, KK, SP>, 256, 0) != hipSuccess)
                throw std::runtime_error("q8s_gemv_ring_sum: occupancy query failed");
            const int cap = sms * per_sm;
            constexpr int min_g = (N / (8 / KK) + 7) / 8;
            int g = req_grid;
            if (g < min_g) g = min_g;
            if (g > cap) {
                if (cap < min_g) {
                    int ps0 = 0;
                    hipOccupancyMaxActiveBlocksPerMultiprocessor(&ps0, k_q8s_ring_push<TT, SP>, 256, 0);
                    const int g0 = std::min(req_grid, sms * ps0);
                    if (g0 < MIN_G_PLAIN) throw std::runtime_error("q8s_gemv_ring_sum: resident capacity below MAX_TILES floor");
                    k_q8s_ring_push<TT, SP><<<g0, 256, 0, s>>>(w, cols, yq, tq, td, out, r, tag, call);
                    return;
                }
                g = (cap >= 128) ? 128 : (cap >= 64 ? 64 : min_g);
            }
            k_q8s_ring_push_ks<TT, KK, SP><<<g, 256, 0, s>>>(w, cols, yq, tq, td, out, r, tag, call);
        };
#define FNX_QRK(tt) do { \
    if (o_ks == 2) { if (tq) launch_ks.template operator()<tt, 2, true>(); else launch_ks.template operator()<tt, 2, false>(); } \
    else { if (tq) launch_ks.template operator()<tt, 4, true>(); else launch_ks.template operator()<tt, 4, false>(); } \
} while (0)
        switch (T) {
            case 1: FNX_QRK(1); break; case 2: FNX_QRK(2); break; case 3: FNX_QRK(3); break; case 4: FNX_QRK(4); break;
            case 5: FNX_QRK(5); break; case 6: FNX_QRK(6); break; case 7: FNX_QRK(7); break; case 8: FNX_QRK(8); break;
            case 9: FNX_QRK(9); break; case 10: FNX_QRK(10); break; case 11: FNX_QRK(11); break; case 12: FNX_QRK(12); break;
            case 13: FNX_QRK(13); break; case 14: FNX_QRK(14); break; case 15: FNX_QRK(15); break; case 16: FNX_QRK(16); break;
            default: throw std::runtime_error("q8s_gemv_ring_sum: T out of range");
        }
#undef FNX_QRK
        ck_launch("q8s_gemv_ring_sum (ks)");
        return;
    }
    auto launch = [&]<int TT, bool SP>() {
        int per_sm = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_q8s_ring_push<TT, SP>, 256, 0) != hipSuccess)
            throw std::runtime_error("q8s_gemv_ring_sum: occupancy query failed");
        const int cap = sms * per_sm;
        if (cap < MIN_G_PLAIN) throw std::runtime_error("q8s_gemv_ring_sum: resident capacity below MAX_TILES floor");
        int g = std::max(req_grid, MIN_G_PLAIN);
        if (g > cap) g = cap >= 96 ? 96 : cap >= 64 ? 64 : MIN_G_PLAIN;
        k_q8s_ring_push<TT, SP><<<g, 256, 0, s>>>(w, cols, yq, tq, td, out, r, tag, call);
    };
#define FNX_QR(tt) do { if (tq) launch.template operator()<tt, true>(); else launch.template operator()<tt, false>(); } while (0)
    switch (T) {
        case 1: FNX_QR(1); break;
        case 2: FNX_QR(2); break;
        case 3: FNX_QR(3); break;
        case 4: FNX_QR(4); break;
        case 5: FNX_QR(5); break;
        case 6: FNX_QR(6); break;
        case 7: FNX_QR(7); break;
        case 8: FNX_QR(8); break;
        case 9: FNX_QR(9); break;
        case 10: FNX_QR(10); break;
        case 11: FNX_QR(11); break;
        case 12: FNX_QR(12); break;
        case 13: FNX_QR(13); break;
        case 14: FNX_QR(14); break;
        case 15: FNX_QR(15); break;
        case 16: FNX_QR(16); break;
        default: throw std::runtime_error("q8s_gemv_ring_sum: T out of range");
    }
#undef FNX_QR
    ck_launch("q8s_gemv_ring_sum");
#else
    (void) w; (void) rows; (void) cols; (void) y; (void) out; (void) r; (void) T; (void) tag; (void) call; (void) st;
    throw std::runtime_error("q8s_gemv_ring_sum: requires 2-card Flash-Next HIP build");
#endif
}

void validate_topk_config() { (void)topk_exact_fast_mode(); (void)draft_topk_parts(); }

void prepare_top_tokens(void* st) { topk_parts_prepare(st); }

void top_tokens(float* logits, int n, int T, int v0, const int* pen_tok, const int* pen_cnt, const int* pen_n, int pen_stride,
                const float* pen_par, float* out_v, int* out_i, unsigned* err, void* st, bool draft) {
    if (n < TOPK_N) throw std::runtime_error("top_tokens: a vocabulary slice smaller than the candidates");
    if (!topk_parts(logits, n, T, v0, pen_tok, pen_cnt, pen_n, pen_stride, pen_par, out_v, out_i, err, st, draft))
        k_topk_rows<<<T, TOPK_THREADS, 0, (cudaStream_t) st>>>(logits, n, v0, pen_tok, pen_cnt, pen_n, pen_stride, pen_par,
                                                         out_v, out_i, err);
    ck_launch("top_tokens");
}

void argmax(const float* logits, int rows, int T, int v0, float* best_v, int* best_i, unsigned long long* keys, unsigned* err, void* st,
            void* greedy_pkt) {
    static const bool prob_on = env_num("FNX_DRAFT_CONF", 0.0) > 0.0 || env_num("FNX_DRAFT_STEP_CONF", 0.0) > 0.0 ||
                                env_num("FNX_DRAFT_DROP_D1_CONF", 0.0) > 0.0 || env_flag("FNX_DRAFT_CONF_RATE");
    if (greedy_pkt && T == 1 && prob_on) {
        k_argmax_prob<<<AM_BLOCKS, AM_THREADS, 0, (cudaStream_t) st>>>(logits, rows, err, greedy_pkt);
        k_argmax_prob_fin<<<1, 32, 0, (cudaStream_t) st>>>(v0, best_v, best_i, err, greedy_pkt);
    } else {
        k_argmax<<<dim3(AM_BLOCKS, T), AM_THREADS, 0, (cudaStream_t) st>>>(logits, rows, keys, err);
        if (greedy_pkt) k_argmax_fin<<<1, 32, 0, (cudaStream_t) st>>>(keys, T, v0, best_v, best_i, err, greedy_pkt);
        else k_argmax_fin<<<1, 32, 0, (cudaStream_t) st>>>(keys, T, v0, best_v, best_i);
    }
    ck_launch("argmax");
}

namespace {
__global__ void k_penalize_row(float* L, int n, const int* pen, const float* par, bool pruned) {
    const int k = pen[0];
    const float repeat = par[0], freq = par[1], present = par[2];
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int j = pen[1 + i], cnt = pen[1 + k + i];
        if (j < 0 || j >= n || cnt <= 0) continue;
        float l = L[j];
        if (pruned && l == -FLT_MAX) continue;
        l = l <= 0.f ? l * repeat : l / repeat;
        L[j] = l - (float) cnt * freq - present;
    }
}
}  // namespace

void penalize_row(float* row, int n, const int* pen, const float* par, void* st, bool pruned) {
    k_penalize_row<<<1, 256, 0, (cudaStream_t) st>>>(row, n, pen, par, pruned);
    ck_launch("penalize_row");
}

namespace {
__global__ void k_copy_many(const CopyJob* jobs) {
    const CopyJob j = jobs[blockIdx.y];
    float4* d = reinterpret_cast<float4*>(j.dst);
    const float4* s = reinterpret_cast<const float4*>(j.src);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < j.bytes / 16; i += (size_t) gridDim.x * blockDim.x) d[i] = s[i];
}
}  // namespace

void copy_many(const CopyJob* jobs, int n, void* st) {
    if (n <= 0) return;
    k_copy_many<<<dim3(8, n), 256, 0, (cudaStream_t) st>>>(jobs);
    ck_launch("copy_many");
}
#endif

}  // namespace fnx

#if FNX_KPART == 1 || FNX_KPART == 99
#include "vhead_bitplane_split.cuh"
#endif

#if FNX_KPART == 0
namespace fnx {
namespace {
__global__ void k_hc_write(float* R, const float* bo, const float* inj) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= D) return;
    const int c = e / N, i = e % N;
    R[(size_t) t * D + e] += bo[(size_t) t * N + i] * 2.0f / (1.0f + __expf(-inj[t * HC + c] / (float) HC));
}
}  // namespace
void hc_write(float* R, const float* bo, const float* inj, int T, void* st) {
    k_hc_write<<<dim3((D + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(R, bo, inj);
    ck_launch("hc_write");
}
}  // namespace fnx

namespace fnx {
namespace {
// row t (block y) of the window, if its position's block is this card's: both KV heads to the local index
__global__ void k_kv_append(const float* k, const float* v, __half* kc, __half* vc, KvPages g, int card, const int* pos0p) {
    const int t = blockIdx.y, p = *pos0p + t, j = p / 4;
    if (kv_card(j) != card) return;
    const int r = kv_local_block(j) * 4 + p % 4;
    if (g.q8) {
        // a warp's 32 elements are one group: d = max |x| / 127, q = round(x / d) (llama.cpp's q8_0)
        static_assert(KV8_GROUP == 32, "a group per warp");
        int8_t *kq = reinterpret_cast<int8_t*>(kc), *vq = reinterpret_cast<int8_t*>(vc);
        const size_t at = kvq_row(g, r), sc = kvq_scale(g, r);
        for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
            const float x[2] = {k[(size_t) t * NKVH * HD + e], v[(size_t) t * NKVH * HD + e]};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const float d = wmax(fabsf(x[w])) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
                (w ? vq : kq)[at + e] = (int8_t) roundf(x[w] * id);
                if ((e & 31) == 0) (w ? vc : kc)[sc + e / KV8_GROUP] = __float2half_rn(d);
            }
        }
        return;
    }
    const size_t at = kvp_row(g, r);
    for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
        kc[at + e] = __float2half_rn(k[(size_t) t * NKVH * HD + e]);
        vc[at + e] = __float2half_rn(v[(size_t) t * NKVH * HD + e]);
    }
}

// k_attn_prep and k_kv_append in one launch: block (h, row t), HD threads; h < NQH: q head h normed and rotated; then
// the NKVH k heads, normed, rotated and appended; then the NKVH v heads, appended (a row whose position is another
// card's appends nothing). The same values as the two kernels
__global__ void __launch_bounds__(HD) k_attn_prep_append(float* qg, float* k, const float* v, const float* qn, const float* kn, __half* kc,
                                                         __half* vc, KvPages g, int card, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.y, h = blockIdx.x + (qg ? 0 : NQH), i = threadIdx.x, p = *pos0p + t, j = p / 4;
    __shared__ float sh[32];
    if (h < NQH) {
        norm_rope(qg + ((size_t) t * NQH + h) * 2 * HD, qn, p, eps, base, sh);
        return;
    }
    const bool is_k = h < NQH + NKVH;
    const int kh = h - NQH - (is_k ? 0 : NKVH), e = kh * HD + i;
    float x;
    if (is_k) {
        float* kr = k + ((size_t) t * NKVH + kh) * HD;
        norm_rope(kr, kn, p, eps, base, sh);
        __syncthreads();
        x = kr[i];
    } else {
        x = v[(size_t) t * NKVH * HD + e];
    }
    if (kv_card(j) != card) return;
    const int r = kv_local_block(j) * 4 + p % 4;
    __half* cache = is_k ? kc : vc;
    if (g.q8) {
        static_assert(KV8_GROUP == 32 && HD % 32 == 0, "a group per warp");
        const float d = wmax(fabsf(x)) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        reinterpret_cast<int8_t*>(cache)[kvq_row(g, r) + e] = (int8_t) roundf(x * id);
        if ((e & 31) == 0) cache[kvq_scale(g, r) + e / KV8_GROUP] = __float2half_rn(d);
        return;
    }
    cache[kvp_row(g, r) + e] = __float2half_rn(x);
}

__global__ void __launch_bounds__(HD) k_attn_prep_append_tree(float* qg, float* k, const float* v, const float* qn, const float* kn,
                                                               __half* kc, __half* vc, KvPages g, int card, const int* pos0p, TreeSpec ts,
                                                               float eps, Rope base, float* tree_k_save, float* tree_v_save) {
    const int t = blockIdx.y, h = blockIdx.x + (qg ? 0 : NQH), i = threadIdx.x;
    const int p = *pos0p + t, p_rope = *pos0p + ts.depth[t], j = p / 4;
    __shared__ float sh[32];
    if (h < NQH) {
        norm_rope(qg + ((size_t) t * NQH + h) * 2 * HD, qn, p_rope, eps, base, sh);
        return;
    }
    const bool is_k = h < NQH + NKVH;
    const int kh = h - NQH - (is_k ? 0 : NKVH), e = kh * HD + i;
    float x;
    if (is_k) {
        float* kr = k + ((size_t) t * NKVH + kh) * HD;
        norm_rope(kr, kn, p_rope, eps, base, sh);
        __syncthreads();
        x = kr[i];
        if (tree_k_save) tree_k_save[(size_t) t * NKVH * HD + e] = x;
    } else {
        x = v[(size_t) t * NKVH * HD + e];
        if (tree_v_save) tree_v_save[(size_t) t * NKVH * HD + e] = x;
    }
    if (kv_card(j) != card) return;
    const int r = kv_local_block(j) * 4 + p % 4;
    __half* cache = is_k ? kc : vc;
    if (g.q8) {
        const float d = wmax(fabsf(x)) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
        reinterpret_cast<int8_t*>(cache)[kvq_row(g, r) + e] = (int8_t) roundf(x * id);
        if ((e & 31) == 0) cache[kvq_scale(g, r) + e / KV8_GROUP] = __float2half_rn(d);
        return;
    }
    cache[kvp_row(g, r) + e] = __float2half_rn(x);
}

__global__ void k_kv_commit_tree(const float* tree_k, const float* tree_v, __half* kc, __half* vc, KvPages g, int card,
                                 const int* pos0p, TreeSpec path_spec) {
    const int j_idx = blockIdx.y;
    if (j_idx >= path_spec.n_nodes) return;
    const int node = path_spec.parent[j_idx];
    const int p = *pos0p + j_idx, jb = p / 4;
    if (kv_card(jb) != card) return;
    const int r = kv_local_block(jb) * 4 + p % 4;
    if (g.q8) {
        int8_t *kq = reinterpret_cast<int8_t*>(kc), *vq = reinterpret_cast<int8_t*>(vc);
        const size_t at = kvq_row(g, r), sc = kvq_scale(g, r);
        for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
            const float x[2] = {tree_k[(size_t) node * NKVH * HD + e], tree_v[(size_t) node * NKVH * HD + e]};
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const float d = wmax(fabsf(x[w])) / 127.f, id = d != 0.f ? 1.f / d : 0.f;
                (w ? vq : kq)[at + e] = (int8_t) roundf(x[w] * id);
                if ((e & 31) == 0) (w ? vc : kc)[sc + e / KV8_GROUP] = __float2half_rn(d);
            }
        }
        return;
    }
    const size_t at = kvp_row(g, r);
    for (int e = threadIdx.x; e < NKVH * HD; e += blockDim.x) {
        kc[at + e] = __float2half_rn(tree_k[(size_t) node * NKVH * HD + e]);
        vc[at + e] = __float2half_rn(tree_v[(size_t) node * NKVH * HD + e]);
    }
}
}  // namespace
namespace {
// FNX_PREFETCH_PROBE: guess[t][k], the top 10 of logits row t (NEXP each; ties: the lower index), a warp per row
__global__ void k_probe_guess(const float* logits, int T, int* guess) {
    const int t = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (t >= T) return;
    float v[NEXP / 32];
    for (int i = 0; i < NEXP / 32; ++i) v[i] = logits[(size_t) t * NEXP + lane + 32 * i];
    unsigned taken = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NEXP;
        for (int i = 0; i < NEXP / 32; ++i)
            if (!(taken >> i & 1u) && v[i] > bv) bv = v[i], bi = lane + 32 * i;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (bi == NEXP) {
            // No ordered logit remains. Lane zero has more candidates than TOPK.
            bi = 32 * __shfl_sync(0xffffffffu, __ffs(~taken) - 1, 0);
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (lane == 0) guess[t * TOPK + k] = bi;
    }
}
// the window's distinct experts picked (topi) and guessed: cnt[0] += picked, cnt[1] += guessed, cnt[2] += both,
// cnt[3] += 1 (layer-windows); with the layer's slots (slot_of, before the window's cache plan) cnt[4] += picked and
// not in a slot, cnt[5] += those guessed, cnt[6] += guessed and neither picked nor in a slot (copies a prefetch wastes)
__global__ void k_probe_score(const int* topi, const int* guess, int T, const int* slot_of, unsigned long long* cnt) {
    __shared__ unsigned char a[NEXP], g[NEXP];
    for (int e = threadIdx.x; e < NEXP; e += blockDim.x) a[e] = g[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < T * TOPK; i += blockDim.x) {
        a[topi[i]] = 1;
        g[guess[i]] = 1;
    }
    __syncthreads();
    unsigned na = 0, ng = 0, nb = 0, nm = 0, nmg = 0, nw = 0;
    for (int e = threadIdx.x; e < NEXP; e += blockDim.x) {
        na += a[e];
        ng += g[e];
        nb += a[e] & g[e];
        if (slot_of && slot_of[e] < 0) {
            nm += a[e];
            nmg += a[e] & g[e];
            nw += g[e] & !a[e];
        }
    }
    atomicAdd(&cnt[0], (unsigned long long) na);
    atomicAdd(&cnt[1], (unsigned long long) ng);
    atomicAdd(&cnt[2], (unsigned long long) nb);
    if (threadIdx.x == 0) atomicAdd(&cnt[3], 1ull);
    atomicAdd(&cnt[4], (unsigned long long) nm);
    atomicAdd(&cnt[5], (unsigned long long) nmg);
    atomicAdd(&cnt[6], (unsigned long long) nw);
}
__global__ void k_route_count(const int* topi, int n, unsigned* cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&cnt[topi[i]], 1u);
}
__global__ void k_route_trace(const int* topi, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long at = atomicAdd(len, 1ull);
    if (at < cap) trace[at] = (unsigned) layer << 16 | (unsigned) topi[i];
}
}  // namespace
namespace {
// the plan alone (cache_plan, moe.cuh), one warp
__global__ void __launch_bounds__(32) k_cache_plan(const Job* jobs, const int* njobs, int layer, ExpertCache ec, int* list, unsigned* errors) {
    cache_plan(jobs, njobs[0], layer, ec, list, errors);
}
// the listed experts' matrices (gu_bytes and dn_bytes each, multiples of 16: the layer's) from their host copies to
// their slots in pool p
__global__ void __launch_bounds__(256) k_cache_copy(ExpertCache ec, int p, const int* list, size_t gu_bytes, size_t dn_bytes) {
    const int n = list[0];
    const size_t ug = gu_bytes / 16, per = ug + dn_bytes / 16;
    if (!n) return;
    const int groups = min(n, (int)gridDim.x), group = blockIdx.x % groups;
    const int rank = blockIdx.x / groups, blocks = 1 + ((int)gridDim.x - 1 - group) / groups;
    for (int k = group; k < n; k += groups) {
        const int g = list[1 + k];
        char* at = ec.pool[p] + (size_t) (ec.slot_of[g] - ec.s0[p]) * ec.slot_bytes[p];
        for (size_t o = (size_t)rank * blockDim.x + threadIdx.x; o < per; o += (size_t)blocks * blockDim.x) {
            if (o < ug) reinterpret_cast<uint4*>(at)[o] = reinterpret_cast<const uint4*>(ec.host_gu[g])[o];
            else reinterpret_cast<uint4*>(at + ec.dn_off[p])[o - ug] = reinterpret_cast<const uint4*>(ec.host_dn[g])[o - ug];
        }
    }
}
}  // namespace
void cache_copy(const ExpertCache& ec, int p, const int* list, void* st) {
    k_cache_copy<<<640, 256, 0, (cudaStream_t) st>>>(ec, p, list, ec.dn_off[p], ec.slot_bytes[p] - ec.dn_off[p]);
    ck_launch("cache_copy");
}
void moe_cache(int layer, size_t gu_stride, size_t dn_stride, const ExpertCache& ec, int* list, void* st, const Job* jobs, const int* njobs, bool padded, bool gu_only, bool defer_gu, unsigned* errors) {
    const int p = ec.pool_of[layer];
    const bool fits = padded ? gu_stride <= ec.dn_off[p] && dn_stride <= ec.slot_bytes[p] - ec.dn_off[p]
                             : gu_stride == ec.dn_off[p] && ec.dn_off[p] + dn_stride == ec.slot_bytes[p];
    if (!fits || gu_stride % 16 || dn_stride % 16)
        throw std::runtime_error("moe_cache: the layer's experts do not fit its pool");
    if (defer_gu && !gu_only) throw std::runtime_error("moe_cache: deferred GU requires a fused down copy");
    if (jobs) k_cache_plan<<<1, 32, 0, (cudaStream_t) st>>>(jobs, njobs, layer, ec, list, errors);
    if (!defer_gu) k_cache_copy<<<160, 256, 0, (cudaStream_t) st>>>(ec, p, list, gu_stride, gu_only ? 0 : dn_stride);
    ck_launch("moe_cache");
}
namespace {
// the arena pool's slots [from, to) lent (their experts to RAM, the slots empty and ref 3), or [to, from) given back
// (empty, ref 0: the first misses take them); then lent[p] = to and the hand past the lent ones
__global__ void k_arena_slots(ExpertCache ec, int from, int to) {
    const int p = ec.arena_pool, s0 = ec.s0[p];
    const bool lend = to > from;
    for (int i = (lend ? from : to) + blockIdx.x * blockDim.x + threadIdx.x; i < (lend ? to : from); i += gridDim.x * blockDim.x) {
        const int s = s0 + i;
        if (const int o = ec.owner[s]; o >= 0) {
            ec.slot_of[o] = -1;
            ec.ep_gu[o] = ec.host_gu[o];
            ec.ep_dn[o] = ec.host_dn[o];
        }
        ec.owner[s] = -1;
        ec.ref[s] = lend ? 3 : 0;
        if (ec.age) ec.age[s] = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ec.lent[p] = to;
        if (!lend || ec.hand[p] < s0 + to) ec.hand[p] = s0 + to;
    }
}
}  // namespace
void arena_slots(const ExpertCache& ec, int from, int to, void* st) {
    if (ec.arena_pool < 0 || from < 0 || to < 0 || from > ec.n[ec.arena_pool] || to > ec.n[ec.arena_pool])
        throw std::runtime_error("arena_slots: slots out of range");
    if (from == to) return;
    k_arena_slots<<<64, 256, 0, (cudaStream_t) st>>>(ec, from, to);
    ck_launch("arena_slots");
}
void route_trace(const int* topi, int n, int layer, unsigned* trace, unsigned long long* len, unsigned long long cap, void* st) {
    k_route_trace<<<(n + 255) / 256, 256, 0, (cudaStream_t) st>>>(topi, n, layer, trace, len, cap);
    ck_launch("route_trace");
}
void route_count(const int* topi, int n, unsigned* cnt, void* st) {
    k_route_count<<<(n + 255) / 256, 256, 0, (cudaStream_t) st>>>(topi, n, cnt);
    ck_launch("route_count");
}
void probe_guess(const float* logits, int T, int* guess, void* st) {
    k_probe_guess<<<1, 32 * MAXT, 0, (cudaStream_t) st>>>(logits, T, guess);
    ck_launch("probe_guess");
}
void probe_score(const int* topi, const int* guess, int T, const int* slot_of, unsigned long long* cnt, void* st) {
    k_probe_score<<<1, 128, 0, (cudaStream_t) st>>>(topi, guess, T, slot_of, cnt);
    ck_launch("probe_score");
}
// int8 K/V is prod's and the default; FNX_KV8=0: f16
bool kv_q8() {
    static const bool q8 = [] {
        const char* s = std::getenv("FNX_KV8");
        if (s && std::strcmp(s, "0") && std::strcmp(s, "1")) throw std::runtime_error(std::string("FNX_KV8: 0 or 1, not '") + s + "'");
        return !s || !std::strcmp(s, "1");
    }();
    return q8;
}
void kv_append(const float* k, const float* v, uint16_t* kc, uint16_t* vc, const KvPages& g, int card, int T, const int* pos0, void* st) {
    if (attn_head_split()) {
        k_kv_append_head<<<dim3(1, T), 256, 0, (cudaStream_t) st>>>(k, v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card, pos0);
        ck_launch("kv_append heads");
        return;
    }
    k_kv_append<<<dim3(1, T), 256, 0, (cudaStream_t) st>>>(k, v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card,
                                                           pos0);
    ck_launch("kv_append");
}
void attn_prep_append(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                      const KvPages& g, int card, int T, const int* pos0, float eps, Rope base, void* st) {
    if (attn_head_split()) {
        k_attn_prep_append_head<<<dim3((qg ? ATT_OWN : 0) + 2, T), HD, 0, (cudaStream_t) st>>>(qg, k, v, q_norm, k_norm,
            reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card, pos0, eps, base);
        ck_launch("attn prep append heads");
        return;
    }
    k_attn_prep_append<<<dim3((qg ? NQH : 0) + 2 * NKVH, T), HD, 0, (cudaStream_t) st>>>(qg, k, v, q_norm, k_norm, reinterpret_cast<__half*>(kc),
                                                                          reinterpret_cast<__half*>(vc), g, card, pos0, eps, base);
    ck_launch("attn_prep_append");
}

void attn_prep_append_tree(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                           const KvPages& g, int card, const TreeSpec& ts, const int* pos0, float eps, Rope base, void* st,
                           float* tree_k_save, float* tree_v_save) {
    if (ts.n_nodes < 1 || ts.n_nodes > MAXT) throw std::runtime_error("attn_prep_append_tree: n_nodes out of range");
    if (attn_head_split()) {
        k_attn_prep_append_head_tree<<<dim3((qg ? ATT_OWN : 0) + 2, ts.n_nodes), HD, 0, (cudaStream_t) st>>>(
            qg, k, v, q_norm, k_norm, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, pos0, ts, eps, base,
            tree_k_save, tree_v_save);
        ck_launch("attn_prep_append_tree heads");
        return;
    }
    k_attn_prep_append_tree<<<dim3((qg ? NQH : 0) + 2 * NKVH, ts.n_nodes), HD, 0, (cudaStream_t) st>>>(
        qg, k, v, q_norm, k_norm, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card, pos0, ts, eps, base,
        tree_k_save, tree_v_save);
    ck_launch("attn_prep_append_tree");
}

void kv_commit_tree(const float* tree_k, const float* tree_v, uint16_t* kc, uint16_t* vc, const KvPages& g, int card,
                    const int* pos0, const int* path_nodes, int k_path, void* st) {
    if (k_path < 1 || k_path > MAXT) throw std::runtime_error("kv_commit_tree: k_path out of range");
    TreeSpec path_spec{};
    path_spec.n_nodes = k_path;
    for (int i = 0; i < k_path; ++i) path_spec.parent[i] = path_nodes[i];
    if (attn_head_split()) {
        k_kv_commit_head_tree<<<dim3(1, k_path), 256, 0, (cudaStream_t) st>>>(
            tree_k, tree_v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, pos0, path_spec);
        ck_launch("kv_commit_tree heads");
        return;
    }
    k_kv_commit_tree<<<dim3(1, k_path), 256, 0, (cudaStream_t) st>>>(
        tree_k, tree_v, reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card, pos0, path_spec);
    ck_launch("kv_commit_tree");
}
void attn_prep_append_lanes(float* qg, float* k, const float* v, const float* q_norm, const float* k_norm, uint16_t* kc, uint16_t* vc,
                            const KvPages& g, int card, const LaneRows& lr, int T, float eps, Rope base, void* st) {
    if (!attn_head_split()) throw std::runtime_error("attn_prep_append_lanes requires FNX_ATTN_HEAD_SPLIT");
    if (!lr.pos || !lr.pt) throw std::runtime_error("attn_prep_append_lanes: no lane rows");
    k_attn_prep_append_head<<<dim3((qg ? ATT_OWN : 0) + 2, T), HD, 0, (cudaStream_t) st>>>(qg, k, v, q_norm, k_norm,
        reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc), g, card, nullptr, eps, base, lr);
    ck_launch("attn prep append heads lanes");
}
}  // namespace fnx
#endif

#if FNX_KPART == 4

namespace fnx {
static std::atomic<bool> g_gdn_tc_default{true};
void gdn_tc_set_default(bool on) { g_gdn_tc_default = on; }
static std::atomic<bool> g_attn_i8_default{false};
void attn_i8_set_default(bool on) { g_attn_i8_default = on; }
bool attn_i8_default() { return g_attn_i8_default.load(); }
size_t gdn_scratch_floats(int nv) { return (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q + (size_t) MAXT * nv; }

void gdn_core(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
              float* S, void* yq, const int* ctl, float* scratch, float* snap, float* hsnap, int nk, int nv, const int* vmap, int T,
              float eps, void* st, float* y32, float* replay_log) {
    cudaStream_t s = (cudaStream_t) st;
    block_q8_1* y = (block_q8_1*) yq;
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
#if FNX_HIP && !FNX_27B
    static const bool eight_parts = [] {
        const auto value = env_int("FNX_GDN_EIGHT_PARTS", 0);
        if (value != 0 && value != 1) throw std::runtime_error("FNX_GDN_EIGHT_PARTS: expected 0 or 1");
        return value == 1;
    }();
    // FNX_GDN_EIGHT_MIN_T=n: the eight-part replay core from n rows (default 6, as before)
    static const int eight_min_t = [] {
        const auto value = env_int("FNX_GDN_EIGHT_MIN_T", 6);
        if (value < 1 || value > MAXT) throw std::runtime_error("FNX_GDN_EIGHT_MIN_T: expected 1..16");
        return (int) value;
    }();
    static const bool gdn_coal = env_flag("FNX_GDN_COALESCED");
    static const bool gdn_nobar = env_flag("FNX_GDN_NOBAR");
#define FNX_GDN(t) \
    if (gdn_coal) { \
        if (replay_log) k_gdn_core<t, true, true><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{}, replay_log); \
        else k_gdn_core<t, false, true><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{}); \
    } else if (gdn_nobar) { \
        if (replay_log) k_gdn_core_nobar<t, true><<<nv * 2, 512, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{}, replay_log); \
        else k_gdn_core_nobar<t, false><<<nv * 2, 512, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{}); \
    } else if (replay_log && eight_parts && t >= eight_min_t) k_gdn_core_8<t, true><<<nv * GDN_Q, 256, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{}, replay_log); \
    else if (replay_log) k_gdn_core<t, true><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{}, replay_log); \
    else k_gdn_core<t><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{})
#else
    if (replay_log) throw std::runtime_error("GDN replay requires the Flash-Next HIP build");
    static const bool gdn_nobar = env_flag("FNX_GDN_NOBAR");
#define FNX_GDN(t) \
    if (gdn_nobar) k_gdn_core_nobar<t, false><<<nv * 2, 512, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{}); \
    else k_gdn_core<t><<<nv * GDN_Q, GDN_THREADS, 0, s>>>(qkvz, ab, hist, convw, dt, a, nw, S, y, ctl, scratch, snap, hsnap, nk, nv, vmap, eps, tq, td, y32, GdnLanes{})
#endif
    switch (T) {
        case 1: FNX_GDN(1); break;
        case 2: FNX_GDN(2); break;
        case 3: FNX_GDN(3); break;
        case 4: FNX_GDN(4); break;
        case 5: FNX_GDN(5); break;
        case 6: FNX_GDN(6); break;
        case 7: FNX_GDN(7); break;
        case 8: FNX_GDN(8); break;
        case 9: FNX_GDN(9); break;
        case 10: FNX_GDN(10); break;
        case 11: FNX_GDN(11); break;
        case 12: FNX_GDN(12); break;
        case 13: FNX_GDN(13); break;
        case 14: FNX_GDN(14); break;
        case 15: FNX_GDN(15); break;
        case 16: FNX_GDN(16); break;
        default: throw std::runtime_error("gdn_core: T out of range");
    }
#undef FNX_GDN
    ck_launch("gdn_core");
}

void gdn_replay(const GdnReplayJob* jobs, int layers, int nv, int keep, void* st) {
    if (!jobs || layers < 1 || nv < 1 || keep < 1 || keep >= MAXT)
        throw std::runtime_error("gdn_replay: invalid jobs, shape or kept count");
    const unsigned blocks = (unsigned) std::min<size_t>(32, ((size_t) nv * HS * HS + 255) / 256);
    k_gdn_replay<<<dim3(blocks, layers), 256, 0, (cudaStream_t) st>>>(jobs, nv, keep);
    ck_launch("gdn_replay");
}

void gdn_core_lanes(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                    float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int T, float eps, void* st) {
    if (T < 1 || T > MAXT) throw std::runtime_error("gdn_core_lanes: T out of range");
    if (!gl.S || !gl.hist || !gl.ctl) throw std::runtime_error("gdn_core_lanes: no lane rows");
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
    k_gdn_core<1><<<dim3(nv * GDN_Q, T), GDN_THREADS, 0, (cudaStream_t) st>>>(qkvz, ab, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq,
                                                                              nullptr, scratch, nullptr, nullptr, nk, nv, vmap, eps, tq, td,
                                                                              nullptr, gl);
    ck_launch("gdn_core_lanes");
}

void gdn_core_segs(const float* qkvz, const float* ab, const float* convw, const float* dt, const float* a, const float* nw, void* yq,
                   float* scratch, int nk, int nv, const int* vmap, const GdnLanes& gl, int nseg, int T, float eps, void* st) {
    if (nseg < 1 || T < 1 || nseg * T > MAXT) throw std::runtime_error("gdn_core_segs: segments out of range");
    if (!gl.S || !gl.hist || !gl.ctl || !gl.row0 || !gl.snap || !gl.hsnap) throw std::runtime_error("gdn_core_segs: no segment rows");
    cudaStream_t s = (cudaStream_t) st;
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
#define FNX_GDN(t) k_gdn_core<t><<<dim3(nv * GDN_Q, nseg), GDN_THREADS, 0, s>>>(qkvz, ab, nullptr, convw, dt, a, nw, nullptr, (block_q8_1*) yq, \
                                                                          nullptr, scratch, nullptr, nullptr, nk, nv, vmap, eps, tq, td, nullptr, gl)
    switch (T) {
        case 1: FNX_GDN(1); break;
        case 2: FNX_GDN(2); break;
        case 3: FNX_GDN(3); break;
        case 4: FNX_GDN(4); break;
        case 5: FNX_GDN(5); break;
        case 6: FNX_GDN(6); break;
        case 7: FNX_GDN(7); break;
        case 8: FNX_GDN(8); break;
        case 9: FNX_GDN(9); break;
        case 10: FNX_GDN(10); break;
        case 11: FNX_GDN(11); break;
        case 12: FNX_GDN(12); break;
        case 13: FNX_GDN(13); break;
        case 14: FNX_GDN(14); break;
        case 15: FNX_GDN(15); break;
        case 16: FNX_GDN(16); break;
        default: throw std::runtime_error("gdn_core_segs: T out of range");
    }
#undef FNX_GDN
    ck_launch("gdn_core_segs");
}

void gdn_core_tree(const float* qkvz, const float* ab, const float* hist, const float* convw, const float* dt, const float* a,
                   const float* nw, const float* S, void* yq, const int* ctl, float* scratch, float* snap, float* hsnap,
                   const TreeSpec& ts, int nk, int nv, const int* vmap, float eps, void* st, float* y32) {
    if (ts.n_nodes < 1 || ts.n_nodes > MAXT) throw std::runtime_error("gdn_core_tree: n_nodes out of range");
    int8_t* tq;
    float* td;
    twin_of(yq, nv * HS, tq, td);
    k_gdn_core_tree<<<nv * GDN_Q, GDN_THREADS, 0, (cudaStream_t) st>>>(
        qkvz, ab, hist, convw, dt, a, nw, S, (block_q8_1*) yq, ctl, scratch, snap, hsnap, ts, nk, nv, vmap, eps, tq, td, y32);
    ck_launch("gdn_core_tree");
}

static void gdn_prompt_impl(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
                       float* S, const int* ctl, int ng, int nk, int nv, const int* vmap, int C, float eps, float* xc, float* sq, float* y32,
                       float* chw, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    const int ch = (2 * nk + nv) * HS;
    static const bool row_waves = env_flag("FNX_PF_GDN_ROWS");
    if (row_waves)
        k_gdn_pf_conv_rows<<<(C * (2 * nk + nv) + GDN_PF_ROW_WAVES - 1) / GDN_PF_ROW_WAVES,
            GDN_PF_ROW_THREADS, 0, s>>>(qkvz, hist, convw, ctl, xc, nk, nv, C);
    else k_gdn_pf_conv<<<dim3(C, 2 * nk + nv), HS, 0, s>>>(qkvz, hist, convw, ctl, xc, nk, nv);
    k_gdn_pf_hist<<<(ch + 255) / 256, 256, 0, s>>>(qkvz, hist, ctl, ng, C, nk, nv);
#if FNX_GDN_TC_ON
    // FNX_PFX_GDN_TC: on by default on NVIDIA sm_80+ except for the IQ3_S-type sets (FNX_PFX_GDN_TC=0/1 overrides): Strata's tensor-core chunk scan (gdn_tc_prompt.cuh); false -> this card cannot run it, the sub-chunk kernels below do
    static const int gdn_tc_env = (int) fnx::env_int("FNX_PFX_GDN_TC", -1);   // -1: the file decides (gdn_tc_set_default)
    const bool gdn_tc = gdn_tc_env >= 0 ? gdn_tc_env != 0 : g_gdn_tc_default.load();
    if (gdn_tc && gdn_tc_run(xc, ab, dt, a, S, y32, nk, nv, vmap, C, s)) {
        k_gdn_pf_norm_own<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, y32, nk, nv, eps);
        ck_launch("gdn_prompt");
        return;
    }
#endif
#if FNX_HIP
    // FNX_PF_GDN_WMMA: default on (1) on gfx11 HIP when C >= 64; set FNX_PF_GDN_WMMA=0 to restore the sub-chunk FP32 path.
    static const bool gdn_wmma = fnx::env_int("FNX_PF_GDN_WMMA", 1) != 0;
    if (gdn_wmma && C >= 64 && gdn_wmma_gfx11_supported()) {
        static const bool check = env_flag("FNX_PF_GDN_CHECK");
        std::vector<float> y_ref, s_ref;
        const size_t ns = (size_t) nv * HS * HS, ny = (size_t) C * nv * HS;
        if (check) {
            float *s0, *yr;
            if (cudaMalloc(&s0, ns * 4) != cudaSuccess || cudaMalloc(&yr, ny * 4) != cudaSuccess) ck_launch("gdn wmma check: alloc");
            cudaMemcpyAsync(s0, S, ns * 4, cudaMemcpyDeviceToDevice, s);
            k_gdn_pf_rec<<<nv * GDN_Q, GDN_PF_THREADS, 0, s>>>(xc, ab, dt, a, S, yr, sq, nk, nv, vmap, C);
            k_gdn_pf_norm<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, sq, yr, nk, nv, eps);
            y_ref.resize(ny), s_ref.resize(ns);
            cudaMemcpyAsync(y_ref.data(), yr, ny * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(s_ref.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(S, s0, ns * 4, cudaMemcpyDeviceToDevice, s);
            cudaStreamSynchronize(s);
            cudaFree(s0), cudaFree(yr);
        }
        if (gdn_wmma_run(qkvz, ab, dt, a, nw, S, nk, nv, vmap, C, eps, xc, y32, chw, s)) {
            if (check) {
                std::vector<float> y(ny), sn(ns);
                cudaMemcpyAsync(y.data(), y32, ny * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(sn.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
                cudaStreamSynchronize(s);
                auto rel = [](const std::vector<float>& r, const std::vector<float>& x) {
                    double md = 0, mv = 0;
                    for (size_t i = 0; i < r.size(); ++i) md = std::max(md, (double) std::fabs(r[i] - x[i])), mv = std::max(mv, (double) std::fabs(r[i]));
                    return md / std::max(mv, 1e-30);
                };
                std::fprintf(stderr, "gdn wmma check: C %d, outputs %.3g, end state %.3g (largest difference over largest value)\n", C,
                             rel(y_ref, y), rel(s_ref, sn));
            }
            ck_launch("gdn_prompt");
            return;
        }
    }
#endif
    static const bool chunked = [] {
        const char* e = std::getenv("FNX_PF_GDN_CHUNK");
        if (e && std::strcmp(e, "0") && std::strcmp(e, "1")) throw std::runtime_error(std::string("FNX_PF_GDN_CHUNK: 0 or 1, not '") + e + "'");
        return !e || !std::strcmp(e, "1");
    }();
    if (chunked) {
        static const bool wide = env_flag("FNX_PF_GDN_WIDE");
        static thread_local bool smem_set[16] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (!smem_set[dev]) {
            const auto status = wide
                ? cudaFuncSetAttribute(k_gdn_ch_rec<32, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) GCH_REC_WIDE_SMEM)
                : cudaFuncSetAttribute(k_gdn_ch_rec<GCB, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) GCH_REC_SMEM);
            if (status != cudaSuccess)
                ck_launch("gdn_prompt: shared memory");
            smem_set[dev] = true;
        }
        // FNX_PF_GDN_CHECK=1 (debugging): the row-by-row kernel on the same inputs first, then how far the sub-chunk
        // path's outputs and end state are from its (largest difference over the largest value)
        static const bool check = env_flag("FNX_PF_GDN_CHECK");
        std::vector<float> y_ref, s_ref;
        const size_t ns = (size_t) nv * HS * HS, ny = (size_t) C * nv * HS;
        if (check) {
            float *s0, *yr;
            if (cudaMalloc(&s0, ns * 4) != cudaSuccess || cudaMalloc(&yr, ny * 4) != cudaSuccess) ck_launch("gdn check: alloc");
            cudaMemcpyAsync(s0, S, ns * 4, cudaMemcpyDeviceToDevice, s);
            k_gdn_pf_rec<<<nv * GDN_Q, GDN_PF_THREADS, 0, s>>>(xc, ab, dt, a, S, yr, sq, nk, nv, vmap, C);
            y_ref.resize(ny), s_ref.resize(ns);
            cudaMemcpyAsync(y_ref.data(), yr, ny * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(s_ref.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(S, s0, ns * 4, cudaMemcpyDeviceToDevice, s);
            cudaStreamSynchronize(s);
            cudaFree(s0), cudaFree(yr);
        }
        static const bool compact_prep = env_flag("FNX_PF_GDN_PREP_COMPACT");
        if (compact_prep)
            k_gdn_ch_prep_compact<<<dim3((C + GCH - 1) / GCH, nv), GCH_THREADS, 0, s>>>(xc, ab, dt, a, vmap, nk, nv, C, chw);
        else k_gdn_ch_prep<<<dim3((C + GCH - 1) / GCH, nv), GCH_THREADS, 0, s>>>(xc, ab, dt, a, vmap, nk, nv, C, chw);
        if (wide)
            k_gdn_ch_rec<32, true><<<nv * (HS / 32), 256, GCH_REC_WIDE_SMEM, s>>>(xc, chw, S, y32, nk, nv, vmap, C);
        else
            k_gdn_ch_rec<GCB, false><<<nv * GCH_REC_BLOCKS_PER_HEAD, GCR_THREADS, GCH_REC_SMEM, s>>>(xc, chw, S, y32, nk, nv, vmap, C);
        if (check) {
            std::vector<float> y(ny), sn(ns);
            cudaMemcpyAsync(y.data(), y32, ny * 4, cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(sn.data(), S, ns * 4, cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            auto rel = [](const std::vector<float>& r, const std::vector<float>& x) {
                double md = 0, mv = 0;
                for (size_t i = 0; i < r.size(); ++i) md = std::max(md, (double) std::fabs(r[i] - x[i])), mv = std::max(mv, (double) std::fabs(r[i]));
                return md / std::max(mv, 1e-30);
            };
            std::fprintf(stderr, "gdn check: C %d, outputs %.3g, end state %.3g (largest difference over largest value)\n", C,
                         rel(y_ref, y), rel(s_ref, sn));
        }
        if (row_waves)
            k_gdn_pf_norm_rows<<<(C * nv + GDN_PF_ROW_WAVES - 1) / GDN_PF_ROW_WAVES,
                GDN_PF_ROW_THREADS, 0, s>>>(qkvz, nw, y32, nk, nv, eps, C);
        else k_gdn_pf_norm_own<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, y32, nk, nv, eps);
    } else {
        k_gdn_pf_rec<<<nv * GDN_Q, GDN_PF_THREADS, 0, s>>>(xc, ab, dt, a, S, y32, sq, nk, nv, vmap, C);
        k_gdn_pf_norm<<<dim3(C, nv), HS, 0, s>>>(qkvz, nw, sq, y32, nk, nv, eps);
    }
    ck_launch("gdn_prompt");
}
// FNX_GDN_TIME=1 (measuring): CUDA events around every prompt GDN call of a card (conv, history, scan, norm), their GPU time summed per
// card and printed to stderr each time 36 x 32768 rows (a 32K prompt through the 36 recurrent layers) have gone through it (the events are read a call late, nothing waits on the GPU)
void gdn_prompt(const float* qkvz, const float* ab, float* hist, const float* convw, const float* dt, const float* a, const float* nw,
                float* S, const int* ctl, int ng, int nk, int nv, const int* vmap, int C, float eps, float* xc, float* sq, float* y32,
                float* chw, void* st) {
    static const bool timed = fnx::env_int("FNX_GDN_TIME", 0) != 0;
    if (!timed) {
        gdn_prompt_impl(qkvz, ab, hist, convw, dt, a, nw, S, ctl, ng, nk, nv, vmap, C, eps, xc, sq, y32, chw, st);
        return;
    }
    struct Rec { cudaEvent_t e0, e1; int rows; };
    struct Dev { std::vector<Rec> pend; double ms = 0; long rows = 0, calls = 0, since = 0; };
    static thread_local Dev devs[16];
    int dev = 0;
    cudaGetDevice(&dev);
    Dev& d = devs[dev & 15];
    cudaStream_t s = (cudaStream_t) st;
    Rec r{nullptr, nullptr, C};
    cudaEventCreate(&r.e0), cudaEventCreate(&r.e1);
    cudaEventRecord(r.e0, s);
    gdn_prompt_impl(qkvz, ab, hist, convw, dt, a, nw, S, ctl, ng, nk, nv, vmap, C, eps, xc, sq, y32, chw, st);
    cudaEventRecord(r.e1, s);
    d.pend.push_back(r);
    while (!d.pend.empty() && cudaEventQuery(d.pend.front().e1) == cudaSuccess) {
        Rec q = d.pend.front();
        d.pend.erase(d.pend.begin());
        float ms = 0;
        cudaEventElapsedTime(&ms, q.e0, q.e1);
        d.ms += ms, d.rows += q.rows, d.since += q.rows, ++d.calls;
        cudaEventDestroy(q.e0), cudaEventDestroy(q.e1);
        if (d.since >= 36L * 32768) {
            std::fprintf(stderr, "gdn time: card %d: %.1f ms GPU over %ld calls, %ld rows (%.4f ms a row)\n", dev, d.ms, d.calls, d.rows, d.ms / (double) d.rows);
            d.ms = 0, d.rows = d.calls = d.since = 0;
        }
    }
}

size_t gdn_prompt_work_floats(int C, int nv) { return (size_t) ((C + GCH - 1) / GCH) * nv * GCH_PREP_FLOATS; }
}  // namespace fnx
#endif

namespace fnx {
#if FNX_KPART == 8
void router_route(const float* W, const float* x, float* logits, int T, int* topi, float* topw, Job* jobs_gu, Job* jobs_dn,
                  int* njobs, void* st, const ExpertCache* ec, int layer, int* list, const Q8S* sh_gu, int sh_rows, const void* sh_y,
                  float* sh_out, const uint16_t* packed, unsigned* errors) {
    cudaStream_t s = (cudaStream_t) st;
    static const bool rr_wpr1 = env_flag("FNX_RR_WPR1");
    static const bool rr_sh_r2 = env_flag("FNX_RR_SH_R2");
    static const int rr_sh_ks = [] {
        const long long n = env_int("FNX_RR_SH_KS", 0);
        if (n != 0 && n != 2 && n != 4) throw std::runtime_error("FNX_RR_SH_KS: expected 0, 2 or 4");
        return (int) n;
    }();
    ShexpUp su;
    if (sh_gu) {
        if (sh_rows < 1 || sh_rows >= 4096) throw std::runtime_error("router_route: the shared gate|up takes 1..4095 rows");
        for (int k = 0; k < Q8S_SEGS; ++k) su.w.q[k] = sh_gu->q, su.w.d[k] = sh_gu->d, su.w.out[k] = sh_out, su.w.end[k] = sh_rows, su.w.stride[k] = sh_rows;
        const int eff_ks = (rr_sh_ks > 0 && N >= 2048 && (N % (512 * rr_sh_ks) == 0)) ? rr_sh_ks : 0;
        su.ks = eff_ks;
        su.r2 = !eff_ks && rr_sh_r2;
        const int rpb = eff_ks ? ((Q8S_THREADS / 32) / eff_ks) : ((Q8S_THREADS / 32) * (su.r2 ? 2 : 1));
        su.rows = sh_rows, su.cols = N, su.blocks = (sh_rows + rpb - 1) / rpb;
        su.y = (const block_q8_1*) sh_y;
        int8_t* tq;
        float* td;
        twin_of(sh_y, N, tq, td);
        su.tq = tq, su.td = td;
    }
    const int nrr_rows = rr_wpr1 ? (RR_THREADS / 32) : RR_ROWS;
    const int grid = (NEXP + 1 + nrr_rows - 1) / nrr_rows + su.blocks;
    unsigned* counter = (unsigned*) (njobs + 1);
    const ExpertCache none{};
    if (ec && (layer < 0 || layer >= NL || !list)) throw std::runtime_error("router_route: a cache plan needs its layer and list");
#define FNX_RR(t) do { \
    if (rr_wpr1) { \
        if (packed) k_router_route<t, true, 1><<<grid, RR_THREADS, 0, s>>>(packed, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su, errors); \
        else k_router_route<t, false, 1><<<grid, RR_THREADS, 0, s>>>(W, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su, errors); \
    } else { \
        if (packed) k_router_route<t, true, RR_WPR><<<grid, RR_THREADS, 0, s>>>(packed, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su, errors); \
        else k_router_route<t, false, RR_WPR><<<grid, RR_THREADS, 0, s>>>(W, x, logits, topi, topw, jobs_gu, jobs_dn, njobs, counter, ec ? *ec : none, layer, list, su, errors); \
    } \
} while (0)
    switch (T) {
        case 1: FNX_RR(1); break;
        case 2: FNX_RR(2); break;
        case 3: FNX_RR(3); break;
        case 4: FNX_RR(4); break;
        case 5: FNX_RR(5); break;
        case 6: FNX_RR(6); break;
        case 7: FNX_RR(7); break;
        case 8: FNX_RR(8); break;
        case 9: FNX_RR(9); break;
        case 10: FNX_RR(10); break;
        case 11: FNX_RR(11); break;
        case 12: FNX_RR(12); break;
        case 13: FNX_RR(13); break;
        case 14: FNX_RR(14); break;
        case 15: FNX_RR(15); break;
        case 16: FNX_RR(16); break;
        default: throw std::runtime_error("router_route: T out of range");
    }
#undef FNX_RR
    ck_launch("router_route");
}

#endif
#if FNX_KPART_IS_MOE
namespace moe_part {
#define FNX_DECL_IQ(name) \
    void gu_base_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                        cudaStream_t s, int T, const CacheDownCopy* copy); \
    void gu_cache_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                         cudaStream_t s, int T, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy); \
    void down_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                     cudaStream_t s, int T, bool hq_ready); \
    void gu_sd_##name(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, \
                      cudaStream_t s, const Q8S& sh_down, int sh_ffs, const float* sh_gu, float* sh_out); \
    void big_##name(bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out, \
                    cudaStream_t s); \
    void exp8_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* x, \
                     cudaStream_t s, int T, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy);

FNX_DECL_IQ(iq2_xxs)
FNX_DECL_IQ(iq2_s)
FNX_DECL_IQ(iq3_xxs)
FNX_DECL_IQ(iq3_s)
#undef FNX_DECL_IQ

void mm_q4_0_q2_0(bool packed_q2, bool down, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max,
                  const void* in, float* out, cudaStream_t s, int T, bool hq_ready);
void gu_sd_q4_0(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                cudaStream_t s, const Q8S& sh_down, int sh_ffs, const float* sh_gu, float* sh_out);
void down_sh_q4_0_q2_0(bool packed_q2, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu,
                       float* out, cudaStream_t s, int T, const Q8S& sh_down, int sh_ffs, const float* sh_gu, void* sh_hq,
                       float* sh_out, bool fuse_sh_gu, bool hq_ready, const MoeRingPush* ring_push = nullptr);
void big_q4_0_q2_0(bool packed_q2, bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                   const void* in, float* out, cudaStream_t s);

#define FNX_DECL_STD(name) \
    void mm_##name(bool down, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                   cudaStream_t s, int T, bool hq_ready); \
    void gu_sd_##name(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, \
                      cudaStream_t s, const Q8S& sh_down, int sh_ffs, const float* sh_gu, float* sh_out); \
    void big_##name(bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out, \
                    cudaStream_t s);
#define FNX_DECL_STD_DOWN_SH(name) \
    void down_sh_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* out, \
                        cudaStream_t s, int T, const Q8S& sh_down, int sh_ffs, const float* sh_gu, void* sh_hq, float* sh_out, \
                        bool fuse_sh_gu, bool hq_ready, const MoeRingPush* ring_push = nullptr);
#define FNX_DECL_STD_EXP8(name) \
    void exp8_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* x, \
                     cudaStream_t s, int T, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy);

FNX_DECL_STD(q5_k)
FNX_DECL_STD_DOWN_SH(q5_k)
FNX_DECL_STD_EXP8(q5_k)
FNX_DECL_STD(q8_0)
FNX_DECL_STD_DOWN_SH(q8_0)
FNX_DECL_STD_EXP8(q8_0)
FNX_DECL_STD(iq4_nl)
FNX_DECL_STD_DOWN_SH(iq4_nl)
FNX_DECL_STD(q5_0)
FNX_DECL_STD_DOWN_SH(q5_0)
FNX_DECL_STD(q5_1)
FNX_DECL_STD_DOWN_SH(q5_1)
FNX_DECL_STD(q6_k)
FNX_DECL_STD_DOWN_SH(q6_k)
FNX_DECL_STD_EXP8(q6_k)
FNX_DECL_STD(iq4_xs)
FNX_DECL_STD_EXP8(iq4_xs)
#undef FNX_DECL_STD
#undef FNX_DECL_STD_DOWN_SH
#undef FNX_DECL_STD_EXP8
}  // namespace moe_part
#endif

#if FNX_KPART == 2
namespace {
inline MoeW moe_make_w(const DW& A, size_t sa) { return MoeW{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep}; }

void moe_mm(bool down, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, void* out,
            void* st, int tt = 0, const CacheDownCopy* copy = nullptr, const CacheGateUpCopy* gu_copy = nullptr,
            bool hq_ready = false) {
    if ((copy || gu_copy) && (down || (A.type != T_IQ2_XXS && A.type != T_IQ2_S && A.type != T_IQ3_XXS && A.type != T_IQ3_S)))
        throw std::runtime_error("moe: cache copy requires IQ gate/up");
    if (gu_copy && !copy) throw std::runtime_error("moe: gate/up copy requires a fused down copy");
    const int T = tt ? tt : njobs_max / TOPK;   // the most rows a job has
    const MoeW w = moe_make_w(A, sa);
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K:
            if (down) moe_launch<T_Q4_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T, nullptr, nullptr, hq_ready);
            else gu_q4k_launch(T, w, jobs, njobs, njobs_max, (const block_q8_1*) in, (float*) out, s, ShexpDown{});
            break;
        case T_Q5_K: moe_part::mm_q5_k(down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_Q6_K: moe_part::mm_q6_k(down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_Q5_1: moe_part::mm_q5_1(down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_Q5_0: moe_part::mm_q5_0(down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_IQ2_XXS:
            if (down) moe_part::down_iq2_xxs(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready);
            else if (gu_copy && moe_iq_reuse_enabled<T_IQ2_XXS>(copy))
                moe_part::gu_cache_iq2_xxs(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy, gu_copy);
            else moe_part::gu_base_iq2_xxs(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy);
            break;
        case T_Q4_0: moe_part::mm_q4_0_q2_0(false, down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_Q2_0: moe_part::mm_q4_0_q2_0(true, down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_Q8_0: moe_part::mm_q8_0(down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_IQ4_NL: moe_part::mm_iq4_nl(down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_IQ4_XS: moe_part::mm_iq4_xs(down, A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready); break;
        case T_IQ3_S:
            if (down) moe_part::down_iq3_s(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready);
            else if (gu_copy && moe_iq_reuse_enabled<T_IQ3_S>(copy))
                moe_part::gu_cache_iq3_s(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy, gu_copy);
            else moe_part::gu_base_iq3_s(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy);
            break;
        case T_IQ3_XXS:
            if (down) moe_part::down_iq3_xxs(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready);
            else if (gu_copy && moe_iq_reuse_enabled<T_IQ3_XXS>(copy))
                moe_part::gu_cache_iq3_xxs(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy, gu_copy);
            else moe_part::gu_base_iq3_xxs(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy);
            break;
        case T_IQ2_S:
            if (down) moe_part::down_iq2_s(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, hq_ready);
            else if (gu_copy && moe_iq_reuse_enabled<T_IQ2_S>(copy))
                moe_part::gu_cache_iq2_s(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy, gu_copy);
            else moe_part::gu_base_iq2_s(A, sa, jobs, njobs, njobs_max, in, (float*) out, s, T, copy);
            break;
        default: throw std::runtime_error("moe: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch(down ? "moe_down" : "moe_gate_up");
}

__global__ void k_swiglu_stacked(const float* gu, block_q8_1* hq, int ffs, int8_t* tq, float* td) {
    const int t = blockIdx.y, b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= ffs / 32) return;
    const float* g = gu + (size_t) t * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& y = hq[(size_t) t * (ffs / 32) + b];
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    y.qs[lane] = qv;
    if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(sum));
    if (tq) {
        tq[(size_t) t * ffs + b * 32 + lane] = qv;
        if (lane == 0) td[(size_t) t * (ffs / 32) + b] = __half2float(__float2half(d));
    }
}
}  // namespace

block_q8_1* moe_hq_ptr() {
    static std::atomic<block_q8_1*> ptrs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64)
        throw std::runtime_error("moe_hq_ptr: invalid CUDA/HIP device");
    block_q8_1* p = ptrs[dev].load(std::memory_order_acquire);
    if (!p) {
        void* sym = nullptr;
#if FNX_HIP
        if (hipGetSymbolAddress(&sym, HIP_SYMBOL(g_moe_hq)) != hipSuccess || !sym)
            throw std::runtime_error("moe_hq_ptr: hipGetSymbolAddress(g_moe_hq) failed");
#else
        if (cudaGetSymbolAddress(&sym, g_moe_hq) != cudaSuccess || !sym)
            throw std::runtime_error("moe_hq_ptr: cudaGetSymbolAddress(g_moe_hq) failed");
#endif
        p = reinterpret_cast<block_q8_1*>(sym);
        ptrs[dev].store(p, std::memory_order_release);
    }
    return p;
}

void moe_launch_h(const float* gu, int ncols, int npairs, cudaStream_t s) {
    const int nh = npairs * (ncols / DN_U);
    k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>(gu, ncols, npairs);
}

void moe_launch_h_sh(const float* gu, int ncols, int npairs, const float* sh_gu, int sh_ffs,
                     block_q8_1* sh_hq, int8_t* sh_tq, float* sh_td, int T, cudaStream_t s) {
    const int nh = npairs * (ncols / DN_U) + T * (sh_ffs / 32);
    k_moe_h_sh<<<(nh + 7) / 8, 256, 0, s>>>(gu, ncols, npairs, sh_gu, sh_ffs, sh_hq, sh_tq, sh_td, T);
}

bool moe_gu_can_exp8(uint32_t gu_type, int ffs, int njobs_max) {
    return ffs >= 32 && ffs % 32 == 0 && ffs / 32 <= DN_MAXB && njobs_max >= 1 && njobs_max <= MAXT * TOPK &&
           moe_gu_can_exp8_type(gu_type);
}

void moe_gate_up(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* xq, float* gu, void* st,
                 const Q8S* sh_down, int sh_ffs, const float* sh_gu, float* sh_out, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy,
                 bool exp8) {
    if (exp8) {
        if (sh_down) throw std::runtime_error("moe_gate_up (exp8): cache/shared expert cannot share Q4_K launch");
        const int T = njobs_max / TOPK;
        const MoeW w = moe_make_w(A, sa);
        moe_exp8_validate(A.type, w, njobs_max, T, copy, gu_copy);
        cudaStream_t s = (cudaStream_t) st;
        const block_q8_1* x = (const block_q8_1*) xq;
        switch (A.type) {
            case T_Q4_K:    moe_exp8_launch_typed<T_Q4_K>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_IQ2_XXS: moe_part::exp8_iq2_xxs(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_IQ2_S:   moe_part::exp8_iq2_s(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_IQ3_XXS: moe_part::exp8_iq3_xxs(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_IQ3_S:   moe_part::exp8_iq3_s(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_IQ4_XS:  moe_part::exp8_iq4_xs(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_Q5_K:    moe_part::exp8_q5_k(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_Q6_K:    moe_part::exp8_q6_k(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            case T_Q8_0:    moe_part::exp8_q8_0(A, sa, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
            default: throw std::runtime_error("moe_gate_up (exp8): unhandled weight type");
        }
        ck_launch("moe_gate_up (exp8)");
        return;
    }
    if ((copy || gu_copy) && sh_down) throw std::runtime_error("moe_gate_up: cache copy cannot share Q4_K launch");
    if (!sh_down) {
        moe_mm(false, A, sa, jobs, njobs, njobs_max, xq, gu, st, 0, copy, gu_copy);
        return;
    }
    if (sh_ffs < 32 || sh_ffs > SH_MAXF || sh_ffs % 32) throw std::runtime_error("moe_gate_up: the shared expert's FF slice");
    ShexpDown sd;
    for (int k = 0; k < Q8S_SEGS; ++k) sd.w.q[k] = sh_down->q, sd.w.d[k] = sh_down->d, sd.w.out[k] = sh_out, sd.w.end[k] = N, sd.w.stride[k] = N;
    sd.rows = N, sd.ffs = sh_ffs, sd.gu = sh_gu;
    const MoeW w = moe_make_w(A, sa);
    const int T = njobs_max / TOPK;
    cudaStream_t s = (cudaStream_t) st;
    const block_q8_1* y = (const block_q8_1*) xq;
    switch (A.type) {
        case T_Q4_K: gu_q4k_launch(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;
        case T_Q5_K: moe_part::gu_sd_q5_k(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_Q6_K: moe_part::gu_sd_q6_k(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_Q5_1: moe_part::gu_sd_q5_1(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_Q5_0: moe_part::gu_sd_q5_0(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_IQ2_XXS: moe_part::gu_sd_iq2_xxs(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_Q4_0: moe_part::gu_sd_q4_0(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_Q8_0: moe_part::gu_sd_q8_0(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_IQ4_NL: moe_part::gu_sd_iq4_nl(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_IQ4_XS: moe_part::gu_sd_iq4_xs(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_IQ3_S: moe_part::gu_sd_iq3_s(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_IQ3_XXS: moe_part::gu_sd_iq3_xxs(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        case T_IQ2_S: moe_part::gu_sd_iq2_s(T, A, sa, jobs, njobs, njobs_max, y, gu, s, *sh_down, sh_ffs, sh_gu, sh_out); break;
        default: throw std::runtime_error("moe_gate_up: the shared expert rides in the launch of expert type " + std::to_string(A.type) + " only for the types moe_mm handles");
    }
    ck_launch("moe_gate_up (with the shared expert)");
}
namespace {
void moe_mm_big(bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, void* out,
                void* st) {
    const MoeW w = moe_make_w(A, sa);
    cudaStream_t s = (cudaStream_t) st;
    switch (A.type) {
        case T_Q4_K:
            if (down) moe_launch_big<T_Q4_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s);
            else {
                if (w.ncols != N || w.row_a != (size_t) N / 256 * 144) throw std::runtime_error("moe gate|up q4_K: row layout");
                k_moe_gu_q4k_big<<<dim3((w.nrows + Q4K_ROWS - 1) / Q4K_ROWS, njobs_cap), Q4K_THREADS, 0, s>>>(w, jobs, njobs,
                                                                                                         (const block_q8_1*) in, (float*) out);
            }
            break;
        case T_Q5_K: moe_part::big_q5_k(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q6_K: moe_part::big_q6_k(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q5_1: moe_part::big_q5_1(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q5_0: moe_part::big_q5_0(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ2_XXS: moe_part::big_iq2_xxs(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q4_0: moe_part::big_q4_0_q2_0(false, down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q2_0: moe_part::big_q4_0_q2_0(true, down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_Q8_0: moe_part::big_q8_0(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ4_NL: moe_part::big_iq4_nl(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ4_XS: moe_part::big_iq4_xs(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ3_S: moe_part::big_iq3_s(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ3_XXS: moe_part::big_iq3_xxs(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        case T_IQ2_S: moe_part::big_iq2_s(down, A, sa, jobs, njobs, njobs_cap, in, (float*) out, s); break;
        default: throw std::runtime_error("moe: expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch(down ? "moe_down (big jobs)" : "moe_gate_up (big jobs)");
}
}  // namespace

void moe_gate_up_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st) {
    moe_mm_big(false, A, sa, jobs, njobs, njobs_cap, xq, gu, st);
}
void moe_down_big(const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const float* gu, float* part, void* st) {
    moe_mm_big(true, A, sa, jobs, njobs, njobs_cap, gu, part, st);
}

void moe_gate_up_jobs(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_cap, const void* xq, float* gu, void* st) {
    moe_mm(false, A, sa, jobs, njobs, njobs_cap, xq, gu, st, MAXT);
}
bool moe_down_can_fuse_sh(int T, uint32_t down_type, bool hq_ready) {
    if (N >= 4096 || (!hq_ready && T < moe_pre_rows_env())) return false;
    switch (down_type) {
        case T_Q4_K:
        case T_Q5_K:
        case T_Q6_K:
        case T_Q4_0:
        case T_Q2_0:
        case T_Q5_0:
        case T_Q5_1:
        case T_Q8_0:
        case T_IQ4_NL:
            return true;
        default:
            return false;
    }
}
bool moe_down_ring_can(const Ring& r, int T, uint32_t down_type, int ffs, bool hq_ready) {
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
    static const int max_t = [] {
        const long long v = env_int("FNX_FUSE_MOE_RING_MAX_T", 8);
        if (v < 1 || v > MAXT) throw std::runtime_error("FNX_FUSE_MOE_RING_MAX_T: expected 1.." + std::to_string(MAXT));
        return (int) v;
    }();
    return moe_ring_mode() > 0 && r.peer && T >= 1 && T <= max_t && N == 2048 && ffs == 256 && moe_dn_warp_enabled() &&
           moe_down_can_fuse_sh(T, down_type, hq_ready);
#else
    (void) r; (void) T; (void) down_type; (void) ffs; (void) hq_ready;
    return false;
#endif
}
void moe_down(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* part, void* st,
              const Q8S* sh_down, int sh_ffs, const float* sh_gu, void* sh_hq, float* sh_out, bool hq_ready, const MoeRingPush* ring_push) {
    if (!sh_down) {
        moe_mm(true, A, sa, jobs, njobs, njobs_max, gu, part, st, 0, nullptr, nullptr, hq_ready);
        return;
    }
    if (N >= 4096 || sh_ffs < 32 || sh_ffs > SH_MAXF || sh_ffs % 32 || !sh_gu || !sh_hq || !sh_out)
        throw std::runtime_error("moe_down (shared expert): invalid shape or buffer");
    ShexpDownHq sd;
    for (int k = 0; k < Q8S_SEGS; ++k) sd.w.q[k] = sh_down->q, sd.w.d[k] = sh_down->d, sd.w.out[k] = sh_out, sd.w.end[k] = N, sd.w.stride[k] = N;
    sd.rows = N, sd.ffs = sh_ffs, sd.nqb = (N + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    sd.y = (const block_q8_1*) sh_hq;
    int8_t* tq;
    float* td;
    twin_of(sh_hq, sh_ffs, tq, td);
    sd.tq = tq, sd.td = td;
    const MoeW w = moe_make_w(A, sa);
    const int T = njobs_max / TOPK;
    cudaStream_t s = (cudaStream_t) st;
    static const bool fuse_sh_swiglu = env_flag("FNX_SH_FUSE_SWIGLU");
    const bool fuse_sh_gu = hq_ready && fuse_sh_swiglu;
    if (fuse_sh_gu) sd.gu = sh_gu;
    else if (hq_ready) swiglu_stacked_q8_1(sh_gu, sh_hq, sh_ffs, T, st);
    switch (A.type) {
        case T_Q4_K: moe_down_sh_launch<T_Q4_K>(w, jobs, njobs, njobs_max, gu, part, s, T, sd, sh_gu, (block_q8_1*) sh_hq, hq_ready, ring_push); break;
        case T_Q5_K: moe_part::down_sh_q5_k(A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        case T_Q6_K: moe_part::down_sh_q6_k(A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        case T_Q5_1: moe_part::down_sh_q5_1(A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        case T_Q5_0: moe_part::down_sh_q5_0(A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        case T_Q4_0: moe_part::down_sh_q4_0_q2_0(false, A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        case T_Q2_0: moe_part::down_sh_q4_0_q2_0(true, A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        case T_Q8_0: moe_part::down_sh_q8_0(A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        case T_IQ4_NL: moe_part::down_sh_iq4_nl(A, sa, jobs, njobs, njobs_max, gu, part, s, T, *sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu, hq_ready, ring_push); break;
        default: throw std::runtime_error("moe_down (shared expert): expert type " + std::to_string(A.type) + " not handled");
    }
    ck_launch("moe_down (with the shared expert)");
}
void swiglu_stacked_q8_1(const float* gu, void* hq, int ffs, int T, void* st) {
    int8_t* tq;
    float* td;
    twin_of(hq, ffs, tq, td);
    k_swiglu_stacked<<<dim3((ffs / 32 + 7) / 8, T), 256, 0, (cudaStream_t) st>>>(gu, (block_q8_1*) hq, ffs, tq, td);
    ck_launch("swiglu_stacked_q8_1");
}
#endif

#if FNX_KPART >= 9 && FNX_KPART <= 24
namespace {
inline MoeW moe_make_w(const DW& A, size_t sa) { return MoeW{(const char*) A.p, sa, A.row_bytes, A.n_out, A.n_in, A.ep}; }
inline ShexpDown moe_make_sd(const Q8S& sh_down, int sh_ffs, const float* sh_gu, float* sh_out) {
    ShexpDown sd;
    for (int k = 0; k < Q8S_SEGS; ++k) sd.w.q[k] = sh_down.q, sd.w.d[k] = sh_down.d, sd.w.out[k] = sh_out, sd.w.end[k] = N, sd.w.stride[k] = N;
    sd.rows = N, sd.ffs = sh_ffs, sd.gu = sh_gu;
    return sd;
}
inline ShexpDownHq moe_make_sd_hq(const Q8S& sh_down, int sh_ffs, const float* sh_gu, void* sh_hq, float* sh_out, bool fuse_sh_gu) {
    ShexpDownHq sd;
    for (int k = 0; k < Q8S_SEGS; ++k) sd.w.q[k] = sh_down.q, sd.w.d[k] = sh_down.d, sd.w.out[k] = sh_out, sd.w.end[k] = N, sd.w.stride[k] = N;
    sd.rows = N, sd.ffs = sh_ffs, sd.nqb = (N + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    sd.y = (const block_q8_1*) sh_hq;
    int8_t* tq;
    float* td;
    twin_of(sh_hq, sh_ffs, tq, td);
    sd.tq = tq, sd.td = td;
    if (fuse_sh_gu) sd.gu = sh_gu;
    return sd;
}
}  // namespace

namespace moe_part {
#define FNX_DEF_IQ_GU_BASE(name, TA) \
    void gu_base_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                        cudaStream_t s, int T, const CacheDownCopy* copy) { \
        moe_launch_iq_gu_base<TA>(moe_make_w(A, sa), jobs, njobs, njobs_max, in, out, s, T, copy); \
    }

#define FNX_DEF_IQ_REST(name, TA) \
    void gu_cache_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                         cudaStream_t s, int T, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy) { \
        moe_launch_iq_gu_cache<TA>(moe_make_w(A, sa), jobs, njobs, njobs_max, in, out, s, T, copy, gu_copy); \
    } \
    void down_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                     cudaStream_t s, int T, bool hq_ready) { \
        moe_launch_down<TA>(moe_make_w(A, sa), jobs, njobs, njobs_max, in, out, s, T, hq_ready); \
    } \
    void gu_sd_##name(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, \
                      cudaStream_t s, const Q8S& sh_down, int sh_ffs, const float* sh_gu, float* sh_out) { \
        gu_sd_launch<TA>(T, moe_make_w(A, sa), jobs, njobs, njobs_max, y, out, s, moe_make_sd(sh_down, sh_ffs, sh_gu, sh_out)); \
    } \
    void big_##name(bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out, \
                    cudaStream_t s) { \
        moe_launch_big<TA>(down, moe_make_w(A, sa), jobs, njobs, njobs_cap, in, out, s); \
    } \
    void exp8_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* x, \
                     cudaStream_t s, int T, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy) { \
        moe_exp8_launch_typed<TA>(moe_make_w(A, sa), jobs, njobs, njobs_max, x, s, T, copy, gu_copy); \
    }

#define FNX_DEF_STD_COMMON(name, TA) \
    void mm_##name(bool down, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out, \
                   cudaStream_t s, int T, bool hq_ready) { \
        moe_launch<TA>(down, moe_make_w(A, sa), jobs, njobs, njobs_max, in, out, s, T, nullptr, nullptr, hq_ready); \
    } \
    void gu_sd_##name(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, \
                      cudaStream_t s, const Q8S& sh_down, int sh_ffs, const float* sh_gu, float* sh_out) { \
        gu_sd_launch<TA>(T, moe_make_w(A, sa), jobs, njobs, njobs_max, y, out, s, moe_make_sd(sh_down, sh_ffs, sh_gu, sh_out)); \
    } \
    void big_##name(bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out, \
                    cudaStream_t s) { \
        moe_launch_big<TA>(down, moe_make_w(A, sa), jobs, njobs, njobs_cap, in, out, s); \
    }

#define FNX_DEF_STD_DOWN_SH(name, TA) \
    void down_sh_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* out, \
                        cudaStream_t s, int T, const Q8S& sh_down, int sh_ffs, const float* sh_gu, void* sh_hq, float* sh_out, \
                        bool fuse_sh_gu, bool hq_ready, const MoeRingPush* ring_push) { \
        moe_down_sh_launch<TA>(moe_make_w(A, sa), jobs, njobs, njobs_max, gu, out, s, T, \
                               moe_make_sd_hq(sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu), \
                               sh_gu, (block_q8_1*) sh_hq, hq_ready, ring_push); \
    }

#define FNX_DEF_STD_EXP8(name, TA) \
    void exp8_##name(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* x, \
                     cudaStream_t s, int T, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy) { \
        moe_exp8_launch_typed<TA>(moe_make_w(A, sa), jobs, njobs, njobs_max, x, s, T, copy, gu_copy); \
    }

#if FNX_KPART == 9
FNX_DEF_IQ_GU_BASE(iq2_xxs, T_IQ2_XXS)
#elif FNX_KPART == 10
FNX_DEF_IQ_REST(iq2_xxs, T_IQ2_XXS)
#elif FNX_KPART == 11
FNX_DEF_IQ_GU_BASE(iq2_s, T_IQ2_S)
#elif FNX_KPART == 12
FNX_DEF_IQ_REST(iq2_s, T_IQ2_S)
#elif FNX_KPART == 13
FNX_DEF_IQ_GU_BASE(iq3_xxs, T_IQ3_XXS)
#elif FNX_KPART == 14
FNX_DEF_IQ_REST(iq3_xxs, T_IQ3_XXS)
#elif FNX_KPART == 15
FNX_DEF_IQ_GU_BASE(iq3_s, T_IQ3_S)
#elif FNX_KPART == 16
FNX_DEF_IQ_REST(iq3_s, T_IQ3_S)
#elif FNX_KPART == 17
void mm_q4_0_q2_0(bool packed_q2, bool down, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max,
                  const void* in, float* out, cudaStream_t s, int T, bool hq_ready) {
    const MoeW w = moe_make_w(A, sa);
    if (packed_q2) moe_launch<T_Q4_0, true>(down, w, jobs, njobs, njobs_max, in, out, s, T, nullptr, nullptr, hq_ready);
    else moe_launch<T_Q4_0, false>(down, w, jobs, njobs, njobs_max, in, out, s, T, nullptr, nullptr, hq_ready);
}
void gu_sd_q4_0(int T, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                cudaStream_t s, const Q8S& sh_down, int sh_ffs, const float* sh_gu, float* sh_out) {
    gu_sd_launch<T_Q4_0>(T, moe_make_w(A, sa), jobs, njobs, njobs_max, y, out, s, moe_make_sd(sh_down, sh_ffs, sh_gu, sh_out));
}
void down_sh_q4_0_q2_0(bool packed_q2, const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_max, const float* gu,
                       float* out, cudaStream_t s, int T, const Q8S& sh_down, int sh_ffs, const float* sh_gu, void* sh_hq,
                       float* sh_out, bool fuse_sh_gu, bool hq_ready, const MoeRingPush* ring_push) {
    const MoeW w = moe_make_w(A, sa);
    const ShexpDownHq sd = moe_make_sd_hq(sh_down, sh_ffs, sh_gu, sh_hq, sh_out, fuse_sh_gu);
    if (packed_q2) moe_down_sh_launch<T_Q4_0, true>(w, jobs, njobs, njobs_max, gu, out, s, T, sd, sh_gu, (block_q8_1*) sh_hq, hq_ready, ring_push);
    else moe_down_sh_launch<T_Q4_0, false>(w, jobs, njobs, njobs_max, gu, out, s, T, sd, sh_gu, (block_q8_1*) sh_hq, hq_ready, ring_push);
}
void big_q4_0_q2_0(bool packed_q2, bool down, const DW& A, size_t sa, const BigJob* jobs, const int* njobs, int njobs_cap,
                   const void* in, float* out, cudaStream_t s) {
    const MoeW w = moe_make_w(A, sa);
    if (packed_q2) moe_launch_big<T_Q4_0, true>(down, w, jobs, njobs, njobs_cap, in, out, s);
    else moe_launch_big<T_Q4_0, false>(down, w, jobs, njobs, njobs_cap, in, out, s);
}
#elif FNX_KPART == 18
FNX_DEF_STD_COMMON(q5_k, T_Q5_K)
FNX_DEF_STD_DOWN_SH(q5_k, T_Q5_K)
FNX_DEF_STD_EXP8(q5_k, T_Q5_K)
#elif FNX_KPART == 19
FNX_DEF_STD_COMMON(q8_0, T_Q8_0)
FNX_DEF_STD_DOWN_SH(q8_0, T_Q8_0)
FNX_DEF_STD_EXP8(q8_0, T_Q8_0)
#elif FNX_KPART == 20
FNX_DEF_STD_COMMON(iq4_nl, T_IQ4_NL)
FNX_DEF_STD_DOWN_SH(iq4_nl, T_IQ4_NL)
#elif FNX_KPART == 21
FNX_DEF_STD_COMMON(q5_0, T_Q5_0)
FNX_DEF_STD_DOWN_SH(q5_0, T_Q5_0)
#elif FNX_KPART == 22
FNX_DEF_STD_COMMON(q5_1, T_Q5_1)
FNX_DEF_STD_DOWN_SH(q5_1, T_Q5_1)
#elif FNX_KPART == 23
FNX_DEF_STD_COMMON(q6_k, T_Q6_K)
FNX_DEF_STD_DOWN_SH(q6_k, T_Q6_K)
FNX_DEF_STD_EXP8(q6_k, T_Q6_K)
#elif FNX_KPART == 24
FNX_DEF_STD_COMMON(iq4_xs, T_IQ4_XS)
FNX_DEF_STD_EXP8(iq4_xs, T_IQ4_XS)
#endif

#undef FNX_DEF_IQ_GU_BASE
#undef FNX_DEF_IQ_REST
#undef FNX_DEF_STD_COMMON
#undef FNX_DEF_STD_DOWN_SH
#undef FNX_DEF_STD_EXP8
}  // namespace moe_part
#endif
}  // namespace fnx

namespace fnx {
#if FNX_KPART == 6
namespace {
template <int R, bool SPLIT, bool SEG, int TPB = Q8S_THREADS>
void q8s_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, int T, cudaStream_t s) {
    const dim3 grid((rows + TPB / 32 * R - 1) / (TPB / 32 * R));
#define FNX_Q8S(t) k_q8s<t, R, SPLIT, SEG, TPB><<<grid, TPB, 0, s>>>(g, rows, cols, y, tq, td)
    switch (T) {
        case 1: FNX_Q8S(1); break;
        case 2: FNX_Q8S(2); break;
        case 3: FNX_Q8S(3); break;
        case 4: FNX_Q8S(4); break;
        case 5: FNX_Q8S(5); break;
        case 6: FNX_Q8S(6); break;
        case 7: FNX_Q8S(7); break;
        case 8: FNX_Q8S(8); break;
        case 9: FNX_Q8S(9); break;
        case 10: FNX_Q8S(10); break;
        case 11: FNX_Q8S(11); break;
        case 12: FNX_Q8S(12); break;
        case 13: FNX_Q8S(13); break;
        case 14: FNX_Q8S(14); break;
        case 15: FNX_Q8S(15); break;
        case 16: FNX_Q8S(16); break;
        default: throw std::runtime_error("q8s_gemv: T out of range");
    }
#undef FNX_Q8S
}
template <int R, bool SEG, int TPB = Q8S_THREADS>
void q8s_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, int T, cudaStream_t s) {
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    if (tq) q8s_launch<R, true, SEG, TPB>(g, rows, cols, y, tq, td, T, s);
    else q8s_launch<R, false, SEG, TPB>(g, rows, cols, y, nullptr, nullptr, T, s);
}
template <bool SEG>
void q8s_run(const Q8Segs& g, int rows, int cols, const void* y, int T, void* st) {
    if (cols % 16) throw std::runtime_error("q8s_gemv: columns must be a multiple of 16");
    static const int row_group = [] {
        const long long n = env_int("FNX_Q8S_ROW_GROUP", 0);
        if (n != 0 && n != 1 && n != 2 && n != 4)
            throw std::runtime_error("FNX_Q8S_ROW_GROUP: expected 0, 1, 2 or 4");
        return (int) n;
    }();
    static const int head_row_group = [] {
        const long long n = env_int("FNX_Q8S_HEAD_ROW_GROUP", 0);
        if (n != 0 && n != 1 && n != 2 && n != 4)
            throw std::runtime_error("FNX_Q8S_HEAD_ROW_GROUP: expected 0, 1, 2 or 4");
        return (int) n;
    }();
    static const int small_row_group = [] {
        const long long n = env_int("FNX_Q8S_SMALL_RG", 0);
        if (n != 0 && n != 1 && n != 2 && n != 4)
            throw std::runtime_error("FNX_Q8S_SMALL_RG: expected 0, 1, 2 or 4");
        return (int) n;
    }();
    static const int small_tpb = [] {
        const long long n = env_int("FNX_Q8S_SMALL_TPB", 256);
        if (n != 64 && n != 128 && n != 256)
            throw std::runtime_error("FNX_Q8S_SMALL_TPB: expected 64, 128 or 256");
        return (int) n;
    }();
    static const int q8s_ks = [] {
        const long long n = env_int("FNX_Q8S_KSPLIT", 0);
        if (n != 0 && n != 2 && n != 4)
            throw std::runtime_error("FNX_Q8S_KSPLIT: expected 0, 2 or 4");
        return (int) n;
    }();
    static const int q8s_ks_small = [] {
        const long long n = env_int("FNX_Q8S_KSPLIT_SMALL", 0);
        if (n != 0 && n != 2 && n != 4)
            throw std::runtime_error("FNX_Q8S_KSPLIT_SMALL: expected 0, 2 or 4");
        return (int) n;
    }();
    const int eff_ks = (rows <= 5120 && q8s_ks_small > 0) ? q8s_ks_small : q8s_ks;
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    if (eff_ks > 0 && cols >= 2048 && (cols % (512 * eff_ks) == 0) && rows < 65536) {
        int8_t* tq = nullptr;
        float* td = nullptr;
        twin_of(yq, cols, tq, td);
        const int rpb = 8 / eff_ks;
        const dim3 grid((rows + rpb - 1) / rpb);
#define FNX_QKS(t) do { \
    if (eff_ks == 2) { if (tq) k_q8s_ks<t, 2, true, SEG><<<grid, 256, 0, s>>>(g, rows, cols, yq, tq, td); else k_q8s_ks<t, 2, false, SEG><<<grid, 256, 0, s>>>(g, rows, cols, yq, nullptr, nullptr); } \
    else { if (tq) k_q8s_ks<t, 4, true, SEG><<<grid, 256, 0, s>>>(g, rows, cols, yq, tq, td); else k_q8s_ks<t, 4, false, SEG><<<grid, 256, 0, s>>>(g, rows, cols, yq, nullptr, nullptr); } \
} while (0)
        switch (T) {
            case 1: FNX_QKS(1); break; case 2: FNX_QKS(2); break; case 3: FNX_QKS(3); break; case 4: FNX_QKS(4); break;
            case 5: FNX_QKS(5); break; case 6: FNX_QKS(6); break; case 7: FNX_QKS(7); break; case 8: FNX_QKS(8); break;
            case 9: FNX_QKS(9); break; case 10: FNX_QKS(10); break; case 11: FNX_QKS(11); break; case 12: FNX_QKS(12); break;
            case 13: FNX_QKS(13); break; case 14: FNX_QKS(14); break; case 15: FNX_QKS(15); break; case 16: FNX_QKS(16); break;
            default: throw std::runtime_error("q8s_gemv: T out of range");
        }
#undef FNX_QKS
        ck_launch("q8s_gemv ks");
        return;
    }
    // Optional large-matrix override; small projections retain their existing dispatch.
    const int rg = (rows >= 65536 && head_row_group) ? head_row_group : row_group;
    if (rows >= 8192 && rg) {
        if (rg == 1) q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
        else if (rg == 2) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
        ck_launch("q8s_gemv row group");
        return;
    }
    if (!SEG && rows >= 2048 && rows < 8192 && (small_row_group || small_tpb != 256)) {
        const int r_eff = small_row_group ? small_row_group : (rows >= 4096 ? 2 : 1);
        if (small_tpb == 64 && r_eff == 1) {
            q8s_launch<1, SEG, 64>(g, rows, cols, yq, T, s);
            ck_launch("q8s_gemv tpb64");
            return;
        }
        if (small_tpb == 128 && r_eff == 1) {
            q8s_launch<1, SEG, 128>(g, rows, cols, yq, T, s);
            ck_launch("q8s_gemv tpb128");
            return;
        }
        if (r_eff == 1) q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
        else if (r_eff == 2) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
        ck_launch("q8s_gemv small row group");
        return;
    }
    // rows per warp: four for big matrices (activation loads shared by more rows), one when that leaves few blocks. The
    // segmented variant only for its one use, q/k/v (8192 rows and more): fewer kernels to compile
    if constexpr (SEG) {
        if (rows < 8192 && attn_head_split()) {
            q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
            ck_launch("q8s head segments");
            return;
        }
        if (rows < 8192) throw std::runtime_error("q8s_gemv_segs: compiled for 8192 rows or more (q, k and v)");
        q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
    } else {
#if FNX_27B
        // up to 4 rows by the window (the 27B's windows, bin/s27_run S27_BENCH=1: 1 row 19.4 -> 18.3 ms, 4 rows
        // 24.5 -> 22.3), past that by the matrix (5 to 16 rows: choosing by the window was no faster)
        if (T <= 2) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else if (T <= 4) q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
        else if (rows >= 8192) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
#else
        if (rows >= 8192) q8s_launch<4, SEG>(g, rows, cols, yq, T, s);
#endif
        else if (rows >= 4096) q8s_launch<2, SEG>(g, rows, cols, yq, T, s);
        else q8s_launch<1, SEG>(g, rows, cols, yq, T, s);
    }
    ck_launch("q8s_gemv");
}
}  // namespace

void q8s_gemv(const Q8S& w, int rows, int cols, const void* y, float* out, int out_stride, int T, void* st) {
    Q8Segs g{};
    for (int s = 0; s < Q8S_SEGS; ++s) g.q[s] = w.q, g.d[s] = w.d, g.out[s] = out, g.end[s] = rows, g.stride[s] = out_stride;
    q8s_run<false>(g, rows, cols, y, T, st);
}

void q8s_gemv_segs(const Q8S* w, const int* rows, float* const* out, const int* out_stride, int n, int cols, const void* y, int T,
                   void* st) {
    if (n < 1 || n > Q8S_SEGS) throw std::runtime_error("q8s_gemv_segs: 1.." + std::to_string(Q8S_SEGS) + " matrices");
    Q8Segs g{};
    int end = 0;
    for (int s = 0; s < Q8S_SEGS; ++s) {
        const int k = std::min(s, n - 1);   // past n: the last segment again (no row reaches it)
        if (s < n) end += rows[s];
        g.q[s] = w[k].q, g.d[s] = w[k].d, g.out[s] = out[k], g.end[s] = end, g.stride[s] = out_stride[k];
    }
    q8s_run<true>(g, end, cols, y, T, st);
}

#endif
#if FNX_KPART == 7
namespace {
template <int R, bool SPLIT, int TPB = Q8S_THREADS>
void q8s_ab_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const int8_t* tq, const float* td, const float* W,
                   const float* x, float* yf, int rf, int T, cudaStream_t s) {
    const dim3 grid(rf + (rows + TPB / 32 * R - 1) / (TPB / 32 * R));
#define FNX_QA(t) k_q8s_ab<t, R, SPLIT, TPB><<<grid, TPB, 0, s>>>(g, rows, cols, y, tq, td, W, x, yf, rf)
    switch (T) {
        case 1: FNX_QA(1); break;
        case 2: FNX_QA(2); break;
        case 3: FNX_QA(3); break;
        case 4: FNX_QA(4); break;
        case 5: FNX_QA(5); break;
        case 6: FNX_QA(6); break;
        case 7: FNX_QA(7); break;
        case 8: FNX_QA(8); break;
        case 9: FNX_QA(9); break;
        case 10: FNX_QA(10); break;
        case 11: FNX_QA(11); break;
        case 12: FNX_QA(12); break;
        case 13: FNX_QA(13); break;
        case 14: FNX_QA(14); break;
        case 15: FNX_QA(15); break;
        case 16: FNX_QA(16); break;
        default: throw std::runtime_error("q8s_gemv_f32: T out of range");
    }
#undef FNX_QA
}
template <int R, int TPB = Q8S_THREADS>
void q8s_ab_launch(const Q8Segs& g, int rows, int cols, const block_q8_1* y, const float* W, const float* x, float* yf, int rf, int T,
                   cudaStream_t s) {
    int8_t* tq;
    float* td;
    twin_of(y, cols, tq, td);
    if (tq) q8s_ab_launch<R, true, TPB>(g, rows, cols, y, tq, td, W, x, yf, rf, T, s);
    else q8s_ab_launch<R, false, TPB>(g, rows, cols, y, nullptr, nullptr, W, x, yf, rf, T, s);
}
}  // namespace

void q8s_gemv_f32(const Q8S& w, int rows, int cols, const void* y, float* out, const float* W, const float* x, float* yf, int rf, int T,
                  void* st) {
    if (cols % 16) throw std::runtime_error("q8s_gemv_f32: columns must be a multiple of 16");
    if (rf < 1 || rf > 160) throw std::runtime_error("q8s_gemv_f32: the f32 matrix takes 1..160 rows (a block a row)");
    Q8Segs g{};
    for (int s = 0; s < Q8S_SEGS; ++s) g.q[s] = w.q, g.d[s] = w.d, g.out[s] = out, g.end[s] = rows, g.stride[s] = rows;
    const block_q8_1* yq = (const block_q8_1*) y;
    cudaStream_t s = (cudaStream_t) st;
    // compiled for its one use, qkvz, as q8s_gemv alone would run them: 4096 to 8191 rows two a warp; the 27B's 8192
    // and more (on two cards) four
#if FNX_27B
    if (rows < 4096) throw std::runtime_error("q8s_gemv_f32: compiled for 4096 rows or more (qkvz)");
    if (rows >= 8192) q8s_ab_launch<4>(g, rows, cols, yq, W, x, yf, rf, T, s);
    else q8s_ab_launch<2>(g, rows, cols, yq, W, x, yf, rf, T, s);
#else
    static const int ab_rg = [] {
        const long long n = env_int("FNX_Q8S_AB_RG", 2);
        if (n != 1 && n != 2 && n != 4)
            throw std::runtime_error("FNX_Q8S_AB_RG: expected 1, 2 or 4");
        return (int) n;
    }();
    static const int ab_tpb = [] {
        const long long n = env_int("FNX_Q8S_AB_TPB", 256);
        if (n != 128 && n != 256)
            throw std::runtime_error("FNX_Q8S_AB_TPB: expected 128 or 256");
        return (int) n;
    }();
    static const int ab_ks = [] {
        const long long n = env_int("FNX_Q8S_KSPLIT", 0);
        if (n != 0 && n != 2 && n != 4)
            throw std::runtime_error("FNX_Q8S_KSPLIT: expected 0, 2 or 4");
        return (int) n;
    }();
    if (rows < 4096 || (rows >= 8192 && env_int("FNX_Q8S_ROW_GROUP", 0) != 2))
        throw std::runtime_error("q8s_gemv_f32: requires rows >= 4096 and FNX_Q8S_ROW_GROUP=2 for rows >= 8192");
    if (ab_ks > 0 && cols >= 2048 && (cols % (512 * ab_ks) == 0)) {
        int8_t* tq = nullptr;
        float* td = nullptr;
        twin_of(yq, cols, tq, td);
        const int rpb = 8 / ab_ks;
        const dim3 grid(rf + (rows + rpb - 1) / rpb);
#define FNX_QAKS(t) do { \
    if (ab_ks == 2) { if (tq) k_q8s_ab_ks<t, 2, true><<<grid, 256, 0, s>>>(g, rows, cols, yq, tq, td, W, x, yf, rf); else k_q8s_ab_ks<t, 2, false><<<grid, 256, 0, s>>>(g, rows, cols, yq, nullptr, nullptr, W, x, yf, rf); } \
    else { if (tq) k_q8s_ab_ks<t, 4, true><<<grid, 256, 0, s>>>(g, rows, cols, yq, tq, td, W, x, yf, rf); else k_q8s_ab_ks<t, 4, false><<<grid, 256, 0, s>>>(g, rows, cols, yq, nullptr, nullptr, W, x, yf, rf); } \
} while (0)
        switch (T) {
            case 1: FNX_QAKS(1); break; case 2: FNX_QAKS(2); break; case 3: FNX_QAKS(3); break; case 4: FNX_QAKS(4); break;
            case 5: FNX_QAKS(5); break; case 6: FNX_QAKS(6); break; case 7: FNX_QAKS(7); break; case 8: FNX_QAKS(8); break;
            case 9: FNX_QAKS(9); break; case 10: FNX_QAKS(10); break; case 11: FNX_QAKS(11); break; case 12: FNX_QAKS(12); break;
            case 13: FNX_QAKS(13); break; case 14: FNX_QAKS(14); break; case 15: FNX_QAKS(15); break; case 16: FNX_QAKS(16); break;
            default: throw std::runtime_error("q8s_gemv_f32: T out of range");
        }
#undef FNX_QAKS
        ck_launch("q8s_gemv_f32 ks");
        return;
    }
    if (ab_rg == 1 && ab_tpb == 128) q8s_ab_launch<1, 128>(g, rows, cols, yq, W, x, yf, rf, T, s);
    else if (ab_rg == 4) q8s_ab_launch<4>(g, rows, cols, yq, W, x, yf, rf, T, s);
    else if (ab_rg == 1) q8s_ab_launch<1>(g, rows, cols, yq, W, x, yf, rf, T, s);
    else q8s_ab_launch<2>(g, rows, cols, yq, W, x, yf, rf, T, s);
#endif
    ck_launch("q8s_gemv_f32");
}
#endif
}  // namespace fnx

#if FNX_KPART == 0
namespace fnx {
namespace {
// one load per 32-byte sector (L2 fills sectors, not whole lines)
__global__ void k_l2_prefetch(const char* p, size_t sectors, unsigned* sink) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < sectors; i += (size_t) gridDim.x * blockDim.x) {
        unsigned v;
#if FNX_HIP
        v = __ldcg(reinterpret_cast<const unsigned*>(p + i * 32));
#else
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + i * 32));
#endif
        acc ^= v;
    }
    if (acc == 0x9e3779b9u) *sink = acc;   // keeps the loads; never true in practice
}
}  // namespace
void l2_prefetch(const void* p, size_t bytes, void* st) {
    const size_t sectors = (bytes + 31) / 32;
    static unsigned* sink = nullptr;
    if (!sink && cudaMalloc(&sink, 4) != cudaSuccess) throw std::runtime_error("l2_prefetch: sink");
    k_l2_prefetch<<<(unsigned) std::min<size_t>(160, (sectors + 255) / 256), 256, 0, (cudaStream_t) st>>>((const char*) p, sectors, sink);
    ck_launch("l2_prefetch");
}
}  // namespace fnx

namespace fnx {
namespace {
// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w, a block per row
__global__ void k_rms_norm_rows(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(s, sh) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t) blockIdx.x * n + i] = xr[i] * r * w[i];
}
// R[t][c][i] = h[t][c][i] + e[t][i]
__global__ void k_add_streams(const float* h, const float* e, float* R) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= D) return;
    R[(size_t) t * D + j] = h[(size_t) t * D + j] + e[(size_t) t * N + j % N];
}
__global__ void __launch_bounds__(256) k_rms_norm_quantize_q8_1(const float* __restrict__ x, const float* __restrict__ w,
                                                                 block_q8_1* __restrict__ q8, int n, float eps,
                                                                 int8_t* __restrict__ tq, float* __restrict__ td) {
    __shared__ float sh[32];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t) row * n;
    float s = 0.f;
    for (int i = tid; i < n; i += 256) s += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(s, sh) / (float) n + eps);
    const int nb = n / 32;
    for (int b = warp; b < nb; b += 8) {
        const float xi = xr[b * 32 + lane] * r * w[b * 32 + lane];
        const float amax = wmax(fabsf(xi)), sum = wsum(xi);
        const float d = amax / 127.0f;
        const size_t b_idx = (size_t) row * nb + b;
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q8[b_idx].qs[lane] = qv;
        if (lane == 0) q8[b_idx].ds = make_half2(__float2half(d), __float2half(sum));
        if (tq) {
            tq[b_idx * 32 + lane] = qv;
            if (lane == 0) td[b_idx] = __half2float(__float2half(d));
        }
    }
}
}  // namespace

void rms_norm_rows(const float* x, const float* w, float* y, int rows, int n, float eps, void* st) {
    k_rms_norm_rows<<<rows, 1024, 0, (cudaStream_t) st>>>(x, w, y, n, eps);
    ck_launch("rms_norm_rows");
}
void rms_norm_quantize_q8_1(const float* x, const float* w, void* q, int rows, int n, int twin_n, float eps, void* st) {
    int8_t* tq = nullptr;
    float* td = nullptr;
    twin_of(q, twin_n, tq, td);
    k_rms_norm_quantize_q8_1<<<rows, 256, 0, (cudaStream_t) st>>>(x, w, (block_q8_1*) q, n, eps, tq, td);
    ck_launch("rms_norm_quantize_q8_1");
}
void add_streams(const float* h, const float* e, float* R, int T, void* st) {
    k_add_streams<<<dim3((D + 255) / 256, T), 256, 0, (cudaStream_t) st>>>(h, e, R);
    ck_launch("add_streams");
}
}  // namespace fnx
#endif
