// gemm_ampere_i8.cuh - Clean-room MIT Ampere (sm_86) cuBLASLt INT8 (CUBLAS_COMPUTE_32I) &
// FP16-accum (CUBLAS_COMPUTE_16F) dense prefill acceleration for Strata split engine.
// Strictly guarded by !FNX_HIP && defined(__CUDACC__) && !defined(__HIPCC__), opt-in via FNX_PF_SM86_I8_TC=1.
#pragma once

#if !FNX_HIP && defined(__CUDACC__) && !defined(__HIPCC__)

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cuda_sm86_opt.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace fnx::ampere_i8 {

enum class DenseMode : int {
    Off = 0,
    Int8 = 1,
    F16Acc = 2,
};

inline DenseMode parse_dense_mode() {
    static const DenseMode m = []() -> DenseMode {
        const char* v = std::getenv("FNX_PF_SM86_I8_TC");
        if (!v || !v[0] || std::strcmp(v, "0") == 0) return DenseMode::Off;
        if (std::strcmp(v, "f16acc") == 0 || std::strcmp(v, "16f") == 0) return DenseMode::F16Acc;
        return DenseMode::Int8;
    }();
    return m;
}

inline bool enabled_for_device(int dev) {
    if (parse_dense_mode() == DenseMode::Off) return false;
    return sm86_is_sm86_dev(dev);
}

inline int k_group_size() {
    static const int kg = [] {
        const char* v = std::getenv("FNX_PF_SM86_I8_KGRP");
        if (!v || !v[0]) return 0;
        const int x = std::atoi(v);
        return (x >= 256 && (x & 255) == 0) ? x : 0;
    }();
    return kg;
}

inline int min_t_threshold() {
    static const int mt = [] {
        const char* v = std::getenv("FNX_PF_SM86_I8_MIN_T");
        return (v && v[0]) ? std::max(16, std::atoi(v)) : 64;
    }();
    return mt;
}

__device__ __forceinline__ int8_t quant_s8(float v, float inv) {
    const int q = __float2int_rn(v * inv);
    return static_cast<int8_t>(max(-127, min(127, q)));
}

__device__ __forceinline__ uint32_t pack4_s8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (uint32_t) (uint8_t) a | ((uint32_t) (uint8_t) b << 8) |
           ((uint32_t) (uint8_t) c << 16) | ((uint32_t) (uint8_t) d << 24);
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256)
quant_rows_16_to_i8_kernel(const uint16_t* __restrict__ src, int rows, int rows_pad, int K, int k_off, int k_ld,
                           int8_t* __restrict__ dst_i8, float* __restrict__ dst_scale) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (r >= rows_pad) return;

    int8_t* out_row = dst_i8 + (size_t) r * (size_t) K;
    if (r >= rows) {
        for (int c = tid * 8; c < K; c += 256 * 8) {
            *reinterpret_cast<uint2*>(out_row + c) = make_uint2(0u, 0u);
        }
        if (tid == 0) dst_scale[r] = 0.0f;
        return;
    }

    const uint16_t* in_row = src + (size_t) r * (size_t) k_ld + (size_t) k_off;
    float amax = 0.0f;

    for (int c = tid * 8; c < K; c += 256 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(in_row + c));
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (IS_BF16) {
                const float v0 = __uint_as_float((w[i] & 0xFFFFu) << 16);
                const float v1 = __uint_as_float(w[i] & 0xFFFF0000u);
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            } else {
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
                amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_max[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_max[0] = v;
    }
    __syncthreads();
    const float row_amax = s_max[0];
    const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f && isfinite(row_amax)) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) dst_scale[r] = scale;

    for (int c = tid * 8; c < K; c += 256 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(in_row + c));
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (IS_BF16) {
                v[2 * i + 0] = __uint_as_float((w[i] & 0xFFFFu) << 16);
                v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
            } else {
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
                v[2 * i + 0] = f2.x;
                v[2 * i + 1] = f2.y;
            }
        }
        const uint32_t p0 = pack4_s8(quant_s8(v[0], inv), quant_s8(v[1], inv), quant_s8(v[2], inv), quant_s8(v[3], inv));
        const uint32_t p1 = pack4_s8(quant_s8(v[4], inv), quant_s8(v[5], inv), quant_s8(v[6], inv), quant_s8(v[7], inv));
        *reinterpret_cast<uint2*>(out_row + c) = make_uint2(p0, p1);
    }
}

__global__ void __launch_bounds__(256)
dequant_q8_0_rows_to_i8_kernel(const uint8_t* __restrict__ w_blocks, int rows, int K, int k_off, int k_ld,
                               int8_t* __restrict__ dst_i8, float* __restrict__ dst_scale) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (r >= rows) return;

    const int nb_ld = k_ld >> 5;
    const int nb_off = k_off >> 5;
    const int nb = K >> 5;
    const uint8_t* row_ptr = w_blocks + ((size_t) r * (size_t) nb_ld + (size_t) nb_off) * 34u;
    int8_t* out_row = dst_i8 + (size_t) r * (size_t) K;

    const int blk_in_cta = tid >> 2;
    const int sub = tid & 3;
    float amax = 0.0f;
    for (int b = blk_in_cta; b < nb; b += 64) {
        const uint8_t* blk = row_ptr + (size_t) b * 34u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float d = fabsf(__half2float(__ushort_as_half(dh)));
        const uint8_t* qp = blk + 2 + sub * 8;
        const uint32_t q0 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp)) |
                            ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 2)) << 16);
        const uint32_t q1 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 4)) |
                            ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 6)) << 16);
        int qmax = 0;
        qmax = max(qmax, abs((int) (int8_t) (q0 & 0xFFu)));
        qmax = max(qmax, abs((int) (int8_t) ((q0 >> 8) & 0xFFu)));
        qmax = max(qmax, abs((int) (int8_t) ((q0 >> 16) & 0xFFu)));
        qmax = max(qmax, abs((int) (int8_t) ((q0 >> 24) & 0xFFu)));
        qmax = max(qmax, abs((int) (int8_t) (q1 & 0xFFu)));
        qmax = max(qmax, abs((int) (int8_t) ((q1 >> 8) & 0xFFu)));
        qmax = max(qmax, abs((int) (int8_t) ((q1 >> 16) & 0xFFu)));
        qmax = max(qmax, abs((int) (int8_t) ((q1 >> 24) & 0xFFu)));
        amax = fmaxf(amax, d * (float) qmax);
    }

    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_max[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_max[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_max[0] = v;
    }
    __syncthreads();
    const float row_amax = s_max[0];
    const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f && isfinite(row_amax)) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) dst_scale[r] = scale;

    for (int b = blk_in_cta; b < nb; b += 64) {
        const uint8_t* blk = row_ptr + (size_t) b * 34u;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
        const float di = __half2float(__ushort_as_half(dh)) * inv;
        const uint8_t* qp = blk + 2 + sub * 8;
        const uint32_t q0 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp)) |
                            ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 2)) << 16);
        const uint32_t q1 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 4)) |
                            ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 6)) << 16);
        const uint32_t p0 = pack4_s8(
            quant_s8((float) (int8_t) (q0 & 0xFFu), di),
            quant_s8((float) (int8_t) ((q0 >> 8) & 0xFFu), di),
            quant_s8((float) (int8_t) ((q0 >> 16) & 0xFFu), di),
            quant_s8((float) (int8_t) ((q0 >> 24) & 0xFFu), di));
        const uint32_t p1 = pack4_s8(
            quant_s8((float) (int8_t) (q1 & 0xFFu), di),
            quant_s8((float) (int8_t) ((q1 >> 8) & 0xFFu), di),
            quant_s8((float) (int8_t) ((q1 >> 16) & 0xFFu), di),
            quant_s8((float) (int8_t) ((q1 >> 24) & 0xFFu), di));
        *reinterpret_cast<uint2*>(out_row + (size_t) b * 32u + (size_t) sub * 8u) = make_uint2(p0, p1);
    }
}

__global__ void __launch_bounds__(256)
epilogue_i32_to_f32_kernel(const int32_t* __restrict__ src_i32, int lds,
                           const float* __restrict__ x_scale, const float* __restrict__ w_scale,
                           float* __restrict__ dst_f32, int ldy, int rows, int N, float beta) {
    const int col4 = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int col = col4 * 4;
    const int r = (int) blockIdx.y;
    if (r >= rows || col >= N) return;

    const float sx = x_scale[r];
    if (col + 3 < N && ((lds & 3) == 0) && ((ldy & 3) == 0)) {
        const int4 iv = *reinterpret_cast<const int4*>(src_i32 + (size_t) r * (size_t) lds + (size_t) col);
        const float4 sw = *reinterpret_cast<const float4*>(w_scale + col);
        float4 out;
        out.x = (float) iv.x * (sx * sw.x);
        out.y = (float) iv.y * (sx * sw.y);
        out.z = (float) iv.z * (sx * sw.z);
        out.w = (float) iv.w * (sx * sw.w);
        float* dp = dst_f32 + (size_t) r * (size_t) ldy + (size_t) col;
        if (beta != 0.0f) {
            const float4 prev = *reinterpret_cast<const float4*>(dp);
            out.x = fmaf(beta, prev.x, out.x);
            out.y = fmaf(beta, prev.y, out.y);
            out.z = fmaf(beta, prev.z, out.z);
            out.w = fmaf(beta, prev.w, out.w);
        }
        *reinterpret_cast<float4*>(dp) = out;
    } else {
        for (int j = 0; j < 4 && col + j < N; ++j) {
            const int c = col + j;
            const float v = (float) src_i32[(size_t) r * (size_t) lds + (size_t) c] * (sx * w_scale[c]);
            float* dp = dst_f32 + (size_t) r * (size_t) ldy + (size_t) c;
            *dp = (beta == 0.0f) ? v : fmaf(beta, *dp, v);
        }
    }
}

struct ShapeKey {
    int m, n, k, ldc;
    bool operator==(const ShapeKey& o) const { return m == o.m && n == o.n && k == o.k && ldc == o.ldc; }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& s) const {
        size_t h = (size_t) s.m * 2654435761u;
        h ^= (size_t) s.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t) s.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t) s.ldc * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedAlgo {
    bool ok = false;
    cublasLtMatmulAlgo_t algo{};
};

struct State {
    cublasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    bool own_ws = false;
    bool failed = false;

    int8_t* x_i8 = nullptr;
    size_t x_i8_cap = 0;
    float* x_sc = nullptr;
    size_t x_sc_cap = 0;

    int8_t* w_i8 = nullptr;
    size_t w_i8_cap = 0;
    float* w_sc = nullptr;
    size_t w_sc_cap = 0;

    void* y_tmp = nullptr;
    size_t y_tmp_cap = 0;

    const uint16_t* cached_x_ptr = nullptr;
    bool cached_x_is_bf16 = false;
    int64_t cached_x_T = 0;
    int64_t cached_x_K = 0;
    int64_t cached_x_k_off = 0;
    int64_t cached_x_k_ld = 0;
    uint64_t cached_x_epoch = 0;
    cudaStream_t cached_x_stream = nullptr;

    std::unordered_map<ShapeKey, CachedAlgo, ShapeKeyHash> algos;

    ~State() {
        if (x_i8) cudaFree(x_i8);
        if (x_sc) cudaFree(x_sc);
        if (w_i8) cudaFree(w_i8);
        if (w_sc) cudaFree(w_sc);
        if (y_tmp) cudaFree(y_tmp);
        if (own_ws && ws) cudaFree(ws);
        if (lt) cublasLtDestroy(lt);
    }

    void invalidate_x() {
        cached_x_ptr = nullptr;
        cached_x_T = 0;
        cached_x_K = 0;
    }

    template <typename T>
    static bool grow_buf(T*& p, size_t& cap_bytes, size_t need_bytes, cudaStream_t s) {
        if (need_bytes <= cap_bytes && p != nullptr) return true;
        if (p != nullptr) {
            (void) cudaStreamSynchronize(s);
            cudaFree(p);
            p = nullptr;
            cap_bytes = 0;
        }
        const size_t alloc = (need_bytes + 65535u) & ~(size_t) 65535u;
        if (cudaMalloc(reinterpret_cast<void**>(&p), alloc) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cap_bytes = alloc;
        return true;
    }

    bool init(void* workspace, size_t workspace_bytes) {
        if (lt != nullptr) return !failed;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
            failed = true;
            return false;
        }
        ws = workspace;
        ws_bytes = workspace_bytes;
        if (ws == nullptr || ws_bytes < (4u << 20)) {
            const size_t want = 16u << 20;
            if (cudaMalloc(&ws, want) == cudaSuccess) {
                ws_bytes = want;
                own_ws = true;
            } else {
                (void) cudaGetLastError();
                ws = workspace;
                ws_bytes = workspace_bytes;
            }
        }
        return true;
    }

    bool matmul_i8(const int8_t* dW, const int8_t* dX, int32_t* dY, int M, int N_tok, int K, int ldc, cudaStream_t s) {
        if (failed || lt == nullptr) return false;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasStatus_t st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        if (st != CUBLAS_STATUS_SUCCESS) return false;

        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lA, CUDA_R_8I, K, M, K);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lB, CUDA_R_8I, K, N_tok, K);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lC, CUDA_R_32I, M, N_tok, ldc);

        bool ok = false;
        if (st == CUBLAS_STATUS_SUCCESS) {
            const ShapeKey key{M, N_tok, K, ldc};
            auto it = algos.find(key);
            if (it == algos.end()) {
                CachedAlgo ca{};
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                         sizeof(ws_bytes));
                    cublasLtMatmulHeuristicResult_t hr{};
                    int nres = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &hr, &nres) ==
                            CUBLAS_STATUS_SUCCESS &&
                        nres > 0) {
                        ca.ok = true;
                        ca.algo = hr.algo;
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
                it = algos.emplace(key, ca).first;
            }
            if (it->second.ok) {
                const int32_t alpha = 1, beta = 0;
                const cublasStatus_t ms = cublasLtMatmul(lt, desc, &alpha, dW, lA, dX, lB, &beta, dY, lC, dY, lC,
                                                         &it->second.algo, ws, ws_bytes, s);
                ok = (ms == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (lC) cublasLtMatrixLayoutDestroy(lC);
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (lA) cublasLtMatrixLayoutDestroy(lA);
        if (desc) cublasLtMatmulDescDestroy(desc);
        return ok;
    }

    bool launch_gemm_and_epilogue(const int8_t* x_q, const float* x_s, float* Y,
                                  int64_t rows, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s) {
        const dim3 ep_blk(256);
        const unsigned ep_gx = (unsigned) (((N + 3) / 4 + 255) / 256);

        if (beta == 0.0f && ldy == N && (N & 3) == 0) {
            const int64_t rows_main = rows & ~15LL;
            const int64_t rows_rem = rows - rows_main;
            if (rows_main > 0) {
                int32_t* y_i32 = reinterpret_cast<int32_t*>(Y);
                if (!matmul_i8(w_i8, x_q, y_i32, (int) N, (int) rows_main, (int) K, (int) N, s)) return false;
                epilogue_i32_to_f32_kernel<<<dim3(ep_gx, (unsigned) rows_main), ep_blk, 0, s>>>(
                    y_i32, (int) N, x_s, w_sc, Y, (int) ldy, (int) rows_main, (int) N, 0.0f);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            if (rows_rem > 0) {
                const size_t tail_bytes = (size_t) 16 * (size_t) N * sizeof(int32_t);
                if (!grow_buf(y_tmp, y_tmp_cap, tail_bytes, s)) return false;
                int32_t* ty = static_cast<int32_t*>(y_tmp);
                if (!matmul_i8(w_i8, x_q + rows_main * K, ty, (int) N, 16, (int) K, (int) N, s)) return false;
                epilogue_i32_to_f32_kernel<<<dim3(ep_gx, (unsigned) rows_rem), ep_blk, 0, s>>>(
                    ty, (int) N, x_s + rows_main, w_sc, Y + rows_main * ldy, (int) ldy, (int) rows_rem, (int) N, 0.0f);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            return true;
        }

        constexpr size_t kMaxYBytes = 32ull << 20;
        int64_t y_slice = (int64_t) (kMaxYBytes / ((size_t) N * sizeof(int32_t))) & ~15LL;
        if (y_slice < 16) y_slice = 16;
        if (!grow_buf(y_tmp, y_tmp_cap, (size_t) y_slice * (size_t) N * sizeof(int32_t), s)) return false;
        int32_t* ty = static_cast<int32_t*>(y_tmp);
        for (int64_t r0 = 0; r0 < rows; r0 += y_slice) {
            const int64_t n = std::min<int64_t>(y_slice, rows - r0);
            const int64_t n_pad = (n + 15) & ~15LL;
            if (!matmul_i8(w_i8, x_q + r0 * K, ty, (int) N, (int) n_pad, (int) K, (int) N, s)) return false;
            epilogue_i32_to_f32_kernel<<<dim3(ep_gx, (unsigned) n), ep_blk, 0, s>>>(
                ty, (int) N, x_s + r0, w_sc, Y + r0 * ldy, (int) ldy, (int) n, (int) N, beta);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        return true;
    }

    bool run_i8_slice(const uint16_t* X, bool x_is_bf16, uint64_t x_epoch,
                      const void* w_q8_0, const uint16_t* w_16, bool w_is_bf16,
                      float* Y, int64_t T, int64_t N, int64_t K_tot, int64_t k_off, int64_t k_len,
                      int64_t ldy, float beta, cudaStream_t s) {
        if ((k_len & 15) != 0 || (N & 15) != 0) return false;
        if ((((uintptr_t) X & 15u) != 0)) return false;
        if (w_16 != nullptr && (((uintptr_t) w_16 & 15u) != 0)) return false;

        if (!grow_buf(w_i8, w_i8_cap, (size_t) N * (size_t) k_len, s) ||
            !grow_buf(w_sc, w_sc_cap, (size_t) N * sizeof(float), s)) {
            return false;
        }
        if (w_q8_0 != nullptr) {
            dequant_q8_0_rows_to_i8_kernel<<<(unsigned) N, 256, 0, s>>>(
                static_cast<const uint8_t*>(w_q8_0), (int) N, (int) k_len, (int) k_off, (int) K_tot, w_i8, w_sc);
        } else if (w_is_bf16) {
            quant_rows_16_to_i8_kernel<true><<<(unsigned) N, 256, 0, s>>>(
                w_16, (int) N, (int) N, (int) k_len, (int) k_off, (int) K_tot, w_i8, w_sc);
        } else {
            quant_rows_16_to_i8_kernel<false><<<(unsigned) N, 256, 0, s>>>(
                w_16, (int) N, (int) N, (int) k_len, (int) k_off, (int) K_tot, w_i8, w_sc);
        }
        if (cudaGetLastError() != cudaSuccess) return false;

        constexpr size_t kMaxXBytes = 64ull << 20;
        const int64_t T_pad_all = (T + 15) & ~15LL;
        const bool can_cache_x = ((size_t) T_pad_all * (size_t) k_len <= kMaxXBytes);

        if (can_cache_x) {
            const bool hit = (cached_x_ptr == X && cached_x_is_bf16 == x_is_bf16 &&
                              cached_x_T == T && cached_x_K == k_len && cached_x_k_off == k_off &&
                              cached_x_k_ld == K_tot && cached_x_epoch == x_epoch && cached_x_stream == s);
            if (!hit) {
                if (!grow_buf(x_i8, x_i8_cap, (size_t) T_pad_all * (size_t) k_len, s) ||
                    !grow_buf(x_sc, x_sc_cap, (size_t) T_pad_all * sizeof(float), s)) {
                    return false;
                }
                if (x_is_bf16) {
                    quant_rows_16_to_i8_kernel<true><<<(unsigned) T_pad_all, 256, 0, s>>>(
                        X, (int) T, (int) T_pad_all, (int) k_len, (int) k_off, (int) K_tot, x_i8, x_sc);
                } else {
                    quant_rows_16_to_i8_kernel<false><<<(unsigned) T_pad_all, 256, 0, s>>>(
                        X, (int) T, (int) T_pad_all, (int) k_len, (int) k_off, (int) K_tot, x_i8, x_sc);
                }
                if (cudaGetLastError() != cudaSuccess) return false;
                cached_x_ptr = X;
                cached_x_is_bf16 = x_is_bf16;
                cached_x_T = T;
                cached_x_K = k_len;
                cached_x_k_off = k_off;
                cached_x_k_ld = K_tot;
                cached_x_epoch = x_epoch;
                cached_x_stream = s;
            }
            return launch_gemm_and_epilogue(x_i8, x_sc, Y, T, N, k_len, ldy, beta, s);
        }

        invalidate_x();
        int64_t t_slice = (int64_t) (kMaxXBytes / (size_t) k_len) & ~15LL;
        if (t_slice < 16) t_slice = 16;
        if (t_slice > T_pad_all) t_slice = T_pad_all;
        if (!grow_buf(x_i8, x_i8_cap, (size_t) t_slice * (size_t) k_len, s) ||
            !grow_buf(x_sc, x_sc_cap, (size_t) t_slice * sizeof(float), s)) {
            return false;
        }
        for (int64_t t0 = 0; t0 < T; t0 += t_slice) {
            const int64_t rows = std::min<int64_t>(t_slice, T - t0);
            const int64_t rows_pad = (rows + 15) & ~15LL;
            if (x_is_bf16) {
                quant_rows_16_to_i8_kernel<true><<<(unsigned) rows_pad, 256, 0, s>>>(
                    X + t0 * K_tot, (int) rows, (int) rows_pad, (int) k_len, (int) k_off, (int) K_tot, x_i8, x_sc);
            } else {
                quant_rows_16_to_i8_kernel<false><<<(unsigned) rows_pad, 256, 0, s>>>(
                    X + t0 * K_tot, (int) rows, (int) rows_pad, (int) k_len, (int) k_off, (int) K_tot, x_i8, x_sc);
            }
            if (cudaGetLastError() != cudaSuccess) return false;
            if (!launch_gemm_and_epilogue(x_i8, x_sc, Y + t0 * ldy, rows, N, k_len, ldy, beta, s)) return false;
        }
        return true;
    }

    bool run_i8(const uint16_t* X, bool x_is_bf16, uint64_t x_epoch,
                const void* w_q8_0, const uint16_t* w_16, bool w_is_bf16,
                float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s) {
        if (T < min_t_threshold() || N < 64 || K < 128 || (N & 15) != 0 || (K & 15) != 0) return false;
        if (ldy <= 0) ldy = N;
        const int kg = k_group_size();
        if (kg <= 0 || K <= kg) {
            return run_i8_slice(X, x_is_bf16, x_epoch, w_q8_0, w_16, w_is_bf16, Y, T, N, K, 0, K, ldy, beta, s);
        }
        for (int64_t k0 = 0; k0 < K; k0 += kg) {
            const int64_t kl = std::min<int64_t>(kg, K - k0);
            const float b_cur = (k0 == 0) ? beta : 1.0f;
            if (!run_i8_slice(X, x_is_bf16, x_epoch, w_q8_0, w_16, w_is_bf16, Y, T, N, K, k0, kl, ldy, b_cur, s))
                return false;
        }
        return true;
    }
};

}  // namespace fnx::ampere_i8

#endif
