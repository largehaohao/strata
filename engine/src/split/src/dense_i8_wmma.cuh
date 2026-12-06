// src/split/src/dense_i8_wmma.cuh - HIP (gfx11 / gfx12) register-direct int8 WMMA dense GEMM for split Q8S matrices.
// Adapted from main engine/src/q4lite/q4_moe_i8_direct.inc (f2fb0fef8).
// Quantizes FP16 activations in p.xh into 1 or 2 int8 slices inside the idle p.wh scratch buffer (32 MiB) and
// multiplies directly against Q8S (int8_t w.q, uint16_t fp16 scales w.d per 32 features) with no dequantization pass,
// no LDS, and no barriers.
// Controlled by FNX_PF_DENSE_I8: 0 = off (default), 1 = 1-slice int8, 2 = 2-slice exact int8.
#pragma once
#if FNX_HIP

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace fnx {
namespace {

#if defined(__GFX12__)
typedef int dense_iu8frag_t __attribute__((ext_vector_type(2)));
constexpr int kDenseDirNV = 1;   // 32-element group: 1 x 16B load (2 halves of 8B each across lanes 0..15 / 16..31)
#else
typedef int dense_iu8frag_t __attribute__((ext_vector_type(4)));
constexpr int kDenseDirNV = 2;   // gfx11: 2 x 16B loads per 32-element group
#endif
typedef int dense_iacc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int dense_wmma_row_of(int i, int lane) {
#if defined(__GFX12__)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}

__device__ __forceinline__ dense_iacc_t dense_wmma_iu8(const dense_iu8frag_t& a, const dense_iu8frag_t& b, const dense_iacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void) a; (void) b;
    return c;
#endif
}

__device__ __forceinline__ dense_iu8frag_t dense_dir_frag(const uint4* v, int j) {
    dense_iu8frag_t f;
#if defined(__GFX12__)
    const uint4 w = v[0];
    const uint2 p = (j & 1) ? make_uint2(w.z, w.w) : make_uint2(w.x, w.y);
    __builtin_memcpy(&f, &p, 8);
#else
    __builtin_memcpy(&f, &v[j], 16);
#endif
    return f;
}

// Quantize FP16 activations x [N, K] (K % 32 == 0) into NS int8 slices q1 / q2 [N, K] and group scales xs [N, K / 32].
// One warp (32 lanes) per 32-element group.
template <int NS>
__global__ void __launch_bounds__(256) k_f16_to_i8_g32(const __half* __restrict__ x, size_t n_groups,
                                                         int8_t* __restrict__ q1, int8_t* __restrict__ q2,
                                                         float* __restrict__ xs) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float v = __half2float(x[gi * 32 + lane]);
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const float u = v * inv;
    const float r = rintf(u);
    q1[gi * 32 + lane] = static_cast<int8_t>(static_cast<int>(r));
    if constexpr (NS >= 2) {
        const float d = rintf((u - r) * 254.0f);
        q2[gi * 32 + lane] = static_cast<int8_t>(static_cast<int>(d));
    }
    if (lane == 0) xs[gi] = NS >= 2 ? am / (127.0f * 254.0f) : am / 127.0f;
}

// Register-direct iu8 WMMA GEMM for Q8S weights [rows, K] x int8 activation slices [N, K] -> out [N, ldo].
// One wave = 32 output rows x NQ * 16 tokens; 4 waves (128 threads) = 128 output rows per block.
template <int NQ, int NS>
__global__ void __launch_bounds__(128) k_q8s_i8_dir(const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd,
                                                    int rows, int K, int N, const int8_t* __restrict__ x1,
                                                    const int8_t* __restrict__ x2, const float* __restrict__ xs,
                                                    float* __restrict__ out, int ldo) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int tok0 = blockIdx.y * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int ngr = K >> 5;
    const int l16 = lane & 15;
#if defined(__GFX12__)
    const int boff = (lane >> 4) * 8;
#else
    const int boff = 0;
#endif
    const int8_t* ap[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        ap[t] = wq + static_cast<size_t>(r < rows ? r : rows - 1) * K + boff;
    }
    const int8_t* b1p[NQ];
    const int8_t* b2p[NQ];
    const float* xsr[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        int tk = tok0 + 16 * q + l16;
        tk = tk < N ? tk : N - 1;
        b1p[q] = x1 + static_cast<size_t>(tk) * K + boff;
        b2p[q] = NS >= 2 ? x2 + static_cast<size_t>(tk) * K + boff : nullptr;
        xsr[q] = xs + static_cast<size_t>(tk) * ngr;
    }
    const uint16_t* wdr[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row0 + 16 * t + dense_wmma_row_of(i, lane);
            wdr[t][i] = wd + static_cast<size_t>(r < rows ? r : rows - 1) * ngr;
        }
    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ngr; ++g) {
        uint4 va[2][kDenseDirNV];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int v = 0; v < kDenseDirNV; ++v)
                va[t][v] = *reinterpret_cast<const uint4*>(ap[t] + static_cast<size_t>(g) * 32 + v * 16);
        float eff[2][8];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                eff[t][i] = __half2float(__ushort_as_half(wdr[t][i][g]));
        float is[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) is[q] = xsr[q][g];
        dense_iacc_t cg[2][NQ];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[t][q] = dense_iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int sl = 0; sl < NS; ++sl) {
            if (sl == 1) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int q = 0; q < NQ; ++q) cg[t][q] = cg[t][q] * 254;
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q < ntv) {
                    uint4 vb[kDenseDirNV];
                    const int8_t* bp = (sl == 0 ? b1p[q] : b2p[q]) + static_cast<size_t>(g) * 32;
#pragma unroll
                    for (int v = 0; v < kDenseDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(bp + v * 16);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const dense_iu8frag_t b = dense_dir_frag(vb, j);
#pragma unroll
                        for (int t = 0; t < 2; ++t) cg[t][q] = dense_wmma_iu8(dense_dir_frag(va[t], j), b, cg[t][q]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int q = 0; q < NQ; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[t][q][i] += (eff[t][i] * is[q]) * static_cast<float>(cg[t][q][i]);
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + l16;
        if (q < ntv && tk < N) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + 16 * t + dense_wmma_row_of(i, lane);
                    if (r < rows) out[static_cast<size_t>(tk) * ldo + r] = tot[t][q][i];
                }
        }
    }
#else
    (void) wq; (void) wd; (void) rows; (void) K; (void) N; (void) x1; (void) x2; (void) xs; (void) out; (void) ldo;
#endif
}

static bool dense_i8_wmma_available() {
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cache[dev] == 0) {
        cudaDeviceProp prop{};
        const bool ok = cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                        (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 || std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
        if (!ok) (void) cudaGetLastError();
        cache[dev] = ok ? 2 : 1;
    }
    return cache[dev] == 2;
}

static int dense_i8_mode() {
    static const int mode = [] {
        const char* v = std::getenv("FNX_PF_DENSE_I8");
        if (!v || !v[0]) return 0;
        const int m = std::atoi(v);
        return (m == 1 || m == 2) ? m : 0;
    }();
    return mode;
}

static bool pf_dense_i8_wmma(const __half* xh, void* scratch, size_t scratch_bytes,
                             const int8_t* wq, const uint16_t* wd,
                             int rows, int cols, int C, float* out, int ldo, cudaStream_t s) {
    const int ns = dense_i8_mode();
    if (ns == 0 || C < 64 || (cols & 31) != 0 || !dense_i8_wmma_available()) return false;
    if ((reinterpret_cast<uintptr_t>(wq) & 15) != 0) return false;
    // Scratch layout per chunk of tc tokens inside p.wh: q1[tc * cols], q2[tc * cols] (if ns == 2), aligned xs[tc * (cols / 32)].
    const size_t row_bytes = static_cast<size_t>(cols) * ns + static_cast<size_t>(cols >> 5) * sizeof(float) + 256;
    const int max_c = static_cast<int>(scratch_bytes / row_bytes);
    const int step_c = std::max(64, (max_c / 64) * 64);
    if (max_c < 64) return false;

    const int nq = rows <= 512 ? 2 : 4;
    for (int t0 = 0; t0 < C; t0 += step_c) {
        const int tc = std::min(step_c, C - t0);
        const size_t n_groups = static_cast<size_t>(tc) * (cols >> 5);
        int8_t* q1 = static_cast<int8_t*>(scratch);
        int8_t* q2 = ns >= 2 ? (q1 + static_cast<size_t>(tc) * cols) : nullptr;
        const size_t xs_off = (static_cast<size_t>(tc) * cols * ns + 255) & ~size_t(255);
        float* xs = reinterpret_cast<float*>(q1 + xs_off);
        const __half* xc = xh + static_cast<size_t>(t0) * cols;
        float* oc = out + static_cast<size_t>(t0) * ldo;

        const unsigned qblocks = static_cast<unsigned>((n_groups + 7) / 8);
        if (ns == 2) k_f16_to_i8_g32<2><<<qblocks, 256, 0, s>>>(xc, n_groups, q1, q2, xs);
        else k_f16_to_i8_g32<1><<<qblocks, 256, 0, s>>>(xc, n_groups, q1, nullptr, xs);

        const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((tc + nq * 16 - 1) / (nq * 16)));
        if (ns == 2) {
            if (nq == 4) k_q8s_i8_dir<4, 2><<<grid, 128, 0, s>>>(wq, wd, rows, cols, tc, q1, q2, xs, oc, ldo);
            else k_q8s_i8_dir<2, 2><<<grid, 128, 0, s>>>(wq, wd, rows, cols, tc, q1, q2, xs, oc, ldo);
        } else {
            if (nq == 4) k_q8s_i8_dir<4, 1><<<grid, 128, 0, s>>>(wq, wd, rows, cols, tc, q1, nullptr, xs, oc, ldo);
            else k_q8s_i8_dir<2, 1><<<grid, 128, 0, s>>>(wq, wd, rows, cols, tc, q1, nullptr, xs, oc, ldo);
        }
    }
    return true;
}

}  // namespace
}  // namespace fnx
#endif
