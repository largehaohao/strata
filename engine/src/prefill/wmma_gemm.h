// src/prefill/wmma_gemm.h - RDNA3 WMMA FP16 & BF16 GEMM for Strata prefill.
#pragma once

#include <cstdint>

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), fp16 (uint16_t)
/// W: N x K row-major (leading dim K), fp16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream = nullptr);

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), bf16 (uint16_t)
/// W: N x K row-major (leading dim K), bf16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
/// S23 (opt-in STRATA_PF_GEMM=1): Y = beta * Y + X . W^T, FP16 in, FP32 out, beta 0 or 1, K a multiple of 32,
/// T >= 64, N >= 512; the 128 x 256 / 128 x 128 grouped-order WMMA kernel. False (nothing launched) otherwise / off gfx11.
bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream = nullptr);
/// Fused Split-Q8_0 WMMA GEMM: Y = beta * Y + X . dequant(W_q, W_d)^T without writing FP16 weights to VRAM.
bool strata_pf_q8_gemm_f16(const uint16_t* X, const int8_t* W_q, const uint16_t* W_d, float* Y, int64_t T, int64_t N,
                           int64_t K, int64_t ldy, float beta, void* stream = nullptr);
/// Returns true if the active HIP device has RDNA3 (gfx11xx) Wave32 WMMA instructions.
bool strata_wmma_gfx11_device();
/// Opt-in narrow projection using the same FP32 kernel: 1 <= N < 512, T >= 64,
/// K a positive multiple of 32. The existing wide GEMM dispatch is unchanged.
bool strata_pf_gemm_narrow_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                               int64_t ldy, void* stream = nullptr);
// Contiguous HC-down shard on gfx11. The input width is 10240 and the rank is 320.
bool strata_pf_hcdown_q8_f16(const uint16_t* x, const int8_t* q, const uint16_t* scales, float* y, int rows, void* stream);
bool strata_pf_hcdown_q8_f16_nk(const uint16_t* x, const int8_t* q, const uint16_t* scales, float* y, int rows, int n, int k, void* stream);
bool strata_pf_gemm_narrow_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y,
                                  int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream = nullptr);
// Contiguous FP16 inputs, FP32 output. Uses the verified gfx1100 GSU3 order
// for HC down at 16..63 prompt rows; returns false for unsupported shapes.
bool strata_pf_hcdown_gsu3_f16(const uint16_t* x, const uint16_t* w, float* y, int rows, int n, int k, int ldy,
                              void* stream = nullptr);
// Small-row GDN, attention and shared-expert projections using the same
// three-part FP32 order. Other matrix shapes fall back to the caller.
bool strata_pf_wide_gsu3_f16(const uint16_t* x, const uint16_t* w, float* y, int rows, int n, int k, int ldy,
                            void* stream = nullptr);
// Split Q8 input weights. Dequantization rounds every weight to FP16 before
// the same ordered FP32 product. A head shard keeps its original matrix shape
// and column offset for the reference kernel's stagger along K.
bool strata_pf_q8_gsu3_f16(const uint16_t* x, const int8_t* q, const uint16_t* d, float* y,
                           int rows, int n, int k, int ldy, int reference_n, int first_column, void* stream = nullptr);
// Q8 expansion fused into the original ascending WMMA order, K=320,
// N=2560 or 10240, 64..256 rows. Unsupported shapes leave the output untouched.
bool strata_pf_q8_k320_f16(const uint16_t* x, const int8_t* q, const uint16_t* scales, float* y,
                           int rows, int n, int k, int ldy, void* stream = nullptr);
/// The same with row strides ldx >= K and ldw >= K (multiples of 8): a 4 KB-multiple row stride (K 2048 / 4096 /
/// 6144) camps on the memory channels, K + 64 does not (S23 gemm_probe7/8: K 6144 19 -> 35 TFLOPS).
/// S23 (STRATA_PF_HCDOWN=1): lo[t, n] = sum_k X[t, k] Wd[n, k] (n < nd) and inj[t, n] = sum_k X[t, k] Wi[n, k]
/// (n < ni) in one BF16 WMMA GEMM over X (T x K, token stride ldx >= K, a multiple of 8; Wd / Wi row-major, stride
/// K); lo T x nd and inj T x ni, FP32.  K a multiple of 64, T >= 64.  False (nothing launched) otherwise / off gfx11.
#if defined(STRATA_USE_HIP)
bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream = nullptr);
#else
// wmma_gemm.cu is part of the AMD builds only: another build has no such kernel (prefill.cpp then stops with its error)
inline bool strata_pf_hcdown_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, float*, float*,
                                   int64_t, int64_t, void* = nullptr) { return false; }
#endif
/// S (STRATA_HCD_EXACT=1): Y[t, n] = sum_k X[t, k] W[n, k] for N 320, K 10240 (BF16, FP32 out, X token stride ldx >= K, a
/// multiple of 8), bitwise equal to hipBLASLt solution 1176 / 1177 for that shape (its k order, StaggerU included).
/// False (nothing launched) for any other shape / off gfx11.
bool strata_pf_hcdown_exact_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                 int64_t K, void* stream = nullptr);
bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream = nullptr);
/// The 128 x 96 tile of the same product (what STRATA_PF_GEMM96=1 selects above), for callers that want it by name:
/// beta 0, N >= 1024, K a multiple of 64, each operand below 4 GB. False (nothing launched) otherwise / off gfx11.
bool strata_pf_gemm96_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                             int64_t N, int64_t K, int64_t ldy, void* stream = nullptr);
/// HC up projection followed by the ordered mean of four gated residual
/// streams. X is T x K, W is N x K (FP16); R/norm/rms are FP32. Y/Yh are
/// T x (N/4), FP32/FP16. N=10240, K=320, T>=64 on gfx11 only.
bool strata_pf_hcup_mix_f16(const uint16_t* X, const uint16_t* W, const float* R, const float* norm, const float* rms,
                            float* Y, uint16_t* Yh, int64_t T, int64_t N, int64_t K, void* stream = nullptr);
/// The same ordered projection and mixer with split Q8 weights. Each weight
/// rounds to FP16 in the tile before FP32 accumulation. X/Q must be 16-byte
/// aligned; N=10240, K=320 and T>=64 on gfx11. False leaves outputs untouched.
bool strata_pf_hcup_q8_f16(const uint16_t* X, const int8_t* Q, const uint16_t* scales,
                           const float* R, const float* norm, const float* rms, float* Y, uint16_t* Yh,
                           int64_t T, int64_t N, int64_t K, void* stream = nullptr);
/// True when the products above can run on the current device (the gfx11 matrix cores).  Host code that pads an
/// activation's row stride for them (STRATA_PF_PAD, prefill.cpp) must ask this first: on another card no kernel takes
/// a padded X, and Gemm::native would have to copy the rows unpadded.
#if defined(STRATA_USE_HIP)
bool strata_pf_padded_gemm_available();
#else
inline bool strata_pf_padded_gemm_available() { return false; }
#endif

bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream = nullptr);
