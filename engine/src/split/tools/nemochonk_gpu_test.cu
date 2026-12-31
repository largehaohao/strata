// Real dual-GPU HIP parity & benchmark suite for NemoChonk-Nano-95B-A7B MXFP4_MOE.
#include <algorithm>
#include <array>
#include <atomic>
#undef NDEBUG   // the checks below are assert(): a Release build must not drop them
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
#include <hipblas/hipblas.h>
#include "wmma_gemm.h"
#else
#include <cublas_v2.h>
#endif

#include "gguf.hpp"
#include "nc_config.hpp"
#include "nc_elastic_hip.hpp"
#include "nc_engine.hpp"
#include "nc_prefix_cache.hpp"
#include "nc_kernels.cuh"
#include "nc_model.hpp"

using namespace fnx::nc;

namespace {

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA/HIP error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); std::exit(2); } } while (0)

bool approx(double a, double b, double rtol = 1e-4, double atol = 1e-4) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= atol + rtol * (std::fabs(a) + std::fabs(b));
}

// For kernels that quantize activations to 8 bits: the error of a whole output against its size, checked at scope end.
// One wrong value in 768 is already 3.6 %, and values near zero do not fail on rounding alone.
struct RmsCheck {
    const char* what;
    double limit, err = 0, ref = 0;
    RmsCheck(const char* w, double l) : what(w), limit(l) {}
    void add(double got, double want) { err += (got - want) * (got - want); ref += want * want; }
    ~RmsCheck() {
        const double rel = std::sqrt(err / ref);
        if (!(rel <= limit)) std::fprintf(stderr, "%s: relative rms error %g, limit %g\n", what, rel, limit);
        assert(rel <= limit);
    }
};

// Quantize float array [n_rows, n_cols] -> raw Q8_0 bytes, and also return Split-Q8_0 (q, d)
void quantize_q8_host(const float* src, int n_rows, int n_cols,
                      std::vector<uint8_t>& raw,
                      std::vector<int8_t>& sq, std::vector<uint16_t>& sd) {
    const int nb = n_cols / 32;
    raw.resize((size_t) n_rows * nb * Q8_0_BLOCK_SIZE);
    sq.resize((size_t) n_rows * n_cols);
    sd.resize((size_t) n_rows * nb);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* x = src + (size_t) r * n_cols + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[j]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            // IEEE f32 -> f16 round-to-nearest (via simple bit conversion using __half on host or helper)
            uint32_t fb;
            std::memcpy(&fb, &d, 4);
            uint32_t s = (fb >> 16) & 0x8000u;
            int e = (int) ((fb >> 23) & 0xFFu) - 127 + 15;
            uint32_t m = fb & 0x7FFFFFu;
            uint16_t dh = 0;
            if (e <= 0) dh = (uint16_t) s;
            else if (e >= 31) dh = (uint16_t) (s | 0x7C00u);
            else dh = (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));

            uint8_t* blk = raw.data() + ((size_t) r * nb + b) * Q8_0_BLOCK_SIZE;
            std::memcpy(blk, &dh, 2);
            sd[(size_t) r * nb + b] = dh;
            const float dq = fp16_to_fp32_host(dh);
            const float inv_dq = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int v = (int) std::lround(x[j] * inv_dq);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                blk[2 + j] = (uint8_t) (int8_t) v;
                sq[(size_t) r * n_cols + b * 32 + j] = (int8_t) v;
            }
            (void) id;
        }
    }
}

// -----------------------------------------------------------------------------
// 1. Tiny synthetic GGUF test: Gguf::has() on strings + ssm_alpha/beta Q8_0 preservation
// -----------------------------------------------------------------------------
void test_gguf_nemochonk_metadata_and_q8() {
    const std::string path = "/tmp/nc_tiny_test.gguf";
    auto write_str = [](std::ofstream& os, const std::string& s) {
        uint64_t n = s.size();
        os.write((const char*) &n, 8);
        os.write(s.data(), n);
    };
    struct TenSpec { std::string name; std::vector<uint64_t> dims; uint32_t type; std::vector<uint8_t> data; };
    std::vector<TenSpec> ts;
    {
        TenSpec a; a.name = "blk.0.ssm_alpha.weight"; a.dims = {64, 4}; a.type = fnx::T_Q8_0;
        a.data.assign(4 * 2 * 34, 0x11); ts.push_back(a);
        TenSpec b; b.name = "blk.0.ssm_beta.weight"; b.dims = {64, 12}; b.type = fnx::T_Q8_0;
        b.data.assign(12 * 2 * 34, 0x22); ts.push_back(b);
        TenSpec c; c.name = "blk.3.ffn_up_exps.weight"; c.dims = {64, 32, 2}; c.type = fnx::T_MXFP4;
        c.data.assign(2 * 32 * 2 * 17, 127); ts.push_back(c);
    }
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    const uint32_t magic = 0x46554747u, ver = 3;
    const uint64_t n_t = ts.size(), n_kv = 2;
    os.write((const char*) &magic, 4);
    os.write((const char*) &ver, 4);
    os.write((const char*) &n_t, 8);
    os.write((const char*) &n_kv, 8);
    // KV 0: general.architecture = "nemochonk"
    write_str(os, "general.architecture");
    uint32_t t_str = 8; os.write((const char*) &t_str, 4);
    write_str(os, "nemochonk");
    // KV 1: nemochonk.router_bias_space = "score"
    write_str(os, "nemochonk.router_bias_space");
    os.write((const char*) &t_str, 4);
    write_str(os, "score");

    uint64_t off = 0;
    for (const auto& t : ts) {
        write_str(os, t.name);
        uint32_t nd = (uint32_t) t.dims.size();
        os.write((const char*) &nd, 4);
        for (uint64_t d : t.dims) os.write((const char*) &d, 8);
        os.write((const char*) &t.type, 4);
        os.write((const char*) &off, 8);
        off += ((t.data.size() + 31) / 32) * 32;
    }
    auto pad32 = [&](std::ofstream& f) {
        auto pos = (uint64_t) f.tellp();
        uint64_t pad = ((pos + 31) / 32) * 32 - pos;
        for (uint64_t i = 0; i < pad; ++i) f.put(0);
    };
    pad32(os);
    for (const auto& t : ts) {
        os.write((const char*) t.data.data(), t.data.size());
        pad32(os);
    }
    os.close();

    fnx::Gguf g(path);
    assert(g.has("general.architecture") && g.s("general.architecture") == "nemochonk");
    assert(g.has("nemochonk.router_bias_space") && g.s("nemochonk.router_bias_space") == "score");
    assert(g.t("blk.0.ssm_alpha.weight").type == fnx::T_Q8_0);
    assert(g.t("blk.0.ssm_beta.weight").type == fnx::T_Q8_0);
    assert(g.t("blk.3.ffn_up_exps.weight").type == fnx::T_MXFP4);
    assert(g.converted() == 0);
    std::remove(path.c_str());
    std::printf("  [PASS] Gguf::has() string keys & NemoChonk Q8_0 ssm_alpha/beta preservation\n");
}

// -----------------------------------------------------------------------------
// 2. Real GPU Kernel vs CPU FP64 Parity Tests
// -----------------------------------------------------------------------------
void test_gpu_q8_and_mxfp4_kernels() {
    CK(cudaSetDevice(0));
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // A. Split-Q8_0 GEMM (B=1 and B=64, with relu2 and add_to_y)
    const int n_in = 768, n_out = 256, B = 64;
    std::vector<float> h_w((size_t) n_out * n_in), h_x((size_t) B * n_in), h_y0((size_t) B * n_out);
    for (auto& v : h_w) v = dist(rng);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_y0) v = dist(rng);

    std::vector<uint8_t> raw_w;
    std::vector<int8_t> sq;
    std::vector<uint16_t> sd;
    quantize_q8_host(h_w.data(), n_out, n_in, raw_w, sq, sd);

    int8_t* d_wq = nullptr; uint16_t* d_wd = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    CK(cudaMalloc(&d_wq, sq.size()));
    CK(cudaMalloc(&d_wd, sd.size() * 2));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_y, h_y0.size() * 4));
    CK(cudaMemcpy(d_wq, sq.data(), sq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd, sd.data(), sd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice));

    // Check B=1 with relu2
    k_q8_0_gemm<<<(n_out + 3) / 4, 128>>>(d_wq, d_wd, d_x, d_y, n_in, n_out, 1, n_out, 0, 1.0f, false, true);
    CK(cudaDeviceSynchronize());
    std::vector<float> got1(n_out);
    CK(cudaMemcpy(got1.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < n_out; ++r) {
        double ref = dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data(), n_in);
        float expected = clamped_relu_sqr((float) ref);
        assert(approx(got1[r], expected, 1e-4, 1e-4));
    }

    // Check B=64 with add_to_y=true, scale=0.5f
    CK(cudaMemcpy(d_y, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice));
    k_q8_0_gemm<<<dim3((n_out + 3) / 4, (B + 3) / 4), 128>>>(d_wq, d_wd, d_x, d_y, n_in, n_out, B, n_out, 0, 0.5f, true, false);
    CK(cudaDeviceSynchronize());
    std::vector<float> gotB(h_y0.size());
    CK(cudaMemcpy(gotB.data(), d_y, gotB.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < B; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double ref = dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in);
            float expected = h_y0[t * n_out + r] + 0.5f * (float) ref;
            assert(approx(gotB[t * n_out + r], expected, 1e-4, 1e-4));
        }
    }
    // Check B=1 Split-Q8_0 x Q8_1 sudot4 GEMV (add_to_y=false, scale=0.5f, relu2=false)
    int8_t* d_xq = nullptr; float* d_xd = nullptr;
    CK(cudaMalloc(&d_xq, (size_t) B * n_in));
    CK(cudaMalloc(&d_xd, (size_t) B * (n_in / 32) * sizeof(float)));
    k_quantize_q8_1_batch<<<dim3((n_in / 32 + 3) / 4, 1), 128>>>(d_x, d_xq, d_xd, n_in, n_in / 32);
    k_q8s_gemv_sudot4<2><<<(n_out + 15) / 16, 256>>>(d_wq, d_wd, d_xq, d_xd, d_y, n_in, n_out, 0, 0.5f, false, false);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got1.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < n_out; ++r) {
        double ref = 0.5 * dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data(), n_in);
        assert(approx(got1[r], ref, 8e-3, 1e-2));
    }
    k_q8s_gemv_sudot4_lds<4><<<(n_out + 15) / 16, 128>>>(d_wq, d_wd, d_xq, d_xd, d_y, n_in, n_out, 0, 0.5f, false, false);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got1.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < n_out; ++r) {
        double ref = 0.5 * dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data(), n_in);
        assert(approx(got1[r], ref, 8e-3, 1e-2));
    }

    // Check B=64 Split-Q8_0 -> FP16 dequant + hipblasGemmEx parity
    __half *d_wf16 = nullptr, *d_xf16 = nullptr;
    CK(cudaMalloc(&d_wf16, (size_t) n_out * n_in * sizeof(__half)));
    CK(cudaMalloc(&d_xf16, (size_t) B * n_in * sizeof(__half)));
    k_f32_to_f16_batch<<<(B * n_in + 255) / 256, 256>>>(d_x, d_xf16, B * n_in);
    const int tot_blks = n_out * (n_in / 32);
    k_dequant_q8s_to_f16<<<(tot_blks + 31) / 32, 256>>>(d_wq, d_wd, d_wf16, tot_blks);
    CK(cudaMemcpy(d_y, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice));
    {
        const float alpha = 0.5f, beta = 1.0f;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        hipblasHandle_t blas = nullptr;
        assert(hipblasCreate(&blas) == HIPBLAS_STATUS_SUCCESS);
        assert(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                             n_out, B, n_in,
                             &alpha,
                             d_wf16, HIP_R_16F, n_in,
                             d_xf16, HIP_R_16F, n_in,
                             &beta,
                             d_y, HIP_R_32F, n_out,
                             HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS);
        hipblasDestroy(blas);
#else
        cublasHandle_t blas = nullptr;
        assert(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS);
        assert(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                            n_out, B, n_in,
                            &alpha,
                            d_wf16, CUDA_R_16F, n_in,
                            d_xf16, CUDA_R_16F, n_in,
                            &beta,
                            d_y, CUDA_R_32F, n_out,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS);
        cublasDestroy(blas);
#endif
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(gotB.data(), d_y, gotB.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < B; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double ref = dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in);
            float expected = h_y0[t * n_out + r] + 0.5f * (float) ref;
            assert(approx(gotB[t * n_out + r], expected, 3e-3, 3e-3));
        }
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    // Check RDNA3 WMMA FP16 GEMM (strata_wmma_gemm_f16 & strata_pf_gemm_f16) vs CPU parity
    {
        CK(cudaMemset(d_y, 0, gotB.size() * 4));
        assert(strata_wmma_gemm_f16((const uint16_t*) d_xf16, (const uint16_t*) d_wf16, d_y, B, n_out, n_in, n_out, 0.0f, nullptr));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gotB.data(), d_y, gotB.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < B; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double ref = dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in);
                assert(approx(gotB[t * n_out + r], ref, 3e-3, 3e-3));
            }
        }
    }
    // Check Split-Q8_0 Fused WMMA GEMM (strata_pf_q8_gemm_f16) on narrow (N=256) and wide (N=512) shapes, beta=0 & beta=1
    if (strata_wmma_gfx11_device()) {
        // Narrow: N=256, K=768, T=64 (beta=0 and beta=1)
        CK(cudaMemset(d_y, 0, gotB.size() * 4));
        assert(strata_pf_q8_gemm_f16((const uint16_t*) d_xf16, d_wq, d_wd, d_y, B, n_out, n_in, n_out, 0.0f, nullptr));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gotB.data(), d_y, gotB.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < B; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double ref = dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in);
                assert(approx(gotB[t * n_out + r], ref, 3e-3, 3e-3));
            }
        }
        CK(cudaMemcpy(d_y, h_y0.data(), h_y0.size() * 4, cudaMemcpyHostToDevice));
        assert(strata_pf_q8_gemm_f16((const uint16_t*) d_xf16, d_wq, d_wd, d_y, B, n_out, n_in, n_out, 1.0f, nullptr));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gotB.data(), d_y, gotB.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < B; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double ref = dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in);
                assert(approx(gotB[t * n_out + r], h_y0[t * n_out + r] + ref, 3e-3, 3e-3));
            }
        }

        // Wide: N=512, K=128, T=128 (beta=0 and beta=1)
        const int Tw = 128, Nw = 512, Kw = 128;
        std::vector<float> h_ww((size_t) Nw * Kw), h_xw((size_t) Tw * Kw), h_y0w((size_t) Tw * Nw);
        for (auto& v : h_ww) v = dist(rng);
        for (auto& v : h_xw) v = dist(rng);
        for (auto& v : h_y0w) v = dist(rng);
        std::vector<uint8_t> raw_ww;
        std::vector<int8_t> sqw;
        std::vector<uint16_t> sdw;
        quantize_q8_host(h_ww.data(), Nw, Kw, raw_ww, sqw, sdw);
        int8_t* d_wwq = nullptr; uint16_t* d_wwd = nullptr; __half* d_xwf16 = nullptr; float* d_xw = nullptr; float* d_yw = nullptr;
        CK(cudaMalloc(&d_wwq, sqw.size()));
        CK(cudaMalloc(&d_wwd, sdw.size() * 2));
        CK(cudaMalloc(&d_xw, h_xw.size() * 4));
        CK(cudaMalloc(&d_xwf16, h_xw.size() * sizeof(__half)));
        CK(cudaMalloc(&d_yw, h_y0w.size() * 4));
        CK(cudaMemcpy(d_wwq, sqw.data(), sqw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wwd, sdw.data(), sdw.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xw, h_xw.data(), h_xw.size() * 4, cudaMemcpyHostToDevice));
        k_f32_to_f16_batch<<<(Tw * Kw + 255) / 256, 256>>>(d_xw, d_xwf16, Tw * Kw);
        for (float beta : {0.0f, 1.0f}) {
            if (beta == 0.0f) CK(cudaMemset(d_yw, 0, h_y0w.size() * 4));
            else CK(cudaMemcpy(d_yw, h_y0w.data(), h_y0w.size() * 4, cudaMemcpyHostToDevice));
            assert(strata_pf_q8_gemm_f16((const uint16_t*) d_xwf16, d_wwq, d_wwd, d_yw, Tw, Nw, Kw, Nw, beta, nullptr));
            CK(cudaDeviceSynchronize());
            std::vector<float> got_w(h_y0w.size());
            CK(cudaMemcpy(got_w.data(), d_yw, got_w.size() * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < Tw; ++t) {
                for (int r = 0; r < Nw; ++r) {
                    double ref = dot_q8_0_f32_host(raw_ww.data() + (size_t) r * (Kw / 32) * 34, h_xw.data() + t * Kw, Kw);
                    double exp_v = (beta == 0.0f) ? ref : ((double) h_y0w[t * Nw + r] + ref);
                    assert(approx(got_w[t * Nw + r], exp_v, 3e-3, 3e-3));
                }
            }
        }
        CK(cudaFree(d_wwq)); CK(cudaFree(d_wwd)); CK(cudaFree(d_xw)); CK(cudaFree(d_xwf16)); CK(cudaFree(d_yw));
    }
#endif
    // Check k_q8s_gemm_small_b_sudot4<2/6/8> (B=2,5,8 with y_offset, add_to_y, apply_relu2) & k_argmax_rows
    {
        const int stride_s = n_out + 64, y_off_s = 32;
        std::vector<float> h_y0s((size_t) 8 * stride_s);
        for (auto& v : h_y0s) v = dist(rng);
        float* d_ys = nullptr;
        CK(cudaMalloc(&d_ys, h_y0s.size() * sizeof(float)));
        k_quantize_q8_1_batch<<<dim3((n_in / 32 + 3) / 4, 8), 128>>>(d_x, d_xq, d_xd, n_in, n_in / 32);

        // B = 2 (no offset, no add, no relu2)
        k_q8s_gemm_small_b_sudot4<2><<<(n_out + 15) / 16, 256>>>(d_wq, d_wd, d_xq, d_xd, d_ys, n_in, n_out, 2, n_out, 0, 0.5f, false, false);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_s2((size_t) 2 * n_out);
        CK(cudaMemcpy(got_s2.data(), d_ys, got_s2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < 2; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double ref = 0.5 * dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in);
                assert(approx(got_s2[(size_t) t * n_out + r], ref, 8e-3, 1.5e-2));
            }
        }

        // B = 5 with stride, y_offset, add_to_y=true
        CK(cudaMemcpy(d_ys, h_y0s.data(), h_y0s.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_q8s_gemm_small_b_sudot4<6><<<(n_out + 7) / 8, 256>>>(d_wq, d_wd, d_xq, d_xd, d_ys, n_in, n_out, 5, stride_s, y_off_s, 0.5f, true, false);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_s5((size_t) 5 * stride_s);
        CK(cudaMemcpy(got_s5.data(), d_ys, got_s5.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < 5; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double ref = h_y0s[(size_t) t * stride_s + y_off_s + r] +
                             0.5 * dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in);
                assert(approx(got_s5[(size_t) t * stride_s + y_off_s + r], ref, 8e-3, 1.5e-2));
            }
        }

        // B = 8 with apply_relu2=true
        k_q8s_gemm_small_b_sudot4<8><<<(n_out + 7) / 8, 256>>>(d_wq, d_wd, d_xq, d_xd, d_ys, n_in, n_out, 8, n_out, 0, 1.0f, false, true);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_s8((size_t) 8 * n_out);
        CK(cudaMemcpy(got_s8.data(), d_ys, got_s8.size() * sizeof(float), cudaMemcpyDeviceToHost));
        RmsCheck rc_s8("s8", 0.01);
        for (int t = 0; t < 8; ++t) {
            for (int r = 0; r < n_out; ++r) {
                double ref = clamped_relu_sqr((float) dot_q8_0_f32_host(raw_w.data() + (size_t) r * (n_in / 32) * 34, h_x.data() + t * n_in, n_in));
                rc_s8.add(got_s8[(size_t) t * n_out + r], ref);
            }
        }
        CK(cudaFree(d_ys));

        // k_argmax_rows parity (tie-breaking smallest index, NaN/Inf ignored, all-NaN -> id=0, -INF)
        const int B_arg = 4, C_arg = 131072;
        std::vector<float> h_al((size_t) B_arg * C_arg, -3.0f);
        for (int i = 0; i < C_arg; ++i) h_al[0 * C_arg + i] = -10.0f + (float) (i % 97) * 0.01f;
        h_al[0 * C_arg + 12345] = 42.5f;
        h_al[0 * C_arg + 99999] = 42.5f; // tie -> 12345 wins
        h_al[1 * C_arg + 5]     = std::numeric_limits<float>::quiet_NaN();
        h_al[1 * C_arg + 17]    = std::numeric_limits<float>::infinity();
        h_al[1 * C_arg + 777]   = 9.25f;
        h_al[1 * C_arg + 888]   = 9.25f; // tie -> 777 wins
        h_al[2 * C_arg + 131071] = 100.0f;
        for (int i = 0; i < C_arg; ++i) h_al[3 * C_arg + i] = std::numeric_limits<float>::quiet_NaN();
        float* d_al = nullptr; int32_t* d_aid = nullptr; float* d_aval = nullptr;
        CK(cudaMalloc(&d_al, h_al.size() * sizeof(float)));
        CK(cudaMalloc(&d_aid, B_arg * sizeof(int32_t)));
        CK(cudaMalloc(&d_aval, B_arg * sizeof(float)));
        CK(cudaMemcpy(d_al, h_al.data(), h_al.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_argmax_rows<<<B_arg, 256>>>(d_al, C_arg, d_aid, d_aval);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> g_aid(B_arg); std::vector<float> g_aval(B_arg);
        CK(cudaMemcpy(g_aid.data(), d_aid, B_arg * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_aval.data(), d_aval, B_arg * sizeof(float), cudaMemcpyDeviceToHost));
        assert(g_aid[0] == 12345 && g_aval[0] == 42.5f);
        assert(g_aid[1] == 777   && g_aval[1] == 9.25f);
        assert(g_aid[2] == 131071 && g_aval[2] == 100.0f);
        assert(g_aid[3] == 0     && std::isinf(g_aval[3]) && g_aval[3] < 0);
        CK(cudaFree(d_al)); CK(cudaFree(d_aid)); CK(cudaFree(d_aval));
    }

    CK(cudaFree(d_xq)); CK(cudaFree(d_xd)); CK(cudaFree(d_wf16)); CK(cudaFree(d_xf16));
    CK(cudaFree(d_wq)); CK(cudaFree(d_wd)); CK(cudaFree(d_x)); CK(cudaFree(d_y));
    std::printf("  [PASS] GPU Split-Q8_0 GEMV (B=1, sudot4), Small-B GEMM (B=2,5,8), Argmax & Batched GEMM vs CPU parity\n");
}

void test_gpu_mxfp4_moe_and_router() {
    CK(cudaSetDevice(0));
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    // 1. Router logits + wave32 top-10 (verify tiny-sum clamp & score/logit bias)
    const int B_r = 4;
    std::vector<float> h_lg(B_r * NEXP), h_bias(NEXP);
    for (int t = 0; t < B_r; ++t) {
        for (int e = 0; e < NEXP; ++e) {
            h_lg[t * NEXP + e] = (t == 3) ? -1000.0f : dist(rng);
            if (t == 0) h_bias[e] = (e == 5 || e == 13) ? 5.0f : 0.0f;
        }
    }
    float *d_lg = nullptr, *d_bias = nullptr, *d_w = nullptr;
    int32_t* d_id = nullptr;
    CK(cudaMalloc(&d_lg, h_lg.size() * 4));
    CK(cudaMalloc(&d_bias, h_bias.size() * 4));
    CK(cudaMalloc(&d_id, B_r * TOPK * 4));
    CK(cudaMalloc(&d_w, B_r * TOPK * 4));
    CK(cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));

    k_router_topk_batch<<<B_r, 32>>>(d_lg, d_bias, false, true, EXPERT_SCALE, d_id, d_w);
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> g_id(B_r * TOPK);
    std::vector<float> g_w(B_r * TOPK);
    CK(cudaMemcpy(g_id.data(), d_id, g_id.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_w.data(), d_w, g_w.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < B_r; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            assert(std::isfinite(g_w[t * TOPK + k]) && g_w[t * TOPK + k] >= 0.0f);
        }
        if (t == 3) {
            for (int k = 0; k < TOPK; ++k) assert(g_w[t * TOPK + k] == 0.0f);
        }
    }
    CK(cudaFree(d_lg)); CK(cudaFree(d_bias)); CK(cudaFree(d_id)); CK(cudaFree(d_w));

    // 2. Split-MXFP4 MoE Up+ReLU^2 + Down+Accum vs CPU FP64 reference
    const int B_m = 4;
    const int N_TEST_EXP = 16;
    std::vector<char> h_pool((size_t) N_TEST_EXP * EXP_SLOT_BYTES);
    std::vector<std::vector<uint8_t>> raw_up(N_TEST_EXP), raw_dn(N_TEST_EXP);
    for (int e = 0; e < N_TEST_EXP; ++e) {
        raw_up[e].resize(EXP_UP_BYTES);
        raw_dn[e].resize(EXP_DN_BYTES);
        for (size_t i = 0; i < EXP_UP_BYTES; ++i) raw_up[e][i] = (i % 17 == 0) ? 124 : (uint8_t) (rng() & 0xFF);
        for (size_t i = 0; i < EXP_DN_BYTES; ++i) raw_dn[e][i] = (i % 17 == 0) ? 124 : (uint8_t) (rng() & 0xFF);
        char* slot = h_pool.data() + (size_t) e * EXP_SLOT_BYTES;
        uint8_t* u_qs = (uint8_t*) slot;
        uint8_t* u_sc = u_qs + EXP_UP_QS_BYTES;
        for (int r = 0; r < FF_EXP_CARD; ++r) {
            for (int b = 0; b < EXP_UP_NB; ++b) {
                const uint8_t* blk = raw_up[e].data() + (size_t) r * EXP_UP_ROW_BYTES + b * 17;
                u_sc[r * EXP_UP_NB + b] = blk[0];
                std::memcpy(u_qs + (r * EXP_UP_NB + b) * 16, blk + 1, 16);
            }
        }
        uint8_t* d_qs = (uint8_t*) (slot + EXP_UP_BYTES);
        uint8_t* d_sc = d_qs + EXP_DN_QS_BYTES;
        for (int r = 0; r < MOE_LATENT; ++r) {
            for (int b = 0; b < EXP_DN_NB; ++b) {
                const uint8_t* blk = raw_dn[e].data() + (size_t) r * EXP_DN_ROW_BYTES + b * 17;
                d_sc[r * EXP_DN_NB + b] = blk[0];
                std::memcpy(d_qs + (r * EXP_DN_NB + b) * 16, blk + 1, 16);
            }
        }
    }

    char* d_pool = nullptr;
    CK(cudaMalloc(&d_pool, h_pool.size()));
    CK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
    std::vector<const char*> h_ep_up(NEXP), h_ep_dn(NEXP);
    for (int e = 0; e < NEXP; ++e) {
        int slot_idx = e % N_TEST_EXP;
        h_ep_up[e] = d_pool + (size_t) slot_idx * EXP_SLOT_BYTES;
        h_ep_dn[e] = h_ep_up[e] + EXP_UP_BYTES;
    }
    const char** d_ep_up = nullptr; const char** d_ep_dn = nullptr;
    CK(cudaMalloc(&d_ep_up, NEXP * sizeof(char*)));
    CK(cudaMalloc(&d_ep_dn, NEXP * sizeof(char*)));
    CK(cudaMemcpy(d_ep_up, h_ep_up.data(), NEXP * sizeof(char*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ep_dn, h_ep_dn.data(), NEXP * sizeof(char*), cudaMemcpyHostToDevice));

    std::vector<float> h_lat(B_m * MOE_LATENT);
    for (auto& v : h_lat) v = dist(rng);
    std::vector<int32_t> h_tids(B_m * TOPK);
    std::vector<float> h_tws(B_m * TOPK);
    for (int t = 0; t < B_m; ++t) {
        for (int k = 0; k < TOPK; ++k) {
            h_tids[t * TOPK + k] = (t * 3 + k) % N_TEST_EXP;
            h_tws[t * TOPK + k] = 0.316f;
        }
    }
    int32_t* d_tids = nullptr; float *d_tws = nullptr, *d_lat = nullptr, *d_moeh = nullptr, *d_upd = nullptr;
    const int STRIDE = N + MOE_LATENT;
    CK(cudaMalloc(&d_tids, h_tids.size() * 4));
    CK(cudaMalloc(&d_tws, h_tws.size() * 4));
    CK(cudaMalloc(&d_lat, h_lat.size() * 4));
    CK(cudaMalloc(&d_moeh, (size_t) B_m * TOPK * FF_EXP_CARD * 4));
    CK(cudaMalloc(&d_upd, (size_t) B_m * STRIDE * 4));
    CK(cudaMemset(d_upd, 0, (size_t) B_m * STRIDE * 4));
    CK(cudaMemcpy(d_tids, h_tids.data(), h_tids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tws, h_tws.data(), h_tws.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 4, cudaMemcpyHostToDevice));

    k_mxfp4_moe_up_relu2_batch<<<dim3((FF_EXP_CARD + 3) / 4, TOPK, B_m), 128>>>(d_ep_up, d_tids, d_lat, d_moeh);
    k_mxfp4_moe_down_accum_batch<<<dim3((MOE_LATENT + 3) / 4, B_m), 128>>>(d_ep_dn, d_tids, d_tws, d_moeh, d_upd, STRIDE);
    CK(cudaDeviceSynchronize());

    std::vector<float> got_upd((size_t) B_m * STRIDE);
    CK(cudaMemcpy(got_upd.data(), d_upd, got_upd.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < B_m; ++t) {
        std::vector<double> ref_out(MOE_LATENT, 0.0);
        for (int k = 0; k < TOPK; ++k) {
            int e = h_tids[t * TOPK + k];
            std::vector<float> hc(FF_EXP_CARD);
            for (int r = 0; r < FF_EXP_CARD; ++r) {
                hc[r] = clamped_relu_sqr(dot_mxfp4_f32_host(raw_up[e].data() + (size_t) r * EXP_UP_ROW_BYTES, h_lat.data() + t * MOE_LATENT, MOE_LATENT));
            }
            for (int r = 0; r < MOE_LATENT; ++r) {
                ref_out[r] += (double) h_tws[t * TOPK + k] * (double) dot_mxfp4_f32_host(raw_dn[e].data() + (size_t) r * EXP_DN_ROW_BYTES, hc.data(), FF_EXP_CARD);
            }
        }
        for (int r = 0; r < MOE_LATENT; ++r) {
            assert(approx(got_upd[t * STRIDE + N + r], ref_out[r], 1e-4, 1e-4));
        }
    }
    // 2b. Fast Split-MXFP4 x Q8_1 sudot4 Decode (B=1) + Expert-Grouped Prefill (B=4) vs CPU FP64 parity
    {
        int8_t* d_lat_xq = nullptr; float* d_lat_xd = nullptr;
        int8_t* d_h_xq   = nullptr; float* d_h_xd   = nullptr;
        float*  d_dn_part = nullptr;
        int32_t *d_n_act = nullptr, *d_act_exp = nullptr, *d_act_off = nullptr, *d_act_cnt = nullptr, *d_grp_tk = nullptr;
        float* d_grp_w = nullptr;
        CK(cudaMalloc(&d_lat_xq, (size_t) B_m * MOE_LATENT));
        CK(cudaMalloc(&d_lat_xd, (size_t) B_m * EXP_UP_NB * sizeof(float)));
        CK(cudaMalloc(&d_h_xq, (size_t) B_m * TOPK * FF_EXP_CARD));
        CK(cudaMalloc(&d_h_xd, (size_t) B_m * TOPK * EXP_DN_NB * sizeof(float)));
        CK(cudaMalloc(&d_dn_part, 5 * MOE_LATENT * sizeof(float)));
        CK(cudaMalloc(&d_n_act, sizeof(int32_t)));
        CK(cudaMalloc(&d_act_exp, NEXP * sizeof(int32_t)));
        CK(cudaMalloc(&d_act_off, NEXP * sizeof(int32_t)));
        CK(cudaMalloc(&d_act_cnt, NEXP * sizeof(int32_t)));
        CK(cudaMalloc(&d_grp_tk, (size_t) B_m * TOPK * sizeof(int32_t)));
        CK(cudaMalloc(&d_grp_w, (size_t) B_m * TOPK * sizeof(float)));

        // Decode B=1 parity (t = 0, both separate & fused-Q8_1-out)
        CK(cudaMemset(d_upd, 0, (size_t) B_m * STRIDE * sizeof(float)));
        k_quantize_q8_1_batch<<<dim3((EXP_UP_NB + 3) / 4, 1), 128>>>(d_lat, d_lat_xq, d_lat_xd, MOE_LATENT, EXP_UP_NB);
        k_mxfp4_moe_up_relu2_q8_decode<<<dim3((FF_EXP_CARD + 15) / 16, TOPK), 256>>>(d_ep_up, d_tids, d_lat_xq, d_lat_xd, d_moeh);
        k_quantize_q8_1_batch<<<dim3((EXP_DN_NB + 3) / 4, TOPK), 128>>>(d_moeh, d_h_xq, d_h_xd, FF_EXP_CARD, EXP_DN_NB);
        k_mxfp4_moe_down_q8_decode_parts<<<dim3((MOE_LATENT + 7) / 8, 5), 128>>>(d_ep_dn, d_tids, d_tws, d_h_xq, d_h_xd, d_dn_part);
        k_mxfp4_moe_down_reduce<5><<<(MOE_LATENT + 255) / 256, 256>>>(d_dn_part, d_upd, STRIDE);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_dec(STRIDE);
        CK(cudaMemcpy(got_dec.data(), d_upd, STRIDE * sizeof(float), cudaMemcpyDeviceToHost));

        CK(cudaMemset(d_upd, 0, (size_t) B_m * STRIDE * sizeof(float)));
        k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3(FF_EXP_CARD / 32, TOPK), 256>>>(d_ep_up, d_tids, d_lat_xq, d_lat_xd, d_h_xq, d_h_xd);
        k_mxfp4_moe_down_q8_decode_parts<<<dim3((MOE_LATENT + 7) / 8, 5), 128>>>(d_ep_dn, d_tids, d_tws, d_h_xq, d_h_xd, d_dn_part);
        k_mxfp4_moe_down_reduce<5><<<(MOE_LATENT + 255) / 256, 256>>>(d_dn_part, d_upd, STRIDE);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_dec_fused(STRIDE);
        CK(cudaMemcpy(got_dec_fused.data(), d_upd, STRIDE * sizeof(float), cudaMemcpyDeviceToHost));

        // Expert-Grouped Prefill parity (B_m = 4)
        CK(cudaMemset(d_moeh, 0, (size_t) B_m * TOPK * FF_EXP_CARD * sizeof(float)));
        k_quantize_q8_1_batch<<<dim3((EXP_UP_NB + 3) / 4, B_m), 128>>>(d_lat, d_lat_xq, d_lat_xd, MOE_LATENT, EXP_UP_NB);
        k_moe_group_tokens<<<1, NEXP>>>(d_tids, d_tws, B_m * TOPK, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_grp_w);
        k_mxfp4_moe_up_grouped<<<dim3((FF_EXP_CARD + 7) / 8, NEXP), 128>>>(d_ep_up, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_lat_xq, d_lat_xd, d_moeh);
        k_quantize_q8_1_batch<<<dim3((EXP_DN_NB + 3) / 4, B_m * TOPK), 128>>>(d_moeh, d_h_xq, d_h_xd, FF_EXP_CARD, EXP_DN_NB);
        k_zero_moe_upd<<<dim3((MOE_LATENT + 255) / 256, B_m), 256>>>(d_upd, STRIDE);
        k_mxfp4_moe_down_grouped<<<dim3((MOE_LATENT + 7) / 8, NEXP), 128>>>(d_ep_dn, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_grp_w, d_h_xq, d_h_xd, d_upd, STRIDE);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_grp((size_t) B_m * STRIDE);
        CK(cudaMemcpy(got_grp.data(), d_upd, got_grp.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Direct-Q8 Expert-Grouped Prefill parity (eliminates FP32 moe_h)
        CK(cudaMemset(d_h_xq, 0, (size_t) B_m * TOPK * FF_EXP_CARD));
        CK(cudaMemset(d_h_xd, 0, (size_t) B_m * TOPK * EXP_DN_NB * sizeof(float)));
        k_mxfp4_moe_up_q8_grouped<<<dim3(FF_EXP_CARD / 32, NEXP), 256>>>(
            d_ep_up, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_lat_xq, d_lat_xd, d_h_xq, d_h_xd);
        k_zero_moe_upd<<<dim3((MOE_LATENT + 255) / 256, B_m), 256>>>(d_upd, STRIDE);
        k_mxfp4_moe_down_grouped<<<dim3((MOE_LATENT + 7) / 8, NEXP), 128>>>(
            d_ep_dn, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_grp_w, d_h_xq, d_h_xd, d_upd, STRIDE);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_grp_q8((size_t) B_m * STRIDE);
        CK(cudaMemcpy(got_grp_q8.data(), d_upd, got_grp_q8.size() * sizeof(float), cudaMemcpyDeviceToHost));

        RmsCheck rc_dec("dec", 0.015);
        RmsCheck rc_fused("fused", 0.015);
        RmsCheck rc_grp("grp", 0.015);
        RmsCheck rc_grp_q8("grp_q8", 0.015);
        for (int t = 0; t < B_m; ++t) {
            std::vector<double> ref_out(MOE_LATENT, 0.0);
            for (int k = 0; k < TOPK; ++k) {
                int e = h_tids[t * TOPK + k];
                std::vector<float> hc(FF_EXP_CARD);
                for (int r = 0; r < FF_EXP_CARD; ++r) {
                    hc[r] = clamped_relu_sqr(dot_mxfp4_f32_host(raw_up[e].data() + (size_t) r * EXP_UP_ROW_BYTES, h_lat.data() + t * MOE_LATENT, MOE_LATENT));
                }
                for (int r = 0; r < MOE_LATENT; ++r) {
                    ref_out[r] += (double) h_tws[t * TOPK + k] * (double) dot_mxfp4_f32_host(raw_dn[e].data() + (size_t) r * EXP_DN_ROW_BYTES, hc.data(), FF_EXP_CARD);
                }
            }
            for (int r = 0; r < MOE_LATENT; ++r) {
                if (t == 0) {
                    rc_dec.add(got_dec[N + r], ref_out[r]);
                    rc_fused.add(got_dec_fused[N + r], ref_out[r]);
                }
                rc_grp.add(got_grp[(size_t) t * STRIDE + N + r], ref_out[r]);
                rc_grp_q8.add(got_grp_q8[(size_t) t * STRIDE + N + r], ref_out[r]);
            }
        }
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        for (const bool tile_256 : {false, true}) {   // the default kernels, then those of FNX_NC_FAST=1
            if (!strata_wmma_gfx11_device()) break;
            // WMMA FP16 Grouped MXFP4 parity: small cnt <= 4 and multi-tile cnt = 70 > 64
            __half* d_lat_f16 = nullptr;
            __half* d_h_f16 = nullptr;
            const int B_wm = 70;
            CK(cudaMalloc(&d_lat_f16, (size_t) B_wm * MOE_LATENT * sizeof(__half)));
            CK(cudaMalloc(&d_h_f16, (size_t) B_wm * TOPK * FF_EXP_CARD * sizeof(__half)));

            // Case A: B_m = 4 (cnt <= 4 per expert)
            k_f32_to_f16_batch<<<(B_m * MOE_LATENT + 255) / 256, 256>>>(d_lat, d_lat_f16, B_m * MOE_LATENT);
            k_moe_group_tokens<<<1, NEXP>>>(d_tids, d_tws, B_m * TOPK, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_grp_w);
            if (tile_256) {
                k_mxfp4_moe_wmma_tile<true><<<dim3(FF_EXP_CARD / MOE_TILE_ROWS, NEXP), 256>>>(
                    d_ep_up, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, nullptr, d_lat_f16, d_h_f16, nullptr, 0);
            } else {
                k_mxfp4_moe_up_wmma_f16_grouped<<<dim3(FF_EXP_CARD / 64, NEXP), 256>>>(
                    d_ep_up, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_lat_f16, d_h_f16);
            }
            k_zero_moe_upd<<<dim3((MOE_LATENT + 255) / 256, B_m), 256>>>(d_upd, STRIDE);
            if (tile_256) {
                k_mxfp4_moe_wmma_tile<false><<<dim3(MOE_LATENT / MOE_TILE_ROWS, NEXP), 256>>>(
                    d_ep_dn, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_grp_w, d_h_f16, nullptr, d_upd, STRIDE);
            } else {
                k_mxfp4_moe_down_wmma_f16_grouped<<<dim3(MOE_LATENT / 64, NEXP), 256>>>(
                    d_ep_dn, d_n_act, d_act_exp, d_act_off, d_act_cnt, d_grp_tk, d_grp_w, d_h_f16, d_upd, STRIDE);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> got_wm_sm((size_t) B_m * STRIDE);
            CK(cudaMemcpy(got_wm_sm.data(), d_upd, got_wm_sm.size() * sizeof(float), cudaMemcpyDeviceToHost));
            RmsCheck rc_wm("wm", 0.001);
            for (int t = 0; t < B_m; ++t) {
                std::vector<double> ref_out(MOE_LATENT, 0.0);
                for (int k = 0; k < TOPK; ++k) {
                    int e = h_tids[t * TOPK + k];
                    std::vector<float> hc(FF_EXP_CARD);
                    for (int r = 0; r < FF_EXP_CARD; ++r) {
                        hc[r] = clamped_relu_sqr(dot_mxfp4_f32_host(raw_up[e].data() + (size_t) r * EXP_UP_ROW_BYTES, h_lat.data() + t * MOE_LATENT, MOE_LATENT));
                    }
                    for (int r = 0; r < MOE_LATENT; ++r) {
                        ref_out[r] += (double) h_tws[t * TOPK + k] * (double) dot_mxfp4_f32_host(raw_dn[e].data() + (size_t) r * EXP_DN_ROW_BYTES, hc.data(), FF_EXP_CARD);
                    }
                }
                for (int r = 0; r < MOE_LATENT; ++r) {
                    rc_wm.add(got_wm_sm[(size_t) t * STRIDE + N + r], ref_out[r]);
                }
            }

            // Case B: B_wm = 70 with all 70 tokens routed to expert 0 (multi-tile cnt = 70 > 64)
            std::vector<float> h_lat70((size_t) B_wm * MOE_LATENT);
            for (auto& v : h_lat70) v = dist(rng);
            std::vector<int32_t> h_tids70((size_t) B_wm * TOPK);
            std::vector<float> h_tws70((size_t) B_wm * TOPK);
            for (int t = 0; t < B_wm; ++t) {
                for (int k = 0; k < TOPK; ++k) {
                    h_tids70[t * TOPK + k] = (k == 0) ? 0 : (((t * 3 + k) % (N_TEST_EXP - 1)) + 1);
                    h_tws70[t * TOPK + k] = 0.25f;
                }
            }
            float* d_lat70 = nullptr; int32_t* d_tids70 = nullptr; float* d_tws70 = nullptr;
            int32_t* d_grp_tk70 = nullptr; float* d_grp_w70 = nullptr; float* d_upd70 = nullptr;
            int32_t* d_n_tiles = nullptr; int32_t* d_tile_exp = nullptr; int32_t* d_tile_off = nullptr; int32_t* d_tile_cnt = nullptr;
            const int max_tiles70 = (B_wm * TOPK + 63) / 64 + NEXP;
            CK(cudaMalloc(&d_lat70, h_lat70.size() * sizeof(float)));
            CK(cudaMalloc(&d_tids70, h_tids70.size() * sizeof(int32_t)));
            CK(cudaMalloc(&d_tws70, h_tws70.size() * sizeof(float)));
            CK(cudaMalloc(&d_grp_tk70, (size_t) B_wm * TOPK * sizeof(int32_t)));
            CK(cudaMalloc(&d_grp_w70, (size_t) B_wm * TOPK * sizeof(float)));
            CK(cudaMalloc(&d_upd70, (size_t) B_wm * STRIDE * sizeof(float)));
            CK(cudaMalloc(&d_n_tiles, sizeof(int32_t)));
            CK(cudaMalloc(&d_tile_exp, MOE_MAX_TILES * sizeof(int32_t)));
            CK(cudaMalloc(&d_tile_off, MOE_MAX_TILES * sizeof(int32_t)));
            CK(cudaMalloc(&d_tile_cnt, MOE_MAX_TILES * sizeof(int32_t)));
            CK(cudaMemcpy(d_lat70, h_lat70.data(), h_lat70.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tids70, h_tids70.data(), h_tids70.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tws70, h_tws70.data(), h_tws70.size() * sizeof(float), cudaMemcpyHostToDevice));

            k_f32_to_f16_batch<<<(B_wm * MOE_LATENT + 255) / 256, 256>>>(d_lat70, d_lat_f16, B_wm * MOE_LATENT);
            k_moe_group_tokens<<<1, NEXP>>>(
                d_tids70, d_tws70, B_wm * TOPK, d_n_act, d_act_exp, d_act_off, d_act_cnt,
                d_grp_tk70, d_grp_w70, nullptr, d_n_tiles, d_tile_exp, d_tile_off, d_tile_cnt);
            if (tile_256) {
                k_mxfp4_moe_wmma_tile<true><<<dim3(FF_EXP_CARD / MOE_TILE_ROWS, max_tiles70), 256>>>(
                    d_ep_up, d_n_tiles, d_tile_exp, d_tile_off, d_tile_cnt, d_grp_tk70, nullptr, d_lat_f16, d_h_f16, nullptr, 0);
            } else {
                k_mxfp4_moe_up_wmma_f16_grouped<<<dim3(FF_EXP_CARD / 64, max_tiles70), 256>>>(
                    d_ep_up, d_n_tiles, d_tile_exp, d_tile_off, d_tile_cnt, d_grp_tk70, d_lat_f16, d_h_f16);
            }
            k_zero_moe_upd<<<dim3((MOE_LATENT + 255) / 256, B_wm), 256>>>(d_upd70, STRIDE);
            if (tile_256) {
                k_mxfp4_moe_wmma_tile<false><<<dim3(MOE_LATENT / MOE_TILE_ROWS, max_tiles70), 256>>>(
                    d_ep_dn, d_n_tiles, d_tile_exp, d_tile_off, d_tile_cnt, d_grp_tk70, d_grp_w70, d_h_f16, nullptr, d_upd70, STRIDE);
            } else {
                k_mxfp4_moe_down_wmma_f16_grouped<<<dim3(MOE_LATENT / 64, max_tiles70), 256>>>(
                    d_ep_dn, d_n_tiles, d_tile_exp, d_tile_off, d_tile_cnt, d_grp_tk70, d_grp_w70, d_h_f16, d_upd70, STRIDE);
            }
            CK(cudaDeviceSynchronize());
            int32_t h_n_act = 0, h_n_tiles = 0;
            CK(cudaMemcpy(&h_n_act, d_n_act, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&h_n_tiles, d_n_tiles, sizeof(int32_t), cudaMemcpyDeviceToHost));
            assert(h_n_tiles > h_n_act);
            std::vector<float> got_wm70((size_t) B_wm * STRIDE);
            CK(cudaMemcpy(got_wm70.data(), d_upd70, got_wm70.size() * sizeof(float), cudaMemcpyDeviceToHost));
            RmsCheck rc_wm70("wm70", 0.001);
            for (int t : {0, 15, 63, 64, 69}) {
                std::vector<double> ref_out(MOE_LATENT, 0.0);
                for (int k = 0; k < TOPK; ++k) {
                    int e = h_tids70[t * TOPK + k];
                    std::vector<float> hc(FF_EXP_CARD);
                    for (int r = 0; r < FF_EXP_CARD; ++r) {
                        hc[r] = clamped_relu_sqr(dot_mxfp4_f32_host(raw_up[e].data() + (size_t) r * EXP_UP_ROW_BYTES, h_lat70.data() + t * MOE_LATENT, MOE_LATENT));
                    }
                    for (int r = 0; r < MOE_LATENT; ++r) {
                        ref_out[r] += (double) h_tws70[t * TOPK + k] * (double) dot_mxfp4_f32_host(raw_dn[e].data() + (size_t) r * EXP_DN_ROW_BYTES, hc.data(), FF_EXP_CARD);
                    }
                }
                for (int r = 0; r < MOE_LATENT; ++r) {
                    rc_wm70.add(got_wm70[(size_t) t * STRIDE + N + r], ref_out[r]);
                }
            }
            CK(cudaFree(d_lat70)); CK(cudaFree(d_tids70)); CK(cudaFree(d_tws70));
            CK(cudaFree(d_grp_tk70)); CK(cudaFree(d_grp_w70)); CK(cudaFree(d_upd70));
            CK(cudaFree(d_n_tiles)); CK(cudaFree(d_tile_exp)); CK(cudaFree(d_tile_off)); CK(cudaFree(d_tile_cnt));
            CK(cudaFree(d_lat_f16)); CK(cudaFree(d_h_f16));
            std::printf("  [PASS] GPU WMMA FP16 Grouped MXFP4 MoE (cnt<=4 & flattened cnt=70>64) vs CPU FP64 parity\n");
        }
#endif
        CK(cudaFree(d_lat_xq)); CK(cudaFree(d_lat_xd)); CK(cudaFree(d_h_xq)); CK(cudaFree(d_h_xd));
        CK(cudaFree(d_dn_part)); CK(cudaFree(d_n_act)); CK(cudaFree(d_act_exp)); CK(cudaFree(d_act_off));
        CK(cudaFree(d_act_cnt)); CK(cudaFree(d_grp_tk)); CK(cudaFree(d_grp_w));
    }

    // 2c. Full B=1 Decode MoE Prep + Fused Router/Shexp-Down + Routed MXFP4 vs CPU FP64 parity
    {
        std::vector<float> h_sc(N), h_gw((size_t) NEXP * N), h_gb(NEXP);
        std::vector<float> h_sh_up((size_t) FF_SH_CARD * N), h_sh_dn((size_t) N * FF_SH_CARD), h_lat_dn((size_t) MOE_LATENT * N);
        for (auto& v : h_sc) v = dist(rng) * 0.5f;
        for (auto& v : h_gw) v = dist(rng) * 0.2f;
        for (int e = 0; e < NEXP; ++e) h_gb[e] = (e < 64) ? 0.5f : ((e % 7 == 0) ? 0.25f : -0.1f);
        for (auto& v : h_sh_up) v = dist(rng) * 0.4f;
        for (auto& v : h_sh_dn) v = dist(rng) * 0.4f;
        for (auto& v : h_lat_dn) v = dist(rng) * 0.4f;

        std::vector<uint8_t> raw_sh_up, raw_sh_dn, raw_lat_dn;
        std::vector<int8_t> sh_up_q, sh_dn_q, lat_dn_q;
        std::vector<uint16_t> sh_up_d, sh_dn_d, lat_dn_d;
        quantize_q8_host(h_sh_up.data(), FF_SH_CARD, N, raw_sh_up, sh_up_q, sh_up_d);
        quantize_q8_host(h_sh_dn.data(), N, FF_SH_CARD, raw_sh_dn, sh_dn_q, sh_dn_d);
        quantize_q8_host(h_lat_dn.data(), MOE_LATENT, N, raw_lat_dn, lat_dn_q, lat_dn_d);

        std::vector<uint16_t> h_gw16(h_gw.size());
        for (size_t i = 0; i < h_gw.size(); ++i) h_gw16[i] = fp32_to_fp16_host(h_gw[i]);

        float *d_sc_v = nullptr, *d_gb = nullptr, *d_rlg = nullptr, *d_rprob = nullptr;
        uint16_t* d_gw = nullptr;
        int8_t *d_sc_xq = nullptr, *d_sh_up_q = nullptr, *d_sh_dn_q = nullptr, *d_lat_dn_q = nullptr;
        uint16_t *d_sh_up_d = nullptr, *d_sh_dn_d = nullptr, *d_lat_dn_d = nullptr;
        int8_t *d_sh_xq = nullptr, *d_lat_xq = nullptr, *d_h_xq = nullptr;
        float *d_sc_xd = nullptr, *d_sh_xd = nullptr, *d_lat_xd = nullptr, *d_h_xd = nullptr;
        int32_t *d_out_ids = nullptr; float *d_out_w = nullptr, *d_dn_part = nullptr;

        CK(cudaMalloc(&d_sc_v, N * sizeof(float)));
        CK(cudaMalloc(&d_gw, h_gw16.size() * sizeof(uint16_t)));
        CK(cudaMalloc(&d_gb, NEXP * sizeof(float)));
        CK(cudaMalloc(&d_rlg, NEXP * sizeof(float)));
        CK(cudaMalloc(&d_rprob, NEXP * sizeof(float)));
        CK(cudaMalloc(&d_sc_xq, N)); CK(cudaMalloc(&d_sc_xd, (N / 32) * sizeof(float)));
        CK(cudaMalloc(&d_sh_up_q, sh_up_q.size())); CK(cudaMalloc(&d_sh_up_d, sh_up_d.size() * 2));
        CK(cudaMalloc(&d_sh_dn_q, sh_dn_q.size())); CK(cudaMalloc(&d_sh_dn_d, sh_dn_d.size() * 2));
        CK(cudaMalloc(&d_lat_dn_q, lat_dn_q.size())); CK(cudaMalloc(&d_lat_dn_d, lat_dn_d.size() * 2));
        CK(cudaMalloc(&d_sh_xq, FF_SH_CARD)); CK(cudaMalloc(&d_sh_xd, (FF_SH_CARD / 32) * sizeof(float)));
        CK(cudaMalloc(&d_lat_xq, MOE_LATENT)); CK(cudaMalloc(&d_lat_xd, EXP_UP_NB * sizeof(float)));
        CK(cudaMalloc(&d_h_xq, TOPK * FF_EXP_CARD)); CK(cudaMalloc(&d_h_xd, TOPK * EXP_DN_NB * sizeof(float)));
        CK(cudaMalloc(&d_out_ids, TOPK * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_w, TOPK * sizeof(float)));
        CK(cudaMalloc(&d_dn_part, 5 * MOE_LATENT * sizeof(float)));

        CK(cudaMemcpy(d_sc_v, h_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gw, h_gw16.data(), h_gw16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gb, h_gb.data(), NEXP * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_up_q, sh_up_q.data(), sh_up_q.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_up_d, sh_up_d.data(), sh_up_d.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_dn_q, sh_dn_q.data(), sh_dn_q.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_dn_d, sh_dn_d.data(), sh_dn_d.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lat_dn_q, lat_dn_q.data(), lat_dn_q.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lat_dn_d, lat_dn_d.data(), lat_dn_d.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_upd, 0, STRIDE * sizeof(float)));

        k_quantize_q8_1_batch<<<dim3((N / 32 + 3) / 4, 1), 128>>>(d_sc_v, d_sc_xq, d_sc_xd, N, N / 32);
        constexpr int PREP_BLKS = ((NEXP + 15) / 16) + (FF_SH_CARD / 32) + (MOE_LATENT / 32);
        k_moe_prep_3way_decode<<<PREP_BLKS, 256>>>(
            d_gw, d_gb, d_sc_v, false, d_rlg, d_rprob,
            d_sh_up_q, d_sh_up_d, d_sc_xq, d_sc_xd, d_sh_xq, d_sh_xd,
            d_lat_dn_q, d_lat_dn_d, d_sc_xq, d_sc_xd, d_lat_xq, d_lat_xd);
        k_router_topk_and_shexp_down_decode<<<1 + (N / 16), 256>>>(
            d_rlg, d_rprob, true, EXPERT_SCALE, d_out_ids, d_out_w,
            d_sh_dn_q, d_sh_dn_d, d_sh_xq, d_sh_xd, d_upd);
        k_mxfp4_moe_up_relu2_q8_out_decode<<<dim3(FF_EXP_CARD / 32, TOPK), 256>>>(
            d_ep_up, d_out_ids, d_lat_xq, d_lat_xd, d_h_xq, d_h_xd);
        k_mxfp4_moe_down_q8_decode_parts<<<dim3((MOE_LATENT + 7) / 8, 5), 128>>>(
            d_ep_dn, d_out_ids, d_out_w, d_h_xq, d_h_xd, d_dn_part);
        k_mxfp4_moe_down_reduce<5><<<(MOE_LATENT + 255) / 256, 256>>>(d_dn_part, d_upd, STRIDE);
        CK(cudaDeviceSynchronize());

        std::vector<int32_t> got_ids(TOPK);
        std::vector<float> got_w(TOPK), got_full_upd(STRIDE);
        CK(cudaMemcpy(got_ids.data(), d_out_ids, TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_w.data(), d_out_w, TOPK * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_full_upd.data(), d_upd, STRIDE * sizeof(float), cudaMemcpyDeviceToHost));

        // CPU FP64 Router reference
        struct ExpCand { double sc; double p; int e; };
        std::vector<ExpCand> cands(NEXP);
        for (int e = 0; e < NEXP; ++e) {
            double dot = 0.0;
            for (int i = 0; i < N; ++i) dot += (double) fp16_to_fp32_host(h_gw16[(size_t) e * N + i]) * (double) h_sc[i];
            double p = 1.0 / (1.0 + std::exp(-dot));
            cands[e] = {p + (double) h_gb[e], p, e};
        }
        std::stable_sort(cands.begin(), cands.end(), [](const ExpCand& a, const ExpCand& b) {
            if (a.sc != b.sc) return a.sc > b.sc;
            return a.e < b.e;
        });
        double wsum = 0.0;
        for (int k = 0; k < TOPK; ++k) wsum += cands[k].p;
        if (!(wsum > 6.103515625e-5)) wsum = 6.103515625e-5;
        for (int k = 0; k < TOPK; ++k) {
            assert(got_ids[k] == cands[k].e);
            double exp_w = (cands[k].p / wsum) * (double) EXPERT_SCALE;
            assert(approx(got_w[k], exp_w, 1e-4, 1e-4));
        }

        // CPU FP64 Shared-Expert reference -> upd[0..N-1]
        std::vector<float> sh_h(FF_SH_CARD);
        for (int j = 0; j < FF_SH_CARD; ++j) {
            sh_h[j] = clamped_relu_sqr((float) dot_q8_0_f32_host(raw_sh_up.data() + (size_t) j * (N / 32) * 34, h_sc.data(), N));
        }
        RmsCheck rc_sh("sh", 0.015);
        for (int r = 0; r < N; ++r) {
            double ref_sh = dot_q8_0_f32_host(raw_sh_dn.data() + (size_t) r * (FF_SH_CARD / 32) * 34, sh_h.data(), FF_SH_CARD);
            rc_sh.add(got_full_upd[r], ref_sh);
        }

        // CPU FP64 Routed-MoE reference -> upd[N..N+MOE_LATENT-1]
        std::vector<float> lat_vec(MOE_LATENT);
        for (int j = 0; j < MOE_LATENT; ++j) {
            lat_vec[j] = (float) dot_q8_0_f32_host(raw_lat_dn.data() + (size_t) j * (N / 32) * 34, h_sc.data(), N);
        }
        std::vector<double> ref_moe(MOE_LATENT, 0.0);
        for (int k = 0; k < TOPK; ++k) {
            int e = got_ids[k] % N_TEST_EXP;
            std::vector<float> hc(FF_EXP_CARD);
            for (int r = 0; r < FF_EXP_CARD; ++r) {
                hc[r] = clamped_relu_sqr(dot_mxfp4_f32_host(raw_up[e].data() + (size_t) r * EXP_UP_ROW_BYTES, lat_vec.data(), MOE_LATENT));
            }
            for (int r = 0; r < MOE_LATENT; ++r) {
                ref_moe[r] += (double) got_w[k] * (double) dot_mxfp4_f32_host(raw_dn[e].data() + (size_t) r * EXP_DN_ROW_BYTES, hc.data(), FF_EXP_CARD);
            }
        }
        RmsCheck rc_moe("moe", 0.015);
        for (int r = 0; r < MOE_LATENT; ++r) {
            rc_moe.add(got_full_upd[N + r], ref_moe[r]);
        }

        CK(cudaFree(d_sc_v)); CK(cudaFree(d_gw)); CK(cudaFree(d_gb)); CK(cudaFree(d_rlg)); CK(cudaFree(d_rprob));
        CK(cudaFree(d_sc_xq)); CK(cudaFree(d_sc_xd));
        CK(cudaFree(d_sh_up_q)); CK(cudaFree(d_sh_up_d));
        CK(cudaFree(d_sh_dn_q)); CK(cudaFree(d_sh_dn_d));
        CK(cudaFree(d_lat_dn_q)); CK(cudaFree(d_lat_dn_d));
        CK(cudaFree(d_sh_xq)); CK(cudaFree(d_sh_xd));
        CK(cudaFree(d_lat_xq)); CK(cudaFree(d_lat_xd));
        CK(cudaFree(d_h_xq)); CK(cudaFree(d_h_xd));
        CK(cudaFree(d_out_ids)); CK(cudaFree(d_out_w)); CK(cudaFree(d_dn_part));
    }

    CK(cudaFree(d_pool)); CK(cudaFree(d_ep_up)); CK(cudaFree(d_ep_dn));
    CK(cudaFree(d_tids)); CK(cudaFree(d_tws)); CK(cudaFree(d_lat)); CK(cudaFree(d_moeh)); CK(cudaFree(d_upd));
    std::printf("  [PASS] GPU Split-MXFP4 MoE (native + sudot4 decode + grouped prefill) & Router vs CPU FP64 parity\n");
}

void test_gpu_gdp_and_mqa_indexer() {
    CK(cudaSetDevice(0));
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    // 1. GDP Conv1D+SiLU + Recurrent r=3 step: GPU (B=16) vs exact CPU FP64 reference!
    const int Bg = 16;
    std::vector<float> h_conv_w(GDP_C_CARD * GDP_K), h_qkv(Bg * GDP_C_CARD);
    std::vector<float> h_alpha(Bg * GDP_H_CARD), h_beta(Bg * GDP_R * GDP_H_CARD), h_gate(Bg * GDP_H_CARD * GDP_V);
    std::vector<float> h_a(GDP_H_CARD), h_dtb(GDP_H_CARD), h_sn(GDP_H_CARD * GDP_V);
    for (auto& v : h_conv_w) v = dist(rng);
    for (auto& v : h_qkv) v = dist(rng);
    for (auto& v : h_alpha) v = dist(rng);
    for (auto& v : h_beta) v = dist(rng);
    for (auto& v : h_gate) v = dist(rng);
    for (auto& v : h_a) v = -std::fabs(dist(rng)) - 0.1f;
    for (auto& v : h_dtb) v = dist(rng);
    for (auto& v : h_sn) v = dist(rng) + 1.0f;

    float *d_cs = nullptr, *d_cw = nullptr, *d_qkv = nullptr, *d_mix = nullptr;
    float *d_al = nullptr, *d_be = nullptr, *d_ga = nullptr, *d_a = nullptr, *d_dtb = nullptr, *d_sn = nullptr;
    float *d_st = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_cs, 3 * GDP_C_CARD * 4)); CK(cudaMemset(d_cs, 0, 3 * GDP_C_CARD * 4));
    CK(cudaMalloc(&d_cw, h_conv_w.size() * 4));
    CK(cudaMalloc(&d_qkv, h_qkv.size() * 4));
    CK(cudaMalloc(&d_mix, h_qkv.size() * 4));
    CK(cudaMalloc(&d_al, h_alpha.size() * 4));
    CK(cudaMalloc(&d_be, h_beta.size() * 4));
    CK(cudaMalloc(&d_ga, h_gate.size() * 4));
    CK(cudaMalloc(&d_a, h_a.size() * 4));
    CK(cudaMalloc(&d_dtb, h_dtb.size() * 4));
    CK(cudaMalloc(&d_sn, h_sn.size() * 4));
    CK(cudaMalloc(&d_st, GDP_H_CARD * GDP_D * GDP_V * 4)); CK(cudaMemset(d_st, 0, GDP_H_CARD * GDP_D * GDP_V * 4));
    CK(cudaMalloc(&d_out, h_gate.size() * 4));

    CK(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_al, h_alpha.data(), h_alpha.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_be, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ga, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dtb, h_dtb.data(), h_dtb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sn, h_sn.data(), h_sn.size() * 4, cudaMemcpyHostToDevice));

    k_gdp_conv1d_silu_batch<<<(GDP_C_CARD + 255) / 256, 256>>>(d_cs, d_cw, d_qkv, d_mix, GDP_C_CARD, Bg);
    k_gdp_step_batch<<<GDP_H_CARD, dim3(64, 4)>>>(d_mix, d_al, d_be, d_ga, d_a, d_dtb, d_sn, RMS_EPS, -20.0f, d_st, d_out, Bg);
    CK(cudaDeviceSynchronize());

    std::vector<float> got_out(h_gate.size()), got_st(GDP_H_CARD * GDP_D * GDP_V);
    CK(cudaMemcpy(got_out.data(), d_out, got_out.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_st.data(), d_st, got_st.size() * 4, cudaMemcpyDeviceToHost));

    // CPU FP64 reference
    std::vector<double> c_cs(3 * GDP_C_CARD, 0.0), c_st(GDP_H_CARD * GDP_D * GDP_V, 0.0), c_out(h_gate.size(), 0.0);
    for (int t = 0; t < Bg; ++t) {
        std::vector<double> mix(GDP_C_CARD);
        for (int c = 0; c < GDP_C_CARD; ++c) {
            double s0 = c_cs[0 * GDP_C_CARD + c], s1 = c_cs[1 * GDP_C_CARD + c], s2 = c_cs[2 * GDP_C_CARD + c];
            double s3 = h_qkv[t * GDP_C_CARD + c];
            double acc = s0 * h_conv_w[c * 4 + 0] + s1 * h_conv_w[c * 4 + 1] + s2 * h_conv_w[c * 4 + 2] + s3 * h_conv_w[c * 4 + 3];
            mix[c] = acc / (1.0 + std::exp(-acc));
            c_cs[0 * GDP_C_CARD + c] = s1; c_cs[1 * GDP_C_CARD + c] = s2; c_cs[2 * GDP_C_CARD + c] = s3;
        }
        const int base_k = GDP_H_CARD * GDP_D;
        const int base_v = base_k + GDP_R * GDP_H_CARD * GDP_D;
        for (int h = 0; h < GDP_H_CARD; ++h) {
            double q[GDP_D], nq = 0.0;
            for (int i = 0; i < GDP_D; ++i) { q[i] = mix[h * GDP_D + i]; nq += q[i] * q[i]; }
            double inv_q = 1.0 / std::sqrt(nq + GDP_L2_EPS) / std::sqrt((double) GDP_D);
            for (int i = 0; i < GDP_D; ++i) q[i] *= inv_q;
            double k[GDP_R][GDP_D];
            for (int j = 0; j < GDP_R; ++j) {
                double nk = 0.0;
                for (int i = 0; i < GDP_D; ++i) {
                    k[j][i] = mix[base_k + (j * GDP_H_CARD + h) * GDP_D + i];
                    nk += k[j][i] * k[j][i];
                }
                double inv_k = 1.0 / std::sqrt(nk + GDP_L2_EPS);
                for (int i = 0; i < GDP_D; ++i) k[j][i] *= inv_k;
            }
            double x = h_alpha[t * GDP_H_CARD + h] + h_dtb[h];
            double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
            double g = std::max(-20.0, std::min(0.0, sp * h_a[h]));
            double decay = std::exp(g);
            double* S = c_st.data() + h * GDP_D * GDP_V;
            for (int j = 0; j < GDP_R; ++j) {
                double bj = 1.0 / (1.0 + std::exp(-h_beta[t * GDP_R * GDP_H_CARD + j * GDP_H_CARD + h]));
                for (int col = 0; col < GDP_V; ++col) {
                    double vj = mix[base_v + (j * GDP_H_CARD + h) * GDP_V + col];
                    double pred = 0.0;
                    for (int r = 0; r < GDP_D; ++r) {
                        if (j == 0) S[r * GDP_V + col] *= decay;
                        pred += S[r * GDP_V + col] * k[j][r];
                    }
                    double delta = bj * (vj - pred);
                    for (int r = 0; r < GDP_D; ++r) S[r * GDP_V + col] += k[j][r] * delta;
                }
            }
            double gated[GDP_V], ss = 0.0;
            for (int col = 0; col < GDP_V; ++col) {
                double ov = 0.0;
                for (int r = 0; r < GDP_D; ++r) ov += S[r * GDP_V + col] * q[r];
                double gv = h_gate[t * GDP_H_CARD * GDP_V + h * GDP_V + col];
                gated[col] = ov * (gv / (1.0 + std::exp(-gv)));
                ss += gated[col] * gated[col];
            }
            double inv_rms = 1.0 / std::sqrt(ss / GDP_V + RMS_EPS);
            for (int col = 0; col < GDP_V; ++col) {
                c_out[t * GDP_H_CARD * GDP_V + h * GDP_V + col] = gated[col] * inv_rms * h_sn[h * GDP_V + col];
            }
        }
    }
    for (size_t i = 0; i < got_out.size(); ++i) assert(approx(got_out[i], c_out[i], 1e-4, 1e-4));
    for (size_t i = 0; i < got_st.size(); ++i) assert(approx(got_st[i], c_st[i], 1e-4, 1e-4));

    // Also verify Wave32 192-block Barrier-Free GDP trio ([H, V, D] transposed state) vs CPU FP64
    CK(cudaMemset(d_cs, 0, 3 * GDP_C_CARD * 4));
    CK(cudaMemset(d_st, 0, GDP_H_CARD * GDP_D * GDP_V * 4));
    k_gdp_conv1d_silu_batch<<<(GDP_C_CARD + 255) / 256, 256>>>(d_cs, d_cw, d_qkv, d_mix, GDP_C_CARD, Bg);
    k_gdp_l2norm_batch<<<dim3(GDP_H_CARD * 4, Bg), 128>>>(d_mix, Bg);
    k_gdp_scan_wave32<<<dim3(GDP_H_CARD, GDP_V / 4), 128>>>(d_mix, d_al, d_be, d_a, d_dtb, -20.0f, d_st, d_out, Bg);
    k_gdp_out_norm_silu_batch<<<dim3(GDP_H_CARD, Bg), GDP_V>>>(d_out, d_ga, d_sn, RMS_EPS);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got_out.data(), d_out, got_out.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_st.data(), d_st, got_st.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got_out.size(); ++i) assert(approx(got_out[i], c_out[i], 1e-4, 1e-4));
    for (int h = 0; h < GDP_H_CARD; ++h) {
        for (int col = 0; col < GDP_V; ++col) {
            for (int r = 0; r < GDP_D; ++r) {
                float gv = got_st[(h * GDP_V + col) * GDP_D + r];
                double cv = c_st[(h * GDP_D + r) * GDP_V + col];
                assert(approx(gv, cv, 1e-4, 1e-4));
            }
        }
    }

    // Also verify k_gdp_fused_decode (all 16 sequential B=1 steps, direct Q8_1 output) vs CPU FP64!
    {
        CK(cudaMemset(d_cs, 0, 3 * GDP_C_CARD * 4));
        CK(cudaMemset(d_st, 0, GDP_H_CARD * GDP_D * GDP_V * 4));
        int8_t* d_fxq = nullptr; float* d_fxd = nullptr;
        CK(cudaMalloc(&d_fxq, GDP_H_CARD * GDP_V));
        CK(cudaMalloc(&d_fxd, GDP_H_CARD * 2 * sizeof(float)));
        std::vector<int8_t> h_fxq(GDP_H_CARD * GDP_V);
        std::vector<float> h_fxd(GDP_H_CARD * 2);
        for (int t = 0; t < Bg; ++t) {
            k_gdp_fused_decode<<<GDP_H_CARD, 512>>>(
                d_cs, d_cw,
                d_qkv + (size_t) t * GDP_C_CARD,
                d_al + (size_t) t * GDP_H_CARD,
                d_be + (size_t) t * GDP_R * GDP_H_CARD,
                d_a, d_dtb, -20.0f, d_st,
                d_ga + (size_t) t * GDP_H_CARD * GDP_V,
                d_sn, RMS_EPS, d_fxq, d_fxd);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h_fxq.data(), d_fxq, h_fxq.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_fxd.data(), d_fxd, h_fxd.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int h = 0; h < GDP_H_CARD; ++h) {
                for (int col = 0; col < GDP_V; ++col) {
                    float deq = (float) h_fxq[h * GDP_V + col] * h_fxd[h * 2 + (col >> 5)];
                    double ref = c_out[t * GDP_H_CARD * GDP_V + h * GDP_V + col];
                    assert(approx(deq, ref, 2e-2, 5e-3));
                }
            }
        }
        CK(cudaMemcpy(got_st.data(), d_st, got_st.size() * 4, cudaMemcpyDeviceToHost));
        for (int h = 0; h < GDP_H_CARD; ++h) {
            for (int col = 0; col < GDP_V; ++col) {
                for (int r = 0; r < GDP_D; ++r) {
                    float gv = got_st[(h * GDP_V + col) * GDP_D + r];
                    double cv = c_st[(h * GDP_D + r) * GDP_V + col];
                    assert(approx(gv, cv, 1e-4, 1e-4));
                }
            }
        }
        CK(cudaFree(d_fxq)); CK(cudaFree(d_fxd));
    }

    // 1c. Sequence-parallel GDP Conv1D+SiLU + StateUpdate parity (B_par = 70 vs sequential k_gdp_conv1d_silu_batch)
    {
        const int B_par = 70;
        std::vector<float> h_cs0(3 * GDP_C_CARD), h_qkv_par((size_t) B_par * GDP_C_CARD);
        for (auto& v : h_cs0) v = dist(rng) * 0.5f;
        for (auto& v : h_qkv_par) v = dist(rng) * 0.5f;
        float *d_qkv_p = nullptr, *d_mix_p = nullptr;
        CK(cudaMalloc(&d_qkv_p, h_qkv_par.size() * sizeof(float)));
        CK(cudaMalloc(&d_mix_p, h_qkv_par.size() * sizeof(float)));
        CK(cudaMemcpy(d_qkv_p, h_qkv_par.data(), h_qkv_par.size() * sizeof(float), cudaMemcpyHostToDevice));

        CK(cudaMemcpy(d_cs, h_cs0.data(), h_cs0.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_gdp_conv1d_silu_batch<<<(GDP_C_CARD + 255) / 256, 256>>>(d_cs, d_cw, d_qkv_p, d_mix_p, GDP_C_CARD, B_par);
        CK(cudaDeviceSynchronize());
        std::vector<float> ref_mix(h_qkv_par.size()), ref_cs(h_cs0.size());
        CK(cudaMemcpy(ref_mix.data(), d_mix_p, ref_mix.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ref_cs.data(), d_cs, ref_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CK(cudaMemcpy(d_cs, h_cs0.data(), h_cs0.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_gdp_conv1d_silu_par<<<dim3((GDP_C_CARD + 255) / 256, (B_par + 31) / 32), 256>>>(
            d_cs, d_cw, d_qkv_p, d_mix_p, GDP_C_CARD, B_par);
        k_gdp_conv_state_update<<<(GDP_C_CARD + 255) / 256, 256>>>(d_cs, d_qkv_p, GDP_C_CARD, B_par);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_mix(h_qkv_par.size()), got_cs(h_cs0.size());
        CK(cudaMemcpy(got_mix.data(), d_mix_p, got_mix.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_cs.data(), d_cs, got_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ref_mix.size(); ++i) assert(approx(got_mix[i], ref_mix[i], 1e-6, 1e-6));
        for (size_t i = 0; i < ref_cs.size(); ++i) assert(approx(got_cs[i], ref_cs[i], 1e-6, 1e-6));
        CK(cudaFree(d_qkv_p)); CK(cudaFree(d_mix_p));
    }

    // 1d. In-place tiled GDP Conv1D+SiLU parity (B = 1, 2, 16, 513 multi-tile + odd tail) vs CPU FP64
    {
        const int test_bs[] = {1, 2, 16, 513};
        for (int B_t : test_bs) {
            const int n_tiles = (B_t + GDP_CONV_BT - 1) / GDP_CONV_BT;
            std::vector<float> h_cs0(3 * GDP_C_CARD), h_qkv_t((size_t) B_t * GDP_C_CARD);
            for (auto& v : h_cs0) v = dist(rng) * 0.5f;
            for (auto& v : h_qkv_t) v = dist(rng) * 0.5f;
            // CPU FP64 reference
            std::vector<double> ref_out(h_qkv_t.size()), ref_cs(h_cs0.size());
            std::vector<float> h_cw_t(GDP_C_CARD * 4);
            CK(cudaMemcpy(h_cw_t.data(), d_cw, h_cw_t.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int c = 0; c < GDP_C_CARD; ++c) {
                double s0 = h_cs0[0 * GDP_C_CARD + c];
                double s1 = h_cs0[1 * GDP_C_CARD + c];
                double s2 = h_cs0[2 * GDP_C_CARD + c];
                const double w0 = h_cw_t[c * 4 + 0], w1 = h_cw_t[c * 4 + 1], w2 = h_cw_t[c * 4 + 2], w3 = h_cw_t[c * 4 + 3];
                for (int t = 0; t < B_t; ++t) {
                    const double x = h_qkv_t[(size_t) t * GDP_C_CARD + c];
                    const double y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
                    ref_out[(size_t) t * GDP_C_CARD + c] = y / (1.0 + std::exp(-y));
                    s0 = s1; s1 = s2; s2 = x;
                }
                ref_cs[0 * GDP_C_CARD + c] = s0;
                ref_cs[1 * GDP_C_CARD + c] = s1;
                ref_cs[2 * GDP_C_CARD + c] = s2;
            }
            float *d_qkv_t = nullptr, *d_halo_t = nullptr;
            CK(cudaMalloc(&d_qkv_t, h_qkv_t.size() * sizeof(float)));
            CK(cudaMalloc(&d_halo_t, (size_t) n_tiles * 3 * GDP_C_CARD * sizeof(float)));
            CK(cudaMemcpy(d_qkv_t, h_qkv_t.data(), h_qkv_t.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_cs, h_cs0.data(), h_cs0.size() * sizeof(float), cudaMemcpyHostToDevice));
            k_gdp_save_halos<<<(GDP_C_CARD + 255) / 256, 256>>>(d_qkv_t, B_t, n_tiles, d_cs, d_halo_t, GDP_C_CARD);
            k_gdp_conv1d_silu_tiled_inplace<<<dim3((GDP_C_CARD + 127) / 128, n_tiles), 128>>>(d_qkv_t, d_cw, d_halo_t, GDP_C_CARD, B_t);
            CK(cudaDeviceSynchronize());
            std::vector<float> got_out(h_qkv_t.size()), got_cs(h_cs0.size());
            CK(cudaMemcpy(got_out.data(), d_qkv_t, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_cs.data(), d_cs, got_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < got_out.size(); ++i) assert(approx(got_out[i], ref_out[i], 1e-5, 1e-5));
            for (size_t i = 0; i < got_cs.size(); ++i) assert(approx(got_cs[i], ref_cs[i], 1e-6, 1e-6));
            CK(cudaFree(d_qkv_t)); CK(cudaFree(d_halo_t));
        }
    }

    CK(cudaFree(d_cs)); CK(cudaFree(d_cw)); CK(cudaFree(d_qkv)); CK(cudaFree(d_mix));
    CK(cudaFree(d_al)); CK(cudaFree(d_be)); CK(cudaFree(d_ga)); CK(cudaFree(d_a));
    CK(cudaFree(d_dtb)); CK(cudaFree(d_sn)); CK(cudaFree(d_st)); CK(cudaFree(d_out));
    std::printf("  [PASS] GPU GDP Conv1D+SiLU + r=3 Recurrent Scan (legacy + wave32, B=16) vs CPU FP64 parity\n");

    // 2. MQA + Lightning Indexer parity
    const int n_kv = 2560, B_a = 8;
    std::vector<float> hk(n_kv * HD), hv(n_kv * HD), hki(n_kv * IDX_DIM), hq(B_a * N_HEAD_CARD * HD);
    std::vector<float> hqi(IDX_HEADS * IDX_DIM), hwi(IDX_HEADS);
    for (auto& v : hk) v = dist(rng);
    for (auto& v : hv) v = dist(rng);
    for (auto& v : hki) v = dist(rng);
    for (auto& v : hq) v = dist(rng);
    for (auto& v : hqi) v = dist(rng);
    for (auto& v : hwi) v = std::fabs(dist(rng)) + 0.05f;

    std::vector<__half> hkh(hk.size()), hvh(hv.size()), hkih(hki.size());
    for (size_t i = 0; i < hk.size(); ++i) hkh[i] = __float2half(hk[i]);
    for (size_t i = 0; i < hv.size(); ++i) hvh[i] = __float2half(hv[i]);
    for (size_t i = 0; i < hki.size(); ++i) hkih[i] = __float2half(hki[i]);

    __half *dk = nullptr, *dv = nullptr, *dki = nullptr;
    float *dq = nullptr, *dout = nullptr, *dqi = nullptr, *dwi = nullptr, *dsc = nullptr;
    CK(cudaMalloc(&dk, hkh.size() * 2)); CK(cudaMalloc(&dv, hvh.size() * 2)); CK(cudaMalloc(&dki, hkih.size() * 2));
    CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dout, hq.size() * 4));
    CK(cudaMalloc(&dqi, hqi.size() * 4)); CK(cudaMalloc(&dwi, hwi.size() * 4)); CK(cudaMalloc(&dsc, n_kv * 4));
    CK(cudaMemcpy(dk, hkh.data(), hkh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hvh.data(), hvh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dki, hkih.data(), hkih.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqi, hqi.data(), hqi.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dwi, hwi.data(), hwi.size() * 4, cudaMemcpyHostToDevice));

    k_indexer_scores<<<(n_kv + 3) / 4, 128>>>(dqi, dwi, dki, dsc, n_kv);
    k_mqa_attn<<<dim3(N_HEAD_CARD, B_a), 32>>>(dq, dk, dv, nullptr, 128, 0, dout);
    CK(cudaDeviceSynchronize());

    // Also test Split-KV FlashDecoding + GPU Radix Top-2048 vs CPU exact reference
    float *dp_out = nullptr, *dp_m = nullptr, *dp_l = nullptr, *d_att1 = nullptr;
    int32_t* d_topk_gpu = nullptr;
    CK(cudaMalloc(&dp_out, (size_t) N_HEAD_CARD * MQA_SPLIT_K * HD * 4));
    CK(cudaMalloc(&dp_m, (size_t) N_HEAD_CARD * MQA_SPLIT_K * 4));
    CK(cudaMalloc(&dp_l, (size_t) N_HEAD_CARD * MQA_SPLIT_K * 4));
    CK(cudaMalloc(&d_att1, (size_t) N_HEAD_CARD * HD * 4));
    CK(cudaMalloc(&d_topk_gpu, (size_t) IDX_TOP_K * 4));

    k_indexer_topk_batch<<<1, 512>>>(dsc, n_kv - 1, n_kv, d_topk_gpu);
    k_mqa_split_kv<<<dim3(N_HEAD_CARD, MQA_SPLIT_K), 32>>>(dq, dk, dv, nullptr, 129, dp_out, dp_m, dp_l);
    k_mqa_combine<<<N_HEAD_CARD, 256>>>(dp_out, dp_m, dp_l, d_att1);
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> g_topk(IDX_TOP_K);
    std::vector<float> g_att1(N_HEAD_CARD * HD);
    CK(cudaMemcpy(g_topk.data(), d_topk_gpu, IDX_TOP_K * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_att1.data(), d_att1, g_att1.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<float> g_sc(n_kv), g_att(hq.size());
    CK(cudaMemcpy(g_sc.data(), dsc, n_kv * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_att.data(), dout, g_att.size() * 4, cudaMemcpyDeviceToHost));

    // Verify GPU Radix Top-2048 selects the exact same score multiset / >= 2048th threshold as CPU sort
    std::vector<float> sorted_sc = g_sc;
    std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
    float kth_val = sorted_sc[IDX_TOP_K - 1];
    std::vector<uint8_t> seen_idx((size_t) n_kv, 0);
    int above = 0;
    for (int i = 0; i < IDX_TOP_K; ++i) {
        int idx = g_topk[i];
        assert(idx >= 0 && idx < n_kv && !seen_idx[(size_t) idx]);
        seen_idx[(size_t) idx] = 1;
        assert(g_sc[(size_t) idx] >= kth_val);
        if (g_sc[(size_t) idx] > kth_val) ++above;
    }
    int true_above = 0;
    for (float v : g_sc) if (v > kth_val) ++true_above;
    assert(above == true_above);

    for (size_t i = 0; i < g_att1.size(); ++i) assert(approx(g_att1[i], g_att[i], 1e-4, 1e-4));

    // Also verify k_indexer_topk_decode (distinct & tie-heavy scores), k_mqa_attn_shared (causal & sparse),
    // and k_mqa_split_kv_shared_decode<false/true> + k_mqa_combine_q8_decode vs CPU FP64!
    {
        auto verify_topk = [](const std::vector<int32_t>& got_tk, const std::vector<float>& sc_ref, int n) {
            std::vector<float> s_copy = sc_ref;
            std::sort(s_copy.begin(), s_copy.end(), std::greater<float>());
            float kth = s_copy[IDX_TOP_K - 1];
            std::vector<uint8_t> seen((size_t) n, 0);
            int above = 0;
            for (int i = 0; i < IDX_TOP_K; ++i) {
                int idx = got_tk[i];
                assert(idx >= 0 && idx < n && !seen[(size_t) idx]);
                seen[(size_t) idx] = 1;
                assert(sc_ref[(size_t) idx] >= kth);
                if (sc_ref[(size_t) idx] > kth) ++above;
            }
            int true_above = 0;
            for (float v : sc_ref) if (v > kth) ++true_above;
            assert(above == true_above);
        };

        int32_t *d_pos = nullptr, *d_topk_all = nullptr;
        int8_t* d_mqa_xq = nullptr; float *d_mqa_xd = nullptr, *d_dsc_tie = nullptr;
        CK(cudaMalloc(&d_pos, sizeof(int32_t)));
        CK(cudaMalloc(&d_topk_all, (size_t) 2 * IDX_TOP_K * sizeof(int32_t)));
        CK(cudaMalloc(&d_mqa_xq, (size_t) N_HEAD_CARD * HD));
        CK(cudaMalloc(&d_mqa_xd, (size_t) N_HEAD_CARD * 8 * sizeof(float)));
        CK(cudaMalloc(&d_dsc_tie, (size_t) n_kv * sizeof(float)));

        // 1) k_indexer_topk_decode distinct + tie-heavy
        int h_pos = n_kv - 1;
        CK(cudaMemcpy(d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        k_indexer_topk_decode<<<1, 1024>>>(dsc, d_pos, d_topk_gpu);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> dec_tk(IDX_TOP_K);
        CK(cudaMemcpy(dec_tk.data(), d_topk_gpu, IDX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        verify_topk(dec_tk, g_sc, n_kv);

        std::vector<float> h_tie(n_kv);
        for (int i = 0; i < n_kv; ++i) {
            if (i < 1600) h_tie[i] = 10.0f;
            else if (i < 2300) h_tie[i] = 3.5f; // 700-way tie spanning cutoff 2048!
            else h_tie[i] = -1.0f;
        }
        CK(cudaMemcpy(d_dsc_tie, h_tie.data(), h_tie.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_indexer_topk_decode<<<1, 1024>>>(d_dsc_tie, d_pos, d_topk_gpu);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(dec_tk.data(), d_topk_gpu, IDX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost));
        verify_topk(dec_tk, h_tie, n_kv);

        // 2) k_mqa_attn_shared causal (B_a=8, pos0=128)
        CK(cudaMemset(dout, 0, hq.size() * 4));
        k_mqa_attn_shared<<<B_a, 256>>>(dq, dk, dv, nullptr, 128, 0, dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> g_att_sh(hq.size());
        CK(cudaMemcpy(g_att_sh.data(), dout, g_att_sh.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < g_att.size(); ++i) assert(approx(g_att_sh[i], g_att[i], 1e-4, 1e-4));

        // 3) k_mqa_attn_shared sparse (B=2, topk_all, IDX_TOP_K) vs CPU FP64
        std::vector<int32_t> h_tk2((size_t) 2 * IDX_TOP_K);
        for (int t = 0; t < 2; ++t) {
            for (int k = 0; k < IDX_TOP_K; ++k) h_tk2[(size_t) t * IDX_TOP_K + k] = (k * (3 + t) + 17 * t) % n_kv;
        }
        CK(cudaMemcpy(d_topk_all, h_tk2.data(), h_tk2.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemset(dout, 0, 2 * N_HEAD_CARD * HD * 4));
        k_mqa_attn_shared<<<2, 256>>>(dq, dk, dv, d_topk_all, 0, IDX_TOP_K, dout);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(g_att_sh.data(), dout, 2 * N_HEAD_CARD * HD * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref_sp0(N_HEAD_CARD * HD, 0.0);
        for (int t = 0; t < 2; ++t) {
            for (int h = 0; h < N_HEAD_CARD; ++h) {
                std::vector<double> sc(IDX_TOP_K);
                double mx = -1e30;
                for (int i = 0; i < IDX_TOP_K; ++i) {
                    int pos = h_tk2[(size_t) t * IDX_TOP_K + i];
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) {
                        dot += (double) hq[(t * N_HEAD_CARD + h) * HD + d] * 0.0625 * (double) __half2float(hkh[(size_t) pos * HD + d]);
                    }
                    sc[i] = dot;
                    if (dot > mx) mx = dot;
                }
                double ls = 0.0;
                for (int i = 0; i < IDX_TOP_K; ++i) { sc[i] = std::exp(sc[i] - mx); ls += sc[i]; }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < IDX_TOP_K; ++i) {
                        int pos = h_tk2[(size_t) t * IDX_TOP_K + i];
                        acc += (sc[i] / ls) * (double) __half2float(hvh[(size_t) pos * HD + d]);
                    }
                    assert(approx(g_att_sh[(t * N_HEAD_CARD + h) * HD + d], acc, 1e-3, 1e-3));
                    if (t == 0) ref_sp0[(size_t) h * HD + d] = acc;
                }
            }
        }

        // 4) k_mqa_split_kv_shared_decode<false> (dense pos=127, 128 keys) + k_mqa_combine_q8_decode
        int h_pos_short = 127;
        CK(cudaMemcpy(d_pos, &h_pos_short, sizeof(int32_t), cudaMemcpyHostToDevice));
        k_mqa_split_kv_shared_decode<false><<<MQA_SPLIT_K, 256>>>(dq, dk, dv, nullptr, d_pos, dp_out, dp_m, dp_l);
        k_mqa_combine_q8_decode<<<N_HEAD_CARD, 256>>>(dp_out, dp_m, dp_l, d_mqa_xq, d_mqa_xd);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> h_mqaxq(N_HEAD_CARD * HD);
        std::vector<float> h_mqaxd(N_HEAD_CARD * 8);
        CK(cudaMemcpy(h_mqaxq.data(), d_mqa_xq, h_mqaxq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_mqaxd.data(), d_mqa_xd, h_mqaxd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int h = 0; h < N_HEAD_CARD; ++h) {
            for (int d = 0; d < HD; ++d) {
                float deq = (float) h_mqaxq[h * HD + d] * h_mqaxd[h * 8 + (d >> 5)];
                assert(approx(deq, g_att[h * HD + d], 1.5e-2, 5e-3));
            }
        }

        // 5) k_mqa_split_kv_shared_decode<true> (sparse pos=2559, topk) + k_mqa_combine_q8_decode
        CK(cudaMemcpy(d_pos, &h_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        k_mqa_split_kv_shared_decode<true><<<MQA_SPLIT_K, 256>>>(dq, dk, dv, d_topk_all, d_pos, dp_out, dp_m, dp_l);
        k_mqa_combine_q8_decode<<<N_HEAD_CARD, 256>>>(dp_out, dp_m, dp_l, d_mqa_xq, d_mqa_xd);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_mqaxq.data(), d_mqa_xq, h_mqaxq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_mqaxd.data(), d_mqa_xd, h_mqaxd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int h = 0; h < N_HEAD_CARD; ++h) {
            for (int d = 0; d < HD; ++d) {
                float deq = (float) h_mqaxq[h * HD + d] * h_mqaxd[h * 8 + (d >> 5)];
                assert(approx(deq, ref_sp0[(size_t) h * HD + d], 1.5e-2, 5e-3));
            }
        }

        CK(cudaFree(d_pos)); CK(cudaFree(d_topk_all)); CK(cudaFree(d_mqa_xq)); CK(cudaFree(d_mqa_xd)); CK(cudaFree(d_dsc_tie));

        // 6) k_indexer_scores_wmma_batch (sub=70 non-multiple of 64, pos0=2048, max_nkv=2560) vs CPU FP64 & 512-thread k_indexer_topk_batch tie-heavy
        {
            const int sub = 70, pos0_w = 2048, max_nkv_w = 2560;
            std::vector<float> h_qw((size_t) sub * IDX_HEADS * IDX_DIM), h_ww((size_t) sub * IDX_HEADS);
            for (auto& v : h_qw) v = dist(rng);
            for (auto& v : h_ww) v = std::fabs(dist(rng)) + 0.05f;
            float *d_qw = nullptr, *d_ww = nullptr, *d_scw = nullptr;
            int32_t* d_tkw = nullptr;
            CK(cudaMalloc(&d_qw, h_qw.size() * sizeof(float)));
            CK(cudaMalloc(&d_ww, h_ww.size() * sizeof(float)));
            CK(cudaMalloc(&d_scw, (size_t) sub * max_nkv_w * sizeof(float)));
            CK(cudaMalloc(&d_tkw, (size_t) sub * IDX_TOP_K * sizeof(int32_t)));
            CK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ww, h_ww.data(), h_ww.size() * sizeof(float), cudaMemcpyHostToDevice));
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
            if (strata_wmma_gfx11_device()) {
                k_indexer_scores_wmma_batch<<<dim3((max_nkv_w + 31) / 32, (sub + 63) / 64), 256>>>(
                    d_qw, d_ww, dki, d_scw, pos0_w, sub, max_nkv_w);
                CK(cudaDeviceSynchronize());
                std::vector<float> g_scw((size_t) sub * max_nkv_w);
                CK(cudaMemcpy(g_scw.data(), d_scw, g_scw.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int t = 0; t < sub; ++t) {
                    const int n_kv_t = pos0_w + t + 1;
                    for (int s = 0; s < max_nkv_w; ++s) {
                        const float got = g_scw[(size_t) t * max_nkv_w + s];
                        if (s >= n_kv_t) {
                            assert(got == -INFINITY);
                        } else {
                            double tot = 0.0;
                            for (int h = 0; h < IDX_HEADS; ++h) {
                                double dot = 0.0;
                                for (int i = 0; i < IDX_DIM; ++i) {
                                    dot += (double) h_qw[((size_t) t * IDX_HEADS + h) * IDX_DIM + i] * (double) __half2float(hkih[(size_t) s * IDX_DIM + i]);
                                }
                                if (dot > 0.0) tot += dot * (double) h_ww[(size_t) t * IDX_HEADS + h];
                            }
                            assert(approx(got, tot, 3e-3, 3e-3));
                        }
                    }
                }
            }
#endif
            // Verify 512-thread k_indexer_topk_batch on tie-heavy row
            std::vector<float> h_tb((size_t) 2 * max_nkv_w, -1.0f);
            for (int s = 0; s < pos0_w + 1; ++s) {
                h_tb[s] = (s < 1600) ? 10.0f : ((s < pos0_w - 10) ? 3.5f : -1.0f);
            }
            for (int s = 0; s < pos0_w + 2; ++s) {
                h_tb[max_nkv_w + s] = (float) ((pos0_w + 2 - s) * 0.01f);
            }
            CK(cudaMemcpy(d_scw, h_tb.data(), h_tb.size() * sizeof(float), cudaMemcpyHostToDevice));
            k_indexer_topk_batch<<<2, 512>>>(d_scw, pos0_w, max_nkv_w, d_tkw);
            CK(cudaDeviceSynchronize());
            std::vector<int32_t> g_tkb((size_t) 2 * IDX_TOP_K);
            CK(cudaMemcpy(g_tkb.data(), d_tkw, g_tkb.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < 2; ++t) {
                std::vector<int32_t> row_tk(g_tkb.begin() + (size_t) t * IDX_TOP_K, g_tkb.begin() + (size_t) (t + 1) * IDX_TOP_K);
                std::vector<float> row_sc(h_tb.begin() + (size_t) t * max_nkv_w, h_tb.begin() + (size_t) t * max_nkv_w + (pos0_w + t + 1));
                verify_topk(row_tk, row_sc, pos0_w + t + 1);
            }
            CK(cudaFree(d_qw)); CK(cudaFree(d_ww)); CK(cudaFree(d_scw)); CK(cudaFree(d_tkw));
        }

        // 6c) 2-pass float4 10-bit histogram k_indexer_topk_batch (n_kv=10000: continuous c_eq<=3072 + 5000-tie c_eq>3072 fallback)
        {
            const int max_nkv_10k = 10000, pos0_10k = 9998;
            std::vector<float> h_tb((size_t) 2 * max_nkv_10k, -1.0f);
            for (int s = 0; s < pos0_10k + 1; ++s) {
                h_tb[s] = std::sin((float) s * 0.137f) * 5.0f + (float) (s & 1023) * 0.01f;
            }
            for (int s = 0; s < pos0_10k + 2; ++s) {
                if (s < 100) h_tb[max_nkv_10k + s] = 10.0f + (float) s * 0.01f;
                else if (s < 5100) h_tb[max_nkv_10k + s] = 3.5f;
                else h_tb[max_nkv_10k + s] = -2.0f - (float) s * 1e-4f;
            }
            float* d_sc10k = nullptr; int32_t* d_tk10k = nullptr;
            CK(cudaMalloc(&d_sc10k, h_tb.size() * sizeof(float)));
            CK(cudaMalloc(&d_tk10k, (size_t) 2 * IDX_TOP_K * sizeof(int32_t)));
            CK(cudaMemcpy(d_sc10k, h_tb.data(), h_tb.size() * sizeof(float), cudaMemcpyHostToDevice));
            k_indexer_topk_batch<<<2, 512>>>(d_sc10k, pos0_10k, max_nkv_10k, d_tk10k);
            CK(cudaDeviceSynchronize());
            std::vector<int32_t> g_tk10k((size_t) 2 * IDX_TOP_K);
            CK(cudaMemcpy(g_tk10k.data(), d_tk10k, g_tk10k.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < 2; ++t) {
                std::vector<int32_t> row_tk(g_tk10k.begin() + (size_t) t * IDX_TOP_K, g_tk10k.begin() + (size_t) (t + 1) * IDX_TOP_K);
                std::vector<float> row_sc(h_tb.begin() + (size_t) t * max_nkv_10k, h_tb.begin() + (size_t) t * max_nkv_10k + (pos0_10k + t + 1));
                verify_topk(row_tk, row_sc, pos0_10k + t + 1);
            }
            CK(cudaFree(d_sc10k)); CK(cudaFree(d_tk10k));
            std::printf("  [PASS] GPU 2-pass k_indexer_topk_batch (n_kv=10000 continuous & 5000-tie fallback)\n");
        }

        // 7) 4-kernel 256K Decode Indexer pipeline (scores_and_hist -> hist_thresh -> filter -> finish)
        // Cover: (a) n_kv=2560 real score vs CPU FP64, (b) n_kv=65536 large ctx, (c) n_kv=40960 35k-tie fallback (flag=1), (d) n_kv=512 (flag=2)
        {
            const int MAX_N_PIPE = 65536;
            uint32_t *d_hist = nullptr, *d_meta = nullptr, *d_cand_u = nullptr;
            int32_t *d_cand_i = nullptr, *d_ppos = nullptr, *d_ptk = nullptr;
            float *d_pscores = nullptr;
            CK(cudaMalloc(&d_hist, IDX_HIST_BINS * sizeof(uint32_t)));
            CK(cudaMalloc(&d_meta, 4 * sizeof(uint32_t)));
            CK(cudaMalloc(&d_cand_i, IDX_CAND_CAP * sizeof(int32_t)));
            CK(cudaMalloc(&d_cand_u, IDX_CAND_CAP * sizeof(uint32_t)));
            CK(cudaMalloc(&d_ppos, sizeof(int32_t)));
            CK(cudaMalloc(&d_ptk, IDX_TOP_K * sizeof(int32_t)));
            CK(cudaMalloc(&d_pscores, (size_t) MAX_N_PIPE * sizeof(float)));

            auto run_4k_topk_only = [&](const std::vector<float>& sc_in) {
                int n = (int) sc_in.size();
                int pos = n - 1;
                CK(cudaMemcpy(d_ppos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_pscores, sc_in.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemset(d_hist, 0, IDX_HIST_BINS * sizeof(uint32_t)));
                CK(cudaMemset(d_meta, 0, 4 * sizeof(uint32_t)));
                // Populate d_hist using CPU ordinal bins to test thresh->filter->finish directly across arbitrary score distributions
                std::vector<uint32_t> h_h(IDX_HIST_BINS, 0u);
                for (float f : sc_in) {
                    uint32_t bits; std::memcpy(&bits, &f, 4);
                    uint32_t u = ((bits & 0x7FFFFFFFu) > 0x7F800000u) ? 0u : ((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u));
                    h_h[u >> 21]++;
                }
                CK(cudaMemcpy(d_hist, h_h.data(), IDX_HIST_BINS * sizeof(uint32_t), cudaMemcpyHostToDevice));
                k_indexer_hist_thresh_decode<<<1, 1024>>>(d_hist, d_ppos, d_meta);
                k_indexer_filter_decode<<<64, 256>>>(d_pscores, d_ppos, d_meta, d_ptk, d_cand_i, d_cand_u);
                k_indexer_finish_decode<<<1, 1024>>>(d_pscores, d_ppos, d_meta, d_cand_i, d_cand_u, d_ptk);
                CK(cudaDeviceSynchronize());
                std::vector<int32_t> out(std::min(n, IDX_TOP_K));
                CK(cudaMemcpy(out.data(), d_ptk, out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                return out;
            };

            // (a) Real scores_and_hist + thresh + filter + finish on dki (n_kv=2560) vs CPU FP64
            {
                int pos = n_kv - 1;
                CK(cudaMemcpy(d_ppos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemset(d_hist, 0, IDX_HIST_BINS * sizeof(uint32_t)));
                CK(cudaMemset(d_meta, 0, 4 * sizeof(uint32_t)));
                k_indexer_scores_and_hist_decode<<<512, 128>>>(dqi, dwi, dki, d_pscores, d_ppos, d_hist);
                k_indexer_hist_thresh_decode<<<1, 1024>>>(d_hist, d_ppos, d_meta);
                k_indexer_filter_decode<<<64, 256>>>(d_pscores, d_ppos, d_meta, d_ptk, d_cand_i, d_cand_u);
                k_indexer_finish_decode<<<1, 1024>>>(d_pscores, d_ppos, d_meta, d_cand_i, d_cand_u, d_ptk);
                CK(cudaDeviceSynchronize());
                std::vector<float> got_sc(n_kv);
                std::vector<int32_t> got_tk(IDX_TOP_K);
                CK(cudaMemcpy(got_sc.data(), d_pscores, n_kv * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(got_tk.data(), d_ptk, IDX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int s = 0; s < n_kv; ++s) assert(approx(got_sc[s], g_sc[s], 1e-4, 1e-4));
                verify_topk(got_tk, g_sc, n_kv);
            }

            // (b) n_kv = 65536 large context scores + real scores_and_hist coalesced uint2 check
            {
                std::vector<__half> hk64((size_t) MAX_N_PIPE * IDX_DIM);
                for (int s = 0; s < MAX_N_PIPE; ++s) {
                    std::memcpy(hk64.data() + (size_t) s * IDX_DIM, hkih.data() + (size_t) (s % n_kv) * IDX_DIM, IDX_DIM * sizeof(__half));
                }
                __half* dki64 = nullptr;
                CK(cudaMalloc(&dki64, hk64.size() * sizeof(__half)));
                CK(cudaMemcpy(dki64, hk64.data(), hk64.size() * sizeof(__half), cudaMemcpyHostToDevice));
                int pos = MAX_N_PIPE - 1;
                CK(cudaMemcpy(d_ppos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemset(d_hist, 0, IDX_HIST_BINS * sizeof(uint32_t)));
                CK(cudaMemset(d_meta, 0, 4 * sizeof(uint32_t)));
                k_indexer_scores_and_hist_decode<<<512, 128>>>(dqi, dwi, dki64, d_pscores, d_ppos, d_hist);
                k_indexer_hist_thresh_decode<<<1, 1024>>>(d_hist, d_ppos, d_meta);
                k_indexer_filter_decode<<<64, 256>>>(d_pscores, d_ppos, d_meta, d_ptk, d_cand_i, d_cand_u);
                k_indexer_finish_decode<<<1, 1024>>>(d_pscores, d_ppos, d_meta, d_cand_i, d_cand_u, d_ptk);
                CK(cudaDeviceSynchronize());
                std::vector<float> got_sc64(MAX_N_PIPE);
                std::vector<int32_t> got_tk64(IDX_TOP_K);
                CK(cudaMemcpy(got_sc64.data(), d_pscores, MAX_N_PIPE * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(got_tk64.data(), d_ptk, IDX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int s = 0; s < MAX_N_PIPE; ++s) assert(approx(got_sc64[s], g_sc[s % n_kv], 1e-4, 1e-4));
                verify_topk(got_tk64, got_sc64, MAX_N_PIPE);
                CK(cudaFree(dki64));
            }

            // (c) n_kv = 40960 adversarial 35,000-way tie (> IDX_CAND_CAP=32768 -> exercises flag==1u 4-pass fallback)
            {
                std::vector<float> sc_adv(40960);
                for (int i = 0; i < 40960; ++i) {
                    if (i < 500) sc_adv[i] = 10.0f;
                    else if (i < 35500) sc_adv[i] = 3.5f;
                    else sc_adv[i] = -2.0f;
                }
                auto tk_adv = run_4k_topk_only(sc_adv);
                uint32_t meta[4] = {};
                CK(cudaMemcpy(meta, d_meta, sizeof(meta), cudaMemcpyDeviceToHost));
                assert(meta[3] == 1u);
                verify_topk(tk_adv, sc_adv, 40960);
            }

            // (d) n_kv = 512 <= IDX_TOP_K (exercises flag==2u short-circuit)
            {
                std::vector<float> sc_small(512, 1.0f);
                auto tk_small = run_4k_topk_only(sc_small);
                uint32_t meta[4] = {};
                CK(cudaMemcpy(meta, d_meta, sizeof(meta), cudaMemcpyDeviceToHost));
                assert(meta[3] == 2u);
                for (int i = 0; i < 512; ++i) assert(tk_small[i] == i);
            }

            // (e) Split-Q8 KV + Indexer K batch store, MQA causal/sparse, split-KV decode, WMMA batch indexer, 256K hist decode
            {
                float *dk_f32 = nullptr, *dv_f32 = nullptr, *dki_f32 = nullptr;
                int8_t *dk_q8 = nullptr, *dv_q8 = nullptr, *dki_q8 = nullptr;
                uint16_t *dk_d8 = nullptr, *dv_d8 = nullptr, *dki_d8 = nullptr;
                CK(cudaMalloc(&dk_f32, hk.size() * sizeof(float)));
                CK(cudaMalloc(&dv_f32, hv.size() * sizeof(float)));
                CK(cudaMalloc(&dki_f32, hki.size() * sizeof(float)));
                CK(cudaMalloc(&dk_q8, (size_t) n_kv * HD));
                CK(cudaMalloc(&dk_d8, (size_t) n_kv * (HD / 32) * sizeof(uint16_t)));
                CK(cudaMalloc(&dv_q8, (size_t) n_kv * HD));
                CK(cudaMalloc(&dv_d8, (size_t) n_kv * (HD / 32) * sizeof(uint16_t)));
                CK(cudaMalloc(&dki_q8, (size_t) n_kv * IDX_DIM));
                CK(cudaMalloc(&dki_d8, (size_t) n_kv * (IDX_DIM / 32) * sizeof(uint16_t)));
                CK(cudaMemcpy(dk_f32, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dv_f32, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dki_f32, hki.data(), hki.size() * sizeof(float), cudaMemcpyHostToDevice));

                k_mqa_store_kv_q8_batch<<<n_kv, 256>>>(dk_f32, dv_f32, dki_f32, dk_q8, dk_d8, dv_q8, dv_d8, dki_q8, dki_d8, 0);
                CK(cudaDeviceSynchronize());

                std::vector<int8_t> h_kq(n_kv * HD), h_vq(n_kv * HD), h_kiq(n_kv * IDX_DIM);
                std::vector<uint16_t> h_kd(n_kv * (HD / 32)), h_vd(n_kv * (HD / 32)), h_kid(n_kv * (IDX_DIM / 32));
                CK(cudaMemcpy(h_kq.data(), dk_q8, h_kq.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_kd.data(), dk_d8, h_kd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_vq.data(), dv_q8, h_vq.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_vd.data(), dv_d8, h_vd.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_kiq.data(), dki_q8, h_kiq.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_kid.data(), dki_d8, h_kid.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                std::vector<double> dq_k(n_kv * HD), dq_v(n_kv * HD), dq_ki(n_kv * IDX_DIM);
                for (int s = 0; s < n_kv; ++s) {
                    for (int d = 0; d < HD; ++d) {
                        dq_k[(size_t) s * HD + d] = (double) h_kq[(size_t) s * HD + d] * (double) fp16_to_fp32_host(h_kd[(size_t) s * (HD / 32) + (d >> 5)]);
                        dq_v[(size_t) s * HD + d] = (double) h_vq[(size_t) s * HD + d] * (double) fp16_to_fp32_host(h_vd[(size_t) s * (HD / 32) + (d >> 5)]);
                        assert(approx(dq_k[(size_t) s * HD + d], hk[(size_t) s * HD + d], 2e-2, 5e-3));
                        assert(approx(dq_v[(size_t) s * HD + d], hv[(size_t) s * HD + d], 2e-2, 5e-3));
                    }
                    for (int d = 0; d < IDX_DIM; ++d) {
                        dq_ki[(size_t) s * IDX_DIM + d] = (double) h_kiq[(size_t) s * IDX_DIM + d] * (double) fp16_to_fp32_host(h_kid[(size_t) s * (IDX_DIM / 32) + (d >> 5)]);
                        assert(approx(dq_ki[(size_t) s * IDX_DIM + d], hki[(size_t) s * IDX_DIM + d], 2e-2, 5e-3));
                    }
                }

                // Causal MQA Q8 (B_a=8, pos0=128)
                CK(cudaMemset(dout, 0, hq.size() * sizeof(float)));
                k_mqa_attn_shared_q8<<<B_a, 256>>>(dq, dk_q8, dk_d8, dv_q8, dv_d8, nullptr, 128, 0, dout);
                CK(cudaDeviceSynchronize());
                std::vector<float> g_q8_caus(hq.size());
                CK(cudaMemcpy(g_q8_caus.data(), dout, g_q8_caus.size() * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<double> ref_q8_caus(hq.size(), 0.0);
                for (int t = 0; t < B_a; ++t) {
                    const int n_sel = 128 + t + 1;
                    for (int h = 0; h < N_HEAD_CARD; ++h) {
                        std::vector<double> sc(n_sel);
                        double mx = -1e30;
                        for (int s = 0; s < n_sel; ++s) {
                            double dot = 0.0;
                            for (int d = 0; d < HD; ++d) dot += (double) hq[(t * N_HEAD_CARD + h) * HD + d] * 0.0625 * dq_k[(size_t) s * HD + d];
                            sc[s] = dot;
                            if (dot > mx) mx = dot;
                        }
                        double ls = 0.0;
                        for (int s = 0; s < n_sel; ++s) { sc[s] = std::exp(sc[s] - mx); ls += sc[s]; }
                        for (int d = 0; d < HD; ++d) {
                            double acc = 0.0;
                            for (int s = 0; s < n_sel; ++s) acc += (sc[s] / ls) * dq_v[(size_t) s * HD + d];
                            ref_q8_caus[(t * N_HEAD_CARD + h) * HD + d] = acc;
                            assert(approx(g_q8_caus[(t * N_HEAD_CARD + h) * HD + d], acc, 1e-4, 1e-4));
                        }
                    }
                }

                // Sparse MQA Q8 (B=2, IDX_TOP_K) & Split-KV Q8 decode (<false> pos=127, <true> pos=2559)
                std::vector<int32_t> h_tk8((size_t) 2 * IDX_TOP_K);
                for (int t = 0; t < 2; ++t) {
                    for (int k = 0; k < IDX_TOP_K; ++k) h_tk8[(size_t) t * IDX_TOP_K + k] = (k * (5 + t) + 13 * t) % n_kv;
                }
                int32_t* d_tk8 = nullptr; int8_t* d_mxq8 = nullptr; float* d_mxd8 = nullptr;
                CK(cudaMalloc(&d_tk8, h_tk8.size() * sizeof(int32_t)));
                CK(cudaMalloc(&d_mxq8, (size_t) N_HEAD_CARD * HD));
                CK(cudaMalloc(&d_mxd8, (size_t) N_HEAD_CARD * 8 * sizeof(float)));
                CK(cudaMemcpy(d_tk8, h_tk8.data(), h_tk8.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CK(cudaMemset(dout, 0, (size_t) 2 * N_HEAD_CARD * HD * sizeof(float)));
                k_mqa_attn_shared_q8<<<2, 256>>>(dq, dk_q8, dk_d8, dv_q8, dv_d8, d_tk8, n_kv - 2, IDX_TOP_K, dout);
                CK(cudaDeviceSynchronize());
                std::vector<float> g_q8_sp((size_t) 2 * N_HEAD_CARD * HD);
                CK(cudaMemcpy(g_q8_sp.data(), dout, g_q8_sp.size() * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<double> ref_q8_sp0(N_HEAD_CARD * HD, 0.0);
                for (int t = 0; t < 2; ++t) {
                    for (int h = 0; h < N_HEAD_CARD; ++h) {
                        std::vector<double> sc(IDX_TOP_K);
                        double mx = -1e30;
                        for (int i = 0; i < IDX_TOP_K; ++i) {
                            int pos = h_tk8[(size_t) t * IDX_TOP_K + i];
                            double dot = 0.0;
                            for (int d = 0; d < HD; ++d) dot += (double) hq[(t * N_HEAD_CARD + h) * HD + d] * 0.0625 * dq_k[(size_t) pos * HD + d];
                            sc[i] = dot;
                            if (dot > mx) mx = dot;
                        }
                        double ls = 0.0;
                        for (int i = 0; i < IDX_TOP_K; ++i) { sc[i] = std::exp(sc[i] - mx); ls += sc[i]; }
                        for (int d = 0; d < HD; ++d) {
                            double acc = 0.0;
                            for (int i = 0; i < IDX_TOP_K; ++i) acc += (sc[i] / ls) * dq_v[(size_t) h_tk8[(size_t) t * IDX_TOP_K + i] * HD + d];
                            assert(approx(g_q8_sp[(t * N_HEAD_CARD + h) * HD + d], acc, 1e-4, 1e-4));
                            if (t == 0) ref_q8_sp0[(size_t) h * HD + d] = acc;
                        }
                    }
                }

                int pos_s = 127, pos_l = n_kv - 1;
                std::vector<int8_t> h_mxq8(N_HEAD_CARD * HD);
                std::vector<float> h_mxd8(N_HEAD_CARD * 8);
                CK(cudaMemcpy(d_ppos, &pos_s, sizeof(int32_t), cudaMemcpyHostToDevice));
                k_mqa_split_kv_shared_q8_decode<false><<<MQA_SPLIT_K, 256>>>(dq, dk_q8, dk_d8, dv_q8, dv_d8, nullptr, d_ppos, dp_out, dp_m, dp_l);
                k_mqa_combine_q8_decode<<<N_HEAD_CARD, 256>>>(dp_out, dp_m, dp_l, d_mxq8, d_mxd8);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(h_mxq8.data(), d_mxq8, h_mxq8.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_mxd8.data(), d_mxd8, h_mxd8.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int h = 0; h < N_HEAD_CARD; ++h) {
                    for (int d = 0; d < HD; ++d) {
                        float deq = (float) h_mxq8[h * HD + d] * h_mxd8[h * 8 + (d >> 5)];
                        assert(approx(deq, ref_q8_caus[h * HD + d], 1.5e-2, 5e-3));
                    }
                }

                CK(cudaMemcpy(d_ppos, &pos_l, sizeof(int32_t), cudaMemcpyHostToDevice));
                k_mqa_split_kv_shared_q8_decode<true><<<MQA_SPLIT_K, 256>>>(dq, dk_q8, dk_d8, dv_q8, dv_d8, d_tk8, d_ppos, dp_out, dp_m, dp_l);
                k_mqa_combine_q8_decode<<<N_HEAD_CARD, 256>>>(dp_out, dp_m, dp_l, d_mxq8, d_mxd8);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(h_mxq8.data(), d_mxq8, h_mxq8.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_mxd8.data(), d_mxd8, h_mxd8.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int h = 0; h < N_HEAD_CARD; ++h) {
                    for (int d = 0; d < HD; ++d) {
                        float deq = (float) h_mxq8[h * HD + d] * h_mxd8[h * 8 + (d >> 5)];
                        assert(approx(deq, ref_q8_sp0[(size_t) h * HD + d], 1.5e-2, 5e-3));
                    }
                }

                // Indexer Q8 Decode (scores_and_hist -> thresh -> filter -> finish)
                CK(cudaMemset(d_hist, 0, IDX_HIST_BINS * sizeof(uint32_t)));
                CK(cudaMemset(d_meta, 0, 4 * sizeof(uint32_t)));
                k_indexer_scores_and_hist_q8_decode<<<512, 128>>>(dqi, dwi, dki_q8, dki_d8, d_pscores, d_ppos, d_hist);
                k_indexer_hist_thresh_decode<<<1, 1024>>>(d_hist, d_ppos, d_meta);
                k_indexer_filter_decode<<<64, 256>>>(d_pscores, d_ppos, d_meta, d_ptk, d_cand_i, d_cand_u);
                k_indexer_finish_decode<<<1, 1024>>>(d_pscores, d_ppos, d_meta, d_cand_i, d_cand_u, d_ptk);
                CK(cudaDeviceSynchronize());
                std::vector<float> got_q8_sc(n_kv);
                std::vector<int32_t> got_q8_tk(IDX_TOP_K);
                CK(cudaMemcpy(got_q8_sc.data(), d_pscores, n_kv * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(got_q8_tk.data(), d_ptk, IDX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost));
                RmsCheck rc_sc("sc", 0.01);
                for (int s = 0; s < n_kv; ++s) {
                    double tot = 0.0;
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        double dot = 0.0;
                        for (int i = 0; i < IDX_DIM; ++i) dot += (double) hqi[h * IDX_DIM + i] * dq_ki[(size_t) s * IDX_DIM + i];
                        if (dot > 0.0) tot += dot * (double) hwi[h];
                    }
                    rc_sc.add(got_q8_sc[s], tot);
                }
                verify_topk(got_q8_tk, got_q8_sc, n_kv);

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
                if (strata_wmma_gfx11_device()) {
                    const int sub = 70, pos0_w = 2048, max_nkv_w = 2560;
                    std::vector<float> h_qw((size_t) sub * IDX_HEADS * IDX_DIM), h_ww((size_t) sub * IDX_HEADS);
                    for (auto& v : h_qw) v = dist(rng);
                    for (auto& v : h_ww) v = std::fabs(dist(rng)) + 0.05f;
                    float *d_qw = nullptr, *d_ww = nullptr, *d_scw = nullptr;
                    CK(cudaMalloc(&d_qw, h_qw.size() * sizeof(float)));
                    CK(cudaMalloc(&d_ww, h_ww.size() * sizeof(float)));
                    CK(cudaMalloc(&d_scw, (size_t) sub * max_nkv_w * sizeof(float)));
                    CK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(float), cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(d_ww, h_ww.data(), h_ww.size() * sizeof(float), cudaMemcpyHostToDevice));
                    k_indexer_scores_wmma_q8_batch<<<dim3((max_nkv_w + 31) / 32, (sub + 63) / 64), 256>>>(
                        d_qw, d_ww, dki_q8, dki_d8, d_scw, pos0_w, sub, max_nkv_w);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> g_scw((size_t) sub * max_nkv_w);
                    CK(cudaMemcpy(g_scw.data(), d_scw, g_scw.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int t = 0; t < sub; ++t) {
                        const int n_kv_t = pos0_w + t + 1;
                        for (int s = 0; s < max_nkv_w; ++s) {
                            const float got = g_scw[(size_t) t * max_nkv_w + s];
                            if (s >= n_kv_t) {
                                assert(got == -INFINITY);
                            } else {
                                double tot = 0.0;
                                for (int h = 0; h < IDX_HEADS; ++h) {
                                    double dot = 0.0;
                                    for (int i = 0; i < IDX_DIM; ++i) {
                                        dot += (double) h_qw[((size_t) t * IDX_HEADS + h) * IDX_DIM + i] * dq_ki[(size_t) s * IDX_DIM + i];
                                    }
                                    if (dot > 0.0) tot += dot * (double) h_ww[(size_t) t * IDX_HEADS + h];
                                }
                                assert(approx(got, tot, 3e-3, 3e-3));
                            }
                        }
                    }
                    CK(cudaFree(d_qw)); CK(cudaFree(d_ww)); CK(cudaFree(d_scw));
                }
#endif
                CK(cudaFree(dk_f32)); CK(cudaFree(dv_f32)); CK(cudaFree(dki_f32));
                CK(cudaFree(dk_q8)); CK(cudaFree(dk_d8)); CK(cudaFree(dv_q8)); CK(cudaFree(dv_d8));
                CK(cudaFree(dki_q8)); CK(cudaFree(dki_d8));
                CK(cudaFree(d_tk8)); CK(cudaFree(d_mxq8)); CK(cudaFree(d_mxd8));
            }

            CK(cudaFree(d_hist)); CK(cudaFree(d_meta)); CK(cudaFree(d_cand_i));
            CK(cudaFree(d_cand_u)); CK(cudaFree(d_ppos)); CK(cudaFree(d_ptk)); CK(cudaFree(d_pscores));
        }
    }

    CK(cudaFree(dp_out)); CK(cudaFree(dp_m)); CK(cudaFree(dp_l)); CK(cudaFree(d_att1)); CK(cudaFree(d_topk_gpu));

    for (int s = 0; s < n_kv; ++s) {
        double tot = 0.0;
        for (int h = 0; h < IDX_HEADS; ++h) {
            double dot = 0.0;
            for (int i = 0; i < IDX_DIM; ++i) dot += (double) hqi[h * IDX_DIM + i] * (double) __half2float(hkih[s * IDX_DIM + i]);
            if (dot > 0.0) tot += dot * (double) hwi[h];
        }
        assert(approx(g_sc[s], tot, 1e-4, 1e-4));
    }
    for (int t = 0; t < B_a; ++t) {
        const int n_sel = 128 + t + 1;
        for (int h = 0; h < N_HEAD_CARD; ++h) {
            std::vector<double> sc(n_sel);
            double mx = -1e30;
            for (int s = 0; s < n_sel; ++s) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) {
                    dot += (double) hq[(t * N_HEAD_CARD + h) * HD + d] * 0.0625 * (double) __half2float(hkh[s * HD + d]);
                }
                sc[s] = dot;
                if (dot > mx) mx = dot;
            }
            double ls = 0.0;
            for (int s = 0; s < n_sel; ++s) { sc[s] = std::exp(sc[s] - mx); ls += sc[s]; }
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int s = 0; s < n_sel; ++s) acc += (sc[s] / ls) * (double) __half2float(hvh[s * HD + d]);
                assert(approx(g_att[(t * N_HEAD_CARD + h) * HD + d], acc, 1e-3, 1e-3));
            }
        }
    }
    CK(cudaFree(dk)); CK(cudaFree(dv)); CK(cudaFree(dki));
    CK(cudaFree(dq)); CK(cudaFree(dout)); CK(cudaFree(dqi)); CK(cudaFree(dwi)); CK(cudaFree(dsc));
    std::printf("  [PASS] GPU NoPE MQA + Lightning Indexer vs CPU FP64 parity\n");
}

// -----------------------------------------------------------------------------
// 3. Synthetic Full-Geometry 2-Card Prototype Fixture (for E2E & Bench on dual RX 7900 XTX)
// -----------------------------------------------------------------------------
// Two runs of the same prompt differ by about 1 % already: the prefill sums experts in no fixed order.
void check_logits(const char* what, const float* got, const float* want) {
    RmsCheck c(what, 0.1);
    for (int i = 0; i < VOCAB; ++i) c.add(got[i], want[i]);
}

// The token the cards picked must be the best one of the reference row, or tie with it within that noise.
void check_argmax(int32_t got, const std::vector<float>& want) {
    double sq = 0;
    for (float v : want) sq += (double) v * v;
    const float best = *std::max_element(want.begin(), want.end());
    assert(got >= 0 && got < VOCAB);
    assert(best - want[(size_t) got] <= 0.2 * std::sqrt(sq / VOCAB));
}

// Distinct tokens: with one repeated token a wrong position reads the right value.
std::vector<int> varied_prompt(int n) {
    std::vector<int> p((size_t) n);
    for (int i = 0; i < n; ++i) p[(size_t) i] = 1 + (i * 13) % 5000;
    return p;
}

struct SyntheticFixture {
    NcArch arch;
    std::unique_ptr<NcModel> model;
    uint8_t* h_embd = nullptr;

    // Pseudo-random weights: with constant ones every prompt gives the same logits, and a wrong or stale state goes unseen.
    // Both cards draw the same sequence, so tensors that each card holds in full are equal on both.
    uint64_t rnd = 0;
    uint64_t next() {
        rnd ^= rnd << 13;
        rnd ^= rnd >> 7;
        rnd ^= rnd << 17;
        return rnd;
    }
    void fill_bytes(uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; i += 8) {
            const uint64_t v = next();
            std::memcpy(p + i, &v, std::min<size_t>(8, n - i));
        }
    }

    void fill_q8_split(NcCardW& cw, Q8Split& dst, int n_out, int n_in) {
        int nb = n_in / 32;
        int8_t* dq = nullptr;
        uint16_t* dd = nullptr;
        CK(cudaMalloc(&dq, (size_t) n_out * n_in));
        CK(cudaMalloc(&dd, (size_t) n_out * nb * 2));
        std::vector<int8_t> hq((size_t) n_out * n_in);
        fill_bytes(reinterpret_cast<uint8_t*>(hq.data()), hq.size());
        for (int8_t& v : hq) v = (int8_t) ((v & 15) - 8 + ((v >> 4) & 1));   // -8..8, mean 0
        CK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        std::vector<uint16_t> hd((size_t) n_out * nb, 0x1C00);   // 2^-8: a row has a norm of about 1
        CK(cudaMemcpy(dd, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice));
        cw.dev_allocs.push_back(dq);
        cw.dev_allocs.push_back(dd);
        dst.q = dq;
        dst.d = dd;
    }

    static float* alloc_f32_const(NcCardW& cw, size_t cnt, float v) {
        float* d = nullptr;
        CK(cudaMalloc(&d, cnt * 4));
        std::vector<float> h(cnt, v);
        CK(cudaMemcpy(d, h.data(), cnt * 4, cudaMemcpyHostToDevice));
        cw.dev_allocs.push_back(d);
        return d;
    }

    uint16_t* alloc_f16_random(NcCardW& cw, size_t cnt, float amp) {
        uint16_t* d = nullptr;
        CK(cudaMalloc(&d, cnt * 2));
        std::vector<uint16_t> h(cnt);
        for (uint16_t& v : h) v = fp32_to_fp16_host(amp * ((float) (next() >> 40) / (float) (1 << 23) - 1.0f));
        CK(cudaMemcpy(d, h.data(), cnt * 2, cudaMemcpyHostToDevice));
        cw.dev_allocs.push_back(d);
        return d;
    }

    SyntheticFixture(int vram_slots, int host_slots, int max_ctx) {
        // Real NemoChonk 40-layer topology (8 MQA+Idx, 32 GDP, 4 dense FFN, 28 MoE)
        const int attn_layers[8] = {3, 7, 12, 17, 22, 27, 32, 36};
        for (int l = 0; l < NL; ++l) {
            auto& m = arch.layers[l];
            for (int al : attn_layers) if (l == al) m.is_attn = true;
            if (l <= 1 || l >= 38) m.ffn_dense = FF_DENSE;
            else if (l != 2 && l != 6 && l != 11 && l != 16 && l != 21 && l != 26 && l != 31 && l != 35) {
                m.ffn_exp = FF_EXP;
            }
            if (m.is_attn) m.attn_idx = arch.n_attn_layers++;
            else m.gdp_idx = arch.n_gdp_layers++;
            if (m.ffn_exp > 0) m.moe_idx = arch.n_moe_layers++;
        }
        arch.ssm_decay_min = -20.0f;

        const int devs[NCARD] = {0, 1};
        model = std::make_unique<NcModel>(NcModel::TestTag{}, arch, devs);
        model->init_test_embd();

        for (int c = 0; c < NCARD; ++c) {
            CK(cudaSetDevice(devs[c]));
            NcCardW& cw = model->card(c);
            cw.output_norm  = alloc_f32_const(cw, N, 1.0f);
            rnd = 0x9E3779B97F4A7C15ull + (uint64_t) c;
            fill_q8_split(cw, cw.output_w, VOCAB_CARD, N);   // each card has its own half of the vocabulary
            rnd = 0xD1B54A32D192ED03ull;
            cw.hc_head_read = {{0.33f, 0.33f, 0.34f}};

            // Prototype layer weights (aliased across the 40 layers to test full 95B geometry in <1.5 GiB VRAM)
            float* f32_n      = alloc_f32_const(cw, N, 1.0f);
            float* f32_idxd   = alloc_f32_const(cw, IDX_DIM, 1.0f);
            float* f32_lat    = alloc_f32_const(cw, MOE_LATENT, 1.0f);
            uint16_t* f16_gate = alloc_f16_random(cw, (size_t) NEXP * N, 0.03f);
            float* f32_bias   = alloc_f32_const(cw, NEXP, 0.0f);
            // Bias experts 400..409 slightly so Swap-Pool promotion from host spill -> VRAM is exercised!
            std::vector<float> hb(NEXP, 0.0f);
            for (int e = 400; e < 410; ++e) hb[e] = 2.0f;
            CK(cudaMemcpy(f32_bias, hb.data(), NEXP * 4, cudaMemcpyHostToDevice));

            Q8Split q8_mqa_q, q8_mqa_k, q8_mqa_v, q8_mqa_o, q8_idx_qb, q8_idx_k, q8_idx_p;
            fill_q8_split(cw, q8_mqa_q, N_HEAD_CARD * HD, N);
            fill_q8_split(cw, q8_mqa_k, HD, N);
            fill_q8_split(cw, q8_mqa_v, HD, N);
            fill_q8_split(cw, q8_mqa_o, N, N_HEAD_CARD * HD);
            fill_q8_split(cw, q8_idx_qb, IDX_HEADS * IDX_DIM, N);
            fill_q8_split(cw, q8_idx_k, IDX_DIM, N);
            fill_q8_split(cw, q8_idx_p, IDX_HEADS, N);

            Q8Split q8_gdp_q, q8_gdp_k, q8_gdp_v, q8_gdp_g, q8_gdp_o, q8_gdp_a, q8_gdp_b;
            fill_q8_split(cw, q8_gdp_q, GDP_H_CARD * GDP_D, N);
            fill_q8_split(cw, q8_gdp_k, GDP_R * GDP_H_CARD * GDP_D, N);
            fill_q8_split(cw, q8_gdp_v, GDP_R * GDP_H_CARD * GDP_V, N);
            fill_q8_split(cw, q8_gdp_g, GDP_H_CARD * GDP_V, N);
            fill_q8_split(cw, q8_gdp_o, N, GDP_H_CARD * GDP_V);
            fill_q8_split(cw, q8_gdp_a, GDP_H_CARD, N);
            fill_q8_split(cw, q8_gdp_b, GDP_R * GDP_H_CARD, N);
            float* f32_conv = alloc_f32_const(cw, (size_t) GDP_C_CARD * GDP_K, 0.25f);
            float* f32_ssma = alloc_f32_const(cw, GDP_H_CARD, -0.005f);   // slow decay: a wrong state still shows 64 tokens later
            float* f32_dtb  = alloc_f32_const(cw, GDP_H_CARD, 0.1f);
            float* f32_ssmn = alloc_f32_const(cw, GDP_H_CARD * GDP_V, 1.0f);

            Q8Split q8_dn_up, q8_dn_dn, q8_lat_dn, q8_lat_up, q8_sh_up, q8_sh_dn;
            fill_q8_split(cw, q8_dn_up, FF_DENSE_CARD, N);
            fill_q8_split(cw, q8_dn_dn, N, FF_DENSE_CARD);
            fill_q8_split(cw, q8_lat_dn, MOE_LATENT, N);
            fill_q8_split(cw, q8_lat_up, N, MOE_LATENT);
            fill_q8_split(cw, q8_sh_up, FF_SH_CARD, N);
            fill_q8_split(cw, q8_sh_dn, N, FF_SH_CARD);

            // Real Swap-Pool with all 28*512=14,336 experts (vram_slots in d_pool, spill + 1 swap slot in mapped h_pool)
            NcExpertCache& ec = cw.ecache;
            ec.total_experts  = arch.n_moe_layers * NEXP;
            ec.n_vram_slots   = vram_slots;
            ec.n_host_slots   = (ec.total_experts - vram_slots) + 1;
            ec.free_hslot     = ec.total_experts - vram_slots;
            ec.promote_on     = true;
            ec.promote_thresh = 2;
            ec.max_swaps_step = 4;
            CK(cudaMalloc((void**) &ec.d_pool, (size_t) ec.n_vram_slots * EXP_SLOT_BYTES));
            CK(cudaHostAlloc((void**) &ec.h_pool, (size_t) ec.n_host_slots * EXP_SLOT_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
            CK(cudaHostGetDevicePointer((void**) &ec.h_pool_dev, ec.h_pool, 0));
            (void) host_slots;
            // 13 different experts, repeated: weights of a few hundredths
            constexpr int N_PROTO = 13;
            std::vector<uint8_t> proto((size_t) N_PROTO * EXP_SLOT_BYTES);
            fill_bytes(proto.data(), proto.size());
            for (int e = 0; e < N_PROTO; ++e) {
                uint8_t* slot = proto.data() + (size_t) e * EXP_SLOT_BYTES;
                std::memset(slot + EXP_UP_QS_BYTES, 121, EXP_UP_BYTES - EXP_UP_QS_BYTES);
                std::memset(slot + EXP_UP_BYTES + EXP_DN_QS_BYTES, 119, EXP_SLOT_BYTES - EXP_UP_BYTES - EXP_DN_QS_BYTES);
            }
            auto proto_of = [&](int ge) { return proto.data() + (size_t) (ge % N_PROTO) * EXP_SLOT_BYTES; };

            ec.exp_to_vslot.assign(ec.total_experts, -1);
            ec.exp_to_hslot.assign(ec.total_experts, -1);
            ec.slot_to_exp.assign(ec.n_vram_slots, -1);
            ec.slot_ref.assign(ec.n_vram_slots, 1);
            ec.exp_hits.assign(ec.total_experts, 0);
            CK(cudaHostAlloc((void**) &ec.h_ep_up, ec.total_experts * sizeof(char*), cudaHostAllocPortable));
            CK(cudaHostAlloc((void**) &ec.h_ep_dn, ec.total_experts * sizeof(char*), cudaHostAllocPortable));
            for (int ge = 0; ge < ec.total_experts; ++ge) {
                if (ge < ec.n_vram_slots) {
                    ec.exp_to_vslot[ge] = ge;
                    ec.slot_to_exp[ge] = ge;
                    ec.h_ep_up[ge] = ec.d_pool + (size_t) ge * EXP_SLOT_BYTES;
                    ec.h_ep_dn[ge] = ec.h_ep_up[ge] + EXP_UP_BYTES;
                    CK(cudaMemcpy(ec.d_pool + (size_t) ge * EXP_SLOT_BYTES, proto_of(ge), EXP_SLOT_BYTES, cudaMemcpyHostToDevice));
                } else {
                    int hs = ge - ec.n_vram_slots;
                    std::memcpy(ec.h_pool + (size_t) hs * EXP_SLOT_BYTES, proto_of(ge), EXP_SLOT_BYTES);
                    ec.exp_to_hslot[ge] = hs;
                    ec.h_ep_up[ge] = ec.h_pool_dev + (size_t) hs * EXP_SLOT_BYTES;
                    ec.h_ep_dn[ge] = ec.h_ep_up[ge] + EXP_UP_BYTES;
                }
            }
            CK(cudaMalloc((void**) &ec.d_ep_up_all, ec.total_experts * sizeof(char*)));
            CK(cudaMalloc((void**) &ec.d_ep_dn_all, ec.total_experts * sizeof(char*)));
            cw.dev_allocs.push_back((void*) ec.d_ep_up_all);
            cw.dev_allocs.push_back((void*) ec.d_ep_dn_all);
            CK(cudaMemcpy(ec.d_ep_up_all, ec.h_ep_up, ec.total_experts * sizeof(char*), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ec.d_ep_dn_all, ec.h_ep_dn, ec.total_experts * sizeof(char*), cudaMemcpyHostToDevice));

            HcMix9 id_mix{{1,0,0, 0,1,0, 0,0,1}};
            HcVec3 rd{{0.33f, 0.33f, 0.34f}}, wr{{0.1f, 0.1f, 0.1f}};
            for (int l = 0; l < NL; ++l) {
                NcLayerW& lw = cw.L[l];
                const NcLayerMeta& lm = arch.layers[l];
                lw.attn_norm = f32_n;
                lw.hc_attn_read = rd; lw.hc_attn_write = wr; lw.hc_attn_mix = id_mix;
                if (lm.is_attn) {
                    lw.mqa_wq = q8_mqa_q; lw.mqa_wk = q8_mqa_k; lw.mqa_wv = q8_mqa_v; lw.mqa_wo = q8_mqa_o;
                    lw.idx_q_norm = f32_n; lw.idx_q_norm_b = f32_n;
                    lw.idx_k_norm = f32_idxd; lw.idx_k_norm_b = f32_idxd;
                    lw.idx_wq_b = q8_idx_qb; lw.idx_wk = q8_idx_k; lw.idx_proj = q8_idx_p;
                } else {
                    lw.gdp_wq = q8_gdp_q; lw.gdp_wk = q8_gdp_k; lw.gdp_wv = q8_gdp_v;
                    lw.gdp_wg = q8_gdp_g; lw.gdp_wo = q8_gdp_o; lw.gdp_alpha = q8_gdp_a; lw.gdp_beta = q8_gdp_b;
                    lw.gdp_conv1d = f32_conv; lw.gdp_ssm_a = f32_ssma; lw.gdp_dt_b = f32_dtb; lw.gdp_ssm_norm = f32_ssmn;
                }
                if (lm.ffn_dense > 0 || lm.ffn_exp > 0) {
                    lw.ffn_norm = f32_n;
                    lw.hc_ffn_read = rd; lw.hc_ffn_write = wr; lw.hc_ffn_mix = id_mix;
                }
                if (lm.ffn_dense > 0) {
                    lw.ffn_up = q8_dn_up; lw.ffn_down = q8_dn_dn;
                } else if (lm.ffn_exp > 0) {
                    lw.hc_moe_read = rd;
                    lw.ffn_pre_exp_norm = f32_n; lw.ffn_routed_norm = f32_lat;
                    lw.ffn_gate_inp = f16_gate; lw.exp_probs_b = f32_bias;
                    lw.ffn_latent_down = q8_lat_dn; lw.ffn_latent_up = q8_lat_up;
                    lw.ffn_up_shexp = q8_sh_up; lw.ffn_down_shexp = q8_sh_dn;
                    lw.d_ep_up = ec.d_ep_up_all + lm.moe_idx * NEXP;
                    lw.d_ep_dn = ec.d_ep_dn_all + lm.moe_idx * NEXP;
                }
            }
        }
        (void) max_ctx;
    }
};

void test_dual_gpu_e2e_and_bench(bool do_bench) {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] dual-GPU E2E test requires 2 GPUs (found %d)\n", ndev);
        return;
    }
    constexpr int MAX_CTX = 4096;
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_for_pool = (free_b > ((size_t) 4 << 30)) ? (free_b - ((size_t) 4 << 30)) : (free_b / 2);
    const int adaptive_slots = std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES)));
    SyntheticFixture fx(adaptive_slots, 0, MAX_CTX);
    NcEngine eng(*fx.model, MAX_CTX);

    // 1. E2E prefill + decode + prefix reuse + Swap-Pool invariants
    std::atomic<bool> cancel{false};
    std::vector<int> prompt(64, 42);
    prompt[0] = 1;
    int processed = 0;
    int reused = eng.eval_prompt(prompt, cancel, nullptr, &processed);
    assert(reused == 0 && processed == 64 && eng.pos() == 64);

    for (int step = 0; step < 6; ++step) {
        const float* lg = eng.forward_one(10 + step, true);
        assert(lg != nullptr);
        for (int i = 0; i < 64; ++i) assert(std::isfinite(lg[i]));
    }
    assert(eng.pos() == 70);
    for (int c = 0; c < NCARD; ++c) {
        NcModel::check_ecache_invariants(fx.model->card(c).ecache);
    }

    // Prefix reuse check
    std::vector<int> prompt2 = eng.history();
    prompt2.push_back(99);
    int reused2 = eng.eval_prompt(prompt2, cancel, nullptr, &processed);
    assert(reused2 == 70 && processed == 71);
    auto vi = eng.vram_info();
    assert(vi.size() == 2 && vi[0].ec_swaps > 0);
    std::printf("  [PASS] Dual-GPU 40-layer NcEngine E2E + Swap-Pool promotion (swaps=%llu, hits=%llu, miss=%llu)\n",
                (unsigned long long) vi[0].ec_swaps,
                (unsigned long long) vi[0].ec_hits,
                (unsigned long long) vi[0].ec_miss);

    // 1b. Eager (FNX_DECODE_GRAPH=0) vs HIP Graph (FNX_DECODE_GRAPH=1) logit parity on short (<2048) and long (>=2560) contexts
    {
        setenv("FNX_DECODE_GRAPH", "0", 1);
        NcEngine eager_eng(*fx.model, MAX_CTX);
        unsetenv("FNX_DECODE_GRAPH");
        for (int ctx_len : {64, 2560}) {
            const std::vector<int> p = varied_prompt(ctx_len);
            eng.reset();
            eager_eng.reset();
            eng.eval_prompt(p, cancel, nullptr, nullptr);
            eager_eng.eval_prompt(p, cancel, nullptr, nullptr);
            for (int step = 0; step < 3; ++step) {
                const int tok = 25 + step;
                const float* lg_g = eng.forward_one(tok, true);
                const float* lg_e = eager_eng.forward_one(tok, true);
                assert(lg_g != nullptr && lg_e != nullptr);
                check_logits("graph vs eager step", lg_g, lg_e);
            }
        }
        std::printf("  [PASS] Eager vs HIP Graph B=1 Decode logit parity (ctx=64 & ctx=2560)\n");

        // 1c. Speculative verify_batch(B=6) + partial rollback(3) & full accept vs sequential forward_one parity
        const int32_t vtok[6] = {31, 45, 72, 88, 93, 105};
        for (int ctx_len : {64, 2560}) {
            const std::vector<int> p = varied_prompt(ctx_len);

            // Case A: Partial accept (keep 3 of 6) + subsequent forward_one(111)
            eng.reset();
            eager_eng.reset();
            eng.eval_prompt(p, cancel, nullptr, nullptr);
            eager_eng.eval_prompt(p, cancel, nullptr, nullptr);
            std::vector<std::vector<float>> ref_rows(6);
            for (int t = 0; t < 6; ++t) {
                const float* rl = eager_eng.forward_one(vtok[t], true);
                ref_rows[t].assign(rl, rl + VOCAB);
            }

            eng.verify_batch(vtok, 6, true);
            for (int t = 0; t < 6; ++t) {
                check_logits("verify row vs step", eng.verify_logits(t), ref_rows[t].data());
            }
            eng.rollback_verify(3);
            assert(eng.pos() == ctx_len + 3 && (int) eng.history().size() == ctx_len + 3);

            // Re-run eager from scratch for exact 3-token prefix + token 111
            eager_eng.reset();
            eager_eng.eval_prompt(p, cancel, nullptr, nullptr);
            for (int t = 0; t < 3; ++t) eager_eng.forward_one(vtok[t], false);
            const float* ref_after_rb = eager_eng.forward_one(111, true);
            const float* got_after_rb = eng.forward_one(111, true);
            check_logits("step after a partial rollback", got_after_rb, ref_after_rb);

            // Case B: Full accept verify_batch(need_full_logits=false -> GPU argmax) + subsequent forward_one(111)
            eng.reset();
            eager_eng.reset();
            eng.eval_prompt(p, cancel, nullptr, nullptr);
            eager_eng.eval_prompt(p, cancel, nullptr, nullptr);
            eng.verify_batch(vtok, 6, false);
            for (int t = 0; t < 6; ++t) {
                check_argmax(eng.verify_argmax(t), ref_rows[t]);
            }
            for (int t = 0; t < 6; ++t) eager_eng.forward_one(vtok[t], false);
            const float* ref_full = eager_eng.forward_one(111, true);
            const float* got_full = eng.forward_one(111, true);
            check_logits("step after a full accept", got_full, ref_full);
        }
        std::printf("  [PASS] Dual-GPU verify_batch(B=6) + GPU argmax + GDP rollback_verify(3) logit parity (ctx=64 & ctx=2560)\n");

        // 1c2. Draws from the tokens the cards select match draws from whole rows. These rows are flat, so a low temperature keeps
        // the draws to a few tokens; at temperature 1 more tokens are in range than fit, and the rows are fetched after all.
        {
            constexpr int DRAWS = 1200;
            SampleParams cold, warm;
            cold.temperature = 0.02f;
            cold.min_p = 0.02f;
            warm.temperature = 1.0f;
            warm.min_p = 0.005f;
            std::vector<float> rows;
            std::vector<int> drawn[2];
            auto draw = [&](const SampleParams& sp, int i) {
                std::mt19937_64 rng((uint64_t) i);
                bool ok = false;
                return eng.verify_sample_step(i % 6, i % 2 ? vtok[(i + 1) % 6] : -1, sp, 64, rng, ok);
            };
            for (const SampleParams* sp : {(const SampleParams*) nullptr, (const SampleParams*) &cold, (const SampleParams*) &warm}) {
                eng.reset();
                eng.eval_prompt(varied_prompt(64), cancel, nullptr, nullptr);
                eng.verify_batch(vtok, 6, true, sp);
                if (sp == &warm) {
                    for (int t = 0; t < 6; ++t) {
                        (void) draw(warm, t);
                        check_logits("row fetched after an overflow", eng.verify_logits(t), rows.data() + (size_t) t * VOCAB);
                    }
                    continue;
                }
                for (int i = 0; i < DRAWS; ++i) drawn[sp ? 1 : 0].push_back(draw(cold, i));
                float* host = const_cast<float*>(eng.verify_logits(0));
                if (!sp) rows.assign(host, host + (size_t) 6 * VOCAB);
                std::fill_n(host, (size_t) 6 * VOCAB, std::numeric_limits<float>::quiet_NaN());
            }
            int same = 0;
            for (int i = 0; i < DRAWS; ++i) same += drawn[0][(size_t) i] == drawn[1][(size_t) i];
            std::printf("  draws from selected candidates: %d of %d as from whole rows\n", same, DRAWS);
            if (same < DRAWS * 9 / 10) {
                std::fprintf(stderr, "  [FAIL] candidate sampling\n");
                std::exit(1);
            }
            std::printf("  [PASS] Sampling from selected candidates matches sampling from whole rows\n");
        }

        // 1d. Sweep verify_batch(B = 2, 3, 4, 8) HIP Graph (repeat twice to verify graph replay!) + rollback parity
        const int32_t sweep_toks[8] = {19, 37, 53, 71, 89, 107, 131, 149};
        // From 2045, B=4 and B=8 cross position 2048: their first rows see fewer tokens than the indexer selects
        for (int B_s : {2, 3, 4, 8}) {
            for (int ctx_len : {64, 2045, 2560}) {
                const std::vector<int> p = varied_prompt(ctx_len);

                eager_eng.reset();
                eager_eng.eval_prompt(p, cancel, nullptr, nullptr);
                std::vector<std::vector<float>> ref_rows((size_t) B_s);
                for (int t = 0; t < B_s; ++t) {
                    const float* rl = eager_eng.forward_one(sweep_toks[t], true);
                    ref_rows[(size_t) t].assign(rl, rl + VOCAB);
                }

                // Capture verify graph on pass 0, then replay captured graph on pass 1!
                for (int pass = 0; pass < 2; ++pass) {
                    eng.reset();
                    eng.eval_prompt(p, cancel, nullptr, nullptr);
                    eng.verify_batch(sweep_toks, B_s, false);
                    for (int t = 0; t < B_s; ++t) {
                        check_argmax(eng.verify_argmax(t), ref_rows[(size_t) t]);
                    }
                    const int keep = std::max(1, B_s / 2);
                    eng.rollback_verify(keep);
                    eager_eng.reset();
                    eager_eng.eval_prompt(p, cancel, nullptr, nullptr);
                    for (int t = 0; t < keep; ++t) eager_eng.forward_one(sweep_toks[t], false);
                    const float* ref_next = eager_eng.forward_one(163, true);
                    const float* got_next = eng.forward_one(163, true);
                    check_logits("step after a sweep rollback", got_next, ref_next);
                }
            }
        }
        std::printf("  [PASS] Dual-GPU verify_batch(B=2,3,4,8) HIP Graph capture+replay + GDP replay_all parity (ctx=64, across 2048 & ctx=2560)\n");
    }

    if (!do_bench) return;

    // 2. Benchmark on dual RX 7900 XTX (40 layers full 95B geometry)
    std::printf("\n=== Dual RX 7900 XTX Benchmark (95B 40-layer geometry) ===\n");
    for (int B : {32, 64, 128, 256, 512, 1024, 2048}) {
        if (B > PREFILL_MAX_B) continue;
        eng.reset();
        std::vector<int> tok(B, 17);
        // Warmup
        eng.forward_batch(tok.data(), B, false);
        eng.reset();
        const int reps = (B >= 1024) ? 2 : 3;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            eng.forward_batch(tok.data(), B, r == reps - 1);
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        std::printf("  Prefill B=%4d (ctx=0..%d): %.2f ms/chunk -> %.1f tok/s\n",
                    B, reps * B, ms, (double) B * 1000.0 / ms);
    }

    // Decode & Prefill at ctx=2048/2560 (triggers Lightning Indexer + Top-2048!)
    for (int B : {64, 512, 1024}) {
        eng.reset();
        std::vector<int> fill(2560, 17);
        eng.eval_prompt(fill, cancel, nullptr, nullptr);
        std::vector<int> chunk(B, 19);
        auto tp0 = std::chrono::steady_clock::now();
        eng.forward_batch(chunk.data(), B, false);
        auto tp1 = std::chrono::steady_clock::now();
        double pms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        std::printf("  Prefill B=%4d (ctx=2560): %.2f ms/chunk -> %.1f tok/s\n", B, pms, (double) B * 1000.0 / pms);
    }
    if (PREFILL_MAX_B >= 2048) {
        eng.reset();
        std::vector<int> fill(2048, 17);
        eng.eval_prompt(fill, cancel, nullptr, nullptr);
        std::vector<int> chunk(2048, 19);
        auto tp0 = std::chrono::steady_clock::now();
        eng.forward_batch(chunk.data(), 2048, false);
        auto tp1 = std::chrono::steady_clock::now();
        double pms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        std::printf("  Prefill B=2048 (ctx=2048): %.2f ms/chunk -> %.1f tok/s\n", pms, 2048.0 * 1000.0 / pms);
    }
    for (int ctx_base : {128, 2560}) {
        eng.reset();
        std::vector<int> fill(ctx_base, 17);
        eng.eval_prompt(fill, cancel, nullptr, nullptr);
        for (int w = 0; w < 16; ++w) eng.forward_one(20 + w, true);
        const int steps = 20;
        auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < steps; ++s) {
            eng.forward_one(30 + s, true);
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / steps;
        std::printf("  Decode B=1 (ctx=%4d): %.2f ms/tok -> %.1f tok/s\n",
                    ctx_base, ms, 1000.0 / ms);
    }
}

void test_dual_gpu_mtp() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] dual-GPU MTP test requires 2 GPUs\n");
        return;
    }

    // 1. CPU FP64 parity for MTP helper kernels (k_mtp_prep_in_batch<true/false>, k_mtp_init_norms_batch, k_res_add_rmsnorm_q8_batch)
    {
        CK(cudaSetDevice(0));
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
        constexpr int B_t = 3;
        constexpr int ROW_B = (N / 32) * Q8_0_BLOCK_SIZE;
        std::vector<uint8_t> h_embd((size_t) 16 * ROW_B);
        std::vector<float> ref_embd((size_t) B_t * N);
        std::vector<int32_t> h_toks = {3, 7, 11};
        for (int tok : h_toks) {
            std::vector<float> tmp(N);
            for (int i = 0; i < N; ++i) tmp[(size_t) i] = udist(rng);
            std::vector<uint8_t> raw_r; std::vector<int8_t> sq; std::vector<uint16_t> sd;
            quantize_q8_host(tmp.data(), 1, N, raw_r, sq, sd);
            std::memcpy(h_embd.data() + (size_t) tok * ROW_B, raw_r.data(), ROW_B);
        }
        std::vector<float> h_hin((size_t) B_t * N), nw0(N), nw1(N), h_upd((size_t) B_t * N);
        for (auto& v : h_hin) v = udist(rng);
        for (auto& v : h_upd) v = udist(rng);
        for (int i = 0; i < N; ++i) { nw0[(size_t) i] = 0.8f + 0.4f * udist(rng); nw1[(size_t) i] = 1.1f + 0.3f * udist(rng); }

        uint8_t* d_emb = nullptr; int32_t* d_tok = nullptr;
        float *d_hin = nullptr, *d_nw0 = nullptr, *d_nw1 = nullptr, *d_f32 = nullptr, *d_f32_b = nullptr;
        float *d_res = nullptr, *d_upd = nullptr, *d_xd0 = nullptr, *d_xd1 = nullptr;
        int8_t *d_xq0 = nullptr, *d_xq1 = nullptr;
        CK(cudaMalloc(&d_emb, h_embd.size())); CK(cudaMemcpy(d_emb, h_embd.data(), h_embd.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_tok, B_t * 4)); CK(cudaMemcpy(d_tok, h_toks.data(), B_t * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_hin, h_hin.size() * 4)); CK(cudaMemcpy(d_hin, h_hin.data(), h_hin.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_upd, h_upd.size() * 4)); CK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_nw0, N * 4)); CK(cudaMemcpy(d_nw0, nw0.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_nw1, N * 4)); CK(cudaMemcpy(d_nw1, nw1.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_res, B_t * N * 4));
        CK(cudaMalloc(&d_f32, B_t * N * 4)); CK(cudaMalloc(&d_f32_b, B_t * N * 4));
        CK(cudaMalloc(&d_xq0, B_t * N)); CK(cudaMalloc(&d_xd0, B_t * (N / 32) * 4));
        CK(cudaMalloc(&d_xq1, B_t * N)); CK(cudaMalloc(&d_xd1, B_t * (N / 32) * 4));

        // 1a. k_mtp_prep_in_batch<true> (embedding) and <false> (hidden)
        k_mtp_prep_in_batch<true><<<B_t, 512>>>(d_emb, d_tok, nullptr, d_nw0, 1e-5f, d_f32, d_xq0, d_xd0);
        k_mtp_prep_in_batch<false><<<B_t, 512>>>(nullptr, nullptr, d_hin, d_nw1, 1e-5f, d_f32_b, d_xq1, d_xd1);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_e(B_t * N), got_h(B_t * N), got_xd0(B_t * (N / 32)), got_xd1(B_t * (N / 32));
        std::vector<int8_t> got_xq0(B_t * N), got_xq1(B_t * N);
        CK(cudaMemcpy(got_e.data(), d_f32, B_t * N * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_h.data(), d_f32_b, B_t * N * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_xq0.data(), d_xq0, B_t * N, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_xd0.data(), d_xd0, B_t * (N / 32) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_xq1.data(), d_xq1, B_t * N, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_xd1.data(), d_xd1, B_t * (N / 32) * 4, cudaMemcpyDeviceToHost));

        for (int t = 0; t < B_t; ++t) {
            const uint8_t* row = h_embd.data() + (size_t) h_toks[(size_t) t] * ROW_B;
            std::vector<double> de(N), dh(N);
            double sse = 0.0, ssh = 0.0;
            for (int i = 0; i < N; ++i) {
                const uint8_t* bp = row + (i / 32) * Q8_0_BLOCK_SIZE;
                uint16_t d16; std::memcpy(&d16, bp, 2);
                de[(size_t) i] = (double) fp16_to_fp32_host(d16) * (double) (int8_t) bp[2 + (i & 31)];
                dh[(size_t) i] = (double) h_hin[(size_t) t * N + i];
                sse += de[(size_t) i] * de[(size_t) i];
                ssh += dh[(size_t) i] * dh[(size_t) i];
            }
            const double inve = 1.0 / std::sqrt(sse / N + 1e-5);
            const double invh = 1.0 / std::sqrt(ssh / N + 1e-5);
            for (int i = 0; i < N; ++i) {
                const double re = de[(size_t) i] * inve * nw0[(size_t) i];
                const double rh = dh[(size_t) i] * invh * nw1[(size_t) i];
                const float qe = (float) got_xq0[(size_t) t * N + i] * got_xd0[(size_t) t * (N / 32) + i / 32];
                const float qh = (float) got_xq1[(size_t) t * N + i] * got_xd1[(size_t) t * (N / 32) + i / 32];
                assert(approx(got_e[(size_t) t * N + i], re, 1e-4, 1e-4));
                assert(approx(got_h[(size_t) t * N + i], rh, 1e-4, 1e-4));
                assert(approx(qe, re, 2e-2, 2e-2));
                assert(approx(qh, rh, 2e-2, 2e-2));
            }
        }

        // 1b. k_mtp_init_norms_batch + k_res_add_rmsnorm_q8_batch parity
        k_mtp_init_norms_batch<<<B_t, 512>>>(d_res, d_upd, d_nw0, d_f32, d_xq0, d_xd0, d_nw1, d_f32_b, d_xq1, d_xd1, 1e-5f);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got_e.data(), d_f32, B_t * N * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_h.data(), d_f32_b, B_t * N * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < B_t; ++t) {
            double ss = 0.0;
            for (int i = 0; i < N; ++i) ss += (double) h_upd[(size_t) t * N + i] * (double) h_upd[(size_t) t * N + i];
            const double inv = 1.0 / std::sqrt(ss / N + 1e-5);
            for (int i = 0; i < N; ++i) {
                assert(approx(got_e[(size_t) t * N + i], h_upd[(size_t) t * N + i] * inv * nw0[(size_t) i], 1e-4, 1e-4));
                assert(approx(got_h[(size_t) t * N + i], h_upd[(size_t) t * N + i] * inv * nw1[(size_t) i], 1e-4, 1e-4));
            }
        }
        k_res_add_rmsnorm_q8_batch<<<B_t, 512>>>(d_res, d_upd, N, d_nw0, 1e-5f, d_f32, d_xq0, d_xd0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got_e.data(), d_f32, B_t * N * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < B_t; ++t) {
            double ss = 0.0;
            for (int i = 0; i < N; ++i) ss += (2.0 * h_upd[(size_t) t * N + i]) * (2.0 * h_upd[(size_t) t * N + i]);
            const double inv = 1.0 / std::sqrt(ss / N + 1e-5);
            for (int i = 0; i < N; ++i) {
                assert(approx(got_e[(size_t) t * N + i], 2.0 * h_upd[(size_t) t * N + i] * inv * nw0[(size_t) i], 1e-4, 1e-4));
            }
        }

        CK(cudaFree(d_emb)); CK(cudaFree(d_tok)); CK(cudaFree(d_hin)); CK(cudaFree(d_upd));
        CK(cudaFree(d_nw0)); CK(cudaFree(d_nw1)); CK(cudaFree(d_res)); CK(cudaFree(d_f32));
        CK(cudaFree(d_f32_b)); CK(cudaFree(d_xq0)); CK(cudaFree(d_xd0)); CK(cudaFree(d_xq1)); CK(cudaFree(d_xd1));
    }

    // 2. Full Dual-GPU NcEngine E2E with init_test_mtp() at ctx=64 and ctx=2560
    {
        constexpr int MAX_CTX = 3072;
        size_t free_b = 0, total_b = 0;
        CK(cudaSetDevice(0));
        CK(cudaMemGetInfo(&free_b, &total_b));
        // Reserve ~5 GiB headroom for MTP weights (800 MiB) + KV caches + arena
        const size_t avail_for_pool = (free_b > ((size_t) 5 << 30)) ? (free_b - ((size_t) 5 << 30)) : (free_b / 2);
        const int mtp_adaptive_slots = std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES)));
        SyntheticFixture fx(mtp_adaptive_slots, 0, MAX_CTX);
        fx.model->init_test_mtp();
        NcEngine eng(*fx.model, MAX_CTX);
        assert(eng.has_mtp());
        std::atomic<bool> cancel{false};

        for (int ctx_len : {64, 2560}) {
            eng.reset();
            assert(eng.pos() == 0 && eng.mtp_pos() == 0);
            std::vector<int> prompt((size_t) ctx_len, 23);
            prompt[0] = 1;
            int processed = 0;
            eng.eval_prompt(prompt, cancel, nullptr, &processed);
            assert(processed == ctx_len && eng.pos() == ctx_len);
            assert(eng.mtp_pos() == eng.pos() - 1);

            std::vector<int> drafts;
            std::vector<float> h0(N, 0.0f);
            auto t0 = std::chrono::steady_clock::now();
            eng.mtp_draft(19, 3, drafts, h0.data());
            auto t1 = std::chrono::steady_clock::now();
            const double draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            assert((int) drafts.size() == 3);
            for (int d : drafts) assert(d >= 0 && d < VOCAB);
            for (float v : h0) assert(std::isfinite(v));

            int32_t vtok[4] = {19, drafts[0], drafts[1], drafts[2]};
            eng.verify_batch(vtok, 4, false);
            eng.rollback_verify(2);
            eng.mtp_sync_after_verify(vtok, 1, true);
            assert(eng.pos() == ctx_len + 2);
            assert(eng.mtp_pos() == eng.pos() - 1);

            // Also test lookup fallback sync (!used_mtp_step0) + forward_one invariant
            eng.mtp_draft(31, 2, drafts);
            int32_t ltok[3] = {31, 33, 35};
            eng.verify_batch(ltok, 3, false);
            eng.rollback_verify(2);
            eng.mtp_sync_after_verify(ltok, 1, false);
            assert(eng.mtp_pos() == eng.pos() - 1);

            const float* lg = eng.forward_one(41, true);
            assert(lg != nullptr && std::isfinite(lg[0]));
            assert(eng.mtp_pos() == eng.pos() - 1);

            // Confirm another mtp_draft round runs cleanly after verify + sync + forward_one
            eng.mtp_draft(43, 3, drafts);
            assert((int) drafts.size() == 3);
            // Drawn drafts: the distribution holds each draft, adds up to 1, and peaks at the draft made without drawing.
            eng.set_mtp_draft_vocab(4096);
            if (eng.draws_drafts()) {
                SampleParams sp;
                sp.temperature = 1.0f;
                std::mt19937_64 rng(7);
                eng.mtp_draft(43, 1, drafts);
                const int best = drafts[0];
                NcEngine::DraftDraw draw{sp, rng, {}};
                eng.mtp_draft(43, 3, drafts, nullptr, nullptr, nullptr, &draw);
                assert(drafts.size() == 3 && draw.dist.size() == 3);
                for (size_t k = 0; k < 3; ++k) {
                    double sum = 0.0;
                    for (const auto& e : draw.dist[k].p) sum += e.second;
                    assert(std::fabs(sum - 1.0) < 1e-3 && draw.dist[k].at(drafts[k]) > 0.0);
                    if (k == 0) for (const auto& e : draw.dist[k].p) assert(e.second <= draw.dist[k].at(best));
                }
                std::printf("  [PASS] Drawn MTP drafts (ctx=%d, %zu tokens to draw from)\n", ctx_len, draw.dist[0].p.size());
            }
            eng.set_mtp_draft_vocab(0);
            std::printf("  [PASS] Dual-GPU MTP parity + E2E draft(K=3)/verify/rollback/sync (ctx=%d, mtp_draft_3=%.2f ms)\n",
                        ctx_len, draft_ms);
        }
    }

    // 3. FNX_MTP_SPLIT_HEAD: with half of the shortlist on card 1, the draft is still the best token of the whole vocabulary
    {
        SyntheticFixture fx(4000, 0, 1024);
        fx.model->init_test_mtp();
        setenv("FNX_MTP_SPLIT_HEAD", "1", 1);
        NcEngine eng(*fx.model, 1024);
        unsetenv("FNX_MTP_SPLIT_HEAD");
        std::atomic<bool> cancel{false};
        eng.eval_prompt(varied_prompt(64), cancel, nullptr, nullptr);
        const int anchors = 160;
        std::vector<int> full, split;
        auto draft_all = [&](int base, std::vector<int>& out) {
            eng.set_mtp_draft_vocab(base);
            std::vector<int> d;
            for (int a = 0; a < anchors; ++a) {
                eng.mtp_draft(100 + a * 811, 1, d);
                out.push_back(d[0]);
            }
        };
        draft_all(0, full);
        draft_all(VOCAB_CARD, split);
        int lower = 0, moved = 0, wrong = 0;
        for (int a = 0; a < anchors; ++a) {
            if (full[(size_t) a] >= VOCAB_CARD) continue;   // not in the shortlist
            (full[(size_t) a] < VOCAB_CARD / 2 ? lower : moved)++;
            wrong += split[(size_t) a] != full[(size_t) a];
        }
        std::printf("  split draft head: %d tokens from card 0, %d from the rows moved to card 1, %d wrong\n", lower, moved, wrong);
        if (wrong != 0 || lower == 0 || moved == 0) {
            std::fprintf(stderr, "  [FAIL] split draft head\n");
            std::exit(1);
        }
        std::printf("  [PASS] Split MTP draft head\n");
    }
}

void test_phase2_kernels() {
    auto check_or_die = [](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] %s\n", msg);
            std::exit(1);
        }
    };
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. k_indexer_topk_det_fast parity (continuous + 5000-tie case at n_kv = 10000)
    {
        const int n_kv = 10000;
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<float> h_sc(n_kv);
            for (int i = 0; i < n_kv; ++i) {
                h_sc[i] = (mode == 1 && i >= 1000 && i < 6000) ? 3.25f : (dist(rng) * 2.0f + 5.0f);
            }
            std::vector<int> ref_idx(n_kv);
            std::iota(ref_idx.begin(), ref_idx.end(), 0);
            std::partial_sort(ref_idx.begin(), ref_idx.begin() + IDX_TOP_K, ref_idx.end(),
                              [&](int a, int b) {
                                  if (h_sc[a] != h_sc[b]) return h_sc[a] > h_sc[b];
                                  return a < b;
                              });
            ref_idx.resize(IDX_TOP_K);
            std::sort(ref_idx.begin(), ref_idx.end());

            float* d_sc = nullptr;
            int32_t* d_tk = nullptr;
            CK(cudaMalloc(&d_sc, n_kv * sizeof(float)));
            CK(cudaMalloc(&d_tk, IDX_TOP_K * sizeof(int32_t)));
            CK(cudaMemcpy(d_sc, h_sc.data(), n_kv * sizeof(float), cudaMemcpyHostToDevice));
            k_indexer_topk_det_fast<<<1, 256>>>(d_sc, n_kv - 1, n_kv, d_tk);
            CK(cudaDeviceSynchronize());
            std::vector<int32_t> got(IDX_TOP_K);
            CK(cudaMemcpy(got.data(), d_tk, IDX_TOP_K * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::sort(got.begin(), got.end());
            for (int i = 0; i < IDX_TOP_K; ++i) check_or_die(got[i] == ref_idx[i], "k_indexer_topk_det_fast mismatch");
            CK(cudaFree(d_sc));
            CK(cudaFree(d_tk));
        }
        std::printf("  [PASS] GPU k_indexer_topk_det_fast (n_kv=10000 continuous & 5000-tie)\n");
    }

    // 1b. k_select_candidates finds exactly the tokens in range, and counts those that do not fit
    {
        constexpr int B = 3, PART = 16, N_PARTS = VOCAB_CARD / PART;
        std::normal_distribution<float> nd(0.0f, 2.0f);
        std::vector<float> lg((size_t) B * VOCAB_CARD), part((size_t) B * N_PARTS, -INFINITY);
        for (float& v : lg) v = nd(rng);
        lg[5] = std::numeric_limits<float>::quiet_NaN();
        lg[6] = -INFINITY;
        std::fill(lg.begin() + 2 * VOCAB_CARD, lg.end(), -INFINITY);   // a row without tokens
        for (size_t i = 0; i < lg.size(); ++i) if (std::isfinite(lg[i])) part[i / PART] = std::max(part[i / PART], lg[i]);
        float *d_lg = nullptr, *d_part = nullptr, *d_range = nullptr;
        CandBlock* d_out = nullptr;
        CK(cudaMalloc(&d_lg, lg.size() * sizeof(float)));
        CK(cudaMalloc(&d_part, part.size() * sizeof(float)));
        CK(cudaMalloc(&d_range, sizeof(float)));
        CK(cudaMalloc(&d_out, (size_t) B * CAND_BLOCKS * sizeof(CandBlock)));
        CK(cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_part, part.data(), part.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (const float range : {2.0f, 7.0f}) {
            CK(cudaMemcpy(d_range, &range, sizeof(float), cudaMemcpyHostToDevice));
            k_select_candidates<<<dim3((unsigned) CAND_BLOCKS, (unsigned) B), 256>>>(d_lg, VOCAB_CARD, d_part, N_PARTS, d_range, d_out);
            CK(cudaDeviceSynchronize());
            std::vector<CandBlock> out((size_t) B * CAND_BLOCKS);
            CK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(CandBlock), cudaMemcpyDeviceToHost));
            bool overflow = false;
            for (int t = 0; t < 2; ++t) {
                const float* row = lg.data() + (size_t) t * VOCAB_CARD;
                float best = -INFINITY;
                for (int i = 0; i < VOCAB_CARD; ++i) if (std::isfinite(row[i])) best = std::max(best, row[i]);
                std::vector<std::vector<int>> want((size_t) CAND_BLOCKS);
                for (int i = 0; i < VOCAB_CARD; ++i) if (row[i] >= best - range) want[(size_t) (i / 256 % CAND_BLOCKS)].push_back(i);
                for (int b = 0; b < CAND_BLOCKS; ++b) {
                    const CandBlock& o = out[(size_t) (t * CAND_BLOCKS + b)];
                    const std::vector<int>& w = want[(size_t) b];
                    check_or_die(o.row_max == best && o.n == (int) w.size(), "k_select_candidates count");
                    std::vector<int> got(o.id, o.id + std::min(o.n, CandBlock::CAP));
                    for (size_t i = 0; i < got.size(); ++i) check_or_die(o.logit[i] == row[got[i]], "k_select_candidates logit");
                    std::sort(got.begin(), got.end());
                    overflow |= o.n > CandBlock::CAP;
                    check_or_die(o.n > CandBlock::CAP ? std::includes(w.begin(), w.end(), got.begin(), got.end()) : got == w, "k_select_candidates tokens");
                }
            }
            check_or_die(out[2 * CAND_BLOCKS].row_max == -INFINITY, "k_select_candidates empty row");
            check_or_die(overflow == (range > 5.0f), "k_select_candidates overflow");
        }
        CK(cudaFree(d_lg));
        CK(cudaFree(d_part));
        CK(cudaFree(d_range));
        CK(cudaFree(d_out));
        std::printf("  [PASS] GPU k_select_candidates (all tokens in range, overflow counted)\n");
    }

    // 2. Two-Stage 64-token Envelope-Pruned Indexer vs full-scan (n_kv=16384, B=1 & B=3, 0 false negatives!)
    {
        const int n_kv = 16384;
        const int max_ctx = n_kv + 8;
        const int max_pages = (max_ctx + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
        std::vector<float> h_ki((size_t) n_kv * IDX_DIM);
        // One page in three is hot: more than IDX_TOP_K tokens score above the bound of a cold page, so cold pages are pruned
        for (int s = 0; s < n_kv; ++s) {
            const int p = s / IDX_ENV_PAGE;
            const float sc = (p % 3 == 0) ? 1.5f : 0.01f;
            for (int d = 0; d < IDX_DIM; ++d) h_ki[(size_t) s * IDX_DIM + d] = dist(rng) * sc;
        }
        // Quantize K to Q8_0
        std::vector<int8_t> h_kq((size_t) n_kv * IDX_DIM);
        std::vector<uint16_t> h_kd((size_t) n_kv * 4);
        for (int s = 0; s < n_kv; ++s) {
            for (int b = 0; b < 4; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h_ki[(size_t) s * IDX_DIM + b * 32 + i]));
                const float d = amax / 127.0f;
                const uint16_t dh = fp32_to_fp16_host(d);
                const float df = fp16_to_fp32_host(dh);
                h_kd[(size_t) s * 4 + b] = dh;
                const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = (int) std::llrint(h_ki[(size_t) s * IDX_DIM + b * 32 + i] * inv);
                    h_kq[(size_t) s * IDX_DIM + b * 32 + i] = (int8_t) std::max(-127, std::min(127, q));
                }
            }
        }
        int8_t* d_kq = nullptr; uint16_t* d_kd = nullptr;
        uint16_t *d_emin = nullptr, *d_emax = nullptr;
        float *d_q = nullptr, *d_w = nullptr, *d_sc = nullptr, *d_ub = nullptr, *d_tau = nullptr;
        int32_t *d_pos = nullptr, *d_tk_ref = nullptr, *d_tk_got = nullptr, *d_ci = nullptr;
        uint32_t *d_hist = nullptr, *d_meta = nullptr, *d_cu = nullptr;
        CK(cudaMalloc(&d_kq, h_kq.size()));
        CK(cudaMalloc(&d_kd, h_kd.size() * 2));
        CK(cudaMalloc(&d_emin, (size_t) max_pages * IDX_DIM * 2));
        CK(cudaMalloc(&d_emax, (size_t) max_pages * IDX_DIM * 2));
        CK(cudaMalloc(&d_q, (size_t) 3 * IDX_HEADS * IDX_DIM * 4));
        CK(cudaMalloc(&d_w, (size_t) 3 * IDX_HEADS * 4));
        CK(cudaMalloc(&d_sc, (size_t) 3 * max_ctx * 4));
        CK(cudaMalloc(&d_ub, (size_t) 3 * max_pages * 4));
        CK(cudaMalloc(&d_tau, (size_t) 3 * 4));
        CK(cudaMalloc(&d_pos, 4));
        CK(cudaMalloc(&d_tk_ref, (size_t) 3 * IDX_TOP_K * 4));
        CK(cudaMalloc(&d_tk_got, (size_t) 3 * IDX_TOP_K * 4));
        CK(cudaMalloc(&d_hist, (size_t) 3 * IDX_VERIFY_HIST_BINS * 4));
        CK(cudaMalloc(&d_meta, (size_t) 3 * 4 * 4));
        CK(cudaMalloc(&d_ci, (size_t) 3 * IDX_CAND_CAP * 4));
        CK(cudaMalloc(&d_cu, (size_t) 3 * IDX_CAND_CAP * 4));

        CK(cudaMemcpy(d_kq, h_kq.data(), h_kq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kd, h_kd.data(), h_kd.size() * 2, cudaMemcpyHostToDevice));
        k_idx_env_update_range<<<n_kv / IDX_ENV_PAGE, 128>>>(d_kq, d_kd, d_emin, d_emax, 0, n_kv);

        std::vector<float> hq((size_t) 3 * IDX_HEADS * IDX_DIM), hw((size_t) 3 * IDX_HEADS);
        for (auto& v : hq) v = dist(rng) * 0.5f;
        for (auto& v : hw) v = std::fabs(dist(rng)) * 0.5f + 0.1f;
        CK(cudaMemcpy(d_q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        const int32_t pos0 = n_kv - 3;
        CK(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice));

        // Full scan ref
        CK(cudaMemset(d_hist, 0, (size_t) 3 * IDX_VERIFY_HIST_BINS * 4));
        CK(cudaMemset(d_meta, 0, (size_t) 3 * 4 * 4));
        k_indexer_scores_and_hist_q8_batch<3><<<512, 256>>>(d_q, d_w, d_kq, d_kd, d_sc, max_ctx, d_pos, d_hist);
        k_indexer_hist_thresh_batch<<<3, 512>>>(d_hist, d_pos, d_meta);
        k_indexer_filter_batch<<<dim3(64, 3), 256>>>(d_sc, max_ctx, d_pos, d_meta, d_tk_ref, d_ci, d_cu);
        k_indexer_finish_batch<<<3, 1024>>>(d_sc, max_ctx, d_pos, d_meta, d_ci, d_cu, d_tk_ref);
        std::vector<float> h_sc_ref((size_t) 3 * max_ctx);
        uint32_t h_rmeta[4] = {};
        CK(cudaMemcpy(h_sc_ref.data(), d_sc, h_sc_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_rmeta, d_meta, 16, cudaMemcpyDeviceToHost));

        // Two-stage pruned
        CK(cudaMemset(d_hist, 0, (size_t) 3 * IDX_VERIFY_HIST_BINS * 4));
        CK(cudaMemset(d_meta, 0, (size_t) 3 * 4 * 4));
        CK(cudaMemset(d_sc, 0, (size_t) 3 * max_ctx * 4));
        k_idx_page_ub_batch<3><<<dim3((max_pages + 7) / 8, 3), 256>>>(d_q, d_w, d_emin, d_emax, d_pos, max_pages, d_ub);
        k_idx_seed_tau_batch<3><<<3, 256>>>(d_q, d_w, d_kq, d_kd, d_pos, max_pages, d_ub, d_tau);
        k_idx_scores_pruned_and_hist_q8_batch<3><<<256, 256>>>(d_q, d_w, d_kq, d_kd, d_ub, d_tau, max_pages, d_sc, max_ctx, d_pos, d_hist);
        k_indexer_hist_thresh_batch<<<3, 512>>>(d_hist, d_pos, d_meta);
        k_idx_filter_pruned_batch<<<dim3(64, 3), 256>>>(d_sc, d_ub, d_tau, max_pages, max_ctx, d_pos, d_meta, d_tk_got, d_ci, d_cu);
        k_indexer_finish_batch<<<3, 1024>>>(d_sc, max_ctx, d_pos, d_meta, d_ci, d_cu, d_tk_got);
        CK(cudaDeviceSynchronize());

        std::vector<int32_t> h_ref((size_t) 3 * IDX_TOP_K), h_got((size_t) 3 * IDX_TOP_K);
        std::vector<float> h_ub((size_t) 3 * max_pages), h_tau(3);
        CK(cudaMemcpy(h_ref.data(), d_tk_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_got.data(), d_tk_got, h_got.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_ub.data(), d_ub, h_ub.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_tau.data(), d_tau, 12, cudaMemcpyDeviceToHost));

        int skipped = 0, total_p = 0;
        for (int t = 0; t < 3; ++t) {
            std::vector<int32_t> r(h_ref.begin() + t * IDX_TOP_K, h_ref.begin() + (t + 1) * IDX_TOP_K);
            std::vector<int32_t> g(h_got.begin() + t * IDX_TOP_K, h_got.begin() + (t + 1) * IDX_TOP_K);
            std::sort(r.begin(), r.end());
            std::sort(g.begin(), g.end());
            if (r != g) {
                std::vector<int32_t> diff_rg, diff_gr;
                std::set_difference(r.begin(), r.end(), g.begin(), g.end(), std::back_inserter(diff_rg));
                std::set_difference(g.begin(), g.end(), r.begin(), r.end(), std::back_inserter(diff_gr));
                uint32_t h_meta[4] = {};
                CK(cudaMemcpy(h_meta, d_meta + t * 4, 16, cudaMemcpyDeviceToHost));
                std::vector<float> h_sc_t(max_ctx);
                CK(cudaMemcpy(h_sc_t.data(), d_sc + (size_t) t * max_ctx, max_ctx * 4, cudaMemcpyDeviceToHost));
                int n_sc_diff = 0;
                for (int s = 0; s <= pos0 + t; ++s) {
                    if (std::fabs(h_sc_t[s] - h_sc_ref[(size_t) t * max_ctx + s]) > 1e-4f) ++n_sc_diff;
                }
                const int d0 = diff_rg.empty() ? -1 : diff_rg[0];
                const int p0 = d0 >= 0 ? d0 / IDX_ENV_PAGE : -1;
                std::fprintf(stderr, "  [IDX-DIAG] t=%d tau=%.4f rmeta=[%u,%u,%u,%u] gmeta=[%u,%u,%u,%u] sc_diff=%d miss=%zu extra=%zu ex=(id=%d,p=%d,ub=%.4f,rsc=%.4f,gsc=%.4f)\n",
                             t, h_tau[t], h_rmeta[0], h_rmeta[1], h_rmeta[2], h_rmeta[3],
                             h_meta[0], h_meta[1], h_meta[2], h_meta[3], n_sc_diff,
                             diff_rg.size(), diff_gr.size(), d0, p0,
                             p0 >= 0 ? h_ub[(size_t) t * max_pages + p0] : -1.0f,
                             d0 >= 0 ? h_sc_ref[(size_t) t * max_ctx + d0] : -1.0f,
                             d0 >= 0 ? h_sc_t[d0] : -1.0f);
                check_or_die(false, "Two-Stage Envelope Indexer mismatch vs full scan");
            }
            const int np = (pos0 + t + IDX_ENV_PAGE) / IDX_ENV_PAGE;
            for (int p = 0; p < np; ++p) {
                ++total_p;
                if (h_ub[(size_t) t * max_pages + p] < h_tau[t]) ++skipped;
            }
        }
        std::printf("  [PASS] GPU Two-Stage 64-tok Envelope Indexer (0 FN vs full scan, pruned %.1f%% pages)\n",
                    100.0 * skipped / total_p);
        // The full fallback (too many ties) must skip the pruned pages: their scores are left from an earlier token
        CK(cudaMemset(d_sc, 0x7f, (size_t) 3 * max_ctx * 4));
        CK(cudaMemset(d_tk_got, 0xff, (size_t) 3 * IDX_TOP_K * 4));
        CK(cudaMemset(d_hist, 0, (size_t) 3 * IDX_VERIFY_HIST_BINS * 4));
        k_idx_scores_pruned_and_hist_q8_batch<3><<<256, 256>>>(d_q, d_w, d_kq, d_kd, d_ub, d_tau, max_pages, d_sc, max_ctx, d_pos, d_hist);
        const uint32_t h_flag[12] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(d_meta, h_flag, sizeof(h_flag), cudaMemcpyHostToDevice));
        k_indexer_finish_batch<<<3, 1024>>>(d_sc, max_ctx, d_pos, d_meta, d_ci, d_cu, d_tk_got, d_ub, d_tau, max_pages);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_got.data(), d_tk_got, h_got.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < 3; ++t) {
            std::sort(h_ref.begin() + t * IDX_TOP_K, h_ref.begin() + (t + 1) * IDX_TOP_K);
            std::sort(h_got.begin() + t * IDX_TOP_K, h_got.begin() + (t + 1) * IDX_TOP_K);
        }
        check_or_die(skipped > 0 && h_ref == h_got, "Two-Stage fallback picks tokens of pruned pages");
        CK(cudaFree(d_kq)); CK(cudaFree(d_kd)); CK(cudaFree(d_emin)); CK(cudaFree(d_emax));
        CK(cudaFree(d_q)); CK(cudaFree(d_w)); CK(cudaFree(d_sc)); CK(cudaFree(d_ub)); CK(cudaFree(d_tau));
        CK(cudaFree(d_pos)); CK(cudaFree(d_tk_ref)); CK(cudaFree(d_tk_got));
        CK(cudaFree(d_hist)); CK(cudaFree(d_meta)); CK(cudaFree(d_ci)); CK(cudaFree(d_cu));
    }

    // 3. RDNA3 Wave32 INT8 WMMA 3-Bucket Grouped MXFP4 MoE parity (cnt=7, 23, 75 -> all 3 buckets + tail!)
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (strata_wmma_gfx11_device()) {
        const int counts[3] = {7, 23, 75};
        const int M = 7 + 23 + 75;
        const int B_tok = (M + TOPK - 1) / TOPK + 1;
        std::vector<int32_t> h_tk(M);
        std::vector<float> h_tw(M);
        int idx = 0;
        for (int ei = 0; ei < 3; ++ei) {
            for (int c = 0; c < counts[ei]; ++c) {
                h_tk[idx] = ei * 10;
                h_tw[idx] = 0.25f + 0.05f * (float) (c % 5);
                ++idx;
            }
        }
        // Build 3 random MXFP4 experts
        std::vector<std::vector<uint8_t>> h_up(3, std::vector<uint8_t>(EXP_UP_BYTES));
        std::vector<std::vector<uint8_t>> h_dn(3, std::vector<uint8_t>(EXP_DN_BYTES));
        std::mt19937 erng(777);
        for (int ei = 0; ei < 3; ++ei) {
            for (size_t i = 0; i < EXP_UP_QS_BYTES; ++i) h_up[ei][i] = (uint8_t) (erng() & 0xFFu);
            for (size_t i = EXP_UP_QS_BYTES; i < EXP_UP_BYTES; ++i) h_up[ei][i] = (uint8_t) (123 + (erng() % 4));
            for (size_t i = 0; i < EXP_DN_QS_BYTES; ++i) h_dn[ei][i] = (uint8_t) (erng() & 0xFFu);
            for (size_t i = EXP_DN_QS_BYTES; i < EXP_DN_BYTES; ++i) h_dn[ei][i] = (uint8_t) (123 + (erng() % 4));
        }
        std::vector<uint8_t*> d_up(3), d_dn(3);
        std::vector<const char*> h_ep_up(NEXP, nullptr), h_ep_dn(NEXP, nullptr);
        for (int ei = 0; ei < 3; ++ei) {
            CK(cudaMalloc(&d_up[ei], EXP_UP_BYTES));
            CK(cudaMalloc(&d_dn[ei], EXP_DN_BYTES));
            CK(cudaMemcpy(d_up[ei], h_up[ei].data(), EXP_UP_BYTES, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_dn[ei], h_dn[ei].data(), EXP_DN_BYTES, cudaMemcpyHostToDevice));
            h_ep_up[ei * 10] = (const char*) d_up[ei];
            h_ep_dn[ei * 10] = (const char*) d_dn[ei];
        }
        std::vector<float> h_lat((size_t) B_tok * MOE_LATENT);
        for (auto& v : h_lat) v = dist(rng) * 0.5f;

        const char **d_ep_up = nullptr, **d_ep_dn = nullptr;
        int32_t *d_tk = nullptr, *d_bn3 = nullptr, *d_bexp = nullptr, *d_boff = nullptr, *d_bcnt = nullptr, *d_gt = nullptr;
        float *d_tw = nullptr, *d_gw = nullptr, *d_lat = nullptr, *d_lat_d = nullptr, *d_mh_d = nullptr, *d_upd = nullptr;
        int8_t *d_lat_q = nullptr, *d_mh_q = nullptr;
        constexpr int TS = 64;
        CK(cudaMalloc(&d_ep_up, NEXP * sizeof(const char*)));
        CK(cudaMalloc(&d_ep_dn, NEXP * sizeof(const char*)));
        CK(cudaMemcpy(d_ep_up, h_ep_up.data(), NEXP * sizeof(const char*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ep_dn, h_ep_dn.data(), NEXP * sizeof(const char*), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_tk, M * 4)); CK(cudaMalloc(&d_tw, M * 4));
        CK(cudaMemcpy(d_tk, h_tk.data(), M * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tw, h_tw.data(), M * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_bn3, 12));
        CK(cudaMalloc(&d_bexp, 3 * TS * 4)); CK(cudaMalloc(&d_boff, 3 * TS * 4)); CK(cudaMalloc(&d_bcnt, 3 * TS * 4));
        CK(cudaMalloc(&d_gt, M * 4)); CK(cudaMalloc(&d_gw, M * 4));
        CK(cudaMalloc(&d_lat, h_lat.size() * 4));
        CK(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_lat_q, (size_t) B_tok * MOE_LATENT));
        CK(cudaMalloc(&d_lat_d, (size_t) B_tok * EXP_UP_NB * 4));
        CK(cudaMalloc(&d_mh_q, (size_t) M * FF_EXP_CARD));
        CK(cudaMalloc(&d_mh_d, (size_t) M * EXP_DN_NB * 4));
        CK(cudaMalloc(&d_upd, (size_t) B_tok * (N + MOE_LATENT) * 4));
        CK(cudaMemset(d_upd, 0, (size_t) B_tok * (N + MOE_LATENT) * 4));

        k_quantize_q8_1_batch<<<dim3((EXP_UP_NB + 3) / 4, B_tok), 128>>>(d_lat, d_lat_q, d_lat_d, MOE_LATENT, EXP_UP_NB);
        k_moe_group_tokens_bucket<<<1, NEXP>>>(d_tk, d_tw, M, TS, d_bn3, d_bexp, d_boff, d_bcnt, d_gt, d_gw, nullptr);
        k_mxfp4_moe_up_wmma_i8_bucket<16><<<dim3(FF_EXP_CARD / 64, TS), 256>>>(d_ep_up, d_bn3 + 0, d_bexp + 0 * TS, d_boff + 0 * TS, d_bcnt + 0 * TS, d_gt, d_lat_q, d_lat_d, d_mh_q, d_mh_d);
        k_mxfp4_moe_up_wmma_i8_bucket<32><<<dim3(FF_EXP_CARD / 64, TS), 256>>>(d_ep_up, d_bn3 + 1, d_bexp + 1 * TS, d_boff + 1 * TS, d_bcnt + 1 * TS, d_gt, d_lat_q, d_lat_d, d_mh_q, d_mh_d);
        k_mxfp4_moe_up_wmma_i8_bucket<64><<<dim3(FF_EXP_CARD / 64, TS), 256>>>(d_ep_up, d_bn3 + 2, d_bexp + 2 * TS, d_boff + 2 * TS, d_bcnt + 2 * TS, d_gt, d_lat_q, d_lat_d, d_mh_q, d_mh_d);
        k_mxfp4_moe_down_wmma_i8_bucket<16><<<dim3(MOE_LATENT / 64, TS), 256>>>(d_ep_dn, d_bn3 + 0, d_bexp + 0 * TS, d_boff + 0 * TS, d_bcnt + 0 * TS, d_gt, d_gw, d_mh_q, d_mh_d, d_upd, N + MOE_LATENT);
        k_mxfp4_moe_down_wmma_i8_bucket<32><<<dim3(MOE_LATENT / 64, TS), 256>>>(d_ep_dn, d_bn3 + 1, d_bexp + 1 * TS, d_boff + 1 * TS, d_bcnt + 1 * TS, d_gt, d_gw, d_mh_q, d_mh_d, d_upd, N + MOE_LATENT);
        k_mxfp4_moe_down_wmma_i8_bucket<64><<<dim3(MOE_LATENT / 64, TS), 256>>>(d_ep_dn, d_bn3 + 2, d_bexp + 2 * TS, d_boff + 2 * TS, d_bcnt + 2 * TS, d_gt, d_gw, d_mh_q, d_mh_d, d_upd, N + MOE_LATENT);
        CK(cudaDeviceSynchronize());

        // Compare bucket outputs against CPU FP64 for token 0..B_tok-1
        std::vector<float> got_upd((size_t) B_tok * (N + MOE_LATENT));
        CK(cudaMemcpy(got_upd.data(), d_upd, got_upd.size() * 4, cudaMemcpyDeviceToHost));
        auto dot_split_ref = [](const uint8_t* qs_row, const uint8_t* sc_row, const float* x, int n_in) -> float {
            static constexpr int8_t KVAL[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
            double acc = 0.0;
            const int nb = n_in / 32;
            for (int b = 0; b < nb; ++b) {
                const double sc = (double) e8m0_to_fp32_half(sc_row[b]);
                const uint8_t* q = qs_row + b * 16;
                double blk = 0.0;
                for (int j = 0; j < 16; ++j) {
                    blk += (double) KVAL[q[j] & 0x0F] * (double) x[b * 32 + j];
                    blk += (double) KVAL[q[j] >> 4]   * (double) x[b * 32 + j + 16];
                }
                acc += blk * sc;
            }
            return (float) acc;
        };
        std::vector<int8_t> got_mhq((size_t) M * FF_EXP_CARD);
        std::vector<float> got_mhd((size_t) M * EXP_DN_NB);
        CK(cudaMemcpy(got_mhq.data(), d_mh_q, got_mhq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_mhd.data(), d_mh_d, got_mhd.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<int32_t> h_gt(M);
        CK(cudaMemcpy(h_gt.data(), d_gt, h_gt.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<int32_t> h_bn3(3);
        CK(cudaMemcpy(h_bn3.data(), d_bn3, 12, cudaMemcpyDeviceToHost));

        // Build Q8_1 quantized lat on host matching k_quantize_q8_1_batch
        std::vector<float> h_lat_qref(h_lat.size());
        for (int tok = 0; tok < B_tok; ++tok) {
            for (int b = 0; b < EXP_UP_NB; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(h_lat[(size_t) tok * MOE_LATENT + b * 32 + j]));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const int q = (int) std::lrintf(h_lat[(size_t) tok * MOE_LATENT + b * 32 + j] * inv_d);
                    h_lat_qref[(size_t) tok * MOE_LATENT + b * 32 + j] = (float) q * d;
                }
            }
        }

        std::vector<double> ref_upd((size_t) B_tok * MOE_LATENT, 0.0);
        std::vector<double> ref_upd_q8((size_t) B_tok * MOE_LATENT, 0.0);
        double max_up_u8_err = 0.0;
        int w_up_p = -1, w_up_r = -1;
        double w_up_g = 0.0, w_up_rf = 0.0;
        for (int pair = 0; pair < M; ++pair) {
            const int p = h_gt[pair];
            const int tok = p / TOPK;
            const int ei = h_tk[p] / 10;
            std::vector<float> h_mid(FF_EXP_CARD), h_mid_qref(FF_EXP_CARD), h_mid_gpu(FF_EXP_CARD);
            for (int r = 0; r < FF_EXP_CARD; ++r) {
                const float v = dot_split_ref(h_up[ei].data() + (size_t) r * EXP_UP_QS_ROW_BYTES,
                                              h_up[ei].data() + EXP_UP_QS_BYTES + (size_t) r * EXP_UP_NB,
                                              h_lat.data() + (size_t) tok * MOE_LATENT, MOE_LATENT);
                h_mid[r] = clamped_relu_sqr(v);
                const float vq = dot_split_ref(h_up[ei].data() + (size_t) r * EXP_UP_QS_ROW_BYTES,
                                               h_up[ei].data() + EXP_UP_QS_BYTES + (size_t) r * EXP_UP_NB,
                                               h_lat_qref.data() + (size_t) tok * MOE_LATENT, MOE_LATENT);
                h_mid_qref[r] = clamped_relu_sqr(vq);
                const uint8_t qg = reinterpret_cast<const uint8_t*>(got_mhq.data())[(size_t) pair * FF_EXP_CARD + r];
                h_mid_gpu[r] = (float) qg * got_mhd[(size_t) pair * EXP_DN_NB + (r >> 5)];
            }
            // Compare GPU uint8[0..255] quantized up output against host uint8-quantized h_mid_qref
            for (int b = 0; b < EXP_DN_NB; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::fmax(amax, h_mid_qref[b * 32 + j]);
                const float d = amax * (1.0f / 255.0f);
                const float inv_d = (amax > 0.0f) ? (255.0f / amax) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const int r = b * 32 + j;
                    const int qr = std::min(255, std::max(0, (int) std::lrintf(h_mid_qref[r] * inv_d)));
                    const float ref_deq = (float) qr * d;
                    const double e = std::fabs((double) h_mid_gpu[r] - (double) ref_deq) / (1.0 + std::fabs((double) ref_deq));
                    if (e > max_up_u8_err) { max_up_u8_err = e; w_up_p = pair; w_up_r = r; w_up_g = h_mid_gpu[r]; w_up_rf = ref_deq; }
                }
            }
            for (int r = 0; r < 8; ++r) {
                const float dval = dot_split_ref(h_dn[ei].data() + (size_t) r * EXP_DN_QS_ROW_BYTES,
                                                 h_dn[ei].data() + EXP_DN_QS_BYTES + (size_t) r * EXP_DN_NB,
                                                 h_mid.data(), FF_EXP_CARD);
                ref_upd[(size_t) tok * MOE_LATENT + r] += (double) dval * (double) h_tw[p];
                const float dval_q = dot_split_ref(h_dn[ei].data() + (size_t) r * EXP_DN_QS_ROW_BYTES,
                                                   h_dn[ei].data() + EXP_DN_QS_BYTES + (size_t) r * EXP_DN_NB,
                                                   h_mid_gpu.data(), FF_EXP_CARD);
                ref_upd_q8[(size_t) tok * MOE_LATENT + r] += (double) dval_q * (double) h_tw[p];
            }
        }
        double max_rel = 0.0, max_dn_exact = 0.0;
        double sum_err2 = 0.0, sum_ref2 = 0.0;
        int w_t = -1, w_r = -1; double w_g = 0.0, w_rf = 0.0;
        for (int tok = 0; tok < B_tok; ++tok) {
            for (int r = 0; r < 8; ++r) {
                const double g = got_upd[(size_t) tok * (N + MOE_LATENT) + N + r];
                const double rf = ref_upd[(size_t) tok * MOE_LATENT + r];
                const double rq = ref_upd_q8[(size_t) tok * MOE_LATENT + r];
                const double err = std::fabs(g - rf) / (1.0 + std::fabs(rf));
                const double err_q = std::fabs(g - rq) / (1.0 + std::fabs(rq));
                sum_err2 += (g - rf) * (g - rf);
                sum_ref2 += rf * rf;
                if (err > max_rel) { max_rel = err; w_t = tok; w_r = r; w_g = g; w_rf = rf; }
                if (err_q > max_dn_exact) max_dn_exact = err_q;
            }
        }
        const double tot_rms_rel = std::sqrt(sum_err2 / (sum_ref2 + 1e-12));
        std::printf("  [DIAG] b_n3=[%d,%d,%d] up_vs_u8=%.5f(pair=%d,r=%d,g=%.3f,rf=%.3f) dn_vs_mh=%.5f rms_rel=%.5f max_rel=%.4f(tok=%d,r=%d,g=%.3f,rf=%.3f)\n",
                    h_bn3[0], h_bn3[1], h_bn3[2],
                    max_up_u8_err, w_up_p, w_up_r, w_up_g, w_up_rf,
                    max_dn_exact, tot_rms_rel, max_rel, w_t, w_r, w_g, w_rf);
        check_or_die(max_up_u8_err < 2e-2, "INT8 WMMA up kernel mismatch vs u8 reference (rounding boundary tolerant)");
        check_or_die(max_dn_exact < 1e-3, "INT8 WMMA down kernel mismatch vs exact mh_q/mh_d reference");
        check_or_die(tot_rms_rel < 0.025, "INT8 WMMA 3-Bucket RMS rel err too high vs FP64");
        std::printf("  [PASS] GPU RDNA3 INT8/U8 WMMA 3-Bucket MXFP4 MoE (cnt=7,23,75 dn_exact=%.5f rms_rel=%.5f)\n",
                    max_dn_exact, tot_rms_rel);

        for (int ei = 0; ei < 3; ++ei) { CK(cudaFree(d_up[ei])); CK(cudaFree(d_dn[ei])); }
        CK(cudaFree(d_ep_up)); CK(cudaFree(d_ep_dn)); CK(cudaFree(d_tk)); CK(cudaFree(d_tw));
        CK(cudaFree(d_bn3)); CK(cudaFree(d_bexp)); CK(cudaFree(d_boff)); CK(cudaFree(d_bcnt));
        CK(cudaFree(d_gt)); CK(cudaFree(d_gw)); CK(cudaFree(d_lat)); CK(cudaFree(d_lat_q));
        CK(cudaFree(d_lat_d)); CK(cudaFree(d_mh_q)); CK(cudaFree(d_mh_d)); CK(cudaFree(d_upd));
    }
#endif
}

void test_phase3_elastic_kv_and_cpu_experts() {
    auto check_or_die = [](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] %s\n", msg);
            std::exit(1);
        }
    };
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] Phase 3 GPU tests require 2 GPUs\n");
        return;
    }

    // 1. HIP Elastic KV (reserve -> ensure 2 MiB -> write -> ensure 6 MiB -> verify -> trim(0) -> re-ensure)
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    for (int dev = 0; dev < 2; ++dev) {
        check_or_die(ElasticBuf::supported(dev), "ElasticBuf::supported returned false on gfx1100");
        ElasticBuf eb0, eb1;
        const size_t cs = ElasticBuf::chunk_size();
        check_or_die(eb0.reserve(dev, 4 * cs) && eb1.reserve(dev, 4 * cs), "ElasticBuf::reserve failed");
        check_or_die(eb0.mapped_bytes() == 0, "expected 0 mapped_bytes after reserve");
        check_or_die(eb0.ensure(cs) && eb1.ensure(cs), "ElasticBuf::ensure(1 chunk) failed");
        std::vector<uint32_t> p0(1024), p1(1024), r0(1024), r1(1024);
        for (int i = 0; i < 1024; ++i) { p0[i] = 0x11110000u + (uint32_t) i; p1[i] = 0x22220000u + (uint32_t) i; }
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(eb0.base(), p0.data(), 4096, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(eb1.base(), p1.data(), 4096, cudaMemcpyHostToDevice));
        check_or_die(eb0.ensure(3 * cs), "ElasticBuf::ensure(3 chunks) failed");
        check_or_die(eb0.mapped_bytes() == 3 * cs, "unexpected mapped_bytes after grow");
        CK(cudaMemcpy(eb0.base() + 2 * cs, p1.data(), 4096, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(r0.data(), eb0.base(), 4096, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r1.data(), eb0.base() + 2 * cs, 4096, cudaMemcpyDeviceToHost));
        check_or_die(r0 == p0 && r1 == p1, "ElasticBuf data corruption or aliasing after grow");
        CK(cudaMemcpy(r1.data(), eb1.base(), 4096, cudaMemcpyDeviceToHost));
        check_or_die(r1 == p1, "ElasticBuf cross-buffer aliasing");
        eb0.trim(0);
        check_or_die(eb0.mapped_bytes() == 0, "ElasticBuf::trim(0) did not release chunks");
        check_or_die(eb0.ensure(cs), "ElasticBuf re-ensure after trim failed");
        eb0.release();
        eb1.release();
    }
    std::printf("  [PASS] Phase 3 HIP Elastic KV (GPU 0 & 1 grow/no-alias/trim(0)/re-ensure)\n");
#endif

    // 2. Dual-GPU NcEngine E2E parity: FNX_CPU_EXPERTS=1 vs FNX_CPU_EXPERTS=0 (with 5 full GTT-spilled MoE layers)
    constexpr int MAX_CTX = 512;
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_for_pool = (free_b > ((size_t) 5 << 30)) ? (free_b - ((size_t) 5 << 30)) : (free_b / 2);
    const int adaptive_slots = std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES)));
    SyntheticFixture fx(adaptive_slots, 0, MAX_CTX);

    // Populate first 64 host slots with realistic non-zero MXFP4 weights so CPU path computes non-trivial values
    std::mt19937 rng(9001);
    for (int c = 0; c < NCARD; ++c) {
        NcExpertCache& ec = fx.model->card(c).ecache;
        const int n_fill = std::min(ec.n_host_slots, 64);
        for (int hs = 0; hs < n_fill; ++hs) {
            uint8_t* slot = reinterpret_cast<uint8_t*>(ec.h_pool) + (size_t) hs * EXP_SLOT_BYTES;
            for (size_t i = 0; i < EXP_UP_QS_BYTES; ++i) slot[i] = (uint8_t) (rng() & 0xFFu);
            for (size_t i = EXP_UP_QS_BYTES; i < EXP_UP_BYTES; ++i) slot[i] = (uint8_t) (123 + (rng() % 3));
            uint8_t* dn = slot + EXP_UP_BYTES;
            for (size_t i = 0; i < EXP_DN_QS_BYTES; ++i) dn[i] = (uint8_t) (rng() & 0xFFu);
            for (size_t i = EXP_DN_QS_BYTES; i < EXP_DN_BYTES; ++i) dn[i] = (uint8_t) (123 + (rng() % 3));
        }
        // Disable swap promotion during parity test so both engines see identical GTT spill placement
        ec.promote_on = false;
    }

    std::vector<int> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[i] = 1 + (i * 7) % 1000;
    const int32_t vtoks[4] = {12, 13, 14, 15};
    std::atomic<bool> cancel{false};

    std::vector<float> ref_dec(VOCAB), ref_ver(VOCAB);
    std::vector<float> got_dec(VOCAB), got_ver(VOCAB);
    uint64_t cpu_done = 0;

    {
        setenv("FNX_CPU_EXPERTS", "0", 1);
        setenv("FNX_PREFIX_CACHE", "0", 1);
        NcEngine eng(*fx.model, MAX_CTX);
        eng.eval_prompt(prompt, cancel, nullptr, nullptr);
        const float* ld = eng.forward_one(77, true);
        std::memcpy(ref_dec.data(), ld, (size_t) VOCAB * sizeof(float));
        eng.verify_batch(vtoks, 4, true);
        std::memcpy(ref_ver.data(), eng.verify_logits(3), (size_t) VOCAB * sizeof(float));
    }
    {
        setenv("FNX_CPU_EXPERTS", "1", 1);
        setenv("FNX_PREFIX_CACHE", "0", 1);
        NcEngine eng(*fx.model, MAX_CTX);
        eng.eval_prompt(prompt, cancel, nullptr, nullptr);
        const float* ld = eng.forward_one(77, true);
        std::memcpy(got_dec.data(), ld, (size_t) VOCAB * sizeof(float));
        eng.verify_batch(vtoks, 4, true);
        std::memcpy(got_ver.data(), eng.verify_logits(3), (size_t) VOCAB * sizeof(float));
        cpu_done = eng.cpu_experts_done();
    }
    unsetenv("FNX_CPU_EXPERTS");
    unsetenv("FNX_PREFIX_CACHE");

    check_or_die(cpu_done > 0, "FNX_CPU_EXPERTS=1 executed 0 CPU experts");
    check_logits("CPU experts, step", got_dec.data(), ref_dec.data());
    check_logits("CPU experts, verify row", got_ver.data(), ref_ver.data());
    std::printf("  [PASS] Phase 3 Dual-GPU FNX_CPU_EXPERTS=1 (AVX-512 VNNI mailbox, done=%llu)\n", (unsigned long long) cpu_done);
}

// The checkpoint that eval_prompt takes inside a pass holds the state a pass that stops there leaves behind,
// and the prompt continues from it alike whether the KV comes from host memory or is still on the cards.
void test_checkpoint_inside_a_pass() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] checkpoint inside a pass requires 2 GPUs\n");
        return;
    }
    constexpr int MAX_CTX = 512;
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_for_pool = (free_b > ((size_t) 5 << 30)) ? (free_b - ((size_t) 5 << 30)) : (free_b / 2);
    SyntheticFixture fx(std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES))), 0, MAX_CTX);
    fx.model->init_test_mtp();
    for (int c = 0; c < NCARD; ++c) fx.model->card(c).ecache.promote_on = false;

    std::vector<int> p1(256), p2;
    for (int i = 0; i < 256; ++i) p1[(size_t) i] = 1 + (i * 13) % 5000;
    p2 = p1;
    for (int i = 192; i < 256; ++i) p2[(size_t) i] = 6000 + i;
    std::atomic<bool> cancel{false};

    struct Out {
        std::vector<float> lg;
        std::vector<int> drafts;
    };
    auto finish = [](NcEngine& eng) {
        Out o;
        const float* lg = eng.forward_one(99, true);
        o.lg.assign(lg, lg + VOCAB);
        eng.mtp_draft(99, 3, o.drafts);
        return o;
    };
    // conv state, recurrent state and draft hidden state of the checkpoint at 192, for both cards
    using Parts = std::array<std::vector<float>, 3>;
    auto checkpoint = [&](NcEngine& eng) {
        const auto hit = eng.prefix_cache()->lookup(p2.data(), 193);
        assert(hit.checkpoint != nullptr && hit.matched_tokens == 192);
        const size_t n_gdp = (size_t) fx.model->arch().n_gdp_layers;
        const size_t conv = n_gdp * 3 * GDP_C_CARD, state = n_gdp * GDP_H_CARD * GDP_D * GDP_V;
        const uint8_t* src = hit.checkpoint->state_bytes.data();
        assert(hit.checkpoint->state_bytes.size() == NCARD * (conv + state + N) * 4);
        Parts out;
        for (int c = 0; c < NCARD; ++c) {
            const float* f = reinterpret_cast<const float*>(src);
            out[0].insert(out[0].end(), f, f + conv);
            src += conv * 4;
            f = reinterpret_cast<const float*>(src);
            out[1].insert(out[1].end(), f, f + state);
            src += state * 4;
            f = reinterpret_cast<const float*>(src);
            out[2].insert(out[2].end(), f, f + N);
            src += N * 4;
        }
        return out;
    };
    auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
        double err = 0, sq = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            err += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
            sq += (double) a[i] * a[i];
        }
        return std::sqrt(err / sq);
    };

    setenv("FNX_PREFIX_CACHE", "1", 1);
    setenv("FNX_PREFIX_CACHE_MIB", "256", 1);
    {
        NcEngine eng(*fx.model, MAX_CTX);
        eng.reset();
        eng.forward_batch(p2.data(), 192, false);
        eng.save_decode_checkpoint();
        eng.forward_batch(p2.data() + 192, 64, true);
        // the page before the checkpoint is only saved once the draft model has passed it
        eng.save_decode_checkpoint();
        const Parts want = checkpoint(eng);
        const Out two = finish(eng);

        eng.clear_prefix_cache();
        eng.reset();
        assert(eng.eval_prompt(p2, cancel, nullptr, nullptr) == 0);
        const Parts got = checkpoint(eng);
        const Out one = finish(eng);

        eng.reset();
        assert(eng.eval_prompt(p2, cancel, nullptr, nullptr) == 192);
        const Out host = finish(eng);
        // decode on with a rejected draft, then send p1 and p2: both go back to 192 with the KV on the cards
        const int32_t v[4] = {99, 5, 6, 7};
        eng.verify_batch(v, 4, true);
        eng.rollback_and_mtp_sync(2, v, 1, false);
        assert(eng.eval_prompt(p1, cancel, nullptr, nullptr) == 192);
        assert(eng.eval_prompt(p2, cancel, nullptr, nullptr) == 192);
        const Out live = finish(eng);

        std::fprintf(stderr, "  [DIAG] checkpoint in a pass, relative rms error: conv %.2g, state %.2g, draft %.2g; logits one pass %.2g, restored %.2g, rewound %.2g\n",
                     rel(want[0], got[0]), rel(want[1], got[1]), rel(want[2], got[2]),
                     rel(two.lg, one.lg), rel(two.lg, host.lg), rel(two.lg, live.lg));
        for (int k = 0; k < 3; ++k) assert(rel(want[(size_t) k], got[(size_t) k]) < 0.05);
        for (const Out* o : {&one, &host, &live}) {
            check_logits("prompt with a checkpoint inside", o->lg.data(), two.lg.data());
            assert(o->drafts.size() == 3);
        }
    }
    // An empty thinking block ends the prompt and is missing from the next turn: the checkpoint has to lie before it, also
    // when the block starts a page's last token (193) or the next page (194).
    for (int total : {193, 194, 200}) {
        NcEngine eng(*fx.model, MAX_CTX);
        std::vector<int> turn(p1.begin(), p1.begin() + total - 2);
        std::vector<int> next = turn;
        turn.push_back(THINK_ID);
        turn.push_back(THINK_END_ID);
        for (int i = 0; i < 40; ++i) next.push_back(7000 + i);
        eng.eval_prompt(turn, cancel, nullptr, nullptr);
        for (int i = 0; i < 5; ++i) eng.forward_one(7000 + i, true);
        const int want = (total - 2) / 64 * 64;
        const int got  = eng.eval_prompt(next, cancel, nullptr, nullptr);
        if (got != want) {
            std::fprintf(stderr, "  [FAIL] a turn after an empty thinking block: %d of %d prompt tokens reused, expected %d\n", got, total, want);
            std::exit(1);
        }
    }
    unsetenv("FNX_PREFIX_CACHE");
    unsetenv("FNX_PREFIX_CACHE_MIB");
    std::printf("  [PASS] A checkpoint inside a prefill pass equals one at its end, and restores from host memory and on the cards\n");
    std::printf("  [PASS] An empty thinking block at the end of a prompt does not cost the next turn its checkpoint\n");
}

void test_phase4_prefix_cache_parity() {
    auto check_or_die = [](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "  [FAIL] %s\n", msg);
            std::exit(1);
        }
    };
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] Phase 4 prefix cache test requires 2 GPUs\n");
        return;
    }
    constexpr int MAX_CTX = 512;
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_for_pool = (free_b > ((size_t) 5 << 30)) ? (free_b - ((size_t) 5 << 30)) : (free_b / 2);
    const int adaptive_slots = std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES)));
    SyntheticFixture fx(adaptive_slots, 0, MAX_CTX);
    fx.model->init_test_mtp();
    for (int c = 0; c < NCARD; ++c) fx.model->card(c).ecache.promote_on = false;

    std::vector<int> p1(256), p2(256);
    for (int i = 0; i < 256; ++i) p1[i] = 1 + (i * 13) % 5000;
    p2 = p1;
    for (int i = 192; i < 256; ++i) p2[i] = 6000 + i;
    std::atomic<bool> cancel{false};

    std::vector<float> cold_lg(VOCAB), hit_lg(VOCAB);
    {
        setenv("FNX_PREFIX_CACHE", "0", 1);
        NcEngine eng(*fx.model, MAX_CTX);
        int reused = eng.eval_prompt(p2, cancel, nullptr, nullptr);
        check_or_die(reused == 0, "cold run unexpectedly reused tokens");
        const float* lg = eng.forward_one(99, true);
        std::memcpy(cold_lg.data(), lg, (size_t) VOCAB * sizeof(float));
    }
    {
        setenv("FNX_PREFIX_CACHE", "1", 1);
        setenv("FNX_PREFIX_CACHE_MIB", "256", 1);
        NcEngine eng(*fx.model, MAX_CTX);
        int r1 = eng.eval_prompt(p1, cancel, nullptr, nullptr);
        check_or_die(r1 == 0 && eng.prefix_cache_pages() >= 3, "prefix cache did not save 64-tok pages");
        eng.reset();
        int r2 = eng.eval_prompt(p2, cancel, nullptr, nullptr);
        check_or_die(r2 == 192, "expected prefix cache hit of 192 tokens across RESET");
        const float* lg = eng.forward_one(99, true);
        std::memcpy(hit_lg.data(), lg, (size_t) VOCAB * sizeof(float));
        // Also verify MTP draft runs cleanly after prefix cache restore
        std::vector<int> drafts;
        eng.mtp_draft(99, 2, drafts);
        check_or_die(drafts.size() == 2, "MTP draft failed after prefix cache restore");
    }
    unsetenv("FNX_PREFIX_CACHE");
    unsetenv("FNX_PREFIX_CACHE_MIB");

    check_logits("prefix cache hit vs cold", hit_lg.data(), cold_lg.data());
    std::printf("  [PASS] Phase 4 Dual-GPU 64-tok Radix Prefix Cache (192 reused + MTP)\n");
}

// One card fails in a forward pass that the other card runs: the next request has to work and score as before.
void test_recovery_after_a_one_card_error(int rounds) {   // about 10 s a round: card 0 waits that long for card 1
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] one-card error recovery requires 2 GPUs\n");
        return;
    }
    constexpr int MAX_CTX = 512;
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_for_pool = (free_b > ((size_t) 5 << 30)) ? (free_b - ((size_t) 5 << 30)) : (free_b / 2);
    SyntheticFixture fx(std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES))), 0, MAX_CTX);
    fx.model->init_test_mtp();
    for (int c = 0; c < NCARD; ++c) fx.model->card(c).ecache.promote_on = false;
    setenv("FNX_PREFIX_CACHE", "0", 1);
    NcEngine eng(*fx.model, MAX_CTX);
    unsetenv("FNX_PREFIX_CACHE");

    std::vector<int> p(100);
    for (int i = 0; i < 100; ++i) p[(size_t) i] = 1 + (i * 13) % 5000;
    std::atomic<bool> cancel{false};
    auto score = [&]() {
        eng.eval_prompt(p, cancel, nullptr, nullptr);
        eng.forward_one(7, true);
        const float* lg = eng.forward_one(9, true);
        return std::vector<float>(lg, lg + VOCAB);
    };
    const std::vector<float> before = score();
    for (int round = 0; round < rounds; ++round) {
        g_fault_card1_forward.store(true);
        bool threw = false;
        try {
            eng.forward_one(11, true);
        } catch (const std::exception&) {
            threw = true;
        }
        std::vector<float> after;
        std::string err;
        try {
            after = score();
        } catch (const std::exception& e) {
            err = e.what();
        }
        if (!threw || after.empty()) {
            std::fprintf(stderr, "  [FAIL] after a one-card error (round %d): threw=%d %s\n", round, (int) threw, err.c_str());
            std::exit(1);
        }
        check_logits("after a one-card error", after.data(), before.data());
    }
    std::printf("  [PASS] The engine works again after an error on one card\n");
}

// A verify of six tokens must give the logits of six single steps, whichever switches are on and however the cards exchange.
void test_switches_match_single_steps() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] engine switches require 2 GPUs\n");
        return;
    }
    constexpr int MAX_CTX = 3072;
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_for_pool = (free_b > ((size_t) 7 << 30)) ? (free_b - ((size_t) 7 << 30)) : (free_b / 2);
    SyntheticFixture fx(std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES))), 0, MAX_CTX);
    fx.model->init_test_mtp();
    for (int c = 0; c < NCARD; ++c) fx.model->card(c).ecache.promote_on = false;
    setenv("FNX_PREFIX_CACHE", "0", 1);
    std::atomic<bool> cancel{false};
    struct Run {
        std::vector<std::vector<float>> prefill, rows;
        std::vector<float> h0;
    };
    auto rel_rms = [](const std::vector<float>& got, const std::vector<float>& ref) {
        double d2 = 0.0, w2 = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            d2 += ((double) got[i] - ref[i]) * ((double) got[i] - ref[i]);
            w2 += (double) ref[i] * ref[i];
        }
        return std::sqrt(d2 / w2);
    };
    // The third run writes two whole index pages token by token before
    // position 2048, where the indexer starts to select.
    auto run = [&](NcEngine& eng, bool verify) {
        Run r;
        auto keep = [&](const float* lg) { r.rows.emplace_back(lg, lg + VOCAB); };
        const int runs[][2] = {{40, 3}, {1000, 3}, {1910, 26}};   // prompt tokens, rounds of six
        for (const auto& rn : runs) {
            eng.reset();
            eng.eval_prompt(varied_prompt(rn[0]), cancel, nullptr, nullptr);
            r.prefill.emplace_back(eng.last_logits(), eng.last_logits() + VOCAB);
            for (int round = 0; round < rn[1]; ++round) {
                const int32_t toks[6] = {31 + round * 7, 45 + round * 11, 72 + round * 13, 88 + round * 17, 93 + round * 19, 105 + round * 23};
                if (verify) {
                    eng.verify_batch(toks, 6, true);
                    for (int t = 0; t < 6; ++t) keep(eng.verify_logits(t));
                    eng.mtp_sync_after_verify(toks, 5, false);
                } else {
                    for (int t : toks) keep(eng.forward_one(t, true));
                }
            }
            if (rn[1] > 3) continue;   // over many rounds two equal runs drift apart by up to 7 % in the MTP state
            std::vector<int> d;
            std::vector<float> h(N);
            eng.mtp_draft(19, 1, d, h.data());
            r.h0.insert(r.h0.end(), h.begin(), h.end());
        }
        return r;
    };
    Run want;
    {
        NcEngine eng(*fx.model, MAX_CTX);
        want = run(eng, false);
    }
    const char* switches[][2] = {{"FNX_PEER", "1"}, {"FNX_PEER", "0"}, {"FNX_IDX_TWO_STAGE", "1"}, {"FNX_MOE_PF_I8", "1"}};
    for (const auto& sw : switches) {
        setenv(sw[0], sw[1], 1);
        NcEngine eng(*fx.model, MAX_CTX);
        unsetenv(sw[0]);
        const Run got = run(eng, true);
        double prefill = 0.0, rows = 0.0;
        for (size_t i = 0; i < want.prefill.size(); ++i) prefill = std::max(prefill, rel_rms(got.prefill[i], want.prefill[i]));
        for (size_t i = 0; i < want.rows.size(); ++i) rows = std::max(rows, rel_rms(got.rows[i], want.rows[i]));
        const double mtp = rel_rms(got.h0, want.h0);
        const bool ok = prefill < 0.1 && rows < 0.1 && mtp < 0.05;
        std::printf("  [%s] %s=%s: off by %.4f (prefill), %.4f (verify rows), %.4f (MTP state)\n", ok ? "PASS" : "FAIL", sw[0], sw[1], prefill, rows, mtp);
        if (!ok) std::exit(1);
    }
    unsetenv("FNX_PREFIX_CACHE");
}

// Both cards run the same model state and only split the work, so after a prefill pass they must hold the same bits. A sum that
// differs in the last place makes them pick different experts later. The logit checks above are too coarse to see it.
void test_cards_agree_after_prefill() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] card agreement requires 2 GPUs\n");
        return;
    }
    constexpr int MAX_CTX = 4096;
    SyntheticFixture fx(9000, 0, MAX_CTX);
    const std::vector<float> no_bias(NEXP, 0.0f);   // the fixture's bias sends every token to the same ten experts
    for (int c = 0; c < NCARD; ++c) {
        fx.model->card(c).ecache.promote_on = false;
        CK(cudaSetDevice(c));
        for (int l = 0; l < NL; ++l) {
            if (fx.arch.layers[l].ffn_exp <= 0) continue;
            CK(cudaMemcpy(fx.model->card(c).L[l].exp_probs_b, no_bias.data(), NEXP * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    setenv("FNX_PREFIX_CACHE", "0", 1);
    NcEngine eng(*fx.model, MAX_CTX);
    unsetenv("FNX_PREFIX_CACHE");
    std::vector<int> p(2112);
    std::mt19937 rng(5);
    for (int& v : p) v = 1 + (int) (rng() % 200000);

    for (int B : {5, 64, 256, 2048}) {
        eng.reset();
        eng.forward_batch(p.data(), B, false);
        if (test_streams(eng, 0, B) != test_streams(eng, 1, B)) {
            std::fprintf(stderr, "  [FAIL] the cards hold different streams after a pass of %d tokens\n", B);
            std::exit(1);
        }
    }
    std::printf("  [PASS] Both cards hold identical streams after a prefill pass (B=5, 64, 256, 2048)\n");

    // The indexer weights of one token do not depend on how many tokens share its pass.
    std::vector<float> w[2];
    for (int k = 0; k < 2; ++k) {
        eng.reset();
        eng.forward_batch(p.data(), 2048, false);
        g_test_idx_w.assign((size_t) fx.arch.n_attn_layers * IDX_HEADS, 0.0f);
        eng.forward_batch(p.data() + 2048, k == 0 ? 1 : 16, false);
        w[k] = g_test_idx_w;
        g_test_idx_w.clear();
    }
    double err = 0, sq = 0;
    for (size_t i = 0; i < w[0].size(); ++i) {
        err += ((double) w[0][i] - w[1][i]) * ((double) w[0][i] - w[1][i]);
        sq += (double) w[1][i] * w[1][i];
    }
    const double rel = std::sqrt(err / sq);
    if (!(rel < 0.1)) {
        std::fprintf(stderr, "  [FAIL] indexer weights of a one-token pass differ from a 16-token pass: rel rms %.3g\n", rel);
        std::exit(1);
    }
    std::printf("  [PASS] Indexer weights of a one-token pass match a 16-token pass (rel rms %.2g)\n", rel);
}

// The two failures a request must survive or report: no memory for the prefix cache, and CPU experts that never answer.
void test_cache_save_and_cpu_stall() {   // about 10 s: the card waits that long for the CPU
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] cache save and CPU stall require 2 GPUs\n");
        return;
    }
    constexpr int MAX_CTX = 512;
    SyntheticFixture fx(9000, 0, MAX_CTX);
    for (int c = 0; c < NCARD; ++c) fx.model->card(c).ecache.promote_on = false;
    setenv("FNX_PREFIX_CACHE_MIB", "256", 1);
    NcEngine eng(*fx.model, MAX_CTX);
    unsetenv("FNX_PREFIX_CACHE_MIB");
    std::vector<int> p(100);
    for (int i = 0; i < 100; ++i) p[(size_t) i] = 1 + (i * 13) % 5000;
    std::atomic<bool> cancel{false};
    auto score = [&]() {
        eng.reset();
        eng.clear_prefix_cache();
        eng.eval_prompt(p, cancel, nullptr, nullptr);
        const float* lg = eng.forward_one(9, true);
        return std::vector<float>(lg, lg + VOCAB);
    };
    const std::vector<float> want = score();

    g_fault_prefix_save.store(true);
    check_logits("a prompt whose cache save failed", score().data(), want.data());
    assert(!g_fault_prefix_save.load());
    std::printf("  [PASS] A failed prefix cache save does not fail the request\n");

    score();
    const uint64_t done = eng.cpu_experts_done();
    g_fault_cpu_stall.store(true);
    bool threw = false;
    try {
        eng.forward_one(11, true);
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw || done == 0) {
        std::fprintf(stderr, "  [FAIL] CPU experts that never answer: threw=%d, experts done before=%llu\n", (int) threw, (unsigned long long) done);
        std::exit(1);
    }
    check_logits("after the CPU experts stalled", score().data(), want.data());
    std::printf("  [PASS] CPU experts that never answer end in an error, and the next request works\n");

    // Rows without a finite logit are told apart from token 0, on every way a token is read.
    std::vector<float> norm[NCARD];
    const std::vector<float> nan((size_t) N, NAN);
    for (int c = 0; c < NCARD; ++c) {
        norm[c].resize((size_t) N);
        CK(cudaSetDevice(c));
        CK(cudaMemcpy(norm[c].data(), fx.model->card(c).output_norm, N * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fx.model->card(c).output_norm, nan.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    }
    score();
    std::mt19937_64 rng(1);
    SampleParams greedy, warm;
    warm.temperature = 0.5f;
    warm.min_p = 0.05f;
    const int32_t v[4] = {9, 5, 6, 7};
    bool ok = false;
    const int one = eng.sample(greedy, eng.history(), rng);
    eng.verify_batch(v, 4, false);
    const int argmax = eng.verify_argmax(1);
    eng.verify_batch(v, 4, true, &warm);
    const int cand = eng.verify_sample_step(1, 6, warm, 64, rng, ok);
    eng.verify_batch(v, 4, true);
    const int row = eng.verify_sample_step(1, 6, warm, 64, rng, ok);
    for (int c = 0; c < NCARD; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMemcpy(fx.model->card(c).output_norm, norm[c].data(), N * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (one != -1 || argmax != -1 || cand != -1 || row != -1 || ok) {
        std::fprintf(stderr, "  [FAIL] rows without a finite logit gave tokens %d %d %d %d\n", one, argmax, cand, row);
        std::exit(1);
    }
    check_logits("after the bad rows", score().data(), want.data());
    std::printf("  [PASS] Rows without a finite logit are reported, not read as token 0\n");
}

}  // namespace

// FNX_KV_LEND: experts in memory the KV cache does not use yet. The answers stay the same, the KV gets its memory back, and a new conversation lends again.
void test_kv_lending(bool bench) {
    constexpr int MAX_CTX = 262144;
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] KV lending needs 2 GPUs\n");
        return;
    }
    SyntheticFixture fx(bench ? 11766 : 6000, 0, MAX_CTX);
    setenv("FNX_PREFIX_CACHE", "0", 1);
    setenv("FNX_ECACHE_CHECK", "1", 1);
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto prompt_of = [](int n, int salt) {
        std::vector<int> p((size_t) n);
        for (int i = 0; i < n; ++i) p[(size_t) i] = 1 + (int) (((uint32_t) i * 2654435761u + (uint32_t) salt * 977u) % 100000u);
        return p;
    };
    struct Run {
        std::vector<float> logits;
        std::vector<int> lent;
        uint64_t misses = 0;
        double decode_ms = 0, prefill_s = 0;
    };
    auto run = [&](const char* lend) {
        setenv("FNX_KV_LEND", lend, 1);
        Run r;
        NcEngine eng(*fx.model, MAX_CTX);
        std::atomic<bool> cancel{false};
        auto note = [&](const float* l) {
            if (l) r.logits.insert(r.logits.end(), l, l + VOCAB);
            r.lent.push_back(std::min(eng.lent_experts(0), eng.lent_experts(1)));
            for (int c = 0; c < NCARD; ++c) {
                const NcExpertCache& ec = fx.model->card(c).ecache;
                NcModel::check_ecache_invariants(ec);
                CK(cudaSetDevice(c));
                std::vector<char> got(EXP_SLOT_BYTES);
                for (size_t ls = 0; ls < ec.lent_to_exp.size(); ls += 7) {   // a lent slot is an exact copy of its expert
                    const int ge = ec.lent_to_exp[ls];
                    if (ge < 0) continue;
                    CK(cudaMemcpy(got.data(), ec.lent_pool + ls * EXP_SLOT_BYTES, EXP_SLOT_BYTES, cudaMemcpyDeviceToHost));
                    if (std::memcmp(got.data(), ec.h_pool + (size_t) ec.exp_to_hslot[(size_t) ge] * EXP_SLOT_BYTES, EXP_SLOT_BYTES) != 0) {
                        std::fprintf(stderr, "  [FAIL] lent slot %zu does not hold expert %d\n", ls, ge);
                        std::exit(1);
                    }
                }
            }
        };
        note(nullptr);
        const uint64_t misses0 = fx.model->card(0).ecache.misses.load();
        for (int n : bench ? std::vector<int>{4096} : std::vector<int>{600, 17000, 700}) {
            const std::vector<int> p = prompt_of(n, n);
            const double t0 = now_ms();
            eng.eval_prompt(p, cancel, nullptr, nullptr);
            r.prefill_s += (now_ms() - t0) / 1000.0;
            eng.finish_prompt();
            const int steps = bench ? 400 : 12;
            double t1 = now_ms();
            for (int i = 0; i < steps; ++i) {
                const float* l = eng.forward_one(5 + (i * 37) % 5000, true);
                if (bench && i == 99) t1 = now_ms();
                if (!bench && i == steps - 1) note(l);
            }
            r.decode_ms = (now_ms() - t1) / (steps - (bench ? 100 : 0));
        }
        if (bench) note(nullptr);
        r.misses = fx.model->card(0).ecache.misses.load() - misses0;
        return r;
    };
    if (bench) {
        for (const char* m : {"0", "1", "0", "1"}) {
            const Run r = run(m);
            std::printf("  lend=%s: %d experts lent at the end, prefill %.0f tok/s, decode %.2f ms/token, %llu decode misses\n",
                        m, r.lent.back(), 4096 / r.prefill_s, r.decode_ms, (unsigned long long) r.misses);
        }
    } else {
        setenv("FNX_CPU_EXPERTS", "0", 1);
        setenv("FNX_PREFILL_MAX_SWAPS", "0", 1);   // no swaps: the experts outside the pool are used from the host or from lent memory
        for (int c = 0; c < NCARD; ++c) fx.model->card(c).ecache.promote_thresh = 65535;
        const Run off = run("0"), on = run("1");
        unsetenv("FNX_PREFILL_MAX_SWAPS");
        unsetenv("FNX_CPU_EXPERTS");
        std::printf("  lent experts: start %d, 600 tokens %d, 17000 tokens %d, new conversation %d\n", on.lent[0], on.lent[1], on.lent[2], on.lent[3]);
        for (size_t k = 0; k < 3; ++k) check_logits("KV lending", on.logits.data() + k * VOCAB, off.logits.data() + k * VOCAB);
        std::printf("  experts not in VRAM while decoding: %llu without lending, %llu with it\n", (unsigned long long) off.misses, (unsigned long long) on.misses);
        if (on.misses >= off.misses) {
            std::fprintf(stderr, "  [FAIL] the lent experts were not used\n");
            std::exit(1);
        }
        if (!(on.lent[0] > 0 && on.lent[2] > 0 && on.lent[2] < on.lent[0] && on.lent[3] > on.lent[2]) || off.lent[0] != 0) {
            std::fprintf(stderr, "  [FAIL] lent slots do not follow the KV length\n");
            std::exit(1);
        }
        std::printf("  [PASS] KV lending: same answers, memory given back and lent again\n");
    }
    unsetenv("FNX_KV_LEND");
    unsetenv("FNX_ECACHE_CHECK");
    unsetenv("FNX_PREFIX_CACHE");
}

// An unnamed control token that beats every other token is chosen on every path; once blocked, on none.
void test_unnamed_control_ids_are_never_chosen() {
    constexpr int MAX_CTX = 4096, BAD = 100;
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] control tokens need 2 GPUs\n");
        return;
    }
    static_assert(is_unnamed_control_id(BAD) && !is_unnamed_control_id(EOS_ID) && !is_unnamed_control_id(THINK_END_ID), "");
    static_assert(is_unnamed_control_id(20) && is_unnamed_control_id(38) && is_unnamed_control_id(999) && !is_unnamed_control_id(1000), "");
    SyntheticFixture fx(3000, 0, MAX_CTX);
    NcEngine eng(*fx.model, MAX_CTX);
    std::atomic<bool> cancel{false};
    const std::vector<int> prompt = varied_prompt(80);
    int32_t vtok[4] = {5, 6, 7, 8};
    SampleParams cold, warm;
    warm.temperature = 0.01f;
    std::vector<float> row;
    std::mt19937_64 rng(1);
    auto start = [&] {
        eng.reset();
        eng.eval_prompt(prompt, cancel, nullptr, nullptr);
    };
    auto chosen = [&] {
        std::vector<int> ids;
        start();
        const float* l = eng.forward_one(5, true);
        row.assign(l, l + VOCAB);
        ids.push_back(eng.sample(cold, eng.history(), rng));
        ids.push_back(eng.sample(warm, eng.history(), rng));
        start();
        eng.verify_batch(vtok, 4, false);
        ids.push_back(eng.verify_argmax(0));
        eng.rollback_verify(1);
        start();
        eng.verify_batch(vtok, 4, true, &warm);
        bool acc = false;
        ids.push_back(eng.verify_sample_step(0, -1, warm, eng.pos(), rng, acc));
        eng.rollback_verify(1);
        start();
        eng.verify_batch(vtok, 4, true);
        const float* v = eng.verify_logits(0);
        ids.push_back((int) (std::max_element(v, v + VOCAB, [](float a, float b) { return !(a >= b) && std::isfinite(b); }) - v));
        eng.rollback_verify(1);
        return ids;
    };
    (void) chosen();
    const int best = (int) (std::max_element(row.begin(), row.end()) - row.begin());
    assert(row[(size_t) best] > 0.0f);
    const NcCardW& from = fx.model->card(best / VOCAB_CARD);
    const NcCardW& card0 = fx.model->card(0);
    std::vector<int8_t> q((size_t) N);
    std::vector<uint16_t> d((size_t) (N / 32));
    CK(cudaSetDevice(from.dev));
    CK(cudaMemcpy(q.data(), from.output_w.q + (size_t) (best % VOCAB_CARD) * q.size(), q.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(d.data(), from.output_w.d + (size_t) (best % VOCAB_CARD) * d.size(), d.size() * 2, cudaMemcpyDeviceToHost));
    for (auto& x : d) x = fp32_to_fp16_host(4.0f * fp16_to_fp32_host(x));   // the best token's row, four times as strong
    CK(cudaSetDevice(card0.dev));
    CK(cudaMemcpy(const_cast<int8_t*>(card0.output_w.q) + (size_t) BAD * q.size(), q.data(), q.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(const_cast<uint16_t*>(card0.output_w.d) + (size_t) BAD * d.size(), d.data(), d.size() * 2, cudaMemcpyHostToDevice));
    auto expect = [&](const char* what, bool bad) {
        const std::vector<int> ids = chosen();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= 0 && ids[i] < VOCAB && (bad ? ids[i] == BAD : !is_unnamed_control_id(ids[i]))) continue;
            std::fprintf(stderr, "  [FAIL] %s: path %zu chose token %d\n", what, i, ids[i]);
            std::exit(1);
        }
    };
    expect("before blocking", true);
    NcModel::block_unnamed_control_ids(card0);
    expect("after blocking", false);
    for (int i = 0; i < VOCAB; ++i) {
        if (std::isfinite(row[(size_t) i]) == is_unnamed_control_id(i)) {
            std::fprintf(stderr, "  [FAIL] logit of token %d is %g\n", i, row[(size_t) i]);
            std::exit(1);
        }
    }
    std::printf("  [PASS] unnamed control tokens are never chosen (greedy, sampled, verify)\n");
}

// Another program fills card 0 while the engine runs. Lent experts make room and the reserve stays free. With nothing
// lent, a long prompt ends with KvMemoryError and the engine goes on.
void test_kv_on_a_full_card() {
    constexpr int MAX_CTX = 262144;
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] KV on a full card needs 2 GPUs\n");
        return;
    }
    SyntheticFixture fx(6000, 0, MAX_CTX);
    setenv("FNX_PREFIX_CACHE", "0", 1);
    auto free_bytes = [] {
        size_t free_b = 0, total_b = 0;
        CK(cudaSetDevice(0));
        CK(cudaMemGetInfo(&free_b, &total_b));
        return free_b;
    };
    for (const char* lend : {"1", "0"}) {
        setenv("FNX_KV_LEND", lend, 1);
        NcEngine eng(*fx.model, MAX_CTX);
        std::atomic<bool> cancel{false};
        auto answer = [&](int n) {
            std::vector<int> p((size_t) n);
            for (int i = 0; i < n; ++i) p[(size_t) i] = 1 + (int) (((uint32_t) i * 2654435761u) % 100000u);
            eng.eval_prompt(p, cancel, nullptr, nullptr);
            eng.finish_prompt();
            const float* l = eng.forward_one(5, true);
            return std::vector<float>(l, l + VOCAB);
        };
        const std::vector<float> before = answer(600);
        std::vector<void*> taken;
        for (size_t mib : {256, 16, 2}) {
            void* p = nullptr;
            while (free_bytes() >= (mib << 20) && cudaMalloc(&p, mib << 20) == cudaSuccess) taken.push_back(p);
        }
        bool refused = false;
        try {
            answer(40000);
        } catch (const KvMemoryError&) {
            refused = true;
            eng.reset();
        }
        const size_t left = free_bytes();
        const std::vector<float> after = answer(600);
        for (void* p : taken) CK(cudaFree(p));
        check_logits("short prompt on a full card", after.data(), before.data());
        const bool lends = lend[0] == '1';
        if (refused == lends || (lends && left < ((size_t) 128 << 20))) {
            std::fprintf(stderr, "  [FAIL] full card, lend=%s: refused %d, %zu MiB free\n", lend, (int) refused, left >> 20);
            std::exit(1);
        }
    }
    unsetenv("FNX_KV_LEND");
    unsetenv("FNX_PREFIX_CACHE");
    std::printf("  [PASS] KV on a full card: lent experts make room, else the prompt is refused and the engine goes on\n");
}

// A picture whose rows are the embeddings of some tokens is read like those tokens: in single and paired passes, at the end of the
// short-context attention, in a pass of one token, and after a restored prefix.
void test_picture_rows() {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        std::printf("  [SKIP] picture rows require 2 GPUs\n");
        return;
    }
    constexpr int MAX_CTX = 8192;
    size_t free_b = 0, total_b = 0;
    CK(cudaSetDevice(0));
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_for_pool = (free_b > ((size_t) 5 << 30)) ? (free_b - ((size_t) 5 << 30)) : (free_b / 2);
    SyntheticFixture fx(std::max(1024, std::min(11500, (int) (avail_for_pool / EXP_SLOT_BYTES))), 0, MAX_CTX);
    fx.model->init_test_mtp();
    for (int c = 0; c < NCARD; ++c) fx.model->card(c).ecache.promote_on = false;
    constexpr size_t ROW_B = (size_t) (N / 32) * 34;
    const auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
        double err = 0, sq = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            err += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
            sq += (double) a[i] * a[i];
        }
        return std::sqrt(err / sq);
    };
    const std::atomic<bool> cancel{false};
    constexpr size_t LENT = (size_t) 450 << 20;
    NcEngine eng(*fx.model, MAX_CTX, LENT);
    for (const auto& [total, first, cells] : {std::array<int, 3>{300, 40, 200}, {2049 + 20, 2040, 9}, {6000, 1500, 3025}}) {
        const std::vector<int> text = varied_prompt(total);
        std::vector<int> marked = text;
        uint16_t* rows = nullptr;
        CK(cudaHostAlloc((void**) &rows, (size_t) cells * N * 2, cudaHostAllocPortable | cudaHostAllocMapped));
        CK(cudaSetDevice(0));
        std::vector<uint8_t> q((size_t) ROW_B);
        for (int i = 0; i < cells; ++i) {
            CK(cudaMemcpy(q.data(), fx.model->embd_dev_ptr(0) + (size_t) text[(size_t) (first + i)] * ROW_B, ROW_B, cudaMemcpyDeviceToHost));
            for (int j = 0; j < N; ++j) {
                uint16_t d16;
                std::memcpy(&d16, q.data() + (size_t) (j / 32) * 34, 2);
                const float v = fp16_to_fp32_host(d16) * (float) (int8_t) q[(size_t) (j / 32) * 34 + 2 + (size_t) (j % 32)];
                uint32_t u;
                std::memcpy(&u, &v, 4);
                rows[(size_t) i * N + (size_t) j] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            marked[(size_t) (first + i)] = IMG_ID;
        }
        PromptImages images;
        images.bf16 = rows;
        const std::vector<int> placed = place_pictures(marked, {{77, 1, cells}}, images.row_of);

        const auto run = [&](const std::vector<int>& p, const PromptImages* im, bool restored) {
            if (!restored) {
                eng.reset();
                eng.clear_prefix_cache();
            }
            if (im) {   // the vision encoder works here before such a prompt: nothing may depend on what was in it
                void* lent = eng.idle_pass_memory();
                CK(cudaMemset(lent, 0xFF, LENT));   // NaN
                CK(cudaDeviceSynchronize());
            }
            const int reused = eng.eval_prompt(p, cancel, nullptr, nullptr, im);
            assert((reused > 0) == (restored && eng.has_prefix_cache()));
            const float* lg = eng.forward_one(99, true);
            return std::vector<float>(lg, lg + VOCAB);
        };
        const std::vector<float> want = run(text, nullptr, false), same = run(text, nullptr, false), plain = run(marked, nullptr, false);
        const std::vector<float> got = run(placed, &images, false), again = run(placed, &images, true);
        std::printf("  picture of %d rows at %d of %d: %.2e from the same text, %.2e after a restore; the text again %.2e, without the rows %.2e\n",
                    cells, first, total, rel(want, got), rel(want, again), rel(want, same), rel(want, plain));
        assert(rel(want, got) < 0.05 && rel(want, again) < 0.05 && rel(want, plain) > 0.2);   // the same text twice: up to 0.01
        CK(cudaFreeHost(rows));
    }
    std::printf("  [PASS] picture rows\n");
}

int main(int argc, char** argv) {
    bool do_bench = false;
    bool mtp_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        if (std::string(argv[i]) == "--mtp-only") mtp_only = true;
        if (std::string(argv[i]) == "--recovery-only") {
            test_recovery_after_a_one_card_error(2);
            return 0;
        }
        if (std::string(argv[i]) == "--cards-agree-only") {
            test_cards_agree_after_prefill();
            return 0;
        }
        if (std::string(argv[i]) == "--switches-only") {
            test_switches_match_single_steps();
            return 0;
        }
        if (std::string(argv[i]) == "--stall-only") {
            test_cache_save_and_cpu_stall();
            return 0;
        }
        if (std::string(argv[i]) == "--lend-only" || std::string(argv[i]) == "--lend-bench") {
            test_kv_lending(std::string(argv[i]) == "--lend-bench");
            return 0;
        }
        if (std::string(argv[i]) == "--full-card-only") {
            test_kv_on_a_full_card();
            return 0;
        }
        if (std::string(argv[i]) == "--control-ids-only") {
            test_unnamed_control_ids_are_never_chosen();
            return 0;
        }
        if (std::string(argv[i]) == "--pictures-only") {
            test_picture_rows();
            return 0;
        }
        if (std::string(argv[i]) == "--checkpoint-only") {
            test_checkpoint_inside_a_pass();
            return 0;
        }
    }
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    std::printf("Running split_nemochonk_gpu_test on %d GPU(s)...\n", ndev);
    if (mtp_only) {
        test_dual_gpu_mtp();
        return 0;
    }
    test_gguf_nemochonk_metadata_and_q8();
    test_gpu_q8_and_mxfp4_kernels();
    test_gpu_mxfp4_moe_and_router();
    test_gpu_gdp_and_mqa_indexer();
    test_phase2_kernels();
    test_dual_gpu_e2e_and_bench(do_bench);
    if (!do_bench) {
        test_dual_gpu_mtp();
        test_switches_match_single_steps();
        test_phase3_elastic_kv_and_cpu_experts();
        test_phase4_prefix_cache_parity();
        test_checkpoint_inside_a_pass();
        test_picture_rows();
        test_recovery_after_a_one_card_error(1);
        test_cards_agree_after_prefill();
        test_cache_save_and_cpu_stall();
        test_unnamed_control_ids_are_never_chosen();
        test_kv_lending(false);
        test_kv_on_a_full_card();
    }
    std::printf("All split_nemochonk_gpu_test kernel parity checks passed!\n");
    return 0;
}
