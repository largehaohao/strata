// Opt-in policy and runtime helpers for NVIDIA Ampere (sm_86) in the split engine.
// Everything here is OFF by default and gated strictly by !FNX_HIP + explicit env flags:
//   - FNX_CUDA_LAZY_MODULES=1 : sets CUDA_MODULE_LOADING=LAZY before context init (unless already set)
//   - FNX_CUDA_SM86_SYNC_WARM=1: synchronous cuBLAS handle warm-up on sm_86 before host registration
//   - FNX_PF_SM86_I8_TC=1      : INT8 Tensor Core dense prefill path (gemm_ampere_i8.cuh) on sm_86
//   - FNX_SM86_IL=1            : interleaved Q4/gemm schedule gate on sm_86
#pragma once

#include <cstdlib>
#include <cstring>

#if !FNX_HIP
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

namespace fnx {

inline bool sm86_env_truthy(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline bool sm86_want_lazy_modules_from(bool cuda_runtime, const char* lazy_env,
                                        const char* cuda_mod_loading_env) noexcept {
    if (!cuda_runtime) return false;
    if (cuda_mod_loading_env != nullptr && cuda_mod_loading_env[0] != '\0') return false;
    return sm86_env_truthy(lazy_env);
}

inline bool sm86_want_sync_warmup_from(bool cuda_runtime, int cc_major, int cc_minor,
                                       const char* sync_env) noexcept {
    return cuda_runtime && cc_major == 8 && cc_minor == 6 && sm86_env_truthy(sync_env);
}

inline bool sm86_want_i8_tc_from(bool cuda_runtime, int cc_major, int cc_minor, const char* i8_env,
                                 int C, int rows, int cols) noexcept {
    if (!cuda_runtime || cc_major != 8 || cc_minor != 6) return false;
    if (!sm86_env_truthy(i8_env)) return false;
    return C >= 64 && rows >= 64 && cols >= 128 && (rows & 15) == 0 && (cols & 15) == 0;
}

inline bool sm86_want_interleaved_from(bool cuda_runtime, int cc_major, int cc_minor,
                                       const char* il_env) noexcept {
    return cuda_runtime && cc_major == 8 && cc_minor == 6 && sm86_env_truthy(il_env);
}

inline bool sm86_apply_lazy_module_loading() noexcept {
#if !FNX_HIP
    constexpr bool kCudaRt = true;
#else
    constexpr bool kCudaRt = false;
#endif
    if (!sm86_want_lazy_modules_from(kCudaRt, std::getenv("FNX_CUDA_LAZY_MODULES"),
                                     std::getenv("CUDA_MODULE_LOADING"))) {
        return false;
    }
#if defined(_WIN32)
    _putenv_s("CUDA_MODULE_LOADING", "LAZY");
#else
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);
#endif
    return true;
}

#if !FNX_HIP
inline bool sm86_is_sm86_dev(int dev) noexcept {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    return maj == 8 && min == 6;
}

inline bool sm86_sync_cublas_warmup(int dev) noexcept {
    if (!sm86_is_sm86_dev(dev)) return false;
    if (!sm86_want_sync_warmup_from(true, 8, 6, std::getenv("FNX_CUDA_SM86_SYNC_WARM"))) return false;
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && h != nullptr) {
        (void) cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
        (void) cublasDestroy(h);
        return true;
    }
    return false;
}
#endif

}  // namespace fnx
