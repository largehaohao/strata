#pragma once
#include <cuda_runtime.h>
#include <stdexcept>

namespace fnx {
inline unsigned long long ring_wait_ticks(int dev) {
#if FNX_HIP
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0)
        throw std::runtime_error("ring wait: unavailable GPU wall clock");
    return static_cast<unsigned long long>(khz) * 10000;  // ten seconds
#else
    return 4000000000ULL;
#endif
}
__device__ __forceinline__ unsigned long long ring_clock() {
#if FNX_HIP
    return wall_clock64();
#else
    return clock64();
#endif
}
__device__ __forceinline__ bool ring_expired(unsigned long long start, unsigned long long limit) {
#if FNX_HIP
    __builtin_amdgcn_s_sleep(1);
#endif
    return ring_clock() - start > limit;
}
template <typename T>
__device__ __forceinline__ T ring_load_agent(const T* p) {
#if FNX_HIP
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile T*>(p);
#endif
}
template <typename T>
__device__ __forceinline__ T ring_load_sys(const T* p) {
#if FNX_HIP
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *reinterpret_cast<const volatile T*>(p);
#endif
}
template <typename T>
__device__ __forceinline__ void ring_store_sys(T* p, T v) {
#if FNX_HIP
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *reinterpret_cast<volatile T*>(p) = v;
#endif
}
template <typename T>
__device__ __forceinline__ void ring_store_sys_relaxed(T* p, T v) {
#if FNX_HIP
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *reinterpret_cast<volatile T*>(p) = v;
#endif
}
}
