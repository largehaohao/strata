// HIP Virtual Memory Management (VMM) elastic KV buffer for NemoChonk.
// Reserves the full max_ctx virtual address range up front so kernel pointers stay flat and fixed,
// while mapping physical 2 MiB VRAM chunks only as context grows and releasing them on reset().
#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace fnx::nc {

class ElasticBuf {
public:
    static size_t chunk_size() {
        static const size_t v = []() -> size_t {
            if (const char* s = std::getenv("FNX_EKV_CHUNK")) {
                const long long parsed = std::atoll(s);
                if (parsed >= (64LL << 10) && (parsed % (64LL << 10)) == 0) {
                    return (size_t) parsed;
                }
            }
            return (size_t) (2u << 20);
        }();
        return v;
    }

    static bool supported(int dev) {
        if (dev < 0 || dev >= 16) return false;
        static std::atomic<int> cache[16];
        int c = cache[dev].load(std::memory_order_acquire);
        if (c != 0) return c > 0;
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        int attr = 0;
        bool ok = false;
        if (hipSetDevice(dev) == hipSuccess &&
            hipDeviceGetAttribute(&attr, hipDeviceAttributeVirtualMemoryManagementSupported, dev) == hipSuccess &&
            attr != 0) {
            ok = selftest(dev);
        }
        (void) hipSetDevice(prev_dev);
        cache[dev].store(ok ? 1 : -1, std::memory_order_release);
        return ok;
    }

    // Two buffers, one chunk each, distinct patterns written and read back through the mapping.
    static bool selftest(int dev) {
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        if (hipSetDevice(dev) != hipSuccess) return false;
        ElasticBuf a, b;
        bool ok = false;
        const size_t cs = chunk_size();
        if (a.reserve(dev, cs) && b.reserve(dev, cs) && a.ensure(cs) && b.ensure(cs)) {
            std::vector<uint32_t> pa(1024), pb(1024), rd(1024);
            for (int i = 0; i < 1024; ++i) {
                pa[i] = 0xA5A50000u + (uint32_t) i + ((uint32_t) dev << 12);
                pb[i] = 0x5A5A0000u + (uint32_t) i + ((uint32_t) dev << 12);
            }
            ok = hipMemcpy(a.base(), pa.data(), 4096, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(b.base(), pb.data(), 4096, hipMemcpyHostToDevice) == hipSuccess &&
                 hipMemcpy(rd.data(), a.base(), 4096, hipMemcpyDeviceToHost) == hipSuccess && rd == pa;
            if (ok) {
                ok = hipMemcpy(rd.data(), b.base(), 4096, hipMemcpyDeviceToHost) == hipSuccess && rd == pb;
            }
        }
        a.release();
        b.release();
        (void) hipSetDevice(prev_dev);
        if (!ok) {
            std::fprintf(stderr, "nemochonk: elastic KV VMM self-test failed on GPU %d; using plain cudaMalloc KV\n", dev);
        }
        return ok;
    }

    ElasticBuf() = default;
    ElasticBuf(const ElasticBuf&) = delete;
    ElasticBuf& operator=(const ElasticBuf&) = delete;
    ElasticBuf(ElasticBuf&& o) noexcept
        : dev_(o.dev_), prop_(o.prop_), base_(o.base_), h_(std::move(o.h_)), mapped_(o.mapped_), gran_(o.gran_) {
        o.base_ = nullptr;
        o.mapped_ = 0;
    }
    ElasticBuf& operator=(ElasticBuf&& o) noexcept {
        if (this != &o) {
            release();
            dev_ = o.dev_;
            prop_ = o.prop_;
            base_ = o.base_;
            h_ = std::move(o.h_);
            mapped_ = o.mapped_;
            gran_ = o.gran_;
            o.base_ = nullptr;
            o.mapped_ = 0;
        }
        return *this;
    }
    ~ElasticBuf() { release(); }

    bool reserve(int dev, size_t bytes) {
        release();
        dev_ = dev;
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        if (hipSetDevice(dev_) != hipSuccess) {
            (void) hipSetDevice(prev_dev);
            return false;
        }
        prop_ = {};
        prop_.type = hipMemAllocationTypePinned;
        prop_.location.type = hipMemLocationTypeDevice;
        prop_.location.id = dev_;
        size_t gran = 0;
        const size_t cs = chunk_size();
        if (hipMemGetAllocationGranularity(&gran, &prop_, hipMemAllocationGranularityMinimum) != hipSuccess ||
            gran == 0 || (cs % gran) != 0) {
            (void) hipSetDevice(prev_dev);
            return false;
        }
        gran_ = gran;
        const size_t n = (bytes + cs - 1) / cs;
        void* p = nullptr;
        if (n == 0 || hipMemAddressReserve(&p, n * cs, 0, nullptr, 0) != hipSuccess) {
            (void) hipSetDevice(prev_dev);
            return false;
        }
        base_ = static_cast<uint8_t*>(p);
        h_.assign(n, nullptr);
        mapped_ = 0;
        (void) hipSetDevice(prev_dev);
        return true;
    }

    uint8_t* base() const { return base_; }
    bool valid() const { return base_ != nullptr; }
    size_t mapped_bytes() const { return mapped_ * chunk_size(); }
    size_t reserved_bytes() const { return h_.size() * chunk_size(); }

    // Ensure [0, bytes) is backed by physical device memory. Must NOT be called inside HIP Graph capture.
    bool ensure(size_t bytes) {
        if (!base_) return false;
        const size_t cs = chunk_size();
        const size_t need = (bytes + cs - 1) / cs;
        if (need > h_.size()) return false;
        if (mapped_ >= need) return true;
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        if (hipSetDevice(dev_) != hipSuccess) {
            (void) hipSetDevice(prev_dev);
            return false;
        }
        bool ok = true;
        while (mapped_ < need) {
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, cs, &prop_, 0) != hipSuccess) { ok = false; break; }
            uint8_t* at = base_ + mapped_ * cs;
            if (hipMemMap(at, cs, 0, h, 0) != hipSuccess) {
                (void) hipMemRelease(h);
                ok = false;
                break;
            }
            hipMemAccessDesc acc = {};
            acc.location = prop_.location;
            acc.flags = hipMemAccessFlagsProtReadWrite;
            if (hipMemSetAccess(at, cs, &acc, 1) != hipSuccess) {
                (void) hipMemUnmap(at, cs);
                (void) hipMemRelease(h);
                ok = false;
                break;
            }
            h_[mapped_++] = h;
        }
        (void) hipSetDevice(prev_dev);
        return ok;
    }

    // Unmap and free all chunks strictly above `bytes`. Stream must be idle.
    void trim(size_t bytes) {
        if (!base_) return;
        const size_t cs = chunk_size();
        const size_t keep = (bytes + cs - 1) / cs;
        if (mapped_ <= keep) return;
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        (void) hipSetDevice(dev_);
        while (mapped_ > keep) {
            --mapped_;
            (void) hipMemUnmap(base_ + mapped_ * cs, cs);
            (void) hipMemRelease(h_[mapped_]);
            h_[mapped_] = nullptr;
        }
        (void) hipSetDevice(prev_dev);
    }

    void release() {
        if (!base_) return;
        const size_t total = h_.size() * chunk_size();
        trim(0);
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        (void) hipSetDevice(dev_);
        (void) hipMemAddressFree(base_, total);
        (void) hipSetDevice(prev_dev);
        base_ = nullptr;
        h_.clear();
    }

private:
    int dev_ = 0;
    hipMemAllocationProp prop_ = {};
    uint8_t* base_ = nullptr;
    std::vector<hipMemGenericAllocationHandle_t> h_;
    size_t mapped_ = 0;
    size_t gran_ = 0;
};

}  // namespace fnx::nc
#else
#include <cstddef>
#include <cstdint>
namespace fnx::nc {
class ElasticBuf {
public:
    static size_t chunk_size() { return 2u << 20; }
    static bool supported(int) { return false; }
    bool reserve(int, size_t) { return false; }
    uint8_t* base() const { return nullptr; }
    bool valid() const { return false; }
    size_t mapped_bytes() const { return 0; }
    size_t reserved_bytes() const { return 0; }
    bool ensure(size_t) { return false; }
    void trim(size_t) {}
    void release() {}
};
}  // namespace fnx::nc
#endif
