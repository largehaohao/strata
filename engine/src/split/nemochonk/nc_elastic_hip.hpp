// HIP Virtual Memory Management (VMM) elastic KV buffer for NemoChonk.
// Reserves the full max_ctx virtual address range up front so kernel pointers stay flat and fixed,
// while mapping physical 2 MiB VRAM chunks only as context grows and releasing them on reset().
#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace fnx::nc {

#if defined(__HIPCC__)
static __global__ void k_elastic_selftest_fill(uint32_t* p, uint32_t n, uint32_t tag) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = tag ^ (i * 2654435761u);
}
#endif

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

    // Linux amdgpu before 7.3.8 with a resizable BAR: after an unmap the GPU may go on using the old pages of an address that is
    // mapped again, until the driver frees or allocates memory for the process. Each card holds a block for this, so that it also
    // works when the card is full. Blocks up to 2 MiB would come from the runtime's own cache, without the driver.
    static bool flush_tlb(int dev) {
#if defined(__linux__)
        if (dev < 0 || dev >= 16) return false;
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        bool ok = false;
        if (hipSetDevice(dev) == hipSuccess) {
            void*& block = flush_block(dev);
            const bool freed = block && hipFree(block) == hipSuccess;
            block = nullptr;
            const bool held = hipMalloc(&block, (size_t) 4 << 20) == hipSuccess && block;
            if (!held) block = nullptr;
            ok = freed || held;
        }
        (void) hipSetDevice(prev_dev);
        return ok;
#else
        (void) dev;
        return true;
#endif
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

    // Two buffers, one chunk each, distinct patterns written and read back through the mapping. Then both are unmapped and mapped
    // again, in the same and in the other order, so that they may trade their memory.
    static bool selftest(int dev) {
        int prev_dev = 0;
        (void) hipGetDevice(&prev_dev);
        if (hipSetDevice(dev) != hipSuccess) return false;
        ElasticBuf a, b;
        bool ok = false;
        const size_t cs = chunk_size();
        if (a.reserve(dev, cs) && b.reserve(dev, cs)) {
            constexpr uint32_t n = 1024;
            auto holds = [&](ElasticBuf& buf, uint32_t tag) {
                std::vector<uint32_t> rd(n);
                if (hipMemcpy(rd.data(), buf.base(), n * 4, hipMemcpyDeviceToHost) != hipSuccess) return false;
                for (uint32_t i = 0; i < n; ++i) if (rd[i] != (tag ^ (i * 2654435761u))) return false;
                return true;
            };
            auto fill = [&](ElasticBuf& buf, uint32_t tag) {
#if defined(__HIPCC__)
                k_elastic_selftest_fill<<<n / 256, 256>>>(reinterpret_cast<uint32_t*>(buf.base()), n, tag);
                return hipGetLastError() == hipSuccess && hipDeviceSynchronize() == hipSuccess;
#else
                std::vector<uint32_t> w(n);
                for (uint32_t i = 0; i < n; ++i) w[i] = tag ^ (i * 2654435761u);
                return hipMemcpy(buf.base(), w.data(), n * 4, hipMemcpyHostToDevice) == hipSuccess;
#endif
            };
            (void) hipGetLastError();
            ok = true;
            for (uint32_t r = 0; ok && r < 3; ++r) {
                ElasticBuf& first = r == 2 ? b : a;
                ElasticBuf& second = r == 2 ? a : b;
                a.trim(0);
                b.trim(0);
                const uint32_t ta = 0xA5A50000u + r + ((uint32_t) dev << 12), tb = 0x5A5A0000u + r + ((uint32_t) dev << 12);
                ok = first.ensure(cs) && second.ensure(cs) && flush_remapped({&a, &b}) && fill(a, ta) && fill(b, tb) &&
                     holds(a, ta) && holds(b, tb);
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
        : dev_(o.dev_), prop_(o.prop_), base_(o.base_), h_(std::move(o.h_)), mapped_(o.mapped_), gran_(o.gran_),
          used_(o.used_), stale_(o.stale_) {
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
            used_ = o.used_;
            stale_ = o.stale_;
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
        used_ = 0;
        stale_ = false;
        (void) hipSetDevice(prev_dev);
        if (dev_ >= 0 && dev_ < 16 && !flush_block(dev_)) (void) flush_tlb(dev_);   // takes the block while there is room
        return true;
    }

    uint8_t* base() const { return base_; }
    bool valid() const { return base_ != nullptr; }
    size_t mapped_bytes() const { return mapped_ * chunk_size(); }
    size_t reserved_bytes() const { return h_.size() * chunk_size(); }

    // Flushes the TLB if ensure() mapped addresses of these buffers (all of one card) that were mapped before. Call it after ensure()
    // and before the GPU uses the memory. False: no memory for it, the new part is not safe to use; a later call tries again.
    static bool flush_remapped(const std::vector<ElasticBuf*>& bufs) {
        int dev = -1;
        for (const ElasticBuf* b : bufs) if (b->stale_) dev = b->dev_;
        if (dev < 0) return true;
        if (!flush_tlb(dev)) return false;
        for (ElasticBuf* b : bufs) b->stale_ = false;
        return true;
    }

    // Ensure [0, bytes) is backed by physical device memory. Must NOT be called inside HIP Graph capture. See flush_remapped().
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
            if (mapped_ < used_) stale_ = true;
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
            used_ = std::max(used_, mapped_);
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
    static void*& flush_block(int dev) {
        static void* blocks[16] = {};   // a card's thread and the main thread never use it at the same time
        return blocks[dev];
    }

    int dev_ = 0;
    hipMemAllocationProp prop_ = {};
    uint8_t* base_ = nullptr;
    std::vector<hipMemGenericAllocationHandle_t> h_;
    size_t mapped_ = 0;
    size_t gran_ = 0;
    size_t used_ = 0;       // chunks from the start that have been mapped at some time
    bool   stale_ = false;  // some of them were mapped again since the last flush
};

}  // namespace fnx::nc
#else
#include <cstddef>
#include <cstdint>
#include <vector>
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
    static bool flush_remapped(const std::vector<ElasticBuf*>&) { return true; }
    void release() {}
};
}  // namespace fnx::nc
#endif
