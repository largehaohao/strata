// Opt-in GPU 128K multi-order suffix SAM bridge for the split engine.
// Plain C++ interface with no strata or CUDA/HIP headers exposed to fnx TUs.
#pragma once

#include <memory>
#include <vector>

namespace fnx {

class GpuSamBridge {
public:
    GpuSamBridge();
    ~GpuSamBridge();
    GpuSamBridge(const GpuSamBridge&) = delete;
    GpuSamBridge& operator=(const GpuSamBridge&) = delete;

    bool init(int device, int max_ctx);
    bool ready() const;

    void sync_prompt(const std::vector<int>& ctx, int image_token);
    void append_committed(const int* toks, int n, int image_token);
    std::vector<int> propose(int lk, int d1, int image_token);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace fnx
