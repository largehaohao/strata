// See gpu_sam_bridge.hpp. Compiled with strata headers (outside fnx's HIP/CUDA shims).
#include "gpu_sam_bridge.hpp"

#include "strata/kernels/r9700_suffix_sam.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace fnx {

struct GpuSamBridge::Impl {
    int device = -1;
    cudaStream_t stream = nullptr;
    strata::kernels::R9700GpuSuffixSam sam;
    int32_t* d_extra = nullptr;
    int32_t* d_extra_len = nullptr;
    bool initialized = false;
};

namespace {
int32_t sanitize_tok(int tok, int image_token) {
    return (tok < 0 || tok >= image_token) ? -1 : static_cast<int32_t>(tok);
}
}  // namespace

GpuSamBridge::GpuSamBridge() : p_(new Impl) {}

GpuSamBridge::~GpuSamBridge() {
    if (!p_) return;
    if (p_->device >= 0) (void) cudaSetDevice(p_->device);
    if (p_->stream) (void) cudaStreamSynchronize(p_->stream);
    p_->sam.destroy();
    if (p_->d_extra) (void) cudaFree(p_->d_extra);
    if (p_->d_extra_len) (void) cudaFree(p_->d_extra_len);
    if (p_->stream) (void) cudaStreamDestroy(p_->stream);
}

bool GpuSamBridge::init(int device, int max_ctx) {
    Impl& I = *p_;
    I.device = device;
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaStreamCreateWithFlags(&I.stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        I.stream = nullptr;
        return false;
    }
    if (!I.sam.init(max_ctx + 4096, I.stream)) return false;
    if (cudaMalloc(&I.d_extra, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&I.d_extra_len, sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        I.sam.destroy();
        if (I.d_extra) (void) cudaFree(I.d_extra);
        if (I.d_extra_len) (void) cudaFree(I.d_extra_len);
        I.d_extra = I.d_extra_len = nullptr;
        return false;
    }
    const int32_t one = 1;
    if (cudaMemcpyAsync(I.d_extra_len, &one, sizeof(int32_t), cudaMemcpyHostToDevice, I.stream) != cudaSuccess ||
        cudaStreamSynchronize(I.stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    I.initialized = true;
    return true;
}

bool GpuSamBridge::ready() const { return p_ && p_->initialized; }

void GpuSamBridge::sync_prompt(const std::vector<int>& ctx, int image_token) {
    if (!ready()) return;
    Impl& I = *p_;
    (void) cudaSetDevice(I.device);
    I.sam.reset(I.stream);
    if (ctx.empty()) {
        (void) cudaStreamSynchronize(I.stream);
        return;
    }
    const size_t cap = static_cast<size_t>(I.sam.ring_cap);
    const size_t start = ctx.size() > cap ? (ctx.size() - cap) : 0;
    const size_t n = ctx.size() - start;
    std::vector<int32_t> clean(n);
    for (size_t i = 0; i < n; ++i) clean[i] = sanitize_tok(ctx[start + i], image_token);
    I.sam.ingest_host(clean.data(), static_cast<int>(n), I.stream);
    (void) cudaStreamSynchronize(I.stream);
}

void GpuSamBridge::append_committed(const int* toks, int n, int image_token) {
    if (!ready() || n <= 0 || !toks) return;
    Impl& I = *p_;
    (void) cudaSetDevice(I.device);
    std::vector<int32_t> clean(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) clean[static_cast<size_t>(i)] = sanitize_tok(toks[i], image_token);
    I.sam.ingest_host_dyn(clean.data(), n, I.stream);
}

std::vector<int> GpuSamBridge::propose(int lk, int d1, int image_token) {
    if (!ready() || lk <= 0) return {};
    Impl& I = *p_;
    (void) cudaSetDevice(I.device);
    strata::kernels::R9700GpuSamResult res{};
    if (d1 >= 0) {
        if (d1 >= image_token || lk < 3) return {};
        const int32_t extra = static_cast<int32_t>(d1);
        const int max_c = std::min(lk - 1, strata::kernels::R9700GpuSamBranch::kMaxCont);
        if (max_c <= 0) return {};
        if (cudaMemcpyAsync(I.d_extra, &extra, sizeof(int32_t), cudaMemcpyHostToDevice, I.stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return {};
        }
        I.sam.query_batch_dev(1, I.d_extra, I.d_extra_len, 1, 3, max_c, I.sam.d_res, I.stream);
        if (cudaMemcpyAsync(&res, I.sam.d_res, sizeof(res), cudaMemcpyDeviceToHost, I.stream) != cudaSuccess ||
            cudaStreamSynchronize(I.stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return {};
        }
        if (res.n_branches <= 0 || res.branches[0].cont_len <= 0) return {};
        const auto& b0 = res.branches[0];
        std::vector<int> out;
        out.reserve(static_cast<size_t>(b0.cont_len) + 1);
        out.push_back(d1);
        for (int i = 0; i < b0.cont_len; ++i) {
            if (b0.cont_toks[i] < 0 || b0.cont_toks[i] >= image_token) break;
            out.push_back(static_cast<int>(b0.cont_toks[i]));
        }
        return static_cast<int>(out.size()) >= 3 ? out : std::vector<int>{};
    }

    const int max_c = std::min(lk, strata::kernels::R9700GpuSamBranch::kMaxCont);
    if (max_c <= 0) return {};
    if (!I.sam.query_root_host(3, max_c, res, I.stream)) return {};
    if (res.n_branches <= 0 || res.branches[0].cont_len <= 0) return {};
    const auto& b0 = res.branches[0];
    std::vector<int> out;
    out.reserve(static_cast<size_t>(b0.cont_len));
    for (int i = 0; i < b0.cont_len; ++i) {
        if (b0.cont_toks[i] < 0 || b0.cont_toks[i] >= image_token) break;
        out.push_back(static_cast<int>(b0.cont_toks[i]));
    }
    return out;
}

}  // namespace fnx
