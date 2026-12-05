// loop_adapter.cu - HIP/CUDA kernels and device upload for Open-Channel v4 Pure-Recurrence Loop Adapter.
#include "loop_adapter.hpp"

#include <cstdio>

namespace fnx {
namespace {

__device__ __forceinline__ float loop_bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ float loop_block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < (int) (blockDim.x >> 5) ? sm[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    t = __shfl_sync(0xffffffffu, t, 0);
    __syncthreads();
    return t;
}

// Grid: (HC, T), Block: 256
// Computes:
//   cat[t, 0..D-1]   = ns = norm_s(m_prev)  (with (1 + norm_s_w))
//   cat[t, D..2*D-1] = na = norm_a(anchor)  (with (1 + norm_a_w))
//   stats[(t*HC + h)*2 + 0] = rms(anchor_h)
//   stats[(t*HC + h)*2 + 1] = rms(ns_h)
__global__ void k_loop_entry_norm_concat(const float* __restrict__ anchor, const float* __restrict__ m_prev,
                                         const float* __restrict__ norm_a_w, const float* __restrict__ norm_s_w,
                                         float* __restrict__ cat, float* __restrict__ stats,
                                         int HC, int H, float eps) {
    __shared__ float sm[8];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t row_off = (size_t) t * D + (size_t) h * H;
    const float* a = anchor + row_off;
    const float* s = m_prev + row_off;
    const float* wa = norm_a_w + (size_t) h * H;
    const float* ws = norm_s_w + (size_t) h * H;

    float sa = 0.0f, ss = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float av = a[d], sv = s[d];
        sa += av * av;
        ss += sv * sv;
    }
    sa = loop_block_sum(sa, sm);
    ss = loop_block_sum(ss, sm);
    const float rms_a = sqrtf(sa / (float) H + eps);
    const float inv_a = 1.0f / rms_a;
    const float inv_s = rsqrtf(ss / (float) H + eps);

    float* cat_ns = cat + (size_t) t * (2 * D) + (size_t) h * H;
    float* cat_na = cat_ns + D;
    float sns = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float ns = s[d] * inv_s * (1.0f + ws[d]);
        const float na = a[d] * inv_a * (1.0f + wa[d]);
        cat_ns[d] = ns;
        cat_na[d] = na;
        sns += ns * ns;
    }
    sns = loop_block_sum(sns, sm);
    if (threadIdx.x == 0) {
        const size_t si = ((size_t) t * HC + h) * 2;
        stats[si + 0] = rms_a;
        stats[si + 1] = sqrtf(sns / (float) H + eps);
    }
}

// Grid: (out_dim, T), Block: 256
// y[t, col] = sum_{k=0}^{in_dim-1} x[t, k] * W_bf16[k, col]   (W is row-major [in_dim, out_dim])
__global__ void k_loop_bf16_mm(const float* __restrict__ x, const uint16_t* __restrict__ w,
                               float* __restrict__ y, int in_dim, int out_dim) {
    __shared__ float sm[8];
    const int col = blockIdx.x, t = blockIdx.y;
    const float* xr = x + (size_t) t * in_dim;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < in_dim; k += blockDim.x) {
        acc += xr[k] * loop_bf16_to_f32(w[(size_t) k * out_dim + col]);
    }
    acc = loop_block_sum(acc, sm);
    if (threadIdx.x == 0) y[(size_t) t * out_dim + col] = acc;
}

// Grid: (out_dim / 256, T) or (ceil(out_dim/256), T), Block: 256
// Fast path when in_dim is small (rank == 128): each thread computes one output column!
__global__ void k_loop_bf16_mm_small_k(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, int in_dim, int out_dim) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (col >= out_dim) return;
    const float* xr = x + (size_t) t * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) {
        acc = fmaf(xr[k], loop_bf16_to_f32(w[(size_t) k * out_dim + col]), acc);
    }
    y[(size_t) t * out_dim + col] = acc;
}

// Grid: (HC, T), Block: 256
// out = anchor + gs_eff * (s_hat - anchor) + gm_eff * delta_scaled
__global__ void k_loop_entry_apply(const float* __restrict__ anchor, const float* __restrict__ cat,
                                   const float* __restrict__ delta, const float* __restrict__ stats,
                                   const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                   float* __restrict__ out, int HC, int H,
                                   bool s_hat_rms_match, bool delta_rms_match, float eps) {
    __shared__ float sm[8];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t off = (size_t) t * D + (size_t) h * H;
    const float* a = anchor + off;
    const float* ns = cat + (size_t) t * (2 * D) + (size_t) h * H;
    const float* del = delta + off;
    float* o = out + off;
    const float* gs = gs_eff + (size_t) h * H;
    const float* gm = gm_eff + (size_t) h * H;

    const size_t si = ((size_t) t * HC + h) * 2;
    const float rms_a = stats[si + 0];
    const float rms_ns = stats[si + 1];
    const float s_scale = s_hat_rms_match ? (rms_a / rms_ns) : rms_a;

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sd = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) { const float v = del[d]; sd += v * v; }
        sd = loop_block_sum(sd, sm);
        d_scale = rms_a * rsqrtf(sd / (float) H + eps);
    }
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float av = a[d];
        const float s_hat = ns[d] * s_scale;
        o[d] = av + gs[d] * (s_hat - av) + gm[d] * (del[d] * d_scale);
    }
}

// Grid: (HC, T), Block: 256
// u = norm(m_prev)  with (1 + norm_w)
__global__ void k_loop_mixer_norm(const float* __restrict__ m_prev, const float* __restrict__ norm_w,
                                  float* __restrict__ u, int HC, int H, float eps) {
    __shared__ float sm[8];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t off = (size_t) t * D + (size_t) h * H;
    const float* s = m_prev + off;
    const float* w = norm_w + (size_t) h * H;
    float* dst = u + off;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) { const float sv = s[d]; ss += sv * sv; }
    ss = loop_block_sum(ss, sm);
    const float inv_s = rsqrtf(ss / (float) H + eps);
    for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] = s[d] * inv_s * (1.0f + w[d]);
}

// Grid: (HC, T), Block: 256
// out = one_plus_dkappa * x + gamma * delta_scaled
__global__ void k_loop_mixer_apply(const float* __restrict__ x_in, const float* __restrict__ delta,
                                   const float* __restrict__ one_plus_dkappa, const float* __restrict__ gamma,
                                   float* __restrict__ out, int HC, int H, bool delta_rms_match, float eps) {
    __shared__ float sm[8];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t off = (size_t) t * D + (size_t) h * H;
    const float* x = x_in + off;
    const float* del = delta + off;
    float* o = out + off;
    const float* dk = one_plus_dkappa + (size_t) h * H;
    const float* g = gamma + (size_t) h * H;

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sx = 0.0f, sd = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float xv = x[d], dv = del[d];
            sx += xv * xv;
            sd += dv * dv;
        }
        sx = loop_block_sum(sx, sm);
        sd = loop_block_sum(sd, sm);
        d_scale = sqrtf(sx / (float) H + eps) * rsqrtf(sd / (float) H + eps);
    }
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        o[d] = dk[d] * x[d] + g[d] * (del[d] * d_scale);
    }
}

template <typename T>
T* up_vec(const std::vector<T>& v, std::vector<void*>& allocs, std::string& err) {
    T* p = nullptr;
    const size_t bytes = v.size() * sizeof(T);
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) { err = std::string("loop_adapter: cudaMalloc: ") + cudaGetErrorString(e); return nullptr; }
    allocs.push_back(p);
    e = cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = std::string("loop_adapter: cudaMemcpy: ") + cudaGetErrorString(e); return nullptr; }
    return p;
}

}  // namespace

bool LoopAdapterDev::upload(const LoopAdapterHost& host, int device, std::string& err) {
    destroy();
    cfg = host.cfg;
    loaded_extra_passes = host.loaded_extra_passes;
    dev = device;
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) { err = std::string("loop_adapter: cudaSetDevice: ") + cudaGetErrorString(e); return false; }

    norm_a_w = up_vec(host.norm_a_w, allocs, err); if (!norm_a_w) { destroy(); return false; }
    norm_s_w = up_vec(host.norm_s_w, allocs, err); if (!norm_s_w) { destroy(); return false; }
    entry_a_t = up_vec(host.entry_a_t, allocs, err); if (!entry_a_t) { destroy(); return false; }
    entry_b_t = up_vec(host.entry_b_t, allocs, err); if (!entry_b_t) { destroy(); return false; }

    gs_eff.resize((size_t) loaded_extra_passes, nullptr);
    gm_eff.resize((size_t) loaded_extra_passes, nullptr);
    for (int i = 0; i < loaded_extra_passes; ++i) {
        gs_eff[(size_t) i] = up_vec(host.gs_eff[(size_t) i], allocs, err); if (!gs_eff[(size_t) i]) { destroy(); return false; }
        gm_eff[(size_t) i] = up_vec(host.gm_eff[(size_t) i], allocs, err); if (!gm_eff[(size_t) i]) { destroy(); return false; }
    }

    mixers.resize(host.mixers.size());
    for (size_t mi = 0; mi < host.mixers.size(); ++mi) {
        const auto& hm = host.mixers[mi];
        auto& dm = mixers[mi];
        dm.norm_w = up_vec(hm.norm_w, allocs, err); if (!dm.norm_w) { destroy(); return false; }
        dm.mix_a_t = up_vec(hm.mix_a_t, allocs, err); if (!dm.mix_a_t) { destroy(); return false; }
        dm.mix_b_t = up_vec(hm.mix_b_t, allocs, err); if (!dm.mix_b_t) { destroy(); return false; }
        dm.gamma_eff.resize((size_t) loaded_extra_passes, nullptr);
        dm.one_plus_dkappa_eff.resize((size_t) loaded_extra_passes, nullptr);
        for (int i = 0; i < loaded_extra_passes; ++i) {
            dm.gamma_eff[(size_t) i] = up_vec(hm.gamma_eff[(size_t) i], allocs, err); if (!dm.gamma_eff[(size_t) i]) { destroy(); return false; }
            dm.one_plus_dkappa_eff[(size_t) i] = up_vec(hm.one_plus_dkappa_eff[(size_t) i], allocs, err); if (!dm.one_plus_dkappa_eff[(size_t) i]) { destroy(); return false; }
        }
    }
    return true;
}

void LoopAdapterDev::destroy() {
    if (dev >= 0) (void) cudaSetDevice(dev);
    for (void* p : allocs) (void) cudaFree(p);
    allocs.clear();
    gs_eff.clear();
    gm_eff.clear();
    mixers.clear();
    norm_a_w = norm_s_w = nullptr;
    entry_a_t = entry_b_t = nullptr;
    loaded_extra_passes = 0;
}

void LoopAdapterDev::alloc_scratch(Scratch& sc, int max_rows) {
    free_scratch(sc);
    if (dev >= 0) {
        const cudaError_t e = cudaSetDevice(dev);
        if (e != cudaSuccess) throw std::runtime_error(std::string("loop_adapter: alloc_scratch cudaSetDevice: ") + cudaGetErrorString(e));
    }
    const int D = cfg.D();
    sc.max_rows = max_rows;
    auto chk = [&](cudaError_t e) {
        if (e != cudaSuccess) {
            free_scratch(sc);
            throw std::runtime_error(std::string("loop_adapter: alloc_scratch: ") + cudaGetErrorString(e));
        }
    };
    chk(cudaMalloc(&sc.cat, (size_t) max_rows * (2 * D) * sizeof(float)));
    chk(cudaMalloc(&sc.tmp, (size_t) max_rows * cfg.rank * sizeof(float)));
    chk(cudaMalloc(&sc.delta, (size_t) max_rows * D * sizeof(float)));
    chk(cudaMalloc(&sc.stats, (size_t) max_rows * (cfg.hc * 2) * sizeof(float)));
}

void LoopAdapterDev::free_scratch(Scratch& sc) {
    if (dev >= 0) (void) cudaSetDevice(dev);
    if (sc.cat) (void) cudaFree(sc.cat);
    if (sc.tmp) (void) cudaFree(sc.tmp);
    if (sc.delta) (void) cudaFree(sc.delta);
    if (sc.stats) (void) cudaFree(sc.stats);
    sc = Scratch{};
}

void LoopAdapterDev::launch_entry(const float* anchor, const float* m_prev, float* out, int pass, int T,
                                  const Scratch& sc, cudaStream_t st) const {
    const int HC = cfg.hc, H = cfg.hidden, D = cfg.D(), R = cfg.rank;
    const int pslot = std::min(std::max(pass, 1), loaded_extra_passes) - 1;
    k_loop_entry_norm_concat<<<dim3(HC, T), 256, 0, st>>>(anchor, m_prev, norm_a_w, norm_s_w, sc.cat, sc.stats, HC, H, cfg.eps);
    k_loop_bf16_mm<<<dim3(R, T), 256, 0, st>>>(sc.cat, entry_a_t, sc.tmp, 2 * D, R);
    k_loop_bf16_mm_small_k<<<dim3((D + 255) / 256, T), 256, 0, st>>>(sc.tmp, entry_b_t, sc.delta, R, D);
    k_loop_entry_apply<<<dim3(HC, T), 256, 0, st>>>(anchor, sc.cat, sc.delta, sc.stats,
                                                    gs_eff[(size_t) pslot], gm_eff[(size_t) pslot],
                                                    out, HC, H, cfg.s_hat_rms_match, cfg.delta_rms_match, cfg.eps);
}

void LoopAdapterDev::launch_mixer(const float* x_in, const float* m_prev, float* out, int pass, int mixer_idx, int T,
                                  const Scratch& sc, cudaStream_t st) const {
    const int HC = cfg.hc, H = cfg.hidden, D = cfg.D(), R = cfg.rank;
    const int pslot = std::min(std::max(pass, 1), loaded_extra_passes) - 1;
    const MixerDev& dm = mixers[(size_t) mixer_idx];
    k_loop_mixer_norm<<<dim3(HC, T), 256, 0, st>>>(m_prev, dm.norm_w, sc.cat, HC, H, cfg.eps);
    k_loop_bf16_mm<<<dim3(R, T), 256, 0, st>>>(sc.cat, dm.mix_a_t, sc.tmp, D, R);
    k_loop_bf16_mm_small_k<<<dim3((D + 255) / 256, T), 256, 0, st>>>(sc.tmp, dm.mix_b_t, sc.delta, R, D);
    k_loop_mixer_apply<<<dim3(HC, T), 256, 0, st>>>(x_in, sc.delta,
                                                    dm.one_plus_dkappa_eff[(size_t) pslot], dm.gamma_eff[(size_t) pslot],
                                                    out, HC, H, cfg.delta_rms_match, cfg.eps);
}

}  // namespace fnx
