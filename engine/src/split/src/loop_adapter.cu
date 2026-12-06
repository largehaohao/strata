// loop_adapter.cu - HIP/CUDA kernels and device upload for Open-Channel v4 Pure-Recurrence Loop Adapter.
#include "loop_adapter.hpp"

#include <cstdio>

namespace fnx {
namespace {

__device__ __forceinline__ float loop_bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ float loop_bf16x2_lo(uint32_t p) {
    return __uint_as_float(p << 16);
}

__device__ __forceinline__ float loop_bf16x2_hi(uint32_t p) {
    return __uint_as_float(p & 0xffff0000u);
}

// Warp-level sum using __shfl_xor_sync so HIP/RDNA3 automatically uses fnx_hip.h's
// register-only DPP butterfly shuffle, while remaining safe on Wave64 architectures.
__device__ __forceinline__ float loop_warp_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
    v += __shfl_xor(v, 32, 64);
#endif
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float loop_block_sum(float v, float* sm) {
    v = loop_warp_sum(v);
    const int ws = warpSize;
    const int lane = threadIdx.x & (ws - 1);
    const int w = threadIdx.x / ws;
    const int nw = (int) blockDim.x / ws;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < nw ? sm[lane] : 0.0f;
    t = loop_warp_sum(t);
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
    __shared__ float sm[16];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t row_off = (size_t) t * D + (size_t) h * H;
    const float* a = anchor + row_off;
    const float* s = m_prev + row_off;
    const float* wa = norm_a_w + (size_t) h * H;
    const float* ws = norm_s_w + (size_t) h * H;

    float sa = 0.0f, ss = 0.0f;
    if ((H & 3) == 0) {
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* s4 = reinterpret_cast<const float4*>(s);
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 av = a4[i], sv = s4[i];
            sa = fmaf(av.x, av.x, fmaf(av.y, av.y, fmaf(av.z, av.z, fmaf(av.w, av.w, sa))));
            ss = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, ss))));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float av = a[d], sv = s[d];
            sa = fmaf(av, av, sa);
            ss = fmaf(sv, sv, ss);
        }
    }
    sa = loop_block_sum(sa, sm);
    ss = loop_block_sum(ss, sm);
    const float rms_a = sqrtf(sa / (float) H + eps);
    const float inv_a = 1.0f / rms_a;
    const float inv_s = rsqrtf(ss / (float) H + eps);

    float* cat_ns = cat + (size_t) t * (2 * D) + (size_t) h * H;
    float* cat_na = cat_ns + D;
    float sns = 0.0f;
    if ((H & 3) == 0) {
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* s4 = reinterpret_cast<const float4*>(s);
        const float4* wa4 = reinterpret_cast<const float4*>(wa);
        const float4* ws4 = reinterpret_cast<const float4*>(ws);
        float4* cns4 = reinterpret_cast<float4*>(cat_ns);
        float4* cna4 = reinterpret_cast<float4*>(cat_na);
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 av = a4[i], sv = s4[i], wav = wa4[i], wsv = ws4[i];
            const float4 ns = make_float4(sv.x * inv_s * (1.0f + wsv.x), sv.y * inv_s * (1.0f + wsv.y),
                                          sv.z * inv_s * (1.0f + wsv.z), sv.w * inv_s * (1.0f + wsv.w));
            const float4 na = make_float4(av.x * inv_a * (1.0f + wav.x), av.y * inv_a * (1.0f + wav.y),
                                          av.z * inv_a * (1.0f + wav.z), av.w * inv_a * (1.0f + wav.w));
            cns4[i] = ns;
            cna4[i] = na;
            sns = fmaf(ns.x, ns.x, fmaf(ns.y, ns.y, fmaf(ns.z, ns.z, fmaf(ns.w, ns.w, sns))));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float ns = s[d] * inv_s * (1.0f + ws[d]);
            const float na = a[d] * inv_a * (1.0f + wa[d]);
            cat_ns[d] = ns;
            cat_na[d] = na;
            sns = fmaf(ns, ns, sns);
        }
    }
    sns = loop_block_sum(sns, sm);
    if (threadIdx.x == 0) {
        const size_t si = ((size_t) t * HC + h) * 2;
        stats[si + 0] = rms_a;
        stats[si + 1] = sqrtf(sns / (float) H + eps);
    }
}

// Grid: (out_dim, T), Block: 256
// y[t, col] = sum_{k=0}^{in_dim-1} x[t, k] * W_t[col, k]
// W_t is pre-transposed at upload to row-major [out_dim, in_dim] BF16 for 100% coalesced uint4 loads.
__global__ void k_loop_bf16_mm_transposed(const float* __restrict__ x, const uint16_t* __restrict__ w_t,
                                          float* __restrict__ y, int in_dim, int out_dim) {
    __shared__ float sm[16];
    const int col = blockIdx.x, t = blockIdx.y;
    const float* xr = x + (size_t) t * in_dim;
    const uint16_t* wr = w_t + (size_t) col * in_dim;
    float acc = 0.0f;
    if ((in_dim & 7) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const uint4* w8 = reinterpret_cast<const uint4*>(wr);
        const int n8 = in_dim >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            const uint4 wv = w8[i];
            const float4 xa = x4[2 * i];
            const float4 xb = x4[2 * i + 1];
            acc = fmaf(xa.x, loop_bf16x2_lo(wv.x), acc);
            acc = fmaf(xa.y, loop_bf16x2_hi(wv.x), acc);
            acc = fmaf(xa.z, loop_bf16x2_lo(wv.y), acc);
            acc = fmaf(xa.w, loop_bf16x2_hi(wv.y), acc);
            acc = fmaf(xb.x, loop_bf16x2_lo(wv.z), acc);
            acc = fmaf(xb.y, loop_bf16x2_hi(wv.z), acc);
            acc = fmaf(xb.z, loop_bf16x2_lo(wv.w), acc);
            acc = fmaf(xb.w, loop_bf16x2_hi(wv.w), acc);
        }
    } else {
        for (int k = threadIdx.x; k < in_dim; k += blockDim.x) {
            acc = fmaf(xr[k], loop_bf16_to_f32(wr[k]), acc);
        }
    }
    acc = loop_block_sum(acc, sm);
    if (threadIdx.x == 0) y[(size_t) t * out_dim + col] = acc;
}

// Fast path when in_dim is small (rank == 128) and out_dim is even (D == 8192):
// Grid: (ceil((out_dim/2) / 64), T), Block: 64 -> 64 blocks even at T=1 (saturates RDNA3 CUs),
// caches x[t, 0..in_dim-1] in LDS, and streams coalesced uint32_t (2x BF16) loads + float2 stores.
__global__ void k_loop_bf16_mm_small_k_vec2(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                            float* __restrict__ y, int in_dim, int out_dim) {
    __shared__ float sx[256];
    const int t = blockIdx.y;
    const float* xr = x + (size_t) t * in_dim;
    for (int k = threadIdx.x; k < in_dim; k += blockDim.x) sx[k] = xr[k];
    __syncthreads();

    const int col2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_out = out_dim >> 1;
    if (col2 >= half_out) return;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = 0; k < in_dim; ++k) {
        const float xv = sx[k];
        const uint32_t wp = w2[(size_t) k * half_out + col2];
        acc0 = fmaf(xv, loop_bf16x2_lo(wp), acc0);
        acc1 = fmaf(xv, loop_bf16x2_hi(wp), acc1);
    }
    reinterpret_cast<float2*>(y + (size_t) t * out_dim)[col2] = make_float2(acc0, acc1);
}

// Scalar fallback for odd out_dim or in_dim > 256.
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
    __shared__ float sm[16];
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
        if ((H & 3) == 0) {
            const float4* d4 = reinterpret_cast<const float4*>(del);
            const int H4 = H >> 2;
            for (int i = threadIdx.x; i < H4; i += blockDim.x) {
                const float4 v = d4[i];
                sd = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sd))));
            }
        } else {
            for (int d = threadIdx.x; d < H; d += blockDim.x) { const float v = del[d]; sd = fmaf(v, v, sd); }
        }
        sd = loop_block_sum(sd, sm);
        d_scale = rms_a * rsqrtf(sd / (float) H + eps);
    }
    if ((H & 3) == 0) {
        const float4* a4 = reinterpret_cast<const float4*>(a);
        const float4* ns4 = reinterpret_cast<const float4*>(ns);
        const float4* d4 = reinterpret_cast<const float4*>(del);
        const float4* gs4 = reinterpret_cast<const float4*>(gs);
        const float4* gm4 = reinterpret_cast<const float4*>(gm);
        float4* o4 = reinterpret_cast<float4*>(o);
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 av = a4[i], nsv = ns4[i], dv = d4[i], gsv = gs4[i], gmv = gm4[i];
            o4[i] = make_float4(
                av.x + gsv.x * (nsv.x * s_scale - av.x) + gmv.x * (dv.x * d_scale),
                av.y + gsv.y * (nsv.y * s_scale - av.y) + gmv.y * (dv.y * d_scale),
                av.z + gsv.z * (nsv.z * s_scale - av.z) + gmv.z * (dv.z * d_scale),
                av.w + gsv.w * (nsv.w * s_scale - av.w) + gmv.w * (dv.w * d_scale));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float av = a[d];
            const float s_hat = ns[d] * s_scale;
            o[d] = av + gs[d] * (s_hat - av) + gm[d] * (del[d] * d_scale);
        }
    }
}

// Grid: (HC, T), Block: 256
// u = norm(m_prev)  with (1 + norm_w)
__global__ void k_loop_mixer_norm(const float* __restrict__ m_prev, const float* __restrict__ norm_w,
                                  float* __restrict__ u, int HC, int H, float eps) {
    __shared__ float sm[16];
    const int h = blockIdx.x, t = blockIdx.y;
    const int D = HC * H;
    const size_t off = (size_t) t * D + (size_t) h * H;
    const float* s = m_prev + off;
    const float* w = norm_w + (size_t) h * H;
    float* dst = u + off;

    float ss = 0.0f;
    if ((H & 3) == 0) {
        const float4* s4 = reinterpret_cast<const float4*>(s);
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 sv = s4[i];
            ss = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, ss))));
        }
        ss = loop_block_sum(ss, sm);
        const float inv_s = rsqrtf(ss / (float) H + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 sv = s4[i], wv = w4[i];
            dst4[i] = make_float4(sv.x * inv_s * (1.0f + wv.x), sv.y * inv_s * (1.0f + wv.y),
                                  sv.z * inv_s * (1.0f + wv.z), sv.w * inv_s * (1.0f + wv.w));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) { const float sv = s[d]; ss = fmaf(sv, sv, ss); }
        ss = loop_block_sum(ss, sm);
        const float inv_s = rsqrtf(ss / (float) H + eps);
        for (int d = threadIdx.x; d < H; d += blockDim.x) dst[d] = s[d] * inv_s * (1.0f + w[d]);
    }
}

// Grid: (HC, T), Block: 256
// out = one_plus_dkappa * x + gamma * delta_scaled
__global__ void k_loop_mixer_apply(const float* __restrict__ x_in, const float* __restrict__ delta,
                                   const float* __restrict__ one_plus_dkappa, const float* __restrict__ gamma,
                                   float* __restrict__ out, int HC, int H, bool delta_rms_match, float eps) {
    __shared__ float sm[16];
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
        if ((H & 3) == 0) {
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const float4* d4 = reinterpret_cast<const float4*>(del);
            const int H4 = H >> 2;
            for (int i = threadIdx.x; i < H4; i += blockDim.x) {
                const float4 xv = x4[i], dv = d4[i];
                sx = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sx))));
                sd = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, fmaf(dv.z, dv.z, fmaf(dv.w, dv.w, sd))));
            }
        } else {
            for (int d = threadIdx.x; d < H; d += blockDim.x) {
                const float xv = x[d], dv = del[d];
                sx = fmaf(xv, xv, sx);
                sd = fmaf(dv, dv, sd);
            }
        }
        sx = loop_block_sum(sx, sm);
        sd = loop_block_sum(sd, sm);
        d_scale = sqrtf(sx / (float) H + eps) * rsqrtf(sd / (float) H + eps);
    }
    if ((H & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* d4 = reinterpret_cast<const float4*>(del);
        const float4* dk4 = reinterpret_cast<const float4*>(dk);
        const float4* g4 = reinterpret_cast<const float4*>(g);
        float4* o4 = reinterpret_cast<float4*>(o);
        const int H4 = H >> 2;
        for (int i = threadIdx.x; i < H4; i += blockDim.x) {
            const float4 xv = x4[i], dv = d4[i], dkv = dk4[i], gv = g4[i];
            o4[i] = make_float4(
                dkv.x * xv.x + gv.x * (dv.x * d_scale),
                dkv.y * xv.y + gv.y * (dv.y * d_scale),
                dkv.z * xv.z + gv.z * (dv.z * d_scale),
                dkv.w * xv.w + gv.w * (dv.w * d_scale));
        }
    } else {
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            o[d] = dk[d] * x[d] + g[d] * (del[d] * d_scale);
        }
    }
}

// Host helper: transpose row-major [rows, cols] BF16 -> row-major [cols, rows] BF16.
std::vector<uint16_t> transpose_bf16(const std::vector<uint16_t>& src, int rows, int cols) {
    std::vector<uint16_t> dst((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        const uint16_t* sr = src.data() + (size_t) r * cols;
        for (int c = 0; c < cols; ++c) dst[(size_t) c * rows + r] = sr[c];
    }
    return dst;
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

    const int D = cfg.D(), R = cfg.rank;
    norm_a_w = up_vec(host.norm_a_w, allocs, err); if (!norm_a_w) { destroy(); return false; }
    norm_s_w = up_vec(host.norm_s_w, allocs, err); if (!norm_s_w) { destroy(); return false; }
    // Pre-transpose entry_a_t [2*D, R] -> [R, 2*D] for coalesced uint4 loads in k_loop_bf16_mm_transposed.
    const std::vector<uint16_t> entry_a_tr = transpose_bf16(host.entry_a_t, 2 * D, R);
    entry_a_t = up_vec(entry_a_tr, allocs, err); if (!entry_a_t) { destroy(); return false; }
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
        // Pre-transpose mix_a_t [D, R] -> [R, D] for coalesced uint4 loads.
        const std::vector<uint16_t> mix_a_tr = transpose_bf16(hm.mix_a_t, D, R);
        dm.mix_a_t = up_vec(mix_a_tr, allocs, err); if (!dm.mix_a_t) { destroy(); return false; }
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
    k_loop_bf16_mm_transposed<<<dim3(R, T), 256, 0, st>>>(sc.cat, entry_a_t, sc.tmp, 2 * D, R);
    if ((D & 1) == 0 && R <= 256) {
        k_loop_bf16_mm_small_k_vec2<<<dim3(((D >> 1) + 63) / 64, T), 64, 0, st>>>(sc.tmp, entry_b_t, sc.delta, R, D);
    } else {
        k_loop_bf16_mm_small_k<<<dim3((D + 255) / 256, T), 256, 0, st>>>(sc.tmp, entry_b_t, sc.delta, R, D);
    }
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
    k_loop_bf16_mm_transposed<<<dim3(R, T), 256, 0, st>>>(sc.cat, dm.mix_a_t, sc.tmp, D, R);
    if ((D & 1) == 0 && R <= 256) {
        k_loop_bf16_mm_small_k_vec2<<<dim3(((D >> 1) + 63) / 64, T), 64, 0, st>>>(sc.tmp, dm.mix_b_t, sc.delta, R, D);
    } else {
        k_loop_bf16_mm_small_k<<<dim3((D + 255) / 256, T), 256, 0, st>>>(sc.tmp, dm.mix_b_t, sc.delta, R, D);
    }
    k_loop_mixer_apply<<<dim3(HC, T), 256, 0, st>>>(x_in, sc.delta,
                                                    dm.one_plus_dkappa_eff[(size_t) pslot], dm.gamma_eff[(size_t) pslot],
                                                    out, HC, H, cfg.delta_rms_match, cfg.eps);
}

}  // namespace fnx
