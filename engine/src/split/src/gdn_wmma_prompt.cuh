// src/split/src/gdn_wmma_prompt.cuh - HIP gfx11 WMMA chunked GDN prompt scan for split (adapted from src/q4lite/q4_gdn_wmma_g11.inc).
// Included by kernels.cu inside fnx::(anonymous namespace) after gdn_prompt.cuh (uses HS, sigm).
// Controlled at runtime by FNX_PF_GDN_WMMA (0 = off, 1 = on on gfx11 when C >= 64).
#pragma once
#if (FNX_KPART == 4 || FNX_KPART == 99) && FNX_HIP

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define FNX_GDN_WMMA_G11 1
#endif

constexpr int GW_CK = 16;          // tokens per chunk (a WMMA tile)
constexpr int GW_NW = HS / 16;     // the scan's waves per block: one per 16 value columns (8 waves = 256 threads)
constexpr int GW_KP = HS + 8;      // the scan's padded FP16 k / q rows
constexpr int GW_AHEAD = 3;        // the scan warms the cache this many chunks ahead

typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ gw_f8 gw_mma(gw_h16 a, gw_h16 b, gw_f8 c) {
#if defined(FNX_GDN_WMMA_G11)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}

struct GwSel { unsigned even, odd; };
__device__ __forceinline__ GwSel gw_sel(int hi) {
    return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u};
}

__device__ __forceinline__ gw_h16 gw_acc_to_b(gw_f8 x, GwSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const gw_h2 p = {(_Float16) x[2 * m], (_Float16) x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#if defined(FNX_GDN_WMMA_G11)
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m] = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(gw_h16, wd);
}

__device__ __forceinline__ gw_h16 gw_ld(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gw_h16, ab);
}

__device__ __forceinline__ void gw_lds_wait() {
#if defined(FNX_GDN_WMMA_G11)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void gw_lds_barrier() {
#if defined(FNX_GDN_WMMA_G11)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// One wave per (local value head lv, 16-token chunk ch).
// Computes T = (I + A)^-1 and P in FP16 row-major (512 halves per (ch, lv)): tp[(ch * nv + lv) * 512].
__global__ void __launch_bounds__(32) k_gdn_wmma_prep(const float* __restrict__ xc, const float* __restrict__ ab,
                                                      const float* __restrict__ dt, const float* __restrict__ a,
                                                      const int* __restrict__ vmap, int nk, int nv, int C,
                                                      _Float16* __restrict__ tp) {
    __shared__ float sa[GW_CK * GW_CK], sg[GW_CK], sb[GW_CK];
    const int lv = blockIdx.x, ch_idx = blockIdx.y, kh = vmap[lv] & 255;
    const int l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int t0 = ch_idx * GW_CK;
    const int ch_stride = (2 * nk + nv) * HS;
    gw_f8 kk = {}, qk = {};
    {
        const bool ok = t0 + c < C;
        const float* row = xc + (size_t) (ok ? t0 + c : 0) * ch_stride;
#pragma unroll
        for (int j = 0; j < HS / 16; ++j) {
            gw_h16 ka, qa;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const gw_f4 k4 = *reinterpret_cast<const gw_f4*>(row + nk * HS + kh * HS + 16 * j + 4 * i);
                const gw_f4 q4 = *reinterpret_cast<const gw_f4*>(row + kh * HS + 16 * j + 4 * i);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    ka[4 * i + e] = (_Float16) (ok ? k4[e] : 0.0f);
                    qa[4 * i + e] = (_Float16) (ok ? q4[e] : 0.0f);
                }
            }
            kk = gw_mma(ka, ka, kk);
            qk = gw_mma(qa, ka, qk);
        }
    }
    if (l < GW_CK) {
        const bool ok = t0 + l < C;
        float g = 0.0f, b = 0.0f;
        if (ok) {
            const float* abt = ab + (size_t) (t0 + l) * 2 * nv;
            const float x = abt[lv] + dt[lv];
            g = (x > 20.0f ? x : log1pf(__expf(x))) * a[lv];
            b = 1.0f / (1.0f + __expf(-abt[nv + lv]));
        }
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[l] = g;
        sb[l] = b;
    }
    gw_lds_wait();
    _Float16* out = tp + ((size_t) ch_idx * nv + lv) * (2 * GW_CK * GW_CK);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        sa[t * GW_CK + c] = c < t ? sb[t] * __expf(sg[t] - sg[c]) * kk[v] : 0.0f;
        out[GW_CK * GW_CK + t * GW_CK + c] = (_Float16) (c <= t ? __expf(sg[t] - sg[c]) * qk[v] : 0.0f);
    }
    gw_lds_wait();
    if (l < GW_CK) {
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[t * GW_CK + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + c] = (_Float16) v;
        }
    }
}

struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    float g, b;
    unsigned tp;
};

__device__ __forceinline__ void gw_load(GwChunk& in, const float* __restrict__ xc, const float* __restrict__ ab,
                                        const float* __restrict__ dt, const float* __restrict__ a,
                                        const unsigned* __restrict__ tp, int t0, int C, int nk, int nv, int lv, int kh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const int ch_stride = (2 * nk + nv) * HS;
    const float* row = xc + (size_t) min(t0 + t, C - 1) * ch_stride;
    in.tp = tp[((size_t) (t0 / GW_CK) * nv + lv) * (GW_CK * GW_CK) + threadIdx.x];
    in.k0 = *reinterpret_cast<const gw_f4*>(row + nk * HS + kh * HS + r);
    in.k1 = *reinterpret_cast<const gw_f4*>(row + nk * HS + kh * HS + r + 4);
    in.q0 = *reinterpret_cast<const gw_f4*>(row + kh * HS + r);
    in.q1 = *reinterpret_cast<const gw_f4*>(row + kh * HS + r + 4);
    in.v0 = *reinterpret_cast<const gw_f4*>(row + 2 * nk * HS + lv * HS + r);
    in.v1 = *reinterpret_cast<const gw_f4*>(row + 2 * nk * HS + lv * HS + r + 4);
    if (threadIdx.x < GW_CK) {
        const int tl = min(t0 + (int) threadIdx.x, C - 1);
        const float* abt = ab + (size_t) tl * 2 * nv;
        const float x = abt[lv] + dt[lv];
        in.g = (x > 20.0f ? x : log1pf(__expf(x))) * a[lv];
        in.b = 1.0f / (1.0f + __expf(-abt[nv + lv]));
    }
}

__device__ __forceinline__ unsigned gw_touch(const float* __restrict__ xc, const float* __restrict__ qkvz, int t0,
                                             int C, int nk, int nv, int lv, int kh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= C) return 0u;
    const int ch_stride = (2 * nk + nv) * HS, row_stride = ch_stride + nv * HS;
    const float* row = xc + (size_t) (t0 + t) * ch_stride;
    const float* p = kind == 0 ? row + nk * HS + kh * HS
                   : kind == 1 ? row + kh * HS
                   : kind == 2 ? row + 2 * nk * HS + lv * HS
                               : qkvz + (size_t) (t0 + t) * row_stride + ch_stride + lv * HS;
    return __float_as_uint(p[32 * (part & 3)]);
}

// One block per local value head lv, 256 threads (8 waves x 16 value columns).
// Runs chunked delta rule + fused RMSNorm + z gate, writing directly to FP32 y32.
__global__ void __launch_bounds__(GW_NW * 32) k_gdn_wmma_scan(float* __restrict__ S, const float* __restrict__ xc,
                                                                const float* __restrict__ ab, const float* __restrict__ dt,
                                                                const float* __restrict__ a, const float* __restrict__ qkvz,
                                                                const float* __restrict__ nw, const unsigned* __restrict__ tp,
                                                                const int* __restrict__ vmap, int nk, int nv, int C,
                                                                float eps, float* __restrict__ y32) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[HS * GW_CK],
        stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * HS], so[GW_CK * HS], sn[GW_CK * GW_NW];
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[HS];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK;
    const int lv = blockIdx.x, kh = vmap[lv] & 255;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    const int ch_stride = (2 * nk + nv) * HS, row_stride = ch_stride + nv * HS;
    const GwSel ps = gw_sel(hi);
    float* Shead = S + (size_t) lv * HS * HS;
    gw_f8 s[HS / 16];
#pragma unroll
    for (int j = 0; j < HS / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = Shead[(size_t) (16 * j + 2 * v + hi) * HS + col];
    if (threadIdx.x < HS) sgam[threadIdx.x] = nw[threadIdx.x];
    const float out_scale = rsqrtf((float) HS);
    GwChunk cur;
    gw_load(cur, xc, ab, dt, a, tp, 0, C, nk, nv, lv, kh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int c0) {
        if (c0 + st >= C) return;
        const float* o = &so[st * HS + sr];
        gw_f4 r0, r1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float zl = z0[i], zh = z1[i];
#if FNX_27B
            r0[i] = o[i] * zl * sigm(zl);
            r1[i] = o[4 + i] * zh * sigm(zh);
#else
            r0[i] = o[i] * sigm(zl);
            r1[i] = o[4 + i] * sigm(zh);
#endif
        }
        float* ydst = y32 + (size_t) (c0 + st) * nv * HS + lv * HS + sr;
        *reinterpret_cast<gw_f4*>(ydst) = r0;
        *reinterpret_cast<gw_f4*>(ydst + 4) = r1;
    };
    for (int t0 = 0; t0 < C; t0 += GW_CK) {
        {
            gw_h8 kh8, qq8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh8[i] = (_Float16) (i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq8[i] = (_Float16) (i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                skt[(sr + i) * GW_CK + st] = kh8[i];
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh8);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq8);
            *reinterpret_cast<gw_f4*>(&sv[st * HS + sr]) = cur.v0;
            *reinterpret_cast<gw_f4*>(&sv[st * HS + sr + 4]) = cur.v1;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < GW_CK) {
                const bool ok = t0 + l < C;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < C) gw_load(cur, xc, ab, dt, a, tp, t0 + GW_CK, C, nk, nv, lv, kh);
        const unsigned touch_now = gw_touch(xc, qkvz, t0 + GW_AHEAD * GW_CK, C, nk, nv, lv, kh);
        gw_lds_barrier();
        if (t0 > 0) store_rows(t0 - GW_CK);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int tz = min(t0 + st, C - 1);
            const float* zp = qkvz + (size_t) tz * row_stride + ch_stride + lv * HS + sr;
            z0 = *reinterpret_cast<const gw_f4*>(zp);
            z1 = *reinterpret_cast<const gw_f4*>(zp + 4);
        }
        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < HS / 16; ++j) {
            const gw_h16 b = gw_acc_to_b(s[j], ps);
            x = gw_mma(gw_ld(sk + c * GW_KP + 16 * j), b, x);
            qs = gw_mma(gw_ld(sq + c * GW_KP + 16 * j), b, qs);
        }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            y[v] = sb[t] * (sv[t * HS + col] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma(gw_ld(st_ + c * GW_CK), gw_acc_to_b(y, ps), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        o = gw_mma(gw_ld(sp_ + c * GW_CK), gw_acc_to_b(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(2 * v + hi) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        const gw_h16 db = gw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < HS / 16; ++j) s[j] = gw_mma(gw_ld(skt + (16 * j + c) * GW_CK), db, s[j] * eg);
        gw_lds_barrier();
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW]), n1 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * HS + col] = o[v] * rsqrtf(ss * (1.0f / HS) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    gw_lds_barrier();
    store_rows((C - 1) / GW_CK * GW_CK);
    __asm__ volatile("" : "+s"(Shead));
#pragma unroll
    for (int j = 0; j < HS / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) Shead[(size_t) (16 * j + 2 * v + hi) * HS + col] = s[j][v];
}

static bool gdn_wmma_gfx11_supported() {
    static int cache[64] = {};   // 0 = unknown, 1 = no, 2 = yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cache[dev] == 0) {
        cudaDeviceProp prop{};
        const bool ok = cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
        if (!ok) (void) cudaGetLastError();
        cache[dev] = ok ? 2 : 1;
    }
    return cache[dev] == 2;
}

// Multi-tile gfx11 WMMA GDN scan: splits each value head's HS=128 columns across TILES blocks
// (TILES=4 -> 4*nv blocks of 2 waves = 64 threads, 32 cols/block; TILES=2 -> 2*nv blocks of 4 waves = 128 threads, 64 cols/block).
// Writes raw scaled o directly to y32 with coalesced stores; caller follows with k_gdn_pf_norm_rows for RMSNorm + z-gate.
template <int TILES>
__global__ void __launch_bounds__((HS / 16 / TILES) * 32)
k_gdn_wmma_scan_tiled(float* __restrict__ S, const float* __restrict__ xc,
                      const float* __restrict__ ab, const float* __restrict__ dt,
                      const float* __restrict__ a, const unsigned* __restrict__ tp,
                      const int* __restrict__ vmap, int nk, int nv, int C,
                      float* __restrict__ y32) {
    static_assert(TILES == 2 || TILES == 4, "k_gdn_wmma_scan_tiled: TILES must be 2 or 4");
    constexpr int NW = (HS / 16) / TILES;
    constexpr int THREADS = NW * 32;
    constexpr int COLS = HS / TILES;
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[HS * GW_CK],
        stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * COLS];
    __shared__ float sg[GW_CK], sb[GW_CK];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK;
    const int lv = blockIdx.x, tile = blockIdx.y, kh = vmap[lv] & 255;
    const int col0 = tile * COLS;
    const int tid = threadIdx.x;
    const int w = tid >> 5, l = tid & 31, c = l & 15, hi = l >> 4;
    const int col = col0 + 16 * w + c;
    const int ch_stride = (2 * nk + nv) * HS;
    const GwSel ps = gw_sel(hi);
    float* Shead = S + (size_t) lv * HS * HS;
    gw_f8 s[HS / 16];
#pragma unroll
    for (int j = 0; j < HS / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = Shead[(size_t) (16 * j + 2 * v + hi) * HS + col];
    const float out_scale = rsqrtf((float) HS);

    for (int t0 = 0; t0 < C; t0 += GW_CK) {
        const size_t tp_base = ((size_t) (t0 / GW_CK) * nv + lv) * (GW_CK * GW_CK);
#pragma unroll
        for (int idx = tid; idx < 256; idx += THREADS) {
            const int st = idx >> 4, sr = (idx & 15) * 8;
            const float* row = xc + (size_t) min(t0 + st, C - 1) * ch_stride;
            const gw_f4 k0 = *reinterpret_cast<const gw_f4*>(row + nk * HS + kh * HS + sr);
            const gw_f4 k1 = *reinterpret_cast<const gw_f4*>(row + nk * HS + kh * HS + sr + 4);
            const gw_f4 q0 = *reinterpret_cast<const gw_f4*>(row + kh * HS + sr);
            const gw_f4 q1 = *reinterpret_cast<const gw_f4*>(row + kh * HS + sr + 4);
            gw_h8 kh8, qq8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh8[i] = (_Float16) (i < 4 ? k0[i] : k1[i - 4]);
                qq8[i] = (_Float16) (i < 4 ? q0[i] : q1[i - 4]);
                skt[(sr + i) * GW_CK + st] = kh8[i];
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh8);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq8);
            reinterpret_cast<unsigned*>(stp)[idx] = tp[tp_base + idx];
        }
        // Load this tile's COLS value columns (16 * COLS floats = 16 * (COLS / 4) float4s).
        constexpr int V_F4 = GW_CK * (COLS / 4);
#pragma unroll
        for (int idx = tid; idx < V_F4; idx += THREADS) {
            const int st = idx / (COLS / 4), vr = (idx % (COLS / 4)) * 4;
            const float* row = xc + (size_t) min(t0 + st, C - 1) * ch_stride;
            *reinterpret_cast<gw_f4*>(&sv[st * COLS + vr]) = *reinterpret_cast<const gw_f4*>(row + 2 * nk * HS + lv * HS + col0 + vr);
        }
        if (tid < GW_CK) {
            const bool ok = t0 + l < C;
            float g = 0.0f, b = 0.0f;
            if (ok) {
                const float* abt = ab + (size_t) (t0 + l) * 2 * nv;
                const float x = abt[lv] + dt[lv];
                g = (x > 20.0f ? x : log1pf(__expf(x))) * a[lv];
                b = 1.0f / (1.0f + __expf(-abt[nv + lv]));
            }
#pragma unroll
            for (int o = 1; o < GW_CK; o <<= 1) {
                const float u = __shfl_up(g, o, GW_CK);
                if (l >= o) g += u;
            }
            sg[l] = g;
            sb[l] = b;
        }
        gw_lds_barrier();
        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < HS / 16; ++j) {
            const gw_h16 b = gw_acc_to_b(s[j], ps);
            x = gw_mma(gw_ld(sk + c * GW_KP + 16 * j), b, x);
            qs = gw_mma(gw_ld(sq + c * GW_KP + 16 * j), b, qs);
        }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            y[v] = sb[t] * (sv[t * COLS + 16 * w + c] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma(gw_ld(st_ + c * GW_CK), gw_acc_to_b(y, ps), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        o = gw_mma(gw_ld(sp_ + c * GW_CK), gw_acc_to_b(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            if (t0 + t < C) y32[(size_t) (t0 + t) * nv * HS + lv * HS + col] = o[v] * out_scale;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        const gw_h16 db = gw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < HS / 16; ++j) s[j] = gw_mma(gw_ld(skt + (16 * j + c) * GW_CK), db, s[j] * eg);
        if (t0 + GW_CK < C) gw_lds_barrier();
    }
    __asm__ volatile("" : "+s"(Shead));
#pragma unroll
    for (int j = 0; j < HS / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) Shead[(size_t) (16 * j + 2 * v + hi) * HS + col] = s[j][v];
}

static int gdn_wmma_tiles(int nv) {
    static const int env = [] {
        const char* v = std::getenv("FNX_PF_GDN_WMMA_TILES");
        if (!v || !v[0]) return 0;
        const int n = std::atoi(v);
        return (n == 1 || n == 2 || n == 4) ? n : 0;
    }();
    if (env > 0) return env;
    return nv <= 32 ? 4 : 2;
}

static bool gdn_wmma_run(const float* qkvz, const float* ab, const float* dt, const float* a, const float* nw,
                         float* S, int nk, int nv, const int* vmap, int C, float eps,
                         const float* xc, float* y32, float* chw, cudaStream_t s) {
    if (C < 64 || !gdn_wmma_gfx11_supported()) return false;
    const int nch = (C + GW_CK - 1) / GW_CK;
    _Float16* tp = reinterpret_cast<_Float16*>(chw);
    k_gdn_wmma_prep<<<dim3((unsigned) nv, (unsigned) nch), 32, 0, s>>>(xc, ab, dt, a, vmap, nk, nv, C, tp);
    const int tiles = gdn_wmma_tiles(nv);
    if (tiles == 4) {
        k_gdn_wmma_scan_tiled<4><<<dim3((unsigned) nv, 4u), (HS / 16 / 4) * 32, 0, s>>>(
            S, xc, ab, dt, a, reinterpret_cast<const unsigned*>(tp), vmap, nk, nv, C, y32);
        k_gdn_pf_norm_rows<<<(C * nv + GDN_PF_ROW_WAVES - 1) / GDN_PF_ROW_WAVES, GDN_PF_ROW_THREADS, 0, s>>>(
            qkvz, nw, y32, nk, nv, eps, C);
    } else if (tiles == 2) {
        k_gdn_wmma_scan_tiled<2><<<dim3((unsigned) nv, 2u), (HS / 16 / 2) * 32, 0, s>>>(
            S, xc, ab, dt, a, reinterpret_cast<const unsigned*>(tp), vmap, nk, nv, C, y32);
        k_gdn_pf_norm_rows<<<(C * nv + GDN_PF_ROW_WAVES - 1) / GDN_PF_ROW_WAVES, GDN_PF_ROW_THREADS, 0, s>>>(
            qkvz, nw, y32, nk, nv, eps, C);
    } else {
        k_gdn_wmma_scan<<<(unsigned) nv, GW_NW * 32, 0, s>>>(
            S, xc, ab, dt, a, qkvz, nw, reinterpret_cast<const unsigned*>(tp), vmap, nk, nv, C, eps, y32);
    }
    return true;
}

#endif
