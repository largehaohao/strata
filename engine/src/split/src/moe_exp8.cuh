// Fused decode MoE gate|up + SwiGLU + q8_1 kernel (EXP_MODE=8) writing directly into g_moe_hq.
//   FNX_MOE_EXP8=0|1 (default 0): enable fused kernel and force k_moe_down<PRE=true> for T=1..MAXT
// Preserves 0-ULP bitwise identity with k_moe_gu<32>/k_moe_gu_q4k + k_moe_h across all 9 formats.
#pragma once

inline bool moe_exp8_enabled() {
    static const bool on = [] {
        const long long v = env_int("FNX_MOE_EXP8", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_MOE_EXP8: expected 0 or 1");
        return v == 1;
    }();
    return on;
}

inline bool moe_gu_can_exp8_type(uint32_t t) {
    switch (t) {
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ1_M:
        case T_IQ2_S:
        case T_IQ3_XXS:
        case T_IQ3_S:
        case T_IQ4_XS:
        case T_Q4_K:
        case T_Q5_K:
        case T_Q6_K:
        case T_Q8_0:
            return true;
        default:
            return false;
    }
}

template <GgmlType TA>
constexpr bool exp8_is_iq4() {
    return TA == T_IQ2_XXS || TA == T_IQ2_S || TA == T_IQ3_XXS || TA == T_IQ3_S;
}

template <bool GuCopy, GgmlType TA>
struct Exp8StageSlot {
    uint32_t dummy;
};

template <GgmlType TA>
struct Exp8StageSlot<true, TA> {
    static constexpr size_t packed_row = N / qtraits<TA>::qk * qtraits<TA>::bs;
    static_assert((8 * packed_row) % 16 == 0, "aligned 8-row staging group");
    alignas(16) unsigned char data[8 * packed_row];
};

// Hoisted per-(kbx, iqs) weight decoder and dot traits for all non-Q4_K EXP8 formats.
template <GgmlType TA>
struct SplitGu;

template <>
struct SplitGu<T_IQ2_XXS> {
    using W = IqDot32;
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(row) + kbx;
        const int packed = get_int_b2(b->qs, iqs);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&packed);
        const uint32_t aux = get_int_b2(b->qs, iqs + 1);
        W r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const uint2 grid = reinterpret_cast<const uint2*>(iq2xxs_grid)[qs[k / 2]];
            const unsigned v7 = (aux >> (7 * k / 2)) & 127u;
            const unsigned signs = v7 | ((__popc(v7) & 1u) << 7);
            r.grid[k] = iq_signed_nibble((int) grid.x, signs);
            r.grid[k + 1] = iq_signed_nibble((int) grid.y, signs >> 4);
        }
        r.d = __half2float(b->d);
        r.scale0 = (aux >> 27) | 1;
        r.scale1 = 0;
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        return iq_dot32<T_IQ2_XXS>(w, x_row[kby + iqs / 2]);
    }
};

template <>
struct SplitGu<T_IQ2_S> {
    using W = IqDot32;
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(row) + kbx;
        const int packed = get_int_b2(b->qs, iqs / 2);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&packed);
        const int qh = b->qh[iqs / 2];
        const int signs_packed = get_int_b2(b->qs, QK_K / 32 + iqs / 2);
        const uint8_t* signs = reinterpret_cast<const uint8_t*>(&signs_packed);
        W r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const int gidx = qs[k / 2] | ((qh << (8 - k)) & 0x300);
            const int* grid = reinterpret_cast<const int*>(iq2s_grid + gidx);
            r.grid[k] = iq_signed_nibble(grid[0], signs[k / 2]);
            r.grid[k + 1] = iq_signed_nibble(grid[1], signs[k / 2] >> 4);
        }
        r.d = __half2float(b->d);
        r.scale0 = b->scales[iqs / 2] & 15;
        r.scale1 = b->scales[iqs / 2] >> 4;
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        return iq_dot32<T_IQ2_S>(w, x_row[kby + iqs / 2]);
    }
};

template <>
struct SplitGu<T_IQ3_XXS> {
    using W = IqDot32;
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(row) + kbx;
        const int2 packed = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&packed);
        const uint32_t aux = get_int_b2(b->qs, QK_K / 16 + iqs / 2);
        W r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const uint32_t signs = unpack_ksigns(aux >> (7 * k / 2));
            const uint32_t g0 = iq3xxs_grid[qs[k]];
            const uint32_t g1 = iq3xxs_grid[qs[k + 1]];
            r.grid[k] = iq_signed_nibble((int) g0, signs);
            r.grid[k + 1] = iq_signed_nibble((int) g1, signs >> 4);
        }
        r.d = __half2float(b->d);
        r.scale0 = aux >> 28;
        r.scale1 = 0;
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        return iq_dot32<T_IQ3_XXS>(w, x_row[kby + iqs / 2]);
    }
};

template <>
struct SplitGu<T_IQ3_S> {
    using W = IqDot32;
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(row) + kbx;
        const int2 packed = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&packed);
        const int qh = b->qh[iqs / 2];
        const int signs_packed = get_int_b2(b->signs, iqs / 2);
        const uint8_t* signs = reinterpret_cast<const uint8_t*>(&signs_packed);
        W r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const int i0 = qs[k] | ((qh << (8 - k)) & 0x100);
            const int i1 = qs[k + 1] | ((qh << (7 - k)) & 0x100);
            const uint32_t g0 = iq3s_grid[i0];
            const uint32_t g1 = iq3s_grid[i1];
            r.grid[k] = iq_signed_nibble((int) g0, signs[k / 2]);
            r.grid[k + 1] = iq_signed_nibble((int) g1, signs[k / 2] >> 4);
        }
        r.d = __half2float(b->d);
        r.scale0 = 1 + 2 * ((b->scales[iqs / 4] >> ((iqs << 1) & 4)) & 15);
        r.scale1 = 0;
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        return iq_dot32<T_IQ3_S>(w, x_row[kby + iqs / 2]);
    }
};

template <>
struct SplitGu<T_IQ2_XS> {
    using W = IqDot32;
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_iq2_xs* b = reinterpret_cast<const block_iq2_xs*>(row) + kbx;
        const int2 q2_packed = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_packed);
        W r;
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const uint2 grid = reinterpret_cast<const uint2*>(iq2xs_grid)[q2[k / 2] & 0x1FF];
            const unsigned v7 = q2[k / 2] >> 9;
            const unsigned signs = v7 | ((__popc(v7) & 1u) << 7);
            r.grid[k] = iq_signed_nibble((int) grid.x, signs);
            r.grid[k + 1] = iq_signed_nibble((int) grid.y, signs >> 4);
        }
        r.d = __half2float(b->d);
        r.scale0 = b->scales[iqs / 2] & 15;
        r.scale1 = b->scales[iqs / 2] >> 4;
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        return iq_dot32<T_IQ2_XS>(w, x_row[kby + iqs / 2]);
    }
};

template <>
struct SplitGu<T_IQ1_M> {
    struct W {
        int grid0[4];
        int grid1[4];
        float delta[4];
        float d;
        int sc0, sc1;
    };
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_iq1_m* b = reinterpret_cast<const block_iq1_m*>(row) + kbx;
        const int qs_packed = get_int_b2(b->qs, iqs);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        W r;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int qhl = b->qh[2 * iqs + l / 2] >> (4 * (l & 1));
            const int grid = iq1s_grid_gpu[qs[l] | ((qhl & 0x07) << 8)];
            r.grid0[l] = (grid >> 0) & 0x0F0F0F0F;
            r.grid1[l] = (grid >> 4) & 0x0F0F0F0F;
            r.delta[l] = (qhl & 0x08) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(b->scales);
        const uint16_t scale_u16 = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        r.d = __half2float(__ushort_as_half(scale_u16));
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        r.sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        r.sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        const block_q8_1& x = x_row[kby + iqs];
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int u0 = get_int_b4(x.qs, 2 * l + 0);
            const int u1 = get_int_b4(x.qs, 2 * l + 1);
            sumi[l >> 1] = qd_dp4a(w.grid0[l], u0, sumi[l >> 1]);
            sumi[l >> 1] = qd_dp4a(w.grid1[l], u1, sumi[l >> 1]);
            int sumy = qd_dp4a(u0, 0x01010101, 0);
            sumy = qd_dp4a(u1, 0x01010101, sumy);
            sumf[l >> 1] += w.delta[l] * (float) sumy;
        }
        return (w.d * __low2float(x.ds)) * ((sumi[0] + sumf[0]) * w.sc0 + (sumi[1] + sumf[1]) * w.sc1);
    }
};

template <>
struct SplitGu<T_IQ4_XS> {
    struct W {
        int2 v[4];
        int ls;
        float d;
    };
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_iq4_xs* bq4 = reinterpret_cast<const block_iq4_xs*>(row) + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        }
        r.ls = (((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4)) - 32;
        r.d = __half2float(bq4->d);
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        const block_q8_1& x = x_row[kby + iqs / 4];
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(x.qs, j + 0);
            const int u1 = get_int_b4(x.qs, j + 4);
            sumi = qd_dp4a(w.v[j].x, u0, sumi);
            sumi = qd_dp4a(w.v[j].y, u1, sumi);
        }
        sumi *= w.ls;
        return (w.d * __low2float(x.ds)) * sumi;
    }
};

template <>
struct SplitGu<T_Q5_K> {
    struct W {
        int v0[2];
        int v1[2];
        half2 dm;
        uint8_t sc[2];
        uint8_t m[2];
    };
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_q5_K* bq5_K = reinterpret_cast<const block_q5_K*>(row) + kbx;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = reinterpret_cast<const int*>(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5_K->qh + 4 * ((iqs / 2) % 4));
        const int vl0 = ql[0];
        const int vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset;
        const int vh1 = qh[4] >> bq8_offset;

        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5_K->scales);
        const int j = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
        const uint16_t a0 = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        const uint16_t a1 = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));

        W r;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            r.v0[i] = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            r.v1[i] = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
        }
        r.dm = bq5_K->dm;
        r.sc[0] = (uint8_t) (a0 & 0xFF);
        r.sc[1] = (uint8_t) (a0 >> 8);
        r.m[0] = (uint8_t) (a1 & 0xFF);
        r.m[1] = (uint8_t) (a1 >> 8);
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        const block_q8_1* bq8_1 = x_row + kby;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            const float d8 = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            const int u0 = q8[0];
            const int u1 = q8[4];
            const int dot1 = qd_dp4a(w.v0[i], u0, qd_dp4a(w.v1[i], u1, 0));
            const int dot2 = qd_dp4a(0x01010101, u0, qd_dp4a(0x01010101, u1, 0));
            sumf_d += d8 * (dot1 * w.sc[i]);
            sumf_m += d8 * (dot2 * w.m[i]);
        }
        const float2 dm5f = __half22float2(w.dm);
        return dm5f.x * sumf_d - dm5f.y * sumf_m;
    }
};

template <>
struct SplitGu<T_Q6_K> {
    struct W {
        int vi[2];
        int sc[2];
        float d;
    };
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_q6_K* bq6_K = reinterpret_cast<const block_q6_K*>(row) + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_b2(bq6_K->ql, iqs);
        const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6_K->scales + scale_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#if FNX_HIP
            r.vi[i] = (int) (((uint32_t) (vil | vih) + 0x60606060u) ^ 0x80808080u);
#else
            r.vi[i] = qd_vsubss4((vil | vih), 0x20202020);
#endif
        }
        r.d = __half2float(bq6_K->d);
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        const block_q8_1* bq8_1 = x_row + kby;
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        const int q8_word = iqs % QI8_1;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const block_q8_1* bx = bq8_1 + bq8_offset + 2 * i;
            const int u = get_int_b4(bx->qs, q8_word);
            const float d8 = __low2float(bx->ds);
            sumf += d8 * (qd_dp4a(w.vi[i], u, 0) * w.sc[i]);
        }
        return w.d * sumf;
    }
};

template <>
struct SplitGu<T_Q8_0> {
    struct W {
        int v[2];
        float d;
    };
    __device__ __forceinline__ static W load(const char* row, int kbx, int iqs) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(row) + kbx;
        W r;
        r.v[0] = get_int_b2(b->qs, iqs + 0);
        r.v[1] = get_int_b2(b->qs, iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ __forceinline__ static float dot(const W& w, const block_q8_1* x_row, int kby, int iqs) {
        const block_q8_1& x = x_row[kby];
        int sumi = 0;
        sumi = qd_dp4a(w.v[0], get_int_b4(x.qs, iqs + 0), sumi);
        sumi = qd_dp4a(w.v[1], get_int_b4(x.qs, iqs + 1), sumi);
        return (w.d * __half2float(__low2half(x.ds))) * ((float) sumi);
    }
};

// Direct g_moe_hq SwiGLU + q8_1 epilogue shared by k_moe_gu_exp8 and k_moe_gu_exp8_q4k.
template <int NT_MAX>
__device__ __forceinline__ void exp8_swiglu_epilogue(const float (&res)[NT_MAX][64], int warp, int lane, int cn,
                                                     int bx, const Job& jb, int c0, block_q8_1* hq_dst) {
    if (warp >= cn) return;
    const float gg = res[warp][lane];
    const float uu = res[warp][32 + lane];
    const float xi = silu_(gg) * uu;
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    const int pair = jb.out[c0 + warp];
    block_q8_1& h = hq_dst[(size_t) pair * DN_MAXB + bx];
    h.qs[lane] = (d == 0.0f || !isfinite(d) || !isfinite(xi)) ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
}

template <GgmlType TA, int NT_MAX, bool COPY = false, bool GU_COPY = false>
__global__ void __launch_bounds__(256) k_moe_gu_exp8(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
    const block_q8_1* __restrict__ y, CacheDownCopy copy = {}, CacheGateUpCopy cache = {},
    block_q8_1* __restrict__ hq_out = nullptr) {
    static_assert(TA != T_Q4_K, "Q4_K uses k_moe_gu_exp8_q4k");
    static_assert(NT_MAX == 1 || NT_MAX == 4, "chunk limit");
    static_assert(!COPY || exp8_is_iq4<TA>(), "CacheDownCopy requires IQ4 reuse type");
    static_assert(!GU_COPY || exp8_is_iq4<TA>(), "CacheGateUpCopy requires IQ4 reuse type");

    const int ffs = w.nrows / 2, nxb = ffs / 32;
    int bx = blockIdx.x, ji = blockIdx.y;
    if constexpr (COPY) {
        if ((int) blockIdx.x < copy.blocks) {
            copy_down_experts(copy);
            return;
        }
        const int block = blockIdx.x - copy.blocks;
        bx = block % nxb;
        ji = block / nxb;
    }
    if (ji >= *njobs) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ Job jb;
    __shared__ bool missing;
    __shared__ float res[NT_MAX][64];
    __shared__ Exp8StageSlot<GU_COPY, TA> staged;

    if (tid == 0) {
        jb = jobs[ji];
        if constexpr (GU_COPY) {
            missing = false;
            const int g = cache.layer * NEXP + jb.w;
            if (cache.miss_bits) missing = (cache.miss_bits[jb.w / 32] >> (jb.w % 32)) & 1u;
            else for (int i = 0, n = cache.list[0]; i < n; ++i)
                if (cache.list[1 + i] == g) { missing = true; break; }
        }
    }
    __syncthreads();

    constexpr int qk = qtraits<TA>::qk, vdr = vdr_of<TA>(), ipb = qtraits<TA>::qi / vdr;
    static_assert(32 % ipb == 0, "EXP8 requires warp-divisible IQ/K sub-blocks");
    const int bpr = w.ncols / qk, xb = w.ncols / QK8_1, r0 = bx * 32;
    const uint32_t row_a = (uint32_t) w.row_a;
    const int iqs = vdr * (lane % ipb), kb0 = lane / ipb;
    const char* exp_base = moe_expert(w, jb.w);
    block_q8_1* hq_dst = moe_hq_resolve(hq_out);

    if constexpr (!GU_COPY && !COPY && NT_MAX > 1) {
        if (jb.n == 1) {
            const block_q8_1* x_row = y + (size_t) jb.y[0] * xb;
#pragma unroll 1
            for (int p = 0; p < 8; ++p) {
                const int local_row = p * 8 + warp;
                const int global_row = (local_row < 32 ? 0 : ffs) + r0 + (local_row & 31);
                const char* wr = exp_base + (size_t) ((uint32_t) global_row * row_a);
                float acc = 0.f;
#pragma unroll 8
                for (int kbx = kb0; kbx < bpr; kbx += 32 / ipb) {
                    const auto rw = SplitGu<TA>::load(wr, kbx, iqs);
                    acc += SplitGu<TA>::dot(rw, x_row, kbx * (qk / QK8_1), iqs);
                }
                const float s = wsum(acc);
                if (lane == 0) res[0][local_row] = s;
            }
            __syncthreads();
            exp8_swiglu_epilogue<NT_MAX>(res, warp, lane, 1, bx, jb, 0, hq_dst);
            return;
        }
    }

#pragma unroll 1
    for (int c0 = 0; c0 < jb.n; c0 += NT_MAX) {
        const int cn = min(NT_MAX, jb.n - c0);
        if constexpr (GU_COPY) {
            // 8 passes of 8 contiguous rows so missing cache rows fit in 5.2-8.6 KiB LDS.
#pragma unroll 1
            for (int p = 0; p < 8; ++p) {
                const int local_row = p * 8 + warp;
                const int global_row = (local_row < 32 ? 0 : ffs) + r0 + (local_row & 31);
                const char* wr = exp_base + (size_t) ((uint32_t) global_row * row_a);
                if (c0 == 0 && missing) {
                    const int row0 = (p < 4 ? 0 : ffs) + r0 + (p & 3) * 8;
                    const size_t offset = (size_t) ((uint32_t) row0 * row_a);
                    const size_t bytes = (size_t) min(8, w.nrows - row0) * w.row_a;
                    const int g = cache.layer * NEXP + jb.w;
                    const char* src = cache.host[g] + offset;
                    char* dst = const_cast<char*>(exp_base) + offset;
                    for (size_t i = tid; i < bytes / 16; i += 256) {
                        const uint4 chunk = reinterpret_cast<const uint4*>(src)[i];
                        reinterpret_cast<uint4*>(staged.data)[i] = chunk;
                        reinterpret_cast<uint4*>(dst)[i] = chunk;
                    }
                    for (size_t i = bytes / 16 * 16 + tid; i < bytes; i += 256)
                        dst[i] = staged.data[i] = src[i];
                    __syncthreads();
                    wr = reinterpret_cast<const char*>(staged.data) + warp * row_a;
                }
                float acc[NT_MAX] = {};
#pragma unroll 8
                for (int kbx = kb0; kbx < bpr; kbx += 32 / ipb) {
                    const auto rw = SplitGu<TA>::load(wr, kbx, iqs);
                    const int kby = kbx * (qk / QK8_1);
#pragma unroll
                    for (int j = 0; j < NT_MAX; ++j) {
                        if (j >= cn) break;
                        const block_q8_1* x_row = y + (size_t) jb.y[c0 + j] * xb;
                        acc[j] += SplitGu<TA>::dot(rw, x_row, kby, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT_MAX; ++j) {
                    if (j >= cn) break;
                    const float s = wsum(acc[j]);
                    if (lane == 0) res[j][local_row] = s;
                }
                if (c0 == 0 && missing) __syncthreads();
            }
        } else if constexpr (NT_MAX == 1) {
            // 1 row/warp with rolled pass loop keeps VGPRs low and I-cache compact on NT=1.
#pragma unroll 1
            for (int p = 0; p < 8; ++p) {
                const int local_row = p * 8 + warp;
                const int global_row = (local_row < 32 ? 0 : ffs) + r0 + (local_row & 31);
                const char* wr = exp_base + (size_t) ((uint32_t) global_row * row_a);
                float acc = 0.f;
                const block_q8_1* x_row = y + (size_t) jb.y[c0] * xb;
#pragma unroll 8
                for (int kbx = kb0; kbx < bpr; kbx += 32 / ipb) {
                    const auto rw = SplitGu<TA>::load(wr, kbx, iqs);
                    acc += SplitGu<TA>::dot(rw, x_row, kbx * (qk / QK8_1), iqs);
                }
                const float s = wsum(acc);
                if (lane == 0) res[0][local_row] = s;
            }
        } else {
            // 8 passes of 8 rows (1 row/warp, rolled) keep I-cache < 32 KiB and VGPR occupancy high.
#pragma unroll 1
            for (int p = 0; p < 8; ++p) {
                const int local_row = p * 8 + warp;
                const int global_row = (local_row < 32 ? 0 : ffs) + r0 + (local_row & 31);
                const char* wr = exp_base + (size_t) ((uint32_t) global_row * row_a);
                float acc[NT_MAX] = {};
#pragma unroll 8
                for (int kbx = kb0; kbx < bpr; kbx += 32 / ipb) {
                    const auto rw = SplitGu<TA>::load(wr, kbx, iqs);
                    const int kby = kbx * (qk / QK8_1);
#pragma unroll
                    for (int j = 0; j < NT_MAX; ++j) {
                        if (j >= cn) break;
                        const block_q8_1* x_row = y + (size_t) jb.y[c0 + j] * xb;
                        acc[j] += SplitGu<TA>::dot(rw, x_row, kby, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT_MAX; ++j) {
                    if (j >= cn) break;
                    const float s = wsum(acc[j]);
                    if (lane == 0) res[j][local_row] = s;
                }
            }
        }
        __syncthreads();
        exp8_swiglu_epilogue<NT_MAX>(res, warp, lane, cn, bx, jb, c0, hq_dst);
        if constexpr (GU_COPY) {
            if (c0 == 0 && missing) __threadfence();
        }
        if (c0 + NT_MAX < jb.n) __syncthreads();
    }
}

#if FNX_KPART == 2 || FNX_KPART == 99
// Q4_K uses Q4K_LPR=8 lanes/row (16-byte uint4 loads and 64-value super-groups) so gate|up sums match k_moe_gu_q4k bit-for-bit.
template <int NT_MAX, bool FAST_SUM = false>
__global__ void __launch_bounds__(Q4K_THREADS) k_moe_gu_exp8_q4k(
    MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
    const block_q8_1* __restrict__ y, block_q8_1* __restrict__ hq_out = nullptr) {
    static_assert(NT_MAX == 1 || NT_MAX == 4, "chunk limit");
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row_in_blk = tid / Q4K_LPR, lane8 = tid % Q4K_LPR;
    __shared__ Job jb;
    __shared__ float res[NT_MAX][64];
    if (tid == 0) jb = jobs[ji];
    __syncthreads();

    const int bx = blockIdx.x, ffs = w.nrows / 2, r0 = bx * 32, xb = w.ncols / QK8_1;
    const char* exp_base = moe_expert(w, jb.w);
    const char* wg = exp_base + (size_t) (r0 + row_in_blk) * w.row_a;
    const char* wu = exp_base + (size_t) (ffs + r0 + row_in_blk) * w.row_a;
    block_q8_1* hq_dst = moe_hq_resolve(hq_out);

    if constexpr (NT_MAX > 1) {
        if (jb.n == 1) {
            {
                float tg[1] = {};
                q4k_row<1, FAST_SUM>(wg, lane8, 1, y, jb.y, xb, tg);
                float v = tg[0];
#pragma unroll
                for (int o = Q4K_LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane8 == 0) res[0][row_in_blk] = v;
            }
            asm volatile("" ::: "memory");
            {
                float tu[1] = {};
                q4k_row<1, FAST_SUM>(wu, lane8, 1, y, jb.y, xb, tu);
                float v = tu[0];
#pragma unroll
                for (int o = Q4K_LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane8 == 0) res[0][32 + row_in_blk] = v;
            }
            __syncthreads();
            exp8_swiglu_epilogue<NT_MAX>(res, warp, lane, 1, bx, jb, 0, hq_dst);
            return;
        }
    }

#pragma unroll 1
    for (int c0 = 0; c0 < jb.n; c0 += NT_MAX) {
        const int cn = min(NT_MAX, jb.n - c0);
        const int* y_idx = jb.y + c0;
        {
            float tg[NT_MAX] = {};
            q4k_row<NT_MAX, FAST_SUM>(wg, lane8, cn, y, y_idx, xb, tg);
#pragma unroll
            for (int j = 0; j < NT_MAX; ++j) {
                if (j >= cn) break;
                float v = tg[j];
#pragma unroll
                for (int o = Q4K_LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane8 == 0) res[j][row_in_blk] = v;
            }
        }
        asm volatile("" ::: "memory");
        {
            float tu[NT_MAX] = {};
            q4k_row<NT_MAX, FAST_SUM>(wu, lane8, cn, y, y_idx, xb, tu);
#pragma unroll
            for (int j = 0; j < NT_MAX; ++j) {
                if (j >= cn) break;
                float v = tu[j];
#pragma unroll
                for (int o = Q4K_LPR / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane8 == 0) res[j][32 + row_in_blk] = v;
            }
        }
        __syncthreads();
        exp8_swiglu_epilogue<NT_MAX>(res, warp, lane, cn, bx, jb, c0, hq_dst);
        if (c0 + NT_MAX < jb.n) __syncthreads();
    }
}
#endif

template <GgmlType TA, int NT_MAX>
void moe_exp8_launch_iq(const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* x,
                        cudaStream_t s, const CacheDownCopy* copy,
                        const CacheGateUpCopy* gu_copy, block_q8_1* hq_out) {
    const int nxb = (w.nrows / 2) / 32;
    const dim3 grid(nxb, njobs_max);
    const dim3 fused_grid(nxb * njobs_max + (copy ? copy->blocks : 0));
    const CacheDownCopy empty_dn{};
    const CacheGateUpCopy empty_gu{};
    if (gu_copy && copy) k_moe_gu_exp8<TA, NT_MAX, true, true><<<fused_grid, 256, 0, s>>>(w, jobs, njobs, x, *copy, *gu_copy, hq_out);
    else if (gu_copy)    k_moe_gu_exp8<TA, NT_MAX, false, true><<<grid, 256, 0, s>>>(w, jobs, njobs, x, empty_dn, *gu_copy, hq_out);
    else if (copy)       k_moe_gu_exp8<TA, NT_MAX, true, false><<<fused_grid, 256, 0, s>>>(w, jobs, njobs, x, *copy, empty_gu, hq_out);
    else                 k_moe_gu_exp8<TA, NT_MAX, false, false><<<grid, 256, 0, s>>>(w, jobs, njobs, x, empty_dn, empty_gu, hq_out);
}

template <GgmlType TA>
void moe_exp8_launch_typed(const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* x,
                           cudaStream_t s, int T, const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy) {
    if (w.row_a != (size_t) N / qtraits<TA>::qk * qtraits<TA>::bs)
        throw std::runtime_error("moe_gate_up (exp8): invalid row stride");
    const int nxb = (w.nrows / 2) / 32;
    const int nt = (T == 1) ? 1 : 4;
    block_q8_1* hq_out = moe_hq_ptr();
    if constexpr (TA == T_Q4_K) {
#if FNX_KPART == 2 || FNX_KPART == 99
        static const bool fast_sum = env_flag("FNX_Q4K_FAST_SUM");
        const dim3 grid(nxb, njobs_max);
        if (fast_sum) {
            if (nt == 1) k_moe_gu_exp8_q4k<1, true><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, x, hq_out);
            else         k_moe_gu_exp8_q4k<4, true><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, x, hq_out);
        } else {
            if (nt == 1) k_moe_gu_exp8_q4k<1, false><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, x, hq_out);
            else         k_moe_gu_exp8_q4k<4, false><<<grid, Q4K_THREADS, 0, s>>>(w, jobs, njobs, x, hq_out);
        }
#endif
    } else if constexpr (exp8_is_iq4<TA>()) {
        if (nt == 1) moe_exp8_launch_iq<TA, 1>(w, jobs, njobs, njobs_max, x, s, copy, gu_copy, hq_out);
        else         moe_exp8_launch_iq<TA, 4>(w, jobs, njobs, njobs_max, x, s, copy, gu_copy, hq_out);
    } else {
        const dim3 grid(nxb, njobs_max);
        if (nt == 1) k_moe_gu_exp8<TA, 1><<<grid, 256, 0, s>>>(w, jobs, njobs, x, {}, {}, hq_out);
        else         k_moe_gu_exp8<TA, 4><<<grid, 256, 0, s>>>(w, jobs, njobs, x, {}, {}, hq_out);
    }
}

inline void moe_exp8_validate(uint32_t type, const MoeW& w, int njobs_max, int T,
                              const CacheDownCopy* copy, const CacheGateUpCopy* gu_copy) {
    if (!moe_gu_can_exp8_type(type))
        throw std::runtime_error("moe_gate_up (exp8): unsupported weight type " + std::to_string(type));
    if (w.ncols != N || (w.nrows % 64) != 0 || (w.nrows / 2) / 32 > DN_MAXB ||
        (size_t) w.nrows * w.row_a > UINT32_MAX)
        throw std::runtime_error("moe_gate_up (exp8): invalid matrix shape");
    if (T < 1 || T > MAXT || njobs_max < 1 || njobs_max > MAXT * TOPK)
        throw std::runtime_error("moe_gate_up (exp8): window or job bound out of range");
    const bool is_iq = type == T_IQ2_XXS || type == T_IQ2_S || type == T_IQ3_XXS || type == T_IQ3_S;
    if ((copy || gu_copy) && !is_iq)
        throw std::runtime_error("moe_gate_up (exp8): cache copy requires IQ2/IQ3 weight type");
    if (copy && (copy->blocks < 1 || copy->blocks > 256 || !copy->host || !copy->slots || !copy->list ||
                 !copy->pool || !copy->bytes || copy->bytes % 16 || copy->offset % 16 || copy->slot_bytes % 16 ||
                 copy->offset > copy->slot_bytes || copy->bytes > copy->slot_bytes - copy->offset))
        throw std::runtime_error("invalid EXP8 IQ down copy descriptor");
    if (gu_copy && (!gu_copy->host || (!gu_copy->list && !gu_copy->miss_bits) || !copy ||
                    gu_copy->list != copy->list ||
                    gu_copy->layer < 0 || gu_copy->layer >= NL || !w.ep))
        throw std::runtime_error("invalid EXP8 IQ gate/up copy descriptor");
}

#if FNX_KPART == 99
void moe_exp8_dispatch(uint32_t type, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max,
                       const block_q8_1* x, cudaStream_t s, int T, const CacheDownCopy* copy = nullptr,
                       const CacheGateUpCopy* gu_copy = nullptr) {
    moe_exp8_validate(type, w, njobs_max, T, copy, gu_copy);
    switch (type) {
        case T_IQ2_XXS: moe_exp8_launch_typed<T_IQ2_XXS>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_IQ2_XS:  moe_exp8_launch_typed<T_IQ2_XS>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_IQ1_M:   moe_exp8_launch_typed<T_IQ1_M>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_IQ2_S:   moe_exp8_launch_typed<T_IQ2_S>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_IQ3_XXS: moe_exp8_launch_typed<T_IQ3_XXS>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_IQ3_S:   moe_exp8_launch_typed<T_IQ3_S>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_IQ4_XS:  moe_exp8_launch_typed<T_IQ4_XS>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_Q4_K:    moe_exp8_launch_typed<T_Q4_K>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_Q5_K:    moe_exp8_launch_typed<T_Q5_K>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_Q6_K:    moe_exp8_launch_typed<T_Q6_K>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        case T_Q8_0:    moe_exp8_launch_typed<T_Q8_0>(w, jobs, njobs, njobs_max, x, s, T, copy, gu_copy); break;
        default: throw std::runtime_error("moe_gate_up (exp8): unhandled weight type");
    }
}
#endif
