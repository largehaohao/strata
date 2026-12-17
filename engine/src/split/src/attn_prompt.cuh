// Attention over a prompt chunk (included by kernels.cu after the decode attention): one block per (row, KV head)
// walks the row's attended positions on this card, APC at a time, for the KV head's ATT_QPK query heads (rows of a
// 16-row tile) on the tensor cores: S = q k^T and O += p v as f16 x f16 with f32 accumulation, q and p rounded to f16
// as llama.cpp's CUDA attention takes them. Online softmax per head.
// The partial (acc, max, sum) of every head goes to part[owner card][row][head of ATT_OWN][HD + 2]; the merge across cards
// (k_pf_attn_merge, after the exchange) applies the gate.
namespace {

constexpr int APC = 32;                  // positions per tile
constexpr int AP_NPT = APC / 16;         // their 16-position tiles
constexpr int AP_THREADS = 256;
constexpr int AP_LD = HD + 8;            // halves per Q / K / V row in shared memory (a multiple of 8, for wmma)
constexpr int AP_LDF = HD + 4;           // floats per row of the f32 staging tile
constexpr int AP_PLD = APC + 8;          // halves per P row
constexpr int AP_W = HD + 2;             // floats per partial: acc, max, sum
constexpr size_t AP_SMEM = sizeof(__half) * (16 * AP_LD + APC * AP_LD + 16 * AP_PLD) + sizeof(float) * (16 * AP_LDF + 3 * 16);
static_assert(ATT_QPK <= 16, "a KV head's query heads in one 16-row tile");
static_assert(AP_THREADS / 32 * 2 * 16 == HD, "eight warps of two 16-column O tiles");
static_assert(AP_THREADS / 32 * APC <= AP_LDF && APC % 16 == 0, "the S partials of a tile side by side in st");

__global__ void __launch_bounds__(AP_THREADS) k_pf_attn(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                        const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                        const int* __restrict__ cells, const int* __restrict__ n_cells, int card,
                                                        int C, int r0, float* __restrict__ part) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char ap_smem[];
    __half* qh = reinterpret_cast<__half*>(ap_smem);           // [16][AP_LD]
    __half* kv = qh + 16 * AP_LD;                               // [APC][AP_LD]: K, then V
    __half* ph = kv + APC * AP_LD;                              // [16][AP_PLD]
    float* st = reinterpret_cast<float*>(ph + 16 * AP_PLD);     // [16][AP_LDF]: S partials, then the P V tile
    float* sm = st + 16 * AP_LDF;                               // [16]: running max
    float* sz = sm + 16;                                        // [16]: running sum
    float* ssc = sz + 16;                                       // [16]: this tile's rescale
    const int t = r0 + blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : kv_owned(*pos0p + t, card);
    // q rows (heads kvh * QPK + j) as f16; rows past QPK are zero
    for (int e = tid; e < 16 * HD; e += AP_THREADS) {
        const int r = e / HD, d = e % HD;
        const float x = r < ATT_QPK ? qg[((size_t) t * NQH + kvh * ATT_QPK + r) * 2 * HD + d] : 0.f;
        qh[r * AP_LD + d] = __float2half_rn(x);
    }
    if (tid < 16) {
        sm[tid] = -INFINITY;
        sz[tid] = 0.f;
    }
    // this thread's O elements: row orow, columns ocol + 16 j
    const int orow = tid / 16, ocol = tid % 16;
    float o[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j] = 0.f;
    const float scale = rsqrtf((float) HD);
    // a tile's K or V rows, 8 halves a load, gathered into registers ahead of their use: V during S and the softmax,
    // the next tile's K during P V (each a load of the position's index, then of the row)
    constexpr int AP_GL = APC * HD / 8 / AP_THREADS;
    static_assert(APC * HD / 8 % AP_THREADS == 0, "a tile's loads spread evenly");
    auto gather = [&](const __half* base, int c, int nr, uint4 (&r)[AP_GL]) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int e = tid + i * AP_THREADS, pp = e / (HD / 8), d8 = e % (HD / 8);
            r[i] = make_uint4(0, 0, 0, 0);
            if (pp < nr) {
                const int pos = list ? list[c + pp] : c + pp;
                if (g.q8) {   // 8 int8 values and their group's scale, as 8 halves
                    const size_t at = kvq_row(g, pos) + (size_t) kvh * HD + d8 * 8;
                    const uint2 q = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(base) + at);
                    const float d = __half2float(base[kvq_scale(g, pos) + ((size_t) kvh * HD + d8 * 8) / KV8_GROUP]);
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
                    __align__(16) __half h[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(qb[k] * d);
                    r[i] = *reinterpret_cast<const uint4*>(h);
                } else {
                    r[i] = *reinterpret_cast<const uint4*>(base + kvp_row(g, pos) + (size_t) kvh * HD + d8 * 8);
                }
            }
        }
    };
    auto place = [&](const uint4 (&r)[AP_GL]) {
#pragma unroll
        for (int i = 0; i < AP_GL; ++i) {
            const int e = tid + i * AP_THREADS, pp = e / (HD / 8), d8 = e % (HD / 8);
            *reinterpret_cast<uint4*>(kv + pp * AP_LD + d8 * 8) = r[i];
        }
    };
    uint4 kr[AP_GL], vr[AP_GL];
    if (ctx > 0) gather(kc, 0, min(APC, ctx), kr);
    for (int c0 = 0; c0 < ctx; c0 += APC) {
        const int np = min(APC, ctx - c0);
        __syncthreads();   // the last tile's V and P reads are done
        place(kr);
        gather(vc, c0, np, vr);
        __syncthreads();
        // S partials: warp w takes dimensions [32 w, 32 w + 32) (two k-steps) for each 16-position tile
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[AP_NPT];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) wmma::load_matrix_sync(fa[ks], qh + warp * 32 + ks * 16, AP_LD);
#pragma unroll
            for (int pt = 0; pt < AP_NPT; ++pt) {
                wmma::fill_fragment(fs[pt], 0.f);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    wmma::load_matrix_sync(fb, kv + pt * 16 * AP_LD + warp * 32 + ks * 16, AP_LD);
                    wmma::mma_sync(fs[pt], fa[ks], fb, fs[pt]);
                }
                // the eight warps' partials side by side in st: warp w at columns [APC w, APC w + APC)
                wmma::store_matrix_sync(st + warp * APC + pt * 16, fs[pt], AP_LDF, wmma::mem_row_major);
            }
        }
        __syncthreads();
        // the scores: thread (row r, positions c + 16 u) sums the eight partials; the row's online-softmax step (16
        // lanes a row)
        {
            const int r = tid / 16, c = tid % 16;
            float sv[AP_NPT], mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < AP_NPT; ++u) {
                float sacc = 0.f;
#pragma unroll
                for (int w = 0; w < AP_THREADS / 32; ++w) sacc += st[r * AP_LDF + w * APC + u * 16 + c];
                sv[u] = c + 16 * u < np ? sacc * scale : -INFINITY;
                mx = fmaxf(mx, sv[u]);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            const float mo = sm[r], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int u = 0; u < AP_NPT; ++u) {
                const float p = sv[u] == -INFINITY ? 0.f : __expf(sv[u] - mn);
                ps += p;
                ph[r * AP_PLD + u * 16 + c] = __float2half_rn(p);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off, 16);
            __syncwarp();
            if (c == 0) {
                const float sc = mo == -INFINITY ? 0.f : __expf(mo - mn);
                ssc[r] = sc;
                sz[r] = sz[r] * sc + ps;
                sm[r] = mn;
            }
        }
        // V rows of the tile into the K buffer (its S reads are done: the barrier orders them)
        __syncthreads();
        place(vr);
        __syncthreads();
        if (c0 + APC < ctx) gather(kc, c0 + APC, min(APC, ctx - c0 - APC), kr);
        // P V: warp w takes O columns [32 w, 32 w + 32) (two 16-column tiles), the tile's positions in k-steps of 16
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp[AP_NPT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
#pragma unroll
            for (int ks = 0; ks < AP_NPT; ++ks) wmma::load_matrix_sync(fp[ks], ph + ks * 16, AP_PLD);
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                const int d0 = warp * 32 + ct * 16;
                wmma::fill_fragment(fo, 0.f);
#pragma unroll
                for (int ks = 0; ks < AP_NPT; ++ks) {
                    wmma::load_matrix_sync(fv, kv + ks * 16 * AP_LD + d0, AP_LD);
                    wmma::mma_sync(fo, fp[ks], fv, fo);
                }
                wmma::store_matrix_sync(st + d0, fo, AP_LDF, wmma::mem_row_major);
            }
        }
        __syncthreads();
        const float sc = ssc[orow];
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = fmaf(o[j], sc, st[orow * AP_LDF + ocol + 16 * j]);
    }
    __syncthreads();
    if (orow < ATT_QPK) {
        const int h = kvh * ATT_QPK + orow, k = h / ATT_OWN, hl = h % ATT_OWN;
        float* dst = part + (((size_t) k * C + t) * ATT_OWN + hl) * AP_W;
#pragma unroll
        for (int j = 0; j < 16; ++j) dst[ocol + 16 * j] = o[j];
        if (ocol == 0) {
            dst[HD] = sm[orow];
            dst[HD + 1] = sz[orow];
        }
    }
}

// this card's heads: its own partial and the others' (from card g + 1 in slot 0, g + 2 in slot 1, ...), merged; the gate
__global__ void __launch_bounds__(HD) k_pf_attn_merge(const float* __restrict__ own, const float* __restrict__ recv,
                                                      const float* __restrict__ qg, float* __restrict__ out, int C, int card) {
    const int t = blockIdx.x, hl = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t) t * ATT_OWN + hl) * AP_W;
    float m = own[at + HD], z = own[at + HD + 1], a = own[at + i];
#pragma unroll
    for (int k = 0; k < NCARD - 1; ++k) {
        const float* src = recv + (size_t) k * C * ATT_OWN * AP_W + at;
        att_merge(m, z, a, src[HD], src[HD + 1], src[i]);
    }
    const int hg = card * ATT_OWN + hl;
    out[((size_t) t * ATT_OWN + hl) * HD + i] = a / z * sigm(qg[((size_t) t * NQH + hg) * 2 * HD + HD + i]);
}

constexpr int D8_APC = 16;
constexpr int D8_ROWS = (ATT_QPK <= 8) ? 8 : 4;
constexpr int D8_RPT  = (ATT_QPK <= 8) ? 2 : 1;
constexpr int D8_TILES = D8_ROWS / D8_RPT;
constexpr int D8_QROWS = D8_TILES * 16;
constexpr int D8_PLD = D8_APC + 8;
constexpr size_t AP_D8_SMEM = sizeof(__half) * (D8_QROWS * AP_LD + D8_APC * AP_LD + D8_QROWS * D8_PLD) +
                              sizeof(float) * (16 * AP_LDF + 3 * D8_QROWS);
static_assert(AP_D8_SMEM <= 65536, "k_pf_attn_dense8 LDS must fit in 64 KiB");

template <bool HEAD_SPLIT>
__global__ void __launch_bounds__(AP_THREADS) k_pf_attn_dense8(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                               const __half* __restrict__ vc, KvPages g, const int* __restrict__ pos0p,
                                                               const int* __restrict__ cells, const int* __restrict__ n_cells, int card,
                                                               int C, int r0, int T, float* __restrict__ part) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char d8_smem[];
    __half* qh  = reinterpret_cast<__half*>(d8_smem);
    __half* kv  = qh + D8_QROWS * AP_LD;
    __half* ph  = kv + D8_APC * AP_LD;
    float* st   = reinterpret_cast<float*>(ph + D8_QROWS * D8_PLD);
    float* sm   = st + 16 * AP_LDF;
    float* sz   = sm + D8_QROWS;
    float* ssc  = sz + D8_QROWS;

    const int qbase = r0 + (int) blockIdx.x * D8_ROWS;
    const int qcnt  = min(D8_ROWS, r0 + T - qbase);
    if (qcnt <= 0) return;

    const int kvh_y = (int) blockIdx.y;
    const int kv_card_id = HEAD_SPLIT ? kvh_y : card;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int pos0 = *pos0p;
    const int* cells_loc = cells ? (HEAD_SPLIT ? (cells + (size_t) kvh_y * C * QSA_MAXSEL) : cells) : nullptr;
    const int* n_cells_loc = n_cells ? (HEAD_SPLIT ? (n_cells + (size_t) kvh_y * C) : n_cells) : nullptr;

    bool any_sparse = false;
    for (int qi = 0; qi < qcnt; ++qi) {
        if (cells_loc && n_cells_loc[qbase + qi] >= 0) { any_sparse = true; break; }
    }

    const int orow = tid / 16, ocol = tid % 16;
    const float scale = rsqrtf((float) HD);
    constexpr int D8_GL = D8_APC * HD / 8 / AP_THREADS;
    static_assert(D8_APC * HD / 8 % AP_THREADS == 0, "dense8 loads divide evenly");

    auto gather_tile = [&](const __half* base, const int* list, int c, int nr, uint4 (&r)[D8_GL]) {
#pragma unroll
        for (int i = 0; i < D8_GL; ++i) {
            const int e = tid + i * AP_THREADS, pp = e / (HD / 8), d8 = e % (HD / 8);
            r[i] = make_uint4(0, 0, 0, 0);
            if (pp < nr) {
                const int pos = list ? list[c + pp] : c + pp;
                if (g.q8) {
                    const size_t at = kvq_row(g, pos) + (size_t) kvh_y * HD + d8 * 8;
                    const uint2 q = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(base) + at);
                    const float d = __half2float(base[kvq_scale(g, pos) + ((size_t) kvh_y * HD + d8 * 8) / KV8_GROUP]);
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
                    __align__(16) __half h[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(qb[k] * d);
                    r[i] = *reinterpret_cast<const uint4*>(h);
                } else {
                    r[i] = *reinterpret_cast<const uint4*>(base + kvp_row(g, pos) + (size_t) kvh_y * HD + d8 * 8);
                }
            }
        }
    };
    auto place_tile = [&](const uint4 (&r)[D8_GL]) {
#pragma unroll
        for (int i = 0; i < D8_GL; ++i) {
            const int e = tid + i * AP_THREADS, pp = e / (HD / 8), d8 = e % (HD / 8);
            *reinterpret_cast<uint4*>(kv + pp * AP_LD + d8 * 8) = r[i];
        }
    };

    if (any_sparse) {
        for (int qi = 0; qi < qcnt; ++qi) {
            const int t = qbase + qi;
            const int* list = (cells_loc && n_cells_loc[t] >= 0) ? (cells_loc + (size_t) t * QSA_MAXSEL) : nullptr;
            const int ctx = list ? n_cells_loc[t] : kv_owned(pos0 + t, kv_card_id);
            for (int e = tid; e < 16 * HD; e += AP_THREADS) {
                const int r = e / HD, d = e % HD;
                float x = 0.f;
                if (r < ATT_QPK) {
                    x = HEAD_SPLIT ? qg[((size_t) t * ATT_OWN + r) * 2 * HD + d]
                                   : qg[((size_t) t * NQH + kvh_y * ATT_QPK + r) * 2 * HD + d];
                }
                qh[r * AP_LD + d] = __float2half_rn(x);
            }
            if (tid < 16) { sm[tid] = -INFINITY; sz[tid] = 0.f; }
            float o1[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) o1[j] = 0.f;
            uint4 kr[D8_GL], vr[D8_GL];
            if (ctx > 0) gather_tile(kc, list, 0, min(D8_APC, ctx), kr);
            for (int c0 = 0; c0 < ctx; c0 += D8_APC) {
                const int np = min(D8_APC, ctx - c0);
                __syncthreads();
                place_tile(kr);
                gather_tile(vc, list, c0, np, vr);
                __syncthreads();
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
                    wmma::fill_fragment(fs, 0.f);
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        wmma::load_matrix_sync(fa[ks], qh + warp * 32 + ks * 16, AP_LD);
                        wmma::load_matrix_sync(fb, kv + warp * 32 + ks * 16, AP_LD);
                        wmma::mma_sync(fs, fa[ks], fb, fs);
                    }
                    wmma::store_matrix_sync(st + warp * D8_APC, fs, AP_LDF, wmma::mem_row_major);
                }
                __syncthreads();
                {
                    const int r = tid / 16, c = tid % 16;
                    float sacc = 0.f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) sacc += st[r * AP_LDF + w * D8_APC + c];
                    const float sv = (c < np) ? (sacc * scale) : -INFINITY;
                    float mx = sv;
#pragma unroll
                    for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
                    const float mo = sm[r], mn = fmaxf(mo, mx);
                    const float p = (sv == -INFINITY) ? 0.f : __expf(sv - mn);
                    ph[r * D8_PLD + c] = __float2half_rn(p);
                    float ps = p;
#pragma unroll
                    for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off, 16);
                    if (c == 0) {
                        const float sc = (mo == -INFINITY) ? 0.f : __expf(mo - mn);
                        ssc[r] = sc;
                        sz[r] = sz[r] * sc + ps;
                        sm[r] = mn;
                    }
                }
                __syncthreads();
                place_tile(vr);
                __syncthreads();
                if (c0 + D8_APC < ctx) gather_tile(kc, list, c0 + D8_APC, min(D8_APC, ctx - c0 - D8_APC), kr);
                {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
                    wmma::load_matrix_sync(fp, ph, D8_PLD);
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
                        const int d0 = warp * 32 + ct * 16;
                        wmma::fill_fragment(fo, 0.f);
                        wmma::load_matrix_sync(fv, kv + d0, AP_LD);
                        wmma::mma_sync(fo, fp, fv, fo);
                        wmma::store_matrix_sync(st + d0, fo, AP_LDF, wmma::mem_row_major);
                    }
                }
                __syncthreads();
                const float sc = ssc[orow];
#pragma unroll
                for (int j = 0; j < 16; ++j) o1[j] = fmaf(o1[j], sc, st[orow * AP_LDF + ocol + 16 * j]);
            }
            __syncthreads();
            if (orow < ATT_QPK) {
                const int h = HEAD_SPLIT ? orow : (kvh_y * ATT_QPK + orow);
                const int k = HEAD_SPLIT ? kvh_y : (h / ATT_OWN);
                const int hl = h % ATT_OWN;
                float* dst = part + (((size_t) k * C + t) * ATT_OWN + hl) * AP_W;
#pragma unroll
                for (int j = 0; j < 16; ++j) dst[ocol + 16 * j] = o1[j];
                if (ocol == 0) { dst[HD] = sm[orow]; dst[HD + 1] = sz[orow]; }
            }
            __syncthreads();
        }
        return;
    }

    // ---- Fast 8-row shared-KV dense path ----
    for (int e = tid; e < D8_QROWS * HD; e += AP_THREADS) {
        const int r = e / HD, d = e % HD;
        const int qt = r >> 4, r16 = r & 15;
        const int qr = r16 / ATT_QPK, h = r16 % ATT_QPK;
        const int qi = qt * D8_RPT + qr;
        float x = 0.f;
        if (qr < D8_RPT && qi < qcnt) {
            const int t = qbase + qi;
            x = HEAD_SPLIT ? qg[((size_t) t * ATT_OWN + h) * 2 * HD + d]
                           : qg[((size_t) t * NQH + kvh_y * ATT_QPK + h) * 2 * HD + d];
        }
        qh[r * AP_LD + d] = __float2half_rn(x);
    }
    for (int r = tid; r < D8_QROWS; r += AP_THREADS) {
        sm[r] = -INFINITY;
        sz[r] = 0.f;
    }
    float o[D8_TILES][16];
#pragma unroll
    for (int qt = 0; qt < D8_TILES; ++qt)
#pragma unroll
        for (int j = 0; j < 16; ++j) o[qt][j] = 0.f;

    const int max_ctx = kv_owned(pos0 + qbase + qcnt - 1, kv_card_id);
    uint4 kr[D8_GL], vr[D8_GL];
    if (max_ctx > 0) gather_tile(kc, nullptr, 0, min(D8_APC, max_ctx), kr);

    for (int c0 = 0; c0 < max_ctx; c0 += D8_APC) {
        const int np = min(D8_APC, max_ctx - c0);
        __syncthreads();
        place_tile(kr);
        gather_tile(vc, nullptr, c0, np, vr);
        __syncthreads();

#pragma unroll
        for (int qt = 0; qt < D8_TILES; ++qt) {
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
                wmma::fill_fragment(fs, 0.f);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    wmma::load_matrix_sync(fa[ks], qh + qt * 16 * AP_LD + warp * 32 + ks * 16, AP_LD);
                    wmma::load_matrix_sync(fb, kv + warp * 32 + ks * 16, AP_LD);
                    wmma::mma_sync(fs, fa[ks], fb, fs);
                }
                wmma::store_matrix_sync(st + warp * D8_APC, fs, AP_LDF, wmma::mem_row_major);
            }
            __syncthreads();
            {
                const int r16 = tid / 16, c = tid % 16;
                float sacc = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sacc += st[r16 * AP_LDF + w * D8_APC + c];
                const int qr = r16 / ATT_QPK;
                const int qi = qt * D8_RPT + qr;
                const int row_ctx = (qr < D8_RPT && qi < qcnt) ? kv_owned(pos0 + qbase + qi, kv_card_id) : 0;
                const float sv = (c0 + c < row_ctx) ? (sacc * scale) : -INFINITY;
                float mx = sv;
#pragma unroll
                for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
                const int gr = qt * 16 + r16;
                const float mo = sm[gr], mn = fmaxf(mo, mx);
                const float p = (sv == -INFINITY) ? 0.f : __expf(sv - mn);
                ph[gr * D8_PLD + c] = __float2half_rn(p);
                float ps = p;
#pragma unroll
                for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off, 16);
                if (c == 0) {
                    const float sc = (mo == -INFINITY) ? 0.f : __expf(mo - mn);
                    ssc[gr] = sc;
                    sz[gr] = sz[gr] * sc + ps;
                    sm[gr] = mn;
                }
            }
            __syncthreads();
        }

        place_tile(vr);
        __syncthreads();
        if (c0 + D8_APC < max_ctx) gather_tile(kc, nullptr, c0 + D8_APC, min(D8_APC, max_ctx - c0 - D8_APC), kr);

#pragma unroll
        for (int qt = 0; qt < D8_TILES; ++qt) {
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
                wmma::load_matrix_sync(fp, ph + qt * 16 * D8_PLD, D8_PLD);
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
                    const int d0 = warp * 32 + ct * 16;
                    wmma::fill_fragment(fo, 0.f);
                    wmma::load_matrix_sync(fv, kv + d0, AP_LD);
                    wmma::mma_sync(fo, fp, fv, fo);
                    wmma::store_matrix_sync(st + d0, fo, AP_LDF, wmma::mem_row_major);
                }
            }
            __syncthreads();
            const int gr = qt * 16 + orow;
            const float sc = ssc[gr];
#pragma unroll
            for (int j = 0; j < 16; ++j) o[qt][j] = fmaf(o[qt][j], sc, st[orow * AP_LDF + ocol + 16 * j]);
            __syncthreads();
        }
    }

    __syncthreads();
    const int qr = orow / ATT_QPK, h = orow % ATT_QPK;
    if (qr < D8_RPT) {
#pragma unroll
        for (int qt = 0; qt < D8_TILES; ++qt) {
            const int qi = qt * D8_RPT + qr;
            if (qi >= qcnt) continue;
            const int t = qbase + qi;
            const int gr = qt * 16 + orow;
            const int hg = HEAD_SPLIT ? h : (kvh_y * ATT_QPK + h);
            const int k = HEAD_SPLIT ? kvh_y : (hg / ATT_OWN);
            const int hl = hg % ATT_OWN;
            float* dst = part + (((size_t) k * C + t) * ATT_OWN + hl) * AP_W;
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[ocol + 16 * j] = o[qt][j];
            if (ocol == 0) {
                dst[HD] = sm[gr];
                dst[HD + 1] = sz[gr];
            }
        }
    }
}

}  // namespace
