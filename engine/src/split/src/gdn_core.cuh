// The recurrent layer's core in one launch (included by kernels.cu): GDN_Q blocks per local value head, each owning
// GDN_QC columns of the head's state (value dims; every column's delta rule is independent of the others).
// qkvz rows: [q (nk heads) | k (nk heads) | v (nv heads) | z (nv heads)] x HS; ab rows: [alpha (nv) | beta (nv)].
// hist: [2 parities][3][ch]; this window reads parity tag & 1 and writes the other (the head's q/k channels are read by
// its three value heads' blocks, so only block 0 of the head with s == 0 writes them, into the other buffer).
// S: [nv][HS rows (key dim)][HS cols (value dim)], cols contiguous.
// Thread (col, part) owns rows [part*32, +32) of its column; the four parts of a column are adjacent lanes, so the sums
// over rows are two shuffles. The gated RMS norm spans the head's HS columns: each block leaves its outputs and their
// square sums in scratch, and the head's last block to finish norms, gates and quantizes the head.
// Output: y = rms_norm(o) * w * sigmoid(z) (the 27B: silu(z)), as q8_1 rows of nv*HS (blocks lv*4 .. lv*4+3 of row t).
// For a speculative window: snap [MAXT - 1][nv][HS][HS] gets the state after each row but the last, hsnap [MAXT][3][ch]
// the history the window leaves when only its first n rows are kept (variant n - 1, for n < T).
namespace {

constexpr int GDN_Q = 4, GDN_QC = HS / GDN_Q, GDN_THREADS = GDN_QC * 4;

// Match the existing gfx1100 core's contraction order in each four-row group.
// Pin it explicitly for logging/replay; reassociating these products changes
// restored states by an ULP even though the algebra is identical.
__device__ __forceinline__ float gdn_replay_update(float s, float g, float k, float delta, int row) {
    return row % 4 == 0 ? fmaf(g, s, __fmul_rn(k, delta)) : fmaf(k, delta, __fmul_rn(g, s));
}

__global__ void k_gdn_replay(const GdnReplayJob* jobs, int nv, int keep) {
    const GdnReplayJob job = jobs[blockIdx.y];
    const size_t count = (size_t) nv * HS * HS;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t) gridDim.x * blockDim.x) {
        const int head = i / (HS * HS), row = (i / HS) % HS, col = i % HS;
        float s = job.first[i];
        for (int t = 1; t < keep; ++t) {
            const float* p = job.updates + ((size_t) (t - 1) * nv + head) * GDN_REPLAY_STRIDE;
            s = gdn_replay_update(s, p[0], p[1 + row], p[1 + HS + col], row);
        }
        job.state[i] = s;
    }
}

template <int T, bool LOG = false, bool COAL = false>
__global__ void __launch_bounds__(GDN_THREADS) k_gdn_core(const float* __restrict__ qkvz, const float* __restrict__ ab,
                                                         float* __restrict__ hist, const float* __restrict__ convw,
                                                         const float* __restrict__ dt, const float* __restrict__ a,
                                                         const float* __restrict__ nw, float* __restrict__ S,
                                                         block_q8_1* __restrict__ yq, const int* __restrict__ ctl,
                                                         float* __restrict__ scratch, float* __restrict__ snap,
                                                         float* __restrict__ hsnap, int nk, int nv, const int* __restrict__ vmap,
                                                         float eps,
                                                         int8_t* __restrict__ tq, float* __restrict__ td,
                                                         float* __restrict__ y32, GdnLanes gl, float* updates = nullptr) {
    const int lv = blockIdx.x / GDN_Q, qq = blockIdx.x % GDN_Q, vm = vmap[lv], kh = vm & 255, s0 = vm >> 8, tid = threadIdx.x;
    const int ch = (2 * nk + nv) * HS, row_stride = ch + nv * HS;
    // with lanes: blockIdx.y is a lane's segment of T rows from window row r0 (row0 null: one row, r0 = the segment), on
    // its lane's state, history and ctl; its rows of every buffer, its snapshots at r0 (rows r0 .. r0 + T - 2 of them)
    const int seg = (int) blockIdx.y;
    const int r0 = gl.S ? (gl.row0 ? gl.row0[seg] : seg) : 0;
    if (gl.S) {
        S = gl.S[seg];
        hist = gl.hist[seg];
        ctl = gl.ctl[seg];
        if (gl.snap) {
            snap = gl.snap + (size_t) r0 * nv * HS * HS;
            hsnap = gl.hsnap + (size_t) r0 * 3 * ch;
        }
        qkvz += (size_t) r0 * row_stride;
        ab += (size_t) r0 * 2 * nv;
        yq += (size_t) r0 * (nv * HS / 32);
        if (tq) tq += (size_t) r0 * nv * HS, td += (size_t) r0 * (nv * HS / 32);
        if (y32) y32 += (size_t) r0 * nv * HS;
    }
    const unsigned parity = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist + (size_t) parity * 3 * ch;
    float* hout = hist + (size_t) (parity ^ 1u) * 3 * ch;
    // scratch: o [MAXT][nv * HS], square sums [nv][MAXT][GDN_Q], a counter per row and head ([MAXT][nv])
    float* o_all = scratch + (size_t) r0 * nv * HS;
    float* sq_all = scratch + (size_t) MAXT * nv * HS + (size_t) r0 * GDN_Q;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q) + (size_t) r0 * nv;
    // q, k after conv, silu and the L2 norm; element i at [i % 32][i / 32] (row r of part p: [r][p])
    __shared__ float xs[2][T][32][4];
    __shared__ float vs[T][GDN_QC];        // this block's v columns after conv and silu
    __shared__ float red[GDN_THREADS / 32][2 * T];
    __shared__ float gates[T][2];          // per row: the decay exp(softplus(alpha + dt) * a), beta = sigmoid(b)
    __shared__ float psum[4][GDN_QC];
    if (tid < T) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const float x = abt[lv] + dt[lv];
#if FNX_27B   // the decay through double, as gdn_prompt's (gch_exp): __expf's error grows with |x| and compounds in the
              // state row after row (the 27B's edit1 read through windows: KL 1.1e-6 against llama.cpp, the bar 1.5e-7)
        gates[tid][0] = (float) exp((double) ((x > 20.0f ? x : (float) log1p(exp((double) x))) * a[lv]));
#else
        gates[tid][0] = __expf((x > 20.0f ? x : log1pf(__expf(x))) * a[lv]);
#endif
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
    }
    // ---- conv + silu: q and k channels (all HS of each), this block's v channels
#pragma unroll
    for (int e = tid; e < 2 * HS + GDN_QC; e += GDN_THREADS) {
        const int part = e < HS ? 0 : e < 2 * HS ? 1 : 2, i = part < 2 ? e - part * HS : e - 2 * HS;
        const int c = part == 0 ? kh * HS + i : part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * GDN_QC + i;
        float win[3 + T];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = hin[k * ch + c];
#pragma unroll
        for (int t = 0; t < T; ++t) win[3 + t] = qkvz[(size_t) t * row_stride + c];
        const float w0 = convw[c * 4], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float x = w0 * win[t] + w1 * win[t + 1] + w2 * win[t + 2] + w3 * win[t + 3];
            const float y = x / (1.0f + __expf(-x));
            if (part < 2) xs[part][t][i % 32][i / 32] = y;
            else vs[t][i] = y;
        }
        if (part == 2 || (s0 && qq == 0)) {
#pragma unroll
            for (int k = 0; k < 3; ++k) hout[k * ch + c] = win[T + k];
#pragma unroll
            for (int n = 1; n < T; ++n)
#pragma unroll
                for (int k = 0; k < 3; ++k) hsnap[((size_t) (n - 1) * 3 + k) * ch + c] = win[n + k];
        }
    }
    __syncthreads();
    // ---- L2 norms of q and k: x / sqrt(sum x^2 + 1e-6), per row (HS = GDN_THREADS: one element of each per thread)
    static_assert(HS == GDN_THREADS, "one q and one k element per thread");
    const int warp = tid >> 5, lane = tid & 31;
    {
        float qv[T], kv[T], ss[2 * T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            qv[t] = xs[0][t][tid % 32][tid / 32];
            kv[t] = xs[1][t][tid % 32][tid / 32];
            ss[t] = wsum(qv[t] * qv[t]);
            ss[T + t] = wsum(kv[t] * kv[t]);
        }
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < 2 * T; ++i) red[warp][i] = ss[i];
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float sq = 0.f, sk = 0.f;
#pragma unroll
            for (int w = 0; w < GDN_THREADS / 32; ++w) {
                sq += red[w][t];
                sk += red[w][T + t];
            }
            xs[0][t][tid % 32][tid / 32] = qv[t] * rsqrtf(sq + 1e-6f);
            xs[1][t][tid % 32][tid / 32] = kv[t] * rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();
    // ---- the delta rule over the rows
    const int cl = COAL ? (tid & 31) : (tid >> 2);
    const int part = COAL ? (tid >> 5) : (tid & 3);
    const int col = qq * GDN_QC + cl;
    float* st = S + (size_t) lv * HS * HS + (size_t) part * 32 * HS + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = st[(size_t) r * HS];
    const float scale = rsqrtf((float) HS);
    float ov[T];
    // rolled: unrolled over T the loop is several KB of code, fetched cold at every launch (the instruction cache does
    // not keep a kernel between layers)
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        if constexpr (LOG) {
            if (t > 0 && t < T - 1 && qq == 0) {
                float* log = updates + ((size_t) (t - 1) * nv + lv) * GDN_REPLAY_STRIDE;
                log[1 + tid] = xs[1][t][tid % 32][tid / 32];
                if (tid == 0) log[0] = gv;
            }
        }
        float kvd0 = 0.f, kvd1 = 0.f, kvd2 = 0.f, kvd3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            kvd0 += s[r] * xs[1][t][r][part];
            kvd1 += s[r + 1] * xs[1][t][r + 1][part];
            kvd2 += s[r + 2] * xs[1][t][r + 2][part];
            kvd3 += s[r + 3] * xs[1][t][r + 3][part];
        }
        float kvd = (kvd0 + kvd1) + (kvd2 + kvd3);
        if constexpr (COAL) {
            psum[part][cl] = kvd;
            __syncthreads();
            kvd = (psum[0][cl] + psum[1][cl]) + (psum[2][cl] + psum[3][cl]);
            __syncthreads();
        } else {
            kvd += __shfl_xor_sync(0xffffffffu, kvd, 1);
            kvd += __shfl_xor_sync(0xffffffffu, kvd, 2);
        }
        const float delta = (vs[t][cl] - gv * kvd) * bv;
        if constexpr (LOG) {
            if (t > 0 && t < T - 1 && part == 0)
                updates[((size_t) (t - 1) * nv + lv) * GDN_REPLAY_STRIDE + 1 + HS + col] = delta;
        }
        float at0 = 0.f, at1 = 0.f, at2 = 0.f, at3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            if constexpr (LOG) {
                s[r] = gdn_replay_update(s[r], gv, xs[1][t][r][part], delta, r);
                s[r + 1] = gdn_replay_update(s[r + 1], gv, xs[1][t][r + 1][part], delta, r + 1);
                s[r + 2] = gdn_replay_update(s[r + 2], gv, xs[1][t][r + 2][part], delta, r + 2);
                s[r + 3] = gdn_replay_update(s[r + 3], gv, xs[1][t][r + 3][part], delta, r + 3);
            } else {
                s[r] = gv * s[r] + xs[1][t][r][part] * delta;
                s[r + 1] = gv * s[r + 1] + xs[1][t][r + 1][part] * delta;
                s[r + 2] = gv * s[r + 2] + xs[1][t][r + 2][part] * delta;
                s[r + 3] = gv * s[r + 3] + xs[1][t][r + 3][part] * delta;
            }
            at0 += s[r] * xs[0][t][r][part];
            at1 += s[r + 1] * xs[0][t][r + 1][part];
            at2 += s[r + 2] * xs[0][t][r + 2][part];
            at3 += s[r + 3] * xs[0][t][r + 3][part];
        }
        float at = (at0 + at1) + (at2 + at3);
        if constexpr (COAL) {
            psum[part][cl] = at;
            __syncthreads();
            at = (psum[0][cl] + psum[1][cl]) + (psum[2][cl] + psum[3][cl]);
            __syncthreads();
        } else {
            at += __shfl_xor_sync(0xffffffffu, at, 1);
            at += __shfl_xor_sync(0xffffffffu, at, 2);
        }
        ov[t] = at * scale;
        if (LOG ? (t == 0 && T > 1) : t < T - 1) {
            float* sp = snap + (LOG ? 0 : (size_t) t * nv * HS * HS) + (st - S);
#pragma unroll
            for (int r = 0; r < 32; ++r) sp[(size_t) r * HS] = s[r];
        }
    }
    // ---- this block's outputs and their square sums per row (the part-0 lanes hold the column's output)
    if constexpr (COAL) {
        if (part == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = ov[t];
                o_all[(size_t) t * nv * HS + lv * HS + col] = v;
                const float ssq = wsum(v * v);
                if (lane == 0) sq_all[((size_t) lv * MAXT + t) * GDN_Q + qq] = ssq;
            }
        }
    } else {
        float ss[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = part == 0 ? ov[t] : 0.f;
            if (part == 0) o_all[(size_t) t * nv * HS + lv * HS + col] = v;
            ss[t] = wsum(v * v);
        }
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < T; ++t) red[warp][t] = ss[t];
        __syncthreads();
        if (tid < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < GDN_THREADS / 32; ++w) v += red[w][tid];
            sq_all[((size_t) lv * MAXT + tid) * GDN_Q + qq] = v;
        }
    }
    // ---- the head's last block: gated RMS norm and q8_1 for all HS columns
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&counters[lv], 1u) == GDN_Q - 1;
    __syncthreads();
    if (!last) {
#pragma unroll
        for (int r = 0; r < 32; ++r) st[(size_t) r * HS] = s[r];
        return;
    }
#if !FNX_HIP
    __threadfence();
#endif
    for (int w = warp; w < 4 * T; w += GDN_THREADS / 32) {
        const int t = w / 4, b = w % 4, c = b * 32 + lane;
#if FNX_HIP
        const float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (__ldcg(sqv) + __ldcg(sqv + 1) + __ldcg(sqv + 2) + __ldcg(sqv + 3)) / (float) HS;
        const float v = __ldcg(o_all + (size_t) t * nv * HS + lv * HS + c);
#else
        const volatile float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (sqv[0] + sqv[1] + sqv[2] + sqv[3]) / (float) HS;
        const float v = ((const volatile float*) o_all)[(size_t) t * nv * HS + lv * HS + c];
#endif
        const float z = qkvz[(size_t) t * row_stride + ch + lv * HS + c];
#if FNX_27B   // the 27B gates with silu(z), Flash-Next with sigmoid(z)
        const float xi = v * rsqrtf(ms + eps) * nw[c] * z / (1.0f + __expf(-z));
#else
        const float xi = v * rsqrtf(ms + eps) * nw[c] / (1.0f + __expf(-z));
#endif
        if (y32) y32[(size_t) t * nv * HS + lv * HS + c] = xi;
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1& q = yq[(size_t) t * (nv * HS / 32) + lv * 4 + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q.qs[lane] = qv;
        if (lane == 0) q.ds = make_half2(__float2half(d), __float2half(sm));
        if (tq) {
            tq[(size_t) t * nv * HS + lv * HS + b * 32 + lane] = qv;
            if (lane == 0) td[(size_t) t * (nv * HS / 32) + lv * 4 + b] = __half2float(__float2half(d));
        }
    }
    if (tid == 0) counters[lv] = 0u;
#pragma unroll
    for (int r = 0; r < 32; ++r) st[(size_t) r * HS] = s[r];
}

#if FNX_HIP && !FNX_27B
// Split each original 32-state partition across two threads. Each thread keeps
// two accumulation chains, and the first shuffle rejoins them in the original
// order. The final square sums also use the original thread layout.
template <int T, bool LOG = false>
__global__ void __launch_bounds__(256) k_gdn_core_8(const float* __restrict__ qkvz, const float* __restrict__ ab,
                                                         float* __restrict__ hist, const float* __restrict__ convw,
                                                         const float* __restrict__ dt, const float* __restrict__ a,
                                                         const float* __restrict__ nw, float* __restrict__ S,
                                                         block_q8_1* __restrict__ yq, const int* __restrict__ ctl,
                                                         float* __restrict__ scratch, float* __restrict__ snap,
                                                         float* __restrict__ hsnap, int nk, int nv, const int* __restrict__ vmap,
                                                         float eps,
                                                         int8_t* __restrict__ tq, float* __restrict__ td,
                                                         float* __restrict__ y32, GdnLanes gl, float* updates = nullptr) {
    constexpr int GDN_THREADS = 256;
    const int lv = blockIdx.x / GDN_Q, qq = blockIdx.x % GDN_Q, vm = vmap[lv], kh = vm & 255, s0 = vm >> 8, tid = threadIdx.x;
    const int ch = (2 * nk + nv) * HS, row_stride = ch + nv * HS;
    // with lanes: blockIdx.y is a lane's segment of T rows from window row r0 (row0 null: one row, r0 = the segment), on
    // its lane's state, history and ctl; its rows of every buffer, its snapshots at r0 (rows r0 .. r0 + T - 2 of them)
    const int seg = (int) blockIdx.y;
    const int r0 = gl.S ? (gl.row0 ? gl.row0[seg] : seg) : 0;
    if (gl.S) {
        S = gl.S[seg];
        hist = gl.hist[seg];
        ctl = gl.ctl[seg];
        if (gl.snap) {
            snap = gl.snap + (size_t) r0 * nv * HS * HS;
            hsnap = gl.hsnap + (size_t) r0 * 3 * ch;
        }
        qkvz += (size_t) r0 * row_stride;
        ab += (size_t) r0 * 2 * nv;
        yq += (size_t) r0 * (nv * HS / 32);
        if (tq) tq += (size_t) r0 * nv * HS, td += (size_t) r0 * (nv * HS / 32);
        if (y32) y32 += (size_t) r0 * nv * HS;
    }
    const unsigned parity = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist + (size_t) parity * 3 * ch;
    float* hout = hist + (size_t) (parity ^ 1u) * 3 * ch;
    // scratch: o [MAXT][nv * HS], square sums [nv][MAXT][GDN_Q], a counter per row and head ([MAXT][nv])
    float* o_all = scratch + (size_t) r0 * nv * HS;
    float* sq_all = scratch + (size_t) MAXT * nv * HS + (size_t) r0 * GDN_Q;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q) + (size_t) r0 * nv;
    // q, k after conv, silu and the L2 norm; element i at [i % 32][i / 32] (row r of part p: [r][p])
    __shared__ float xs[2][T][32][4];
    __shared__ float opart[T][GDN_QC];
    __shared__ float vs[T][GDN_QC];        // this block's v columns after conv and silu
    __shared__ float red[GDN_THREADS / 32][2 * T];
    __shared__ float gates[T][2];          // per row: the decay exp(softplus(alpha + dt) * a), beta = sigmoid(b)
    if (tid < T) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const float x = abt[lv] + dt[lv];
#if FNX_27B   // the decay through double, as gdn_prompt's (gch_exp): __expf's error grows with |x| and compounds in the
              // state row after row (the 27B's edit1 read through windows: KL 1.1e-6 against llama.cpp, the bar 1.5e-7)
        gates[tid][0] = (float) exp((double) ((x > 20.0f ? x : (float) log1p(exp((double) x))) * a[lv]));
#else
        gates[tid][0] = __expf((x > 20.0f ? x : log1pf(__expf(x))) * a[lv]);
#endif
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
    }
    // ---- conv + silu: q and k channels (all HS of each), this block's v channels
#pragma unroll
    for (int e = tid; e < 2 * HS + GDN_QC; e += GDN_THREADS) {
        const int part = e < HS ? 0 : e < 2 * HS ? 1 : 2, i = part < 2 ? e - part * HS : e - 2 * HS;
        const int c = part == 0 ? kh * HS + i : part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * GDN_QC + i;
        float win[3 + T];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = hin[k * ch + c];
#pragma unroll
        for (int t = 0; t < T; ++t) win[3 + t] = qkvz[(size_t) t * row_stride + c];
        const float w0 = convw[c * 4], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float x = w0 * win[t] + w1 * win[t + 1] + w2 * win[t + 2] + w3 * win[t + 3];
            const float y = x / (1.0f + __expf(-x));
            if (part < 2) xs[part][t][i % 32][i / 32] = y;
            else vs[t][i] = y;
        }
        if (part == 2 || (s0 && qq == 0)) {
#pragma unroll
            for (int k = 0; k < 3; ++k) hout[k * ch + c] = win[T + k];
#pragma unroll
            for (int n = 1; n < T; ++n)
#pragma unroll
                for (int k = 0; k < 3; ++k) hsnap[((size_t) (n - 1) * 3 + k) * ch + c] = win[n + k];
        }
    }
    __syncthreads();
    // The first 128 threads retain the original q/k norm reduction.
    static_assert(HS == 128 && GDN_THREADS == 256, "two threads per original state partition");
    const int warp = tid >> 5, lane = tid & 31;
    {
        float qv[T], kv[T], ss[2*T];
        if (tid < HS) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                qv[t] = xs[0][t][tid%32][tid/32];
                kv[t] = xs[1][t][tid%32][tid/32];
                ss[t] = wsum(qv[t]*qv[t]);
                ss[T+t] = wsum(kv[t]*kv[t]);
            }
            if (lane == 0)
#pragma unroll
                for (int i = 0; i<2*T; ++i)red[warp][i] = ss[i];
        }
        __syncthreads();
        if (tid < HS) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float sq = 0.f, sk = 0.f;
#pragma unroll
                for (int w = 0; w<4; ++w){sq += red[w][t]; sk += red[w][T+t];}
                xs[0][t][tid%32][tid/32] = qv[t]*rsqrtf(sq+1e-6f);
                xs[1][t][tid%32][tid/32] = kv[t]*rsqrtf(sk+1e-6f);
            }
        }
    }
    __syncthreads();
    // ---- the delta rule over the rows
    const int cl = tid >> 3, part = (tid&7) >> 1, sub = tid&1, col = qq*GDN_QC+cl;
    float* st = S+(size_t)lv*HS*HS+(size_t)part*32*HS+col;
    float state[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int row = (i/2)*4+sub*2+(i%2);
        state[i] = st[(size_t)row*HS];
    }
    const float scale = rsqrtf((float)HS);
    float ov[T];
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        if constexpr (LOG) {
            if (t>0 && t<T-1 && qq == 0 && tid<HS) {
                float* log = updates+((size_t)(t-1)*nv+lv)*GDN_REPLAY_STRIDE;
                log[1+tid] = xs[1][t][tid%32][tid/32];
                if (tid == 0)log[0] = gv;
            }
        }
        float k0 = 0.f, k1 = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int row = (i/2)*4+sub*2;
            k0 += state[i]*xs[1][t][row][part];
            k1 += state[i+1]*xs[1][t][row+1][part];
        }
        float kvd = k0+k1;
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 1);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 2);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 4);
        const float delta = (vs[t][cl]-gv*kvd)*bv;
        if constexpr (LOG) {
            if (t>0 && t<T-1 && part == 0 && sub == 0)
                updates[((size_t)(t-1)*nv+lv)*GDN_REPLAY_STRIDE+1+HS+col] = delta;
        }
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int row = (i/2)*4+sub*2;
            state[i] = gdn_replay_update(state[i], gv, xs[1][t][row][part], delta, row);
            state[i+1] = gdn_replay_update(state[i+1], gv, xs[1][t][row+1][part], delta, row+1);
            a0 += state[i]*xs[0][t][row][part];
            a1 += state[i+1]*xs[0][t][row+1][part];
        }
        float at = a0+a1;
        at += __shfl_xor_sync(0xffffffffu, at, 1);
        at += __shfl_xor_sync(0xffffffffu, at, 2);
        at += __shfl_xor_sync(0xffffffffu, at, 4);
        ov[t] = at*scale;
        if (LOG?(t == 0 && T>1):t<T-1) {
            float* sp = snap+(LOG?0:(size_t)t*nv*HS*HS)+(st-S);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int row = (i/2)*4+sub*2+(i%2);
                sp[(size_t)row*HS] = state[i];
            }
        }
    }
    // Restore the original 128-thread output layout before its square-sum tree.
    if (part == 0 && sub == 0)
#pragma unroll
        for (int t = 0; t < T; ++t)opart[t][cl] = ov[t];
    __syncthreads();
    if (tid<128) {
        const int old_col = tid >> 2, old_part = tid&3;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = old_part == 0?opart[t][old_col]:0.f;
            if (old_part == 0)o_all[(size_t)t*nv*HS+lv*HS+qq*GDN_QC+old_col] = v;
            const float ss = wsum(v*v);
            if (lane == 0)red[warp][t] = ss;
        }
    }
    __syncthreads();
    if (tid<T) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w<4; ++w)v += red[w][tid];
        sq_all[((size_t)lv*MAXT+tid)*GDN_Q+qq] = v;
    }
    // ---- the head's last block: gated RMS norm and q8_1 for all HS columns
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&counters[lv], 1u) == GDN_Q - 1;
    __syncthreads();
    if (!last) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int row = (i/2)*4+sub*2+(i%2);
            st[(size_t)row*HS] = state[i];
        }
        return;
    }
    for (int w = warp; w < 4 * T; w += GDN_THREADS / 32) {
        const int t = w / 4, b = w % 4, c = b * 32 + lane;
        const float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (__ldcg(sqv) + __ldcg(sqv + 1) + __ldcg(sqv + 2) + __ldcg(sqv + 3)) / (float) HS;
        const float v = __ldcg(o_all + (size_t) t * nv * HS + lv * HS + c);
        const float z = qkvz[(size_t) t * row_stride + ch + lv * HS + c];
#if FNX_27B   // the 27B gates with silu(z), Flash-Next with sigmoid(z)
        const float xi = v * rsqrtf(ms + eps) * nw[c] * z / (1.0f + __expf(-z));
#else
        const float xi = v * rsqrtf(ms + eps) * nw[c] / (1.0f + __expf(-z));
#endif
        if (y32) y32[(size_t) t * nv * HS + lv * HS + c] = xi;
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1& q = yq[(size_t) t * (nv * HS / 32) + lv * 4 + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q.qs[lane] = qv;
        if (lane == 0) q.ds = make_half2(__float2half(d), __float2half(sm));
        if (tq) {
            tq[(size_t) t * nv * HS + lv * HS + b * 32 + lane] = qv;
            if (lane == 0) td[(size_t) t * (nv * HS / 32) + lv * 4 + b] = __half2float(__float2half(d));
        }
    }
    if (tid == 0) counters[lv] = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int row = (i/2)*4+sub*2+(i%2);
        st[(size_t)row*HS] = state[i];
    }
}
#endif

// Opt-in barrier-free GDN recurrence kernel (FNX_GDN_NOBAR=1):
// 2 blocks per value head x 512 threads (16 warps/block, 4 cols/warp, 4 rows/lane -> 16 regs/thread for S).
// Zero __syncthreads() inside the t recurrence loop; all kvd and at reductions are warp-shuffle only.
template <int T, bool LOG = false>
__global__ void __launch_bounds__(512) k_gdn_core_nobar(const float* __restrict__ qkvz, const float* __restrict__ ab,
                                                        float* __restrict__ hist, const float* __restrict__ convw,
                                                        const float* __restrict__ dt, const float* __restrict__ a,
                                                        const float* __restrict__ nw, float* __restrict__ S,
                                                        block_q8_1* __restrict__ yq, const int* __restrict__ ctl,
                                                        float* __restrict__ scratch, float* __restrict__ snap,
                                                        float* __restrict__ hsnap, int nk, int nv, const int* __restrict__ vmap,
                                                        float eps,
                                                        int8_t* __restrict__ tq, float* __restrict__ td,
                                                        float* __restrict__ y32, GdnLanes gl, float* updates = nullptr) {
    static_assert(HS == 128, "k_gdn_core_nobar assumes HS == 128");
    const int lv = blockIdx.x / 2, qq2 = blockIdx.x % 2, vm = vmap[lv], kh = vm & 255, s0 = vm >> 8, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int ch = (2 * nk + nv) * HS, row_stride = ch + nv * HS;
    const int seg = (int) blockIdx.y;
    const int r0 = gl.S ? (gl.row0 ? gl.row0[seg] : seg) : 0;
    if (gl.S) {
        S = gl.S[seg];
        hist = gl.hist[seg];
        ctl = gl.ctl[seg];
        if (gl.snap) {
            snap = gl.snap + (size_t) r0 * nv * HS * HS;
            hsnap = gl.hsnap + (size_t) r0 * 3 * ch;
        }
        qkvz += (size_t) r0 * row_stride;
        ab += (size_t) r0 * 2 * nv;
        yq += (size_t) r0 * (nv * HS / 32);
        if (tq) tq += (size_t) r0 * nv * HS, td += (size_t) r0 * (nv * HS / 32);
        if (y32) y32 += (size_t) r0 * nv * HS;
    }
    const unsigned parity = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist + (size_t) parity * 3 * ch;
    float* hout = hist + (size_t) (parity ^ 1u) * 3 * ch;
    float* o_all = scratch + (size_t) r0 * nv * HS;
    float* sq_all = scratch + (size_t) MAXT * nv * HS + (size_t) r0 * GDN_Q;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q) + (size_t) r0 * nv;

    __shared__ float xs[2][T][HS];
    __shared__ float vs[T][64];
    __shared__ float ov_sh[T][64];
    __shared__ float red[4][2 * T];
    __shared__ float gates[T][2];

    if (tid < T) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const float x = abt[lv] + dt[lv];
#if FNX_27B
        gates[tid][0] = (float) exp((double) ((x > 20.0f ? x : (float) log1p(exp((double) x))) * a[lv]));
#else
        gates[tid][0] = __expf((x > 20.0f ? x : log1pf(__expf(x))) * a[lv]);
#endif
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
    }

    // ---- conv + silu: q (HS), k (HS), this block's 64 v channels
    if (tid < 2 * HS + 64) {
        const int part = tid < HS ? 0 : tid < 2 * HS ? 1 : 2;
        const int i = part < 2 ? tid - part * HS : tid - 2 * HS;
        const int c = part == 0 ? kh * HS + i : part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq2 * 64 + i;
        float win[3 + T];
#pragma unroll
        for (int k = 0; k < 3; ++k) win[k] = hin[k * ch + c];
#pragma unroll
        for (int t = 0; t < T; ++t) win[3 + t] = qkvz[(size_t) t * row_stride + c];
        const float w0 = convw[c * 4], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float x = w0 * win[t] + w1 * win[t + 1] + w2 * win[t + 2] + w3 * win[t + 3];
            const float y = x / (1.0f + __expf(-x));
            if (part < 2) xs[part][t][i] = y;
            else vs[t][i] = y;
        }
        if (part == 2 || (s0 && qq2 == 0)) {
#pragma unroll
            for (int k = 0; k < 3; ++k) hout[k * ch + c] = win[T + k];
#pragma unroll
            for (int n = 1; n < T; ++n)
#pragma unroll
                for (int k = 0; k < 3; ++k) hsnap[((size_t) (n - 1) * 3 + k) * ch + c] = win[n + k];
        }
    }
    __syncthreads();

    // ---- L2 norms of q and k (first 128 threads = 4 warps)
    if (tid < HS) {
        float ss[2 * T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float qv = xs[0][t][tid];
            const float kv = xs[1][t][tid];
            ss[t] = wsum(qv * qv);
            ss[T + t] = wsum(kv * kv);
        }
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < 2 * T; ++i) red[warp][i] = ss[i];
    }
    __syncthreads();
    if (tid < HS) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float sq = (red[0][t] + red[1][t]) + (red[2][t] + red[3][t]);
            const float sk = (red[0][T + t] + red[1][T + t]) + (red[2][T + t] + red[3][T + t]);
            xs[0][t][tid] *= rsqrtf(sq + 1e-6f);
            xs[1][t][tid] *= rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();

    // ---- delta rule recurrence: 0 barriers inside the loop
    // 16 warps/block x 4 cols/warp = 64 value cols/block; 32 lanes/warp x 4 rows/lane = 128 key rows
    const int col_l0 = warp * 4;
    const int col0 = qq2 * 64 + col_l0;
    float* st = S + (size_t) lv * HS * HS + (size_t) lane * HS + col0;
    float s[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            s[r][c] = st[(size_t) (r * 32) * HS + c];
        }
    }
    const float scale = rsqrtf((float) HS);

#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const float gv = gates[t][0], bv = gates[t][1];
        if constexpr (LOG) {
            if (t > 0 && t < T - 1 && qq2 == 0 && tid < HS) {
                float* log = updates + ((size_t) (t - 1) * nv + lv) * GDN_REPLAY_STRIDE;
                log[1 + tid] = xs[1][t][tid];
                if (tid == 0) log[0] = gv;
            }
        }
        float k_r[4], q_r[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            k_r[r] = xs[1][t][r * 32 + lane];
            q_r[r] = xs[0][t][r * 32 + lane];
        }
        float delta[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float kvd = (s[0][c] * k_r[0] + s[1][c] * k_r[1]) + (s[2][c] * k_r[2] + s[3][c] * k_r[3]);
            kvd = wsum(kvd);
            delta[c] = (vs[t][col_l0 + c] - gv * kvd) * bv;
        }
        if constexpr (LOG) {
            if (t > 0 && t < T - 1 && lane < 4) {
                updates[((size_t) (t - 1) * nv + lv) * GDN_REPLAY_STRIDE + 1 + HS + col0 + lane] = delta[lane];
            }
        }
        float at[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (LOG) {
                    s[r][c] = gdn_replay_update(s[r][c], gv, k_r[r], delta[c], r * 32 + lane);
                } else {
                    s[r][c] = gv * s[r][c] + k_r[r] * delta[c];
                }
                a += s[r][c] * q_r[r];
            }
            at[c] = wsum(a) * scale;
        }
        if (lane < 4) ov_sh[t][col_l0 + lane] = at[lane];
        if (LOG ? (t == 0 && T > 1) : (t < T - 1)) {
            float* sp = snap + (LOG ? 0 : (size_t) t * nv * HS * HS) + (st - S);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) sp[(size_t) (r * 32) * HS + c] = s[r][c];
            }
        }
    }
    __syncthreads();

    // ---- write block's outputs (64 cols) and square sums into GDN_Q=4 slots (2 slots/block)
    for (int t = 0; t < T; ++t) {
        if (warp < 2) {
            const int sub = warp;   // 0 (cols 0..31), 1 (cols 32..63)
            const float v = ov_sh[t][sub * 32 + lane];
            o_all[(size_t) t * nv * HS + lv * HS + qq2 * 64 + sub * 32 + lane] = v;
            const float ss = wsum(v * v);
            if (lane == 0) sq_all[((size_t) lv * MAXT + t) * GDN_Q + qq2 * 2 + sub] = ss;
        }
    }

    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&counters[lv], 1u) == 1u;
    __syncthreads();
    if (!last) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) st[(size_t) (r * 32) * HS + c] = s[r][c];
        }
        return;
    }
#if !FNX_HIP
    __threadfence();
#endif
    for (int w = warp; w < 4 * T; w += 16) {
        const int t = w / 4, b = w % 4, c = b * 32 + lane;
#if FNX_HIP
        const float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (__ldcg(sqv) + __ldcg(sqv + 1) + __ldcg(sqv + 2) + __ldcg(sqv + 3)) / (float) HS;
        const float v = __ldcg(o_all + (size_t) t * nv * HS + lv * HS + c);
#else
        const volatile float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (sqv[0] + sqv[1] + sqv[2] + sqv[3]) / (float) HS;
        const float v = ((const volatile float*) o_all)[(size_t) t * nv * HS + lv * HS + c];
#endif
        const float z = qkvz[(size_t) t * row_stride + ch + lv * HS + c];
#if FNX_27B
        const float xi = v * rsqrtf(ms + eps) * nw[c] * z / (1.0f + __expf(-z));
#else
        const float xi = v * rsqrtf(ms + eps) * nw[c] / (1.0f + __expf(-z));
#endif
        if (y32) y32[(size_t) t * nv * HS + lv * HS + c] = xi;
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1& q = yq[(size_t) t * (nv * HS / 32) + lv * 4 + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q.qs[lane] = qv;
        if (lane == 0) q.ds = make_half2(__float2half(d), __float2half(sm));
        if (tq) {
            tq[(size_t) t * nv * HS + lv * HS + b * 32 + lane] = qv;
            if (lane == 0) td[(size_t) t * (nv * HS / 32) + lv * 4 + b] = __half2float(__float2half(d));
        }
    }
    if (tid == 0) counters[lv] = 0u;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) st[(size_t) (r * 32) * HS + c] = s[r][c];
    }
}

// Tree speculative verification GDN core (FNX_TREE_VERIFY=1):
// Reads initial S and hin read-only, runs nodes 0..ts.n_nodes-1 in topological order (parent[t] < t),
// stores each node's post-step state in snap[t] and 3-tap conv history in hsnap[t], and writes yq/y32.
__global__ void __launch_bounds__(GDN_THREADS) k_gdn_core_tree(const float* __restrict__ qkvz, const float* __restrict__ ab,
                                                               const float* __restrict__ hist, const float* __restrict__ convw,
                                                               const float* __restrict__ dt, const float* __restrict__ a,
                                                               const float* __restrict__ nw, const float* __restrict__ S,
                                                               block_q8_1* __restrict__ yq, const int* __restrict__ ctl,
                                                               float* __restrict__ scratch, float* __restrict__ snap,
                                                               float* __restrict__ hsnap, TreeSpec ts, int nk, int nv,
                                                               const int* __restrict__ vmap, float eps,
                                                               int8_t* __restrict__ tq, float* __restrict__ td,
                                                               float* __restrict__ y32) {
    const int T_nodes = ts.n_nodes;
    const int lv = blockIdx.x / GDN_Q, qq = blockIdx.x % GDN_Q, vm = vmap[lv], kh = vm & 255, s0 = vm >> 8, tid = threadIdx.x;
    const int ch = (2 * nk + nv) * HS, row_stride = ch + nv * HS;
    const unsigned parity = ((const unsigned*) ctl)[1] & 1u;
    const float* hin = hist + (size_t) parity * 3 * ch;
    float* o_all = scratch;
    float* sq_all = scratch + (size_t) MAXT * nv * HS;
    unsigned* counters = (unsigned*) (scratch + (size_t) MAXT * nv * HS + (size_t) nv * MAXT * GDN_Q);

    __shared__ float xs[2][MAXT][32][4];
    __shared__ float vs[MAXT][GDN_QC];
    __shared__ float red[GDN_THREADS / 32][2 * MAXT];
    __shared__ float gates[MAXT][2];

    if (tid < T_nodes) {
        const float* abt = ab + (size_t) tid * 2 * nv;
        const float x = abt[lv] + dt[lv];
#if FNX_27B
        gates[tid][0] = (float) exp((double) ((x > 20.0f ? x : (float) log1p(exp((double) x))) * a[lv]));
#else
        gates[tid][0] = __expf((x > 20.0f ? x : log1pf(__expf(x))) * a[lv]);
#endif
        gates[tid][1] = 1.0f / (1.0f + __expf(-abt[nv + lv]));
    }

#pragma unroll
    for (int e = tid; e < 2 * HS + GDN_QC; e += GDN_THREADS) {
        const int part = e < HS ? 0 : e < 2 * HS ? 1 : 2, i = part < 2 ? e - part * HS : e - 2 * HS;
        const int c = part == 0 ? kh * HS + i : part == 1 ? nk * HS + kh * HS + i : 2 * nk * HS + lv * HS + qq * GDN_QC + i;
        float h_in[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) h_in[k] = hin[k * ch + c];
        float q_in[MAXT];
        for (int t = 0; t < T_nodes; ++t) q_in[t] = qkvz[(size_t) t * row_stride + c];
        const float w0 = convw[c * 4], w1 = convw[c * 4 + 1], w2 = convw[c * 4 + 2], w3 = convw[c * 4 + 3];
        for (int t = 0; t < T_nodes; ++t) {
            float win[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                int cur = t, rem = d;
                while (rem > 0 && cur >= 0) { cur = ts.parent[cur]; --rem; }
                win[3 - d] = (cur >= 0) ? q_in[cur] : h_in[2 - rem];
            }
            const float x = w0 * win[0] + w1 * win[1] + w2 * win[2] + w3 * win[3];
            const float y = x / (1.0f + __expf(-x));
            if (part < 2) xs[part][t][i % 32][i / 32] = y;
            else vs[t][i] = y;
            if (part == 2 || (s0 && qq == 0)) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    int cur = t, rem = 2 - k;
                    while (rem > 0 && cur >= 0) { cur = ts.parent[cur]; --rem; }
                    hsnap[((size_t) t * 3 + k) * ch + c] = (cur >= 0) ? q_in[cur] : h_in[2 - rem];
                }
            }
        }
    }
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    {
        float qv[MAXT], kv[MAXT];
        for (int t = 0; t < T_nodes; ++t) {
            qv[t] = xs[0][t][tid % 32][tid / 32];
            kv[t] = xs[1][t][tid % 32][tid / 32];
            const float sqs = wsum(qv[t] * qv[t]);
            const float sks = wsum(kv[t] * kv[t]);
            if (lane == 0) {
                red[warp][t] = sqs;
                red[warp][T_nodes + t] = sks;
            }
        }
        __syncthreads();
        for (int t = 0; t < T_nodes; ++t) {
            float sq = 0.f, sk = 0.f;
#pragma unroll
            for (int w = 0; w < GDN_THREADS / 32; ++w) {
                sq += red[w][t];
                sk += red[w][T_nodes + t];
            }
            xs[0][t][tid % 32][tid / 32] = qv[t] * rsqrtf(sq + 1e-6f);
            xs[1][t][tid % 32][tid / 32] = kv[t] * rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();

    const int cl = tid >> 2, part = tid & 3, col = qq * GDN_QC + cl;
    const size_t s_off = (size_t) lv * HS * HS + (size_t) part * 32 * HS + col;
    float s[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) s[r] = S[s_off + (size_t) r * HS];
    const float scale = rsqrtf((float) HS);
    float ov[MAXT];

    for (int t = 0; t < T_nodes; ++t) {
        const int p = ts.parent[t];
        if (t > 0 && p < 0) {
#pragma unroll
            for (int r = 0; r < 32; ++r) s[r] = S[s_off + (size_t) r * HS];
        } else if (t > 0 && p != t - 1) {
            const float* sp_in = snap + (size_t) p * nv * HS * HS + s_off;
#pragma unroll
            for (int r = 0; r < 32; ++r) s[r] = sp_in[(size_t) r * HS];
        }
        const float gv = gates[t][0], bv = gates[t][1];
        float kvd0 = 0.f, kvd1 = 0.f, kvd2 = 0.f, kvd3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            kvd0 += s[r] * xs[1][t][r][part];
            kvd1 += s[r + 1] * xs[1][t][r + 1][part];
            kvd2 += s[r + 2] * xs[1][t][r + 2][part];
            kvd3 += s[r + 3] * xs[1][t][r + 3][part];
        }
        float kvd = (kvd0 + kvd1) + (kvd2 + kvd3);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 1);
        kvd += __shfl_xor_sync(0xffffffffu, kvd, 2);
        const float delta = (vs[t][cl] - gv * kvd) * bv;
        float at0 = 0.f, at1 = 0.f, at2 = 0.f, at3 = 0.f;
#pragma unroll
        for (int r = 0; r < 32; r += 4) {
            s[r] = gv * s[r] + xs[1][t][r][part] * delta;
            s[r + 1] = gv * s[r + 1] + xs[1][t][r + 1][part] * delta;
            s[r + 2] = gv * s[r + 2] + xs[1][t][r + 2][part] * delta;
            s[r + 3] = gv * s[r + 3] + xs[1][t][r + 3][part] * delta;
            at0 += s[r] * xs[0][t][r][part];
            at1 += s[r + 1] * xs[0][t][r + 1][part];
            at2 += s[r + 2] * xs[0][t][r + 2][part];
            at3 += s[r + 3] * xs[0][t][r + 3][part];
        }
        float at = (at0 + at1) + (at2 + at3);
        at += __shfl_xor_sync(0xffffffffu, at, 1);
        at += __shfl_xor_sync(0xffffffffu, at, 2);
        ov[t] = at * scale;
        float* sp_out = snap + (size_t) t * nv * HS * HS + s_off;
#pragma unroll
        for (int r = 0; r < 32; ++r) sp_out[(size_t) r * HS] = s[r];
    }

    for (int t = 0; t < T_nodes; ++t) {
        const float v = part == 0 ? ov[t] : 0.f;
        if (part == 0) o_all[(size_t) t * nv * HS + lv * HS + col] = v;
        const float ssq = wsum(v * v);
        if (lane == 0) red[warp][t] = ssq;
    }
    __syncthreads();
    if (tid < T_nodes) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < GDN_THREADS / 32; ++w) v += red[w][tid];
        sq_all[((size_t) lv * MAXT + tid) * GDN_Q + qq] = v;
    }

    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&counters[lv], 1u) == GDN_Q - 1;
    __syncthreads();
    if (!last) return;
#if !FNX_HIP
    __threadfence();
#endif
    for (int w = warp; w < 4 * T_nodes; w += GDN_THREADS / 32) {
        const int t = w / 4, b = w % 4, c = b * 32 + lane;
#if FNX_HIP
        const float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (__ldcg(sqv) + __ldcg(sqv + 1) + __ldcg(sqv + 2) + __ldcg(sqv + 3)) / (float) HS;
        const float v = __ldcg(o_all + (size_t) t * nv * HS + lv * HS + c);
#else
        const volatile float* sqv = sq_all + ((size_t) lv * MAXT + t) * GDN_Q;
        const float ms = (sqv[0] + sqv[1] + sqv[2] + sqv[3]) / (float) HS;
        const float v = ((const volatile float*) o_all)[(size_t) t * nv * HS + lv * HS + c];
#endif
        const float z = qkvz[(size_t) t * row_stride + ch + lv * HS + c];
#if FNX_27B
        const float xi = v * rsqrtf(ms + eps) * nw[c] * z / (1.0f + __expf(-z));
#else
        const float xi = v * rsqrtf(ms + eps) * nw[c] / (1.0f + __expf(-z));
#endif
        if (y32) y32[(size_t) t * nv * HS + lv * HS + c] = xi;
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float d = amax / 127.0f;
        block_q8_1& q = yq[(size_t) t * (nv * HS / 32) + lv * 4 + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        q.qs[lane] = qv;
        if (lane == 0) q.ds = make_half2(__float2half(d), __float2half(sm));
        if (tq) {
            tq[(size_t) t * nv * HS + lv * HS + b * 32 + lane] = qv;
            if (lane == 0) td[(size_t) t * (nv * HS / 32) + lv * 4 + b] = __half2float(__float2half(d));
        }
    }
    if (tid == 0) counters[lv] = 0u;
}

}  // namespace
