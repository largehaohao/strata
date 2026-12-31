// The picture encoder on the matrix units (WMMA) of gfx11 cards, for the split engine: the layers of engine/src/glimmer's tower with
// FP16 activations and weights. Q8_0 matrices stay on the card as the file has them and are unpacked right before their product.
// With two cards each takes half of the attention windows; only the layers that attend to the whole picture exchange keys and values.
// Any other card, type or shape, and a failed allocation, goes to the tower of engine/src/glimmer.
#define encode_tower encode_tower_fp32
#define clear_cache  clear_cache_fp32
#include "../../glimmer/hip/glimmer_vision_hip.cu"
#undef encode_tower
#undef clear_cache

#include <array>

#include "../../prefill/wmma_gemm.h"

namespace strata::glimmer::vision_cuda {

namespace {

constexpr int V_HEAD = 96;      // the only head width k_vit_attention is written for
constexpr int V_TILE = 16;      // rows of a WMMA tile: windows start at multiples of it, and their last tile is filled up
constexpr int V_MIN_ROWS = 64;  // what the matrix kernels take
constexpr int GGML_Q8_0 = 8;

using half = _Float16;
using h16  = _Float16 __attribute__((ext_vector_type(16)));
using f8   = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ h16 load_h16(const half* p) {
    h16 v;
    __builtin_memcpy(&v, p, 32);
    return v;
}
__device__ __forceinline__ half to_half(float x) { return (half) fminf(fmaxf(x, -65504.0f), 65504.0f); }
__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)); }

// Weights as stored (Q8_0 blocks, or BF16) -> FP16. Grid: ceil(n / 32 / 256), Block: 256
__global__ void __launch_bounds__(256) k_vit_unpack(const uint8_t* __restrict__ src, half* __restrict__ dst, bool q8, size_t n) {
    const size_t at = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (at * 32 >= n) return;
    if (q8) {
        const uint8_t* b = src + at * 34;
        half d;
        int8_t q[32];
        __builtin_memcpy(&d, b, 2);
        __builtin_memcpy(q, b + 2, 32);
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[at * 32 + i] = (half) ((float) d * (float) q[i]);
    } else {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(src) + at * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[at * 32 + i] = to_half(bf16_u16_to_f32(b[i]));
    }
}

// This card's rows out of the picture's raster order; filled-up rows are zero. Grid: rows, Block: 256
__global__ void __launch_bounds__(256) k_vit_rows(const float* __restrict__ from, float* __restrict__ x, const int* __restrict__ raster, int H) {
    const int r = raster[blockIdx.x];
    for (int i = threadIdx.x; i < H; i += 256) x[(size_t) blockIdx.x * H + i] = r < 0 ? 0.0f : from[(size_t) r * H + i];
}

__device__ __forceinline__ float vit_row_sum(float v, float (&part)[8]) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += part[i];
    __syncthreads();
    return sum;
}

// x += y + bias (without y: nothing), then out = LayerNorm(x) * w + b. Grid: rows, Block: 256
__global__ void __launch_bounds__(256) k_vit_add_norm(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias,
                                                      const float* __restrict__ w, const float* __restrict__ b, half* __restrict__ out, int H, float eps) {
    __shared__ float part[8];
    float* xr = x + (size_t) blockIdx.x * H;
    const float* yr = y ? y + (size_t) blockIdx.x * H : nullptr;
    float sum = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        if (yr) xr[i] += yr[i] + bias[i];
        sum += xr[i];
    }
    const float mean = vit_row_sum(sum, part) / (float) H;
    for (int i = threadIdx.x; i < H; i += 256) sq += (xr[i] - mean) * (xr[i] - mean);
    const float inv = 1.0f / sqrtf(vit_row_sum(sq, part) / (float) H + eps);
    for (int i = threadIdx.x; i < H; i += 256) out[(size_t) blockIdx.x * H + i] = to_half((xr[i] - mean) * inv * w[i] + b[i]);
}

// out = gelu(y + bias). Grid: ceil(n / 1024), Block: 256; N is a multiple of 4
__global__ void __launch_bounds__(256) k_vit_gelu(const float* __restrict__ y, const float* __restrict__ bias, half* __restrict__ out, int N, size_t n) {
    const size_t at = ((size_t) blockIdx.x * 256 + threadIdx.x) * 4;
    if (at >= n) return;
    const int col = (int) (at % (size_t) N);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[at + i] = to_half(gelu(y[at + i] + (bias ? bias[col + i] : 0.0f)));
}

// y = [rows, Q K V] -> q and k with their bias and the 2D RoPE (first half of a head by column, second by row), and v with its bias
// key-transposed: v[tile][dim][16 keys]. q starts at this card's first row, k and v at the picture's. Grid: rows, Block: 256
__global__ void __launch_bounds__(256) k_vit_qkv(const float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ rcos,
                                                 const float* __restrict__ rsin, const int* __restrict__ raster, int row0, int H, int grid_w,
                                                 half* __restrict__ q, half* __restrict__ k, half* __restrict__ v) {
    constexpr int quarter = V_HEAD / 4;
    const int row = blockIdx.x, at_row = row0 + row, r = max(raster[row], 0);
    const float* yr = y + (size_t) row * 3 * H;
    half* vr = v + (size_t) (at_row / V_TILE) * V_TILE * H + at_row % V_TILE;
    for (int p = threadIdx.x; p < H / 2; p += 256) {
        const int in_head = p % (2 * quarter);
        const int at = (in_head < quarter ? r % grid_w : r / grid_w) * quarter + in_head % quarter;
        const float c = rcos[at], s = rsin[at];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float a = yr[m * H + 2 * p] + bias[m * H + 2 * p], b = yr[m * H + 2 * p + 1] + bias[m * H + 2 * p + 1];
            half* to = m == 0 ? q + (size_t) row * H + 2 * p : k + (size_t) at_row * H + 2 * p;
            to[0] = to_half(a * c - b * s);
            to[1] = to_half(a * s + b * c);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) vr[(2 * p + i) * V_TILE] = to_half(yr[2 * H + 2 * p + i] + bias[2 * H + 2 * p + i]);
    }
}

// Attention of 16 query rows of one head over the key tiles span[tile], one wave32, everything in registers. Lane l holds query row
// l & 15 and every second key, its twin l ^ 16 the others. live: a bit per key, clear for the filled-up rows.
// Grid: (query tiles, heads), Block: 32
__global__ void __launch_bounds__(32) k_vit_attention(const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
                                                      half* __restrict__ out, const int2* __restrict__ span, const uint16_t* __restrict__ live,
                                                      int H, float scale) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    constexpr int DT = V_HEAD / 16;
    const int lane = threadIdx.x, lo = lane & 15, hi = lane >> 4, d0 = blockIdx.y * V_HEAD;
    const size_t row = (size_t) blockIdx.x * V_TILE + lo;
    const half* qr = q + row * H + d0;
    const half qs = (half) (scale * 1.44269504f);      // scores are base-2 logarithms from here on
    h16 qf[DT];
    f8  o[DT];
#pragma unroll
    for (int j = 0; j < DT; ++j) { qf[j] = load_h16(qr + j * 16) * qs; o[j] = f8{0, 0, 0, 0, 0, 0, 0, 0}; }
    float m = -1e30f, l = 0.0f;
    const int2 at = span[blockIdx.x];
    for (int t = at.x; t < at.y; ++t) {
        const half* kr = k + (size_t) (t * V_TILE + lo) * H + d0;
        f8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < DT; ++j) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_h16(kr + j * 16), qf[j], s);
        const uint32_t keys = live[t];
        if (keys != 0xFFFFu) {
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!(keys >> (2 * i + hi) & 1u)) s[i] = -INFINITY;
        }
        const auto twin = [](uint32_t x) { return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false); };
        float mx = s[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s[i]);
        mx = fmaxf(mx, __uint_as_float(twin(__float_as_uint(mx))));
        const float top = fmaxf(m, mx), alpha = __builtin_amdgcn_exp2f(m - top);
        m = top;
        uint32_t own[4], pw[8];
        float ps = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const half p[2] = {(half) __builtin_amdgcn_exp2f(s[2 * i] - m), (half) __builtin_amdgcn_exp2f(s[2 * i + 1] - m)};
            ps += (float) p[0] + (float) p[1];
            __builtin_memcpy(&own[i], p, 4);
        }
        l = l * alpha + ps + __uint_as_float(twin(__float_as_uint(ps)));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t oth = twin(own[i]), even = hi ? oth : own[i], odd = hi ? own[i] : oth;
            pw[2 * i]     = (even & 0xFFFFu) | (odd << 16);
            pw[2 * i + 1] = (even >> 16) | (odd & 0xFFFF0000u);
        }
        h16 pf;
        __builtin_memcpy(&pf, pw, 32);
        const half* vt = v + (size_t) t * V_TILE * H + (d0 + lo) * V_TILE;
#pragma unroll
        for (int j = 0; j < DT; ++j) o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_h16(vt + j * 256), pf, o[j] * alpha);
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    half* to = out + row * H + d0;
#pragma unroll
    for (int j = 0; j < DT; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) to[j * 16 + 2 * i + hi] = to_half(o[j][i] * inv);
#else
    __builtin_trap();
#endif
}

// M x M patches into one token, channel outermost: y[tok][c * M * M + s]. Grid: tokens, Block: 256
__global__ void __launch_bounds__(256) k_vit_merge(const half* __restrict__ x, half* __restrict__ y, const int* __restrict__ row_of, int grid_w, int H, int M) {
    const int tok = blockIdx.x, nx = grid_w / M, mm = M * M;
    for (int i = threadIdx.x; i < mm * H; i += 256) {
        const int s = i % mm;
        const int row = row_of[(tok / nx * M + s / M) * grid_w + tok % nx * M + s % M];
        y[(size_t) tok * mm * H + i] = x[(size_t) row * H + i / mm];
    }
}

struct VitCard {
    hipStream_t stream = nullptr;
    hipEvent_t  sent   = nullptr;   // its keys and values are on the other card
    hipEvent_t  read   = nullptr;   // it no longer reads those the other card sent
    std::unordered_map<const void*, uint8_t*> weights;
    std::vector<uint8_t*> blocks;   // what `weights` points into
    uint8_t*    work   = nullptr;   // of one picture
};
std::array<VitCard, 2> g_vit;

void free_vit_locked() {
    int dev = 0;
    (void) hipGetDevice(&dev);
    for (int c = 0; c < (int) g_vit.size(); ++c) {
        VitCard& card = g_vit[(size_t) c];
        if (!card.stream) continue;
        (void) hipSetDevice(c);
        (void) hipStreamSynchronize(card.stream);
        for (uint8_t* p : card.blocks) (void) hipFree(p);
        if (card.work) (void) hipFree(card.work);
        if (card.sent) (void) hipEventDestroy(card.sent);
        if (card.read) (void) hipEventDestroy(card.read);
        (void) hipStreamDestroy(card.stream);
        card = VitCard{};
    }
    (void) hipSetDevice(dev);
}

size_t stored_bytes(const TowerMatrix& m) {
    const size_t n = (size_t) m.n_in * (size_t) m.n_out;
    return m.type == GGML_Q8_0 ? n / 32 * 34 : n * 2;
}

// Card c gets its stream and the matrices it does not have yet, in one block. False: no room.
template <class HostRows>
bool vit_load(int c, const std::vector<const TowerMatrix*>& mats, size_t work_bytes, HostRows&& host_rows) {
    VitCard& card = g_vit[(size_t) c];
    if (hipSetDevice(c) != hipSuccess || !strata_wmma_gfx11_device()) return false;
    size_t need = 0;
    const auto room = [](size_t bytes) { return (bytes + 255) & ~(size_t) 255; };
    for (const TowerMatrix* m : mats) if (!card.weights.count(m->key)) need += room(stored_bytes(*m));
    if (need && query_free_vram() < need + work_bytes + kStreamReserveBytes) return false;
    if (!card.stream && (hipStreamCreateWithFlags(&card.stream, hipStreamNonBlocking) != hipSuccess || hipEventCreateWithFlags(&card.sent, hipEventDisableTiming) != hipSuccess ||
                         hipEventCreateWithFlags(&card.read, hipEventDisableTiming) != hipSuccess)) return false;
    if (!need) return true;
    uint8_t* block = nullptr;
    if (hipMalloc(&block, need) != hipSuccess) return false;
    size_t at = 0;
    std::vector<std::pair<const void*, uint8_t*>> loaded;
    for (const TowerMatrix* m : mats) {
        if (card.weights.count(m->key)) continue;
        const void* rows = m->type == GGML_Q8_0 ? m->key : host_rows(*m);
        if (!rows || hipMemcpy(block + at, rows, stored_bytes(*m), hipMemcpyHostToDevice) != hipSuccess) { (void) hipFree(block); return false; }
        loaded.emplace_back(m->key, block + at);
        at += room(stored_bytes(*m));
    }
    card.weights.insert(loaded.begin(), loaded.end());
    card.blocks.push_back(block);
    return true;
}

// The picture's rows as the cards hold them: window after window, each filled up to whole tiles.
struct VitRows {
    std::vector<int>      raster;    // [rows] the patch, -1: filled up
    std::vector<int>      row_of;    // [patches]
    std::vector<uint16_t> live;      // [tiles]
    std::vector<int2>     window;    // [tiles] the key tiles of its window
    int split = 0;                   // the second card's first row
};

VitRows vit_rows(int grid_w, int grid_h, int cards) {
    constexpr int kWin = 32;
    VitRows v;
    v.row_of.resize((size_t) grid_w * (size_t) grid_h);
    std::vector<int> starts;
    const bool windows = grid_w > kWin || grid_h > kWin;
    const int step_w = windows ? kWin : grid_w, step_h = windows ? kWin : grid_h;
    for (int wy = 0; wy < grid_h; wy += step_h) {
        for (int wx = 0; wx < grid_w; wx += step_w) {
            const int first = (int) v.raster.size();
            starts.push_back(first);
            for (int y = wy; y < std::min(grid_h, wy + step_h); ++y)
                for (int x = wx; x < std::min(grid_w, wx + step_w); ++x) {
                    v.row_of[(size_t) (y * grid_w + x)] = (int) v.raster.size();
                    v.raster.push_back(y * grid_w + x);
                }
            while (v.raster.size() % V_TILE) v.raster.push_back(-1);
            const int2 span = make_int2(first / V_TILE, (int) v.raster.size() / V_TILE);
            v.window.resize(v.raster.size() / V_TILE, span);
        }
    }
    const int rows = (int) v.raster.size();
    v.live.resize((size_t) rows / V_TILE);
    for (int r = 0; r < rows; ++r) if (v.raster[(size_t) r] >= 0) v.live[(size_t) (r / V_TILE)] |= (uint16_t) (1u << (r % V_TILE));
    v.split = rows;
    if (cards > 1 && rows >= 8 * V_MIN_ROWS) {     // a smaller picture spends its time on the exchange
        if (!windows) starts = {rows / 2 / V_TILE * V_TILE};
        for (int s : starts) if (s >= V_MIN_ROWS && rows - s >= V_MIN_ROWS && std::abs(2 * s - rows) < std::abs(2 * v.split - rows)) v.split = s;
    }
    return v;
}

int vit_cards() {
    static const int n = [] {
        int count = 0, there = 0, back = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count < 2) return 1;
        if (hipDeviceCanAccessPeer(&there, 0, 1) != hipSuccess || hipDeviceCanAccessPeer(&back, 1, 0) != hipSuccess || !there || !back) return 1;
        for (int c = 0; c < 2; ++c) { (void) hipSetDevice(c); (void) hipDeviceEnablePeerAccess(1 - c, 0); }
        (void) hipGetLastError();
        return 2;
    }();
    return n;
}

struct VitDone : std::exception {};   // a step failed or the request was cancelled

} // namespace

void clear_cache() {
    clear_cache_fp32();
    std::lock_guard<std::mutex> lock(g_vis_mu);
    free_vit_locked();
}

// True: done. False: not possible here, nothing is left running.
static bool encode_wmma(const TowerView& tw, const float* x_host, float* emb_host,
                        const std::function<const uint16_t*(const TowerMatrix&)>& host_rows, const std::function<bool()>& stop) {
    const int H = tw.n_embd, I = tw.n_ff, M = tw.merge, P = tw.grid_w * tw.grid_h, n_tok = P / (M * M);
    if (H != tw.n_head * V_HEAD || H % 64 || I % 64 || I < 1024 || H < 1024) return false;
    for (const TowerMatrix& m : tw.mm) if (m.n_in % 64 || m.n_out < 1024) return false;
    const int tok_rows = std::max(n_tok, V_MIN_ROWS);

    std::vector<const TowerMatrix*> layers, all;
    for (int l = 0; l < tw.n_layers; ++l) {
        const TowerLayer& L = tw.layers[l];
        for (const TowerMatrix* m : {&L.q, &L.k, &L.v, &L.out, &L.up, &L.down}) layers.push_back(m);
    }
    all = layers;
    for (const TowerMatrix& m : tw.mm) all.push_back(&m);

    // Vectors of all layers and this picture's RoPE table.
    std::vector<float> vecs;
    const auto put = [&](const float* v, int n) { const size_t at = vecs.size(); vecs.insert(vecs.end(), v, v + n); return at; };
    const int rope_n = std::max(tw.grid_w, tw.grid_h) * (V_HEAD / 4);
    const size_t v_cos = put(tw.rope_cos, rope_n), v_sin = put(tw.rope_sin, rope_n), v_post = put(tw.post_w, H);
    put(tw.post_b, H);
    const size_t v_layers = vecs.size();
    for (int l = 0; l < tw.n_layers; ++l) {
        const TowerLayer& L = tw.layers[l];
        for (const float* v : {L.ln1_w, L.ln1_b, L.ln2_w, L.ln2_b, L.q.bias, L.k.bias, L.v.bias, L.out.bias, L.down.bias}) put(v, H);
        put(L.up.bias, I);
    }

    std::lock_guard<std::mutex> lock(g_vis_mu);
    size_t unpacked = 3 * (size_t) H * H;
    for (const TowerMatrix* m : all) unpacked = std::max(unpacked, (size_t) m->n_in * (size_t) m->n_out);

    struct Work {
        int lo = 0, rows = 0;
        float *x, *y, *vec;
        half *a, *w, *q, *k, *v, *mat;
        int *raster, *row_of;
        int2 *window, *whole;
        uint16_t* live;
        size_t bytes = 0;
    };
    const auto plan = [&](const VitRows& r, int c, uint8_t* base) {
        Work w;
        const int total = (int) r.raster.size();
        w.lo = c ? r.split : 0;
        w.rows = (c ? total : r.split) - w.lo;
        size_t at = 0;
        const auto take = [&](auto*& p, size_t n) { p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at); at = (at + n * sizeof(*p) + 255) & ~(size_t) 255; };
        const size_t own = (size_t) w.rows, full = std::max((size_t) total, (size_t) tok_rows * M * M);
        take(w.x, own * H);
        take(w.y, std::max({own * std::max(I, 3 * H), (size_t) P * H, (size_t) tok_rows * tw.mm[2].n_out, (size_t) tok_rows * tw.mm[0].n_out}));
        take(w.vec, vecs.size());
        take(w.a, own * H);
        take(w.w, std::max(own * I, full * H));
        take(w.q, own * H);
        take(w.k, full * H);
        take(w.v, std::max(full * H, (size_t) tok_rows * tw.mm[0].n_out));
        take(w.mat, unpacked);
        take(w.raster, (size_t) total);
        take(w.row_of, (size_t) P);
        take(w.window, r.window.size());
        take(w.whole, r.window.size());
        take(w.live, r.live.size());
        w.bytes = at;
        return w;
    };

    // Two cards when both have the room, else the first one.
    int cards = vit_cards();
    VitRows rows = vit_rows(tw.grid_w, tw.grid_h, cards);
    if (cards == 2 && (rows.split == (int) rows.raster.size() || !vit_load(1, layers, plan(rows, 1, nullptr).bytes, host_rows))) {
        cards = 1;
        rows = vit_rows(tw.grid_w, tw.grid_h, 1);
    }
    if (!vit_load(0, all, plan(rows, 0, nullptr).bytes, host_rows)) return false;

    std::array<Work, 2> work;
    struct FreeWork {
        ~FreeWork() {
            for (int c = 0; c < 2; ++c) {
                if (!g_vit[(size_t) c].work) continue;
                (void) hipSetDevice(c);
                (void) hipStreamSynchronize(g_vit[(size_t) c].stream);
            }
            for (int c = 0; c < 2; ++c) if (g_vit[(size_t) c].work) { (void) hipSetDevice(c); (void) hipFree(g_vit[(size_t) c].work); g_vit[(size_t) c].work = nullptr; }
            (void) hipSetDevice(0);
        }
    } free_work;
    for (int c = 0; c < cards; ++c) {
        VitCard& card = g_vit[(size_t) c];
        if (hipSetDevice(c) != hipSuccess || hipMalloc(&card.work, plan(rows, c, nullptr).bytes) != hipSuccess) { card.work = nullptr; return false; }
        work[(size_t) c] = plan(rows, c, card.work);
    }

    const auto ck = [](hipError_t e) { if (e != hipSuccess) throw VitDone{}; };
    const auto each = [&](auto&& f) {
        for (int c = 0; c < cards; ++c) { ck(hipSetDevice(c)); f(c, g_vit[(size_t) c], work[(size_t) c]); }
    };
    const auto product = [&](VitCard& card, Work& w, std::initializer_list<const TowerMatrix*> mats, const half* x, int T) {
        size_t at = 0;
        int n_out = 0;
        for (const TowerMatrix* m : mats) {
            const size_t n = (size_t) m->n_in * (size_t) m->n_out;
            k_vit_unpack<<<(unsigned) ((n / 32 + 255) / 256), 256, 0, card.stream>>>(card.weights.at(m->key), w.mat + at, m->type == GGML_Q8_0, n);
            at += n;
            n_out += m->n_out;
        }
        const int n_in = (*mats.begin())->n_in;
        if (!strata_pf_gemm96_f16_ld(reinterpret_cast<const uint16_t*>(x), n_in, reinterpret_cast<const uint16_t*>(w.mat), n_in, w.y, T, n_out, n_in, n_out, card.stream)) throw VitDone{};
    };
    const auto gelu_of = [&](VitCard& card, const float* y, const float* bias, half* out, int N, int T) {
        const size_t n = (size_t) N * (size_t) T;
        k_vit_gelu<<<(unsigned) ((n + 1023) / 1024), 256, 0, card.stream>>>(y, bias, out, N, n);
    };
    // This card's rows of `buf` to the other card, once that one is done with the last ones it got.
    const auto send = [&](int c, VitCard& card, std::initializer_list<half* Work::*> bufs) {
        ck(hipStreamWaitEvent(card.stream, g_vit[(size_t) (1 - c)].read, 0));
        const Work& w = work[(size_t) c];
        const size_t at = (size_t) w.lo * H, n = (size_t) w.rows * H;
        for (half* Work::* buf : bufs) ck(hipMemcpyAsync(work[(size_t) (1 - c)].*buf + at, w.*buf + at, n * sizeof(half), hipMemcpyDeviceToDevice, card.stream));
        ck(hipEventRecord(card.sent, card.stream));
    };

    try {
        const int tiles = (int) rows.live.size();
        const std::vector<int2> whole((size_t) tiles, make_int2(0, tiles));
        each([&](int, VitCard& card, Work& w) {
            const auto up = [&](auto* to, const auto* from, size_t n) { ck(hipMemcpyAsync(to, from, n * sizeof(*to), hipMemcpyHostToDevice, card.stream)); };
            up(w.y, x_host, (size_t) P * H);
            up(w.vec, vecs.data(), vecs.size());
            up(w.raster, rows.raster.data(), rows.raster.size());
            up(w.row_of, rows.row_of.data(), rows.row_of.size());
            up(w.window, rows.window.data(), rows.window.size());
            up(w.whole, whole.data(), whole.size());
            up(w.live, rows.live.data(), rows.live.size());
            k_vit_rows<<<(unsigned) w.rows, 256, 0, card.stream>>>(w.y, w.x, w.raster + w.lo, H);
            ck(hipEventRecord(card.read, card.stream));
        });
        const float scale = 1.0f / std::sqrt((float) V_HEAD);
        for (int l = 0; l < tw.n_layers; ++l) {
            const TowerLayer& L = tw.layers[l];
            const size_t at = v_layers + (size_t) l * (size_t) (9 * H + I);
            const bool global = rows.window[0].y == tiles || (l + 1) % 4 == 0 || l == tw.n_layers - 1;
            each([&](int c, VitCard& card, Work& w) {
                const float* lv = w.vec + at;     // the last layer's product is still in y; its bias lies H + I in front of this layer's vectors
                k_vit_add_norm<<<(unsigned) w.rows, 256, 0, card.stream>>>(w.x, l ? w.y : nullptr, l ? lv - (H + I) : nullptr, lv, lv + H, w.a, H, tw.eps);
                product(card, w, {&L.q, &L.k, &L.v}, w.a, w.rows);
                k_vit_qkv<<<(unsigned) w.rows, 256, 0, card.stream>>>(w.y, lv + 4 * H, w.vec + v_cos, w.vec + v_sin, w.raster + w.lo, w.lo, H, tw.grid_w, w.q, w.k, w.v);
                if (global && cards == 2) send(c, card, {&Work::k, &Work::v});
            });
            each([&](int c, VitCard& card, Work& w) {
                const float* lv = w.vec + at;
                if (global && cards == 2) ck(hipStreamWaitEvent(card.stream, g_vit[(size_t) (1 - c)].sent, 0));
                k_vit_attention<<<dim3((unsigned) (w.rows / V_TILE), (unsigned) tw.n_head), 32, 0, card.stream>>>(
                    w.q, w.k, w.v, w.a, (global ? w.whole : w.window) + w.lo / V_TILE, w.live, H, scale);
                if (global && cards == 2) ck(hipEventRecord(card.read, card.stream));
                product(card, w, {&L.out}, w.a, w.rows);
                k_vit_add_norm<<<(unsigned) w.rows, 256, 0, card.stream>>>(w.x, w.y, lv + 7 * H, lv + 2 * H, lv + 3 * H, w.a, H, tw.eps);
                product(card, w, {&L.up}, w.a, w.rows);
                gelu_of(card, w.y, lv + 9 * H, w.w, I, w.rows);
                product(card, w, {&L.down}, w.w, w.rows);
            });
            ck(hipGetLastError());
            if (l % 10 == 9) {
                if (stop()) throw VitDone{};
                each([&](int, VitCard& card, Work&) { ck(hipStreamSynchronize(card.stream)); });
            }
        }

        // The last norm goes through k, which has room for all rows; the first card does the rest.
        each([&](int c, VitCard& card, Work& w) {
            const float* down = w.vec + v_layers + (size_t) (tw.n_layers - 1) * (size_t) (9 * H + I) + 8 * H;
            if (c) ck(hipStreamWaitEvent(card.stream, g_vit[0].read, 0));
            k_vit_add_norm<<<(unsigned) w.rows, 256, 0, card.stream>>>(w.x, w.y, down, w.vec + v_post, w.vec + v_post + H, w.k + (size_t) w.lo * H, H, tw.eps);
            if (c) send(c, card, {&Work::k});
        });
        ck(hipSetDevice(0));
        VitCard& card = g_vit[0];
        Work& w = work[0];
        if (cards == 2) ck(hipStreamWaitEvent(card.stream, g_vit[1].sent, 0));
        const size_t width = (size_t) (M * M) * H;
        if (n_tok < tok_rows) ck(hipMemsetAsync(w.w + n_tok * width, 0, (tok_rows - n_tok) * width * sizeof(half), card.stream));
        k_vit_merge<<<(unsigned) n_tok, 256, 0, card.stream>>>(w.k, w.w, w.row_of, tw.grid_w, H, M);
        product(card, w, {&tw.mm[0]}, w.w, tok_rows);
        gelu_of(card, w.y, nullptr, w.v, tw.mm[0].n_out, tok_rows);
        product(card, w, {&tw.mm[1]}, w.v, tok_rows);
        gelu_of(card, w.y, nullptr, w.k, tw.mm[1].n_out, tok_rows);
        product(card, w, {&tw.mm[2]}, w.k, tok_rows);
        tower_norm<<<(unsigned) n_tok, 256, 0, card.stream>>>(w.y, nullptr, nullptr, w.y, tw.mm[2].n_out, 1e-5f);
        ck(hipGetLastError());
        ck(hipMemcpyAsync(emb_host, w.y, (size_t) n_tok * (size_t) tw.mm[2].n_out * sizeof(float), hipMemcpyDeviceToHost, card.stream));
        ck(hipStreamSynchronize(card.stream));
    } catch (const VitDone&) {
        (void) hipGetLastError();
        return false;
    }
    return true;
}

bool encode_tower(const TowerView& tw, const float* x_host, float* emb_host,
                  const std::function<const uint16_t*(const TowerMatrix&)>& host_rows, const std::function<bool()>& stop) {
    if (encode_wmma(tw, x_host, emb_host, host_rows, stop)) return true;
    return !stop() && encode_tower_fp32(tw, x_host, emb_host, host_rows, stop);
}

} // namespace strata::glimmer::vision_cuda
