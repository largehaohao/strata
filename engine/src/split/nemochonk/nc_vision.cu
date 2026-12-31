// The Pixtral vision encoder on one card, from the mmproj GGUF file. Weights and activations are fp16, sums fp32. On gfx11 the products
// and the attention run on the matrix cores; other cards take the BLAS library and a plain attention kernel.
#include "nc_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "gguf.hpp"
#if defined(FNX_HIP)
#include "wmma_gemm.h"
#endif

namespace fnx::nc {

namespace {

constexpr int D        = 2048;
constexpr int FF       = 6144;
constexpr int HEADS    = 16;
constexpr int HEAD_DIM = D / HEADS;
constexpr int LAYERS   = 30;
constexpr float EPS    = 1e-5f;
constexpr int MAX_PATCHES = (VIT_MAX_SIDE / VIT_PATCH) * (VIT_MAX_SIDE / VIT_PATCH);
constexpr int PATCH_PAD = (VIT_PATCH_IN + 31) / 32 * 32;   // the matrix cores take rows of a multiple of 32
constexpr int TILE      = 64;                              // keys of one step of the attention
constexpr int Q_BLOCK   = 128;                             // queries of one block of it, a multiple of TILE
constexpr int FF_ROWS   = 2048;                            // rows of one step of the feed-forward part
constexpr float FF_SCALE = 32.0f;                          // its products go to fp16 divided by this
constexpr size_t KEPT_PICTURES = 16;                       // up to 19 MB each; an agent sends all its pictures again every turn

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision encoder: ") + what + ": " + cudaGetErrorString(e));
}
void cb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("vision encoder: ") + what + ": BLAS status " + std::to_string((int) s));
}
constexpr int round_up(int n, int to) { return (n + to - 1) / to * to; }

#if defined(FNX_HIP)
using half_t = _Float16;
#else
using half_t = __half;
#endif

// Elementwise kernels: a grid of up to 65536 blocks strides over the values.
unsigned grid_of(size_t count) { return (unsigned) std::min<size_t>((count + 255) / 256, 65536); }
#define FOR_EACH_VALUE(i, count) \
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < (count); i += (size_t) gridDim.x * 256)

static __global__ void k_vit_bf16_to_fp16(uint16_t* x, size_t count) {   // in place
    FOR_EACH_VALUE(i, count) {
        const half_t v = (half_t) __uint_as_float((uint32_t) x[i] << 16);
        reinterpret_cast<half_t*>(x)[i] = v;
    }
}

static __global__ void k_vit_to_bf16(const float* __restrict__ in, uint16_t* __restrict__ out, size_t count) {   // ties to even
    FOR_EACH_VALUE(i, count) {
        const uint32_t u = __float_as_uint(in[i]);
        out[i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

static __global__ void k_vit_to_float(const half_t* __restrict__ in, float* __restrict__ out, size_t count) {
    FOR_EACH_VALUE(i, count) out[i] = (float) in[i];
}

static __global__ void k_vit_to_half(const float* __restrict__ in, half_t* __restrict__ out, size_t rows, int cols, int stride) {   // zeros behind `cols`
    FOR_EACH_VALUE(i, rows * stride) {
        const int c = (int) (i % stride);
        out[i] = (half_t) (c < cols ? in[i / stride * cols + c] : 0.0f);
    }
}

static __global__ void k_vit_add(float* __restrict__ x, const float* __restrict__ y, float scale, size_t count) {
    FOR_EACH_VALUE(i, count) x[i] += scale * y[i];
}

static __global__ void k_vit_swiglu(const float* __restrict__ a, const float* __restrict__ b, half_t* __restrict__ out, size_t count) {
    FOR_EACH_VALUE(i, count) out[i] = (half_t) (a[i] / (1.0f + expf(-a[i])) * b[i] * (1.0f / FF_SCALE));
}

static __global__ void k_vit_gelu(const float* __restrict__ in, half_t* __restrict__ out, size_t count) {   // the tanh form
    FOR_EACH_VALUE(i, count) {
        const float x = in[i];
        out[i] = (half_t) (0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))));
    }
}

template <typename T>
static __global__ void k_vit_rmsnorm(const float* x, const float* __restrict__ w, T* y) {   // a block per row of D; y may be x
    __shared__ float red[256];
    const float* in = x + (size_t) blockIdx.x * D;
    T* out = y + (size_t) blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) ss += in[i] * in[i];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float) D + EPS);
    for (int i = threadIdx.x; i < D; i += 256) out[i] = (T) (in[i] * inv * w[i]);
}

// 2 x 2 patches side by side: [2 gh][2 gw][D] -> [gh gw][D][4]
static __global__ void k_vit_unfold(const half_t* __restrict__ x, int gw, half_t* __restrict__ out) {
    const int cell = blockIdx.x, y = 2 * (cell / gw), z = 2 * (cell % gw);
    for (int e = threadIdx.x; e < 4 * D; e += 256) {
        out[(size_t) cell * 4 * D + e] = x[((size_t) (y + ((e >> 1) & 1)) * (2 * gw) + z + (e & 1)) * D + (e >> 2)];
    }
}

// The attention's inputs, head by head and padded with zeros to `rows` patches: queries and keys as [HEADS][rows][HEAD_DIM], values as
// [HEADS][rows / TILE][HEAD_DIM][TILE]. A block per patch.
enum class Part { Query, Key, Value };

// Queries and keys get their rotary position: the first half of a head turns with the row, the second with the column.
template <Part PART>
static __global__ void k_vit_heads(const float* __restrict__ x, half_t* __restrict__ out, int n, int rows, int pw) {
    const int p = blockIdx.x;
    for (int e = threadIdx.x; e < D / 2; e += 256) {
        const int head = e / (HEAD_DIM / 2), pair = e % (HEAD_DIM / 2);
        float a = 0.0f, b = 0.0f;
        if (p < n) {
            a = x[(size_t) p * D + 2 * e];
            b = x[(size_t) p * D + 2 * e + 1];
        }
        const size_t of_head = (size_t) head * rows * HEAD_DIM;
        if constexpr (PART == Part::Value) {
            half_t* v = out + of_head + (size_t) (p / TILE) * TILE * HEAD_DIM + p % TILE;
            v[2 * pair * TILE]       = (half_t) a;
            v[(2 * pair + 1) * TILE] = (half_t) b;
        } else {
            constexpr int half = HEAD_DIM / 4;
            const bool by_row = pair < half;
            const float pos = (float) (by_row ? p / pw : p % pw);
            const float freq = powf(10000.0f, -(float) (2 * (by_row ? 2 * pair : 2 * (pair - half) + 1)) / (float) HEAD_DIM);
            const float s = sinf(pos * freq), c = cosf(pos * freq);
            const float scale = PART == Part::Query ? 1.0f / sqrtf((float) HEAD_DIM) : 1.0f;
            half_t* v = out + of_head + (size_t) p * HEAD_DIM + 2 * pair;
            v[0] = (half_t) ((a * c - b * s) * scale);
            v[1] = (half_t) ((a * s + b * c) * scale);
        }
    }
}

// y[n][D] = softmax(q k^T) v in one pass over the keys: when a tile raises a query's highest score, what it has so far is scaled down.
// A block: Q_BLOCK queries of one head. Every step brings TILE keys and their values into shared memory, whose rows are 8 values
// longer than a tile so that neighbours do not meet in one bank.
struct AttnTile {
    alignas(16) half_t k[TILE][HEAD_DIM + 8];
    alignas(16) half_t v[HEAD_DIM][TILE + 8];
};
__device__ __forceinline__ void load_tile(AttnTile& t, const half_t* k, const half_t* v) {   // 256 threads, 32 keys' values and 32 of a key each
    const int kr = threadIdx.x >> 2, kc = (threadIdx.x & 3) * 32, vr = threadIdx.x >> 1, vc = (threadIdx.x & 1) * 32;
    const uint4* a = reinterpret_cast<const uint4*>(k + kr * HEAD_DIM + kc);
    const uint4* b = reinterpret_cast<const uint4*>(v + vr * TILE + vc);
    const uint4 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    uint4* ta = reinterpret_cast<uint4*>(&t.k[kr][kc]);
    uint4* tb = reinterpret_cast<uint4*>(&t.v[vr][vc]);
    ta[0] = a0; ta[1] = a1; ta[2] = a2; ta[3] = a3;
    tb[0] = b0; tb[1] = b1; tb[2] = b2; tb[3] = b3;
}

static __global__ void __launch_bounds__(256) k_vit_attend(const half_t* __restrict__ qs, const half_t* __restrict__ ks, const half_t* __restrict__ vs,
                                                           half_t* __restrict__ y, int n, int rows) {
    __shared__ AttnTile tile;
    constexpr int LANES = 8, E = HEAD_DIM / LANES;   // threads of a query, values of a head in each; so a block takes 32 queries
    const int per_head = rows / 32, head = blockIdx.x / per_head;
    const int lane = threadIdx.x % LANES, row = (blockIdx.x % per_head) * 32 + threadIdx.x / LANES;
    const size_t of_head = (size_t) head * rows * HEAD_DIM;
    float q[E], o[E], top = -3.4e38f, sum = 0.0f;
    for (int i = 0; i < E; ++i) {
        q[i] = (float) qs[of_head + (size_t) row * HEAD_DIM + lane + LANES * i];
        o[i] = 0.0f;
    }
    for (int k0 = 0; k0 < n; k0 += TILE) {
        load_tile(tile, ks + of_head + (size_t) k0 * HEAD_DIM, vs + of_head + (size_t) k0 * HEAD_DIM);
        __syncthreads();
        const int keys = min(TILE, n - k0);
        for (int k = 0; k < keys; ++k) {
            float s = 0.0f;
            for (int i = 0; i < E; ++i) s += q[i] * (float) tile.k[k][lane + LANES * i];
            for (int off = LANES / 2; off > 0; off >>= 1) s += __shfl_xor(s, off);
            if (s > top) {
                const float down = expf(top - s);
                sum *= down;
                for (int i = 0; i < E; ++i) o[i] *= down;
                top = s;
            }
            const float p = expf(s - top);
            sum += p;
            for (int i = 0; i < E; ++i) o[i] += p * (float) tile.v[lane + LANES * i][k];
        }
        __syncthreads();
    }
    if (row < n) {
        for (int i = 0; i < E; ++i) y[(size_t) row * D + head * HEAD_DIM + lane + LANES * i] = (half_t) (o[i] / sum);
    }
}

#if defined(FNX_HIP)
// The same on the gfx11 matrix cores, 16 queries in a wave. A product C = A B^T of 16 x 16 tiles takes row r of A and of B in the lanes r and
// r + 16, and leaves C[2 i + lane / 16][lane % 16] in element i. With the keys as A and the queries as B, a lane has the scores of one
// query, so the softmax needs no other lane but the one 16 further, which has the other half of the keys.
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));

static __global__ void __launch_bounds__(256) k_vit_attend_wmma(const half_t* __restrict__ qs, const half_t* __restrict__ ks, const half_t* __restrict__ vs,
                                                                half_t* __restrict__ y, int n, int rows) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ AttnTile tile;
    constexpr int J = HEAD_DIM / 16;
    const int per_head = rows / Q_BLOCK, head = blockIdx.x / per_head;
    const int lo = threadIdx.x & 15, hi = (threadIdx.x >> 4) & 1;
    const int row = (blockIdx.x % per_head) * Q_BLOCK + (threadIdx.x >> 5) * 16 + lo;
    const size_t of_head = (size_t) head * rows * HEAD_DIM;
    const auto fragment = [](const half_t* p) {
        struct { uint4 a, b; } v{reinterpret_cast<const uint4*>(p)[0], reinterpret_cast<const uint4*>(p)[1]};
        return __builtin_bit_cast(h16, v);
    };
    const auto other_half = [](uint32_t v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false); };
    const auto other_half_f = [&](float v) { return __uint_as_float(other_half(__float_as_uint(v))); };

    h16 q[J];
    f8 o[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        q[j] = fragment(qs + of_head + (size_t) row * HEAD_DIM + 16 * j);
        o[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    float top = -3.4e38f, sum = 0.0f;
    for (int k0 = 0; k0 < n; k0 += TILE) {
        load_tile(tile, ks + of_head + (size_t) k0 * HEAD_DIM, vs + of_head + (size_t) k0 * HEAD_DIM);
        __syncthreads();
        for (int k = 0; k < TILE; k += 16) {
            f8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < J; ++j) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fragment(&tile.k[k + lo][16 * j]), q[j], s);
            if (k0 + TILE > n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (k0 + k + 2 * i + hi >= n) s[i] = -3.4e38f;
            }
            float best = s[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) best = fmaxf(best, s[i]);
            best = fmaxf(best, other_half_f(best));
            if (best > top) {
                const float down = expf(top - best);
                sum *= down;
#pragma unroll
                for (int j = 0; j < J; ++j) o[j] *= down;
                top = best;
            }
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const half_t p = (half_t) expf(s[i] - top);
                sum += (float) p;
                w[i] = (uint32_t) __builtin_bit_cast(uint16_t, p) << (16 * hi);
                w[i] |= other_half(w[i]);
            }
            const h16 p = __builtin_bit_cast(h16, w);
#pragma unroll
            for (int j = 0; j < J; ++j) o[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fragment(&tile.v[16 * j + lo][k]), p, o[j]);
        }
        __syncthreads();
    }
    const float inv = 1.0f / (sum + other_half_f(sum));
    if (row < n) {
#pragma unroll
        for (int j = 0; j < J; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) y[(size_t) row * D + head * HEAD_DIM + 16 * j + 2 * i + hi] = (half_t) (o[j][i] * inv);
    }
#endif
}
#endif

}  // namespace

struct NcVision::Gpu {
    struct Layer { const Tensor *q, *k, *v, *o, *gate, *up, *down; size_t ln1, ln2; };
    struct Slot { uint16_t* w = nullptr; cudaEvent_t here = nullptr, done = nullptr; };   // a matrix on the card

    Gguf file;
    int dev;
    bool wmma = false;
    cudaStream_t s = nullptr, up = nullptr;                 // the work, the weights on their way
    cublasHandle_t blas = nullptr;                          // without wmma
    std::vector<float> norm_values;                         // of all layers, for norms
    float *hid = nullptr, *t = nullptr, *norms = nullptr;   // lent: [MAX_PATCHES][D], [2][FF_ROWS][FF], [N_NORMS][D]
    half_t *x = nullptr, *heads = nullptr, *spare = nullptr;   // [MAX_PATCHES][D], the attention's three inputs, a product without wmma
    Slot slots[3];
    int next = 0;
    const Tensor *patch, *merge, *in, *out;
    size_t ln_pre, ln_post;                                 // rows of norms
    std::vector<Layer> layers;

    Gpu(const std::string& path, int dev_) : file(path), dev(dev_) {
        if (!file.has_key("clip.projector_type") || file.s("clip.projector_type") != "pixtral") throw std::runtime_error("not a Pixtral vision projector");
        auto expect = [&](const char* key, int64_t v) {
            if (!file.has(key) || file.i(key) != v) throw std::runtime_error(std::string(key) + " is not " + std::to_string(v));
        };
        expect("clip.vision.embedding_length", D);
        expect("clip.vision.feed_forward_length", FF);
        expect("clip.vision.block_count", LAYERS);
        expect("clip.vision.attention.head_count", HEADS);
        expect("clip.vision.patch_size", VIT_PATCH);
        expect("clip.vision.spatial_merge_size", 2);
        expect("clip.vision.projection_dim", N);

        ck(cudaSetDevice(dev), "cudaSetDevice");
#if defined(FNX_HIP)
        wmma = strata_wmma_gfx11_device();
#endif
        auto norm = [&](const std::string& name) {
            const Tensor& e = file.t(name);
            if (e.type != T_F32 || e.nbytes != D * sizeof(float)) throw std::runtime_error(name + ": unexpected type or size");
            const auto* v = reinterpret_cast<const float*>(e.data);
            norm_values.insert(norm_values.end(), v, v + D);
            return norm_values.size() / D - 1;
        };
        auto matrix = [&](const std::string& name, int n_in, int n_out, uint32_t type) {
            const Tensor& e = file.t(name);
            const size_t count = (size_t) n_in * n_out;
            if (e.type != type || e.nbytes != count * (type == T_F32 ? 4 : 2)) throw std::runtime_error(name + ": unexpected type or size");
            return &e;
        };
        patch   = matrix("v.patch_embd.weight", VIT_PATCH_IN, D, T_F32);
        merge   = matrix("mm.patch_merger.weight", 4 * D, D, T_F32);
        in      = matrix("mm.1.weight", D, N, T_BF16);
        out     = matrix("mm.2.weight", N, N, T_BF16);
        ln_pre  = norm("v.pre_ln.weight");
        ln_post = norm("mm.input_norm.weight");
        for (int l = 0; l < LAYERS; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            layers.push_back({matrix(p + "attn_q.weight", D, D, T_BF16), matrix(p + "attn_k.weight", D, D, T_BF16),
                              matrix(p + "attn_v.weight", D, D, T_BF16), matrix(p + "attn_out.weight", D, D, T_BF16),
                              matrix(p + "ffn_gate.weight", D, FF, T_BF16), matrix(p + "ffn_up.weight", D, FF, T_BF16),
                              matrix(p + "ffn_down.weight", FF, D, T_BF16), norm(p + "ln1.weight"), norm(p + "ln2.weight")});
        }
    }
    ~Gpu() {
        (void) cudaSetDevice(dev);
        for (Slot& w : slots) {
            if (w.here) (void) cudaEventDestroy(w.here);
            if (w.done) (void) cudaEventDestroy(w.done);
        }
        if (blas) (void) cublasDestroy(blas);
        if (up) (void) cudaStreamDestroy(up);
        if (s) (void) cudaStreamDestroy(s);
    }

    static constexpr size_t FULL = (size_t) MAX_PATCHES * D, SLOT = (size_t) FF * D, STEPS = 2 * (size_t) FF_ROWS * FF;
    static constexpr size_t IN_HEADS = 3 * (size_t) round_up(MAX_PATCHES, Q_BLOCK) * D, N_NORMS = 2 * LAYERS + 2;
    static_assert(STEPS >= FULL, "t takes a product of all patches");
    size_t memory_bytes() const {
        return (FULL + STEPS + N_NORMS * D) * sizeof(float) + (FULL + IN_HEADS + 3 * SLOT + (wmma ? 0 : FULL)) * sizeof(half_t);
    }

    // The streams come with the first picture, so that an engine that reads text only does not have them.
    void start(void* memory) {
        ck(cudaSetDevice(dev), "cudaSetDevice");
        if (!s) ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate");
        if (!up) ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
        if (!wmma && !blas) {
            cb(cublasCreate(&blas), "create");
            cb(cublasSetStream(blas, s), "set stream");
        }
        hid   = static_cast<float*>(memory);
        t     = hid + FULL;
        norms = t + STEPS;
        x     = reinterpret_cast<half_t*>(norms + N_NORMS * D);
        heads = x + FULL;
        for (int i = 0; i < 3; ++i) {
            Slot& w = slots[i];
            w.w = reinterpret_cast<uint16_t*>(heads + IN_HEADS + i * SLOT);
            if (!w.here) ck(cudaEventCreateWithFlags(&w.here, cudaEventDisableTiming), "event");
            if (!w.done) ck(cudaEventCreateWithFlags(&w.done, cudaEventDisableTiming), "event");
        }
        spare = heads + IN_HEADS + 3 * SLOT;
        ck(cudaMemcpyAsync(norms, norm_values.data(), norm_values.size() * sizeof(float), cudaMemcpyHostToDevice, s), "norms");
    }

    // Brings a bf16 matrix to the card as fp16, while the work queued before is still running. The caller gives the slot back with done().
    Slot& weights(const Tensor* m) {
        Slot& w = slots[next];
        next = (next + 1) % 3;
        ck(cudaEventSynchronize(w.done), "wait for a slot");
        ck(cudaMemcpyAsync(w.w, m->data, m->nbytes, cudaMemcpyHostToDevice, up), "weights");
        ck(cudaEventRecord(w.here, up), "event");
        ck(cudaStreamWaitEvent(s, w.here, 0), "event");
        k_vit_bf16_to_fp16<<<grid_of(m->nbytes / 2), 256, 0, s>>>(w.w, m->nbytes / 2);
        return w;
    }
    void done(Slot& w) { ck(cudaEventRecord(w.done, s), "event"); }

    // y[rows][n_out] = a[rows][n_in] * W^T
    void mul(const uint16_t* w, int n_in, int n_out, const half_t* a, int rows, float* y) {
#if defined(FNX_HIP)
        if (wmma) {
            const auto* a16 = reinterpret_cast<const uint16_t*>(a);
            if (strata_pf_gemm_f16_ld(a16, n_in, w, n_in, y, rows, n_out, n_in, n_out, 0.0f, s)) return;
            if (strata_wmma_gemm_f16(a16, w, y, rows, n_out, n_in, n_out, 0.0f, s)) return;   // few rows
            throw std::runtime_error("vision encoder: the matrix product did not start");
        }
#endif
        const float one = 1.0f, zero = 0.0f;
        cb(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one, w, CUDA_R_16F, n_in, a, CUDA_R_16F, n_in, &zero,
                        spare, CUDA_R_16F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gemm");
        const size_t count = (size_t) rows * n_out;
        k_vit_to_float<<<grid_of(count), 256, 0, s>>>(spare, y, count);
    }
    void mul(const Tensor* m, int n_in, int n_out, const half_t* a, int rows, float* y) {
        Slot& w = weights(m);
        mul(w.w, n_in, n_out, a, rows, y);
        done(w);
    }
    // An fp32 matrix, whose rows get zeros up to `stride`. It passes through t and goes to `to`.
    const uint16_t* weights32(const Tensor* m, int cols, int stride, half_t* to) {
        const size_t rows = m->nbytes / sizeof(float) / cols;
        ck(cudaMemcpyAsync(t, m->data, m->nbytes, cudaMemcpyHostToDevice, s), "weights");
        k_vit_to_half<<<grid_of(rows * stride), 256, 0, s>>>(t, to, rows, cols, stride);
        return reinterpret_cast<const uint16_t*>(to);
    }

    // x[n][D] = the attention's output for x
    void attend(const Layer& l, int n, int pw) {
        const int rows = round_up(n, Q_BLOCK);
        half_t *const k = heads, *const v = k + (size_t) rows * D, *const q = v + (size_t) rows * D;
        mul(l.k, D, D, x, n, t);
        k_vit_heads<Part::Key><<<rows, 256, 0, s>>>(t, k, n, rows, pw);
        mul(l.v, D, D, x, n, t);
        k_vit_heads<Part::Value><<<rows, 256, 0, s>>>(t, v, n, rows, pw);
        mul(l.q, D, D, x, n, t);
        k_vit_heads<Part::Query><<<rows, 256, 0, s>>>(t, q, n, rows, pw);
#if defined(FNX_HIP)
        if (wmma) {
            k_vit_attend_wmma<<<HEADS * (rows / Q_BLOCK), 256, 0, s>>>(q, k, v, x, n, rows);
            return;
        }
#endif
        k_vit_attend<<<HEADS * (rows / 32), 256, 0, s>>>(q, k, v, x, n, rows);
    }

    // False: cancelled. Nothing runs in `memory` any more when this returns or throws.
    bool encode(void* memory, const std::vector<float>& patches, int gh, int gw, const std::atomic<bool>& cancel, std::vector<uint16_t>& rows) {
        struct Idle {
            ~Idle() { (void) cudaDeviceSynchronize(); }
        } idle;
        start(memory);
        const int n = 4 * gh * gw, cells = gh * gw;
        const size_t values = (size_t) n * D;

        ck(cudaMemcpyAsync(t, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice, s), "patches");
        k_vit_to_half<<<grid_of((size_t) n * PATCH_PAD), 256, 0, s>>>(t, x, n, VIT_PATCH_IN, PATCH_PAD);
        mul(weights32(patch, VIT_PATCH_IN, PATCH_PAD, heads), PATCH_PAD, D, x, n, hid);
        k_vit_rmsnorm<float><<<n, 256, 0, s>>>(hid, norms + ln_pre * D, hid);
        for (const Layer& l : layers) {
            if (cancel.load(std::memory_order_acquire)) return false;
            k_vit_rmsnorm<half_t><<<n, 256, 0, s>>>(hid, norms + l.ln1 * D, x);
            attend(l, n, 2 * gw);
            mul(l.o, D, D, x, n, t);
            k_vit_add<<<grid_of(values), 256, 0, s>>>(hid, t, 1.0f, values);

            k_vit_rmsnorm<half_t><<<n, 256, 0, s>>>(hid, norms + l.ln2 * D, x);
            Slot &gate = weights(l.gate), &up_w = weights(l.up), &down = weights(l.down);
            float* const t2 = t + (size_t) FF_ROWS * FF;
            for (int r = 0; r < n; r += FF_ROWS) {
                const int m = std::min(FF_ROWS, n - r);
                const half_t* from = x + (size_t) r * D;
                mul(gate.w, D, FF, from, m, t);
                mul(up_w.w, D, FF, from, m, t2);
                k_vit_swiglu<<<grid_of((size_t) m * FF), 256, 0, s>>>(t, t2, heads, (size_t) m * FF);
                mul(down.w, FF, D, heads, m, t);
                k_vit_add<<<grid_of((size_t) m * D), 256, 0, s>>>(hid + (size_t) r * D, t, FF_SCALE, (size_t) m * D);
            }
            done(gate);
            done(up_w);
            done(down);
        }
        const size_t n_out = (size_t) cells * N;
        k_vit_rmsnorm<half_t><<<n, 256, 0, s>>>(hid, norms + ln_post * D, x);
        k_vit_unfold<<<cells, 256, 0, s>>>(x, gw, heads);
        mul(weights32(merge, 4 * D, 4 * D, heads + values), 4 * D, D, heads, cells, t);
        k_vit_to_half<<<grid_of((size_t) cells * D), 256, 0, s>>>(t, x, cells, D, D);
        mul(in, D, N, x, cells, t);
        k_vit_gelu<<<grid_of(n_out), 256, 0, s>>>(t, x, n_out);
        mul(out, N, N, x, cells, t);
        k_vit_to_bf16<<<grid_of(n_out), 256, 0, s>>>(t, reinterpret_cast<uint16_t*>(x), n_out);
        rows.resize(n_out);
        ck(cudaMemcpyAsync(rows.data(), x, n_out * sizeof(uint16_t), cudaMemcpyDeviceToHost, s), "rows");
        ck(cudaStreamSynchronize(s), "encode");
        ck(cudaGetLastError(), "encode");
        return true;
    }
};

NcVision::NcVision(const std::string& mmproj, int dev) {
    try {
        gpu_ = std::make_unique<Gpu>(mmproj, dev);
    } catch (const std::exception& e) {
        throw std::runtime_error("--mmproj " + mmproj + ": " + e.what());
    }
}

size_t NcVision::memory_bytes() const { return gpu_->memory_bytes(); }

NcVision::~NcVision() {
    if (rows_) (void) cudaFreeHost(rows_);
}

bool NcVision::open(const std::vector<std::string>& files, const std::atomic<bool>& cancel, void* memory, std::vector<Picture>& out) {
    out.clear();
    size_t used = 0;
    for (const std::string& path : files) {
        std::ifstream f(path, std::ios::binary);
        const std::vector<uint8_t> file{std::istreambuf_iterator<char>(f), {}};
        if (!f || file.empty()) throw std::runtime_error("the picture file could not be opened");
        uint64_t hash = 14695981039346656037ULL;
        for (uint8_t v : file) hash = (hash ^ v) * 1099511628211ULL;

        const auto it = std::find_if(kept_.begin(), kept_.end(), [&](const Kept& k) { return k.pic.hash == hash; });
        if (it != kept_.end()) {
            kept_.splice(kept_.begin(), kept_, it);
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            Kept k;
            k.pic.hash = hash;
            const std::vector<float> patches = read_picture(file, k.pic.gh, k.pic.gw);
            if (!gpu_->encode(memory, patches, k.pic.gh, k.pic.gw, cancel, k.rows)) return false;
            std::fprintf(stderr, "nemochonk: read a picture of %d x %d cells in %.2f s\n", k.pic.gw, k.pic.gh,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            kept_.push_front(std::move(k));
            if (kept_.size() > KEPT_PICTURES) kept_.pop_back();
        }
        const Kept& k = kept_.front();
        if (used + k.rows.size() > rows_cap_) {
            const size_t cap = std::max(used + k.rows.size(), 2 * rows_cap_);
            uint16_t* p = nullptr;
            ck(cudaHostAlloc((void**) &p, cap * sizeof(uint16_t), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc(rows)");
            std::copy(rows_, rows_ + used, p);
            if (rows_) (void) cudaFreeHost(rows_);
            rows_ = p;
            rows_cap_ = cap;
        }
        std::copy(k.rows.begin(), k.rows.end(), rows_ + used);
        used += k.rows.size();
        out.push_back(k.pic);
    }
    return true;
}

}  // namespace fnx::nc
