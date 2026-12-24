// The tiled weight codecs of gl_fast.cuh against the CPU dequantizers, on random blocks. Needs one gfx11 card and no model.
// Per codec: the unpacked FP16 rows weight by weight, then k_tiled_wmma and k_tiled_swiglu against the product in double.
// Exit code: the number of failed checks.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "gl_fast.cuh"
#include "gguf.hpp"

using namespace fnx::gl;

namespace {
constexpr int N_IN = 2048, N_OUT = 64, ROWS = 20, N_SB = N_IN / 256;
int failed = 0;

void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); } }
template <class T> T* on_card(const std::vector<T>& v) {
    void* p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(T)));
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T*>(p);
}
template <class T> std::vector<T> on_host(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaDeviceSynchronize());       // the copy does not wait for the kernels
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
void check(const char* name, const char* what, double err, double limit) {
    const bool ok = err <= limit;
    std::printf("%-7s %-7s error %.2e (limit %.0e) %s\n", name, what, err, limit, ok ? "ok" : "FAILED");
    failed += !ok;
}

struct Weights { std::vector<float> ref; uint4* tiled; };   // ref: [N_OUT, N_IN] by the CPU

// Random blocks with FP16 scales (at byte offsets `scales` of a block of `block` bytes) of about 1e-3, as in real weights.
template <class C>
Weights make(uint32_t type, int block, std::vector<int> scales, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> raw((size_t) N_OUT * N_SB * C::BYTES);
    for (auto& b : raw) b = (uint8_t) rng();
    for (size_t at = 0; at < raw.size(); at += block)
        for (int o : scales) {
            const uint16_t h = (uint16_t) (0x1000u + rng() % 0x0800u);
            std::memcpy(&raw[at + o], &h, 2);
        }
    Weights w;
    w.ref.resize((size_t) N_OUT * N_IN);
    for (int r = 0; r < N_OUT; ++r) dequant_row_generic(type, raw.data() + (size_t) r * N_SB * C::BYTES, &w.ref[(size_t) r * N_IN], N_IN);
    const uint8_t* src = on_card(raw);
    w.tiled = on_card(std::vector<uint4>((size_t) N_OUT / 16 * N_SB * C::CELL));
    kernels::k_tile<C><<<4, 256>>>(src, w.tiled, N_OUT, N_SB);
    return w;
}

// Largest difference between y and W x, relative to |W| |x|
double product_error(const std::vector<float>& w, const std::vector<float>& x, const std::vector<float>& y, int rows) {
    double worst = 0.0;
    for (int t = 0; t < rows; ++t)
        for (int r = 0; r < N_OUT; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < N_IN; ++k) {
                const double p = (double) w[(size_t) r * N_IN + k] * x[(size_t) t * N_IN + k];
                sum += p; mag += std::fabs(p);
            }
            worst = std::max(worst, std::fabs(sum - y[(size_t) t * N_OUT + r]) / mag);
        }
    return worst;
}

template <class C>
void run(const char* name, uint32_t type, int block, std::vector<int> scales) {
    constexpr int BLOCK = 32 * kernels::column_waves<C, 1>, BLOCK2 = 32 * kernels::column_waves<C, 2>;
    const Weights w = make<C>(type, block, scales, 1), u = make<C>(type, block, scales, 2);
    const Weights v = make<kernels::Q5K>(fnx::T_Q5_K, 176, {0, 2}, 3);

    // Each weight within the FP16 rounding of the offset form, relative to the largest of its group of 32
    __half* f = on_card(std::vector<__half>((size_t) N_OUT * N_IN));
    if constexpr (std::is_same_v<C, kernels::Q4K>) kernels::k_unpack_q4k_f16<<<N_OUT / 16 * N_SB / 2, 256>>>(w.tiled, f, N_OUT, N_SB);
    else                                          kernels::k_unpack_f16<C><<<N_OUT / 16 * N_SB / 2, 256>>>(w.tiled, f, N_OUT, N_SB);
    const auto got = on_host(reinterpret_cast<const uint16_t*>(f), (size_t) N_OUT * N_IN);
    double worst = 0.0;
    for (size_t g = 0; g < got.size(); g += 32) {
        double top = 0.0, d = 0.0;
        for (size_t i = g; i < g + 32; ++i) {
            top = std::max(top, (double) std::fabs(w.ref[i]));
            d   = std::max(d, (double) std::fabs(w.ref[i] - fp16_to_f32(got[i])));
        }
        if (top > 1e-3) worst = std::max(worst, d / top);
    }
    check(name, "unpack", worst, 3e-3);

    std::mt19937 rng(4);
    std::normal_distribution<float> gauss;
    std::vector<float> x((size_t) ROWS * N_IN);
    std::vector<uint16_t> xh(x.size());
    for (size_t i = 0; i < x.size(); ++i) { xh[i] = f32_to_fp16(gauss(rng)); x[i] = fp16_to_f32(xh[i]); }
    const auto* xd = reinterpret_cast<const __half*>(on_card(xh));
    const size_t ny = (size_t) ROWS * N_OUT;
    float* y0 = on_card(std::vector<float>(ny)), *y1 = on_card(std::vector<float>(ny));
    kernels::TiledSet set{};
    set.w[0] = w.tiled; set.out[0] = y0; set.n_out[0] = N_OUT; set.tiles[0] = N_OUT / 16;
    set.w[1] = u.tiled; set.out[1] = y1; set.n_out[1] = N_OUT; set.tiles[1] = N_OUT / 8;
    const auto both = [&](const char* what, const std::vector<float>& second, int rows) {
        check(name, what, std::max(product_error(w.ref, x, on_host(y0, ny), rows), product_error(second, x, on_host(y1, ny), rows)), 1e-3);
    };
    kernels::k_tiled_wmma<C, 1, 1><<<N_OUT / 8, BLOCK>>>(set, xd, N_IN, 16, nullptr);
    both("16 rows", u.ref, 16);
    kernels::k_tiled_wmma<C, 2, 2><<<N_OUT / 16, BLOCK2>>>(set, xd, N_IN, ROWS, nullptr);
    both("20 rows", u.ref, ROWS);
    if constexpr (std::is_same_v<C, kernels::IQ4XS>) {
        set.w[1] = v.tiled; set.other[1] = true;
        kernels::k_tiled_wmma<C, 1, 1, false, kernels::Q5K><<<N_OUT / 8, BLOCK>>>(set, xd, N_IN, 16, nullptr);
        both("+ Q5_K", v.ref, 16);
    }

    // The rows for the peer card, [tile][token][16 rows], equal the output
    const auto sending = [&](auto tt, int rows, const char* what, const char* what_sent) {
        constexpr int TT = decltype(tt)::value, BLOCK_N = 32 * kernels::column_waves<C, TT, true>;
        uint4* sent = on_card(std::vector<uint4>((size_t) N_OUT / 16 * 32 * TT));
        kernels::k_tiled_wmma<C, TT, 1, true><<<N_OUT / 16, BLOCK_N>>>(set, xd, N_IN, rows, sent);
        check(name, what, product_error(w.ref, x, on_host(y0, ny), rows), 1e-3);
        const auto a = on_host(reinterpret_cast<const uint16_t*>(sent), (size_t) N_OUT * 16 * TT);
        const auto y = on_host(y0, ny);
        double worst_sent = 0.0;
        for (int t = 0; t < rows; ++t)
            for (int r = 0; r < N_OUT; ++r) {
                const float v = y[(size_t) t * N_OUT + r];
                worst_sent = std::max(worst_sent, (double) std::fabs(v - fp16_to_f32(a[(size_t) (r / 16) * 256 * TT + t * 16 + r % 16])) / std::max(1e-3f, std::fabs(v)));
            }
        check(name, what_sent, worst_sent, 1e-3);
    };
    sending(std::integral_constant<int, 1>{}, 16, "sending", "sent");
    sending(std::integral_constant<int, 2>{}, ROWS, "sending 20", "sent 20");

    const auto swiglu = [&](auto tt, int rows, const char* what) {
        constexpr int TT = decltype(tt)::value, BLOCK_N = 32 * kernels::column_waves<C, TT>;
        __half* h = on_card(std::vector<__half>(ny));
        kernels::k_tiled_swiglu<C, TT><<<N_OUT / 16, BLOCK_N>>>(w.tiled, u.tiled, xd, h, N_OUT, N_IN, rows);
        const auto hh = on_host(reinterpret_cast<const uint16_t*>(h), ny);
        double err = 0.0, top = 0.0;
        for (int t = 0; t < rows; ++t)
            for (int r = 0; r < N_OUT; ++r) {
                double a = 0.0, b = 0.0;
                for (int k = 0; k < N_IN; ++k) {
                    a += (double) w.ref[(size_t) r * N_IN + k] * x[(size_t) t * N_IN + k];
                    b += (double) u.ref[(size_t) r * N_IN + k] * x[(size_t) t * N_IN + k];
                }
                const double want = a / (1.0 + std::exp(-a)) * b;
                top = std::max(top, std::fabs(want));
                err = std::max(err, std::fabs(want - fp16_to_f32(hh[(size_t) t * N_OUT + r])));
            }
        check(name, what, err / top, 3e-3);
    };
    swiglu(std::integral_constant<int, 1>{}, 16, "swiglu");
    swiglu(std::integral_constant<int, 2>{}, ROWS, "swiglu 20");
}
}  // namespace

int main() {
    run<kernels::Q4K>("Q4_K", fnx::T_Q4_K, 144, {0, 2});
    run<kernels::Q5K>("Q5_K", fnx::T_Q5_K, 176, {0, 2});
    run<kernels::Q6K>("Q6_K", fnx::T_Q6_K, 210, {208});
    run<kernels::Q40>("Q4_0", fnx::T_Q4_0, 18, {0});
    run<kernels::Q80>("Q8_0", fnx::T_Q8_0, 34, {0});
    run<kernels::IQ4XS>("IQ4_XS", fnx::T_IQ4_XS, 136, {0});
    std::printf("%d checks failed\n", failed);
    return failed;
}
