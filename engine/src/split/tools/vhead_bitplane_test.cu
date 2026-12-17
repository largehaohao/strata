// Unit test for fnx::vhead_bp_* (FNX_LM_HEAD_BITPLANE=1) across Q8_0, Q6_K, Q4_K, Q5_K and T=1,4,8,16.
#include "../src/kernels.hpp"
#include "../src/hip/fnx_hip.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

namespace fnx {
void own(std::function<void()>) {}
void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
}  // namespace fnx

namespace {

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_f(uint32_t& s, float lo, float hi) {
    const float u = (float) (xorshift32(s) & 0xFFFFFFu) / (float) 0x1000000u;
    return lo + (hi - lo) * u;
}

uint16_t f32_to_f16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

size_t row_bytes_of(uint32_t type, int n_in) {
    if (type == fnx::T_Q8_0) return (size_t) (n_in / 32) * 34u;
    if (type == fnx::T_Q4_K) return (size_t) (n_in / 256) * 144u;
    if (type == fnx::T_Q5_K) return (size_t) (n_in / 256) * 176u;
    if (type == fnx::T_Q6_K) return (size_t) (n_in / 256) * 210u;
    throw std::runtime_error("unsupported type");
}

void fill_random_weights(uint32_t type, int n_in, int n_out, uint32_t seed, std::vector<uint8_t>& out) {
    const size_t rb = row_bytes_of(type, n_in);
    out.assign((size_t) n_out * rb, 0);
    const int nb32 = n_in / 32;
    const int nsb = n_in / 256;
    for (int r = 0; r < n_out; ++r) {
        uint8_t* row = out.data() + (size_t) r * rb;
        if (type == fnx::T_Q8_0) {
            for (int b = 0; b < nb32; ++b) {
                uint8_t* blk = row + (size_t) b * 34u;
                const uint16_t d = f32_to_f16_bits(rand_f(seed, 0.005f, 0.08f));
                blk[0] = (uint8_t) (d & 0xFFu);
                blk[1] = (uint8_t) (d >> 8);
                for (int k = 0; k < 32; ++k) blk[2 + k] = (uint8_t) (int8_t) ((int) (xorshift32(seed) % 251u) - 125);
            }
        } else if (type == fnx::T_Q6_K) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = row + (size_t) sb * 210u;
                for (int i = 0; i < 192; ++i) blk[i] = (uint8_t) (xorshift32(seed) & 0xFFu);
                for (int i = 0; i < 16; ++i) blk[192 + i] = (uint8_t) (int8_t) ((int) (xorshift32(seed) % 31u) - 15);
                const uint16_t d = f32_to_f16_bits(rand_f(seed, 0.002f, 0.02f));
                blk[208] = (uint8_t) (d & 0xFFu);
                blk[209] = (uint8_t) (d >> 8);
            }
        } else {
            const bool is_q5k = (type == fnx::T_Q5_K);
            const size_t sb_bytes = is_q5k ? 176u : 144u;
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = row + (size_t) sb * sb_bytes;
                const uint16_t d = f32_to_f16_bits(rand_f(seed, 0.002f, 0.03f));
                const uint16_t m = f32_to_f16_bits(rand_f(seed, 0.001f, 0.02f));
                blk[0] = (uint8_t) (d & 0xFFu);
                blk[1] = (uint8_t) (d >> 8);
                blk[2] = (uint8_t) (m & 0xFFu);
                blk[3] = (uint8_t) (m >> 8);
                for (size_t i = 4; i < sb_bytes; ++i) blk[i] = (uint8_t) (xorshift32(seed) & 0xFFu);
            }
        }
    }
}

void run_case(uint32_t type, const char* name, int n_in, int n_out, uint32_t seed) {
    if (!fnx::vhead_bp_supported(type, n_in, n_out)) {
        std::printf("SKIP %s (unsupported)\n", name);
        return;
    }
    constexpr int T_LIST[] = {1, 4, 8, 16};
    constexpr int v0 = 12345;
    std::vector<uint8_t> h_w;
    fill_random_weights(type, n_in, n_out, seed, h_w);
    const size_t rb = row_bytes_of(type, n_in);

    uint8_t* d_w = nullptr;
    fnx::ck(cudaMalloc(&d_w, h_w.size()), "malloc w");
    fnx::ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "copy w");

    fnx::DW W{};
    W.type = type;
    W.p = d_w;
    W.row_bytes = rb;
    W.n_out = n_out;
    W.n_in = n_in;

    fnx::VHeadBp* bp = fnx::vhead_bp_build(W);
    if (!bp) throw std::runtime_error(std::string("vhead_bp_build returned null for ") + name);

    const size_t q8_bytes = fnx::MAXT * fnx::q8_1_bytes(n_in);
    float* d_x = nullptr;
    uint8_t* d_xq = nullptr;
    int8_t* d_tq = nullptr;
    float* d_td = nullptr;
    float* d_logits = nullptr;
    float *d_ref_v = nullptr, *d_bp_v = nullptr;
    int *d_ref_i = nullptr, *d_bp_i = nullptr;
    unsigned long long* d_keys = nullptr;
    unsigned *d_ref_err = nullptr, *d_bp_err = nullptr;
    fnx::Job* d_job = nullptr;

    fnx::ck(cudaMalloc(&d_x, (size_t) fnx::MAXT * n_in * sizeof(float)), "malloc x");
    fnx::ck(cudaMalloc(&d_xq, q8_bytes), "malloc xq");
    fnx::ck(cudaMalloc(&d_tq, (size_t) fnx::MAXT * n_in), "malloc tq");
    fnx::ck(cudaMalloc(&d_td, (size_t) fnx::MAXT * (n_in / 32) * sizeof(float)), "malloc td");
    fnx::ck(cudaMalloc(&d_logits, (size_t) fnx::MAXT * n_out * sizeof(float)), "malloc logits");
    fnx::ck(cudaMalloc(&d_ref_v, fnx::MAXT * sizeof(float)), "malloc ref_v");
    fnx::ck(cudaMalloc(&d_bp_v, fnx::MAXT * sizeof(float)), "malloc bp_v");
    fnx::ck(cudaMalloc(&d_ref_i, fnx::MAXT * sizeof(int)), "malloc ref_i");
    fnx::ck(cudaMalloc(&d_bp_i, fnx::MAXT * sizeof(int)), "malloc bp_i");
    fnx::ck(cudaMalloc(&d_keys, fnx::MAXT * sizeof(unsigned long long)), "malloc keys");
    fnx::ck(cudaMalloc(&d_ref_err, sizeof(unsigned)), "malloc ref_err");
    fnx::ck(cudaMalloc(&d_bp_err, sizeof(unsigned)), "malloc bp_err");
    fnx::ck(cudaMalloc(&d_job, sizeof(fnx::Job)), "malloc job");

    fnx::q8_twin(d_xq, q8_bytes, d_tq, d_td);

    std::vector<float> h_x((size_t) fnx::MAXT * n_in);
    for (float& v : h_x) v = rand_f(seed, -1.5f, 1.5f);
    fnx::ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");

    cudaStream_t stream = nullptr;
    fnx::ck(cudaStreamCreate(&stream), "create stream");
    fnx::quantize_q8_1(d_x, d_xq, n_in, fnx::MAXT, stream);

    for (int T : T_LIST) {
        fnx::Job h_job{};
        h_job.w = 0;
        h_job.n = T;
        for (int t = 0; t < T; ++t) { h_job.y[t] = t; h_job.out[t] = t; }
        fnx::ck(cudaMemcpyAsync(d_job, &h_job, sizeof(h_job), cudaMemcpyHostToDevice, stream), "copy job");
        fnx::ck(cudaMemsetAsync(d_keys, 0, fnx::MAXT * sizeof(unsigned long long), stream), "zero keys");
        fnx::ck(cudaMemsetAsync(d_ref_err, 0, sizeof(unsigned), stream), "zero ref_err");
        fnx::ck(cudaMemsetAsync(d_bp_err, 0, sizeof(unsigned), stream), "zero bp_err");

        fnx::mmvq(W, 0, d_job, nullptr, 1, d_xq, d_logits, n_out, stream);
        fnx::argmax(d_logits, n_out, T, v0, d_ref_v, d_ref_i, d_keys, d_ref_err, stream);

        fnx::vhead_bp_argmax(bp, W, d_xq, T, v0, d_bp_v, d_bp_i, d_bp_err, stream);
        fnx::ck(cudaStreamSynchronize(stream), "sync");

        std::vector<float> ref_v(T), bp_v(T);
        std::vector<int> ref_i(T), bp_i(T);
        unsigned ref_err = 0, bp_err = 0;
        fnx::ck(cudaMemcpy(ref_v.data(), d_ref_v, T * sizeof(float), cudaMemcpyDeviceToHost), "read ref_v");
        fnx::ck(cudaMemcpy(bp_v.data(), d_bp_v, T * sizeof(float), cudaMemcpyDeviceToHost), "read bp_v");
        fnx::ck(cudaMemcpy(ref_i.data(), d_ref_i, T * sizeof(int), cudaMemcpyDeviceToHost), "read ref_i");
        fnx::ck(cudaMemcpy(bp_i.data(), d_bp_i, T * sizeof(int), cudaMemcpyDeviceToHost), "read bp_i");
        fnx::ck(cudaMemcpy(&ref_err, d_ref_err, sizeof(unsigned), cudaMemcpyDeviceToHost), "read ref_err");
        fnx::ck(cudaMemcpy(&bp_err, d_bp_err, sizeof(unsigned), cudaMemcpyDeviceToHost), "read bp_err");
        if (ref_err != 0 || bp_err != 0) {
            throw std::runtime_error(std::string(name) + " T=" + std::to_string(T) + " unexpected nonfinite err");
        }
        for (int t = 0; t < T; ++t) {
            const float diff = std::fabs(bp_v[t] - ref_v[t]);
            if (bp_i[t] != ref_i[t] || !(diff < 1e-3f)) {
                std::fprintf(stderr, "FAIL %s n_out=%d T=%d t=%d: ref=(%d, %.6f) bp=(%d, %.6f) diff=%.6f\n",
                             name, n_out, T, t, ref_i[t], ref_v[t], bp_i[t], bp_v[t], diff);
                throw std::runtime_error("vhead_bitplane mismatch");
            }
        }
    }

    fnx::q8_untwin(d_xq);
    fnx::vhead_bp_free(bp);
    cudaStreamDestroy(stream);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_tq);
    cudaFree(d_td);
    cudaFree(d_logits);
    cudaFree(d_ref_v);
    cudaFree(d_bp_v);
    cudaFree(d_ref_i);
    cudaFree(d_bp_i);
    cudaFree(d_keys);
    cudaFree(d_ref_err);
    cudaFree(d_bp_err);
    cudaFree(d_job);
    std::printf("PASS %s (n_in=%d, n_out=%d, T=1,4,8,16)\n", name, n_in, n_out);
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("SKIPPED: no GPU visible\n");
        return 77;
    }
    fnx::ck(cudaSetDevice(0), "setDevice");

    run_case(fnx::T_Q8_0, "Q8_0", 2048, 4096, 101u);
    run_case(fnx::T_Q6_K, "Q6_K", 2048, 4096, 202u);
    run_case(fnx::T_Q4_K, "Q4_K", 2048, 4096, 303u);
    run_case(fnx::T_Q5_K, "Q5_K", 2048, 4096, 404u);
    run_case(fnx::T_Q6_K, "Q6_K_tail", 2048, 4099, 505u);
    run_case(fnx::T_Q4_K, "Q4_K_tail", 2048, 4099, 606u);
    return 0;
}
