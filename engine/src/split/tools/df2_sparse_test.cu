#include "strata/kernels/dflash2.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                          \
    do {                                                                               \
        cudaError_t _e = (x);                                                          \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error at line %d: %s\n", __LINE__,              \
                         cudaGetErrorString(_e));                                      \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

int main() {
    using namespace strata::kernels;

    // 1. Verify Q8_0 -> Q4_0 host head conversion helper path.
    {
        constexpr int N = 256;
        std::vector<float> src(N), rt_q8(N), rt_q4(N);
        for (int i = 0; i < N; ++i) src[i] = 0.25f * std::sin(0.13f * i);
        std::vector<uint8_t> bq8((N / 32) * 34), bq4((N / 32) * 18);
        strata::quant::quantize_q8_0_ref(src.data(), bq8.data(), N);
        if (!strata::quant::dequant_row(strata::quant::Type::Q8_0, bq8.data(), rt_q8.data(), N)) {
            std::fprintf(stderr, "FAIL dequant_row Q8_0\n");
            return 1;
        }
        strata::quant::quantize_q4_0_ref(rt_q8.data(), bq4.data(), N);
        if (!strata::quant::dequant_row(strata::quant::Type::Q4_0, bq4.data(), rt_q4.data(), N)) {
            std::fprintf(stderr, "FAIL dequant_row Q4_0\n");
            return 1;
        }
        float max_err = 0.0f;
        for (int i = 0; i < N; ++i) max_err = std::max(max_err, std::fabs(src[i] - rt_q4[i]));
        if (!(max_err < 0.05f)) {
            std::fprintf(stderr, "FAIL Q4_0 head roundtrip error too large: %.5f\n", max_err);
            return 1;
        }
    }

    // 2. Verify df2_kv_ring_dual, df2_build_sparse_slots (2-card QSA cell decoding),
    //    df2_gather_rope_sparse_kv, and df2_attention_sparse (FP32 local ring + sparse pool).
    CK(cudaSetDevice(0));

    constexpr int n_layers = 1;
    constexpr int kv_heads = kDf2Kv;
    constexpr int q_heads = kDf2Kv * kDf2Gqa;   // 32
    constexpr int hd = kDf2Hd;                  // 128
    constexpr int ring_slots = 2064;
    constexpr int window = 2048;
    constexpr int local_keep = 64;              // small local_keep to trigger sparse path cleanly
    constexpr int max_long = 32;
    constexpr int pool_cap = 256;
    constexpr int pos_map_cap = 4096;
    constexpr int n_ctx_rows = 128;             // anchor s = 128 -> local [64..127], long in [0..63]

    std::vector<float> h_kin(n_ctx_rows * kv_heads * hd);
    std::vector<float> h_vin(n_ctx_rows * kv_heads * hd);
    std::vector<float> h_gk(hd, 1.0f);
    for (int r = 0; r < n_ctx_rows; ++r) {
        for (int h = 0; h < kv_heads; ++h) {
            for (int d = 0; d < hd; ++d) {
                const size_t idx = ((size_t) r * kv_heads + h) * hd + d;
                h_kin[idx] = std::sin(0.031f * r + 0.17f * h + 0.07f * d);
                h_vin[idx] = std::cos(0.029f * r - 0.11f * h + 0.05f * d);
            }
        }
    }

    float *d_kin = nullptr, *d_vin = nullptr, *d_gk = nullptr;
    float *d_kring = nullptr, *d_vring = nullptr, *d_table = nullptr;
    uint16_t *d_kpool = nullptr, *d_vpool = nullptr;
    int32_t *d_pos = nullptr, *d_long_slot0 = nullptr, *d_pos_to_slot = nullptr, *d_anchor = nullptr, *d_epoch = nullptr;
    int64_t* d_tag = nullptr;
    double* d_rope_inv = nullptr;

    CK(cudaMalloc(&d_kin, h_kin.size() * 4));
    CK(cudaMalloc(&d_vin, h_vin.size() * 4));
    CK(cudaMalloc(&d_gk, hd * 4));
    CK(cudaMalloc(&d_kring, (size_t) kv_heads * ring_slots * hd * 4));
    CK(cudaMalloc(&d_vring, (size_t) kv_heads * ring_slots * hd * 4));
    CK(cudaMalloc(&d_table, (size_t) n_ctx_rows * 2 * 64 * 4));
    CK(cudaMalloc(&d_kpool, (size_t) kv_heads * pool_cap * hd * 2));
    CK(cudaMalloc(&d_vpool, (size_t) kv_heads * pool_cap * hd * 2));
    CK(cudaMalloc(&d_pos, n_ctx_rows * 4));
    CK(cudaMalloc(&d_long_slot0, 4));
    CK(cudaMalloc(&d_pos_to_slot, pos_map_cap * 4));
    CK(cudaMalloc(&d_anchor, 4));
    CK(cudaMalloc(&d_epoch, 4));
    CK(cudaMalloc(&d_tag, ring_slots * 8));
    CK(cudaMalloc(&d_rope_inv, 64 * 8));

    CK(cudaMemcpy(d_kin, h_kin.data(), h_kin.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vin, h_vin.data(), h_vin.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gk, h_gk.data(), hd * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_pos_to_slot, 0xff, pos_map_cap * 4));
    CK(cudaMemset(d_tag, 0xff, ring_slots * 8));
    int zero = 0, s_val = n_ctx_rows;
    CK(cudaMemcpy(d_long_slot0, &zero, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_epoch, &zero, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anchor, &s_val, 4, cudaMemcpyHostToDevice));

    df2_rope_inv(10000.0f, d_rope_inv, nullptr);
    df2_iota_pos(d_pos, 0, n_ctx_rows, nullptr);
    df2_rope_table_inv(d_pos, n_ctx_rows, d_rope_inv, d_table, nullptr);
    df2_kv_ring_dual(d_kin, d_vin, d_gk, d_pos, d_table, d_kring, d_vring, ring_slots,
                     d_kpool, d_vpool, pool_cap, d_long_slot0, d_pos_to_slot, pos_map_cap,
                     n_ctx_rows, kv_heads, 1e-6f, nullptr, d_tag, d_epoch);

    // Card-0 local QSA cells (cell_ncard=2, cell_card=0, cell_pool=4):
    // local cell 9  -> lb=2, off=1 -> global (2*2+0)*4 + 1 = 17
    // local cell 10 -> lb=2, off=2 -> global 18
    // local cell 100 -> global 200 (>= local_lo=64, must be filtered out!)
    std::vector<int32_t> h_qsa = {9, 10, 100, -1};
    int32_t qsa_count = 3;
    int32_t *d_qsa = nullptr, *d_qsa_cnt = nullptr, *d_sparse_slots = nullptr, *d_nlong = nullptr;
    CK(cudaMalloc(&d_qsa, h_qsa.size() * 4));
    CK(cudaMalloc(&d_qsa_cnt, 4));
    CK(cudaMalloc(&d_sparse_slots, max_long * 4));
    CK(cudaMalloc(&d_nlong, 4));
    CK(cudaMemcpy(d_qsa, h_qsa.data(), h_qsa.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qsa_cnt, &qsa_count, 4, cudaMemcpyHostToDevice));

    df2_build_sparse_slots(d_qsa, d_qsa_cnt, (int) h_qsa.size(), 2, 0, 4,
                           d_pos_to_slot, pos_map_cap, d_anchor, local_keep, max_long, 1,
                           d_sparse_slots, d_nlong, nullptr);
    CK(cudaDeviceSynchronize());

    int32_t got_nlong = 0;
    std::vector<int32_t> got_slots(max_long, -1);
    CK(cudaMemcpy(&got_nlong, d_nlong, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_slots.data(), d_sparse_slots, max_long * 4, cudaMemcpyDeviceToHost));
    if (got_nlong < 2 || got_slots[0] != 17 || got_slots[1] != 18) {
        std::fprintf(stderr, "FAIL build_sparse_slots: nlong=%d s0=%d s1=%d (expected s0=17 s1=18)\n",
                     got_nlong, got_slots[0], got_slots[1]);
        return 1;
    }

    float *d_ksparse = nullptr, *d_vsparse = nullptr;
    CK(cudaMalloc(&d_ksparse, (size_t) n_layers * kv_heads * max_long * hd * 4));
    CK(cudaMalloc(&d_vsparse, (size_t) n_layers * kv_heads * max_long * hd * 4));
    uint16_t* kp_arr[1] = {d_kpool};
    uint16_t* vp_arr[1] = {d_vpool};
    df2_gather_rope_sparse_kv(kp_arr, vp_arr, pool_cap, d_sparse_slots, d_nlong, d_anchor,
                              local_keep, max_long, d_rope_inv, d_ksparse, d_vsparse, n_layers, kv_heads, nullptr);

    // Run df2_attention_sparse and verify finite non-zero quantized outputs & xd scales
    std::vector<float> h_q(kDf2Rows * q_heads * hd), h_kb(kDf2Rows * kv_heads * hd), h_vb(kDf2Rows * kv_heads * hd);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = 0.2f * std::sin(0.017f * (float) i);
    for (size_t i = 0; i < h_kb.size(); ++i) {
        h_kb[i] = 0.3f * std::cos(0.023f * (float) i);
        h_vb[i] = 0.3f * std::sin(0.019f * (float) i);
    }
    float *d_q = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_part = nullptr, *d_xd = nullptr;
    int8_t* d_xq = nullptr;
    CK(cudaMalloc(&d_q, h_q.size() * 4));
    CK(cudaMalloc(&d_kb, h_kb.size() * 4));
    CK(cudaMalloc(&d_vb, h_vb.size() * 4));
    CK(cudaMalloc(&d_part, (size_t) kDf2MaxChunks * kv_heads * 32 * 130 * 4));
    CK(cudaMalloc(&d_xq, (size_t) kDf2Rows * q_heads * hd));
    CK(cudaMalloc(&d_xd, (size_t) kDf2Rows * q_heads * (hd / 32) * 4));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * 4, cudaMemcpyHostToDevice));

    df2_attention_sparse(d_q, d_kring, d_vring, d_ksparse, d_vsparse, max_long, d_nlong, local_keep,
                         d_kb, d_vb, d_anchor, ring_slots, window, q_heads, kv_heads, d_part, d_xq, d_xd, nullptr, d_tag, d_epoch, false);
    df2_attention_sparse(d_q, d_kring, d_vring, d_ksparse, d_vsparse, max_long, d_nlong, local_keep,
                         d_kb, d_vb, d_anchor, ring_slots, window, 16, 2, d_part, d_xq, d_xd, nullptr, d_tag, d_epoch, true);
    CK(cudaDeviceSynchronize());

    std::vector<int8_t> h_xq(kDf2Rows * q_heads * hd);
    std::vector<float> h_xd(kDf2Rows * q_heads * (hd / 32));
    CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));
    int nonzero_scales = 0;
    for (float sc : h_xd) {
        if (!std::isfinite(sc) || sc < 0.0f) {
            std::fprintf(stderr, "FAIL invalid xd scale: %.6f\n", sc);
            return 1;
        }
        if (sc > 0.0f) ++nonzero_scales;
    }
    if (nonzero_scales == 0) {
        std::fprintf(stderr, "FAIL df2_attention_sparse produced all-zero scales\n");
        return 1;
    }

    cudaFree(d_kin); cudaFree(d_vin); cudaFree(d_gk); cudaFree(d_kring); cudaFree(d_vring); cudaFree(d_table);
    cudaFree(d_kpool); cudaFree(d_vpool); cudaFree(d_pos); cudaFree(d_long_slot0); cudaFree(d_pos_to_slot);
    cudaFree(d_anchor); cudaFree(d_epoch); cudaFree(d_tag); cudaFree(d_rope_inv);
    cudaFree(d_qsa); cudaFree(d_qsa_cnt); cudaFree(d_sparse_slots); cudaFree(d_nlong);
    cudaFree(d_ksparse); cudaFree(d_vsparse); cudaFree(d_q); cudaFree(d_kb); cudaFree(d_vb);
    cudaFree(d_part); cudaFree(d_xq); cudaFree(d_xd);

    std::printf("PASS df2_sparse_test (q4_head=ok, nlong=%d, slots=[%d,%d], nonzero_xd=%d)\n",
                got_nlong, got_slots[0], got_slots[1], nonzero_scales);
    return 0;
}
