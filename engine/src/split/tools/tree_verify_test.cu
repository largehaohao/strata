// GPU unit test for FNX_TREE_VERIFY kernels:
//   - ple_post_tree vs sequential ple_post along every root-to-leaf path
//   - gdn_core_tree vs sequential gdn_core along every root-to-leaf path
//   - attn_prep_append_tree + attn_tree + kv_commit_tree + qsa_tree vs sequential linear decode
#include "../src/kernels.hpp"
#include "../src/attn_head_split.hpp"
#include "../src/hip/fnx_hip.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    return lo + (hi - lo) * ((float) (xorshift32(s) & 0xFFFFFFu) / (float) 0x1000000u);
}

struct DevBufs {
    std::vector<void*> ptrs;
    template <class T> T* alloc(size_t n) {
        void* p = nullptr;
        fnx::ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
        fnx::ck(cudaMemset(p, 0, n * sizeof(T)), "memset0");
        ptrs.push_back(p);
        return (T*) p;
    }
    ~DevBufs() {
        for (void* p : ptrs) { (void) cudaFree(p); }
    }
};

fnx::TreeSpec make_test_tree() {
    // 7-node branching tree:
    //        0
    //      /   \
    //     1     2
    //    / \     \
    //   3   4     5
    //  /
    // 6
    fnx::TreeSpec ts{};
    ts.n_nodes = 7;
    const int parents[7] = {-1, 0, 0, 1, 1, 2, 3};
    for (int i = 0; i < 7; ++i) {
        ts.parent[i] = parents[i];
        ts.depth[i] = (i == 0) ? 0 : ts.depth[parents[i]] + 1;
        ts.anc_mask[i] = (i == 0) ? 1u : (uint16_t) (ts.anc_mask[parents[i]] | (1u << i));
    }
    return ts;
}

std::vector<int> path_to_node(const fnx::TreeSpec& ts, int node) {
    std::vector<int> p;
    for (int u = node; u >= 0; u = ts.parent[u]) p.push_back(u);
    std::reverse(p.begin(), p.end());
    return p;
}

float max_diff_host(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d) || d > m) m = std::isfinite(d) ? d : 1e30f;
    }
    return m;
}

void test_ple_post_tree() {
    const fnx::TreeSpec ts = make_test_tree();
    const int T = ts.n_nodes;
    const float eps = 1e-6f;
    DevBufs mem;

    uint32_t seed = 101u;
    auto mk = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (float& x : v) x = rand_f(seed, lo, hi);
        return v;
    };
    const auto h_R0 = mk((size_t) T * fnx::D, -0.5f, 0.5f);
    const auto h_key = mk((size_t) T * fnx::D, -0.4f, 0.4f);
    const auto h_val = mk((size_t) T * fnx::N, -0.4f, 0.4f);
    const auto h_nk = mk(fnx::D, 0.5f, 1.5f);
    const auto h_nq = mk(fnx::D, 0.5f, 1.5f);
    const auto h_nc = mk(fnx::D, 0.5f, 1.5f);
    const auto h_convw = mk(3u * fnx::D, -0.3f, 0.3f);
    const auto h_hist0 = mk(9u * fnx::D, -0.25f, 0.25f);

    auto* d_R = mem.alloc<float>((size_t) T * fnx::D);
    auto* d_key = mem.alloc<float>((size_t) T * fnx::D);
    auto* d_val = mem.alloc<float>((size_t) T * fnx::N);
    auto* d_nk = mem.alloc<float>(fnx::D);
    auto* d_nq = mem.alloc<float>(fnx::D);
    auto* d_nc = mem.alloc<float>(fnx::D);
    auto* d_convw = mem.alloc<float>(3u * fnx::D);
    auto* d_hist = mem.alloc<float>(9u * fnx::D);
    auto* d_hsnap = mem.alloc<float>((size_t) T * 9u * fnx::D);
    auto* d_scratch = mem.alloc<float>((size_t) 2 * T * fnx::D);

    fnx::ck(cudaMemcpy(d_R, h_R0.data(), h_R0.size() * 4, cudaMemcpyHostToDevice), "cp R0");
    fnx::ck(cudaMemcpy(d_key, h_key.data(), h_key.size() * 4, cudaMemcpyHostToDevice), "cp key");
    fnx::ck(cudaMemcpy(d_val, h_val.data(), h_val.size() * 4, cudaMemcpyHostToDevice), "cp val");
    fnx::ck(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * 4, cudaMemcpyHostToDevice), "cp nk");
    fnx::ck(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * 4, cudaMemcpyHostToDevice), "cp nq");
    fnx::ck(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * 4, cudaMemcpyHostToDevice), "cp nc");
    fnx::ck(cudaMemcpy(d_convw, h_convw.data(), h_convw.size() * 4, cudaMemcpyHostToDevice), "cp convw");
    fnx::ck(cudaMemcpy(d_hist, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice), "cp hist");

    fnx::ple_post_tree(d_R, d_key, d_val, d_nk, d_nq, d_nc, d_convw, d_hist, d_hsnap, ts, eps, nullptr, d_scratch);
    fnx::ck(cudaDeviceSynchronize(), "ple_post_tree sync");

    std::vector<float> tree_R(h_R0.size()), tree_hs((size_t) T * 9u * fnx::D);
    fnx::ck(cudaMemcpy(tree_R.data(), d_R, tree_R.size() * 4, cudaMemcpyDeviceToHost), "d2h tree_R");
    fnx::ck(cudaMemcpy(tree_hs.data(), d_hsnap, tree_hs.size() * 4, cudaMemcpyDeviceToHost), "d2h tree_hs");

    float worst_r = 0.0f, worst_h = 0.0f;
    for (int leaf : {4, 5, 6}) {
        const auto path = path_to_node(ts, leaf);
        const int L = (int) path.size();
        std::vector<float> lin_R0((size_t) L * fnx::D), lin_k((size_t) L * fnx::D), lin_v((size_t) L * fnx::N);
        for (int s = 0; s < L; ++s) {
            const int u = path[(size_t) s];
            std::copy_n(h_R0.data() + (size_t) u * fnx::D, fnx::D, lin_R0.data() + (size_t) s * fnx::D);
            std::copy_n(h_key.data() + (size_t) u * fnx::D, fnx::D, lin_k.data() + (size_t) s * fnx::D);
            std::copy_n(h_val.data() + (size_t) u * fnx::N, fnx::N, lin_v.data() + (size_t) s * fnx::N);
        }
        fnx::ck(cudaMemcpy(d_R, lin_R0.data(), lin_R0.size() * 4, cudaMemcpyHostToDevice), "cp lin R");
        fnx::ck(cudaMemcpy(d_key, lin_k.data(), lin_k.size() * 4, cudaMemcpyHostToDevice), "cp lin k");
        fnx::ck(cudaMemcpy(d_val, lin_v.data(), lin_v.size() * 4, cudaMemcpyHostToDevice), "cp lin v");
        fnx::ck(cudaMemcpy(d_hist, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice), "cp lin hist");
        fnx::ple_post(d_R, d_key, d_val, d_nk, d_nq, d_nc, d_convw, d_hist, d_hsnap, L, eps, nullptr, d_scratch);
        fnx::ck(cudaDeviceSynchronize(), "ple_post sync");

        std::vector<float> ref_R(lin_R0.size()), ref_hs((size_t) std::max(1, L - 1) * 9u * fnx::D),
            ref_hfinal(9u * fnx::D);
        fnx::ck(cudaMemcpy(ref_R.data(), d_R, ref_R.size() * 4, cudaMemcpyDeviceToHost), "d2h ref_R");
        if (L > 1) fnx::ck(cudaMemcpy(ref_hs.data(), d_hsnap, (size_t) (L - 1) * 9u * fnx::D * 4, cudaMemcpyDeviceToHost), "d2h ref_hs");
        fnx::ck(cudaMemcpy(ref_hfinal.data(), d_hist, 9u * fnx::D * 4, cudaMemcpyDeviceToHost), "d2h ref_hfinal");
        for (int s = 0; s < L; ++s) {
            const int u = path[(size_t) s];
            std::vector<float> a(tree_R.begin() + (size_t) u * fnx::D, tree_R.begin() + (size_t) (u + 1) * fnx::D);
            std::vector<float> b(ref_R.begin() + (size_t) s * fnx::D, ref_R.begin() + (size_t) (s + 1) * fnx::D);
            worst_r = std::max(worst_r, max_diff_host(a, b));
            std::vector<float> ha(tree_hs.begin() + (size_t) u * 9u * fnx::D, tree_hs.begin() + (size_t) (u + 1) * 9u * fnx::D);
            const float* hp = (s + 1 < L) ? (ref_hs.data() + (size_t) s * 9u * fnx::D) : ref_hfinal.data();
            std::vector<float> hb(hp, hp + 9u * fnx::D);
            worst_h = std::max(worst_h, max_diff_host(ha, hb));
        }
    }
    if (worst_r > 1e-5f || worst_h > 1e-5f) {
        std::fprintf(stderr, "FAIL ple_post_tree: R=%.3g hsnap=%.3g\n", worst_r, worst_h);
        std::exit(1);
    }
    std::printf("  ple_post_tree: max_R=%.3g max_hsnap=%.3g\n", worst_r, worst_h);
}

void test_gdn_core_tree() {
    const fnx::TreeSpec ts = make_test_tree();
    const int T = ts.n_nodes;
    const int nv = 24, nk = 8, ch = (2 * nk + nv) * fnx::HS, row_stride = ch + nv * fnx::HS;
    const size_t ns = (size_t) nv * fnx::HS * fnx::HS;
    const size_t hfloats = (size_t) 3 * ch;
    const size_t scratch_n = fnx::gdn_scratch_floats(nv);
    const float eps = 1e-6f;
    DevBufs mem;

    uint32_t seed = 202u;
    auto mk = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (float& x : v) x = rand_f(seed, lo, hi);
        return v;
    };
    const auto h_qkvz = mk((size_t) T * row_stride, -0.45f, 0.45f);
    const auto h_ab = mk((size_t) T * 2 * nv, -0.35f, 0.35f);
    const auto h_convw = mk((size_t) ch * 4, -0.25f, 0.25f);
    const auto h_dt = mk(nv, -0.2f, 0.2f);
    const auto h_a = mk(nv, -0.5f, -0.05f);
    const auto h_nw = mk(fnx::HS, 0.5f, 1.5f);
    const auto h_S0 = mk(ns, -0.15f, 0.15f);
    const auto h_hist0 = mk(2 * hfloats, -0.2f, 0.2f);
    std::vector<int> h_vmap(nv);
    for (int i = 0; i < nv; ++i) h_vmap[i] = (i / 3) | ((i % 3 == 0 ? 1 : 0) << 8);

    auto* d_qkvz = mem.alloc<float>((size_t) T * row_stride);
    auto* d_ab = mem.alloc<float>((size_t) T * 2 * nv);
    auto* d_hist = mem.alloc<float>(2 * hfloats);
    auto* d_convw = mem.alloc<float>((size_t) ch * 4);
    auto* d_dt = mem.alloc<float>(nv);
    auto* d_a = mem.alloc<float>(nv);
    auto* d_nw = mem.alloc<float>(fnx::HS);
    auto* d_S = mem.alloc<float>(ns);
    auto* d_yq = mem.alloc<uint8_t>((size_t) T * (nv * fnx::HS / 32) * 36u);
    auto* d_ctl = mem.alloc<int>(2);
    auto* d_scratch = mem.alloc<float>(scratch_n);
    fnx::ck(cudaMemset(d_scratch, 0, scratch_n * sizeof(float)), "zero gdn scratch");
    auto* d_snap = mem.alloc<float>((size_t) T * ns);
    auto* d_hsnap = mem.alloc<float>((size_t) T * hfloats);
    auto* d_y32_tree = mem.alloc<float>((size_t) T * nv * fnx::HS);
    auto* d_y32_ref = mem.alloc<float>((size_t) T * nv * fnx::HS);
    auto* d_vmap = mem.alloc<int>(nv);

    const int h_ctl[2] = {10, 1};
    fnx::ck(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * 4, cudaMemcpyHostToDevice), "qkvz");
    fnx::ck(cudaMemcpy(d_ab, h_ab.data(), h_ab.size() * 4, cudaMemcpyHostToDevice), "ab");
    fnx::ck(cudaMemcpy(d_hist, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice), "hist");
    fnx::ck(cudaMemcpy(d_convw, h_convw.data(), h_convw.size() * 4, cudaMemcpyHostToDevice), "convw");
    fnx::ck(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice), "dt");
    fnx::ck(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice), "a");
    fnx::ck(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 4, cudaMemcpyHostToDevice), "nw");
    fnx::ck(cudaMemcpy(d_S, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice), "S");
    fnx::ck(cudaMemcpy(d_vmap, h_vmap.data(), h_vmap.size() * 4, cudaMemcpyHostToDevice), "vmap");
    fnx::ck(cudaMemcpy(d_ctl, h_ctl, sizeof(h_ctl), cudaMemcpyHostToDevice), "ctl");

    fnx::gdn_core_tree(d_qkvz, d_ab, d_hist, d_convw, d_dt, d_a, d_nw, d_S, d_yq, d_ctl,
                       d_scratch, d_snap, d_hsnap, ts, nk, nv, d_vmap, eps, nullptr, d_y32_tree);
    fnx::ck(cudaDeviceSynchronize(), "gdn_core_tree sync");

    std::vector<float> tree_y((size_t) T * nv * fnx::HS), tree_S((size_t) T * ns), tree_hs((size_t) T * hfloats);
    fnx::ck(cudaMemcpy(tree_y.data(), d_y32_tree, tree_y.size() * 4, cudaMemcpyDeviceToHost), "d2h tree y");
    fnx::ck(cudaMemcpy(tree_S.data(), d_snap, tree_S.size() * 4, cudaMemcpyDeviceToHost), "d2h tree S");
    fnx::ck(cudaMemcpy(tree_hs.data(), d_hsnap, tree_hs.size() * 4, cudaMemcpyDeviceToHost), "d2h tree hs");

    float worst_y = 0.0f, worst_S = 0.0f, worst_h = 0.0f;
    for (int leaf : {4, 5, 6}) {
        const auto path = path_to_node(ts, leaf);
        const int L = (int) path.size();
        std::vector<float> l_qkvz((size_t) L * row_stride), l_ab((size_t) L * 2 * nv);
        for (int s = 0; s < L; ++s) {
            const int u = path[(size_t) s];
            std::copy_n(h_qkvz.data() + (size_t) u * row_stride, row_stride, l_qkvz.data() + (size_t) s * row_stride);
            std::copy_n(h_ab.data() + (size_t) u * 2 * nv, 2 * nv, l_ab.data() + (size_t) s * 2 * nv);
        }
        fnx::ck(cudaMemcpy(d_qkvz, l_qkvz.data(), l_qkvz.size() * 4, cudaMemcpyHostToDevice), "lin qkvz");
        fnx::ck(cudaMemcpy(d_ab, l_ab.data(), l_ab.size() * 4, cudaMemcpyHostToDevice), "lin ab");
        fnx::ck(cudaMemcpy(d_hist, h_hist0.data(), h_hist0.size() * 4, cudaMemcpyHostToDevice), "lin hist");
        fnx::ck(cudaMemcpy(d_S, h_S0.data(), h_S0.size() * 4, cudaMemcpyHostToDevice), "lin S");
        fnx::gdn_core(d_qkvz, d_ab, d_hist, d_convw, d_dt, d_a, d_nw, d_S, d_yq, d_ctl,
                      d_scratch, d_snap, d_hsnap, nk, nv, d_vmap, L, eps, nullptr, d_y32_ref);
        fnx::ck(cudaDeviceSynchronize(), "gdn_core lin sync");

        std::vector<float> ref_y((size_t) L * nv * fnx::HS), ref_S(ns), ref_hs((size_t) std::max(1, L - 1) * hfloats),
            final_hs(2 * hfloats);
        fnx::ck(cudaMemcpy(ref_y.data(), d_y32_ref, ref_y.size() * 4, cudaMemcpyDeviceToHost), "d2h ref y");
        fnx::ck(cudaMemcpy(ref_S.data(), d_S, ns * 4, cudaMemcpyDeviceToHost), "d2h ref S");
        if (L > 1) fnx::ck(cudaMemcpy(ref_hs.data(), d_hsnap, (size_t) (L - 1) * hfloats * 4, cudaMemcpyDeviceToHost), "d2h ref hs");
        fnx::ck(cudaMemcpy(final_hs.data(), d_hist, 2 * hfloats * 4, cudaMemcpyDeviceToHost), "d2h final hs");

        for (int s = 0; s < L; ++s) {
            const int u = path[(size_t) s];
            const size_t yw = (size_t) nv * fnx::HS;
            std::vector<float> ya(tree_y.begin() + (size_t) u * yw, tree_y.begin() + (size_t) (u + 1) * yw);
            std::vector<float> yb(ref_y.begin() + (size_t) s * yw, ref_y.begin() + (size_t) (s + 1) * yw);
            worst_y = std::max(worst_y, max_diff_host(ya, yb));
        }
        std::vector<float> sa(tree_S.begin() + (size_t) leaf * ns, tree_S.begin() + (size_t) (leaf + 1) * ns);
        worst_S = std::max(worst_S, max_diff_host(sa, ref_S));
        const unsigned wrote = (1u & 1u) ^ 1u;
        std::vector<float> ha(tree_hs.begin() + (size_t) leaf * hfloats, tree_hs.begin() + (size_t) (leaf + 1) * hfloats);
        std::vector<float> hb(final_hs.begin() + wrote * hfloats, final_hs.begin() + (wrote + 1) * hfloats);
        worst_h = std::max(worst_h, max_diff_host(ha, hb));
    }
    if (worst_y > 1e-4f || worst_S > 1e-4f || worst_h > 1e-4f) {
        std::fprintf(stderr, "FAIL gdn_core_tree: y=%.3g S=%.3g h=%.3g\n", worst_y, worst_S, worst_h);
        std::exit(1);
    }
    std::printf("  gdn_core_tree: max_y=%.3g max_S=%.3g max_h=%.3g\n", worst_y, worst_S, worst_h);
}

void test_attn_and_qsa_tree(bool q8) {
    const fnx::TreeSpec ts = make_test_tree();
    const int T = ts.n_nodes;
    const int pos0 = 16;   // prefix [0..15]
    const int nq = fnx::attn_projected_q_heads();
    const int nkv = fnx::attn_projected_kv_heads();
    const float eps = 1e-6f;
    fnx::Rope base{};
    base.base = 1000000.0f;
    DevBufs mem;

    const int n_pages = 8;
    const size_t page_halves = fnx::kvp_page(0, q8);
    fnx::KvPages pg{};
    pg.page = page_halves;
    pg.rows = fnx::kvp_rows(0);
    pg.q8 = q8;
    auto* d_pt = mem.alloc<int>(n_pages);
    std::vector<int> h_pt(n_pages);
    for (int i = 0; i < n_pages; ++i) h_pt[i] = i;
    fnx::ck(cudaMemcpy(d_pt, h_pt.data(), sizeof(int) * n_pages, cudaMemcpyHostToDevice), "pt");
    pg.pt = d_pt;

    const size_t kv_halves = (size_t) n_pages * page_halves;
    auto* d_kc_tree = mem.alloc<uint16_t>(kv_halves);
    auto* d_vc_tree = mem.alloc<uint16_t>(kv_halves);
    auto* d_kc_lin = mem.alloc<uint16_t>(kv_halves);
    auto* d_vc_lin = mem.alloc<uint16_t>(kv_halves);
    auto* d_kc_init = mem.alloc<uint16_t>(kv_halves);
    auto* d_vc_init = mem.alloc<uint16_t>(kv_halves);
    fnx::ck(cudaMemset(d_kc_init, 0, kv_halves * sizeof(uint16_t)), "kc0");
    fnx::ck(cudaMemset(d_vc_init, 0, kv_halves * sizeof(uint16_t)), "vc0");

    uint32_t seed = 303u + (q8 ? 77u : 0u);
    auto mk = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (float& x : v) x = rand_f(seed, lo, hi);
        return v;
    };
    const auto h_qn = mk(fnx::HD, 0.7f, 1.3f);
    const auto h_kn = mk(fnx::HD, 0.7f, 1.3f);
    const auto h_pfx_k = mk((size_t) pos0 * nkv * fnx::HD, -0.4f, 0.4f);
    const auto h_pfx_v = mk((size_t) pos0 * nkv * fnx::HD, -0.4f, 0.4f);
    const auto h_tree_qg = mk((size_t) T * nq * 2 * fnx::HD, -0.4f, 0.4f);
    const auto h_tree_k = mk((size_t) T * nkv * fnx::HD, -0.4f, 0.4f);
    const auto h_tree_v = mk((size_t) T * nkv * fnx::HD, -0.4f, 0.4f);
    const auto h_next_qg = mk((size_t) nq * 2 * fnx::HD, -0.4f, 0.4f);
    const auto h_next_k = mk((size_t) nkv * fnx::HD, -0.4f, 0.4f);
    const auto h_next_v = mk((size_t) nkv * fnx::HD, -0.4f, 0.4f);

    auto* d_qn = mem.alloc<float>(fnx::HD);
    auto* d_kn = mem.alloc<float>(fnx::HD);
    auto* d_qg = mem.alloc<float>((size_t) T * nq * 2 * fnx::HD);
    auto* d_k = mem.alloc<float>((size_t) T * nkv * fnx::HD);
    auto* d_v = mem.alloc<float>((size_t) T * nkv * fnx::HD);
    auto* d_tk_save = mem.alloc<float>((size_t) T * nkv * fnx::HD);
    auto* d_tv_save = mem.alloc<float>((size_t) T * nkv * fnx::HD);
    auto* d_out_tree = mem.alloc<float>((size_t) T * (fnx::NQH / fnx::NCARD) * fnx::HD);
    auto* d_out_lin = mem.alloc<float>((size_t) T * (fnx::NQH / fnx::NCARD) * fnx::HD);
    auto* d_ctl = mem.alloc<int>(2);
    // attn_scratch: ATT_ROWS * NQH * ATT_SPLITS * (HD + 2) + ATT_ROWS * NQH * (HD + 2) floats
    const size_t att_scr_floats = (size_t) fnx::attn_rows() * fnx::NQH * 16 * (fnx::HD + 4) + 65536;
    auto* d_att_scr = mem.alloc<float>(att_scr_floats);
    auto* d_att_part = mem.alloc<float>(att_scr_floats);

    fnx::ck(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * 4, cudaMemcpyHostToDevice), "qn");
    fnx::ck(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * 4, cudaMemcpyHostToDevice), "kn");

    // Populate prefix [0..pos0-1] once via linear attn_prep_append on d_kc_init/d_vc_init.
    {
        auto* d_pq = mem.alloc<float>((size_t) pos0 * nq * 2 * fnx::HD);
        auto* d_pk = mem.alloc<float>((size_t) pos0 * nkv * fnx::HD);
        auto* d_pv = mem.alloc<float>((size_t) pos0 * nkv * fnx::HD);
        const auto h_pq = mk((size_t) pos0 * nq * 2 * fnx::HD, -0.3f, 0.3f);
        fnx::ck(cudaMemcpy(d_pq, h_pq.data(), h_pq.size() * 4, cudaMemcpyHostToDevice), "pq");
        fnx::ck(cudaMemcpy(d_pk, h_pfx_k.data(), h_pfx_k.size() * 4, cudaMemcpyHostToDevice), "pk");
        fnx::ck(cudaMemcpy(d_pv, h_pfx_v.data(), h_pfx_v.size() * 4, cudaMemcpyHostToDevice), "pv");
        const int h_c0[2] = {0, 1};
        fnx::ck(cudaMemcpy(d_ctl, h_c0, sizeof(h_c0), cudaMemcpyHostToDevice), "c0");
        fnx::attn_prep_append(d_pq, d_pk, d_pv, d_qn, d_kn, d_kc_init, d_vc_init, pg, 0, pos0, d_ctl, eps, base, nullptr);
        fnx::ck(cudaDeviceSynchronize(), "prefix init sync");
    }

    fnx::AttRing ar{};
    ar.card = 0;

    fnx::ck(cudaMemcpy(d_kc_tree, d_kc_init, kv_halves * 2, cudaMemcpyDeviceToDevice), "kc tree init");
    fnx::ck(cudaMemcpy(d_vc_tree, d_vc_init, kv_halves * 2, cudaMemcpyDeviceToDevice), "vc tree init");
    fnx::ck(cudaMemcpy(d_qg, h_tree_qg.data(), h_tree_qg.size() * 4, cudaMemcpyHostToDevice), "t qg");
    fnx::ck(cudaMemcpy(d_k, h_tree_k.data(), h_tree_k.size() * 4, cudaMemcpyHostToDevice), "t k");
    fnx::ck(cudaMemcpy(d_v, h_tree_v.data(), h_tree_v.size() * 4, cudaMemcpyHostToDevice), "t v");
    const int h_c1[2] = {pos0, 1};
    fnx::ck(cudaMemcpy(d_ctl, h_c1, sizeof(h_c1), cudaMemcpyHostToDevice), "c1");

    fnx::attn_prep_append_tree(d_qg, d_k, d_v, d_qn, d_kn, d_kc_tree, d_vc_tree, pg, 0, ts, d_ctl, eps, base, nullptr,
                               d_tk_save, d_tv_save);
    fnx::attn_tree(d_qg, d_kc_tree, d_vc_tree, pg, d_out_tree, ar, (const unsigned*) (d_ctl + 1), 128, d_ctl, ts,
                   d_att_part, nullptr, nullptr, nullptr, nullptr);
    fnx::ck(cudaDeviceSynchronize(), "attn_tree sync");

    const size_t out_row_w = (size_t) (fnx::NQH / fnx::NCARD) * fnx::HD;
    std::vector<float> tree_out((size_t) T * out_row_w);
    fnx::ck(cudaMemcpy(tree_out.data(), d_out_tree, tree_out.size() * 4, cudaMemcpyDeviceToHost), "d2h tree out");

    float worst_att = 0.0f;
    for (int leaf : {4, 5, 6}) {
        const auto path = path_to_node(ts, leaf);
        const int L = (int) path.size();
        fnx::ck(cudaMemcpy(d_kc_lin, d_kc_init, kv_halves * 2, cudaMemcpyDeviceToDevice), "kc lin init");
        fnx::ck(cudaMemcpy(d_vc_lin, d_vc_init, kv_halves * 2, cudaMemcpyDeviceToDevice), "vc lin init");
        std::vector<float> l_qg((size_t) L * nq * 2 * fnx::HD), l_k((size_t) L * nkv * fnx::HD), l_v((size_t) L * nkv * fnx::HD);
        for (int s = 0; s < L; ++s) {
            const int u = path[(size_t) s];
            std::copy_n(h_tree_qg.data() + (size_t) u * nq * 2 * fnx::HD, nq * 2 * fnx::HD, l_qg.data() + (size_t) s * nq * 2 * fnx::HD);
            std::copy_n(h_tree_k.data() + (size_t) u * nkv * fnx::HD, nkv * fnx::HD, l_k.data() + (size_t) s * nkv * fnx::HD);
            std::copy_n(h_tree_v.data() + (size_t) u * nkv * fnx::HD, nkv * fnx::HD, l_v.data() + (size_t) s * nkv * fnx::HD);
        }
        fnx::ck(cudaMemcpy(d_qg, l_qg.data(), l_qg.size() * 4, cudaMemcpyHostToDevice), "lin qg");
        fnx::ck(cudaMemcpy(d_k, l_k.data(), l_k.size() * 4, cudaMemcpyHostToDevice), "lin k");
        fnx::ck(cudaMemcpy(d_v, l_v.data(), l_v.size() * 4, cudaMemcpyHostToDevice), "lin v");
        fnx::attn_prep_append(d_qg, d_k, d_v, d_qn, d_kn, d_kc_lin, d_vc_lin, pg, 0, L, d_ctl, eps, base, nullptr);
        fnx::attn(d_qg, d_kc_lin, d_vc_lin, pg, d_out_lin, ar, (const unsigned*) (d_ctl + 1), 128, d_ctl, L, d_att_scr, nullptr);
        fnx::ck(cudaDeviceSynchronize(), "lin attn sync");

        std::vector<float> ref_out((size_t) L * out_row_w);
        fnx::ck(cudaMemcpy(ref_out.data(), d_out_lin, ref_out.size() * 4, cudaMemcpyDeviceToHost), "d2h ref out");
        for (int s = 0; s < L; ++s) {
            const int u = path[(size_t) s];
            std::vector<float> a(tree_out.begin() + (size_t) u * out_row_w, tree_out.begin() + (size_t) (u + 1) * out_row_w);
            std::vector<float> b(ref_out.begin() + (size_t) s * out_row_w, ref_out.begin() + (size_t) (s + 1) * out_row_w);
            worst_att = std::max(worst_att, max_diff_host(a, b));
        }

        // Also test kv_commit_tree on non-contiguous branch [0, 2, 5] followed by a next linear decode token!
        if (leaf == 5) {
            fnx::kv_commit_tree(d_tk_save, d_tv_save, d_kc_tree, d_vc_tree, pg, 0, d_ctl, path.data(), L, nullptr);
            fnx::ck(cudaDeviceSynchronize(), "kv_commit_tree sync");
            const int h_c2[2] = {pos0 + L, 1};
            fnx::ck(cudaMemcpy(d_ctl, h_c2, sizeof(h_c2), cudaMemcpyHostToDevice), "c2");
            fnx::ck(cudaMemcpy(d_qg, h_next_qg.data(), h_next_qg.size() * 4, cudaMemcpyHostToDevice), "nqg");
            fnx::ck(cudaMemcpy(d_k, h_next_k.data(), h_next_k.size() * 4, cudaMemcpyHostToDevice), "nk");
            fnx::ck(cudaMemcpy(d_v, h_next_v.data(), h_next_v.size() * 4, cudaMemcpyHostToDevice), "nv");
            fnx::attn_prep_append(d_qg, d_k, d_v, d_qn, d_kn, d_kc_tree, d_vc_tree, pg, 0, 1, d_ctl, eps, base, nullptr);
            fnx::attn(d_qg, d_kc_tree, d_vc_tree, pg, d_out_tree, ar, (const unsigned*) (d_ctl + 1), 129, d_ctl, 1, d_att_scr, nullptr);
            fnx::ck(cudaDeviceSynchronize(), "post tree sync");

            fnx::ck(cudaMemcpy(d_qg, h_next_qg.data(), h_next_qg.size() * 4, cudaMemcpyHostToDevice), "nqg2");
            fnx::ck(cudaMemcpy(d_k, h_next_k.data(), h_next_k.size() * 4, cudaMemcpyHostToDevice), "nk2");
            fnx::ck(cudaMemcpy(d_v, h_next_v.data(), h_next_v.size() * 4, cudaMemcpyHostToDevice), "nv2");
            fnx::attn_prep_append(d_qg, d_k, d_v, d_qn, d_kn, d_kc_lin, d_vc_lin, pg, 0, 1, d_ctl, eps, base, nullptr);
            fnx::attn(d_qg, d_kc_lin, d_vc_lin, pg, d_out_lin, ar, (const unsigned*) (d_ctl + 1), 129, d_ctl, 1, d_att_scr, nullptr);
            fnx::ck(cudaDeviceSynchronize(), "post-commit attn sync");
            fnx::ck(cudaMemcpy(d_ctl, h_c1, sizeof(h_c1), cudaMemcpyHostToDevice), "restore c1");

            std::vector<float> ta(out_row_w), tb(out_row_w);
            fnx::ck(cudaMemcpy(ta.data(), d_out_tree, out_row_w * 4, cudaMemcpyDeviceToHost), "post ta");
            fnx::ck(cudaMemcpy(tb.data(), d_out_lin, out_row_w * 4, cudaMemcpyDeviceToHost), "post tb");
            worst_att = std::max(worst_att, max_diff_host(ta, tb));
        }
    }

    // Also smoke-check qsa_tree at sparse pos0 = 2056: must select only committed cells and leave pooled/ring intact.
    {
        const int pos_sparse = 2056;
        const int max_pools = 1024;
        const int n_sp_pages = (max_pools + fnx::KVP_BLOCKS - 1) / fnx::KVP_BLOCKS + 2;
        auto* d_sp_pt = mem.alloc<int>(n_sp_pages);
        std::vector<int> h_sp_pt(n_sp_pages);
        for (int i = 0; i < n_sp_pages; ++i) h_sp_pt[i] = i;
        fnx::ck(cudaMemcpy(d_sp_pt, h_sp_pt.data(), sizeof(int) * n_sp_pages, cudaMemcpyHostToDevice), "sp pt");
        fnx::KvPages sp_pg = pg;
        sp_pg.pt = d_sp_pt;
        auto* d_y = mem.alloc<float>((size_t) T * fnx::qsa_rows());
        auto* d_q = mem.alloc<float>((size_t) T * fnx::QSA_HEADS * fnx::QSA_KEY);
        auto* d_qnorm = mem.alloc<float>(fnx::QSA_KEY);
        auto* d_pooled = mem.alloc<uint16_t>((size_t) n_sp_pages * sp_pg.page);
        auto* d_scores = mem.alloc<float>((size_t) T * max_pools);
        auto* d_cells = mem.alloc<int>(2 * T * fnx::qsa_maxsel());
        auto* d_ncells = mem.alloc<int>(2 * T);
        auto* d_pos_prev = mem.alloc<int>(1);
        auto* d_pos_ptrs = mem.alloc<const int*>(fnx::MAXT);
        const auto h_y = mk((size_t) T * fnx::qsa_rows(), -0.3f, 0.3f);
        const auto h_p16 = std::vector<uint16_t>((size_t) n_sp_pages * sp_pg.page, __half_as_ushort(__float2half(0.25f)));
        fnx::ck(cudaMemcpy(d_y, h_y.data(), h_y.size() * 4, cudaMemcpyHostToDevice), "qsa y");
        fnx::ck(cudaMemcpy(d_qnorm, h_qn.data(), fnx::QSA_KEY * 4, cudaMemcpyHostToDevice), "qsa qn");
        fnx::ck(cudaMemcpy(d_pooled, h_p16.data(), h_p16.size() * 2, cudaMemcpyHostToDevice), "qsa pooled");
        const int h_cs[2] = {pos_sparse, 1};
        fnx::ck(cudaMemcpy(d_ctl, h_cs, sizeof(h_cs), cudaMemcpyHostToDevice), "cs");
        fnx::qsa_tree(nullptr, nullptr, nullptr, d_y, d_qnorm, d_pooled, sp_pg, d_q, d_scores,
                      d_cells, d_ncells, max_pools, d_ctl, ts, d_pos_prev, d_pos_ptrs, eps, base, 0, nullptr);
        fnx::ck(cudaDeviceSynchronize(), "qsa_tree sync");
        std::vector<int> h_nc(2 * T), h_c(2 * T * fnx::qsa_maxsel());
        fnx::ck(cudaMemcpy(h_nc.data(), d_ncells, h_nc.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h nc");
        fnx::ck(cudaMemcpy(h_c.data(), d_cells, h_c.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h c");
        const int prefix_per_card = pos_sparse / 2;
        for (int part = 0; part < 2; ++part) {
            for (int t = 0; t < T; ++t) {
                const int nc = h_nc[(size_t) part * T + t];
                if (nc <= 0 || nc > fnx::qsa_maxsel()) {
                    std::fprintf(stderr, "FAIL qsa_tree sparse: part=%d t=%d nc=%d\n", part, t, nc);
                    std::exit(1);
                }
                for (int k = 0; k < nc; ++k) {
                    const int idx = h_c[((size_t) part * T + t) * fnx::qsa_maxsel() + k];
                    if (idx < 0 || idx >= prefix_per_card) {
                        std::fprintf(stderr, "FAIL qsa_tree cell out of committed range: %d >= %d\n", idx, prefix_per_card);
                        std::exit(1);
                    }
                }
            }
        }
    }

    if (worst_att > 1e-3f) {
        std::fprintf(stderr, "FAIL attn_tree(q8=%d): max_diff=%.3g\n", (int) q8, worst_att);
        std::exit(1);
    }
    std::printf("  attn_tree(q8=%d): max_diff=%.3g\n", (int) q8, worst_att);
}

}  // namespace

int main() {
    setenv("FNX_ATTN_HEAD_SPLIT", "1", 1);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return 77;
    fnx::ck(cudaSetDevice(0), "set device 0");
    std::printf("tree_verify_test...\n");
    test_ple_post_tree();
    test_gdn_core_tree();
    test_attn_and_qsa_tree(false);
    test_attn_and_qsa_tree(true);
    std::printf("PASS tree_verify_test\n");
    return 0;
}
