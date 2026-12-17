// Unit test for fnx::k_pf_attn_dense8 (FNX_PF_ATTN_DENSE8=1) vs k_pf_attn & k_pf_attn_head across FP16/Q8 KV and C=8,64,256.
#define FNX_KPART 5
#include "../src/kernels.cu"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <vector>

namespace fnx {
void own(std::function<void()>) {}
std::vector<Q8Twin>& q8_twins() { static std::vector<Q8Twin> empty; return empty; }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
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
        ptrs.push_back(p);
        return (T*) p;
    }
    ~DevBufs() {
        for (void* p : ptrs) { (void) cudaFree(p); }
    }
};

template <bool HEAD_SPLIT>
void run_case(int C, bool q8, int pos0_val) {
    const int card = 0;
    const int max_ctx_total = pos0_val + C + 16;
    const int local_rows_need = (max_ctx_total + 3) / 4 * 4;
    const int rows_per_page = fnx::kvp_rows(card);
    const int npages = (local_rows_need + rows_per_page - 1) / rows_per_page + 1;
    const size_t page_halves = fnx::kvp_page(card, q8);

    DevBufs mem;
    auto* pt = mem.alloc<int>(npages);
    std::vector<int> h_pt(npages);
    for (int i = 0; i < npages; ++i) h_pt[i] = npages - 1 - i;
    fnx::ck(cudaMemcpy(pt, h_pt.data(), npages * sizeof(int), cudaMemcpyHostToDevice), "copy pt");

    fnx::KvPages g{};
    g.pt = pt;
    g.page = page_halves;
    g.rows = rows_per_page;
    g.q8 = q8 ? 1 : 0;

    uint32_t seed = 9001u + (uint32_t) C * 13u + (q8 ? 77u : 0u) + (HEAD_SPLIT ? 555u : 0u);
    const size_t kv_halves = (size_t) npages * page_halves;
    std::vector<uint16_t> h_kc(kv_halves, 0), h_vc(kv_halves, 0);
    if (q8) {
        const size_t row_bytes = (size_t) rows_per_page * fnx::NKVH * fnx::HD;
        const size_t row_scales = (size_t) rows_per_page * fnx::NKVH * fnx::HD / fnx::KV8_GROUP;
        for (int p = 0; p < npages; ++p) {
            uint8_t* kp = reinterpret_cast<uint8_t*>(h_kc.data() + (size_t) p * page_halves);
            uint8_t* vp = reinterpret_cast<uint8_t*>(h_vc.data() + (size_t) p * page_halves);
            for (size_t i = 0; i < row_bytes; ++i) {
                kp[i] = (uint8_t) (int8_t) ((int) (xorshift32(seed) % 121u) - 60);
                vp[i] = (uint8_t) (int8_t) ((int) (xorshift32(seed) % 121u) - 60);
            }
            uint16_t* ks = h_kc.data() + (size_t) p * page_halves + row_bytes / 2;
            uint16_t* vs = h_vc.data() + (size_t) p * page_halves + row_bytes / 2;
            for (size_t i = 0; i < row_scales; ++i) {
                ks[i] = __half_as_ushort(__float2half_rn(rand_f(seed, 0.005f, 0.04f)));
                vs[i] = __half_as_ushort(__float2half_rn(rand_f(seed, 0.005f, 0.04f)));
            }
        }
    } else {
        const size_t n_fp16 = (size_t) rows_per_page * fnx::NKVH * fnx::HD;
        for (int p = 0; p < npages; ++p) {
            uint16_t* kp = h_kc.data() + (size_t) p * page_halves;
            uint16_t* vp = h_vc.data() + (size_t) p * page_halves;
            for (size_t i = 0; i < n_fp16; ++i) {
                kp[i] = __half_as_ushort(__float2half_rn(rand_f(seed, -0.5f, 0.5f)));
                vp[i] = __half_as_ushort(__float2half_rn(rand_f(seed, -0.5f, 0.5f)));
            }
        }
    }

    auto* d_kc = mem.alloc<uint16_t>(kv_halves);
    auto* d_vc = mem.alloc<uint16_t>(kv_halves);
    fnx::ck(cudaMemcpy(d_kc, h_kc.data(), kv_halves * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy kc");
    fnx::ck(cudaMemcpy(d_vc, h_vc.data(), kv_halves * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy vc");

    const int nq = HEAD_SPLIT ? fnx::ATT_OWN : fnx::NQH;
    std::vector<float> h_qg((size_t) C * nq * 2 * fnx::HD);
    for (float& x : h_qg) x = rand_f(seed, -0.4f, 0.4f);
    auto* d_qg = mem.alloc<float>(h_qg.size());
    fnx::ck(cudaMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), cudaMemcpyHostToDevice), "copy qg");

    auto* d_pos0 = mem.alloc<int>(1);
    fnx::ck(cudaMemcpy(d_pos0, &pos0_val, sizeof(int), cudaMemcpyHostToDevice), "copy pos0");

    const size_t part_floats = (size_t) fnx::NCARD * fnx::attn_prompt_block_floats(C);
    auto* d_ref = mem.alloc<float>(part_floats);
    auto* d_cand = mem.alloc<float>(part_floats);
    fnx::ck(cudaMemset(d_ref, 0, part_floats * sizeof(float)), "zero ref");
    fnx::ck(cudaMemset(d_cand, 0, part_floats * sizeof(float)), "zero cand");

    cudaStream_t st = nullptr;
    fnx::ck(cudaStreamCreate(&st), "stream");

    if constexpr (HEAD_SPLIT) {
        fnx::k_pf_attn_head<<<dim3(C, fnx::NCARD), fnx::AP_THREADS, fnx::AP_SMEM, st>>>(
            d_qg, reinterpret_cast<const __half*>(d_kc), reinterpret_cast<const __half*>(d_vc),
            g, d_pos0, nullptr, nullptr, card, C, 0, d_ref);
        fnx::k_pf_attn_dense8<true><<<dim3((C + fnx::D8_ROWS - 1) / fnx::D8_ROWS, fnx::NCARD), fnx::AP_THREADS, fnx::AP_D8_SMEM, st>>>(
            d_qg, reinterpret_cast<const __half*>(d_kc), reinterpret_cast<const __half*>(d_vc),
            g, d_pos0, nullptr, nullptr, card, C, 0, C, d_cand);
    } else {
        fnx::k_pf_attn<<<dim3(C, fnx::NKVH), fnx::AP_THREADS, fnx::AP_SMEM, st>>>(
            d_qg, reinterpret_cast<const __half*>(d_kc), reinterpret_cast<const __half*>(d_vc),
            g, d_pos0, nullptr, nullptr, card, C, 0, d_ref);
        fnx::k_pf_attn_dense8<false><<<dim3((C + fnx::D8_ROWS - 1) / fnx::D8_ROWS, fnx::NKVH), fnx::AP_THREADS, fnx::AP_D8_SMEM, st>>>(
            d_qg, reinterpret_cast<const __half*>(d_kc), reinterpret_cast<const __half*>(d_vc),
            g, d_pos0, nullptr, nullptr, card, C, 0, C, d_cand);
    }
    fnx::ck(cudaGetLastError(), "launch");
    fnx::ck(cudaStreamSynchronize(st), "sync");
    (void) cudaStreamDestroy(st);

    std::vector<float> href(part_floats), hcand(part_floats);
    fnx::ck(cudaMemcpy(href.data(), d_ref, part_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref");
    fnx::ck(cudaMemcpy(hcand.data(), d_cand, part_floats * sizeof(float), cudaMemcpyDeviceToHost), "d2h cand");

    float max_acc = 0.f, max_norm = 0.f, max_m = 0.f, max_z = 0.f;
    for (int k = 0; k < fnx::NCARD; ++k) {
        for (int t = 0; t < C; ++t) {
            for (int hl = 0; hl < fnx::ATT_OWN; ++hl) {
                const size_t base = (((size_t) k * C + t) * fnx::ATT_OWN + hl) * fnx::AP_W;
                const float zr = href[base + fnx::HD + 1], zc = hcand[base + fnx::HD + 1];
                for (int d = 0; d < fnx::HD; ++d) {
                    const float diff = std::fabs(href[base + d] - hcand[base + d]);
                    if (!std::isfinite(diff) || diff > max_acc) max_acc = std::isfinite(diff) ? diff : 1e30f;
                    const float nr = zr > 0.f ? href[base + d] / zr : 0.f;
                    const float nc = zc > 0.f ? hcand[base + d] / zc : 0.f;
                    const float nd = std::fabs(nr - nc);
                    if (!std::isfinite(nd) || nd > max_norm) max_norm = std::isfinite(nd) ? nd : 1e30f;
                }
                const float dm = (std::isinf(href[base + fnx::HD]) && href[base + fnx::HD] == hcand[base + fnx::HD])
                                     ? 0.f
                                     : std::fabs(href[base + fnx::HD] - hcand[base + fnx::HD]);
                const float dz = std::fabs(zr - zc);
                if (!std::isfinite(dm) || dm > max_m) max_m = std::isfinite(dm) ? dm : 1e30f;
                if (!std::isfinite(dz) || dz > max_z) max_z = std::isfinite(dz) ? dz : 1e30f;
            }
        }
    }
    if (max_norm >= 1e-3f || max_m >= 1e-3f || max_z >= 1e-3f) {
        std::fprintf(stderr, "FAIL head_split=%d C=%d q8=%d: max_norm=%.6g max_acc=%.6g max_m=%.6g max_z=%.6g\n",
                     (int) HEAD_SPLIT, C, (int) q8, max_norm, max_acc, max_m, max_z);
        throw std::runtime_error("attn_prompt_dense8 mismatch");
    }
    std::printf("PASS attn_prompt_dense8 head_split=%d C=%d q8=%d (norm=%.2e acc=%.2e m=%.2e z=%.2e)\n",
                (int) HEAD_SPLIT, C, (int) q8, max_norm, max_acc, max_m, max_z);
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("SKIPPED: no GPU visible\n");
        return 77;
    }
    fnx::ck(cudaSetDevice(0), "setDevice");

    for (int C : {8, 64, 256}) {
        run_case<false>(C, false, 0);
        run_case<false>(C, true, 128);
        run_case<true>(C, false, 0);
        run_case<true>(C, true, 128);
    }
    return 0;
}
