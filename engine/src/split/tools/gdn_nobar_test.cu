// Unit test for fnx::k_gdn_core_nobar (FNX_GDN_NOBAR=1) vs k_gdn_core across T=1,4,8,16 and LOG=false,true.
#define FNX_KPART 4
#include "../src/kernels.cu"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace fnx {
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

float max_abs_diff(const float* d_a, const float* d_b, size_t n) {
    std::vector<float> ha(n), hb(n);
    fnx::ck(cudaMemcpy(ha.data(), d_a, n * sizeof(float), cudaMemcpyDeviceToHost), "d2h a");
    fnx::ck(cudaMemcpy(hb.data(), d_b, n * sizeof(float), cudaMemcpyDeviceToHost), "d2h b");
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(ha[i] - hb[i]);
        if (!std::isfinite(d) || d > m) m = std::isfinite(d) ? d : 1e30f;
    }
    return m;
}

template <int T, bool LOG>
void run_one(int nv) {
    const int nk = nv / 3, ch = (2 * nk + nv) * fnx::HS, row_stride = ch + nv * fnx::HS;
    const size_t ns = (size_t) nv * fnx::HS * fnx::HS;
    const size_t nh = (size_t) 2 * 3 * ch;
    const size_t qbytes = (size_t) fnx::MAXT * (nv * fnx::HS / 32) * sizeof(block_q8_1);
    const size_t nf = (size_t) fnx::MAXT * nv * fnx::HS;
    const size_t scratch_n = fnx::gdn_scratch_floats(nv);
    const size_t hsnap_n = (T > 1) ? (size_t) (T - 1) * 3 * ch : 1u;
    const size_t snap_n = (T > 1) ? (size_t) (LOG ? 1 : (T - 1)) * ns : 1u;
    const size_t log_n = (LOG && T > 2) ? (size_t) (T - 2) * nv * fnx::GDN_REPLAY_STRIDE : 1u;

    DevBufs mem;
    auto* qkvz = mem.alloc<float>((size_t) T * row_stride);
    auto* ab = mem.alloc<float>((size_t) T * 2 * nv);
    auto* convw = mem.alloc<float>((size_t) ch * 4);
    auto* dt = mem.alloc<float>(nv);
    auto* a = mem.alloc<float>(nv);
    auto* nw = mem.alloc<float>(fnx::HS);
    auto* vmap = mem.alloc<int>(nv);
    auto* ctl = mem.alloc<int>(2);

    uint32_t seed = 42u + (uint32_t) T * 17u + (LOG ? 1000u : 0u);
    auto make_vec = [&](size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (float& x : v) x = rand_f(seed, lo, hi);
        return v;
    };
    const auto h_qkvz = make_vec((size_t) T * row_stride, -0.5f, 0.5f);
    const auto h_ab = make_vec((size_t) T * 2 * nv, -0.4f, 0.4f);
    const auto h_convw = make_vec((size_t) ch * 4, -0.25f, 0.25f);
    const auto h_dt = make_vec(nv, -0.2f, 0.2f);
    const auto h_a = make_vec(nv, -0.5f, -0.05f);
    const auto h_nw = make_vec(fnx::HS, 0.5f, 1.5f);
    const auto h_S0 = make_vec(ns, -0.2f, 0.2f);
    const auto h_hist0 = make_vec(nh, -0.3f, 0.3f);

    std::vector<int> h_vmap(nv);
    for (int lv = 0; lv < nv; ++lv) {
        const int kh = lv / 3;
        const int s0 = (lv % 3 == 0) ? 1 : 0;
        h_vmap[lv] = (s0 << 8) | kh;
    }
    const int h_ctl[2] = {0, 1};

    auto upload = [&](void* dst, const void* src, size_t bytes) {
        fnx::ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "h2d");
    };
    upload(qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(float));
    upload(ab, h_ab.data(), h_ab.size() * sizeof(float));
    upload(convw, h_convw.data(), h_convw.size() * sizeof(float));
    upload(dt, h_dt.data(), h_dt.size() * sizeof(float));
    upload(a, h_a.data(), h_a.size() * sizeof(float));
    upload(nw, h_nw.data(), h_nw.size() * sizeof(float));
    upload(vmap, h_vmap.data(), h_vmap.size() * sizeof(int));
    upload(ctl, h_ctl, sizeof(h_ctl));

    float *S[2], *hist[2], *scratch[2], *snap[2], *hsnap[2], *y32[2], *ulog[2], *td[2];
    int8_t* tq[2];
    block_q8_1* yq[2];
    for (int k = 0; k < 2; ++k) {
        S[k] = mem.alloc<float>(ns);
        hist[k] = mem.alloc<float>(nh);
        scratch[k] = mem.alloc<float>(scratch_n);
        snap[k] = mem.alloc<float>(snap_n);
        hsnap[k] = mem.alloc<float>(hsnap_n);
        y32[k] = mem.alloc<float>(nf);
        ulog[k] = mem.alloc<float>(log_n);
        yq[k] = (block_q8_1*) mem.alloc<uint8_t>(qbytes);
        tq[k] = mem.alloc<int8_t>(nf);
        td[k] = mem.alloc<float>(nf / 32);
        upload(S[k], h_S0.data(), ns * sizeof(float));
        upload(hist[k], h_hist0.data(), nh * sizeof(float));
        fnx::ck(cudaMemset(scratch[k], 0, scratch_n * sizeof(float)), "zero scratch");
        fnx::ck(cudaMemset(snap[k], 0, snap_n * sizeof(float)), "zero snap");
        fnx::ck(cudaMemset(hsnap[k], 0, hsnap_n * sizeof(float)), "zero hsnap");
        fnx::ck(cudaMemset(y32[k], 0, nf * sizeof(float)), "zero y32");
        fnx::ck(cudaMemset(ulog[k], 0, log_n * sizeof(float)), "zero ulog");
    }

    cudaStream_t st = nullptr;
    fnx::ck(cudaStreamCreate(&st), "stream");

    fnx::k_gdn_core<T, LOG><<<nv * fnx::GDN_Q, fnx::GDN_THREADS, 0, st>>>(
        qkvz, ab, hist[0], convw, dt, a, nw, S[0], yq[0], ctl, scratch[0], snap[0], hsnap[0],
        nk, nv, vmap, 1e-6f, tq[0], td[0], y32[0], fnx::GdnLanes{}, LOG ? ulog[0] : nullptr);
    fnx::k_gdn_core_nobar<T, LOG><<<nv * 2, 512, 0, st>>>(
        qkvz, ab, hist[1], convw, dt, a, nw, S[1], yq[1], ctl, scratch[1], snap[1], hsnap[1],
        nk, nv, vmap, 1e-6f, tq[1], td[1], y32[1], fnx::GdnLanes{}, LOG ? ulog[1] : nullptr);
    fnx::ck(cudaGetLastError(), "launch");
    fnx::ck(cudaStreamSynchronize(st), "sync");
    (void) cudaStreamDestroy(st);

    const float d_y = max_abs_diff(y32[0], y32[1], (size_t) T * nv * fnx::HS);
    const float d_S = max_abs_diff(S[0], S[1], ns);
    const float d_h = max_abs_diff(hist[0], hist[1], nh);
    const float d_snap = (T > 1) ? max_abs_diff(snap[0], snap[1], snap_n) : 0.0f;
    const float d_hsnap = (T > 1) ? max_abs_diff(hsnap[0], hsnap[1], hsnap_n) : 0.0f;
    const float d_log = (LOG && T > 2) ? max_abs_diff(ulog[0], ulog[1], log_n) : 0.0f;
    if (d_y >= 1e-4f || d_S >= 1e-4f || d_h >= 1e-4f || d_snap >= 1e-4f || d_hsnap >= 1e-4f || d_log >= 1e-4f) {
        std::fprintf(stderr, "FAIL T=%d LOG=%d: dy=%.6g dS=%.6g dh=%.6g dsnap=%.6g dhsnap=%.6g dlog=%.6g\n",
                     T, (int) LOG, d_y, d_S, d_h, d_snap, d_hsnap, d_log);
        throw std::runtime_error("gdn_nobar mismatch");
    }
    std::printf("PASS gdn_nobar T=%d LOG=%d (dy=%.2e dS=%.2e dsnap=%.2e dlog=%.2e)\n",
                T, (int) LOG, d_y, d_S, d_snap, d_log);
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("SKIPPED: no GPU visible\n");
        return 77;
    }
    fnx::ck(cudaSetDevice(0), "setDevice");
    constexpr int nv = 6;
    run_one<1, false>(nv);
    run_one<4, false>(nv);
    run_one<8, false>(nv);
    run_one<16, false>(nv);
    run_one<1, true>(nv);
    run_one<4, true>(nv);
    run_one<8, true>(nv);
    run_one<16, true>(nv);
    return 0;
}
