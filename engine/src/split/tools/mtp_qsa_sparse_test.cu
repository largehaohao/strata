// Unit test for fnx::mtp_qsa_sparse_cells (FNX_MTP_QSA_SPARSE=1).
#define FNX_KPART 99
#include "../src/kernels.cu"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fnx {
std::vector<Q8Twin>& q8_twins() { static std::vector<Q8Twin> twins; return twins; }
void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
}  // namespace fnx

namespace {
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

int host_kv_owned(int p, int card) {
    const int b = p / 4;
    const int blocks = (b + fnx::NCARD - 1 - card) / fnx::NCARD;
    return blocks * 4 + (((b % fnx::NCARD) == card) ? (p % 4 + 1) : 0);
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("SKIPPED: no GPU visible\n");
        return 77;
    }
    fnx::ck(cudaSetDevice(0), "setDevice");

    const int n_parts = fnx::attn_position_partitions();
    const int T_max = fnx::MAXT;
    const int maxsel = fnx::QSA_MAXSEL;

    int *d_l39_cells = nullptr, *d_l39_ncells = nullptr, *d_src_row = nullptr;
    int *d_ctl = nullptr, *d_out_cells = nullptr, *d_out_ncells = nullptr;
    fnx::ck(cudaMalloc(&d_l39_cells, (size_t) n_parts * T_max * maxsel * sizeof(int)), "alloc l39_cells");
    fnx::ck(cudaMalloc(&d_l39_ncells, (size_t) n_parts * T_max * sizeof(int)), "alloc l39_ncells");
    fnx::ck(cudaMalloc(&d_src_row, sizeof(int)), "alloc src_row");
    fnx::ck(cudaMalloc(&d_ctl, 2 * sizeof(int)), "alloc ctl");
    fnx::ck(cudaMalloc(&d_out_cells, (size_t) n_parts * T_max * maxsel * sizeof(int)), "alloc out_cells");
    fnx::ck(cudaMalloc(&d_out_ncells, (size_t) n_parts * T_max * sizeof(int)), "alloc out_ncells");

    // 1) Short-context / dense Layer-39 (src_n == -1) -> out_ncells must be -1
    {
        std::vector<int> h_ncells((size_t) n_parts * T_max, -1);
        const int h_src_row = 0;
        const int h_ctl[2] = {512, 1};
        fnx::ck(cudaMemcpy(d_l39_ncells, h_ncells.data(), h_ncells.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d ncells");
        fnx::ck(cudaMemcpy(d_src_row, &h_src_row, sizeof(int), cudaMemcpyHostToDevice), "h2d src_row");
        fnx::ck(cudaMemcpy(d_ctl, h_ctl, sizeof(h_ctl), cudaMemcpyHostToDevice), "h2d ctl");

        fnx::mtp_qsa_sparse_cells(d_l39_cells, d_l39_ncells, d_src_row, d_ctl, 2, 512, 128,
                                  d_out_cells, d_out_ncells, 0, nullptr);
        fnx::ck(cudaDeviceSynchronize(), "sync 1");
        std::vector<int> out_ncells((size_t) n_parts * 2, 0);
        fnx::ck(cudaMemcpy(out_ncells.data(), d_out_ncells, out_ncells.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h 1");
        for (int v : out_ncells) require(v == -1, "dense L39 must preserve -1");
    }

    // 2) Long-context (pos=16384, T=3, src_row=2): filtering, sink, cap <= max_sparse, tail [local_lo, owned)
    {
        const int T = 3;
        const int src_row = 2;
        const int pos0 = 16384;
        const int max_sp_total = 512;
        const int loc_win_total = 128;
        const int max_sp_card = (max_sp_total + fnx::NCARD - 1) / fnx::NCARD;
        const int loc_win_card = (loc_win_total + fnx::NCARD - 1) / fnx::NCARD;

        std::vector<int> h_l39_cells((size_t) n_parts * T_max * maxsel, 0);
        std::vector<int> h_l39_ncells((size_t) n_parts * T_max, 0);
        for (int pt = 0; pt < n_parts; ++pt) {
            const int part_card = (n_parts == 2) ? pt : 0;
            const int owned = host_kv_owned(pos0, part_card);
            // Populate 1024 sorted unique cells spanning [0, owned)
            const int n_sel = 1024;
            h_l39_ncells[(size_t) pt * T_max + src_row] = n_sel;
            for (int i = 0; i < n_sel; ++i) {
                h_l39_cells[((size_t) pt * T_max + src_row) * maxsel + i] = (int) (((long long) i * (owned - 1)) / (n_sel - 1));
            }
        }
        const int h_ctl[2] = {pos0, 1};
        fnx::ck(cudaMemcpy(d_l39_cells, h_l39_cells.data(), h_l39_cells.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d cells2");
        fnx::ck(cudaMemcpy(d_l39_ncells, h_l39_ncells.data(), h_l39_ncells.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d ncells2");
        fnx::ck(cudaMemcpy(d_src_row, &src_row, sizeof(int), cudaMemcpyHostToDevice), "h2d src_row2");
        fnx::ck(cudaMemcpy(d_ctl, h_ctl, sizeof(h_ctl), cudaMemcpyHostToDevice), "h2d ctl2");

        fnx::mtp_qsa_sparse_cells(d_l39_cells, d_l39_ncells, d_src_row, d_ctl, T, max_sp_total, loc_win_total,
                                  d_out_cells, d_out_ncells, 0, nullptr);
        fnx::ck(cudaDeviceSynchronize(), "sync 2");

        std::vector<int> out_cells((size_t) n_parts * T * maxsel, -1);
        std::vector<int> out_ncells((size_t) n_parts * T, 0);
        fnx::ck(cudaMemcpy(out_cells.data(), d_out_cells, out_cells.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h cells2");
        fnx::ck(cudaMemcpy(out_ncells.data(), d_out_ncells, out_ncells.size() * sizeof(int), cudaMemcpyDeviceToHost), "d2h ncells2");

        for (int pt = 0; pt < n_parts; ++pt) {
            const int part_card = (n_parts == 2) ? pt : 0;
            for (int t = 0; t < T; ++t) {
                const int owned = host_kv_owned(pos0 + t, part_card);
                const int n = out_ncells[(size_t) pt * T + t];
                require(n > loc_win_card && n <= max_sp_card + loc_win_card, "cell count out of expected sparse bounds");
                const int* row = out_cells.data() + ((size_t) pt * T + t) * maxsel;
                // Strictly increasing, all in [0, owned), and last loc_win_card elements equal [owned - loc_win_card, owned)
                for (int i = 0; i < n; ++i) {
                    require(row[i] >= 0 && row[i] < owned, "cell out of owned range");
                    if (i > 0) require(row[i] > row[i - 1], "cells must be strictly increasing");
                }
                const int local_lo = owned - loc_win_card;
                for (int j = 0; j < loc_win_card; ++j) {
                    require(row[n - loc_win_card + j] == local_lo + j, "missing local window tail cell");
                }
                for (int c = 0; c < 16; ++c) require(row[c] == c, "missing sink cell");
            }
        }
    }

    cudaFree(d_l39_cells);
    cudaFree(d_l39_ncells);
    cudaFree(d_src_row);
    cudaFree(d_ctl);
    cudaFree(d_out_cells);
    cudaFree(d_out_ncells);
    std::printf("PASS mtp_qsa_sparse_test (n_parts=%d)\n", n_parts);
    return 0;
}
