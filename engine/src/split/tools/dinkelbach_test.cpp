#include "dinkelbach.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int ref_chain_len(int K, double round_ms, double row_ms, double call_ms, const double* tried, const double* stood) {
    int best = K;
    double best_rate = -1.0, expect = 1.0, reach = 1.0;
    for (int k = 1; k <= K; ++k) {
        reach *= stood[k - 1] / tried[k - 1];
        expect += reach;
        const double rate = expect / (round_ms + k * row_ms + std::max(0, k - 1) * call_ms);
        if (rate > best_rate) {
            best_rate = rate;
            best = k;
        }
    }
    return best;
}

}  // namespace

int main() {
    constexpr int K = 8;
    const double round_ms = 11.2, row_ms = 1.3, call_ms = 0.65;

    // 1. Exact cold-start parity with session.cpp static chain_len().
    fnx::LinearDinkelbach dink(round_ms, row_ms, call_ms);
    std::vector<double> tried(K, 10.0), stood(K, 7.0);
    for (int cap = 1; cap <= K; ++cap) {
        const int got = dink.choose_k(cap, tried.data(), stood.data());
        const int ref = ref_chain_len(cap, round_ms, row_ms, call_ms, tried.data(), stood.data());
        if (got != ref) {
            std::fprintf(stderr, "FAIL cold-start parity cap=%d got=%d ref=%d\n", cap, got, ref);
            return 1;
        }
    }

    // 2. Adapting to flat verifier latency pushes optimal chain longer; high marginal cost shrinks it.
    for (int i = 0; i < 12; ++i) {
        dink.observe_round(1, 14.0);
        dink.observe_round(4, 15.0);
        dink.observe_round(6, 15.5);
    }
    std::vector<double> hit_60(K, 6.0);
    const int long_k = dink.choose_k(6, tried.data(), hit_60.data());
    if (long_k < 5) {
        std::fprintf(stderr, "FAIL expected longer chain for flat latency, got k=%d\n", long_k);
        return 1;
    }

    // 3. Spike filtering: >2.5x latency spike after warmup must not poison ms_[k].
    const double before = dink.est_ms(4);
    dink.observe_round(4, before * 4.0);
    if (dink.est_ms(4) != before) {
        std::fprintf(stderr, "FAIL spike was not filtered: before=%.3f after=%.3f\n", before, dink.est_ms(4));
        return 1;
    }

    // 4. Monotonic non-decreasing invariant and steep cost shrinking.
    fnx::LinearDinkelbach steep(round_ms, row_ms, call_ms);
    for (int i = 0; i < 16; ++i) {
        steep.observe_round(1, 12.0);
        steep.observe_round(2, 22.0);
        steep.observe_round(3, 35.0);
        steep.observe_round(4, 50.0);
    }
    for (int k = 2; k <= 8; ++k) {
        if (steep.est_ms(k) < steep.est_ms(k - 1)) {
            std::fprintf(stderr, "FAIL non-monotonic ms[%d]=%.3f < ms[%d]=%.3f\n",
                         k, steep.est_ms(k), k - 1, steep.est_ms(k - 1));
            return 1;
        }
    }
    const int short_k = steep.choose_k(6, tried.data(), hit_60.data());
    if (short_k != 1) {
        std::fprintf(stderr, "FAIL expected k=1 for steep latency, got k=%d\n", short_k);
        return 1;
    }

    std::printf("PASS dinkelbach_test (cold=%d flat=%d steep=%d)\n",
                ref_chain_len(K, round_ms, row_ms, call_ms, tried.data(), stood.data()), long_k, short_k);
    return 0;
}
