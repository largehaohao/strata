#pragma once

#include <algorithm>
#include <cmath>

namespace fnx {

// Online empirical Dinkelbach (renewal-reward) linear chain-length optimizer (opt-in via FNX_DRAFT_DINKELBACH=1).
// Tracks per-chain-length round latency (draft + verify) via EMA and chooses k* in [1..cap]
// maximizing E[committed_tokens(k)] / ms_[k].
struct LinearDinkelbach {
    static constexpr int kMaxK = 32;

    double prior_[kMaxK + 1] = {};
    double ms_[kMaxK + 1] = {};
    int obs_[kMaxK + 1] = {};

    LinearDinkelbach(double round_ms = 11.2, double row_ms = 1.3, double call_ms = 0.65) {
        init(round_ms, row_ms, call_ms);
    }

    void init(double round_ms, double row_ms, double call_ms) {
        for (int k = 0; k <= kMaxK; ++k) {
            const double p = round_ms + (double) k * row_ms + (double) std::max(0, k - 1) * call_ms;
            prior_[k] = std::max(0.1, p);
            ms_[k] = prior_[k];
            obs_[k] = 0;
        }
    }

    void observe_round(int k, double elapsed_ms) {
        if (k < 1 || k > kMaxK || !(elapsed_ms > 0.1) || !(elapsed_ms < 5000.0)) return;
        // Filter transient OS/driver latency spikes once this width has warmup samples.
        if (obs_[k] >= 2 && elapsed_ms > 2.5 * ms_[k]) return;
        const double alpha = (obs_[k] < 4) ? 0.35 : 0.15;
        ms_[k] = (obs_[k] == 0) ? elapsed_ms : ((1.0 - alpha) * ms_[k] + alpha * elapsed_ms);
        ++obs_[k];

        // Interpolate unobserved widths smoothly between nearest observed points (and shift beyond bounds).
        double off_sum = 0.0;
        int off_n = 0;
        for (int u = 1; u <= kMaxK; ++u) {
            if (obs_[u] > 0) {
                off_sum += (ms_[u] - prior_[u]);
                ++off_n;
            }
        }
        const double shift = (off_n > 0) ? (off_sum / (double) off_n) : 0.0;
        for (int u = 1; u <= kMaxK; ++u) {
            if (obs_[u] > 0) continue;
            int left = u - 1;
            while (left >= 1 && obs_[left] == 0) --left;
            int right = u + 1;
            while (right <= kMaxK && obs_[right] == 0) ++right;
            if (left >= 1 && right <= kMaxK) {
                const double t = (double) (u - left) / (double) (right - left);
                ms_[u] = ms_[left] + t * (ms_[right] - ms_[left]);
            } else if (left >= 1) {
                ms_[u] = ms_[left] + std::max(0.05, prior_[u] - prior_[left]);
            } else {
                ms_[u] = std::max(0.1, prior_[u] + shift);
            }
        }
        for (int u = 2; u <= kMaxK; ++u) {
            if (ms_[u] < ms_[u - 1] + 0.05) ms_[u] = ms_[u - 1] + 0.05;
        }
    }

    double est_ms(int k) const {
        if (k <= 0) return ms_[0];
        if (k <= kMaxK) return ms_[k];
        return ms_[kMaxK] + 1.3 * (double) (k - kMaxK);
    }

    int choose_k(int cap, const double* tried, const double* stood) const {
        const int lim = std::min(cap, kMaxK);
        if (lim <= 1 || !tried || !stood) return std::max(0, lim);
        int best = 1;
        double best_rate = -1.0;
        double expect = 1.0;
        double reach = 1.0;
        for (int k = 1; k <= lim; ++k) {
            const double t = std::max(tried[k - 1], 1e-9);
            reach *= std::clamp(stood[k - 1] / t, 0.0, 1.0);
            expect += reach;
            const double rate = expect / std::max(ms_[k], 0.1);
            if (rate > best_rate) {
                best_rate = rate;
                best = k;
            }
        }
        return best;
    }
};

}  // namespace fnx
