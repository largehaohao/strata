// nc_sampler.hpp - Host-side sampling of one row of logits, with or without a drafted token to test.
// Plain C++17, no GPU dependencies, unit-tested by split_nemochonk_test.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace fnx::nc {

struct SampleParams {
    float temperature       = 0.0f;
    float top_p             = 1.0f;
    float min_p             = 0.005f;
    int   top_k             = 0;
    float repeat_penalty    = 1.0f;
    float presence_penalty  = 0.0f;
    float frequency_penalty = 0.0f;
    int   repeat_last_n     = 64;
    uint64_t seed           = 0;

    bool has_penalty() const { return repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f; }
};

class NcSampler {
public:
    // Draws the next token from `logits` after the `hist_len` tokens of `hist` (read by the penalties only).
    // draft_tok >= 0 tests a drafted token: the result follows the same distribution, and `accepted` says whether it is the draft.
    int sample(const float* logits, int n_vocab, const SampleParams& sp, const int* hist, int hist_len,
               std::mt19937_64& rng, int draft_tok, bool& accepted) {
        const float* lg = logits;
        if (sp.has_penalty() && hist_len > 0) lg = apply_penalties(logits, n_vocab, sp, hist, hist_len);
        const int y = draw(lg, n_vocab, sp, rng, draft_tok);
        accepted = (y == draft_tok);
        return y;
    }

private:
    // Candidates below this weight relative to the best token are dropped: a whole vocabulary of them weighs less than 1e-6.
    static constexpr float MIN_REL = 1e-12f;
    static constexpr int   W = 16;   // values per block, so that the compiler vectorizes the scans

    std::vector<float> buf_;
    std::vector<std::pair<float, int>> cand_;
    size_t n_sorted_ = 0;

    const float* apply_penalties(const float* logits, int n_vocab, const SampleParams& sp, const int* hist, int hist_len) {
        buf_.assign(logits, logits + n_vocab);
        std::vector<int> seen(hist + std::max(0, hist_len - std::max(1, sp.repeat_last_n)), hist + hist_len);
        std::sort(seen.begin(), seen.end());
        for (size_t i = 0; i < seen.size(); ) {
            const int tok = seen[i];
            size_t j = i + 1;
            while (j < seen.size() && seen[j] == tok) ++j;
            const int cnt = (int) (j - i);
            i = j;
            if (tok < 0 || tok >= n_vocab) continue;
            float& v = buf_[(size_t) tok];
            if (!std::isfinite(v)) continue;
            if (sp.repeat_penalty != 1.0f) v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            v -= sp.presence_penalty + sp.frequency_penalty * (float) cnt;
        }
        return buf_.data();
    }

    // The largest finite value, -INFINITY when there is none
    static float max_finite(const float* x, int n) {
        float m[W];
        std::fill(m, m + W, -INFINITY);
        int i = 0;
        for (; i + W <= n; i += W) {
            for (int j = 0; j < W; ++j) m[j] = (x[i + j] > m[j] && x[i + j] < INFINITY) ? x[i + j] : m[j];
        }
        for (; i < n; ++i) m[0] = (x[i] > m[0] && x[i] < INFINITY) ? x[i] : m[0];
        return *std::max_element(m, m + W);
    }

    void collect(const float* x, int n, float floor) {
        cand_.clear();
        for (int i = 0; i < n; i += W) {
            const int e = std::min(W, n - i);
            int any = 0;
            for (int j = 0; j < e; ++j) any |= (x[i + j] >= floor);
            if (!any) continue;
            for (int j = 0; j < e; ++j) {
                if (x[i + j] >= floor && x[i + j] < INFINITY) cand_.emplace_back(x[i + j], i + j);
            }
        }
    }

    // The i-th heaviest candidate. Sorts only as far as it is read: a draw rarely looks past the first few.
    const std::pair<float, int>& ranked(size_t i) {
        if (i >= n_sorted_) {
            const size_t end = std::min(cand_.size(), std::max<size_t>(64, 4 * i));
            std::partial_sort(cand_.begin() + (ptrdiff_t) n_sorted_, cand_.begin() + (ptrdiff_t) end, cand_.end(), heavier);
            n_sorted_ = end;
        }
        return cand_[i];
    }
    static bool heavier(const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; }

    int draw(const float* lg, int n_vocab, const SampleParams& sp, std::mt19937_64& rng, int draft_tok) {
        const float best = max_finite(lg, n_vocab);
        if (best == -INFINITY) return 0;
        if (sp.temperature <= 0.0f) return (int) (std::find(lg, lg + n_vocab, best) - lg);

        collect(lg, n_vocab, best + sp.temperature * std::log(std::clamp(sp.min_p, MIN_REL, 1.0f)));
        n_sorted_ = 0;
        if (sp.top_k > 0 && cand_.size() > (size_t) sp.top_k) {
            std::partial_sort(cand_.begin(), cand_.begin() + sp.top_k, cand_.end(), heavier);
            cand_.resize((size_t) sp.top_k);
            n_sorted_ = cand_.size();
        }
        double sum = 0.0;
        for (auto& c : cand_) {
            c.first = std::exp((c.first - best) / sp.temperature);
            sum += c.first;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            const double cutoff = sp.top_p * sum;
            size_t keep = 0;
            for (sum = 0.0; keep < cand_.size() && sum < cutoff; ++keep) sum += ranked(keep).first;
            cand_.resize(std::max<size_t>(1, keep));
        }

        std::uniform_real_distribution<double> unit(0.0, 1.0);
        if (draft_tok >= 0) {
            const auto it = std::find_if(cand_.begin(), cand_.end(), [&](const auto& c) { return c.second == draft_tok; });
            const double w = (it == cand_.end()) ? 0.0 : it->first;
            if (unit(rng) * sum < w) return draft_tok;
            sum -= w;   // rejected: draw from the others
        }
        double r = unit(rng) * sum;
        int last = draft_tok;
        for (size_t i = 0; i < cand_.size(); ++i) {
            const auto& c = ranked(i);
            if (c.second == draft_tok) continue;
            last = c.second;
            r -= c.first;
            if (r <= 0.0) break;
        }
        return last;
    }
};

}  // namespace fnx::nc
