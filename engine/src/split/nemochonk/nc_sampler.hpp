// nc_sampler.hpp - Host-side sampling of one row of logits, with or without a drafted token to test.
// Plain C++17, no GPU dependencies, unit-tested by split_nemochonk_test.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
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
    std::optional<uint64_t> seed;       // none: a different reply each time

    bool has_penalty() const { return repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f; }
};

// The distribution a drafted token was drawn from: its tokens in ascending order with their probabilities.
struct DraftDist {
    std::vector<std::pair<int, float>> p;

    double at(int tok) const {
        const auto it = std::lower_bound(p.begin(), p.end(), tok, [](const auto& e, int t) { return e.first < t; });
        return (it != p.end() && it->first == tok) ? (double) it->second : 0.0;
    }
};

class NcSampler {
public:
    // Draws the next token from `logits` after the `hist_len` tokens of `hist` (read by the penalties only).
    // draft_tok >= 0 tests a drafted token: the result follows the same distribution, and `accepted` says whether it is the draft.
    // `drawn_from` is the distribution the draft was drawn from (nullptr: the drafter had no choice).
    // Returns -1 when no logit is finite.
    int sample(const float* logits, int n_vocab, const SampleParams& sp, const int* hist, int hist_len,
               std::mt19937_64& rng, int draft_tok, bool& accepted, const DraftDist* drawn_from = nullptr) {
        const float* lg = logits;
        if (sp.has_penalty() && hist_len > 0) lg = apply_penalties(logits, n_vocab, sp, hist, hist_len);
        const int y = draw(lg, n_vocab, sp, rng, draft_tok, drawn_from);
        accepted = (y == draft_tok);
        return y;
    }

    // How far below the best logit a token can be and still be drawn; INFINITY when sample() needs the whole row.
    static float range(const SampleParams& sp) {
        if (sp.temperature <= 0.0f || sp.has_penalty()) return INFINITY;
        return -sp.temperature * std::log(std::clamp(sp.min_p, MIN_REL, 1.0f));
    }

    // sample() from the tokens at most range(sp) below the best logit, which `rows` holds in any order (others are ignored)
    int sample_top(std::vector<std::pair<float, int>>& rows, float best, const SampleParams& sp, std::mt19937_64& rng, int draft_tok,
                   bool& accepted, const DraftDist* drawn_from) {
        const float floor = best - range(sp);
        cand_.clear();
        for (const auto& r : rows) if (r.first >= floor) cand_.push_back(r);
        std::sort(cand_.begin(), cand_.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        const int y = cand_.empty() ? -1 : draw_candidate(best, sp, rng, draft_tok, drawn_from);
        accepted = (y == draft_tok);
        return y;
    }

    // Draws a draft from a drafter's logits, given as parts of rows with a token id each (-1: no token). `dist` gets the
    // distribution, which sample() needs to test the draft. Returns -1 when no logit is finite.
    struct DraftRows {
        const float*   logits;
        const int32_t* ids;
        int            n;
    };
    static int draw_draft(const std::vector<DraftRows>& parts, const SampleParams& sp, std::mt19937_64& rng, DraftDist& dist) {
        dist.p.clear();
        float best = -INFINITY;
        for (const auto& r : parts) best = std::max(best, max_finite(r.logits, r.n));
        if (best == -INFINITY) return -1;
        const float floor = best + sp.temperature * std::log(std::clamp(sp.min_p, MIN_DRAFT_REL, 1.0f));
        double sum = 0.0;
        for (const auto& r : parts) {
            for_each_from(r.logits, r.n, floor, [&](int i, float v) {
                if (r.ids[i] < 0) return;
                dist.p.emplace_back(r.ids[i], std::exp((v - best) / sp.temperature));
                sum += dist.p.back().second;
            });
        }
        if (dist.p.empty()) return -1;
        std::sort(dist.p.begin(), dist.p.end());
        double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
        int tok = -1;
        for (auto& e : dist.p) {
            if (r > 0.0 || tok < 0) tok = e.first;
            r -= e.second;
            e.second = (float) (e.second / sum);
        }
        return tok;
    }

private:
    // Candidates below this weight relative to the best token are dropped: a whole vocabulary of them weighs less than 1e-6.
    static constexpr float MIN_REL = 1e-12f;
    // A draft may come from any distribution, so the drafter's tail is cut much earlier.
    static constexpr float MIN_DRAFT_REL = 1e-3f;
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

    // Calls f(index, value) for the finite values from `floor` up
    template <class F>
    static void for_each_from(const float* x, int n, float floor, F&& f) {
        for (int i = 0; i < n; i += W) {
            const int e = std::min(W, n - i);
            int any = 0;
            for (int j = 0; j < e; ++j) any |= (x[i + j] >= floor);
            if (!any) continue;
            for (int j = 0; j < e; ++j) {
                if (x[i + j] >= floor && x[i + j] < INFINITY) f(i + j, x[i + j]);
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

    int draw(const float* lg, int n_vocab, const SampleParams& sp, std::mt19937_64& rng, int draft_tok, const DraftDist* drawn_from) {
        const float best = max_finite(lg, n_vocab);
        if (best == -INFINITY) return -1;
        if (sp.temperature <= 0.0f) return (int) (std::find(lg, lg + n_vocab, best) - lg);

        cand_.clear();
        for_each_from(lg, n_vocab, best + sp.temperature * std::log(std::clamp(sp.min_p, MIN_REL, 1.0f)),
                      [&](int i, float v) { cand_.emplace_back(v, i); });
        return draw_candidate(best, sp, rng, draft_tok, drawn_from);
    }

    // Draws from cand_, the (logit, token) pairs in ascending order of the token
    int draw_candidate(float best, const SampleParams& sp, std::mt19937_64& rng, int draft_tok, const DraftDist* drawn_from) {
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
            const double q = drawn_from ? drawn_from->at(draft_tok) : 1.0;
            if (unit(rng) * sum * q < w) return draft_tok;
            if (drawn_from) return draw_rest(sum, *drawn_from, unit(rng));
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

    // After a rejected draft: draws from what the candidates (weights adding up to `sum`) have above the drafter's distribution.
    // An accepted draft and this draw together follow the candidates' distribution.
    int draw_rest(double sum, const DraftDist& q, double u) {
        double rest = 0.0;
        for (auto& c : cand_) {
            c.first = (float) std::max(0.0, c.first / sum - q.at(c.second));
            rest += c.first;
        }
        double r = u * rest;
        int last = -1;
        for (const auto& c : cand_) {
            if (c.first <= 0.0f) continue;
            last = c.second;
            r -= c.first;
            if (r <= 0.0) break;
        }
        return last >= 0 ? last : cand_.front().second;
    }
};

}  // namespace fnx::nc
