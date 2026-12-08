// Context-copy proposals. The first token must be the already sampled d1;
// no image cell, or token after one, is offered. Search0 preserves the nearest
// trigram rule; a positive limit keeps the longest usable of those occurrences.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {
// Owned by one generate() call. Positions only refer to its append-only token vector.
class LookupIndex {
    std::vector<int> heads_, previous_;
    size_t bucket(const int* t) const {
        uint32_t h = (uint32_t)t[0] * 0x9e3779b1u + (uint32_t)t[1];
        h = (h ^ (h >> 16)) * 0x85ebca6bu + (uint32_t)t[2];
        return (h ^ (h >> 16)) & (heads_.size() - 1);
    }
public:
    int first(const std::vector<int>& ctx, size_t end) {
        if (heads_.empty() || end > heads_.size() * 2) {
            size_t capacity = 16;
            while (capacity < end) capacity *= 2;
            heads_.assign(capacity, -1);
            previous_.clear();
            previous_.reserve(capacity);
        }
        for (size_t i = previous_.size(); i < end; ++i) {
            int& head = heads_[bucket(ctx.data() + i)];
            previous_.push_back(head);
            head = (int)i;
        }
        return heads_[bucket(ctx.data() + end)];
    }
    int previous(int i) const { return previous_[i]; }
};

inline std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1, int search, int image_token, LookupIndex* index = nullptr,
                                      int* out_match_len = nullptr) {
    constexpr int LOOKUP_N = 3, LOOKUP_MIN = 3;
    std::vector<int> r;
    if (out_match_len) *out_match_len = 0;
    if (lk == 0 || (int) ctx.size() <= LOOKUP_N) return r;
    const size_t n0 = ctx.size() - LOOKUP_N;
    if (search < 0 || search > 64) throw std::runtime_error("lookup search must be in 0..64");
    const int limit = std::max(1, search);
    int matched = 0, best_len = 0;
    for (int pos = index ? index->first(ctx, n0) : (int)n0 - 1; pos >= 0;
         pos = index ? index->previous(pos) : pos - 1) {
        if (!std::equal(ctx.begin() + pos, ctx.begin() + pos + LOOKUP_N, ctx.begin() + n0)) continue;
        if (d1 < 0 || ctx[pos + LOOKUP_N] == d1) {
            int extra = 0;
            while (LOOKUP_N + extra < lk && extra < pos && ctx[pos - 1 - extra] == ctx[n0 - 1 - extra]) ++extra;
            const int mlen = LOOKUP_N + extra;
            const int k = std::min(lk, std::max(LOOKUP_MIN, mlen));
            const auto first = ctx.begin() + pos + LOOKUP_N;
            auto last = first + std::min<std::ptrdiff_t>(k, ctx.end() - first);
            last = std::find_if(first, last, [image_token](int t) { return t >= image_token; });
            if ((size_t)(last - first) > r.size()) {
                r.assign(first, last);
                best_len = mlen;
            }
            if ((int)r.size() == lk) break;
        }
        if (++matched >= limit) break;
    }
    if (out_match_len) *out_match_len = best_len;
    return r;
}

namespace detail {
inline bool fit_num_col(const std::vector<long long>& v, int& deg, int& at, long long tab[4]) {
    const int t = (int) v.size();
    if (t < 3) return false;
    long long lvl[4][8];
    int len[4];
    for (int i = 0; i < t; ++i) lvl[0][i] = v[i];
    len[0] = t;
    for (int k = 1; k < 4; ++k) {
        len[k] = std::max(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
    for (int d = 0; d < 4; ++d) {
        const int need = d == 0 ? 3 : d + 2;
        if (t < need || len[d] < 2) continue;
        bool constant = true;
        for (int i = 1; i < len[d]; ++i) constant = constant && lvl[d][i] == lvl[d][0];
        if (!constant) continue;
        deg = d;
        for (int k = 0; k <= d; ++k) tab[k] = lvl[k][len[k] - 1];
        (void) at;
        return true;
    }
    return false;
}
}  // namespace detail

// C1 numeric progression drafter (counting, ids, polynomial table columns) over consecutive digit tokens d0..d0+9.
inline std::vector<int> numeric_progression_draft(const std::vector<int>& h, int d0, int max_k, int image_token) {
    const int n = (int) h.size();
    if (d0 < 0 || n < 8 || max_k <= 0) return {};
    auto isd = [&](int t) { return t >= d0 && t < d0 + 10; };
    struct Seg { int s, e; bool num; };
    const int W = std::min(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = isd(h[i]);
        int j = i + 1;
        while (j < n && isd(h[j]) == d) ++j;
        segs.push_back({i, j, d});
        i = j;
    }
    if (segs.size() > 1) segs.erase(segs.begin());
    std::vector<int> ns;
    for (size_t k = 0; k < segs.size(); ++k)
        if (segs[k].num) ns.push_back((int) k);
    const int m = (int) ns.size();
    if (m < 4) return {};
    const bool ends_num = segs.back().num;
    const int kn = ends_num ? m - 1 : m;
    std::vector<long long> val(kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[ns[i]];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + (h[j] - d0);
        val[i] = x;
    }
    auto sep_len = [&](int i) { const Seg& g = segs[ns[i] + 1]; return g.e - g.s; };
    auto sep_tok = [&](int i, int j) { return h[segs[ns[i] + 1].s + j]; };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j)
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        return true;
    };
    struct ColFit {
        bool ok = false;
        int deg = 0, at = -1;
        long long tab[4] = {0, 0, 0, 0};
        long long advance() {
            for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
            return tab[0];
        }
    };
    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;
        auto tsep = [&](int c) {
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        ColFit fits[8];
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            for (int i = kn - 1; i >= 0 && (int) v.size() < 6; --i)
                if (i % p == c) {
                    if (val[i] < 0) { v.clear(); break; }
                    if (last < 0) last = i;
                    v.push_back(val[i]);
                }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && detail::fit_num_col(v, fits[c].deg, fits[c].at, fits[c].tab)) {
                fits[c].at = last;
                fits[c].ok = true;
            }
        }
        auto number_at = [&](int idx, long long& x) {
            const int c = idx % p;
            if (!fits[c].ok) return false;
            ColFit& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };
        std::vector<int> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = std::to_string(x);
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if ((int) d.size() < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (d[j] - '0') == h[g.s + j] - d0;
            if (!pre) continue;
            for (size_t j = (size_t) lp; j < d.size(); ++j) toks.push_back(d0 + (d[j] - '0'));
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = h[g.s + j] == sep_tok(t, j);
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while ((int) toks.size() < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = std::to_string(x);
            for (char ch : d) toks.push_back(d0 + (ch - '0'));
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        auto img = std::find_if(toks.begin(), toks.end(), [image_token](int tok) { return tok >= image_token; });
        if (img != toks.begin()) {
            const int k = std::min(max_k, (int) (img - toks.begin()));
            toks.resize((size_t) k);
            return toks;
        }
    }
    return {};
}

// Consensus lookup (C1): with 2+ earlier matches, draft only the prefix they agree on;
// a single match is taken only when backward match length >= cons_single.
// Opt-in shadow=true extends voting to 8 ways and prefers consensus over the longest-matching occurrence group.
inline std::vector<int> lookup_drafts_cons(const std::vector<int>& ctx, int lk, int d1, int search, int image_token,
                                           int cons_single, LookupIndex* index = nullptr,
                                           bool shadow = false, int* out_match_len = nullptr) {
    if (out_match_len) *out_match_len = 0;
    if (cons_single <= 0 && !shadow) return lookup_drafts(ctx, lk, d1, search, image_token, index, out_match_len);
    constexpr int LOOKUP_N = 3, MAX_MATCH = 64, MAX_WAYS = 8;
    const int ways = shadow ? 8 : 4;
    if (lk == 0 || (int) ctx.size() <= LOOKUP_N) return {};
    const size_t n0 = ctx.size() - LOOKUP_N;
    if (search < 0 || search > 64) throw std::runtime_error("lookup search must be in 0..64");
    const int limit = std::max(ways, search);
    int firsts[MAX_WAYS] = {}, lens[MAX_WAYS] = {};
    int m = 0, matched = 0;
    for (int pos = index ? index->first(ctx, n0) : (int) n0 - 1; pos >= 0 && m < ways;
         pos = index ? index->previous(pos) : pos - 1) {
        if (!std::equal(ctx.begin() + pos, ctx.begin() + pos + LOOKUP_N, ctx.begin() + n0)) continue;
        if (d1 < 0 || ctx[pos + LOOKUP_N] == d1) {
            int extra = 0;
            while (LOOKUP_N + extra < MAX_MATCH && extra < pos && ctx[pos - 1 - extra] == ctx[n0 - 1 - extra] &&
                   ctx[pos - 1 - extra] < image_token) ++extra;
            firsts[m] = pos + LOOKUP_N;
            lens[m] = LOOKUP_N + extra;
            ++m;
        }
        if (++matched >= limit) break;
    }
    if (m == 0) return {};
    const int cur = (int) ctx.size() - 1;
    if (m >= 2) {
        if (shadow) {
            // Try longest-match subset first (hits within 1 token of best match) to prevent stale short hits from vetoing.
            int max_len = lens[0];
            for (int j = 1; j < m; ++j) max_len = std::max(max_len, lens[j]);
            const int sub_thr = max_len >= 6 ? max_len - 1 : max_len;
            int sub[MAX_WAYS], ns = 0, min_sub = MAX_MATCH;
            for (int j = 0; j < m; ++j)
                if (lens[j] >= sub_thr) {
                    sub[ns++] = firsts[j];
                    min_sub = std::min(min_sub, lens[j]);
                }
            if (ns >= 2) {
                std::vector<int> r;
                for (int k = 0; k < lk; ++k) {
                    const int a = sub[0] + k;
                    if (a > cur || ctx[a] >= image_token) break;
                    bool ok = true;
                    for (int j = 1; j < ns && ok; ++j) {
                        const int b = sub[j] + k;
                        ok = b <= cur && ctx[b] == ctx[a];
                    }
                    if (!ok) break;
                    r.push_back(ctx[a]);
                }
                if (!r.empty()) {
                    if (out_match_len) *out_match_len = min_sub;
                    return r;
                }
            }
        }
        std::vector<int> r;
        int min_len = lens[0];
        for (int j = 1; j < m; ++j) min_len = std::min(min_len, lens[j]);
        for (int k = 0; k < lk; ++k) {
            const int a = firsts[0] + k;
            if (a > cur || ctx[a] >= image_token) break;
            bool ok = true;
            for (int j = 1; j < m && ok; ++j) {
                const int b = firsts[j] + k;
                ok = b <= cur && ctx[b] == ctx[a];
            }
            if (!ok) break;
            r.push_back(ctx[a]);
        }
        if (!r.empty()) {
            if (out_match_len) *out_match_len = min_len;
            return r;
        }
    }
    int best = 0;
    for (int j = 1; j < m; ++j)
        if (lens[j] > lens[best]) best = j;
    const int min_single = cons_single > 0 ? cons_single : 8;
    if (lens[best] < min_single) return {};
    if (out_match_len) *out_match_len = lens[best];
    const auto first = ctx.begin() + firsts[best];
    auto last = first + std::min<std::ptrdiff_t>(lk, ctx.end() - first);
    last = std::find_if(first, last, [image_token](int t) { return t >= image_token; });
    return std::vector<int>(first, last);
}

}  // namespace fnx
