// nc_spec_policy.hpp - Dual-order stateful SuffixDrafter, Predicted Outputs (PRED) cursor,
// and renewal-reward cost-based speculation policy (ported from main's ncx_spec2.inc).
// Plain C++17/20, zero GPU dependencies, fully unit-tested by split_nemochonk_test.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace fnx::nc {

struct NcSuffixDrafter {
    static constexpr int MAX_SLOTS  = 4;
    static constexpr int LONG_ORDER = 8;

    struct PosList {
        int pos[MAX_SLOTS]{};
        uint8_t count = 0;
        uint8_t head  = 0;
        void push(int p) {
            pos[head] = p;
            head = (uint8_t) ((head + 1) & (MAX_SLOTS - 1));
            if (count < MAX_SLOTS) ++count;
        }
    };

    int n = 3;
    std::unordered_map<uint64_t, PosList> prompt_idx;
    std::unordered_map<uint64_t, PosList> gen_idx;
    std::unordered_map<uint64_t, PosList> prompt_long_idx;
    std::unordered_map<uint64_t, PosList> gen_long_idx;
    std::vector<int> hist;
    size_t prompt_len = 0;
    size_t gen_done   = 0;
    // Live contiguous cursor into hist[] (valid when cur_pos >= 0)
    int cur_pos = -1;
    int cur_len = 0;

    static uint64_t mix(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return x;
    }

    static uint64_t key_n(const int* p, int order) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < order; ++i) {
            h = mix(h ^ (uint32_t) p[i]) + (uint64_t) i;
        }
        return h;
    }

    void reset(const std::vector<int>& prompt, int look_min = 3) {
        n = std::max(2, look_min);
        prompt_idx.clear();
        gen_idx.clear();
        prompt_long_idx.clear();
        gen_long_idx.clear();
        hist = prompt;
        prompt_len = hist.size();
        gen_done   = prompt_len;
        cur_pos = -1;
        cur_len = 0;
        if (prompt_len >= (size_t) n) {
            prompt_idx.reserve(prompt_len);
            for (size_t i = (size_t) (n - 1); i < prompt_len; ++i) {
                prompt_idx[key_n(hist.data() + i + 1 - (size_t) n, n)].push((int) i);
                if (i + 1 >= (size_t) LONG_ORDER) {
                    prompt_long_idx[key_n(hist.data() + i + 1 - (size_t) LONG_ORDER, LONG_ORDER)].push((int) i);
                }
            }
        }
    }

    void append(const int* toks, int cnt) {
        if (cnt <= 0) return;
        hist.insert(hist.end(), toks, toks + cnt);
        sync_gen();
    }

    void sync_gen() {
        while (gen_done < hist.size()) {
            const size_t i = gen_done;
            if (i >= (size_t) (n - 1)) {
                gen_idx[key_n(hist.data() + i + 1 - (size_t) n, n)].push((int) i);
            }
            if (i + 1 >= (size_t) LONG_ORDER) {
                gen_long_idx[key_n(hist.data() + i + 1 - (size_t) LONG_ORDER, LONG_ORDER)].push((int) i);
            }
            ++gen_done;
        }
    }

    void on_cursor_observe(int last_tok) {
        if (cur_pos >= 0 && cur_pos < (int) hist.size() - 1 && hist[(size_t) cur_pos] == last_tok) {
            ++cur_pos;
            ++cur_len;
        } else {
            cur_pos = -1;
            cur_len = 0;
        }
    }

    int find_best_match(const int* tail, int tail_len, int limit_pos, int& out_match_len) const {
        out_match_len = 0;
        if (tail_len < n || limit_pos < n) return -1;

        int best_end = -1;
        int best_len = 0;
        auto probe_table = [&](const std::unordered_map<uint64_t, PosList>& tbl, int order) {
            if (tail_len < order) return;
            auto it = tbl.find(key_n(tail + tail_len - order, order));
            if (it == tbl.end()) return;
            const PosList& pl = it->second;
            for (int c = 0; c < (int) pl.count; ++c) {
                const int idx = (pl.head - 1 - c) & (MAX_SLOTS - 1);
                const int end = pl.pos[idx];
                if (end < order - 1 || end >= limit_pos - 1) continue;
                int len = 0;
                const int max_cmp = std::min({64, tail_len, end + 1});
                while (len < max_cmp && hist[(size_t) (end - len)] == tail[tail_len - 1 - len]) {
                    ++len;
                }
                if (len < n) continue;
                if (len > best_len || (len == best_len && end > best_end)) {
                    best_len = len;
                    best_end = end;
                }
            }
        };

        // Prefer long 8-gram matches first for high-precision code/prose disambiguation
        probe_table(gen_long_idx, LONG_ORDER);
        probe_table(prompt_long_idx, LONG_ORDER);
        if (best_len < LONG_ORDER) {
            probe_table(gen_idx, n);
            probe_table(prompt_idx, n);
        }
        out_match_len = best_len;
        return best_end;
    }

    // The tokens from hist[from] on. Past the end of hist the copy goes on with what it has just written, so a run of
    // one token (or any repeated pattern) is drafted at full length and not one period at a time.
    std::vector<int> copy_from(int from, int max_k, int vocab) const {
        std::vector<int> out;
        for (int i = 0; i < max_k; ++i) {
            const size_t p = (size_t) (from + i);
            const int tok = p < hist.size() ? hist[p] : out[p - hist.size()];
            if (tok < 0 || tok >= vocab) break;
            out.push_back(tok);
        }
        return out;
    }

    std::vector<int> propose(int max_k, int vocab, int* out_match_len = nullptr) {
        std::vector<int> out;
        if (out_match_len) *out_match_len = 0;
        if (max_k <= 0 || (int) hist.size() < n) return out;
        sync_gen();

        const int hsz = (int) hist.size();
        // Fast path: extend live contiguous cursor without re-hashing
        if (cur_pos >= 0 && cur_pos < hsz && cur_len >= n) {
            out = copy_from(cur_pos, max_k, vocab);
            if (!out.empty()) {
                if (out_match_len) *out_match_len = cur_len;
                return out;
            }
        }

        int mlen = 0;
        const int best_end = find_best_match(hist.data(), hsz, hsz, mlen);
        if (best_end < 0) return out;
        const int next0 = best_end + 1;
        out = copy_from(next0, max_k, vocab);
        if (!out.empty()) {
            cur_pos = next0;
            cur_len = mlen;
            if (out_match_len) *out_match_len = mlen;
        }
        return out;
    }

    // Zero-cost tail extension immediately after an MTP draft chain
    std::vector<int> propose_after_chain(const std::vector<int>& chain, int max_k, int vocab, int* out_match_len = nullptr) const {
        std::vector<int> out;
        if (out_match_len) *out_match_len = 0;
        if (max_k <= 0 || chain.empty()) return out;
        const int hsz = (int) hist.size();
        const int ctx_keep = std::min(hsz, 64);
        std::vector<int> tail;
        tail.reserve((size_t) ctx_keep + chain.size());
        tail.insert(tail.end(), hist.end() - ctx_keep, hist.end());
        tail.insert(tail.end(), chain.begin(), chain.end());

        int mlen = 0;
        const int best_end = find_best_match(tail.data(), (int) tail.size(), hsz, mlen);
        if (best_end < 0) return out;
        const int next0 = best_end + 1;
        const int take = std::min(max_k, hsz - next0);
        for (int i = 0; i < take; ++i) {
            const int tok = hist[(size_t) (next0 + i)];
            if (tok < 0 || tok >= vocab) break;
            out.push_back(tok);
        }
        if (out_match_len) *out_match_len = mlen;
        return out;
    }
};

struct NcPredCursor {
    std::vector<int> P;
    std::unordered_map<uint64_t, std::vector<int>> pidx;
    int pcur  = -1;
    int plast = 0;
    int prun  = 0;

    static uint64_t pkey(const int* p) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 3; ++i) h = NcSuffixDrafter::mix(h ^ (uint32_t) p[i]) + (uint64_t) i;
        return h;
    }

    void clear() {
        P.clear();
        pidx.clear();
        pcur = -1;
        plast = 0;
        prun = 0;
    }

    bool active() const { return !P.empty(); }

    void set_prediction(const std::vector<int>& pred) {
        clear();
        P = pred;
        if (P.size() >= 3) {
            pidx.reserve(P.size());
            for (size_t i = 2; i < P.size(); ++i) {
                pidx[pkey(P.data() + i - 2)].push_back((int) i);
            }
        }
    }

    void begin(int y0) {
        pcur = P.empty() ? -1 : 0;
        plast = 0;
        prun = 0;
        if (pcur == 0) note_token(y0);
    }

    void note_token(int t) {
        if (P.empty()) return;
        if (pcur >= 0 && pcur < (int) P.size() && P[(size_t) pcur] == t) {
            ++pcur;
            ++prun;
            plast = pcur;
            return;
        }
        pcur = -1;
        prun = 0;
    }

    // `hist` ends with the last token the reply has, the one the next draft follows (the engine's own history lacks it).
    void realign(const std::vector<int>& hist, size_t gen_start) {
        if (P.empty() || pcur >= 0 || hist.size() < gen_start + 3) return;
        auto it = pidx.find(pkey(hist.data() + hist.size() - 3));
        if (it == pidx.end()) return;
        int best = -1;
        int best_len = 0;
        long long best_d = 1LL << 40;
        for (int end : it->second) {
            int len = 0;
            while (len < 48 && end - len >= 0 &&
                   (int) hist.size() - 1 - len >= (int) gen_start &&
                   P[(size_t) (end - len)] == hist[hist.size() - 1 - (size_t) len]) {
                ++len;
            }
            if (len < 3) continue;
            const long long d = std::llabs((long long) (end + 1) - (long long) plast);
            if (len > best_len || (len == best_len && d < best_d)) {
                best = end;
                best_len = len;
                best_d = d;
            }
        }
        if (best >= 0) {
            pcur = best + 1;
            plast = pcur;
            prun = best_len;
        }
    }

    std::vector<int> propose(int max_k, int vocab, int* out_run = nullptr) const {
        std::vector<int> out;
        if (out_run) *out_run = prun;
        if (max_k <= 0 || pcur < 0 || pcur >= (int) P.size()) return out;
        const int take = std::min(max_k, (int) P.size() - pcur);
        for (int i = 0; i < take; ++i) {
            const int tok = P[(size_t) (pcur + i)];
            if (tok < 0 || tok >= vocab) break;
            out.push_back(tok);
        }
        return out;
    }
};

struct NcSpecPolicy {
    static constexpr int MAX_T  = 8;
    static constexpr int P_BINS = 8;

    enum Src { SRC_NONE = 0, SRC_PRED = 1, SRC_LOOK = 2, SRC_MTP = 3, SRC_BIGRAM = 4 };

    struct Bin {
        double dr  = 0.0;
        double acc = 0.0;
    };

    double cw[MAX_T + 1]{};
    int    cn[MAX_T + 1]{};
    int    last[MAX_T + 1]{};
    double mtp_step_ms = 0.55;
    double slope_frac  = 0.06;
    int    tick        = 0;

    Bin mp[2][P_BINS]{};  // [depth==0 ? 0 : 1][prob_bin]
    Bin lk[4]{};          // match_len bins: <5, <8, <14, >=14
    Bin pr[3]{};          // pred run bins: <3, <10, >=10

    static int prob_bin(float p) {
        static const float edges[P_BINS - 1] = {0.25f, 0.45f, 0.65f, 0.78f, 0.88f, 0.94f, 0.975f};
        int b = 0;
        while (b < P_BINS - 1 && p >= edges[b]) ++b;
        return b;
    }

    static int look_bin(int L) { return L < 5 ? 0 : (L < 8 ? 1 : (L < 14 ? 2 : 3)); }
    static int pred_bin(int run) { return run < 3 ? 0 : (run < 10 ? 1 : 2); }

    static double bin_q(const Bin& b, double prior, double n0 = 6.0) {
        return (b.acc + prior * n0) / (b.dr + n0);
    }

    static double mp_prior(int d, int b) {
        static const double p[2][P_BINS] = {
            {0.18, 0.36, 0.56, 0.72, 0.84, 0.91, 0.96, 0.985},
            {0.14, 0.32, 0.52, 0.68, 0.80, 0.89, 0.94, 0.975},
        };
        return p[d == 0 ? 0 : 1][std::max(0, std::min(P_BINS - 1, b))];
    }

    static double look_prior(int b) {
        static const double p[4] = {0.42, 0.72, 0.88, 0.95};
        return p[std::max(0, std::min(3, b))];
    }

    static double pred_prior(int b) {
        static const double p[3] = {0.35, 0.78, 0.95};
        return p[std::max(0, std::min(2, b))];
    }

    double mp_q(int d, int b) const {
        const int dg = (d == 0) ? 0 : 1;
        return bin_q(mp[dg][b], mp_prior(dg, b), 8.0);
    }

    bool fresh(int t) const {
        return t >= 1 && t <= MAX_T && cn[t] >= 2 && (tick - last[t]) < 96;
    }

    // Piecewise-linear EMA verify cost estimate (ms) for window size t = 1 + K
    double cost(int t) const {
        t = std::max(1, std::min(MAX_T, t));
        if (fresh(t)) return cw[t];
        int lo = 0, hi = 0, below = 0;
        for (int u = 1; u <= MAX_T; ++u) {
            if (u == t || !fresh(u)) continue;
            if (u < t) { below = lo; lo = u; }
            else if (hi == 0) hi = u;
        }
        if (lo > 0 && hi > 0) {
            return cw[lo] + (cw[hi] - cw[lo]) * (double) (t - lo) / (double) (hi - lo);
        }
        if (lo > 0 && below > 0) {
            const double slope = std::max(cw[1] * 0.04, (cw[lo] - cw[below]) / (double) (lo - below));
            return cw[lo] + slope * (double) (t - lo);
        }
        const double c1 = cn[1] >= 1 ? cw[1] : 11.5;
        if (lo > 0) return cw[lo] + c1 * slope_frac * (double) (t - lo);
        if (hi > 0) return std::max(c1 * 0.5, cw[hi] - c1 * slope_frac * (double) (hi - t));
        return c1 * (1.0 + slope_frac * (double) (t - 1));
    }

    double expected_tokens_geom(int k, double q) const {
        double E = 1.0, p = 1.0;
        for (int i = 0; i < k; ++i) {
            p *= q;
            E += p;
        }
        return E;
    }

    // Bypass MTP drafting when zero-cost lookup match already delivers strong expected tokens/ms
    bool should_skip_mtp_for_lookup(int look_len, int match_len, int skip_lookup_min, bool have_mtp) const {
        if (look_len <= 0) return false;
        if (!have_mtp) return true;
        if (look_len >= skip_lookup_min) return true;
        const int lb = look_bin(match_len);
        const double q_lk = bin_q(lk[lb], look_prior(lb));
        const double r_lk = expected_tokens_geom(look_len, q_lk) / cost(1 + look_len);
        const double c_plain = cost(1);
        // Strong match (>= 6 tokens) that clearly beats plain decode by >= 1.45x avoids MTP launch latency
        return (match_len >= 6 && look_len >= 2 && r_lk >= (1.45 / c_plain));
    }

    // Renewal-reward continuation check for MTP depth > 1 during mtp_draft stop_cb
    bool should_stop_mtp_chain(int done_depth_idx, float prob, int max_k, double& E_cur, double& run_cur,
                               double spent_draft_ms) const {
        const int cur_len = done_depth_idx + 1;
        if (cur_len >= max_k) return true;
        const int bd = prob_bin(prob);
        const double q_d = mp_q(done_depth_idx, bd);
        if (done_depth_idx == 0) {
            run_cur = q_d;
            E_cur = 1.0 + run_cur;
        } else {
            run_cur *= q_d;
            E_cur += run_cur;
        }
        // Always allow at least 2 draft tokens when step 0 is reasonably confident (>= 0.45)
        if (cur_len < 2 && prob >= 0.45f) return false;
        const double r_cur  = E_cur / (spent_draft_ms + cost(1 + cur_len));
        // Optimistic next-step reward using best calibrated chain acceptance rate
        double q_next = 0.0;
        for (int b = 0; b < P_BINS; ++b) q_next = std::max(q_next, mp_q(1, b));
        // Cap optimism by last step's observed probability prior
        q_next = std::min(q_next, std::max(0.25, (double) prob * 0.95));
        const double E_next = E_cur + run_cur * q_next;
        const double r_next = E_next / (spent_draft_ms + mtp_step_ms + cost(1 + cur_len + 1));
        return r_next <= r_cur;
    }

    void record_draft_step_ms(double ms_per_step) {
        if (ms_per_step > 0.05 && ms_per_step < 50.0) {
            mtp_step_ms = 0.85 * mtp_step_ms + 0.15 * ms_per_step;
        }
    }

    void record_verify(int B, double verify_ms, Src src, int bin, int offered, int accepted,
                       const std::vector<float>& mtp_probs) {
        ++tick;
        if (B >= 1 && B <= MAX_T && verify_ms > 0.1 && verify_ms < 500.0) {
            if (cn[B] == 0) cw[B] = verify_ms;
            else {
                const double alpha = (cn[B] < 8) ? 0.35 : 0.18;
                cw[B] = (1.0 - alpha) * cw[B] + alpha * verify_ms;
            }
            ++cn[B];
            last[B] = tick;
        }
        auto upd = [](Bin& b, int acc, int dr) {
            constexpr double DECAY = 0.97;
            b.dr  = b.dr * DECAY + (double) dr;
            b.acc = b.acc * DECAY + (double) acc;
        };
        if (src == SRC_LOOK && offered > 0) {
            upd(lk[std::max(0, std::min(3, bin))], accepted, offered);
        } else if (src == SRC_PRED && offered > 0) {
            upd(pr[std::max(0, std::min(2, bin))], accepted, offered);
        } else if (src == SRC_MTP && !mtp_probs.empty()) {
            const int n_eval = std::min((int) mtp_probs.size(), std::min(offered, accepted + 1));
            for (int d = 0; d < n_eval; ++d) {
                const int dg = (d == 0) ? 0 : 1;
                const int pb = prob_bin(mtp_probs[(size_t) d]);
                upd(mp[dg][pb], (d < accepted) ? 1 : 0, 1);
            }
        }
    }
};

// How many drafts to make when the drafter's are drawn from its own distribution. One rule for them and for tokens copied after
// a matching run: one more draft pays while the token it is expected to add is worth more than what the engine makes in the
// same time, at its rate over the last rounds.
class NcDraftDepth {
public:
    // `q` is the probability the drafter gave the token it has just drawn. `reach` is the chance that the verify pass gets as
    // far as the next draft: 1.0 before the first draft of a round.
    bool stop_after(float q, double& reach) const {
        const double a = drawn_[NcSpecPolicy::prob_bin(q)].rate();
        reach *= a;
        return !pays(reach * a, draft_ms_ + row_ms());   // the next draft will do about as well as this one
    }

    // The chance that the verify pass keeps all the drawn drafts, which have the probabilities `q`
    double reach_of(const std::vector<float>& q) const {
        double reach = 1.0;
        for (const float p : q) reach *= drawn_[NcSpecPolicy::prob_bin(p)].rate();
        return reach;
    }

    // How many of `n` tokens copied after a run of `match_len` equal ones to verify, behind drafts that are kept with chance `reach`
    int copied(int match_len, int n, double reach) const {
        const Copy& c = copy_[match_len >= LONG_MATCH];
        reach *= c.first.rate();
        int k = 0;
        for (; k < n && pays(reach, row_ms()); ++k) reach *= c.next.rate();
        return k;
    }

    // Whether a round of `n` copied tokens alone beats a round with the drafter
    bool copy_beats_drafter(int match_len, int n) const {
        const Copy& c = copy_[match_len >= LONG_MATCH];
        double tokens = 1.0, reach = c.first.rate();
        for (int k = 0; k < n; ++k, reach *= c.next.rate()) tokens += reach;
        return n > 0 && pays(tokens - drafter_.tokens, all_.ms + row_ms() * (1 + n - mean_b_) - drafter_.ms);
    }

    void record_draft(double ms, int n_drafts) {
        if (n_drafts <= 0) return;
        draft_ms_ += 0.1 * (ms / n_drafts - draft_ms_);
    }

    // A round verified the drawn drafts with the probabilities `q` and then `n_copied` tokens, and kept `accepted` of them all.
    void record_round(double verify_ms, double round_ms, int tokens, const std::vector<float>& q, int n_copied, int match_len, int accepted) {
        const int n_drawn = (int) q.size(), B = 1 + n_drawn + n_copied;
        if (B <= 0 || B > NcSpecPolicy::MAX_T) return;
        // The first pass of a size also builds its command graph.
        if (!seen_[B]) {
            seen_[B] = true;
            return;
        }
        all_.add(tokens, round_ms);
        if (n_drawn > 0) drafter_.add(tokens, round_ms);
        const double db = B - mean_b_, dv = verify_ms - mean_v_;
        mean_b_ += NEW * db;
        mean_v_ += NEW * dv;
        var_b_  = (1.0 - NEW) * (var_b_ + NEW * db * db);
        cov_bv_ = (1.0 - NEW) * (cov_bv_ + NEW * db * dv);
        for (int d = 0; d < n_drawn && d <= accepted; ++d) drawn_[NcSpecPolicy::prob_bin(q[(size_t) d])].add(d < accepted);
        Copy& c = copy_[match_len >= LONG_MATCH];
        for (int d = n_drawn; d < n_drawn + n_copied && d <= accepted; ++d) (d == n_drawn ? c.first : c.next).add(d < accepted);
    }

private:
    static constexpr double NEW        = 0.02;   // weight of the newest round in the averages
    static constexpr int    LONG_MATCH = 4;

    // How often drafts of one kind are kept, starting from a measured value
    struct Kept {
        double prior, tested = 0.0, kept = 0.0;
        double rate() const { return (kept + 32.0 * prior) / (tested + 32.0); }
        void add(bool ok) {
            tested = 0.98 * tested + 1.0;
            kept   = 0.98 * kept + (ok ? 1.0 : 0.0);
        }
    };
    struct Copy {
        Kept first, next;   // the first copied token, and one whose predecessor was kept
    };
    // The mean round
    struct Round {
        double tokens = 2.0, ms = 9.0;
        void add(double t, double m) {
            tokens += NEW * (t - tokens);
            ms     += NEW * (m - ms);
        }
    };

    bool pays(double tokens, double ms) const { return tokens * all_.ms > all_.tokens * ms; }

    // What one more row adds to a verify pass: the slope of its time over its size, held near the start value while sizes vary little
    double row_ms() const { return std::max(0.0, (cov_bv_ + 0.5 * ROW_MS) / (var_b_ + 0.5)); }

    // The start values were measured on coding-agent replies at temperature 1, on two RX 7900 XTX.
    static constexpr double ROW_MS = 0.8;
    Round  all_, drafter_;
    double draft_ms_ = 0.5;
    double mean_b_ = 3.0, mean_v_ = 7.5, var_b_ = 1.0, cov_bv_ = ROW_MS;
    Kept   drawn_[NcSpecPolicy::P_BINS] = {{0.33}, {0.45}, {0.48}, {0.52}, {0.57}, {0.64}, {0.67}, {0.93}};
    Copy   copy_[2] = {{{0.34}, {0.68}}, {{0.70}, {0.77}}};
    bool   seen_[NcSpecPolicy::MAX_T + 1]{};
};

}  // namespace fnx::nc
