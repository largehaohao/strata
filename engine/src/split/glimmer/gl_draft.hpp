// Which drafts a verify pass holds: what is known of the coming tokens besides the drafter's table, and the tree made of it.
#pragma once

#include "gl_config.hpp"
#include "gl_draft_net.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numeric>
#include <vector>

namespace fnx::gl {

// The target's likeliest tokens behind one row of a verify pass, best first. id -1: none.
struct RowBest {
    static constexpr int K = 8;
    int32_t id[K];
    float   p[K];
    RowBest() { std::fill(id, id + K, -1); std::fill(p, p + K, 0.0f); }
};

// What the conversation says about the token behind a path.
struct Hint {
    int32_t copied = -1;          // what followed where the last tokens stood before, and the length of that match
    int     match  = 0;
    const RowBest* old = nullptr; // what the target expected behind a draft it did not accept, when that ended like the path does
    int     old_match = 0;        // tokens they share at the end, up to 8
    uint32_t pairs = 0;           // how often the last two tokens stood together before, and what followed most
    int32_t  after[2] = {-1, -1};
    std::function<uint32_t(int32_t)> count;     // how often `token` followed them
};
// The hint for the accepted tokens and path[0 .. n-1] behind them.
using HintLookup = std::function<Hint(const int32_t* path, int n)>;

// How the target will draw its tokens. Without noise: greedy.
struct Draw {
    const TokenNoise* noise = nullptr;
    size_t pos         = 0;       // of the token behind the anchor
    float  temperature = 1.0f;
};

// Weight of the noise in the choice of the drafter's candidates, whose log-probabilities are less certain than the target's.
constexpr float DRAFT_NOISE = 0.7f;

// Text and passes of the running conversation as a source of hints.
class DraftHints {
public:
    // Begins a reply to `prompt`. Only what the last conversation did not hold is indexed.
    void start(const std::vector<int>& prompt) {
        const auto& have = text_.history();
        if (have.size() > prompt.size() || !std::equal(have.begin(), have.end(), prompt.begin())) {
            text_.reset();
            contexts_.clear();
            nexts_.clear();
        }
        for (size_t i = text_.size(); i < prompt.size(); ++i) add(prompt[i]);
        for (Pass& p : passes_) p.plan.rows = 0;
    }
    void reset() {
        text_.reset();
        contexts_.reset();
        nexts_.reset();
        for (Pass& p : passes_) p.plan.rows = 0;
        turn_ = 0;
    }
    void add(int token) {
        if (token < 0 || token >= VOCAB) return;
        text_.append(token);
        const auto& h = text_.history();
        const size_t n = h.size();
        if (n < 3) return;
        const int a = h[n - 3], b = h[n - 2];
        if (a < 0 || a >= VOCAB || b < 0 || b >= VOCAB) return;
        const uint64_t ctx = pair(a, b);
        const uint32_t count = ++nexts_[next(ctx, token)];
        Context& c = contexts_[ctx];
        ++c.n;
        if (c.id[0] == token) c.count[0] = count;
        else if (count > c.count[0]) { if (c.id[1] == token || c.count[0] >= c.count[1]) { c.id[1] = c.id[0]; c.count[1] = c.count[0]; } c.id[0] = token; c.count[0] = count; }
        else if (c.id[1] == token || count > c.count[1]) { c.id[1] = token; c.count[1] = count; }
    }
    // The verify pass `plan`, whose anchor is token `anchor_pos` of the conversation, was accepted up to row `last`. best(r): what
    // the target expected behind row r.
    template <class F> void saw(const VerifyPlan& plan, int last, size_t anchor_pos, F&& best) {
        Pass& p = passes_[turn_++ % passes_.size()];
        p.plan = plan;
        p.anchor_pos = anchor_pos;
        for (int r = 0; r < plan.rows; ++r) p.best[(size_t) r] = plan.path[last] >> r & 1u ? RowBest{} : best(r);
    }
    HintLookup lookup() { return [this](const int32_t* path, int n) { return hint(path, n); }; }

private:
    // Open addressing; key 0 is a free place.
    template <class V> class Table {
    public:
        V& operator[](uint64_t key) {
            if (2 * (used_ + 1) > slots_.size()) grow();
            Slot& s = slots_[place(key + 1)];
            if (!s.key) { s.key = key + 1; ++used_; }
            return s.value;
        }
        const V* find(uint64_t key) const {
            if (slots_.empty()) return nullptr;
            const Slot& s = slots_[place(key + 1)];
            return s.key ? &s.value : nullptr;
        }
        void clear() { std::fill(slots_.begin(), slots_.end(), Slot{}); used_ = 0; }
        void reset() { std::vector<Slot>().swap(slots_); used_ = 0; }
    private:
        struct Slot { uint64_t key = 0; V value{}; };
        size_t place(uint64_t k) const {
            size_t i = (size_t) TokenNoise::mix(k) & (slots_.size() - 1);
            while (slots_[i].key && slots_[i].key != k) i = (i + 1) & (slots_.size() - 1);
            return i;
        }
        void grow() {
            std::vector<Slot> old(std::max<size_t>(1024, 2 * slots_.size()));
            old.swap(slots_);
            for (const Slot& s : old) if (s.key) slots_[place(s.key)] = s;
        }
        std::vector<Slot> slots_;
        size_t used_ = 0;
    };
    struct Context { uint32_t n = 0, count[2] = {0, 0}; int32_t id[2] = {-1, -1}; };
    struct Pass { VerifyPlan plan; size_t anchor_pos = 0; std::array<RowBest, MAX_VERIFY_B> best; };
    static_assert(VOCAB <= 1 << 18);
    static uint64_t pair(int32_t a, int32_t b) { return (uint64_t) (uint32_t) a << 18 | (uint32_t) b; }
    static uint64_t next(uint64_t ctx, int32_t t) { return ctx << 18 | (uint32_t) t; }

    Hint hint(const int32_t* path, int n) {
        Hint h;
        if (text_.propose_after(path, n, 1, &h.copied, &h.match) <= 0) { h.copied = -1; h.match = 0; }
        const auto& t = text_.history();
        const int   have = (int) t.size() + n;
        const auto  at = [&](int i) { return i < (int) t.size() ? t[(size_t) i] : path[i - (int) t.size()]; };
        if (have < 2) return h;
        const int32_t p0 = at(have - 2), p1 = at(have - 1);
        if (p0 >= 0 && p0 < VOCAB && p1 >= 0 && p1 < VOCAB) {
            const uint64_t ctx = pair(p0, p1);
            if (const Context* c = contexts_.find(ctx)) {
                h.pairs = c->n;
                std::copy(c->id, c->id + 2, h.after);
                h.count = [this, ctx](int32_t token) {
                    if (token < 0 || token >= VOCAB) return 0u;
                    const uint32_t* k = nexts_.find(next(ctx, token));
                    return k ? *k : 0u;
                };
            }
        }
        // Among equal matches the row at the nearest position counts, then the latest.
        int near = 0;
        for (size_t back = passes_.size(); back > 0; --back) {
            const Pass& p = passes_[(turn_ + passes_.size() - back) % passes_.size()];
            for (int r = 1; r < p.plan.rows; ++r) {
                if (p.best[(size_t) r].id[0] < 0 || p.plan.token[r] != at(have - 1)) continue;
                int m = 0, row = r;
                for (; m < 8 && m < have; ++m) {
                    const int before = (int) p.anchor_pos - (m - p.plan.at[r]);       // once the row's path is used up: the text in front
                    if (m > p.plan.at[r] && before < 0) break;
                    const int32_t token = m <= p.plan.at[r] ? p.plan.token[row] : t[(size_t) before];
                    if (token != at(have - 1 - m)) break;
                    if (m < p.plan.at[r]) row = p.plan.parent[row];
                }
                const int apart = std::abs((int) p.anchor_pos + p.plan.at[r] - (have - 1));
                if (m > h.old_match || (m == h.old_match && apart <= near)) { h.old = &p.best[(size_t) r]; h.old_match = m; near = apart; }
            }
        }
        return h;
    }

    strata::spec::SuffixDrafter text_{3, 64};
    Table<Context>  contexts_;
    Table<uint32_t> nexts_;
    std::array<Pass, 4> passes_;
    size_t turn_ = 0;
};

// Milliseconds of a decode step with `rows` rows, draft included: Muse-Glimmer-1.5-30B Q8_0 on two RX 7900 XTX. Only the shape counts.
// Beyond 16 rows the matrix unit needs a second tile.
inline float step_ms(int rows) { return rows <= 16 ? 24.0f + 0.06f * (float) rows : 27.0f + 0.165f * (float) (rows - 17); }

// Behind the drafter's last position there is copied text only: log-odds from the length of the match.
constexpr float COPY_ALONE_BASE = -0.6f, COPY_ALONE_LENGTH = 0.95f;

// The tokens that may stand behind a path, and how likely each is.
struct Candidates {
    static constexpr int MAX = DF_SEL_TOPK + 6;
    int     n = 0;
    int32_t id[MAX];
    float   chance[MAX];
    float   share[MAX];      // under the drafter alone
};

// How often a candidate is the target's token: a softmax over the scores a small network gives the candidates and "none of them". It
// sees a candidate's log-probability under the drafter, the noise the target will add to it and the hints, and how sure the drafter
// is here and was on the way. Fitted to replies of Muse-Glimmer-1.5-30B Q8_0 to coding agent prompts the drafter was not tuned on.
// `scores`: the drafter's for its candidates `ids` behind the path. lost: the path left the drafter's candidates, and the scores are
// those behind its best one. share: the lowest share on the path. depth: the tokens on the path.
inline Candidates mix_candidates(const int32_t* ids, const float* scores, bool lost, float share, const Hint& hint, const Draw& draw, int depth) {
    const MixNet& net = draw.noise ? MIX_SAMPLED : MIX_GREEDY;
    const float inv_t = draw.noise ? 1.0f / draw.temperature : 1.0f;
    Candidates c;
    float top = -1e30f, sum = 0.0f, best = 0.0f;
    for (int j = 0; j < DF_SEL_TOPK; ++j) if (ids[j] >= 0) top = std::max(top, scores[j]);
    for (int j = 0; j < DF_SEL_TOPK; ++j) {
        if (ids[j] < 0) continue;
        c.id[c.n] = ids[j];
        sum += c.share[c.n++] = std::exp((scores[j] - top) * inv_t);
    }
    const int own = c.n;
    for (int j = 0; j < own; ++j) best = std::max(best, c.share[j] /= sum);
    const auto add = [&](int32_t id) {
        if (id < 0 || std::find(c.id, c.id + c.n, id) != c.id + c.n) return;
        c.id[c.n]      = id;
        c.share[c.n++] = 0.3f;
    };
    add(hint.copied);
    if (hint.old) for (int j = 0; j < 3; ++j) add(hint.old->id[j]);
    for (int32_t id : hint.after) add(id);
    static_assert(Candidates::MAX == DF_SEL_TOPK + 1 + 3 + 2);

    constexpr float RARE = 0.003f;
    const float log_share = std::log(std::max(share, 1e-4f)), log_match = std::log((float) std::max(hint.match, 1));
    const float log_old = std::log((float) std::max(hint.old_match, 1)), pairs = (float) hint.pairs;
    float old_best = RARE, x[Candidates::MAX][MixNet::X];
    float likeliest[3] = {-14.0f, -14.0f, -14.0f}, noise_mean = 0.0f, entropy = 0.0f, copied_draft = 0.0f;
    for (int j = 0; j < c.n; ++j) {
        const bool  mine   = j < own, copied = hint.match > 0 && c.id[j] == hint.copied;
        const float draft  = mine ? std::max(std::log(std::max(c.share[j], 1e-12f)), -14.0f) : 0.0f;
        const float noise  = draw.noise ? std::max((*draw.noise)(draw.pos + (size_t) depth, c.id[j]), -3.0f) : 0.0f;
        const float paired = hint.pairs ? std::log(((float) hint.count(c.id[j]) + 0.1f) / (pairs + 1.0f)) : 0.0f;
        float old = 0.0f;
        if (hint.old) {
            const int at = (int) (std::find(hint.old->id, hint.old->id + RowBest::K, c.id[j]) - hint.old->id);
            const float p = std::max(at < RowBest::K ? hint.old->p[at] : 0.0f, RARE);
            old_best = std::max(old_best, p);
            old = std::log(p);
        }
        if (mine) {
            const float p = std::exp(draft);
            noise_mean += p * noise;
            entropy    -= p * draft;
            if (copied) copied_draft = draft;
            float d = draft;
            for (float& l : likeliest) if (d > l) std::swap(d, l);
        }
        const float row[MixNet::X] = {draft, lost ? draft : 0.0f, noise, noise * log_share, mine ? 0.0f : 1.0f,
                                      copied ? 1.0f : 0.0f, copied ? log_match : 0.0f, paired, old, old * log_old};
        std::copy(row, row + MixNet::X, x[j]);
    }
    const float has_old = hint.old ? 1.0f : 0.0f;
    const float y[MixNet::Y] = {1.0f, log_share, std::log(std::max(1.0f - best, 1e-4f)), lost ? 1.0f : 0.0f, std::log1p(pairs),
                                hint.match > 0 ? 1.0f : 0.0f, has_old, has_old * log_old, has_old * std::log(old_best),
                                top * inv_t, top * inv_t + std::log(sum), likeliest[0], likeliest[1], likeliest[2],
                                noise_mean, entropy, copied_draft, (float) depth, depth == 0 ? 1.0f : 0.0f};
    const auto layer = [](float* z, const float (*in)[MixNet::H], const float* x, int n) {
        for (int i = 0; i < n; ++i) if (x[i] != 0.0f) for (int h = 0; h < MixNet::H; ++h) z[h] += in[i][h] * x[i];
    };
    const auto score = [](const float* direct, const float* x, int n, const float* out, float* z) {
        float s = std::inner_product(direct, direct + n, x, 0.0f);
        for (int h = 0; h < MixNet::H; ++h) z[h] = out[h] * z[h] / (1.0f + std::fabs(z[h]));
        return std::accumulate(z, z + MixNet::H, s);
    };
    float z[MixNet::H], place[MixNet::H], v[Candidates::MAX];
    std::copy(net.none_bias, net.none_bias + MixNet::H, z);
    layer(z, net.none_in, y, MixNet::Y);
    const float none = score(net.none, y, MixNet::Y, net.none_out, z);
    std::copy(net.place_bias, net.place_bias + MixNet::H, place);
    layer(place, net.place_in, y, MixNet::Y);
    for (int j = 0; j < c.n; ++j) {
        std::copy(place, place + MixNet::H, z);
        layer(z, net.token_in, x[j], MixNet::X);
        v[j] = score(net.token, x[j], MixNet::X, net.out, z);
    }
    float max_v = none;
    for (int j = 0; j < c.n; ++j) max_v = std::max(max_v, v[j]);
    float all = std::exp(none - max_v);
    for (int j = 0; j < c.n; ++j) all += c.chance[j] = std::exp(v[j] - max_v);
    for (int j = 0; j < c.n; ++j) c.chance[j] /= all;
    for (int j = 0; j < c.n; ++j) c.share[j] = std::min(c.share[j], share);
    return c;
}

// Picks the rows with the most expected tokens per millisecond. The likeliest path always grows next, so the first n rows are the
// best n rows, and only their number is left to choose. Whatever they hold, the target's own tokens decide.
inline VerifyPlan plan_verify(const DraftTable& d, int32_t anchor, int max_rows, int max_depth, bool tree, const HintLookup& hints = {}, const Draw& draw = {}) {
    max_rows = std::max(1, std::min(max_rows, MAX_VERIFY_B));
    if (!hints) max_depth = std::min(max_depth, DF_DRAFT_K);
    // `tok` behind `row`; scores: the row of the drafter's next table that holds behind it; share: the lowest on the path
    struct Next { float reach, share; int row, depth, scores; bool lost; int32_t tok; };
    std::vector<Next> open;
    VerifyPlan p;
    const auto later = [](const Next& a, const Next& b) { return a.reach < b.reach; };
    const auto push = [&](const Next& n) {
        if (!(n.reach > 1e-4f)) return;
        open.push_back(n);
        std::push_heap(open.begin(), open.end(), later);
    };
    const auto expand = [&](int row, const Next& from) {
        const int depth = from.depth;
        if (depth >= max_depth) return;
        Hint hint;
        if (hints) {
            int32_t path[MAX_VERIFY_B];
            for (int r = row, k = depth; k > 0; r = p.parent[r]) path[--k] = p.token[r];
            hint = hints(path, depth);
        }
        if (depth >= DF_DRAFT_K) {
            if (hint.match > 0) push({from.reach / (1.0f + std::exp(-(COPY_ALONE_BASE + COPY_ALONE_LENGTH * std::log((float) hint.match)))), from.share, row, depth, 0, true, hint.copied});
            return;
        }
        const float*     s = d.score[depth][from.scores];
        const Candidates c = mix_candidates(d.id[depth], s, from.lost, from.share, hint, draw, depth);
        const int     best = (int) (std::max_element(c.chance, c.chance + c.n) - c.chance), top = (int) (std::max_element(s, s + DF_SEL_TOPK) - s);
        for (int j = 0; j < c.n; ++j) {
            if (j != best && !tree) continue;
            const int own = (int) (std::find(d.id[depth], d.id[depth] + DF_SEL_TOPK, c.id[j]) - d.id[depth]);
            push({from.reach * c.chance[j], c.share[j], row, depth, own < DF_SEL_TOPK ? own : top, own == DF_SEL_TOPK, c.id[j]});
        }
    };
    expand(p.add(0, anchor), {1.0f, 1.0f, 0, 0, 0, false, anchor});
    float tokens = 1.0f, best = 0.0f;
    int   best_rows = 1;
    for (;;) {
        const float rate = tokens / step_ms(p.rows);
        if (rate > best) { best = rate; best_rows = p.rows; }
        if (p.rows == max_rows || open.empty()) break;
        std::pop_heap(open.begin(), open.end(), later);
        Next n = open.back();
        open.pop_back();
        tokens += n.reach;
        const int row = p.add(n.row, n.tok);
        ++n.depth;
        expand(row, n);
    }
    p.rows = best_rows;
    return p;
}

}  // namespace fnx::gl
