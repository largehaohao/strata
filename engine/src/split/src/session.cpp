#include "session.hpp"
#include "env.hpp"
#include "lookup.hpp"
#include "lookup_v3.hpp"
#if defined(FNX_GPU_SAM) && FNX_GPU_SAM
#include "gpu_sam_bridge.hpp"
#endif
#include "dinkelbach.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <optional>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace fnx {

namespace {
constexpr size_t PARK_MIN = 1024;   // a conversation shorter than this is read again rather than parked
constexpr size_t ROOT_MIN = 1024;   // a first message (system prompt and tools) this long is parked on its own
// ... when it is a system or developer message (the role token after <|im_start|>): what other conversations share. A
// first user message stays with its conversation (copying it on its own cost 2 s of a 114k read)
constexpr int ROLE_SYSTEM = 8678, ROLE_DEVELOPER = 33259;
constexpr int ROLE_USER = 846, ROLE_TOOL = 13766;
// a parked first message carries checkpoints this far apart inside it: a prompt whose first message changes near its
// end (pi's system prompt ends with the AGENTS.md files) starts from the last one before the change
constexpr size_t ROOT_STEP = 4096;
// a live conversation cut back by at least this many tokens is parked first, however much the new prompt shares
constexpr size_t DROP_PARK_MIN = 2048;
constexpr size_t MAX_CKPTS = 6;     // checkpoints kept per conversation
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

double Dist::prob(int id) const {
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == id) return p[i];
    return 0.0;
}

Dist make_dist(const std::vector<std::pair<float, int>>& cand, const Sampling& s) {
    const int k = (s.top_k <= 0 || s.top_k > (int) cand.size()) ? (int) cand.size() : s.top_k;
    int keep = k;
    const double mx = cand[0].first;
    if (s.top_p < 1.f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) cand[i].first - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) cand[i].first - mx) / sum;
            if (cum >= (double) s.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (s.min_p > 0.f) {
        const float thresh = cand[0].first + std::log(s.min_p);
        for (int i = 1; i < keep; ++i)
            if (cand[i].first < thresh) {
                keep = i;
                break;
            }
    }
    Dist d;
    const double inv_t = 1.0 / s.temperature, smx = cand[0].first * inv_t;
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        d.ids.push_back(cand[i].second);
        d.p.push_back(std::exp(cand[i].first * inv_t - smx));
        sum += d.p.back();
    }
    for (double& v : d.p) v /= sum;
    return d;
}

int draw(const Dist& d, double u) {
    double cum = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        cum += d.p[i];
        if (u < cum) return d.ids[i];
    }
    return d.ids.back();
}

namespace {
// The ring counts image positions towards the window but never penalizes an image ID.
class PenaltyWindow {
public:
    PenaltyWindow(const std::vector<int>& seq, const Sampling& s) : ring_(s.pen_last_n, Engine::IMAGE_TOK) {
        row.repeat = s.pen_repeat;
        row.freq = s.pen_freq;
        row.present = s.pen_present;
        const size_t start = seq.size() - std::min(seq.size(), ring_.size());
        index_.reserve(seq.size() - start);
        for (size_t i = start; i < seq.size(); ++i) append(seq[i]);
    }

    int append(int token) {
        if (ring_.empty()) return Engine::IMAGE_TOK;
        const int old = replace(next_, token);
        if (++next_ == ring_.size()) next_ = 0;
        return old;
    }

    // Save the evictions so even a draft chain longer than the penalty window can be undone.
    void append_draft(int token) {
        if (ring_.empty()) return;
        int& old = evicted_.at(draft_count_);
        old = append(token);
        ++draft_count_;
    }
    void discard_drafts() {
        while (draft_count_) {
            const int old = evicted_[--draft_count_];
            if (!next_) next_ = ring_.size();
            replace(--next_, old);
        }
    }

    Engine::Penalties::Row row;
private:
    int replace(size_t slot, int token) {
        const int old = ring_[slot];
        if (old == token) return old;
        ring_[slot] = token;
        if (old < Engine::IMAGE_TOK) {
            const size_t pos = index_.at(old);
            if (--row.counts[pos].second == 0) {
                row.counts[pos] = row.counts.back();
                index_[row.counts[pos].first] = pos;
                row.counts.pop_back();
                index_.erase(old);
            }
        }
        if (token < Engine::IMAGE_TOK) {
            auto [it, fresh] = index_.emplace(token, row.counts.size());
            if (fresh) row.counts.emplace_back(token, 1);
            else ++row.counts[it->second].second;
        }
        return old;
    }
    size_t next_ = 0;
    std::vector<int> ring_;
    std::unordered_map<int, size_t> index_;
    std::array<int, MAXT - 1> evicted_;
    size_t draft_count_ = 0;
};
}  // namespace

Engine::Penalties::Row penalty_row(const std::vector<int>& seq, const Sampling& s) {
    return PenaltyWindow(seq, s).row;
}

bool penalizes(const Sampling& s) {
    return s.temperature > 0.f && s.pen_last_n > 0 && (s.pen_repeat != 1.f || s.pen_freq != 0.f || s.pen_present != 0.f);
}

void check_sampling(const Sampling& s) {
    auto bad = [](const std::string& what) { throw std::runtime_error("sampling: " + what); };
    if (!std::isfinite(s.temperature) || s.temperature < 0.f) bad("temperature must be a finite number >= 0");
    if (s.temperature == 0.f) return;   // greedy: the other values are not used
    if (!(s.top_p > 0.f && s.top_p <= 1.f)) bad("top_p must be in (0, 1]");
    if (!(s.min_p >= 0.f && s.min_p <= 1.f)) bad("min_p must be in [0, 1]");
    if (s.top_k < 0) bad("top_k must be >= 0");
    if (!(std::isfinite(s.pen_repeat) && s.pen_repeat > 0.f)) bad("penalty_repeat must be a finite number > 0");
    if (!std::isfinite(s.pen_freq) || !std::isfinite(s.pen_present)) bad("penalty_freq and penalty_present must be finite");
    if (s.pen_last_n < 0) bad("penalty_last_n must be >= 0");
    if (penalizes(s) && s.pen_last_n > Engine::PEN_CAP) bad("penalty_last_n above " + std::to_string(Engine::PEN_CAP));
}

int sample_token(const std::vector<std::pair<float, int>>& cand, const Sampling& s, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    return draw(make_dist(cand, s), unif(rng));
}

const char* finish_name(Finish f) {
    switch (f) {
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::cancel: return "cancel";
    }
    return "?";
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, std::shared_ptr<ConvCache> cache, int lane)
    : e_(e), K_(K), LK_(lookup_k), eos_(std::move(eos)), turn_(turn), lane_(lane), cache_(std::move(cache)) {
    speculate = K_ > 0 && env_int("FNX_SPECULATE", 1) != 0;   // 0: one row a window, no drafts (the reference a speculative run must equal; tests)
    if (K_ < 0 || K_ + 1 > MAXT) throw std::runtime_error("session: K must be 0.." + std::to_string(MAXT - 1));
    if (LK_ < 0 || LK_ + 1 > MAXT) throw std::runtime_error("session: lookup drafts must be 0.." + std::to_string(MAXT - 1));
    if (!cache_) throw std::runtime_error("session: no cache");
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, size_t cache_bytes, int lane)
    : Session(e, K, lookup_k, std::move(eos), turn, std::make_shared<ConvCache>(), lane) {
    cache_->budget = cache_bytes;
}

bool Session::is_eos(int t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }

void Session::read(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints) {
    if (prompt.empty()) throw std::runtime_error("session: an empty prompt");
    e_.use_lane(lane_);
    if ((int) prompt.size() + 1 > e_.max_ctx()) throw Refused("session: the prompt does not fit the context");
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int) prompt.size();
    const size_t body = (size_t) n - 1;   // the tokens the engine is to hold before generate()
    const bool caching = cache_->budget > 0 && hints.cache;
    // Opt-in cache experiments. Zero keeps the released parking and checkpoint schedule.
    const long long rewind_keep = env_int("FNX_REWIND_KEEP", 0);
    const long long checkpoint_every = env_int("FNX_PROMPT_CHECKPOINT_EVERY", 0);
    if (rewind_keep < 0) throw std::runtime_error("FNX_REWIND_KEEP: must be >= 0");
    if (checkpoint_every < 0 || (checkpoint_every > 0 && checkpoint_every < 1024))
        throw std::runtime_error("FNX_PROMPT_CHECKPOINT_EVERY: must be 0 or >= 1024");
    // how much of a conversation the prompt can start from: all of it when the prompt extends it, else its longest
    // checkpoint inside the shared prefix (ck: that checkpoint, -1 for all)
    auto usable = [&](const std::vector<int>& toks, const std::vector<State>& ckpts, int& ck) -> size_t {
        size_t c = 0;
        while (c < toks.size() && c < body && toks[c] == prompt[c]) ++c;
        ck = -1;
        if (c == toks.size()) return c;
        size_t best = 0;
        for (size_t i = 0; i < ckpts.size(); ++i)
            if (ckpts[i]->tokens.size() <= c && ckpts[i]->tokens.size() >= best) {
                best = ckpts[i]->tokens.size();
                ck = (int) i;
            }
        return best;
    };
    const std::vector<int> hist = e_.history();
    int ck_live = -1;
    const size_t from_live = usable(hist, live_.ckpts, ck_live);
    int best_parked = -1, ck_parked = -1;
    size_t from_parked = 0;
    for (size_t i = 0; i < cache_->parked.size(); ++i) {
        int ck = -1;
        const size_t u = usable(cache_->parked[i].kv->tokens, cache_->parked[i].ckpts, ck);
        if (u > from_parked) {
            from_parked = u;
            best_parked = (int) i;
            ck_parked = ck;
        }
    }
    // the live sequence goes to host memory when the prompt leaves most of it (another conversation)
    auto park_live = [&] {
        if (caching) park_live_();
    };
    if (from_parked > from_live) {
        park_live();
        Conv c = std::move(cache_->parked[(size_t) best_parked]);
        cache_->parked.erase(cache_->parked.begin() + best_parked);
        const auto t_load = std::chrono::steady_clock::now();
        try {
            e_.load_state(*c.kv);
        } catch (const Refused&) {   // no pages for it: the lane holds what it held, and the conversation stays parked
            cache_->parked.push_back(std::move(c));
            throw;
        }
        if (ck_parked >= 0) e_.load_state(*c.ckpts[(size_t) ck_parked]);
        c.kv.reset();
        live_ = std::move(c);
        std::fprintf(stderr, "conversation cache: restored %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", from_parked, ms_since(t_load),
                     cache_->parked.size(), cache_->bytes_held(live_));
    } else if (from_live < hist.size()) {
        const size_t dropped = hist.size() - from_live;
        const bool would_park = from_live * 2 < hist.size() || dropped >= DROP_PARK_MIN;
        // Keep the K/V already on the lane for a short rewind of the same conversation. A usable checkpoint and
        // at least half the old prefix must remain; switching conversations and resetting still park as before.
        const bool keep_rewind = rewind_keep > 0 && ck_live >= 0 && from_live > 0 &&
                                 from_live * 2 >= hist.size() && dropped <= (size_t) rewind_keep;
        if (would_park && !keep_rewind) park_live();
        else if (caching && would_park && keep_rewind)
            std::fprintf(stderr, "conversation cache: skipped rewind park, kept=%zu dropped=%zu threshold=%lld (checkpoint, at least half retained)\n",
                         from_live, dropped, rewind_keep);
        if (ck_live >= 0) {
            e_.load_state(*live_.ckpts[(size_t) ck_live]);
        } else {
            e_.reset();
            live_ = Conv{};
        }
    }
    // checkpoints past where the engine now is belong to the text it left
    e_.set_images(hints.images);
    const size_t at = (size_t) e_.pos();
    while (!live_.ckpts.empty() && live_.ckpts.back()->tokens.size() > at) live_.ckpts.pop_back();
    live_.used = ++cache_->clock;
    st.prompt_tokens = n;
    st.reused = (int) at;
    // the rest, with a checkpoint at the prompt's last message boundary and at keep=N; a prompt read from the start
    // also leaves its first message (the system prompt, with the tools) parked as a conversation of its own
    std::vector<size_t> cps;
    if (caching) {
        for (size_t i = body; i-- > at + 1;)
            if (prompt[i] == turn_) {
                cps.push_back(i);
                break;
            }
        if (hints.keep > (int) at && (size_t) hints.keep < body) cps.push_back((size_t) hints.keep);
    }
    size_t root = 0;
    if (caching && at == 0 && body > 1 && prompt[0] == turn_ && (prompt[1] == ROLE_SYSTEM || prompt[1] == ROLE_DEVELOPER))
        for (size_t i = 1; i < body; ++i)
            if (prompt[i] == turn_) {
                if (i >= ROOT_MIN) {
                    root = i;
                    cps.push_back(i);
                    for (size_t k = ROOT_STEP; k < root; k += ROOT_STEP) cps.push_back(k);
                }
                break;
            }
    std::sort(cps.begin(), cps.end());
    cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
    // Snapshots must not split a GEMM or a prefill pass: changing the shape can change greedy output.
    // Record eligible message ranges and take at most one snapshot per interval, at a committed pass end.
    std::vector<std::pair<size_t, size_t>> messages;
    if (caching && checkpoint_every && hints.images.empty()) {
        for (size_t start = 0; start + 1 < body;) {
            if (prompt[start] != turn_) { ++start; continue; }
            size_t end = start + 1;
            while (end < body && prompt[end] != turn_) ++end;
            if (end > at && (prompt[start + 1] == ROLE_USER || prompt[start + 1] == ROLE_TOOL))
                messages.emplace_back(start + 1, end);
            start = end;
        }
        if (messages.empty() && std::find(prompt.begin(), prompt.begin() + body, turn_) == prompt.begin() + body)
            messages.emplace_back(0, body);  // raw completion with no chat template
    }
    const size_t required_count = cps.size();
    cps.push_back(body);
    size_t pos = at, message = 0, last_checkpoint = at, periodic_added = 0;
    for (size_t ci = 0; ci < cps.size(); ++ci) {
        const size_t end = cps[ci];
        if (end > pos) {
            std::vector<int> seg(prompt.begin() + pos, prompt.begin() + end);
            e_.on_prefill_chunk = [&, pos](int done) {
                const size_t row = pos + done;
                // Callbacks also report intermediate chunks after a whole pass has finished. Only the
                // final callback's row identifies the actual device state. Required endpoints are saved below.
                if (row < end && message < messages.size() && row == (size_t)e_.pos()) {
                    while (message < messages.size() && row >= messages[message].second) ++message;
                    if (message < messages.size() && row > messages[message].first &&
                        row / checkpoint_every > std::max(last_checkpoint, messages[message].first) / checkpoint_every) {
                        const size_t required = required_count - ci;
                        const size_t quote = live_.ckpts.empty() ? e_.checkpoint_bytes() : live_.ckpts.back()->total();
                        // The oldest live checkpoints can rotate. A parked root keeps its own references.
                        const size_t drop = live_.ckpts.size() + required + 1 > MAX_CKPTS
                            ? live_.ckpts.size() + required + 1 - MAX_CKPTS : 0;
                        const size_t held = cache_->bytes_held(live_, drop);
                        if (drop <= live_.ckpts.size() && held <= cache_->budget && quote &&
                            quote <= (cache_->budget - held) / (required + 1)) {
                            live_.ckpts.erase(live_.ckpts.begin(), live_.ckpts.begin() + drop);
                            checkpoint(live_);
                            last_checkpoint = row;
                            ++periodic_added;
                        }
                    }
                }
                if (progress) progress((int)row, n);
            };
            try {   // progress may end the read at a chunk boundary (by throwing): the engine holds what was read
                e_.prefill(seg, prompt[end]);
            } catch (...) {
                e_.on_prefill_chunk = nullptr;
                throw;
            }
            e_.on_prefill_chunk = nullptr;
            pos = end;
        }
        if (end == body) break;
        if (end == root) {
            bool have = false;
            for (const Conv& p : cache_->parked) have = have || (p.kv->tokens.size() == root && std::equal(p.kv->tokens.begin(), p.kv->tokens.end(), prompt.begin()));
            if (!have) {
                const auto t_root = std::chrono::steady_clock::now();
                Conv c;
                c.kv = e_.save_state(true);
                for (const State& s : live_.ckpts)   // the checkpoints inside it (every ROOT_STEP)
                    if (s->tokens.size() < root) c.ckpts.push_back(s);
                c.len = root;
                c.used = ++cache_->clock;
                cache_->parked.push_back(std::move(c));
                std::fprintf(stderr, "conversation cache: the first message (%zu tokens) parked on its own with %zu checkpoints inside, in %.0f ms\n",
                             root, cache_->parked.back().ckpts.size(), ms_since(t_root));
            }
        }
        checkpoint(live_);
        last_checkpoint = end;
    }
    live_.len = body;
    evict(0);
    if (periodic_added)
        std::fprintf(stderr, "conversation cache: saved %zu periodic checkpoints at completed prefill passes\n", periodic_added);
    prompt_ = prompt;
    st.prompt_ms = ms_since(t0);
}

void Session::checkpoint(Conv& c) {
    c.ckpts.push_back(e_.save_state(false));
    while (c.ckpts.size() > MAX_CKPTS) c.ckpts.erase(c.ckpts.begin());
}

size_t ConvCache::bytes_held(const CachedConv& live, size_t skip_live) const {
    std::unordered_set<const Engine::SeqState*> seen;
    size_t bytes = 0;
    auto count = [&](const std::shared_ptr<Engine::SeqState>& s) {
        if (s && seen.insert(s.get()).second) bytes += s->total();
    };
    for (size_t i = skip_live; i < live.ckpts.size(); ++i) count(live.ckpts[i]);
    for (const CachedConv& c : parked) {
        count(c.kv);
        for (const std::shared_ptr<Engine::SeqState>& s : c.ckpts) count(s);
    }
    return bytes;
}

// the live sequence to host memory, if it is long enough to be worth the copy
void Session::park_live_() {
    const std::vector<int>& hist = e_.history();
    if (cache_->budget == 0 || hist.size() < PARK_MIN) return;
    for (const Conv& p : cache_->parked)   // already parked as it is (a conversation brought back and left unchanged)
        if (p.kv->tokens == hist) return;
    Conv c;
    const auto t_park = std::chrono::steady_clock::now();
    c.kv = e_.save_state(true);
    c.ckpts = live_.ckpts;
    c.len = hist.size();
    c.used = live_.used;
    cache_->parked.push_back(std::move(c));
    std::fprintf(stderr, "conversation cache: parked %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", hist.size(), ms_since(t_park),
                 cache_->parked.size(), cache_->bytes_held(live_));
}

void Session::park() {
    e_.use_lane(lane_);
    park_live_();
    e_.reset();
    live_ = Conv{};
    evict(0);
}

std::shared_ptr<Engine::SeqState> Session::unload() {
    e_.use_lane(lane_);
    std::shared_ptr<Engine::SeqState> s = e_.save_state(true);
    e_.reset();
    live_ = Conv{};
    return s;
}

void Session::reload(const Engine::SeqState& s) {
    e_.use_lane(lane_);
    if (e_.pos() != 0) throw std::runtime_error("session: reload onto a lane that holds a conversation");
    e_.load_state(s);
    live_ = Conv{};
    live_.len = s.tokens.size();
    live_.used = ++cache_->clock;
}

// least recently used parked conversations out until the held states and `need` more fit the budget
void Session::evict(size_t need) {
    while (cache_->bytes_held(live_) + need > cache_->budget && !cache_->parked.empty()) {
        size_t old = 0;
        for (size_t i = 1; i < cache_->parked.size(); ++i)
            if (cache_->parked[i].used < cache_->parked[old].used) old = i;
        std::fprintf(stderr, "conversation cache: evicted %zu tokens\n", cache_->parked[old].len);
        cache_->parked.erase(cache_->parked.begin() + old);
        ++cache_->evictions;
    }
    while (cache_->bytes_held(live_) + need > cache_->budget && !live_.ckpts.empty()) live_.ckpts.erase(live_.ckpts.begin());
}

CacheStats Session::cache_stats() const {
    CacheStats s;
    s.checkpoints = (int) live_.ckpts.size();
    for (const Conv& c : cache_->parked) s.checkpoints += (int) c.ckpts.size();
    s.parked = (int) cache_->parked.size();
    s.bytes = cache_->bytes_held(live_);
    s.evictions = cache_->evictions;
    return s;
}

static int lookup_search() {
    static const int search = [] {
        const auto n = env_int("FNX_LOOKUP_SEARCH", 0);
        if (n < 0 || n > 64) throw std::runtime_error("FNX_LOOKUP_SEARCH: expected 0..64");
        return (int)n;
    }();
    return search;
}

std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1) {
    if (!lk || ctx.size() <= 3) return {};
    return lookup_drafts(ctx, lk, d1, lookup_search(), Engine::IMAGE_TOK);
}

Finish Session::generate(int max_new, const Sampling& s, const std::function<void(int)>& emit, const std::atomic<bool>* stop,
                         GenStats& st) {
    if (prompt_.empty()) throw std::runtime_error("session: generate without a prompt read");
    e_.use_lane(lane_);
    if (max_new < 1) throw std::runtime_error("session: max_new must be at least 1");
    const bool sample = s.temperature > 0.f;
    const bool fused_sample = sample && env_flag("FNX_VERIFY_SAMPLE") && !std::getenv("FNX_DUMP_FIRST_LOGITS");
    int produced = 0;   // this call's tokens (st may carry an earlier call's)
    check_sampling(s);
    const bool penalize = penalizes(s);
    // When sampling, MTP drafts are drawn from the draft head's own distribution at s (FNX_DRAFT_SAMPLE=0: its argmax),
    // with s's penalties applied to its logits (FNX_DRAFT_PEN=0: without). Either way the output's distribution is the
    // model's: the verify accepts a draft with min(1, p / q) and otherwise draws from max(0, p - q)
    const bool pen_drafts = penalize && env_int("FNX_DRAFT_PEN", 1) != 0;
    const bool samp_drafts = sample && env_int("FNX_DRAFT_SAMPLE", 1) != 0;
    // The MTP chain's length follows acceptance: per chain position, how often a draft that got there stood (decayed,
    // so it follows the text), and each round the length 1..K with the most tokens expected per ms. A round costs about
    // ROUND_MS, a verify row DRAFT_ROW_MS more and a draft call after d1 DRAFT_CALL_MS (Q4, lab, 2026-10-25, prose with
    // K fixed at 1 / 2 / 3 / 4: 12.47 / 14.76 / 16.60 / 18.34 ms a round). FNX_DRAFT_ADAPT=0: always K.
    // FNX_DRAFT_ROUND_MS / FNX_DRAFT_ROW_MS / FNX_DRAFT_CALL_MS / FNX_DRAFT_PRIOR replace that curve and the 70% prior.
    // Unset, the numbers below stay, so a process that does not set them keeps the same chain lengths.
    const bool adapt = env_int("FNX_DRAFT_ADAPT", 1) != 0;
    const bool dink_on = env_flag("FNX_DRAFT_DINKELBACH");
    const double round_ms = env_num("FNX_DRAFT_ROUND_MS", 11.2);
    const double row_ms = env_num("FNX_DRAFT_ROW_MS", 1.3);
    const double call_ms = env_num("FNX_DRAFT_CALL_MS", 0.65);
    const double prior = env_num("FNX_DRAFT_PRIOR", 0.7);
    if (!(round_ms > 0.0 && row_ms > 0.0 && call_ms >= 0.0 && prior > 0.0 && prior < 1.0))
        throw std::runtime_error("FNX_DRAFT_ROUND_MS, FNX_DRAFT_ROW_MS, FNX_DRAFT_CALL_MS and FNX_DRAFT_PRIOR: a positive round and row, a non-negative call, and a prior in (0, 1)");
    const double decay = env_num("FNX_DRAFT_DECAY", 0.97);
    if (!(decay > 0.0 && decay < 1.0))
        throw std::runtime_error("FNX_DRAFT_DECAY: expected a number in (0, 1)");
    const double draft_conf = env_num("FNX_DRAFT_CONF", 0.0);
    const double draft_step_conf = env_num("FNX_DRAFT_STEP_CONF", 0.0);
    const double drop_d1_conf = env_num("FNX_DRAFT_DROP_D1_CONF", 0.0);
    const bool draft_conf_rate = env_flag("FNX_DRAFT_CONF_RATE");
    const bool lookup_mid = env_flag("FNX_LOOKUP_MID_CHAIN");
    const bool use_conf = !sample && (draft_conf > 0.0 || draft_step_conf > 0.0 || drop_d1_conf > 0.0 || draft_conf_rate);
    std::vector<double> step_probs;
    double conf_alpha = 0.90;
    double est_rate = 0.30;
    static const int env_long_ctx = std::max(0, (int) env_int("FNX_SPEC_LONG_CTX", 0));
    static const int env_long_k = std::max(1, (int) env_int("FNX_SPEC_LONG_K", 1));
    const int long_ctx = spec_long_ctx_ > 0 ? spec_long_ctx_ : env_long_ctx;
    const int long_k = spec_long_ctx_ > 0 ? spec_long_k_ : env_long_k;
    const int eff_K = (long_ctx > 0 && (int) prompt_.size() >= long_ctx && K_ > long_k) ? long_k : K_;
    LinearDinkelbach dink(round_ms, row_ms, call_ms);
    double prev_mtp_draft_ms = 0.0;
    std::vector<double> tried(MAXT, 1.0), stood(MAXT, prior);
    auto chain_len = [&](double cm, int cap) {
        if (dink_on && cm > 0.0) return std::min(cap, dink.choose_k(cap, tried.data(), stood.data()));
        int best = cap;
        double best_rate = -1.0, expect = 1.0, reach = 1.0;
        for (int k = 1; k <= cap; ++k) {   // at least d1: its acceptance stays measured (it pays above ~8% anyway)
            reach *= stood[(size_t) k - 1] / tried[(size_t) k - 1], expect += reach;
            const double rate = expect / (round_ms + k * row_ms + std::max(0, k - 1) * cm);
            if (rate > best_rate) best_rate = rate, best = k;
        }
        return best;
    };
    std::mt19937_64 rng(s.seed ? *s.seed : std::random_device{}());
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const auto t0 = std::chrono::steady_clock::now();
    timing_ = &st;
    std::vector<int> ctx(prompt_);   // every token so far, the next window's first row last
    std::optional<PenaltyWindow> window;
    if (penalize) window.emplace(ctx, s);
    LookupIndex index;
    const bool indexed = env_flag("FNX_LOOKUP_INDEX");
    static const int lookup_cons = [] {
        const int n = (int) env_int("FNX_LOOKUP_CONS", 0);
        if (n < 0) throw std::runtime_error("FNX_LOOKUP_CONS: expected >= 0");
        return n;
    }();
    static const bool lookup_shadow = env_flag("FNX_LOOKUP_SHADOW");
    static const bool lookup_v3_on = [] {
        const auto v = env_int("FNX_LOOKUP_V3", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_LOOKUP_V3: expected 0 or 1");
        return v == 1;
    }();
    static const bool lookup_sam_on = [] {
        const auto v = env_int("FNX_LOOKUP_SAM", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_LOOKUP_SAM: expected 0 or 1");
        return v == 1;
    }();
    static const bool lookup_gpu_sam_on = [] {
        const auto v = env_int("FNX_LOOKUP_GPU_SAM", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_LOOKUP_GPU_SAM: expected 0 or 1");
        return v == 1;
    }();
    static const int num_draft = [] {
        const int n = (int) env_int("FNX_NUM_DRAFT", -1);
        if (n < -1) throw std::runtime_error("FNX_NUM_DRAFT: expected >= -1");
        return n;
    }();
    std::optional<LookupV3> v3;
    if ((lookup_v3_on || lookup_sam_on) && !lookup_gpu_sam_on && LK_ > 0) {
        v3.emplace((size_t) e_.max_ctx() + 4096, lookup_cons, num_draft, lookup_v3_shadow_codec(), lookup_sam_on);
        v3->sync_prompt(ctx, Engine::IMAGE_TOK);
    }
#if defined(FNX_GPU_SAM) && FNX_GPU_SAM
    std::optional<GpuSamBridge> gpu_sam;
    if (lookup_gpu_sam_on && LK_ > 0) {
        gpu_sam.emplace();
        if (gpu_sam->init(e_.card_device(0), e_.max_ctx())) {
            gpu_sam->sync_prompt(ctx, Engine::IMAGE_TOK);
        } else {
            gpu_sam.reset();
        }
    }
#endif
    bool v3_lookup_round = false;
    int v3_lookup_offered = 0;
    int v3_lookup_skip = 0;
    const int max_host = LK_ > 0 ? LK_ : std::min(MAXT - 1, K_);
    auto lookup = [&](int first) {
#if defined(FNX_GPU_SAM) && FNX_GPU_SAM
        if (gpu_sam) {
            std::vector<int> gr = gpu_sam->propose(LK_, first, Engine::IMAGE_TOK);
            if (!gr.empty()) return gr;
        }
#endif
        if (v3) return v3->propose(LK_, first, Engine::IMAGE_TOK);
        std::vector<int> num_r;
        if (num_draft >= 0 && max_host > 0) {
            num_r = numeric_progression_draft(ctx, num_draft, std::min(max_host, MAXT - 1), Engine::IMAGE_TOK);
            if (first >= 0 && !num_r.empty() && num_r[0] != first) num_r.clear();
        }
        std::vector<int> lk_r;
        if (LK_ > 0 && ctx.size() > 3) {
            lk_r = (lookup_cons > 0 || lookup_shadow)
                ? lookup_drafts_cons(ctx, LK_, first, lookup_search(), Engine::IMAGE_TOK, lookup_cons, indexed ? &index : nullptr,
                                     lookup_shadow)
                : lookup_drafts(ctx, LK_, first, lookup_search(), Engine::IMAGE_TOK, indexed ? &index : nullptr);
        }
        if (!num_r.empty() && num_r.size() >= lk_r.size()) return num_r;
        return lk_r;
    };
    int x = prompt_.back();
    std::vector<int> drafts;
    std::vector<int> draft_parents;   // empty unless tree verify (FNX_TREE_VERIFY=1) has non-linear parents for drafts
    std::vector<Dist> qs;   // per draft, the distribution it was drawn from; empty: a fixed draft (lookup, argmax)
    bool mtp_round = false;   // the drafts are an MTP chain (its acceptance feeds chain_len)
    int mtp_chains = 0;
    int mtp_kv_filled = 0;    // count of positions from next round's p already written into MTP K/V by prior chain
    static const bool tree_verify = env_flag("FNX_TREE_VERIFY");
    static const bool tree_mtp_top2 = env_flag("FNX_TREE_MTP_TOP2");
    auto draft_one = [&](int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0,
                         const Engine::Penalties::Row* pen, Dist& q, bool force_cands = false) {
        int d = e_.draft(T, from_main, src_row, toks, pos0, pen, samp_drafts || force_cands);
        st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
        q = Dist{};
        if (samp_drafts) {
            q = make_dist(e_.last_draft_cands, s);
            d = draw(q, unif(rng));
        }
        return d;
    };
    // DFlash2 in place of the draft layer: one drafter round after each window gives up to 7 fixed drafts with the selector's probabilities; the window
    // keeps the drafts while the product of those probabilities stays at or over FNX_DF2_CONF (as the main engine's --draft-conf), at most K
    const bool df2 = e_.df2_on();
    const double df2_conf = env_num("FNX_DF2_CONF", 0.35);
    Finish fin = Finish::length;
    for (;;) {
        if (stop && stop->load()) {
            fin = Finish::cancel;
            break;
        }
        // drafts that would run past the context are cut; a window must fit at least its first row
        const int room = e_.max_ctx() - e_.pos() - 1;
        if (room < 0) break;
        if ((int) drafts.size() > room) {
            drafts.resize(room), qs.resize(room);
            if (!draft_parents.empty()) draft_parents.resize(room);
        }
        std::vector<int> rows{x};
        rows.insert(rows.end(), drafts.begin(), drafts.end());
        const int p = e_.pos();
        const auto tv = std::chrono::steady_clock::now();
        const bool do_tree = tree_verify && !sample && !draft_parents.empty();
        std::vector<int> tree_parents, win_path;
        if (do_tree) {
            tree_parents.reserve(rows.size());
            tree_parents.push_back(-1);
            tree_parents.insert(tree_parents.end(), draft_parents.begin(), draft_parents.end());
        }
        Engine::Penalties pen;
        if (window && !do_tree) {
            pen.rows.reserve(rows.size());
            for (size_t j = 0; j < rows.size(); ++j) {
                if (j) window->append_draft(rows[j]);
                pen.rows.push_back(window->row);
            }
            window->discard_drafts();
        }
        Engine::Candidates cand;
        std::vector<int> o;
        if (do_tree) {
            std::vector<int> o_raw = e_.verify_tree(rows, tree_parents);
            win_path.push_back(0);
            o.push_back(o_raw[0]);
            int u = 0;
            for (;;) {
                int next_v = -1;
                for (int v = u + 1; v < (int) rows.size(); ++v) {
                    if (tree_parents[(size_t) v] == u && rows[(size_t) v] == o_raw[(size_t) u]) {
                        next_v = v;
                        break;
                    }
                }
                if (next_v < 0) break;
                win_path.push_back(next_v);
                o.push_back(o_raw[(size_t) next_v]);
                u = next_v;
            }
        } else if (fused_sample) {
            cand = e_.verify_sampled(rows, pen);
            o.resize(rows.size());
        } else {
            o = e_.verify(rows);
        }
        if (produced == 0) {   // FNX_DUMP_FIRST_LOGITS=PATH (diagnostics): the full-vocabulary logits of each request's first token to PATH.<n> (float32)
            static const char* dump = std::getenv("FNX_DUMP_FIRST_LOGITS");
            static int dump_n = 0;
            if (dump) {
                const std::vector<float> row = e_.last_logits(1);
                const std::string path = std::string(dump) + "." + std::to_string(dump_n++);
                std::FILE* f = std::fopen(path.c_str(), "wb");
                if (!f || std::fwrite(row.data(), 4, row.size(), f) != row.size()) std::fprintf(stderr, "session: FNX_DUMP_FIRST_LOGITS: cannot write %s\n", path.c_str());
                if (f) std::fclose(f);
            }
        }
        const double ver_ms = ms_since(tv);
        st.verify_ms += ver_ms;
        st.verify_gpu_ms += e_.last_gpu_ms;
        st.launch_ms += e_.last_launch_ms;
        if (dink_on && mtp_round && !df2 && !drafts.empty())
            dink.observe_round((int) drafts.size(), prev_mtp_draft_ms + ver_ms);
        int n = 1;
        if (do_tree) {
            n = (int) o.size();
        } else if (!sample) {
            while (n < (int) rows.size() && rows[n] == o[n - 1]) ++n;
        } else {
            // speculative sampling: draft rows[j + 1], drawn from q_j (a fixed draft: q_j is all on it), stands with
            // probability min(1, p_j / q_j); else row j's token is drawn from max(0, p_j - q_j) normalized, and the window
            // ends there. All standing: one more from the last row
            const int T = (int) rows.size();
            if (!fused_sample) cand = e_.top_tokens(T, pen);
            for (n = 0; n < T; ++n) {
                Dist d = make_dist(cand[n], s);
                if (n + 1 < T) {
                    const int dr = rows[n + 1];
                    const Dist& q = qs[(size_t) n];
                    const bool fixed = q.ids.empty();
                    if (unif(rng) * (fixed ? 1.0 : q.prob(dr)) < d.prob(dr)) {
                        o[n] = dr;
                        continue;
                    }
                    const Dist p0 = d;
                    double rest = 0.0;
                    for (size_t i = 0; i < d.ids.size(); ++i) {
                        const double qi = fixed ? (d.ids[i] == dr ? 1.0 : 0.0) : q.prob(d.ids[i]);
                        d.p[i] = std::max(0.0, d.p[i] - qi);
                        rest += d.p[i];
                    }
                    // p <= q everywhere means p == q, where a draft is never rejected but by rounding: draw from p
                    if (rest > 1e-12) for (double& v : d.p) v /= rest;
                    else d = p0;
                }
                o[n] = draw(d, unif(rng));
                ++n;
                break;
            }
        }
        if (mtp_round) {   // chain position j was reached if every draft before it stood
            const int acc = n - 1;
            const int n_stat = std::min((int) drafts.size(), MAXT - 1);
            for (int j = 0; j < n_stat && j <= acc; ++j) {
                tried[(size_t) j] = tried[(size_t) j] * decay + 1.0;
                stood[(size_t) j] = stood[(size_t) j] * decay + (j < acc ? 1.0 : 0.0);
            }
            if (draft_conf_rate && !step_probs.empty()) {
                for (int j = 0; j < (int) step_probs.size() && j <= acc; ++j) {
                    const double pred = std::max(0.02, step_probs[(size_t) j]);
                    const double obs = j < acc ? 1.0 : 0.0;
                    conf_alpha = std::clamp(conf_alpha * 0.96 + 0.04 * (obs / pred), 0.30, 1.50);
                }
                const double rcost = round_ms + (double) drafts.size() * row_ms + std::max(0, (int) drafts.size() - 1) * call_ms;
                const double inst_rate = (double) n / std::max(1.0, rcost);
                est_rate = est_rate * 0.90 + inst_rate * 0.10;
            }
        }
        // emit the accepted drafts' successors in order until a stop: the window keeps the rows before the last emitted
        int used = 0;
        bool done = false;
        for (int j = 0; j < n && !done; ++j) {
            emit(o[j]);
            ++used;
            ++st.generated;
            ++produced;
            if (is_eos(o[j])) {
                fin = Finish::stop;
                done = true;
            } else if (produced >= max_new) {
                fin = Finish::length;
                done = true;
            }
        }
        const auto tc = std::chrono::steady_clock::now();
        if (do_tree) {
            win_path.resize((size_t) used);
            e_.commit_tree(win_path);
        } else {
            e_.commit(used);
        }
        draft_parents.clear();
        st.commit_ms += ms_since(tc);
        ++st.rounds;
        st.drafts_offered += (long) drafts.size();
        st.drafts_accepted += used - 1;
        ctx.insert(ctx.end(), o.begin(), o.begin() + used);
        x = o[used - 1];
        if (done) {
            if (df2) e_.df2_defer(Engine::Df2Req{lane_, 0, used, p, x});
            break;
        }
        if (stop && stop->load()) {
            fin = Finish::cancel;
            if (df2) e_.df2_defer(Engine::Df2Req{lane_, 0, used, p, x});
            break;
        }
        if (v3) {
            if (v3_lookup_round) {
                v3->observe(v3_lookup_offered, std::max(0, used - 1 - v3_lookup_skip));
                v3_lookup_round = false;
            }
            v3->append_committed(o.data(), used, Engine::IMAGE_TOK);
        }
#if defined(FNX_GPU_SAM) && FNX_GPU_SAM
        if (gpu_sam) gpu_sam->append_committed(o.data(), used, Engine::IMAGE_TOK);
#endif
        if (window)
            for (int j = 0; j < used; ++j) window->append(o[j]);
        // the draft layer reads the kept rows either way (its cells stay current for later turns)
        mtp_round = false;
        static const int lookup_before_min = (int) env_int("FNX_LOOKUP_BEFORE_DRAFT_MIN", 0);
        static const bool lookup_pen = env_flag("FNX_LOOKUP_BEFORE_DRAFT_PEN");
        if (df2) {
            if (!speculate) {
                drafts.clear(), qs.clear();
                v3_lookup_round = false;
                continue;
            }
            if (lookup_before_min > 0 && (!penalize || lookup_pen)) {
                std::vector<int> lk = lookup(-1);
                if ((int) lk.size() >= lookup_before_min) {
                    e_.df2_defer(Engine::Df2Req{lane_, 0, used, p, x});
                    drafts = std::move(lk);
                    qs.assign(drafts.size(), Dist{});
                    v3_lookup_round = (bool) v3;
                    v3_lookup_offered = (int) drafts.size();
                    v3_lookup_skip = 0;
                    ++st.lookup_rounds;
                    continue;
                }
            }
            static const bool df2_sample_on = env_flag("FNX_DF2_SAMPLE");
            const bool df2_samp = df2_sample_on && sample;
            std::vector<Engine::Df2Req> rq(1);
            rq[0].lane = lane_, rq[0].row0 = 0, rq[0].used = used, rq[0].pos0 = p, rq[0].anchor = x;
            if (df2_samp) {
                rq[0].sample = true;
                rq[0].temp = s.temperature;
                rq[0].top_p = s.top_p;
                rq[0].min_p = s.min_p;
                rq[0].top_k = s.top_k;
                for (int j = 0; j < df2::kDrafts; ++j) rq[0].u[j] = (float) unif(rng);
            }
            e_.df2_draft(rq);
            st.draft_ms += e_.last_df2_ms, ++st.draft_calls;
            auto df2_cand_dist = [&](int j) {
                std::vector<std::pair<float, int>> c16(16);
                for (int r = 0; r < 16; ++r)
                    c16[(size_t) r] = {rq[0].cand_scores[(size_t) j * 16 + r], rq[0].cand_tokens[(size_t) j * 16 + r]};
                std::sort(c16.begin(), c16.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
                return make_dist(c16, s);
            };
            const int d1 = rq[0].tokens[0];
            drafts = lookup(d1);   // a lookup that begins with the drafter's first draft goes on from there, as it does behind the draft layer's
            if (!drafts.empty()) {
                ++st.lookup_rounds;
                qs.assign(drafts.size(), Dist{});
                v3_lookup_round = (bool) v3;
                v3_lookup_offered = std::max(0, (int) drafts.size() - 1);
                v3_lookup_skip = 1;
                if (df2_samp) qs[0] = df2_cand_dist(0);
                continue;
            }
            v3_lookup_round = false;
            static const bool df2_chain2_on = env_flag("FNX_DF2_CHAIN2");
            if (tree_verify && !sample) {
                df2::Bridge::Tree16Result tr;
                if (e_.df2_tree16_last(lane_, tr) && tr.n_nodes > 1 && tr.n_nodes <= MAXT) {
                    const int next_room_df2 = std::min({MAXT - 1, e_.max_ctx() - e_.pos() - 1, max_new - produced - 1});
                    const int take = std::min(tr.n_nodes - 1, next_room_df2);
                    if (take > 0) {
                        mtp_round = true;
                        drafts.resize((size_t) take);
                        draft_parents.resize((size_t) take);
                        for (int j = 0; j < take; ++j) {
                            drafts[(size_t) j] = tr.tok[j + 1];
                            draft_parents[(size_t) j] = tr.parent[j + 1];
                        }
                        qs.assign(drafts.size(), Dist{});
                        continue;
                    }
                }
            }
            const int df2_cap = (df2_chain2_on && !sample && K_ > df2::kDrafts)
                ? std::min({K_, MAXT - 1, 2 * df2::kDrafts})
                : std::min(K_, df2::kDrafts);
            std::vector<int> cand_t(rq[0].tokens, rq[0].tokens + df2::kDrafts);
            std::vector<float> cand_p(rq[0].probs, rq[0].probs + df2::kDrafts);
            if (df2_chain2_on && !sample && K_ > df2::kDrafts) {
                bool full_b1 = true;
                double b1_cum = 1.0;
                for (int j = 0; j < df2::kDrafts; ++j) {
                    b1_cum *= (double) cand_p[(size_t) j];
                    if (b1_cum < df2_conf) { full_b1 = false; break; }
                }
                if (full_b1) {
                    int tok2[df2::kDrafts] = {};
                    float prob2[df2::kDrafts] = {};
                    const auto tc2 = std::chrono::steady_clock::now();
                    e_.df2_chain2(lane_, (long) p + used + df2::kDrafts, cand_t[df2::kDrafts - 1], tok2, prob2);
                    st.draft_ms += ms_since(tc2), ++st.draft_calls;
                    const int extra = df2_cap - df2::kDrafts;
                    for (int j = 0; j < extra; ++j) {
                        cand_t.push_back(tok2[j]);
                        cand_p.push_back(prob2[j]);
                    }
                }
            }
            int kmax = 0;
            double cum = 1.0;
            for (; kmax < (int) cand_t.size(); ++kmax) {
                cum *= (double) cand_p[(size_t) kmax];
                if (cum < df2_conf) break;
            }
            // as the draft layer's chain: the length follows how often each position stood (a draft after the first costs a verify row, no call),
            // every 4th round one draft longer so the position past the chosen length stays measured
            const int k = !adapt ? kmax : std::min(kmax, chain_len(0.0, df2_cap) + (++mtp_chains % 4 ? 0 : 1));
            mtp_round = k > 0;
            drafts.assign(cand_t.begin(), cand_t.begin() + k);
            qs.assign(drafts.size(), Dist{});
            if (df2_samp)
                for (int j = 0; j < k; ++j) qs[(size_t) j] = df2_cand_dist(j);
            continue;
        }
        // Opt-in, greedy only: arbitrary fixed context copies are checked by the main model's argmax above.
        // Sampling keeps the original d1 proposal and its q; penalties also keep their existing path.
        // FNX_LOOKUP_BEFORE_DRAFT_MIN additionally allows sampled/greedy fixed-length >= L lookup proposals.
        // Only skip prefix positions whose MTP K/V cells were already populated by the previous round's MTP chain;
        // skipping after a lookup round would leave uninitialized K/V holes in the draft layer.
        const int dt = used;
        mtp_kv_filled = 0;
        static const bool lookup_first = env_flag("FNX_LOOKUP_BEFORE_DRAFT");
        if (speculate && (!penalize || lookup_pen) && ((lookup_first && !sample) || lookup_before_min > 0)) {
            std::vector<int> lk = lookup(-1);
            const bool accept_lk = (lookup_first && !sample) ? !lk.empty() : ((int) lk.size() >= lookup_before_min);
            if (accept_lk) {
                // Skipping the whole draft layer would leave holes in its K/V when a later lookup misses.
                e_.draft_catch_up(dt, 0, std::vector<int>(o.begin(), o.begin() + used), p);
                drafts = std::move(lk);
                st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
                qs.assign(drafts.size(), Dist{});
                mtp_round = false;
                v3_lookup_round = (bool) v3;
                v3_lookup_offered = (int) drafts.size();
                v3_lookup_skip = 0;
                ++st.lookup_rounds;
                continue;
            }
        }
        const auto td0 = std::chrono::steady_clock::now();
        const auto* draft_pen = pen_drafts ? &window->row : nullptr;
        const bool want_top2 = tree_verify && tree_mtp_top2 && !sample && !penalize;
        Dist q1;
        const int d1 = draft_one(dt, true, 0, std::vector<int>(o.begin(), o.begin() + used), p, draft_pen, q1, want_top2);
        int d2 = -1;
        if (want_top2 && !e_.last_draft_cands.empty()) {
            auto cands_sorted = e_.last_draft_cands;
            std::sort(cands_sorted.begin(), cands_sorted.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (const auto& kv : cands_sorted) {
                if (kv.second != d1) { d2 = kv.second; break; }
            }
        }
        if (!speculate) {
            drafts.clear(), qs.clear();
            mtp_round = false;
            v3_lookup_round = false;
            continue;
        }
        drafts = lookup(d1);
        qs.assign(drafts.size(), Dist{});
        if (!drafts.empty()) {   // the tokens after d1 follow from it and the context: fixed
            ++st.lookup_rounds;
            qs[0] = std::move(q1);
            mtp_round = false;
            v3_lookup_round = (bool) v3;
            v3_lookup_offered = std::max(0, (int) drafts.size() - 1);
            v3_lookup_skip = 1;
            continue;
        }
        v3_lookup_round = false;
        // the MTP chain: each draft from the draft layer's own row for the one before
        // every 4th chain one draft longer, so the position past the chosen length stays measured (the full K every 4th
        // chain cost prose ~0.9 ms a round)
        const int next_room = e_.max_ctx() - e_.pos() - 1;
        auto try_lookup_mid = [&](int j, int chain) {
            if (!lookup_mid || (!LK_ && num_draft < 0) || ctx.size() <= 3 || j + 1 >= chain) return false;
            const int max_drafts = std::min({MAXT - 1, next_room, max_new - produced - 1});
            const int room_left = std::min(max_host, max_drafts - (int) drafts.size());
            if (room_left <= 0) return false;
            if (v3) {
                std::vector<int> lk = v3->propose_after_chain(drafts, room_left, Engine::IMAGE_TOK);
                if (lk.empty()) return false;
                v3_lookup_round = true;
                v3_lookup_offered = (int) lk.size();
                v3_lookup_skip = (int) drafts.size();
                drafts.insert(drafts.end(), lk.begin(), lk.end());
                qs.resize(drafts.size());
                mtp_round = false;
                return true;
            }
            std::vector<int> tmp = ctx;
            tmp.insert(tmp.end(), drafts.begin(), drafts.end());
            std::vector<int> num_r;
            if (num_draft >= 0) num_r = numeric_progression_draft(tmp, num_draft, room_left, Engine::IMAGE_TOK);
            std::vector<int> lk_r;
            if (LK_ > 0) {
                lk_r = (lookup_cons > 0 || lookup_shadow)
                    ? lookup_drafts_cons(tmp, room_left, -1, lookup_search(), Engine::IMAGE_TOK, lookup_cons, nullptr, lookup_shadow)
                    : lookup_drafts(tmp, room_left, -1, lookup_search(), Engine::IMAGE_TOK, nullptr);
            }
            std::vector<int> lk = (!num_r.empty() && num_r.size() >= lk_r.size()) ? std::move(num_r) : std::move(lk_r);
            if (lk.empty()) return false;
            drafts.insert(drafts.end(), lk.begin(), lk.end());
            qs.resize(drafts.size());
            mtp_round = false;
            return true;
        };
        if (use_conf) {
            const double p1 = (double) e_.last_draft_prob;
            if (drop_d1_conf > 0.0 && p1 < drop_d1_conf) {
                drafts.clear(), qs.clear();
                mtp_round = false;
                continue;
            }
            mtp_round = true;
            drafts = {d1}, qs = {std::move(q1)};
            step_probs.assign(1, p1);
            double last_p = p1, cum_p = p1;
            const int k = !adapt ? eff_K : std::min(eff_K, chain_len(call_ms, eff_K) + (++mtp_chains % 4 ? 0 : 1));
            const int chain = k > next_room ? std::min(next_room, max_new - produced - 1) : k;
            for (int j = 1; j < chain; ++j) {
                if ((draft_conf > 0.0 && cum_p < draft_conf) || (draft_step_conf > 0.0 && last_p < draft_step_conf) ||
                    (draft_conf_rate && cum_p * conf_alpha < est_rate * (row_ms + call_ms)))
                    break;
                if (pen_drafts) window->append_draft(drafts.back());
                Dist q;
                drafts.push_back(draft_one(1, false, j == 1 ? dt - 1 : 0, {drafts.back()}, p + used - 1 + j, draft_pen, q));
                ++mtp_kv_filled;
                qs.push_back(std::move(q));
                last_p = (double) e_.last_draft_prob;
                cum_p *= last_p;
                step_probs.push_back(last_p);
                if (try_lookup_mid(j, chain)) break;
            }
        } else {
            const int k = !adapt ? eff_K : std::min(eff_K, chain_len(call_ms, eff_K) + (++mtp_chains % 4 ? 0 : 1));   // every 16th: code stuck at ~3
            mtp_round = true;
            drafts = {d1}, qs = {std::move(q1)};
            const int chain = k > next_room ? std::min(next_room, max_new - produced - 1) : k;
            if (want_top2) {
                const int tree_cap = std::min({MAXT - 1, next_room, max_new - produced - 1});
                int b0_tail = 1;
                int b0_tok = d1;
                draft_parents = {0};
                if (d2 >= 0 && d2 != d1 && (int) drafts.size() < tree_cap) {
                    drafts.push_back(d2);
                    qs.push_back(Dist{});
                    draft_parents.push_back(0);
                }
                for (int j = 1; j < chain && (int) drafts.size() < tree_cap; ++j) {
                    Dist q;
                    const int dj = draft_one(1, false, j == 1 ? dt - 1 : 0, {b0_tok}, p + used - 1 + j, draft_pen, q);
                    ++mtp_kv_filled;
                    drafts.push_back(dj);
                    qs.push_back(std::move(q));
                    draft_parents.push_back(b0_tail);
                    b0_tail = (int) drafts.size();
                    b0_tok = dj;
                    const size_t before_lk = drafts.size();
                    if (try_lookup_mid(j, chain)) {
                        for (size_t m = before_lk; m < drafts.size(); ++m) {
                            draft_parents.push_back(b0_tail);
                            b0_tail = (int) m + 1;
                        }
                        break;
                    }
                }
                if (draft_parents.size() <= 1) draft_parents.clear();
            } else {
                // d1 also catches up committed MTP cells. Additional drafts need positions in the next verify window.
                // At the context edge only, shorten the chain to the remaining output as well. Else retain the
                // original RNG draws and verify shape for seeded requests.
                for (int j = 1; j < chain; ++j) {
                    if (pen_drafts) window->append_draft(drafts.back());
                    Dist q;
                    drafts.push_back(draft_one(1, false, j == 1 ? dt - 1 : 0, {drafts.back()}, p + used - 1 + j, draft_pen, q));
                    ++mtp_kv_filled;
                    qs.push_back(std::move(q));
                    if (try_lookup_mid(j, chain)) break;
                }
            }
        }
        if (pen_drafts) window->discard_drafts();
        prev_mtp_draft_ms = ms_since(td0);
    }
    prompt_.clear();
    timing_ = nullptr;
    st.decode_ms = ms_since(t0);
    return fin;
}

}  // namespace fnx
