// KV rows in host memory (--conversation-cache-mib): what a prompt needs to go on with tokens the cards no longer hold.
//
// The cards keep one conversation. Its full-attention rows stay there, but the sliding-window (SWA) layers keep only the last ~20K
// positions, and another conversation overwrites everything. Two things are kept here:
//   checkpoints           the SWA rows in front of every CHECKPOINT_EVERY-th position, saved when the cards drop them. A prompt that goes
//                         back further than the cards reach starts at the checkpoint before that place instead of at token 0.
//   parked conversations  all the rows of a conversation, with its checkpoints, saved when another one takes its place.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <list>
#include <memory>
#include <new>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "gl_config.hpp"

namespace fnx::gl {

constexpr int CHECKPOINT_EVERY = 8192;
constexpr int PARK_SWA_SPARE   = 4096;     // SWA rows parked in front of the last window: a prompt may drop the end of the last reply
constexpr int SWITCH_MIN       = 512;      // tokens a parked conversation has to save before it replaces the one on the cards
static_assert(CHECKPOINT_EVERY % 16 == 0 && PARK_SWA_SPARE % 16 == 0);

// Memory that is not cleared: the cards write every byte of it.
class HostBytes {
public:
    HostBytes() = default;
    explicit HostBytes(size_t n) : size_(n) {
        if (n == 0) return;
#if defined(_WIN32)
        p_.reset(static_cast<char*>(std::malloc(n)));
#else
        constexpr size_t HUGE_PAGE = size_t{2} << 20;
        p_.reset(static_cast<char*>(std::aligned_alloc(HUGE_PAGE, (n + HUGE_PAGE - 1) & ~(HUGE_PAGE - 1))));
#endif
        if (!p_) throw std::bad_alloc();
#if defined(__linux__)
        (void) madvise(p_.get(), n, MADV_HUGEPAGE);
#endif
    }
    char*  data() const { return p_.get(); }
    size_t size() const { return size_; }

private:
    struct Free { void operator()(char* p) const { std::free(p); } };
    std::unique_ptr<char, Free> p_;
    size_t size_ = 0;
};

// The rows of positions [first, end) of one group of layers, per card. Both are multiples of 16; the rows behind the last token of
// the conversation, up to 15, mean nothing.
struct KvSpan {
    int first = 0, end = 0;
    HostBytes card[NCARD];

    size_t bytes() const {
        size_t n = 0;
        for (const HostBytes& b : card) n += b.size();
        return n;
    }
};
using SwaCheckpoints = std::vector<std::shared_ptr<const KvSpan>>;      // by position

// Where a prompt goes on, and the SWA rows it needs for that (null: those on the cards, or none at 0).
struct Resume {
    int at = 0;
    std::shared_ptr<const KvSpan> swa;
};

// The furthest place among the first `shared` tokens at which one of the checkpoints lets the SWA layers go on.
inline Resume resume_from(const SwaCheckpoints& spans, int shared, int window) {
    Resume best;
    for (const auto& s : spans) {
        const int at = std::min(shared, s->end);
        if (at > best.at && s->first <= swa_first(at, window)) best = {at, s};
    }
    return best;
}

inline int shared_prefix(const std::vector<int>& a, const std::vector<int>& b, int limit) {
    const auto n = std::min({a.size(), b.size(), (size_t) std::max(0, limit)});
    return (int) (std::mismatch(a.begin(), a.begin() + (std::ptrdiff_t) n, b.begin()).first - a.begin());
}

// Whether a conversation of `tokens` tokens stays in memory when a prompt goes on with the first `reached` of them. A turn that only
// drops its last reply does not count: nobody comes back to that text.
inline bool worth_keeping(int tokens, int reached, int min_tokens) {
    const int lost = tokens - reached;
    return lost > 0 && lost >= min_tokens && lost > tokens / 4;
}

struct Parked {
    std::vector<int> tokens;
    SwaCheckpoints   swa;        // the last one ends behind the conversation
    KvSpan           full;       // the full-attention layers, from 0
    KvSpan           draft;      // the drafter's window; empty without a drafter

    size_t bytes() const {
        size_t n = full.bytes() + draft.bytes();
        for (const auto& s : swa) n += s->bytes();
        return n;
    }
};

class KvStore {
public:
    struct Hit {
        Parked conversation;
        Resume resume;
    };

    void   set_budget(size_t bytes) { budget_ = bytes; }
    bool   on() const { return budget_ > 0; }
    size_t budget() const { return budget_; }
    const SwaCheckpoints& checkpoints() const { return live_; }
    size_t parked() const { return parked_.size(); }
    size_t parked_bytes() const {
        size_t n = 0;
        for (const Parked& p : parked_) n += p.bytes();
        return n;
    }
    int evictions() const { return evictions_; }

    // The conversation on the cards has another checkpoint. A quarter of the budget is for these: past it, the one whose neighbours
    // stand closest together goes.
    void add_checkpoint(std::shared_ptr<const KvSpan> s) {
        const auto at = std::lower_bound(live_.begin(), live_.end(), s, [](const auto& a, const auto& b) { return a->end < b->end; });
        live_.insert(at, std::move(s));
        size_t used = 0;
        for (const auto& c : live_) used += c->bytes();
        while (used > budget_ / 4) {
            size_t drop = 0;
            int    gap  = 0;
            for (size_t i = 0; i < live_.size(); ++i) {
                const int before = i ? live_[i - 1]->end : 0, after = i + 1 < live_.size() ? live_[i + 1]->end : live_[i]->end + CHECKPOINT_EVERY;
                if (i == 0 || after - before < gap) { drop = i; gap = after - before; }
            }
            used -= live_[drop]->bytes();
            live_.erase(live_.begin() + (std::ptrdiff_t) drop);
        }
    }
    bool has_checkpoint(int end) const {
        return std::any_of(live_.begin(), live_.end(), [&](const auto& s) { return s->end == end; });
    }
    // The conversation on the cards goes on at `at`, with other tokens.
    void cut(int at) {
        live_.erase(std::remove_if(live_.begin(), live_.end(), [&](const auto& s) { return s->end > at; }), live_.end());
    }
    void set_checkpoints(SwaCheckpoints s) { live_ = std::move(s); }

    // Takes out the parked conversation that gets a prompt furthest, if it gets past `beyond`. Empty tokens: there is none.
    Hit take(const std::vector<int>& prompt, int limit, int window, int beyond) {
        auto best = parked_.end();
        Resume resume;
        for (auto it = parked_.begin(); it != parked_.end(); ++it) {
            const Resume r = resume_from(it->swa, shared_prefix(it->tokens, prompt, limit), window);
            if (r.at > beyond && r.at > resume.at) { best = it; resume = r; }
        }
        if (best == parked_.end()) return {};
        Hit hit{std::move(*best), std::move(resume)};
        parked_.erase(best);
        return hit;
    }

    // Makes room for a conversation of `bytes`; the ones used longest ago go first. False: it is larger than the budget.
    bool make_room(size_t bytes) {
        if (bytes > budget_) return false;
        size_t used = parked_bytes();
        while (used + bytes > budget_) {
            used -= parked_.back().bytes();
            parked_.pop_back();
            ++evictions_;
        }
        return true;
    }
    // Older states of this conversation go.
    void drop_older(const std::vector<int>& tokens, int min_tokens) {
        parked_.remove_if([&](const Parked& p) {
            const int n = (int) p.tokens.size();
            return !worth_keeping(n, shared_prefix(p.tokens, tokens, n), min_tokens);
        });
    }
    void park(Parked p) {
        if (make_room(p.bytes())) parked_.push_front(std::move(p));
    }

    void clear() {
        live_.clear();
        parked_.clear();
    }

private:
    size_t budget_ = 0;
    SwaCheckpoints live_;
    std::list<Parked> parked_;      // last used first
    int evictions_ = 0;
};

}  // namespace fnx::gl
