// Opt-in adapter wrapping strata::spec::SuffixDrafter V3 + PackBpeCodec for the split engine.
#pragma once

#include "strata/spec/pack_bpe_codec.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace fnx {

// Lazily loads PackBpeCodec from FNX_LOOKUP_TOKENIZER_DIR (or explicit override) once per directory.
inline strata::spec::ShadowCodec lookup_v3_shadow_codec(const char* override_dir = nullptr) {
    const char* dir = override_dir ? override_dir : std::getenv("FNX_LOOKUP_TOKENIZER_DIR");
    if (!dir || !dir[0]) return {};
    static std::mutex mu;
    static std::unordered_map<std::string, std::unique_ptr<strata::spec::PackBpeCodec>> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto& entry = cache[dir];
    if (!entry) {
        auto c = std::make_unique<strata::spec::PackBpeCodec>();
        std::string err;
        if (c->load(dir, err)) (void) c->preload_merges();
        entry = std::move(c);
    }
    return entry->ready() ? entry->shadow_codec() : strata::spec::ShadowCodec{};
}

class LookupV3 {
public:
    explicit LookupV3(size_t capacity_tokens, int cons_single = 0, int digit0 = -1,
                      const strata::spec::ShadowCodec& codec = {}, bool sam_mode = false)
        : sfx_(3, 64, std::max<size_t>(capacity_tokens, 4096)), sam_mode_(sam_mode) {
        sfx_.set_v3(true);
        if (sam_mode_) sfx_.set_sam_mode(true);
        if (cons_single > 0) sfx_.set_consensus(cons_single);
        if (digit0 >= 0) sfx_.set_numeric(digit0);
        if (codec.encode != nullptr) sfx_.set_shadow_codec(codec);
    }

    void sync_prompt(const std::vector<int>& ctx, int image_token) {
        sfx_.reset();
        if (!ctx.empty()) {
            std::vector<int32_t> clean(ctx.size());
            for (size_t i = 0; i < ctx.size(); ++i) clean[i] = sanitize(ctx[i], image_token);
            sfx_.append(clean.data(), clean.size());
        }
        sfx_.set_prompt_len(ctx.size());
        last_src_ = 0;
    }

    void append_committed(const int* toks, int n, int image_token) {
        if (n <= 0 || !toks) return;
        std::vector<int32_t> clean((size_t) n);
        for (int i = 0; i < n; ++i) clean[(size_t) i] = sanitize(toks[i], image_token);
        sfx_.append(clean.data(), clean.size());
    }

    void observe(int offered, int accepted) {
        if (offered > 0) sfx_.observe(offered, accepted, last_src_);
    }

    int last_source() const { return last_src_; }

    // With d1 >= 0: proposes {d1, ...} up to lk tokens (requires >= 2 continuation tokens after d1).
    // With d1 < 0: proposes up to lk continuation tokens directly after committed history.
    std::vector<int> propose(int lk, int d1, int image_token) {
        if (lk <= 0 || sfx_.size() <= 3) return {};
        if (sam_mode_) {
            if (d1 >= 0) {
                if (d1 >= image_token || lk < 3) return {};
                const int32_t extra = (int32_t) d1;
                strata::spec::SamProposal prop{};
                const int max_c = std::min(lk - 1, strata::spec::SamBranch::kMaxCont);
                if (max_c > 0 && sfx_.propose_after_sam(&extra, 1, max_c, prop) &&
                    prop.n_branches > 0 && prop.branches[0].cont_len > 0) {
                    const auto& b0 = prop.branches[0];
                    std::vector<int> out;
                    out.reserve((size_t) b0.cont_len + 1);
                    out.push_back(d1);
                    for (int i = 0; i < b0.cont_len; ++i) {
                        if (b0.cont_toks[i] < 0 || b0.cont_toks[i] >= image_token) break;
                        out.push_back((int) b0.cont_toks[i]);
                    }
                    if ((int) out.size() >= 3) {
                        last_src_ = prop.source;
                        return out;
                    }
                }
                return {};
            }
            strata::spec::SamProposal prop{};
            const int max_c = std::min(lk, strata::spec::SamBranch::kMaxCont);
            if (max_c > 0 && sfx_.propose_sam(max_c, prop) &&
                prop.n_branches > 0 && prop.branches[0].cont_len > 0) {
                const auto& b0 = prop.branches[0];
                std::vector<int> out;
                out.reserve((size_t) b0.cont_len);
                for (int i = 0; i < b0.cont_len; ++i) {
                    if (b0.cont_toks[i] < 0 || b0.cont_toks[i] >= image_token) break;
                    out.push_back((int) b0.cont_toks[i]);
                }
                if (!out.empty()) {
                    last_src_ = prop.source;
                    return out;
                }
            }
            return {};
        }
        if (d1 >= 0) {
            if (d1 >= image_token || lk < 3) return {};
            const int32_t extra = (int32_t) d1;
            std::vector<int32_t> buf((size_t) (lk - 1));
            int match_out = 0, src_out = 0;
            const int got = sfx_.propose_after(&extra, 1, lk - 1, buf.data(), &match_out, &src_out);
            std::vector<int> out;
            out.reserve((size_t) got + 1);
            out.push_back(d1);
            for (int i = 0; i < got; ++i) {
                if (buf[(size_t) i] < 0 || buf[(size_t) i] >= image_token) break;
                out.push_back((int) buf[(size_t) i]);
            }
            if ((int) out.size() < 3) return {};
            last_src_ = src_out;
            return out;
        }
        std::vector<int32_t> buf((size_t) lk);
        const int got = sfx_.propose(lk, buf.data());
        std::vector<int> out;
        out.reserve((size_t) got);
        for (int i = 0; i < got; ++i) {
            if (buf[(size_t) i] < 0 || buf[(size_t) i] >= image_token) break;
            out.push_back((int) buf[(size_t) i]);
        }
        if (!out.empty()) last_src_ = sfx_.last_source();
        return out;
    }

    // Continuation probe after speculative uncommitted tokens `extra`.
    std::vector<int> propose_after_chain(const std::vector<int>& extra, int lk, int image_token) {
        if (lk <= 0 || sfx_.size() <= 3) return {};
        std::vector<int32_t> clean(extra.size());
        for (size_t i = 0; i < extra.size(); ++i) clean[i] = sanitize(extra[i], image_token);
        if (sam_mode_) {
            strata::spec::SamProposal prop{};
            const int max_c = std::min(lk, strata::spec::SamBranch::kMaxCont);
            if (max_c > 0 && sfx_.propose_after_sam(clean.data(), (int) clean.size(), max_c, prop) &&
                prop.n_branches > 0 && prop.branches[0].cont_len > 0) {
                const auto& b0 = prop.branches[0];
                std::vector<int> out;
                out.reserve((size_t) b0.cont_len);
                for (int i = 0; i < b0.cont_len; ++i) {
                    if (b0.cont_toks[i] < 0 || b0.cont_toks[i] >= image_token) break;
                    out.push_back((int) b0.cont_toks[i]);
                }
                if (!out.empty()) {
                    last_src_ = prop.source;
                    return out;
                }
            }
            return {};
        }
        std::vector<int32_t> buf((size_t) lk);
        int match_out = 0, src_out = 0;
        const int got = sfx_.propose_after(clean.data(), (int) clean.size(), lk, buf.data(), &match_out, &src_out);
        std::vector<int> out;
        out.reserve((size_t) got);
        for (int i = 0; i < got; ++i) {
            if (buf[(size_t) i] < 0 || buf[(size_t) i] >= image_token) break;
            out.push_back((int) buf[(size_t) i]);
        }
        if (!out.empty()) last_src_ = src_out;
        return out;
    }

    bool sam_mode() const { return sam_mode_; }

private:
    static int32_t sanitize(int tok, int image_token) {
        return (tok < 0 || tok >= image_token) ? -1 : (int32_t) tok;
    }

    strata::spec::SuffixDrafter sfx_;
    bool sam_mode_ = false;
    int last_src_ = 0;
};

}  // namespace fnx
