// 64-token Radix Prefix Cache for NemoChonk dual-GPU engine.
// Stores Q8_0 KV + Indexer pages and BF16-compressed GDP/HC recurrent checkpoints in host RAM (LRU CoW).
// Enables < 20 ms multi-turn TTFT on shared 64K-256K prefixes.
#pragma once

#include "nc_config.hpp"

#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace fnx::nc {

// Fast IEEE F32 <-> BF16 helpers (round-to-nearest-even) for ~2x smaller GDP state checkpoints.
inline uint16_t nc_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

inline float nc_bf16_to_f32(uint16_t b) {
    const uint32_t u = ((uint32_t) b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

class NcPrefixCache {
public:
    static constexpr int PAGE_TOKS = 64;

    struct KvPage {
        uint64_t hash = 0;
        // Raw packed bytes across both cards & all 8 attention layers:
        // per card, per attn layer: k_q[64*256], k_d[64*8*2], v_q[64*256], v_d[64*8*2], ki_q[64*128], ki_d[64*4*2]
        // plus optional env_min[128*2], env_max[128*2] when has_env=true.
        std::vector<uint8_t> bytes;
    };

    struct Checkpoint {
        uint64_t hash = 0;
        int n_tokens = 0;
        // BF16-compressed GDP recurrent states + FP32 conv states + HC streams (per card).
        // Exact size depends on n_gdp_layers and whether MTP state is included.
        std::vector<uint8_t> state_bytes;
    };

    struct LookupResult {
        int matched_tokens = 0;              // multiple of PAGE_TOKS, strictly < prompt.size()
        std::vector<const KvPage*> pages;    // length = matched_tokens / PAGE_TOKS
        const Checkpoint* checkpoint = nullptr;
    };

    explicit NcPrefixCache(size_t max_bytes = (size_t) 4096 << 20) : max_bytes_(max_bytes) {}

    static uint64_t mix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint64_t hash_page(uint64_t prev_hash, const int32_t* toks) {
        uint64_t h = mix64(prev_hash ^ 0xA24BAED4963EE407ULL);
        for (int i = 0; i < PAGE_TOKS; ++i) {
            h ^= (uint64_t) (uint32_t) toks[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return mix64(h);
    }

    static std::vector<uint64_t> compute_page_hashes(const int32_t* toks, int n_tokens) {
        const int n_pages = n_tokens / PAGE_TOKS;
        std::vector<uint64_t> out((size_t) n_pages);
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int p = 0; p < n_pages; ++p) {
            h = hash_page(h, toks + (size_t) p * PAGE_TOKS);
            out[(size_t) p] = h;
        }
        return out;
    }

    // Find the longest contiguous cached prefix of full 64-token pages (< n_tokens) that ends at a checkpoint.
    LookupResult lookup(const int32_t* toks, int n_tokens) {
        LookupResult res;
        if (max_bytes_ == 0 || n_tokens <= PAGE_TOKS) return res;
        // Must leave at least 1 token to prefill so logits are freshly produced for the last prompt token.
        const int usable = n_tokens - 1;
        const auto hashes = compute_page_hashes(toks, usable);
        if (hashes.empty()) return res;

        int max_contig = 0;
        for (size_t i = 0; i < hashes.size(); ++i) {
            if (pages_.find(hashes[i]) == pages_.end()) break;
            ++max_contig;
        }
        // Walk backwards from max_contig to find the longest page boundary that also has a Checkpoint.
        for (int np = max_contig; np >= 1; --np) {
            const uint64_t h = hashes[(size_t) (np - 1)];
            auto cit = ckpts_.find(h);
            if (cit != ckpts_.end() && cit->second->n_tokens == np * PAGE_TOKS) {
                res.matched_tokens = np * PAGE_TOKS;
                res.checkpoint = cit->second.get();
                res.pages.resize((size_t) np);
                for (int i = 0; i < np; ++i) {
                    auto pit = pages_.find(hashes[(size_t) i]);
                    touch_page(pit->second);
                    res.pages[(size_t) i] = &pit->second.page;
                }
                touch_ckpt(h);
                break;
            }
        }
        return res;
    }

    bool has_page(uint64_t hash) const {
        return pages_.find(hash) != pages_.end();
    }

    int first_missing_page_tokens(const int32_t* toks, int n_tokens) const {
        if (max_bytes_ == 0 || n_tokens < PAGE_TOKS) return 0;
        const auto hashes = compute_page_hashes(toks, n_tokens);
        int p = 0;
        while (p < (int) hashes.size() && pages_.find(hashes[(size_t) p]) != pages_.end()) {
            ++p;
        }
        return p * PAGE_TOKS;
    }

    bool has_checkpoint(uint64_t hash) const {
        return ckpts_.find(hash) != ckpts_.end();
    }

    void put_page(uint64_t hash, std::vector<uint8_t> bytes) {
        if (max_bytes_ == 0 || bytes.size() > max_bytes_) return;
        auto it = pages_.find(hash);
        if (it != pages_.end()) {
            touch_page(it->second);
            return;
        }
        evict_for(bytes.size());
        lru_pages_.push_front(hash);
        PageEntry e;
        e.page.hash = hash;
        e.page.bytes = std::move(bytes);
        e.lru_it = lru_pages_.begin();
        used_bytes_ += e.page.bytes.size();
        pages_.emplace(hash, std::move(e));
    }

    void put_checkpoint(uint64_t hash, int n_tokens, std::vector<uint8_t> state_bytes) {
        if (max_bytes_ == 0 || state_bytes.size() > max_bytes_) return;
        auto it = ckpts_.find(hash);
        if (it != ckpts_.end()) {
            touch_ckpt(hash);
            return;
        }
        evict_for(state_bytes.size());
        auto ck = std::make_unique<Checkpoint>();
        ck->hash = hash;
        ck->n_tokens = n_tokens;
        ck->state_bytes = std::move(state_bytes);
        used_bytes_ += ck->state_bytes.size();
        lru_ckpts_.push_front(hash);
        ckpt_lru_map_[hash] = lru_ckpts_.begin();
        ckpts_.emplace(hash, std::move(ck));
    }

    void clear() {
        pages_.clear();
        ckpts_.clear();
        lru_pages_.clear();
        lru_ckpts_.clear();
        ckpt_lru_map_.clear();
        used_bytes_ = 0;
    }

    size_t used_bytes() const { return used_bytes_; }
    size_t max_bytes() const { return max_bytes_; }
    size_t num_pages() const { return pages_.size(); }
    size_t num_checkpoints() const { return ckpts_.size(); }

private:
    struct PageEntry {
        KvPage page;
        std::list<uint64_t>::iterator lru_it;
    };

    void touch_page(PageEntry& e) {
        lru_pages_.erase(e.lru_it);
        lru_pages_.push_front(e.page.hash);
        e.lru_it = lru_pages_.begin();
    }

    void touch_ckpt(uint64_t h) {
        auto it = ckpt_lru_map_.find(h);
        if (it == ckpt_lru_map_.end()) return;
        lru_ckpts_.erase(it->second);
        lru_ckpts_.push_front(h);
        it->second = lru_ckpts_.begin();
    }

    void evict_for(size_t need) {
        // Evict oldest pages first, then oldest checkpoints if still above budget.
        while (used_bytes_ + need > max_bytes_ && (!lru_pages_.empty() || !lru_ckpts_.empty())) {
            if (!lru_pages_.empty()) {
                const uint64_t victim = lru_pages_.back();
                lru_pages_.pop_back();
                auto it = pages_.find(victim);
                if (it != pages_.end()) {
                    used_bytes_ -= it->second.page.bytes.size();
                    pages_.erase(it);
                }
            } else {
                const uint64_t victim = lru_ckpts_.back();
                lru_ckpts_.pop_back();
                ckpt_lru_map_.erase(victim);
                auto it = ckpts_.find(victim);
                if (it != ckpts_.end()) {
                    used_bytes_ -= it->second->state_bytes.size();
                    ckpts_.erase(it);
                }
            }
        }
    }

    size_t max_bytes_ = 0;
    size_t used_bytes_ = 0;
    std::list<uint64_t> lru_pages_;
    std::list<uint64_t> lru_ckpts_;
    std::unordered_map<uint64_t, PageEntry> pages_;
    std::unordered_map<uint64_t, std::unique_ptr<Checkpoint>> ckpts_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> ckpt_lru_map_;
};

}  // namespace fnx::nc
