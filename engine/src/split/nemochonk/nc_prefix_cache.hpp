// 64-token Radix Prefix Cache for NemoChonk dual-GPU engine.
// Stores Q8_0 KV + Indexer pages and FP32 GDP/HC recurrent checkpoints in host RAM (LRU CoW).
// Enables < 20 ms multi-turn TTFT on shared 64K-256K prefixes.
#pragma once

#include "nc_config.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace fnx::nc {

class NcPrefixCache {
public:
    static constexpr int PAGE_TOKS = 64;
    static constexpr uint64_t ROOT_HASH = 0xCBF29CE484222325ULL;

    struct KvPage {
        uint64_t hash = 0;
        uint64_t parent_hash = 0;
        std::array<int32_t, PAGE_TOKS> tokens{};
        bool has_tokens = false;
        // Raw packed bytes across both cards & all 8 attention layers:
        // per card, per attn layer: k_q[64*256], k_d[64*8*2], v_q[64*256], v_d[64*8*2], ki_q[64*128], ki_d[64*4*2]
        // plus optional env_min[128*2], env_max[128*2] when has_env=true, plus shifted MTP KV when has_mtp=true.
        std::vector<uint8_t> bytes;
    };

    struct Checkpoint {
        uint64_t hash = 0;
        int n_tokens = 0;
        // FP32 GDP recurrent states, conv states and HC streams (per card): a restored turn continues from the exact state.
        // Exact size depends on n_gdp_layers and whether MTP state is included.
        std::vector<uint8_t> state_bytes;
        uint64_t last_used = 0;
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
        uint64_t h = ROOT_HASH;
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
            auto pit = pages_.find(hashes[i]);
            if (pit == pages_.end() || !page_matches(pit->second.page, toks + i * PAGE_TOKS)) break;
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
                for (int i = np - 1; i >= 0; --i) {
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

    bool has_page(uint64_t hash, const int32_t* toks = nullptr) const {
        auto it = pages_.find(hash);
        if (it == pages_.end()) return false;
        return !toks || page_matches(it->second.page, toks);
    }

    int first_missing_page_tokens(const int32_t* toks, int n_tokens) const {
        if (max_bytes_ == 0 || n_tokens < PAGE_TOKS) return 0;
        const auto hashes = compute_page_hashes(toks, n_tokens);
        int p = 0;
        while (p < (int) hashes.size()) {
            auto pit = pages_.find(hashes[(size_t) p]);
            if (pit == pages_.end() || !page_matches(pit->second.page, toks + (size_t) p * PAGE_TOKS)) break;
            ++p;
        }
        return p * PAGE_TOKS;
    }

    // Touch cached prefix pages leaf-to-root so root Page 0 stays newest even across in-KV fast-path turns.
    void touch_prefix(const int32_t* toks, int n_tokens) {
        if (max_bytes_ == 0 || n_tokens < PAGE_TOKS) return;
        const auto hashes = compute_page_hashes(toks, n_tokens);
        for (int i = (int) hashes.size() - 1; i >= 0; --i) {
            auto pit = pages_.find(hashes[(size_t) i]);
            if (pit != pages_.end() && page_matches(pit->second.page, toks + (size_t) i * PAGE_TOKS)) {
                touch_page(pit->second);
            }
        }
        if (!hashes.empty()) {
            touch_ckpt(hashes.back());
        }
    }

    bool has_checkpoint(uint64_t hash) const {
        return ckpts_.find(hash) != ckpts_.end();
    }

    void put_page(uint64_t hash, uint64_t parent_hash, const int32_t* toks, std::vector<uint8_t> bytes) {
        if (max_bytes_ == 0 || bytes.size() > max_bytes_) return;
        auto it = pages_.find(hash);
        if (it != pages_.end()) {
            if (toks && !page_matches(it->second.page, toks)) return;
            touch_page(it->second);
            return;
        }
        evict_for(bytes.size());
        lru_pages_.push_front(hash);
        PageEntry e;
        e.page.hash = hash;
        e.page.parent_hash = parent_hash;
        if (toks) {
            std::memcpy(e.page.tokens.data(), toks, (size_t) PAGE_TOKS * sizeof(int32_t));
            e.page.has_tokens = true;
        }
        e.page.bytes = std::move(bytes);
        e.last_used = ++seq_;
        e.lru_it = lru_pages_.begin();
        used_bytes_ += e.page.bytes.size();
        pages_.emplace(hash, std::move(e));
        if (parent_hash != 0 && parent_hash != ROOT_HASH) {
            children_[parent_hash].push_back(hash);
        }
    }

    void put_page(uint64_t hash, std::vector<uint8_t> bytes) {
        put_page(hash, 0ULL, nullptr, std::move(bytes));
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
        ck->last_used = ++seq_;
        used_bytes_ += ck->state_bytes.size();
        lru_ckpts_.push_front(hash);
        ckpt_lru_map_[hash] = lru_ckpts_.begin();
        ckpts_.emplace(hash, std::move(ck));
    }

    void clear() {
        pages_.clear();
        ckpts_.clear();
        children_.clear();
        lru_pages_.clear();
        lru_ckpts_.clear();
        ckpt_lru_map_.clear();
        used_bytes_ = 0;
        seq_ = 0;
    }

    size_t used_bytes() const { return used_bytes_; }
    size_t max_bytes() const { return max_bytes_; }
    size_t num_pages() const { return pages_.size(); }
    size_t num_checkpoints() const { return ckpts_.size(); }

private:
    struct PageEntry {
        KvPage page;
        uint64_t last_used = 0;
        std::list<uint64_t>::iterator lru_it;
    };

    static bool page_matches(const KvPage& pg, const int32_t* page_toks) {
        return !pg.has_tokens || std::memcmp(pg.tokens.data(), page_toks, (size_t) PAGE_TOKS * sizeof(int32_t)) == 0;
    }

    void touch_page(PageEntry& e) {
        e.last_used = ++seq_;
        lru_pages_.splice(lru_pages_.begin(), lru_pages_, e.lru_it);
    }

    void touch_ckpt(uint64_t h) {
        auto cit = ckpts_.find(h);
        if (cit == ckpts_.end()) return;
        cit->second->last_used = ++seq_;
        auto it = ckpt_lru_map_.find(h);
        if (it == ckpt_lru_map_.end()) return;
        lru_ckpts_.splice(lru_ckpts_.begin(), lru_ckpts_, it->second);
    }

    void erase_checkpoint(uint64_t h) {
        auto it = ckpts_.find(h);
        if (it == ckpts_.end()) return;
        used_bytes_ -= it->second->state_bytes.size();
        auto mit = ckpt_lru_map_.find(h);
        if (mit != ckpt_lru_map_.end()) {
            lru_ckpts_.erase(mit->second);
            ckpt_lru_map_.erase(mit);
        }
        ckpts_.erase(it);
    }

    void erase_page_subtree(uint64_t root_hash) {
        auto rit = pages_.find(root_hash);
        if (rit != pages_.end()) {
            const uint64_t parent = rit->second.page.parent_hash;
            if (parent != 0 && parent != ROOT_HASH) {
                auto pit = children_.find(parent);
                if (pit != children_.end()) {
                    auto& vec = pit->second;
                    vec.erase(std::remove(vec.begin(), vec.end(), root_hash), vec.end());
                    if (vec.empty()) children_.erase(pit);
                }
            }
        }
        std::vector<uint64_t> stack;
        stack.push_back(root_hash);
        while (!stack.empty()) {
            const uint64_t h = stack.back();
            stack.pop_back();
            auto cit = children_.find(h);
            if (cit != children_.end()) {
                for (uint64_t child : cit->second) stack.push_back(child);
                children_.erase(cit);
            }
            auto it = pages_.find(h);
            if (it != pages_.end()) {
                used_bytes_ -= it->second.page.bytes.size();
                lru_pages_.erase(it->second.lru_it);
                pages_.erase(it);
            }
            erase_checkpoint(h);
        }
    }

    void evict_for(size_t need) {
        // Unified LRU across pages and checkpoints so stale checkpoints cannot starve KV pages,
        // and cascade-evict any descendants and checkpoints anchored at an evicted page hash.
        while (used_bytes_ + need > max_bytes_ && (!lru_pages_.empty() || !lru_ckpts_.empty())) {
            const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
            const uint64_t page_seq = lru_pages_.empty() ? max_u64 : pages_.at(lru_pages_.back()).last_used;
            const uint64_t ckpt_seq = lru_ckpts_.empty() ? max_u64 : ckpts_.at(lru_ckpts_.back())->last_used;
            if (!lru_ckpts_.empty() && (lru_pages_.empty() || ckpt_seq <= page_seq)) {
                const uint64_t victim = lru_ckpts_.back();
                erase_checkpoint(victim);
            } else {
                const uint64_t victim = lru_pages_.back();
                erase_page_subtree(victim);
            }
        }
    }

    size_t max_bytes_ = 0;
    size_t used_bytes_ = 0;
    uint64_t seq_ = 0;
    std::list<uint64_t> lru_pages_;
    std::list<uint64_t> lru_ckpts_;
    std::unordered_map<uint64_t, PageEntry> pages_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> children_;
    std::unordered_map<uint64_t, std::unique_ptr<Checkpoint>> ckpts_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> ckpt_lru_map_;
};

}  // namespace fnx::nc
