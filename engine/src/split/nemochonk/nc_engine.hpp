// Dual-GPU execution engine for NemoChonk-Nano-95B-A7B MXFP4_MOE.
// Supports GPU-to-GPU fine-grained P2P push AllReduce (HIP when probed clean) with page-locked host fallback.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "nc_config.hpp"
#include "nc_images.hpp"
#include "nc_model.hpp"
#include "nc_sampler.hpp"

namespace fnx::nc {

struct VramCardInfo {
    int    dev              = 0;
    size_t free_b           = 0;
    size_t total_b          = 0;
    size_t used_b           = 0;
    uint64_t ec_hits        = 0;
    uint64_t ec_miss        = 0;
    uint64_t ec_swaps       = 0;
    int    ec_vram_slots    = 0;
    int    ec_total_experts = 0;
    size_t static_vram_b    = 0;
};

#ifdef FNX_NC_FAULT_INJECT
// GPU test only
extern std::atomic<bool> g_fault_card1_forward;   // card 1 throws in its next forward pass, card 0 runs it
extern std::atomic<bool> g_fault_prefix_save;     // the next prefix cache save runs out of memory
extern std::atomic<bool> g_fault_cpu_stall;       // the CPU experts do not answer in the next decode step
extern std::vector<float> g_test_idx_w;           // when not empty: card 0 writes the indexer head weights of token 0, layer by layer
class NcEngine;
std::vector<float> test_streams(NcEngine& e, int c, int B);   // the three streams of the last pass on card c
#endif

class NcPrefixCache;

// A card has no memory left for the KV of a longer context. Thrown before a pass starts: reset() makes the engine usable again.
struct KvMemoryError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class NcEngine {
public:
    // card0_pass_bytes: idle_pass_memory() has this much. The model must have been loaded with the same number.
    NcEngine(NcModel& model, int max_ctx, size_t card0_pass_bytes = 0);
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    // Memory on card 0 that holds nothing between two passes. The caller may use it until it calls the engine again, and must have
    // no work running in it then.
    void* idle_pass_memory();

    // Reset KV + GDP recurrent state (new conversation)
    void reset();

    // Forward a batch of B tokens (1 <= B <= PREFILL_MAX_B) starting at current position `pos_`.
    // Returns pointer to VOCAB logits for the last token if compute_logits_last==true.
    // ckpt_off > 0 (at least 3, less than B): also keep the recurrent state after the first ckpt_off tokens for a checkpoint
    // B2 > 0: the B2 tokens after them run in a second pass at the same time (see enqueue_pass_card); ckpt_off is then in that pass
    const float* forward_batch(const int* token_ids, int B, bool compute_logits_last, int ckpt_off = 0, int B2 = 0);
    bool pair_prefill() const { return pair_prefill_; }

    // Forward a single token at current position `pos_`. Returns pointer to VOCAB logits if compute_logits==true.
    const float* forward_one(int token_id, bool compute_logits);

    // Evaluate a prompt (with prefix reuse if matching previous history, using batched prefill).
    // Returns number of reused tokens; calls on_progress(done, total) periodically.
    // Stops early if cancel_flag becomes true.
    // `images`: the rows of the pictures in the prompt, whose ids are those of place_pictures(). The prompt does not end in one.
    int eval_prompt(const std::vector<int>& tokens,
                    const std::atomic<bool>& cancel_flag,
                    const std::function<void(int, int)>& on_progress,
                    int* out_processed = nullptr,
                    const PromptImages* images = nullptr);
    // The work a prompt leaves that its first token does not need: moves the experts it used often into VRAM and adds its tokens
    // to the draft vocabulary. Call it once the first token is out.
    void finish_prompt();

    // Sample next token from the latest logits buffer
    // sample(), verify_argmax() and verify_sample_step() return -1 when the row has no finite logit.
    int sample(const SampleParams& sp, const std::vector<int>& history, std::mt19937_64& rng) const;

    // Speculative verification & GDP state rollback (B in [2, MAX_VERIFY_B])
    // For verify_sample_step(), `sp` lets the cards send only the tokens it can draw; verify_logits() then has no rows.
    void verify_batch(const int32_t* token_ids, int B, bool need_full_logits, const SampleParams* sp = nullptr);
    void rollback_verify(int n_keep);
    int verify_argmax(int row) const { return verify_argmax_id_[row]; }
    const float* verify_logits(int row) const { return host_verify_logits_ + (size_t) row * VOCAB; }
    int verify_sample_step(int row, int draft_tok, const SampleParams& sp, int hist_len,
                           std::mt19937_64& rng, bool& accepted_draft, const DraftDist* drawn_from = nullptr) const;

    int pos() const { return pos_; }
    int max_ctx() const { return max_ctx_; }
    bool elastic_kv() const { return elastic_kv_; }
    bool cpu_experts() const { return cpu_experts_; }
    uint64_t cpu_experts_done() const;
    size_t kv_mapped_bytes() const;
    int lent_experts(int c) const { return model_.card(c).ecache.n_lent_used.load(); }
    void clear_prefix_cache();
    bool has_prefix_cache() const { return prefix_cache_ != nullptr; }
    NcPrefixCache* prefix_cache() { wait_prefix_save(); return prefix_cache_.get(); }
    void save_decode_checkpoint();
    size_t prefix_cache_used_bytes() const;
    size_t prefix_cache_pages() const;
    const std::vector<int>& history() const { return history_; }
    const float* last_logits() const { return host_logits_; }  // [VOCAB] of the last forward that asked for logits

    // Native NemoChonk MTP (MistralLarge5MTP) speculative drafting & state sync
    bool has_mtp() const { return model_.has_mtp(); }
    int  mtp_pos() const { return mtp_pos_; }
    // With `draw`, a draft is drawn from the drafter's distribution instead of being its likeliest token (see draws_drafts()).
    struct DraftDraw {
        const SampleParams& sp;
        std::mt19937_64&    rng;
        std::vector<DraftDist> dist;   // out: one per draft
    };
    bool draws_drafts() const;
    void mtp_draft(int anchor_tok, int K, std::vector<int>& out_drafts, float* out_step0_hidden = nullptr,
                   std::vector<float>* out_probs = nullptr,
                   std::function<bool(int depth, int tok, float prob)> stop_cb = nullptr, DraftDraw* draw = nullptr);
    void mtp_sync_after_verify(const int32_t* verify_toks, int n_matched_kv, bool used_mtp_step0);
    void mtp_sync_after_one(int tok);
    void rollback_and_mtp_sync(int n_keep, const int32_t* verify_toks, int n_matched_kv, bool used_mtp_step0);
    void set_mtp_draft_vocab(int base_v);
    void register_draft_tokens(const int* toks, int n);
    void set_mtp_stop_margin(float margin);

    std::vector<VramCardInfo> vram_info(bool live_query = true) const;

    struct CardState;
#ifdef FNX_NC_FAULT_INJECT
    friend std::vector<float> test_streams(NcEngine& e, int c, int B);
#endif

private:
    NcModel& model_;
    int max_ctx_       = 0;
    int pos_           = 0;
    int mtp_pos_       = 0;
    int prefill_chunk_ = 64;
    bool dirty_state_  = false;
    int  promote_tokens_ = 0;     // tokens of the last prompt whose expert use finish_prompt() still has to act on
    int  cur_promote_swaps_ = 0;  // for Cmd::PromotePrefill: the most experts a card may move into VRAM
    uint64_t ar_epoch_ = 0;      // raised by a reset() after an error: the cards may have counted different numbers of passes
    bool ar_resync_    = false;  // this Reset sets both cards' d_ar_seq to ar_epoch_ << 32
    std::vector<int> history_;
    mutable NcSampler sampler_;
    mutable std::vector<std::pair<float, int>> cand_rows_;
    DraftDraw* mtp_draw_ = nullptr;   // during mtp_draft()

    std::unique_ptr<CardState> cs_[NCARD];
    mutable std::atomic<size_t> cached_vram_free_[NCARD]{};
    mutable std::atomic<size_t> cached_vram_total_[NCARD]{};
    void refresh_vram_cache() const;

    // Host-pinned & P2P AllReduce staging (chunked by AR_CHUNK = 512 tokens; FP16 doubles chunk size in same bytes)
    static constexpr int AR_CHUNK     = 512 * (N + MOE_LATENT);
    static constexpr int AR_CHUNK_F16 = 1024 * (N + MOE_LATENT);
    static constexpr int AR_MAX       = PREFILL_MAX_B * (N + MOE_LATENT);
    static constexpr int P2P_AR_BLKS  = 96;
    bool    peer_on_      = false;
    float*  ar_in_[NCARD]         = {};       // host-pinned fallback staging
    float*  ar_out_               = nullptr;  // host-pinned reduced sum
    float*  host_logits_          = nullptr;  // [VOCAB] gathered logits
    float*  host_verify_logits_   = nullptr;  // [MAX_VERIFY_B * VOCAB] gathered verify logits
    int32_t verify_argmax_id_[MAX_VERIFY_B]{};

    // Worker thread synchronization (abort-safe so one card throwing never deadlocks the peer)
    struct Barrier {
        std::atomic<int>  arrived{0};
        std::atomic<int>  phase{0};
        std::atomic<bool> aborted{false};

        void reset_abort() {
            arrived.store(0, std::memory_order_relaxed);
            aborted.store(false, std::memory_order_release);
        }

        void abort() {
            aborted.store(true, std::memory_order_release);
        }

        bool wait(int n) {
            if (aborted.load(std::memory_order_acquire)) return false;
            const int p = phase.load(std::memory_order_relaxed);
            if (arrived.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
                arrived.store(0, std::memory_order_relaxed);
                phase.store(p + 1, std::memory_order_release);
                return !aborted.load(std::memory_order_acquire);
            }
            for (unsigned n = 0; phase.load(std::memory_order_acquire) == p; spin_wait(n)) {
                if (aborted.load(std::memory_order_acquire)) return false;
            }
            return !aborted.load(std::memory_order_acquire);
        }
    };

    enum class Cmd { Idle, Forward, Reset, PromotePrefill, RollbackVerify, MtpDraft, MtpSyncVerify, MtpSyncOne, RollbackAndMtpSync, Quit };
    std::atomic<Cmd> cmd_{Cmd::Idle};
    std::atomic<int> cmd_seq_{0};
    std::atomic<int> done_count_{0};
    std::mutex cmd_mu_;
    std::condition_variable cmd_cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    int32_t cur_tokens_[2 * PREFILL_MAX_B] = {};
    const PromptImages* cur_images_ = nullptr;
    int32_t cur_image_rows_[2 * PREFILL_MAX_B] = {};   // with cur_images_: the picture row of each of cur_tokens_, or -1
    int     cur_batch_              = 0;
    int     cur_batch2_             = 0;       // tokens of the second pass of a paired prefill
    int     cur_pos_                = 0;
    bool    cur_need_logits_        = false;
    bool    cur_verify_mode_        = false;
    enum class VerifyOut { Argmax, Candidates, Logits };
    VerifyOut cur_verify_out_       = VerifyOut::Argmax;
    float   cur_cand_range_         = 0.0f;
    int     verify_pos0_            = 0;
    int     verify_B_               = 0;
    int     cur_rollback_keep_      = 0;
    int     cur_ckpt_off_           = 0;
    int     mtp_anchor_tok_         = 0;
    int     mtp_K_                  = 0;
    int     mtp_sync_matched_       = 0;
    bool    mtp_sync_used_step0_    = false;
    int     draft_vocab_base_       = 0;
    std::vector<uint8_t> draft_seen_;
    int     draft_extra_cnt_[NCARD]{};
    float   mtp_stop_margin_        = 0.0f;
    int     mtp_actual_k_           = 0;
    bool    mtp_stop_early_         = false;
    bool    verify_prof_            = false;
    bool    two_stage_idx_          = false;
    bool    moe_pf_i8_              = false;
    bool    elastic_kv_             = false;
    // FNX_MTP_SPLIT_HEAD: card 1 also holds the upper half of the draft shortlist, whose rows are all on card 0 otherwise.
    bool    mtp_split_head_         = false;
    int draft_base_rows(int c) const;                   // shortlist rows of card c in its own part of the output matrix
    int draft_moved_rows() const;                       // rows card 1 computes for card 0
    bool    kv_lend_                = false;   // FNX_KV_LEND: experts use the VRAM of KV that is not mapped yet
    size_t  kv_lend_reserve_b_      = 0;
    int     kv_plan_tokens_         = 0;       // the KV length the current prompt needs
    bool    cpu_experts_            = false;
    int     cpu_threads_per_card_   = 6;
    bool    prefix_cache_on_        = false;
    std::unique_ptr<NcPrefixCache> prefix_cache_;
    mutable std::future<void> prefix_save_;
    int     reset_keep_tokens_      = 0;       // KV that a reset leaves mapped
    static constexpr int PROF_BUCKETS = 19;
    double  prof_ms_[PROF_BUCKETS]{};
    int     prof_verify_calls_      = 0;
    int     prof_mtp_calls_         = 0;
    // FNX_PREFILL_PROF: GPU time of card 0 per part of a prefill pass
    enum PfBucket { PF_NORM, PF_ATTN_PROJ, PF_INDEXER, PF_MQA, PF_WO, PF_AR_ATTN, PF_GDP_PROJ, PF_GDP_CONV, PF_GDP_SCAN, PF_DENSE,
                    PF_ROUTER, PF_SHEXP, PF_MOE_GROUP, PF_MOE_UP, PF_MOE_DOWN, PF_AR_MOE, PF_LATENT_UP, PF_HEAD, PF_BUCKETS };
    bool    prefill_prof_           = false;
    double  pf_ms_[PF_BUCKETS]{};
    int     pf_calls_               = 0;
    int     pf_tokens_              = 0;
    std::vector<int32_t> mtp_out_toks_;
    std::vector<float>   mtp_out_probs_;
    std::function<bool(int, int, float)> mtp_stop_cb_;
    float*  mtp_step0_hidden_out_   = nullptr;
    std::mutex worker_err_mu_;
    std::exception_ptr worker_err_;

    Barrier bar_;
    std::thread workers_[NCARD];

    void worker_loop(int c);
    void stop_workers();
    void dispatch_cmd(Cmd c);
    void promote_prompt_experts(int max_swaps);
    enum class PassRole { Single, First, Second };
    static constexpr int PAIR_SECOND_MIN = 256;   // fewer tokens after a chunk do not get a second pass
    bool    pair_prefill_ = false;
    void enqueue_pass_card(int c, const int32_t* tokens, int B, int pos0, bool need_logits, int ckpt_off, PassRole role);
    void run_forward_card(int c, const int32_t* tokens, int B, int pos0, bool need_logits);
    void run_forward_decode_body(int c, bool long_ctx, bool need_logits);
    template <int B_VAL>
    void run_forward_verify_body(int c, bool long_ctx, VerifyOut out_kind);
    void run_forward_verify_dispatch(int c, int B, bool long_ctx, VerifyOut out_kind);
    void run_mtp_forward_step_body(int c, bool long_ctx, bool compute_logits);
    void run_mtp_forward_step_card(int c, int tok, const float* d_h_in, int mtp_p,
                                   bool compute_logits, float* d_h_out);
    void run_mtp_kv_only_step_body(int c);
    void run_mtp_kv_only_step_card(int c, int tok, const float* d_h_in, int mtp_p);
    template <int B_VAL>
    void run_mtp_kv_only_batch_body(int c);
    void run_mtp_kv_only_batch_card(int c, int B_sync, int mtp_p0, bool sync_stream = true);
    void run_mtp_forward_batch_card(int c, const int32_t* d_toks, const float* d_h_in,
                                    int B, int mtp_p0, float* d_h_out, bool clear_ar_err = true,
                                    int* shared_ar_call = nullptr);
    void run_mtp_prefill_chunk_card(int c, const int32_t* tokens, int B, int pos0, int* shared_ar_call = nullptr);
    void run_mtp_draft_card(int c);
    void run_mtp_sync_verify_card(int c, bool sync_stream = true);
    void run_mtp_sync_one_card(int c);
    void rollback_gdp_card(int c, int n_keep, bool sync_stream = true);
    void allreduce_card(int c, float* d_buf, int count, int& call_id);
    void allreduce_hc_write_card(int c, const HcMix9& mix, const HcVec3& hw, int B, int upd_stride, int& call_id);
    void dump_and_reset_prof(const char* tag);
    void ensure_kv_mapped(int min_tokens);
    size_t kv_bytes_for(int n_tokens) const;            // VRAM the elastic KV of one card maps for that many tokens
    void grow_lent(int c);                              // lend what the KV does not need for kv_plan_tokens_; the caller fills the slots
    void shrink_lent(int c, size_t max_bytes);
    // Prefix cache saves run on another thread; wait_prefix_save() before anything that uses the cache or unmaps KV.
    static constexpr int SAVE_PAGES = 64;       // pages copied at once
    struct KvSeg { const uint8_t* base; size_t page_bytes; size_t row_bytes; bool mtp_shift; };
    void wait_prefix_save() const;
    void start_prefix_save(const int* tokens, int p_start_tok, int p_end_tok, int ckpt_tok, bool from_pass);
    std::vector<KvSeg> kv_page_segments(int c) const;   // one card's part of a cached page, in the page's byte order
    void save_kv_pages(const int* tokens, int p_start_tok, int p_end_tok);
    size_t ckpt_card_bytes() const;
    bool stage_checkpoint(bool from_pass);
    void insert_checkpoint(const int* tokens, int n_tokens);
    struct StreamsIdleGuard;
    void upload_prefix_pages(const std::vector<const void*>& pages);
    void restore_prefix_from_cache(const int* tokens, int matched_tokens,
                                   const std::vector<const void*>& pages, const void* ckpt);
};

}  // namespace fnx::nc
