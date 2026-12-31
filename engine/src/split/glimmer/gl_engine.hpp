// Dual-GPU tensor-parallel execution engine for Muse-Glimmer-1.5-30B (+ DFlash-2 speculative decoding).
// The cards sum their halves by pushing into each other's memory (AMD, hip/peer.h); without peer access they go through host memory.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_fp16.h>

#include "gl_config.hpp"
#include "gl_draft.hpp"
#include "gl_kv_cache.hpp"
#include "gl_model.hpp"

namespace fnx::gl {

namespace kernels { struct RowMap; }

struct SampleParams {
    float temperature       = 0.0f;   // greedy: the server leaves the key out for temperature 0
    float top_p             = 1.0f;   // 1.0 = disabled (server.py omits top_p when 1.0)
    float min_p             = 0.0f;
    int   top_k             = 0;      // 0 = disabled (server.py sends explicit top_k from model card / request)
    float repeat_penalty    = 1.0f;
    float presence_penalty  = 0.0f;
    float frequency_penalty = 0.0f;
    int   repeat_last_n     = 64;
    uint64_t seed           = 0;
};

// What the CPU gets of a pass's logits besides each row's best token.
enum class Logits {
    Best,         // nothing more: greedy
    Candidates,   // the SAMPLE_TOPK best of each row
    All,
};
// What sampling with `sp` needs (when penalties are evaluated on CPU).
inline Logits logits_for(const SampleParams& sp) {
    const bool penalties = sp.repeat_penalty != 1.0f || sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f;
    if (penalties) return Logits::All;
    if (sp.temperature <= 0.0f) return Logits::Best;
    return sp.top_k > 0 && sp.top_k <= SAMPLE_TOPK ? Logits::Candidates : Logits::All;
}

// The same for a verify pass, whose candidates also tell which drafts to try next (GlEngine::verify_best).
inline Logits verify_logits_for(const SampleParams& sp) { return logits_for(sp) == Logits::Best ? Logits::Candidates : logits_for(sp); }

// A call into the GPU runtime failed or one card stopped answering. The engine cannot be used any more.
struct GpuError : std::runtime_error { using std::runtime_error::runtime_error; };
// The target's logits are NaN. The engine has dropped its cached tokens, and the next prompt starts from token 0.
struct NonFiniteError : std::runtime_error { using std::runtime_error::runtime_error; };

struct VramCardInfo {
    int    dev           = 0;
    size_t free_b        = 0;
    size_t total_b       = 0;
    size_t used_b        = 0;
    size_t static_vram_b = 0;
};

enum class KvMode {
    Fp16 = 0,   // FP16 KV on all 52 layers
    Q8Full = 1, // Meta muse-inference hybrid KV: FP16 on 39 SWA layers, Q8 on 13 full-attention layers
};

// A picture at the prompt's positions [at, at + n). The tokens there are ids past the vocabulary that tell this picture from
// others: they decide what a later prompt shares with this one. `rows` gives its embeddings, [n, N], and is only called when some of
// them have to be read.
struct ImageRows {
    int at = 0, n = 0;
    std::function<const float*()> rows;
};
struct PromptOptions {
    bool logits = true;             // of the last token
    bool reuse  = true;             // false: reads the whole prompt
    std::vector<ImageRows> images;
};

class GlEngine {
public:
    GlEngine(GlModel& model, int max_ctx, KvMode kv_mode = KvMode::Fp16);
    ~GlEngine();

    GlEngine(const GlEngine&) = delete;
    GlEngine& operator=(const GlEngine&) = delete;

    void reset();
    void sync();

    // Host memory for KV rows (gl_kv_cache.hpp); 0, the default, keeps none. Conversations shorter than `min_tokens` are not parked.
    void set_conversation_cache(size_t bytes, int min_tokens) { store_.set_budget(bytes); park_min_ = min_tokens; }
    void clear_conversation_cache() { store_.clear(); }

    // Evaluate prompt tokens with prefix reuse. Returns the reused token count, which may be below the shared prefix when neither the
    // cards nor the checkpoints hold the SWA layers' window there.
    // on_progress(done, total): first with the reused prefix, then after every chunk.
    int eval_prompt(const std::vector<int>& tokens,
                    const std::atomic<bool>& cancel_flag,
                    const std::function<void(int, int)>& on_progress,
                    int* out_processed = nullptr,
                    const PromptOptions& options = {});

    // Forward a single token at current pos_ (advances pos_ and ingests DFlash tap if enabled).
    const float* forward_one(int token_id, bool compute_logits);

    // Sample next token from host_logits_ (row 0). It takes the noise of position history.size().
    int sample(const SampleParams& sp, const std::vector<int>& history, const TokenNoise& noise) const;

    // DFlash-2 speculative decoding API:
    bool has_dflash() const { return model_.has_dflash(); }
    int  draft_window() const { return model_.df_arch().sliding_window; }

    // Run 5-layer TP2 DFlash-2 on [anchor_tok, mask*15]. The result is valid until the next call. With noise, the candidates are
    // those the target is likely to draw: a rare token with much noise comes before a likelier one without.
    const DraftTable& draft_propose(int32_t anchor_tok, const Draw& draw = {});

    // True when a verify pass may hold alternatives to its drafts (gfx11 WMMA, both FP16 and Q8Full KV).
    bool can_verify_alternatives() const;

    // Run 52-layer TP2 target forward on the plan's rows starting at pos_,
    // capturing taps for all rows without advancing pos_ yet.
    void verify(const VerifyPlan& plan, Logits need);
    // Same as verify(), applying repeat/presence/frequency penalties on GPU when possible so penalized decode stays on Logits::Candidates.
    // prefix_ids[0..n_prefix-1]: tokens strictly before plan.token[0] (i.e. seen.data(), seen.size() - 1).
    void verify_for(const VerifyPlan& plan, const SampleParams& sp, const int* prefix_ids, int n_prefix);
    void verify_batch(const int32_t* token_ids, int B, Logits need);   // B main rows

    // The target's token behind row `row` of the last verify pass, which was run with verify_logits_for(sp) or verify_for().
    int verify_sample(int row, const SampleParams& sp, const std::vector<int>& history, const TokenNoise& noise) const;

    // The target's likeliest tokens behind row `row` of the last verify pass at `temperature`. Empty unless the pass left candidates.
    RowBest verify_best(int row, float temperature) const;

    // Commit the accepted path of the last verify pass, which ends at row `last`: that row and the main rows before it.
    // Advances pos_ and df_pos_ and ingests the taps into the DFlash-2 KV cache. Returns the number of tokens committed.
    int commit_verify(int last);

    int pos() const { return pos_; }
    int df_pos() const { return df_pos_; }
    int max_ctx() const { return max_ctx_; }
    KvMode kv_mode() const { return kv_mode_; }
    const std::vector<int>& history() const { return history_; }
    int verify_argmax(int row) const { return verify_argmax_id_[row]; }
    const float* last_logits() const { return host_logits_; }
    const float* verify_logits(int row) const {   // of a pass with Logits::All
        return host_verify_logits_ + (size_t) row * VOCAB; }

    std::vector<VramCardInfo> vram_info() const;

    struct CardState;

private:
    enum class JobKind {
        None,
        Quit,
        TargetForward,
        DraftIngestTaps,
        DraftPropose,
    };

    GlModel& model_;
    int max_ctx_  = 0;
    KvMode kv_mode_ = KvMode::Fp16;
    int pos_             = 0;
    int df_pos_          = 0;
    SwaWindow   swa_kv_;     // the positions the target's 39 SWA KV caches hold
    DraftWindow df_kv_;      // the positions the drafter's KV caches hold
    std::vector<int> history_;
    KvStore store_;
    int     park_min_ = 0;
    mutable std::vector<float> sample_buf_;
    mutable std::vector<int32_t> pen_counts_;

    std::unique_ptr<CardState> cs_[NCARD];

    bool peer_on_ = false;   // the cards push into each other's memory

    // Host-pinned AllReduce staging, without peer access only (direct FP32 for small decode batches, FP16 for prefill)
    static constexpr int AR_MAX_ELEMS     = PREFILL_MAX_B * N;
    static constexpr size_t P2P_SLOT_BYTES = (size_t) AR_MAX_ELEMS * 2;
    static constexpr int AR_F32_THRESHOLD = 16384; // <= 2*N (64 KiB): direct FP32 avoids 2 GPU conv kernels
    uint16_t* ar_in_f16_[NCARD]   = {};  // host-pinned [AR_MAX_ELEMS] per card
    uint16_t* ar_out_f16_         = nullptr;
    float*    ar_in_f32_[NCARD]   = {};  // host-pinned [AR_F32_THRESHOLD] per card
    float*    ar_out_f32_         = nullptr;
    float*    host_emb_           = nullptr;  // host-pinned [PREFILL_CHUNK * N]
    float*    host_logits_        = nullptr;  // host-pinned [VOCAB]
    float*    host_verify_logits_ = nullptr;  // host-pinned [MAX_VERIFY_B * VOCAB]
    int32_t*  host_pen_ids_       = nullptr;  // host-pinned [512] for GPU-side penalty application
    int32_t   verify_argmax_id_[MAX_VERIFY_B]{};

    // Per-card top-16 / argmax staging on host
    struct HostCand { float score; int32_t id; };
    // Small results, host-pinned: the kernels write them in place, without a copy behind them.
    struct HostOut {
        HostCand   argmax[MAX_VERIFY_B];
        HostCand   cands[MAX_VERIFY_B * SAMPLE_TOPK];
        HostCand   df_topk[DF_DRAFT_K * DF_SEL_TOPK];
        HostCand   df_merged[DF_DRAFT_K * DF_SEL_TOPK];     // card 0: of both cards (fallback non-P2P path)
        DraftTable draft;                                   // card 0
        uint32_t   err;                                     // an AllReduce has timed out
    };
    HostOut*  host_out_[NCARD]{};

    // Spin barrier of the two workers inside a job. abort() releases both.
    struct Barrier {
        std::atomic<int>  arrived{0};
        std::atomic<int>  phase{0};
        std::atomic<bool> aborted{false};

        void rearm() {   // only while no worker is inside a job
            arrived.store(0, std::memory_order_relaxed);
            aborted.store(false, std::memory_order_release);
        }
        void abort() { aborted.store(true, std::memory_order_release); }
        void wait(int n);   // throws when the other worker gave up
    };
    Barrier ar_bar_;

    // Job hand-over: the caller raises job_seq_, each worker counts itself into job_done_. Both sides spin for a moment (the
    // gaps between decode steps are microseconds) and then sleep, so an idle server uses no CPU.
    std::mutex              job_mtx_;
    std::condition_variable job_cv_;
    std::condition_variable done_cv_;
    std::atomic<uint64_t>   job_seq_{0};
    std::atomic<int>        job_done_{0};
    std::thread workers_[NCARD];
    std::exception_ptr worker_err_;   // the first worker error of the job (job_mtx_)

    // Current job parameters
    JobKind job_kind_       = JobKind::None;
    int     job_B_          = 0;
    int     job_pos0_       = 0;
    bool    job_logits_     = false;
    bool    job_all_logits_ = false;
    Logits  job_need_       = Logits::Best;
    bool    job_taps_       = false;
    bool    job_raw_emb_    = false;   // host_emb_ holds Q8_0 rows
    bool    job_move_       = false;   // the rows on the way to commit_row_ do not lie side by side
    int     commit_row_     = 0;
    VerifyPlan plan_;               // the last verify pass
    bool    job_branched_   = false;   // the pass is a tree: rows stand where plan_.at says and see plan_.path
    bool    job_pen_gpu_    = false;   // apply penalties on GPU inside TargetForward
    int     job_pen_len_    = 0;
    SampleParams job_pen_sp_;
    bool    verify_pen_gpu_ = false;   // the last verify pass already applied penalties on GPU
    int32_t job_anchor_     = 0;
    Draw    job_draw_;

    void cleanup() noexcept;
    void worker_loop(int c);
    void dispatch_job(JobKind kind);
    void check_peer_err() const;
    void recover();
    void require_finite(int rows);
    enum class KvPart { Swa, Full, Draft };
    template <class F> void each_kv_array(int c, KvPart part, F&& f) const;
    void copy_kv(KvPart part, int row, int rows, const KvSpan& host, bool to_host);
    KvSpan save_kv(KvPart part, int first, int end);
    size_t kv_bytes(KvPart part, int rows) const;
    void save_checkpoints(int new_base);
    void park_live();
    int  resume_prompt(const std::vector<int>& tokens, int limit);
    void make_swa_room(int rows);
    void make_draft_room(int rows);
    void allreduce(int c, float* d_buf, int n_elems);
    void allreduce_on(int c, cudaStream_t stream, float* d_buf, int n_elems, bool half = false);
    void host_allreduce(int c, float* d_buf, int n_elems);
    void finish_job(int c);
    void load_embeddings(const int32_t* tokens, int rows, const std::vector<ImageRows>& images = {});
    struct Proj { const GlMatrix* m; float* out; };
    void project(int c, const float* x, int rows, bool same_x, std::initializer_list<Proj> ps);
    void* peer_slot(int c, const GlMatrix& m) const;
    bool attend_block(int c, const __half* ck, const __half* cv, int pos0, int T, int kv_len, int n_head, int n_kv, int sw_win,
                      bool causal, const float* gate, const kernels::RowMap& map);
    bool attend_block_q8(int c, const int8_t* ck, const __half* cks, const int8_t* cv, const __half* cvs,
                         int pos0, int T, int kv_len, int n_head, int n_kv, bool causal, const float* gate, const kernels::RowMap& map);
    template <typename Layer> bool can_fuse_ffn(const Layer& l) const;
    template <typename Layer> void prefetch_ffn(int c, const Layer& l, bool wide);
    template <typename Layer> void fused_ffn(int c, const Layer& l, int n, int n_ff, int rows, float* out, void* peer = nullptr);
    void project_f16(int c, const __half* x, int ldx, int rows, std::initializer_list<Proj> ps, void* peer = nullptr, bool half_out = false);
    const __half* unpacked(int c, const GlMatrix& m);
    const __half* unpack_to(int c, int slot, const GlMatrix& m, cudaStream_t stream);
    const __half* unpacked_set(int c, std::initializer_list<Proj> ps);
    void forget_unpacked(int c);
    void prefetch_weights(int c, int slot, std::initializer_list<const GlMatrix*> ms);
    void use_weights(int c, int slot);
    void release_weights(int c);
    void tile_weights(int c);
    void dense_project(int c, const GlMatrix& m, const __half* x, int ldx, float* out, int rows);
    void attend(int c, const __half* ck, const __half* cv, int pos0, int T, int kv_len,
                int n_head, int n_kv, int sw_win, bool causal, const kernels::RowMap& map);
    void attend_q8(int c, const int8_t* ck, const __half* cks, const int8_t* cv, const __half* cvs,
                   int pos0, int T, int kv_len, int n_head, int n_kv, bool causal, const kernels::RowMap& map);
    void run_target_forward(int c);
    void run_draft_ingest_taps(int c);
    void run_draft_propose(int c);
};

}  // namespace fnx::gl
