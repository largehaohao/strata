// Dual-GPU execution engine for NemoChonk-Nano-95B-A7B MXFP4_MOE.
// Supports GPU-to-GPU fine-grained P2P push AllReduce (HIP when probed clean) with page-locked host fallback.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "nc_config.hpp"
#include "nc_model.hpp"

namespace fnx::nc {

struct SampleParams {
    float temperature       = 1.0f;
    float top_p             = 1.0f;
    float min_p             = 0.005f;
    int   top_k             = 0;
    float repeat_penalty    = 1.0f;
    float presence_penalty  = 0.0f;
    float frequency_penalty = 0.0f;
    int   repeat_last_n     = 64;
    uint64_t seed           = 0;
};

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

class NcEngine {
public:
    NcEngine(NcModel& model, int max_ctx);
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    // Reset KV + GDP recurrent state (new conversation)
    void reset();

    // Forward a batch of B tokens (1 <= B <= PREFILL_MAX_B) starting at current position `pos_`.
    // Returns pointer to VOCAB logits for the last token if compute_logits_last==true.
    const float* forward_batch(const int* token_ids, int B, bool compute_logits_last);

    // Forward a single token at current position `pos_`. Returns pointer to VOCAB logits if compute_logits==true.
    const float* forward_one(int token_id, bool compute_logits);

    // Evaluate a prompt (with prefix reuse if matching previous history, using batched prefill).
    // Returns number of reused tokens; calls on_progress(done, total) periodically.
    // Stops early if cancel_flag becomes true.
    int eval_prompt(const std::vector<int>& tokens,
                    const std::atomic<bool>& cancel_flag,
                    const std::function<void(int, int)>& on_progress,
                    int* out_processed = nullptr);

    // Sample next token from the latest logits buffer
    int sample(const SampleParams& sp, const std::vector<int>& history, std::mt19937_64& rng) const;

    int pos() const { return pos_; }
    int max_ctx() const { return max_ctx_; }
    const std::vector<int>& history() const { return history_; }

    std::vector<VramCardInfo> vram_info() const;

    struct CardState;

private:
    NcModel& model_;
    int max_ctx_       = 0;
    int pos_           = 0;
    int prefill_chunk_ = 64;
    bool dirty_state_  = false;
    std::vector<int> history_;
    mutable std::vector<float> sample_buf_;

    std::unique_ptr<CardState> cs_[NCARD];

    // Host-pinned AllReduce staging (max PREFILL_MAX_B * (N + MOE_LATENT) floats per card)
    static constexpr int AR_MAX = PREFILL_MAX_B * (N + MOE_LATENT);
    static constexpr int P2P_AR_BLKS = 96;
    bool    peer_on_      = false;
    float*  ar_in_[NCARD] = {};       // host-pinned fallback staging
    float*  ar_out_       = nullptr;  // host-pinned reduced sum
    float*  host_logits_  = nullptr;  // [VOCAB] gathered logits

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
            while (phase.load(std::memory_order_acquire) == p) {
                if (aborted.load(std::memory_order_acquire)) return false;
            }
            return !aborted.load(std::memory_order_acquire);
        }
    };

    enum class Cmd { Idle, Forward, Reset, Quit };
    std::atomic<Cmd> cmd_{Cmd::Idle};
    std::atomic<int> cmd_seq_{0};
    std::atomic<int> done_count_{0};
    std::mutex cmd_mu_;
    std::condition_variable cmd_cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    int32_t cur_tokens_[PREFILL_MAX_B] = {};
    int     cur_batch_       = 0;
    int     cur_pos_         = 0;
    bool    cur_need_logits_ = false;
    std::mutex worker_err_mu_;
    std::exception_ptr worker_err_;

    Barrier bar_;
    std::thread workers_[NCARD];

    void worker_loop(int c);
    void dispatch_cmd(Cmd c);
    void run_forward_card(int c, const int32_t* tokens, int B, int pos0, bool need_logits);
    void run_forward_decode_body(int c, bool long_ctx, bool need_logits);
    void allreduce_card(int c, float* d_buf, int count, int call_id);
    void allreduce_hc_write_card(int c, const HcMix9& mix, const HcVec3& hw, int B, int upd_stride, int call_id);
};

}  // namespace fnx::nc
