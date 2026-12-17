// The engine's per-card buffers (engine.cu, prefill.cu).
#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <map>
#include <vector>

#include "kernels.hpp"
#include "draft_sample_packet.hpp"
#include "model.hpp"
#include "owned.hpp"

namespace fnx {

struct VerifyPenaltyInput;

// a lane's state on one card: its page table, recurrent states and histories, QSA raw-key rings; the engine's
// current-lane pointers in CardBuf are a copy of the lane's (Engine::use_lane)
struct LaneDev {
    int* pt = nullptr;
    std::vector<float*> S, chist;
    float* ple_hist = nullptr;
    std::vector<uint16_t*> ring;      // per layer (attention layers only)
    uint16_t* mtp_ring = nullptr;
    int* ctl = nullptr;               // [2]: the lane's position and tag in a batched window
    int* mrope_buf = nullptr;         // the lane's rotary table ([max_ctx][3]), made at its first image
    int* mrope = nullptr;             // mrope_buf while its sequence holds an image, else null (rotary position = cell)
};

struct CardBuf {
    int dev;
    cudaStream_t st;
    cudaStream_t st2;                 // the shared expert, beside the routed ones
    cudaEvent_t fork, join;
    float *R, *mixed, *bo_a, *bo_f, *inj_a, *inj_f, *hcs;
    void* xq;   // q8_1 rows
    float *qkvz, *ab;
    float* gdn_scratch;
    float *qg, *k, *v, *att;
    float* att_part;                  // the attention splits' partials
    float *logits, *topw;
    int *topi, *njobs;
    Job *jobs_gu, *jobs_dn, *dense[MAXT + 1];
    ExpertCache static_cache;         // decode-only tables; prefill keeps the model's immutable placement
    char* moe_stage = nullptr;
    const char** moe_stage_ep = nullptr;
    unsigned char* moe_stage_hot = nullptr;
    float *gu, *part;
    float* sh_gu;                     // the shared expert: [T][gate | up]
    void* sh_hq;                      // its h as q8_1
    unsigned* moe_ring_cnt = nullptr; // per-tile completion counters for fused moe_down+ring push
    float *ple_emb, *ple_key, *ple_val;
    float* head_logits;
    VerifyPenaltyInput* tk_penalties = nullptr;   // top_tokens()
    VerifySamplePacket* tk_packet = nullptr;
    float* best_v;
    int* best_i;
    unsigned long long* am_keys;      // argmax's per-row keys
    VHeadBp* vhead_bp = nullptr;      // opt-in FNX_LM_HEAD_BITPLANE exact 2-stage bit-plane head
    // state
    std::vector<float*> S, chist;
    std::vector<uint16_t*> kc, vc;   // f16: each attention layer's K and V in the paged pool (its offsets in a page)
    uint16_t* pool = nullptr;        // the paged K/V pool (kernels.hpp): n_pages pages of KVP_PAGE halves
    int n_pages = 0;
    int* pt = nullptr;               // the page table (device)
    KvPages pg;
    // QSA per attention layer (and the draft layer's): the raw-key ring and the pooled keys (f16); shared scratch
    std::vector<uint16_t*> qsa_ring, qsa_pooled;
    uint16_t *mtp_qsa_ring = nullptr, *mtp_qsa_pooled = nullptr;
    float *qsa_y, *qsa_q, *qsa_scores;
    int *qsa_cells, *qsa_ncells;
    int *l39_qsa_cells = nullptr, *l39_qsa_ncells = nullptr, *l39_src_row = nullptr;
    float* ple_hist;
    // what commit() cuts a window back to: the state after each row, each kept count's histories
    std::vector<float*> snap, hsnap;
    std::vector<float*> gdn_updates;
    std::vector<float*> tree_snap, tree_hsnap;   // lazy tree verify buffers (FNX_TREE_VERIFY=1)
    float* tree_ple_hsnap = nullptr;
    std::vector<float*> tree_k, tree_v, tree_qsa_y;
    int* tree_ctl = nullptr;
    const int** tree_pos_ptrs = nullptr;
    GdnReplayJob* gdn_replay_jobs = nullptr;
    int gdn_replay_layers = 0;
    // every recurrent layer's snap in one block: between a commit and the next verify nothing reads it, so the prompt
    // path borrows it for scratch
    float* snap_block = nullptr;
    size_t snap_block_bytes = 0;
    float* ple_hsnap;
    Ring ring;
    AttRing att_ring;   // the attention partials' merge
    int* ctl;                         // [0] window position, [1] ring tag (as unsigned)
    int* mrope = nullptr;             // the current lane's rotary table (its LaneDev::mrope)
    cudaEvent_t ev0, ev1;
    char* stage[2] = {nullptr, nullptr};   // a parked state's copies pass through these page-locked halves (engine.cu)
    cudaEvent_t stage_ev[2] = {nullptr, nullptr};
    std::vector<LaneDev> lanes;
    // window graphs, one per size, updated in place when a window of that size runs for other lanes (graph memory is
    // ~8-14 MB each a card: one per lane or per set of lanes does not fit beside 262k of K/V)
    struct GraphSlot {
        cudaGraphExec_t exec = nullptr;
        std::vector<int> key;   // the lane(s) it was captured for
    };
    std::vector<GraphSlot> win_graphs = std::vector<GraphSlot>(MAXT + 1), mtp_graphs = std::vector<GraphSlot>(MAXT + 1),
                           batch_graphs = std::vector<GraphSlot>(MAXT + 1);
    // Captured only when lookup-first needs K/V catch-up. Keep these separate so a lookup miss can reuse the full head graph.
    std::vector<GraphSlot> win_external_graphs = std::vector<GraphSlot>(MAXT + 1);
    std::vector<GraphSlot> win_sample_nopen_graphs = std::vector<GraphSlot>(MAXT + 1);
    std::vector<GraphSlot> win_prefill_graphs = std::vector<GraphSlot>(MAXT + 1);
    std::vector<GraphSlot> mtp_sample_graphs = std::vector<GraphSlot>(MAXT + 1);
    std::vector<GraphSlot> mtp_sample_nopen_graphs = std::vector<GraphSlot>(MAXT + 1);
    std::vector<GraphSlot> mtp_fast_graphs = std::vector<GraphSlot>(MAXT + 1);
    std::vector<GraphSlot> mtp_catchup_graphs = std::vector<GraphSlot>(MAXT + 1);
    // FNX_PRECAP: batched-window graphs that were not evicted by a window of another layout. batch_graphs[T] stays the graph the next
    // window of T rows launches (and the tables enqueue_rows reads); a layout change puts the slot's graph and its tables here, and a
    // window of a layout held here swaps it back. Entries are the same on every card (same index = same layout)
    struct GraphEntry {
        cudaGraphExec_t exec = nullptr;
        std::vector<int> key;
        const int** lane_rows = nullptr;
        uint16_t** lane_qsa_rings = nullptr;
        float** lane_gdn = nullptr;
        const int** seg_ctl = nullptr;
        int* seg_row0 = nullptr;
        unsigned long used = 0;   // the engine's tick of its last use
    };
    struct MtpGraphEntry {
        cudaGraphExec_t exec = nullptr;
        std::vector<int> key;
        const int** mtp_lane_rows = nullptr;
        uint16_t** mtp_lane_qsa_rings = nullptr;
        unsigned long used = 0;
    };
    // FNX_CAPTURE_AFTER: the tables of a window run without a graph (verify_rows' eager windows); they stand in for the slot's while it runs
    struct EagerTab {
        const int** lane_rows = nullptr;
        uint16_t** lane_qsa_rings = nullptr;
        float** lane_gdn = nullptr;
        const int** seg_ctl = nullptr;
        int* seg_row0 = nullptr;
    } eager_tab;
    std::vector<std::vector<GraphEntry>> batch_cache = std::vector<std::vector<GraphEntry>>(MAXT + 1);
    std::vector<unsigned long> batch_slot_used = std::vector<unsigned long>(MAXT + 1, 0);
    std::vector<GraphSlot> mtp_lane_graphs = std::vector<GraphSlot>(MAXT + 1);
    std::vector<std::vector<MtpGraphEntry>> mtp_lane_cache = std::vector<std::vector<MtpGraphEntry>>(MAXT + 1);
    std::vector<unsigned long> mtp_lane_slot_used = std::vector<unsigned long>(MAXT + 1, 0);
    std::vector<const int**> mtp_lane_rows_slots = std::vector<const int**>(MAXT + 1, nullptr);
    std::vector<uint16_t**> mtp_lane_qsa_rings_slots = std::vector<uint16_t**>(MAXT + 1, nullptr);
    // batch_graphs[T]'s lane rows (LaneRows): [MAXT] each row's lane's ctl, then [MAXT] its page table; written when
    // the graph is captured, read by it
    std::vector<const int**> lane_rows = std::vector<const int**>(MAXT + 1, nullptr);
    std::vector<uint16_t**> lane_qsa_rings = std::vector<uint16_t**>(MAXT + 1, nullptr);
    // and its rows' recurrent state then conv history per layer (GdnLanes): [NL][MAXT] S, then [NL][MAXT] hist
    std::vector<float**> lane_gdn = std::vector<float**>(MAXT + 1, nullptr);
    // a verify_rows() graph's (in batch_graphs[T], its key telling it from step()'s): lane_rows' positions point into
    // row_pos (each row's position, written every window), lane_gdn holds the lanes' (segments') pointers in segment
    // order, seg_ctl each segment's lane ctl, seg_row0 its first window row
    int* row_pos = nullptr;
    std::vector<const int**> seg_ctl = std::vector<const int**>(MAXT + 1, nullptr);
    std::vector<int*> seg_row0 = std::vector<int*>(MAXT + 1, nullptr);
    CopyJob* rows_commit_jobs = nullptr;   // commit_rows()'s copies
    // the draft layer: token embeddings in, its normed inputs, fc outputs, source rows, residual, K/V, head
    uint16_t *mtp_kc = nullptr, *mtp_vc = nullptr;   // f16
    float *mtp_emb = nullptr, *mtp_en, *mtp_e2, *mtp_src, *mtp_hn, *mtp_h2, *mtp_R, *mtp_logits, *mtp_bv;
    int *mtp_bi, *mtp_ctl;
    // the batched draft layer (Engine::draft_lanes): per lane [pos0, tag], per row its cell, and the rows' pointer table (the main window's lane_rows, for the draft rows)
    int *mtp_lctl = nullptr, *mtp_row_pos = nullptr;
    const int** mtp_lane_rows = nullptr;
    uint16_t** mtp_lane_qsa_rings = nullptr;
    // per lane of a batched draft window: the last row's penalties and (cands) its TOPK_N candidates
    int *mtp_pen_l = nullptr, *mtp_tk_i_l = nullptr;
    float *mtp_pen_par_l = nullptr, *mtp_tk_v_l = nullptr;
    unsigned* mtp_tk_err_l = nullptr;
    int* mtp_pen = nullptr;        // the last row's penalties (penalize_row's pen, this card's draft-vocabulary indexes)
    float* mtp_pen_par = nullptr;
    float* mtp_tk_v = nullptr;     // the last row's TOPK_N sampled draft candidates
    int* mtp_tk_i = nullptr;
    unsigned* mtp_tk_err = nullptr;
    DraftSamplePacket* mtp_sample_packet = nullptr;
    DraftSampleInput* mtp_sample_input = nullptr;
    CopyJob* commit_jobs = nullptr;   // commit()'s copies (copy_many)
    // recorded after each upload of commit()'s (commit_rows()'s) table from its one page-locked host copy: the next
    // commit waits on it before writing that copy again
    cudaEvent_t commit_ev = nullptr, rows_commit_ev = nullptr;
    unsigned* route_cnt = nullptr;   // FNX_ROUTE_COUNT, card 0: [decode | prompt][NL][NEXP] picks
    unsigned* route_trace = nullptr;              // FNX_ROUTE_TRACE=M, card 0, mapped host memory: decode's picks in order (M million)
    unsigned long long* route_trace_len = nullptr;
    unsigned long long route_trace_cap = 0;
    int* cache_list = nullptr;       // moe_cache's scratch (with an ExpertCache)
    // FNX_PREFETCH_PROBE=1, card 0: layer l + 1's router on layer l's FFN input, its top 10 per row (guess [NL][MAXT *
    // TOPK]) scored against layer l + 1's picks (cnt [7]: probe_counts)
    float* probe_logits = nullptr;
    int* probe_guess = nullptr;
    unsigned long long* probe_cnt = nullptr;
};

// what engine_common.cu reads of this model (engine_parts.hpp says what each is)
constexpr int ROW_W = D;   // the HC streams of N
constexpr int LANE_ROW_COLS = 2;
inline void lane_row_extra(const int**, int, const LaneDev&) {}
inline void card_lane(CardBuf& b, const LaneDev& L) {
    b.pt = L.pt;
    b.pg.pt = L.pt;
    b.S = L.S;
    b.chist = L.chist;
    b.ple_hist = L.ple_hist;
    for (int l = 0; l < NL; ++l)
        if (is_attn(l)) b.qsa_ring[l] = L.ring[l];
    b.mtp_qsa_ring = L.mtp_ring;
    b.mrope = L.mrope;
}
inline cudaError_t reset_hists(CardBuf& b) { return cudaMemsetAsync(b.ple_hist, 0, (size_t) 9 * D * 4, b.st); }
// the PLE history (lane L's, or the current lane's when L is null) from row `at`'s snapshot
constexpr int HIST_JOBS = 1;
inline int hist_jobs(CopyJob* jobs, const CardBuf& b, const LaneDev* L, size_t at) {
    jobs[0] = {L ? L->ple_hist : b.ple_hist, b.ple_hsnap + at * 9 * D, (size_t) 9 * D * 4};
    return 1;
}
inline const float* draft_src(const CardBuf& b, bool from_main) { return from_main ? b.R : b.mtp_R; }
constexpr bool MTP_HEAD_EVERY_ROW = true;
inline unsigned* err_word(CardBuf& b) { return b.ring.err; }
inline const char* window_error(unsigned err, bool draft) {
    if (err & 32u) return "the router has too few valid expert logits";
    if (err & 64u) return "invalid QSA exchange payload";
    if (err & 128u) return "QSA query exchange timed out";
    if (err & 256u) return "HC row exchange timed out";
    if (err & 512u) return "expert cache has no free slots for a window";
    if (err & 1u) return "a ring sum timed out";
    if (err & 2u) return "a ring sum met a NaN or inf (or, on the fp16 ring, a value past its range)";
    if (err & 4u) return "an hc read's grid barrier timed out";
    if (err & 16u) return draft ? "the draft layer's logits hold a NaN or inf" : "the head's logits hold a NaN or inf";
    if (err) return "an error bit no message names";
    return nullptr;
}
// mtp: the draft layer is attached (its K/V and QSA keys are part of the state); hist_half: the conv history half the
// next window reads
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool mtp, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages);

}  // namespace fnx
