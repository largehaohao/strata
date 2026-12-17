// The Engine (engine.hpp) for Qwen3.8-Flash-Next: its layers, its embeddings and its expert arena; what both models'
// engines share is engine_common.cu's (engine_parts.hpp).
#include <cstdlib>
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "ring_wait.cuh"
#include "qsa_query_split.hpp"
#include "hc_row_split.hpp"
#include "attn_head_split.hpp"
#include "peer_probe.hpp"
#include "prefill_scratch_plan.hpp"
#include "pf_pick.hpp"
#include "strata/core/tap_plan.hpp"

#include <cuda_runtime.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include "moe_stage.cuh"
#include "static_decode_cache.cuh"
#if !FNX_HIP
#include "cuda_sm86_opt.hpp"
#endif
#if FNX_HIP
#include "hip/peer.h"
#include "hip/rccl.h"
#endif

namespace fnx {

namespace {
bool q8s_fused_ab() {
    static const bool enabled = [] {
        const auto value = env_int("FNX_Q8S_FUSED_AB", 0);
        if (value != 0 && value != 1) throw std::runtime_error("FNX_Q8S_FUSED_AB: expected 0 or 1");
#if !FNX_HIP || FNX_NCARD != 2 || FNX_27B
        if (value) throw std::runtime_error("FNX_Q8S_FUSED_AB requires two-card HIP Flash-Next");
#endif
        if (value && env_int("FNX_Q8S_ROW_GROUP", 0) != 2)
            throw std::runtime_error("FNX_Q8S_FUSED_AB requires FNX_Q8S_ROW_GROUP=2");
        if (value) std::fprintf(stderr, "fnx: fused two-card Q8S and alpha/beta projections (8192 rows, two rows per warp)\n");
        return value != 0;
    }();
    return enabled;
}

bool moe_exp8_env() {
    static const bool on = [] {
        const long long v = env_int("FNX_MOE_EXP8", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_MOE_EXP8: expected 0 or 1");
        return v == 1;
    }();
    return on;
}

int mtp_qsa_sparse_max() {
    static const int v = [] {
        const long long n = env_int("FNX_MTP_QSA_SPARSE_MAX", 512);
        if (n < 32 || n > QSA_TOP_K) throw std::runtime_error("FNX_MTP_QSA_SPARSE_MAX: expected 32..QSA_TOP_K");
        return (int) n;
    }();
    return v;
}

int mtp_qsa_sparse_win() {
    static const int v = [] {
        const long long n = env_int("FNX_MTP_QSA_SPARSE_WIN", 128);
        if (n < 16 || n > 512) throw std::runtime_error("FNX_MTP_QSA_SPARSE_WIN: expected 16..512");
        return (int) n;
    }();
    return v;
}
} // namespace

bool mtp_qsa_sparse_enabled() {
    static const bool on = [] {
        const long long v = env_int("FNX_MTP_QSA_SPARSE", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_MTP_QSA_SPARSE: expected 0 or 1");
        return v == 1;
    }();
    return on;
}

bool df2_sparse_kv_enabled() {
    static const bool on = [] {
        const long long v = env_int("FNX_DF2_SPARSE_KV", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_DF2_SPARSE_KV: expected 0 or 1");
        return v == 1;
    }();
    return on;
}


Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) {
#if !FNX_HIP
    (void) sm86_apply_lazy_module_loading();
#endif
    struct Construction {
        std::vector<CardBuf*>& cards;
        size_t mark;
        bool complete = false;
        ~Construction() {
            if (complete) return;
            // One card may still be filling its arena when allocation on the next card fails.
            for (CardBuf* card : cards)
                if (cudaSetDevice(card->dev) == cudaSuccess) (void)cudaDeviceSynchronize();
            release_owned_from(mark);
            for (CardBuf* card : cards) delete card;
        }
    } construction{cb_, owned_mark()};
    attn_head_check_runtime(lanes, batch_drafts() != BatchDrafts::off);
    (void) q8s_fused_ab();
    validate_topk_config();
    // the 27B build's settings: this Flash-Next engine has none of what they set, so one given is a mistake, not a
    // run of the default
    for (const char* k : {"FNX_PF_SKIP", "FNX_PF_SKIP_CONFIRM", "FNX_PF_SCORE_MIB", "FNX_PF_WINDOWS", "FNX_PF_SCORES",
                          "FNX_KV_PAGES", "FNX_KV_RESERVE_MIB"})
        if (std::getenv(k)) throw std::runtime_error(std::string(k) + " is the 27B's: Flash-Next has nothing it sets");
    // the rotary's scaling (choose_rope, src/rope.hpp): the model's own YaRN, FNX_ROPE_SCALE / FNX_YARN_ORIG_CTX, or
    // both when they agree; set once here, before any graph capture. Positions past what the rotary covers have angles
    // the model never saw, so a context past that is refused here rather than served
    rope_.base = m_.rope_base;
    long long env_orig = 0;
    if (std::getenv("FNX_YARN_ORIG_CTX")) {
        env_orig = env_int("FNX_YARN_ORIG_CTX", 0);
        if (env_orig <= 0 || env_orig > INT32_MAX)
            throw std::runtime_error("FNX_YARN_ORIG_CTX: want a trained context length from 1 to " + std::to_string(INT32_MAX) + ", got " +
                                     std::to_string(env_orig));
    }
    const RopeChoice rc = choose_rope(m_.yarn_factor, m_.yarn_orig, m_.ctx_train, std::getenv("FNX_ROPE_SCALE") ? rope_scale() : -1.0, env_orig);
    if (max_ctx > rc.limit)
        throw std::runtime_error("context " + std::to_string(max_ctx) + " is past the " + std::to_string(rc.limit) + " the rotary covers (" +
                                 (rc.S ? "trained " + std::to_string(rc.orig) + " x YaRN " + std::to_string(rc.S)
                                       : "the model's trained length; FNX_ROPE_SCALE=S (--rope-scale S) covers trained x S") +
                                 ")");
    if (rc.S) {
        rope_ = yarn_rope(m_.rope_base, rc.orig, rc.S, NROT);
        std::fprintf(stderr, "fnx: rope scaling YaRN x%.4f%s: n_ctx_orig %lld, pairs %.0f..%.0f of %d blended, mscale %.4f\n", rc.S,
                     rc.from_model ? " (the model's own)" : "", rc.orig, rope_.c_low, rope_.c_high, NROT / 2, rope_.mscale);
        if (!rc.from_model && max_ctx <= m_.ctx_train)
            std::fprintf(stderr, "fnx: note: context %d is within the trained %d: the scaling changes every position's rotary "
                         "and no length needs it\n", max_ctx, m_.ctx_train);
    }
    attn_i8_set_default(m_.g.iq_experts());   // the int8 prompt attention: on for the IQ3_S-type files, off for the others
    gdn_tc_set_default(!m_.g.iq_experts());   // the tensor-core GDN scan: off for the IQ3_S-type files (NVIDIA builds only compile it in)
    const long long static_slots = env_int("FNX_STATIC_CACHE_SLOTS", 0);
    if (static_slots && (static_slots < MAXT * TOPK || static_slots > 4096 || static_slots % 32))
        throw std::runtime_error("FNX_STATIC_CACHE_SLOTS: 0 or a multiple of 32 from 160 to 4096");
    if (static_slots && (env_int("FNX_STATIC_EXPERTS", 0) != 1 || m.resident.size() != NL || lanes != 1))
        throw std::runtime_error("FNX_STATIC_CACHE_SLOTS requires static experts and one lane");
    const long long static_groups = env_int("FNX_STATIC_CACHE_GROUPS", 1);
    if ((static_groups != 1 && static_groups != 2) || (static_groups == 2 && !static_slots))
        throw std::runtime_error("FNX_STATIC_CACHE_GROUPS: 1 or 2, grouping needs a static cache");
    const long long fused_dn = env_int("FNX_STATIC_CACHE_FUSED_DN", 0);
    const bool iq_reuse_16 = env_int("FNX_IQ_REUSE", 0) == 1 && env_int("FNX_IQ_GROUP", 32) == 16;
    const bool exp8_on = moe_exp8_env();
    if (fused_dn < 0 || fused_dn > 256 || (fused_dn && (!static_slots || (!iq_reuse_16 && !exp8_on))))
        throw std::runtime_error("FNX_STATIC_CACHE_FUSED_DN: 0..256 blocks, needs static cache and IQ reuse group 16 or FNX_MOE_EXP8=1");
    const long long fused_gu = env_int("FNX_STATIC_CACHE_FUSED_GU", 0);
    if (fused_gu != 0 && fused_gu != 1)
        throw std::runtime_error("FNX_STATIC_CACHE_FUSED_GU: expected 0 or 1");
    if (fused_gu && (!fused_dn || env_flag("FNX_MOE_STAGE")))
        throw std::runtime_error("FNX_STATIC_CACHE_FUSED_GU requires fused down copy and FNX_MOE_STAGE=0");
#if !(FNX_HIP && FNX_NCARD == 2 && !FNX_27B)
    if (fused_gu) throw std::runtime_error("FNX_STATIC_CACHE_FUSED_GU requires the two-card Flash-Next HIP build");
#endif
    const long long replay = env_int("FNX_GDN_REPLAY", 0);
    if (replay != 0 && replay != 1) throw std::runtime_error("FNX_GDN_REPLAY: expected 0 or 1");
    if (!replay && env_flag("FNX_GDN_EIGHT_PARTS"))
        throw std::runtime_error("FNX_GDN_EIGHT_PARTS requires FNX_GDN_REPLAY and applies to windows of at least 6 rows");
    if (replay) {
#if FNX_HIP && !FNX_27B
        if (lanes != 1 || batch_drafts() != BatchDrafts::off)
            throw std::runtime_error("FNX_GDN_REPLAY requires one lane and FNX_BATCH_DRAFTS=0");
        for (const CardW& card : m.cards) {
            hipDeviceProp_t prop{};
            ck(hipGetDeviceProperties(&prop, card.dev), "GDN replay device");
            if (std::string(prop.gcnArchName).rfind("gfx1100", 0) != 0)
                throw std::runtime_error("FNX_GDN_REPLAY is validated only on gfx1100");
        }
        gdn_replay_ = true;
#else
        throw std::runtime_error("FNX_GDN_REPLAY requires the Flash-Next HIP build");
#endif
    }
    hc1_rows();   // FNX_HC1 checked now, not at the first hc read (inside a graph capture)
    const int extra_pages = (std::max(lanes, 1) - 1) * lane_block_pages();
    // the paged K/V pool: pages for the whole context (one more for the block a position past the last one needs)
    // and the extra lanes' blocks. Int8 rows: the context's pages as many as fit in their f16 bytes (the smallest ratio
    // of the cards': every card has the same pages)
    const long long context_only = env_int("FNX_KV_CONTEXT_ONLY", 0);
    if (context_only != 0 && context_only != 1)
        throw std::runtime_error("FNX_KV_CONTEXT_ONLY: expected 0 or 1");
    if (context_only && m.arena)
        throw std::runtime_error("FNX_KV_CONTEXT_ONLY requires a plain K/V pool");
    int ctx_pages = max_ctx / KVP_POS + 2;
    if (kv_q8() && !context_only) {
        double ratio = 1e9;
        for (int cc = 0; cc < NCARD; ++cc) ratio = std::min(ratio, (double) kvp_page(cc, false) / kvp_page(cc, true));
        ctx_pages = (int) (ctx_pages * ratio);
    }
    if (context_only && kv_q8())
        std::fprintf(stderr, "fnx: int8 K/V: %d context pages (%d positions) for requested context %d; spare capacity expansion disabled\n",
                     ctx_pages, ctx_pages * KVP_POS, max_ctx);
    int n_pages = ctx_pages + extra_pages;
    // prompt-path memory per card in MiB, measured (FNX_PF_TIMING "prefill buffers on card", the same for both models on 2 cards), and what must stay free beside the K/V pool: the decode buffers,
    // graphs and cuBLAS workspaces (UD-Q4_K_XL on 2 x 48 GB: 6.5 GB are free after the weights; 8192 x 2 fits but leaves 0.8 GB, 4096 x 4 leaves 2.3 GB)
    constexpr size_t PF_MARGIN_MIB = 2000;
    // the prompt path's chunk and pass. NVIDIA default 8192 rows and 4 chunks a pass (owner 11-03); a card whose free VRAM after the weights cannot hold that beside the K/V pool and
    // the rest (UD-Q4_K_XL on 2 x 48 GB keeps ~12 GB) gets the largest of 8192 x 4, 8192 x 2, 4096 x 4, 4096 x 2 that fits. FNX_PF_ROWS / FNX_PF_PASS set by hand are used as given.
    {
        long long rows = 4096;
        pf_pass_pick_ = 0;
#if !FNX_HIP
        rows = 8192;
        if (!std::getenv("FNX_PF_ROWS") && !std::getenv("FNX_PF_PASS")) {
            size_t free_min = SIZE_MAX, kv_max = 0, arena_max = 0;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                // #5496: FNX_ARENA's pool is allocated after this pick (arena_fill); without the arena nothing is taken off (pf_pick.hpp)
                const size_t arena_c = pf_arena_unallocated(m.cards[c].ec, m.arena);
                free_min = std::min(free_min, pf_free_after_arena(fr, arena_c));
                arena_max = std::max(arena_max, arena_c);
                const size_t card_kv = (size_t) n_pages * kvp_page(c) * sizeof(uint16_t);
                kv_max = std::max(kv_max, card_kv);
            }
            const size_t margin = kv_max + (PF_MARGIN_MIB << 20);
            const PfPick pick = pf_pick(free_min, margin);
            rows = pick.rows;
            pf_pass_pick_ = pick.pass;
            if ((pick.rows != 8192 || pick.pass != 4) && arena_max == 0)
                std::fprintf(stderr, "fnx: prompt path: %d rows, %d chunks a pass (the cards hold %zu MiB free after the weights, the K/V pool %zu MiB)\n", pick.rows, pick.pass,
                             free_min >> 20, kv_max >> 20);
            else if (pick.rows != 8192 || pick.pass != 4)
                std::fprintf(stderr, "fnx: prompt path: %d rows, %d chunks a pass (the cards hold %zu MiB free after the weights and the arena's slots, the K/V pool %zu MiB, the arena's slots up to %zu MiB)\n",
                             pick.rows, pick.pass, free_min >> 20, kv_max >> 20, arena_max >> 20);
        }
#endif
        const long long pf_rows = env_int("FNX_PF_ROWS", rows);
        if (pf_rows < MAXT || pf_rows > 8192 || pf_rows % MAXT)
            throw std::runtime_error("FNX_PF_ROWS: a multiple of " + std::to_string(MAXT) + " from " + std::to_string(MAXT) + " to 8192, got " + std::to_string(pf_rows));
        pf_c_ = (int) pf_rows;
    }
    pf_jobs_ = pf_c_ * TOPK / PF_JOB + NEXP;   // jobs of up to PF_JOB pairs per expert, at most
    set_prompt_rows(pf_c_);
    const long long static_arena = env_int("FNX_STATIC_CACHE_ARENA", 0);
    if (static_arena != 0 && static_arena != 1)
        throw std::runtime_error("FNX_STATIC_CACHE_ARENA: expected 0 or 1");
    if (static_arena) {
#if FNX_HIP && FNX_NCARD == 2 && !FNX_27B
        if (!static_slots || lanes != 1 || m.arena)
            throw std::runtime_error("FNX_STATIC_CACHE_ARENA requires a static decode cache, one lane and FNX_ARENA=0");
        const long long base = env_int("FNX_STATIC_CACHE_ARENA_BASE_PAGES", std::min(n_pages, 16));
        if (base < 1 || base > n_pages)
            throw std::runtime_error("FNX_STATIC_CACHE_ARENA_BASE_PAGES: outside the K/V page capacity");
        static_arena_ = true;
        arena_base_ = arena_w_ = (int) base;
        arena_cap_ = n_pages;
#else
        throw std::runtime_error("FNX_STATIC_CACHE_ARENA requires the two-card Flash-Next HIP build");
#endif
    }
    // FNX_PEER (AMD only; hip/peer_policy.hpp has the rules: 0 host exchange, 1 try the peer push, unset the build's default): every directed pair is probed at start
    // (kernel stores into the peer, a full read-back compare on both sides, a flag round trip); any failure leaves the host exchange for the whole run with one line.
    // FNX_PEER_PARTS: 1 the window sums, 2 the attention merge, 3 both (the default)
    bool peer_on = false;
    int peer_parts = 0;
#if FNX_HIP
    {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(m.cards[c].dev);
        const PeerDecision pd = peer_decide(std::getenv("FNX_PEER"), PEER_DEFAULT_ON, [&](std::string& why) { return peer_enable_and_probe(devs, why); });
        if (!pd.line.empty()) std::fprintf(stderr, "fnx: %s\n", pd.line.c_str());
        peer_on = pd.use;
        peer_parts = (int) env_int("FNX_PEER_PARTS", 3);
        if (peer_on) std::fprintf(stderr, "fnx: peer push: %s%s pushed into the peers' memory\n", peer_parts & 1 ? "the window sums " : "", peer_parts & 2 ? "and the attention merge" : "");
        {   // RCCL for the prompt sums: constant RCCL_DEFAULT_ON (off until the screens say otherwise), FNX_PF_RCCL=0/1 overrides
            const RcclDecision rd = rccl_decide(std::getenv("FNX_PF_RCCL"), peer_on, RCCL_DEFAULT_ON, [&](std::string& why) {
                std::shared_ptr<RcclState> st;
                if (!rccl_open(devs, st, why)) return false;
                rccl_ = st;
                return true;
            });
            if (!rd.line.empty()) std::fprintf(stderr, "fnx: %s\n", rd.line.c_str());
            rccl_on_ = rd.use;
        }
        // the prompt chunk sums through the peers' device memory (needs the peer push; RCCL, when it is in use, does the sums instead): FNX_PF_PEER=0 keeps the host exchange
        pf_peer_ = peer_on && !rccl_on_ && env_int("FNX_PF_PEER", 1) != 0;
        if (pf_peer_) std::fprintf(stderr, "fnx: peer push: the prompt chunk sums are pushed into the peers' device memory\n");
    }
    auto pxalloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained) != hipSuccess) throw std::runtime_error("FNX_PEER: fine-grained device allocation of " + std::to_string(bytes >> 10) + " KiB failed");
        ck(FNX_ZERO_DEV(p, bytes), "peer mailbox clear");
        own_dev(p);
        return p;
    };
#endif
    cb_.reserve(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[c];
        CardBuf* b = new CardBuf();
        cb_.push_back(b);
        b->dev = w.dev;
        ck(cudaSetDevice(w.dev), "cudaSetDevice");
#if !FNX_HIP
        (void) sm86_sync_cublas_warmup(w.dev);
#endif
        // Streams are also used by the probed peer-push exchange when enabled.
        ck(cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking), "stream");
        own_stream(b->st);
        ck(cudaStreamCreateWithFlags(&b->st2, cudaStreamNonBlocking), "stream");
        own_stream(b->st2);
        ck(cudaEventCreateWithFlags(&b->fork, cudaEventDisableTiming), "event");
        own_event(b->fork);
        ck(cudaEventCreateWithFlags(&b->join, cudaEventDisableTiming), "event");
        own_event(b->join);
        ck(cudaEventCreate(&b->ev0), "event");
        own_event(b->ev0);
        ck(cudaEventCreate(&b->ev1), "event");
        own_event(b->ev1);
        const int P = MAXT * TOPK, ffs = w.ff1 - w.ff0;
        b->R = dalloc<float>((size_t) MAXT * D);
        b->mixed = dalloc<float>((size_t) MAXT * N);
        b->bo_a = dalloc<float>((size_t) MAXT * N);
        b->bo_f = dalloc<float>((size_t) MAXT * N);
        b->inj_a = dalloc<float>(MAXT * HC);
        b->inj_f = dalloc<float>(MAXT * HC);
        b->hcs = dalloc<float>(hc_scratch_floats(MAXT));
        if (const int g = hc_prepare(b->hcs); g < hc_blocks())
            std::fprintf(stderr, "fnx: card %d: %d SMs: the hc read runs its %d blocks of work on %d\n", c, g, hc_blocks(), g);
        if (std::getenv("FNX_HC_BAR_WRAP")) {
            const long long n = env_int("FNX_HC_BAR_WRAP", 0);
            if (n <= 0 || n > 0xffffffffLL) throw std::runtime_error("FNX_HC_BAR_WRAP: want a barrier count > 0, got " + std::to_string(n));
            hc_preset_barrier(b->hcs, (unsigned) n);
        }
        b->xq = dalloc<uint8_t>((size_t) P * q8_1_bytes(N));
        b->qkvz = dalloc<float>((size_t) MAXT * (w.conv_ch() + w.nv() * HS));
        b->ab = dalloc<float>((size_t) MAXT * 2 * w.nv());
        b->gdn_scratch = dalloc<float>(gdn_scratch_floats(w.nv()));
        b->qg = dalloc<float>((size_t) MAXT * NQH * 2 * HD);
        b->k = dalloc<float>((size_t) MAXT * NKVH * HD);
        b->v = dalloc<float>((size_t) MAXT * NKVH * HD);
        b->att = dalloc<float>((size_t) MAXT * w.nq * HD);
        b->att_part = dalloc<float>(attn_scratch_floats(w.nq));
        b->logits = dalloc<float>((size_t) MAXT * (NEXP + 1));
        b->topw = dalloc<float>(P);
        b->topi = dalloc<int>(P);
        b->njobs = dalloc<int>(2);
        b->jobs_gu = dalloc<Job>(P + 1);
        b->jobs_dn = dalloc<Job>(P + 1);
        if (env_flag("FNX_MOE_STAGE")) {
            if (env_flag("FNX_MOE_STAGE_COLD_ONLY")) {
                if (env_int("FNX_STATIC_EXPERTS", 0) != 1 || m.resident.size() != NL)
                    throw std::runtime_error("FNX_MOE_STAGE_COLD_ONLY requires static residency");
                b->moe_stage_hot = dalloc<unsigned char>(NL * NEXP);
                for (int l = 0; l < NL; ++l) {
                    if (m.resident[l].size() != NEXP) throw std::runtime_error("static residency shape");
                    ck(cudaMemcpy(b->moe_stage_hot + l * NEXP, m.resident[l].data(), NEXP, cudaMemcpyHostToDevice), "static hot mask");
                }
            }
            size_t largest = 0;
            for (const LayerW& layer : w.L)
                largest = std::max(largest, std::max(layer.gu_e_stride, layer.down_e_stride));
            for (const LayerW& layer : w.L)
                if (layer.gu_e_stride % sizeof(uint4) || layer.down_e_stride % sizeof(uint4))
                    throw std::runtime_error("FNX_MOE_STAGE: expert strides must be 16-byte aligned");
            b->moe_stage = dalloc<char>((size_t) P * largest);
            b->moe_stage_ep = dalloc<const char*>(NEXP);
            std::fprintf(stderr, "fnx: card %d: decode MoE staging %zu MiB\n", c, ((size_t) P * largest) >> 20);
        }
        for (int T = 1; T <= MAXT; ++T) {
            Job j{};
            j.w = 0;
            j.n = T;
            for (int t = 0; t < T; ++t) { j.y[t] = t; j.out[t] = t; }
            b->dense[T] = dalloc<Job>(1);
            ck(cudaMemcpy(b->dense[T], &j, sizeof j, cudaMemcpyHostToDevice), "dense job");
        }
        if (static_slots) {
            const size_t page = kvp_page(c) * sizeof(uint16_t);
            b->static_cache = static_decode_cache(m, w, (int) static_slots, (int) static_groups,
                static_arena_ ? (size_t) n_pages * page : 0, static_arena_ ? arena_slot_off(c) : 0);
        }
        if (fused_gu && b->static_cache.n_slots) b->static_cache.miss_bits = dalloc<unsigned>((NEXP + 31) / 32);
        if (w.ec.n_slots || b->static_cache.n_slots) b->cache_list = dalloc<int>(1 + P);
        b->gu = dalloc<float>((size_t) (P + MAXT) * 2 * ffs);
        b->part = dalloc<float>((size_t) (P + MAXT) * N);
        b->sh_gu = dalloc<float>((size_t) MAXT * 2 * ffs);
        b->sh_hq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(ffs));
        b->moe_ring_cnt = dalloc<unsigned>(64);
        ck(cudaMemset(b->moe_ring_cnt, 0, 64 * sizeof(unsigned)), "moe ring cnt zero");
        if (!std::getenv("FNX_NO_TWIN")) {
            // the split twins: xq's rows of n <= N columns sit at r q8_1_bytes(n), so r n < P N
            q8_twin(b->xq, (size_t) P * q8_1_bytes(N), dalloc<int8_t>((size_t) P * N), dalloc<float>((size_t) P * N / 32));
            q8_twin(b->sh_hq, (size_t) MAXT * q8_1_bytes(ffs), dalloc<int8_t>((size_t) MAXT * ffs), dalloc<float>((size_t) MAXT * ffs / 32));
            for (const void* q : {(const void*) b->xq, (const void*) b->sh_hq}) own([q] { q8_untwin(q); });
        }
        b->ple_emb = dalloc<float>((size_t) MAXT * N);
        b->ple_key = dalloc<float>((size_t) 3 * MAXT * D);   // key, then room for gated and normalized rows
        b->ple_val = dalloc<float>((size_t) MAXT * N);
        b->head_logits = dalloc<float>((size_t) MAXT * (w.v1 - w.v0));
        b->best_v = dalloc<float>(MAXT);
        b->best_i = dalloc<int>(MAXT);
        b->am_keys = dalloc<unsigned long long>(MAXT);
        if (env_flag("FNX_LM_HEAD_BITPLANE") && vhead_bp_supported(w.out.type, w.out.n_in, w.out.n_out)) {
            b->vhead_bp = vhead_bp_build(w.out);
            if (b->vhead_bp) own([dev = b->dev, p = b->vhead_bp] { cudaSetDevice(dev); vhead_bp_free(p); });
        }
        if (c == 0 && env_flag("FNX_PREFETCH_PROBE")) {
            b->probe_logits = dalloc<float>((size_t) MAXT * NEXP);
            b->probe_guess = dalloc<int>((size_t) NL * MAXT * TOPK);
            b->probe_cnt = dalloc<unsigned long long>(7);
        }
        if (c == 0 && env_flag("FNX_ROUTE_COUNT")) {
            b->route_cnt = dalloc<unsigned>((size_t) 2 * NL * NEXP);
            ck(cudaMemset(b->route_cnt, 0, (size_t) 2 * NL * NEXP * sizeof(unsigned)), "route counts");
        }
        if (const long long tr = env_int("FNX_ROUTE_TRACE", 0); c == 0 && tr > 0) {
            b->route_trace_cap = (unsigned long long) tr * 1000000ull;
            void* hp = nullptr;   // in mapped host memory: no VRAM for it
            ck(cudaHostAlloc(&hp, b->route_trace_cap * sizeof(unsigned), cudaHostAllocMapped), "route trace");
            own_pinned(hp);
            b->route_trace = (unsigned*) hp;
            b->route_trace_len = dalloc<unsigned long long>(1);
            ck(cudaMemset(b->route_trace_len, 0, sizeof(unsigned long long)), "route trace");
        }
        b->S.assign(NL, nullptr);
        b->chist.assign(NL, nullptr);
        b->snap.assign(NL, nullptr);
        b->hsnap.assign(NL, nullptr);
        b->gdn_updates.assign(NL, nullptr);
        b->kc.assign(NL, nullptr);
        b->vc.assign(NL, nullptr);
        b->qsa_ring.assign(NL, nullptr);
        b->qsa_pooled.assign(NL, nullptr);
        b->qsa_y = dalloc<float>((size_t) MAXT * qsa_rows());
        b->qsa_q = dalloc<float>((size_t) MAXT * 512);
        b->qsa_scores = dalloc<float>((size_t) MAXT * (max_ctx / 4));
        b->qsa_cells = dalloc<int>((size_t) attn_position_partitions() * MAXT * qsa_maxsel());
        b->qsa_ncells = dalloc<int>(attn_position_partitions() * MAXT);
        if (mtp_qsa_sparse_enabled() || df2_sparse_kv_enabled()) {
            b->l39_qsa_cells = dalloc<int>((size_t) attn_position_partitions() * MAXT * qsa_maxsel());
            b->l39_qsa_ncells = dalloc<int>(attn_position_partitions() * MAXT);
            b->l39_src_row = dalloc<int>(1);
        }
        const size_t snap_floats = (size_t) (gdn_replay_ ? 1 : MAXT - 1) * w.nv() * HS * HS;
        const size_t update_floats = gdn_replay_ ? (size_t) (MAXT - 2) * w.nv() * GDN_REPLAY_STRIDE : 0;
        int n_rec = 0;
        for (int l = 0; l < NL; ++l) n_rec += is_attn(l) ? 0 : 1;
        b->snap_block = dalloc<float>((snap_floats + update_floats) * n_rec);
        b->snap_block_bytes = (snap_floats + update_floats) * n_rec * sizeof(float);
        for (int l = 0, k = 0; l < NL; ++l) {
            if (is_attn(l)) {
                b->qsa_ring[l] = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);
            } else {
                b->S[l] = dalloc<float>((size_t) w.nv() * HS * HS);
                b->chist[l] = dalloc<float>((size_t) 2 * 3 * w.conv_ch());
                b->snap[l] = b->snap_block + snap_floats * k;
                if (gdn_replay_) b->gdn_updates[l] = b->snap_block + snap_floats * n_rec + update_floats * k;
                ++k;
                b->hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
            }
        }
        if (gdn_replay_) {
            std::vector<GdnReplayJob> jobs;
            for (int l = 0; l < NL; ++l)
                if (!is_attn(l)) jobs.push_back({b->S[l], b->snap[l], b->gdn_updates[l]});
            b->gdn_replay_layers = (int) jobs.size();
            b->gdn_replay_jobs = dalloc<GdnReplayJob>(jobs.size());
            ck(cudaMemcpy(b->gdn_replay_jobs, jobs.data(), jobs.size() * sizeof(GdnReplayJob), cudaMemcpyHostToDevice), "GDN replay jobs");
            std::fprintf(stderr, "fnx: card %d: GDN first-state/update log %zu MiB; prefill may need additional scratch\n",
                         c, b->snap_block_bytes >> 20);
        }
        b->ple_hist = dalloc<float>((size_t) 9 * D);
        b->ple_hsnap = dalloc<float>((size_t) MAXT * 9 * D);
        b->ctl = dalloc<int>(2);
        b->ring.card = c;
        // sized for fp32 words (two per pair); fp16 pairs use the first half of each slot row's room
        b->ring.in = hxalloc<unsigned long long>(ring_in_words(MAXT));
        b->ring.ag = hxalloc<unsigned long long>(ring_ag_words(MAXT));
        b->ring.f32 = ring_f32();
        b->ring.err = dalloc<unsigned>(1);
        b->att_ring.card = c;
#if FNX_HIP
        if (peer_on && (peer_parts & 1)) b->ring.pk = pxalloc((size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long));
        b->att_ring.in = peer_on && (peer_parts & 2) ? (unsigned long long*) pxalloc(att_ring_words() * sizeof(unsigned long long))
                                                     : hxalloc<unsigned long long>(att_ring_words());
#else
        b->att_ring.in = hxalloc<unsigned long long>(att_ring_words());
#endif
        b->att_ring.err = b->ring.err;
        b->att_ring.timeout_ticks = b->ring.timeout_ticks = ring_wait_ticks(b->dev);
    }
    // every link carries a probe's stores before the ring's (src/peer_probe.hpp): one that drops them stops the engine
    // here, named, instead of in the first window's ring; a slow one is said and the engine goes on
    if (!peer_on) std::fprintf(stderr, "fnx: host exchange active: the cards exchange through page-locked host memory\n");
    for (int c = 0; c < NCARD; ++c) {
        cb_[c]->ring.next_in = cb_[(c + 1) % NCARD]->ring.in;
        cb_[c]->ring.next_ag = cb_[(c + 1) % NCARD]->ring.ag;
        cb_[c]->att_ring.next_in = cb_[(c + 1) % NCARD]->att_ring.in;
        for (int d = 0; d < NCARD; ++d) {
            cb_[c]->ring.peer_in[d] = cb_[d]->ring.in;
            cb_[c]->att_ring.peer_in[d] = cb_[d]->att_ring.in;
        }
        // one hop for the window sums and the attention merge on 3 or more cards (FNX_ONEHOP=0: the rings); the mailboxes live in the ring's buffers
        // FNX_ONEHOP=2 (screen): the one-hop sum on two cards too (each card adds the two fp16-rounded addends in fp32: one host round trip instead of two; the sums differ in the last bits)
        const bool onehop = (NCARD > 2 || peer_on || env_int("FNX_ONEHOP", 1) == 2) && env_int("FNX_ONEHOP", 1) != 0 && !cb_[c]->ring.f32;
        cb_[c]->ring.onehop = cb_[c]->att_ring.onehop = onehop;
        for (int d = 0; d < NCARD; ++d) cb_[c]->ring.peer_pk[d] = cb_[d]->ring.pk;
        cb_[c]->ring.peer = onehop && cb_[c]->ring.pk != nullptr;
    }
    if (NCARD > 2 && env_int("FNX_ONEHOP", 1) != 0 && cb_[0]->ring.f32)
        std::fprintf(stderr, "fnx: FNX_RING_F32: the one-hop sum carries fp16 words only, the rings stay\n");
    // the prompt path's buffers now, so the arena below is sized from what is left after them
    prefill_alloc();
    // FNX_ARENA: the pool's own pages are those, or as many as every card's free VRAM holds beside the arena pool's
    // slots and FNX_ARENA_RESERVE_MIB, or FNX_ARENA_BASE_PAGES; the slots follow the own pages in the same allocation,
    // and the pool grows into them (lent coldest first) up to where every card keeps 2 MAXT TOPK slots. The buffers
    // above and the draft layer (an Mtp is made before its Engine) are already allocated, so the reserve is only what
    // comes later: the window graphs captured at first use (with batched drafts a verify graph per row total), cuBLAS's
    // workspaces and the lanes' page tables. Default 512: they took ~270 MiB a card on three cards and ~340 on two,
    // through one to six lanes, batched drafts and a 114k prompt
    if (m.arena) {
        const long long reserve_mib = env_int("FNX_ARENA_RESERVE_MIB", 512);
        if (reserve_mib < 0) throw std::runtime_error("FNX_ARENA_RESERVE_MIB: want MiB >= 0, got " + std::to_string(reserve_mib));
        const size_t base_reserve = (size_t) reserve_mib << 20;
        // a card with less free VRAM than the slots, the reserve and the smallest own pool (two cards, another process
        // on it, a leak): the coldest experts that many slots' worth go to RAM, placed again, and the engine goes on.
        // Too few slots left for a window is still an error (Model::place_experts says so)
        for (int round = 0;; ++round) {
            int more = 0;
            size_t short_mib = 0;
            for (int c = 0; c < NCARD; ++c) {
                const ExpertCache& ec = m.cards[c].ec;
                if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                const size_t sb = ec.slot_bytes[ec.arena_pool],
                             need = (size_t) ec.n[ec.arena_pool] * sb + base_reserve + (size_t) (extra_pages + 1) * kvp_page(c) * sizeof(uint16_t) +
                                    2 * pf_stage_bytes(c);
                if (fr < need) {   // 256 MiB more than short, so the next engine's few MiB of drift place nothing again
                    more = std::max(more, (int) ((need - fr + (256u << 20) + sb - 1) / sb));
                    short_mib = std::max(short_mib, (need - fr) >> 20);
                }
            }
            if (!more) break;
            if (round == 8) throw std::runtime_error("FNX_ARENA: VRAM still short after placing the experts again 8 times");
            // two 32 GB cards are short by design; on three or more the experts fit unless something else holds VRAM
            std::fprintf(stderr, "fnx: VRAM short by %zu MiB on a card%s: %d more of the coldest experts to RAM\n", short_mib,
                         NCARD >= 3 ? " (another process on it?)" : "", more);
            m.free_experts();
            m.ram_extra += more;
            m.place_experts();
        }
        prefill_stages();
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
            ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            const size_t slots = (size_t) ec.n[ec.arena_pool] * ec.slot_bytes[ec.arena_pool], page = kvp_page(c) * sizeof(uint16_t);
            const size_t reserve = base_reserve;
            const int fit = fr > slots + reserve ? (int) ((fr - slots - reserve) / page) : 0;
            if (fit <= extra_pages)
                throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has " + std::to_string(fr >> 20) + " MiB free: the arena's " +
                                         std::to_string(slots >> 20) + " MiB of slots, " + std::to_string(reserve >> 20) +
                                         " MiB in reserve (FNX_ARENA_RESERVE_MIB) and the lanes' blocks do not fit");
            n_pages = std::min(n_pages, fit);
        }
        if (std::getenv("FNX_ARENA_BASE_PAGES")) {
            const long long want = env_int("FNX_ARENA_BASE_PAGES", 0);
            if (want <= extra_pages || want > n_pages)
                throw std::runtime_error("FNX_ARENA_BASE_PAGES: want " + std::to_string(extra_pages + 1) + " to " + std::to_string(n_pages) +
                                         " (the lanes' blocks take " + std::to_string(extra_pages) + ")");
            n_pages = (int) want;
        }
        arena_base_ = arena_w_ = n_pages;
        arena_cap_ = INT32_MAX;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool, keep = EXPERT_WINDOW_SLOTS;
            const size_t page = kvp_page(c) * sizeof(uint16_t);
            const size_t room = (size_t) (ec.n[p] - keep) * ec.slot_bytes[p] + (arena_slot_off(c) - (size_t) n_pages * page);
            arena_cap_ = std::min(arena_cap_, n_pages + (int) (room / page));
        }
    } else {
        prefill_stages();
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf* b = cb_[c];
        ck(cudaSetDevice(b->dev), "cudaSetDevice");
        // the K/V pool and lane 0's page table (pages taken as it grows); with an arena the pool is its start and
        // n_pages counts the pages it can grow to
        if (static_arena_) {
            ExpertCache& ec = b->static_cache;
            b->n_pages = arena_cap_;
            b->pool = reinterpret_cast<uint16_t*>(ec.pool[ec.arena_pool] - arena_slot_off(c));
        } else if (m.arena) {
            ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool;
            b->n_pages = arena_cap_;
            char* region = (char*) dalloc<uint8_t>(arena_slot_off(c) + (size_t) ec.n[p] * ec.slot_bytes[p]);
            b->pool = (uint16_t*) region;
            ec.pool[p] = region + arena_slot_off(c);
            m.cards[c].bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
            arena_fill(c, b->st);
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            std::fprintf(stderr, "fnx: arena: card %d: %zu MiB free after its arena\n", c, fr >> 20);
        } else {
            b->n_pages = n_pages;
            b->pool = dalloc<uint16_t>((size_t) b->n_pages * kvp_page(c));
        }
        b->pt = dalloc<int>((size_t) b->n_pages);
        b->pg.pt = b->pt;
        b->pg.page = kvp_page(c);
        b->pg.rows = kvp_rows(c);
        b->pg.q8 = kv_q8();
        const size_t kv_halves = kvp_rows_halves(c, kv_q8());
        for (int l = 0, slot = 0; l < NL; ++l)
            if (is_attn(l)) {
                b->kc[l] = b->pool + (size_t) slot * kvp_slot(c);
                b->vc[l] = b->kc[l] + kv_halves;
                b->qsa_pooled[l] = b->kc[l] + 2 * kv_halves;
                ++slot;
            }
        {   // lane 0: the buffers above
            LaneDev L;
            L.pt = b->pt;
            L.S = b->S;
            L.chist = b->chist;
            L.ple_hist = b->ple_hist;
            L.ring = b->qsa_ring;
            L.ctl = dalloc<int>(2);
            b->lanes.push_back(L);
        }
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "init sync"); }
    lanes_.emplace_back();
    for (int i = arena_cap_ ? arena_base_ : cb_[0]->n_pages; i-- > 0;) free_pages_.push_back(i);   // taken from the back: low pages first
    if (arena_cap_) {
        std::string per;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = arena_cache(c);
            const int p = ec.arena_pool;
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s%d x %.2f MiB (%.1f GiB)", c ? ", " : "", ec.n[p], ec.slot_bytes[p] / 1048576.0,
                          (double) ec.n[p] * ec.slot_bytes[p] / (1ull << 30));
            per += buf;
        }
        std::fprintf(stderr, "fnx: arena: the K/V pool's own %d pages (%d positions), up to %d (%d positions) by lending the slots of %s\n",
                     arena_base_, arena_base_ * KVP_POS, arena_cap_, arena_cap_ * KVP_POS, per.c_str());
    }
    if (std::getenv("FNX_RING_TAG_START")) {
        const long long v = env_int("FNX_RING_TAG_START", 0);
        if (v < 1 || v >= (long long) TAG_END)
            throw std::runtime_error("FNX_RING_TAG_START: want 1.." + std::to_string(TAG_END - 1) + ", got " + std::to_string(v));
        tag_max_ = (unsigned) v;
    }
    // Keep the ordinary buffers' allocation order when query splitting is on.
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[c]->dev), "QSA split init device");
        qsa_query_split_prepare(c, peer_on, lanes, cb_[c]->ring.err);
    }
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[c]->dev), "HC split init device");
        hc_row_split_prepare(c, peer_on, lanes, cb_[c]->ring.err);
    }
    if (env_flag("FNX_VERIFY_PROFILE")) vp_init();
    construction.complete = true;
}

void Engine::clear_rings() {
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaMemset(b.ring.in, 0, ring_in_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.ring.ag, 0, ring_ag_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.att_ring.in, 0, att_ring_words() * sizeof(unsigned long long)), "ring clear");
        if (b.ring.pk) ck(cudaMemset(b.ring.pk, 0, (size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long)), "peer ring clear");
        if (!pf_.empty()) pf_clear_ring(c);
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    std::fprintf(stderr, "fnx: ring tags reached %u: the rings' buffers cleared, tags start again\n", tag_max_);
    tag_max_ = 1;
}

void Engine::tags_room(unsigned n) {
    if (tag_max_ + n + 1u >= TAG_END) clear_rings();
}

// an arena's K/V pool grows by at least this many pages a lend (64: ~12k positions f16), so lends stay rare
constexpr int ARENA_STEP = 64;

ExpertCache& Engine::arena_cache(int c) {
    return static_arena_ ? cb_[c]->static_cache : m_.cards[c].ec;
}
const ExpertCache& Engine::arena_cache(int c) const {
    return static_arena_ ? cb_[c]->static_cache : m_.cards[c].ec;
}

size_t Engine::arena_slot_off(int c) const {
    return ((size_t) arena_base_ * kvp_page(c) * sizeof(uint16_t) + 255) & ~(size_t) 255;
}

// the arena pool as loaded: the slot tables back to the model's first assignment (an earlier engine in this process
// lent, reclaimed and replaced slots), every expert of the pool's layers at its host copy, then each slot's expert
// copied in from it
void Engine::arena_fill(int c, cudaStream_t st) {
    ExpertCache& ec = m_.cards[c].ec;
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool;
    // only the arena pool's part: the other pools' slots keep what an earlier engine copied into them, and their
    // tables say so
    const int s0 = ec.s0[p], n = ec.n[p];
    ck(cudaMemcpy(ec.owner + s0, w.ec_owner0.data() + s0, (size_t) n * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) slot_of[(size_t) l * NEXP + e] = w.ec_slot0[(size_t) l * NEXP + e];
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemset(ec.ref + s0, 0, (size_t) n), "arena: refs");
    ck(cudaMemcpy(ec.hand + p, &ec.s0[p], sizeof(int), cudaMemcpyHostToDevice), "arena: hand");
    ck(cudaMemset(ec.lent + p, 0, sizeof(int)), "arena: lent");
    const std::vector<int> owner(w.ec_owner0.begin() + s0, w.ec_owner0.begin() + s0 + n);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                epg[i] = w.ec_host_gu[i];
                epd[i] = w.ec_host_dn[i];
            }
    // the slots' experts in one kernel reading their host copies (a copy call each ran the cards one after another)
    std::vector<int> list{n};
    for (int s = 0; s < ec.n[p]; ++s) {
        const int i = owner[(size_t) s];
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        list.push_back(i);
    }
    int* dlist = dalloc<int>(list.size());
    ck(cudaMemcpy(dlist, list.data(), list.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: fill list");
    cache_copy(ec, p, dlist, st);
    ck(cudaMemcpyAsync(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
    // no wait here: the cards fill at once, and the constructor syncs every card before the engine is used (the tables
    // come from pageable vectors, copied out before cudaMemcpyAsync returns)
    ck(cudaMemcpyAsync(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
}

int Engine::arena_slots_for(int c, int w) const {
    const ExpertCache& ec = arena_cache(c);
    const long need = (long) w * (long) (kvp_page(c) * sizeof(uint16_t)) - (long) arena_slot_off(c);
    if (need <= 0) return 0;
    const long sb = (long) ec.slot_bytes[ec.arena_pool];
    return (int) ((need + sb - 1) / sb);
}

std::vector<int> Engine::arena_lent() const {
    std::vector<int> v;
    if (arena_cap_)
        for (int c = 0; c < NCARD; ++c) v.push_back(arena_slots_for(c, arena_w_));
    return v;
}

// slots [to, from) of card c's arena pool, just given back empty: each takes one of the pool's experts not in a slot,
// the hottest first (the profile's score), copied in from its host copy (the card idle). Nothing lent then means every
// expert is in a slot, which the plan's early return relies on (cache_plan, moe.cuh)
void Engine::arena_refill(int c, int from, int to) {
    ExpertCache& ec = arena_cache(c);
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool, s0 = ec.s0[p];
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    std::vector<int> out;   // the pool's experts not in a slot
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e)
                if (slot_of[(size_t) l * NEXP + e] < 0) out.push_back(l * NEXP + e);
    std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return m_.score[(size_t) a] > m_.score[(size_t) b]; });
    if (ec.arena_full && to == 0 && (int) out.size() > from)
        throw std::runtime_error("arena: " + std::to_string(out.size()) + " experts out of a slot, " + std::to_string(from) + " slots to take them");
    const int n = std::min((int) out.size(), from - to);
    std::vector<int> owner((size_t) (from - to), -1);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int k = 0; k < n; ++k) {
        const int i = out[(size_t) k], s = to + k;
        const LayerW& L = w.L[(size_t) (i / NEXP)];
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        ck(cudaMemcpy(at, w.ec_host_gu[(size_t) i], L.gu_e_stride, cudaMemcpyDefault), "arena: refill");
        ck(cudaMemcpy(at + ec.dn_off[p], w.ec_host_dn[(size_t) i], L.down_e_stride, cudaMemcpyDefault), "arena: refill");
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        slot_of[(size_t) i] = s0 + s;
        owner[(size_t) k] = i;
    }
    ck(cudaMemcpy(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemcpy(ec.owner + s0 + to, owner.data(), owner.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
}

// lending: the slots' experts to RAM (their tables first), then K/V may write there; giving back: the pages are free,
// model-arena slots refill immediately; static-cache slots refill on demand. Every card idle first: a window or a prompt pass in
// flight may read a slot being lent, or a page being given back
void Engine::arena_set(int w, int scratch_begin) {
    if (w == arena_w_) return;
    if (w < arena_base_ || w > arena_cap_) throw std::runtime_error("arena: top " + std::to_string(w) + " outside its range");
    if (prefill_arena_end_ && w < prefill_arena_end_)
        throw std::runtime_error("arena: cannot shrink through prefill scratch");
    const auto t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const ExpertCache& ec = arena_cache(c);
        const int to = arena_slots_for(c, w);
        const int keep = static_arena_ ? MAXT * TOPK : EXPERT_WINDOW_SLOTS;
        if (to > ec.n[ec.arena_pool] - keep) throw std::runtime_error("arena: card " + std::to_string(c) + " would keep too few slots");
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaDeviceSynchronize(), "arena: cards idle");
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        const ExpertCache& ec = arena_cache(c);
        const int from = arena_slots_for(c, arena_w_), to = arena_slots_for(c, w);
        arena_slots(ec, from, to, b.st);
        ck(cudaStreamSynchronize(b.st), "arena: slots");
        if (to < from && !static_arena_) arena_refill(c, from, to);
    }
    if (w > arena_w_) {
        // zeroed: they held expert weights, and the draft layer reads K/V it never wrote (batched windows skip it), which
        // as int8 rows and scales could be inf or NaN (the own pages only ever held finite K/V or zeros)
        const int kv_end = scratch_begin < 0 ? w : scratch_begin;
        if (kv_end > arena_w_) {
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(cb_[c]->dev), "set");
                const size_t page = kvp_page(c) * sizeof(uint16_t);
                ck(cudaMemset((char*) cb_[c]->pool + (size_t)arena_w_ * page, 0, (size_t)(kv_end - arena_w_) * page), "arena: zero");
            }
        }
        for (int pg = arena_w_; pg < kv_end; ++pg) free_pages_.push_back(pg);
        arena_last_lend_ = std::chrono::steady_clock::now();
    } else {
        free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int pg) { return pg >= w; }), free_pages_.end());
    }
    std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
    const int old = arena_w_;
    arena_w_ = w;
    const std::vector<int> now = arena_lent();
    std::string per;
    double gib = 0;
    for (int c = 0; c < NCARD; ++c) {
        const ExpertCache& ec = arena_cache(c);
        per += (c ? " / " : "") + std::to_string(now[(size_t) c]);
        gib = std::max(gib, (double) now[(size_t) c] * ec.slot_bytes[ec.arena_pool] / (1ull << 30));
    }
    std::fprintf(stderr, "fnx: arena: K/V pool %d -> %d pages (own %d, at most %d); slots lent %s (up to %.2f GiB of a card's experts in RAM), in %.1f ms\n",
                 old, w, arena_base_, arena_cap_, per.c_str(), gib,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Engine::arena_reclaim(double hold_s) {
    if (!arena_cap_ || arena_w_ == arena_base_) return;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - arena_last_lend_).count() < hold_s) return;
    int top = std::max(arena_base_, prefill_arena_end_);
    for (const LaneHost& L : lanes_)
        for (int pg : L.pages) top = std::max(top, pg + 1);
    if (top < arena_w_) arena_set(top);
}

// FNX_ARENA_CHURN=1 (a test): before every window, ARENA_STEP more pages lent and the pool's top then given back to the
// highest page in use (those slots refilled), so lending and giving back run beside every kind of window
void Engine::arena_churn() {
    static const bool on = env_flag("FNX_ARENA_CHURN");
    if (!on || !arena_cap_) return;
    int top = std::max(arena_base_, prefill_arena_end_);
    for (const LaneHost& L : lanes_)
        for (int pg : L.pages) top = std::max(top, pg + 1);
    arena_set(std::min(arena_cap_, std::max(arena_w_, top) + ARENA_STEP));
    arena_set(top);
}

// Only the host-backed static decode cache may be borrowed. Its entries are
// independent of prefill's immutable expert tables and refill on demand after
// return. Leave enough low pages for the entire read, not merely its first pass.
bool Engine::borrow_prefill_arena(size_t bytes, int end_pos) {
    if (prefill_arena_end_) throw std::runtime_error("prefill scratch: nested borrow");
    if (!static_arena_ || lanes_.size()!=1 || lanes_[0].block_n || !pending_.empty() ||
        !rows_pending_.lanes.empty() || end_pos<pos_ || end_pos>max_ctx_) return false;
    std::array<size_t,NCARD> page_bytes{};
    for (int c=0;c<NCARD;++c) page_bytes[(size_t)c]=kvp_page(c)*sizeof(uint16_t);
    int used_top=arena_base_;
    for (int pg:lanes_[0].pages) used_top=std::max(used_top,pg+1);
    const auto plan=plan_prefill_scratch(arena_base_,arena_cap_,end_pos/KVP_POS+1,used_top,bytes,page_bytes);
    if (!plan) return false;
    // Reserve already-lent pages first. New scratch pages never enter the K/V free list.
    const int existing_end = std::min(plan.end, arena_w_);
    if (existing_end > plan.begin && !reserve_prefill_pages({plan.begin, existing_end}, free_pages_))
        throw std::runtime_error("prefill scratch: reserved page was not free");
    try {
        arena_set(plan.end, plan.begin);
    } catch (...) {
        if (existing_end > plan.begin) return_prefill_pages({plan.begin, existing_end}, free_pages_);
        throw;
    }
    prefill_arena_begin_=plan.begin;
    prefill_arena_end_=plan.end;
    return true;
}

void* Engine::prefill_arena_data(int card) const {
    if (!prefill_arena_end_ || card<0 || card>=NCARD)
        throw std::logic_error("prefill scratch: no reservation for card");
    return (char*)cb_[(size_t)card]->pool+(size_t)prefill_arena_begin_*kvp_page(card)*sizeof(uint16_t);
}

void Engine::release_prefill_arena() {
    if (!prefill_arena_end_) return;
    // This also handles a recoverable interruption during host embedding,
    // before prefill_pass reached its usual end-of-pass stream synchronization.
    for (CardBuf* b:cb_) {
        ck(cudaSetDevice(b->dev),"prefill scratch: set");
        ck(cudaDeviceSynchronize(),"prefill scratch: cards idle");
    }
    int top = arena_base_;
    for (const auto& lane : lanes_)
        for (int pg : lane.pages) top = std::max(top, pg + 1);
    if (top > prefill_arena_begin_) {
        // A request grew beyond the loan. Any scratch pages retained as free K/V must be initialized.
        const int keep = std::min(top, prefill_arena_end_);
        for (int c = 0; c < NCARD; ++c) {
            CardBuf* b = cb_[c];
            ck(cudaSetDevice(b->dev), "prefill scratch: set");
            const size_t page = kvp_page(c) * sizeof(uint16_t);
            ck(cudaMemset((char*)b->pool + (size_t)prefill_arena_begin_ * page, 0,
                          (size_t)(keep - prefill_arena_begin_) * page), "prefill scratch: zero for K/V");
        }
        return_prefill_pages({prefill_arena_begin_, keep}, free_pages_);
    }
    prefill_arena_begin_ = prefill_arena_end_ = 0;
    arena_set(top);
}

void Engine::ensure_pages(int n_pos) { ensure_pages_of(cur_, n_pos); }

void Engine::ensure_pages_of(int lane, int n_pos) {
    LaneHost& L = lanes_[(size_t) lane];
    const int need = n_pos / KVP_POS + 1;   // the page of position n_pos too: a block's pooled key can sit one page on
    if (need > cb_[0]->n_pages) throw Refused("context full: " + std::to_string(n_pos) + " positions");
    const size_t had = L.pages.size();
    // with an arena, slots lent for what the free pages lack: at least ARENA_STEP pages at a time
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && arena_w_ < arena_cap_)
        arena_set(std::min(arena_cap_, arena_w_ + std::max(short_by, ARENA_STEP)));
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && on_pool_short && !in_pool_short_ && pending_.empty()) {
        const int was = cur_;
        in_pool_short_ = true;
        try {
            on_pool_short(lane, short_by);
        } catch (...) {
            in_pool_short_ = false;
            throw;
        }
        in_pool_short_ = false;
        if (cur_ != was) throw std::runtime_error("on_pool_short left lane " + std::to_string(cur_) + " current, not " + std::to_string(was));
    }
    // all the pages or none: a lane holding pages its device page table lacks would write K/V through stale entries
    if (need - (int) had > (int) free_pages_.size())
        throw Refused("the K/V pool is full (" + std::to_string(n_pos) + " positions on this lane, " + std::to_string(need - (int) had) +
                      " more pages wanted, " + std::to_string(free_pages_.size()) + " free)");
    while ((int) L.pages.size() < need) {
        L.pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    if (L.pages.size() == had) return;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemcpy(b->lanes[(size_t) lane].pt + had, L.pages.data() + had, (L.pages.size() - had) * sizeof(int), cudaMemcpyHostToDevice),
           "page table");
    }
}

std::vector<unsigned long long> Engine::probe_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.probe_cnt) return {};
    std::vector<unsigned long long> v(7);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.probe_cnt, 7 * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "probe counts");
    return v;
}

std::vector<unsigned> Engine::route_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.route_cnt) return {};
    std::vector<unsigned> v((size_t) 2 * NL * NEXP);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.route_cnt, v.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "route counts");
    return v;
}

std::vector<unsigned> Engine::route_trace(size_t from) const {
    const CardBuf& b = *cb_[0];
    if (!b.route_trace) return {};
    unsigned long long n = 0;
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(&n, b.route_trace_len, sizeof n, cudaMemcpyDeviceToHost), "route trace length");
    if (n > b.route_trace_cap) throw std::runtime_error("FNX_ROUTE_TRACE: " + std::to_string(n) + " picks, room for " +
                                                         std::to_string(b.route_trace_cap) + ": raise it");
    if (from >= n) return {};
    std::vector<unsigned> v((size_t) (n - from));
    std::memcpy(v.data(), b.route_trace + from, v.size() * sizeof(unsigned));
    return v;
}

std::vector<int> Engine::graph_key(const std::vector<int>& lanes) const {
    std::vector<int> k(lanes);
    for (int l : lanes) k.push_back(cb_[0]->lanes[(size_t) l].mrope != nullptr);
    k.push_back(cache_live());
    return k;
}

// a lane's states on each card, carved from a run of pool pages: recurrent states, conv histories (two halves), the
// PLE history, the QSA raw-key rings (every attention layer's and the draft layer's)
int Engine::lane_block_pages() const {
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    int n = 0;   // the most any card needs (pages differ in size between cards)
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[c];
        size_t bytes = (size_t) 9 * D * 4 + ring_bytes + 256 * 64;   // the PLE history, the draft layer's ring, alignment
        for (int l = 0; l < NL; ++l)
            bytes += is_attn(l) ? ring_bytes : (size_t) w.nv() * HS * HS * 4 + (size_t) 2 * 3 * w.conv_ch() * 4;
        const size_t page = kvp_page(c) * sizeof(uint16_t);
        n = std::max(n, (int) ((bytes + page - 1) / page));
    }
    return n;
}

int Engine::add_lane() {
    attn_head_check_runtime(2, batch_drafts() != BatchDrafts::off);
    if (gdn_replay_ || cb_[0]->static_cache.n_slots)
        throw std::runtime_error("add_lane: GDN replay and static expert caching require one lane");
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("add_lane: a window is not committed");
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    auto page_bytes = [](int c) { return kvp_page(c) * sizeof(uint16_t); };
    const int n = lane_block_pages();
    // a run of n free pages, highest first
    std::vector<int> fr(free_pages_);
    std::sort(fr.begin(), fr.end());
    int start = -1;
    for (int i = (int) fr.size() - n; i >= 0; --i)
        if (fr[(size_t) i + n - 1] - fr[(size_t) i] == n - 1) {
            start = fr[(size_t) i];
            break;
        }
    // an arena lends the run at its top (a lane's block stays as long as the engine: those slots stay lent)
    if (start < 0 && arena_w_ + n <= arena_cap_) {
        start = arena_w_;
        arena_set(arena_w_ + n);
        std::fprintf(stderr, "fnx: arena: lane %zu's block at pages %d..%d, lent for good (no run of %d free pages below)\n", lanes_.size(),
                     start, start + n - 1, n);
    }
    if (start < 0) throw std::runtime_error("add_lane: no run of " + std::to_string(n) + " free pages in the K/V pool");
    free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int p) { return p >= start && p < start + n; }),
                      free_pages_.end());
    LaneHost h;
    h.block0 = start;
    h.block_n = n;
    lanes_.push_back(h);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        char* at = (char*) (b.pool + (size_t) start * kvp_page(c));
        ck(cudaMemset(at, 0, (size_t) n * page_bytes(c)), "lane block");
        auto take = [&](size_t bytes) {
            char* p = at;
            at += (bytes + 255) & ~(size_t) 255;
            return p;
        };
        LaneDev L;
        L.pt = dalloc<int>((size_t) b.n_pages);
        L.S.assign(NL, nullptr);
        L.chist.assign(NL, nullptr);
        L.ring.assign(NL, nullptr);
        for (int l = 0; l < NL; ++l) {
            if (is_attn(l)) {
                L.ring[l] = (uint16_t*) take(ring_bytes);
            } else {
                L.S[l] = (float*) take((size_t) w.nv() * HS * HS * 4);
                L.chist[l] = (float*) take((size_t) 2 * 3 * w.conv_ch() * 4);
            }
        }
        L.ple_hist = (float*) take((size_t) 9 * D * 4);
        L.mtp_ring = (uint16_t*) take(ring_bytes);
        L.ctl = dalloc<int>(2);
        b.lanes.push_back(L);
    }
    return (int) lanes_.size() - 1;
}

// the token rows into each of the HC streams, and the PLE rows
void Engine::embed_into(int r, int k, int p0, const std::function<int(int)>& tok_at, const char*) {
    if (!h_.ple) h_.ple = halloc<float>((size_t) MAXT * N);
    std::vector<float> emb((size_t) k * N);
    embed_rows(p0, k, tok_at, emb.data(), h_.ple + (size_t) r * N);
    for (int j = 0; j < k; ++j)
        for (int c = 0; c < HC; ++c) std::memcpy(h_.R0 + (size_t) (r + j) * D + c * N, emb.data() + (size_t) j * N, N * sizeof(float));
}

void Engine::embed_tree(const std::vector<int>& tokens, const TreeSpec& ts) {
    if (!h_.ple) h_.ple = halloc<float>((size_t) MAXT * N);
    std::vector<float> emb((size_t) ts.n_nodes * N);
    for (int t = 0; t < ts.n_nodes; ++t) {
        const int p_depth = pos_ + ts.depth[t];
        const auto tok_at = [&](int q) -> int {
            int rem = p_depth - q;
            int cur = t;
            while (rem > 0 && cur >= 0) {
                cur = ts.parent[cur];
                --rem;
            }
            if (cur >= 0) return tokens[(size_t) cur];
            const int hq = pos_ - 1 - rem;
            return hq >= 0 && hq < (int) history_.size() ? history_[(size_t) hq] : -1;
        };
        embed_rows(p_depth, 1, tok_at, emb.data() + (size_t) t * N, h_.ple + (size_t) t * N);
    }
    for (int j = 0; j < ts.n_nodes; ++j)
        for (int c = 0; c < HC; ++c) std::memcpy(h_.R0 + (size_t) j * D + c * N, emb.data() + (size_t) j * N, N * sizeof(float));
}

void Engine::ensure_tree_scratch() {
    if (cb_[0]->tree_ctl) return;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        b.tree_ctl = dalloc<int>(3);
        b.tree_pos_ptrs = dalloc<const int*>(MAXT);
        b.tree_ple_hsnap = dalloc<float>((size_t) MAXT * 9 * D);
        b.tree_snap.assign(NL, nullptr);
        b.tree_hsnap.assign(NL, nullptr);
        b.tree_k.assign(NL, nullptr);
        b.tree_v.assign(NL, nullptr);
        b.tree_qsa_y.assign(NL, nullptr);
        const int nkv_l = attn_projected_kv_heads();
        for (int l = 0; l < NL; ++l) {
            if (!is_attn(l)) {
                b.tree_snap[l] = dalloc<float>((size_t) MAXT * w.nv() * HS * HS);
                b.tree_hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
            } else {
                b.tree_k[l] = dalloc<float>((size_t) MAXT * nkv_l * HD);
                b.tree_v[l] = dalloc<float>((size_t) MAXT * nkv_l * HD);
                b.tree_qsa_y[l] = dalloc<float>((size_t) MAXT * qsa_rows());
            }
        }
    }
}

void Engine::rows_upload(CardBuf& b, int T) {
    ck(cudaMemcpyAsync(b.R, h_.R0, (size_t) T * D * 4, cudaMemcpyHostToDevice, b.st), "R0");
    ck(cudaMemcpyAsync(b.ple_emb, h_.ple, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "ple");
}

void Engine::embed_rows(int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple) const {
    std::memset(ple, 0, (size_t) T * N * sizeof(float));
    static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const Tensor& pt = *m_.ple_table;
    const size_t prb = pt.row_bytes();
    // the PLE n-grams read an image cell as the model's image token
    const auto tok_at = [&](int q) -> int64_t {
        const int t = tok_at_cell(q);
        return t >= IMAGE_TOK ? m_.ple_image : t;
    };
    for (int t = 0; t < T; ++t) {
        const int p = p0 + t;
        embed_token(tok_at_cell(p), p, emb + (size_t) t * N);
        // PLE rows: n-grams of this token and the PLE_ORDERS - 1 before it (EOS / sequence start cut the window)
        int64_t ctx[PLE_ORDERS];
        ctx[0] = tok_at(p);
        bool cut = false;
        for (int s = 1; s < PLE_ORDERS; ++s) {
            const int q = p - s;
            const int64_t tk = q >= 0 ? tok_at(q) : -1;
            cut = cut || tk < 0 || tk == m_.ple_eos;
            ctx[s] = cut ? m_.ple_eos : tk;
        }
        for (int n = 2; n <= PLE_ORDERS; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * m_.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * m_.ple_mult[j];
            for (int gi = 0; gi < 8; ++gi) {
                const int h = (n - 2) * 8 + gi;
                const uint64_t r = mixed % m_.ple_vocab[h] + m_.ple_off[h];
                const uint8_t* src = pt.data + r * prb;
                for (int b = 0; b < PLE_DIM / 32; ++b) {
                    float* dst = &ple[(size_t) t * N + h * PLE_DIM + b * 32];
                    uint16_t dh;
                    if (pt.type == T_Q8_0) {
                        std::memcpy(&dh, src + b * 34, 2);
                        const float d = h2f(dh);
                        for (int j = 0; j < 32; ++j) dst[j] = d * (float) (int8_t) src[b * 34 + 2 + j];
                        continue;
                    }
                    std::memcpy(&dh, src + b * 18, 2);   // IQ4_NL
                    const float d = h2f(dh);
                    const uint8_t* qs = src + b * 18 + 2;
                    for (int j = 0; j < 16; ++j) {
                        dst[j] = d * kv4[qs[j] & 15];
                        dst[j + 16] = d * kv4[qs[j] >> 4];
                    }
                }
            }
        }
    }
}

// a sequence's device state on one card, in a fixed order: (pointer, bytes) pieces
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool mtp, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages) {
    std::vector<std::pair<char*, size_t>> v;
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    for (int l = 0; l < NL; ++l) {
        if (is_attn(l)) {
            v.emplace_back((char*) b.qsa_ring[l], ring_bytes);
        } else {
            v.emplace_back((char*) b.S[l], (size_t) w.nv() * HS * HS * sizeof(float));
            v.emplace_back((char*) (b.chist[l] + (size_t) hist_half * 3 * w.conv_ch()), (size_t) 3 * w.conv_ch() * sizeof(float));
        }
    }
    v.emplace_back((char*) b.ple_hist, (size_t) 9 * D * sizeof(float));
    if (mtp) v.emplace_back((char*) b.mtp_qsa_ring, ring_bytes);
    // the pages holding positions 0 .. pos (every layer's K/V rows and pooled keys, the draft layer's too)
    if (kv) {
        for (int i = 0; i <= pos / KVP_POS && i < (int) pages.size(); ++i)
            v.emplace_back((char*) (b.pool + (size_t) pages[(size_t) i] * b.pg.page), b.pg.page * sizeof(uint16_t));
    }
    return v;
}

// out[t][r] = W[r] . y[t]: the split Q8_0 kernel, or mmvq for other types
void Engine::dense(const DW& W, const void* y, float* out, CardBuf& b, int T) {
    if (W.s.q) q8s_gemv(W.s, W.n_out, W.n_in, y, out, W.n_out, T, b.st);
    else if (W.type == T_Q6_K && W.n_in == N && W.n_out >= 8192 && T >= 1 && T <= MAXT) q6k_head_gemv(W, y, out, T, b.st);
    else mmvq(W, 0, b.dense[T], nullptr, 1, y, out, W.n_out, b.st);
}

// an attention layer's mixer after its hc read (mixed in b.xq): q/k/v, the window's K/V into kc/vc at ctl[0], the
// attention, the output projection into b.bo_a
void Engine::attention(int T, CardBuf& b, const CardW& w, const LayerW& L, uint16_t* kc, uint16_t* vc, const int* ctl,
                       uint16_t* qsa_ring, uint16_t* qsa_pooled, int call, bool cache_only, bool prof,
                       bool fuse_ring, int ring_call, const KvPages* pg_override, bool reuse_l39_qsa) {
    const KvPages& pg = pg_override ? *pg_override : b.pg;
    const bool qsa_key_only = cache_only || reuse_l39_qsa;
    // the indexer first (it reads mixed / its q8 copy, which the projections below leave as they are)
    if (!L.idx_wq) {
        if (qsa_key_only && L.idx_qk.s.q) {
            constexpr int first = QSA_HEADS * QSA_KEY;
            const size_t offset = (size_t)first * N;
            Q8S wk{L.idx_qk.s.q + offset, L.idx_qk.s.d + offset / 32};
            q8s_gemv(wk, QSA_KEY, N, b.xq, b.qsa_y + first, qsa_rows(), T, b.st);
        } else dense(L.idx_qk, b.xq, b.qsa_y, b, T);
    }
    if (prof) vp_stamp(5);
    qsa(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, L.idx_qn, L.idx_kn, qsa_ring, qsa_pooled, pg, b.qsa_q, b.qsa_scores, b.qsa_cells,
        b.qsa_ncells, max_ctx_ / 4, ctl, T, m_.eps, rope_of(b.mrope), b.att_ring.card, b.st, !qsa_key_only);
    if (reuse_l39_qsa && !cache_only) {
        mtp_qsa_sparse_cells(b.l39_qsa_cells, b.l39_qsa_ncells, b.l39_src_row, ctl, T,
                             mtp_qsa_sparse_max(), mtp_qsa_sparse_win(),
                             b.qsa_cells, b.qsa_ncells, b.att_ring.card, b.st);
    }
    if (prof) vp_stamp(6);
    if (cache_only) {
        dense(L.wk, b.xq, b.k, b, T);
        dense(L.wv, b.xq, b.v, b, T);
    } else if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
        (L.wq.n_out + L.wk.n_out + L.wv.n_out >= 8192 || attn_head_split())) {   // q, k and v in one launch (compiled for 8192 rows and more)
        const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
        const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
        float* const outs[3] = {b.qg, b.k, b.v};
        q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
    } else {
        dense(L.wq, b.xq, b.qg, b, T);
        dense(L.wk, b.xq, b.k, b, T);
        dense(L.wv, b.xq, b.v, b, T);
    }
    if (prof) vp_stamp(7);
    attn_prep_append(cache_only ? nullptr : b.qg, b.k, b.v, L.q_norm, L.k_norm, kc, vc, pg, b.att_ring.card, T, ctl, m_.eps, rope_of(b.mrope), b.st);
    if (prof) vp_stamp(8);
    if (cache_only) return;
    static const bool attn_fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
    const bool fuse_q8 = !cache_only && attn_head_split() && attn_fuse_q8 && w.nq == NQH / NCARD && ((NQH / NCARD) * HD) % 32 == 0;
    attn(b.qg, kc, vc, pg, b.att, b.att_ring, (const unsigned*) (ctl + 1), call, ctl, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells,
         0, fuse_q8 ? b.xq : nullptr);
    if (prof) vp_stamp(9);
    if (!fuse_q8) quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
    if (fuse_ring) q8s_gemv_ring_sum(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (ctl + 1), ring_call, b.st);
    else dense(L.wo, b.xq, b.bo_a, b, T);
    if (prof) vp_stamp(10);
}

// the FFN half: the hc read with the attention half's write folded in, the shared expert (in the router's and the
// routed gate|up's launches on Q4_K layers, else on the second stream beside the router), the routing and the routed
// experts, the weighted sum across the cards into b.bo_f
void Engine::ffn_half(int T, int call, CardBuf& b, const CardW& w, const LayerW& L, float* R, const int* ctl, int lyr, bool prof) {
    const int P = T * TOPK, ffs = w.ff1 - w.ff0;
    hc_read(R, b.bo_a, b.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], m_.eps, b.mixed, b.inj_f, b.hcs, b.ring.err, T, b.st, b.xq);
    if (prof) vp_stamp(12);
    const bool static_live = b.static_cache.n_slots && lyr >= 0 && lyr < NL;
    const ExpertCache& ec = static_live ? b.static_cache : w.ec;
    const bool exp8 = moe_exp8_env() && L.gu_e.n_in == N && moe_gu_can_exp8(L.gu_e.type, ffs, P);
    static const int fused_dn_blocks = (int) env_int("FNX_STATIC_CACHE_FUSED_DN", 0);
    static const bool xxs_reuse = env_int("FNX_IQ2_XXS_REUSE", 0) == 1;
    const bool fused_dn = static_live && fused_dn_blocks &&
        (L.gu_e.type == T_IQ2_S || L.gu_e.type == T_IQ3_XXS || L.gu_e.type == T_IQ3_S ||
         ((xxs_reuse || exp8) && L.gu_e.type == T_IQ2_XXS));
    static const bool fused_gu_enabled = env_int("FNX_STATIC_CACHE_FUSED_GU", 0) == 1;
    const bool fused_gu = fused_dn && fused_gu_enabled;
    // the shared expert (rows P + t of part): its gate|up in the router's launch and its swiglu and down in the routed
    // gate|up's (Q4_K experts), else on the second stream (a fork and a join cost ~5 us more than the launches' blocks)
    // (every expert type moe_gate_up handles; FNX_SH_FUSE=0 puts the non-Q4_K types back on the second stream)
    static const bool sh_all = env_int("FNX_SH_FUSE", 1) != 0;
    // The shared-expert launch does not consume the fused cache-copy descriptors.
    // If moe_cache defers those copies, the IQ launch must perform them before
    // either projection reads a cold expert; run the shared expert on st2 then.
    static const bool iq_reuse = env_int("FNX_IQ_REUSE", 0) == 1;
    static const bool sh_fuse_iq = env_flag("FNX_SH_FUSE_IQ");
    const bool reuse_iq_gu = iq_reuse && (L.gu_e.type == T_IQ2_S || L.gu_e.type == T_IQ3_S || L.gu_e.type == T_IQ3_XXS);
    const bool sh_in = !exp8 && !reuse_iq_gu && !fused_dn && (L.gu_e.type == T_Q4_K || (sh_all && (L.gu_e.type == T_Q5_K || L.gu_e.type == T_Q6_K || L.gu_e.type == T_Q5_1 || L.gu_e.type == T_Q4_0 || L.gu_e.type == T_Q8_0 || L.gu_e.type == T_IQ4_NL || L.gu_e.type == T_IQ4_XS || L.gu_e.type == T_IQ3_S || L.gu_e.type == T_IQ3_XXS || L.gu_e.type == T_IQ2_S))) && L.sh_gu.s.q && L.sh_down.s.q && ffs % 32 == 0 && ffs <= SH_MAXF;
    const bool sh_in_down = !sh_in && (exp8 ? (sh_all || sh_fuse_iq) : (sh_fuse_iq && static_live && (fused_dn || reuse_iq_gu))) && L.sh_gu.s.q && L.sh_down.s.q && ffs % 32 == 0 && ffs <= SH_MAXF && moe_down_can_fuse_sh(T, L.down_e.type, exp8);
    if (!sh_in && !sh_in_down) {
        ck(cudaEventRecord(b.fork, b.st), "fork");
        ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
        q8s_gemv(L.sh_gu.s, 2 * ffs, N, b.xq, b.sh_gu, 2 * ffs, T, b.st2);
        swiglu_stacked_q8_1(b.sh_gu, b.sh_hq, ffs, T, b.st2);
        q8s_gemv(L.sh_down.s, N, ffs, b.sh_hq, b.part + (size_t) P * N, N, T, b.st2);
        ck(cudaEventRecord(b.join, b.st2), "join");
    }
    // experts in RAM: the router's last block plans this window's slots (the prefetch probe scores the picks against
    // the slots as they were, so with it the plan runs after, in moe_cache)
    const bool live = (static_live || cache_live()) && lyr >= 0 && lyr < NL;
    const bool plan_in_router = live && !b.probe_cnt;
    router_route(L.router, b.mixed, b.logits, T, b.topi, b.topw, b.jobs_gu, b.jobs_dn, b.njobs, b.st, plan_in_router ? &ec : nullptr,
                 lyr, b.cache_list, (sh_in || sh_in_down) ? &L.sh_gu.s : nullptr, 2 * ffs, b.xq, b.sh_gu, L.router_bf16, b.ring.err);
    if (const int l = lyr; l >= 0 && l < NL) {
        if (b.route_cnt) route_count(b.topi, P, b.route_cnt + (size_t) l * NEXP, b.st);
        if (b.route_trace) fnx::route_trace(b.topi, P, l, b.route_trace, b.route_trace_len, b.route_trace_cap, b.st);
        if (b.probe_cnt) {
            if (l > 0)
                probe_score(b.topi, b.probe_guess + (size_t) l * MAXT * TOPK, T, ec.n_slots ? ec.slot_of + (size_t) l * NEXP : nullptr,
                            b.probe_cnt, b.st);
            if (l + 1 < NL) {
                gemv_f32(w.L[(size_t) l + 1].router, b.mixed, b.probe_logits, NEXP, N, T, b.st, w.L[(size_t) l + 1].router_bf16);
                probe_guess(b.probe_logits, T, b.probe_guess + (size_t) (l + 1) * MAXT * TOPK, b.st);
            }
        }
        // the planned experts copied into their slots before the MoE kernels read the layer's tables
        if (live) moe_cache(l, L.gu_e_stride, L.down_e_stride, ec, b.cache_list, b.st, plan_in_router ? nullptr : b.jobs_gu, b.njobs, static_live, fused_dn, fused_gu, b.ring.err);
        if (prof && live && b.cache_list) vp_record_misses(l, b.cache_list, b.st);
    }
    if (prof) vp_stamp(13);
    // The scratch capacity covers main-model strides. MTP experts already reside in VRAM.
    char* stage = lyr >= 0 && lyr < NL ? b.moe_stage : nullptr;
    const unsigned char* hot = stage && b.moe_stage_hot
        ? b.moe_stage_hot + lyr * NEXP : nullptr;
    DW gu_source = L.gu_e, down_source = L.down_e;
    if (static_live) {
        gu_source.ep = ec.ep_gu + lyr * NEXP;
        down_source.ep = ec.ep_dn + lyr * NEXP;
    }
    const DW gu = stage_moe(gu_source, L.gu_e_stride, b.jobs_gu, b.njobs, P, stage, b.moe_stage_ep, b.st, hot);
    CacheDownCopy copy;
    const CacheGateUpCopy gu_copy{ec.host_gu, b.cache_list, lyr, ec.miss_bits};
    if (fused_dn) {
        const int p = ec.pool_of[lyr];
        copy = {ec.host_dn, ec.slot_of, b.cache_list, ec.pool[p], ec.slot_bytes[p], ec.dn_off[p],
                L.down_e_stride, ec.s0[p], fused_dn_blocks};
    }
    if (sh_in) {
        moe_gate_up(gu, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st, &L.sh_down.s, ffs, b.sh_gu, b.part + (size_t) P * N,
                    nullptr, nullptr, exp8);
    } else {
        moe_gate_up(gu, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st, nullptr, 0, nullptr, nullptr,
                    fused_dn ? &copy : nullptr, fused_gu ? &gu_copy : nullptr, exp8);
    }
    if (prof) vp_stamp(14);
    const DW down = stage_moe(down_source, L.down_e_stride, b.jobs_dn, b.njobs, P, stage, b.moe_stage_ep, b.st, hot);
    const bool fuse_moe_ring = sh_in_down && moe_down_ring_can(b.ring, T, L.down_e.type, ffs, exp8);
    MoeRingPush rp{};
    if (fuse_moe_ring) {
        rp.r = b.ring;
        rp.m.part = b.part;
        rp.m.topw = b.topw;
        rp.m.logits = b.logits;
        rp.bo_f = b.bo_f;
        rp.tag = (const unsigned*) (ctl + 1);
        rp.tile_cnt = b.moe_ring_cnt;
        rp.call = call;
    }
    if (sh_in_down) {
        moe_down(down, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part, b.st, &L.sh_down.s, ffs, b.sh_gu, b.sh_hq, b.part + (size_t) P * N, exp8,
                 fuse_moe_ring ? &rp : nullptr);
    } else {
        moe_down(down, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part, b.st,
                 nullptr, 0, nullptr, nullptr, nullptr, exp8);
    }
    if (!sh_in && !sh_in_down) ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
    if (prof) vp_stamp(15);
    if (!fuse_moe_ring) {
        RingMoe m;
        m.part = b.part;
        m.topw = b.topw;
        m.logits = b.logits;
        ring_sum(b.ring, b.bo_f, T, (const unsigned*) (ctl + 1), call, b.st, m);
    }
    if (prof) vp_stamp(16);
}

// every card's work for one window of T rows, in stream order (captured into a graph unless dumping)
void Engine::enqueue(int T, bool dumps, bool greedy, bool compute_head) {
    const float eps = m_.eps;
    const bool prof = verify_prof_active_;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    auto dd = [&](const std::string& name, int layer, const float* p, int n) {
        if (dumps) dump_dev(name, layer, p, T, n);
    };
    for (int l = 0; l < NL; ++l) {
        // ---- attention half
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            const bool p0 = prof && c == 0;
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                ple_post(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv,
                         b.ple_hist, b.ple_hsnap, T, eps, b.st, b.ple_key + (size_t) MAXT * D);
                if (p0) vp_stamp(0);
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            if (c == 0) df2_tap_block(l, T);
            if (p0) vp_stamp(1);
            bool did_ring = false;
            if (!is_attn(l)) {
                const int nv = w.nv(), ch = w.conv_ch();
                // The two-card 8192-row projection uses the same R=2 arithmetic
                // with FNX_Q8S_ROW_GROUP=2; optionally fuse AB to avoid fork/join.
                if (L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096 &&
                    (L.qkvz.n_out < 8192 || (L.qkvz.n_out == 8192 && q8s_fused_ab()))) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    ck(cudaEventRecord(b.fork, b.st), "fork");
                    ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st2);
                    ck(cudaEventRecord(b.join, b.st2), "join");
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                    ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
                }
                if (p0) vp_stamp(2);
                gdn_core(b.qkvz, b.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], b.xq, b.ctl, b.gdn_scratch, b.snap[l],
                         b.hsnap[l], w.nk, nv, w.vmap, T, eps, b.st, nullptr, b.gdn_updates[l]);
                if (p0) vp_stamp(3);
                if (!dumps && q8s_gemv_ring_can(b.ring, L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, T)) {
                    q8s_gemv_ring_sum(L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.ctl + 1), call, b.st);
                    did_ring = true;
                } else {
                    dense(L.ssm_out, b.xq, b.bo_a, b, T);
                }
                if (p0) vp_stamp(4);
            } else {
                const bool fr = !dumps && q8s_gemv_ring_can(b.ring, L.wo.s, L.wo.n_out, L.wo.n_in, T);
                attention(T, b, w, L, b.kc[l], b.vc[l], b.ctl, b.qsa_ring[l], b.qsa_pooled[l], 128 + l, false, p0, fr, call);
                if (l == NL - 1 && (mtp_qsa_sparse_enabled() || df2_sparse_kv_enabled())) {
                    const int nparts = attn_position_partitions();
                    for (int pt = 0; pt < nparts; ++pt) {
                        ck(cudaMemcpyAsync(b.l39_qsa_cells + (size_t) pt * MAXT * qsa_maxsel(),
                                           b.qsa_cells + (size_t) pt * T * qsa_maxsel(),
                                           (size_t) T * qsa_maxsel() * sizeof(int), cudaMemcpyDeviceToDevice, b.st), "l39 qsa cells");
                        ck(cudaMemcpyAsync(b.l39_qsa_ncells + (size_t) pt * MAXT,
                                           b.qsa_ncells + (size_t) pt * T,
                                           (size_t) T * sizeof(int), cudaMemcpyDeviceToDevice, b.st), "l39 qsa ncells");
                    }
                }
                did_ring = fr;
            }
            if (!did_ring) ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
            if (p0) vp_stamp(11);
        });
        ++call;
        dd("hc_mixed", l, cb_[0]->mixed, N);
        dd("mixer_out", l, cb_[0]->bo_a, N);
        // ---- FFN half
        each([&](int c, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l, prof && c == 0); });
        df2_tap_window(l, T);
        ++call;
        dd("ffn_mixed", l, cb_[0]->mixed, N);
        dd("ffn_out", l, cb_[0]->bo_f, N);
        dd("R_pending", l, cb_[0]->R, D);
        dd("inj_ffn", l, cb_[0]->inj_f, HC);
    }
    // ---- head: the final mixer (no injection) with the last write folded in, then this card's vocabulary
    if (compute_head) {
        each([&](int c, CardBuf& b, const CardW& w) {
            hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            if (greedy && !dumps && b.vhead_bp) {
                vhead_bp_argmax(b.vhead_bp, w.out, b.xq, T, w.v0, b.best_v, b.best_i, b.ring.err, b.st);
                if (prof && c == 0) vp_stamp(17);
            } else {
                dense(w.out, b.xq, b.head_logits, b, T);
                if (prof && c == 0) vp_stamp(17);
                if (greedy) argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
            }
        });
        dd("result_norm", -1, cb_[0]->mixed, N);
    } else {
        each([&](int, CardBuf& b, const CardW&) {
            hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
        });
    }
}

void Engine::enqueue_tree(const TreeSpec& ts) {
    const int T = ts.n_nodes;
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    for (int l = 0; l < NL; ++l) {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                ple_post_tree(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv,
                              b.ple_hist, b.tree_ple_hsnap, ts, eps, b.st, b.ple_key + (size_t) MAXT * D);
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            if (c == 0) df2_tap_block(l, T);
            bool did_ring = false;
            if (!is_attn(l)) {
                const int nv = w.nv();
                if (L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096 &&
                    (L.qkvz.n_out < 8192 || (L.qkvz.n_out == 8192 && q8s_fused_ab()))) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    ck(cudaEventRecord(b.fork, b.st), "fork");
                    ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st2);
                    ck(cudaEventRecord(b.join, b.st2), "join");
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                    ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
                }
                gdn_core_tree(b.qkvz, b.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], b.xq, b.ctl,
                              b.gdn_scratch, b.tree_snap[l], b.tree_hsnap[l], ts, w.nk, nv, w.vmap, eps, b.st);
                if (q8s_gemv_ring_can(b.ring, L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, T)) {
                    q8s_gemv_ring_sum(L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.ctl + 1), call, b.st);
                    did_ring = true;
                } else {
                    dense(L.ssm_out, b.xq, b.bo_a, b, T);
                }
            } else {
                const KvPages& pg = b.pg;
                if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                qsa_tree(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, L.idx_qn, b.qsa_pooled[l], pg, b.qsa_q,
                         b.qsa_scores, b.qsa_cells, b.qsa_ncells, max_ctx_ / 4, b.ctl, ts, b.tree_ctl + 2,
                         b.tree_pos_ptrs, eps, rope_of(b.mrope), b.att_ring.card, b.st);
                ck(cudaMemcpyAsync(b.tree_qsa_y[l], b.qsa_y, (size_t) T * qsa_rows() * sizeof(float), cudaMemcpyDeviceToDevice, b.st), "save qsa_y");
                if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
                    (L.wq.n_out + L.wk.n_out + L.wv.n_out >= 8192 || attn_head_split())) {
                    const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
                    const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
                    float* const outs[3] = {b.qg, b.k, b.v};
                    q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
                } else {
                    dense(L.wq, b.xq, b.qg, b, T);
                    dense(L.wk, b.xq, b.k, b, T);
                    dense(L.wv, b.xq, b.v, b, T);
                }
                attn_prep_append_tree(b.qg, b.k, b.v, L.q_norm, L.k_norm, b.kc[l], b.vc[l], pg, b.att_ring.card, ts,
                                      b.ctl, eps, rope_of(b.mrope), b.st, b.tree_k[l], b.tree_v[l]);
                const bool fr = q8s_gemv_ring_can(b.ring, L.wo.s, L.wo.n_out, L.wo.n_in, T);
                static const bool attn_fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
                const bool fuse_q8 = attn_head_split() && attn_fuse_q8 && w.nq == NQH / NCARD && ((NQH / NCARD) * HD) % 32 == 0;
                attn_tree(b.qg, b.kc[l], b.vc[l], pg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, b.ctl,
                          ts, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, fuse_q8 ? b.xq : nullptr);
                if (!fuse_q8) quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                if (fr) {
                    q8s_gemv_ring_sum(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.ctl + 1), call, b.st);
                    did_ring = true;
                } else {
                    dense(L.wo, b.xq, b.bo_a, b, T);
                }
            }
            if (!did_ring) ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l, false); });
        df2_tap_window(l, T);
        ++call;
    }
    each([&](int, CardBuf& b, const CardW& w) {
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        if (b.vhead_bp) {
            vhead_bp_argmax(b.vhead_bp, w.out, b.xq, T, w.v0, b.best_v, b.best_i, b.ring.err, b.st);
        } else {
            dense(w.out, b.xq, b.head_logits, b, T);
            argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        }
    });
}

// enqueue()'s layers for a window of one row per lane (row r: lanes[r]): the shared work over all rows, the
// sequence's own work (the PLE block, the recurrent core, QSA, the rotation, the K/V append, the attention partials)
// per row with its lane's state and ctl
void Engine::enqueue_batch(const std::vector<int>& lanes) {
    const int T = (int) lanes.size();
    const float eps = m_.eps;
    static const bool batch_fuse = env_flag("FNX_BATCH_FUSE");
    static const bool attn_fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    for (int l = 0; l < NL; ++l) {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                for (int r = 0; r < T; ++r)   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                    ple_post(b.R + (size_t) r * D, b.ple_key + (size_t) r * D, b.ple_val + (size_t) r * N, w.ple_norm_key, w.ple_norm_query,
                             w.ple_norm_conv, w.ple_conv, b.lanes[(size_t) lanes[r]].ple_hist, b.ple_hsnap, 1, eps, b.st,
                             b.ple_key + (size_t) MAXT * D);
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            bool did_ring = false;
            if (!is_attn(l)) {
                const int nv = w.nv();
                if (batch_fuse && L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096 &&
                    (L.qkvz.n_out < 8192 || (L.qkvz.n_out == 8192 && q8s_fused_ab()))) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                }
                float** rec = b.lane_gdn[(size_t) T];
                const GdnLanes gl{rec + (size_t) l * MAXT, rec + (size_t) (NL + l) * MAXT, b.lane_rows[(size_t) T]};
                gdn_core_lanes(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, T, eps, b.st);
                if (batch_fuse && q8s_gemv_ring_can(b.ring, L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, T)) {
                    q8s_gemv_ring_sum(L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.ctl + 1), call, b.st);
                    did_ring = true;
                } else {
                    dense(L.ssm_out, b.xq, b.bo_a, b, T);
                }
            } else {
                if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                if (batch_fuse && L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
                    (L.wq.n_out + L.wk.n_out + L.wv.n_out >= 8192 || attn_head_split())) {
                    const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
                    const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
                    float* const outs[3] = {b.qg, b.k, b.v};
                    q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
                } else {
                    dense(L.wq, b.xq, b.qg, b, T);
                    dense(L.wk, b.xq, b.k, b, T);
                    dense(L.wv, b.xq, b.v, b, T);
                }
                const int mp = max_ctx_ / 4;
                const LaneRows lr{b.lane_rows[(size_t) T], b.lane_rows[(size_t) T] + MAXT};
                bool any_mrope = false;
                for (int r = 0; r < T; ++r)
                    if (b.lanes[(size_t) lanes[r]].mrope) { any_mrope = true; break; }
                if (batch_fuse && attn_head_split() && !any_mrope) {
                    qsa_index_lanes(b.qsa_y, L.idx_qn, L.idx_kn, b.lane_qsa_rings[(size_t) T] + (size_t) l * MAXT, b.qsa_pooled[l], b.pg,
                                    b.qsa_q, lr, T, eps, rope_of(nullptr), b.st);
                    attn_prep_append_lanes(b.qg, b.k, b.v, L.q_norm, L.k_norm, b.kc[l], b.vc[l], b.pg, b.att_ring.card, lr, T, eps,
                                           rope_of(nullptr), b.st);
                } else {
                    for (int r = 0; r < T; ++r) {
                        const LaneDev& LD = b.lanes[(size_t) lanes[r]];
                        KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                        pg.pt = LD.pt;
                        qsa_index(b.qsa_y + (size_t) r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + (size_t) r * 512,
                                  LD.ctl, 1, eps, rope_of(LD.mrope), b.st);
                        if (batch_fuse) {
                            attn_prep_append(b.qg + (size_t) r * attn_projected_q_heads() * 2 * HD, b.k + (size_t) r * attn_projected_kv_heads() * HD,
                                             b.v + (size_t) r * attn_projected_kv_heads() * HD, L.q_norm, L.k_norm, b.kc[l], b.vc[l], pg, b.att_ring.card,
                                             1, LD.ctl, eps, rope_of(LD.mrope), b.st);
                        } else {
                            attn_prep(b.qg + (size_t) r * attn_projected_q_heads() * 2 * HD, b.k + (size_t) r * attn_projected_kv_heads() * HD, L.q_norm, L.k_norm, attn_projected_q_heads(), attn_projected_kv_heads(), LD.ctl, 1, eps,
                                      rope_of(LD.mrope), b.st);
                            kv_append(b.k + (size_t) r * attn_projected_kv_heads() * HD, b.v + (size_t) r * attn_projected_kv_heads() * HD, b.kc[l], b.vc[l], pg, b.att_ring.card, 1, LD.ctl,
                                      b.st);
                        }
                    }
                }
                // every row's selection and attention partials at once, each on its lane's position and pages
                qsa_select_lanes(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
                attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
                const bool fuse_q8 = batch_fuse && attn_head_split() && attn_fuse_q8 && w.nq == NQH / NCARD && ((NQH / NCARD) * HD) % 32 == 0;
                attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st, fuse_q8 ? b.xq : nullptr);
                if (!fuse_q8) quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                if (batch_fuse && q8s_gemv_ring_can(b.ring, L.wo.s, L.wo.n_out, L.wo.n_in, T)) {
                    q8s_gemv_ring_sum(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.ctl + 1), call, b.st);
                    did_ring = true;
                } else {
                    dense(L.wo, b.xq, b.bo_a, b, T);
                }
            }
            if (!did_ring) ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l); });
        ++call;
    }
    each([&](int, CardBuf& b, const CardW& w) {
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        if (b.vhead_bp) {
            vhead_bp_argmax(b.vhead_bp, w.out, b.xq, T, w.v0, b.best_v, b.best_i, b.ring.err, b.st);
        } else {
            dense(w.out, b.xq, b.head_logits, b, T);
            argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        }
    });
}

// enqueue_batch()'s layers for a window of several rows a lane (verify_rows): the shared work over all rows as there;
// each lane's own work over its rows as a window of its own does it (the rows chained through its recurrent state, the
// state and histories after each row kept for commit_rows), and every row's selection and attention partials at once,
// each at its own position (row_pos) on its lane's pages
void Engine::enqueue_rows(const std::vector<int>& lanes, const std::vector<int>& counts) {
    const RowSegs sg = row_segs(counts);
    const int T = sg.T, nl = (int) lanes.size();
    const float eps = m_.eps;
    static const bool batch_fuse = env_flag("FNX_BATCH_FUSE");
    static const bool attn_fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    for (int l = 0; l < NL; ++l) {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                for (int i = 0; i < nl; ++i) {   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                    const size_t r = (size_t) sg.r0[(size_t) i];
                    ple_post(b.R + r * D, b.ple_key + r * D, b.ple_val + r * N, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv,
                             w.ple_conv, b.lanes[(size_t) lanes[i]].ple_hist, b.ple_hsnap + r * 9 * D, counts[(size_t) i], eps, b.st,
                             b.ple_key + (size_t) MAXT * D);
                }
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            if (c == 0) df2_tap_block(l, T);
            bool did_ring = false;
            if (!is_attn(l)) {
                const int nv = w.nv();
                if (batch_fuse && L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096 &&
                    (L.qkvz.n_out < 8192 || (L.qkvz.n_out == 8192 && q8s_fused_ab()))) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                }
                float** rec = b.lane_gdn[(size_t) T];
                for (const RowGroup& g : sg.groups) {
                    const GdnLanes gl{rec + (size_t) l * MAXT + g.s0, rec + (size_t) (NL + l) * MAXT + g.s0, b.seg_ctl[(size_t) T] + g.s0,
                                      b.seg_row0[(size_t) T] + g.s0, b.snap[l], b.hsnap[l]};
                    gdn_core_segs(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, g.n,
                                  g.count, eps, b.st);
                }
                if (batch_fuse && q8s_gemv_ring_can(b.ring, L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, T)) {
                    q8s_gemv_ring_sum(L.ssm_out.s, L.ssm_out.n_out, L.ssm_out.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.ctl + 1), call, b.st);
                    did_ring = true;
                } else {
                    dense(L.ssm_out, b.xq, b.bo_a, b, T);
                }
            } else {
                if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                if (batch_fuse && L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
                    (L.wq.n_out + L.wk.n_out + L.wv.n_out >= 8192 || attn_head_split())) {
                    const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
                    const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
                    float* const outs[3] = {b.qg, b.k, b.v};
                    q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
                } else {
                    dense(L.wq, b.xq, b.qg, b, T);
                    dense(L.wk, b.xq, b.k, b, T);
                    dense(L.wv, b.xq, b.v, b, T);
                }
                const int mp = max_ctx_ / 4;
                const LaneRows lr{b.lane_rows[(size_t) T], b.lane_rows[(size_t) T] + MAXT};
                bool any_mrope = false;
                for (int i = 0; i < nl; ++i)
                    if (b.lanes[(size_t) lanes[i]].mrope) { any_mrope = true; break; }
                if (batch_fuse && attn_head_split() && !any_mrope) {
                    qsa_index_lanes(b.qsa_y, L.idx_qn, L.idx_kn, b.lane_qsa_rings[(size_t) T] + (size_t) l * MAXT, b.qsa_pooled[l], b.pg,
                                    b.qsa_q, lr, T, eps, rope_of(nullptr), b.st);
                    attn_prep_append_lanes(b.qg, b.k, b.v, L.q_norm, L.k_norm, b.kc[l], b.vc[l], b.pg, b.att_ring.card, lr, T, eps,
                                           rope_of(nullptr), b.st);
                } else {
                    for (int i = 0; i < nl; ++i) {
                        const LaneDev& LD = b.lanes[(size_t) lanes[i]];
                        KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                        pg.pt = LD.pt;
                        const size_t r = (size_t) sg.r0[(size_t) i];
                        const int k = counts[(size_t) i];
                        qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + r * 512, LD.ctl, k, eps,
                                  rope_of(LD.mrope), b.st);
                        if (batch_fuse) {
                            attn_prep_append(b.qg + r * attn_projected_q_heads() * 2 * HD, b.k + r * attn_projected_kv_heads() * HD,
                                             b.v + r * attn_projected_kv_heads() * HD, L.q_norm, L.k_norm, b.kc[l], b.vc[l], pg, b.att_ring.card,
                                             k, LD.ctl, eps, rope_of(LD.mrope), b.st);
                        } else {
                            attn_prep(b.qg + r * attn_projected_q_heads() * 2 * HD, b.k + r * attn_projected_kv_heads() * HD, L.q_norm, L.k_norm, attn_projected_q_heads(), attn_projected_kv_heads(), LD.ctl, k, eps,
                                      rope_of(LD.mrope), b.st);
                            kv_append(b.k + r * attn_projected_kv_heads() * HD, b.v + r * attn_projected_kv_heads() * HD, b.kc[l], b.vc[l], pg, b.att_ring.card, k, LD.ctl, b.st);
                        }
                    }
                }
                qsa_select_lanes(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
                attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
                const bool fuse_q8 = batch_fuse && attn_head_split() && attn_fuse_q8 && w.nq == NQH / NCARD && ((NQH / NCARD) * HD) % 32 == 0;
                attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st, fuse_q8 ? b.xq : nullptr);
                if (!fuse_q8) quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                if (batch_fuse && q8s_gemv_ring_can(b.ring, L.wo.s, L.wo.n_out, L.wo.n_in, T)) {
                    q8s_gemv_ring_sum(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.ctl + 1), call, b.st);
                    did_ring = true;
                } else {
                    dense(L.wo, b.xq, b.bo_a, b, T);
                }
            }
            if (!did_ring) ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, l); });
        df2_tap_window(l, T);
        ++call;
    }
    each([&](int, CardBuf& b, const CardW& w) {
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        if (b.vhead_bp) {
            vhead_bp_argmax(b.vhead_bp, w.out, b.xq, T, w.v0, b.best_v, b.best_i, b.ring.err, b.st);
        } else {
            dense(w.out, b.xq, b.head_logits, b, T);
            argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        }
    });
}

}  // namespace fnx

namespace fnx {

#if FNX_DF2
// DFlash2 (df2_bridge.hpp): the drafter's card taps the window's rows after the FFN half of the tapped layers, inside the window's graph
void Engine::df2_tap_window(int l, int T) {
    if (!df2_ || df2_tap_block_ || df2_slot_[(size_t) l] < 0) return;
    CardBuf& b = *cb_[0];
    ck(cudaSetDevice(b.dev), "set");
    df2::Bridge::tap(b.R, b.bo_f, b.inj_f, T, df2_slot_[(size_t) l], df2_tapw_, (int64_t) df2::kTaps * df2::kNEmbd, b.st);
}

void Engine::df2_tap_block(int l, int T) {
    if (!df2_ || !df2_tap_block_ || df2_slot_[(size_t) l] < 0) return;
    CardBuf& b = *cb_[0];
    ck(cudaSetDevice(b.dev), "set");
    df2::Bridge::tap_rows(b.mixed, T, df2_slot_[(size_t) l], df2_tapw_, (int64_t) df2::kTaps * df2::kNEmbd, b.st);
}

void Engine::df2_attach(df2::Bridge& br, bool tap_block_input) {
    if (br.device() != cb_[0]->dev) throw std::runtime_error("df2_attach: the drafter is not on the first card");
    if (br.lanes() < (int) lanes_.size()) throw std::runtime_error("df2_attach: fewer drafters than lanes");
    if (br.tap_layers().size() != (size_t) df2::kTaps) throw std::runtime_error("df2_attach: the pack taps " + std::to_string(br.tap_layers().size()) + " layers, the engine expects " + std::to_string(df2::kTaps));
    df2_tap_block_ = tap_block_input;
    const auto style = tap_block_input ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output;
    df2_slot_.assign((size_t) NL, -1);
    for (size_t i = 0; i < br.tap_layers().size(); ++i) {
        const int r = br.tap_layers()[i];
        if (!strata::core::tap_plan::requested_ok(r, NL))
            throw std::runtime_error("df2_attach: tapped layer " + std::to_string(r) + " is outside the model");
        const int l = strata::core::tap_plan::layer_of(r, style);
        df2_slot_[(size_t) l] = (int) i;
    }
    ck(cudaSetDevice(cb_[0]->dev), "set");
    df2_tapw_ = dalloc<float>((size_t) MAXT * df2::kTaps * df2::kNEmbd);
    df2_lane_.assign((size_t) br.lanes(), Df2Lane{});
    if (env_flag("FNX_TREE_VERIFY") && env_flag("FNX_DF2_TREE16")) br.set_tree16_mode(true);
    df2_ = &br;
}
#else
void Engine::df2_tap_window(int, int) {}
void Engine::df2_tap_block(int, int) {}
void Engine::df2_attach(df2::Bridge&, bool) { throw std::runtime_error("this engine was built without DFlash2"); }
#endif

static bool mtp_last_head() {
    static const long long value = env_int("FNX_MTP_LAST_HEAD", 0);
    if (value != 0 && value != 1) throw std::runtime_error("FNX_MTP_LAST_HEAD: expected 0 or 1");
    return value == 1;
}

void Engine::mtp_attach(const Mtp& mtp) {
    const int sample_io = draft_sample_io_mode();
    if (mtp.cards.size() != (size_t) NCARD) throw std::runtime_error("mtp_attach: the draft layer is not on every card");
    if (mtp_last_head())
        for (const MtpCard& card : mtp.cards)
            if (card.head.type != T_Q4_0) throw std::runtime_error("FNX_MTP_LAST_HEAD requires a Q4 draft head");
    if (env_flag("FNX_MTP_SAMPLE_HEAD") && !mtp_head_mode())
        throw std::runtime_error("FNX_MTP_SAMPLE_HEAD requires FNX_MTP_HEAD_MODE");
    if (mtp_head_mode()) {
        if (!mtp_last_head()) throw std::runtime_error("FNX_MTP_HEAD_MODE requires FNX_MTP_LAST_HEAD=1");
        for (const MtpCard& card : mtp.cards)
            if (card.head.type != T_Q4_0) throw std::runtime_error("FNX_MTP_HEAD_MODE requires a Q4 draft head");
    }
    mtp_ = &mtp;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        if (sample_io == 2) {
            b.mtp_sample_input = dalloc<DraftSampleInput>(1);
            b.mtp_emb = b.mtp_sample_input->emb;
            b.mtp_ctl = b.mtp_sample_input->ctl;
        } else b.mtp_emb = dalloc<float>((size_t) MAXT * N);
        b.mtp_en = dalloc<float>((size_t) MAXT * N);
        b.mtp_e2 = dalloc<float>((size_t) MAXT * N);
        b.mtp_src = dalloc<float>((size_t) MAXT * D);
        b.mtp_hn = dalloc<float>((size_t) MAXT * D);
        b.mtp_h2 = dalloc<float>((size_t) MAXT * D);
        b.mtp_R = dalloc<float>((size_t) MAXT * D);
        b.mtp_kc = b.pool + (size_t) (KVP_SLOTS - 1) * kvp_slot(c);   // the draft layer: the pool's last slot
        b.mtp_vc = b.mtp_kc + kvp_rows_halves(c, kv_q8());
        b.lanes[0].mtp_ring = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);   // lanes after 0 carry theirs in their blocks
        b.mtp_qsa_ring = b.lanes[(size_t) cur_].mtp_ring;
        b.mtp_qsa_pooled = b.mtp_kc + 2 * kvp_rows_halves(c, kv_q8());
        b.mtp_logits = dalloc<float>((size_t) MAXT * std::max(1, mc.dv1 - mc.dv0));
        if (sample_io) {
            b.mtp_sample_packet = dalloc<DraftSamplePacket>(1);
            ck(cudaMemset(b.mtp_sample_packet, 0, sizeof(DraftSamplePacket)), "sample packet init");
            b.mtp_bv = b.mtp_sample_packet->best_v;
            b.mtp_bi = b.mtp_sample_packet->best_i;
        } else {
            b.mtp_bv = dalloc<float>(MAXT);
            b.mtp_bi = dalloc<int>(MAXT);
        }
        if (sample_io != 2) b.mtp_ctl = dalloc<int>(2);
        b.mtp_lctl = dalloc<int>(2 * MAXT);
        b.mtp_row_pos = dalloc<int>(MAXT);
        b.mtp_lane_rows_slots[0] = dalloc<const int*>((size_t) LANE_ROW_COLS * MAXT);
        b.mtp_lane_qsa_rings_slots[0] = dalloc<uint16_t*>(MAXT);
        b.mtp_lane_rows = b.mtp_lane_rows_slots[0];
        b.mtp_lane_qsa_rings = b.mtp_lane_qsa_rings_slots[0];
        b.mtp_pen_l = dalloc<int>((size_t) MAXT * (1 + 2 * PEN_CAP));
        b.mtp_pen_par_l = dalloc<float>((size_t) MAXT * 3);
        b.mtp_tk_v_l = dalloc<float>((size_t) MAXT * TOPK_N);
        b.mtp_tk_i_l = dalloc<int>((size_t) MAXT * TOPK_N);
        b.mtp_tk_err_l = dalloc<unsigned>(MAXT);
        b.mtp_pen = dalloc<int>(1 + 2 * PEN_CAP);
        b.mtp_pen_par = dalloc<float>(3);
        if (sample_io) {
            b.mtp_tk_v = b.mtp_sample_packet->values;
            b.mtp_tk_i = b.mtp_sample_packet->ids;
            b.mtp_tk_err = &b.mtp_sample_packet->top_error;
        } else {
            b.mtp_tk_v = dalloc<float>(TOPK_N);
            b.mtp_tk_i = dalloc<int>(TOPK_N);
            b.mtp_tk_err = dalloc<unsigned>(1);
        }
    }
    if (!h_.mtp_emb) {
        if (sample_io == 2) {
            h_.mtp_sample_input = halloc<DraftSampleInput>(1);
            std::memset(h_.mtp_sample_input, 0, offsetof(DraftSampleInput, emb));
            h_.mtp_emb = h_.mtp_sample_input->emb;
            h_.mtp_ctl = h_.mtp_sample_input->ctl;
        } else {
            h_.mtp_emb = halloc<float>((size_t) MAXT * N);
            h_.mtp_ctl = halloc<int>(2);
        }
        if (sample_io) h_.mtp_sample_packet = halloc<DraftSamplePacket>(NCARD);
        h_.mtp_lctl = halloc<int>(2 * MAXT);
        h_.mtp_row_pos = halloc<int>(MAXT);
        h_.mtp_pen_l = halloc<int>((size_t) MAXT * NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par_l = halloc<float>((size_t) MAXT * 3);
        h_.mtp_tk_v_l = halloc<float>((size_t) MAXT * NCARD * TOPK_N);
        h_.mtp_tk_i_l = halloc<int>((size_t) MAXT * NCARD * TOPK_N);
        h_.mtp_tk_err_l = halloc<unsigned>((size_t) MAXT * NCARD);
        h_.mtp_pen = halloc<int>((size_t) NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par = halloc<float>(3);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_err = halloc<unsigned>(NCARD);
    }
    if (!h_.l39_src_row) h_.l39_src_row = halloc<int>(1);
    draft_index_.assign((size_t) m_.vocab, -1);
    for (size_t i = 0; i < mtp.vocab.size(); ++i) draft_index_[(size_t) mtp.vocab[i]] = (int) i;
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
}

// one draft-layer window of T rows from b.mtp_src (rows of D) and b.mtp_emb (the tokens' embeddings), cells at
// mtp_ctl[0]: R = fc_hidden(rms(src) w) per stream + fc_embedding(rms(emb) w), then the layer as a main attention
// layer, then the final mixer and optionally this card's draft head rows
void Engine::mtp_enqueue(int T, bool head, bool candidates, bool skip_pen, bool graph_topk, bool greedy_pkt,
                         bool reuse_l39_qsa) {
    const float eps = m_.eps;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        ck(cudaSetDevice(b.dev), "set");
        static const bool mtp_fuse_norm = env_flag("FNX_MTP_FUSE_NORM");
        if (mtp_fuse_norm) {
            rms_norm_quantize_q8_1(b.mtp_emb, mc.norm_emb, b.xq, T, N, N, eps, b.st);
            dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
            rms_norm_quantize_q8_1(b.mtp_src, mc.norm_hid, b.xq, T, D, N, eps, b.st);
        } else {
            rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
            quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
            dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
            rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
            quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
        }
        for (int r0 = 0; r0 < HC * T; r0 += MAXT)   // every stream of every row through fc_hidden
            q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N,
                     std::min(MAXT, HC * T - r0), b.st);
        add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
        hc_read(b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T,
                b.st, b.xq);
        const bool fr = head && q8s_gemv_ring_can(b.ring, L.wo.s, L.wo.n_out, L.wo.n_in, T);
        attention(T, b, w, L, b.mtp_kc, b.mtp_vc, b.mtp_ctl, b.mtp_qsa_ring, b.mtp_qsa_pooled, 128, !head, false, fr, 0, nullptr,
                  reuse_l39_qsa);
        if (!head) continue;
        if (!fr) ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.mtp_ctl + 1), 0, b.st);
    }
    if (!head) return;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_half(T, 1, b, m_.cards[c], mtp_->cards[c].L, b.mtp_R, b.mtp_ctl, -1, false);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        hc_read(b.mtp_R, b.bo_f, b.inj_f, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        if (mtp_last_head() && T > 1) {
            // draft_rows consumes only the final row. Keep its original output
            // slot for penalties, argmax, sampled candidates and host readback.
            const int last = T - 1, nv = mc.dv1 - mc.dv0;
            float* logits = b.mtp_logits + (size_t) last * nv;
            const void* input = (const uint8_t*) b.xq + (size_t) last * q8_1_bytes(N);
            if (mtp_head_mode_) mtp_head_gemv(mc.head, input, logits, mtp_head_mode_, b.st);
            else dense(mc.head, input, logits, b, 1);
            if (!skip_pen) penalize_row(logits, nv, b.mtp_pen, b.mtp_pen_par, b.st, candidates && mtp_head_mode_ >= 2);
            if (!candidates) argmax(logits, nv, 1, mc.dv0, b.mtp_bv + last, b.mtp_bi + last, b.am_keys + last, b.ring.err, b.st,
                                    greedy_pkt ? b.mtp_sample_packet : nullptr);
        } else {
            if (mtp_head_mode_) mtp_head_gemv(mc.head, b.xq, b.mtp_logits, mtp_head_mode_, b.st);
            else dense(mc.head, b.xq, b.mtp_logits, b, T);
            if (!skip_pen)
                penalize_row(b.mtp_logits + (size_t) (T - 1) * (mc.dv1 - mc.dv0), mc.dv1 - mc.dv0, b.mtp_pen, b.mtp_pen_par, b.st,
                             candidates && mtp_head_mode_ >= 2);
            // Top-k validates the sampled row. Preserve nonfinite checks on any earlier dense rows.
            const int reduce_rows = candidates ? T - 1 : T;
            if (reduce_rows) argmax(b.mtp_logits, mc.dv1 - mc.dv0, reduce_rows, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st,
                                    greedy_pkt ? b.mtp_sample_packet : nullptr);
        }
        if (graph_topk && candidates) {
            const int nv = mc.dv1 - mc.dv0;
            const int last = (mtp_last_head() && T > 1) || MTP_HEAD_EVERY_ROW ? T - 1 : 0;
            if (nv > 0) {
                ck(cudaMemsetAsync(b.mtp_tk_err, 0, 4, b.st), "draft top err");
                fnx::top_tokens(b.mtp_logits + (size_t) last * nv, nv, 1, mc.dv0, nullptr, nullptr, nullptr, 0, nullptr,
                                b.mtp_tk_v, b.mtp_tk_i, b.mtp_tk_err, b.st, true);
            }
            if (draft_sample_io_mode())
                ck(cudaMemcpyAsync(&b.mtp_sample_packet->error, err_word(b), sizeof(unsigned), cudaMemcpyDeviceToDevice, b.st), "draft packet error");
        }
    }
}


bool Engine::mtp_lanes_compact_head(int T, int nl) const {
    static const bool batch_fuse = env_flag("FNX_BATCH_FUSE");
    if (!batch_fuse || !mtp_last_head() || T <= nl || !mtp_) return false;
    for (const MtpCard& mc : mtp_->cards)
        if (mc.head.s.q) return false;
    return true;
}

// The draft layer for several lanes in ONE window (Engine::draft_lanes): mtp_enqueue's layer, with the attention of enqueue_rows' batched windows for the draft
// layer's own K/V slot (each lane's rows at its cells on its pages). Greedy: no penalties, argmax of every row.
void Engine::mtp_enqueue_lanes(const std::vector<DraftReq>& reqs, int T) {
    const float eps = m_.eps;
    const int nl = (int) reqs.size(), mp = max_ctx_ / 4;
    static const bool batch_fuse = env_flag("FNX_BATCH_FUSE");
    static const bool attn_fuse_q8 = env_flag("FNX_ATTN_FUSE_Q8");
    const bool compact_head = mtp_lanes_compact_head(T, nl);
    std::vector<int> off((size_t) nl);
    for (int i = 0, o = 0; i < nl; ++i) off[(size_t) i] = o, o += reqs[(size_t) i].T;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        ck(cudaSetDevice(b.dev), "set");
        static const bool mtp_fuse_norm = env_flag("FNX_MTP_FUSE_NORM");
        if (mtp_fuse_norm) {
            rms_norm_quantize_q8_1(b.mtp_emb, mc.norm_emb, b.xq, T, N, N, eps, b.st);
            dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
            rms_norm_quantize_q8_1(b.mtp_src, mc.norm_hid, b.xq, T, D, N, eps, b.st);
        } else {
            rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
            quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
            dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
            rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
            quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
        }
        for (int r0 = 0; r0 < HC * T; r0 += MAXT)
            q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N, std::min(MAXT, HC * T - r0), b.st);
        add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
        hc_read(b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        // the attention as a batched window does it, on the draft layer's slot of the pool
        if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
        else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
        if (batch_fuse && L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in &&
            (L.wq.n_out + L.wk.n_out + L.wv.n_out >= 8192 || attn_head_split())) {
            const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
            const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
            float* const outs[3] = {b.qg, b.k, b.v};
            q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
        } else {
            dense(L.wq, b.xq, b.qg, b, T);
            dense(L.wk, b.xq, b.k, b, T);
            dense(L.wv, b.xq, b.v, b, T);
        }
        const LaneRows lr{b.mtp_lane_rows, b.mtp_lane_rows + MAXT};
        bool any_mrope = false;
        for (int i = 0; i < nl; ++i)
            if (b.lanes[(size_t) reqs[(size_t) i].lane].mrope) { any_mrope = true; break; }
        if (batch_fuse && attn_head_split() && !any_mrope) {
            qsa_index_lanes(b.qsa_y, L.idx_qn, L.idx_kn, b.mtp_lane_qsa_rings, b.mtp_qsa_pooled, b.pg, b.qsa_q, lr, T, eps, rope_of(nullptr), b.st);
            attn_prep_append_lanes(b.qg, b.k, b.v, L.q_norm, L.k_norm, b.mtp_kc, b.mtp_vc, b.pg, b.att_ring.card, lr, T, eps, rope_of(nullptr), b.st);
        } else {
            for (int i = 0; i < nl; ++i) {
                const LaneDev& LD = b.lanes[(size_t) reqs[(size_t) i].lane];
                KvPages pg = b.pg;
                pg.pt = LD.pt;
                const size_t r = (size_t) off[(size_t) i];
                const int k = reqs[(size_t) i].T;
                const int* lc = b.mtp_lctl + 2 * i;
                qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.mtp_ring, b.mtp_qsa_pooled, pg, b.qsa_q + r * 512, lc, k, eps, rope_of(LD.mrope), b.st);
                if (batch_fuse) {
                    attn_prep_append(b.qg + r * attn_projected_q_heads() * 2 * HD, b.k + r * attn_projected_kv_heads() * HD,
                                     b.v + r * attn_projected_kv_heads() * HD, L.q_norm, L.k_norm, b.mtp_kc, b.mtp_vc, pg, b.att_ring.card,
                                     k, lc, eps, rope_of(LD.mrope), b.st);
                } else {
                    attn_prep(b.qg + r * attn_projected_q_heads() * 2 * HD, b.k + r * attn_projected_kv_heads() * HD, L.q_norm, L.k_norm, attn_projected_q_heads(), attn_projected_kv_heads(), lc, k, eps, rope_of(LD.mrope), b.st);
                    kv_append(b.k + r * attn_projected_kv_heads() * HD, b.v + r * attn_projected_kv_heads() * HD, b.mtp_kc, b.mtp_vc, pg, b.att_ring.card, k, lc, b.st);
                }
            }
        }
        qsa_select_lanes(b.qsa_q, b.mtp_qsa_pooled, b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
        attn_part_lanes(b.qg, b.mtp_kc, b.mtp_vc, b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
        const bool fuse_q8 = batch_fuse && attn_head_split() && attn_fuse_q8 && w.nq == NQH / NCARD && ((NQH / NCARD) * HD) % 32 == 0;
        attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.mtp_ctl + 1), 128, T, b.att_part, b.st, fuse_q8 ? b.xq : nullptr);
        if (!fuse_q8) quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
        if (batch_fuse && q8s_gemv_ring_can(b.ring, L.wo.s, L.wo.n_out, L.wo.n_in, T)) {
            q8s_gemv_ring_sum(L.wo.s, L.wo.n_out, L.wo.n_in, b.xq, b.bo_a, b.ring, T, (const unsigned*) (b.mtp_ctl + 1), 0, b.st);
        } else {
            dense(L.wo, b.xq, b.bo_a, b, T);
            ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.mtp_ctl + 1), 0, b.st);
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_half(T, 1, b, m_.cards[c], mtp_->cards[c].L, b.mtp_R, b.mtp_ctl, -1);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        hc_read(b.mtp_R, b.bo_f, b.inj_f, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        const int nv = mc.dv1 - mc.dv0;
        if (compact_head) {
            const size_t qb = q8_1_bytes(N);
            for (int i = 0; i < nl; ++i) {
                const int src = off[(size_t) i] + reqs[(size_t) i].T - 1;
                if (src != i)
                    ck(cudaMemcpyAsync((uint8_t*) b.xq + (size_t) i * qb, (const uint8_t*) b.xq + (size_t) src * qb, qb,
                                       cudaMemcpyDeviceToDevice, b.st), "draft compact xq");
            }
            dense(mc.head, b.xq, b.mtp_logits, b, nl);
            for (int i = 0; i < nl; ++i)
                if (reqs[(size_t) i].pen)
                    penalize_row(b.mtp_logits + (size_t) i * nv, nv, b.mtp_pen_l + (size_t) i * (1 + 2 * PEN_CAP),
                                 b.mtp_pen_par_l + 3 * i, b.st);
            argmax(b.mtp_logits, nv, nl, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
            for (int i = 0; i < nl; ++i)
                if (reqs[(size_t) i].cands && nv > 0) {
                    ck(cudaMemsetAsync(b.mtp_tk_err_l + i, 0, 4, b.st), "draft top err");
                    fnx::top_tokens(b.mtp_logits + (size_t) i * nv, nv, 1, mc.dv0, nullptr, nullptr, nullptr, 0,
                                    b.mtp_pen_par_l + 3 * i, b.mtp_tk_v_l + (size_t) i * TOPK_N, b.mtp_tk_i_l + (size_t) i * TOPK_N, b.mtp_tk_err_l + i, b.st, true);
                }
        } else {
            dense(mc.head, b.xq, b.mtp_logits, b, T);
            for (int i = 0; i < nl; ++i)   // each lane's last row, penalized as draft() does before the argmax
                if (reqs[(size_t) i].pen)
                    penalize_row(b.mtp_logits + (size_t) (off[(size_t) i] + reqs[(size_t) i].T - 1) * nv, nv, b.mtp_pen_l + (size_t) i * (1 + 2 * PEN_CAP),
                                 b.mtp_pen_par_l + 3 * i, b.st);
            argmax(b.mtp_logits, mc.dv1 - mc.dv0, T, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
            for (int i = 0; i < nl; ++i)   // and the candidates of the lanes that sample their drafts
                if (reqs[(size_t) i].cands && nv > 0) {
                    ck(cudaMemsetAsync(b.mtp_tk_err_l + i, 0, 4, b.st), "draft top err");
                    fnx::top_tokens(b.mtp_logits + (size_t) (off[(size_t) i] + reqs[(size_t) i].T - 1) * nv, nv, 1, mc.dv0, nullptr, nullptr, nullptr, 0,
                                    b.mtp_pen_par_l + 3 * i, b.mtp_tk_v_l + (size_t) i * TOPK_N, b.mtp_tk_i_l + (size_t) i * TOPK_N, b.mtp_tk_err_l + i, b.st, true);
                }
        }
    }
}


}  // namespace fnx
