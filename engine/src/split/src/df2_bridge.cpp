// See df2_bridge.hpp. Compiled with the strata tree's headers (not the fnx ones).
#include "df2_bridge.hpp"

#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"
#if defined(STRATA_OWN_CPU_QUANT)
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#define FNX_DF2_HAS_Q4_HEAD 1
#endif

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace fnx {
namespace df2 {

using strata::core::Dflash2Drafter;

struct Bridge::Impl {
    int device = -1;
    std::vector<std::unique_ptr<Dflash2Drafter>> d;
    std::vector<float*> stage;              // per lane: the block's embeddings [kRows][N] on the card (row 0 the anchor, the rest the mask token)
    std::vector<std::vector<float>> anchor; // per lane, host: the anchor's embedding row
    std::vector<float> mask;                // the mask token's embedding row
    std::function<void(int, float*)> embed;
    uint8_t* head = nullptr;
    uint64_t extra = 0;
    std::vector<int> taps;
    int lane_of(cudaStream_t cs) const {
        for (size_t i = 0; i < d.size(); ++i)
            if (d[i]->stream() == cs) return (int) i;
        return -1;
    }
};

Bridge::Bridge() : p_(new Impl) {}

Bridge::~Bridge() {
    if (!p_) return;
    if (p_->device >= 0) cudaSetDevice(p_->device);
    for (auto& dr : p_->d) dr.reset();   // (their streams and buffers first)
    for (float* s : p_->stage) if (s) cudaFree(s);
    if (p_->head) cudaFree(p_->head);
}

bool Bridge::load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes, int head_type,
                  std::function<void(int, float*)> embed, std::string& err) {
    Impl& I = *p_;
    I.device = device;
    I.embed = std::move(embed);
    // the ring log (host copies of the activation rows for a rebuild) is the main engine's way of resuming a conversation; the split starts a lane's ring over instead
#ifdef _WIN32
    if (!std::getenv("STRATA_DF2_RING_LOG")) _putenv_s("STRATA_DF2_RING_LOG", "0");
#else
    ::setenv("STRATA_DF2_RING_LOG", "0", 0);
#endif
    if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cannot select the card"; return false; }
    I.d.emplace_back(new Dflash2Drafter);
    Dflash2Drafter& parent = *I.d[0];
    if (!parent.load(pack, device, err)) return false;
    for (int i = 1; i < lanes; ++i) {
        I.d.emplace_back(new Dflash2Drafter);
        if (!I.d.back()->clone_alloc(parent, err)) return false;
    }
    const void* up_rows = head_rows;
    size_t up_rb = row_bytes;
    int eff_head_type = head_type;
    std::vector<uint8_t> q4_host;
#ifdef FNX_DF2_HAS_Q4_HEAD
    auto df2_q4_env = [] {
        const char* a = std::getenv("FNX_DF2_Q4_HEAD");
        if (a && a[0] == '1' && a[1] == '\0') return true;
        const char* b = std::getenv("STRATA_DF2_Q4_HEAD");
        return b && b[0] == '1' && b[1] == '\0';
    };
    if (eff_head_type != 2 && (parent.n_embd() % 32) == 0 && df2_q4_env()) {
        const size_t out_rb = (size_t) (parent.n_embd() / 32) * 18;
        if (out_rb < row_bytes) {
            q4_host.resize(vocab.size() * out_rb);
            std::vector<float> frow((size_t) parent.n_embd());
            bool qok = true;
            for (size_t r = 0; r < vocab.size(); ++r) {
                const void* src = static_cast<const uint8_t*>(head_rows) + r * row_bytes;
                if (!strata::quant::dequant_row((strata::quant::Type) eff_head_type, src, frow.data(), parent.n_embd())) {
                    qok = false;
                    break;
                }
                strata::quant::quantize_q4_0_ref(frow.data(), q4_host.data() + r * out_rb, parent.n_embd());
            }
            if (qok) {
                up_rows = q4_host.data();
                up_rb = out_rb;
                eff_head_type = 2;   // GGML_TYPE_Q4_0
                std::fprintf(stderr, "strata dflash2: Q4_0 draft head over %zu tokens (%.1f MiB, was %.1f MiB type %d)\n",
                             vocab.size(), (double) (vocab.size() * out_rb) / 1048576.0,
                             (double) (vocab.size() * row_bytes) / 1048576.0, head_type);
            }
        }
    }
#endif
    const size_t bytes = vocab.size() * up_rb;
    if (cudaMalloc((void**) &I.head, bytes) != cudaSuccess) { err = "dflash2: the draft head's rows do not fit"; return false; }
    if (cudaMemcpy(I.head, up_rows, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: the draft head's upload"; return false; }
    I.extra += bytes;
    const int N = parent.n_embd();
    I.mask.assign((size_t) N, 0.f);
    I.embed(parent.mask_token(), I.mask.data());
    Impl* ip = &I;
    auto fn = [ip](const int32_t*, int n, float* out, cudaStream_t cs) {
        const int lane = ip->lane_of(cs);
        const int L = lane < 0 ? 0 : lane;
        cudaMemcpyAsync(out, ip->stage[(size_t) L], (size_t) n * (size_t) (ip->mask.size()) * 4, cudaMemcpyDeviceToDevice, cs);
    };
    for (int i = 0; i < lanes; ++i) {
        float* s = nullptr;
        if (cudaMalloc((void**) &s, (size_t) kRows * (size_t) N * 4) != cudaSuccess) { err = "dflash2: the embedding staging does not fit"; return false; }
        I.extra += (size_t) kRows * (size_t) N * 4;
        std::vector<float> rows((size_t) kRows * (size_t) N);
        for (int r = 0; r < kRows; ++r) std::memcpy(rows.data() + (size_t) r * N, I.mask.data(), (size_t) N * 4);
        cudaMemcpy(s, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice);
        I.stage.push_back(s);
        I.anchor.emplace_back((size_t) N, 0.f);
    }
    if (!parent.bind_raw(fn, I.head, eff_head_type, (int64_t) vocab.size(), vocab, err)) return false;
    for (int i = 1; i < lanes; ++i)
        if (!I.d[(size_t) i]->clone_bind(parent, err)) return false;
    for (auto& dr : I.d) dr->set_max_drafts(kDrafts);
    I.taps = parent.tap_layers();
    return true;
}

int Bridge::device() const { return p_->device; }
int Bridge::lanes() const { return (int) p_->d.size(); }
const std::vector<int>& Bridge::tap_layers() const { return p_->taps; }
const std::string& Bridge::pack_tap() const {
    static const std::string kEmpty;
    return p_->d.empty() ? kEmpty : p_->d[0]->pack_tap();
}
const std::string& Bridge::pack_source() const {
    static const std::string kEmpty;
    return p_->d.empty() ? kEmpty : p_->d[0]->pack_source();
}

uint64_t Bridge::vram_bytes() const {
    uint64_t v = p_->extra;
    for (const auto& d : p_->d) v += d->vram_bytes();
    return v;
}

void Bridge::tap(const float* R, const float* bo, const float* inj, int rows, int slot, float* out, int64_t out_stride, void* stream) {
    strata::kernels::df2_tap_gr(R, 4 * kNEmbd, bo, kNEmbd, inj, 4, out + (size_t) slot * kNEmbd, out_stride, rows, kNEmbd, 4, stream);
}

void Bridge::tap_rows(const float* mixed, int rows, int slot, float* out, int64_t out_stride, void* stream) {
    strata::kernels::df2_tap_rows(mixed, out + (size_t) slot * kNEmbd, out_stride, kNEmbd, 1, rows, stream);
}

void Bridge::tap_rows_strided(const float* mixed, int rows, int stride, int slot, float* out, int64_t out_stride, void* stream) {
    strata::kernels::df2_tap_rows_strided(mixed, out + (size_t) slot * kNEmbd, out_stride, kNEmbd, 1, rows, stride, stream);
}

float* Bridge::landing(int lane) const { return p_->d[(size_t) lane]->landing(); }
void* Bridge::stream(int lane) const { return p_->d[(size_t) lane]->stream(); }

bool Bridge::context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    return p_->d[(size_t) lane]->context(taps_dev, n, pos0, err);
}

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err, const SampleSpec& ss) {
    Impl& I = *p_;
    cudaSetDevice(I.device);
    std::vector<float>& a = I.anchor[(size_t) lane];
    I.embed(anchor, a.data());
    // row 0 of the lane's block staging (the rest stays the mask row); ordered before the graph on the drafter's own stream
    if (cudaMemcpyAsync(I.stage[(size_t) lane], a.data(), a.size() * 4, cudaMemcpyHostToDevice, I.d[(size_t) lane]->stream()) != cudaSuccess) {
        err = "dflash2: the anchor's embedding upload";
        return false;
    }
    Dflash2Drafter& d = *I.d[(size_t) lane];
    Dflash2Drafter::SampleParams sp;
    sp.enabled = ss.enabled;
    sp.temp = ss.temp;
    sp.top_p = ss.top_p;
    sp.min_p = ss.min_p;
    sp.top_k = ss.top_k;
    for (int i = 0; i < kDrafts; ++i) sp.u[i] = ss.u[i];
    return d.draft_launch(d.landing(), n_new, pos0, anchor, err, sp);
}

bool Bridge::finish(int lane, int32_t* drafts, float* probs, std::string& err, int32_t* cand_toks, float* cand_scores) {
    return p_->d[(size_t) lane]->draft_finish(drafts, probs, err, cand_toks, cand_scores);
}
bool Bridge::draft_block_only(int lane, int64_t s, int anchor, int32_t* drafts, float* probs, std::string& err) {
    Impl& I = *p_;
    cudaSetDevice(I.device);
    std::vector<float>& a = I.anchor[(size_t) lane];
    I.embed(anchor, a.data());
    Dflash2Drafter& d = *I.d[(size_t) lane];
    if (cudaMemcpyAsync(I.stage[(size_t) lane], a.data(), a.size() * 4, cudaMemcpyHostToDevice, d.stream()) != cudaSuccess) {
        err = "dflash2: the chain2 anchor embedding upload";
        return false;
    }
    return d.draft_block_only(s, anchor, drafts, probs, err);
}

namespace {
void copy_tree16(const strata::spec::TreePlan16& src, Bridge::Tree16Result& dst) {
    dst.n_nodes = std::min(src.T, 16);
    for (int i = 0; i < dst.n_nodes; ++i) {
        dst.tok[i] = src.tok[i];
        dst.parent[i] = src.parent[i];
        dst.depth[i] = src.depth[i];
        dst.anc_mask[i] = src.anc_mask[i];
        dst.reach[i] = src.reach[i];
        dst.draft_p[i] = src.draft_p[i];
    }
}
}  // namespace

void Bridge::set_tree16_mode(bool on, bool tail_sink) {
    for (auto& d : p_->d) d->set_tree16_mode(on, tail_sink);
}
bool Bridge::last_tree16(int lane, Tree16Result& out) const {
    if (lane < 0 || (size_t) lane >= p_->d.size()) return false;
    strata::spec::TreePlan16 plan;
    p_->d[(size_t) lane]->last_tree16(plan);
    copy_tree16(plan, out);
    return out.n_nodes > 0;
}
bool Bridge::has_eagle_proj() const {
    return !p_->d.empty() && p_->d[0]->has_eagle_proj();
}
bool Bridge::draft_block_eagle(int lane, int64_t s_start, const int32_t* prefix_toks, int src_row0, int n_prefix,
                               int n_draft_kv, int32_t* drafts, float* probs, int& n_out, std::string& err) {
    return p_->d[(size_t) lane]->draft_block_eagle(s_start, prefix_toks, src_row0, n_prefix, n_draft_kv, drafts, probs, n_out, err);
}
bool Bridge::draft_block_2branch(int lane, int64_t s0, const int32_t* pfx0, int64_t s1, const int32_t* pfx1, int n_prefix,
                                 Tree16Result& out0, Tree16Result& out1, std::string& err,
                                 bool refresh_sparse_kv, bool use_eagle, int src_row0, int n_draft_kv) {
    strata::spec::TreePlan16 p0, p1;
    if (!p_->d[(size_t) lane]->draft_block_2branch(s0, pfx0, s1, pfx1, n_prefix, p0, p1, err,
                                                   refresh_sparse_kv, use_eagle, src_row0, n_draft_kv)) {
        return false;
    }
    copy_tree16(p0, out0);
    copy_tree16(p1, out1);
    return true;
}
bool Bridge::sparse_kv_enabled() const {
    return !p_->d.empty() && p_->d[0]->sparse_kv_enabled();
}
void Bridge::reset_long_pool(int lane, int prompt_stride) {
    p_->d[(size_t) lane]->reset_long_pool(prompt_stride);
}
bool Bridge::context_long(int lane, const float* taps_dev, int64_t n, int64_t pos0, int stride, std::string& err) {
    return p_->d[(size_t) lane]->context_long(taps_dev, n, pos0, stride, err);
}
void Bridge::set_qsa_sel(int lane, const int32_t* sel_row_dev, const int32_t* sel_count_dev, int sel_cap,
                         int cell_ncard, int cell_card, int cell_pool) {
    p_->d[(size_t) lane]->set_qsa_sel(sel_row_dev, sel_count_dev, sel_cap, cell_ncard, cell_card, cell_pool);
}
void Bridge::reset(int lane) { p_->d[(size_t) lane]->reset(); }
int64_t Bridge::ring_hi(int lane) const { return p_->d[(size_t) lane]->ring_hi(); }
void Bridge::set_max_drafts(int n) { for (auto& d : p_->d) d->set_max_drafts(n); }
double Bridge::ms_gpu(int lane) const { return p_->d[(size_t) lane]->ms_gpu; }
long Bridge::rounds(int lane) const { return (long) p_->d[(size_t) lane]->rounds; }

bool Bridge::prepare(std::string& err) {
    for (auto& d : p_->d)
        if (!d->prepare(d->landing(), err)) return false;
    return true;
}

}  // namespace df2
}  // namespace fnx
