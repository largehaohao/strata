// NemoChonk-Nano-95B-A7B dual-GPU GGUF loader & Bidirectional Swap-Pool MXFP4 ExpertCache.
#include "nc_model.hpp"
#include "nc_routing_prior.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <cuda_runtime.h>

namespace fnx::nc {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
    }
}

// fn(0) .. fn(n - 1) on this card's share of the CPU's threads. fn must not throw.
template <class F>
void parallel_for(int n, F fn) {
    const int threads = std::min(n, std::max(1, std::min(8, (int) std::thread::hardware_concurrency() / NCARD)));
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next.fetch_add(1)) < n;) fn(i); };
    std::vector<std::thread> th;
    for (int t = 1; t < threads; ++t) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

void* dev_alloc(NcCardW& cw, size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc((void**) &p, bytes), "cudaMalloc");
    cw.dev_allocs.push_back(p);
    cw.static_vram_bytes += bytes;
    return p;
}

float* upload_f32(NcCardW& cw, const fnx::Tensor& t, size_t offset_elems = 0, size_t count = 0) {
    if (t.type != fnx::T_F32) {
        throw std::runtime_error("nemochonk: expected F32 tensor for " + t.name);
    }
    const size_t total = (size_t) t.ne[0] * (size_t) t.nrows();
    if (offset_elems > total) {
        throw std::runtime_error("nemochonk: F32 slice offset out of range for " + t.name);
    }
    if (count == 0) count = total - offset_elems;
    if (offset_elems + count > total) {
        throw std::runtime_error("nemochonk: F32 slice count out of range for " + t.name);
    }
    const size_t bytes = count * sizeof(float);
    float* d = static_cast<float*>(dev_alloc(cw, bytes));
    ck(cudaMemcpy(d, t.data + offset_elems * sizeof(float), bytes, cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

uint16_t* upload_f32_as_f16(NcCardW& cw, const fnx::Tensor& t, size_t expect_elems = 0) {
    if (t.type != fnx::T_F32) {
        throw std::runtime_error("nemochonk: expected F32 tensor for " + t.name);
    }
    const size_t total = (size_t) t.ne[0] * (size_t) t.nrows();
    if (total == 0 || (expect_elems > 0 && total != expect_elems)) {
        throw std::runtime_error("nemochonk: unexpected F32 element count for " + t.name);
    }
    std::vector<uint16_t> h16(total);
    const float* src = reinterpret_cast<const float*>(t.data);
    for (size_t i = 0; i < total; ++i) {
        h16[i] = fp32_to_fp16_host(src[i]);
    }
    const size_t bytes = total * sizeof(uint16_t);
    uint16_t* d = static_cast<uint16_t*>(dev_alloc(cw, bytes));
    ck(cudaMemcpy(d, h16.data(), bytes, cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

HcVec3 read_hc_vec3(const fnx::Tensor& t) {
    if (t.type != fnx::T_F32 || t.ne[0] != HC) {
        throw std::runtime_error("nemochonk: expected F32[3] for " + t.name);
    }
    HcVec3 out{};
    std::memcpy(out.v, t.data, 3 * sizeof(float));
    return out;
}

float bf16_to_fp32_host(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

HcMix9 read_hc_mix9(const fnx::Tensor& t) {
    if (t.ne[0] != HC || t.ne[1] != HC) {
        throw std::runtime_error("nemochonk: expected [3,3] for " + t.name);
    }
    HcMix9 out{};
    if (t.type == fnx::T_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
        for (int i = 0; i < 9; ++i) out.m[i] = fp16_to_fp32_host(p[i]);
    } else if (t.type == fnx::T_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
        for (int i = 0; i < 9; ++i) out.m[i] = bf16_to_fp32_host(p[i]);
    } else if (t.type == fnx::T_F32) {
        std::memcpy(out.m, t.data, 9 * sizeof(float));
    } else {
        throw std::runtime_error("nemochonk: unsupported type for " + t.name);
    }
    return out;
}

// Repack raw interleaved Q8_0 rows [n_rows, n_cols] into 16B-aligned Split-Q8_0 (int8 q + uint16_t d)
Q8Split upload_q8_split_buf(NcCardW& cw, const uint8_t* raw, int n_rows, int n_cols, const char* name) {
    if (n_cols <= 0 || (n_cols % 32) != 0) {
        throw std::runtime_error(std::string("nemochonk: Q8Split n_cols must be multiple of 32 for ") + name);
    }
    const int nb = n_cols / 32;
    const size_t q_bytes = (size_t) n_rows * (size_t) n_cols;
    const size_t d_bytes = (size_t) n_rows * (size_t) nb * sizeof(uint16_t);
    const size_t raw_rb  = (size_t) nb * Q8_0_BLOCK_SIZE;

    const std::unique_ptr<int8_t[]> hq(new int8_t[q_bytes]);
    const std::unique_ptr<uint16_t[]> hd(new uint16_t[(size_t) n_rows * (size_t) nb]);
    const int part = std::max(1, (int) (((size_t) 1 << 20) / (size_t) n_cols));   // rows of about 1 MiB
    parallel_for((n_rows + part - 1) / part, [&](int i) {
        for (int r = i * part; r < std::min(n_rows, (i + 1) * part); ++r) {
            const uint8_t* src_row = raw + (size_t) r * raw_rb;
            int8_t* dst_q = hq.get() + (size_t) r * (size_t) n_cols;
            uint16_t* dst_d = hd.get() + (size_t) r * (size_t) nb;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = src_row + (size_t) b * Q8_0_BLOCK_SIZE;
                std::memcpy(&dst_d[b], blk, sizeof(uint16_t));
                std::memcpy(dst_q + (size_t) b * 32, blk + 2, 32);
            }
        }
    });

    Q8Split out;
    int8_t* dq = static_cast<int8_t*>(dev_alloc(cw, q_bytes));
    uint16_t* dd = static_cast<uint16_t*>(dev_alloc(cw, d_bytes));
    ck(cudaMemcpy(dq, hq.get(), q_bytes, cudaMemcpyHostToDevice), name);
    ck(cudaMemcpy(dd, hd.get(), d_bytes, cudaMemcpyHostToDevice), name);
    out.q = dq;
    out.d = dd;
    return out;
}

// Upload contiguous row slice [row0, row0 + n_rows) of a Q8_0 2D tensor [n_in, n_out_full] as Split-Q8_0
Q8Split upload_q8_rows(NcCardW& cw, const fnx::Tensor& t, int row0, int n_rows) {
    if (t.type != fnx::T_Q8_0) {
        throw std::runtime_error("nemochonk: expected Q8_0 tensor for " + t.name);
    }
    if (row0 < 0 || n_rows <= 0 || (int64_t) (row0 + n_rows) > t.nrows()) {
        throw std::runtime_error("nemochonk: Q8_0 row slice out of bounds for " + t.name);
    }
    const size_t rb = t.row_bytes();
    return upload_q8_split_buf(cw, t.data + (size_t) row0 * rb, n_rows, (int) t.ne[0], t.name.c_str());
}

// Upload column slice [col0, col0 + n_cols) of a Q8_0 2D tensor [n_in_full, n_out] as Split-Q8_0
Q8Split upload_q8_cols(NcCardW& cw, const fnx::Tensor& t, int col0, int n_cols) {
    if (t.type != fnx::T_Q8_0) {
        throw std::runtime_error("nemochonk: expected Q8_0 tensor for " + t.name);
    }
    if (col0 < 0 || n_cols <= 0 || (col0 % 32) != 0 || (n_cols % 32) != 0 || (int64_t) (col0 + n_cols) > t.ne[0]) {
        throw std::runtime_error("nemochonk: Q8_0 col slice out of bounds for " + t.name);
    }
    const int n_rows = (int) t.ne[1];
    const size_t src_rb = t.row_bytes();
    const size_t dst_rb = (size_t) (n_cols / 32) * Q8_0_BLOCK_SIZE;
    const size_t col_byte_off = (size_t) (col0 / 32) * Q8_0_BLOCK_SIZE;
    std::vector<uint8_t> tmp((size_t) n_rows * dst_rb);
    for (int r = 0; r < n_rows; ++r) {
        std::memcpy(tmp.data() + (size_t) r * dst_rb,
                    t.data + (size_t) r * src_rb + col_byte_off,
                    dst_rb);
    }
    return upload_q8_split_buf(cw, tmp.data(), n_rows, n_cols, t.name.c_str());
}

// Upload stepped head slice for GDP tensors ordered (step j in 0..GDP_R-1, head h in 0..GDP_H-1, elem in 0..stride-1)
Q8Split upload_q8_gdp_stepped(NcCardW& cw, const fnx::Tensor& t, int card, int rows_per_head) {
    if (t.type != fnx::T_Q8_0) {
        throw std::runtime_error("nemochonk: expected Q8_0 tensor for " + t.name);
    }
    const int64_t expect_rows = (int64_t) GDP_R * GDP_H * rows_per_head;
    if (t.nrows() != expect_rows) {
        throw std::runtime_error("nemochonk: unexpected GDP stepped row count for " + t.name);
    }
    const size_t rb = t.row_bytes();
    const int dst_rows = GDP_R * GDP_H_CARD * rows_per_head;
    std::vector<uint8_t> tmp((size_t) dst_rows * rb);
    const int head0 = card * GDP_H_CARD;
    for (int j = 0; j < GDP_R; ++j) {
        const int src_row0 = (j * GDP_H + head0) * rows_per_head;
        const int dst_row0 = (j * GDP_H_CARD) * rows_per_head;
        const size_t chunk_bytes = (size_t) (GDP_H_CARD * rows_per_head) * rb;
        std::memcpy(tmp.data() + (size_t) dst_row0 * rb,
                    t.data + (size_t) src_row0 * rb,
                    chunk_bytes);
    }
    return upload_q8_split_buf(cw, tmp.data(), dst_rows, (int) t.ne[0], t.name.c_str());
}

// Slice GDP ssm_conv1d [4, 16896] F32 to local channels [4, GDP_C_CARD]
float* upload_gdp_conv1d(NcCardW& cw, const fnx::Tensor& t, int card) {
    const int64_t full_channels = (int64_t) GDP_H * (GDP_D + GDP_R * (GDP_D + GDP_V));
    if (t.type != fnx::T_F32 || t.ne[0] != GDP_K || t.ne[1] != full_channels) {
        throw std::runtime_error("nemochonk: expected F32[4, 16896] for " + t.name);
    }
    const float* src = reinterpret_cast<const float*>(t.data);
    std::vector<float> tmp((size_t) GDP_C_CARD * GDP_K);
    const int head0 = card * GDP_H_CARD;
    int dst_c = 0;

    // 1. Q channels: [GDP_H, GDP_D]
    for (int h = 0; h < GDP_H_CARD; ++h) {
        const int src_c = (head0 + h) * GDP_D;
        std::memcpy(tmp.data() + (size_t) dst_c * GDP_K,
                    src + (size_t) src_c * GDP_K,
                    (size_t) GDP_D * GDP_K * sizeof(float));
        dst_c += GDP_D;
    }
    // 2. K channels: base = GDP_H * GDP_D, layout [GDP_R, GDP_H, GDP_D]
    const int k_base = GDP_H * GDP_D;
    for (int j = 0; j < GDP_R; ++j) {
        for (int h = 0; h < GDP_H_CARD; ++h) {
            const int src_c = k_base + (j * GDP_H + head0 + h) * GDP_D;
            std::memcpy(tmp.data() + (size_t) dst_c * GDP_K,
                        src + (size_t) src_c * GDP_K,
                        (size_t) GDP_D * GDP_K * sizeof(float));
            dst_c += GDP_D;
        }
    }
    // 3. V channels: base = GDP_H * GDP_D * (1 + GDP_R), layout [GDP_R, GDP_H, GDP_V]
    const int v_base = GDP_H * GDP_D * (1 + GDP_R);
    for (int j = 0; j < GDP_R; ++j) {
        for (int h = 0; h < GDP_H_CARD; ++h) {
            const int src_c = v_base + (j * GDP_H + head0 + h) * GDP_V;
            std::memcpy(tmp.data() + (size_t) dst_c * GDP_K,
                        src + (size_t) src_c * GDP_K,
                        (size_t) GDP_V * GDP_K * sizeof(float));
            dst_c += GDP_V;
        }
    }
    if (dst_c != GDP_C_CARD) {
        throw std::runtime_error("nemochonk: conv1d channel slice mismatch");
    }
    float* d = static_cast<float*>(dev_alloc(cw, tmp.size() * sizeof(float)));
    ck(cudaMemcpy(d, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), t.name.c_str());
    return d;
}

// Repack one expert's Up + Down MXFP4 slices into Split-MXFP4 layout (contiguous 16B-aligned qs, then E8M0 scales)
void repack_mxfp4_expert_split(
    const uint8_t* src_up,
    const uint8_t* src_dn,
    size_t full_dn_row_bytes,
    size_t dn_col_byte_off,
    char* dst_slot) {
    uint8_t* up_qs = reinterpret_cast<uint8_t*>(dst_slot);
    uint8_t* up_sc = up_qs + EXP_UP_QS_BYTES;
    for (int r = 0; r < FF_EXP_CARD; ++r) {
        const uint8_t* row_in = src_up + (size_t) r * EXP_UP_ROW_BYTES;
        uint8_t* qs_out = up_qs + (size_t) r * EXP_UP_QS_ROW_BYTES;
        uint8_t* sc_out = up_sc + (size_t) r * EXP_UP_NB;
        for (int b = 0; b < EXP_UP_NB; ++b) {
            const uint8_t* blk = row_in + (size_t) b * MXFP4_BLOCK_SIZE;
            sc_out[b] = blk[0];
            std::memcpy(qs_out + (size_t) b * 16, blk + 1, 16);
        }
    }

    uint8_t* dn_qs = reinterpret_cast<uint8_t*>(dst_slot + EXP_UP_BYTES);
    uint8_t* dn_sc = dn_qs + EXP_DN_QS_BYTES;
    for (int r = 0; r < MOE_LATENT; ++r) {
        const uint8_t* row_in = src_dn + (size_t) r * full_dn_row_bytes + dn_col_byte_off;
        uint8_t* qs_out = dn_qs + (size_t) r * EXP_DN_QS_ROW_BYTES;
        uint8_t* sc_out = dn_sc + (size_t) r * EXP_DN_NB;
        for (int b = 0; b < EXP_DN_NB; ++b) {
            const uint8_t* blk = row_in + (size_t) b * MXFP4_BLOCK_SIZE;
            sc_out[b] = blk[0];
            std::memcpy(qs_out + (size_t) b * 16, blk + 1, 16);
        }
    }
}

// One MoE layer's routed experts in the file, and this card's part of each in the engine's layout
struct ExpertSource {
    const fnx::Tensor& up;
    const fnx::Tensor& dn;
    int card;

    ExpertSource(const fnx::Tensor& up_, const fnx::Tensor& dn_, int card_) : up(up_), dn(dn_), card(card_) {
        if (up.type != fnx::T_MXFP4 || dn.type != fnx::T_MXFP4) {
            throw std::runtime_error("nemochonk: expected MXFP4 routed experts in " + up.name);
        }
        if (up.ne[0] != MOE_LATENT || up.ne[1] != FF_EXP || up.ne[2] != NEXP ||
            dn.ne[0] != FF_EXP || dn.ne[1] != MOE_LATENT || dn.ne[2] != NEXP) {
            throw std::runtime_error("nemochonk: unexpected routed expert tensor shape in " + up.name);
        }
    }
    void repack(int e, char* dst_slot) const {
        const size_t dn_row_bytes = (size_t) (FF_EXP / QK_MXFP4_NC) * MXFP4_BLOCK_SIZE;
        const size_t first_row = (size_t) e * FF_EXP + (size_t) card * FF_EXP_CARD;
        repack_mxfp4_expert_split(up.data + first_row * EXP_UP_ROW_BYTES, dn.data + (size_t) e * MOE_LATENT * dn_row_bytes,
                                  dn_row_bytes, (size_t) (card * FF_EXP_CARD / QK_MXFP4_NC) * MXFP4_BLOCK_SIZE, dst_slot);
    }
};

// Writes experts into consecutive slots. VRAM slots go through two pinned buffers: one is repacked while the other is on its way.
class ExpertPlacer {
public:
    ExpertPlacer() {
        try {
            for (Buf& b : buf_) {
                ck(cudaHostAlloc((void**) &b.p, (size_t) BATCH * EXP_SLOT_BYTES, cudaHostAllocDefault), "cudaHostAlloc(expert staging)");
                ck(cudaStreamCreate(&b.s), "cudaStreamCreate(expert staging)");
            }
        } catch (...) {
            release();
            throw;
        }
    }
    ~ExpertPlacer() { release(); }
    ExpertPlacer(const ExpertPlacer&) = delete;
    ExpertPlacer& operator=(const ExpertPlacer&) = delete;

    void to_host(const ExpertSource& src, const std::vector<int>& experts, char* slots) {
        parallel_for((int) experts.size(), [&](int i) { src.repack(experts[(size_t) i], slots + (size_t) i * EXP_SLOT_BYTES); });
    }
    // src is no longer read once this returns; the slots are filled after finish()
    void to_vram(const ExpertSource& src, const std::vector<int>& experts, char* slots) {
        for (size_t at = 0; at < experts.size(); at += BATCH) {
            const int n = (int) std::min<size_t>(BATCH, experts.size() - at);
            Buf& b = buf_[turn_ ^= 1];
            ck(cudaStreamSynchronize(b.s), "expert upload");
            parallel_for(n, [&](int i) { src.repack(experts[at + (size_t) i], b.p + (size_t) i * EXP_SLOT_BYTES); });
            ck(cudaMemcpyAsync(slots + at * EXP_SLOT_BYTES, b.p, (size_t) n * EXP_SLOT_BYTES, cudaMemcpyHostToDevice, b.s), "expert upload");
        }
    }
    void finish() {
        for (Buf& b : buf_) ck(cudaStreamSynchronize(b.s), "expert upload");
    }

private:
    static constexpr int BATCH = 32;   // 51 MiB
    struct Buf {
        char* p = nullptr;
        cudaStream_t s = nullptr;
    };
    Buf buf_[2];
    int turn_ = 0;
    void release() noexcept {
        for (Buf& b : buf_) {
            if (b.s) { (void) cudaStreamSynchronize(b.s); (void) cudaStreamDestroy(b.s); }
            if (b.p) (void) cudaFreeHost(b.p);
        }
    }
};

// The model file's tensors in the order load_card uses them
constexpr int HEAD_GROUP = 0;                                              // the embedding and the output head
constexpr int layer_group(int l) { return 1 + l; }                         // layer l without its routed experts
constexpr int expert_group(int moe_idx) { return 1 + NL + moe_idx; }

std::vector<fnx::Stager::Group> model_groups(const fnx::Gguf& g, const NcArch& arch) {
    std::vector<fnx::Stager::Group> gs((size_t) expert_group(arch.n_moe_layers));
    gs[HEAD_GROUP].names = {"token_embd.weight", "output_norm.weight", "output.weight", "hc_head_read.weight"};
    for (const auto& kv : g.tensors()) {
        int l = -1, n = 0;
        if (std::sscanf(kv.first.c_str(), "blk.%d.%n", &l, &n) != 1 || n == 0 || l < 0 || l >= NL) continue;
        const bool experts = arch.layers[l].ffn_exp > 0 && kv.first.find("_exps.") != std::string::npos;
        gs[(size_t) (experts ? expert_group(arch.layers[l].moe_idx) : layer_group(l))].names.push_back(kv.first);
    }
    return gs;
}

std::vector<fnx::Stager::Group> mtp_groups(const fnx::Gguf& g) {
    std::vector<fnx::Stager::Group> gs(2);
    for (const auto& kv : g.tensors()) gs[kv.first.find("_exps.") != std::string::npos ? 1 : 0].names.push_back(kv.first);
    return gs;
}

long env_long(const char* name, long def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return std::strtol(v, nullptr, 10);
}

}  // namespace

void NcModel::check_ecache_invariants(const NcExpertCache& ec) {
    if (ec.total_experts <= 0) return;
    if ((int) ec.exp_to_vslot.size() != ec.total_experts ||
        (int) ec.exp_to_hslot.size() != ec.total_experts ||
        (int) ec.slot_to_exp.size() != ec.n_vram_slots ||
        (int) ec.slot_ref.size() != ec.n_vram_slots) {
        throw std::runtime_error("nemochonk: ExpertCache metadata size mismatch");
    }
    int v_seen = 0, h_seen = 0;
    std::vector<uint8_t> v_used((size_t) ec.n_vram_slots, 0);
    std::vector<uint8_t> h_used((size_t) ec.n_host_slots, 0);
    for (int ge = 0; ge < ec.total_experts; ++ge) {
        const int vs = ec.exp_to_vslot[(size_t) ge];
        const int hs = ec.exp_to_hslot[(size_t) ge];
        const bool in_v = (vs >= 0);
        const bool in_h = (hs >= 0);
        if (in_v == in_h) {
            throw std::runtime_error("nemochonk: invariant violated: expert " + std::to_string(ge) +
                                     " vslot=" + std::to_string(vs) + " hslot=" + std::to_string(hs));
        }
        if (in_v) {
            if (vs >= ec.n_vram_slots || v_used[(size_t) vs] || ec.slot_to_exp[(size_t) vs] != ge) {
                throw std::runtime_error("nemochonk: invariant violated: duplicate/bad vslot for expert " + std::to_string(ge));
            }
            v_used[(size_t) vs] = 1;
            v_seen++;
        } else {
            if (hs >= ec.n_host_slots || h_used[(size_t) hs] || hs == ec.free_hslot) {
                throw std::runtime_error("nemochonk: invariant violated: duplicate/bad hslot for expert " + std::to_string(ge));
            }
            h_used[(size_t) hs] = 1;
            h_seen++;
        }
    }
    if (v_seen != ec.n_vram_slots || v_seen + h_seen != ec.total_experts) {
        throw std::runtime_error("nemochonk: invariant violated: expert slot count mismatch");
    }
    int lent_seen = 0;
    for (int ge = 0; ge < ec.total_experts; ++ge) {
        const int ls = ec.lent_slot(ge);
        if (ls < 0) continue;
        if (ls >= (int) ec.lent_to_exp.size() || ec.lent_to_exp[(size_t) ls] != ge || ec.exp_to_hslot[(size_t) ge] < 0 ||
            ec.h_ep_up[ge] != ec.lent_pool + (size_t) ls * EXP_SLOT_BYTES) {
            throw std::runtime_error("nemochonk: invariant violated: bad lent slot for expert " + std::to_string(ge));
        }
        ++lent_seen;
    }
    if (lent_seen != ec.n_lent_used.load()) {
        throw std::runtime_error("nemochonk: invariant violated: lent slot count mismatch");
    }
}

void NcModel::parse_arch(const fnx::Gguf& g) {
    const std::string arch_name = g.has("general.architecture") ? g.s("general.architecture") : "";
    if (arch_name != "nemochonk") {
        throw std::runtime_error("strata-split-nemochonk: expected general.architecture=nemochonk, got '" + arch_name + "'");
    }
    const int64_t n_layer = g.i("nemochonk.block_count");
    const int64_t n_embd  = g.i("nemochonk.embedding_length");
    const int64_t n_exp   = g.i("nemochonk.expert_count");
    const int64_t n_used  = g.i("nemochonk.expert_used_count");
    const int64_t latent  = g.i("nemochonk.moe_latent_size");
    const int64_t hc      = g.i("nemochonk.hyper_connection.count");
    if (n_layer != NL || n_embd != N || n_exp != NEXP || n_used != TOPK || latent != MOE_LATENT || hc != HC) {
        throw std::runtime_error("strata-split-nemochonk: GGUF geometry does not match NemoChonk-Nano-95B-A7B");
    }

    arch_.rms_eps      = (float) g.num("nemochonk.attention.layer_norm_rms_epsilon");
    arch_.ln_eps       = (float) g.num("nemochonk.attention.layer_norm_epsilon");
    arch_.expert_scale = (float) g.num("nemochonk.expert_weights_scale");
    arch_.expert_norm  = g.has("nemochonk.expert_weights_norm") ? (g.i("nemochonk.expert_weights_norm") != 0) : true;
    if (g.has("nemochonk.router_bias_space")) {
        arch_.router_bias_on_logits = (g.s("nemochonk.router_bias_space") == "logit");
    }
    if (g.has("nemochonk.ssm.decay_min")) {
        arch_.ssm_decay_min = (float) g.num("nemochonk.ssm.decay_min");
    }
    if (g.has("tokenizer.ggml.bos_token_id")) bos_id_ = (int) g.i("tokenizer.ggml.bos_token_id");
    if (g.has("tokenizer.ggml.eos_token_id")) eos_id_ = (int) g.i("tokenizer.ggml.eos_token_id");

    const auto kv_heads = g.ia("nemochonk.attention.head_count_kv");
    const auto ff_dense = g.ia("nemochonk.feed_forward_length");
    const auto ff_exp   = g.ia("nemochonk.expert_feed_forward_length");
    if ((int) kv_heads.size() != NL || (int) ff_dense.size() != NL || (int) ff_exp.size() != NL) {
        throw std::runtime_error("strata-split-nemochonk: layer array metadata length mismatch");
    }

    arch_.n_attn_layers = 0;
    arch_.n_gdp_layers  = 0;
    arch_.n_moe_layers  = 0;
    for (int l = 0; l < NL; ++l) {
        auto& m = arch_.layers[l];
        m.is_attn   = (kv_heads[(size_t) l] > 0);
        m.ffn_dense = (int) ff_dense[(size_t) l];
        m.ffn_exp   = (int) ff_exp[(size_t) l];
        if (m.is_attn) {
            m.attn_idx = arch_.n_attn_layers++;
        } else {
            m.gdp_idx = arch_.n_gdp_layers++;
        }
        if (m.ffn_exp > 0) {
            m.moe_idx = arch_.n_moe_layers++;
        }
    }
    std::fprintf(stderr, "nemochonk: arch verified (%d layers: %d MQA+Indexer, %d GDP, %d MoE, bos=%d, eos=%d)\n",
                 NL, arch_.n_attn_layers, arch_.n_gdp_layers, arch_.n_moe_layers, bos_id_, eos_id_);
}

void NcModel::block_unnamed_control_ids(const NcCardW& card0) {
    static_assert(N_CONTROL_IDS <= VOCAB_CARD, "card 0 must hold all control tokens");
    const std::vector<uint16_t> nan_row((size_t) (N / 32), (uint16_t) 0x7E00);   // fp16 NaN as the scale of each block
    ck(cudaSetDevice(card0.dev), "cudaSetDevice(control ids)");
    for (int id = 0; id < N_CONTROL_IDS; ++id) {
        if (!is_unnamed_control_id(id)) continue;
        ck(cudaMemcpy(const_cast<uint16_t*>(card0.output_w.d) + (size_t) id * nan_row.size(), nan_row.data(),
                      nan_row.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "control ids");
    }
}

void NcModel::load_card(int c, fnx::Stager& g, int max_ctx, fnx::Stager* mtp_g, size_t min_pass_bytes) {
    NcCardW& cw = cards_[c];
    ck(cudaSetDevice(cw.dev), "cudaSetDevice");

    // 1. Global head weights, and this card's share of copying the token embedding to host memory
    const fnx::Tensor& embd = g.t(HEAD_GROUP, "token_embd.weight");
    const size_t embd_0 = embd.nbytes / NCARD * (size_t) c, embd_1 = c == NCARD - 1 ? embd.nbytes : embd.nbytes / NCARD * (size_t) (c + 1);
    std::memcpy(embd_host_ + embd_0, embd.data + embd_0, embd_1 - embd_0);
    cw.output_norm  = upload_f32(cw, g.t(HEAD_GROUP, "output_norm.weight"));
    cw.output_w     = upload_q8_rows(cw, g.t(HEAD_GROUP, "output.weight"), c * VOCAB_CARD, VOCAB_CARD);
    if (c == 0) block_unnamed_control_ids(cw);
    cw.hc_head_read = read_hc_vec3(g.t(HEAD_GROUP, "hc_head_read.weight"));
    g.done(HEAD_GROUP);

    // 2. Per-layer dense/attention/GDP/router/shared weights (Split-Q8_0)
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        NcLayerW& lw = cw.L[l];
        const NcLayerMeta& lm = arch_.layers[l];

        lw.attn_norm     = upload_f32(cw, g.t(layer_group(l), p + "attn_norm.weight"));
        lw.hc_attn_read  = read_hc_vec3(g.t(layer_group(l), p + "hc_attn_read.weight"));
        lw.hc_attn_write = read_hc_vec3(g.t(layer_group(l), p + "hc_attn_write.weight"));
        lw.hc_attn_mix   = read_hc_mix9(g.t(layer_group(l), p + "hc_attn_mix.weight"));

        if (lm.is_attn) {
            lw.mqa_wq = upload_q8_rows(cw, g.t(layer_group(l), p + "attn_q.weight"), c * N_HEAD_CARD * HD, N_HEAD_CARD * HD);
            lw.mqa_wk = upload_q8_rows(cw, g.t(layer_group(l), p + "attn_k.weight"), 0, HD);
            lw.mqa_wv = upload_q8_rows(cw, g.t(layer_group(l), p + "attn_v.weight"), 0, HD);
            lw.mqa_wo = upload_q8_cols(cw, g.t(layer_group(l), p + "attn_output.weight"), c * N_HEAD_CARD * HD, N_HEAD_CARD * HD);

            lw.idx_q_norm   = upload_f32(cw, g.t(layer_group(l), p + "indexer.q_norm.weight"));
            lw.idx_q_norm_b = upload_f32(cw, g.t(layer_group(l), p + "indexer.q_norm.bias"));
            lw.idx_k_norm   = upload_f32(cw, g.t(layer_group(l), p + "indexer.k_norm.weight"));
            lw.idx_k_norm_b = upload_f32(cw, g.t(layer_group(l), p + "indexer.k_norm.bias"));
            lw.idx_wq_b     = upload_q8_rows(cw, g.t(layer_group(l), p + "indexer.attn_q_b.weight"), 0, IDX_HEADS * IDX_DIM);
            lw.idx_wk       = upload_q8_rows(cw, g.t(layer_group(l), p + "indexer.attn_k.weight"), 0, IDX_DIM);
            lw.idx_proj     = upload_q8_rows(cw, g.t(layer_group(l), p + "indexer.proj.weight"), 0, IDX_HEADS);
        } else {
            lw.gdp_wq       = upload_q8_rows(cw, g.t(layer_group(l), p + "attn_q.weight"), c * GDP_H_CARD * GDP_D, GDP_H_CARD * GDP_D);
            lw.gdp_wk       = upload_q8_gdp_stepped(cw, g.t(layer_group(l), p + "attn_k.weight"), c, GDP_D);
            lw.gdp_wv       = upload_q8_gdp_stepped(cw, g.t(layer_group(l), p + "attn_v.weight"), c, GDP_V);
            lw.gdp_wg       = upload_q8_rows(cw, g.t(layer_group(l), p + "attn_gate.weight"), c * GDP_H_CARD * GDP_V, GDP_H_CARD * GDP_V);
            lw.gdp_wo       = upload_q8_cols(cw, g.t(layer_group(l), p + "attn_output.weight"), c * GDP_H_CARD * GDP_V, GDP_H_CARD * GDP_V);
            lw.gdp_alpha    = upload_q8_rows(cw, g.t(layer_group(l), p + "ssm_alpha.weight"), c * GDP_H_CARD, GDP_H_CARD);
            lw.gdp_beta     = upload_q8_gdp_stepped(cw, g.t(layer_group(l), p + "ssm_beta.weight"), c, 1);
            lw.gdp_conv1d   = upload_gdp_conv1d(cw, g.t(layer_group(l), p + "ssm_conv1d.weight"), c);
            lw.gdp_ssm_a    = upload_f32(cw, g.t(layer_group(l), p + "ssm_a.weight"), (size_t) c * GDP_H_CARD, GDP_H_CARD);
            lw.gdp_dt_b     = upload_f32(cw, g.t(layer_group(l), p + "ssm_dt.bias"), (size_t) c * GDP_H_CARD, GDP_H_CARD);
            lw.gdp_ssm_norm = upload_f32(cw, g.t(layer_group(l), p + "ssm_norm.weight"), (size_t) c * GDP_H_CARD * GDP_V, GDP_H_CARD * GDP_V);
        }

        if (lm.ffn_dense > 0 || lm.ffn_exp > 0) {
            lw.ffn_norm     = upload_f32(cw, g.t(layer_group(l), p + "ffn_norm.weight"));
            lw.hc_ffn_read  = read_hc_vec3(g.t(layer_group(l), p + "hc_ffn_read.weight"));
            lw.hc_ffn_write = read_hc_vec3(g.t(layer_group(l), p + "hc_ffn_write.weight"));
            lw.hc_ffn_mix   = read_hc_mix9(g.t(layer_group(l), p + "hc_ffn_mix.weight"));
        }

        if (lm.ffn_dense > 0) {
            lw.ffn_up   = upload_q8_rows(cw, g.t(layer_group(l), p + "ffn_up.weight"), c * FF_DENSE_CARD, FF_DENSE_CARD);
            lw.ffn_down = upload_q8_cols(cw, g.t(layer_group(l), p + "ffn_down.weight"), c * FF_DENSE_CARD, FF_DENSE_CARD);
        } else if (lm.ffn_exp > 0) {
            lw.hc_moe_read      = read_hc_vec3(g.t(layer_group(l), p + "hc_moe_read.weight"));
            lw.ffn_pre_exp_norm = upload_f32(cw, g.t(layer_group(l), p + "ffn_pre_exp_norm.weight"));
            lw.ffn_routed_norm  = upload_f32(cw, g.t(layer_group(l), p + "ffn_routed_norm.weight"));
            lw.ffn_gate_inp     = upload_f32_as_f16(cw, g.t(layer_group(l), p + "ffn_gate_inp.weight"), (size_t) NEXP * N);
            lw.exp_probs_b      = upload_f32(cw, g.t(layer_group(l), p + "exp_probs_b.bias"));
            lw.ffn_latent_down  = upload_q8_rows(cw, g.t(layer_group(l), p + "ffn_latent_down.weight"), 0, MOE_LATENT);
            lw.ffn_latent_up    = upload_q8_rows(cw, g.t(layer_group(l), p + "ffn_latent_up.weight"), 0, N);
            lw.ffn_up_shexp     = upload_q8_rows(cw, g.t(layer_group(l), p + "ffn_up_shexp.weight"), c * FF_SH_CARD, FF_SH_CARD);
            lw.ffn_down_shexp   = upload_q8_cols(cw, g.t(layer_group(l), p + "ffn_down_shexp.weight"), c * FF_SH_CARD, FF_SH_CARD);
        }
        g.done(layer_group(l));
    }

    // 3. Bidirectional Swap-Pool for Split-MXFP4 routed experts (stays well within AMD TTM GTT cap!)
    NcExpertCache& ec = cw.ecache;
    ec.total_experts  = arch_.n_moe_layers * NEXP;
    ec.promote_on     = (env_long("FNX_EXPERT_PROMOTE", 1) != 0);
    ec.promote_thresh = (int) std::max<long>(1, env_long("FNX_EXPERT_PROMOTE_THRESH", 2));
    ec.max_swaps_step = (int) std::max<long>(0, env_long("FNX_EXPERT_MAX_SWAPS", 1));

    // Compute exact VRAM budget AFTER all static weights are allocated (Split-Q8 KV + Indexer K + Unified Arena)
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const size_t kv_per_layer_raw[6] = {
        (size_t) max_ctx * HD,
        (size_t) max_ctx * (HD / 32) * sizeof(uint16_t),
        (size_t) max_ctx * HD,
        (size_t) max_ctx * (HD / 32) * sizeof(uint16_t),
        (size_t) max_ctx * IDX_DIM,
        (size_t) max_ctx * (IDX_DIM / 32) * sizeof(uint16_t),
    };
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    const bool est_elastic_kv = (env_long("FNX_ELASTIC_KV", 1) != 0);
#else
    const bool est_elastic_kv = false;
#endif
    size_t kv_layer_est = 0;
    for (size_t b : kv_per_layer_raw) {
        if (est_elastic_kv) {
            constexpr size_t G = (size_t) 2 << 20;
            kv_layer_est += (b + G - 1) / G * G;
        } else {
            kv_layer_est += b;
        }
    }
    const size_t kv_est_bytes = (size_t) arch_.n_attn_layers * kv_layer_est;
    // Live + verify/checkpoint backup GDP state + per-step verify replay saves (qkv, alpha, beta)
    const size_t gdp_state_one = (size_t) arch_.n_gdp_layers *
                                 ((size_t) 3 * GDP_C_CARD + (size_t) GDP_H_CARD * GDP_D * GDP_V) * sizeof(float);
    const size_t gdp_save_bytes = (size_t) arch_.n_gdp_layers * (size_t) MAX_VERIFY_B *
                                  ((size_t) GDP_C_CARD + (size_t) GDP_H_CARD * (1 + GDP_R)) * sizeof(float);
    const size_t gdp_est_bytes = 2 * gdp_state_one + gdp_save_bytes;
    const size_t idx_pages = ((size_t) max_ctx + IDX_ENV_PAGE - 1) / IDX_ENV_PAGE;
    const size_t layout_a_est = ((size_t) 87 << 20) + (size_t) MAX_VERIFY_B * idx_pages * sizeof(float)
                                + (size_t) IDX_SUB_B * (size_t) max_ctx * sizeof(float);
    const size_t arena_branch_est = std::max<size_t>((size_t) 136 << 20,
                                                     (layout_a_est + (((size_t) 1 << 20) - 1)) & ~(((size_t) 1 << 20) - 1));
    // Per-lane fixed allocations: streams(72) + cur(24) + shortcut(24) + upd(30) + act_xq/xd(7) + x_f16(24) + p2p(15) + misc/blas(18)
    const size_t lane_est_bytes = arena_branch_est + ((size_t) 214 << 20);
    const size_t idx_env_est = (size_t) arch_.n_attn_layers * 2 * idx_pages * IDX_DIM * sizeof(uint16_t);
    const size_t lanes_est_bytes = (env_long("FNX_PREFILL_PAIR", nc_fast_paths() ? 1 : 0) != 0 ? 2 : 1) * lane_est_bytes;
    size_t scratch_est_bytes = lanes_est_bytes + idx_env_est + ((size_t) 10 << 20);
    if (min_pass_bytes > 0) {   // with one lane its buffers may not fill the block they start with
        const size_t with_block = min_pass_bytes + lane_est_bytes / 2;
        if (with_block > lanes_est_bytes) scratch_est_bytes += with_block - lanes_est_bytes;
    }
    const size_t reserve_mib  = (size_t) std::max<long>(128, env_long("FNX_EXPERT_RESERVE_MIB", 256));
    const size_t base_reserve_b = kv_est_bytes + gdp_est_bytes + scratch_est_bytes + (reserve_mib << 20);
    size_t mtp_reserve_b = 0;
    int mtp_vram_slots = 0;
    if (mtp_g) {
        const size_t mtp_kv_est = (size_t) max_ctx *
                                  ((size_t) (2 * HD + IDX_DIM) + (size_t) (2 * (HD / 32) + (IDX_DIM / 32)) * sizeof(uint16_t));
        const size_t mtp_static_est  = (size_t) 64 << 20;
        size_t mtp_scratch_est = (size_t) 4 << 20;
        if (NCARD == 2 && c == 1 && env_long("FNX_MTP_SPLIT_HEAD", 0) != 0) {
            const long dv = std::max<long>(0, std::min<long>(VOCAB, env_long("FNX_MTP_DRAFT_VOCAB", 32768)));
            if (dv <= VOCAB_CARD) {
                const size_t moved_rows = (size_t) (dv / 64 * 32);
                mtp_scratch_est += moved_rows * ((size_t) N + (size_t) (N / 32) * sizeof(uint16_t));
            }
        }
        const size_t base_with_mtp = base_reserve_b + mtp_kv_est + mtp_static_est + mtp_scratch_est;
        const size_t avail_for_mtp = (free_b > base_with_mtp) ? (free_b - base_with_mtp) : 0;
        const int max_mtp_slots = (int) std::min<size_t>((size_t) NEXP, avail_for_mtp / EXP_SLOT_BYTES);
        mtp_vram_slots = (int) std::max<long>(0, std::min<long>(max_mtp_slots, env_long("FNX_MTP_EXPERT_VRAM_SLOTS", NEXP)));
        mtp_reserve_b = mtp_kv_est + mtp_static_est + mtp_scratch_est + (size_t) mtp_vram_slots * EXP_SLOT_BYTES;
    }
    const size_t reserve_b = base_reserve_b + mtp_reserve_b;

    size_t vram_budget = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
    const long override_gib = env_long("FNX_EXPERT_VRAM_GIB", -1);
    if (override_gib >= 0) {
        vram_budget = std::min(vram_budget, (size_t) override_gib << 30);
    }
    ec.n_vram_slots = (int) std::min<size_t>((size_t) ec.total_experts, vram_budget / EXP_SLOT_BYTES);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    if (ec.n_vram_slots < ec.total_experts) {   // some experts stay in host memory: a prefill pass copies those it needs here first
        const int passes = (env_long("FNX_PREFILL_PAIR", nc_fast_paths() ? 1 : 0) != 0) ? 2 : 1;
        const int want   = (int) std::max<long>(0, env_long("FNX_MOE_FETCH_SLOTS", nc_fast_paths() ? 48 : 0));
        if (ec.n_vram_slots > 16 * passes * want) {
            ec.fetch_slots   = want;
            ec.n_vram_slots -= passes * want;
        }
    }
#endif

    const int spill_cnt  = ec.total_experts - ec.n_vram_slots;
    const int swap_extra = (ec.n_vram_slots > 0 && spill_cnt > 0) ? 1 : 0;
    ec.n_host_slots = spill_cnt + swap_extra;
    ec.free_hslot   = swap_extra ? (ec.n_host_slots - 1) : -1;

    if (ec.n_vram_slots > 0) {
        ck(cudaMalloc((void**) &ec.d_pool, (size_t) ec.n_vram_slots * EXP_SLOT_BYTES), "cudaMalloc(ecache_vram)");
    }
    bool hpool_noncoherent = false;
    if (ec.n_host_slots > 0) {
        const size_t host_pool_bytes = (size_t) ec.n_host_slots * EXP_SLOT_BYTES;
        unsigned hpool_flags = cudaHostAllocMapped | cudaHostAllocPortable;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        // ec.h_pool is never mutated by CPU after load; all D2H swaps are GPU-stream ordered
        // with event/stream barriers (verified 0/800 mismatches on gfx1100 across eager & HIP Graph).
        // NonCoherent enables RX 7900 XTX L1/L2/96MB MALL caching on spilled experts (set =0 to force coherent-mapped).
        if (env_long("FNX_EXPERT_HOST_CACHE", 1) != 0) {
            hpool_flags = hipHostMallocNonCoherent;
            hpool_noncoherent = true;
        }
#endif
        ck(cudaHostAlloc((void**) &ec.h_pool, host_pool_bytes, hpool_flags),
           "cudaHostAlloc(expert_spill_pool)");
        ck(cudaHostGetDevicePointer((void**) &ec.h_pool_dev, ec.h_pool, 0),
           "cudaHostGetDevicePointer(expert_spill_pool)");
    }

    ec.exp_to_vslot.assign((size_t) ec.total_experts, -1);
    ec.exp_to_hslot.assign((size_t) ec.total_experts, -1);
    ec.slot_to_exp.assign((size_t) ec.n_vram_slots, -1);
    ec.slot_ref.assign((size_t) ec.n_vram_slots, 0);
    ec.exp_hits.assign((size_t) ec.total_experts, 0);

    const size_t tbl_bytes = (size_t) ec.total_experts * sizeof(const char*);
    ck(cudaHostAlloc((void**) &ec.h_ep_up, tbl_bytes, cudaHostAllocPortable), "cudaHostAlloc(h_ep_up)");
    ck(cudaHostAlloc((void**) &ec.h_ep_dn, tbl_bytes, cudaHostAllocPortable), "cudaHostAlloc(h_ep_dn)");

    // Distribute VRAM slots EVENLY across all MoE layers so no layer is 100% spilled!
    const int base_per_l = (arch_.n_moe_layers > 0) ? (ec.n_vram_slots / arch_.n_moe_layers) : 0;
    const int rem_l      = (arch_.n_moe_layers > 0) ? (ec.n_vram_slots % arch_.n_moe_layers) : 0;
    const bool by_prior = env_long("FNX_EXPERT_PRIOR", 0) != 0 && arch_.n_moe_layers == PRIOR_MOE_LAYERS;
    const std::vector<uint8_t> prior_pick = by_prior ? experts_by_prior(ec.n_vram_slots) : std::vector<uint8_t>();
    int v_cur = 0, h_cur = 0;
    ExpertPlacer placer;
    for (int l = 0; l < NL; ++l) {
        const NcLayerMeta& lm = arch_.layers[l];
        if (lm.ffn_exp <= 0) continue;
        const std::string p = "blk." + std::to_string(l) + ".";
        const int group = expert_group(lm.moe_idx);
        const ExpertSource src(g.t(group, p + "ffn_up_exps.weight"), g.t(group, p + "ffn_down_exps.weight"), c);
        const int v_lim = base_per_l + (lm.moe_idx < rem_l ? 1 : 0);
        const int v0 = v_cur, h0 = h_cur;
        std::vector<int> in_vram, in_host;
        for (int e = 0; e < NEXP; ++e) {
            const int ge = lm.moe_idx * NEXP + e;
            if ((by_prior ? prior_pick[(size_t) ge] != 0 : e < v_lim) && v_cur < ec.n_vram_slots) {
                const int vs = v_cur++;
                in_vram.push_back(e);
                ec.exp_to_vslot[(size_t) ge] = vs;
                ec.slot_to_exp[(size_t) vs] = ge;
                ec.slot_ref[(size_t) vs] = 1;
                ec.h_ep_up[ge] = ec.d_pool + (size_t) vs * EXP_SLOT_BYTES;
            } else {
                const int hs = h_cur++;
                in_host.push_back(e);
                ec.exp_to_hslot[(size_t) ge] = hs;
                ec.h_ep_up[ge] = ec.h_pool_dev + (size_t) hs * EXP_SLOT_BYTES;
            }
            ec.h_ep_dn[ge] = ec.h_ep_up[ge] + EXP_UP_BYTES;
        }
        placer.to_host(src, in_host, ec.h_pool + (size_t) h0 * EXP_SLOT_BYTES);
        placer.to_vram(src, in_vram, ec.d_pool + (size_t) v0 * EXP_SLOT_BYTES);
        g.done(group);
    }
    placer.finish();

    ec.d_ep_up_all = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
    ec.d_ep_dn_all = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
    ck(cudaMemcpy(ec.d_ep_up_all, ec.h_ep_up, tbl_bytes, cudaMemcpyHostToDevice), "d_ep_up_all");
    ck(cudaMemcpy(ec.d_ep_dn_all, ec.h_ep_dn, tbl_bytes, cudaMemcpyHostToDevice), "d_ep_dn_all");

    for (int l = 0; l < NL; ++l) {
        if (arch_.layers[l].ffn_exp > 0) {
            const int off = arch_.layers[l].moe_idx * NEXP;
            cw.L[l].d_ep_up = ec.d_ep_up_all + off;
            cw.L[l].d_ep_dn = ec.d_ep_dn_all + off;
        }
    }
    check_ecache_invariants(ec);

    if (mtp_g) {
        load_mtp_card(c, *mtp_g, mtp_vram_slots);
    }

    std::fprintf(stderr,
                 "nemochonk: card %d (dev %d) loaded — static=%.2f GiB, experts=%d/%d in VRAM (%.2f GiB / %.1f%%), spill_GTT=%.2f GiB (%s)\n",
                 c, cw.dev,
                 (double) cw.static_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                 ec.n_vram_slots, ec.total_experts,
                 (double) ((size_t) ec.n_vram_slots * EXP_SLOT_BYTES) / (1024.0 * 1024.0 * 1024.0),
                 ec.total_experts > 0 ? 100.0 * ec.n_vram_slots / ec.total_experts : 0.0,
                 (double) ((size_t) ec.n_host_slots * EXP_SLOT_BYTES) / (1024.0 * 1024.0 * 1024.0),
                 hpool_noncoherent ? "noncoherent-cached" : "coherent-mapped");
}

void NcModel::load_mtp_card(int c, fnx::Stager& mg, int mtp_vram_slots) {
    if constexpr (NCARD != 2) {
        throw std::runtime_error("nemochonk-mtp: native MTP currently requires NCARD == 2");
    }
    NcCardW& cw = cards_[c];
    NcMtpCardW& mw = cw.mtp;
    mw.loaded = true;
    mw.ep_vram_slots = std::max(0, std::min(NEXP, mtp_vram_slots));

    const fnx::Tensor& t_lin = mg.t(0, "mtp.linear.weight");
    if (t_lin.ne[0] != 2 * N || t_lin.ne[1] != N) {
        throw std::runtime_error("nemochonk-mtp: unexpected mtp.linear.weight shape");
    }

    mw.norm_e      = upload_f32(cw, mg.t(0, "mtp.norm_e.weight"));
    mw.norm_h      = upload_f32(cw, mg.t(0, "mtp.norm_h.weight"));
    mw.norm_out    = upload_f32(cw, mg.t(0, "mtp.norm.weight"));
    mw.linear_half = upload_q8_cols(cw, t_lin, c * N, N);

    mw.attn_norm    = upload_f32(cw, mg.t(0, "mtp.0.attn_norm.weight"));
    mw.mqa_wq       = upload_q8_rows(cw, mg.t(0, "mtp.0.attn_q.weight"), c * N_HEAD_CARD * HD, N_HEAD_CARD * HD);
    mw.mqa_wk       = upload_q8_rows(cw, mg.t(0, "mtp.0.attn_k.weight"), 0, HD);
    mw.mqa_wv       = upload_q8_rows(cw, mg.t(0, "mtp.0.attn_v.weight"), 0, HD);
    mw.mqa_wo       = upload_q8_cols(cw, mg.t(0, "mtp.0.attn_output.weight"), c * N_HEAD_CARD * HD, N_HEAD_CARD * HD);
    mw.idx_q_norm   = upload_f32(cw, mg.t(0, "mtp.0.indexer_q_norm.weight"));
    mw.idx_q_norm_b = upload_f32(cw, mg.t(0, "mtp.0.indexer_q_norm.bias"));
    mw.idx_k_norm   = upload_f32(cw, mg.t(0, "mtp.0.indexer_k_norm.weight"));
    mw.idx_k_norm_b = upload_f32(cw, mg.t(0, "mtp.0.indexer_k_norm.bias"));
    mw.idx_wq_b     = upload_q8_rows(cw, mg.t(0, "mtp.0.indexer_wq_b.weight"), 0, IDX_HEADS * IDX_DIM);
    mw.idx_wk       = upload_q8_rows(cw, mg.t(0, "mtp.0.indexer_wk.weight"), 0, IDX_DIM);
    mw.idx_proj     = upload_q8_rows(cw, mg.t(0, "mtp.0.indexer_proj.weight"), 0, IDX_HEADS);

    mw.ffn_norm         = upload_f32(cw, mg.t(0, "mtp.0.ffn_norm.weight"));
    mw.ffn_pre_exp_norm = upload_f32(cw, mg.t(0, "mtp.0.ffn_pre_exp_norm.weight"));
    mw.ffn_routed_norm  = upload_f32(cw, mg.t(0, "mtp.0.ffn_routed_norm.weight"));
    mw.ffn_gate_inp     = upload_f32_as_f16(cw, mg.t(0, "mtp.0.ffn_gate_inp.weight"), (size_t) NEXP * N);
    mw.exp_probs_b      = upload_f32(cw, mg.t(0, "mtp.0.exp_probs_b.bias"));
    mw.ffn_latent_down  = upload_q8_rows(cw, mg.t(0, "mtp.0.ffn_latent_down.weight"), 0, MOE_LATENT);
    mw.ffn_latent_up    = upload_q8_rows(cw, mg.t(0, "mtp.0.ffn_latent_up.weight"), 0, N);
    mw.ffn_up_shexp     = upload_q8_rows(cw, mg.t(0, "mtp.0.ffn_up_shexp.weight"), c * FF_SH_CARD, FF_SH_CARD);
    mw.ffn_down_shexp   = upload_q8_cols(cw, mg.t(0, "mtp.0.ffn_down_shexp.weight"), c * FF_SH_CARD, FF_SH_CARD);

    mg.done(0);
    const ExpertSource src(mg.t(1, "mtp.0.ffn_up_exps.weight"), mg.t(1, "mtp.0.ffn_down_exps.weight"), c);

    const int h_cnt = NEXP - mw.ep_vram_slots;
    if (mw.ep_vram_slots > 0) {
        mw.ep_vpool = static_cast<char*>(dev_alloc(cw, (size_t) mw.ep_vram_slots * EXP_SLOT_BYTES));
    }
    if (h_cnt > 0) {
        unsigned hpool_flags = cudaHostAllocMapped | cudaHostAllocPortable;
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
        // MTP spill pool is strictly read-only after load, so NonCoherent caching is safe here.
        if (env_long("FNX_EXPERT_HOST_CACHE", 1) != 0) {
            hpool_flags = hipHostMallocNonCoherent;
        }
#endif
        ck(cudaHostAlloc((void**) &mw.ep_hpool, (size_t) h_cnt * EXP_SLOT_BYTES, hpool_flags),
           "cudaHostAlloc(mtp_expert_pool)");
        ck(cudaHostGetDevicePointer((void**) &mw.ep_hpool_dev, mw.ep_hpool, 0),
           "cudaHostGetDevicePointer(mtp_expert_pool)");
    }

    std::vector<const char*> h_up(NEXP), h_dn(NEXP);
    std::vector<int> in_vram, in_host;
    for (int e = 0; e < NEXP; ++e) {
        const bool v = e < mw.ep_vram_slots;
        (v ? in_vram : in_host).push_back(e);
        h_up[(size_t) e] = v ? mw.ep_vpool + (size_t) e * EXP_SLOT_BYTES
                             : mw.ep_hpool_dev + (size_t) (e - mw.ep_vram_slots) * EXP_SLOT_BYTES;
        h_dn[(size_t) e] = h_up[(size_t) e] + EXP_UP_BYTES;
    }
    ExpertPlacer placer;
    placer.to_host(src, in_host, mw.ep_hpool);
    placer.to_vram(src, in_vram, mw.ep_vpool);
    placer.finish();
    mg.done(1);

    const size_t tbl_bytes = (size_t) NEXP * sizeof(const char*);
    mw.d_ep_up = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
    mw.d_ep_dn = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
    ck(cudaMemcpy(mw.d_ep_up, h_up.data(), tbl_bytes, cudaMemcpyHostToDevice), "mtp d_ep_up");
    ck(cudaMemcpy(mw.d_ep_dn, h_dn.data(), tbl_bytes, cudaMemcpyHostToDevice), "mtp d_ep_dn");

    std::fprintf(stderr,
                 "nemochonk-mtp: card %d loaded (static+kv_est ready, experts=%d VRAM + %d GTT = %.1f MiB GTT)\n",
                 c, mw.ep_vram_slots, h_cnt, (double) ((size_t) h_cnt * EXP_SLOT_BYTES) / (1024.0 * 1024.0));
}

void NcModel::cleanup_resources() noexcept {
    for (int c = 0; c < NCARD; ++c) {
        auto& cw = cards_[c];
        const bool has_any = !cw.dev_allocs.empty() || cw.ecache.d_pool || cw.ecache.h_pool ||
                             cw.ecache.h_ep_up || cw.ecache.h_ep_dn || cw.mtp.ep_hpool;
        if (has_any) {
            (void) cudaSetDevice(cw.dev);
        }
        for (void* p : cw.dev_allocs) (void) cudaFree(p);
        cw.dev_allocs.clear();
        if (cw.ecache.d_pool) { (void) cudaFree(cw.ecache.d_pool); cw.ecache.d_pool = nullptr; }
        if (cw.ecache.h_pool) { (void) cudaFreeHost(cw.ecache.h_pool); cw.ecache.h_pool = nullptr; }
        if (cw.ecache.h_ep_up) { (void) cudaFreeHost(cw.ecache.h_ep_up); cw.ecache.h_ep_up = nullptr; }
        if (cw.ecache.h_ep_dn) { (void) cudaFreeHost(cw.ecache.h_ep_dn); cw.ecache.h_ep_dn = nullptr; }
        if (cw.mtp.ep_hpool) { (void) cudaFreeHost(cw.mtp.ep_hpool); cw.mtp.ep_hpool = nullptr; }
    }
    if (embd_host_) { (void) cudaFreeHost(embd_host_); embd_host_ = nullptr; }
}

NcModel::NcModel(const std::string& gguf_path, const int devs[NCARD], int max_ctx,
                 const std::string& mtp_gguf_path, size_t card0_pass_bytes) {
    if (max_ctx <= 0) {
        throw std::runtime_error("nemochonk: max_ctx must be positive");
    }
    try {
        fnx::Gguf g(gguf_path);
        parse_arch(g);

        std::unique_ptr<fnx::Gguf> mtp_g;
        if (!mtp_gguf_path.empty()) {
            try {
                mtp_g = std::make_unique<fnx::Gguf>(mtp_gguf_path);
                has_mtp_ = true;
            } catch (const std::exception& ex) {   // it only makes replies faster
                std::fprintf(stderr, "nemochonk: the drafter was not loaded, replies are written without it (slower): %s\n", ex.what());
            }
        }

        // Put token_embd in mapped pinned host RAM (0.86 GB, read once per token: zero VRAM cost on both cards)
        const fnx::Tensor& embd = g.t("token_embd.weight");
        if (embd.type != fnx::T_Q8_0 || embd.ne[0] != N || embd.ne[1] != VOCAB) {
            throw std::runtime_error("nemochonk: unexpected token_embd.weight shape or type");
        }
        ck(cudaSetDevice(devs[0]), "cudaSetDevice(0)");
        ck(cudaHostAlloc((void**) &embd_host_, embd.nbytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc(token_embd)");

        for (int c = 0; c < NCARD; ++c) {
            cards_[c].dev = devs[c];
            ck(cudaSetDevice(devs[c]), "cudaSetDevice");
            void* dp = nullptr;
            ck(cudaHostGetDevicePointer(&dp, embd_host_, 0), "cudaHostGetDevicePointer(token_embd)");
            embd_dev_ptr_[c] = static_cast<const uint8_t*>(dp);
        }

        // Load both cards in parallel (mutex protects exception capture). Both take their parts from the same read of the file.
        const auto t0 = std::chrono::steady_clock::now();
        fnx::Stager stage(g, model_groups(g, arch_), NCARD, 2);
        std::unique_ptr<fnx::Stager> mtp_stage;
        if (mtp_g) mtp_stage = std::make_unique<fnx::Stager>(*mtp_g, mtp_groups(*mtp_g), NCARD, 1);
        std::vector<std::thread> ths;
        std::mutex err_mu;
        std::exception_ptr err;
        for (int c = 0; c < NCARD; ++c) {
            ths.emplace_back([&, c]() {
                try {
                    load_card(c, stage, max_ctx, mtp_stage.get(), c == 0 ? card0_pass_bytes : 0);
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err) err = std::current_exception();
                    }
                    stage.abort("another card failed");   // or it would wait for this card's done()
                    if (mtp_stage) mtp_stage->abort("another card failed");
                }
            });
        }
        for (auto& th : ths) th.join();
        if (err) std::rethrow_exception(err);
        std::fprintf(stderr, "nemochonk: weights placed in %.1f s (%.1f GB from the disk, %.1f GB from the page cache, %.1f s of reading)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     (double) stage.disk_bytes() / 1e9, (double) stage.cache_bytes() / 1e9, stage.read_seconds());
    } catch (...) {
        cleanup_resources();
        throw;
    }
}

NcModel::NcModel(TestTag, const NcArch& arch, const int devs[NCARD]) : arch_(arch) {
    for (int c = 0; c < NCARD; ++c) {
        cards_[c].dev = devs[c];
    }
}

void NcModel::init_test_embd() {
    const size_t row_bytes = (size_t) (N / 32) * Q8_0_BLOCK_SIZE;
    const size_t total_bytes = (size_t) VOCAB * row_bytes;
    ck(cudaSetDevice(cards_[0].dev), "init_test_embd setDevice");
    ck(cudaHostAlloc((void**) &embd_host_, total_bytes, cudaHostAllocMapped | cudaHostAllocPortable),
       "cudaHostAlloc(test_embd)");
    std::memset(embd_host_, 0, total_bytes);
    // Every token gets its own direction: with equal rows no test could tell a wrong token or a stale state from a right one
    uint32_t rnd = 2463534242u;
    for (int tok = 0; tok < 8192; ++tok) {
        uint8_t* row = embd_host_ + (size_t) tok * row_bytes;
        for (int b = 0; b < N / 32; ++b) {
            row[b * Q8_0_BLOCK_SIZE]     = 0x00;
            row[b * Q8_0_BLOCK_SIZE + 1] = 0x28;
            for (int i = 0; i < 32; ++i) {
                rnd ^= rnd << 13;
                rnd ^= rnd >> 17;
                rnd ^= rnd << 5;
                row[b * Q8_0_BLOCK_SIZE + 2 + i] = (uint8_t) (int8_t) ((int) (rnd % 15u) - 7);
            }
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cards_[c].dev), "init_test_embd dev");
        void* dp = nullptr;
        ck(cudaHostGetDevicePointer(&dp, embd_host_, 0), "cudaHostGetDevicePointer(test_embd)");
        embd_dev_ptr_[c] = static_cast<const uint8_t*>(dp);
    }
}

void NcModel::init_test_mtp() {
    has_mtp_ = true;
    auto make_q8 = [](NcCardW& cw, int n_rows, int n_in, int seed) -> Q8Split {
        const int nb = n_in / 32;
        std::vector<int8_t> hq((size_t) n_rows * n_in);
        std::vector<uint16_t> hd((size_t) n_rows * nb, 0x2400);  // ~0.004
        for (int r = 0; r < n_rows; ++r) {
            for (int k = 0; k < n_in; ++k) {
                hq[(size_t) r * n_in + k] = (int8_t) (((r * 13 + k * 7 + seed) % 9) - 4);
            }
        }
        int8_t* dq = static_cast<int8_t*>(dev_alloc(cw, hq.size()));
        uint16_t* dd = static_cast<uint16_t*>(dev_alloc(cw, hd.size() * sizeof(uint16_t)));
        ck(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice), "test mtp q");
        ck(cudaMemcpy(dd, hd.data(), hd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "test mtp d");
        Q8Split out;
        out.q = dq;
        out.d = dd;
        return out;
    };
    auto make_f32 = [](NcCardW& cw, int n, float val, float step) -> float* {
        std::vector<float> h((size_t) n);
        for (int i = 0; i < n; ++i) h[(size_t) i] = val + step * (float) ((i % 17) - 8);
        float* d = static_cast<float*>(dev_alloc(cw, h.size() * sizeof(float)));
        ck(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "test mtp f32");
        return d;
    };
    auto make_f16 = [](NcCardW& cw, int n, int seed) -> uint16_t* {
        std::vector<uint16_t> h((size_t) n);
        for (int i = 0; i < n; ++i) h[(size_t) i] = fp32_to_fp16_host(0.02f * (float) (((i + seed) % 11) - 5));
        uint16_t* d = static_cast<uint16_t*>(dev_alloc(cw, h.size() * sizeof(uint16_t)));
        ck(cudaMemcpy(d, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "test mtp f16");
        return d;
    };

    for (int c = 0; c < NCARD; ++c) {
        NcCardW& cw = cards_[c];
        NcMtpCardW& mw = cw.mtp;
        ck(cudaSetDevice(cw.dev), "init_test_mtp dev");
        mw.loaded = true;
        mw.norm_e      = make_f32(cw, N, 1.0f, 0.01f);
        mw.norm_h      = make_f32(cw, N, 1.0f, -0.01f);
        mw.norm_out    = make_f32(cw, N, 1.0f, 0.005f);
        mw.linear_half = make_q8(cw, N, N, 10 + c * 31);

        mw.attn_norm    = make_f32(cw, N, 1.0f, 0.01f);
        mw.mqa_wq       = make_q8(cw, N_HEAD_CARD * HD, N, 20 + c);
        mw.mqa_wk       = make_q8(cw, HD, N, 21);
        mw.mqa_wv       = make_q8(cw, HD, N, 22);
        mw.mqa_wo       = make_q8(cw, N, N_HEAD_CARD * HD, 23 + c);
        mw.idx_q_norm   = make_f32(cw, N, 1.0f, 0.0f);
        mw.idx_q_norm_b = make_f32(cw, N, 0.0f, 0.0f);
        mw.idx_k_norm   = make_f32(cw, IDX_DIM, 1.0f, 0.0f);
        mw.idx_k_norm_b = make_f32(cw, IDX_DIM, 0.0f, 0.0f);
        mw.idx_wq_b     = make_q8(cw, IDX_HEADS * IDX_DIM, N, 24);
        mw.idx_wk       = make_q8(cw, IDX_DIM, N, 25);
        mw.idx_proj     = make_q8(cw, IDX_HEADS, N, 26);

        mw.ffn_norm         = make_f32(cw, N, 1.0f, 0.005f);
        mw.ffn_pre_exp_norm = make_f32(cw, N, 1.0f, -0.005f);
        mw.ffn_routed_norm  = make_f32(cw, MOE_LATENT, 1.0f, 0.002f);
        mw.ffn_gate_inp     = make_f16(cw, NEXP * N, 31);
        mw.exp_probs_b      = make_f32(cw, NEXP, 0.0f, 0.001f);
        mw.ffn_latent_down  = make_q8(cw, MOE_LATENT, N, 27);
        mw.ffn_latent_up    = make_q8(cw, N, MOE_LATENT, 28);
        mw.ffn_up_shexp     = make_q8(cw, FF_SH_CARD, N, 29 + c);
        mw.ffn_down_shexp   = make_q8(cw, N, FF_SH_CARD, 30 + c);

        mw.ep_vram_slots = NEXP;
        mw.ep_vpool = static_cast<char*>(dev_alloc(cw, (size_t) NEXP * EXP_SLOT_BYTES));
        std::vector<char> slot_buf(EXP_SLOT_BYTES);
        uint8_t* up_qs = reinterpret_cast<uint8_t*>(slot_buf.data());
        uint8_t* up_sc = up_qs + EXP_UP_QS_BYTES;
        std::memset(up_qs, 0x21, EXP_UP_QS_BYTES);
        std::memset(up_sc, 122, (size_t) FF_EXP_CARD * EXP_UP_NB);
        uint8_t* dn_qs = reinterpret_cast<uint8_t*>(slot_buf.data() + EXP_UP_BYTES);
        uint8_t* dn_sc = dn_qs + EXP_DN_QS_BYTES;
        std::memset(dn_qs, 0x12, EXP_DN_QS_BYTES);
        std::memset(dn_sc, 122, (size_t) MOE_LATENT * EXP_DN_NB);
        // Slightly vary first slot byte by expert & card to exercise per-expert indexing
        std::vector<const char*> h_up(NEXP), h_dn(NEXP);
        for (int e = 0; e < NEXP; ++e) {
            up_qs[0] = (uint8_t) ((e + c * 3) & 0x77);
            char* d_slot = mw.ep_vpool + (size_t) e * EXP_SLOT_BYTES;
            ck(cudaMemcpy(d_slot, slot_buf.data(), EXP_SLOT_BYTES, cudaMemcpyHostToDevice), "test mtp exp");
            h_up[(size_t) e] = d_slot;
            h_dn[(size_t) e] = d_slot + EXP_UP_BYTES;
        }
        const size_t tbl_bytes = (size_t) NEXP * sizeof(const char*);
        mw.d_ep_up = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
        mw.d_ep_dn = static_cast<const char**>(dev_alloc(cw, tbl_bytes));
        ck(cudaMemcpy(mw.d_ep_up, h_up.data(), tbl_bytes, cudaMemcpyHostToDevice), "test mtp ep_up");
        ck(cudaMemcpy(mw.d_ep_dn, h_dn.data(), tbl_bytes, cudaMemcpyHostToDevice), "test mtp ep_dn");
    }
}

NcModel::~NcModel() {
    cleanup_resources();
}

void NcModel::record_prefill_hits(int c, int moe_idx, const int32_t* topk_ids, int k) {
    if (k <= 0) return;
    NcExpertCache& ec = cards_[c].ecache;
    if (ec.n_vram_slots >= ec.total_experts) {
        ec.hits.fetch_add((uint64_t) k, std::memory_order_relaxed);
        return;
    }
    uint64_t h = 0, m = 0;
    for (int i = 0; i < k; ++i) {
        const int e = topk_ids[i];
        if (e < 0 || e >= NEXP) continue;
        const int ge = moe_idx * NEXP + e;
        const int vs = ec.exp_to_vslot[(size_t) ge];
        if (vs >= 0) {
            ec.slot_ref[(size_t) vs] = 1;
            ++h;
        } else if (ec.lent_slot(ge) >= 0) {
            ++h;
        } else {
            ++m;
        }
    }
    if (h) ec.hits.fetch_add(h, std::memory_order_relaxed);
    if (m) ec.misses.fetch_add(m, std::memory_order_relaxed);
}

// The least used expert in the next slots of the clock, without those the last pass used (slot_ref 2). Looking for a slot that
// was never hit goes through all of them once there is none, which takes 35 us, and clears every reference bit on its way.
static int coldest_near_hand(NcExpertCache& ec) {
    constexpr int WINDOW = 512;
    int best = -1, best_hits = INT_MAX;
    for (int i = 0; i < std::min(WINDOW, ec.n_vram_slots); ++i) {
        const int s = ec.clock_hand;
        ec.clock_hand = (ec.clock_hand + 1) % ec.n_vram_slots;
        if (ec.slot_ref[(size_t) s] == 2) continue;
        const int ge = ec.slot_to_exp[(size_t) s];
        const int hits = ge < 0 ? -1 : ec.exp_hits[(size_t) ge];
        if (hits < best_hits) {
            best = s;
            best_hits = hits;
        }
    }
    return best;
}

void NcModel::finish_decode_step(int c, const int32_t* step_topk, void* stream_void, int B) {
    NcExpertCache& ec = cards_[c].ecache;
    if (ec.total_experts <= 0) return;
    const int n_moe = std::min(arch_.n_moe_layers, NL);
    const int eff_b = std::max(1, std::min(B, MAX_VERIFY_B));
    const int per_layer = eff_b * TOPK;
    if (ec.n_vram_slots >= ec.total_experts) {
        ec.hits.fetch_add((uint64_t) n_moe * (uint64_t) per_layer, std::memory_order_relaxed);
        return;
    }

    ec.step_counter++;
    if ((ec.step_counter & 1023u) == 0) {
        for (uint16_t& cnt : ec.exp_hits) cnt >>= 1;
    }

    constexpr int MAX_STEP_SLOTS = MAX_VERIFY_B * NL * TOPK;
    int all_cands[MAX_STEP_SLOTS];
    int n_all_cand = 0;
    int pinned_slots[MAX_STEP_SLOTS];
    int n_pinned = 0;
    uint64_t step_hits = 0, step_miss = 0;

    // Round-robin start layer so deeper layers (22..27) never starve behind layers 0..21
    const int m0 = (n_moe > 0) ? (int) (ec.step_counter % (uint32_t) n_moe) : 0;
    for (int mi = 0; mi < n_moe; ++mi) {
        const int m = (m0 + mi) % n_moe;
        const int32_t* ids = step_topk + m * per_layer;
        uint8_t seen[NEXP] = {};
        for (int k = 0; k < per_layer; ++k) {
            const int e = ids[k];
            if (e < 0 || e >= NEXP) continue;
            if (seen[e]) continue;
            seen[e] = 1;
            const int ge = m * NEXP + e;
            const int vs = ec.exp_to_vslot[(size_t) ge];
            if (vs >= 0) {
                ec.slot_ref[(size_t) vs] = 2;  // protect from eviction in this step
                if (n_pinned < MAX_STEP_SLOTS) pinned_slots[n_pinned++] = vs;
                if (ec.exp_hits[(size_t) ge] < 65000) ec.exp_hits[(size_t) ge]++;
                ++step_hits;
            } else if (ec.lent_slot(ge) >= 0) {
                if (ec.exp_hits[(size_t) ge] < 65000) ec.exp_hits[(size_t) ge]++;
                ++step_hits;
            } else {
                ++step_miss;
                if (ec.exp_hits[(size_t) ge] < 65000) ec.exp_hits[(size_t) ge]++;
                if (ec.promote_on && ec.free_hslot >= 0 &&
                    ec.exp_hits[(size_t) ge] >= ec.promote_thresh &&
                    n_all_cand < MAX_STEP_SLOTS) {
                    all_cands[n_all_cand++] = ge;
                }
            }
        }
    }
    if (step_hits) ec.hits.fetch_add(step_hits, std::memory_order_relaxed);
    if (step_miss) ec.misses.fetch_add(step_miss, std::memory_order_relaxed);

    // Scale async PCIe swaps with batch size (capped at 3x) to keep swaps hidden behind mtp_draft with minimal contention
    const int n_cand = std::min(n_all_cand, ec.max_swaps_step * std::min(eff_b, 3));
    if (n_cand > 0 && n_all_cand > n_cand) {
        std::partial_sort(all_cands, all_cands + n_cand, all_cands + n_all_cand,
                          [&](int a, int b) { return ec.exp_hits[(size_t) a] > ec.exp_hits[(size_t) b]; });
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream_void);
    int did_swaps = 0;
    if (n_cand > 0 && ec.n_vram_slots > 0 && ec.free_hslot >= 0) {
        for (int ci = 0; ci < n_cand; ++ci) {
            const int ge = all_cands[ci];
            if (ec.exp_to_vslot[(size_t) ge] >= 0) continue;
            const int src_hs = ec.exp_to_hslot[(size_t) ge];
            if (src_hs < 0) continue;

            // Frequency-protected CLOCK victim scan:
            // Pass 1: prefer zero-hit cold experts (`exp_hits == 0`, `slot_ref == 0`) while ageing `ref == 1 -> 0`
            int victim = nc_fast_paths() ? coldest_near_hand(ec) : -1;
            if (victim >= 0 && ec.slot_to_exp[(size_t) victim] >= 0 &&
                ec.exp_hits[(size_t) ec.slot_to_exp[(size_t) victim]] >= ec.exp_hits[(size_t) ge]) continue;
            for (int scan = 0; victim < 0 && scan < ec.n_vram_slots; ++scan) {
                const int s = ec.clock_hand;
                ec.clock_hand = (ec.clock_hand + 1) % ec.n_vram_slots;
                const int old_ge_s = ec.slot_to_exp[(size_t) s];
                if (ec.slot_ref[(size_t) s] == 0 && (old_ge_s < 0 || ec.exp_hits[(size_t) old_ge_s] == 0)) {
                    victim = s;
                    break;
                }
                if (ec.slot_ref[(size_t) s] == 1) {
                    ec.slot_ref[(size_t) s] = 0;
                }
            }
            // Pass 2: regular CLOCK fallback if all resident slots had non-zero historical hits
            if (victim < 0) {
                for (int scan = 0; scan < ec.n_vram_slots * 2 + 1; ++scan) {
                    const int s = ec.clock_hand;
                    ec.clock_hand = (ec.clock_hand + 1) % ec.n_vram_slots;
                    if (ec.slot_ref[(size_t) s] == 0) {
                        victim = s;
                        break;
                    }
                    if (ec.slot_ref[(size_t) s] == 1) {
                        ec.slot_ref[(size_t) s] = 0;
                    }
                }
            }
            if (victim < 0) break;

            const int old_ge = ec.slot_to_exp[(size_t) victim];
            const int dst_hs = ec.free_hslot;
            char* d_slot = ec.d_pool + (size_t) victim * EXP_SLOT_BYTES;
            char* h_dst  = ec.h_pool + (size_t) dst_hs * EXP_SLOT_BYTES;
            char* h_src  = ec.h_pool + (size_t) src_hs * EXP_SLOT_BYTES;

            // Bidirectional swap through dedicated free_hslot (stream-ordered after decode step!)
            if (old_ge >= 0) {
                ck(cudaMemcpyAsync(h_dst, d_slot, EXP_SLOT_BYTES, cudaMemcpyDeviceToHost, st), "ecache swap D2H");
            }
            ck(cudaMemcpyAsync(d_slot, h_src, EXP_SLOT_BYTES, cudaMemcpyHostToDevice, st), "ecache swap H2D");

            if (old_ge >= 0) {
                ec.exp_to_vslot[(size_t) old_ge] = -1;
                ec.exp_to_hslot[(size_t) old_ge] = dst_hs;
                ec.exp_hits[(size_t) old_ge] >>= 1;
                char* h_old_dev = ec.h_pool_dev + (size_t) dst_hs * EXP_SLOT_BYTES;
                ec.h_ep_up[old_ge] = h_old_dev;
                ec.h_ep_dn[old_ge] = h_old_dev + EXP_UP_BYTES;
            }
            ec.exp_to_hslot[(size_t) ge] = -1;
            ec.exp_to_vslot[(size_t) ge] = victim;
            ec.slot_to_exp[(size_t) victim] = ge;
            ec.slot_ref[(size_t) victim] = 2;
            if (n_pinned < MAX_STEP_SLOTS) pinned_slots[n_pinned++] = victim;
            ec.free_hslot = src_hs;
            ec.h_ep_up[ge] = d_slot;
            ec.h_ep_dn[ge] = d_slot + EXP_UP_BYTES;
            ++did_swaps;
            ec.swaps.fetch_add(1, std::memory_order_relaxed);
        }
    }

    for (int i = 0; i < n_pinned; ++i) {
        ec.slot_ref[(size_t) pinned_slots[i]] = 1;
    }

    if (did_swaps > 0) {
        const size_t tbl_bytes = (size_t) ec.total_experts * sizeof(const char*);
        ck(cudaMemcpyAsync(ec.d_ep_up_all, ec.h_ep_up, tbl_bytes, cudaMemcpyHostToDevice, st), "ecache ptrs up");
        ck(cudaMemcpyAsync(ec.d_ep_dn_all, ec.h_ep_dn, tbl_bytes, cudaMemcpyHostToDevice, st), "ecache ptrs dn");
    }
}

void NcModel::resize_lent(int c, int n_slots) {
    NcExpertCache& ec = cards_[c].ecache;
    int given_back = 0;
    for (size_t ls = (size_t) std::max(0, n_slots); ls < ec.lent_to_exp.size(); ++ls) {
        const int ge = ec.lent_to_exp[ls];
        if (ge < 0) continue;
        char* h_dev = ec.h_pool_dev + (size_t) ec.exp_to_hslot[(size_t) ge] * EXP_SLOT_BYTES;
        ec.exp_to_lent[(size_t) ge] = -1;
        ec.h_ep_up[ge] = h_dev;
        ec.h_ep_dn[ge] = h_dev + EXP_UP_BYTES;
        ++given_back;
    }
    ec.lent_to_exp.resize((size_t) std::max(0, n_slots), -1);
    if (given_back == 0) return;
    ec.n_lent_used.fetch_sub(given_back);
    const size_t tbl_bytes = (size_t) ec.total_experts * sizeof(const char*);
    ck(cudaMemcpy(ec.d_ep_up_all, ec.h_ep_up, tbl_bytes, cudaMemcpyHostToDevice), "lent ptrs up");
    ck(cudaMemcpy(ec.d_ep_dn_all, ec.h_ep_dn, tbl_bytes, cudaMemcpyHostToDevice), "lent ptrs dn");
}

void NcModel::fill_lent(int c, void* stream_void) {
    NcExpertCache& ec = cards_[c].ecache;
    std::vector<int> empty, cands;
    for (size_t ls = 0; ls < ec.lent_to_exp.size(); ++ls) {
        if (ec.lent_to_exp[ls] < 0) empty.push_back((int) ls);
    }
    if (empty.empty()) return;
    for (int ge = 0; ge < ec.total_experts; ++ge) {
        if (ec.exp_to_hslot[(size_t) ge] >= 0 && ec.lent_slot(ge) < 0) cands.push_back(ge);
    }
    const bool prior = arch_.n_moe_layers == PRIOR_MOE_LAYERS;
    const size_t n = std::min(empty.size(), cands.size());
    std::partial_sort(cands.begin(), cands.begin() + (ptrdiff_t) n, cands.end(), [&](int a, int b) {
        if (ec.exp_hits[(size_t) a] != ec.exp_hits[(size_t) b]) return ec.exp_hits[(size_t) a] > ec.exp_hits[(size_t) b];
        if (prior && ROUTING_PRIOR[a] != ROUTING_PRIOR[b]) return ROUTING_PRIOR[a] > ROUTING_PRIOR[b];
        return a < b;
    });
    cudaStream_t st = static_cast<cudaStream_t>(stream_void);
    for (size_t i = 0; i < n; ++i) {   // the most used ones first: the KV cache takes the last slots back first
        const int ge = cands[i], ls = empty[i];
        char* d_slot = ec.lent_pool + (size_t) ls * EXP_SLOT_BYTES;
        ck(cudaMemcpyAsync(d_slot, ec.h_pool + (size_t) ec.exp_to_hslot[(size_t) ge] * EXP_SLOT_BYTES, EXP_SLOT_BYTES,
                           cudaMemcpyHostToDevice, st), "lent slot H2D");
        ec.lent_to_exp[(size_t) ls] = ge;
        ec.exp_to_lent[(size_t) ge] = ls;
        ec.h_ep_up[ge] = d_slot;
        ec.h_ep_dn[ge] = d_slot + EXP_UP_BYTES;
    }
    ec.n_lent_used.fetch_add((int) n);
    const size_t tbl_bytes = (size_t) ec.total_experts * sizeof(const char*);
    ck(cudaMemcpyAsync(ec.d_ep_up_all, ec.h_ep_up, tbl_bytes, cudaMemcpyHostToDevice, st), "lent ptrs up");
    ck(cudaMemcpyAsync(ec.d_ep_dn_all, ec.h_ep_dn, tbl_bytes, cudaMemcpyHostToDevice, st), "lent ptrs dn");
    ck(cudaStreamSynchronize(st), "lent fill sync");
}

void NcModel::promote_hot_from_prefill(int c, const uint32_t* pf_hist, int max_swaps, void* stream_void) {
    NcExpertCache& ec = cards_[c].ecache;
    if (!pf_hist || ec.total_experts <= 0 || ec.n_vram_slots <= 0 ||
        ec.n_vram_slots >= ec.total_experts || ec.free_hslot < 0 || !ec.promote_on) {
        return;
    }
    for (int ge = 0; ge < ec.total_experts; ++ge) {
        const uint32_t nv = (uint32_t) ec.exp_hits[(size_t) ge] + std::min<uint32_t>(pf_hist[ge], 64u);
        ec.exp_hits[(size_t) ge] = (uint16_t) std::min<uint32_t>(nv, 65000u);
    }
    fill_lent(c, stream_void);
    const int max_pf_swaps = std::min(max_swaps, (int) std::max<long>(0, env_long("FNX_PREFILL_MAX_SWAPS", 2048)));
    if (max_pf_swaps == 0) return;
    const uint32_t min_pf_hits = (uint32_t) std::max<long>(2, env_long("FNX_PREFILL_MIN_HITS", 2));
    constexpr uint32_t HYST_MARGIN = 4u;

    std::vector<int> h_cands;
    std::vector<int> v_cands;
    h_cands.reserve((size_t) ec.total_experts - (size_t) ec.n_vram_slots);
    v_cands.reserve((size_t) ec.n_vram_slots);

    for (int ge = 0; ge < ec.total_experts; ++ge) {
        if (ec.exp_to_hslot[(size_t) ge] >= 0) {
            if (pf_hist[ge] >= min_pf_hits && ec.lent_slot(ge) < 0) h_cands.push_back(ge);
        } else if (ec.exp_to_vslot[(size_t) ge] >= 0) {
            v_cands.push_back(ge);
        }
    }
    if (h_cands.empty() || v_cands.empty()) return;

    // Score by cumulative heat (exp_hits already includes capped pf_hist) so short follow-up prompts
    // never evict consistently hot decode experts from VRAM.
    std::sort(h_cands.begin(), h_cands.end(), [&](int a, int b) {
        if (ec.exp_hits[(size_t) a] != ec.exp_hits[(size_t) b]) return ec.exp_hits[(size_t) a] > ec.exp_hits[(size_t) b];
        if (pf_hist[a] != pf_hist[b]) return pf_hist[a] > pf_hist[b];
        return a < b;
    });
    std::sort(v_cands.begin(), v_cands.end(), [&](int a, int b) {
        if (ec.exp_hits[(size_t) a] != ec.exp_hits[(size_t) b]) return ec.exp_hits[(size_t) a] < ec.exp_hits[(size_t) b];
        if (pf_hist[a] != pf_hist[b]) return pf_hist[a] < pf_hist[b];
        return a > b;
    });

    const int n_swap = std::min<int>(max_pf_swaps, (int) std::min(h_cands.size(), v_cands.size()));
    cudaStream_t st = static_cast<cudaStream_t>(stream_void);
    int did_swaps = 0;
    for (int i = 0; i < n_swap; ++i) {
        const int ge = h_cands[(size_t) i];
        const int old_ge = v_cands[(size_t) i];
        if ((uint32_t) ec.exp_hits[(size_t) ge] < (uint32_t) ec.exp_hits[(size_t) old_ge] + HYST_MARGIN) break;
        const int victim = ec.exp_to_vslot[(size_t) old_ge];
        const int src_hs = ec.exp_to_hslot[(size_t) ge];
        if (victim < 0 || src_hs < 0) continue;

        const int dst_hs = ec.free_hslot;
        char* d_slot = ec.d_pool + (size_t) victim * EXP_SLOT_BYTES;
        char* h_dst  = ec.h_pool + (size_t) dst_hs * EXP_SLOT_BYTES;
        char* h_src  = ec.h_pool + (size_t) src_hs * EXP_SLOT_BYTES;

        ck(cudaMemcpyAsync(h_dst, d_slot, EXP_SLOT_BYTES, cudaMemcpyDeviceToHost, st), "prefill promote D2H");
        ck(cudaMemcpyAsync(d_slot, h_src, EXP_SLOT_BYTES, cudaMemcpyHostToDevice, st), "prefill promote H2D");

        ec.exp_to_vslot[(size_t) old_ge] = -1;
        ec.exp_to_hslot[(size_t) old_ge] = dst_hs;
        ec.exp_hits[(size_t) old_ge] >>= 1;
        char* h_old_dev = ec.h_pool_dev + (size_t) dst_hs * EXP_SLOT_BYTES;
        ec.h_ep_up[old_ge] = h_old_dev;
        ec.h_ep_dn[old_ge] = h_old_dev + EXP_UP_BYTES;

        ec.exp_to_hslot[(size_t) ge] = -1;
        ec.exp_to_vslot[(size_t) ge] = victim;
        ec.slot_to_exp[(size_t) victim] = ge;
        ec.slot_ref[(size_t) victim] = 1;
        ec.free_hslot = src_hs;
        ec.h_ep_up[ge] = d_slot;
        ec.h_ep_dn[ge] = d_slot + EXP_UP_BYTES;
        ++did_swaps;
        ec.swaps.fetch_add(1, std::memory_order_relaxed);
    }

    if (did_swaps > 0) {
        const size_t tbl_bytes = (size_t) ec.total_experts * sizeof(const char*);
        ck(cudaMemcpyAsync(ec.d_ep_up_all, ec.h_ep_up, tbl_bytes, cudaMemcpyHostToDevice, st), "prefill promote ptrs up");
        ck(cudaMemcpyAsync(ec.d_ep_dn_all, ec.h_ep_dn, tbl_bytes, cudaMemcpyHostToDevice, st), "prefill promote ptrs dn");
        ck(cudaStreamSynchronize(st), "prefill promote sync");
#if !defined(NDEBUG)
        check_ecache_invariants(ec);
#else
        if (env_long("FNX_ECACHE_CHECK", 0) != 0) check_ecache_invariants(ec);
#endif
    }
}

}  // namespace fnx::nc
