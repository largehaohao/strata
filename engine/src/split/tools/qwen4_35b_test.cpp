// Host-only unit test for Qwen4-35B-A3B (FNX_QWEN4_35B=1) split geometry, GGUF load-time conversion,
// merged-tensor recognition, MmTile<T_Q6_K> dequantization math, and expert residency planning.
#include "model.hpp"
#include "expert_residency.hpp"
#include "mtp_experts.hpp"
#include "tensor_convert.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace fnx;

static_assert(FNX_QWEN4_35B == 1, "must compile with FNX_QWEN4_35B=1");
static_assert(N == 2048 && HC == 4 && D == 8192 && LR == 256, "Qwen4-35B-A3B hidden/HC geometry");
static_assert(NL == 40 && NEXP == 256 && TOPK == 8 && FF == 512 && FF_SH == 512, "Qwen4-35B-A3B MoE geometry");
static_assert(NKH == 16 && NVH == 32 && HS == 128 && NQH == 16 && NKVH == 2 && HD == 256, "Qwen4-35B-A3B attention/GDN geometry");
static_assert(PLE_LAYER == 1 && PLE_ORDERS == 3 && PLE_HEADS == 16 && PLE_DIM == 128, "Qwen4-35B-A3B PLE geometry");
static_assert(PLE_HEADS * PLE_DIM == N, "PLE tiling matches N");
static_assert(FF_CARD_MAX == 256, "2-card FF slice is 256 (exact 256-value K-quant block alignment)");
static_assert(sizeof(CardW) == 888, "CardW size for NL=40 matches model.cpp assertion");

void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
void append_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct FakeTensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type;
    std::vector<uint8_t> data;
};

void write_test_gguf(const std::string& path, const std::vector<FakeTensor>& ts) {
    std::vector<uint8_t> out;
    append_u32(out, 0x46554747u);  // GGUF
    append_u32(out, 3u);           // version
    append_u64(out, ts.size());    // n_tensors
    append_u64(out, 1u);           // n_kv
    append_str(out, "general.architecture");
    append_u32(out, 8u);
    append_str(out, "qwen4exp");

    uint64_t off = 0;
    for (const auto& t : ts) {
        append_str(out, t.name);
        append_u32(out, (uint32_t) t.ne.size());
        for (uint64_t d : t.ne) append_u64(out, d);
        append_u32(out, t.type);
        append_u64(out, off);
        off += (t.data.size() + 31ull) & ~31ull;
    }
    while (out.size() % 32 != 0) out.push_back(0);
    for (const auto& t : ts) {
        out.insert(out.end(), t.data.begin(), t.data.end());
        while (out.size() % 32 != 0) out.push_back(0);
    }
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize) out.size());
}

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

void test_wanted_types() {
    check(conv::wanted_type("blk.0.hc_attn_down_inject.weight") == T_Q8_0, "hc_attn_down_inject -> Q8_0");
    check(conv::wanted_type("blk.0.hc_ffn_down_inject.weight") == T_Q8_0, "hc_ffn_down_inject -> Q8_0");
    check(conv::wanted_type("blk.0.attn_qkv_gate.weight") == T_Q8_0, "attn_qkv_gate -> Q8_0");
    check(conv::wanted_type("blk.0.ssm_beta_alpha.weight") == T_F32, "ssm_beta_alpha -> F32 (lossless)");
    check(conv::wanted_type("blk.40.nextn.eh_proj.weight") == T_Q8_0, "nextn.eh_proj -> Q8_0");
    check(conv::wanted_type("blk.40.nextn.hc_head_down.weight") == T_Q8_0, "nextn.hc_head_down -> Q8_0");
    check(conv::wanted_type("blk.40.nextn.hc_head_up.weight") == T_Q8_0, "nextn.hc_head_up -> Q8_0");
    check(conv::wanted_type("blk.1.ple_key.weight") == T_Q8_0, "ple_key -> Q8_0");
    check(conv::wanted_type("blk.1.ple_value.weight") == T_Q8_0, "ple_value -> Q8_0");
    check(conv::wanted_type("blk.1.ple_conv1d.weight") == T_F32, "ple_conv1d -> F32");
    check(conv::wanted_type("output.weight") == T_Q8_0, "output.weight -> Q8_0");
    check(conv::wanted_type("token_embd.weight") == T_Q8_0, "token_embd.weight -> Q8_0");
    check(conv::wanted_type("blk.0.ffn_down_exps.weight") == 0xFFFFFFFFu, "routed experts untouched");
}

void test_gguf_conversion() {
    const std::string path = (std::filesystem::temp_directory_path() / "qwen4_35b_unit_test.gguf").string();
    std::vector<FakeTensor> ts;
    ts.push_back({"token_embd.weight", {32, 2}, T_IQ4_NL, std::vector<uint8_t>(2 * 18, 0)});
    ts.push_back({"output.weight", {256, 1}, T_Q6_K, std::vector<uint8_t>(210, 0)});
    ts.push_back({"blk.1.ple_key.weight", {32, 1}, T_BF16, std::vector<uint8_t>(32 * 2, 0)});
    ts.push_back({"blk.1.ple_conv1d.weight", {4, 2}, T_F16, std::vector<uint8_t>(8 * 2, 0)});
    ts.push_back({"blk.0.hc_attn_down_inject.weight", {32, 2}, T_Q8_0, std::vector<uint8_t>(2 * 34, 0)});
    ts.push_back({"blk.39.ffn_down_exps.weight", {256, 1, 1}, T_Q6_K, std::vector<uint8_t>(210, 0)});
    write_test_gguf(path, ts);

    Gguf g(path);
    check(g.converted() == 4, "4 dense/small tensors converted");
    check(g.t("token_embd.weight").type == T_Q8_0, "token_embd converted to Q8_0");
    check(g.t("output.weight").type == T_Q8_0, "output converted to Q8_0");
    check(g.t("blk.1.ple_key.weight").type == T_Q8_0, "ple_key converted to Q8_0");
    check(g.t("blk.1.ple_conv1d.weight").type == T_F32, "ple_conv1d converted to F32");
    check(g.t("blk.0.hc_attn_down_inject.weight").type == T_Q8_0, "hc_attn_down_inject stays Q8_0");
    check(g.t("blk.0.hc_attn_down_inject.weight").shard == 0, "untouched tensor stays mmap-backed");
    check(g.t("blk.39.ffn_down_exps.weight").type == T_Q6_K, "routed Q6_K expert stays Q6_K");
    std::filesystem::remove(path);
}

// Verify MmTile<T_Q6_K> indexing & dequantization math against conv::dequantize(T_Q6_K)
void test_q6k_tile_math() {
    uint8_t blk[210];
    uint32_t seed = 0x12345678u;
    for (int i = 0; i < 208; ++i) {
        seed = seed * 1664525u + 1013904223u;
        blk[i] = (uint8_t) (seed >> 24);
    }
    const uint16_t d_raw = conv::f2h(0.03125f);
    std::memcpy(blk + 208, &d_raw, 2);

    float ref[256];
    conv::dequantize(T_Q6_K, blk, 256, ref);

    float got[256] = {};
    for (int k0 = 0; k0 < 256; k0 += 64) {
        for (int i = 0; i < 2; ++i) {
            const int half = (k0 % 256) / 128;
            const int upper = (k0 % 128) != 0 ? 1 : 0;
            const int l0 = 16 * i;
            const uint8_t* ql_base = blk + 64 * half;
            const uint8_t* qh_base = blk + 128 + 32 * half;
            const uint8_t* sc_base = blk + 192 + 8 * half;
            uint32_t ql0[4], ql1[4], qh[4];
            std::memcpy(ql0, ql_base + l0, 16);
            std::memcpy(ql1, ql_base + 32 + l0, 16);
            std::memcpy(qh, qh_base + l0, 16);
            const int8_t sc0 = (int8_t) sc_base[4 * upper + i];
            const int8_t sc1 = (int8_t) sc_base[4 * upper + 2 + i];
            uint16_t dr;
            std::memcpy(&dr, blk + 208, 2);
            const float d = conv::h2f(dr);
            const float s0 = d * (float) sc0, s1 = d * (float) sc1;
            const int nshift = upper ? 4 : 0;
            const int hshift0 = upper ? 4 : 0;
            const int hshift1 = upper ? 6 : 2;
            for (int w = 0; w < 4; ++w) {
                const uint32_t a = ((ql0[w] >> nshift) & 0x0F0F0F0Fu) | (((qh[w] >> hshift0) & 0x03030303u) << 4);
                const uint32_t b = ((ql1[w] >> nshift) & 0x0F0F0F0Fu) | (((qh[w] >> hshift1) & 0x03030303u) << 4);
                for (int j = 0; j < 4; ++j) {
                    const int qa = (int) ((a >> (8 * j)) & 0xFFu);
                    const int qb = (int) ((b >> (8 * j)) & 0xFFu);
                    got[k0 + l0 + 4 * w + j] = (float) qa * s0 - 32.0f * s0;
                    got[k0 + 32 + l0 + 4 * w + j] = (float) qb * s1 - 32.0f * s1;
                }
            }
        }
    }
    for (int idx = 0; idx < 256; ++idx) {
        if (std::fabs(ref[idx] - got[idx]) > 1e-5f) {
            throw std::runtime_error("Q6_K tile mismatch at " + std::to_string(idx) + ": ref=" + std::to_string(ref[idx]) +
                                     " got=" + std::to_string(got[idx]));
        }
    }
}

void test_kquant_down_unit_partition() {
    // Verify sub-block partitioning in unit_dot<TA, DN_U=32> for qk=256 K-quant down weights (ffs=256 -> nb=8 units/row)
    struct Spec { const char* name; int qk; int qi; int vdr; };
    const Spec specs[] = {
        {"Q4_K", 256, 32, 2},
        {"Q5_K", 256, 32, 2},
        {"Q6_K", 256, 32, 1},
        {"IQ4_XS", 256, 32, 4},
        {"IQ3_S", 256, 32, 2},
        {"IQ2_S", 256, 16, 2},
    };
    constexpr int U = 32;
    for (const auto& sp : specs) {
        const int per_block = sp.qi / sp.vdr;
        const int k_units = sp.qk / U;
        check(sp.qk % U == 0 && per_block % k_units == 0, sp.name);
        const int step = per_block / k_units;
        std::vector<int> seen(sp.qi, 0);
        for (int u = 0; u < k_units; ++u) {
            const int kbx = u / k_units, sub = u % k_units;
            check(kbx == 0, "single 256-value block for ffs=256");
            for (int i = 0; i < step; ++i) {
                const int iqs = sp.vdr * (sub * step + i);
                check(iqs >= 0 && iqs + sp.vdr <= sp.qi, "iqs in bounds");
                for (int d = 0; d < sp.vdr; ++d) seen[iqs + d] += 1;
            }
        }
        for (int q = 0; q < sp.qi; ++q) check(seen[q] == 1, "exact 1-to-1 coverage of all block qi slots");
    }
}

void test_mtp_kquant_support() {
    check(mtp_expert_gu_supported(T_Q4_K), "MTP gu supports Q4_K");
    check(mtp_expert_gu_supported(T_Q5_K), "MTP gu supports Q5_K");
    check(mtp_expert_gu_supported(T_Q6_K), "MTP gu supports Q6_K");
    check(mtp_expert_down_supported(T_Q4_K), "MTP down supports Q4_K");
    check(mtp_expert_down_supported(T_Q5_K), "MTP down supports Q5_K");
    check(mtp_expert_down_supported(T_Q6_K), "MTP down supports Q6_K");
}

void test_residency() {
    std::vector<std::pair<size_t, size_t>> sizes((size_t) NL, {1024 * 1024, 512 * 1024});
    std::vector<double> scores((size_t) NL * NEXP, 1.0);
    auto plan = expert_residency(sizes, scores, NEXP, EXPERT_WINDOW_SLOTS, 0.0, 0);
    check(plan.count == 0 && plan.resident.size() == (size_t) NL, "zero-RAM plan keeps all 40x256 experts in VRAM");
}

}  // namespace

int main() {
    test_wanted_types();
    test_gguf_conversion();
    test_q6k_tile_math();
    test_kquant_down_unit_partition();
    test_mtp_kquant_support();
    test_residency();
    std::printf("qwen4_35b_test: PASS\n");
    return 0;
}
