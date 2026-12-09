// CPU unit tests for load-time PEFT LoRA adapter merging into GGUF Q8_0 weights (lora_merge.hpp + Gguf).
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "lora_merge.hpp"
#include "tensor_convert.hpp"

namespace {

std::string tmp_dir() {
    static int seq = 0;
    const std::string d = "/tmp/strata_lora_merge_test_" + std::to_string(++seq);
    const std::string cmd = "mkdir -p " + d;
    if (std::system(cmd.c_str()) != 0) throw std::runtime_error("mkdir failed: " + d);
    return d;
}

void write_bytes(const std::string& path, const void* data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write((const char*)data, (std::streamsize)n);
    if (!f) throw std::runtime_error("write failed " + path);
}

void write_text(const std::string& path, const std::string& s) {
    write_bytes(path, s.data(), s.size());
}

struct MiniTensor {
    std::string name;
    uint32_t type;
    int64_t ne0, ne1;
    std::vector<uint8_t> bytes;
};

// Writes a minimal valid v3 GGUF file containing the given 2D tensors (32-byte aligned data section).
void write_mini_gguf(const std::string& path, const std::vector<MiniTensor>& tensors) {
    std::vector<uint8_t> buf;
    auto push = [&](const void* p, size_t n) {
        const size_t at = buf.size();
        buf.resize(at + n);
        std::memcpy(buf.data() + at, p, n);
    };
    auto push_u32 = [&](uint32_t v) { push(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push(&v, 8); };
    auto push_str = [&](const std::string& s) {
        push_u64(s.size());
        push(s.data(), s.size());
    };

    push("GGUF", 4);
    push_u32(3);                 // version 3
    push_u64(tensors.size());    // n_tensors
    push_u64(0);                 // n_kv

    uint64_t off = 0;
    for (const auto& t : tensors) {
        push_str(t.name);
        push_u32(2);             // n_dims
        push_u64((uint64_t)t.ne0);
        push_u64((uint64_t)t.ne1);
        push_u32(t.type);
        push_u64(off);
        off += (t.bytes.size() + 31) & ~size_t(31);
    }
    while (buf.size() % 32 != 0) buf.push_back(0);
    for (const auto& t : tensors) {
        push(t.bytes.data(), t.bytes.size());
        while (buf.size() % 32 != 0) buf.push_back(0);
    }
    write_bytes(path, buf.data(), buf.size());
}

struct MiniST {
    std::string name;
    std::string dtype;
    int64_t d0, d1;
    std::vector<uint8_t> bytes;
};

void write_safetensors(const std::string& path, const std::vector<MiniST>& tensors) {
    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + std::to_string(t.d0) + "," +
               std::to_string(t.d1) + "],\"data_offsets\":[" + std::to_string(off) + "," +
               std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    std::vector<uint8_t> out;
    const uint64_t hlen = hdr.size();
    out.resize(8 + hdr.size() + off);
    std::memcpy(out.data(), &hlen, 8);
    std::memcpy(out.data() + 8, hdr.data(), hdr.size());
    size_t pos = 8 + hdr.size();
    for (const auto& t : tensors) {
        std::memcpy(out.data() + pos, t.bytes.data(), t.bytes.size());
        pos += t.bytes.size();
    }
    write_bytes(path, out.data(), out.size());
}

uint16_t f2bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

std::vector<uint8_t> encode_floats(const std::vector<float>& v, const std::string& dtype) {
    std::vector<uint8_t> out;
    if (dtype == "F32") {
        out.resize(v.size() * 4);
        std::memcpy(out.data(), v.data(), out.size());
    } else if (dtype == "BF16") {
        out.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t b = f2bf16(v[i]);
            std::memcpy(out.data() + i * 2, &b, 2);
        }
    } else if (dtype == "F16") {
        out.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t h = fnx::conv::f2h(v[i]);
            std::memcpy(out.data() + i * 2, &h, 2);
        }
    }
    return out;
}

void test_end_to_end_merge(const std::string& adapter_dtype, uint32_t base_type, bool rslora, float user_scale,
                           bool pass_file_directly) {
    const std::string dir = tmp_dir();
    const int64_t in_dim = 64;
    const int64_t out_dim = 48;
    const int64_t rank = 4;
    const double alpha = 8.0;

    std::vector<float> base_f((size_t)(out_dim * in_dim));
    for (size_t i = 0; i < base_f.size(); ++i) base_f[i] = 0.01f * (float)((int)(i % 29) - 14);

    std::vector<uint8_t> base_bytes;
    if (base_type == fnx::T_Q8_0) {
        base_bytes.resize(base_f.size() / 32 * 34);
        fnx::conv::quantize_q8_0(base_f.data(), base_f.size(), base_bytes.data());
    } else if (base_type == fnx::T_BF16) {
        base_bytes = encode_floats(base_f, "BF16");
    } else {
        throw std::runtime_error("unexpected base_type");
    }

    // Reconstruct exact dequantized base to isolate merge precision from base quantization.
    std::vector<float> base_deq(base_f.size());
    fnx::conv::dequantize(base_type, base_bytes.data(), base_f.size(), base_deq.data());

    const std::string gguf_path = dir + "/model.gguf";
    write_mini_gguf(gguf_path, {
        {"blk.3.attn_q.weight", base_type, in_dim, out_dim, base_bytes},
        {"blk.3.attn_output.weight", base_type, in_dim, out_dim, base_bytes},
    });

    std::vector<float> a_f((size_t)(rank * in_dim));
    std::vector<float> b_f((size_t)(out_dim * rank));
    for (size_t i = 0; i < a_f.size(); ++i) a_f[i] = 0.05f * (float)((int)(i % 13) - 6);
    for (size_t i = 0; i < b_f.size(); ++i) b_f[i] = 0.04f * (float)((int)(i % 11) - 5);

    const std::string ad_dir = dir + "/adapter";
    if (std::system(("mkdir -p " + ad_dir).c_str()) != 0) throw std::runtime_error("mkdir adapter failed");
    write_text(ad_dir + "/adapter_config.json",
               std::string("{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"bias\":\"none\",\"use_dora\":false,\"use_rslora\":") +
                   (rslora ? "true" : "false") + ",\"rank_pattern\":{},\"alpha_pattern\":{}}");
    const std::string st_path = ad_dir + "/adapter_model.safetensors";
    write_safetensors(st_path, {
        {"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight", adapter_dtype, rank, in_dim,
         encode_floats(a_f, adapter_dtype)},
        {"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight", adapter_dtype, out_dim, rank,
         encode_floats(b_f, adapter_dtype)},
        {"base_model.model.model.layers.3.self_attn.o_proj.lora_A.default.weight", adapter_dtype, rank, in_dim,
         encode_floats(a_f, adapter_dtype)},
        {"base_model.model.model.layers.3.self_attn.o_proj.lora_B.default.weight", adapter_dtype, out_dim, rank,
         encode_floats(b_f, adapter_dtype)},
    });

    fnx::Gguf g(gguf_path, false, pass_file_directly ? st_path : ad_dir, user_scale);
    assert(g.lora_merged() == 2);

    const double scale = (rslora ? (alpha / std::sqrt((double)rank)) : (alpha / (double)rank)) * (double)user_scale;
    for (const char* tname : {"blk.3.attn_q.weight", "blk.3.attn_output.weight"}) {
        const fnx::Tensor& t = g.t(tname);
        assert(t.type == fnx::T_Q8_0);
        assert(t.shard == -1);
        assert(t.data != nullptr);
        std::vector<float> got(base_f.size());
        fnx::conv::dequantize(t.type, t.data, got.size(), got.data());

        float max_err = 0.0f;
        for (int64_t r = 0; r < out_dim; ++r) {
            for (int64_t c = 0; c < in_dim; ++c) {
                double acc = base_deq[(size_t)(r * in_dim + c)];
                for (int64_t k = 0; k < rank; ++k)
                    acc += scale * (double)b_f[(size_t)(r * rank + k)] * (double)a_f[(size_t)(k * in_dim + c)];
                max_err = std::fmax(max_err, std::fabs(got[(size_t)(r * in_dim + c)] - (float)acc));
            }
        }
        // Q8_0 step is amax/127 (~0.004 here); BF16/F16 adapter adds tiny rounding.
        assert(max_err < 0.01f);
    }

    // Verify owned LoRA buffers can be released cleanly after GPU upload.
    const size_t released = g.release_owned_except({});
    assert(released > 0);
    assert(g.t("blk.3.attn_q.weight").data == nullptr);
}

void test_error_cases() {
    // 1. Unsupported module (linear_attn) must fail loudly.
    {
        const std::string dir = tmp_dir();
        write_text(dir + "/adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8}");
        std::vector<float> z(4 * 32, 0.0f);
        write_safetensors(dir + "/adapter_model.safetensors", {
            {"base_model.model.model.language_model.layers.0.linear_attn.in_proj.lora_A.weight", "F32", 4, 32, encode_floats(z, "F32")},
            {"base_model.model.model.language_model.layers.0.linear_attn.in_proj.lora_B.weight", "F32", 32, 4, encode_floats(z, "F32")},
        });
        bool threw = false;
        try {
            (void)fnx::lora::load_adapter(dir);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    }
    // 2. DoRA must be rejected.
    {
        const std::string dir = tmp_dir();
        write_text(dir + "/adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"use_dora\":true}");
        write_safetensors(dir + "/adapter_model.safetensors", {});
        bool threw = false;
        try {
            (void)fnx::lora::load_adapter(dir);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    }
    // 3. Missing lora_B must be rejected.
    {
        const std::string dir = tmp_dir();
        write_text(dir + "/adapter_config.json", "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8}");
        std::vector<float> z(4 * 32, 0.0f);
        write_safetensors(dir + "/adapter_model.safetensors", {
            {"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight", "F32", 4, 32, encode_floats(z, "F32")},
        });
        bool threw = false;
        try {
            (void)fnx::lora::load_adapter(dir);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    }
}

}  // namespace

int main() {
    test_end_to_end_merge("F32", fnx::T_Q8_0, false, 1.0f, false);
    test_end_to_end_merge("BF16", fnx::T_BF16, false, 1.0f, true);
    test_end_to_end_merge("F16", fnx::T_Q8_0, true, 0.5f, false);
    test_end_to_end_merge("F32", fnx::T_Q8_0, false, 0.0f, false);
    test_error_cases();
    std::printf("lora_merge_test: ALL PASSED\n");
    return 0;
}
