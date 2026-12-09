// Load-time PEFT LoRA adapter merger for fnx/strata-split: reads a Hugging Face PEFT LoRA directory
// (adapter_config.json + adapter_model.safetensors, or direct .safetensors path) targeting full-attention
// projections (self_attn.{q,k,v,o}_proj), dequantizes each matched GGUF tensor to FP32, merges
// W' = W + scale * (B @ A), and re-quantizes once to Q8_0 into owned host memory before card slicing.
// Zero runtime overhead and full compatibility with Q8S decode/prefill kernels and FNX_ATTN_HEAD_SPLIT.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf.hpp"
#include "tensor_convert.hpp"

namespace fnx::lora {

namespace detail {

struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> a;
    std::map<std::string, JVal> o;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
};

class JParser {
public:
    JParser(const char* p, size_t len) : p_(p), end_(p + len) {}

    JVal parse() {
        skip_ws();
        JVal v = parse_val();
        skip_ws();
        if (p_ != end_) throw std::runtime_error("lora_merge: trailing characters in JSON");
        return v;
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    char peek() const {
        if (p_ >= end_) throw std::runtime_error("lora_merge: unexpected end of JSON");
        return *p_;
    }

    JVal parse_val() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') {
            JVal v;
            v.type = JVal::Str;
            v.s = parse_str();
            return v;
        }
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num();
        throw std::runtime_error(std::string("lora_merge: unexpected JSON token '") + c + "'");
    }

    std::string parse_str() {
        if (peek() != '"') throw std::runtime_error("lora_merge: expected '\"'");
        ++p_;
        std::string out;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) throw std::runtime_error("lora_merge: unterminated string escape");
            const char e = *p_++;
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (end_ - p_ < 4) throw std::runtime_error("lora_merge: truncated \\u escape");
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char h = p_[i];
                        code <<= 4;
                        if (h >= '0' && h <= '9') code |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') code |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') code |= (unsigned)(h - 'A' + 10);
                        else throw std::runtime_error("lora_merge: invalid hex in \\u escape");
                    }
                    p_ += 4;
                    if (code < 0x80) {
                        out.push_back((char)code);
                    } else if (code < 0x800) {
                        out.push_back((char)(0xC0 | (code >> 6)));
                        out.push_back((char)(0x80 | (code & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (code >> 12)));
                        out.push_back((char)(0x80 | ((code >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (code & 0x3F)));
                    }
                    break;
                }
                default:
                    throw std::runtime_error(std::string("lora_merge: unknown escape \\") + e);
            }
        }
        throw std::runtime_error("lora_merge: unterminated JSON string");
    }

    JVal parse_obj() {
        ++p_;   // '{'
        JVal v;
        v.type = JVal::Obj;
        skip_ws();
        if (peek() == '}') {
            ++p_;
            return v;
        }
        for (;;) {
            skip_ws();
            std::string k = parse_str();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("lora_merge: expected ':' in JSON object");
            ++p_;
            v.o.emplace(std::move(k), parse_val());
            skip_ws();
            const char c = peek();
            if (c == '}') {
                ++p_;
                return v;
            }
            if (c != ',') throw std::runtime_error("lora_merge: expected ',' or '}' in JSON object");
            ++p_;
        }
    }

    JVal parse_arr() {
        ++p_;   // '['
        JVal v;
        v.type = JVal::Arr;
        skip_ws();
        if (peek() == ']') {
            ++p_;
            return v;
        }
        for (;;) {
            v.a.push_back(parse_val());
            skip_ws();
            const char c = peek();
            if (c == ']') {
                ++p_;
                return v;
            }
            if (c != ',') throw std::runtime_error("lora_merge: expected ',' or ']' in JSON array");
            ++p_;
        }
    }

    JVal parse_bool() {
        JVal v;
        v.type = JVal::Bool;
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            v.b = true;
            return v;
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            v.b = false;
            return v;
        }
        throw std::runtime_error("lora_merge: invalid JSON boolean");
    }

    JVal parse_null() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JVal{};
        }
        throw std::runtime_error("lora_merge: invalid JSON null");
    }

    JVal parse_num() {
        const char* start = p_;
        if (*p_ == '-') ++p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        JVal v;
        v.type = JVal::Num;
        v.n = std::stod(std::string(start, p_));
        return v;
    }
};

inline std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("lora_merge: cannot open " + path);
    const std::streamoff sz = f.tellg();
    if (sz < 0) throw std::runtime_error("lora_merge: cannot stat " + path);
    std::vector<uint8_t> buf((size_t)sz);
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read((char*)buf.data(), sz))
        throw std::runtime_error("lora_merge: failed to read " + path);
    return buf;
}

inline bool ends_with(const std::string& s, const char* suffix) {
    const size_t sl = std::strlen(suffix);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suffix) == 0;
}

inline void resolve_paths(const std::string& input, std::string& config_path, std::string& safetensors_path) {
    if (input.empty()) throw std::runtime_error("lora_merge: empty adapter path");
    if (ends_with(input, ".safetensors")) {
        safetensors_path = input;
        const size_t slash = input.find_last_of("/\\");
        const std::string dir = (slash == std::string::npos) ? "." : input.substr(0, slash);
        config_path = dir + "/adapter_config.json";
    } else {
        std::string dir = input;
        while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
        config_path = dir + "/adapter_config.json";
        safetensors_path = dir + "/adapter_model.safetensors";
    }
}

// Maps HF PEFT tensor name to GGUF tensor name and sets is_b (false = lora_A, true = lora_B).
// Accepts names like:
//   base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight
//   base_model.model.model.layers.3.self_attn.o_proj.lora_B.default.weight
inline bool map_peft_name(const std::string& name, std::string& gguf_name, bool& is_b) {
    const std::string layers_tok = ".layers.";
    const size_t lp = name.find(layers_tok);
    if (lp == std::string::npos) return false;
    size_t pos = lp + layers_tok.size();
    size_t num_end = pos;
    while (num_end < name.size() && name[num_end] >= '0' && name[num_end] <= '9') ++num_end;
    if (num_end == pos) return false;
    const std::string layer_str = name.substr(pos, num_end - pos);

    const std::string sa_tok = ".self_attn.";
    if (name.compare(num_end, sa_tok.size(), sa_tok) != 0) return false;
    const size_t proj_start = num_end + sa_tok.size();
    const size_t proj_dot = name.find('.', proj_start);
    if (proj_dot == std::string::npos) return false;
    const std::string proj = name.substr(proj_start, proj_dot - proj_start);

    const char* gguf_suffix = nullptr;
    if (proj == "q_proj") gguf_suffix = ".attn_q.weight";
    else if (proj == "k_proj") gguf_suffix = ".attn_k.weight";
    else if (proj == "v_proj") gguf_suffix = ".attn_v.weight";
    else if (proj == "o_proj") gguf_suffix = ".attn_output.weight";
    else return false;

    const std::string tail = name.substr(proj_dot);
    if (tail == ".lora_A.weight" || tail == ".lora_A.default.weight") {
        is_b = false;
    } else if (tail == ".lora_B.weight" || tail == ".lora_B.default.weight") {
        is_b = true;
    } else {
        return false;
    }
    gguf_name = "blk." + layer_str + gguf_suffix;
    return true;
}

inline size_t dtype_bytes(const std::string& dtype) {
    if (dtype == "F32") return 4;
    if (dtype == "BF16" || dtype == "F16") return 2;
    throw std::runtime_error("lora_merge: unsupported safetensors dtype '" + dtype + "' (expected F32, BF16, or F16)");
}

inline void decode_to_f32(const std::string& dtype, const uint8_t* src, size_t n, float* dst) {
    if (dtype == "F32") {
        std::memcpy(dst, src, n * 4);
    } else if (dtype == "BF16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b;
            std::memcpy(&b, src + i * 2, 2);
            dst[i] = conv::bf2f(b);
        }
    } else if (dtype == "F16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, src + i * 2, 2);
            dst[i] = conv::h2f(h);
        }
    } else {
        throw std::runtime_error("lora_merge: unsupported dtype '" + dtype + "'");
    }
}

}  // namespace detail

struct TensorView {
    std::string dtype;
    int64_t rows = 0;
    int64_t cols = 0;
    size_t offset = 0;
    size_t nbytes = 0;
};

struct Pair {
    std::string gguf_name;
    int64_t rank = 0;
    int64_t in_dim = 0;
    int64_t out_dim = 0;
    TensorView a;   // [rank, in_dim]
    TensorView b;   // [out_dim, rank]
};

struct Adapter {
    int r = 0;
    double lora_alpha = 0.0;
    bool use_rslora = false;
    float effective_scale = 0.0f;   // (lora_alpha / (rslora ? sqrt(r) : r)) * user_scale
    std::vector<uint8_t> raw;       // safetensors bytes (owned for the duration of merge)
    size_t data_base = 0;
    std::vector<Pair> pairs;
};

inline Adapter load_adapter(const std::string& path, float user_scale = 1.0f) {
    if (!std::isfinite(user_scale)) throw std::runtime_error("lora_merge: --lora-scale must be finite");
    std::string cfg_path, st_path;
    detail::resolve_paths(path, cfg_path, st_path);

    // 1. Parse adapter_config.json
    const auto cfg_bytes = detail::read_file_bytes(cfg_path);
    const detail::JVal cfg = detail::JParser((const char*)cfg_bytes.data(), cfg_bytes.size()).parse();
    if (cfg.type != detail::JVal::Obj) throw std::runtime_error("lora_merge: adapter_config.json root is not an object");

    if (const auto* pt = cfg.get("peft_type"); pt && pt->type == detail::JVal::Str && pt->s != "LORA")
        throw std::runtime_error("lora_merge: unsupported peft_type '" + pt->s + "' (only LORA is supported)");
    if (const auto* dora = cfg.get("use_dora"); dora && dora->type == detail::JVal::Bool && dora->b)
        throw std::runtime_error("lora_merge: use_dora=true is not supported");
    if (const auto* lb = cfg.get("lora_bias"); lb && lb->type == detail::JVal::Bool && lb->b)
        throw std::runtime_error("lora_merge: lora_bias=true is not supported");
    if (const auto* bi = cfg.get("bias"); bi && bi->type == detail::JVal::Str && bi->s != "none")
        throw std::runtime_error("lora_merge: bias='" + bi->s + "' is not supported (expected 'none')");
    if (const auto* rp = cfg.get("rank_pattern"); rp && rp->type == detail::JVal::Obj && !rp->o.empty())
        throw std::runtime_error("lora_merge: non-empty rank_pattern is not supported");
    if (const auto* ap = cfg.get("alpha_pattern"); ap && ap->type == detail::JVal::Obj && !ap->o.empty())
        throw std::runtime_error("lora_merge: non-empty alpha_pattern is not supported");

    const auto* rv = cfg.get("r");
    const auto* av = cfg.get("lora_alpha");
    if (!rv || rv->type != detail::JVal::Num || rv->n <= 0.0 || std::floor(rv->n) != rv->n)
        throw std::runtime_error("lora_merge: adapter_config.json missing valid positive integer 'r'");
    if (!av || av->type != detail::JVal::Num || !std::isfinite(av->n))
        throw std::runtime_error("lora_merge: adapter_config.json missing valid numeric 'lora_alpha'");

    Adapter ad;
    ad.r = (int)rv->n;
    ad.lora_alpha = av->n;
    if (const auto* rs = cfg.get("use_rslora"); rs && rs->type == detail::JVal::Bool) ad.use_rslora = rs->b;
    const double base_scale = ad.use_rslora ? (ad.lora_alpha / std::sqrt((double)ad.r)) : (ad.lora_alpha / (double)ad.r);
    ad.effective_scale = (float)(base_scale * (double)user_scale);

    // 2. Parse adapter_model.safetensors
    ad.raw = detail::read_file_bytes(st_path);
    if (ad.raw.size() < 8) throw std::runtime_error("lora_merge: truncated safetensors file " + st_path);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, ad.raw.data(), 8);
    if (hdr_len == 0 || hdr_len > (64ULL << 20) || 8ULL + hdr_len > ad.raw.size())
        throw std::runtime_error("lora_merge: invalid safetensors header length in " + st_path);
    ad.data_base = (size_t)(8ULL + hdr_len);

    const detail::JVal hdr = detail::JParser((const char*)(ad.raw.data() + 8), (size_t)hdr_len).parse();
    if (hdr.type != detail::JVal::Obj) throw std::runtime_error("lora_merge: safetensors header is not an object");

    struct Partial {
        bool has_a = false, has_b = false;
        TensorView a, b;
    };
    std::map<std::string, Partial> grouped;

    for (const auto& [tname, entry] : hdr.o) {
        if (tname == "__metadata__") continue;
        if (entry.type != detail::JVal::Obj)
            throw std::runtime_error("lora_merge: malformed safetensors entry for " + tname);

        std::string gguf_name;
        bool is_b = false;
        if (!detail::map_peft_name(tname, gguf_name, is_b))
            throw std::runtime_error("lora_merge: unsupported adapter tensor '" + tname +
                                     "' (only full-attention self_attn.{q,k,v,o}_proj LoRA weights are supported)");

        const auto* dt = entry.get("dtype");
        const auto* sh = entry.get("shape");
        const auto* off = entry.get("data_offsets");
        if (!dt || dt->type != detail::JVal::Str || !sh || sh->type != detail::JVal::Arr || sh->a.size() != 2 ||
            !off || off->type != detail::JVal::Arr || off->a.size() != 2)
            throw std::runtime_error("lora_merge: malformed metadata for " + tname);

        const size_t elem_sz = detail::dtype_bytes(dt->s);
        const int64_t d0 = (int64_t)sh->a[0].n;
        const int64_t d1 = (int64_t)sh->a[1].n;
        const uint64_t o0 = (uint64_t)off->a[0].n;
        const uint64_t o1 = (uint64_t)off->a[1].n;
        if (d0 <= 0 || d1 <= 0 || o1 < o0 || ad.data_base + o1 > ad.raw.size() ||
            (size_t)(o1 - o0) != (size_t)d0 * (size_t)d1 * elem_sz)
            throw std::runtime_error("lora_merge: invalid shape/offsets for " + tname);

        TensorView tv{dt->s, d0, d1, (size_t)o0, (size_t)(o1 - o0)};
        Partial& p = grouped[gguf_name];
        if (is_b) {
            if (p.has_b) throw std::runtime_error("lora_merge: duplicate lora_B for " + gguf_name);
            p.b = std::move(tv);
            p.has_b = true;
        } else {
            if (p.has_a) throw std::runtime_error("lora_merge: duplicate lora_A for " + gguf_name);
            p.a = std::move(tv);
            p.has_a = true;
        }
    }

    if (grouped.empty()) throw std::runtime_error("lora_merge: no LoRA tensors found in " + st_path);

    ad.pairs.reserve(grouped.size());
    for (auto& [gguf_name, p] : grouped) {
        if (!p.has_a || !p.has_b)
            throw std::runtime_error("lora_merge: incomplete LoRA pair (missing A or B) for " + gguf_name);
        if (p.a.rows != p.b.cols)
            throw std::runtime_error("lora_merge: rank mismatch between lora_A and lora_B for " + gguf_name);
        if (p.a.rows != ad.r)
            throw std::runtime_error("lora_merge: tensor rank " + std::to_string(p.a.rows) + " disagrees with adapter_config r=" +
                                     std::to_string(ad.r) + " for " + gguf_name);
        ad.pairs.push_back(Pair{gguf_name, p.a.rows, p.a.cols, p.b.rows, std::move(p.a), std::move(p.b)});
    }
    return ad;
}

// Merges one LoRA pair into GGUF tensor `t`, writing the merged Q8_0 bytes into `out` and updating `t`.
inline void merge_tensor_q8_0(const Adapter& ad, const Pair& p, Tensor& t, std::vector<uint8_t>& out) {
    if (t.n_dims != 2 || t.ne[0] != p.in_dim || t.ne[1] != p.out_dim)
        throw std::runtime_error("lora_merge: shape mismatch for " + t.name + ": GGUF has [" + std::to_string(t.ne[1]) + ", " +
                                 std::to_string(t.ne[0]) + "], LoRA expects [" + std::to_string(p.out_dim) + ", " +
                                 std::to_string(p.in_dim) + "]");
    if (t.ne[0] % 32 != 0)
        throw std::runtime_error("lora_merge: " + t.name + " ne[0]=" + std::to_string(t.ne[0]) + " is not a multiple of 32 for Q8_0");

    const size_t n = (size_t)p.out_dim * (size_t)p.in_dim;
    const TypeInfo from = type_info(t.type);
    if (n % (size_t)from.block != 0)
        throw std::runtime_error("lora_merge: " + t.name + " element count is not a whole number of blocks");

    std::vector<float> w(n);
    conv::dequantize(t.type, t.data, n, w.data());

    const float scale = ad.effective_scale;
    if (scale != 0.0f) {
        std::vector<float> a_f((size_t)p.rank * (size_t)p.in_dim);
        std::vector<float> b_f((size_t)p.out_dim * (size_t)p.rank);
        detail::decode_to_f32(p.a.dtype, ad.raw.data() + ad.data_base + p.a.offset, a_f.size(), a_f.data());
        detail::decode_to_f32(p.b.dtype, ad.raw.data() + ad.data_base + p.b.offset, b_f.size(), b_f.data());

        const int64_t rows = p.out_dim, cols = p.in_dim, rank = p.rank;
        for (int64_t row = 0; row < rows; ++row) {
            float* dst = w.data() + (size_t)row * (size_t)cols;
            const float* brow = b_f.data() + (size_t)row * (size_t)rank;
            for (int64_t k = 0; k < rank; ++k) {
                const float bk = brow[k] * scale;
                if (bk == 0.0f) continue;
                const float* ak = a_f.data() + (size_t)k * (size_t)cols;
                for (int64_t col = 0; col < cols; ++col) dst[col] += bk * ak[col];
            }
        }
    }

    out.resize(n / 32 * 34);
    conv::quantize_q8_0(w.data(), n, out.data());
    t.type = T_Q8_0;
    t.data = out.data();
    t.nbytes = out.size();
    t.shard = -1;
    t.offset = 0;
}

}  // namespace fnx::lora
