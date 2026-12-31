// strata-split-nemochonk-N: dual-GPU split engine entrypoint speaking Strata's --serve stdin/stdout line protocol.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_images.hpp"
#include "nc_model.hpp"
#include "nc_spec_policy.hpp"
#include "nc_vision.hpp"
#include "lookup_v3.hpp"
#include "strata/core/serve_stop_bound.hpp"

namespace {

std::mutex g_out_mu;
void say(const std::string& line) {
    std::lock_guard<std::mutex> lk(g_out_mu);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

struct CliArgs {
    std::string gguf;
    std::string mtp_gguf;
    std::string mmproj;
    int max_ctx = 32768;
    int batch   = 1;
    int lookup_k = -1;
    int mtp_k = -1;
    int mtp_draft_vocab = 65536;
    int mtp_sampled_k = 0;   // most drafts to draw from the drafter's distribution for a sampled reply (0: take its likeliest tokens, mtp_k)
    int mtp_skip_lookup = 4;
    float mtp_stop_margin = 0.0f;
    bool lookup_sam = false;
    bool lookup_bigram = false;
    int lookup_bigram_k = 2;
    bool spec_sampled = false;
    bool spec_policy  = true;
    std::vector<int> eos_ids;
};

struct BigramFallbackDrafter {
    struct Slot {
        uint64_t key = 0;
        uint32_t next_pos = 0;
        uint32_t count = 0;
    };
    static constexpr uint32_t kMask = (1u << 17) - 1u;

    void reset(const std::vector<int>& prompt) {
        if (slots_.empty()) slots_.resize(kMask + 1u);
        std::fill(slots_.begin(), slots_.end(), Slot{});
        hist_.clear();
        hist_.reserve(prompt.size() + 1024);
        rounds_ = 0;
        ewma_acc_ = 0.5;
        cooldown_ = 0;
        append(prompt.data(), (int) prompt.size());
    }

    void append(const int* toks, int n) {
        if (n <= 0 || !toks) return;
        const size_t old_n = hist_.size();
        hist_.insert(hist_.end(), toks, toks + n);
        const size_t new_n = hist_.size();
        for (size_t i = std::max<size_t>(2, old_n); i < new_n; ++i) {
            record((int32_t) hist_[i - 2], (int32_t) hist_[i - 1], (uint32_t) i);
        }
    }

    std::vector<int> propose(int bk, int vocab_lim) {
        if (bk <= 0 || hist_.size() < 3) return {};
        if (cooldown_ > 0) {
            --cooldown_;
            return {};
        }
        const size_t n = hist_.size();
        const uint64_t key = pack_key((int32_t) hist_[n - 2], (int32_t) hist_[n - 1]);
        const Slot* s = find(key);
        if (!s || s->count < 2u || (size_t) s->next_pos >= n) return {};
        std::vector<int> out;
        out.reserve((size_t) bk);
        for (int j = 0; j < bk && (size_t) s->next_pos + (size_t) j < n; ++j) {
            const int tok = hist_[(size_t) s->next_pos + (size_t) j];
            if (tok < 0 || tok >= vocab_lim) break;
            out.push_back(tok);
        }
        return out;
    }

    void observe(int accepted) {
        ++rounds_;
        ewma_acc_ = 0.85 * ewma_acc_ + 0.15 * (double) accepted;
        if (rounds_ >= 4 && ewma_acc_ < 0.35) {
            cooldown_ = 8;
        }
    }

private:
    static uint64_t pack_key(int32_t a, int32_t b) {
        return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
    }

    static uint32_t hash_key(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        return (uint32_t) (k ^ (k >> 33)) & kMask;
    }

    void record(int32_t a, int32_t b, uint32_t next_pos) {
        const uint64_t key = pack_key(a, b);
        const uint32_t h0 = hash_key(key);
        uint32_t victim = h0;
        uint32_t min_pos = UINT32_MAX;
        for (uint32_t p = 0; p < 8u; ++p) {
            Slot& s = slots_[(h0 + p) & kMask];
            if (s.count == 0u) {
                s.key = key; s.next_pos = next_pos; s.count = 1u;
                return;
            }
            if (s.key == key) {
                s.next_pos = next_pos;
                if (s.count < UINT32_MAX) ++s.count;
                return;
            }
            if (s.next_pos < min_pos) { min_pos = s.next_pos; victim = (h0 + p) & kMask; }
        }
        slots_[victim] = {key, next_pos, 1u};
    }

    const Slot* find(uint64_t key) const {
        const uint32_t h0 = hash_key(key);
        for (uint32_t p = 0; p < 8u; ++p) {
            const Slot& s = slots_[(h0 + p) & kMask];
            if (s.count == 0u) return nullptr;
            if (s.key == key) return &s;
        }
        return nullptr;
    }

    std::vector<Slot> slots_;
    std::vector<int>  hist_;
    int               rounds_   = 0;
    double            ewma_acc_ = 0.5;
    int               cooldown_ = 0;
};

static int read_env_int_clamped(const char* name, int def_val, int lo, int hi) {
    const char* s = std::getenv(name);
    if (!s || !s[0]) return def_val;
    int v = std::atoi(s);
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

CliArgs parse_cli(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
            return argv[++i];
        };
        if (k == "--serve") {
            continue;
        } else if (k == "--native") {
            a.gguf = val();
        } else if (k == "--max-context") {
            a.max_ctx = std::stoi(val());
        } else if (k == "--batch") {
            a.batch = std::stoi(val());
        } else if (k == "--lookup") {
            a.lookup_k = std::stoi(val());
        } else if (k == "--eos-ids") {
            std::stringstream ss(val());
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) a.eos_ids.push_back(std::stoi(tok));
            }
        } else if (k == "--mtp") {
            a.mtp_gguf = val();
        } else if (k == "--mmproj") {
            a.mmproj = val();
        } else if (k == "--mtp-k") {
            a.mtp_k = std::stoi(val());
        } else if (k == "--draft-vocab" || k == "--draft" || k == "--draft-model" ||
                   k == "--draft-tap" || k == "--spec" || k == "--spec-min-p" ||
                   k == "--conversation-cache-mib" || k == "--spec-long-ctx") {
            (void) val();  // accepted for launcher compatibility
        } else if (k == "--vision") {
            continue;
        } else if (k == "--help" || k == "-h") {
            std::fprintf(stderr, "Usage: strata-split-nemochonk-%d --serve --native MODEL.gguf [--mtp MTP.gguf] [--mtp-k 3] [--mmproj MMPROJ.gguf] [--max-context N] [--lookup K] [--eos-ids 2]\n", fnx::nc::NCARD);
            std::exit(0);
        }
    }
    if (a.mtp_gguf.empty()) {
        if (const char* mp = std::getenv("FNX_MTP_PATH")) {
            if (mp[0]) a.mtp_gguf = mp;
        }
    }
    if (a.mtp_k < 0) {
        a.mtp_k = read_env_int_clamped("FNX_MTP_K", 2, 1, fnx::nc::MAX_VERIFY_B - 1);
    } else {
        a.mtp_k = std::max(1, std::min(fnx::nc::MAX_VERIFY_B - 1, a.mtp_k));
    }
    if (a.lookup_k < 0) {
        a.lookup_k = read_env_int_clamped("FNX_LOOKUP_K", 7, 0, fnx::nc::MAX_VERIFY_B - 1);
    } else {
        a.lookup_k = std::max(0, std::min(fnx::nc::MAX_VERIFY_B - 1, a.lookup_k));
    }
    a.lookup_sam      = (read_env_int_clamped("FNX_LOOKUP_SAM", 0, 0, 1) != 0);
    a.lookup_bigram   = (read_env_int_clamped("FNX_LOOKUP_BIGRAM", 0, 0, 1) != 0);
    a.lookup_bigram_k = read_env_int_clamped("FNX_LOOKUP_BIGRAM_K", 2, 0, 3);
    a.mtp_sampled_k = read_env_int_clamped("FNX_MTP_SAMPLED_K", fnx::nc::nc_fast_paths() ? 5 : 0, 0, fnx::nc::MAX_VERIFY_B - 1);
    a.mtp_draft_vocab = read_env_int_clamped("FNX_MTP_DRAFT_VOCAB", 32768, 0, fnx::nc::VOCAB);
    a.mtp_skip_lookup = read_env_int_clamped("FNX_MTP_SKIP_LOOKUP", 3, 1, fnx::nc::MAX_VERIFY_B);
    if (const char* sm = std::getenv("FNX_MTP_STOP_MARGIN")) {
        if (sm[0]) {
            const float mv = std::strtof(sm, nullptr);
            if (mv > 0.0f) a.mtp_stop_margin = mv;
        }
    }
    a.spec_sampled    = (read_env_int_clamped("FNX_SPEC_SAMPLED", 0, 0, 1) != 0);
    a.spec_policy     = (read_env_int_clamped("FNX_SPEC_POLICY", 1, 0, 1) != 0);
    if (a.gguf.empty()) {
        throw std::runtime_error("strata-split-nemochonk: --native <model-00001-of-00002.gguf> is required");
    }
    if (a.max_ctx <= 0) {
        throw std::runtime_error("strata-split-nemochonk: --max-context must be > 0");
    }
    return a;
}

struct GenReq {
    int max_new = 512;
    bool prefill_only = false;
    fnx::nc::SampleParams sp;
    std::vector<int> ids;
    strata::core::SlotHold hold;   // hold=N:ID ends the reply after N tokens, unless token ID came first (the server's thinking budget)
    std::vector<std::string> images;   // picture files, in prompt order
    std::vector<int> pred;   // the text the client expects the reply to contain (predict=), a draft source only
};

void parse_id_token(const std::string& tok, std::vector<int>& out) {
    // Strata's server.py sends comma-separated token IDs ("1,234,567"); also accept space-separated IDs.
    size_t start = 0;
    while (start <= tok.size()) {
        const size_t comma = tok.find(',', start);
        const std::string part = (comma == std::string::npos) ? tok.substr(start) : tok.substr(start, comma - start);
        if (!part.empty()) {
            size_t pos = 0;
            const int id = std::stoi(part, &pos);
            if (pos != part.size()) {
                throw std::runtime_error("GEN: invalid token id '" + part + "'");
            }
            out.push_back(id);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
}

// server.py writes spaces, % and control characters of a path as %XX.
std::string decode_path(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '%' && i + 2 < text.size() && std::isxdigit((unsigned char) text[i + 1]) && std::isxdigit((unsigned char) text[i + 2])) {
            out += (char) std::stoi(text.substr(i + 1, 2), nullptr, 16);
            i += 2;
        } else {
            out += text[i];
        }
    }
    return out;
}

// The logits of a row had no finite value: the state is lost, and with it every token after this one.
struct NonFinite {};

int finite_token(int tok) {
    if (tok < 0) throw NonFinite{};
    return tok;
}

GenReq parse_gen(const std::string& line) {
    std::istringstream ss(line);
    std::string cmd;
    ss >> cmd;
    GenReq r;
    if (!(ss >> r.max_new)) throw std::runtime_error("GEN: missing max_new");
    if (r.max_new < 0) throw std::runtime_error("GEN: max_new must be >= 0");
    std::string tok;
    while (ss >> tok) {
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) {
            const std::string k = tok.substr(0, eq);
            const std::string v = tok.substr(eq + 1);
            if (k == "temp" || k == "temperature") r.sp.temperature = std::stof(v);
            else if (k == "top_p") r.sp.top_p = std::stof(v);
            else if (k == "min_p") r.sp.min_p = std::stof(v);
            else if (k == "top_k") r.sp.top_k = std::stoi(v);
            else if (k == "penalty_repeat" || k == "repeat_penalty" || k == "rep_pen") r.sp.repeat_penalty = std::stof(v);
            else if (k == "penalty_present" || k == "presence_penalty" || k == "pres_pen") r.sp.presence_penalty = std::stof(v);
            else if (k == "penalty_freq" || k == "frequency_penalty" || k == "freq_pen") r.sp.frequency_penalty = std::stof(v);
            else if (k == "penalty_last_n" || k == "repeat_last_n" || k == "rep_last_n") r.sp.repeat_last_n = std::stoi(v);
            else if (k == "seed") r.sp.seed = std::stoull(v);
            else if (k == "prefill") r.prefill_only = (v != "0" && v != "false");
            else if (k == "predict") parse_id_token(v, r.pred);
            else if (k == "image") r.images.push_back(decode_path(v));
            else if (k == "hold") {
                const size_t colon = v.find(':');
                if (colon == std::string::npos) throw std::runtime_error("GEN: hold needs N:ID");
                r.hold = strata::core::slot_hold_from(std::stoll(v.substr(0, colon)), std::stoll(v.substr(colon + 1)), true);
            }
            // Ignore unknown optional keys (e.g., keep=, ckpt=) gracefully
        } else {
            parse_id_token(tok, r.ids);
        }
    }
    if (!std::isfinite(r.sp.temperature) || r.sp.temperature < 0.0f) r.sp.temperature = 0.0f;
    if (!std::isfinite(r.sp.top_p) || r.sp.top_p <= 0.0f || r.sp.top_p > 1.0f) r.sp.top_p = 1.0f;
    if (!std::isfinite(r.sp.min_p) || r.sp.min_p < 0.0f || r.sp.min_p > 1.0f) r.sp.min_p = 0.0f;
    if (r.sp.top_k < 0) r.sp.top_k = 0;
    if (!std::isfinite(r.sp.repeat_penalty) || r.sp.repeat_penalty <= 0.0f) r.sp.repeat_penalty = 1.0f;
    if (!std::isfinite(r.sp.presence_penalty)) r.sp.presence_penalty = 0.0f;
    if (!std::isfinite(r.sp.frequency_penalty)) r.sp.frequency_penalty = 0.0f;
    if (r.sp.repeat_last_n < 1) r.sp.repeat_last_n = 1;
    if (r.max_new == 0) r.prefill_only = true;
    for (int id : r.ids) {
        if (id < 0 || id >= fnx::nc::VOCAB) throw std::runtime_error("GEN: token id out of range: " + std::to_string(id));
    }
    return r;
}

std::string format_done(int generated, int prompt_tokens, double prompt_ms, double decode_ms,
                        const std::string& finish, int reused,
                        int drafts_accepted = 0, int drafts_offered = 0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "DONE %d %d %.1f %.1f %s %d %d %d",
                  generated, prompt_tokens, prompt_ms, decode_ms, finish.c_str(),
                  drafts_accepted, drafts_offered, reused);
    return std::string(buf);
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#if defined(__HIP_PLATFORM_AMD__) || defined(FNX_HIP)
    // One hardware queue for each stream. By default HIP shares 4 per card and assigns them anew as streams go idle:
    // when the MoE fork of a verify pass got the main stream's queue, a round took 10.2 instead of 8.0 ms (2x RX 7900 XTX).
    // Both are needed: fixed queues alone put the streams of a paired prefill together, and it took 11% longer.
    setenv("GPU_MAX_HW_QUEUES", "8", 0);
    setenv("DEBUG_HIP_DYNAMIC_QUEUES", "0", 0);
#endif
#endif
    try {
        const CliArgs args = parse_cli(argc, argv);

        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < fnx::nc::NCARD) {
            throw std::runtime_error("strata-split-nemochonk: need " + std::to_string(fnx::nc::NCARD) +
                                     " GPUs, found " + std::to_string(ndev));
        }
        int devs[fnx::nc::NCARD];
        for (int c = 0; c < fnx::nc::NCARD; ++c) devs[c] = c;

        std::unique_ptr<fnx::nc::NcVision> vision;
        if (!args.mmproj.empty()) vision = std::make_unique<fnx::nc::NcVision>(args.mmproj, devs[0]);
        const size_t vision_bytes = vision ? vision->memory_bytes() : 0;
        fnx::nc::NcModel model(args.gguf, devs, args.max_ctx, args.mtp_gguf, vision_bytes);
        fnx::nc::NcEngine engine(model, args.max_ctx, vision_bytes);
        if (engine.has_mtp()) {
            engine.set_mtp_draft_vocab(args.mtp_draft_vocab);
            engine.set_mtp_stop_margin(args.mtp_stop_margin);
        }

        std::vector<int> eos = args.eos_ids;
        if (eos.empty()) eos.push_back(model.eos_id());
        auto is_eos = [&](int t) {
            for (int e : eos) if (t == e) return true;
            return false;
        };

        // Match Strata server.py's INFO + READY <max_context> stop handshake (omit batch_slots when single-slot)
        const bool spec_on = (args.lookup_k > 0 || engine.has_mtp());
        say("INFO engine=sfnx version=0.2 spec=" + std::to_string(spec_on ? 1 : 0) +
            " mtp=" + std::to_string(engine.has_mtp() ? 1 : 0) +
            (vision ? " images=1" : "") +
            " arch=nemochonk cards=" + std::to_string(fnx::nc::NCARD) +
            " max_context=" + std::to_string(args.max_ctx) +
            " vocab=" + std::to_string(model.vocab_size()) +
            " eos=" + std::to_string(model.eos_id()) +
            " expert_slots=" + std::to_string(model.card(0).ecache.n_vram_slots) +
            " experts=" + std::to_string(model.card(0).ecache.total_experts));
        say("READY " + std::to_string(args.max_ctx) + " stop hold");

        // Session-persistent lookup drafters avoid rebuilding the SAM index from scratch on prefix-reused turns;
        // session_drafter_hist records the exact token sequence committed into session_v3/session_bigram.
        std::optional<fnx::LookupV3> session_v3;
        std::optional<BigramFallbackDrafter> session_bigram;
        fnx::nc::NcSuffixDrafter session_sfx;
        fnx::nc::NcPredCursor pred_cursor;
        fnx::nc::NcSpecPolicy spec_policy;
        fnx::nc::NcDraftDepth draft_depth;
        std::vector<int> pending_pred;
        std::vector<int> session_drafter_hist;

        std::atomic<bool> cancel{false};
        std::atomic<bool> gen_active{false};
        std::thread gen_thread;
        auto join_gen = [&]() {
            if (gen_thread.joinable()) gen_thread.join();
        };
        // Ends the running request, then does the command. A failed command answers ERR: only a failed start ends the process.
        auto run_idle = [&](const auto& command) {
            cancel.store(true, std::memory_order_release);
            join_gen();
            try {
                command();
                say("OK");
            } catch (const std::exception& ex) {
                say(std::string("ERR ") + ex.what());
            }
        };

        // A failed pass leaves the state to the reset of the next request, which heals a lost exchange between the cards.
        // When that request fails as well, only a new process can help: the server starts one after ERR FATAL.
        int engine_faults = 0;   // in a row
        auto engine_fault = [&](const char* what) {
            session_drafter_hist.clear();
            if (++engine_faults < 2) {
                say(std::string("ERR engine fault: ") + what);
                return;
            }
            say(std::string("ERR FATAL: ") + what);
            std::_Exit(1);
        };

        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;

            if (line == "QUIT" || line == "EXIT") {
                cancel.store(true, std::memory_order_release);
                join_gen();
                break;
            } else if (line == "PING") {
                say("PONG");
            } else if (line == "STOP" || line.rfind("BSTOP", 0) == 0) {
                cancel.store(true, std::memory_order_release);
            } else if (line == "RESET") {
                run_idle([&]() {
                    engine.reset();
                    session_drafter_hist.clear();
                    pending_pred.clear();
                    pred_cursor.clear();
                });
            } else if (line == "CACHE_CLEAR") {
                run_idle([&]() { engine.clear_prefix_cache(); });
            } else if (line == "PRED" || line.rfind("PRED ", 0) == 0) {
                run_idle([&]() {
                    pending_pred.clear();
                    std::vector<int> pred;
                    std::istringstream pss(line.substr(4));
                    std::string ptok;
                    while (pss >> ptok) parse_id_token(ptok, pred);
                    pending_pred = std::move(pred);   // all of it or, after a bad token, nothing
                });
            } else if (line == "VRAM" || line.rfind("VRAM ", 0) == 0) {
                // Non-blocking telemetry: avoid live cudaMemGetInfo during active GEN/graph capture
                auto info = engine.vram_info(!gen_active.load(std::memory_order_acquire));
                uint64_t total_slots = 0, total_hits = 0, total_miss = 0, total_swaps = 0;
                uint64_t min_free_mib = UINT64_MAX;
                std::ostringstream cards;
                for (size_t idx = 0; idx < info.size(); ++idx) {
                    const auto& v = info[idx];
                    const uint64_t used_mib = v.used_b >> 20;
                    const uint64_t free_mib = v.free_b >> 20;
                    total_slots += (uint64_t) v.ec_vram_slots;
                    total_hits  += v.ec_hits;
                    total_miss  += v.ec_miss;
                    total_swaps += v.ec_swaps;
                    if (free_mib < min_free_mib) min_free_mib = free_mib;
                    if (idx > 0) cards << "|";
                    cards << v.dev << ":" << used_mib << ":" << free_mib;
                }
                if (min_free_mib == UINT64_MAX) min_free_mib = 0;
                std::ostringstream os;
                os << "VRAM expert_slots=" << total_slots
                   << " vram_free_mib=" << min_free_mib
                   << " cards=" << cards.str()
                   << " ec_hits=" << total_hits
                   << " ec_misses=" << total_miss
                   << " ec_swaps=" << total_swaps;
                say(os.str());
            } else if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
                say("ERR BGEN: strata-split-nemochonk runs without --batch");
            } else if (line.rfind("GENI ", 0) == 0) {
                say("ERR GENI: strata-split-nemochonk takes pictures as image= keys of GEN, with --mmproj");
            } else if (line.rfind("GEN ", 0) == 0) {
                cancel.store(true, std::memory_order_release);
                join_gen();
                cancel.store(false, std::memory_order_release);
                gen_active.store(true, std::memory_order_release);

                const std::string req_line = line;
                gen_thread = std::thread([&, req_line]() {
                    struct GenActiveGuard {
                        std::atomic<bool>& flag;
                        ~GenActiveGuard() { flag.store(false, std::memory_order_release); }
                    } active_guard{gen_active};
                    std::vector<int> pred = std::move(pending_pred);   // of this request only, also when it fails or stops early
                    pending_pred.clear();
                    GenReq req;
                    try {
                        req = parse_gen(req_line);
                    } catch (const std::exception& ex) {   // the client's mistake: the engine's state stays as it is
                        say(std::string("ERR ") + ex.what());
                        return;
                    }
                    int processed = 0;
                    int generated = 0;
                    double prompt_ms = 0.0;
                    std::chrono::steady_clock::time_point td0;
                    try {
                        if (!req.pred.empty()) pred = req.pred;
                        if (req.ids.empty()) {
                            say("ERR empty prompt");
                            return;
                        }
                        if ((int) req.ids.size() > engine.max_ctx()) {
                            say("ERR prompt length " + std::to_string(req.ids.size()) +
                                " exceeds max_context=" + std::to_string(engine.max_ctx()));
                            return;
                        }
                        const auto t0 = std::chrono::steady_clock::now();
                        std::vector<int> placed;   // req.ids with the pictures' own ids; the drafters keep the [IMG] tokens
                        fnx::nc::PromptImages images;
                        if (!req.images.empty()) {
                            if (!vision) {
                                say("ERR this engine was started without --mmproj, so it cannot read images");
                                return;
                            }
                            try {
                                std::vector<fnx::nc::Picture> pictures;
                                if (!vision->open(req.images, cancel, engine.idle_pass_memory(), pictures)) {
                                    say(format_done(0, 0, 0.0, 0.0, "cancel", 0));
                                    return;
                                }
                                placed = fnx::nc::place_pictures(req.ids, pictures, images.row_of);
                                images.bf16 = vision->rows();
                            } catch (const std::exception& ex) {   // the engine's state stays as it is
                                say(std::string("ERR ") + ex.what());
                                return;
                            }
                        }
                        const int reused = engine.eval_prompt(
                            req.images.empty() ? req.ids : placed, cancel,
                            [](int done, int total) {
                                say("PP " + std::to_string(done) + " " + std::to_string(total));
                            },
                            &processed, req.images.empty() ? nullptr : &images);
                        if (reused > 0) {
                            say("RESUME " + std::to_string(reused));
                        }
                        const auto t1 = std::chrono::steady_clock::now();
                        prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                        if (cancel.load(std::memory_order_acquire) || processed < (int) req.ids.size()) {
                            session_drafter_hist.clear();
                            say(format_done(0, processed, prompt_ms, 0.0, "cancel", reused));
                            return;
                        }
                        if (req.prefill_only || req.max_new == 0) {
                            engine.finish_prompt();
                            engine_faults = 0;
                            session_drafter_hist.clear();
                            say(format_done(0, processed, prompt_ms, 0.0, "stop", reused));
                            return;
                        }

                        std::mt19937_64 rng(req.sp.seed.value_or((uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count()));
                        int drafts_accepted = 0;
                        int drafts_offered  = 0;
                        double prof_draft_ms = 0, prof_verify_ms = 0, prof_sync_ms = 0; int prof_rounds = 0;
                        std::string finish = "length";
                        const bool fast_greedy = (req.sp.temperature <= 0.0f &&
                                                  req.sp.repeat_penalty == 1.0f &&
                                                  req.sp.presence_penalty == 0.0f &&
                                                  req.sp.frequency_penalty == 0.0f);
                        const bool allow_spec = fast_greedy || args.spec_sampled;
                        const bool draws = !fast_greedy && args.mtp_k > 0 && args.mtp_sampled_k > 0 && args.spec_policy && engine.draws_drafts();
                        const bool look = allow_spec && args.lookup_k > 0;
                        if (look) {
                            if (!args.spec_policy && !session_v3) {   // the suffix drafter takes its place under spec_policy
                                session_v3.emplace((size_t) engine.max_ctx() + 4096, 0, -1,
                                                   fnx::lookup_v3_shadow_codec(), args.lookup_sam);
                            }
                            if (args.lookup_bigram && args.lookup_bigram_k > 0 && !session_bigram) {
                                session_bigram.emplace();
                            }
                            const bool exact_prefix =
                                !session_drafter_hist.empty() &&
                                session_drafter_hist.size() <= req.ids.size() &&
                                std::equal(session_drafter_hist.begin(), session_drafter_hist.end(), req.ids.begin());
                            if (!exact_prefix) {
                                if (session_v3) session_v3->sync_prompt(req.ids, fnx::nc::VOCAB);
                                if (session_bigram) session_bigram->reset(req.ids);
                                if (args.spec_policy) session_sfx.reset(req.ids, 3);
                                session_drafter_hist = req.ids;
                            } else if (session_drafter_hist.size() < req.ids.size()) {
                                const size_t off = session_drafter_hist.size();
                                const int delta = (int) (req.ids.size() - off);
                                if (session_v3) session_v3->append_committed(req.ids.data() + off, delta, fnx::nc::VOCAB);
                                if (session_bigram) session_bigram->append(req.ids.data() + off, delta);
                                if (args.spec_policy) session_sfx.append(req.ids.data() + off, delta);
                                session_drafter_hist.insert(session_drafter_hist.end(),
                                                            req.ids.begin() + (ptrdiff_t) off, req.ids.end());
                            }
                        } else {
                            session_drafter_hist.clear();
                        }
                        pred_cursor.set_prediction(pred);
                        const size_t gen_hist_start = req.ids.size();
                        auto* v3 = (allow_spec && session_v3) ? &(*session_v3) : nullptr;
                        auto* bigram = (look && session_bigram) ? &(*session_bigram) : nullptr;
                        auto* sfx = (look && args.spec_policy) ? &session_sfx : nullptr;
                        strata::core::SlotHold hold = req.hold;
                        auto commit_drafter_tok = [&](int tok, bool register_mtp = true) {
                            strata::core::slot_hold_emitted(hold, tok);
                            if (register_mtp && engine.has_mtp() && args.mtp_draft_vocab > 0) engine.register_draft_tokens(&tok, 1);
                            if (pred_cursor.active()) pred_cursor.note_token(tok);
                            if (look) {
                                if (v3) v3->append_committed(&tok, 1, fnx::nc::VOCAB);
                                if (bigram) bigram->append(&tok, 1);
                                if (sfx) {
                                    sfx->append(&tok, 1);
                                    sfx->on_cursor_observe(tok);
                                }
                                session_drafter_hist.push_back(tok);
                            }
                        };
                        td0 = std::chrono::steady_clock::now();

                        // First token sampled directly from prompt logits
                        int x = finite_token(engine.sample(req.sp, engine.history(), rng));
                        say("T " + std::to_string(x));
                        generated++;
                        engine.finish_prompt();
                        commit_drafter_tok(x);
                        if (pred_cursor.active()) pred_cursor.begin(x);   // after the commit: begin() counts x itself
                        if (is_eos(x)) {
                            finish = "stop";
                        } else if (engine.pos() >= engine.max_ctx()) {
                            finish = "length";
                        } else {
                            constexpr int DECODE_CKPT_STRIDE = 1024;
                            int last_ckpt_pos = -1;   // a second save at the same position would wait for the first one's page copies
                            auto checkpoint_if_due = [&]() {
                                const int pos = engine.pos();
                                if (!engine.has_prefix_cache() || pos % DECODE_CKPT_STRIDE != 0 || pos == last_ckpt_pos) return;
                                last_ckpt_pos = pos;
                                engine.save_decode_checkpoint();
                            };
                            while (engine.pos() < engine.max_ctx()) {
                                const int max_new = (int) strata::core::slot_cap(req.max_new, hold);
                                if (generated >= max_new) {
                                    if (strata::core::slot_hold_reached(hold, generated, req.max_new)) finish = "hold";
                                    break;
                                }
                                if (cancel.load(std::memory_order_acquire)) {
                                    finish = "cancel";
                                    break;
                                }
                                checkpoint_if_due();
                                const int cfg_max_k = allow_spec
                                    ? std::max(args.lookup_k, !engine.has_mtp() ? 0 : draws ? args.mtp_sampled_k : args.mtp_k)
                                    : 0;
                                int max_k = std::min({
                                    cfg_max_k,
                                    fnx::nc::MAX_VERIFY_B - 1,
                                    max_new - generated - 1,
                                    engine.max_ctx() - engine.pos() - 1
                                });
                                if (engine.has_prefix_cache() && max_k >= 1) {
                                    const int next_ckpt = ((engine.pos() / DECODE_CKPT_STRIDE) + 1) * DECODE_CKPT_STRIDE;
                                    max_k = std::min(max_k, next_ckpt - engine.pos() - 1);
                                }
                                const auto tr0 = std::chrono::steady_clock::now();
                                const int generated0 = generated;
                                std::vector<int> drafts;
                                std::vector<float> mtp_probs;
                                fnx::nc::NcEngine::DraftDraw draw{req.sp, rng, {}};
                                auto draft_src = fnx::nc::NcSpecPolicy::SRC_NONE;
                                int draft_bin = 0;
                                bool used_bigram = false;
                                bool used_mtp    = false;
                                int look_match_len = 0;
                                // 1. Predicted Outputs (PRED) cursor takes priority when active
                                if (allow_spec && pred_cursor.active() && max_k >= 1) {
                                    if (pred_cursor.pcur < 0) {
                                        const auto& h = engine.history();                     // realign() reads at most 48 tokens back
                                        const size_t from = std::max(gen_hist_start, h.size() > 64 ? h.size() - 64 : (size_t) 0);
                                        std::vector<int> reply(h.begin() + (ptrdiff_t) from, h.end());
                                        reply.push_back(x);
                                        pred_cursor.realign(reply, 0);
                                    }
                                    int prun = 0;
                                    drafts = pred_cursor.propose(max_k, fnx::nc::VOCAB, &prun);
                                    if (!drafts.empty()) {
                                        draft_src = fnx::nc::NcSpecPolicy::SRC_PRED;
                                        draft_bin = fnx::nc::NcSpecPolicy::pred_bin(prun);
                                    }
                                }
                                // 2. Prompt/history lookup (dual-order NcSuffixDrafter when spec_policy is on)
                                if (allow_spec && drafts.empty() && args.lookup_k > 0 && max_k >= 1) {
                                    const int lk = std::min(max_k, args.lookup_k);
                                    if (sfx) {
                                        drafts = sfx->propose(lk, fnx::nc::VOCAB, &look_match_len);
                                    } else if (v3) {
                                        drafts = v3->propose(lk, -1, fnx::nc::VOCAB);
                                        look_match_len = (int) drafts.size();
                                    }
                                    if (draws) {
                                        drafts.resize((size_t) draft_depth.copied(look_match_len, (int) drafts.size(), 1.0));
                                        if (!draft_depth.copy_beats_drafter(look_match_len, (int) drafts.size())) drafts.clear();
                                    }
                                    if (!drafts.empty()) {
                                        draft_src = fnx::nc::NcSpecPolicy::SRC_LOOK;
                                        draft_bin = fnx::nc::NcSpecPolicy::look_bin(look_match_len);
                                    }
                                }
                                // 3. Native MTP with optional renewal-reward depth gating
                                const bool skip_mtp_for_look = draws ? !drafts.empty() : args.spec_policy
                                    ? spec_policy.should_skip_mtp_for_lookup((int) drafts.size(), look_match_len, args.mtp_skip_lookup, engine.has_mtp())
                                    : ((int) drafts.size() >= args.mtp_skip_lookup);
                                if (allow_spec && engine.has_mtp() && draft_src != fnx::nc::NcSpecPolicy::SRC_PRED && !skip_mtp_for_look && max_k >= 1) {
                                    const int mk = std::min(max_k, draws ? args.mtp_sampled_k : args.mtp_k);
                                    if (mk >= 1) {
                                        drafts.clear();
                                        const auto tp0 = std::chrono::steady_clock::now();
                                        if (args.spec_policy) {
                                            double e_cur = 1.0, run_cur = 1.0, reach = 1.0;
                                            auto stop_cb = [&](int depth_idx, int tok_d, float prob_d) -> bool {
                                                if (is_eos(tok_d)) return true;
                                                if (draws) return draft_depth.stop_after(prob_d, reach);
                                                const double spent = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                                                return spec_policy.should_stop_mtp_chain(depth_idx, prob_d, mk, e_cur, run_cur, spent);
                                            };
                                            engine.mtp_draft(x, mk, drafts, nullptr, &mtp_probs, stop_cb, draws ? &draw : nullptr);
                                        } else {
                                            engine.mtp_draft(x, mk, drafts);
                                        }
                                        const double d_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                                        prof_draft_ms += d_ms;
                                        if (args.spec_policy && !drafts.empty()) {
                                            spec_policy.record_draft_step_ms(d_ms / (double) drafts.size());
                                            if (draws) draft_depth.record_draft(d_ms, (int) drafts.size());
                                        }
                                        used_mtp = !drafts.empty();
                                        used_bigram = false;
                                        if (used_mtp) draft_src = fnx::nc::NcSpecPolicy::SRC_MTP;
                                        if (used_mtp && args.lookup_k > 0 && (int) drafts.size() < max_k) {
                                            const int lk_tail = std::min(max_k - (int) drafts.size(), args.lookup_k);
                                            auto tail = sfx
                                                ? sfx->propose_after_chain(drafts, lk_tail, fnx::nc::VOCAB, &look_match_len)
                                                : (v3 ? v3->propose_after_chain(drafts, lk_tail, fnx::nc::VOCAB) : std::vector<int>{});
                                            if (draws) {
                                                const double reach = is_eos(drafts.back()) ? 0.0 : draft_depth.reach_of(mtp_probs);
                                                tail.resize((size_t) draft_depth.copied(look_match_len, (int) tail.size(), reach));
                                            }
                                            drafts.insert(drafts.end(), tail.begin(), tail.end());
                                        }
                                    }
                                }
                                if (allow_spec && drafts.empty() && bigram && max_k >= 1) {
                                    const int bk = std::min(max_k, args.lookup_bigram_k);
                                    if (bk >= 1) {
                                        drafts = bigram->propose(bk, fnx::nc::VOCAB);
                                        used_bigram = !drafts.empty();
                                        if (used_bigram) draft_src = fnx::nc::NcSpecPolicy::SRC_BIGRAM;
                                    }
                                }
                                if (drafts.empty()) {
                                    engine.forward_one(x, true);
                                    const int y = finite_token(engine.sample(req.sp, engine.history(), rng));
                                    say("T " + std::to_string(y));
                                    generated++;
                                    commit_drafter_tok(y);
                                    if (is_eos(y)) {
                                        finish = "stop";
                                        break;
                                    }
                                    if (engine.pos() >= engine.max_ctx()) {
                                        finish = "length";
                                        break;
                                    }
                                    checkpoint_if_due();
                                    x = y;
                                    continue;
                                }

                                const int K = (int) drafts.size();
                                const int B = 1 + K;
                                int32_t verify_toks[fnx::nc::MAX_VERIFY_B];
                                verify_toks[0] = x;
                                for (int i = 0; i < K; ++i) verify_toks[1 + i] = drafts[(size_t) i];

                                const int base_hist_len = (int) engine.history().size();
                                const auto tv0 = std::chrono::steady_clock::now();
                                engine.verify_batch(verify_toks, B, !fast_greedy, &req.sp);
                                const double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                                prof_verify_ms += v_ms;
                                prof_rounds++;

                                int accepted     = 0;
                                int n_matched_kv = 0;
                                int next_x       = -1;
                                bool done_now    = false;
                                int round_toks[fnx::nc::MAX_VERIFY_B];
                                int n_round_toks = 0;
                                for (int i = 0; i < K; ++i) {
                                    const int row_hist_len = base_hist_len + 1 + i;
                                    bool ok = false;
                                    int target = -1;
                                    if (fast_greedy) {
                                        target = engine.verify_argmax(i);
                                        ok = (target == drafts[(size_t) i]);
                                    } else {
                                        target = engine.verify_sample_step(i, drafts[(size_t) i], req.sp, row_hist_len, rng, ok,
                                                                           (size_t) i < draw.dist.size() ? &draw.dist[(size_t) i] : nullptr);
                                    }
                                    finite_token(target);
                                    say("T " + std::to_string(target));
                                    generated++;
                                    round_toks[n_round_toks++] = target;
                                    commit_drafter_tok(target, false);
                                    if (ok) {
                                        accepted++;
                                        // Never keep EOS or the final max_new token in KV/GDP/MTP state
                                        // (matches plain forward_one and main's ncx_spec2.inc invariant).
                                        if (is_eos(target)) {
                                            finish = "stop";
                                            done_now = true;
                                            break;
                                        }
                                        if (generated >= req.max_new) {
                                            finish = "length";
                                            done_now = true;
                                            break;
                                        }
                                        n_matched_kv++;
                                    } else {
                                        next_x = target;
                                        if (is_eos(target)) {
                                            finish = "stop";
                                            done_now = true;
                                        } else if (generated >= req.max_new) {
                                            finish = "length";
                                            done_now = true;
                                        }
                                        break;
                                    }
                                }

                                if (!done_now && accepted == K) {
                                    bool dummy_ok = false;
                                    const int row_hist_len = base_hist_len + 1 + K;
                                    const int bonus = finite_token(fast_greedy
                                        ? engine.verify_argmax(K)
                                        : engine.verify_sample_step(K, -1, req.sp, row_hist_len, rng, dummy_ok));
                                    say("T " + std::to_string(bonus));
                                    generated++;
                                    round_toks[n_round_toks++] = bonus;
                                    commit_drafter_tok(bonus, false);
                                    if (is_eos(bonus)) {
                                        finish = "stop";
                                        done_now = true;
                                    } else if (generated >= req.max_new) {
                                        finish = "length";
                                        done_now = true;
                                    } else {
                                        next_x = bonus;
                                    }
                                }

                                if (n_round_toks > 0 && engine.has_mtp() && args.mtp_draft_vocab > 0) {
                                    engine.register_draft_tokens(round_toks, n_round_toks);
                                }

                                drafts_offered  += K;
                                drafts_accepted += accepted;
                                if (args.spec_policy) {
                                    spec_policy.record_verify(B, v_ms, draft_src, draft_bin, K, accepted, draws ? std::vector<float>{} : mtp_probs);
                                }
                                if (used_bigram && bigram) {
                                    bigram->observe(accepted);
                                } else if (!used_mtp && v3) {
                                    v3->observe(K, accepted);
                                }

                                const int n_keep = 1 + n_matched_kv;
                                if (engine.has_mtp()) {
                                    const auto ts0 = std::chrono::steady_clock::now();
                                    engine.rollback_and_mtp_sync(n_keep, verify_toks, n_matched_kv, used_mtp);
                                    prof_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                                } else if (n_keep < B) {
                                    engine.rollback_verify(n_keep);
                                }
                                if (draws && (draft_src == fnx::nc::NcSpecPolicy::SRC_MTP || draft_src == fnx::nc::NcSpecPolicy::SRC_LOOK)) {
                                    const double round_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                                    draft_depth.record_round(v_ms, round_ms, generated - generated0, mtp_probs, K - (int) mtp_probs.size(), look_match_len, accepted);
                                }
                                if (done_now) break;
                                checkpoint_if_due();
                                x = next_x;
                            }
                        }

                        if (prof_rounds > 0 && std::getenv("FNX_MTP_PROF")) {
                            std::fprintf(stderr, "[mtp-prof] rounds=%d draft=%.2f verify=%.2f sync=%.2f ms/round\n",
                                         prof_rounds, prof_draft_ms / prof_rounds, prof_verify_ms / prof_rounds, prof_sync_ms / prof_rounds);
                        }
                        const auto td1 = std::chrono::steady_clock::now();
                        const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                        engine_faults = 0;
                        say(format_done(generated, processed, prompt_ms, decode_ms, finish, reused, drafts_accepted, drafts_offered));
                    } catch (const NonFinite&) {
                        session_drafter_hist.clear();
                        try {   // the bad values may be in the saved state as well
                            engine.clear_prefix_cache();
                            engine.reset();
                            say(format_done(generated, processed, prompt_ms, 0.0, "nonfinite", 0));
                        } catch (const std::exception& ex) {
                            engine_fault(ex.what());
                        }
                    } catch (const fnx::nc::KvMemoryError& ex) {   // the reply ends here, the engine goes on
                        const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                        session_drafter_hist.clear();
                        std::fprintf(stderr, "nemochonk: %s\n", ex.what());
                        try {
                            engine.reset();
                            engine_faults = 0;
                            say(generated > 0 ? format_done(generated, processed, prompt_ms, decode_ms, "length", 0)
                                              : std::string("ERR context_memory ") + ex.what());
                        } catch (const std::exception& ex2) {
                            engine_fault(ex2.what());
                        }
                    } catch (const std::exception& ex) {
                        engine_fault(ex.what());
                    }
                });
            } else {
                say("ERR unknown command");
            }
        }
        cancel.store(true, std::memory_order_release);
        join_gen();
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "strata-split-nemochonk fatal: %s\n", ex.what());
        say(std::string("ERR FATAL: ") + ex.what());
        return 1;
    }
}
