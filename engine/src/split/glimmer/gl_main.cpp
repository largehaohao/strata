// strata-split-glimmer: Dual-GPU tensor-parallel Muse-Glimmer-1.5-30B (+ DFlash-2) --serve driver.
// Compatible with Strata terminal/serve/server.py wire protocol (INFO / READY / GEN / PP / RESUME / T / DONE / VRAM / RESET / STOP / PING / QUIT).
// Incorporates Meta muse-inference ROCm controls: --kv fp16|q8 (hybrid Q8 on full-attention layers only),
// --dflash-n-draft <1..15>, and --dflash-stats telemetry.
#include <cuda_runtime.h>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gl_config.hpp"
#include "gl_draft.hpp"
#include "gl_engine.hpp"
#include "gl_images.hpp"
#include "gl_model.hpp"

namespace {

std::mutex g_out_mtx;
void say(const std::string& line) {
    std::lock_guard<std::mutex> lk(g_out_mtx);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

// Asks for the whole file in the page cache and returns at once. The kernel takes at most its readahead size (128 KiB) from one call.
void read_ahead(const std::string& path) {
#if defined(__linux__)
    std::thread([path] {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return;
        const off_t size = ::lseek(fd, 0, SEEK_END), step = 128 << 10;
        for (off_t at = 0; at < size; at += step) (void) ::posix_fadvise(fd, at, step, POSIX_FADV_WILLNEED);
        ::close(fd);
    }).detach();
#else
    (void) path;
#endif
}

struct CliArgs {
    std::string gguf;
    std::string dflash_gguf;
    int  max_ctx        = 131072;
    int  dflash_n_draft = fnx::gl::DF_DRAFT_K; // 1..15 (default 15)
    bool serve          = false;
    bool no_dflash      = false;
    bool dflash_stats   = false;
    fnx::gl::KvMode kv_mode = fnx::gl::KvMode::Fp16;
    long long conversation_cache_mib = 0;
    int  conversation_cache_min_tokens = 1024;
    std::string mmproj;
    std::vector<int> eos_ids;
};

void parse_eos_list(const std::string& s, std::vector<int>& out) {
    size_t start = 0;
    while (start < s.size()) {
        const size_t c = s.find(',', start);
        const std::string p = (c == std::string::npos) ? s.substr(start) : s.substr(start, c - start);
        if (!p.empty()) out.push_back(std::stoi(p));
        if (c == std::string::npos) break;
        start = c + 1;
    }
}

CliArgs parse_cli(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + flag);
            return argv[++i];
        };
        if (k == "--serve") {
            a.serve = true;
        } else if (k == "--native" || k == "--model" || k == "-m") {
            a.gguf = need(k.c_str());
        } else if (k == "--dflash" || k == "--draft" || k == "--draft-model") {
            a.dflash_gguf = need(k.c_str());
        } else if (k == "--no-dflash") {
            a.no_dflash = true;
        } else if (k == "--dflash-n-draft") {
            a.dflash_n_draft = std::stoi(need("--dflash-n-draft"));
            if (a.dflash_n_draft < 1 || a.dflash_n_draft > fnx::gl::DF_DRAFT_K) {
                throw std::runtime_error("--dflash-n-draft must be in [1, 15]");
            }
        } else if (k == "--dflash-stats") {
            a.dflash_stats = true;
        } else if (k == "--kv" || k == "--kv-cache") {
            const std::string v = need(k.c_str());
            if (v == "fp16" || v == "f16") {
                a.kv_mode = fnx::gl::KvMode::Fp16;
            } else if (v == "q8" || v == "q8_0" || v == "hybrid-q8") {
                a.kv_mode = fnx::gl::KvMode::Q8Full;
            } else {
                throw std::runtime_error("--kv must be 'fp16' or 'q8' (got '" + v + "')");
            }
        } else if (k == "--max-context" || k == "--ctx" || k == "-c") {
            a.max_ctx = std::stoi(need(k.c_str()));
            if (a.max_ctx < 256) throw std::runtime_error("--max-context must be >= 256");
        } else if (k == "--eos-ids") {
            parse_eos_list(need("--eos-ids"), a.eos_ids);
        } else if (k == "--conversation-cache-mib") {
            a.conversation_cache_mib = std::max(0LL, std::stoll(need(k.c_str())));
        } else if (k == "--conversation-cache-min-tokens") {
            a.conversation_cache_min_tokens = std::max(0, std::stoi(need(k.c_str())));
        } else if (k == "--mmproj") {
            a.mmproj = need(k.c_str());
        } else if (k == "--batch" || k == "--lookup" || k == "--draft-vocab" ||
                   k == "--draft-tap" || k == "--spec" || k == "--spec-min-p" ||
                   k == "--spec-long-ctx" || k == "--vision" || k == "--layer-split") {
            if (i + 1 < argc && argv[i + 1][0] != '-') ++i;
        } else if (k == "--help" || k == "-h") {
            std::printf(
                "strata-split-glimmer-%d (Muse-Glimmer-1.5-30B TP%d + DFlash-2)\n"
                "Usage: strata-split-glimmer-%d --serve --native <model.gguf> [--dflash <dflash.gguf>]\n"
                "       [--max-context 131072] [--kv fp16|q8] [--dflash-n-draft 1..15] [--dflash-stats]\n"
                "       [--eos-ids 200001,200008]\n"
                "       [--conversation-cache-mib 0] [--conversation-cache-min-tokens 1024]\n"
                "       [--mmproj <mmproj.gguf>]\n",
                fnx::gl::NCARD, fnx::gl::NCARD, fnx::gl::NCARD);
            std::exit(0);
        } else if (!k.empty() && k[0] != '-' && a.gguf.empty()) {
            a.gguf = k;
        }
    }
    if (a.gguf.empty()) {
        throw std::runtime_error("strata-split-glimmer: missing --native <model.gguf>");
    }
    if (a.no_dflash) a.dflash_gguf.clear();
    return a;
}

struct GenReq {
    int  max_new       = 0;
    bool prefill_only  = false;
    bool ignore_eos    = false;
    bool cache_prompt  = true;
    int  dflash_n_draft = 0; // 0 = use CLI default
    fnx::gl::SampleParams sp;
    std::vector<int> ids;
    std::vector<std::string> images;   // files, in prompt order
};

// A path on the GEN line: spaces are %20 and percent signs %25.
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

void parse_id_token(const std::string& tok, std::vector<int>& out) {
    size_t start = 0;
    while (start < tok.size()) {
        const size_t comma = tok.find(',', start);
        const std::string part = (comma == std::string::npos) ? tok.substr(start) : tok.substr(start, comma - start);
        if (!part.empty()) {
            size_t pos = 0;
            const int id = std::stoi(part, &pos);
            if (pos != part.size()) throw std::runtime_error("GEN: invalid token id '" + part + "'");
            out.push_back(id);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
}

GenReq parse_gen(const std::string& line, int max_ctx) {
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
            else if (k == "ignore_eos") r.ignore_eos = (v != "0" && v != "false");
            else if (k == "image") r.images.push_back(decode_path(v));
            else if (k == "cache_prompt") r.cache_prompt = (v != "0" && v != "false");
            else if (k == "dflash_n_draft" || k == "spec_k") {
                const int d = std::stoi(v);
                if (d >= 1 && d <= fnx::gl::DF_DRAFT_K) r.dflash_n_draft = d;
            }
            // Unknown server.py calibration/hint keys (e.g. pipe=, pcie_frac=, spec_min_p=, pin=, ckpt=) are ignored safely.
        } else {
            parse_id_token(tok, r.ids);
        }
    }
    if (!std::isfinite(r.sp.temperature) || r.sp.temperature < 1e-5f) r.sp.temperature = 0.0f;
    if (!std::isfinite(r.sp.top_p) || r.sp.top_p <= 0.0f || r.sp.top_p > 1.0f) r.sp.top_p = 1.0f;
    if (!std::isfinite(r.sp.min_p) || r.sp.min_p < 0.0f || r.sp.min_p > 1.0f) r.sp.min_p = 0.0f;
    if (r.sp.top_k < 0) r.sp.top_k = 0;
    if (!std::isfinite(r.sp.repeat_penalty) || r.sp.repeat_penalty <= 0.0f) r.sp.repeat_penalty = 1.0f;
    if (!std::isfinite(r.sp.presence_penalty)) r.sp.presence_penalty = 0.0f;
    if (!std::isfinite(r.sp.frequency_penalty)) r.sp.frequency_penalty = 0.0f;
    if (r.sp.repeat_last_n == -1) r.sp.repeat_last_n = max_ctx;
    else if (r.sp.repeat_last_n < 0) r.sp.repeat_last_n = 0;
    else if (r.sp.repeat_last_n > max_ctx) r.sp.repeat_last_n = max_ctx;
    if (r.max_new == 0) r.prefill_only = true;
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

std::string format_pp(int done, int total, double elapsed_ms, int read_tokens) {
    char buf[128];
    const double tok_s = (elapsed_ms > 0.0 && read_tokens > 0) ? (1000.0 * read_tokens / elapsed_ms) : 0.0;
    std::snprintf(buf, sizeof(buf), "PP %d %d %.1f %.1f", done, total, elapsed_ms, tok_s);
    return std::string(buf);
}

// The runtime cannot be used after a GPU error, and unwinding on it can hang. The server answers this line with a 503 and starts
// the engine again on the next request.
[[noreturn]] void exit_gpu_fatal(const char* what) {
    std::fprintf(stderr, "strata-split-glimmer fatal: %s\n", what);
    say(std::string("ERR fatal GPU error: ") + what);
    std::_Exit(3);
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    try {
        const CliArgs args = parse_cli(argc, argv);

        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < fnx::gl::NCARD) {
            throw std::runtime_error("strata-split-glimmer: need " + std::to_string(fnx::gl::NCARD) +
                                     " GPUs, found " + std::to_string(ndev));
        }
        int devs[fnx::gl::NCARD];
        for (int c = 0; c < fnx::gl::NCARD; ++c) devs[c] = c;

        fnx::gl::GlModel model(args.gguf, devs, args.dflash_gguf);
        if (!args.mmproj.empty()) read_ahead(args.mmproj);   // the disk is free while the engine sets the cards up
        fnx::gl::GlEngine engine(model, args.max_ctx, args.kv_mode);
        engine.set_conversation_cache((size_t) args.conversation_cache_mib << 20, args.conversation_cache_min_tokens);
        std::unique_ptr<fnx::gl::ImageEncoder> pictures;
        if (!args.mmproj.empty()) pictures = std::make_unique<fnx::gl::ImageEncoder>(args.mmproj, fnx::gl::N);
        fnx::gl::DraftHints hints;

        std::vector<int> eos = args.eos_ids;
        if (eos.empty()) {
            eos.push_back(model.eos_id());
            if (model.eot_id() >= 0 && model.eot_id() != model.eos_id()) {
                eos.push_back(model.eot_id());
            }
        }
        auto is_eos = [&](int t) {
            for (int e : eos) if (t == e) return true;
            return false;
        };

        const char* kv_str = (args.kv_mode == fnx::gl::KvMode::Q8Full) ? "q8" : "fp16";
        say("INFO engine=sfnx version=0.2 spec=" + std::to_string(engine.has_dflash() ? 1 : 0) +
            " dflash=" + std::to_string(engine.has_dflash() ? 1 : 0) +
            " dflash_n_draft=" + std::to_string(args.dflash_n_draft) +
            " kv=" + std::string(kv_str) +
            " arch=muse-glimmer cards=" + std::to_string(fnx::gl::NCARD) +
            " max_context=" + std::to_string(args.max_ctx) +
            (args.conversation_cache_mib > 0 ? " conversation_cache_mib=" + std::to_string(args.conversation_cache_mib) : "") +
            (pictures ? " images=1" : "") +
            " vocab=" + std::to_string(model.vocab_size()) +
            " eos=" + std::to_string(model.eos_id()));
        say("READY " + std::to_string(args.max_ctx) + " stop");

        std::atomic<bool> cancel{false};
        std::thread gen_thread;
        auto join_gen = [&]() {
            if (gen_thread.joinable()) gen_thread.join();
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
                cancel.store(true, std::memory_order_release);
                join_gen();
                try {
                    engine.sync();
                    engine.reset();
                    engine.clear_conversation_cache();
                    hints.reset();
                } catch (const fnx::gl::GpuError& e) {
                    exit_gpu_fatal(e.what());
                }
                say("OK");
            } else if (line == "VRAM" || line.rfind("VRAM ", 0) == 0) {
                auto info = engine.vram_info();
                uint64_t min_free_mib = UINT64_MAX;
                std::ostringstream cards;
                for (size_t idx = 0; idx < info.size(); ++idx) {
                    const uint64_t used_mib = info[idx].used_b >> 20;
                    const uint64_t free_mib = info[idx].free_b >> 20;
                    if (free_mib < min_free_mib) min_free_mib = free_mib;
                    if (idx > 0) cards << "|";
                    cards << info[idx].dev << ":" << used_mib << ":" << free_mib;
                }
                if (min_free_mib == UINT64_MAX) min_free_mib = 0;
                say("VRAM vram_free_mib=" + std::to_string(min_free_mib) +
                    " cards=" + cards.str() +
                    " kv=" + std::string(kv_str) +
                    " dflash=" + std::to_string(engine.has_dflash() ? 1 : 0));
            } else if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
                say("ERR BGEN: strata-split-glimmer runs without --batch");
            } else if (line.rfind("GENI ", 0) == 0) {
                say("ERR GENI: strata-split-glimmer runs without --vision");
            } else if (line.rfind("GEN ", 0) == 0) {
                cancel.store(true, std::memory_order_release);
                join_gen();
                cancel.store(false, std::memory_order_release);

                const std::string req_line = line;
                gen_thread = std::thread([&, req_line]() {
                    int    processed       = 0;
                    int    generated       = 0;
                    int    drafts_accepted = 0;
                    int    drafts_offered  = 0;
                    double prompt_ms       = 0.0;
                    try {
                        const GenReq req = parse_gen(req_line, engine.max_ctx());
                        if (req.ids.empty()) {
                            say("ERR empty prompt");
                            return;
                        }
                        const int vocab = model.vocab_size();
                        for (int id : req.ids) {
                            if (id < 0 || id >= vocab) {
                                say("ERR GEN: token id " + std::to_string(id) +
                                    " out of range [0, " + std::to_string(vocab) + ")");
                                return;
                            }
                        }
                        if (!req.images.empty() && !pictures) {
                            say("ERR this engine was started without --mmproj, so it cannot read images");
                            return;
                        }
                        const auto t0 = std::chrono::steady_clock::now();
                        std::vector<fnx::gl::Picture> shown(req.images.size());
                        for (size_t i = 0; i < shown.size(); ++i) {
                            if (pictures->open(req.images[i], cancel, shown[i])) continue;
                            say(format_done(0, 0, 0.0, 0.0, "cancel", 0));
                            return;
                        }
                        std::vector<int> at;
                        const std::vector<int> prompt = shown.empty() ? req.ids : fnx::gl::place_pictures(req.ids, shown, vocab, at);
                        if ((int) prompt.size() > engine.max_ctx()) {
                            say("ERR prompt length " + std::to_string(prompt.size()) +
                                " exceeds max_context=" + std::to_string(engine.max_ctx()));
                            return;
                        }
                        if (!req.cache_prompt) {
                            engine.sync();
                            hints.reset();
                        }
                        fnx::gl::PromptOptions how;
                        how.logits = !req.prefill_only;
                        how.reuse  = req.cache_prompt;
                        for (size_t i = 0; i < shown.size(); ++i)
                            how.images.push_back({at[i], shown[i].n, [&, i] { return pictures->rows(shown[i]); }});

                        int resumed = -1;
                        const int reused = engine.eval_prompt(
                            prompt, cancel,
                            [&](int done, int total) {
                                if (resumed < 0) {   // the first call names the reused prefix, before any work
                                    resumed = done;
                                    if (done > 0) say("RESUME " + std::to_string(done));
                                    return;
                                }
                                const double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0).count();
                                say(format_pp(done, total, ms, done - resumed));
                            },
                            &processed, how);
                        const auto t1 = std::chrono::steady_clock::now();
                        prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                        if (cancel.load(std::memory_order_acquire) || processed < (int) prompt.size()) {
                            say(format_done(0, processed, prompt_ms, 0.0, "cancel", reused));
                            return;
                        }
                        if (req.prefill_only || req.max_new == 0) {
                            say(format_done(0, processed, prompt_ms, 0.0, "stop", reused));
                            return;
                        }

                        const fnx::gl::TokenNoise noise{req.sp.seed ? req.sp.seed
                            : (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count()};

                        const auto td0 = std::chrono::steady_clock::now();
                        int spec_steps     = 0;
                        std::string finish = "length";

                        std::vector<int> seen = req.ids;   // prompt and every token sampled so far (penalties)
                        int next_tok = engine.sample(req.sp, seen, noise);
                        seen.push_back(next_tok);
                        say("T " + std::to_string(next_tok));
                        ++generated;
                        if (!req.ignore_eos && is_eos(next_tok)) {
                            finish = "stop";
                        }

                        // Copied text may go on behind the drafter's last position, unless the drafts were asked to be shorter.
                        const int asked_draft    = (req.dflash_n_draft > 0) ? req.dflash_n_draft : args.dflash_n_draft;
                        const int active_n_draft = asked_draft < fnx::gl::DF_DRAFT_K ? asked_draft : fnx::gl::MAX_VERIFY_B - 1;
                        if (engine.has_dflash()) {
                            hints.start(req.ids);
                            hints.add(next_tok);
                        }

                        while (finish == "length" && generated < req.max_new &&
                               !cancel.load(std::memory_order_acquire)) {
                            if (engine.pos() >= engine.max_ctx()) {
                                finish = "length";
                                break;
                            }

                            const int remain_ctx = engine.max_ctx() - engine.pos();
                            const int remain_gen = req.max_new - generated;

                            if (engine.has_dflash() && remain_ctx >= 2 && remain_gen >= 2) {
                                const bool sampled = req.sp.temperature > 0.0f;
                                fnx::gl::Draw draw;
                                draw.pos = seen.size();
                                if (sampled) { draw.noise = &noise; draw.temperature = req.sp.temperature; }
                                const auto& drafts = engine.draft_propose(next_tok, draw);
                                const int max_depth = std::min({active_n_draft, remain_ctx - 1, remain_gen});
                                const fnx::gl::VerifyPlan plan = fnx::gl::plan_verify(
                                    drafts, next_tok, fnx::gl::MAX_VERIFY_B, max_depth, engine.can_verify_alternatives(), hints.lookup(), draw);
                                engine.verify_for(plan, req.sp, seen.data(), (int) seen.size() - 1);
                                ++spec_steps;

                                // Walk the plan along the target's own tokens. `row` is the last accepted one.
                                int row = 0;
                                int bonus_tok = -1;
                                for (;;) {
                                    if (cancel.load(std::memory_order_acquire)) {
                                        finish = "cancel";
                                        break;
                                    }
                                    const int target_tok = engine.verify_sample(row, req.sp, seen, noise);
                                    seen.push_back(target_tok);
                                    hints.add(target_tok);
                                    if (plan.has_child(row)) ++drafts_offered;

                                    say("T " + std::to_string(target_tok));
                                    ++generated;
                                    bonus_tok = target_tok;

                                    const int next = plan.child(row, target_tok);
                                    if (next >= 0) {
                                        row = next;
                                        ++drafts_accepted;
                                    }
                                    if (!req.ignore_eos && is_eos(target_tok)) {
                                        finish = "stop";
                                        break;
                                    }
                                    if (next < 0 || generated >= req.max_new) break;
                                }

                                hints.saw(plan, row, draw.pos - 1, [&](int r) { return engine.verify_best(r, draw.temperature); });
                                // Commit the accepted path (even on cancel/EOS) so KV stays synced with history_
                                engine.commit_verify(row);
                                next_tok = bonus_tok;
                            } else {
                                engine.forward_one(next_tok, true);
                                next_tok = engine.sample(req.sp, seen, noise);
                                seen.push_back(next_tok);
                                say("T " + std::to_string(next_tok));
                                ++generated;
                                if (!req.ignore_eos && is_eos(next_tok)) finish = "stop";
                            }
                        }

                        if (cancel.load(std::memory_order_acquire) && finish != "stop") {
                            finish = "cancel";
                        }
                        const auto td1 = std::chrono::steady_clock::now();
                        const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                        if (args.dflash_stats && spec_steps > 0) {
                            const double acc_pct = (drafts_offered > 0)
                                ? (100.0 * drafts_accepted / drafts_offered) : 0.0;
                            const double avg_tps = (double) (generated - 1) / (double) spec_steps;
                            const double tok_s   = (decode_ms > 0.0) ? (1000.0 * generated / decode_ms) : 0.0;
                            std::fprintf(stderr,
                                         "[dflash] steps=%d accepted=%d/%d (%.1f%%) avg_tok/step=%.2f "
                                         "gen=%d decode_ms=%.1f tok/s=%.1f n_draft=%d\n",
                                         spec_steps, drafts_accepted, drafts_offered, acc_pct, avg_tps,
                                         generated, decode_ms, tok_s, active_n_draft);
                        }
                        say(format_done(generated, processed, prompt_ms, decode_ms, finish, reused,
                                        drafts_accepted, drafts_offered));
                    } catch (const fnx::gl::GpuError& e) {
                        exit_gpu_fatal(e.what());
                    } catch (const fnx::gl::NonFiniteError& e) {
                        std::fprintf(stderr, "[glimmer] %s\n", e.what());
                        say(format_done(generated, processed, prompt_ms, 0.0, "nonfinite", 0, drafts_accepted, drafts_offered));
                    } catch (const std::exception& e) {
                        say(std::string("ERR ") + e.what());
                    }
                });
            } else {
                say("ERR unknown command: " + line);
            }
        }
        cancel.store(true, std::memory_order_release);
        join_gen();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-split-glimmer fatal: %s\n", e.what());
        return 1;
    }
}
