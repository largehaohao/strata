// strata-split-nemochonk-N: dual-GPU split engine entrypoint speaking Strata's --serve stdin/stdout line protocol.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_model.hpp"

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
    int max_ctx = 32768;
    int batch   = 1;
    std::vector<int> eos_ids;
};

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
        } else if (k == "--eos-ids") {
            std::stringstream ss(val());
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) a.eos_ids.push_back(std::stoi(tok));
            }
        } else if (k == "--mtp" || k == "--draft-vocab" || k == "--draft" || k == "--draft-model" ||
                   k == "--draft-tap" || k == "--spec" || k == "--spec-min-p" || k == "--lookup" ||
                   k == "--conversation-cache-mib" || k == "--spec-long-ctx") {
            (void) val();  // accepted for launcher compatibility; NemoChonk MXFP4_MOE runs without MTP
        } else if (k == "--vision") {
            continue;
        } else if (k == "--help" || k == "-h") {
            std::fprintf(stderr, "Usage: strata-split-nemochonk-%d --serve --native MODEL.gguf [--max-context N] [--eos-ids 2]\n", fnx::nc::NCARD);
            std::exit(0);
        }
    }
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
            // Ignore unknown optional keys (e.g., keep=, ckpt=, hold=) gracefully
        } else {
            parse_id_token(tok, r.ids);
        }
    }
    if (r.max_new == 0) r.prefill_only = true;
    return r;
}

std::string format_done(int generated, int prompt_tokens, double prompt_ms, double decode_ms,
                        const std::string& finish, int reused) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "DONE %d %d %.1f %.1f %s 0 0 %d",
                  generated, prompt_tokens, prompt_ms, decode_ms, finish.c_str(), reused);
    return std::string(buf);
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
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

        fnx::nc::NcModel model(args.gguf, devs, args.max_ctx);
        fnx::nc::NcEngine engine(model, args.max_ctx);

        std::vector<int> eos = args.eos_ids;
        if (eos.empty()) eos.push_back(model.eos_id());
        auto is_eos = [&](int t) {
            for (int e : eos) if (t == e) return true;
            return false;
        };

        // Match Strata server.py's INFO + READY <max_context> stop handshake (omit batch_slots when single-slot)
        say("INFO engine=sfnx version=0.2 spec=0 arch=nemochonk cards=" + std::to_string(fnx::nc::NCARD) +
            " max_context=" + std::to_string(args.max_ctx) +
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
                engine.reset();
                say("OK");
            } else if (line == "VRAM" || line.rfind("VRAM ", 0) == 0) {
                join_gen();
                auto info = engine.vram_info();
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
                say("ERR GENI: strata-split-nemochonk runs without --vision");
            } else if (line.rfind("GEN ", 0) == 0) {
                cancel.store(true, std::memory_order_release);
                join_gen();
                cancel.store(false, std::memory_order_release);

                const std::string req_line = line;
                gen_thread = std::thread([&, req_line]() {
                    try {
                        const GenReq req = parse_gen(req_line);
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
                        int processed = 0;
                        const int reused = engine.eval_prompt(
                            req.ids, cancel,
                            [](int done, int total) {
                                say("PP " + std::to_string(done) + " " + std::to_string(total));
                            },
                            &processed);
                        if (reused > 0) {
                            say("RESUME " + std::to_string(reused));
                        }
                        const auto t1 = std::chrono::steady_clock::now();
                        const double prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                        if (cancel.load(std::memory_order_acquire) || processed < (int) req.ids.size()) {
                            say(format_done(0, processed, prompt_ms, 0.0, "cancel", reused));
                            return;
                        }
                        if (req.prefill_only || req.max_new == 0) {
                            say(format_done(0, processed, prompt_ms, 0.0, "stop", reused));
                            return;
                        }

                        std::mt19937_64 rng(req.sp.seed ? req.sp.seed : (uint64_t) std::chrono::high_resolution_clock::now().time_since_epoch().count());
                        int generated = 0;
                        std::string finish = "length";
                        const auto td0 = std::chrono::steady_clock::now();

                        for (int step = 0; step < req.max_new; ++step) {
                            if (cancel.load(std::memory_order_acquire)) {
                                finish = "cancel";
                                break;
                            }
                            const int tok = engine.sample(req.sp, engine.history(), rng);
                            say("T " + std::to_string(tok));
                            generated++;
                            if (is_eos(tok)) {
                                finish = "stop";
                                break;
                            }
                            if (engine.pos() >= engine.max_ctx()) {
                                finish = "length";
                                break;
                            }
                            if (step + 1 < req.max_new) {
                                engine.forward_one(tok, true);
                            }
                        }

                        const auto td1 = std::chrono::steady_clock::now();
                        const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                        say(format_done(generated, processed, prompt_ms, decode_ms, finish, reused));
                    } catch (const std::exception& ex) {
                        say(std::string("ERR ") + ex.what());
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
