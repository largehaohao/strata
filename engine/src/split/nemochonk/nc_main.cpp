// strata-split-nemochonk-N: dual-GPU split engine entrypoint speaking Strata's --serve stdin/stdout line protocol.
#include <atomic>
#include <chrono>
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
                   k == "--draft-tap" || k == "--spec" || k == "--lookup" || k == "--conversation-cache-mib" ||
                   k == "--spec-long-ctx") {
            (void) val();  // accepted for launcher compatibility; NemoChonk MXFP4_MOE runs without MTP
        } else if (k == "--vision" || k == "--help" || k == "-h") {
            if (k == "--help" || k == "-h") {
                std::fprintf(stderr, "Usage: strata-split-nemochonk-%d --serve --native MODEL.gguf [--max-context N] [--eos-ids 2]\n", fnx::nc::NCARD);
                std::exit(0);
            }
        }
    }
    if (a.gguf.empty()) {
        throw std::runtime_error("strata-split-nemochonk: --native <model-00001-of-00002.gguf> is required");
    }
    return a;
}

struct GenReq {
    int max_new = 512;
    fnx::nc::SampleParams sp;
    std::vector<int> ids;
};

GenReq parse_gen(const std::string& line) {
    std::istringstream ss(line);
    std::string cmd;
    ss >> cmd;
    GenReq r;
    if (!(ss >> r.max_new)) throw std::runtime_error("GEN: missing max_new");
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
            else if (k == "repeat_penalty" || k == "rep_pen") r.sp.repeat_penalty = std::stof(v);
            else if (k == "presence_penalty" || k == "pres_pen") r.sp.presence_penalty = std::stof(v);
            else if (k == "frequency_penalty" || k == "freq_pen") r.sp.frequency_penalty = std::stof(v);
            else if (k == "repeat_last_n" || k == "rep_last_n") r.sp.repeat_last_n = std::stoi(v);
            else if (k == "seed") r.sp.seed = std::stoull(v);
            // Ignore unknown optional keys gracefully
        } else {
            r.ids.push_back(std::stoi(tok));
        }
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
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

        say("INFO arch=nemochonk cards=" + std::to_string(fnx::nc::NCARD) +
            " max_context=" + std::to_string(args.max_ctx) +
            " batch_slots=1 vocab=" + std::to_string(model.vocab_size()) +
            " eos=" + std::to_string(model.eos_id()));
        say("READY");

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
            } else if (line == "VRAM") {
                auto info = engine.vram_info();
                std::ostringstream os;
                os << "VRAM";
                for (const auto& v : info) {
                    os << " dev" << v.dev
                       << "=" << (v.used_b >> 20) << "/" << (v.total_b >> 20) << "MiB"
                       << "(ec_hit=" << v.ec_hits << ",miss=" << v.ec_miss << ")";
                }
                say(os.str());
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
                            say("DONE 0 " + std::to_string(processed) + " " + std::to_string((int) prompt_ms) + " 0 cancel 0 0 " + std::to_string(reused));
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
                        say("DONE " + std::to_string(generated) + " " + std::to_string(processed) + " " +
                            std::to_string((int) prompt_ms) + " " + std::to_string((int) decode_ms) + " " +
                            finish + " 0 0 " + std::to_string(reused));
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
        say(std::string("ERR ") + ex.what());
        return 1;
    }
}
