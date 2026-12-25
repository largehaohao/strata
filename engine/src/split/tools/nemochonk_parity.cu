// Real-model parity check for the NemoChonk split engine: every execution path must score the same text the same way.
//
//   split_nemochonk_parity MODEL.gguf MTP.gguf|- TOKENS.txt [--ctx N] [--warm N] [--n N] [paths...]
//
// TOKENS.txt holds token ids separated by commas or white space. The first --warm ids are read as a prompt, the next
// --n ids are scored one after the other (teacher forcing) on each path:
//   one      forward_one per token (the B=1 decode path); always run first, as the reference
//   one2     the same again: a second pass has to repeat the first one
//   v2..v8   verify_batch in windows of 2..8 tokens, every row scored
//   roll     verify_batch(8) with wrong drafts after the fifth token, rolled back every time
//   pp       the whole text as one prompt per 64 scored tokens (the prefill path), last logits only
//   cache    prompt restored from the prefix cache, then forward_one
//   ext      the prompt from the cache, then 16, 24, 32 ... scored tokens appended in one go (an agent's next turn)
// Score a reply of the model itself: outside its own replies an instruct model predicts badly and the passes drift apart.
// Per path: mean NLL (nats/token), mean and worst KL against `one`, top-1 agreement, exact logit rows.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_model.hpp"

using namespace fnx::nc;

namespace {

struct Row {
    std::vector<float> logp;
    int top1 = 0;
};

Row to_row(const float* lg) {
    Row r;
    r.logp.assign(lg, lg + VOCAB);
    float mx = -INFINITY;
    for (int i = 0; i < VOCAB; ++i) {
        if (lg[i] > mx) { mx = lg[i]; r.top1 = i; }
    }
    double z = 0.0;
    for (int i = 0; i < VOCAB; ++i) z += std::exp((double) lg[i] - mx);
    const double lz = std::log(z) + mx;
    for (float& v : r.logp) v = (float) ((double) v - lz);
    return r;
}

double kl(const Row& p, const Row& q) {
    double s = 0.0;
    for (int i = 0; i < VOCAB; ++i) {
        const double pi = std::exp((double) p.logp[(size_t) i]);
        if (pi > 1e-12) s += pi * ((double) p.logp[(size_t) i] - (double) q.logp[(size_t) i]);
    }
    return s;
}

struct Stat {
    double nll = 0, kl_sum = 0, kl_max = 0;
    int n = 0, n_kl = 0, top1 = 0, exact = 0, worst = -1;

    void add(const Row& r, int target, const Row* ref, int at) {
        nll -= r.logp[(size_t) target];
        ++n;
        if (!ref) return;
        const double k = kl(*ref, r);
        kl_sum += k;
        ++n_kl;
        if (k > kl_max) { kl_max = k; worst = at; }
        top1 += (r.top1 == ref->top1);
        exact += (std::memcmp(r.logp.data(), ref->logp.data(), sizeof(float) * (size_t) VOCAB) == 0);
    }

    void print(const char* name, double ms) const {
        std::printf("%-6s n=%d nll=%.4f", name, n, nll / std::max(1, n));
        if (n_kl) {
            std::printf(" kl_mean=%.2e kl_max=%.2e(at %d) top1=%d/%d exact=%d/%d",
                        kl_sum / n_kl, kl_max, worst, top1, n_kl, exact, n_kl);
        }
        std::printf(" %.1f ms/tok\n", ms / std::max(1, n));
        std::fflush(stdout);
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::fprintf(stderr, "usage: split_nemochonk_parity MODEL.gguf MTP.gguf|- TOKENS.txt [--ctx N] [--warm N] [--n N] [paths...]\n");
            return 2;
        }
        int ctx = 32768, warm = 512, n = 256;
        std::vector<std::string> paths;
        for (int i = 4; i < argc; ++i) {
            const std::string k = argv[i];
            if (k == "--ctx") ctx = std::atoi(argv[++i]);
            else if (k == "--warm") warm = std::atoi(argv[++i]);
            else if (k == "--n") n = std::atoi(argv[++i]);
            else paths.push_back(k);
        }
        std::vector<int> ids;
        {
            std::ifstream f(argv[3]);
            std::string all((std::istreambuf_iterator<char>(f)), {});
            for (char& c : all) if (c == ',') c = ' ';
            const char* p = all.c_str();
            char* e = nullptr;
            for (long v = std::strtol(p, &e, 10); e != p; v = std::strtol(p, &e, 10)) { ids.push_back((int) v); p = e; }
        }
        if ((int) ids.size() < warm + n + 1 || warm + n + MAX_VERIFY_B > ctx) {
            throw std::runtime_error("not enough tokens, or the context is too small");
        }

        int devs[NCARD];
        for (int c = 0; c < NCARD; ++c) devs[c] = c;
        NcModel model(argv[1], devs, ctx, std::strcmp(argv[2], "-") == 0 ? "" : argv[2]);
        NcEngine eng(model, ctx);
        const std::atomic<bool> no_cancel{false};
        const std::vector<int> prompt(ids.begin(), ids.begin() + warm);
        auto fresh = [&]() {
            eng.clear_prefix_cache();
            eng.reset();
            eng.eval_prompt(prompt, no_cancel, nullptr);
        };
        using clk = std::chrono::steady_clock;
        auto ms_since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };

        // Reference rows: ref[i] scores ids[warm + i + 1] after reading ids[warm + i]
        std::vector<Row> ref((size_t) n);
        {
            fresh();
            Stat s;
            const auto t0 = clk::now();
            for (int i = 0; i < n; ++i) {
                ref[(size_t) i] = to_row(eng.forward_one(ids[(size_t) (warm + i)], true));
                s.add(ref[(size_t) i], ids[(size_t) (warm + i + 1)], nullptr, i);
            }
            s.print("one", ms_since(t0));
        }

        for (const std::string& name : paths) {
            Stat s;
            const auto t0 = clk::now();
            if (name == "one2" || name == "cache" || name == "rewind") {
                if (name == "cache") {
                    std::vector<int> other(prompt.rbegin(), prompt.rend());
                    fresh();                                             // saves the pages and checkpoints
                    eng.eval_prompt(other, no_cancel, nullptr);          // another conversation takes the live state
                    const int reused = eng.eval_prompt(prompt, no_cancel, nullptr);
                    std::printf("cache: %d of %d prompt tokens restored\n", reused, warm);
                } else if (name == "rewind") {
                    fresh();
                    for (int k = 0; k < 6; ++k) {                        // the same conversation runs on, with rejected drafts
                        const int32_t* w = prompt.data() + 8 * k;
                        eng.verify_batch(w, 8, true);
                        if (eng.has_mtp()) eng.rollback_and_mtp_sync(5, w, 4, false);
                        else eng.rollback_verify(5);
                    }
                    const int reused = eng.eval_prompt(prompt, no_cancel, nullptr);
                    std::printf("rewind: %d of %d prompt tokens kept on the cards\n", reused, warm);
                } else {
                    fresh();
                }
                for (int i = 0; i < n; ++i) {
                    s.add(to_row(eng.forward_one(ids[(size_t) (warm + i)], true)), ids[(size_t) (warm + i + 1)], &ref[(size_t) i], i);
                }
            } else if (name.size() == 2 && name[0] == 'v') {
                const int B = name[1] - '0';
                fresh();
                for (int i = 0; i + B <= n; i += B) {
                    eng.verify_batch(ids.data() + warm + i, B, true);
                    for (int t = 0; t < B; ++t) {
                        s.add(to_row(eng.verify_logits(t)), ids[(size_t) (warm + i + t + 1)], &ref[(size_t) (i + t)], i + t);
                    }
                    if (eng.has_mtp()) eng.rollback_and_mtp_sync(B, ids.data() + warm + i, B - 1, false);
                }
            } else if (name == "roll") {
                constexpr int B = 8, KEEP = 5;
                fresh();
                for (int i = 0; i + KEEP <= n; i += KEEP) {
                    int32_t w[B];
                    for (int t = 0; t < B; ++t) w[t] = t < KEEP ? ids[(size_t) (warm + i + t)] : ids[(size_t) ((i * 7 + t) % warm)];
                    eng.verify_batch(w, B, true);
                    for (int t = 0; t < KEEP; ++t) {
                        s.add(to_row(eng.verify_logits(t)), ids[(size_t) (warm + i + t + 1)], &ref[(size_t) (i + t)], i + t);
                    }
                    if (eng.has_mtp()) eng.rollback_and_mtp_sync(KEEP, w, KEEP - 1, false);
                    else eng.rollback_verify(KEEP);
                }
            } else if (name == "pp") {
                for (int i = 0; i < n; i += 64) {
                    eng.clear_prefix_cache();
                    eng.reset();
                    const std::vector<int> pr(ids.begin(), ids.begin() + warm + i + 1);
                    eng.eval_prompt(pr, no_cancel, nullptr);
                    // greedy sample() reads the same buffer; forward_batch returns it, so read one row through a B>1 tail
                    s.add(to_row(eng.last_logits()), ids[(size_t) (warm + i + 1)], &ref[(size_t) i], i);
                }
            } else if (name == "ext") {
                fresh();
                for (int k = 16; k <= n; k += 8) {
                    eng.eval_prompt(prompt, no_cancel, nullptr);
                    const std::vector<int> longer(ids.begin(), ids.begin() + warm + k);
                    eng.eval_prompt(longer, no_cancel, nullptr);
                    s.add(to_row(eng.last_logits()), ids[(size_t) (warm + k)], &ref[(size_t) (k - 1)], k - 1);
                }
            } else {
                throw std::runtime_error("unknown path " + name);
            }
            s.print(name.c_str(), ms_since(t0));
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "split_nemochonk_parity: %s\n", ex.what());
        return 1;
    }
}
