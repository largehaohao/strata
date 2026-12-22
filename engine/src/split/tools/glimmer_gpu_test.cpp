// Muse-Glimmer engine against reference logits, on the real cards and the real weights.
//
//   split_glimmer_gpu_test <model.gguf> <dflash.gguf|-> <ids.txt> <ref.bin|-> [max_ctx]
//
// ids.txt: prompt token ids. ref.bin: float32 [K, VOCAB], the reference's logits for the last K prompt positions (llama.cpp's
// muse-glimmer graph). Checks, each printed with its numbers; the exit code is the number of failed checks:
//   verify   eval_prompt up to the first reference row, then verify_batch in blocks of 16: every reference row
//   prompt   the prompt through eval_prompt: the last row
//   single   the last 8 tokens through forward_one after a rewind: the last row
//   times    ms per decode part at the end of the prompt, median of 15
//   rewind   300 tokens of other text after the prompt, then the prompt again: the last row, and how much was reused
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "gl_engine.hpp"
#include "gl_model.hpp"

using namespace fnx::gl;

namespace {
struct Cmp { double kl = 0, max_abs = 0; bool same_top = false; int ref_top = 0, got_top = 0; double ref_gap = 0; };   // ref_gap: the reference's logit of its own top minus that of ours
Cmp compare(const float* ref, const float* got) {
    Cmp r;
    double mr = -1e30, mg = -1e30;
    int ar = 0, ag = 0;
    for (int i = 0; i < VOCAB; ++i) {
        if (ref[i] > mr) { mr = ref[i]; ar = i; }
        if (got[i] > mg) { mg = got[i]; ag = i; }
        r.max_abs = std::max(r.max_abs, (double) std::fabs(ref[i] - got[i]));
    }
    double zr = 0, zg = 0;
    for (int i = 0; i < VOCAB; ++i) { zr += std::exp(ref[i] - mr); zg += std::exp(got[i] - mg); }
    const double lr = std::log(zr), lg = std::log(zg);
    for (int i = 0; i < VOCAB; ++i) {
        const double p = std::exp(ref[i] - mr) / zr;
        r.kl += p * ((ref[i] - mr - lr) - (got[i] - mg - lg));
    }
    r.same_top = ar == ag;
    r.ref_top = ar; r.got_top = ag; r.ref_gap = ref[ar] - ref[ag];
    if (!std::isfinite(r.kl)) r.kl = 1e9;
    return r;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s model dflash|- ids ref|- [max_ctx]\n", argv[0]); return 2; }
    std::vector<int> ids;
    { std::ifstream f(argv[3]); int t; while (f >> t) ids.push_back(t); }
    std::vector<float> ref;
    if (std::string(argv[4]) != "-") {
        std::ifstream f(argv[4], std::ios::binary | std::ios::ate);
        ref.resize((size_t) f.tellg() / 4);
        f.seekg(0);
        f.read((char*) ref.data(), (std::streamsize) (ref.size() * 4));
    }
    const int K = (int) (ref.size() / VOCAB), n = (int) ids.size();
    const int ctx = argc > 5 ? std::atoi(argv[5]) : std::max(8192, n + 1024);
    int devs[NCARD];
    for (int c = 0; c < NCARD; ++c) devs[c] = c;
    GlModel model(argv[1], devs, std::string(argv[2]) == "-" ? "" : argv[2]);
    GlEngine eng(model, ctx);
    std::atomic<bool> cancel{false};
    int failed = 0;
    auto check = [&](const char* name, bool ok) { std::printf("%-8s %s\n", name, ok ? "ok" : "FAILED"); failed += !ok; };

    auto prompt = [&](const std::vector<int>& t) {
        const auto t0 = std::chrono::steady_clock::now();
        const int reused = eng.eval_prompt(t, cancel, nullptr);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("         prompt %d tokens, reused %d, %.1f ms (%.0f tok/s)\n", (int) t.size(), reused, ms, 1000.0 * ((double) t.size() - reused) / ms);
        return reused;
    };
    std::vector<float> last(VOCAB);   // the engine's own last row, the reference of the consistency checks
    {
        // The reference quantizes activations to int8 and the prompt path here does not, so a row that guesses between
        // several numbers can differ a lot: judge the median and the shared top token.
        std::vector<double> kls;
        double kl_max = 0, abs_max = 0;
        int same = 0, rows = 0;
        const int head = K > 0 ? std::max(0, n - K) : std::max(0, n - 64);
        if (head > 0) prompt(std::vector<int>(ids.begin(), ids.begin() + head));
        for (int i = head; i < n; i += MAX_VERIFY_B) {
            const int B = std::min(MAX_VERIFY_B, n - i);
            eng.verify_batch(ids.data() + i, B, true);
            for (int r = 0; r < B; ++r) {
                const int k = i + r - (n - K);
                if (k >= 0 && K > 0) {
                    const Cmp c = compare(ref.data() + (size_t) k * VOCAB, eng.verify_logits(r));
                    if (c.kl > 0.05 || !c.same_top)
                        std::printf("         row %d (token %d): kl=%.4f max_abs=%.2f top %d, reference %d (gap %.3f)\n", i + r, ids[(size_t) (i + r)], c.kl, c.max_abs, c.got_top, c.ref_top, c.ref_gap);
                    kls.push_back(c.kl); kl_max = std::max(kl_max, c.kl); abs_max = std::max(abs_max, c.max_abs);
                    same += c.same_top; ++rows;
                }
                if (i + r == n - 1) std::copy(eng.verify_logits(r), eng.verify_logits(r) + VOCAB, last.begin());
            }
            eng.commit_verify(B - 1);
        }
        if (rows) {
            std::nth_element(kls.begin(), kls.begin() + rows / 2, kls.end());
            const double median = kls[(size_t) rows / 2];
            std::printf("verify   rows=%d same_top=%d kl_median=%.5f kl_max=%.5f max_abs=%.3f\n", rows, same, median, kl_max, abs_max);
            check("verify", median < 0.02 && same >= rows * 9 / 10);
        }
    }
    auto against_last = [&](const char* name, const float* got) {
        const Cmp c = compare(last.data(), got);
        std::printf("%-8s same_top=%d kl=%.6f max_abs=%.3f (against verify)\n", name, c.same_top, c.kl, c.max_abs);
        check(name, c.kl < 0.02);
        if (K) { const Cmp q = compare(ref.data() + (size_t) (K - 1) * VOCAB, got); std::printf("%-8s same_top=%d kl=%.6f (against the reference)\n", name, q.same_top, q.kl); }
    };
    eng.reset();
    prompt(ids);
    against_last("prompt", eng.last_logits());
    if (n > 16) {
        eng.reset();
        std::vector<int> head(ids.begin(), ids.end() - 8);
        prompt(head);
        const float* l = nullptr;
        for (int i = n - 8; i < n; ++i) l = eng.forward_one(ids[(size_t) i], i == n - 1);
        against_last("single", l);
    }
    {
        std::vector<int> other = ids;
        for (int i = 0; i < 300; ++i) other.push_back(ids[(size_t) (i * 7 % n)]);
        eng.reset();
        prompt(other);
        const int reused = prompt(ids);
        against_last("rewind", eng.last_logits());
        check("reuse", reused == n - 1);
    }
    if (n > 16 && eng.can_verify_alternatives()) {
        // Three main rows, then alternatives to the second and third. Each alternative, and the row after a committed one, must
        // give what the same tokens give as a plain prompt, wherever the pass starts within a tile of 16 keys.
        for (int cut = 8; cut < 24 && cut + 1 < n; cut += 3) {
            const std::vector<int> head(ids.begin(), ids.end() - cut);
            const int32_t* t = ids.data() + n - cut;
            VerifyPlan p;
            p.rows = 5; p.n_main = 3;
            const int32_t tok[5] = {t[0], t[1], t[2], t[5], t[6]};
            const int8_t  at[5]  = {0, 1, 2, 1, 2};
            std::copy(tok, tok + 5, p.token);
            std::copy(at, at + 5, p.at);
            const auto plain = [&](const std::vector<int>& tail) {
                std::vector<int> all = head;
                all.insert(all.end(), tail.begin(), tail.end());
                eng.reset();
                eng.eval_prompt(all, cancel, nullptr);
                return std::vector<float>(eng.last_logits(), eng.last_logits() + VOCAB);
            };
            const std::vector<int> paths[5] = {{t[0]}, {t[0], t[1]}, {t[0], t[1], t[2]}, {t[0], t[5]}, {t[0], t[1], t[6]}};
            std::vector<std::vector<float>> want;
            for (const auto& path : paths) want.push_back(plain(path));
            const std::vector<float> behind = plain({t[0], t[1], t[6], t[7]});
            double worst = 0.0;
            eng.reset();
            eng.eval_prompt(head, cancel, nullptr);
            eng.verify(p, true);
            for (int r = 0; r < 5; ++r) worst = std::max(worst, (double) compare(want[(size_t) r].data(), eng.verify_logits(r)).kl);
            check("commit", eng.commit_verify(4) == 3 && eng.pos() == n - cut + 3 && eng.history().back() == t[6]);
            eng.verify_batch(t + 7, 1, true);
            const double after = compare(behind.data(), eng.verify_logits(0)).kl;
            std::printf("branch   start %% 16 = %2d  worst row kl=%.6f  behind the alternative kl=%.6f (against prompts)\n", (n - cut) % 16, worst, after);
            check("branch", worst < 0.02 && after < 0.02);
        }
    }
    {
        auto median_ms = [&](auto&& f) {
            std::vector<double> t;
            for (int i = 0; i < 15; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                f();
                t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::nth_element(t.begin(), t.begin() + 7, t.end());
            return t[7];
        };
        std::vector<int32_t> block(ids.end() - std::min(n, MAX_VERIFY_B), ids.end());
        for (int B : {1, 2, 4, 6, 8, 12, 16})
            if (B <= (int) block.size()) std::printf("times    verify B=%-2d %.2f ms\n", B, median_ms([&] { eng.verify_batch(block.data(), B, false); }));
        for (int T : {32, 64, 128, 192, 256, 512, 1024, 2048}) {
            std::vector<int> t;
            for (int i = 0; i < T; ++i) t.push_back(ids[(size_t) (i % n)]);
            if (T > ctx) break;
            double best = 1e9;
            for (int k = 0; k < 3; ++k) {
                eng.reset();
                const auto t0 = std::chrono::steady_clock::now();
                eng.eval_prompt(t, cancel, nullptr);
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::printf("times    prompt %-4d %.1f ms (%.0f tok/s)\n", T, best, 1000.0 * T / best);
        }
        if (eng.has_dflash()) {
            std::printf("times    draft       %.2f ms\n", median_ms([&] { eng.draft_propose(block[0]); }));
            eng.verify_batch(block.data(), 4, false);
            std::printf("times    commit 4    %.2f ms\n", median_ms([&] { eng.commit_verify(3); }));
        }
    }
    std::printf("%d checks failed\n", failed);
    return failed;
}
