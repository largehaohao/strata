// Muse-Glimmer engine against reference logits, on the real cards and the real weights.
//
//   split_glimmer_gpu_test <model.gguf> <dflash.gguf|-> <ids.txt> <ref.bin|-> [max_ctx] [fp16|q8]
//
// ids.txt: prompt token ids. ref.bin: float32 [K, VOCAB], the reference's logits for the last K prompt positions (llama.cpp's
// muse-glimmer graph). Checks, each printed with its numbers; the exit code is the number of failed checks:
//   verify   eval_prompt up to the first reference row, then verify_batch in blocks of 16: every reference row
//   prompt   the prompt through eval_prompt: the last row
//   single   the last 8 tokens through forward_one after a rewind: the last row
//   times    ms per decode part at the end of the prompt, median of 15
//   rewind   300 tokens of other text after the prompt, then the prompt again: the last row, and how much was reused
//   window   the drafts behind a text whose rows were moved inside the drafter's caches, and going back past them
//   back     going back past the target's sliding window, with a checkpoint in host memory
//   parked   another conversation in between, and back to the first one from host memory
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <tuple>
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
    if (argc < 5) { std::fprintf(stderr, "usage: %s model dflash|- ids ref|- [max_ctx] [fp16|q8]\n", argv[0]); return 2; }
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
    GlEngine eng(model, ctx, argc > 6 && std::string(argv[6]) == "q8" ? KvMode::Q8Full : KvMode::Fp16);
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
            eng.verify_batch(ids.data() + i, B, Logits::All);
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
        check(name, c.kl < 0.002 && c.max_abs < 1.0);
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
    if (n >= 600) {
        // A prompt of two chunks right behind another one, whose drafter part may still run, gives what the chunks give when the
        // card idles in front of each. The row that ends the first one there takes another kernel, hence the small tolerance.
        std::vector<int> all;
        for (int i = 0; i < std::min(6100, ctx - 8); ++i) all.push_back(ids[(size_t) ((i + i / n) % n)]);
        const auto idle = [] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
        eng.reset();
        idle();
        eng.eval_prompt({all.begin(), all.begin() + std::min((int) all.size(), PREFILL_CHUNK)}, cancel, nullptr);
        idle();
        eng.eval_prompt(all, cancel, nullptr);
        const std::vector<float> want(eng.last_logits(), eng.last_logits() + VOCAB);
        const bool drafts = eng.has_dflash();
        const DraftTable d0 = drafts ? eng.draft_propose(ids[0]) : DraftTable{};
        for (int k = 0; k < 2; ++k) {
            eng.reset();
            eng.eval_prompt(all, cancel, nullptr);
        }
        const double off = compare(want.data(), eng.last_logits()).max_abs;
        const DraftTable d1 = drafts ? eng.draft_propose(ids[0]) : DraftTable{};
        const bool same_drafts = std::equal(&d0.id[0][0], &d0.id[0][0] + DF_DRAFT_K * DF_SEL_TOPK, &d1.id[0][0]);
        std::printf("chunks   %d tokens: max_abs=%.4f, drafts %s\n", (int) all.size(), off, same_drafts ? "equal" : "differ");
        check("chunks", off < 0.01 && same_drafts);
    }
    const int df_rows = eng.has_dflash() ? df_kv_rows(eng.draft_window(), ctx) : 0;
    if (n >= 600 && df_rows && ctx >= df_rows + 6000) {
        // A context longer than the drafter's caches. The drafts behind a text are the same whether its rows were moved or not. Going
        // back past them costs the target nothing.
        std::vector<int> all;
        for (int i = 0; i < df_rows + 5000; ++i) all.push_back(ids[(size_t) ((i + i / n) % n)]);
        const auto drafts_behind = [&](int len) {
            const int reused = eng.eval_prompt({all.begin(), all.begin() + len}, cancel, nullptr);
            return std::pair{reused, eng.draft_propose(ids[0])};
        };
        const int near = df_rows - 100, far = 1000;
        eng.reset();
        const DraftTable near_plain = drafts_behind(near).second;
        eng.reset();
        drafts_behind((int) all.size());
        const auto [near_reused, near_moved] = drafts_behind(near);
        const int far_reused = drafts_behind(far).first;
        int dn = 0;      // candidates of one table that the other lacks
        for (int r = 0; r < DF_DRAFT_K; ++r)
            for (int id : near_plain.id[r]) dn += std::find(std::begin(near_moved.id[r]), std::end(near_moved.id[r]), id) == std::end(near_moved.id[r]);
        std::printf("window   back to %d: reused %d, %d of %d candidates missing; back to %d: reused %d\n", near, near_reused, dn, DF_DRAFT_K * DF_SEL_TOPK, far, far_reused);
        check("window", near_reused == near - 1 && dn <= 8 && far_reused == ((far - 1) & ~15));
    }
    const int swa_rows = swa_kv_rows(model.arch().sliding_window, ctx);
    if (n >= 600 && ctx >= swa_rows + 20000) {
        const auto text = [&](int len, int step) {
            std::vector<int> t;
            for (int i = 0; i < len; ++i) t.push_back(ids[(size_t) (((long long) i * step + i / n) % n)]);
            return t;
        };
        const std::vector<int> a = text(swa_rows + 19000, 1), b = text(12000, 7);
        const std::vector<int> early(a.begin(), a.begin() + 20000);      // the cards have dropped its window once they hold a
        const auto same = [&](const std::vector<float>& want) { const Cmp c = compare(want.data(), eng.last_logits()); std::printf("         kl=%.6f max_abs=%.3f\n", c.kl, c.max_abs); return c.kl < 0.01; };
        const auto logits = [&] { return std::vector<float>(eng.last_logits(), eng.last_logits() + VOCAB); };
        eng.reset();
        prompt(early);
        const std::vector<float> want_early = logits();
        eng.reset();
        prompt(a);
        const std::vector<float> want_a = logits();
        check("back", prompt(early) == 0 && same(want_early));                    // without host memory it starts over

        eng.set_conversation_cache((size_t) 16 << 30, 1024);
        eng.reset();
        prompt(a);
        const DraftTable drafts_a = eng.has_dflash() ? eng.draft_propose(ids[0]) : DraftTable{};
        check("back", prompt(early) == 2 * CHECKPOINT_EVERY && same(want_early));
        prompt(a);
        prompt(b);
        std::vector<int> next = a;
        check("parked", prompt(next) == (int) a.size() - 1 && same(want_a));
        if (eng.has_dflash()) {
            const DraftTable& d = eng.draft_propose(ids[0]);
            int missing = 0;
            for (int r = 0; r < DF_DRAFT_K; ++r) for (int id : drafts_a.id[r]) missing += std::find(std::begin(d.id[r]), std::end(d.id[r]), id) == std::end(d.id[r]);
            std::printf("parked   %d of %d candidates missing\n", missing, DF_DRAFT_K * DF_SEL_TOPK);
            check("parked", missing <= 8);
        }
        check("parked", prompt(b) == (int) b.size() - 1);
        check("parked", prompt(early) == 2 * CHECKPOINT_EVERY && same(want_early));      // the checkpoints came along
        eng.reset();
        eng.clear_conversation_cache();
        eng.set_conversation_cache(0, 0);
    }
    if (n > 16 && eng.can_verify_alternatives()) {
        // Trees of drafts: a small one with a branch that goes on, and one of MAX_VERIFY_B rows. Every row, and the row behind a committed path
        // with gaps, must give what the same tokens give as a plain prompt, wherever the pass starts within a tile of 16 keys.
        const auto tree = [&](int cut, const std::vector<int>& parents, const std::vector<int>& look, int commit) {
            const std::vector<int> head(ids.begin(), ids.end() - cut);
            VerifyPlan p;
            for (int r = 0; r < (int) parents.size(); ++r) p.add(parents[(size_t) r], ids[(size_t) (n - cut + r % cut)]);
            const auto path = [&](int r) {
                std::vector<int> t{p.token[r]};
                while (r) t.insert(t.begin(), p.token[r = p.parent[r]]);
                return t;
            };
            const auto plain = [&](const std::vector<int>& tail) {
                std::vector<int> all = head;
                all.insert(all.end(), tail.begin(), tail.end());
                eng.eval_prompt(all, cancel, nullptr);
                return std::vector<float>(eng.last_logits(), eng.last_logits() + VOCAB);
            };
            std::vector<std::vector<float>> want;
            for (int r : look) want.push_back(plain(path(r)));
            std::vector<int> behind = path(commit);
            const int32_t next = ids[7];
            behind.push_back(next);
            const std::vector<float> want_behind = plain(behind);
            std::vector<int> start = head;                       // leaves `head` in the caches, then the tree goes behind it
            eng.reset();
            eng.eval_prompt(start, cancel, nullptr);
            eng.verify(p, Logits::All);
            double worst = 0.0;
            for (size_t i = 0; i < look.size(); ++i) worst = std::max(worst, (double) compare(want[i].data(), eng.verify_logits(look[i])).kl);
            const int keep = p.at[commit] + 1;
            check("commit", eng.commit_verify(commit) == keep && eng.pos() == n - cut + keep && eng.history().back() == p.token[commit]);
            eng.verify_batch(&next, 1, Logits::All);
            const double after = compare(want_behind.data(), eng.verify_logits(0)).kl;
            std::printf("tree     %2d rows, start %% 16 = %2d  worst row kl=%.6f  behind the commit kl=%.6f (against prompts)\n", p.rows, (n - cut) % 16, worst, after);
            check("tree", worst < 0.02 && after < 0.02);
        };
        for (int cut = 8; cut < 24 && cut + 1 < n; cut += 3) tree(cut, {0, 0, 1, 0, 1, 3, 5}, {0, 2, 4, 6}, 6);
        std::vector<int> wide{0};
        for (int r = 1; r < MAX_VERIFY_B; ++r) wide.push_back(r < 8 ? r - 1 : (r * 5 + 3) % r);
        for (int cut : {17, 23, 30}) if (cut + 1 < n) tree(cut, wide, {5, 7, 11, 14, 15}, 15);
        // The matrix unit's second tile: rows 16 .. 31 with parents among themselves, and a commit that closes gaps up to the last row
        std::vector<int> deep{0};
        for (int r = 1; r < MAX_VERIFY_B; ++r) deep.push_back(r % 4 ? r - 1 : r - 2);
        for (int cut : {17, 23, 30}) if (cut + 1 < n) tree(cut, deep, {15, 16, 19, 20, 27, 31}, 31);
    }
    if (n > MAX_VERIFY_B) {
        // What the sampler draws from the cards' candidates is what it draws from all logits.
        prompt(std::vector<int>(ids.begin(), ids.end() - MAX_VERIFY_B));
        const std::vector<int32_t> rows(ids.end() - MAX_VERIFY_B, ids.end());
        std::vector<int> drawn[2];
        for (const Logits need : {Logits::All, Logits::Candidates}) {
            eng.verify_batch(rows.data(), MAX_VERIFY_B, need);
            for (const auto& [temperature, top_p, top_k] : {std::tuple{1.0f, 0.95f, 64}, std::tuple{1.5f, 1.0f, 40}, std::tuple{0.3f, 0.9f, 20}}) {
                SampleParams sp;
                sp.temperature = temperature;
                sp.top_p       = top_p;
                sp.top_k       = top_k;
                if (need == Logits::All) sp.presence_penalty = 1.0f;      // asks for all logits; without a history it changes none
                const TokenNoise noise{11};
                std::vector<int> text;      // its length is the position
                for (int i = 0; i < 100 * MAX_VERIFY_B; ++i) {
                    drawn[need == Logits::Candidates].push_back(eng.verify_sample(i % MAX_VERIFY_B, sp, text, noise));
                    text.push_back(-1);      // no token, so there is nothing to penalize
                }
            }
        }
        size_t same = 0;
        std::set<int> kinds(drawn[0].begin(), drawn[0].end());
        for (size_t i = 0; i < drawn[0].size(); ++i) same += drawn[0][i] == drawn[1][i];
        std::printf("sampler  %zu of %zu tokens equal, %zu different ones\n", same, drawn[0].size(), kinds.size());
        check("sampler", same == drawn[0].size());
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
        for (int B : {1, 2, 4, 8, 16, 17, 24, 32})
            if (B <= (int) block.size()) std::printf("times    verify B=%-2d %.2f ms\n", B, median_ms([&] { eng.verify_batch(block.data(), B, Logits::Best); }));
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
            eng.verify_batch(block.data(), 4, Logits::Best);
            std::printf("times    commit 4    %.2f ms\n", median_ms([&] { eng.commit_verify(3); }));
        }
    }
    std::printf("%d checks failed\n", failed);
    return failed;
}
