// Decode speed of the Muse-Glimmer engine on recorded requests, with the reply fixed.
//
//   split_glimmer_replay_bench gen    <model.gguf> <dflash.gguf> <cases> <replies> [max_new] [seed]
//   split_glimmer_replay_bench replay <model.gguf> <dflash.gguf> <cases> <replies> [rounds] [seed]
//   split_glimmer_replay_bench tables <model.gguf> <dflash.gguf> <cases> <replies> <tables.bin> [seed]
//
// cases: one request per line, "name id,id,...". `gen` samples a reply to each (temperature 1, top_p 0.95, top_k 64, as the server
// asks for it) and writes "name id,id,..." to `replies`. `replay` decodes the same requests and takes every token from there: the
// sampler runs, its result is dropped. Give it the seed of `gen`: the drafts use the noise the replies were drawn with. All builds
// then produce the same tokens, and only their speed differs. Requests that share a prefix should follow each other, shortest first.
// `tables` goes through the replies token by token and writes what the drafter proposes in front of each: int32 case, int32 position
// in the reply, DraftTable. Policies can then be compared without a card.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "gl_draft.hpp"
#include "gl_engine.hpp"
#include "gl_model.hpp"

using namespace fnx::gl;

namespace {
struct Line { std::string name; std::vector<int> ids; };
std::vector<Line> read_lines(const char* path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", path); std::exit(2); }
    std::vector<Line> out;
    std::string s;
    while (std::getline(f, s)) {
        const size_t sp = s.find(' ');
        if (sp == std::string::npos) continue;
        Line l{s.substr(0, sp), {}};
        std::stringstream ss(s.substr(sp + 1));
        for (std::string t; std::getline(ss, t, ',');) l.ids.push_back(std::stoi(t));
        out.push_back(std::move(l));
    }
    return out;
}
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Times { double draft = 0, plan = 0, verify = 0, sample = 0, commit = 0, total = 0; int tokens = 0, steps = 0, rows = 0; };
void add(Times& a, const Times& b) {
    a.draft += b.draft; a.plan += b.plan; a.verify += b.verify; a.sample += b.sample; a.commit += b.commit; a.total += b.total;
    a.tokens += b.tokens; a.steps += b.steps; a.rows += b.rows;
}
void print(const char* name, int ctx, const Times& t) {
    std::printf("%-12s ctx %6d  %5d tok %6.1f tok/s  %5.2f tok/step %5.1f rows  ms/step %6.2f = draft %5.2f plan %4.2f verify %5.2f sample %4.2f commit %4.2f\n", name, ctx,
                t.tokens, 1000.0 * t.tokens / t.total, (double) t.tokens / t.steps, (double) t.rows / t.steps, t.total / t.steps, t.draft / t.steps,
                t.plan / t.steps, t.verify / t.steps, t.sample / t.steps, t.commit / t.steps);
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: %s gen|replay model dflash cases replies [max_new|rounds|tables.bin] [seed]\n", argv[0]); return 2; }
    const bool gen = std::string(argv[1]) == "gen", tables = std::string(argv[1]) == "tables";
    const std::vector<Line> cases = read_lines(argv[4]);
    const std::vector<Line> replies = gen ? std::vector<Line>{} : read_lines(argv[5]);
    if (!gen && replies.size() != cases.size()) { std::fprintf(stderr, "cases and replies differ in number\n"); return 2; }
    const int max_new = gen && argc > 6 ? std::atoi(argv[6]) : 512, rounds = !gen && !tables && argc > 6 ? std::atoi(argv[6]) : 1;
    const uint64_t seed = argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 1;

    int devs[NCARD];
    for (int c = 0; c < NCARD; ++c) devs[c] = c;
    GlModel model(argv[2], devs, argv[3]);
    GlEngine eng(model, 196608);
    const std::atomic<bool> cancel{false};
    SampleParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 64;
    std::ofstream out;
    if (gen) out.open(argv[5]);

    if (tables) {
        std::FILE* f = argc > 6 ? std::fopen(argv[6], "wb") : nullptr;
        if (!f) { std::fprintf(stderr, "tables: cannot write\n"); return 2; }
        for (size_t i = 0; i < cases.size(); ++i) {
            eng.eval_prompt(cases[i].ids, cancel, nullptr);
            const TokenNoise noise{seed + i};
            for (size_t k = 0; k + 1 < replies[i].ids.size(); ++k) {
                const int32_t head[2] = {(int32_t) i, (int32_t) k}, tok = replies[i].ids[k];
                const DraftTable& d = eng.draft_propose(tok, {&noise, cases[i].ids.size() + k + 1, sp.temperature});
                std::fwrite(head, sizeof(head), 1, f);
                std::fwrite(&d, sizeof(d), 1, f);
                eng.verify_batch(&tok, 1, Logits::Best);
                eng.commit_verify(0);
            }
        }
        std::fclose(f);
        return 0;
    }

    std::vector<Times> sum((size_t) rounds);
    DraftHints hints;
    for (size_t i = 0; i < cases.size(); ++i) {
        for (int round = 0; round < rounds; ++round) {      // from the second on, the prompt is in the cache
            const std::vector<int>& prompt = cases[i].ids;
            const std::vector<int>* fixed = gen ? nullptr : &replies[i].ids;
            const int want = gen ? max_new : (int) fixed->size();
            eng.eval_prompt(prompt, cancel, nullptr);
            const TokenNoise noise{seed + i};
            std::vector<int> seen = prompt, reply;
            hints.start(prompt);
            const auto pick = [&](int sampled) {
                const int t = fixed ? (*fixed)[reply.size()] : sampled;
                reply.push_back(t);
                seen.push_back(t);
                hints.add(t);
                return t;
            };
            const auto is_eos = [](int t) { return t == EOS_ID || t == EOT_ID; };
            int next = pick(eng.sample(sp, seen, noise));
            Times t;
            const auto t0 = Clock::now();
            while ((int) reply.size() < want && !is_eos(next)) {
                auto at = Clock::now();
                const Draw draw{&noise, seen.size(), sp.temperature};
                const DraftTable& d = eng.draft_propose(next, draw);
                t.draft += ms_since(at);
                at = Clock::now();
                const VerifyPlan plan = plan_verify(d, next, MAX_VERIFY_B, std::min(MAX_VERIFY_B - 1, want - (int) reply.size()), eng.can_verify_alternatives(), hints.lookup(), draw);
                t.plan += ms_since(at);
                at = Clock::now();
                eng.verify(plan, verify_logits_for(sp));
                t.verify += ms_since(at);
                at = Clock::now();
                int row = 0;
                for (;;) {
                    next = pick(eng.verify_sample(row, sp, seen, noise));
                    const int child = plan.child(row, next);
                    if (child >= 0) row = child;
                    if (child < 0 || is_eos(next) || (int) reply.size() >= want) break;
                }
                hints.saw(plan, row, draw.pos - 1, [&](int r) { return eng.verify_best(r, sp.temperature); });
                t.sample += ms_since(at);
                at = Clock::now();
                eng.commit_verify(row);
                t.commit += ms_since(at);
                ++t.steps;
                t.rows += plan.rows;
            }
            t.total  = ms_since(t0);
            t.tokens = (int) reply.size() - 1;
            if (gen) {
                out << cases[i].name << ' ';
                for (size_t k = 0; k < reply.size(); ++k) out << (k ? "," : "") << reply[k];
                out << std::endl;
            }
            if (t.steps) { if (gen || round == rounds - 1) print(cases[i].name.c_str(), (int) prompt.size(), t); add(sum[(size_t) round], t); }
        }
    }
    for (const Times& t : sum) print("ALL", 0, t);
    return 0;
}
