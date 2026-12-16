// Legacy compatibility and context-only proposal contracts; no engine or GPU.
#include "lookup.hpp"
#include "lookup_v3.hpp"
#include <iostream>
#include <random>
#include <string>

namespace {
constexpr int image_token = 1 << 30;
void require(bool ok, const char* reason) {if (!ok) throw std::runtime_error(reason);}

// The original nearest-occurrence rule is the compatibility oracle.
std::vector<int> legacy(const std::vector<int>& ctx, int lk, int d1) {
    std::vector<int> r;
    if (!lk || ctx.size() <= 3) return r;
    const size_t n0 = ctx.size() - 3;
    for (size_t s = n0; s-- > 0;)
        if (std::equal(ctx.begin()+s, ctx.begin()+s+3, ctx.begin()+n0)) {
            if (d1 < 0 || ctx[s+3] == d1) {
                int m = 3;
                while (m < lk && (size_t)(m-3) < s && ctx[s-1-(m-3)] == ctx[n0-1-(m-3)]) ++m;
                const int k = std::min(lk, std::max(3,m));
                r.assign(ctx.begin()+s+3, ctx.begin()+std::min(ctx.size(),s+3+k));
            }
            break;
        }
    r.erase(std::find_if(r.begin(),r.end(),[](int t){return t>=image_token;}),r.end());
    return r;
}

void proposal(const std::vector<int>& ctx, int lk, int d1, const std::vector<int>& r) {
    require((int)r.size() <= lk, "proposal past lookup limit");
    require(std::all_of(r.begin(),r.end(),[](int t){return t<image_token;}), "image cell proposed");
    if (r.empty()) return;
    require(d1 < 0 || r[0] == d1, "proposal does not start with sampled d1");
    require(ctx.size() > 3, "proposal without a context trigram");
    const size_t n0 = ctx.size()-3;
    bool found = false;
    for (size_t s = 0; s < n0; ++s) {
        if (s+3+r.size() > ctx.size()) continue;
        if (std::equal(ctx.begin()+s,ctx.begin()+s+3,ctx.begin()+n0) &&
            std::equal(r.begin(),r.end(),ctx.begin()+s+3)) {found=true;break;}
    }
    require(found, "proposal is not an earlier context copy");
}
}

int main() {
    try {
        const std::vector<int> mismatch = {8,9,10,1,2,3,4,5,6,7,99,50,51,1,2,3,77,78,79,88,8,9,10,1,2,3};
        require(legacy(mismatch,15,4).empty(), "nearest mismatch fixture");
        const auto recovered=fnx::lookup_drafts(mismatch,15,4,2,image_token);
        require(recovered==std::vector<int>({4,5,6,7,99,50}), "older compatible occurrence not found");
        auto longer=mismatch;longer[16]=4;longer[17]=92;longer[18]=93;
        require(fnx::lookup_drafts(longer,15,4,2,image_token).size()>legacy(longer,15,4).size(), "longer match not preferred");
        const std::vector<int> image={1,2,3,4,image_token,5,6,1,2,3};
        require(fnx::lookup_drafts(image,15,4,32,image_token)==std::vector<int>({4}), "image boundary not preserved");
        std::mt19937 rng(20261109);
        size_t checks=0;
        for (int rep=0;rep<6000;++rep) {
            const int vocab=2+rng()%40, n=rng()%400;
            std::vector<int> ctx(n);
            for (int& token:ctx) token=rng()%vocab;
            if (n>20 && rep%3) {
                const int length=3+rng()%16, at=rng()%(n-length);
                const std::vector<int> copy(ctx.begin()+at,ctx.begin()+at+length);
                std::copy(copy.begin(),copy.end(),ctx.end()-length);
            }
            if (n && rep%7==0) ctx[rng()%n]=image_token+rng()%4;
            const int lk=rng()%16, d1=rep%3 ? (int)(rng()%vocab) : -1;
            const auto old=legacy(ctx,lk,d1);
            require(fnx::lookup_drafts(ctx,lk,d1,0,image_token)==old,"default path changed");
            require(fnx::lookup_drafts(ctx,lk,d1,1,image_token)==old,"one-match path changed");
            checks+=2;
            auto previous=old;
            for (int budget:{2,8,32,64}) {
                const auto r=fnx::lookup_drafts(ctx,lk,d1,budget,image_token);
                proposal(ctx,lk,d1,r);
                require(r.size()>=previous.size(),"wider search loses a usable match");
                if (r.size()==previous.size()) require(r==previous,"recent tie changed");
                previous=r;++checks;
            }
        }
        for (int budget : {0, 1, 8, 32, 64}) {
            fnx::LookupIndex index;
            std::vector<int> history;
            for (int i = 0; i < 4096; ++i) {
                history.push_back(i % 37 == 0 ? image_token : (int)(rng() % 6));
                if (i % 3) continue;   // grow by more than one token between lookups
                for (int d1 : {-1, 3}) {
                    const auto expected = fnx::lookup_drafts(history, 15, d1, budget, image_token);
                    require(fnx::lookup_drafts(history, 15, d1, budget, image_token, &index) == expected,
                            "indexed proposal differs after growth or resize");
                    ++checks;
                }
            }
        }
        for (int bad:{-1,65}) {
            bool threw=false;
            try {(void)fnx::lookup_drafts(mismatch,15,4,bad,image_token);}
            catch (const std::runtime_error&) {threw=true;}
            require(threw,"invalid search budget accepted");++checks;
        }
        // 8-way / shadow consensus tests: default (shadow=false) stays 4-way; shadow=true uses 8-way + longest subset
        {
            std::vector<int> ctx;
            for (int w = 0; w < 6; ++w) {
                ctx.insert(ctx.end(), {10, 11, 12, 13, 14, 15, 16, 17, 99 - w});
            }
            // Add 2 older outlier occurrences with 999 continuation
            ctx.insert(ctx.begin(), {20, 11, 12, 13, 999, 888, 777});
            ctx.insert(ctx.begin(), {20, 11, 12, 13, 999, 888, 777});
            ctx.insert(ctx.end(), {10, 11, 12, 13});   // trailing query matches both {10,11,12,13} (len 4, x6) and {11,12,13} (len 3, x2)
            // With shadow=true: the len-4 cluster (6 recent occurrences) agrees on {14,15,16,17} despite the short 2-len-3 noise!
            int mlen = 0;
            const auto sh = fnx::lookup_drafts_cons(ctx, 15, -1, 16, image_token, 4, nullptr, true, &mlen);
            require(sh == std::vector<int>({14, 15, 16, 17}), "shadow 8-way consensus longest subset failed");
            require(mlen >= 4, "shadow match length not reported");
            // With 8 recent occurrences, 8-way still picks consensus cleanly
            std::vector<int> ctx8;
            for (int w = 0; w < 8; ++w) ctx8.insert(ctx8.end(), {10, 11, 12, 21, 22, 23, 50 + w});
            ctx8.insert(ctx8.end(), {10, 11, 12});
            const auto sh8 = fnx::lookup_drafts_cons(ctx8, 15, -1, 16, image_token, 4, nullptr, true, &mlen);
            require(sh8 == std::vector<int>({21, 22, 23}), "8-way consensus prefix mismatch");
            require(mlen == 3, "8-way match length mismatch");
            // Default shadow=false must match old 4-arg call identically
            require(fnx::lookup_drafts_cons(ctx8, 15, -1, 16, image_token, 4) ==
                    fnx::lookup_drafts_cons(ctx8, 15, -1, 16, image_token, 4, nullptr, false),
                    "default shadow=false diverges");
            checks += 5;
        }
        // LookupV3 (SuffixDrafter V3 + PackBpeCodec) adapter tests
        {
            // 1) 6-gram disambiguation over 12 > WAYS(8) colliding trigrams, plus d1 contract
            std::vector<int> ctx = {100, 101, 102, 10, 11, 12, 200, 201, 202, 203};
            for (int r = 0; r < 12; ++r) {
                ctx.insert(ctx.end(), {300 + r, 10, 11, 12, 900 + r, 901, 902});
            }
            ctx.insert(ctx.end(), {100, 101, 102, 10, 11, 12});
            fnx::LookupV3 v3(4096);
            v3.sync_prompt(ctx, image_token);
            const auto p_neg = v3.propose(4, -1, image_token);
            require(p_neg == std::vector<int>({200, 201, 202, 203}), "LookupV3 6-gram disambiguation failed");
            const auto p_d1 = v3.propose(5, 200, image_token);
            require(p_d1 == std::vector<int>({200, 201, 202, 203, 300}), "LookupV3 d1 prefix failed");
            const auto p_short = v3.propose(2, 200, image_token);
            require(p_short.empty(), "LookupV3 lk<3 with d1 must return empty");

            // 2) Image token safety & incremental commit + observe
            std::vector<int> img_ctx = {10, 11, 12, 13, 14, 15, image_token, 16, 17, 10, 11, 12};
            v3.sync_prompt(img_ctx, image_token);
            const auto p_img = v3.propose(15, 13, image_token);
            require(p_img == std::vector<int>({13, 14, 15}), "LookupV3 image boundary failed");
            const int commit_toks[3] = {13, 14, 15};
            v3.append_committed(commit_toks, 3, image_token);
            v3.observe(2, 2);

            // 3) Optional real Qwen4 BPE ShadowCodec JSON-escape recovery when tokenizer dir is present
            const char* tok_dir = "/home/john/Strata/configs/qwen4-35b-rx7900xtx/tokenizer";
            const auto codec = fnx::lookup_v3_shadow_codec(tok_dir);
            if (codec.encode != nullptr) {
                const std::string raw = "def hello_world_v3():\n    return \"alpha_beta_gamma\"\n";
                const std::string cue_and_prefix = "```json\n{\"code\": \"def hello_world_v3():\\n    return \\\"";
                std::vector<int32_t> p_ids, r_ids, exp_ids;
                require(codec.encode(codec.ctx, raw.data(), raw.size(), p_ids), "codec encode prompt failed");
                require(codec.encode(codec.ctx, cue_and_prefix.data(), cue_and_prefix.size(), r_ids), "codec encode reply failed");
                const std::string exp = "alpha_beta_gamma\\\"\\n";
                require(codec.encode(codec.ctx, exp.data(), exp.size(), exp_ids), "codec encode expected failed");

                std::vector<int> jctx(p_ids.begin(), p_ids.end());
                const size_t prompt_len = jctx.size();
                fnx::LookupV3 jv3(8192, 0, -1, codec);
                jv3.sync_prompt(jctx, image_token);
                (void) prompt_len;
                std::vector<int> r_ints(r_ids.begin(), r_ids.end());
                jv3.append_committed(r_ints.data(), (int) r_ints.size(), image_token);
                const auto sp = jv3.propose(15, -1, image_token);
                require(sp.size() >= 3 && sp[0] == exp_ids[0], "LookupV3 JSON shadow match failed");
            }
            checks += 5;
        }
        // LookupV3 SAM mode (FNX_LOOKUP_SAM=1 -> 128K Incremental Suffix Automaton)
        {
            std::vector<int> sctx = {100, 101, 102, 10, 11, 12, 200, 201, 202, 203};
            for (int r = 0; r < 12; ++r) {
                sctx.insert(sctx.end(), {300 + r, 10, 11, 12, 900 + r, 901, 902});
            }
            sctx.insert(sctx.end(), {100, 101, 102, 10, 11, 12});
            fnx::LookupV3 sam(4096, 0, -1, {}, true);
            require(sam.sam_mode(), "LookupV3 sam_mode should be true");
            sam.sync_prompt(sctx, image_token);
            require(sam.propose(4, -1, image_token) == std::vector<int>({200, 201, 202, 203}), "LookupV3 SAM root failed");
            require(sam.propose(5, 200, image_token) == std::vector<int>({200, 201, 202, 203, 300}), "LookupV3 SAM d1 failed");
            require(sam.propose_after_chain({200, 201}, 3, image_token) == std::vector<int>({202, 203, 300}),
                    "LookupV3 SAM propose_after_chain failed");
            require(sam.propose(2, 200, image_token).empty(), "LookupV3 SAM lk<3 with d1 must return empty");

            // >8K prompt test for 128K incremental SAM
            std::vector<int> long_ctx(9000);
            for (size_t i = 0; i < long_ctx.size(); ++i) long_ctx[i] = (int) (i % 17);
            long_ctx[100] = 7001; long_ctx[101] = 7002; long_ctx[102] = 7003; long_ctx[103] = 7004;
            long_ctx[104] = 8001; long_ctx[105] = 8002; long_ctx[106] = 8003; long_ctx[107] = 8004;
            long_ctx.insert(long_ctx.end(), {7001, 7002, 7003, 7004});
            fnx::LookupV3 long_sam(16384, 0, -1, {}, true);
            long_sam.sync_prompt(long_ctx, image_token);
            require(long_sam.propose(4, -1, image_token) == std::vector<int>({8001, 8002, 8003, 8004}),
                    "LookupV3 SAM >8K match failed");
            // Parity check: default sam_mode=false unchanged
            fnx::LookupV3 def_v3(4096);
            require(!def_v3.sam_mode(), "default LookupV3 sam_mode must be false");
            def_v3.sync_prompt(sctx, image_token);
            require(def_v3.propose(4, -1, image_token) == std::vector<int>({200, 201, 202, 203}), "LookupV3 default parity failed");
            checks += 7;
        }
        std::cout << "PASS " << checks << " lookup compatibility/proposal checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';return 1;
    }
}
