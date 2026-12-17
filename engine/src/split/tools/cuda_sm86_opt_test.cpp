// Unit test for fnx CUDA sm_86 opt-in policies (src/cuda_sm86_opt.hpp). CPU-only, no GPU needed.
#include "../src/cuda_sm86_opt.hpp"

#include <cstdio>

namespace {
int check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL cuda_sm86_opt_test: %s\n", msg);
        return 1;
    }
    return 0;
}
}  // namespace

int main() {
    int fails = 0;
    // Default off when env is null / empty / "0".
    fails += check(!fnx::sm86_want_lazy_modules_from(true, nullptr, nullptr), "lazy default off");
    fails += check(!fnx::sm86_want_lazy_modules_from(true, "0", nullptr), "lazy 0 off");
    fails += check(!fnx::sm86_want_lazy_modules_from(false, "1", nullptr), "lazy off on HIP");
    fails += check(!fnx::sm86_want_lazy_modules_from(true, "1", "EAGER"), "explicit CUDA_MODULE_LOADING wins");
    fails += check(fnx::sm86_want_lazy_modules_from(true, "1", nullptr), "lazy enabled when CUDA + opt-in + unset");
    fails += check(fnx::sm86_want_lazy_modules_from(true, "1", ""), "lazy enabled when empty CUDA_MODULE_LOADING");

    // Sync cuBLAS warm-up gating.
    fails += check(!fnx::sm86_want_sync_warmup_from(false, 8, 6, "1"), "sync warm off on HIP");
    fails += check(!fnx::sm86_want_sync_warmup_from(true, 8, 9, "1"), "sync warm off on Ada sm_89");
    fails += check(!fnx::sm86_want_sync_warmup_from(true, 8, 6, nullptr), "sync warm default off");
    fails += check(!fnx::sm86_want_sync_warmup_from(true, 8, 6, "0"), "sync warm 0 off");
    fails += check(fnx::sm86_want_sync_warmup_from(true, 8, 6, "1"), "sync warm on for sm_86 + opt-in");

    // INT8 TC dense prefill gating.
    fails += check(!fnx::sm86_want_i8_tc_from(false, 8, 6, "1", 512, 2048, 2048), "i8 tc off on HIP");
    fails += check(!fnx::sm86_want_i8_tc_from(true, 8, 0, "1", 512, 2048, 2048), "i8 tc off on sm_80");
    fails += check(!fnx::sm86_want_i8_tc_from(true, 8, 6, nullptr, 512, 2048, 2048), "i8 tc default off");
    fails += check(!fnx::sm86_want_i8_tc_from(true, 8, 6, "1", 32, 2048, 2048), "i8 tc requires C >= 64");
    fails += check(!fnx::sm86_want_i8_tc_from(true, 8, 6, "1", 512, 2050, 2048), "i8 tc requires aligned rows");
    fails += check(fnx::sm86_want_i8_tc_from(true, 8, 6, "1", 512, 2048, 2048), "i8 tc on for sm_86 + aligned");

    // Interleaved schedule gating.
    fails += check(!fnx::sm86_want_interleaved_from(false, 8, 6, "1"), "il off on HIP");
    fails += check(!fnx::sm86_want_interleaved_from(true, 8, 6, nullptr), "il default off");
    fails += check(fnx::sm86_want_interleaved_from(true, 8, 6, "1"), "il on for sm_86 + opt-in");

    if (fails) return 1;
    std::printf("PASS cuda_sm86_opt_test\n");
    return 0;
}
