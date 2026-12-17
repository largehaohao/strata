// CPU unit test for strata/spec/ubtree.hpp (TreePlan, select_ubtree_host, walk_tree_greedy,
// ubtree_exact_qsa_cap, pack_tree_dfs_ops, TreePlan16, walk_tree16_greedy, pack_tree16_dfs_ops,
// UbTreeRegimeGate).
#include "strata/spec/ubtree.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::spec;

namespace {

int check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL ubtree_test: %s\n", msg);
        return 1;
    }
    return 0;
}

int test_ubtree_select_and_walk() {
    int fails = 0;
    std::vector<int32_t> cand_tok(7 * 16, 0);
    for (int d = 0; d < 7; ++d)
        for (int j = 0; j < 16; ++j)
            cand_tok[(size_t) d * 16 + j] = 100 + d * 16 + j;

    auto score_fn = [](int d, int32_t /*prev_tok*/, float out[16]) {
        for (int j = 0; j < 16; ++j) out[j] = -10.0f;
        if (d == 0) {
            out[0] = 2.0f;
            out[1] = 1.8f;
        } else {
            out[0] = 2.5f;
            out[1] = -0.5f;
        }
    };
    const TreePlan plan = select_ubtree_host(7, 42, cand_tok.data(), score_fn);
    fails += check(plan.T == 8, "plan.T == 8");
    fails += check(plan.tok[0] == 42 && plan.parent[0] == -1 && plan.depth[0] == 0, "root");
    // Must branch at depth 1 because d=0 candidate 1 has high reach (~0.45) vs deeper chain steps.
    bool has_branch = !plan.is_linear_prefix(plan.T);
    fails += check(has_branch, "selected tree is branching");
    for (int u = 1; u < plan.T; ++u) {
        fails += check(plan.parent[u] >= 0 && plan.parent[u] < u, "topological parent");
        fails += check(plan.depth[u] == plan.depth[plan.parent[u]] + 1, "consistent depth");
        fails += check(plan.reach[u] <= plan.reach[u - 1] + 1e-6f, "non-increasing reach");
    }

    // Walk second branch (root -> second child of root -> ...).
    int second_child = -1;
    for (int u = 2; u < plan.T; ++u) {
        if (plan.parent[u] == 0) { second_child = u; break; }
    }
    fails += check(second_child > 1, "root has second child");
    int grand_of_second = -1;
    for (int u = second_child + 1; u < plan.T; ++u) {
        if (plan.parent[u] == second_child) { grand_of_second = u; break; }
    }

    int32_t ver_out[TreePlan::kMaxT] = {};
    for (int u = 0; u < plan.T; ++u) ver_out[u] = 9999;
    ver_out[0] = plan.tok[second_child];
    if (grand_of_second > 0) {
        ver_out[second_child] = plan.tok[grand_of_second];
        ver_out[grand_of_second] = 777;
    } else {
        ver_out[second_child] = 777;
    }
    int32_t path_out[TreePlan::kMaxT] = {};
    int32_t emit_out[TreePlan::kMaxT] = {};
    const int acc = walk_tree_greedy(plan, plan.T, ver_out, path_out, emit_out);
    if (grand_of_second > 0) {
        fails += check(acc == 2, "walk_tree_greedy acc==2");
        fails += check(path_out[0] == 0 && path_out[1] == second_child && path_out[2] == grand_of_second, "walk path");
        fails += check(emit_out[2] == 777, "emitted final mismatch token");
    } else {
        fails += check(acc == 1, "walk_tree_greedy acc==1");
        fails += check(path_out[0] == 0 && path_out[1] == second_child && emit_out[1] == 777, "walk 1-step");
    }

    // DFS packer invariants for both T<=8 and T<=16.
    int32_t ops[TreePlan::kMaxT] = {};
    const int max_sp = pack_tree_dfs_ops(plan.parent, plan.T, ops);
    fails += check(max_sp <= 2, "pack_tree_dfs_ops max_sp <= 2");
    fails += check((ops[0] & (1 << 16)) == 0, "branching linear bit == 0");

    return fails;
}

int test_tree16_and_helpers() {
    int fails = 0;
    TreePlan16 p16;
    p16.T = 10;
    p16.tok[0] = 10;
    p16.parent[0] = -1;
    // Build a 10-node tree with depth up to 4 and multiple branches.
    const int parents[10] = {-1, 0, 0, 1, 1, 2, 3, 5, 6, 7};
    for (int u = 1; u < 10; ++u) {
        p16.parent[u] = parents[u];
        p16.tok[u] = 20 + u;
        p16.depth[u] = p16.depth[parents[u]] + 1;
        p16.anc_mask[u] = p16.anc_mask[parents[u]] | (1u << parents[u]);
        p16.reach[u] = 0.8f;
    }
    fails += check(!p16.is_linear_prefix(10), "TreePlan16 non-linear");

    int32_t ver[10];
    for (int i = 0; i < 10; ++i) ver[i] = 500 + i;
    ver[0] = p16.tok[2];
    ver[2] = p16.tok[5];
    ver[5] = p16.tok[7];
    ver[7] = p16.tok[9];
    ver[9] = 888;
    int32_t path[16] = {}, emitted[16] = {};
    const int acc = walk_tree16_greedy(p16, p16.T, ver, path, emitted);
    fails += check(acc == 4, "walk_tree16_greedy acc==4");
    fails += check(path[0] == 0 && path[1] == 2 && path[2] == 5 && path[3] == 7 && path[4] == 9, "walk16 path");
    fails += check(emitted[4] == 888, "walk16 emitted[4]");

    int32_t ops16[TreePlan16::kMaxT] = {};
    const int sp16 = pack_tree16_dfs_ops(p16.parent, p16.T, ops16);
    fails += check(sp16 <= 3, "pack_tree16_dfs_ops sp <= 3");
    fails += check((ops16[0] & (1 << 17)) != 0, "5-bit id marker set");

    fails += check(ubtree_exact_qsa_cap(2000, 2051, 16) == 16, "qsa cap full");
    fails += check(ubtree_exact_qsa_cap(2040, 2051, 16) == 11, "qsa cap partial");
    fails += check(ubtree_exact_qsa_cap(2050, 2051, 16) == 0, "qsa cap fallback");

    UbTreeRegimeGate gate;
    for (int i = 0; i < UbTreeRegimeGate::kWarmupRounds; ++i) gate.observe(2, 2.1);
    fails += check(gate.active, "gate activates in low-accept regime");
    for (int i = 0; i < 16; ++i) gate.observe(6, 5.8);
    fails += check(!gate.active, "gate deactivates in high-accept regime");
    return fails;
}

}  // namespace

int main() {
    int fails = 0;
    fails += test_ubtree_select_and_walk();
    fails += test_tree16_and_helpers();
    if (fails) return 1;
    std::printf("PASS ubtree_test\n");
    return 0;
}
