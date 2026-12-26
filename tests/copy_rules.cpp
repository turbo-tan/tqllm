// Copy drafts: where a continuation comes from, how long it may be, and when it replaces the drafter's own drafts
// (copy_window_rules.hpp). No CUDA.
#include "models/qwen/qwen4exp/decode_rules.hpp"
#include <cstdio>
#include <string>
#include <vector>

using namespace tqllm::flashnext;

static int failures = 0;
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }

int main() {
    {  // copy drafts
        const std::vector<int> ctx = {5, 1, 2, 3, 9, 8, 7, 4, 1, 2, 3, 6, 6, 1, 2, 3};
        check(copy_draft(ctx, {}, 3, 4) == std::vector<int>({6, 6, 1, 2}), "copy: the latest earlier match wins");
        check(copy_draft(ctx, {}, 3, 1) == std::vector<int>({6}), "copy: at most max_len tokens");
        const std::vector<int> fresh = {7, 7, 2, 3, 1};
        check(copy_draft(fresh, {}, 3, 4).empty(), "copy: no earlier match, no draft");
        const std::vector<int> old = {0, 7, 2, 3, 1, 4, 4, 4};
        const std::vector<int> fresh2 = {9, 3, 1, 4};
        check(copy_draft(fresh2, {&old}, 3, 3) == std::vector<int>({4, 4}), "copy: an earlier request continues it");
        check(copy_draft(fresh2, {&old}, 3, 9) == std::vector<int>({4, 4}), "copy: ends at the history's end");
        const std::vector<int> self = {3, 1, 4, 3, 1, 4};
        check(copy_draft(self, {&old}, 3, 2) == std::vector<int>({3, 1}), "copy: the context itself before the history");
        check(copy_draft({1, 2}, {&old}, 3, 2).empty(), "copy: a context shorter than n");
        check(copy_window(3, 4, 1.f, false) == 3 && copy_window(20, 4, 0.5f, false) == 4, "copy window: a short copy, or a request whose copies miss, keeps the MTP's");
        check(copy_window(20, 4, 1.f, false) == 15 && copy_window(10, 4, 0.95f, false) == 7 && copy_window(6, 4, 1.f, false) == 4,
              "copy window: a long copy verifies 16 or 8 rows, nothing between");
        check(copy_window(30, 15, 1.f, false) == 15, "copy window: never below the MTP's own window");
        check(copy_window(20, 4, 1.f, true) == 7 && copy_window(10, 4, 0.95f, true) == 7 && copy_window(6, 4, 1.f, true) == 4,
              "copy window: --exact on allows 8-row copy window (7 drafts) and caps at 7");
        check(copy_window(20, 4, 0.5f, true) == 4 && copy_window(30, 15, 1.f, true) == 15,
              "copy window: --exact on respects low copy rate and never drops below drafts");
        float r = 1.f; r = copy_rate_after(r, 14, 2);
        check(r < kCopyWideRate && copy_window(20, 4, r, false) == 4, "copy rate: one missed wide window stops the wide ones");
        r = copy_rate_after(r, 4, 4); r = copy_rate_after(r, 4, 4); r = copy_rate_after(r, 4, 4);
        check(r >= kCopyWideRate && copy_window(20, 4, r, false) == 15, "copy rate: three whole takes bring them back");
        check(copy_rate_after(0.7f, 0, 0) == 0.7f, "copy rate: no drafts offered, no change");
    }
    {   // A copy in place of the DFlash2 tree needs TQFN_COPY_MIN matching tokens before it, not as many after it: a chance repeat of 3
        // tokens replaced the tree by up to 15 drafts. With --exact on the step keeps its 8 rows.
        std::vector<int> ctx; for (int i = 0; i < 300; ++i) ctx.push_back(1000 + i);
        CopyIndex idx; int match = -1;
        auto chance = ctx; for (int t : {7, 8, 1040, 1041, 1042}) chance.push_back(t);
        auto c3 = copy_draft_indexed(chance, idx, {}, copy_max_drafts(false), &match);
        check(match == 3 && c3.size() == 15 && c3[0] == 1043 && copy_over_tree(match, int(c3.size()), 6, false) == 0, "copy over tree: a 3-token repeat keeps the tree");
        auto quote = ctx; for (int t = 1040; t < 1048; ++t) quote.push_back(t);
        idx.reset(); auto c8 = copy_draft_indexed(quote, idx, {}, copy_max_drafts(false), &match);
        check(match == 8 && copy_over_tree(match, int(c8.size()), 6, false) == 15, "copy over tree: a quote of 8 tokens is copied, 15 drafts with --exact off");
        check(copy_over_tree(match, int(c8.size()), 6, true) == 7, "copy over tree: 8 rows with --exact on");
        check(copy_over_tree(8, 5, 6, true) == 0 && copy_over_tree(8, 15, 0, false) == 0, "copy over tree: a short continuation, or TQFN_COPY_MIN=0, keeps the tree");
        // the same limits for the drafter's chain (--split layer, --no-tree), and its own 15 drafts keep to 8 rows with --exact on
        check(chain_drafts(15, true) == 7 && chain_drafts(15, false) == 15 && chain_drafts(3, true) == 3, "chain: 7 drafts with --exact on");
        check(copy_over_chain(8, 15, 6, 4, true) == 7 && copy_over_chain(8, 15, 6, 7, true) == 0 && copy_over_chain(8, 15, 6, 7, false) == 15, "copy over chain: longer than the chain, 8 rows with --exact on");
        check(copy_over_chain(3, 15, 6, 1, false) == 0 && copy_over_chain(8, 15, 0, 1, false) == 0, "copy over chain: a 3-token repeat, or TQFN_COPY_MIN=0, keeps the chain");
        std::vector<CopyHistoryEntry> past(1); past[0].toks = ctx; std::vector<int> fresh{5, 1040, 1041, 1042, 1043, 1044, 1045};
        CopyIndex idx2; auto ch = copy_draft_indexed(fresh, idx2, past, 7, &match);
        check(match == 6 && ch.size() == 7 && ch[0] == 1046, "copy over tree: the match is counted in an earlier request too");
    }
    std::printf(failures ? "copy rules: %d failed\n" : "copy rules: PASS\n", failures);
    return failures != 0;
}
