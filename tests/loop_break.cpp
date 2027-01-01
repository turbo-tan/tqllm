// Pure rule tests for TQFN_LOOP_BREAK (reply_step.hpp). No CUDA.
#include "models/qwen/qwen4exp/reply_step.hpp"
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace tqllm::flashnext;

static int failures = 0;
static void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

static std::vector<int> run_lb(const std::vector<int> & out, const std::vector<int> & drafts, int m,
                               std::vector<int> * z_out = nullptr) {
    std::vector<int> z, banned;
    loop_break_banned(out.data(), out.size(), drafts.data(), drafts.size(), m, z, banned);
    if (z_out) *z_out = z;
    return banned;
}

int main() {
    {  // 3 back-to-back copies -> bans next token; Z-vector stops at L / 3
        const std::vector<int> seq = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
        std::vector<int> z;
        check(run_lb(seq, {}, 4, &z) == std::vector<int>({1}), "3 copies of len 4 bans first token of block");
        check(z.size() == seq.size() / 3 + 1, "z-function stops at L / 3");
        const std::vector<int> prefixed = {99, 98, 10, 20, 30, 10, 20, 30, 10, 20, 30};
        check(run_lb(prefixed, {}, 3) == std::vector<int>({10}), "3 copies after unrelated prefix bans 10");
        check(run_lb(prefixed, {}, 4).empty(), "3 copies of len 3 ignored when M=4");
    }
    {  // 2 copies -> no ban
        const std::vector<int> two = {1, 2, 3, 4, 1, 2, 3, 4};
        check(run_lb(two, {}, 4).empty(), "2 copies does not ban");
        const std::vector<int> two_pref = {9, 8, 7, 1, 2, 3, 4, 1, 2, 3, 4};
        check(run_lb(two_pref, {}, 4).empty(), "2 copies with prefix does not ban");
    }
    {  // short-period runs (zeros, ----, 2-token repeat under M) -> no ban
        const std::vector<int> zeros(24, 0);
        check(run_lb(zeros, {}, 4).empty(), "zeros run does not ban");
        const std::vector<int> dashes(30, 45);
        check(run_lb(dashes, {}, 4).empty(), "dash rule run does not ban");
        std::vector<int> alt;
        for (int i = 0; i < 12; ++i) { alt.push_back(7); alt.push_back(8); }
        check(run_lb(alt, {}, 4).empty(), "period-2 run does not ban when M=4");
    }
    {  // text between copies -> no ban
        const std::vector<int> gap = {1, 2, 3, 99, 1, 2, 3, 1, 2, 3};
        check(run_lb(gap, {}, 3).empty(), "text between copies does not ban");
    }
    {  // loop completed by chain drafts and by tree ancestor path
        const std::vector<int> out = {5, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2};
        const std::vector<int> drafts = {3, 4};
        std::vector<int> combined = out;
        combined.insert(combined.end(), drafts.begin(), drafts.end());
        check(run_lb(out, drafts, 4) == std::vector<int>({1}), "chain drafts complete loop and ban 1");
        check(run_lb(out, drafts, 4) == run_lb(combined, {}, 4), "chain drafts match plain combined output");

        // tree: block[0] is anchor (2), row 1 is sibling (99), row 2 is child of 0 (3), row 3 is child of 2 (4)
        const int block[] = {2, 99, 3, 4};
        const int parents[] = {-1, 0, 0, 2};
        std::vector<int> path;
        tree_ancestor_path(block, parents, 3, path);
        std::vector<int> tree_banned, z;
        loop_break_banned(out.data(), out.size(), path.data() + 1, path.size() - 1, 4, z, tree_banned);
        check(tree_banned == std::vector<int>({1}), "tree ancestor path ignores sibling and bans 1");
    }
    {  // exact 16,384 window boundary draft-invariance
        // 3 * 5462 = 16386 > 16384: neither plain nor drafted may see the loop.
        std::vector<int> over;
        over.reserve(3 * 5462);
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 5462; ++k) over.push_back(100 + k);
        const std::vector<int> over_out(over.begin(), over.begin() + 16384);
        const std::vector<int> over_dr(over.begin() + 16384, over.end());
        check(run_lb(over, {}, 16).empty(), "3*5462 plain exceeds 16384 window -> no ban");
        check(run_lb(over_out, over_dr, 16).empty(), "3*5462 drafted trims to 16384 -> no ban (draft-invariant)");

        // 3 * 5461 = 16383 <= 16384 with prefix: both plain and drafted must ban 100.
        std::vector<int> fit(5, 42);
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 5461; ++k) fit.push_back(100 + k);
        const std::vector<int> fit_out(fit.begin(), fit.end() - 3);
        const std::vector<int> fit_dr(fit.end() - 3, fit.end());
        check(run_lb(fit, {}, 16) == std::vector<int>({100}), "3*5461 plain fits in 16384 -> bans 100");
        check(run_lb(fit_out, fit_dr, 16) == run_lb(fit, {}, 16), "3*5461 drafted matches plain at 16384 boundary");

        // draft_n > kLoopBreakWindow: trims drafts to last 16384 without pulling from out
        const std::vector<int> junk_out = {777, 888, 999};
        check(run_lb(junk_out, over, 16).empty(), "draft_n > 16384 trims to last 16384 cleanly");
        check(run_lb(junk_out, fit, 16) == std::vector<int>({100}), "draft_n > 16384 detects loop in tail");
    }
    {  // overflow-safe large M and M <= 0
        const std::vector<int> seq = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        check(run_lb(seq, {}, 0).empty(), "M=0 disables guard");
        check(run_lb(seq, {}, -1).empty(), "M=-1 disables guard");
        check(run_lb(seq, {}, INT_MIN).empty(), "M=INT_MIN disables guard");
        check(run_lb(seq, {}, 16385).empty(), "M=16385 returns empty safely");
        check(run_lb(seq, {}, 1000000000).empty(), "M=1e9 does not overflow");
        check(run_lb(seq, {}, INT_MAX).empty(), "M=INT_MAX does not overflow");
        std::vector<int> z, banned;
        loop_break_banned(nullptr, 0, nullptr, 0, 4, z, banned);
        check(banned.empty(), "empty input returns empty safely");
    }
    {  // deduplicated banned IDs (periods 2 and 4 both match when M=2)
        std::vector<int> ab;
        for (int i = 0; i < 6; ++i) { ab.push_back(10); ab.push_back(20); }
        check(run_lb(ab, {}, 2) == std::vector<int>({10}), "duplicate banned IDs are deduplicated");
    }
    {  // sample_head_topk_budget returns 0 when loop_break > 0 (including top_k=1)
        check(sample_head_topk_budget(0.7f, 20, 0.f, 64, 128, 16) == 0, "gpu topk budget off with loop_break>0, top_k=20");
        check(sample_head_topk_budget(0.7f, 1, 0.f, 64, 128, 16) == 0, "gpu topk budget off with loop_break>0, top_k=1");
        check(sample_head_topk_budget(0.7f, 20, 1.5f, 64, 128, 1) == 0, "gpu topk budget off with loop_break>0, presence>0");
        check(sample_head_topk_budget(0.7f, 20, 0.f, 64, 128, 0) == 20, "gpu topk budget unchanged when loop_break=0");
        check(sample_head_topk_budget(0.7f, 1, 0.f, 64, 128, 0) == 1, "gpu topk budget unchanged for top_k=1 when loop_break=0");
    }
    {  // candidate filter helper: normal drop, no-op, all-dropped, zero-mass, NaN, unsorted banned
        std::vector<std::pair<float, int>> c1 = {{0.8f, 10}, {0.2f, 20}};
        auto r1 = filter_loop_banned(c1, {10});
        check(r1.dropped && !r1.needs_rebuild && c1.size() == 1 && c1[0].second == 20, "normal drop removes banned token");

        std::vector<std::pair<float, int>> c2 = {{0.8f, 10}, {0.2f, 20}};
        auto r2 = filter_loop_banned(c2, {99});
        check(!r2.dropped && !r2.needs_rebuild && c2.size() == 2, "no banned token leaves candidates untouched");

        std::vector<std::pair<float, int>> c3 = {{1.0f, 10}};
        auto r3 = filter_loop_banned(c3, {10});
        check(r3.dropped && r3.needs_rebuild && c3.size() == 1, "all-dropped (c==1) signals rebuild and preserves cand");

        std::vector<std::pair<float, int>> c4 = {{1.0f, 10}, {0.0f, 20}};
        auto r4 = filter_loop_banned(c4, {10});
        check(r4.dropped && r4.needs_rebuild && c4.size() == 2, "zero-mass after drop signals rebuild (no NaN)");

        std::vector<std::pair<float, int>> c5 = {{1.0f, 10}, {std::numeric_limits<float>::quiet_NaN(), 20}};
        auto r5 = filter_loop_banned(c5, {10});
        check(r5.dropped && r5.needs_rebuild, "non-finite remaining mass signals rebuild");

        std::vector<std::pair<float, int>> c6 = {{0.5f, 30}, {0.3f, 10}, {0.2f, 20}};
        auto r6 = filter_loop_banned(c6, {30, 10});
        check(r6.dropped && !r6.needs_rebuild && c6.size() == 1 && c6[0].second == 20, "unsorted banned list handled");
    }
    {  // full-logit rebuild under low temp + presence_penalty, non-finite logits, and all-banned
        const float logits[] = {50.0f, 10.0f, 8.0f, -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()};
        std::vector<std::pair<float, int>> rebuilt;
        bool ok = rebuild_loop_filtered_logits(logits, 5, 0.05f, 10.0f, {0},
                                               [](int tok) { return tok == 1 || tok == 2; }, rebuilt);
        check(ok && rebuilt.size() >= 1 && rebuilt[0].second == 1 && rebuilt[0].first == 1.0f,
              "rebuild avoids underflow/NaN under low temp + presence_penalty");
        double sum = 0.0;
        for (const auto & p : rebuilt) {
            check(p.second != 0 && std::isfinite(p.first) && p.first > 0.f, "rebuilt entries valid and exclude banned");
            sum += p.first;
        }
        check(std::isfinite(sum) && sum > 0.0, "rebuilt total mass finite and positive");

        const float all_bad[] = {10.0f, -std::numeric_limits<float>::infinity()};
        std::vector<std::pair<float, int>> keep = {{1.0f, 0}};
        bool ok_none = rebuild_loop_filtered_logits(all_bad, 2, 0.7f, 0.f, {0}, [](int) { return false; }, keep);
        check(!ok_none && keep.size() == 1 && keep[0].second == 0,
              "rebuild returns false and preserves fallback when no finite non-banned token exists");
    }
    std::printf(failures ? "loop break: %d failed\n" : "loop break: PASS\n", failures);
    return failures != 0;
}
