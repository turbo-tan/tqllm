// The rows of a Qwen4 verify step (qwen4_draft_plan.hpp): merge of the drafted tree with a copy chain, choice of the rows, walk.
#include "qwen4_draft_plan.hpp"
#include <cstdio>
#include <set>

using namespace tqllm::mlx_backend;
int main() {
    int failures = 0;
    auto expect = [&](bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; } };
    auto lp = [](std::vector<double> p) { std::vector<float> v; for (double x : p) v.push_back(float(std::log(x))); return v; };
    auto valid = [&](const Qwen4StepPlan& p, const char* what) {
        std::set<std::pair<int, uint32_t>> seen;
        bool ok = !p.ids.empty() && p.parents[0] == -1 && p.depth[0] == 0 && int(p.ids.size()) <= kQwen4VerifyRows;
        for (size_t r = 1; r < p.ids.size(); ++r) {
            ok = ok && p.parents[r] >= 0 && p.parents[r] < int(r) && p.depth[r] == p.depth[size_t(p.parents[r])] + 1;
            ok = ok && seen.insert({p.parents[r], p.ids[r]}).second;  // no equal siblings: the walk is one path
        }
        for (size_t c = 0; c < p.copy_rows.size(); ++c)
            ok = ok && p.depth[size_t(p.copy_rows[c])] == int(c) + 1 && p.parents[size_t(p.copy_rows[c])] == (c ? p.copy_rows[c - 1] : 0);
        expect(ok, what);
    };
    // anchor 1 -> {2 (.6) -> 4 (.5), 3 (.3)}
    const std::vector<uint32_t> ids{1, 2, 3, 4};
    const std::vector<int32_t> par{-1, 0, 0, 1};
    const auto p = lp({1.0, 0.6, 0.3, 0.3});
    {
        const auto a = qwen4_plan_step(ids, par, p, {}, 0.0);
        valid(a, "tree only");
        expect(a.ids == std::vector<uint32_t>{1, 2, 4, 3} && a.parents == std::vector<int32_t>{-1, 0, 1, 0}, "likeliest path comes first");
        expect(std::abs(a.expected - 2.2) < 1e-4, "expected tokens are the sum of the path chances");
        const uint32_t full[] = {2, 4, 9, 9}, side[] = {3, 9, 9, 7}, none[] = {8, 4, 9, 9};
        expect(qwen4_walk(a, full) == std::vector<int32_t>{0, 1, 2}, "walk takes the full path");
        expect(qwen4_walk(a, side) == std::vector<int32_t>{0, 3}, "walk takes the sibling");
        expect(qwen4_walk(a, none) == std::vector<int32_t>{0}, "walk stops at the anchor");
    }
    {  // a long sure copy that starts like the drafted path shares its rows
        std::vector<uint32_t> copy{2, 4};
        for (uint32_t t = 50; t < 63; ++t) copy.push_back(t);
        const auto a = qwen4_plan_step(ids, par, p, copy, 0.96);
        valid(a, "agreeing copy");
        expect(a.copy_rows.size() >= 12 && a.max_depth() >= 12, "a sure copy is taken deep");
        std::vector<uint32_t> target(a.ids.size(), 0);
        for (size_t c = 0; c < a.copy_rows.size(); ++c) target[size_t(a.parents[size_t(a.copy_rows[c])])] = a.ids[size_t(a.copy_rows[c])];
        expect(qwen4_walk(a, target.data()).size() == a.copy_rows.size() + 1, "walk takes the whole copy");
    }
    {  // a copy that disagrees gets its own branch, and an unlikely one stays short
        const auto a = qwen4_plan_step(ids, par, p, {7, 8, 9, 10, 11, 12, 13, 14}, 0.95);
        valid(a, "other copy");
        expect(a.ids[1] == 7, "a sure copy leads the drafted tokens");
        const auto b = qwen4_plan_step(ids, par, p, {7, 8, 9, 10, 11, 12, 13, 14}, 0.3);
        valid(b, "weak copy");
        expect(b.copy_rows.size() <= 2 && b.ids[1] == 2, "a weak copy adds few rows");
    }
    {  // rows are dropped when their chance is below what a row costs, and never exceed the cap
        std::vector<uint32_t> many{1};
        std::vector<int32_t> mp{-1};
        std::vector<double> sure{1.0}, poor{1.0};
        for (int i = 1; i < 16; ++i) { many.push_back(uint32_t(100 + i)); mp.push_back(i - 1); sure.push_back(sure.back() * 0.99); poor.push_back(i == 1 ? 0.9 : 0.01); }
        expect(qwen4_plan_step(many, mp, lp(sure), {}, 0.0).ids.size() == 16, "sure rows are all verified");
        expect(qwen4_plan_step(many, mp, lp(poor), {}, 0.0).ids.size() == 2, "poor rows are not");
        expect(qwen4_plan_step(many, mp, lp(sure), {200, 201, 202}, 0.9, 6).ids.size() <= 6, "row cap");
    }
    {
        CopyOdds odds;
        const double before = odds.chance(4), other = odds.chance(40);
        for (int i = 0; i < 40; ++i) odds.record(4, 0, true);
        expect(odds.chance(4) < 0.5 * before && odds.chance(40) == other, "misses lower the chance of their own length only");
        for (int i = 0; i < 400; ++i) odds.record(4, 10, false);
        expect(odds.chance(4) > 0.9 && odds.chance(4) <= 1.0, "hits raise it again");
    }
    bool threw = false;
    try { qwen4_plan_step({1, 2}, {-1, 1}, {0.f, 0.f}, {}, 0.0); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "a parent must precede its row");
    std::printf(failures ? "QWEN4_DRAFT_PLAN_FAIL\n" : "QWEN4_DRAFT_PLAN_PASS\n");
    return failures ? 1 : 0;
}
