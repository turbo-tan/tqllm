// GLM-5.3-Flash prompt chunk choice and expert bank env parsing (src/models/glm/glm5next/glm5next_plan.hpp).
#include "glm5next_plan.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

int main() {
    bool ok = true;
    auto check = [&](bool c, const char * what) { if (!c) { std::printf("FAIL: %s\n", what); ok = false; } };
    const size_t MB = size_t(1) << 20, GB = size_t(1) << 30, row = 2 * MB;
    check(tqllm::glm_prompt_chunk(60 * GB, GB, row, 4 * GB) == 4096, "two-box rank (60 GB free): 4096 rows");
    check(tqllm::glm_prompt_chunk(GB + 4 * GB + 4096 * row, GB, row, 4 * GB) == 4096, "exactly fits: 4096");
    check(tqllm::glm_prompt_chunk(GB + 4 * GB + 4096 * row - 1, GB, row, 4 * GB) == 2048, "one byte short: 2048");
    check(tqllm::glm_prompt_chunk(GB + 4 * GB + 1100 * row, GB, row, 4 * GB) == 1024, "1024");
    check(tqllm::glm_prompt_chunk(3 * GB, GB, row, 4 * GB) == 512, "one GB10 beside 117.5 GB (3 GB free): 512, as before");
    check(tqllm::glm_prompt_chunk(0, 0, row, 0) == 512, "nothing known: 512");
    {   // tensor-parallel ranks must agree on slots and per-slot context
        using V = std::vector<std::pair<uint32_t, int32_t>>;
        check(tqllm::glm_tp_mismatch(V{{8192, 4}, {8192, 4}}).empty(), "same --np and context: fine");
        check(!tqllm::glm_tp_mismatch(V{{8192, 4}, {8192, 1}}).empty(), "rank 1 with one slot: refused");
        check(!tqllm::glm_tp_mismatch(V{{8192, 4}, {32768, 4}}).empty(), "rank 1 given the total context: refused");
        check(tqllm::glm_tp_mismatch(V{{4096, 1}}).empty(), "one rank: nothing to compare");
        check(tqllm::glm_tp_mismatch(V{{8192, 4}, {8192, 1}}).find("--np 1") != std::string::npos, "the message names the follower's --np");
    }
    {   // TQLLM_GLM_EXPERT_SLOTS / TQLLM_GLM_EXPERT_BUDGET_MB pure parsing
        auto e = tqllm::parse_glm_expert_bank_env(nullptr, nullptr, 288, 8);
        check(e.slots == 0 && e.budget_mb == 0 && !e.bank_mode, "unset env leaves bank_mode off");

        // Empty / whitespace / non-numeric / zero / negative budget must not enable bank_mode with budget=0.
        for (const char * bad : {"", "   ", "abc", "0", "-10"}) {
            e = tqllm::parse_glm_expert_bank_env(nullptr, bad, 288, 8);
            check(!e.bank_mode && e.budget_mb == 0, "empty/non-positive/invalid budget preserves bank_mode=false");
        }

        e = tqllm::parse_glm_expert_bank_env(nullptr, "4096", 288, 8);
        check(e.bank_mode && e.slots == 0 && e.budget_mb == 4096, "positive budget enables bank_mode");

        e = tqllm::parse_glm_expert_bank_env(nullptr, "2000000000", 288, 8);
        check(e.bank_mode && e.budget_mb == (1LL << 30), "budget_mb clamps at 1 << 30");

        for (const char * bad : {"", "bad", "12x"}) {
            e = tqllm::parse_glm_expert_bank_env(bad, nullptr, 288, 8);
            check(!e.bank_mode && e.slots == 0, "empty/invalid slots preserves default 0");
        }

        auto expect_throw = [&](const char * val, const char * substr, const char * what) {
            bool threw = false;
            try { (void) tqllm::parse_glm_expert_bank_env(val, nullptr, 288, 8); }
            catch (const std::runtime_error & ex) { threw = std::string(ex.what()).find(substr) != std::string::npos; }
            check(threw, what);
        };
        expect_throw("-1", "out of range", "negative slots rejected");
        expect_throw("289", "out of range", "slots > experts rejected");
        expect_throw("3000000000", "out of range", "slots > INT_MAX rejected");
        expect_throw("4", "below expert_used_count", "slots < topk rejected");

        for (const char * empty_budget : {static_cast<const char *>(nullptr), "", "0"}) {
            e = tqllm::parse_glm_expert_bank_env("32", empty_budget, 288, 8);
            check(e.bank_mode && e.slots == 32 && e.budget_mb == 0, "slots-only enables bank_mode with default budget");
        }

        e = tqllm::parse_glm_expert_bank_env("32", "8192", 288, 8);
        check(e.bank_mode && e.slots == 32 && e.budget_mb == 8192, "combined slots and budget");
    }
    std::printf(ok ? "glm5next-chunk: PASS\n" : "glm5next-chunk: FAIL\n");
    return ok ? 0 : 1;
}
