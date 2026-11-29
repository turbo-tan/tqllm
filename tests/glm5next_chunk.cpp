// GLM-5.3-Flash prompt chunk choice (src/models/glm/glm5next/glm5next_plan.hpp): the largest pass that fits, 512 otherwise.
#include "glm5next_plan.hpp"

#include <cstdio>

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
    std::printf(ok ? "glm5next-chunk: PASS\n" : "glm5next-chunk: FAIL\n");
    return ok ? 0 : 1;
}
