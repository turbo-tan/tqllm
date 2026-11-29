#pragma once
// GLM-5.3-Flash greedy speculative decode with a DFlash2 drafter: the pieces that decide which tokens a step keeps, as
// pure functions (tests/glm5next_spec.cpp). A step verifies the block [last token, drafts 1 .. L]; verify row j holds
// the target's argmax after block token j. Drafts are kept while they equal the row before them, so the kept tokens are
// exactly what L + 1 single greedy steps would emit.
#include <cstdint>
#include <vector>

namespace tqllm {

// drafts kept: the longest prefix with block[j + 1] == verified[j]
inline int glm_spec_kept(const uint32_t * block, const uint32_t * verified, int drafts) {
    int k = 0;
    while (k < drafts && block[k + 1] == verified[k]) ++k;
    return k;
}

// The block tokens 0 .. kept go to the output, stopping after an end-of-generation id (unless ignore_eos) or at
// `count` tokens. Returns how many block tokens were appended (the rows the state keeps); `done` is set when the
// request ends here.
inline int glm_spec_append(std::vector<uint32_t> & out, const uint32_t * block, int kept, uint32_t count,
                           const std::vector<uint32_t> & eog, bool ignore_eos, bool & done) {
    int rows = 0;
    for (int j = 0; j <= kept && !done; ++j) {
        out.push_back(block[j]);
        ++rows;
        bool end = false;
        for (uint32_t e : eog) end = end || block[j] == e;
        if ((end && !ignore_eos) || out.size() >= count) done = true;
    }
    return rows;
}

// --np batched step with the drafter: drafts per slot so that every slot's block fits the verify rows (rows: the
// widest exact matvec, n slots); 0 when a slot cannot have one draft (plain rows only)
inline int glm_spec_share(int rows, int n) { return n > 0 && rows / n >= 2 ? rows / n - 1 : 0; }

}  // namespace tqllm
