// GLM-5.3-Flash speculative step (src/models/glm/glm5next/glm5next_spec.hpp): drafts kept = the prefix the verify
// rows agree with; the output takes block tokens 0 .. kept and stops at an end-of-generation id or at max tokens.
#include "glm5next_spec.hpp"

#include <cstdio>

int main() {
    bool ok = true;
    auto check = [&](bool c, const char * what) { if (!c) { std::printf("FAIL: %s\n", what); ok = false; } };
    using tqllm::glm_spec_append;
    using tqllm::glm_spec_kept;
    {
        const uint32_t blk[] = {10, 11, 12, 13}, v[] = {11, 12, 99, 7};
        check(glm_spec_kept(blk, v, 3) == 2, "two drafts agree, the third differs");
        check(glm_spec_kept(blk, v, 1) == 1, "only the drafts asked for are compared");
        check(glm_spec_kept(blk, v, 0) == 0, "a plain step keeps no drafts");
        const uint32_t w[] = {5, 12, 13, 1};
        check(glm_spec_kept(blk, w, 3) == 0, "a first draft that differs keeps nothing, even if later ones match");
        const uint32_t all[] = {11, 12, 13, 14};
        check(glm_spec_kept(blk, all, 3) == 3, "every draft kept");
    }
    {
        const std::vector<uint32_t> eog{2, 3};
        const uint32_t blk[] = {10, 11, 12, 13};
        std::vector<uint32_t> out;
        bool done = false;
        check(glm_spec_append(out, blk, 2, 100, eog, false, done) == 3 && !done, "kept 2: three block tokens");
        check(out == std::vector<uint32_t>({10, 11, 12}), "the anchor and the kept drafts, in order");
        const uint32_t e[] = {20, 3, 21, 22};
        out.clear(); done = false;
        check(glm_spec_append(out, e, 3, 100, eog, false, done) == 2 && done, "stops after an end-of-generation id");
        check(out == std::vector<uint32_t>({20, 3}), "the id itself is handed back, nothing after it");
        out.clear(); done = false;
        check(glm_spec_append(out, e, 3, 100, eog, true, done) == 4 && !done, "ignore_eos keeps going");
        out.assign(98, 0); done = false;
        check(glm_spec_append(out, blk, 3, 100, eog, false, done) == 2 && done && out.size() == 100, "max tokens cut the block");
        out.clear(); done = false;
        check(glm_spec_append(out, blk, 0, 100, eog, false, done) == 1 && out.size() == 1, "a plain step appends its one token");
    }
    {   // --np batched step: drafts per slot within 8 verify rows
        using tqllm::glm_spec_share;
        check(glm_spec_share(8, 1) == 7 && glm_spec_share(8, 2) == 3, "one slot 7 drafts, two slots 3 each (4 rows a slot)");
        check(glm_spec_share(8, 3) == 1 && glm_spec_share(8, 4) == 1, "three or four slots: one draft each");
        check(glm_spec_share(8, 5) == 0 && glm_spec_share(8, 8) == 0, "five or more: plain rows only (no room for a draft)");
        check(glm_spec_share(8, 0) == 0, "no slots");
    }
    std::printf(ok ? "glm5next-spec: PASS\n" : "glm5next-spec: FAIL\n");
    return ok ? 0 : 1;
}
