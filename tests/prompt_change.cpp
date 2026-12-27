// prompt_change.hpp: where a new prompt first differs from the slot's previous one, and when that is worth a log line
#include "core/prompt_change.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0;
static void check(bool ok, const char * what) { if (!ok) { ++failures; std::printf("FAIL: %s\n", what); } }

int main() {
    using tqllm::prompt_common; using tqllm::prompt_change_worth_noting;
    using tqllm::turn_fast_hint_worth_noting; using tqllm::turn_fast_hint; using tqllm::note_prompt_change;
    const std::vector<int> a = {1, 2, 3, 4, 5}, b = {1, 2, 9, 4, 5, 6}, c = {1, 2, 3, 4, 5, 6, 7};
    check(prompt_common(a, b) == 2, "first difference at position 2");
    check(prompt_common(a, c) == 5 && prompt_common(c, a) == 5, "a prefix: the shorter length");
    check(prompt_common(std::vector<int>{}, a) == 0, "no previous prompt");
    // RM384 on #112: 13491 of 157225 reused after a 168846-token turn: noted without a debug key
    check(prompt_change_worth_noting(168846, 13491, false), "most of a long previous prompt not reused: noted");
    check(!prompt_change_worth_noting(163075, 158973, false), "an ordinary next turn: not noted");
    check(!prompt_change_worth_noting(5000, 10, false), "a short previous prompt: not noted");
    check(prompt_change_worth_noting(163075, 158973, true), "TQLLM_DEBUG=reuse: always noted");
    // #592: --turn-chunks fast hint thresholds and wording
    check(turn_fast_hint_worth_noting(true, 4, 8192), "#592: exact mode with >=4 splits and >=8192 unread tokens triggers hint");
    check(!turn_fast_hint_worth_noting(false, 64, 87700), "#592: fast mode suppresses hint");
    check(!turn_fast_hint_worth_noting(true, 3, 87700), "#592: fewer than 4 unread splits suppresses hint");
    check(!turn_fast_hint_worth_noting(true, 64, 8191), "#592: fewer than 8192 unread tokens suppresses hint");
    const char * hint = turn_fast_hint(true, 64, 87700);
    check(std::strstr(hint, "--turn-chunks fast") != nullptr && std::strstr(hint, "--turn-chunks exact") != nullptr,
          "#592: turn_fast_hint mentions both --turn-chunks exact and --turn-chunks fast");
    check(std::strcmp(turn_fast_hint(false, 64, 87700), "") == 0 && std::strcmp(turn_fast_hint(true, 3, 87700), "") == 0,
          "#592: turn_fast_hint returns empty string when not worth noting");
    // note_prompt_change returns whether it printed (so prefill summary does not duplicate the hint)
    check(!note_prompt_change(std::vector<int>{}, a, 0, false, hint), "#592: empty prev -> returns false");
    check(!note_prompt_change(a, b, 2, false, hint), "#592: short prev with asked=false -> returns false");
    check(note_prompt_change(a, b, 2, true, hint), "#592: asked=true with extra -> returns true");
    check(note_prompt_change(a, b, 2, true), "#592: default extra=nullptr remains compatible -> returns true");
    std::printf("prompt change: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
