// prompt_change.hpp: where a new prompt first differs from the slot's previous one, and when that is worth a log line
#include "core/prompt_change.hpp"
#include <cstdio>
#include <vector>

static int failures = 0;
static void check(bool ok, const char * what) { if (!ok) { ++failures; std::printf("FAIL: %s\n", what); } }

int main() {
    using tqllm::prompt_common; using tqllm::prompt_change_worth_noting;
    const std::vector<int> a = {1, 2, 3, 4, 5}, b = {1, 2, 9, 4, 5, 6}, c = {1, 2, 3, 4, 5, 6, 7};
    check(prompt_common(a, b) == 2, "first difference at position 2");
    check(prompt_common(a, c) == 5 && prompt_common(c, a) == 5, "a prefix: the shorter length");
    check(prompt_common(std::vector<int>{}, a) == 0, "no previous prompt");
    // RM384 on #112: 13491 of 157225 reused after a 168846-token turn: noted without a debug key
    check(prompt_change_worth_noting(168846, 13491, false), "most of a long previous prompt not reused: noted");
    check(!prompt_change_worth_noting(163075, 158973, false), "an ordinary next turn: not noted");
    check(!prompt_change_worth_noting(5000, 10, false), "a short previous prompt: not noted");
    check(prompt_change_worth_noting(163075, 158973, true), "TQLLM_DEBUG=reuse: always noted");
    std::printf("prompt change: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
