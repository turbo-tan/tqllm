#pragma once
// Prompt cache: where a request's prompt first differs from the slot's previous prompt. A client that rewrites a block near
// the top of its prompt (an agent's system prompt, memory or task list) makes the cache read everything after that block
// again; the log line says where, so the user can see which part of the prompt moved (#112, 11-28).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace tqllm {

// tokens the two prompts share from the start
template <class A, class B> inline size_t prompt_common(const A & prev, const B & now) {
    const size_t n = std::min(prev.size(), now.size());
    size_t i = 0;
    while (i < n && uint64_t(prev[i]) == uint64_t(now[i])) ++i;
    return i;
}
// a long previous prompt (8K+) mostly not reused, or TQLLM_DEBUG=reuse
inline bool prompt_change_worth_noting(size_t prev_len, size_t common, bool asked) {
    return asked || (prev_len >= 8192 && common * 2 < prev_len);
}
// --turn-chunks exact restarts prefill chunks at every message start, so a cold multi-message read splits across
// messages; note --turn-chunks fast when many messages are being read cold.
inline bool turn_fast_hint_worth_noting(bool turn_exact, size_t unread_splits, size_t unread_tokens) {
    return turn_exact && unread_splits >= 4 && unread_tokens >= 8192;
}
inline const char * turn_fast_hint(bool turn_exact, size_t unread_splits, size_t unread_tokens) {
    return turn_fast_hint_worth_noting(turn_exact, unread_splits, unread_tokens)
        ? "; cold multi-message reads split at every message under --turn-chunks exact (--turn-chunks fast reads in plain chunks)"
        : "";
}
// one log line: where the prompts part, a few token ids on each side; returns true when printed
template <class A, class B> inline bool note_prompt_change(const A & prev, const B & now, size_t reused, bool asked, const char * extra = nullptr) {
    const size_t d = prompt_common(prev, now);
    if (prev.empty() || !prompt_change_worth_noting(prev.size(), d, asked)) return false;
    auto ids = [d](const auto & v) {
        static char buf[4][96]; static int k = 0; char * s = buf[k++ & 3]; int o = 0;
        for (size_t i = d; i < std::min(v.size(), d + 6) && o < 80; ++i) o += std::snprintf(s + o, size_t(96 - o), "%s%llu", i > d ? " " : "", (unsigned long long) v[i]);
        if (o == 0) std::snprintf(s, 96, "(end)");
        return s;
    };
    std::fprintf(stderr, "tqllm: prompt cache: this prompt differs from the previous one (%zu tokens) at token %zu of %zu: "
                 "previous [%s], now [%s]; %zu reused. A block changed there (often an agent's system prompt or memory); "
                 "content that changes during a session keeps the cache when it sits at the end of the prompt%s\n",
                 prev.size(), d, now.size(), ids(prev), ids(now), reused, extra ? extra : "");
    return true;
}

}  // namespace tqllm
