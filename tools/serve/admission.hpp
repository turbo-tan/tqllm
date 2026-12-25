#pragma once
// Admission when memory runs short (owner 11-06: "when memory is not enough it should queue instead of stop").
// A request whose prefill fails with "out of memory" while other requests are running goes back to the front of the queue
// and waits until one of them finishes; only a request that cannot run with nothing else running is an error.
#include <cstring>
#include <string>

namespace tqserve {
enum class OnOom { Requeue, Fail };
// "prefill plan: N MB needed, M MB free after releasing K banks" (src/experts/expert_bank_plan.hpp) is the same shortage,
// found before the allocation: --np 2, a 75K chat prompt beside a slot decoding another conversation got HTTP 500 and
// the client's retries hit it again; queued, it runs once that slot finishes and its K/V can move to host.
inline bool is_out_of_memory(const char * what) {
    return what && (std::strstr(what, "out of memory") != nullptr ||
                    (std::strstr(what, "prefill plan: ") != nullptr && std::strstr(what, " MB needed, ") != nullptr));
}
inline OnOom on_prefill_error(const char * what, int others_running) {
    return is_out_of_memory(what) && others_running > 0 ? OnOom::Requeue : OnOom::Fail;
}
// after a requeue, admission resumes once `finished` passes the count recorded at the requeue
inline bool admission_open(unsigned long long finished, unsigned long long wait_until) { return finished >= wait_until; }
// Shared prefixes: before a request's prefill, the slot whose kept state covers at least kShareGain more of its prompt
// than its own slot (or the park) lends a copy to the park, so requests that arrive together with one long system
// prompt read it once (GB10 27B, 8 x 32K shared prefix: TTFT 154 s vs TensorFold 13.5 s; each read the 32K again).
// reuse[o]: prompt tokens slot o would reuse; own: the request's slot (park included). -1: nothing worth sharing.
constexpr unsigned kShareGain = 4096;
template <class Reuse>
inline int share_source(int slots, int own_slot, unsigned own, Reuse reuse) {
    int from = -1; unsigned best = own;
    for (int o = 0; o < slots; ++o) {
        if (o == own_slot) continue;
        const unsigned r = reuse(o);
        if (r >= best + kShareGain) { best = r; from = o; }
    }
    return from;
}
// The prompt tokens a request reuses in its slot, after another slot lent it a longer kept prefix (lend(from) says whether
// it did). Asked again only then: each answer compares the whole prompt. With fewer than kShareGain tokens left to read (a
// normal next turn) no other slot can hold that much more, so none is asked.
template <class Reuse, class Lend>
inline unsigned reuse_after_share(int slots, int own_slot, size_t prompt_tokens, Reuse reuse, Lend lend) {
    const unsigned own = reuse(own_slot);
    if (prompt_tokens <= kShareGain || own > prompt_tokens - kShareGain) return own;
    const int from = share_source(slots, own_slot, own, reuse);
    return from >= 0 && lend(from) ? reuse(own_slot) : own;
}
}  // namespace tqserve
