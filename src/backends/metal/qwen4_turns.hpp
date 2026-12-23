#pragma once
// Turn reuse rules of the Qwen4 Metal engine (pure functions, no GPU; the kept state itself is in qwen4_turn_store.hpp).
// As in turn_reuse.hpp, a prefill's chunks are a property of the prompt's prefix, so a resumed turn runs the chunks a cold
// read runs. An agent's history is many short messages, and a forward per message would slow its first read, so here a
// message start is a chunk boundary only kQwen4Segment rows or more past the boundary before it. The next turn then reads
// fewer than kQwen4Segment old rows again.
#include "turn_reuse.hpp"

namespace tqllm::mlx_backend {
constexpr uint32_t kQwen4Segment = 512;
constexpr size_t kQwen4Points = 4;        // kept positions of one conversation
constexpr uint32_t kQwen4ForkRows = 4096;  // a request that would drop this many kept rows of a conversation leaves it alone

// chunk boundaries at message starts, ascending; whether one is a boundary depends only on the tokens up to it
template <class P> inline std::vector<uint32_t> qwen4_turn_starts(const P& prompt, uint32_t im_start) {
    std::vector<uint32_t> out;
    uint32_t last = 0;
    for (const uint32_t s : message_starts(prompt, im_start))
        if (s - last >= kQwen4Segment) out.push_back(last = s);
    return out;
}
// the positions worth keeping: the first (the system message and tools, which an edited or a new conversation still
// shares) and the newest ones
inline std::vector<uint32_t> qwen4_kept_positions(std::vector<uint32_t> at) {
    if (at.size() > kQwen4Points) at.erase(at.begin() + 1, at.end() - (kQwen4Points - 1));
    return at;
}
// index of the deepest kept position a prompt can resume at, -1: none. `held` tokens are kept with the positions, the
// first `common` of them begin the prompt; a position also needs its start token and, when kept, the role after it.
inline int qwen4_resume_point(const std::vector<uint32_t>& at, size_t held, size_t common) {
    for (size_t i = at.size(); i-- > 0;)
        if (std::min(size_t(at[i]) + 2, held) <= common && size_t(at[i]) < common) return int(i);
    return -1;
}
// whether the drafter needs the features of the prompt chunk [begin, end): its window before any position in `targets`
inline bool qwen4_draft_features(uint32_t begin, uint32_t end, uint32_t window, const std::vector<uint32_t>& targets) {
    return std::any_of(targets.begin(), targets.end(), [&](uint32_t t) { return begin < t && uint64_t(end) + window > t; });
}
}  // namespace tqllm::mlx_backend
