#pragma once
// Ends an answer that repeats itself: a model can pin on one token or write the same block over and over until max_tokens,
// which looks like a hang from outside. Such a request ends as "length", and the log says why. --repeat-limit 0: off.
#include "startup_effort.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

namespace tqserve {

inline uint32_t repeat_limit() { return serve_options().repeat_limit; }

// device free memory in MB for the log (tqserve installs a CUDA probe; unset in host-only builds)
inline std::function<size_t()> & free_mb_probe() {
    static std::function<size_t()> f;
    return f;
}

// What the generated ids repeat at their end: one token `limit` times in a row, or a block of up to kBlock tokens that fills
// the last kBlockRun tokens and is there at least four times. Rows of a table or of code that differ in a number or a name
// are no repeat. `blocks` false (ignore_eos: a fixed number of tokens was asked for): one token only.
class RepeatFinder {
public:
    static constexpr uint32_t kBlock = 1024, kBlockRun = 2048;

    struct Found { uint32_t period = 0, tokens = 0; explicit operator bool() const { return period != 0; } };

    explicit RepeatFinder(bool blocks = true) : blocks_(blocks) {}

    Found next(const std::vector<uint32_t> & ids, size_t i, uint32_t limit) {
        const size_t longest = std::min<size_t>(i, blocks_ ? kBlock : 1u);
        Found found;
        for (size_t p = 1; p <= longest; ++p) {
            same_[p] = ids[i] == ids[i - p] ? same_[p] + 1u : 0u;
            const uint32_t least = p == 1 ? limit : std::max<uint32_t>(kBlockRun, 4u * uint32_t(p));
            if (!found && same_[p] + p >= least) found = {uint32_t(p), same_[p] + uint32_t(p)};
        }
        if (i == 0 && limit == 1) found = {1u, 1u};
        return found;
    }

private:
    std::array<uint32_t, kBlock + 1> same_{};  // for each distance: how many tokens in a row equal the one so far back
    bool blocks_;
};

// The same rule over a whole answer (was it the guard that ended it?).
inline bool repeats_itself(const std::vector<uint32_t> & ids, uint32_t limit) {
    if (!limit || ids.size() < std::min(limit, RepeatFinder::kBlockRun)) return false;
    RepeatFinder finder;
    for (size_t i = 0; i < ids.size(); ++i) if (finder.next(ids, i, limit)) return true;
    return false;
}

struct RepeatGuard {
    explicit RepeatGuard(bool blocks = true) : finder(blocks) {}
    RepeatFinder finder;
    size_t seen = 0;
    bool check(const std::vector<uint32_t> & ids) {  // ids: the generated ids so far, growing between calls
        const uint32_t limit = repeat_limit();
        if (!limit) return false;
        for (; seen < ids.size(); ++seen) {
            const auto found = finder.next(ids, seen, limit);
            if (!found) continue;
            std::fprintf(stderr, "tqserve: repeat guard: the last %u tokens repeat the same %u after %zu generated; the answer ends here (--repeat-limit 0: off)",
                         found.tokens, found.period, ids.size());
            if (const auto & probe = free_mb_probe()) std::fprintf(stderr, " (device free %zu MB)", probe());
            std::fputc('\n', stderr);
            return true;
        }
        return false;
    }
};

}  // namespace tqserve
