#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tqllm {

// Single-slot multi-turn state reuse for Inkling2Engine:
// - exact mode (turn_fast == false): snapshots at the start of the final aligned chunk from 0 so resuming prefills
//   aligned chunks and matches a fresh prefill from 0 bitwise.
// - fast mode (turn_fast == true): snapshots the end-of-turn state after generation so the next turn prefills only
//   the newly appended delta tokens.
struct Inkling2TurnReuse {
    std::vector<uint32_t> ctx;
    std::vector<uint32_t> keep;
    size_t reused = 0;

    void clear() {
        ctx.clear();
        keep.clear();
        reused = 0;
    }

    uint32_t prefix_reuse(const std::vector<uint32_t> & prompt) const {
        if (keep.empty() || prompt.size() <= keep.size()) return 0;
        return std::equal(keep.begin(), keep.end(), prompt.begin()) ? uint32_t(keep.size()) : 0;
    }

    template <class Model>
    size_t begin_prefill(Model & m, const std::vector<uint32_t> & prompt) {
        size_t done = 0;
        if (!keep.empty() && prompt.size() > keep.size() &&
            std::equal(keep.begin(), keep.end(), prompt.begin()) && m.restore()) {
            done = keep.size();
        }
        if (!done) {
            m.reset();
            keep.clear();
        }
        reused = done;
        return done;
    }

    template <class Model>
    void maybe_snapshot_before_chunk(Model & m, const std::vector<uint32_t> & prompt,
                                     size_t offset, size_t done, size_t chunk, bool turn_fast) {
        if (turn_fast) return;
        if (offset + chunk >= prompt.size() && offset > 0) {
            if (offset == done && keep.size() == done) return;
            keep.clear();
            try {
                m.snapshot();
                keep.assign(prompt.begin(), prompt.begin() + std::ptrdiff_t(offset));
            } catch (...) {
                keep.clear();
            }
        }
    }

    template <class Model>
    void finish_turn(Model & m, const std::vector<uint32_t> & out, uint32_t eos, bool ignore_eos,
                     uint32_t context, bool turn_fast) {
        if (!turn_fast) return;
        if (!out.empty() && (out.back() != eos || ignore_eos) &&
            size_t(m.length()) + 1 < size_t(context) && size_t(m.length()) == ctx.size()) {
            try {
                m.forward_greedy(int(out.back()));
                ctx.push_back(out.back());
            } catch (...) {
                keep.clear();
                return;
            }
        }
        keep.clear();
        try {
            m.snapshot();
            keep = ctx;
        } catch (...) {
            keep.clear();
        }
    }
};

}  // namespace tqllm
