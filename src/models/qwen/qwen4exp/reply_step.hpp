#pragma once
// The accepted rows of one Qwen4 / Flash-Next verify block, over the shared step (spec_runner.hpp). No CUDA (test: decode-rules).
#include "spec_runner.hpp"
#include <cstdint>
#include <vector>

namespace tqllm::flashnext {
// The reply holds the anchor and ends with its end-of-sequence token. The state never runs past the reply: a next turn could
// not reuse it. Drafts may run past max_tokens, the path is cut there.
struct ReplyRule : tqllm::spec::SpecRule { static constexpr bool eos_in_output = true; };

// Adds the block's accepted tokens to out (at most `limit` in all) and returns the path to commit. v: the model's token after
// each row. At least the anchor's row is kept, also when out is full already (a cancelled request's last step).
template <class IsEos>
tqllm::spec::SpecWalk<int> keep_rows(std::vector<int> & out, int limit, const tqllm::spec::SpecBlock<int> & block,
                                     const std::vector<int> & v, IsEos is_eos) {
    struct Rows {
        const std::vector<int> & v;
        IsEos & is_eos;
        bool ends(int t) const { return is_eos(t); }
        int target(const tqllm::spec::SpecBlock<int> &, int row, int) const { return v[size_t(row)]; }
        void emitted(const int *, size_t) {}
    } rows{v, is_eos};
    using Runner = tqllm::spec::SpecRunner<ReplyRule, int>;
    int pending = block.tok[0];
    uint32_t pos = 0;
    tqllm::spec::SpecCounters n;
    typename Runner::Seq s{out, pending, pos, size_t(limit > 0 ? limit : 0), SIZE_MAX};
    typename Runner::Walk w;
    Runner::walk(s, block, rows, w);
    Runner::settle(s, block, w, rows, n);
    return w;
}
}  // namespace tqllm::flashnext
