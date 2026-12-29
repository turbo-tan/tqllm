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

// Output position index for a verify row's Gumbel draw: tree rows at the same depth draw at the same output position
// (pos0 + depths[row]), never by flat row index (which gave sibling drafts different noise).
inline uint32_t pick_draw_index(int64_t pos0, const int * depths, int row) noexcept {
    return uint32_t(pos0 + (depths ? depths[row] : row));
}

// Ancestor token path for tree row `row` (anchor first, ending at block[row]), excluding sibling branches so presence
// penalties only count tokens actually emitted before `row`.
inline void tree_ancestor_path(const int * block, const int * parents, int row, std::vector<int> & path) {
    path.clear();
    for (int a = row; a >= 0; a = a ? parents[a] : -1) path.insert(path.begin(), block[a]);
}

// Full-step CUDA graph warm-up tag: includes sampled_head (bit 11) and host_kv (bit 12) so sampled head_matvec_into
// and QsaGather transitions warm before capture.
inline int full_step_warm_tag(int n, bool sparse, int emb_tag, bool tree_mode, bool greedy_head, bool sampled_head,
                              int loop_tag, bool spec, bool host_kv = false) noexcept {
    return (n > 1 ? 2 : 1) | ((sparse ? 1 : 0) << 2) | (emb_tag << 3) | ((tree_mode ? 1 : 0) << 5) |
           ((greedy_head ? 1 : 0) << 6) | ((loop_tag & 7) << 7) | ((spec ? 1 : 0) << 10) |
           ((sampled_head ? 1 : 0) << 11) | ((host_kv ? 1 : 0) << 12);
}

// GPU top-K budget for the in-graph sampled LM head (0 = fall back to packed filter / host top-K).
// Computed in int64_t so top_k == INT_MAX with presence > 0 cannot overflow signed int.
inline int sample_head_topk_budget(float sample_temp, int top_k, float presence, int lastn, int max_gpu_k) noexcept {
    if (!(sample_temp > 0.f) || top_k <= 0 || max_gpu_k <= 0) return 0;
    if (presence > 0.f && lastn <= 0) return 0;
    const int64_t need = int64_t(top_k) + (presence > 0.f ? int64_t(lastn) : 0);
    return need <= int64_t(max_gpu_k) ? int(need) : 0;
}
}  // namespace tqllm::flashnext
