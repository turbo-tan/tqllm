#pragma once
// The accepted rows of one Qwen4 / Flash-Next verify block, over the shared step (spec_runner.hpp). No CUDA (test: decode-rules).
#include "spec_runner.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace tqllm::flashnext {
inline constexpr size_t kLoopBreakWindow = 16384;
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
// Disabled when loop_break > 0 so the loop guard sees all candidates (including with top_k == 1).
inline int sample_head_topk_budget(float sample_temp, int top_k, float presence, int lastn, int max_gpu_k,
                                   int loop_break = 0) noexcept {
    if (!(sample_temp > 0.f) || top_k <= 0 || max_gpu_k <= 0 || loop_break > 0) return 0;
    if (presence > 0.f && lastn <= 0) return 0;
    const int64_t need = int64_t(top_k) + (presence > 0.f ? int64_t(lastn) : 0);
    return need <= int64_t(max_gpu_k) ? int(need) : 0;
}

// Verbatim cycle guard (TQFN_LOOP_BREAK=M): fills `banned` with the sorted, deduplicated token IDs that would start a
// fourth back-to-back copy of a block of p >= M tokens. Reads the combined tail of `out` ++ `drafts` trimmed to
// `max_window` (zero-copy view) so plain and drafted steps inspect the exact same window. Stops the reversed Z-function
// at L / 3 because every queried period p and short-period offset q is <= L / 3.
inline void loop_break_banned(const int * out, size_t out_n, const int * drafts, size_t draft_n,
                              int loop_break, std::vector<int> & z, std::vector<int> & banned,
                              size_t max_window = kLoopBreakWindow) {
    banned.clear();
    if (loop_break <= 0) return;
    const size_t keep = std::min(max_window, size_t(INT_MAX));
    const size_t keep_drafts = std::min(draft_n, keep);
    const size_t keep_out = std::min(out_n, keep - keep_drafts);
    const size_t L = keep_drafts + keep_out;
    if ((keep_out && !out) || (keep_drafts && !drafts)) return;
    const size_t max_p = L / 3;
    if (size_t(loop_break) > max_p) return;
    auto at = [&](size_t j) noexcept {
        return j < keep_drafts ? drafts[draft_n - 1 - j] : out[out_n - 1 - (j - keep_drafts)];
    };
    z.assign(max_p + 1, 0);
    for (size_t j = 1, l = 0, r = 0; j <= max_p; ++j) {
        size_t zj = j < r ? std::min(r - j, size_t(z[j - l])) : 0;
        while (j + zj < L && at(zj) == at(j + zj)) ++zj;
        z[j] = int(zj);
        if (j + zj > r) { l = j; r = j + zj; }
    }
    for (size_t p = size_t(loop_break); p <= max_p; ++p) {
        if (size_t(z[p]) < 2 * p) continue;
        bool short_run = false;  // a run with a period under M (a long row of zeros, a ---- rule): not a loop
        for (size_t q = 1; q < size_t(loop_break) && !short_run; ++q)
            short_run = size_t(z[q]) >= 3 * p - q;
        if (!short_run) banned.push_back(at(p - 1));
    }
    if (banned.size() > 1) {
        std::sort(banned.begin(), banned.end());
        banned.erase(std::unique(banned.begin(), banned.end()), banned.end());
    }
}

struct LoopFilterResult {
    bool dropped = false;        // at least one banned candidate was present in `cand`
    bool needs_rebuild = false;  // `kept` is empty or has non-positive / non-finite mass -> rebuild from full logits
};

// Filters banned token IDs from `cand` without leaving an empty or zero-mass distribution.
// When `needs_rebuild` is true, `cand` is left untouched so a caller with no valid fallback stays clean.
inline LoopFilterResult filter_loop_banned(std::vector<std::pair<float, int>> & cand,
                                           const std::vector<int> & banned) {
    LoopFilterResult res;
    if (banned.empty() || cand.empty()) return res;
    const bool sorted = std::is_sorted(banned.begin(), banned.end());
    auto is_banned = [&](int tok) {
        return sorted ? std::binary_search(banned.begin(), banned.end(), tok)
                      : (std::find(banned.begin(), banned.end(), tok) != banned.end());
    };
    std::vector<std::pair<float, int>> kept;
    kept.reserve(cand.size());
    double total = 0.0;
    for (const auto & c : cand) {
        if (is_banned(c.second)) {
            res.dropped = true;
        } else {
            kept.push_back(c);
            total += double(c.first);
        }
    }
    if (!res.dropped) return res;
    if (kept.empty() || !(total > 0.0) || !std::isfinite(total)) {
        res.needs_rebuild = true;
        return res;
    }
    cand.swap(kept);
    return res;
}

// Rebuilds candidate probabilities from full logits over finite non-banned tokens, subtracting `presence` in logit space
// before finding `mx` so low temperature + presence_penalty cannot underflow the best remaining token to zero.
template <class IsPenalized>
inline bool rebuild_loop_filtered_logits(const float * logits, size_t vocab, float temp, float presence,
                                         const std::vector<int> & banned, IsPenalized is_penalized,
                                         std::vector<std::pair<float, int>> & out, float min_prob = 1e-9f) {
    if (!logits || vocab == 0 || !(temp > 0.f)) return false;
    const bool sorted = std::is_sorted(banned.begin(), banned.end());
    auto is_banned = [&](int tok) {
        return sorted ? std::binary_search(banned.begin(), banned.end(), tok)
                      : (std::find(banned.begin(), banned.end(), tok) != banned.end());
    };
    bool found = false;
    double mx = -std::numeric_limits<double>::infinity();
    for (size_t v = 0; v < vocab; ++v) {
        if (is_banned(int(v))) continue;
        const double adj = double(logits[v]) - (presence > 0.f && is_penalized(int(v)) ? double(presence) : 0.0);
        if (!std::isfinite(adj)) continue;
        if (!found || adj > mx) { mx = adj; found = true; }
    }
    if (!found) return false;
    out.clear();
    const double inv_t = 1.0 / double(temp);
    for (size_t v = 0; v < vocab; ++v) {
        if (is_banned(int(v))) continue;
        const double adj = double(logits[v]) - (presence > 0.f && is_penalized(int(v)) ? double(presence) : 0.0);
        if (!std::isfinite(adj)) continue;
        const float p = float(std::exp((adj - mx) * inv_t));
        if (p > min_prob) out.push_back({p, int(v)});
    }
    return !out.empty();
}
}  // namespace tqllm::flashnext
