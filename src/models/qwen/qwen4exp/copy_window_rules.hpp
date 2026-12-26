#pragma once
// How many copied tokens a decode step checks (included by decode_rules.hpp; no CUDA).
#include <algorithm>

namespace tqllm::flashnext {
// Copy windows (one sequence, MTP): a copy continuation longer than the MTP's window verifies 8 or 16 rows (two more graph
// sizes, not one per length; Strata's lookup windows are the same sizes) while this request's copies keep being taken whole; otherwise
// the MTP's window. A copy-heavy answer (code repeating its names, a summary quoting its document) then takes up to 16
// tokens a step; a missed wide window costs ~2x a step, so one miss halves the rate and three whole takes restore it.
constexpr int kCopyWideMid = 7, kCopyWideMax = 15;
constexpr float kCopyWideRate = 0.9f;
// --exact on allows up to 8 verify rows (kCopyWideMid = 7 drafts): 8-row verifies are exact-text-identical to 2..5 rows.
inline int copy_window(int copy_len, int drafts, float copy_rate, bool exact) {
    if (copy_len <= drafts || copy_rate < kCopyWideRate) return std::min(copy_len, drafts);
    if (!exact && copy_len >= kCopyWideMax) return std::max(drafts, kCopyWideMax);
    return std::max(drafts, copy_len >= kCopyWideMid ? kCopyWideMid : drafts);
}
// Drafts of one copy chain in place of the DFlash2 tree (0: the tree stays): the text's last match_min tokens (TQFN_COPY_MIN) must
// stand before the continuation, and it must be as long. The step keeps the --exact on width of 8 rows.
inline int copy_max_drafts(bool exact) { return exact ? kCopyWideMid : kCopyWideMax; }
inline int copy_over_tree(int match_len, int copy_len, int match_min, bool exact) {
    return match_min > 0 && match_len >= match_min && copy_len >= match_min ? std::min(copy_len, copy_max_drafts(exact)) : 0;
}
// The same for the drafter's chain (--split layer, TQFN_DFL_TREE=0) of `drafted` tokens: a copy only when it is longer.
inline int copy_over_chain(int match_len, int copy_len, int match_min, int drafted, bool exact) {
    const int take = copy_over_tree(match_len, copy_len, match_min, exact);
    return take > drafted ? take : 0;
}
// The drafter's chain itself: with --exact on no more than that step width either (its block has 15 drafts)
inline int chain_drafts(int want, bool exact) { return std::min(want, copy_max_drafts(exact)); }
// the copy rate: per copy step, half the old rate plus half the share of its drafts kept (1 at a request's start)
inline float copy_rate_after(float rate, int offered, int kept) {
    return offered > 0 ? 0.5f * rate + 0.5f * float(kept) / float(offered) : rate;
}
}  // namespace tqllm::flashnext
