#pragma once
// CUDA-free rules that keep a NemoChonk decode step and a verify step on the same arithmetic (see qwen4exp/decode_rules.hpp).
namespace tqllm {

inline constexpr int kNemoChonkMqaSplitTokens = 8;  // rows of a decode / verify step (n above this is a prompt block)
inline constexpr int kNemoChonkMqaSplits = 16;      // partial sums per (row, head) in such a step

// Partial sums the DSA attention of a block of `n` rows is cut into; 0 = one sum per row.
// FP32 sums cut in different places round differently, so the count must not depend on n or on the position: a row
// then gets the same bits alone and inside a verify block. Splits past the last key are empty and add nothing.
inline constexpr int nemochonk_mqa_splits(int n, int n_head, int head_dim, bool has_split_scratch) noexcept {
    const bool split = has_split_scratch && n >= 1 && n <= kNemoChonkMqaSplitTokens && n_head > 0 &&
                       (n_head % 16) == 0 && head_dim == 256;
    return split ? kNemoChonkMqaSplits : 0;
}

}  // namespace tqllm
