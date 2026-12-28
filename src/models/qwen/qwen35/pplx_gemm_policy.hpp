#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tqllm {

struct PplxBf16AlgoCandidate {
    int splitk = 1;
    uint32_t reduction_scheme = 0;
    size_t workspace_bytes = 0;
};

// Rejects split-K (< 0 or > 1) and non-default reduction schemes whose cross-chunk reduction order can vary with row count.
inline bool pplx_bf16_algo_row_invariant(int splitk, uint32_t red_scheme, size_t ws_bytes, size_t max_ws_bytes) {
    return splitk >= 0 && splitk <= 1 && red_scheme == 0u && ws_bytes <= max_ws_bytes;
}

// Canonical fixed probe row counts, independent of the caller's batch size so batch-first and single-first
// execution always select the exact same cuBLASLt algorithm for a given (out, in).
inline std::array<int, 2> pplx_bf16_probe_rows() {
    return {1024, 4096};
}

// Canonical row counts covering small, medium, and max-pass sizes that a selected algorithm must pass checks on.
// Calls with rows > pass_tokens (e.g. a single oversized input) fall back safely to cublasGemmEx if rejected at runtime.
inline std::vector<int> pplx_bf16_check_rows(int pass_tokens) {
    return {1, 8, 24, 128, 1024, 4096, std::max(4096, pass_tokens)};
}

// Returns the index of the first row-invariant candidate accepted by check_fn(idx, check_row) for every row
// count in pplx_bf16_check_rows(pass_tokens), or -1 if none qualify.
template <class CheckFn>
inline int pplx_bf16_select_algo(const std::vector<PplxBf16AlgoCandidate> & candidates,
                                 size_t max_ws,
                                 int pass_tokens,
                                 CheckFn && check_fn) {
    const auto check_rows = pplx_bf16_check_rows(pass_tokens);
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto & c = candidates[i];
        if (!pplx_bf16_algo_row_invariant(c.splitk, c.reduction_scheme, c.workspace_bytes, max_ws)) continue;
        bool ok = true;
        for (int cr : check_rows) {
            if (!check_fn(i, cr)) {
                ok = false;
                break;
            }
        }
        if (ok) return static_cast<int>(i);
    }
    return -1;
}

}  // namespace tqllm
