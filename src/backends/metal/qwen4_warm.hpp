#pragma once
// Verify and accept kernels are built per row count, and a planned step (qwen4_draft_plan.hpp) may take any count: build
// them all at start, or the first requests pay for each one in the middle of an answer.
#include "qwen4.hpp"
#include <algorithm>
#include <mlx/mlx.h>
#include <vector>

namespace tqllm::mlx_backend {
// Verifies and accepts from the model's present position (the attention kernels depend on it); the text there is lost.
inline void qwen4_warm_steps(Qwen4& model, int max_rows) {
    namespace mx = mlx::core;
    const auto start = model.checkpoint();
    max_rows = std::min(max_rows, model.context() - model.position());  // --context 4096 is full after the 4,096-row warm-up
    for (int n = 2; n <= max_rows; ++n) {
        std::vector<int32_t> parents{-1, 0}, straight{0}, branch{0};  // row 1 is a leaf, rows 2.. a chain from the anchor
        for (int r = 2; r < n; ++r) { parents.push_back(r == 2 ? 0 : r - 1); branch.push_back(r); }
        for (int r = 1; r < n; ++r) straight.push_back(r);
        std::vector<int32_t> line(size_t(n), -1);
        for (int r = 1; r < n; ++r) line[size_t(r)] = r - 1;
        const auto ids = mx::ones({n}, mx::uint32);
        Qwen4::Verification step;
        mx::eval(model.verify_tree_device(ids, parents, step));
        model.accept_path(step, branch, &parents);
        model.settle();
        model.restore(start);
        mx::eval(model.verify_tree_device(ids, line, step));
        straight.pop_back();  // a full accept needs no replay
        model.accept_path(step, straight, &line);
        model.settle();
        model.restore(start);
    }
    if (max_rows < 8) return;
    Qwen4::Verification chain;  // the drafted block without a tree (no matrix unit)
    mx::eval(model.verify(std::vector<uint32_t>(8u, 1u), chain));
    model.restore(start);
}
}  // namespace tqllm::mlx_backend
