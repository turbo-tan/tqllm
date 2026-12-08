#pragma once
// Row policy for MLX's quantized_matmul (#163). MLX picks its kernel by the row count M: qmv for M = 1, qmv_wide from
// M = 2 up to a per-chip batch limit, qmm (split-K) from the limit. Each reduces a row in its own order, so a verify
// block of M rows differed from the one-row decode steps it checks (M1-M4, and M5 without the matrix unit). qmv_wide
// reduces every row the same way whatever M is, so up to kQmvExactRows rows run in calls that stay below the limit
// (balanced, >= 2 rows each), and one row runs as two copies: every row then equals its one-row step bit for bit.
#include <mlx/mlx.h>
#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace tqllm::mlx_backend {
// the largest block that keeps the row policy (the Qwen4 DFlash2 verify sends at most 16 rows); prefill chunks are larger
inline constexpr int kQmvExactRows = 32;

// MLX 0.32 get_qmv_batch_limit (backend/metal/quantized.cpp): from this many rows quantized_matmul runs qmm.
// gen: Apple GPU generation (13 = M1 ... 17 = M5), size: the architecture's last letter ('d' = Max / Ultra class).
inline int mlx_qmv_row_limit(int gen, char size, int k, int n) {
    const int c = k <= 2048 && n <= 2048 ? 0 : (k <= 4096 && n <= 4096 ? 1 : 2);
    static constexpr int g17[3] = {33, 25, 13}, g15[3] = {13, 15, 13}, big[3] = {32, 18, 12}, g13[3] = {14, 10, 6},
                         old[3] = {18, 12, 10};
    if (gen >= 17 && size != 'd') return g17[c];
    if (gen >= 15 && size != 'd') return g15[c];
    if (size == 'd') return big[c];
    return gen >= 13 ? g13[c] : old[c];
}

// this GPU's limit, parsed from MLX's architecture string the way MLX parses it ("applegpu_g15d" -> 15, 'd')
inline int mlx_qmv_row_limit(int k, int n) {
    static const auto arch = [] {
        std::string a;
        try {
            const auto info = mlx::core::device_info(mlx::core::Device::gpu);
            const auto it = info.find("architecture");
            if (it != info.end())
                if (const auto* s = std::get_if<std::string>(&it->second)) a = *s;
        } catch (const std::exception&) {}
        return a;
    }();
    if (arch.size() < 3) return 6;  // unknown: the smallest limit of the table
    auto digit = [](char ch) {return ch >= '0' && ch <= '9' ? ch - '0' : 0;};
    return mlx_qmv_row_limit(digit(arch[arch.size() - 3]) * 10 + digit(arch[arch.size() - 2]), arch.back(), k, n);
}

// row blocks for an m-row product under limit: {start, rows} pairs, each 2 <= rows < limit (m = 1: one block of 1)
inline std::vector<std::pair<int, int>> qmv_row_blocks(int m, int limit) {
    const int cap = std::max(2, limit - 1);
    const int parts = m <= cap ? 1 : (m + cap - 1) / cap;
    std::vector<std::pair<int, int>> out;
    for (int p = 0, at = 0; p < parts; ++p) {
        const int rows = m / parts + (p < m % parts ? 1 : 0);
        out.push_back({at, rows});
        at += rows;
    }
    return out;
}

// x [m, K] BF16 times the quantized w^T, every row reduced as in a one-row call (m <= kQmvExactRows); larger m (prefill)
// is one call. Output dtype is MLX's (BF16).
inline mlx::core::array quantized_matmul_rows(const mlx::core::array& x, const mlx::core::array& w,
                                              const mlx::core::array& scales, const std::optional<mlx::core::array>& biases,
                                              int group, int bits, const std::string& mode) {
    namespace mx = mlx::core;
    const int m = x.shape(0), n = w.shape(0);
    auto qmm = [&](const mx::array& in) {return mx::quantized_matmul(in, w, scales, biases, true, group, bits, mode);};
    if (m == 1) return mx::slice(qmm(mx::concatenate({x, x}, 0)), {0, 0}, {1, n});
    if (m > kQmvExactRows) return qmm(x);
    const auto blocks = qmv_row_blocks(m, mlx_qmv_row_limit(x.shape(1), n));
    if (blocks.size() == 1) return qmm(x);
    std::vector<mx::array> parts;
    for (const auto& [at, rows] : blocks) parts.push_back(qmm(mx::slice(x, {at, 0}, {at + rows, x.shape(1)})));
    return mx::concatenate(parts, 0);
}
}  // namespace tqllm::mlx_backend
