#pragma once
#include <optional>
#include <mlx/ops.h>
#include <mlx/fast.h>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include "attention_decode.hpp"
#include "attention_exact.hpp"

namespace tqllm::mlx_backend {
// Causal attention of q's rows (the last n of `length` positions) over a BF16 KV buffer whose first `kv_valid`
// positions are filled (kv_valid <= 0: all of it). Up to 16 rows (decode, verify) run the batch-invariant decode-rows
// kernel; prefill chunks run MLX's fused SDPA in FP16 (K / V hold BF16 values, exact in FP16 within its range; j735:
// prefill +0.6-4.1 %, KL below the chunk-64 floor on 8 of 8 windows).
// Prefill attention of q's rows (the last of the keys' positions), FP16 operands. MLX takes its fused kernel at head dim
// 256 only from 1024 query rows (NAX); a shorter prefill slice (the last slice of a prompt, an ANE plan's remainder)
// takes the unfused path, which materialises heads x rows x keys scores: 951 rows x 250,551 keys = 11 GB, the 256K
// request's 44 GB peak (k1179). Such calls run in row chunks under kPrefillScoreBudget bytes of scores, each with the
// full key length and an explicit causal mask, so every row sees the same operations as in the single call (the test
// checks the result bit for bit).
constexpr size_t kPrefillScoreBudget = size_t(512) << 20;
inline mlx::core::array prefill_attention_rows(const mlx::core::array& q16, const mlx::core::array& keys16,
                                               const mlx::core::array& values16, float scale) {
    namespace mx = mlx::core;
    const int heads = q16.shape(1), n = q16.shape(2), length = keys16.shape(2);
    const size_t row_bytes = size_t(heads) * size_t(length) * 2;
    if (n >= 1024 || size_t(n) * row_bytes <= kPrefillScoreBudget)
        return mx::fast::scaled_dot_product_attention(q16, keys16, values16, scale, "causal");
    const int chunk = std::max<int>(1, int(kPrefillScoreBudget / row_bytes));
    std::vector<mx::array> parts;
    auto key_pos = mx::reshape(mx::arange(length, mx::int32), {1, length});
    for (int r0 = 0; r0 < n; r0 += chunk) {
        const int r1 = std::min(n, r0 + chunk);
        auto qc = mx::slice(q16, {0, 0, r0, 0}, {q16.shape(0), heads, r1, q16.shape(3)});
        auto row_pos = mx::reshape(mx::arange(length - n + r0, length - n + r1, mx::int32), {r1 - r0, 1});
        auto mask = mx::greater_equal(row_pos, key_pos);   // the same mask the causal fallback builds, for these rows
        auto out = mx::fast::scaled_dot_product_attention(qc, keys16, values16, scale, "", mask);
        mx::eval(out);   // one chunk's scores alive at a time
        parts.push_back(out);
    }
    return mx::concatenate(parts, 2);
}

inline void warm_prefill_attention_rows(int heads, int kvheads, int hd) {
    namespace mx = mlx::core;
    if (hd != 256) return;
    auto qs = mx::zeros({1, heads, 16, hd}, mx::float16), kvs = mx::zeros({1, kvheads, 32, hd}, mx::float16);
    mx::eval(mx::fast::scaled_dot_product_attention(qs, kvs, kvs, 1.0f / std::sqrt(float(hd)), "", mx::ones({16, 32}, mx::bool_)));
}

// tree: the token-tree verify's [n, n] ancestor mask (decode_attention_bf16). exact_rows (verify): 17-32 rows run as
// decode calls of at most 16 rows (rows 0-15 over the keys up to row 15, the rest over all), so every row equals its
// one-row step bit for bit as at 16 rows; without it (a prefill chunk) they take the prefill attention as before
inline mlx::core::array causal_attention_rows(const mlx::core::array& q, const mlx::core::array& k,
                                              const mlx::core::array& v, float scale, int kv_valid = -1,
                                              const mlx::core::array* tree = nullptr,
                                              const std::vector<int32_t>* tree_parents = nullptr,
                                              bool exact_rows = false, const QsaRows* qsa = nullptr,
                                              bool split_rows = false) {
    namespace mx = mlx::core;
    const int n = q.shape(2), length = kv_valid > 0 ? kv_valid : k.shape(2);
    if (length < n || v.shape(2) != k.shape(2) || length > k.shape(2) || k.dtype() != mx::bfloat16 || v.dtype() != mx::bfloat16)
        throw std::invalid_argument("attention needs a BF16 KV buffer at least as long as the query block");
    // 1-16 rows on the matrix unit (M5): one kernel for AR, chain and token-tree rows, exact by construction
    if (n <= 16 && exact_attention_fits(q, k) && matrix_unit_available())
        return decode_attention_exact(q, k, v, scale, length, tree, qsa);
    // A masked sibling still shifts the visible keys within the folded SDPA reduction.
    // On the exact host-tree fallback, compact the path so each call has its AR key order and length.
    if (exact_rows && tree && tree_parents && !tree_parents->empty() && n <= 32 && !matrix_unit_available()) {
        if (int(tree_parents->size()) != n) throw std::invalid_argument("tree parent count differs from query rows");
        const int prefix = length - n;
        std::vector<mx::array> rows;
        for (int t = 0; t < n; ++t) {
            std::vector<int32_t> path;
            for (int a = t; a >= 0; a = (*tree_parents)[a]) {
                if ((*tree_parents)[a] >= a) throw std::invalid_argument("tree parent must precede its child");
                path.push_back(prefix + a);
            }
            std::reverse(path.begin(), path.end());
            const int depth = int(path.size());
            auto ids = mx::array(path.data(), {depth}, mx::int32);
            auto compact = [&](const mx::array& x) {
                if (depth == t + 1) return x;
                auto tail = mx::take(x, ids, 2);
                if (!prefix) return tail;
                return mx::concatenate({mx::slice(x, {0, 0, 0, 0}, {1, x.shape(1), prefix, x.shape(3)}), tail}, 2);
            };
            auto query = mx::slice(q, {0, 0, t, 0}, {1, q.shape(1), t + 1, q.shape(3)});
            rows.push_back(decode_attention_bf16(query, compact(k), compact(v), scale, prefix + depth));
        }
        return mx::concatenate(rows, 2);
    }
    // split_rows (exact verify without the matrix unit): MLX's attention kernels pick their tiles by query and key counts,
    // so each chain row runs as the one-row call of its AR step, bit for bit by construction (#163)
    if (split_rows && !tree && n > 1 && n <= 16) {
        std::vector<mx::array> rows;
        for (int t = 0; t < n; ++t)
            rows.push_back(decode_attention_bf16(mx::slice(q, {0, 0, t, 0}, {q.shape(0), q.shape(1), t + 1, q.shape(3)}), k, v,
                                                 scale, length - n + t + 1));
        return mx::concatenate(rows, 2);
    }
    if (n <= 16) return decode_attention_bf16(q, k, v, scale, length, tree, tree_parents);
    if (exact_rows && n <= 32) {
        const int heads = q.shape(1), dim = q.shape(3), prefix = length - n;
        // rows run in calls of at most 16, and the block is cut where it crosses the first segment boundary: the rows
        // below it run folded in their AR steps and the ones above run segmented, so a call straddling it puts half its
        // rows on the other kernel. A half sees the keys of every row below it, no more (block row t's ancestors are all
        // below t), so it reads prefix + b keys with the mask's b columns.
        const int edge = prefix < kAttentionSegment && prefix + n > kAttentionSegment ? kAttentionSegment - prefix : -1;
        std::vector<mx::array> parts;
        for (int a = 0; a < n;) {
            int b = std::min(n, a + 16);
            if (edge > a && edge < b) b = edge;
            std::optional<mx::array> rows_mask;
            if (tree)  // the half's ancestor rows, made once per verify (cached with the mask)
                rows_mask = cached_tree_mask(*tree, {2, a, b, b, 0, 0, 0}, [&] {return mx::slice(*tree, {a, 0}, {b, b});});
            // this half's own last row is where its key range ends, so it is also the block size its prefix follows from
            parts.push_back(decode_attention_bf16(mx::slice(q, {0, 0, a, 0}, {1, heads, b, dim}), k, v, scale, prefix + b,
                                                 rows_mask ? &*rows_mask : nullptr, tree_parents, b, a));
            a = b;
        }
        return parts.size() == 1 ? parts[0] : mx::concatenate(parts, 2);
    }
    if (tree) throw std::invalid_argument("tree attention takes at most 32 verify rows");
    const auto kv_dt = (k.dtype() == mx::bfloat16 && v.dtype() == mx::bfloat16) ? mx::bfloat16 : mx::float16;
    auto keys = mx::slice(k, {0, 0, 0, 0}, {k.shape(0), k.shape(1), length, k.shape(3)});
    auto values = mx::slice(v, {0, 0, 0, 0}, {v.shape(0), v.shape(1), length, v.shape(3)});
    if (keys.dtype() != kv_dt) keys = mx::astype(keys, kv_dt);
    if (values.dtype() != kv_dt) values = mx::astype(values, kv_dt);
    auto out = prefill_attention_rows(mx::astype(q, kv_dt), keys, values, scale);
    return mx::astype(out, q.dtype());
}
}  // namespace tqllm::mlx_backend
