#pragma once
// Which keys a DFlash2 draft block may attend to. Keys are [the block's own rows][`bound` context slots]. A draft trained
// with `is_causal` (its config.json, honoured by SGLang's DFLASH model) lets a block row see the block only up to itself;
// without the field, or with false, the whole block. The context slots at and past `filled` hold nothing yet.
#include "nlohmann/json.hpp"
#include <mlx/mlx.h>
#include <optional>

namespace tqllm::mlx_backend {

inline bool dflash_block_causal(const Json& config) {
    const auto* v = config.get("is_causal");
    return v && v->kind == Json::Bool && v->num != 0;
}

// bool [1, 1, rows, rows + bound], true = visible; no value: every key is visible
inline std::optional<mlx::core::array> dflash_block_mask(int rows, int bound, bool causal,
                                                         const std::optional<mlx::core::array>& filled) {
    namespace mx = mlx::core;
    if (!causal && !filled) return std::nullopt;
    const auto key = mx::reshape(mx::arange(rows + bound, mx::int32), {1, rows + bound});
    const auto row = mx::reshape(mx::arange(rows, mx::int32), {rows, 1});
    const auto limit = filled ? mx::add(*filled, mx::array(rows, mx::int32)) : mx::array(rows + bound, mx::int32);
    auto visible = mx::broadcast_to(mx::less(key, limit), {rows, rows + bound});
    if (causal) visible = mx::logical_and(visible, mx::logical_or(mx::less_equal(key, row), mx::greater_equal(key, mx::array(rows, mx::int32))));
    return mx::reshape(visible, {1, 1, rows, rows + bound});
}

}  // namespace tqllm::mlx_backend
