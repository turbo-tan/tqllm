#pragma once
// contig_rc: drop-in for mx::contiguous(x) that skips the graph node when x is already known to be row contiguous.
// The kernel wrappers call mx::contiguous on almost every input: about 1,100 Contiguous nodes per qwen4 decode
// token, nearly all over weights or over custom-kernel outputs. A Contiguous of a row contiguous array is a no-op
// view, so returning the input unchanged gives the same values with fewer graph nodes.
//
// Layout rules (MLX 0.32):
// - A scheduled array (status evaluated or available) has had set_data / copy_shared_buffer run in eval, so its
//   flags are final. An unscheduled array still carries default flags and is not trusted.
// - CustomKernel and Concatenate allocate fresh row-major outputs.
// - Contiguous gives row-major output only when built with allow_col_major = false; checked via is_equivalent.
// - Reshape and AsType of a row contiguous input of the same size stay row contiguous.
// Anything else (slices, broadcasts, transposes, ExpandDims, unknown primitives) falls back to mx::contiguous.
#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <cstring>

namespace tqllm::mlx_backend {

namespace detail {
inline bool is_row_major_contiguous_prim(const mlx::core::array& a) {
    namespace mx = mlx::core;
    // libmlx does not export Contiguous's vtable, so take a reference primitive from the public op instead.
    static const mx::array probe = mx::contiguous(mx::zeros({1}, mx::float32), false);
    return a.primitive().is_equivalent(probe.primitive());
}

// True only when `a` is known to be row contiguous without evaluating it.
inline bool known_row_contiguous(const mlx::core::array& a, int depth = 0) {
    namespace mx = mlx::core;
    if (a.status() != mx::array::Status::unscheduled) return a.flags().row_contiguous;
    if (!a.has_primitive() || depth > 4) return false;
    const char* p = a.primitive().name();
    if (!std::strcmp(p, "CustomKernel") || !std::strcmp(p, "Concatenate")) return true;
    if (!std::strcmp(p, "Contiguous")) return is_row_major_contiguous_prim(a);
    if (!std::strcmp(p, "Reshape") || !std::strcmp(p, "AsType"))
        return a.inputs().size() == 1 && a.inputs()[0].size() == a.size() &&
               known_row_contiguous(a.inputs()[0], depth + 1);
    return false;
}
}  // namespace detail

inline mlx::core::array contig_rc(const mlx::core::array& a, bool allow_col_major = false,
                                  mlx::core::StreamOrDevice s = {}) {
    if (!allow_col_major && detail::known_row_contiguous(a)) return a;
    return mlx::core::contiguous(a, allow_col_major, s);
}

}  // namespace tqllm::mlx_backend
