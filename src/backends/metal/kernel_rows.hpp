#pragma once
#include <cstdint>
#include <mlx/array.h>

namespace tqllm::mlx_backend {
// A row count as kernel data (read as TQ_ROWS[0]) instead of a template constant: every new prompt-chunk length would
// otherwise compile new pipelines, about 0.35-0.45 s on the first request of each new length (M5 Pro, 12-07).
inline mlx::core::array kernel_rows(int rows) {
    const int32_t v = rows;
    return mlx::core::array(&v, {1}, mlx::core::int32);
}
}  // namespace tqllm::mlx_backend
