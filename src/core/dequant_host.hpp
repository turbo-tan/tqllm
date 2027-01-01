#pragma once
// Host dequantisation entry points for GGUF and registered weight formats (load time only).
#include <cstddef>
#include <cstdint>

namespace tqllm {

// n elements of GGML type `type` (F32, F16, BF16, Q4_K, Q6_K, ...) -> FP32.
void dequantize_host(uint32_t type, const void * src, float * dst, int64_t n);
// The same for a [rows][cols] matrix; layouts whose rows carry their own scales (MXFP8) need the row length.
// Types registered via register_host_dequant_rows require the bounded overload below.
void dequantize_host_rows(uint32_t type, const void * src, float * dst, int64_t rows, int64_t cols);
void dequantize_host_rows(uint32_t type, const void * src, size_t src_bytes, float * dst, int64_t rows, int64_t cols);

} // namespace tqllm
