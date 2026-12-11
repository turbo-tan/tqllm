#pragma once

#include <algorithm>
#include <cstddef>

namespace tqllm::fitq {

constexpr int kMaxGridY = 65535;

constexpr int prefill_tile(int tokens) { return tokens <= 8 ? 8 : 32; }

constexpr int i8_chunk_size(int rows, int n) {
    const size_t denom = rows > 0 ? size_t(rows) * sizeof(int) : sizeof(int);
    const size_t max_tok = (64ULL << 20) / denom;
    const int cap = int(std::clamp<size_t>(max_tok, 64, kMaxGridY));
    return n < cap ? n : cap;
}

constexpr int split_k(int cols, int rows, int tokens) {
    if (tokens > 8 || rows > 8192) return 1;
    if (cols >= 4096) return 4;
    return cols >= 2048 ? 2 : 1;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int act_stride(int cols) { return (cols + 31) / 32 * 32; }
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int sum_stride(int cols) { return (cols + 127) / 128; }

} // namespace tqllm::fitq
