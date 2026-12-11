#pragma once

namespace tqllm::fitq {

constexpr int prefill_tile(int tokens) { return tokens <= 64 ? 8 : 32; }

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
