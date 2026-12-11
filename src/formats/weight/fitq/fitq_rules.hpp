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
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool act_in_registers(int cols, int block) {
    return block <= 128 && (cols & 127) == 0 && cols <= 5120;
}

constexpr size_t fitq_align16(size_t n) { return (n + 15u) & ~size_t(15); }

constexpr size_t fitq_act_buf_bytes(int cols, int cap) {
    return fitq_align16(size_t(cap) * act_stride(cols) + size_t(cap) * sizeof(float) +
                        size_t(cap) * sum_stride(cols) * sizeof(int));
}

struct MmaPlan {
    bool use_p8_gemv = false, fused_p8 = false;
    int tile = 8, cap = 0, splits = 1;
};

constexpr MmaPlan plan_dense_mma(int rows, int cols, int n, bool plain8, bool aligned16, bool rot_out_one) {
    MmaPlan p{};
    if (n <= 0) return p;
    p.use_p8_gemv = plain8 && n <= 8 && aligned16 && (cols & 15) == 0;
    p.fused_p8 = p.use_p8_gemv && rot_out_one;
    p.tile = prefill_tile(n);
    p.cap = n < p.tile ? n : p.tile;
    p.splits = p.use_p8_gemv ? 1 : split_k(cols, rows, n);
    return p;
}

constexpr size_t exact_mma_workspace_bytes(int rows, int cols, int n, bool plain8, bool aligned16,
                                           bool rot_out_one, bool has_shared_act) {
    if (n <= 0) return 0;
    const auto p = plan_dense_mma(rows, cols, n, plain8, aligned16, rot_out_one);
    const size_t body = (has_shared_act ? 0 : fitq_act_buf_bytes(cols, p.cap)) +
                        (p.fused_p8 ? 0 : fitq_align16(size_t(p.cap) * size_t(rows) * size_t(p.splits) * sizeof(int)));
    return body ? 16u + body : 0;
}

// Monotonic upper bound over 1..n tokens so a caller reserving once for max_tokens
// never under-allocates when split_k() jumps at tokens <= 8.
constexpr size_t dense_mma_workspace_bytes(int rows, int cols, int n, bool plain8, bool aligned16,
                                           bool rot_out_one, bool has_shared_act) {
    const size_t own = exact_mma_workspace_bytes(rows, cols, n, plain8, aligned16, rot_out_one, has_shared_act);
    if (n <= 8) return own;
    const size_t at8 = exact_mma_workspace_bytes(rows, cols, 8, plain8, aligned16, rot_out_one, has_shared_act);
    return own > at8 ? own : at8;
}

} // namespace tqllm::fitq
