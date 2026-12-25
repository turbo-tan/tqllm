#pragma once

#include "fitq.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tqllm::fitq {

// Exact IEEE-754 float for 1 / sqrt(128) (matches CPU 1.0f / std::sqrt(128.0f) and rotation_gain(7)).
constexpr float kV2Gain128 = 0.08838834764831844f;

inline bool v2_s8_supported() {
    const auto caps = tqllm::device_caps();
    return caps.mma_m16n8 || caps.dp4a;
}

inline void require_v2_s8(const char * what) {
    if (!v2_s8_supported()) {
        throw std::runtime_error(std::string(what) + " requires sm_61+ (dp4a or INT8 MMA)");
    }
}

inline bool v2_act_ptrs_valid(const A8Act & act) noexcept {
    return act.q && act.amax && act.sum &&
           (reinterpret_cast<uintptr_t>(act.q) & 3u) == 0u &&
           (reinterpret_cast<uintptr_t>(act.amax) & 3u) == 0u &&
           (reinterpret_cast<uintptr_t>(act.sum) & 3u) == 0u;
}

constexpr size_t fitq2_act_buf_bytes(int cols, int cap) {
    if (cols <= 0 || (cols % 128) != 0 || cap <= 0) return 0;
    const size_t nb = size_t(cols) / 128u;
    return fitq_align16(size_t(cap) * size_t(cols))
         + fitq_align16(size_t(cap) * nb * sizeof(float))
         + fitq_align16(size_t(cap) * nb * sizeof(int));
}

// Note: for FITQ 2.0, A8Act::amax stores pre-divided block steps (__fdiv_rn(peak, 127.f))
// so every MMA/expert consumer multiplies directly without repeated FP32 divisions.
inline A8Act make_v2_act_view(void * base, int cols, int cap) {
    auto * p = static_cast<char *>(base);
    const size_t q_bytes = fitq_align16(size_t(cap) * size_t(cols));
    const size_t nb = size_t(cols) / 128u;
    const size_t step_bytes = fitq_align16(size_t(cap) * nb * sizeof(float));
    return {
        reinterpret_cast<int8_t *>(p),
        reinterpret_cast<float *>(p + q_bytes),
        reinterpret_cast<int *>(p + q_bytes + step_bytes),
    };
}

inline A8Act slice_v2_act(const A8Act & a, int cols, int off) {
    const size_t nb = size_t(cols) / 128u;
    return {
        a.q + size_t(off) * size_t(cols),
        a.amax + size_t(off) * nb,
        a.sum + size_t(off) * nb,
    };
}

constexpr int v2_split_k(int cols, int rows, int tokens) {
    if (tokens > 8 || rows > 8192) return 1;
    if (cols >= 4096) return (rows <= 2048) ? 8 : 4;
    return cols >= 2048 ? 2 : 1;
}

constexpr int kV2PrefillMaxCap = 512;

struct V2MmaPlan {
    int tile = 8;
    int cap = 0;
    int splits = 1;
};

constexpr V2MmaPlan plan_v2_dense_mma(int rows, int cols, int n) {
    V2MmaPlan p{};
    if (rows <= 0 || cols <= 0 || n <= 0) return p;
    p.tile = prefill_tile(n);
    const int max_cap = n <= 8 ? 8 : kV2PrefillMaxCap;
    p.cap = n < max_cap ? n : max_cap;
    p.splits = v2_split_k(cols, rows, n);
    return p;
}

constexpr bool v2_plan_uses_fused32(const V2MmaPlan & p) {
    return p.tile == 32 && p.splits == 1;
}

// Wide 128-column cooperative SMEM-weight MMA dispatch rules (sm_80+ Ampere+ only).
constexpr bool v2_use_dense_wide128(int tokens, bool has_ampere_mma) noexcept {
    return has_ampere_mma && tokens >= 64;
}

constexpr bool v2_use_grouped_wide128(int64_t exact_active, int64_t exact_tiles128,
                                      bool has_ampere_mma) noexcept {
    return has_ampere_mma && exact_tiles128 > 0 && exact_active >= exact_tiles128 * 48;
}

constexpr size_t v2_exact_workspace_bytes(int rows, int cols, int n, bool has_shared_act) {
    if (rows <= 0 || cols <= 0 || n <= 0) return 0;
    const auto p = plan_v2_dense_mma(rows, cols, n);
    const size_t act_b = has_shared_act ? 0 : fitq2_act_buf_bytes(cols, p.cap);
    const size_t acc_b = v2_plan_uses_fused32(p)
        ? 0
        : fitq_align16(size_t(p.cap) * size_t(rows) * size_t(p.splits) * sizeof(float));
    const size_t body = act_b + acc_b;
    return body ? 16u + body : 0;
}

// Monotonic upper bound over 1..n tokens so a caller reserving once for max_tokens
// never under-allocates when v2_split_k() jumps at tokens <= 8.
constexpr size_t v2_dense_workspace_bytes(int rows, int cols, int n, bool has_shared_act) {
    const size_t own = v2_exact_workspace_bytes(rows, cols, n, has_shared_act);
    if (n <= 8) return own;
    const size_t at8 = v2_exact_workspace_bytes(rows, cols, 8, has_shared_act);
    return own > at8 ? own : at8;
}

using V2Mma = void (*)(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                       void * out, A8OutMode mode, cudaStream_t);
void v2_mma_fq3p5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t);
void v2_mma_fq5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t);
void v2_mma_fq6(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t);

void v2_activate(const Mat &, const float * x, int tokens, A8Act act, cudaStream_t);
void v2_activate_clamped_relu_sqr(const Mat &, const float * x, float clamp_scale, int tokens, A8Act act, cudaStream_t);
void v2_activate_h(const Mat &, const __half * x, int tokens, A8Act act, cudaStream_t);
void v2_epilogue(const Mat &, const float * accum, void * out, A8OutMode mode, int tokens, int splits, cudaStream_t);
void v2_dequantize(const Mat &, __half * out, cudaStream_t);

size_t v2_expert_extra_bytes(int rows, int cols, const A8ExpertRoutes & routes, bool paired);
void v2_expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const A8ExpertRoutes & routes,
                         A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, cudaStream_t s,
                         void * workspace = nullptr, A8Act shared = {}, void * extra_workspace = nullptr);
void v2_expert_down_a8(const Mat & d, int rows, const __half * x, const A8ExpertRoutes & routes,
                       A8ExpertOutput ed, bool bf16, cudaStream_t s,
                       void * workspace = nullptr, void * extra_workspace = nullptr);
void v2_expert_down_a8_bf16_clamped_relu_sqr(const Mat & d, int rows, const __nv_bfloat16 * x, float clamp_scale,
                                             const A8ExpertRoutes & routes, A8ExpertOutput ed, bool bf16,
                                             cudaStream_t s, void * workspace = nullptr, void * extra_workspace = nullptr);
void v2_expert_project_h(const Mat & m, int rows, const __half * x, const A8ExpertRoutes & routes,
                         __nv_bfloat16 * y, bool per_assignment, cudaStream_t s);

} // namespace tqllm::fitq
