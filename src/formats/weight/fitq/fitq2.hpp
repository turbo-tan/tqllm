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

struct V2PtrTable {
    const void * ptr[kV2MaxGroupedSlices] = {};
};

struct V2DenseSlices {
    V2PtrTable p{};
    V2PtrTable aux{};
    V2PtrTable meta{};
    int groups = 1;
};

inline V2DenseSlices make_v2_dense_slices(const Mat * slices, int groups) noexcept {
    V2DenseSlices s{};
    const int n = std::clamp(groups, 0, kV2MaxGroupedSlices);
    s.groups = n;
    for (int g = 0; g < n; ++g) {
        s.p.ptr[g] = slices[g].p;
        s.aux.ptr[g] = slices[g].aux;
        s.meta.ptr[g] = slices[g].meta;
    }
    return s;
}

inline V2DenseSlices make_v2_single_slice(const Mat & m) noexcept {
    return make_v2_dense_slices(&m, 1);
}

inline V2DenseSlices v2_resolve_dense_slices(const Mat & m, const V2DenseSlices * slices,
                                             int tile, int tokens, bool fused, const char * tag) {
    if (slices) {
        if (slices->groups < 2 || slices->groups > kV2MaxGroupedSlices)
            throw std::invalid_argument(std::string(tag) + ": invalid grouped slice count");
        if (tile != 8 || tokens > 8)
            throw std::invalid_argument(std::string(tag) + ": grouped slices require tile=8 and tokens <= 8");
        for (int g = 0; g < slices->groups; ++g) {
            if (!slices->p.ptr[g] || (fused && (!slices->meta.ptr[g] || !slices->aux.ptr[g])))
                throw std::invalid_argument(std::string(tag) + ": null slice pointer");
        }
        return *slices;
    }
    if (!m.p || (fused && (!m.meta || !m.aux)))
        throw std::invalid_argument(std::string(tag) + ": null matrix pointer");
    return make_v2_single_slice(m);
}

using V2Mma = void (*)(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                       void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices);
void v2_mma_plain8(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq0p5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq0p75(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq1(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq1p25(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq1p5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq1p75(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq2(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq2p5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq3(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq3p5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq4(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq4p5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq5p5(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                  void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);
void v2_mma_fq6(const Mat &, A8Act, int tokens, int tile, int splits, float * accum,
                void * out, A8OutMode mode, cudaStream_t, const V2DenseSlices * slices = nullptr);

void v2_activate(const Mat &, const float * x, int tokens, A8Act act, cudaStream_t);
// Grouped activation/epilogue contracts require tokens <= 8 (decode/verify tile=8).
void v2_activate_grouped(const V2DenseSlices &, int cols, const float * x, int tokens, A8Act act, cudaStream_t);
void v2_activate_clamped_relu_sqr(const Mat &, const float * x, float clamp_scale, int tokens, A8Act act, cudaStream_t);
void v2_activate_h(const Mat &, const __half * x, int tokens, A8Act act, cudaStream_t);
void v2_epilogue(const Mat &, const float * accum, void * out, A8OutMode mode, int tokens, int splits, cudaStream_t);
void v2_epilogue_grouped(const V2DenseSlices &, int rows, const float * accum, void * out,
                         A8OutMode mode, int tokens, int splits, int rot_out, cudaStream_t);
void v2_dequantize(const Mat &, __half * out, cudaStream_t);
// Backend-preferred dense decode split-K (in [1, plan_v2_dense_mma().splits] so shared constexpr workspace
// upper bounds remain valid, and constant over tokens 1..8 and grouped/ungrouped calls for bit-exact parity).
int v2_dense_decode_splits(int rows, int cols, int tokens, bool plain8) noexcept;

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
