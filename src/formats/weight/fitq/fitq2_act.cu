#include "fitq2_act.cuh"

#include <algorithm>
#include <stdexcept>

namespace tqllm::fitq {
namespace {

template<class T, V2PreAct PreAct = V2PreAct::None>
__global__ void __launch_bounds__(128) fitq2_act_k(Mat m, const T * __restrict__ in, A8Act act, int tok0,
                                                   float clamp_scale) {
    const int nb = m.cols >> 7;
    const int b = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (b >= nb) return;
    const int tok = tok0 + int(blockIdx.y);
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    const uint8_t * signs = h.rot_in_log2 ? in_signs(h) : nullptr;
    v2_activate_block128<T, PreAct>(in + size_t(tok) * size_t(m.cols), b, nb, signs, act, tok,
                                    int(threadIdx.x) & 31, clamp_scale);
}

__global__ void __launch_bounds__(128) fitq2_act_grouped_k(
    V2PtrTable metas, int cols, int groups, const float * __restrict__ in, A8Act act, int tokens) {
    const int nb = cols >> 7;
    const int b = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (b >= nb) return;
    const int g = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const auto & h = *static_cast<const FitqSlot *>(v2_pick_ptr(metas, g));
    const uint8_t * signs = h.rot_in_log2 ? in_signs(h) : nullptr;
    const size_t in_row = size_t(tok) * size_t(groups) + size_t(g);
    const int act_row = g * tokens + tok;
    v2_activate_block128<float, V2PreAct::None>(
        in + in_row * size_t(cols), b, nb, signs, act, act_row, int(threadIdx.x) & 31, 0.f);
}

template<class T, V2PreAct PreAct = V2PreAct::None>
void launch_v2_activate(const Mat & m, const T * in, int tokens, A8Act act, cudaStream_t s,
                        float clamp_scale = 0.0f) {
    if (tokens <= 0) return;
    const int nb = m.cols >> 7;
    const int gx = (nb + 3) / 4;
    for (int tok0 = 0; tok0 < tokens; tok0 += kMaxGridY) {
        const int ny = std::min(kMaxGridY, tokens - tok0);
        fitq2_act_k<T, PreAct><<<dim3(gx, ny), 128, 0, s>>>(m, in, act, tok0, clamp_scale);
    }
    check_cuda(cudaGetLastError());
}

} // namespace

void v2_activate(const Mat & m, const float * x, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<float, V2PreAct::None>(m, x, tokens, act, s);
}

void v2_activate_grouped(const V2DenseSlices & slices, int cols, const float * x, int tokens,
                         A8Act act, cudaStream_t s) {
    if (tokens <= 0) return;
    if (cols <= 0 || (cols & 127) != 0 || slices.groups < 2 || slices.groups > kV2MaxGroupedSlices || tokens > 8)
        throw std::invalid_argument("FITQ2 act_grouped: invalid cols, groups, or tokens");
    for (int g = 0; g < slices.groups; ++g) {
        if (!slices.meta.ptr[g]) throw std::invalid_argument("FITQ2 act_grouped: null slice meta");
    }
    const int nb = cols >> 7;
    const int gx = (nb + 3) / 4;
    fitq2_act_grouped_k<<<dim3(gx, slices.groups, tokens), 128, 0, s>>>(
        slices.meta, cols, slices.groups, x, act, tokens);
    check_cuda(cudaGetLastError());
}

void v2_activate_clamped_relu_sqr(const Mat & m, const float * x, float clamp_scale, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<float, V2PreAct::ClampedReluSqr>(m, x, tokens, act, s, clamp_scale);
}

void v2_activate_h(const Mat & m, const __half * x, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<__half, V2PreAct::None>(m, x, tokens, act, s);
}

} // namespace tqllm::fitq
