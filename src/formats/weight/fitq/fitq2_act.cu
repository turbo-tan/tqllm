#include "fitq2_act.cuh"

#include <algorithm>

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

void v2_activate_clamped_relu_sqr(const Mat & m, const float * x, float clamp_scale, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<float, V2PreAct::ClampedReluSqr>(m, x, tokens, act, s, clamp_scale);
}

void v2_activate_h(const Mat & m, const __half * x, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<__half, V2PreAct::None>(m, x, tokens, act, s);
}

} // namespace tqllm::fitq
