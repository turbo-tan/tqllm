#include "fitq2_act.cuh"

#include <algorithm>

namespace tqllm::fitq {
namespace {

template<class T>
__global__ void __launch_bounds__(128) fitq2_act_k(Mat m, const T * __restrict__ in, A8Act act, int tok0) {
    const int nb = m.cols >> 7;
    const int b = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (b >= nb) return;
    const int tok = tok0 + int(blockIdx.y);
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    v2_activate_block128(in + size_t(tok) * size_t(m.cols), b, nb, in_signs(h), act, tok, int(threadIdx.x) & 31);
}

template<class T>
void launch_v2_activate(const Mat & m, const T * in, int tokens, A8Act act, cudaStream_t s) {
    if (tokens <= 0) return;
    const int nb = m.cols >> 7;
    const int gx = (nb + 3) / 4;
    for (int tok0 = 0; tok0 < tokens; tok0 += kMaxGridY) {
        const int ny = std::min(kMaxGridY, tokens - tok0);
        fitq2_act_k<T><<<dim3(gx, ny), 128, 0, s>>>(m, in, act, tok0);
    }
    check_cuda(cudaGetLastError());
}

} // namespace

void v2_activate(const Mat & m, const float * x, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate(m, x, tokens, act, s);
}

void v2_activate_h(const Mat & m, const __half * x, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate(m, x, tokens, act, s);
}

} // namespace tqllm::fitq
