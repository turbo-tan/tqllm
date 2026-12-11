#include "fitq_act.cuh"

namespace tqllm::fitq {
namespace {

__global__ void fitq_act_k(Mat m, const float * in, int block, float gain, A8Act act) {
    extern __shared__ __align__(16) float x[];
    __shared__ float maxima[8];
    const int token = blockIdx.x;
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    activate_row(in + size_t(token) * m.cols, m.cols, in_signs(h), block, gain, act, token, x, maxima);
}

} // namespace

void activate(const Mat & m, const float * in, int tokens, A8Act act, cudaStream_t s) {
    const int block = block_in(m.layout);
    const size_t smem = (block <= 128 && (m.cols & 127) == 0 && m.cols <= 5120) ? 0 : size_t(m.cols) * sizeof(float);
    fitq_act_k<<<tokens, 256, smem, s>>>(m, in, block, hadamard_scale(block), act);
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
