#include "readout_lse.cuh"
#include <cfloat>

namespace {
constexpr int kThreads = 256;

__global__ void readout_logprobs_k(const float * logits, size_t ld, int vocab, const uint32_t * ids, const int * off,
                                   double * out) {
    __shared__ double red[kThreads];
    const float * lg = logits + size_t(blockIdx.x) * ld;
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < vocab; i += kThreads) m = fmaxf(m, lg[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmax(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    const double mx = red[0];
    __syncthreads();
    double z = 0;
    for (int i = threadIdx.x; i < vocab; i += kThreads) z += exp(double(lg[i]) - mx);
    red[threadIdx.x] = z;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const double lse = mx + log(red[0]);
    for (int k = off[blockIdx.x] + threadIdx.x; k < off[blockIdx.x + 1]; k += kThreads) out[k] = double(lg[ids[k]]) - lse;
}
}  // namespace

namespace tqllm_cuda {
void readout_logprobs(const float * logits, size_t ld, int vocab, int cols, const uint32_t * ids, const int * off, double * out,
                      cudaStream_t s) {
    if (cols > 0) readout_logprobs_k<<<cols, kThreads, 0, s>>>(logits, ld, vocab, ids, off, out);
}
}  // namespace tqllm_cuda
