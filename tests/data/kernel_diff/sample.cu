// Source of the samples in this folder (tests/test_kernel_diff.py), compiled by make_samples.sh. Four kernels and what they
// can share: an unnamed namespace, a constant table, a device variable, shared memory, a division (a routine ptxas numbers per file).
#include <cstdint>
#if defined(TABLE)
__constant__ float table[4] = {1.f, 2.f, 3.f, 5.f};
#else
__constant__ float table[4] = {1.f, 2.f, 3.f, 4.f};
#endif
#if !defined(PART_ALIGN)
#define PART_ALIGN 4
#endif
#if !defined(STATE_SIZE)
#define STATE_SIZE 1
#endif
#if defined(MANAGED)
__managed__ __align__(16) int state[STATE_SIZE];
#else
__device__ __align__(16) int state[STATE_SIZE];
#endif
namespace {
#if defined(ADDED)
__global__ void mean_k(float * y, int n) {
    if (int(threadIdx.x) < n) y[threadIdx.x] = y[threadIdx.x] / y[0];
}
#endif
template <int N>
__global__ void scale_k(const float * x, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] / table[i & 3] + float(N);
}
#if defined(RENAMED) || defined(TWINS)
#define SUM_K total_k
#else
#define SUM_K sum_k
#endif
__global__ void __launch_bounds__(128) SUM_K(const float * x, float * y) {
    __shared__ __align__(PART_ALIGN) float part[128];
    part[threadIdx.x] = x[blockIdx.x * 128 + threadIdx.x];
    __syncthreads();
    float s = 0.f;
#if defined(ORDER)
    for (int i = 127; i >= 0; --i) s += part[i];
#else
    for (int i = 0; i < 128; ++i) s += part[i];
#endif
    if (threadIdx.x == 0) y[blockIdx.x] = s + float(state[0]);
}
#if defined(TWINS)  // the same code again under a second name
__global__ void __launch_bounds__(128) other_k(const float * x, float * y) {
    __shared__ __align__(PART_ALIGN) float part[128];
    part[threadIdx.x] = x[blockIdx.x * 128 + threadIdx.x];
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < 128; ++i) s += part[i];
    if (threadIdx.x == 0) y[blockIdx.x] = s + float(state[0]);
}
#endif
}  // namespace
void launch(const float * x, float * y, int n, cudaStream_t s) {
    scale_k<1><<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
    scale_k<2><<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
    SUM_K<<<n / 128, 128, 0, s>>>(x, y);
#if defined(TWINS)
    other_k<<<n / 128, 128, 0, s>>>(x, y);
#endif
#if defined(ADDED)
    mean_k<<<1, 256, 0, s>>>(y, n);
#endif
}
