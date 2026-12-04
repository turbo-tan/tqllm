// Flash-Next F32 row sums: the router GEMV (with the shared gate's row in the same launch) and the MTP draft's softmax
// peak. Split out of qwen4exp.cu (size budget); the kernels and their sums are unchanged.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include "qwen4exp_kernels.cuh"

namespace tqllm_cuda {
namespace {
// Top softmax probability of one logit row (1 / sum exp(l - max)): the MTP draft confidence. The sums are those of one
// 1024-thread block (thread t: x[t], x[t + 1024], ... in order; warp butterflies; the 32 warp values in a final butterfly),
// with warp w of that block run as block w of a 32-block grid: three launches of 32 SMs each instead of one block that
// streamed the whole row through one SM (65536-row draft vocabulary: 31 us -> a few us). Same bits.
constexpr int kPeakWarps = 32;
static_assert(2 * kPeakWarps == kFnSoftmaxPeakScratch, "fn_softmax_peak scratch: 2 x 32 partials");
__global__ void fn_softmax_peak_max_k(const float * x, int n, float * part) {
    const int lane = threadIdx.x, t = blockIdx.x * 32 + lane;
    float m = -INFINITY;
#pragma unroll 8
    for (int i = t; i < n; i += kPeakWarps * 32) m = fmaxf(m, x[i]);
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (!lane) part[blockIdx.x] = m;
}
__global__ void fn_softmax_peak_sum_k(const float * x, int n, float * part) {
    const int lane = threadIdx.x, t = blockIdx.x * 32 + lane;
    float v = part[lane];
    for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    const float mx = v;
    float s = 0.f;
#pragma unroll 8
    for (int i = t; i < n; i += kPeakWarps * 32) s += __expf(x[i] - mx);
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (!lane) part[kPeakWarps + blockIdx.x] = s;
}
__global__ void fn_softmax_peak_end_k(const float * part, float * out) {
    float v = part[kPeakWarps + threadIdx.x];
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (!threadIdx.x) *out = 1.f / v;
}
// block per row (as many blocks as rows: the whole GPU busy at 512 router rows), every token of the call in registers, so
// each weight is read once per call (the block-per-(row, token) kernel read the matrix once per token; a warp-per-row
// version left the 3090 at 64 blocks: UD decode 125.6 -> 99.4 tok/s)
// w2 (optional): one more row after the `rows` of w (block `rows`, output column `rows`): the router and the shared gate
template <int T>
__global__ void __launch_bounds__(256) fn_gemv_f32_k(const float * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy,
                                                     const float * w2 = nullptr) {
    __shared__ float red[8][T];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * wr = r < rows ? w + int64_t(r) * cols : w2;
    float acc[T] = {};
    for (int c = tid; c < cols; c += 256) {
        const float wv = wr[c];
#pragma unroll
        for (int t = 0; t < T; ++t) if (t < tokens) acc[t] += wv * x[int64_t(t) * cols + c];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (lane == 0) red[warp][t] = v;
    }
    __syncthreads();
    if (tid < T && tid < tokens) {
        float v = 0.f;
        for (int k = 0; k < 8; ++k) v += red[k][tid];
        y[int64_t(tid) * ldy + r] = v;
    }
}
}  // namespace
void fn_softmax_peak(const float * x, int n, float * out, cudaStream_t s) {
    if (n <= 0 || !x || !out) throw std::invalid_argument("Flash-Next softmax peak: invalid shape or pointer");
    float * part = out + 1;  // the 2 x 32 partials in the caller's buffer
    fn_softmax_peak_max_k<<<kPeakWarps, 32, 0, s>>>(x, n, part);
    fn_softmax_peak_sum_k<<<kPeakWarps, 32, 0, s>>>(x, n, part);
    fn_softmax_peak_end_k<<<1, 32, 0, s>>>(part, out);
}
void fn_gemv_f32_tokens_ld(const float * w, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || ldy < rows || !w || !x || !y) throw std::invalid_argument("Flash-Next f32 gemv: invalid shape or pointer");
    const unsigned blocks = unsigned(rows);
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int n = std::min(8, tokens - t0);
        const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * ldy;
        if (n <= 1) fn_gemv_f32_k<1><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
        else if (n <= 2) fn_gemv_f32_k<2><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
        else if (n <= 4) fn_gemv_f32_k<4><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
        else fn_gemv_f32_k<8><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy);
    }
}
// the routed experts' rows and the shared gate's one row (w2, output column rows) in one launch: each row's sum is
// fn_gemv_f32_tokens_ld's; ldy > rows
void fn_gemv_f32_tokens_ld2(const float * w, const float * w2, const float * x, float * y, int rows, int cols, int tokens, int64_t ldy, cudaStream_t s) {
    if (rows <= 0 || cols <= 0 || tokens <= 0 || ldy <= rows || !w || !w2 || !x || !y) throw std::invalid_argument("Flash-Next f32 gemv2: invalid shape or pointer");
    const unsigned blocks = unsigned(rows + 1);
    for (int t0 = 0; t0 < tokens; t0 += 8) {
        const int n = std::min(8, tokens - t0);
        const float * xt = x + int64_t(t0) * cols; float * yt = y + int64_t(t0) * ldy;
        if (n <= 1) fn_gemv_f32_k<1><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
        else if (n <= 2) fn_gemv_f32_k<2><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
        else if (n <= 4) fn_gemv_f32_k<4><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
        else fn_gemv_f32_k<8><<<blocks, 256, 0, s>>>(w, xt, yt, rows, cols, n, ldy, w2);
    }
}
void fn_gemv_f32_tokens(const float * w, const float * x, float * y, int rows, int cols, int tokens, cudaStream_t s) {
    fn_gemv_f32_tokens_ld(w, x, y, rows, cols, tokens, rows, s);
}
}  // namespace tqllm_cuda
