#include "qwen4exp_gemv.cuh"  // split from qwen4exp.cu: the R = 4 segmented launchers and the hyper-connection up projection + mix

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda {
TQ_GEMV_SEG_T(4, 1);
TQ_GEMV_SEG_T(4, 2);
TQ_GEMV_SEG_T(4, 3);
TQ_GEMV_SEG_T(4, 4);
TQ_GEMV_SEG_T(4, 5);
TQ_GEMV_SEG_T(4, 6);
TQ_GEMV_SEG_T(4, 7);
TQ_GEMV_SEG_T(4, 8);

// The hyper-connection up projection (fn_gemv_bf16_short_k: 8 lanes per row, the same per-row sums) and hc_mix in one launch:
// a block holds the 4 streams' rows of 8 columns, keeps their logits in shared memory and mixes them as mix_k does.
// mixed_h / mixed_b (optional): the FP16 / BF16 images of the mixed rows (what a conversion gives).
template<int T> __global__ void __launch_bounds__(256) hc_up_mix_k(const __nv_bfloat16 * w, const float * x, const float * norm, float * out,
                                                                   __half * outh, __nv_bfloat16 * outb, int h, int cols) {
    constexpr int c = 4;
    const int g = threadIdx.x / 8, sub = threadIdx.x & 7, stream = g / 8, j0 = blockIdx.x * 8, row = stream * h + j0 + g % 8;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    float sum[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.f;
#pragma unroll 4  // several columns' weight loads in flight (one accumulation order per sum, as short_k)
    for (int v = sub; v < cols / 8; v += 8) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xa = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v], xb = reinterpret_cast<const float4 *>(x + int64_t(t) * cols)[2 * v + 1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[t] += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[k]);
        }
    }
    __shared__ float lg[T][c][8];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        for (int d = 4; d; d >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], d);
        if (!sub) lg[t][stream][g % 8] = sum[t];
    }
    __syncthreads();
    if (threadIdx.x >= T * 8) return;
    const int t = threadIdx.x / 8, jj = threadIdx.x % 8, j = j0 + jj;
    float acc = 0.f;
    for (int st = 0; st < c; ++st) {
        const int64_t at = (int64_t(t) * c + st) * h + j;
        const float gate = 1.f / (1.f + expf(-lg[t][st][jj]));
        acc = __fadd_rn(acc, __fmul_rn(norm[at], gate));
    }
    const float v = acc / c; const int64_t o = int64_t(t) * h + j;
    out[o] = v; if (outh) outh[o] = __float2half_rn(v);
    if (outb) outb[o] = __float2bfloat16_rn(v);
}
__global__ void __launch_bounds__(128) hc_up_mix_r4_k(const __nv_bfloat16 * w, const float * x, const float * norm, float * out,
                                                        __half * outh, __nv_bfloat16 * outb, int h, int cols) {
    constexpr int c = 4;
    const int g = threadIdx.x / 8, sub = threadIdx.x & 7, stream = g / 4, j0 = blockIdx.x * 4, row = stream * h + j0 + (g & 3);
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(row) * cols);
    float sum = 0.f;
#pragma unroll 4
    for (int v = sub; v < cols / 8; v += 8) {
        const uint4 packed = wr[v];
        const __nv_bfloat16 * wv = reinterpret_cast<const __nv_bfloat16 *>(&packed);
        const float4 xa = reinterpret_cast<const float4 *>(x)[2 * v], xb = reinterpret_cast<const float4 *>(x)[2 * v + 1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += bf16_to_f32_fast(wv[k]) * f32_round_bf16_fast(xs[k]);
    }
    __shared__ float lg[c][4];
    for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (!sub) lg[stream][g & 3] = sum;
    __syncthreads();
    if (threadIdx.x >= 4) return;
    const int jj = threadIdx.x, j = j0 + jj;
    float acc = 0.f;
    for (int st = 0; st < c; ++st) {
        const int64_t at = int64_t(st) * h + j;
        const float gate = 1.f / (1.f + expf(-lg[st][jj]));
        acc = __fadd_rn(acc, __fmul_rn(norm[at], gate));
    }
    const float v = acc / c;
    out[j] = v; if (outh) outh[j] = __float2half_rn(v);
    if (outb) outb[j] = __float2bfloat16_rn(v);
}
bool hc_up_mix_bf16(const __nv_bfloat16 * w, const float * low, const float * norm, float * mixed, __half * mixed_h, __nv_bfloat16 * mixed_b,
                    int h, int c, int low_rows, int tokens, cudaStream_t s) {
    const int rows = h * c;  // fn_gemv_bf16_tokens' short-row path: !few, cols <= 512, rows >= 2048
    if (!w || !low || !norm || !mixed || c != 4 || h <= 0 || h % 8 || low_rows <= 0 || low_rows % 8 || low_rows > 512 || rows < 2048 ||
        tokens <= 0 || tokens > 8) return false;
    const unsigned g = unsigned(h / 8);
    switch (tokens) {
    case 1: hc_up_mix_r4_k<<<unsigned(h / 4), 128, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 2: hc_up_mix_k<2><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 3: hc_up_mix_k<3><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 4: hc_up_mix_k<4><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 5: hc_up_mix_k<5><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 6: hc_up_mix_k<6><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    case 7: hc_up_mix_k<7><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    default: hc_up_mix_k<8><<<g, 256, 0, s>>>(w, low, norm, mixed, mixed_h, mixed_b, h, low_rows); break;
    }
    return true;
}
}  // namespace tqllm_cuda
