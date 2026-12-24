#include "fitq2_kernels.cuh"

#include <algorithm>

namespace tqllm::fitq {
namespace {

// Register-shuffle epilogue for FITQ 2.0 (m.rows % 128 == 0, rot_out in {1, 128}, F32 row scales).
// One warp owns 128 rows (4 consecutive rows per lane), zero shared memory, zero CTA barriers.
__global__ void __launch_bounds__(128) fitq2_epilogue_k(
    Mat m, const float * __restrict__ accum, void * out, A8OutMode mode,
    int tokens, int splits, int rot_out, float gain, int tok0) {
    const int lane = int(threadIdx.x) & 31;
    const int token = tok0 + int(blockIdx.y);
    const int row0 = (int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5)) * 128;
    if (row0 >= m.rows) return;

    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    const auto * scale = static_cast<const float *>(m.aux);
    const size_t stride_z = size_t(tokens) * size_t(m.rows);
    const size_t tok_base = size_t(token) * size_t(m.rows);
    const int r0 = row0 + (lane << 2);

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int z = 0; z < splits; ++z) {
        const float4 a4 = *reinterpret_cast<const float4 *>(accum + size_t(z) * stride_z + tok_base + r0);
        acc.x = __fadd_rn(acc.x, a4.x);
        acc.y = __fadd_rn(acc.y, a4.y);
        acc.z = __fadd_rn(acc.z, a4.z);
        acc.w = __fadd_rn(acc.w, a4.w);
    }

    const float4 sc = *reinterpret_cast<const float4 *>(scale + r0);
    float v[4];
    v2_finish_block128(h, acc, sc, rot_out > 1, gain, r0, lane, v);
    v2_store_dense_out4(out, tok_base + size_t(r0), v, mode);
}

} // namespace

void v2_epilogue(const Mat & m, const float * accum, void * out, A8OutMode mode,
                 int tokens, int splits, cudaStream_t s) {
    if (tokens <= 0) return;
    const int rot_out = block_out(m.layout);
    const float gain = rot_out > 1 ? kV2Gain128 : 1.f;
    const int warps = (int64_t(tokens) * (m.rows >> 7) >= 328) ? 4 : 1;
    const int rows_per_cta = warps * 128;
    const int gx = (m.rows + rows_per_cta - 1) / rows_per_cta;
    for (int tok0 = 0; tok0 < tokens; tok0 += kMaxGridY) {
        const int ny = std::min(kMaxGridY, tokens - tok0);
        fitq2_epilogue_k<<<dim3(gx, ny), warps * 32, 0, s>>>(m, accum, out, mode, tokens, splits, rot_out, gain, tok0);
    }
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
