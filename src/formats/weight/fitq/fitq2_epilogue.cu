#include "fitq2_kernels.cuh"

#include <algorithm>
#include <stdexcept>

namespace tqllm::fitq {
namespace {

// Register-shuffle epilogue for FITQ 2.0 (rows % 128 == 0, rot_out in {1, 128}, F32 row scales).
// One warp owns 128 rows (4 consecutive rows per lane), zero shared memory, zero CTA barriers.
__device__ __forceinline__ void v2_epilogue_block128(
    const FitqSlot & h, const float * __restrict__ scale, const float * __restrict__ accum, void * out,
    A8OutMode mode, size_t stride_z, size_t acc_base, size_t out_base, int r0, int splits, int rot_out,
    float gain, int lane) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
    for (int z = 0; z < splits; ++z) {
        const float4 a4 = *reinterpret_cast<const float4 *>(accum + size_t(z) * stride_z + acc_base + size_t(r0));
        acc.x = __fadd_rn(acc.x, a4.x);
        acc.y = __fadd_rn(acc.y, a4.y);
        acc.z = __fadd_rn(acc.z, a4.z);
        acc.w = __fadd_rn(acc.w, a4.w);
    }

    const float4 sc = *reinterpret_cast<const float4 *>(scale + r0);
    float v[4];
    v2_finish_block128(h, acc, sc, rot_out > 1, gain, r0, lane, v);
    v2_store_dense_out4(out, out_base + size_t(r0), v, mode);
}

__global__ void __launch_bounds__(128) fitq2_epilogue_k(
    Mat m, const float * __restrict__ accum, void * out, A8OutMode mode,
    int tokens, int splits, int rot_out, float gain, int tok0) {
    const int lane = int(threadIdx.x) & 31;
    const int token = tok0 + int(blockIdx.y);
    const int row0 = (int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5)) * 128;
    if (row0 >= m.rows) return;
    const size_t tok_base = size_t(token) * size_t(m.rows);
    v2_epilogue_block128(*static_cast<const FitqSlot *>(m.meta), static_cast<const float *>(m.aux),
                         accum, out, mode, size_t(tokens) * size_t(m.rows), tok_base, tok_base,
                         row0 + (lane << 2), splits, rot_out, gain, lane);
}

__global__ void __launch_bounds__(128) fitq2_epilogue_grouped_k(
    V2PtrTable metas, V2PtrTable auxs, int rows, int groups, const float * __restrict__ accum, void * out,
    A8OutMode mode, int tokens, int splits, int rot_out, float gain) {
    const int lane = int(threadIdx.x) & 31;
    const int g = int(blockIdx.y);
    const int token = int(blockIdx.z);
    const int row0 = (int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5)) * 128;
    if (row0 >= rows) return;
    v2_epilogue_block128(*static_cast<const FitqSlot *>(v2_pick_ptr(metas, g)),
                         static_cast<const float *>(v2_pick_ptr(auxs, g)),
                         accum, out, mode,
                         size_t(groups) * size_t(tokens) * size_t(rows),
                         (size_t(g) * size_t(tokens) + size_t(token)) * size_t(rows),
                         (size_t(token) * size_t(groups) + size_t(g)) * size_t(rows),
                         row0 + (lane << 2), splits, rot_out, gain, lane);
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

void v2_epilogue_grouped(const V2DenseSlices & slices, int rows, const float * accum, void * out,
                         A8OutMode mode, int tokens, int splits, int rot_out, cudaStream_t s) {
    if (tokens <= 0) return;
    if (rows <= 0 || (rows & 127) != 0 || slices.groups < 2 || slices.groups > kV2MaxGroupedSlices ||
        tokens > 8 || splits <= 0)
        throw std::invalid_argument("FITQ2 epilogue_grouped: invalid rows, groups, tokens, or splits");
    for (int g = 0; g < slices.groups; ++g) {
        if (!slices.meta.ptr[g] || !slices.aux.ptr[g])
            throw std::invalid_argument("FITQ2 epilogue_grouped: null slice ptr");
    }
    const float gain = rot_out > 1 ? kV2Gain128 : 1.f;
    const int warps = (int64_t(tokens) * int64_t(slices.groups) * (rows >> 7) >= 328) ? 4 : 1;
    const uint64_t rows_per_cta = uint64_t(warps) * 128u;
    const unsigned gx = unsigned((uint64_t(rows) + rows_per_cta - 1u) / rows_per_cta);
    fitq2_epilogue_grouped_k<<<dim3(gx, unsigned(slices.groups), unsigned(tokens)), warps * 32, 0, s>>>(
        slices.meta, slices.aux, rows, slices.groups, accum, out, mode, tokens, splits, rot_out, gain);
    check_cuda(cudaGetLastError());
}

int v2_dense_decode_splits(int rows, int cols, int tokens, bool plain8) noexcept {
    return plan_v2_dense_mma(rows, cols, tokens, plain8).splits;
}

} // namespace tqllm::fitq
