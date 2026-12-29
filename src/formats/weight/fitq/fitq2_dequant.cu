#include "fitq2_kernels.cuh"
#include "gguf.hpp"

namespace tqllm::fitq {
namespace {

__device__ __forceinline__ uint32_t v2_decoded4(const Mat & m, int row, int col) {
    switch (m.type) {
        case GGML_FITQ2_PLAIN8: return weight4<kFitqCodePlain8>(m, row, col);
        case GGML_FITQ2_FQ0P5:  return weight4<kFitqCodeFq0p5>(m, row, col);
        case GGML_FITQ2_FQ0P75: return weight4<kFitqCodeFq0p75>(m, row, col);
        case GGML_FITQ2_FQ1:    return weight4<kFitqCodeFq1>(m, row, col);
        case GGML_FITQ2_FQ1P25: return weight4<kFitqCodeFq1p25>(m, row, col);
        case GGML_FITQ2_FQ1P5:  return weight4<kFitqCodeFq1p5>(m, row, col);
        case GGML_FITQ2_FQ1P75: return weight4<kFitqCodeFq1p75>(m, row, col);
        case GGML_FITQ2_FQ2:    return weight4<kFitqCodeFq2>(m, row, col);
        case GGML_FITQ2_FQ2P5:  return weight4<kFitqCodeFq2p5>(m, row, col);
        case GGML_FITQ2_FQ3:    return weight4<kFitqCodeFq3>(m, row, col);
        case GGML_FITQ2_FQ3P5:  return weight4<kFitqCodeFq3p5>(m, row, col);
        case GGML_FITQ2_FQ4:    return weight4<kFitqCodeFq4>(m, row, col);
        case GGML_FITQ2_FQ4P5:  return weight4<kFitqCodeFq4p5>(m, row, col);
        case GGML_FITQ2_FQ5:    return weight4<kFitqCodeFq5>(m, row, col);
        case GGML_FITQ2_FQ5P5:  return weight4<kFitqCodeFq5p5>(m, row, col);
        case GGML_FITQ2_FQ6:    return weight4<kFitqCodeFq6>(m, row, col);
        default: asm("trap;"); return 0u;
    }
}

// One warp decodes one 128-column block of one output row, applies F32 row scale + optional FWHT-128 + in_signs.
__global__ void __launch_bounds__(32) fitq2_dequant_input_k(Mat m, float * __restrict__ fp32, __half * __restrict__ half_out) {
    const int row = int(blockIdx.x);
    const int b = int(blockIdx.y);
    const int lane = int(threadIdx.x) & 31;
    const int col0 = (b << 7) + (lane << 2);

    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    const bool has_rot_in = h.rot_in_log2 != 0u;
    const float gain = has_rot_in ? kV2Gain128 : 1.f;
    const float scale = static_cast<const float *>(m.aux)[row];
    const uint32_t q = v2_decoded4(m, row, col0);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float norm = __fmul_rn(__fsub_rn(float((q >> (8 * j)) & 255u), h.centre), h.unit);
        v[j] = __fmul_rn(__fmul_rn(norm, scale), gain);
    }
    if (has_rot_in) {
        fwht_warp_128(v[0], v[1], v[2], v[3], lane);
        v2_apply_signs4(v, in_signs(h), col0);
    }

    const size_t addr = size_t(row) * size_t(m.cols) + size_t(col0);
    if (half_out) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) half_out[addr + j] = __float2half_rn(v[j]);
    } else {
        *reinterpret_cast<float4 *>(fp32 + addr) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// One warp reconstructs one 128-row output block of one column via FWHT-128 + out_signs.
__global__ void __launch_bounds__(32) fitq2_dequant_output_k(Mat m, const float * __restrict__ fp32, __half * __restrict__ half_out) {
    const int col = int(blockIdx.x);
    const int rb = int(blockIdx.y);
    const int lane = int(threadIdx.x) & 31;
    const int r0 = (rb << 7) + (lane << 2);

    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __fmul_rn(fp32[size_t(r0 + j) * size_t(m.cols) + size_t(col)], kV2Gain128);
    }
    fwht_warp_128(v[0], v[1], v[2], v[3], lane);
    v2_apply_signs4(v, out_signs(h), r0);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        half_out[size_t(r0 + j) * size_t(m.cols) + size_t(col)] = __float2half_rn(v[j]);
    }
}

} // namespace

void v2_dequantize(const Mat & m, __half * out, cudaStream_t s) {
    const int nb = m.cols >> 7;
    const int rot_out = block_out(m.layout);
    if (rot_out == 1) {
        fitq2_dequant_input_k<<<dim3(m.rows, nb), 32, 0, s>>>(m, nullptr, out);
        check_cuda(cudaGetLastError());
        return;
    }
    Scratch scratch(size_t(m.rows) * size_t(m.cols) * sizeof(float), s);
    fitq2_dequant_input_k<<<dim3(m.rows, nb), 32, 0, s>>>(m, scratch.as<float>(), nullptr);
    check_cuda(cudaGetLastError());
    fitq2_dequant_output_k<<<dim3(m.cols, m.rows >> 7), 32, 0, s>>>(m, scratch.as<float>(), out);
    check_cuda(cudaGetLastError());
    scratch.release();
}

} // namespace tqllm::fitq
