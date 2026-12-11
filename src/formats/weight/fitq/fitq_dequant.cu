#include "fitq_kernels.cuh"
#include "gguf.hpp"

#include <algorithm>
#include <memory>

namespace tqllm::fitq {
namespace {

__device__ uint32_t decoded(const Mat & m, int row, int col) {
    switch (m.type) {
        case GGML_FITQ_T2:   return weight4<0>(m, row, col);
        case GGML_FITQ_T2P5: return weight4<1>(m, row, col);
        case GGML_FITQ_T3:   return weight4<2>(m, row, col);
        case GGML_FITQ_T3P5: return weight4<3>(m, row, col);
        case GGML_FITQ_T4:   return weight4<4>(m, row, col);
        case GGML_FITQ_T5:   return weight4<5>(m, row, col);
        case GGML_FITQ_T6:   return weight4<6>(m, row, col);
        default:           return weight4<7>(m, row, col);
    }
}

__global__ void fitq_dequant_input_k(Mat m, int block, int tile, int chunks, float gain, float * fp32, __half * half) {
    extern __shared__ float x[];
    const int row = blockIdx.x / chunks, col0 = (blockIdx.x % chunks) * tile;
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    const float scale = __half2float(static_cast<const __half *>(m.aux)[row]);
    for (int i = 4 * threadIdx.x; i < tile; i += 4 * blockDim.x) {
        const uint32_t q = decoded(m, row, col0 + i);
        for (int j = 0; j < 4; ++j) {
            const float norm = __fmul_rn(__fsub_rn(float((q >> (8 * j)) & 255), h.centre), h.unit);
            x[i + j] = __fmul_rn(__fmul_rn(norm, scale), gain);
        }
    }
    __syncthreads();
    fwht(x, tile, block);
    for (int i = threadIdx.x; i < tile; i += blockDim.x) {
        const size_t addr = size_t(row) * m.cols + col0 + i;
        const float value = block == 1 ? x[i] : signed_value(x[i], in_signs(h), col0 + i);
        if (half) half[addr] = __float2half_rn(value);
        else fp32[addr] = value;
    }
}

__global__ void fitq_dequant_output_k(Mat m, int block, float gain, float * fp32, __half * half) {
    extern __shared__ float x[];
    const int col = blockIdx.x % m.cols, row0 = (blockIdx.x / m.cols) * block;
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    for (int i = threadIdx.x; i < block; i += blockDim.x)
        x[i] = __fmul_rn(fp32[size_t(row0 + i) * m.cols + col], gain);
    __syncthreads();
    fwht(x, block, block);
    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        const size_t addr = size_t(row0 + i) * m.cols + col;
        const float value = signed_value(x[i], out_signs(h), output_sign_row(m, h, row0 + i));
        if (half) half[addr] = __float2half_rn(value);
        else fp32[addr] = value;
    }
}

void original(const Mat & m, float * scratch, __half * fp16, cudaStream_t s) {
    const int in = block_in(m.layout), out = block_out(m.layout);
    const int tile = std::max(16, in), chunks = m.cols / tile;
    fitq_dequant_input_k<<<m.rows * chunks, 128, size_t(tile) * sizeof(float), s>>>(
        m, in, tile, chunks, hadamard_scale(in), scratch, out == 1 ? fp16 : nullptr);
    check_cuda(cudaGetLastError());
    if (out > 1) {
        fitq_dequant_output_k<<<(m.rows / out) * m.cols, 128, size_t(out) * sizeof(float), s>>>(
            m, out, hadamard_scale(out), scratch, fp16);
        check_cuda(cudaGetLastError());
    }
}

// Standard WeightFormat callers consume the FP16 image. The FITQ A16 case
// (rot_in == 1) instead uses the original weight's BF16 high/low split.
template<bool Half>
__global__ void fitq_original_dot_k(Mat m, const void * weight, const void * in, void * out, A8OutMode mode) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, token = blockIdx.y;
    if (row >= m.rows) return;
    const size_t w0 = size_t(row) * m.cols, x0 = size_t(token) * m.cols;
    float hi_sum = 0, lo_sum = 0;
    for (int c = lane; c < m.cols; c += 32) {
        if constexpr (Half) {
            const auto * w = static_cast<const __half *>(weight), *x = static_cast<const __half *>(in);
            hi_sum = __fmaf_rn(__half2float(w[w0 + c]), __half2float(x[x0 + c]), hi_sum);
        } else {
            const float w = static_cast<const float *>(weight)[w0 + c];
            const float x = __bfloat162float(__float2bfloat16_rn(static_cast<const float *>(in)[x0 + c]));
            const float hi = __bfloat162float(__float2bfloat16_rn(w));
            const float lo = __bfloat162float(__float2bfloat16_rn(__fsub_rn(w, hi)));
            hi_sum = __fmaf_rn(hi, x, hi_sum);
            lo_sum = __fmaf_rn(lo, x, lo_sum);
        }
    }
    for (int step = 16; step > 0; step /= 2) {
        hi_sum = __fadd_rn(hi_sum, __shfl_xor_sync(0xffffffffu, hi_sum, step));
        if constexpr (!Half) lo_sum = __fadd_rn(lo_sum, __shfl_xor_sync(0xffffffffu, lo_sum, step));
    }
    if (lane == 0) {
        const size_t index = size_t(token) * m.rows + row;
        const float value = __fadd_rn(hi_sum, lo_sum);
        if (mode == A8OutMode::BF16) static_cast<__nv_bfloat16 *>(out)[index] = __float2bfloat16_rn(value);
        else if (mode == A8OutMode::BF16AsF32) static_cast<float *>(out)[index] = __bfloat162float(__float2bfloat16_rn(value));
        else if (mode == A8OutMode::F16FromBf16) static_cast<__half *>(out)[index] = __float2half(__bfloat162float(__float2bfloat16_rn(value)));
        else static_cast<float *>(out)[index] = value;
    }
}

} // namespace

void dequantize(const Mat & m, __half * out, cudaStream_t s) {
    if (block_out(m.layout) == 1) {
        original(m, nullptr, out, s);
    } else {
        Scratch scratch(size_t(m.rows) * m.cols * sizeof(float), s);
        original(m, scratch.as<float>(), out, s);
        scratch.release();
    }
}

void matmul_original(const Mat & m, const void * in, void * out, bool half_input, A8OutMode mode,
                     int tokens, cudaStream_t s, void * workspace) {
    if (tokens <= 0) return;
    const size_t weight_bytes = size_t(m.rows) * m.cols * (half_input ? sizeof(__half) : sizeof(float));
    std::unique_ptr<Scratch> owned;
    void * wptr = workspace;
    if (!wptr) {
        owned = std::make_unique<Scratch>(weight_bytes, s);
        wptr = owned->as<void>();
    }
    if (half_input) {
        dequantize(m, static_cast<__half *>(wptr), s);
    } else {
        original(m, static_cast<float *>(wptr), nullptr, s);
    }
    const size_t in_elem = half_input ? sizeof(__half) : sizeof(float);
    const size_t out_elem = (mode == A8OutMode::F32 || mode == A8OutMode::BF16AsF32) ? sizeof(float) : sizeof(__nv_bfloat16);
    for (int b = 0; b < tokens; b += kMaxGridY) {
        const int count = std::min(kMaxGridY, tokens - b);
        const dim3 grid((m.rows + 3) / 4, count);
        const void * in_p = static_cast<const char *>(in) + size_t(b) * m.cols * in_elem;
        void * out_p = static_cast<char *>(out) + size_t(b) * m.rows * out_elem;
        if (half_input) {
            fitq_original_dot_k<true><<<grid, 128, 0, s>>>(m, wptr, in_p, out_p, mode);
        } else {
            fitq_original_dot_k<false><<<grid, 128, 0, s>>>(m, wptr, in_p, out_p, mode);
        }
        check_cuda(cudaGetLastError());
    }
    if (owned) owned->release();
}

} // namespace tqllm::fitq
