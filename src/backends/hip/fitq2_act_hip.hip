// Native AMD ROCm/HIP wave32 FITQ 2.0 activation, epilogue, and dequantization kernels.
#include "fitq2_hip.cuh"
#include "gguf.hpp"

#include <algorithm>

namespace tqllm::fitq {
namespace {

using namespace hip_detail;

template<class T, V2PreAct PreAct = V2PreAct::None>
__global__ void __launch_bounds__(128) fitq2_act_k(Mat m, const T * __restrict__ in, A8Act act, int tok0,
                                                   float clamp_scale) {
    const int nb = m.cols >> 7;
    const int b = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (b >= nb) return;
    const int tok = tok0 + int(blockIdx.y);
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    const uint8_t * signs = h.rot_in_log2 ? in_signs(h) : nullptr;
    v2_activate_block128<T, PreAct>(in + size_t(tok) * size_t(m.cols), b, nb, signs, act, tok,
                                    int(threadIdx.x) & 31, clamp_scale);
}

template<class T, V2PreAct PreAct = V2PreAct::None>
void launch_v2_activate(const Mat & m, const T * in, int tokens, A8Act act, cudaStream_t s,
                        float clamp_scale = 0.0f) {
    if (tokens <= 0) return;
    const int nb = m.cols >> 7;
    const unsigned gx = unsigned((uint64_t(nb) + 3u) / 4u);
    for (int tok0 = 0; tok0 < tokens; ) {
        const int ny = std::min(kMaxGridY, tokens - tok0);
        const dim3 grid(gx, unsigned(ny), 1u);
        v2_check_grid(grid, 128u, "fitq2_act");
        fitq2_act_k<T, PreAct><<<grid, 128, 0, s>>>(m, in, act, tok0, clamp_scale);
        tqllm_hip::check_launch("fitq2_act");
        tok0 += ny;
    }
}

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
        const float4 a4 = *reinterpret_cast<const float4 *>(accum + size_t(z) * stride_z + tok_base + size_t(r0));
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

template<int Code>
__device__ __forceinline__ uint32_t weight4_hip(const Mat & m, int row, int col) {
    const auto * w = static_cast<const uint32_t *>(m.p);
    if constexpr (Code == kFitqCodePlain8) {
        return w[(size_t(row) * size_t(m.cols) + size_t(col)) / 4u];
    } else {
        const size_t tile = size_t(col / 16) * size_t(m.rows / 16) + size_t(row / 16);
        return decode4<Code, 256>(w + tile * size_t(fitq_tile_words(Code)), 4 * (row % 16) + (col % 16) / 4);
    }
}

__device__ __forceinline__ uint32_t v2_decoded4(const Mat & m, int row, int col) {
    switch (m.type) {
        case GGML_FITQ2_PLAIN8: return weight4_hip<kFitqCodePlain8>(m, row, col);
        case GGML_FITQ2_FQ0P5:  return weight4_hip<kFitqCodeFq0p5>(m, row, col);
        case GGML_FITQ2_FQ0P75: return weight4_hip<kFitqCodeFq0p75>(m, row, col);
        case GGML_FITQ2_FQ1:    return weight4_hip<kFitqCodeFq1>(m, row, col);
        case GGML_FITQ2_FQ1P25: return weight4_hip<kFitqCodeFq1p25>(m, row, col);
        case GGML_FITQ2_FQ1P5:  return weight4_hip<kFitqCodeFq1p5>(m, row, col);
        case GGML_FITQ2_FQ1P75: return weight4_hip<kFitqCodeFq1p75>(m, row, col);
        case GGML_FITQ2_FQ2:    return weight4_hip<kFitqCodeFq2>(m, row, col);
        case GGML_FITQ2_FQ2P5:  return weight4_hip<kFitqCodeFq2p5>(m, row, col);
        case GGML_FITQ2_FQ3:    return weight4_hip<kFitqCodeFq3>(m, row, col);
        case GGML_FITQ2_FQ3P5:  return weight4_hip<kFitqCodeFq3p5>(m, row, col);
        case GGML_FITQ2_FQ4:    return weight4_hip<kFitqCodeFq4>(m, row, col);
        case GGML_FITQ2_FQ4P5:  return weight4_hip<kFitqCodeFq4p5>(m, row, col);
        case GGML_FITQ2_FQ5:    return weight4_hip<kFitqCodeFq5>(m, row, col);
        case GGML_FITQ2_FQ5P5:  return weight4_hip<kFitqCodeFq5p5>(m, row, col);
        case GGML_FITQ2_FQ6:    return weight4_hip<kFitqCodeFq6>(m, row, col);
        default: __builtin_trap(); return 0u;
    }
}

__global__ void __launch_bounds__(32) fitq2_dequant_input_k(
    Mat m, float * __restrict__ fp32, __half * __restrict__ half_out, int b0) {
    const int row = int(blockIdx.x);
    const int b = b0 + int(blockIdx.y);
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
        for (int j = 0; j < 4; ++j) half_out[addr + size_t(j)] = __float2half_rn(v[j]);
    } else {
        *reinterpret_cast<float4 *>(fp32 + addr) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

__global__ void __launch_bounds__(32) fitq2_dequant_output_k(
    Mat m, const float * __restrict__ fp32, __half * __restrict__ half_out, int rb0) {
    const int col = int(blockIdx.x);
    const int rb = rb0 + int(blockIdx.y);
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

}  // namespace

void v2_activate(const Mat & m, const float * x, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<float, V2PreAct::None>(m, x, tokens, act, s);
}

void v2_activate_clamped_relu_sqr(const Mat & m, const float * x, float clamp_scale, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<float, V2PreAct::ClampedReluSqr>(m, x, tokens, act, s, clamp_scale);
}

void v2_activate_h(const Mat & m, const __half * x, int tokens, A8Act act, cudaStream_t s) {
    launch_v2_activate<__half, V2PreAct::None>(m, x, tokens, act, s);
}

void v2_epilogue(const Mat & m, const float * accum, void * out, A8OutMode mode,
                 int tokens, int splits, cudaStream_t s) {
    if (tokens <= 0) return;
    const int rot_out = block_out(m.layout);
    const float gain = rot_out > 1 ? kV2Gain128 : 1.f;
    const int warps = (int64_t(tokens) * (m.rows >> 7) >= 328) ? 4 : 1;
    const unsigned rows_per_cta = unsigned(warps) * 128u;
    const unsigned gx = unsigned((uint64_t(m.rows) + rows_per_cta - 1u) / rows_per_cta);
    for (int tok0 = 0; tok0 < tokens; ) {
        const int ny = std::min(kMaxGridY, tokens - tok0);
        const dim3 grid(gx, unsigned(ny), 1u);
        v2_check_grid(grid, unsigned(warps * 32), "fitq2_epilogue");
        fitq2_epilogue_k<<<grid, unsigned(warps * 32), 0, s>>>(
            m, accum, out, mode, tokens, splits, rot_out, gain, tok0);
        tqllm_hip::check_launch("fitq2_epilogue");
        tok0 += ny;
    }
}

void v2_dequantize(const Mat & m, __half * out, cudaStream_t s) {
    if (m.rows <= 0 || m.cols <= 0) return;
    const int nb = m.cols >> 7;
    const int nrb = m.rows >> 7;
    const int rot_out = block_out(m.layout);
    auto run_input = [&](float * fp32, __half * half_dst) {
        for (int b0 = 0; b0 < nb; ) {
            const int ny = std::min(kMaxGridY, nb - b0);
            const dim3 grid(unsigned(m.rows), unsigned(ny), 1u);
            v2_check_grid(grid, 32u, "fitq2_dequant_input");
            fitq2_dequant_input_k<<<grid, 32, 0, s>>>(m, fp32, half_dst, b0);
            tqllm_hip::check_launch("fitq2_dequant_input");
            b0 += ny;
        }
    };
    if (rot_out == 1) {
        run_input(nullptr, out);
        return;
    }
    Scratch scratch(size_t(m.rows) * size_t(m.cols) * sizeof(float), s);
    run_input(scratch.as<float>(), nullptr);
    for (int rb0 = 0; rb0 < nrb; ) {
        const int ny = std::min(kMaxGridY, nrb - rb0);
        const dim3 grid(unsigned(m.cols), unsigned(ny), 1u);
        v2_check_grid(grid, 32u, "fitq2_dequant_output");
        fitq2_dequant_output_k<<<grid, 32, 0, s>>>(m, scratch.as<float>(), out, rb0);
        tqllm_hip::check_launch("fitq2_dequant_output");
        rb0 += ny;
    }
    scratch.release();
}

}  // namespace tqllm::fitq
