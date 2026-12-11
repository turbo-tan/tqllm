#include "fitq_kernels.cuh"

#include <algorithm>

namespace tqllm::fitq {
namespace {

__device__ __forceinline__ void store_out(void * out, size_t idx, float value, A8OutMode mode) {
    switch (mode) {
        case A8OutMode::F32:         static_cast<float *>(out)[idx] = value; break;
        case A8OutMode::BF16:        static_cast<__nv_bfloat16 *>(out)[idx] = __float2bfloat16_rn(value); break;
        case A8OutMode::BF16AsF32:   static_cast<float *>(out)[idx] = __bfloat162float(__float2bfloat16_rn(value)); break;
        case A8OutMode::F16FromBf16: static_cast<__half *>(out)[idx] = __float2half_rn(__bfloat162float(__float2bfloat16_rn(value))); break;
    }
}

// Fast register-shuffle epilogue for block_out <= 128 (all real FITQ matrices: 1 or 128).
// One warp handles 128 rows (4 consecutive rows per lane), zero shared memory, zero CTA barriers.
__global__ void fitq_epilogue_reg_k(Mat m, A8Act act, const int * __restrict__ sums, void * out, A8OutMode mode,
                                    int tokens, int splits, int block, float gain) {
    const int lane = threadIdx.x & 31;
    const int token = blockIdx.y;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 128;
    if (row0 >= m.rows) return;
    const auto & h = *static_cast<const FitqSlot *>(m.meta);

    int total = 0;
    if (h.code != 7) {
        const int ns = sum_stride(m.cols);
        const int * sptr = act.sum + size_t(token) * ns;
        for (int i = lane; i < ns; i += 32) total += __ldg(sptr + i);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
    }

    const float step = __fdiv_rn(__ldg(act.amax + token), 127.f);
    const auto * scale = static_cast<const __half *>(m.aux);
    const size_t stride_z = size_t(tokens) * m.rows;
    const size_t tok_base = size_t(token) * m.rows;
    const int r0 = row0 + (lane << 2);
    const bool vec_in = (r0 + 3 < m.rows) && ((m.rows & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(sums) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(scale) & 7u) == 0);

    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (vec_in) {
        int acc[4] = {0, 0, 0, 0};
        for (int z = 0; z < splits; ++z) {
            const int4 a4 = *reinterpret_cast<const int4 *>(sums + size_t(z) * stride_z + tok_base + r0);
            acc[0] += a4.x; acc[1] += a4.y; acc[2] += a4.z; acc[3] += a4.w;
        }
        const uint2 sc2 = *reinterpret_cast<const uint2 *>(scale + r0);
        const __half2 h0 = *reinterpret_cast<const __half2 *>(&sc2.x);
        const __half2 h1 = *reinterpret_cast<const __half2 *>(&sc2.y);
        const float sc[4] = {__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1)};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = __fmul_rn(scaled_dot(h, acc[i], total, step, sc[i]), gain);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + i;
            if (r < m.rows) {
                int acc = 0;
                for (int z = 0; z < splits; ++z) acc += sums[size_t(z) * stride_z + tok_base + r];
                v[i] = __fmul_rn(scaled_dot(h, acc, total, step, __half2float(scale[r])), gain);
            }
        }
    }

    if (block > 1) fwht_warp_le128(v[0], v[1], v[2], v[3], lane, block);

    if (block > 1) {
        const uint8_t * signs = out_signs(h);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (r0 + i < m.rows) v[i] = signed_value(v[i], signs, output_sign_row(m, h, r0 + i));
        }
    }

    const bool vec_out = (r0 + 3 < m.rows) && ((m.rows & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0);
    if (vec_out && mode == A8OutMode::F32) {
        *reinterpret_cast<float4 *>(static_cast<float *>(out) + tok_base + r0) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (vec_out && mode == A8OutMode::BF16AsF32) {
        *reinterpret_cast<float4 *>(static_cast<float *>(out) + tok_base + r0) = make_float4(
            __bfloat162float(__float2bfloat16_rn(v[0])), __bfloat162float(__float2bfloat16_rn(v[1])),
            __bfloat162float(__float2bfloat16_rn(v[2])), __bfloat162float(__float2bfloat16_rn(v[3])));
    } else if (vec_out && mode == A8OutMode::BF16) {
        __nv_bfloat162 b0(__float2bfloat16_rn(v[0]), __float2bfloat16_rn(v[1]));
        __nv_bfloat162 b1(__float2bfloat16_rn(v[2]), __float2bfloat16_rn(v[3]));
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t *>(&b0);
        u.y = *reinterpret_cast<const uint32_t *>(&b1);
        *reinterpret_cast<uint2 *>(static_cast<__nv_bfloat16 *>(out) + tok_base + r0) = u;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (r0 + i < m.rows) store_out(out, tok_base + r0 + i, v[i], mode);
        }
    }
}

__global__ void fitq_epilogue_k(Mat m, A8Act act, const int * sums, void * out, A8OutMode mode,
                                int tokens, int splits, int tile, int block, float gain) {
    extern __shared__ float rotated[];
    __shared__ int total;
    const int token = blockIdx.y, row0 = blockIdx.x * tile;
    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    if (threadIdx.x == 0) {
        int sum = 0;
        if (h.code != 7)
            for (int i = 0; i < sum_stride(m.cols); ++i) sum += act.sum[size_t(token) * sum_stride(m.cols) + i];
        total = sum;
    }
    __syncthreads();
    const float step = __fdiv_rn(act.amax[token], 127.f);
    const auto * scale = static_cast<const __half *>(m.aux);
    const size_t base = size_t(token) * m.rows + row0;
    for (int i = threadIdx.x; i < tile; i += blockDim.x) {
        float value = 0;
        if (row0 + i < m.rows) {
            int acc = 0;
            for (int z = 0; z < splits; ++z) acc += sums[size_t(z) * tokens * m.rows + base + i];
            value = scaled_dot(h, acc, total, step, __half2float(scale[row0 + i]));
        }
        rotated[i] = __fmul_rn(value, gain);
    }
    __syncthreads();
    fwht(rotated, tile, block);
    for (int i = threadIdx.x; i < tile && row0 + i < m.rows; i += blockDim.x) {
        const float value = block == 1 ? rotated[i] : signed_value(rotated[i], out_signs(h), output_sign_row(m, h, row0 + i));
        store_out(out, base + i, value, mode);
    }
}

} // namespace

void epilogue_mode(const Mat & m, A8Act act, const int * acc, void * out, A8OutMode mode,
                   int tokens, int splits, cudaStream_t s) {
    const int block = block_out(m.layout);
    if (block <= 128) {
        const int warps = tokens <= 4 ? 1 : 4;
        const int rows_per_cta = warps * 128;
        fitq_epilogue_reg_k<<<dim3((m.rows + rows_per_cta - 1) / rows_per_cta, tokens), warps * 32, 0, s>>>(
            m, act, acc, out, mode, tokens, splits, block, hadamard_scale(block));
        check_cuda(cudaGetLastError());
        return;
    }
    const int tile = std::max(128, block);
    fitq_epilogue_k<<<dim3((m.rows + tile - 1) / tile, tokens), 128, size_t(tile) * sizeof(float), s>>>(
        m, act, acc, out, mode, tokens, splits, tile, block, hadamard_scale(block));
    check_cuda(cudaGetLastError());
}

void epilogue(const Mat & m, A8Act act, const int * acc, void * out, bool bf16,
              int tokens, int splits, cudaStream_t s) {
    epilogue_mode(m, act, acc, out, bf16 ? A8OutMode::BF16 : A8OutMode::F32, tokens, splits, s);
}

} // namespace tqllm::fitq
