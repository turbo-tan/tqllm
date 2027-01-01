// Native AMD ROCm/HIP wave32 dense GGML_MXFP4 (type 39) dequant and matvec kernels (RDNA3 / RDNA4).
#include "mxfp4_hip.cuh"
#include "device_caps.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {

using namespace tqllm_hip::mxfp4;

__global__ void mxfp4_dequant_h_k(const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
                                  __half * __restrict__ out, size_t n_blocks) {
    for (size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x; b < n_blocks; b += size_t(gridDim.x) * blockDim.x) {
        const uint4 q = *reinterpret_cast<const uint4 *>(w + b * 16u);
        const uint8_t * qb = reinterpret_cast<const uint8_t *>(&q);
        const float d = e8m0(aux[b]);
        __half * dst = out + b * 32u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t v = qb[j];
            dst[j] = __float2half_rn(e2m1(v & 15u) * d);
            dst[16 + j] = __float2half_rn(e2m1(v >> 4) * d);
        }
    }
}

template <int N, bool F32>
__global__ void __launch_bounds__(128) mxfp4_matvec_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, void * __restrict__ y, int rows, int k, int ldy
) {
    __shared__ float s_lut[16];
    init_e2m1_lds(s_lut);
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    if (row >= rows) return;
    const int nb = k >> 5;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + size_t(row) * (size_t(k) >> 1));
    const uint8_t * sr = aux + size_t(row) * size_t(nb);
    float acc[N] = {};
    for (int b = lane; b < nb; b += 32) {
        const float d = e8m0(sr[b]);
        float wu[32];
        unpack32_f32(wr[b], s_lut, wu);
        const int col = b << 5;
#pragma unroll
        for (int c = 0; c < N; ++c) acc[c] = dot32_unpacked_acc(wu, d, x + size_t(c) * size_t(k) + col, acc[c]);
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, o);
        if (lane == 0) {
            const size_t idx = size_t(c) * size_t(ldy) + size_t(row);
            if constexpr (F32) static_cast<float *>(y)[idx] = v;
            else static_cast<__nv_bfloat16 *>(y)[idx] = __float2bfloat16_rn(v);
        }
    }
}

template <bool F32>
void launch_matvec(const uint8_t * w, const uint8_t * aux, const __half * x, void * y,
                   int rows, int k, int n, cudaStream_t s, int ldy) {
    const uint64_t gx = (uint64_t(rows) + 3u) / 4u;
    if (gx * 128u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument("mxfp4_matvec: launch grid.x * block.x overflows uint32");
    const dim3 grid{static_cast<unsigned>(gx)}, block{128u};
    switch (n) {
        case 1: mxfp4_matvec_k<1, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 2: mxfp4_matvec_k<2, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 3: mxfp4_matvec_k<3, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 4: mxfp4_matvec_k<4, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 5: mxfp4_matvec_k<5, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 6: mxfp4_matvec_k<6, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 7: mxfp4_matvec_k<7, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        case 8: mxfp4_matvec_k<8, F32><<<grid, block, 0, s>>>(w, aux, x, y, rows, k, ldy); break;
        default: throw std::invalid_argument("mxfp4_matvec: batch width out of range");
    }
    tqllm_hip::check_launch("mxfp4_matvec");
}

}  // namespace

namespace tqllm_cuda {

void mxfp4_matvec(const void * w, const void * aux, const __half * x, void * y, bool f32_out,
                  int rows, int k, int n, cudaStream_t s, int ldy) {
    tqllm::require_bf16("mxfp4_matvec");
    if (!w || !aux || !x || !y || rows <= 0 || k <= 0 || (k & 31) || n <= 0)
        throw std::invalid_argument("mxfp4_matvec: invalid shape");
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument("mxfp4_matvec: w and x must be 16-byte aligned");
    if (ldy < 0 || (ldy > 0 && ldy < rows))
        throw std::invalid_argument("mxfp4_matvec: invalid ldy");
    if (!ldy) ldy = rows;
    const auto * wp = static_cast<const uint8_t *>(w);
    const auto * ap = static_cast<const uint8_t *>(aux);
    for (int c = 0; c < n; c += 8) {
        const int b = (n - c < 8) ? (n - c) : 8;
        void * yc = f32_out ? static_cast<void *>(static_cast<float *>(y) + size_t(c) * size_t(ldy))
                            : static_cast<void *>(static_cast<__nv_bfloat16 *>(y) + size_t(c) * size_t(ldy));
        if (f32_out) launch_matvec<true>(wp, ap, x + size_t(c) * size_t(k), yc, rows, k, b, s, ldy);
        else launch_matvec<false>(wp, ap, x + size_t(c) * size_t(k), yc, rows, k, b, s, ldy);
    }
}

void mxfp4_dequant_h(const void * w, const void * aux, __half * out, int rows, int k, cudaStream_t s) {
    tqllm::require_bf16("mxfp4_dequant_h");
    if (!w || !aux || !out || rows <= 0 || k <= 0 || (k & 31))
        throw std::invalid_argument("mxfp4_dequant_h: invalid shape");
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0)
        throw std::invalid_argument("mxfp4_dequant_h: w must be 16-byte aligned");
    const size_t nb = size_t(rows) * size_t(k >> 5);
    const unsigned grid = unsigned(nb < 65535u * 256u ? (nb + 255u) / 256u : 65535u);
    mxfp4_dequant_h_k<<<grid, 256, 0, s>>>(static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), out, nb);
    tqllm_hip::check_launch("mxfp4_dequant_h");
}

}  // namespace tqllm_cuda
