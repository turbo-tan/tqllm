// GGML_MXFP4 (type 39) dense dequant and matvec CUDA kernels (sm_80+, guarded via require_mma).
#include "mxfp4_common.cuh"

#include <stdexcept>

namespace {

using namespace tqllm_cuda::mxfp4_detail;

__global__ void mxfp4_dequant_h_k(const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
                                  __half * __restrict__ out, size_t n_blocks) {
    for (size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x; b < n_blocks; b += size_t(gridDim.x) * blockDim.x) {
        const uint4 q = __ldg(reinterpret_cast<const uint4 *>(w + b * 16));
        const uint8_t * qb = reinterpret_cast<const uint8_t *>(&q);
        const float d = e8m0(__ldg(aux + b));
        __half * dst = out + b * 32;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t v = qb[j];
            dst[j] = __float2half(e2m1(v & 15u) * d);
            dst[16 + j] = __float2half(e2m1(v >> 4) * d);
        }
    }
}

template <int N, bool F32>
__global__ void mxfp4_matvec_k(const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
                               const __half * __restrict__ x, void * y, int rows, int k, int ldy) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int nb = k >> 5;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + size_t(row) * (size_t(k) >> 1));
    const uint8_t * sr = aux + size_t(row) * size_t(nb);
    float acc[N] = {};
    for (int b = lane; b < nb; b += 32) {
        const uint4 q = __ldg(wr + b);
        const float d = e8m0(__ldg(sr + b));
        __half2 wu[16];
        unpack32(q, wu);
        const int col = b << 5;
#pragma unroll
        for (int c = 0; c < N; ++c) acc[c] += dot32_unpacked(wu, d, x + size_t(c) * size_t(k) + col);
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if constexpr (F32) static_cast<float *>(y)[size_t(c) * size_t(ldy) + row] = v;
            else static_cast<__nv_bfloat16 *>(y)[size_t(c) * size_t(ldy) + row] = __float2bfloat16(v);
        }
    }
#endif
}

template <bool F32>
void launch_matvec(const uint8_t * w, const uint8_t * aux, const __half * x, void * y, int rows, int k, int n, cudaStream_t s, int ldy) {
    const dim3 grid(unsigned((rows + 3) / 4)), block(128);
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
}

}  // namespace

namespace tqllm_cuda {

void mxfp4_matvec(const void * w, const void * aux, const __half * x, void * y, bool f32_out,
                  int rows, int k, int n, cudaStream_t s, int ldy) {
    tqllm::require_mma("mxfp4_matvec");
    if (!w || !aux || !x || !y || rows <= 0 || k <= 0 || (k & 31) || n <= 0)
        throw std::invalid_argument("mxfp4_matvec: invalid shape");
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
    tqllm::require_mma("mxfp4_dequant_h");
    if (!w || !aux || !out || rows <= 0 || k <= 0 || (k & 31))
        throw std::invalid_argument("mxfp4_dequant_h: invalid shape");
    const size_t nb = size_t(rows) * size_t(k >> 5);
    const unsigned grid = unsigned(nb < 65535u * 256u ? (nb + 255u) / 256u : 65535u);
    mxfp4_dequant_h_k<<<grid, 256, 0, s>>>(static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), out, nb);
}

}  // namespace tqllm_cuda
