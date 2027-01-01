// Bit-exact layout transpose between row-major and column-major split GGML_MXFP4 matrices.
// Split from mxfp4_experts.cu so the PTX-free transpose compiles without MMA headers and builds in parallel.
#include "quant_kernels.cuh"

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace {

__global__ void __launch_bounds__(128) mxfp4_col_to_row_k(
        const uint8_t * __restrict__ src_w, const uint8_t * __restrict__ src_aux,
        uint8_t * __restrict__ dst_w, uint8_t * __restrict__ dst_aux,
        int rows, int cols) {
    alignas(16) __shared__ uint8_t smem[32][68];
    const int fb = int(blockIdx.x);
    const int r0 = int(blockIdx.y) * 128;
    const int n_r = min(128, rows - r0);
    const int tid = int(threadIdx.x);
    const int col_local = tid >> 2;
    const int chunk = tid & 3;
    const size_t col_stride = size_t(rows >> 1);
    const size_t row_stride = size_t(cols >> 1);
    const size_t nb = size_t(cols >> 5);

    if (chunk * 32 < n_r) {
        const uint4 v = __ldg(reinterpret_cast<const uint4 *>(
            src_w + size_t(fb * 32 + col_local) * col_stride + size_t((r0 >> 1) + chunk * 16)));
        uint32_t * sd = reinterpret_cast<uint32_t *>(&smem[col_local][chunk * 16]);
        sd[0] = v.x;
        sd[1] = v.y;
        sd[2] = v.z;
        sd[3] = v.w;
    }
    if (tid < n_r) {
        dst_aux[size_t(r0 + tid) * nb + size_t(fb)] = __ldg(src_aux + size_t(fb) * size_t(rows) + size_t(r0 + tid));
    }
    __syncthreads();

    if (tid < n_r) {
        const int r_chunk = tid >> 5;
        const int ri = tid & 31;
        const int bidx = r_chunk * 16 + (ri & 15);
        const bool hi = (ri >= 16);
        uint8_t out_b[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t b0 = smem[j][bidx];
            const uint8_t b1 = smem[16 + j][bidx];
            const uint8_t n0 = hi ? (b0 >> 4) : (b0 & 0x0Fu);
            const uint8_t n1 = hi ? (b1 >> 4) : (b1 & 0x0Fu);
            out_b[j] = uint8_t(n0 | (n1 << 4));
        }
        uint4 out_v;
        memcpy(&out_v, out_b, 16);
        *reinterpret_cast<uint4 *>(dst_w + size_t(r0 + tid) * row_stride + size_t(fb) * 16u) = out_v;
    }
}

__global__ void __launch_bounds__(128) mxfp4_row_to_col_k(
        const uint8_t * __restrict__ src_w, const uint8_t * __restrict__ src_aux,
        uint8_t * __restrict__ dst_w, uint8_t * __restrict__ dst_aux,
        int rows, int cols) {
    alignas(16) __shared__ uint8_t smem[128][20];
    const int fb = int(blockIdx.x);
    const int r0 = int(blockIdx.y) * 128;
    const int n_r = min(128, rows - r0);
    const int tid = int(threadIdx.x);
    const size_t col_stride = size_t(rows >> 1);
    const size_t row_stride = size_t(cols >> 1);
    const size_t nb = size_t(cols >> 5);

    if (tid < n_r) {
        const uint4 v = __ldg(reinterpret_cast<const uint4 *>(
            src_w + size_t(r0 + tid) * row_stride + size_t(fb) * 16u));
        uint32_t * sd = reinterpret_cast<uint32_t *>(&smem[tid][0]);
        sd[0] = v.x;
        sd[1] = v.y;
        sd[2] = v.z;
        sd[3] = v.w;
        dst_aux[size_t(fb) * size_t(rows) + size_t(r0 + tid)] = __ldg(src_aux + size_t(r0 + tid) * nb + size_t(fb));
    }
    __syncthreads();

    const int col_local = tid >> 2;
    const int chunk = tid & 3;
    if (chunk * 32 < n_r) {
        const int c_byte = col_local & 15;
        const bool c_hi = (col_local >= 16);
        uint8_t out_b[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t ba = smem[chunk * 32 + i][c_byte];
            const uint8_t bb = smem[chunk * 32 + 16 + i][c_byte];
            const uint8_t na = c_hi ? (ba >> 4) : (ba & 0x0Fu);
            const uint8_t nb_ = c_hi ? (bb >> 4) : (bb & 0x0Fu);
            out_b[i] = uint8_t(na | (nb_ << 4));
        }
        uint4 out_v;
        memcpy(&out_v, out_b, 16);
        *reinterpret_cast<uint4 *>(
            dst_w + size_t(fb * 32 + col_local) * col_stride + size_t((r0 >> 1) + chunk * 16)) = out_v;
    }
}

}  // namespace

namespace tqllm_cuda {

void mxfp4_col_to_row(const void * src_w, const void * src_aux, void * dst_w, void * dst_aux,
                      int rows, int cols, cudaStream_t s) {
    if (!src_w || !src_aux || !dst_w || !dst_aux || src_w == dst_w || src_aux == dst_aux ||
        rows <= 0 || cols <= 0 || (rows & 31) || (cols & 31))
        throw std::invalid_argument("mxfp4_col_to_row: invalid shape");
    if ((reinterpret_cast<uintptr_t>(src_w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(dst_w) & 15u) != 0)
        throw std::invalid_argument("mxfp4_col_to_row: w pointers must be 16-byte aligned");
    const dim3 grid(unsigned(cols >> 5), unsigned((rows + 127) / 128), 1u);
    mxfp4_col_to_row_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(src_w), static_cast<const uint8_t *>(src_aux),
        static_cast<uint8_t *>(dst_w), static_cast<uint8_t *>(dst_aux), rows, cols);
}

void mxfp4_row_to_col(const void * src_w, const void * src_aux, void * dst_w, void * dst_aux,
                      int rows, int cols, cudaStream_t s) {
    if (!src_w || !src_aux || !dst_w || !dst_aux || src_w == dst_w || src_aux == dst_aux ||
        rows <= 0 || cols <= 0 || (rows & 31) || (cols & 31))
        throw std::invalid_argument("mxfp4_row_to_col: invalid shape");
    if ((reinterpret_cast<uintptr_t>(src_w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(dst_w) & 15u) != 0)
        throw std::invalid_argument("mxfp4_row_to_col: w pointers must be 16-byte aligned");
    const dim3 grid(unsigned(cols >> 5), unsigned((rows + 127) / 128), 1u);
    mxfp4_row_to_col_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(src_w), static_cast<const uint8_t *>(src_aux),
        static_cast<uint8_t *>(dst_w), static_cast<uint8_t *>(dst_aux), rows, cols);
}

}  // namespace tqllm_cuda
