// Native AMD ROCm/HIP wave32 FP32 TN SGEMM fast path for tall-skinny / small-output shapes.
// ROCm 7.1 rocBLAS launches a single large output tile per CU without split-K for small (m, n) with
// long K (e.g. 24x39x20480 takes ~1.06 ms on R9700 vs ~0.010 ms with warp-level K-splitting).
// Zero external workspace, 0 B scratch spill on gfx1100/gfx1201, deterministic, and graph-capture safe.
#include "blas_sgemm_hip.hpp"
#include "hip_device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tqllm_hip_blas {
namespace {

constexpr int64_t kMaxFastMN = 131072;
static_assert(tqllm_hip::pad_grid_x_value(uint64_t((kMaxFastMN + 3) / 4)) <= 65535u);

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, v, off);
    }
    return v;
}

// Computes C[m, n] = alpha * A^T * B + beta * C (column-major: A is k x m with lda, B is k x n with ldb).
// Each CTA of NW wave32 warps owns one (TM x TN) output tile and splits K across all NW*32 lanes,
// reducing deterministically through LDS before writing C.
template <int TM, int TN, int NW>
__global__ void __launch_bounds__(NW * 32)
sgemm_tn_k(int m, int n, int k, float alpha,
           const float * __restrict__ A, int lda,
           const float * __restrict__ B, int ldb,
           float beta, float * __restrict__ C, int ldc) {
    static_assert(TM * TN <= NW * 32);
    const int i0 = int(blockIdx.x) * TM;
    const int j0 = int(blockIdx.y) * TN;
    const int mi = min(TM, m - i0);
    const int nj = min(TN, n - j0);
    if (mi <= 0 || nj <= 0) return;  // Also guards RDNA4 pad_grid_x_value padding CTAs.

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float * a_ptr[TM];
    const float * b_ptr[TN];
#pragma unroll
    for (int r = 0; r < TM; ++r) {
        a_ptr[r] = A + size_t(i0 + (r < mi ? r : 0)) * size_t(lda);
    }
#pragma unroll
    for (int c = 0; c < TN; ++c) {
        b_ptr[c] = B + size_t(j0 + (c < nj ? c : 0)) * size_t(ldb);
    }

    float acc[TM][TN] = {};

    const bool vec_ok =
        ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u) &&
        ((lda & 3) == 0) && ((ldb & 3) == 0);

    const uint32_t k4 = vec_ok ? (uint32_t(k) >> 2) : 0u;
    const uint32_t stride = uint32_t(NW * 32);

    for (uint32_t p4 = uint32_t(tid); p4 < k4; p4 += stride) {
        float4 av[TM], bv[TN];
#pragma unroll
        for (int r = 0; r < TM; ++r) {
            __builtin_memcpy(&av[r], __builtin_assume_aligned(a_ptr[r] + size_t(p4) * 4u, 16), sizeof(av[r]));
        }
#pragma unroll
        for (int c = 0; c < TN; ++c) {
            __builtin_memcpy(&bv[c], __builtin_assume_aligned(b_ptr[c] + size_t(p4) * 4u, 16), sizeof(bv[c]));
        }
#pragma unroll
        for (int r = 0; r < TM; ++r) {
#pragma unroll
            for (int c = 0; c < TN; ++c) {
                acc[r][c] = fmaf(av[r].x, bv[c].x, acc[r][c]);
                acc[r][c] = fmaf(av[r].y, bv[c].y, acc[r][c]);
                acc[r][c] = fmaf(av[r].z, bv[c].z, acc[r][c]);
                acc[r][c] = fmaf(av[r].w, bv[c].w, acc[r][c]);
            }
        }
    }

    const uint32_t k_tail = k4 << 2;
    for (uint32_t p = k_tail + uint32_t(tid); p < uint32_t(k); p += stride) {
        float av[TM], bv[TN];
#pragma unroll
        for (int r = 0; r < TM; ++r) av[r] = a_ptr[r][p];
#pragma unroll
        for (int c = 0; c < TN; ++c) bv[c] = b_ptr[c][p];
#pragma unroll
        for (int r = 0; r < TM; ++r) {
#pragma unroll
            for (int c = 0; c < TN; ++c) {
                acc[r][c] = fmaf(av[r], bv[c], acc[r][c]);
            }
        }
    }

    __shared__ float smem[NW][TM * TN];
#pragma unroll
    for (int r = 0; r < TM; ++r) {
#pragma unroll
        for (int c = 0; c < TN; ++c) {
            const float s = warp_sum32(acc[r][c]);
            if (lane == 0) smem[warp][r * TN + c] = s;
        }
    }
    __syncthreads();

    if (tid < TM * TN) {
        const int r = tid / TN;
        const int c = tid % TN;
        if (r < mi && c < nj) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) sum += smem[w][tid];
            const size_t idx = size_t(j0 + c) * size_t(ldc) + size_t(i0 + r);
            if (beta == 0.0f) C[idx] = alpha * sum;
            else C[idx] = alpha * sum + beta * C[idx];
        }
    }
}

}  // namespace

std::optional<hipblasStatus_t> try_tn_sgemm(
    cudaStream_t stream, hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k, const float * alpha,
    const float * A, int lda, const float * B, int ldb,
    const float * beta, float * C, int ldc) noexcept {
    if (transa != HIPBLAS_OP_T || transb != HIPBLAS_OP_N) return std::nullopt;
    if (!alpha || !beta || !A || !B || !C) return std::nullopt;
    // Below k=256 (64 float4s), K-splitting across 128-256 lanes under-fills waves and rocBLAS is already fast.
    if (m <= 0 || n <= 0 || k < 256 || lda < k || ldb < k || ldc < m) return std::nullopt;
    const float a_val = *alpha;
    const float b_val = *beta;
    if (a_val == 0.0f || !std::isfinite(a_val) || !std::isfinite(b_val)) return std::nullopt;

    // Stay strictly inside the tall-skinny / small-output envelope where register-tiled K-split beats rocBLAS:
    // - m * n <= 131072 and m * n <= 64 * k (keeps arithmetic intensity below rocBLAS's LDS-tiled crossover)
    // - m <= 2048 or n <= 8 (avoids re-reading L2-exceeding weight matrices many times)
    const int64_t mn = int64_t(m) * int64_t(n);
    if (mn > kMaxFastMN || mn > int64_t(k) * 64 || (m > 2048 && n > 8)) return std::nullopt;

    // Surface pre-existing sticky HIP errors before launch so the post-launch hipGetLastError() never consumes them.
    if (hipPeekAtLastError() != hipSuccess) return HIPBLAS_STATUS_EXECUTION_FAILED;

    const unsigned gx_raw = unsigned((m + 3) / 4);
    const unsigned gy48 = unsigned((n + 7) / 8);
    // Use 4x4_w8 when n <= 4 (avoids wasting half a 4x8 tile) or when <= 48 4x8 CTAs would under-saturate
    // 64-96 CU RDNA3/RDNA4 GPUs (4x4_w8 doubles both N-tiles and K-split warps per CTA).
    const bool use_4x4 = (n <= 4) || (uint64_t(gx_raw) * uint64_t(gy48) <= 48u);
    const unsigned gx = unsigned(tqllm_hip::pad_grid_x_value(gx_raw));
    const unsigned gy = use_4x4 ? unsigned((n + 3) / 4) : gy48;
    const dim3 grid{gx, gy, 1u};
    if (use_4x4) {
        sgemm_tn_k<4, 4, 8><<<grid, 256, 0, stream>>>(m, n, k, a_val, A, lda, B, ldb, b_val, C, ldc);
    } else {
        sgemm_tn_k<4, 8, 4><<<grid, 128, 0, stream>>>(m, n, k, a_val, A, lda, B, ldb, b_val, C, ldc);
    }
    const hipError_t err = hipGetLastError();
    return (err == hipSuccess) ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_EXECUTION_FAILED;
}

}  // namespace tqllm_hip_blas
