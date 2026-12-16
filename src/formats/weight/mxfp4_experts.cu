// GGML_MXFP4 (type 39) routed-expert matvec and dedup CUDA kernels (sm_80+, guarded via require_mma).
#include "mxfp4_common.cuh"

#include <stdexcept>

namespace {

using namespace tqllm_cuda::mxfp4_detail;

__global__ void mxfp4_expert_matvec_k(const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
                                      const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
                                      const __half * __restrict__ x,
                                      __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
                                      int rows, int k, const int * __restrict__ ids, int topk, bool per_expert) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    const int a = blockIdx.y;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int e = ids[a];
    if (row >= rows || e < 0) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
    const uint8_t * sr = aux + row_idx * size_t(nb);
    const __half * xr = x + size_t(per_expert ? a : a / topk) * size_t(k);
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint4 q = __ldg(wr + b);
        const float d = e8m0(__ldg(sr + b));
        acc += dot32(q, d, xr + (b << 5));
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16(acc);
#endif
}

// Deduplicated expert matvec across up to kDedupCols (8) tokens sharing the same expert.
// Bit-identical to mxfp4_expert_matvec_k: same per-lane block walk and warp reduction per column.
__global__ void mxfp4_expert_matvec_dedup_k(const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
                                            const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
                                            const __half * __restrict__ x,
                                            __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
                                            int rows, int k, const int * __restrict__ dmap, int groups) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    for (int gi = int(blockIdx.y); gi < groups; gi += int(gridDim.y)) {
        const int * rec = dmap + int64_t(gi) * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0) return;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
        const uint8_t * sr = aux + row_idx * size_t(nb);
        if (nc == 1) {
            const __half * xr = x + size_t(rec[2]) * size_t(k);
            float acc0 = 0.f;
            for (int b = lane; b < nb; b += 32) {
                const uint4 q = __ldg(wr + b);
                const float d = e8m0(__ldg(sr + b));
                acc0 += dot32(q, d, xr + (b << 5));
            }
            for (int o = 16; o; o >>= 1) acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
            if (lane == 0) {
                const int out_row = rec[2 + tqllm_cuda::kDedupCols];
                y[size_t(out_row) * size_t(rows) + size_t(row)] = __float2bfloat16(acc0);
            }
            continue;
        }
        int in_cols[tqllm_cuda::kDedupCols];
#pragma unroll
        for (int c = 0; c < tqllm_cuda::kDedupCols; ++c) in_cols[c] = (c < nc) ? rec[2 + c] : 0;
        float acc[tqllm_cuda::kDedupCols] = {};
        for (int b = lane; b < nb; b += 32) {
            const uint4 q = __ldg(wr + b);
            const float d = e8m0(__ldg(sr + b));
            __half2 wu[16];
            unpack32(q, wu);
            const int col = b << 5;
#pragma unroll
            for (int c = 0; c < tqllm_cuda::kDedupCols; ++c) {
                if (c < nc) acc[c] += dot32_unpacked(wu, d, x + size_t(in_cols[c]) * size_t(k) + col);
            }
        }
#pragma unroll
        for (int c = 0; c < tqllm_cuda::kDedupCols; ++c) {
            if (c < nc) {
                float v = acc[c];
                for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    const int out_row = rec[2 + tqllm_cuda::kDedupCols + c];
                    y[size_t(out_row) * size_t(rows) + size_t(row)] = __float2bfloat16(v);
                }
            }
        }
    }
#endif
}

}  // namespace

namespace tqllm_cuda {

void mxfp4_expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_matvec");
    if (!w || !aux || !x || !y || !ids || rows <= 0 || k <= 0 || (k & 31) || n <= 0 || topk <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec: invalid shape");
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument("mxfp4_expert_matvec: n * topk exceeds the grid limit");
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(n * topk), 1u);
    mxfp4_expert_matvec_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
        x, y, nullptr, rows, k, ids, topk, per_expert_input);
}

void mxfp4_expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, const int * ids, int n, int topk, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_matvec2");
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !ids || rows <= 0 || k <= 0 || (k & 31) || n <= 0 || topk <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec2: invalid shape");
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument("mxfp4_expert_matvec2: n * topk exceeds the grid limit");
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(n * topk), 2u);
    mxfp4_expert_matvec_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
        static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
        x, ya, yb, rows, k, ids, topk, false);
}

void mxfp4_expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                               int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_matvec_dedup");
    if (!w || !aux || !x || !y || !dmap || rows <= 0 || k <= 0 || (k & 31) || groups <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec_dedup: invalid shape");
    const int gy = groups < kDedupGridGroups ? groups : kDedupGridGroups;
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(gy), 1u);
    mxfp4_expert_matvec_dedup_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
        x, y, nullptr, rows, k, dmap, groups);
}

void mxfp4_expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                                const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_matvec_dedup2");
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !dmap || rows <= 0 || k <= 0 || (k & 31) || groups <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec_dedup2: invalid shape");
    const int gy = groups < kDedupGridGroups ? groups : kDedupGridGroups;
    const dim3 grid(unsigned((rows + 3) / 4), unsigned(gy), 2u);
    mxfp4_expert_matvec_dedup_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
        static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
        x, ya, yb, rows, k, dmap, groups);
}

}  // namespace tqllm_cuda
