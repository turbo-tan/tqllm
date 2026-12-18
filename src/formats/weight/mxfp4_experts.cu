// GGML_MXFP4 (type 39) routed-expert matvec, dedup, and grouped GEMM CUDA kernels (sm_80+, guarded via require_mma).
#include "mxfp4_common.cuh"

#include <mma.h>

#include <stdexcept>

namespace {

using namespace tqllm_cuda::mxfp4_detail;

template <int kW>
__global__ void __launch_bounds__(128) mxfp4_expert_matvec_k(
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
        const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
        const __half * __restrict__ x,
        __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
        int rows, int k, const int * __restrict__ ids, int topk, bool per_expert) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    const int a = blockIdx.y;
    const int row = blockIdx.x * (128 / kW) + (threadIdx.x / kW);
    const int lane = threadIdx.x & (kW - 1);
    const int e = ids[a];
    if (row >= rows || e < 0) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    unsigned smask = 0xffffffffu;
    if constexpr (kW < 32) {
        smask = ((1u << kW) - 1u) << ((threadIdx.x & 31) & ~(kW - 1));
    }
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
    const uint8_t * sr = aux + row_idx * size_t(nb);
    const __half * xr = x + size_t(per_expert ? a : a / topk) * size_t(k);
    float acc = 0.f;
    for (int b = lane; b < nb; b += kW) {
        const uint4 q = __ldg(wr + b);
        const float d = e8m0(__ldg(sr + b));
        acc += dot32(q, d, xr + (b << 5));
    }
#pragma unroll
    for (int o = kW >> 1; o; o >>= 1) acc += __shfl_xor_sync(smask, acc, o, kW);
    if (lane == 0) y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16(acc);
#endif
}

// Deduplicated expert matvec across up to kDedupCols (8) tokens sharing the same expert.
// Bit-identical to mxfp4_expert_matvec_k<kW>: same per-lane block walk and warp reduction per column.
template <int kW>
__global__ void __launch_bounds__(128) mxfp4_expert_matvec_dedup_k(
        const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
        const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
        const __half * __restrict__ x,
        __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
        int rows, int k, const int * __restrict__ dmap, int groups) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    __shared__ float s_acc[tqllm_cuda::kDedupCols][128];
    const int row = blockIdx.x * (128 / kW) + (threadIdx.x / kW);
    const int lane = threadIdx.x & (kW - 1);
    if (row >= rows) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    unsigned smask = 0xffffffffu;
    if constexpr (kW < 32) {
        smask = ((1u << kW) - 1u) << ((threadIdx.x & 31) & ~(kW - 1));
    }
    for (int gi = int(blockIdx.y); gi < groups; gi += int(gridDim.y)) {
        const int * rec = dmap + int64_t(gi) * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0) continue;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
        const uint8_t * sr = aux + row_idx * size_t(nb);
        if (nc == 1) {
            const __half * xr = x + size_t(rec[2]) * size_t(k);
            float acc0 = 0.f;
            for (int b = lane; b < nb; b += kW) {
                const uint4 q = __ldg(wr + b);
                const float d = e8m0(__ldg(sr + b));
                acc0 += dot32(q, d, xr + (b << 5));
            }
#pragma unroll
            for (int o = kW >> 1; o; o >>= 1) acc0 += __shfl_xor_sync(smask, acc0, o, kW);
            if (lane == 0) {
                const int out_row = rec[2 + tqllm_cuda::kDedupCols];
                y[size_t(out_row) * size_t(rows) + size_t(row)] = __float2bfloat16(acc0);
            }
            continue;
        }
        if (nc == 2) {
            const __half * x0 = x + size_t(rec[2]) * size_t(k);
            const __half * x1 = x + size_t(rec[3]) * size_t(k);
            float acc0 = 0.f, acc1 = 0.f;
            for (int b = lane; b < nb; b += kW) {
                const uint4 q = __ldg(wr + b);
                const float d = e8m0(__ldg(sr + b));
                __half2 wu[16];
                unpack32(q, wu);
                const int col = b << 5;
                acc0 += dot32_unpacked(wu, d, x0 + col);
                acc1 += dot32_unpacked(wu, d, x1 + col);
            }
#pragma unroll
            for (int o = kW >> 1; o; o >>= 1) {
                acc0 += __shfl_xor_sync(smask, acc0, o, kW);
                acc1 += __shfl_xor_sync(smask, acc1, o, kW);
            }
            if (lane == 0) {
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + 0]) * size_t(rows) + size_t(row)] = __float2bfloat16(acc0);
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + 1]) * size_t(rows) + size_t(row)] = __float2bfloat16(acc1);
            }
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) s_acc[c][threadIdx.x] = 0.f;
        for (int b = lane; b < nb; b += kW) {
            const uint4 q = __ldg(wr + b);
            const float d = e8m0(__ldg(sr + b));
            __half2 wu[16];
            unpack32(q, wu);
            const int col = b << 5;
#pragma unroll 1
            for (int c = 0; c < nc; ++c) {
                s_acc[c][threadIdx.x] += dot32_unpacked(wu, d, x + size_t(rec[2 + c]) * size_t(k) + col);
            }
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            float v = s_acc[c][threadIdx.x];
#pragma unroll
            for (int o = kW >> 1; o; o >>= 1) v += __shfl_xor_sync(smask, v, o, kW);
            if (lane == 0) {
                const int out_row = rec[2 + tqllm_cuda::kDedupCols + c];
                y[size_t(out_row) * size_t(rows) + size_t(row)] = __float2bfloat16(v);
            }
        }
    }
#endif
}

constexpr int kMxfp4Gm = 64, kMxfp4Gn = 64, kMxfp4Gk = 32, kMxfp4Gl = kMxfp4Gk + 8, kMxfp4Gc = kMxfp4Gn + 4;

__global__ void __launch_bounds__(128) mxfp4_expert_gemm_k(
        const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
        const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
        int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
        int capacity, int tiles, int64_t total_y, int topk, bool per_expert) {
#if TQLLM_SM70_PATH
    tqllm_dev::sm70::no_tensor_mma();
#else
    using namespace nvcuda;
    constexpr size_t kSmemAB = 2u * kMxfp4Gm * kMxfp4Gl * sizeof(__half);
    constexpr size_t kSmemC = size_t(kMxfp4Gm) * kMxfp4Gc * sizeof(float);
    __shared__ __align__(128) unsigned char smem[kSmemAB > kSmemC ? kSmemAB : kSmemC];
    __shared__ int arow[kMxfp4Gn];
    auto sA = reinterpret_cast<__half (*)[kMxfp4Gl]>(smem);
    auto sB = reinterpret_cast<__half (*)[kMxfp4Gl]>(smem + size_t(kMxfp4Gm) * kMxfp4Gl * sizeof(__half));
    auto sC = reinterpret_cast<float (*)[kMxfp4Gc]>(smem);

    const int r0 = int(blockIdx.x) * kMxfp4Gm;
    const int warp = threadIdx.x >> 5;
    const int nb = k >> 5;
    const int r_w = threadIdx.x >> 1;
    const int half_sel = threadIdx.x & 1;

    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kMxfp4Gn;
        const int cnt = min(counts[e], capacity) - j0;
        if (cnt <= 0) continue;

        if (threadIdx.x < kMxfp4Gn) {
            arow[threadIdx.x] = int(threadIdx.x) < cnt
                ? groups[size_t(e) * size_t(capacity) + size_t(j0) + size_t(threadIdx.x)]
                : -1;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) wmma::fill_fragment(c[i], 0.0f);

        for (int k0 = 0; k0 < k; k0 += kMxfp4Gk) {
            {
                __half2 * dst = reinterpret_cast<__half2 *>(&sA[r_w][half_sel * 16]);
                if (r0 + r_w < rows) {
                    const size_t row_idx = size_t(e) * size_t(rows) + size_t(r0 + r_w);
                    const int b = k0 >> 5;
                    const uint4 q = __ldg(reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1)) + b);
                    const float sc = e8m0(__ldg(aux + row_idx * size_t(nb) + b));
                    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t v = qw[i];
                        const uint32_t nibs = half_sel == 0
                            ? ((v & 0xFu) | ((v >> 4) & 0xF0u) | ((v >> 8) & 0xF00u) | ((v >> 12) & 0xF000u))
                            : (((v >> 4) & 0xFu) | ((v >> 8) & 0xF0u) | ((v >> 12) & 0xF00u) | ((v >> 16) & 0xF000u));
                        const uint32_t cs = codes4(nibs);
                        const float2 f0 = __half22float2(u8_to_h2(cs, 0x5140u));
                        const float2 f1 = __half22float2(u8_to_h2(cs, 0x5342u));
                        dst[2 * i + 0] = __floats2half2_rn(f0.x * sc, f0.y * sc);
                        dst[2 * i + 1] = __floats2half2_rn(f1.x * sc, f1.y * sc);
                    }
                } else {
                    const __half2 z = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = z;
                }
            }
            for (int c8 = threadIdx.x; c8 < kMxfp4Gn * (kMxfp4Gk / 8); c8 += blockDim.x) {
                const int jj = c8 / (kMxfp4Gk / 8);
                const int q8 = c8 % (kMxfp4Gk / 8);
                const int a = arow[jj];
                uint4 v = make_uint4(0, 0, 0, 0);
                if (a >= 0) {
                    const size_t xrow = size_t(per_expert ? a : (a / topk));
                    v = *reinterpret_cast<const uint4 *>(x + xrow * size_t(k) + size_t(k0 + q8 * 8));
                }
                *reinterpret_cast<uint4 *>(&sB[jj][q8 * 8]) = v;
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < kMxfp4Gk; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sA[warp * 16][kk], kMxfp4Gl);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &sB[16 * i][kk], kMxfp4Gl);
                    wmma::mma_sync(c[i], fa, fb, c[i]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 4; ++i)
            wmma::store_matrix_sync(&sC[warp * 16][16 * i], c[i], kMxfp4Gc, wmma::mem_row_major);
        __syncthreads();

        const int jj = threadIdx.x % kMxfp4Gn;
        const int i0 = (threadIdx.x / kMxfp4Gn) * (kMxfp4Gm / 2);
        const int a = arow[jj];
        if (a >= 0) {
            for (int i = 0; i < kMxfp4Gm / 2; ++i) {
                if (r0 + i0 + i < rows)
                    y[size_t(a) * size_t(rows) + size_t(r0 + i0 + i)] = __float2bfloat16(sC[i0 + i][jj]);
            }
        }
        __syncthreads();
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
    if ((k >> 5) <= 24) {
        const dim3 grid(unsigned((rows + 15) / 16), unsigned(n * topk), 1u);
        mxfp4_expert_matvec_k<8><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
            x, y, nullptr, rows, k, ids, topk, per_expert_input);
    } else if ((k >> 5) <= 64) {
        const dim3 grid(unsigned((rows + 7) / 8), unsigned(n * topk), 1u);
        mxfp4_expert_matvec_k<16><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
            x, y, nullptr, rows, k, ids, topk, per_expert_input);
    } else {
        const dim3 grid(unsigned((rows + 3) / 4), unsigned(n * topk), 1u);
        mxfp4_expert_matvec_k<32><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
            x, y, nullptr, rows, k, ids, topk, per_expert_input);
    }
}

void mxfp4_expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, const int * ids, int n, int topk, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_matvec2");
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !ids || rows <= 0 || k <= 0 || (k & 31) || n <= 0 || topk <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec2: invalid shape");
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument("mxfp4_expert_matvec2: n * topk exceeds the grid limit");
    if ((k >> 5) <= 24) {
        const dim3 grid(unsigned((rows + 15) / 16), unsigned(n * topk), 2u);
        mxfp4_expert_matvec_k<8><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, ids, topk, false);
    } else if ((k >> 5) <= 64) {
        const dim3 grid(unsigned((rows + 7) / 8), unsigned(n * topk), 2u);
        mxfp4_expert_matvec_k<16><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, ids, topk, false);
    } else {
        const dim3 grid(unsigned((rows + 3) / 4), unsigned(n * topk), 2u);
        mxfp4_expert_matvec_k<32><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, ids, topk, false);
    }
}

void mxfp4_expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                               int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_matvec_dedup");
    if (!w || !aux || !x || !y || !dmap || rows <= 0 || k <= 0 || (k & 31) || groups <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec_dedup: invalid shape");
    const int gy = groups < kDedupGridGroups ? groups : kDedupGridGroups;
    if ((k >> 5) <= 24) {
        const dim3 grid(unsigned((rows + 15) / 16), unsigned(gy), 1u);
        mxfp4_expert_matvec_dedup_k<8><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
            x, y, nullptr, rows, k, dmap, groups);
    } else if ((k >> 5) <= 64) {
        const dim3 grid(unsigned((rows + 7) / 8), unsigned(gy), 1u);
        mxfp4_expert_matvec_dedup_k<16><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
            x, y, nullptr, rows, k, dmap, groups);
    } else {
        const dim3 grid(unsigned((rows + 3) / 4), unsigned(gy), 1u);
        mxfp4_expert_matvec_dedup_k<32><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux), nullptr, nullptr,
            x, y, nullptr, rows, k, dmap, groups);
    }
}

void mxfp4_expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                                const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_matvec_dedup2");
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !dmap || rows <= 0 || k <= 0 || (k & 31) || groups <= 0)
        throw std::invalid_argument("mxfp4_expert_matvec_dedup2: invalid shape");
    const int gy = groups < kDedupGridGroups ? groups : kDedupGridGroups;
    if ((k >> 5) <= 24) {
        const dim3 grid(unsigned((rows + 15) / 16), unsigned(gy), 2u);
        mxfp4_expert_matvec_dedup_k<8><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, dmap, groups);
    } else if ((k >> 5) <= 64) {
        const dim3 grid(unsigned((rows + 7) / 8), unsigned(gy), 2u);
        mxfp4_expert_matvec_dedup_k<16><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, dmap, groups);
    } else {
        const dim3 grid(unsigned((rows + 3) / 4), unsigned(gy), 2u);
        mxfp4_expert_matvec_dedup_k<32><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, dmap, groups);
    }
}

void mxfp4_expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                       int rows, int k, const int * counts, const int * groups, int capacity,
                       int experts, int topk, bool per_expert_input, cudaStream_t s) {
    tqllm::require_mma("mxfp4_expert_gemm");
    if (experts <= 0 || capacity <= 0) return;
    if (!w || !aux || !x || !y || !counts || !groups || rows <= 0 || k <= 0 || (k & 31) || topk <= 0)
        throw std::invalid_argument("mxfp4_expert_gemm: invalid shape");
    const int tiles = (capacity + kMxfp4Gn - 1) / kMxfp4Gn;
    const int64_t total_y = int64_t(experts) * int64_t(tiles);
    const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
    const dim3 grid(unsigned((rows + kMxfp4Gm - 1) / kMxfp4Gm), gy, 1u);
    mxfp4_expert_gemm_k<<<grid, 128, 0, s>>>(
        static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
        x, y, rows, k, counts, groups, capacity, tiles, total_y, topk, per_expert_input);
}

}  // namespace tqllm_cuda
