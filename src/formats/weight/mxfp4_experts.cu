// GGML_MXFP4 (type 39) routed-expert matvec, dedup, and grouped GEMM CUDA kernels (sm_80+, guarded via require_mma).
#include "mxfp4_common.cuh"
#include "common.cuh"

#include <algorithm>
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

// High-throughput double-buffered Ampere+ grouped MXFP4 GEMM:
// - 128 output rows x 64 token assignments x 32 K (1 exact MXFP4 block per stage), 256 threads (8 warps = 4x2).
// - Unpacks E2M1 nibbles straight to unscaled FP16 ([-12..+12], zero float2/e8m0 work during unpack),
//   fetches FP16 activations via cp.async.cg.shared.global, runs exact FP32-accumulated mma.m16n8k16,
//   and applies each block's FP32 e8m0 scale once after the K=32 MMA pair (overflow/underflow-proof).
// - Static SMEM = 31.5 KiB (WLD=XLD=40 halves -> exact 32-bank permutation, 0 bank conflicts on MMA, 2 CTAs/SM on sm_86).
constexpr int kMxfp4Gm = 128, kMxfp4Gn = 64, kMxfp4Gk = 32;
constexpr int kMxfp4Wld = kMxfp4Gk + 8, kMxfp4Xld = kMxfp4Gk + 8;
[[maybe_unused]] constexpr int kMxfp4Cld = kMxfp4Gm + 8;

struct Mxfp4TileBatch {
    static constexpr int kMax = 256;  // 256 * 12 B = 3072 B < 4 KiB CUDA kernel param limit
    struct Tile { int e, j0, cnt; };
    Tile tiles[kMax];
};

__device__ __forceinline__ void mxfp4_gemm_run_tile(
        const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
        const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
        int rows, int k, const int * __restrict__ groups, int capacity,
        int topk, bool per_expert, int r0, int e, int j0, int tile_cnt,
        __half (*Ws)[kMxfp4Gm * kMxfp4Wld], __half (*Xs)[kMxfp4Gn * kMxfp4Xld],
        float (*Wsc)[kMxfp4Gm], int * arow, int * xrow_s) {
#if TQLLM_SM70_PATH
    (void)w; (void)aux; (void)x; (void)y; (void)rows; (void)k; (void)groups; (void)capacity;
    (void)topk; (void)per_expert; (void)r0; (void)e; (void)j0; (void)tile_cnt;
    (void)Ws; (void)Xs; (void)Wsc; (void)arow; (void)xrow_s;
    tqllm_dev::sm70::no_tensor_mma();
#else
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = (warp & 3) * 32;
    const int wn = (warp >> 2) * 32;
    const int nb = k >> 5;

    if (tid < kMxfp4Gn) {
        const int a = (tid < tile_cnt) ? groups[size_t(e) * size_t(capacity) + size_t(j0) + size_t(tid)] : -1;
        arow[tid] = a;
        xrow_s[tid] = (a >= 0) ? (per_expert ? a : (a / topk)) : -1;
    }
    __syncthreads();

    const int rw = tid >> 1;      // 0..127 output row within BM
    const int hs = tid & 1;       // 0 = low nibbles (0..15), 1 = high nibbles (16..31)
    const bool w_valid = (r0 + rw) < rows;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(w_valid ? (r0 + rw) : 0);
    const uint4 * w_row = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
    const uint8_t * a_row = aux + row_idx * size_t(nb);

    const int xc = tid >> 2;      // 0..63 token column within BN
    const int xq = tid & 3;       // 0..3 (8 halves = 16 B per thread -> 32 halves = BK)
    const int xr = xrow_s[xc];
    const __half * x_row = (xr >= 0) ? (x + size_t(xr) * size_t(k)) : x;

    auto unpack_w = [&](const uint4 & q, float sc, int buf) {
        __half2 * wdst = reinterpret_cast<__half2 *>(&Ws[buf][rw * kMxfp4Wld + hs * 16]);
        if (w_valid) {
            if (hs == 0) Wsc[buf][rw] = sc;
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = qw[i];
                const uint32_t nibs = (hs == 0)
                    ? ((v & 0xFu) | ((v >> 4) & 0xF0u) | ((v >> 8) & 0xF00u) | ((v >> 12) & 0xF000u))
                    : (((v >> 4) & 0xFu) | ((v >> 8) & 0xF0u) | ((v >> 12) & 0xF00u) | ((v >> 16) & 0xF000u));
                const uint32_t cs = codes4(nibs);
                wdst[2 * i + 0] = u8_to_h2(cs, 0x5140u);
                wdst[2 * i + 1] = u8_to_h2(cs, 0x5342u);
            }
        } else {
            if (hs == 0) Wsc[buf][rw] = 0.0f;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4 *>(wdst)[0] = z;
            reinterpret_cast<uint4 *>(wdst)[1] = z;
        }
    };

    float acc[2][4][4] = {};

    // Prologue: stage block 0 into buf 0
    tqllm_dev::cp_async_cg16(&Xs[0][xc * kMxfp4Xld + xq * 8], x_row + size_t(xq) * 8u, (xr >= 0) ? 16 : 0);
    tqllm_dev::cp_async_commit();
    {
        const uint4 q0 = w_valid ? __ldg(w_row) : make_uint4(0u, 0u, 0u, 0u);
        const float sc0 = (w_valid && hs == 0) ? e8m0(__ldg(a_row)) : 0.0f;
        unpack_w(q0, sc0, 0);
    }
    tqllm_dev::cp_async_wait<0>();
    __syncthreads();

    for (int b = 0; b < nb; ++b) {
        const int buf = b & 1;
        const int nxt = buf ^ 1;
        uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
        float sc_nxt = 0.0f;
        if (b + 1 < nb) {
            tqllm_dev::cp_async_cg16(&Xs[nxt][xc * kMxfp4Xld + xq * 8],
                                     x_row + size_t(b + 1) * 32u + size_t(xq) * 8u, (xr >= 0) ? 16 : 0);
            tqllm_dev::cp_async_commit();
            if (w_valid) {
                q_nxt = __ldg(w_row + (b + 1));
                if (hs == 0) sc_nxt = e8m0(__ldg(a_row + (b + 1)));
            }
        }

        // Load B fragments for both k16 halves across all 4 col tiles once per block (reused across mi = 0, 1).
        uint32_t b0[4][2], b1[4][2];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const __half * xb = &Xs[buf][(wn + ni * 8 + g) * kMxfp4Xld + 2 * t];
            b0[ni][0] = *reinterpret_cast<const uint32_t *>(xb);
            b0[ni][1] = *reinterpret_cast<const uint32_t *>(xb + 8);
            b1[ni][0] = *reinterpret_cast<const uint32_t *>(xb + 16);
            b1[ni][1] = *reinterpret_cast<const uint32_t *>(xb + 24);
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int rr0 = wm + mi * 16 + g;
            const int rr1 = rr0 + 8;
            const float s0 = Wsc[buf][rr0];
            const float s1 = Wsc[buf][rr1];
            const __half * wa = &Ws[buf][rr0 * kMxfp4Wld + 2 * t];
            const uint32_t a00 = *reinterpret_cast<const uint32_t *>(wa);
            const uint32_t a01 = *reinterpret_cast<const uint32_t *>(wa + 8 * kMxfp4Wld);
            const uint32_t a02 = *reinterpret_cast<const uint32_t *>(wa + 8);
            const uint32_t a03 = *reinterpret_cast<const uint32_t *>(wa + 8 * kMxfp4Wld + 8);
            const uint32_t a10 = *reinterpret_cast<const uint32_t *>(wa + 16);
            const uint32_t a11 = *reinterpret_cast<const uint32_t *>(wa + 8 * kMxfp4Wld + 16);
            const uint32_t a12 = *reinterpret_cast<const uint32_t *>(wa + 24);
            const uint32_t a13 = *reinterpret_cast<const uint32_t *>(wa + 8 * kMxfp4Wld + 24);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                tqllm_dev::mma_f16(d, a00, a01, a02, a03, b0[ni][0], b0[ni][1]);
                tqllm_dev::mma_f16(d, a10, a11, a12, a13, b1[ni][0], b1[ni][1]);
                acc[mi][ni][0] = fmaf(s0, d[0], acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(s0, d[1], acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(s1, d[2], acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(s1, d[3], acc[mi][ni][3]);
            }
        }

        if (b + 1 < nb) {
            unpack_w(q_nxt, sc_nxt, nxt);
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Coalesced BF16 epilogue reusing Ws[2][128*40] (20,480 B >= 64 * 136 * 2 = 17,408 B).
    __syncthreads();
    auto sC = reinterpret_cast<__nv_bfloat16 (*)[kMxfp4Cld]>(Ws);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int rr0 = wm + mi * 16 + g;
        const int rr1 = rr0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int cc0 = wn + ni * 8 + 2 * t;
            sC[cc0][rr0] = __float2bfloat16(acc[mi][ni][0]);
            sC[cc0 + 1][rr0] = __float2bfloat16(acc[mi][ni][1]);
            sC[cc0][rr1] = __float2bfloat16(acc[mi][ni][2]);
            sC[cc0 + 1][rr1] = __float2bfloat16(acc[mi][ni][3]);
        }
    }
    __syncthreads();

    const bool fast_vec = (r0 + kMxfp4Gm <= rows) && ((rows & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(y) & 7u) == 0u);
    for (int c = warp; c < tile_cnt; c += 8) {
        const int a = arow[c];
        if (a < 0) continue;
        __nv_bfloat16 * ydst = y + size_t(a) * size_t(rows) + size_t(r0);
        if (fast_vec) {
            reinterpret_cast<uint2 *>(ydst)[lane] = reinterpret_cast<const uint2 *>(&sC[c][0])[lane];
        } else {
            for (int r = lane; r < kMxfp4Gm; r += 32) {
                if (r0 + r < rows) ydst[r] = sC[c][r];
            }
        }
    }
    __syncthreads();
#endif
}

__global__ void __launch_bounds__(256) mxfp4_expert_gemm_k(
        const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
        const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
        int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
        int capacity, int tiles, int64_t total_y, int topk, bool per_expert) {
    __shared__ __align__(128) __half Ws[2][kMxfp4Gm * kMxfp4Wld];
    __shared__ __align__(128) __half Xs[2][kMxfp4Gn * kMxfp4Xld];
    __shared__ float Wsc[2][kMxfp4Gm];
    __shared__ int arow[kMxfp4Gn];
    __shared__ int xrow_s[kMxfp4Gn];

    const int r0 = int(blockIdx.x) * kMxfp4Gm;
    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kMxfp4Gn;
        const int tile_cnt = min(min(counts[e], capacity) - j0, kMxfp4Gn);
        if (tile_cnt <= 0) continue;
        mxfp4_gemm_run_tile(w, aux, x, y, rows, k, groups, capacity, topk, per_expert,
                            r0, e, j0, tile_cnt, Ws, Xs, Wsc, arow, xrow_s);
    }
}

__global__ void __launch_bounds__(256) mxfp4_expert_gemm_compact_k(
        const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
        const __half * __restrict__ x, __nv_bfloat16 * __restrict__ y,
        int rows, int k, const int * __restrict__ groups,
        int capacity, Mxfp4TileBatch batch, int n_tiles, int topk, bool per_expert) {
    __shared__ __align__(128) __half Ws[2][kMxfp4Gm * kMxfp4Wld];
    __shared__ __align__(128) __half Xs[2][kMxfp4Gn * kMxfp4Xld];
    __shared__ float Wsc[2][kMxfp4Gm];
    __shared__ int arow[kMxfp4Gn];
    __shared__ int xrow_s[kMxfp4Gn];

    const int y_idx = int(blockIdx.y);
    if (y_idx >= n_tiles) return;
    const auto tile = batch.tiles[y_idx];
    if (tile.cnt <= 0) return;
    const int r0 = int(blockIdx.x) * kMxfp4Gm;
    mxfp4_gemm_run_tile(w, aux, x, y, rows, k, groups, capacity, topk, per_expert,
                        r0, tile.e, tile.j0, tile.cnt, Ws, Xs, Wsc, arow, xrow_s);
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
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument("mxfp4_expert_gemm: w and x must be 16-byte aligned");
    const int tiles = (capacity + kMxfp4Gn - 1) / kMxfp4Gn;
    const int64_t total_y = int64_t(experts) * int64_t(tiles);
    const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
    const dim3 grid(unsigned((rows + kMxfp4Gm - 1) / kMxfp4Gm), gy, 1u);
    mxfp4_expert_gemm_k<<<grid, 256, 0, s>>>(
        static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
        x, y, rows, k, counts, groups, capacity, tiles, total_y, topk, per_expert_input);
}

void mxfp4_expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                        int rows, int k, const int * counts, const int * host_counts,
                                        const int * groups, int capacity, int experts, int topk,
                                        bool per_expert_input, cudaStream_t s) {
    if (!host_counts) {
        mxfp4_expert_gemm(w, aux, x, y, rows, k, counts, groups, capacity, experts, topk, per_expert_input, s);
        return;
    }
    tqllm::require_mma("mxfp4_expert_gemm_with_host_counts");
    if (experts <= 0 || capacity <= 0) return;
    if (!w || !aux || !x || !y || !groups || rows <= 0 || k <= 0 || (k & 31) || topk <= 0)
        throw std::invalid_argument("mxfp4_expert_gemm_with_host_counts: invalid shape");
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument("mxfp4_expert_gemm_with_host_counts: w and x must be 16-byte aligned");
    const unsigned gx = unsigned((rows + kMxfp4Gm - 1) / kMxfp4Gm);
    Mxfp4TileBatch batch{};
    int n_tiles = 0;
    auto flush = [&]() {
        if (n_tiles <= 0) return;
        const dim3 grid(gx, unsigned(n_tiles), 1u);
        mxfp4_expert_gemm_compact_k<<<grid, 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y, rows, k, groups, capacity, batch, n_tiles, topk, per_expert_input);
        n_tiles = 0;
    };
    for (int e = 0; e < experts; ++e) {
        const int c = std::min(host_counts[e], capacity);
        for (int j0 = 0; j0 < c; j0 += kMxfp4Gn) {
            const int tc = std::min(c - j0, kMxfp4Gn);
            batch.tiles[n_tiles++] = {e, j0, tc};
            if (n_tiles == Mxfp4TileBatch::kMax) flush();
        }
    }
    flush();
}

}  // namespace tqllm_cuda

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
