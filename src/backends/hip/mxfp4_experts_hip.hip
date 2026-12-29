// Native AMD ROCm/HIP wave32 routed-expert GGML_MXFP4 (type 39) matvec, dedup, and LDS-tiled grouped GEMM kernels.
#include "mxfp4_hip.cuh"
#include "device_caps.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

using namespace tqllm_hip::mxfp4;

template <int kW>
__device__ __forceinline__ float subwave_sum(float v) {
    uint32_t smask = tqllm_hip::kWave32Mask;
    if constexpr (kW < 32) {
        smask = ((1u << kW) - 1u) << ((int(threadIdx.x) & 31) & ~(kW - 1));
    }
#pragma unroll
    for (int o = kW >> 1; o; o >>= 1) v += tqllm_hip::shfl_xor(smask, v, o, kW);
    return v;
}

template <int kW>
__global__ void __launch_bounds__(128) mxfp4_expert_matvec_k(
    const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
    const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
    const __half * __restrict__ x,
    __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
    int rows, int k, const int * __restrict__ ids, int topk, bool per_expert
) {
    const int a = int(blockIdx.y);
    const int row = int(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    const int lane = int(threadIdx.x) & (kW - 1);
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
    float acc = 0.0f;
    for (int b = lane; b < nb; b += kW) {
        acc += dot32(wr[b], e8m0(sr[b]), xr + (b << 5));
    }
    acc = subwave_sum<kW>(acc);
    if (lane == 0) y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc);
}

// Deduplicated expert matvec across up to kDedupCols (8) tokens sharing the same expert.
// Bit-identical to mxfp4_expert_matvec_k<kW>: same per-lane block walk and sub-wave reduction per column.
template <int kW>
__global__ void __launch_bounds__(128) mxfp4_expert_matvec_dedup_k(
    const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
    const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
    const __half * __restrict__ x,
    __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
    int rows, int k, const int * __restrict__ dmap, int groups
) {
    __shared__ float s_acc[tqllm_cuda::kDedupCols][128];
    const int row = int(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    const int lane = int(threadIdx.x) & (kW - 1);
    if (row >= rows) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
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
            float acc0 = 0.0f;
            for (int b = lane; b < nb; b += kW) acc0 += dot32(wr[b], e8m0(sr[b]), xr + (b << 5));
            acc0 = subwave_sum<kW>(acc0);
            if (lane == 0) {
                y[size_t(rec[2 + tqllm_cuda::kDedupCols]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc0);
            }
            continue;
        }
        if (nc == 2) {
            const __half * x0 = x + size_t(rec[2]) * size_t(k);
            const __half * x1 = x + size_t(rec[3]) * size_t(k);
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int b = lane; b < nb; b += kW) {
                const float d = e8m0(sr[b]);
                float wu[32];
                unpack32_f32(wr[b], wu);
                const int col = b << 5;
                acc0 += dot32_unpacked(wu, d, x0 + col);
                acc1 += dot32_unpacked(wu, d, x1 + col);
            }
            acc0 = subwave_sum<kW>(acc0);
            acc1 = subwave_sum<kW>(acc1);
            if (lane == 0) {
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + 0]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc0);
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + 1]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc1);
            }
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) s_acc[c][threadIdx.x] = 0.0f;
        for (int b = lane; b < nb; b += kW) {
            const float d = e8m0(sr[b]);
            float wu[32];
            unpack32_f32(wr[b], wu);
            const int col = b << 5;
#pragma unroll 1
            for (int c = 0; c < nc; ++c) {
                s_acc[c][threadIdx.x] += dot32_unpacked(wu, d, x + size_t(rec[2 + c]) * size_t(k) + col);
            }
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            const float v = subwave_sum<kW>(s_acc[c][threadIdx.x]);
            if (lane == 0) {
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + c]) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(v);
            }
        }
    }
}

template <class LaunchFn>
void dispatch_subwave(int rows, int k, unsigned gy, unsigned gz, LaunchFn && fn) {
    const int nb = k >> 5;
    if (nb <= 24) {
        fn.template operator()<8>(dim3(unsigned((int64_t(rows) + 15) / 16), gy, gz));
    } else if (nb <= 64) {
        fn.template operator()<16>(dim3(unsigned((int64_t(rows) + 7) / 8), gy, gz));
    } else {
        fn.template operator()<32>(dim3(unsigned((int64_t(rows) + 3) / 4), gy, gz));
    }
}

void launch_expert_matvec(const char * name, const void * wa, const void * auxa,
                          const void * wb, const void * auxb, const __half * x,
                          __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, const int * ids, int n, int topk, bool per_expert_input,
                          unsigned gz, cudaStream_t s) {
    tqllm::require_bf16(name);
    const bool pair = (gz == 2u);
    if (!wa || !auxa || !x || !ya || !ids || (pair && (!wb || !auxb || !yb)) ||
        rows <= 0 || k <= 0 || (k & 31) || n <= 0 || topk <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(x) |
                                 (pair ? reinterpret_cast<uintptr_t>(wb) : 0u);
    if ((align_mask & 15u) != 0u)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument(std::string(name) + ": n * topk exceeds the grid limit");
    dispatch_subwave(rows, k, unsigned(n * topk), gz, [&]<int kW>(dim3 grid) {
        mxfp4_expert_matvec_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, ids, topk, per_expert_input);
    });
    tqllm_hip::check_launch(name);
}

void launch_expert_matvec_dedup(const char * name, const void * wa, const void * auxa,
                                const void * wb, const void * auxb, const __half * x,
                                __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, const int * dmap, int groups, unsigned gz, cudaStream_t s) {
    tqllm::require_bf16(name);
    const bool pair = (gz == 2u);
    if (!wa || !auxa || !x || !ya || !dmap || (pair && (!wb || !auxb || !yb)) ||
        rows <= 0 || k <= 0 || (k & 31) || groups <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(x) |
                                 (pair ? reinterpret_cast<uintptr_t>(wb) : 0u);
    if ((align_mask & 15u) != 0u)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const unsigned gy = unsigned(groups < tqllm_cuda::kDedupGridGroups ? groups : tqllm_cuda::kDedupGridGroups);
    dispatch_subwave(rows, k, gy, gz, [&]<int kW>(dim3 grid) {
        mxfp4_expert_matvec_dedup_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, dmap, groups);
    });
    tqllm_hip::check_launch(name);
}

// Native wave32 LDS-tiled grouped MXFP4 GEMM:
//   - Tile: BM = 64 output rows x BN = 32 token assignments x BK = 32 (1 MXFP4 block per K-step), 256 threads (8 waves).
//   - Decodes E2M1 integer nibbles into exact FP16 LDS tile sW[64][34] + FP32 scale sD[64]; stages FP16 activations in
//     sX[32][34] (total LDS ~6.8 KiB -> full occupancy).
//   - Exact FP32 per-block E8M0 scaling and optional fused BF16-rounded clamped squared-ReLU epilogue.
constexpr int kMxfp4Gm = 64;
constexpr int kMxfp4Gn = 32;
constexpr int kMxfp4Gk = 32;

struct Mxfp4PackedTileBatch {
    static_assert(kMxfp4Gn == 32, "Mxfp4PackedTileBatch assumes 32-column tiles");
    static constexpr int kMax = 768;
    static constexpr int kMaxExperts = 16384;
    static constexpr int kMaxCapacity = 262144;  // (j0 >> 5) fits in 13 bits for j0 <= 262112
    uint32_t tiles[kMax];
    static uint32_t pack(int e, int j0, int cnt) noexcept {
        return (uint32_t(e) & 0x3FFFu) |
               ((uint32_t(j0 >> 5) & 0x1FFFu) << 14) |
               ((uint32_t(cnt - 1) & 0x1Fu) << 27);
    }
    __device__ static void unpack(uint32_t v, int & e, int & j0, int & cnt) noexcept {
        e = int(v & 0x3FFFu);
        j0 = int((v >> 14) & 0x1FFFu) << 5;
        cnt = int((v >> 27) & 0x1Fu) + 1;
    }
};

template <bool FUSED_ACT>
__device__ __forceinline__ uint16_t pack_mxfp4_gemm_out(float acc, float clamp_scale) {
    const __nv_bfloat16 bv = __float2bfloat16_rn(acc);
    if constexpr (FUSED_ACT) {
        const float bx = __bfloat162float(bv);
        float act = 0.0f;
        if (bx > 0.0f) {
            const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(bx / clamp_scale)) : bx;
            act = c * c;
        }
        return __half_as_ushort(__float2half_rn(act));
    } else {
        return __bfloat16_as_ushort(bv);
    }
}

template <bool FUSED_ACT>
__device__ __forceinline__ void mxfp4_gemm_run_tile(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, int r0, int e, int j0, int tile_cnt, float clamp_scale
) {
    alignas(4) __shared__ __half sW[kMxfp4Gm][kMxfp4Gk + 2];
    alignas(4) __shared__ __half sX[kMxfp4Gn][kMxfp4Gk + 2];
    __shared__ float sD[kMxfp4Gm];
    __shared__ int sArow[kMxfp4Gn];
    __shared__ int sXrow[kMxfp4Gn];

    const int tid = int(threadIdx.x);
    if (tid < kMxfp4Gn) {
        int a = -1;
        if (tid < tile_cnt) a = groups[int64_t(e) * int64_t(capacity) + int64_t(j0 + tid)];
        sArow[tid] = a;
        sXrow[tid] = (a >= 0) ? (per_expert ? a : (a / topk)) : -1;
    }
    __syncthreads();

    const int tr = tid & 15;   // 0..15 -> 4 rows per thread: tr + {0, 16, 32, 48}
    const int tc = tid >> 4;   // 0..15 -> 2 cols per thread: tc + {0, 16}
    float acc[4][2] = {};

    const int nb = k >> 5;
    const size_t exp_row_base = size_t(e) * size_t(rows);
    const int w_r = tid >> 2;        // 0..63
    const int w_q = tid & 3;         // 0..3 (4 bytes = 8 nibbles)
    const int x_c = tid >> 3;        // 0..31
    const int x_g = tid & 7;         // 0..7 (4 halfs)

    for (int b = 0; b < nb; ++b) {
        // Cooperatively decode 64 rows x 32 weights into sW and load E8M0 scale into sD.
        const int gr = r0 + w_r;
        const bool row_ok = gr < rows;
        const size_t row_idx = exp_row_base + size_t(gr);
        const uint32_t packed = row_ok
            ? reinterpret_cast<const uint32_t *>(w + row_idx * (size_t(k) >> 1) + size_t(b) * 16u)[w_q]
            : 0u;
        sW[w_r][4 * w_q + 0] = __float2half_rn(e2m1(packed & 15u));
        sW[w_r][4 * w_q + 1] = __float2half_rn(e2m1((packed >> 8) & 15u));
        sW[w_r][4 * w_q + 2] = __float2half_rn(e2m1((packed >> 16) & 15u));
        sW[w_r][4 * w_q + 3] = __float2half_rn(e2m1((packed >> 24) & 15u));
        sW[w_r][16 + 4 * w_q + 0] = __float2half_rn(e2m1((packed >> 4) & 15u));
        sW[w_r][16 + 4 * w_q + 1] = __float2half_rn(e2m1((packed >> 12) & 15u));
        sW[w_r][16 + 4 * w_q + 2] = __float2half_rn(e2m1((packed >> 20) & 15u));
        sW[w_r][16 + 4 * w_q + 3] = __float2half_rn(e2m1((packed >> 28) & 15u));
        if (w_q == 0) sD[w_r] = row_ok ? e8m0(aux[row_idx * size_t(nb) + size_t(b)]) : 0.0f;

        // Cooperatively load 32 token activation rows x 32 FP16 elements (odd rows are 4-byte aligned, so store via memcpy).
        const int xr = sXrow[x_c];
        uint2 xv = make_uint2(0u, 0u);
        if (xr >= 0) {
            xv = *reinterpret_cast<const uint2 *>(x + size_t(xr) * size_t(k) + size_t((b << 5) + (x_g << 2)));
        }
        memcpy(&sX[x_c][x_g << 2], &xv, sizeof(xv));
        __syncthreads();

        float bdot[4][2] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float2 x0 = __half22float2(*reinterpret_cast<const __half2 *>(&sX[tc][2 * j]));
            const float2 x1 = __half22float2(*reinterpret_cast<const __half2 *>(&sX[tc + 16][2 * j]));
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const float2 wf = __half22float2(*reinterpret_cast<const __half2 *>(&sW[tr + mi * 16][2 * j]));
                bdot[mi][0] = fmaf(wf.x, x0.x, fmaf(wf.y, x0.y, bdot[mi][0]));
                bdot[mi][1] = fmaf(wf.x, x1.x, fmaf(wf.y, x1.y, bdot[mi][1]));
            }
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const float d = sD[tr + mi * 16];
            acc[mi][0] = fmaf(bdot[mi][0], d, acc[mi][0]);
            acc[mi][1] = fmaf(bdot[mi][1], d, acc[mi][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = tc + ni * 16;
        if (col >= tile_cnt) continue;
        const int a = sArow[col];
        if (a < 0) continue;
        uint16_t * dst = y16 + size_t(a) * size_t(rows);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int row = r0 + tr + mi * 16;
            if (row < rows) dst[row] = pack_mxfp4_gemm_out<FUSED_ACT>(acc[mi][ni], clamp_scale);
        }
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256) mxfp4_expert_gemm_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
    int capacity, int tiles, int64_t total_y, int topk, bool per_expert, float clamp_scale
) {
    const int r0 = int(blockIdx.x) * kMxfp4Gm;
    if (r0 >= rows) return;
    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kMxfp4Gn;
        const int cnt = min(counts[e], capacity);
        const int tile_cnt = min(kMxfp4Gn, cnt - j0);
        if (tile_cnt <= 0) continue;
        mxfp4_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                       topk, per_expert, r0, e, j0, tile_cnt, clamp_scale);
        // Ensure all waves finish reading sArow in the epilogue before the next grid-stride tile reuses LDS.
        __syncthreads();
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256) mxfp4_expert_gemm_batched_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, float clamp_scale, Mxfp4PackedTileBatch batch
) {
    const int r0 = int(blockIdx.x) * kMxfp4Gm;
    if (r0 >= rows) return;
    int e = 0, j0 = 0, tile_cnt = 0;
    Mxfp4PackedTileBatch::unpack(batch.tiles[blockIdx.y], e, j0, tile_cnt);
    mxfp4_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                   topk, per_expert, r0, e, j0, tile_cnt, clamp_scale);
}

template <bool FUSED_ACT>
void launch_mxfp4_expert_gemm(const char * name, const void * w, const void * aux, const __half * x,
                              uint16_t * y16, int rows, int k, const int * counts, const int * host_counts,
                              const int * groups, int capacity, int experts, int topk,
                              bool per_expert_input, float clamp_scale, cudaStream_t s) {
    tqllm::require_bf16(name);
    if (experts <= 0 || capacity <= 0) return;
    if (!w || !aux || !x || !y16 || (!counts && !host_counts) || !groups ||
        rows <= 0 || k <= 0 || (k & 31) || topk <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const unsigned gx = unsigned((int64_t(rows) + kMxfp4Gm - 1) / kMxfp4Gm);
    const bool use_packed_host = (host_counts != nullptr) &&
                                 (experts <= Mxfp4PackedTileBatch::kMaxExperts) &&
                                 (capacity <= Mxfp4PackedTileBatch::kMaxCapacity);
    if (!use_packed_host) {
        if (!counts)
            throw std::invalid_argument(std::string(name) + ": host_counts range exceeds packed batch limits");
        const int tiles = int((int64_t(capacity) + kMxfp4Gn - 1) / kMxfp4Gn);
        const int64_t total_y = int64_t(experts) * int64_t(tiles);
        const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
        mxfp4_expert_gemm_k<FUSED_ACT><<<dim3(gx, gy, 1u), 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, counts, groups, capacity, tiles, total_y, topk, per_expert_input, clamp_scale);
        tqllm_hip::check_launch(name);
        return;
    }
    Mxfp4PackedTileBatch batch{};
    int nb_tiles = 0;
    auto flush = [&]() {
        if (nb_tiles <= 0) return;
        mxfp4_expert_gemm_batched_k<FUSED_ACT><<<dim3(gx, unsigned(nb_tiles), 1u), 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, groups, capacity, topk, per_expert_input, clamp_scale, batch);
        tqllm_hip::check_launch(name);
        nb_tiles = 0;
    };
    for (int e = 0; e < experts; ++e) {
        const int cnt = std::min(host_counts[e], capacity);
        for (int64_t j0 = 0; j0 < int64_t(cnt); j0 += kMxfp4Gn) {
            const int tc = int(std::min<int64_t>(kMxfp4Gn, int64_t(cnt) - j0));
            batch.tiles[nb_tiles++] = Mxfp4PackedTileBatch::pack(e, int(j0), tc);
            if (nb_tiles == Mxfp4PackedTileBatch::kMax) flush();
        }
    }
    flush();
}

}  // namespace

namespace tqllm_cuda {

void mxfp4_expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) {
    launch_expert_matvec("mxfp4_expert_matvec", w, aux, nullptr, nullptr, x, y, nullptr,
                         rows, k, ids, n, topk, per_expert_input, 1u, s);
}

void mxfp4_expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, const int * ids, int n, int topk, cudaStream_t s) {
    launch_expert_matvec("mxfp4_expert_matvec2", wa, auxa, wb, auxb, x, ya, yb,
                         rows, k, ids, n, topk, false, 2u, s);
}

void mxfp4_expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                               int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    launch_expert_matvec_dedup("mxfp4_expert_matvec_dedup", w, aux, nullptr, nullptr, x, y, nullptr,
                               rows, k, dmap, groups, 1u, s);
}

void mxfp4_expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                                const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, const int * dmap, int groups, cudaStream_t s) {
    launch_expert_matvec_dedup("mxfp4_expert_matvec_dedup2", wa, auxa, wb, auxb, x, ya, yb,
                               rows, k, dmap, groups, 2u, s);
}

void mxfp4_expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                       int rows, int k, const int * counts, const int * groups, int capacity,
                       int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_mxfp4_expert_gemm<false>("mxfp4_expert_gemm", w, aux, x, reinterpret_cast<uint16_t *>(y),
                                    rows, k, counts, nullptr, groups, capacity, experts, topk,
                                    per_expert_input, 0.0f, s);
}

void mxfp4_expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                        int rows, int k, const int * counts, const int * host_counts,
                                        const int * groups, int capacity, int experts, int topk,
                                        bool per_expert_input, cudaStream_t s) {
    launch_mxfp4_expert_gemm<false>("mxfp4_expert_gemm_with_host_counts", w, aux, x,
                                    reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                    groups, capacity, experts, topk, per_expert_input, 0.0f, s);
}

void mxfp4_expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                          int rows, int k, float clamp_scale, const int * counts,
                                          const int * host_counts, const int * groups, int capacity,
                                          int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_mxfp4_expert_gemm<true>("mxfp4_expert_gemm_clamped_relu_sqr_h", w, aux, x,
                                   reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                   groups, capacity, experts, topk, per_expert_input, clamp_scale, s);
}

}  // namespace tqllm_cuda
