// Native AMD ROCm/HIP wave32 routed-expert GGML_MXFP4 (type 39) matvec, dedup, and LDS-tiled grouped GEMM kernels.
#include "mxfp4_hip.cuh"
#include "device_caps.hpp"
#include "hip_wmma.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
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
    const int e = ids[a];
    if (e < 0) return;
    __shared__ float s_lut[16];
    init_e2m1_lds(s_lut);
    const int row = int(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    const int lane = int(threadIdx.x) & (kW - 1);
    if (row >= rows) return;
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
        acc = dot32_acc(wr[b], e8m0(sr[b]), xr + (b << 5), s_lut, acc);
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
    __shared__ float s_lut[16];
    __shared__ float s_acc[tqllm_cuda::kDedupCols][128];
    init_e2m1_lds(s_lut);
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
            for (int b = lane; b < nb; b += kW) acc0 = dot32_acc(wr[b], e8m0(sr[b]), xr + (b << 5), s_lut, acc0);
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
                unpack32_f32(wr[b], s_lut, wu);
                const int col = b << 5;
                acc0 = dot32_unpacked_acc(wu, d, x0 + col, acc0);
                acc1 = dot32_unpacked_acc(wu, d, x1 + col, acc1);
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
            unpack32_f32(wr[b], s_lut, wu);
            const int col = b << 5;
#pragma unroll 1
            for (int c = 0; c < nc; ++c) {
                s_acc[c][threadIdx.x] = dot32_unpacked_acc(wu, d, x + size_t(rec[2 + c]) * size_t(k) + col,
                                                           s_acc[c][threadIdx.x]);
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
void dispatch_subwave(const char * name, int rows, int k, unsigned gy, unsigned gz, LaunchFn && fn) {
    const int nb = k >> 5;
    auto check_gx = [&](uint64_t gx) {
        if (gx * 128u > uint64_t(std::numeric_limits<uint32_t>::max()))
            throw std::invalid_argument(std::string(name) + ": launch grid.x * block.x overflows uint32");
        return unsigned(gx);
    };
    if (nb <= 24) {
        fn.template operator()<8>(dim3(check_gx((uint64_t(rows) + 15u) / 16u), gy, gz));
    } else if (nb <= 64) {
        fn.template operator()<16>(dim3(check_gx((uint64_t(rows) + 7u) / 8u), gy, gz));
    } else {
        fn.template operator()<32>(dim3(check_gx((uint64_t(rows) + 3u) / 4u), gy, gz));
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
    dispatch_subwave(name, rows, k, unsigned(n * topk), gz, [&]<int kW>(dim3 grid) {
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
    dispatch_subwave(name, rows, k, gy, gz, [&]<int kW>(dim3 grid) {
        mxfp4_expert_matvec_dedup_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, dmap, groups);
    });
    tqllm_hip::check_launch(name);
}

// Native wave32 WMMA FP16 grouped MXFP4 GEMM:
//   - Tile: BM = 128 output rows x BN = 64 token assignments x BK = 32 (1 MXFP4 block per K-step), 256 threads (8 waves).
//   - Wave w owns 16 output rows (w * 16 .. w * 16 + 15) across all active 16-col groups (ni = 0..3), so all 8 waves
//     stay active even on small expert batches (tile_cnt <= 16).
//   - Passing X as WMMA operand A and W as operand B maps lane & 15 to the weight row: one sD scale load per lane per
//     K-block and 100% coalesced 32B epilogue stores with zero LDS transpose.
//   - Padded stride 40 halfs (80 B/row = 20 banks) keeps every row 16-byte aligned with 0% LDS bank conflicts on
//     ds_read_b128 across both RDNA3 (gfx11) and RDNA4 (gfx12). Total LDS = 16 KiB.
constexpr int kMxfp4Gm = 128;
constexpr int kMxfp4Gn = 64;
constexpr int kMxfp4Gk = 32;
constexpr int kMxfp4WmmaStride = kMxfp4Gk + 8;  // 40 halfs = 80 B (16B aligned, 0% bank conflicts)
constexpr int kMxfp4ColGroups = kMxfp4Gn / 16;  // 4 x 16-col WMMA tiles

struct Mxfp4PackedTileBatch {
    static_assert(kMxfp4Gn == 64, "Mxfp4PackedTileBatch assumes 64-column tiles");
    static constexpr int kMax = 768;
    static constexpr int kMaxExperts = 16384;
    static constexpr int kMaxCapacity = 262144;  // (j0 >> 6) fits in 12 bits for j0 <= 262080
    uint32_t tiles[kMax];
    static uint32_t pack(int e, int j0, int cnt) noexcept {
        return (uint32_t(e) & 0x3FFFu) |
               ((uint32_t(j0 >> 6) & 0x0FFFu) << 14) |
               ((uint32_t(cnt - 1) & 0x3Fu) << 26);
    }
    __device__ static void unpack(uint32_t v, int & e, int & j0, int & cnt) noexcept {
        e = int(v & 0x3FFFu);
        j0 = int((v >> 14) & 0x0FFFu) << 6;
        cnt = int((v >> 26) & 0x3Fu) + 1;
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
    namespace wmma = tqllm_hip::wmma;
    alignas(16) __shared__ uint16_t sW[kMxfp4Gm][kMxfp4WmmaStride];
    alignas(16) __shared__ uint16_t sX[kMxfp4Gn][kMxfp4WmmaStride];
    alignas(16) __shared__ float sD[kMxfp4Gm];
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

    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_warp = int(warp) * 16;
    const int r_lane = wmma::out_b_idx(lane);

    wmma::F32Acc acc[kMxfp4ColGroups];
#pragma unroll
    for (int ni = 0; ni < kMxfp4ColGroups; ++ni) acc[ni] = wmma::zero_f32();

    const int nb = k >> 5;
    const size_t exp_row_base = size_t(e) * size_t(rows);
    const int w_r = tid >> 1;   // 0..127 (2 threads per weight row, 8B = 16 nibbles each)
    const int w_h = tid & 1;    // 0..1
    const int x_c = tid >> 2;   // 0..63 (4 threads per token row, 16B = 8 halfs each)
    const int x_q = tid & 3;    // 0..3
    const int gr = r0 + w_r;
    const bool row_ok = gr < rows;
    const size_t row_idx = exp_row_base + size_t(gr);
    const uint8_t * w_row = row_ok ? (w + row_idx * (size_t(k) >> 1)) : nullptr;
    const uint8_t * aux_row = row_ok ? (aux + row_idx * size_t(nb)) : nullptr;
    const int xr = sXrow[x_c];
    const uint16_t * x_row = (xr >= 0) ? (reinterpret_cast<const uint16_t *>(x) + size_t(xr) * size_t(k)) : nullptr;
    const int active_cols = (tile_cnt + 15) & ~15;

    for (int b = 0; b < nb; ++b) {
        // Cooperatively decode 128 rows x 32 E2M1 weights directly into FP16 LDS via v_perm_b32.
        const uint2 p = row_ok ? reinterpret_cast<const uint2 *>(w_row + size_t(b) * 16u)[w_h] : make_uint2(0u, 0u);
        auto decode8 = [](uint32_t x, uint32_t y) -> uint4 {
            return make_uint4(
                e2m1_f16x2(x, x >> 8),
                e2m1_f16x2(x >> 16, x >> 24),
                e2m1_f16x2(y, y >> 8),
                e2m1_f16x2(y >> 16, y >> 24));
        };
        *reinterpret_cast<uint4 *>(&sW[w_r][w_h << 3]) = decode8(p.x, p.y);
        *reinterpret_cast<uint4 *>(&sW[w_r][16 + (w_h << 3)]) = decode8(p.x >> 4, p.y >> 4);
        if (w_h == 0) sD[w_r] = row_ok ? e8m0(aux_row[b]) : 0.0f;

        // Cooperatively stage active token rows x 32 FP16 elements with 16-byte coalesced loads/stores.
        if (x_c < active_cols) {
            const uint4 xv = x_row
                ? *reinterpret_cast<const uint4 *>(x_row + size_t((b << 5) + (x_q << 3)))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sX[x_c][x_q << 3]) = xv;
        }
        __syncthreads();

        wmma::F32Acc bdot[kMxfp4ColGroups];
#pragma unroll
        for (int ni = 0; ni < kMxfp4ColGroups; ++ni) bdot[ni] = wmma::zero_f32();

#pragma unroll
        for (int k0 = 0; k0 < kMxfp4Gk; k0 += 16) {
            const wmma::F16Frag fw = wmma::load_f16_frag_row(&sW[r_warp + r_lane][k0], lane);
#pragma unroll
            for (int ni = 0; ni < kMxfp4ColGroups; ++ni) {
                if (ni * 16 >= tile_cnt) break;
                const wmma::F16Frag fx = wmma::load_f16_frag_row(&sX[ni * 16 + r_lane][k0], lane);
                bdot[ni] = wmma::mma_f16(fx, fw, bdot[ni]);
            }
        }

        const float d = sD[r_warp + r_lane];
#pragma unroll
        for (int ni = 0; ni < kMxfp4ColGroups; ++ni) {
            if (ni * 16 >= tile_cnt) break;
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) acc[ni][i] = fmaf(bdot[ni][i], d, acc[ni][i]);
        }
        if (b + 1 < nb) __syncthreads();
    }

    const int row = r0 + r_warp + r_lane;
    if (row < rows) {
#pragma unroll
        for (int ni = 0; ni < kMxfp4ColGroups; ++ni) {
            if (ni * 16 >= tile_cnt) break;
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const int col = ni * 16 + wmma::out_a_idx(lane, i);
                if (col < tile_cnt) {
                    const int a = sArow[col];
                    if (a >= 0) {
                        y16[size_t(a) * size_t(rows) + size_t(row)] =
                            pack_mxfp4_gemm_out<FUSED_ACT>(acc[ni][i], clamp_scale);
                    }
                }
            }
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
        if (cnt <= j0) continue;
        const int tile_cnt = min(kMxfp4Gn, cnt - j0);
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
    if (uint64_t(gx) * 256u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument(std::string(name) + ": launch grid.x * block.x overflows uint32");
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
