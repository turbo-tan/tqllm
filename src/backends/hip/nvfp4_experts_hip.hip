// Native AMD ROCm/HIP wave32 routed-expert NVF4 (engine id 1018) / GGML_NVFP4G (type 323) matvec, dedup,
// and LDS-tiled FP16 WMMA grouped GEMM kernels (RDNA3 / RDNA4: gfx11xx / gfx12xx).
// Layout matches CUDA q4.cpp (Nvf4 / NVFP4G):
//   - w:   [experts * rows, cols / 2] packed interleaved OCP E2M1 nibbles (lo = even, hi = odd).
//   - aux: [experts * rows, cols / 16 + 4] cols / 16 OCP E4M3fn group scales followed by 1 FP32 row global scale.
#include "nvfp4_hip.cuh"
#include "device_caps.hpp"
#include "hip_wmma.cuh"
#include "quant_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace tqllm_hip::nvfp4;
using tqllm_hip::f16x2;
using tqllm_hip::pad_grid_x;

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
__global__ void __launch_bounds__(128) nvfp4_expert_matvec_k(
    const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
    const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
    const __half * __restrict__ x,
    __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
    int rows, int k, int max_experts, const int * __restrict__ ids, int topk, bool per_expert
) {
    // CTA-uniform early exits before LDS init / __syncthreads() (handles padded RDNA4 cliff CTAs and invalid/skipped slots).
    if (int64_t(blockIdx.x) * (128 / kW) >= int64_t(rows)) return;
    const int a = int(blockIdx.y);
    const int e = ids[a];
    if (e < 0 || e >= max_experts) return;
#if !defined(__GFX12__)
    __shared__ float lut[256];
    init_e4m3_f32_lut_128(lut);
    __syncthreads();
    const float * lut_p = lut;
#else
    const float * lut_p = nullptr;
#endif
    const int row = int(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    const int lane = int(threadIdx.x) & (kW - 1);
    if (row >= rows) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    const int ng = k >> 4;
    const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
    const uint8_t * ar = aux + row_idx * (size_t(ng) + 4u);
    const __half * xr = x + size_t(per_expert ? a : a / topk) * size_t(k);
    float acc = 0.0f;
    for (int b = lane; b < nb; b += kW) {
        acc = dot32_acc(wr[b], load_sc2(ar, b), lut_p, xr + (size_t(b) << 5), acc);
    }
    acc = subwave_sum<kW>(acc);
    if (lane == 0) {
        float gl = 0.0f;
        std::memcpy(&gl, ar + size_t(ng), sizeof(gl));
        y[size_t(a) * size_t(rows) + size_t(row)] = __float2bfloat16_rn(acc * gl);
    }
}

// Deduplicated expert matvec across up to kDedupCols (8) tokens sharing the same expert.
// Bit-identical to nvfp4_expert_matvec_k<kW>: same per-lane block walk, FMA chain, sub-wave reduction, and gl scaling.
template <int kW>
__global__ void __launch_bounds__(128) nvfp4_expert_matvec_dedup_k(
    const uint8_t * __restrict__ wa, const uint8_t * __restrict__ auxa,
    const uint8_t * __restrict__ wb, const uint8_t * __restrict__ auxb,
    const __half * __restrict__ x,
    __nv_bfloat16 * __restrict__ ya, __nv_bfloat16 * __restrict__ yb,
    int rows, int k, int max_experts, const int * __restrict__ dmap, int groups
) {
    // CTA-uniform early exit before LDS init / __syncthreads() (handles padded RDNA4 cliff CTAs).
    if (int64_t(blockIdx.x) * (128 / kW) >= int64_t(rows)) return;
    __shared__ float s_acc[tqllm_cuda::kDedupCols][128];
#if !defined(__GFX12__)
    __shared__ float lut[256];
    init_e4m3_f32_lut_128(lut);
    __syncthreads();
    const float * lut_p = lut;
#else
    const float * lut_p = nullptr;
#endif
    const int row = int(blockIdx.x) * (128 / kW) + (int(threadIdx.x) / kW);
    const int lane = int(threadIdx.x) & (kW - 1);
    if (row >= rows) return;
    const bool second = blockIdx.z != 0;
    const uint8_t * w = second ? wb : wa;
    const uint8_t * aux = second ? auxb : auxa;
    __nv_bfloat16 * y = second ? yb : ya;
    const int nb = k >> 5;
    const int ng = k >> 4;
    const size_t a_stride = size_t(ng) + 4u;
    for (int64_t gi = int64_t(blockIdx.y); gi < int64_t(groups); gi += int64_t(gridDim.y)) {
        const int * rec = dmap + gi * tqllm_cuda::kDedupStride;
        const int e = rec[0];
        if (e < 0 || e >= max_experts) continue;
        const int nc = min(rec[1], tqllm_cuda::kDedupCols);
        if (nc <= 0) continue;
        const size_t row_idx = size_t(e) * size_t(rows) + size_t(row);
        const uint4 * wr = reinterpret_cast<const uint4 *>(w + row_idx * (size_t(k) >> 1));
        const uint8_t * ar = aux + row_idx * a_stride;
        float gl = 0.0f;
        if (lane == 0) std::memcpy(&gl, ar + size_t(ng), sizeof(gl));
        if (nc == 1) {
            const __half * xr = x + size_t(rec[2]) * size_t(k);
            float acc0 = 0.0f;
            for (int b = lane; b < nb; b += kW) {
                acc0 = dot32_acc(wr[b], load_sc2(ar, b), lut_p, xr + (size_t(b) << 5), acc0);
            }
            acc0 = subwave_sum<kW>(acc0);
            if (lane == 0) {
                y[size_t(rec[2 + tqllm_cuda::kDedupCols]) * size_t(rows) + size_t(row)] =
                    __float2bfloat16_rn(acc0 * gl);
            }
            continue;
        }
        if (nc == 2) {
            const __half * x0 = x + size_t(rec[2]) * size_t(k);
            const __half * x1 = x + size_t(rec[3]) * size_t(k);
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int b = lane; b < nb; b += kW) {
                f16x2 wh0[8], wh1[8];
                float s0, s1;
                decode_nvfp4_32(wr[b], load_sc2(ar, b), lut_p, wh0, wh1, s0, s1);
                const size_t col = size_t(b) << 5;
                acc0 = dot32_unpacked_acc<true>(wh0, wh1, s0, s1, x0 + col, acc0);
                acc1 = dot32_unpacked_acc<true>(wh0, wh1, s0, s1, x1 + col, acc1);
            }
            acc0 = subwave_sum<kW>(acc0);
            acc1 = subwave_sum<kW>(acc1);
            if (lane == 0) {
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + 0]) * size_t(rows) + size_t(row)] =
                    __float2bfloat16_rn(acc0 * gl);
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + 1]) * size_t(rows) + size_t(row)] =
                    __float2bfloat16_rn(acc1 * gl);
            }
            continue;
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) s_acc[c][threadIdx.x] = 0.0f;
        for (int b = lane; b < nb; b += kW) {
            f16x2 wh0[8], wh1[8];
            float s0, s1;
            decode_nvfp4_32(wr[b], load_sc2(ar, b), lut_p, wh0, wh1, s0, s1);
            const size_t col = size_t(b) << 5;
#pragma unroll 1
            for (int c = 0; c < nc; ++c) {
                s_acc[c][threadIdx.x] = dot32_unpacked_acc<true>(
                    wh0, wh1, s0, s1, x + size_t(rec[2 + c]) * size_t(k) + col, s_acc[c][threadIdx.x]);
            }
        }
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            const float v = subwave_sum<kW>(s_acc[c][threadIdx.x]);
            if (lane == 0) {
                y[size_t(rec[2 + tqllm_cuda::kDedupCols + c]) * size_t(rows) + size_t(row)] =
                    __float2bfloat16_rn(v * gl);
            }
        }
    }
}

template <class LaunchFn>
void dispatch_subwave(const char * name, int rows, int k, unsigned gy, unsigned gz, LaunchFn && fn) {
    const int nb = k >> 5;
    if (nb <= 24) {
        fn.template operator()<8>(dim3(pad_grid_x((uint64_t(rows) + 15u) / 16u, name), gy, gz));
    } else if (nb <= 64) {
        fn.template operator()<16>(dim3(pad_grid_x((uint64_t(rows) + 7u) / 8u, name), gy, gz));
    } else {
        fn.template operator()<32>(dim3(pad_grid_x((uint64_t(rows) + 3u) / 4u, name), gy, gz));
    }
}

void launch_expert_matvec(const char * name, const void * wa, const void * auxa,
                          const void * wb, const void * auxb, const __half * x,
                          __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, int max_experts, const int * ids, int n, int topk,
                          bool per_expert_input, unsigned gz, cudaStream_t s) {
    tqllm::require_bf16(name);
    const bool pair = (gz == 2u);
    if (!wa || !auxa || !x || !ya || !ids || (pair && (!wb || !auxb || !yb)) ||
        rows <= 0 || k <= 0 || (k & 31) || max_experts <= 0 || n <= 0 || topk <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(x) |
                                 (pair ? reinterpret_cast<uintptr_t>(wb) : 0u);
    if ((align_mask & 15u) != 0u)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    if (int64_t(n) * topk > 65535)
        throw std::invalid_argument(std::string(name) + ": n * topk exceeds the grid limit");
    dispatch_subwave(name, rows, k, unsigned(n * topk), gz, [&]<int kW>(dim3 grid) {
        nvfp4_expert_matvec_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, max_experts, ids, topk, per_expert_input);
    });
    tqllm_hip::check_launch(name);
}

void launch_expert_matvec_dedup(const char * name, const void * wa, const void * auxa,
                                const void * wb, const void * auxb, const __half * x,
                                __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, int max_experts, const int * dmap, int groups,
                                unsigned gz, cudaStream_t s) {
    tqllm::require_bf16(name);
    const bool pair = (gz == 2u);
    if (!wa || !auxa || !x || !ya || !dmap || (pair && (!wb || !auxb || !yb)) ||
        rows <= 0 || k <= 0 || (k & 31) || max_experts <= 0 || groups <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(wa) | reinterpret_cast<uintptr_t>(x) |
                                 (pair ? reinterpret_cast<uintptr_t>(wb) : 0u);
    if ((align_mask & 15u) != 0u)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const unsigned gy = unsigned(groups < tqllm_cuda::kDedupGridGroups ? groups : tqllm_cuda::kDedupGridGroups);
    dispatch_subwave(name, rows, k, gy, gz, [&]<int kW>(dim3 grid) {
        nvfp4_expert_matvec_dedup_k<kW><<<grid, 128, 0, s>>>(
            static_cast<const uint8_t *>(wa), static_cast<const uint8_t *>(auxa),
            static_cast<const uint8_t *>(wb), static_cast<const uint8_t *>(auxb),
            x, ya, yb, rows, k, max_experts, dmap, groups);
    });
    tqllm_hip::check_launch(name);
}

// Native wave32 WMMA FP16 grouped NVF4 GEMM:
//   - Tile: BM = 128 output rows x BN = 64 token assignments x BK = 32 (2 NVF4 16-weight scale groups per K-step),
//     256 threads (8 waves).
//   - Wave w owns 16 output rows (w * 16 .. w * 16 + 15) across all active 16-col groups (ni = 0..3), keeping all
//     8 waves active even on small expert batches (tile_cnt <= 16).
//   - Each 16-weight E4M3 group aligns 1:1 with a 16x16x16 FP16 WMMA step (`ks = 0, 1`): bdot is scaled immediately by
//     sS[ks][row] into FP32 acc, and the row's FP32 global scale `gl` is applied once in the epilogue (avoids sc * gl
//     FP32 overflow and 0 * Inf = NaN).
//   - Padded stride 40 halfs (80 B/row, 16B aligned) minimizes LDS bank conflicts on ds_read_b128 across RDNA3
//     (gfx11) and RDNA4 (gfx12). Total LDS = 16.5 KiB (gfx12) / 17.5 KiB (gfx11).
constexpr int kNvfp4Gm = 128;
constexpr int kNvfp4Gn = 64;
constexpr int kNvfp4Gk = 32;
constexpr int kNvfp4WmmaStride = kNvfp4Gk + 8;  // 40 halfs = 80 B (16B aligned)
constexpr int kNvfp4ColGroups = kNvfp4Gn / 16;  // 4 x 16-col WMMA tiles

struct Nvfp4PackedTileBatch {
    static_assert(kNvfp4Gn == 64, "Nvfp4PackedTileBatch assumes 64-column tiles");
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
__device__ __forceinline__ uint16_t pack_nvfp4_gemm_out(float acc, float clamp_scale) {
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
__device__ __forceinline__ void nvfp4_gemm_run_tile(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, int r0, int e, int j0, int tile_cnt, float clamp_scale,
    const float * __restrict__ lut_p
) {
    namespace wmma = tqllm_hip::wmma;
    alignas(16) __shared__ uint16_t sW[kNvfp4Gm][kNvfp4WmmaStride];
    alignas(16) __shared__ uint16_t sX[kNvfp4Gn][kNvfp4WmmaStride];
    alignas(16) __shared__ float sS[2][kNvfp4Gm];
    __shared__ int sArow[kNvfp4Gn];
    __shared__ int sXrow[kNvfp4Gn];

    const int tid = int(threadIdx.x);
    if (tid < kNvfp4Gn) {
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

    wmma::F32Acc acc[kNvfp4ColGroups];
#pragma unroll
    for (int ni = 0; ni < kNvfp4ColGroups; ++ni) acc[ni] = wmma::zero_f32();

    const int nb = k >> 5;
    const int ng = k >> 4;
    const size_t a_stride = size_t(ng) + 4u;
    const size_t exp_row_base = size_t(e) * size_t(rows);
    const int w_r = tid >> 1;   // 0..127 (2 threads per weight row, 8B = 16 interleaved E2M1 weights each)
    const int w_h = tid & 1;    // 0..1 (group 0 = K+0..15, group 1 = K+16..31)
    const int x_c = tid >> 2;   // 0..63 (4 threads per token row, 16B = 8 halfs each)
    const int x_q = tid & 3;    // 0..3
    const int gr = r0 + w_r;
    const bool row_ok = gr < rows;
    const size_t row_idx = exp_row_base + size_t(gr);
    const uint8_t * w_row = row_ok ? (w + row_idx * (size_t(k) >> 1)) : nullptr;
    const uint8_t * aux_row = row_ok ? (aux + row_idx * a_stride) : nullptr;
    const int xr = sXrow[x_c];
    const uint16_t * x_row = (xr >= 0) ? (reinterpret_cast<const uint16_t *>(x) + size_t(xr) * size_t(k)) : nullptr;
    const int active_cols = (tile_cnt + 15) & ~15;

    for (int b = 0; b < nb; ++b) {
        // Cooperatively decode 128 rows x 32 interleaved E2M1 weights directly into FP16 LDS via v_perm_b32.
        const uint2 p = row_ok ? reinterpret_cast<const uint2 *>(w_row + size_t(b) * 16u)[w_h] : make_uint2(0u, 0u);
        *reinterpret_cast<uint4 *>(&sW[w_r][(w_h << 4) + 0]) = decode_nvfp4_8_u4(p.x);
        *reinterpret_cast<uint4 *>(&sW[w_r][(w_h << 4) + 8]) = decode_nvfp4_8_u4(p.y);
        if (w_h == 0) {
            float s0 = 0.0f, s1 = 0.0f;
            if (row_ok) decode_e4m3_pair(load_sc2(aux_row, b), lut_p, s0, s1);
            sS[0][w_r] = s0;
            sS[1][w_r] = s1;
        }

        // Cooperatively stage active token rows x 32 FP16 elements with 16-byte coalesced loads/stores.
        if (x_c < active_cols) {
            const uint4 xv = x_row
                ? *reinterpret_cast<const uint4 *>(x_row + (size_t(b) << 5) + size_t(x_q << 3))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sX[x_c][x_q << 3]) = xv;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16;
            const wmma::F16Frag fw = wmma::load_f16_frag_row(&sW[r_warp + r_lane][k0], lane);
            const float sc = sS[ks][r_warp + r_lane];
#pragma unroll
            for (int ni = 0; ni < kNvfp4ColGroups; ++ni) {
                if (ni * 16 >= tile_cnt) break;
                const wmma::F16Frag fx = wmma::load_f16_frag_row(&sX[ni * 16 + r_lane][k0], lane);
                const wmma::F32Acc bdot = wmma::mma_f16(fx, fw, wmma::zero_f32());
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) acc[ni][i] = fmaf(bdot[i], sc, acc[ni][i]);
            }
        }
        if (b + 1 < nb) __syncthreads();
    }

    const int row = r0 + r_warp + r_lane;
    if (row < rows) {
        const uint8_t * out_aux = aux + (exp_row_base + size_t(row)) * a_stride;
        float gl = 0.0f;
        std::memcpy(&gl, out_aux + size_t(ng), sizeof(gl));
#pragma unroll
        for (int ni = 0; ni < kNvfp4ColGroups; ++ni) {
            if (ni * 16 >= tile_cnt) break;
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const int col = ni * 16 + wmma::out_a_idx(lane, i);
                if (col < tile_cnt) {
                    const int a = sArow[col];
                    if (a >= 0) {
                        y16[size_t(a) * size_t(rows) + size_t(row)] =
                            pack_nvfp4_gemm_out<FUSED_ACT>(acc[ni][i] * gl, clamp_scale);
                    }
                }
            }
        }
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256) nvfp4_expert_gemm_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ counts, const int * __restrict__ groups,
    int capacity, int tiles, int64_t total_y, int topk, bool per_expert, float clamp_scale
) {
    const int r0 = int(blockIdx.x) * kNvfp4Gm;
    if (r0 >= rows) return;  // CTA-uniform early exit before LDS LUT init
#if !defined(__GFX12__)
    __shared__ float sLut[256];
    init_e4m3_f32_lut_256(sLut);
    __syncthreads();
    const float * lut_p = sLut;
#else
    const float * lut_p = nullptr;
#endif
    for (int64_t y_idx = int64_t(blockIdx.y); y_idx < total_y; y_idx += int64_t(gridDim.y)) {
        const int e = int(y_idx / tiles);
        const int j0 = int(y_idx % tiles) * kNvfp4Gn;
        const int cnt = min(counts[e], capacity);
        if (cnt <= j0) continue;
        const int tile_cnt = min(kNvfp4Gn, cnt - j0);
        nvfp4_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                       topk, per_expert, r0, e, j0, tile_cnt, clamp_scale, lut_p);
        // Ensure all waves finish reading sArow in the epilogue before the next grid-stride tile reuses LDS.
        __syncthreads();
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256) nvfp4_expert_gemm_batched_k(
    const uint8_t * __restrict__ w, const uint8_t * __restrict__ aux,
    const __half * __restrict__ x, uint16_t * __restrict__ y16,
    int rows, int k, const int * __restrict__ groups, int capacity,
    int topk, bool per_expert, float clamp_scale, Nvfp4PackedTileBatch batch
) {
    const int r0 = int(blockIdx.x) * kNvfp4Gm;
    if (r0 >= rows) return;  // CTA-uniform early exit before LDS LUT init
#if !defined(__GFX12__)
    __shared__ float sLut[256];
    init_e4m3_f32_lut_256(sLut);
    __syncthreads();
    const float * lut_p = sLut;
#else
    const float * lut_p = nullptr;
#endif
    int e = 0, j0 = 0, tile_cnt = 0;
    Nvfp4PackedTileBatch::unpack(batch.tiles[blockIdx.y], e, j0, tile_cnt);
    nvfp4_gemm_run_tile<FUSED_ACT>(w, aux, x, y16, rows, k, groups, capacity,
                                   topk, per_expert, r0, e, j0, tile_cnt, clamp_scale, lut_p);
}

template <bool FUSED_ACT>
void launch_nvfp4_expert_gemm(const char * name, const void * w, const void * aux, const __half * x,
                              uint16_t * y16, int rows, int k, const int * counts, const int * host_counts,
                              const int * groups, int capacity, int experts, int topk,
                              bool per_expert_input, float clamp_scale, cudaStream_t s) {
    tqllm::require_bf16(name);
    if (experts < 0 || capacity < 0)
        throw std::invalid_argument(std::string(name) + ": negative experts or capacity");
    if (experts == 0 || capacity == 0) return;
    if (!w || !aux || !x || !y16 || (!counts && !host_counts) || !groups ||
        rows <= 0 || k <= 0 || (k & 31) || topk <= 0) {
        throw std::invalid_argument(std::string(name) + ": invalid shape");
    }
    if ((reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument(std::string(name) + ": w and x must be 16-byte aligned");
    const unsigned gx = unsigned((int64_t(rows) + kNvfp4Gm - 1) / kNvfp4Gm);
    if (uint64_t(gx) * 256u > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument(std::string(name) + ": launch grid.x * block.x overflows uint32");
    const bool use_packed_host = (host_counts != nullptr) &&
                                 (experts <= Nvfp4PackedTileBatch::kMaxExperts) &&
                                 (capacity <= Nvfp4PackedTileBatch::kMaxCapacity);
    if (!use_packed_host) {
        if (!counts)
            throw std::invalid_argument(std::string(name) + ": host_counts range exceeds packed batch limits");
        const int tiles = int((int64_t(capacity) + kNvfp4Gn - 1) / kNvfp4Gn);
        const int64_t total_y = int64_t(experts) * int64_t(tiles);
        const unsigned gy = unsigned(total_y < 65535 ? total_y : 65535);
        nvfp4_expert_gemm_k<FUSED_ACT><<<dim3(gx, gy, 1u), 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, counts, groups, capacity, tiles, total_y, topk, per_expert_input, clamp_scale);
        tqllm_hip::check_launch(name);
        return;
    }
    Nvfp4PackedTileBatch batch{};
    int nb_tiles = 0;
    auto flush = [&]() {
        if (nb_tiles <= 0) return;
        nvfp4_expert_gemm_batched_k<FUSED_ACT><<<dim3(gx, unsigned(nb_tiles), 1u), 256, 0, s>>>(
            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(aux),
            x, y16, rows, k, groups, capacity, topk, per_expert_input, clamp_scale, batch);
        tqllm_hip::check_launch(name);
        nb_tiles = 0;
    };
    for (int e = 0; e < experts; ++e) {
        const int cnt = std::min(host_counts[e], capacity);
        for (int64_t j0 = 0; j0 < int64_t(cnt); j0 += kNvfp4Gn) {
            const int tc = int(std::min<int64_t>(kNvfp4Gn, int64_t(cnt) - j0));
            batch.tiles[nb_tiles++] = Nvfp4PackedTileBatch::pack(e, int(j0), tc);
            if (nb_tiles == Nvfp4PackedTileBatch::kMax) flush();
        }
    }
    flush();
}

}  // namespace

namespace tqllm_hip::nvfp4 {

void expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                   int rows, int k, int max_experts, const int * ids, int n, int topk,
                   bool per_expert_input, cudaStream_t s) {
    launch_expert_matvec("nvfp4_expert_matvec", w, aux, nullptr, nullptr, x, y, nullptr,
                         rows, k, max_experts, ids, n, topk, per_expert_input, 1u, s);
}

void expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                    const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                    int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s) {
    launch_expert_matvec("nvfp4_expert_matvec2", wa, auxa, wb, auxb, x, ya, yb,
                         rows, k, max_experts, ids, n, topk, false, 2u, s);
}

void expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    launch_expert_matvec_dedup("nvfp4_expert_matvec_dedup", w, aux, nullptr, nullptr, x, y, nullptr,
                               rows, k, max_experts, dmap, groups, 1u, s);
}

void expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s) {
    launch_expert_matvec_dedup("nvfp4_expert_matvec_dedup2", wa, auxa, wb, auxb, x, ya, yb,
                               rows, k, max_experts, dmap, groups, 2u, s);
}

void expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                 int rows, int k, const int * counts, const int * groups, int capacity,
                 int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_nvfp4_expert_gemm<false>("nvfp4_expert_gemm", w, aux, x, reinterpret_cast<uint16_t *>(y),
                                    rows, k, counts, nullptr, groups, capacity, experts, topk,
                                    per_expert_input, 0.0f, s);
}

void expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                  int rows, int k, const int * counts, const int * host_counts,
                                  const int * groups, int capacity, int experts, int topk,
                                  bool per_expert_input, cudaStream_t s) {
    launch_nvfp4_expert_gemm<false>("nvfp4_expert_gemm_with_host_counts", w, aux, x,
                                    reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                    groups, capacity, experts, topk, per_expert_input, 0.0f, s);
}

void expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                    int rows, int k, float clamp_scale, const int * counts,
                                    const int * host_counts, const int * groups, int capacity,
                                    int experts, int topk, bool per_expert_input, cudaStream_t s) {
    launch_nvfp4_expert_gemm<true>("nvfp4_expert_gemm_clamped_relu_sqr_h", w, aux, x,
                                   reinterpret_cast<uint16_t *>(y), rows, k, counts, host_counts,
                                   groups, capacity, experts, topk, per_expert_input, clamp_scale, s);
}

}  // namespace tqllm_hip::nvfp4
