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
//   - Tile: BM = 128 output rows x BN = 64 token assignments, 256 threads (8 waves).
//   - Stages 8 MXFP4 blocks (BK_W = 256 -> 128 contiguous bytes/row = 1 full RDNA3/4 cache line) into XOR-swizzled
//     raw 4-bit LDS `sWraw[128][8][16]` (16 KiB) and double-buffers XOR-swizzled FP16 activations in
//     `sX[2][64][8]` (16 KiB of 16B `uint4` chunks, BK_X = 64 = 128 B/token, 0% bank conflicts on ds_load_b128),
//     keeping total LDS at 32 KiB with one barrier per weight slab plus one per activation handoff (5 per 256 K-step)
//     and zero FP16 weight LDS (2 CTAs/CU on gfx1201 and gfx1100 batched; 0 spills on both gfx1100 and gfx1201).
//   - Holds each thread's 8 E8M0 block scales in 2 VGPRs (`aux0, aux1`), decodes E2M1 straight from `sWraw` into
//     WMMA FP16 fragments via v_perm_b32, and reuses a single `F32Acc bdot` across col-groups.
constexpr int kMxfp4Gm = 128;
constexpr int kMxfp4Gn = 64;
constexpr int kMxfp4WBlocks = 8;                     // 8 MXFP4 blocks = 256 K = 128 B/row (1 full cache line)
constexpr int kMxfp4XSub = kMxfp4WBlocks / 2;        // 4 sub-steps of BK_X = 64 (2 MXFP4 blocks = 128 B/token)
constexpr int kMxfp4ColGroups = kMxfp4Gn / 16;       // 4 x 16-col WMMA tiles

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

// Decode 8 E2M1 nibbles packed in the low nibbles of two uint32_t words into 8 IEEE-754 FP16 values (uint4).
__device__ __forceinline__ uint4 decode8_lo_f16(uint32_t x, uint32_t y) {
    return make_uint4(
        e2m1_f16x2(x, x >> 8),
        e2m1_f16x2(x >> 16, x >> 24),
        e2m1_f16x2(y, y >> 8),
        e2m1_f16x2(y >> 16, y >> 24));
}

__device__ __forceinline__ void decode_wraw_block_to_frags(
    const uint8_t * raw16, uint32_t lane, tqllm_hip::wmma::F16Frag & fw0, tqllm_hip::wmma::F16Frag & fw1
) {
#if defined(__GFX12__)
    uint2 p;
    __builtin_memcpy(&p, raw16 + ((lane >> 4) << 3), sizeof(p));
    fw0 = __builtin_bit_cast(tqllm_hip::wmma::F16Frag, decode8_lo_f16(p.x, p.y));
    fw1 = __builtin_bit_cast(tqllm_hip::wmma::F16Frag, decode8_lo_f16(p.x >> 4, p.y >> 4));
#else
    (void) lane;
    uint4 q;
    __builtin_memcpy(&q, raw16, sizeof(q));
    struct U4x2 { uint4 a, b; };
    fw0 = __builtin_bit_cast(tqllm_hip::wmma::F16Frag, U4x2{decode8_lo_f16(q.x, q.y), decode8_lo_f16(q.z, q.w)});
    fw1 = __builtin_bit_cast(tqllm_hip::wmma::F16Frag,
                             U4x2{decode8_lo_f16(q.x >> 4, q.y >> 4), decode8_lo_f16(q.z >> 4, q.w >> 4)});
#endif
}

__device__ __forceinline__ tqllm_hip::wmma::F16Frag load_sx_frag_swz(
    const uint4 (&sX_buf)[kMxfp4Gn][8], int row, int c_even, uint32_t lane
) {
    const int swz_base = row & 7;
#if defined(__GFX12__)
    const int c = c_even + int(lane >> 4);
    return __builtin_bit_cast(tqllm_hip::wmma::F16Frag, sX_buf[row][c ^ swz_base]);
#else
    (void) lane;
    struct U4x2 { uint4 a, b; };
    return __builtin_bit_cast(tqllm_hip::wmma::F16Frag,
                              U4x2{sX_buf[row][(c_even + 0) ^ swz_base], sX_buf[row][(c_even + 1) ^ swz_base]});
#endif
}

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
    alignas(16) __shared__ uint8_t sWraw[kMxfp4Gm][kMxfp4WBlocks][16];
    alignas(16) __shared__ uint4 sX[2][kMxfp4Gn][8];

    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_warp = int(warp) * 16;
    const int r_lane = wmma::out_b_idx(lane);

    wmma::F32Acc acc[kMxfp4ColGroups];
#pragma unroll
    for (int ni = 0; ni < kMxfp4ColGroups; ++ni) acc[ni] = wmma::zero_f32();

    const int nb = k >> 5;
    const size_t w_stride = size_t(k) >> 1;
    const size_t exp_row_base = size_t(e) * size_t(rows);
    const int64_t g_base = int64_t(e) * int64_t(capacity) + int64_t(j0);
    const int lane_r = tid >> 3;   // 0..31 (8 contiguous threads per row -> 128 B = 1 full cache line)
    const int lane_c = tid & 7;    // 0..7  (each thread loads 16 B = 1 MXFP4 block or 8 FP16 elems)
    const int swz_c = lane_c ^ (lane_r & 7);
    const int active_cols = (tile_cnt + 15) & ~15;

    const int a0 = (lane_r < tile_cnt) ? groups[g_base + int64_t(lane_r)] : -1;
    const int a1 = (lane_r + 32 < tile_cnt) ? groups[g_base + int64_t(lane_r + 32)] : -1;
    // Keep x row indices (not nullable pointers) so LLVM keeps global address space (pure global_load_b128, 0 flat_load).
    const int x_idx0 = (a0 >= 0) ? (per_expert ? a0 : (a0 / topk)) : -1;
    const int x_idx1 = (a1 >= 0) ? (per_expert ? a1 : (a1 / topk)) : -1;

    auto load_x_tile = [&](int b_sub, uint4 & xv0, uint4 & xv1) {
        const bool blk_ok = (b_sub + (lane_c >> 2) < nb);
        const size_t off = (size_t(b_sub) << 5) + size_t(lane_c << 3);
        xv0 = make_uint4(0u, 0u, 0u, 0u);
        xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (x_idx0 >= 0 && blk_ok) {
            __builtin_memcpy(&xv0, __builtin_assume_aligned(x + size_t(x_idx0) * size_t(k) + off, 16), sizeof(xv0));
        }
        if (x_idx1 >= 0 && blk_ok) {
            __builtin_memcpy(&xv1, __builtin_assume_aligned(x + size_t(x_idx1) * size_t(k) + off, 16), sizeof(xv1));
        }
    };
    auto store_x_tile = [&](int buf, uint4 xv0, uint4 xv1) {
        if (lane_r < active_cols) sX[buf][lane_r][swz_c] = xv0;
        if (lane_r + 32 < active_cols) sX[buf][lane_r + 32][swz_c] = xv1;
    };

    const int gr_self = r0 + r_warp + r_lane;

    uint4 xv0, xv1;
    load_x_tile(0, xv0, xv1);
    store_x_tile(0, xv0, xv1);

    for (int b_base = 0; b_base < nb; b_base += kMxfp4WBlocks) {
        const bool blk_w_ok = (b_base + lane_c < nb);
        // Issue all 4 weight global_load_b128s together before storing into sWraw so VMEM latencies overlap.
        uint4 wv[4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int rw = lane_r + it * 32;
            const int gr = r0 + rw;
            wv[it] = make_uint4(0u, 0u, 0u, 0u);
            if (gr < rows && blk_w_ok) {
                const uint8_t * wp = w + (exp_row_base + size_t(gr)) * w_stride + size_t(b_base + lane_c) * 16u;
                __builtin_memcpy(&wv[it], __builtin_assume_aligned(wp, 16), sizeof(wv[it]));
            }
        }

        uint32_t aux0 = 0u, aux1 = 0u;
        if (gr_self < rows) {
            const uint8_t * ap = aux + (exp_row_base + size_t(gr_self)) * size_t(nb) + size_t(b_base);
            if (b_base + kMxfp4WBlocks <= nb) {
                __builtin_memcpy(&aux0, ap, 4);
                __builtin_memcpy(&aux1, ap + 4, 4);
            } else {
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    if (b_base + sb < nb) aux0 |= uint32_t(ap[sb]) << (sb * 8);
                    if (b_base + 4 + sb < nb) aux1 |= uint32_t(ap[4 + sb]) << (sb * 8);
                }
            }
        }

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int rw = lane_r + it * 32;
            __builtin_memcpy(&sWraw[rw][swz_c][0], &wv[it], sizeof(wv[it]));
        }
        __syncthreads();

#pragma unroll 1
        for (int sub = 0; sub < kMxfp4XSub; ++sub) {
            const int b_sub = b_base + sub * 2;
            if (b_sub >= nb) break;
            const int cur = sub & 1;
            const bool has_next_x = (b_sub + 2 < nb);
            if (has_next_x) load_x_tile(b_sub + 2, xv0, xv1);

#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                if (b_sub + sb >= nb) break;
                const int w_idx = sub * 2 + sb;
                const int swz = w_idx ^ (r_lane & 7);
                wmma::F16Frag fw0, fw1;
                decode_wraw_block_to_frags(&sWraw[r_warp + r_lane][swz][0], lane, fw0, fw1);
                const float d = e8m0(uint8_t((aux0 >> (sb * 8)) & 0xFFu));
                const int c_base = sb * 4;
#pragma unroll
                for (int ni = 0; ni < kMxfp4ColGroups; ++ni) {
                    if (ni * 16 >= tile_cnt) break;
                    const int x_row = ni * 16 + r_lane;
                    const wmma::F16Frag fx0 = load_sx_frag_swz(sX[cur], x_row, c_base + 0, lane);
                    const wmma::F16Frag fx1 = load_sx_frag_swz(sX[cur], x_row, c_base + 2, lane);
                    wmma::F32Acc bdot = wmma::mma_f16(fx0, fw0, wmma::zero_f32());
                    bdot = wmma::mma_f16(fx1, fw1, bdot);
#pragma unroll
                    for (int i = 0; i < wmma::kAccRegs; ++i) acc[ni][i] = fmaf(bdot[i], d, acc[ni][i]);
                }
            }

            aux0 = (aux0 >> 16) | (aux1 << 16);
            aux1 >>= 16;
            if (has_next_x) {
                store_x_tile(cur ^ 1, xv0, xv1);
                __syncthreads();
            }
        }
    }

    if (gr_self < rows) {
#pragma unroll
        for (int ni = 0; ni < kMxfp4ColGroups; ++ni) {
            const int c0 = ni * 16;
            if (c0 >= tile_cnt) break;
            int a_col[wmma::kAccRegs];
            const bool full_group = (c0 + 16 <= tile_cnt);
            if (full_group) {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    a_col[i] = groups[g_base + int64_t(c0 + wmma::out_a_idx(lane, i))];
                }
            } else {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    const int col = c0 + wmma::out_a_idx(lane, i);
                    a_col[i] = (col < tile_cnt) ? groups[g_base + int64_t(col)] : -1;
                }
            }
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const int a = a_col[i];
                if (a >= 0) {
                    y16[size_t(a) * size_t(rows) + size_t(gr_self)] =
                        pack_mxfp4_gemm_out<FUSED_ACT>(acc[ni][i], clamp_scale);
                }
            }
        }
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256, 2) mxfp4_expert_gemm_k(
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
        // Ensure all waves finish reading sX/sWraw before the next grid-stride tile reuses LDS.
        __syncthreads();
    }
}

template <bool FUSED_ACT>
__global__ void __launch_bounds__(256, 2) mxfp4_expert_gemm_batched_k(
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
