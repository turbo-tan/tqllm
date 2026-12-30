// Native AMD ROCm/HIP wave32 BF16 WMMA bidirectional FlashAttention-2 for vision encoders (hd == 128).
// Portable SIMT vision kernels are compiled directly from src/vision/vision.cu; this TU supplies the
// backend-native vis_flash_attn_bf16_128_tc() fast path across RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
#include "vision_kernels.cuh"
#include "device_caps.hpp"
#include "hip_device.cuh"
#include "hip_wmma.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace tqllm_cuda {
namespace {

__device__ __forceinline__ void copy_16b(void * dst, const void * src) {
    uint4 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(src, 16), sizeof(v));
    __builtin_memcpy(__builtin_assume_aligned(dst, 16), &v, sizeof(v));
}

__device__ __forceinline__ void zero_16b(void * dst) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    __builtin_memcpy(__builtin_assume_aligned(dst, 16), &z, sizeof(z));
}

// Native wave32 BF16 WMMA bidirectional FlashAttention-2 for hd == 128 on RDNA3/RDNA4 (gfx11xx/gfx12xx).
// - 4 wave32 warps (128 threads), Br = 64 query rows (16/warp), Bc = 32 K/V rows/tile, 26,112 B flat 1D LDS
//   (sQ [64*136] + shared sKV [32*136], 0% bank conflicts on 16B stores, load_bf16_frag_row, and load_bf16_frag_col<136>).
// - Computes S^T = K @ Q^T and O^T = V^T @ P^T so each lane owns one query row (lane & 15) paired with (lane ^ 16):
//   tile softmax needs zero LDS and only two wave32 XOR-16 shuffles, and P converts in registers to BF16Frag.
__global__ void __launch_bounds__(128)
flash_attn_bf16_128_hip_k(const __nv_bfloat16 * __restrict__ qkv, __nv_bfloat16 * __restrict__ out,
                          int N, int heads, float scale) {
    namespace wmma = tqllm_hip::wmma;
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int D = 128;
    constexpr int LDS_D = D + 8;  // 136 bf16 (272 B): 16B aligned, kStride % 16 == 8 -> 0% bank conflicts

    alignas(16) __shared__ uint16_t sQ[Br * LDS_D];
    alignas(16) __shared__ uint16_t sKV[Bc * LDS_D];

    const int q_block = int(blockIdx.x) * Br;
    const int h = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const uint32_t warp = uint32_t(tid) >> 5;
    const uint32_t lane = uint32_t(tid) & 31u;
    const int r_lane = wmma::out_b_idx(lane);

    const size_t ld = size_t(3) * size_t(heads) * size_t(D);
    const size_t ld_o = size_t(heads) * size_t(D);
    const float scale_log2e = scale * 1.4426950408889634f;
    const auto * qkv_u16 = reinterpret_cast<const uint16_t *>(qkv);

    const int load_r = tid >> 4;        // 0..7 (8 rows loaded in parallel per step)
    const int load_c = (tid & 15) * 8;  // 0, 8, ..., 120 (8 BF16 = 16 B)

#pragma unroll
    for (int r = 0; r < Br; r += 8) {
        const int row = r + load_r;
        const int gq = q_block + row;
        uint16_t * dst_q = sQ + row * LDS_D + load_c;
        if (gq < N) {
            copy_16b(dst_q, qkv_u16 + size_t(gq) * ld + size_t(h) * D + load_c);
        } else {
            zero_16b(dst_q);
        }
    }

    const int q_lds_row = int(warp) * 16 + r_lane;
    wmma::F32Acc o_acc[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = wmma::zero_f32();
    float m = -INFINITY;
    float l = 0.0f;

    for (int kv0 = 0; kv0 < N; kv0 += Bc) {
#pragma unroll
        for (int r = 0; r < Bc; r += 8) {
            const int row = r + load_r;
            const int gk = kv0 + row;
            uint16_t * dst_k = sKV + row * LDS_D + load_c;
            if (gk < N) {
                copy_16b(dst_k, qkv_u16 + size_t(gk) * ld + size_t(heads + h) * D + load_c);
            } else {
                zero_16b(dst_k);
            }
        }
        __syncthreads();

        wmma::F32Acc s_acc[2] = {wmma::zero_f32(), wmma::zero_f32()};
#pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks * 16;
            const wmma::BF16Frag fq = wmma::load_bf16_frag_row(&sQ[q_lds_row * LDS_D + d0], lane);
            const wmma::BF16Frag fk0 = wmma::load_bf16_frag_row(&sKV[r_lane * LDS_D + d0], lane);
            const wmma::BF16Frag fk1 = wmma::load_bf16_frag_row(&sKV[(16 + r_lane) * LDS_D + d0], lane);
            s_acc[0] = wmma::mma_bf16(fk0, fq, s_acc[0]);
            s_acc[1] = wmma::mma_bf16(fk1, fq, s_acc[1]);
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < Bc; r += 8) {
            const int row = r + load_r;
            const int gk = kv0 + row;
            uint16_t * dst_v = sKV + row * LDS_D + load_c;
            if (gk < N) {
                copy_16b(dst_v, qkv_u16 + size_t(gk) * ld + size_t(2 * heads + h) * D + load_c);
            } else {
                zero_16b(dst_v);
            }
        }

        const bool full_tile = (kv0 + Bc <= N);
        float m_tile = -INFINITY;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    m_tile = fmaxf(m_tile, s_acc[nt][i]);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    const int col = kv0 + nt * 16 + wmma::out_a_idx(lane, i);
                    if (col >= N) s_acc[nt][i] = -INFINITY;
                    m_tile = fmaxf(m_tile, s_acc[nt][i]);
                }
            }
        }
        m_tile = fmaxf(m_tile, tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, m_tile, 16));

        const float new_m = fmaxf(m, m_tile);
        const float alpha = (m == -INFINITY) ? 0.0f : exp2f((m - new_m) * scale_log2e);
        if (kv0 > 0) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < wmma::kAccRegs; ++i) {
                    o_acc[dt][i] *= alpha;
                }
            }
        }

        float l_tile = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int i = 0; i < wmma::kAccRegs; ++i) {
                const float s = s_acc[nt][i];
                const float p = (s == -INFINITY) ? 0.0f : exp2f((s - new_m) * scale_log2e);
                s_acc[nt][i] = p;
                l_tile += p;
            }
        }
        l_tile += tqllm_hip::shfl_xor(tqllm_hip::kWave32Mask, l_tile, 16);
        l = l * alpha + l_tile;
        m = new_m;

        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const wmma::BF16Frag fp = wmma::f32_acc_to_bf16_frag(s_acc[nt], lane);
            const int k0 = nt * 16;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const wmma::BF16Frag fv = wmma::load_bf16_frag_col<LDS_D>(&sKV[k0 * LDS_D + dt * 16], lane);
                o_acc[dt] = wmma::mma_bf16(fv, fp, o_acc[dt]);
            }
        }
        if (kv0 + Bc < N) __syncthreads();
    }

    const int q_row = q_block + q_lds_row;
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    __nv_bfloat16 * dst_row = (q_row < N) ? (out + size_t(q_row) * ld_o + size_t(h) * D) : nullptr;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_f32_acc_row_bf16(dst_row ? (dst_row + dt * 16) : nullptr, o_acc[dt], inv, lane);
    }
}

}  // namespace

bool vis_flash_attn_bf16_128_tc(const __nv_bfloat16 * qkv, __nv_bfloat16 * out, int n, int heads, float scale,
                                cudaStream_t s) {
    if (n <= 0 || heads <= 0 || heads > 65535 || !std::isfinite(scale) || scale <= 0.0f) return false;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u;
    if (!aligned16 || !tqllm::has_bf16()) return false;
    const int64_t gx = (int64_t(n) + 63) / 64;
    if (gx <= 0 || gx > int64_t(std::numeric_limits<uint32_t>::max()) / 128) return false;
    const dim3 grid{unsigned(gx), unsigned(heads)};
    flash_attn_bf16_128_hip_k<<<grid, 128, 0, s>>>(qkv, out, n, heads, scale);
    tqllm_hip::check_launch("vis_flash_attn_bf16_128_tc");
    return true;
}

}  // namespace tqllm_cuda
