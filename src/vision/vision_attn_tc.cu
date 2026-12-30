// Tensor-Core (sm_80+ mma.sync.aligned.m16n8k16) BF16 bidirectional FlashAttention-2 for vision encoders (hd == 128).
// Split from vision.cu so pure-SIMT vision kernels compile without PTX/MMA headers and build in parallel.
#include "vision_kernels.cuh"
#include "common.cuh"
#include "common_kernels.cuh"
#include "device_caps.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm_cuda {
namespace {

__device__ __forceinline__ uint32_t pack2_bf16(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u = 0u;
    memcpy(&u, &v, 4);
    return u;
#else
    const uint16_t lo = tqllm_cuda::common::f32_to_bf16_rn_bits(__float_as_uint(a));
    const uint16_t hi = tqllm_cuda::common::f32_to_bf16_rn_bits(__float_as_uint(b));
    return uint32_t(lo) | (uint32_t(hi) << 16);
#endif
}

// Fast BF16 Tensor Core (mma.m16n8k16) bidirectional FlashAttention-2 for hd == 128 on sm_80+.
// 4 warps (128 threads) per CTA, 32 KiB 3-bit XOR-swizzled SMEM (zero bank conflicts on cp.async & ldmatrix ->
// 3 CTAs/SM on sm_86/89/120), Br = 64 query rows (16/warp), Bc = 32 K/V rows/tile, exp2f(fmaf) online softmax.
__global__ void __launch_bounds__(128, 3)
flash_attn_bf16_128_k(const __nv_bfloat16 * __restrict__ qkv, __nv_bfloat16 * __restrict__ out,
                      int N, int heads, float scale) {
#if !TQLLM_SM70_PATH
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int D = 128;

    __shared__ __align__(16) __nv_bfloat16 sQ[Br][D];
    __shared__ __align__(16) __nv_bfloat16 sK[Bc][D];
    __shared__ __align__(16) __nv_bfloat16 sV[Bc][D];

    const int q_block = int(blockIdx.x) * Br;
    const int h = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int64_t ld = int64_t(3) * int64_t(heads) * D;
    const int64_t ld_o = int64_t(heads) * D;
    const float scale_log2e = scale * 1.4426950408889634f;

    const int load_r = tid >> 4;        // 0..7 (8 rows loaded in parallel per step)
    const int load_c = (tid & 15) * 8;  // 0, 8, ..., 120 (8 BF16 = 16 B)

    // Preload Q tile [Br, 128] once into XOR-swizzled SMEM via cp.async (zero-fills OOB rows).
#pragma unroll
    for (int r = 0; r < Br; r += 8) {
        const int row = r + load_r;
        const int gr = q_block + row;
        const int safe_gr = (gr < N) ? gr : 0;
        const int swz_c = load_c ^ ((row & 7) << 3);
        tqllm_dev::cp_async_cg16(&sQ[row][swz_c], qkv + int64_t(safe_gr) * ld + int64_t(h) * D + load_c, gr < N ? 16 : 0);
    }

    float O[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        O[dt][0] = 0.f; O[dt][1] = 0.f; O[dt][2] = 0.f; O[dt][3] = 0.f;
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    const int q_warp_row = warp * 16;
    for (int kv0 = 0; kv0 < N; kv0 += Bc) {
        // Load K and V tiles [Bc, 128] into XOR-swizzled SMEM via branchless cp.async.
#pragma unroll
        for (int r = 0; r < Bc; r += 8) {
            const int row = r + load_r;
            const int gk = kv0 + row;
            const int safe_gk = (gk < N) ? gk : 0;
            const int swz_c = load_c ^ ((row & 7) << 3);
            const int src_b = (gk < N) ? 16 : 0;
            const __nv_bfloat16 * base = qkv + int64_t(safe_gk) * ld;
            tqllm_dev::cp_async_cg16(&sK[row][swz_c], base + int64_t(heads + h) * D + load_c, src_b);
            tqllm_dev::cp_async_cg16(&sV[row][swz_c], base + int64_t(2 * heads + h) * D + load_c, src_b);
        }
        tqllm_dev::cp_async_commit();
        tqllm_dev::cp_async_wait_all();
        __syncthreads();

        // S = Q @ K^T [16, 32] in FP32 registers (4 m16n8 tiles)
        float S[4][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < D; k0 += 16) {
            uint32_t qa[4];
            const int qr = q_warp_row + (lane & 15);
            const int qc = (k0 + ((lane >> 4) & 1) * 8) ^ ((qr & 7) << 3);
            tqllm_dev::ldsm<4, false>(qa, &sQ[qr][qc]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t kb[2];
                const int kr = nt * 8 + (lane & 7);
                const int kc = (k0 + ((lane >> 3) & 1) * 8) ^ ((kr & 7) << 3);
                tqllm_dev::ldsm<2, false>(kb, &sK[kr][kc]);
                tqllm_dev::mma_bf16(S[nt], qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
            }
        }

        // Unscaled tile row maxima (scale > 0); only tail tile masks OOB columns (kv >= N).
        const bool full_tile = (kv0 + Bc <= N);
        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                tm0 = fmaxf(tm0, fmaxf(S[nt][0], S[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(S[nt][2], S[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = kv0 + nt * 8 + tid4 * 2;
                const int c1 = c0 + 1;
                if (c0 >= N) { S[nt][0] = -INFINITY; S[nt][2] = -INFINITY; }
                if (c1 >= N) { S[nt][1] = -INFINITY; S[nt][3] = -INFINITY; }
                tm0 = fmaxf(tm0, fmaxf(S[nt][0], S[nt][1]));
                tm1 = fmaxf(tm1, fmaxf(S[nt][2], S[nt][3]));
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float new_m0 = fmaxf(m0, tm0);
        const float new_m1 = fmaxf(m1, tm1);
        const float alpha0 = (m0 == -INFINITY) ? 0.f : exp2f((m0 - new_m0) * scale_log2e);
        const float alpha1 = (m1 == -INFINITY) ? 0.f : exp2f((m1 - new_m1) * scale_log2e);

        if (kv0 > 0) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                O[dt][0] *= alpha0;
                O[dt][1] *= alpha0;
                O[dt][2] *= alpha1;
                O[dt][3] *= alpha1;
            }
        }

        float tl0 = 0.f, tl1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = (S[nt][0] == -INFINITY) ? 0.f : exp2f((S[nt][0] - new_m0) * scale_log2e);
            S[nt][1] = (S[nt][1] == -INFINITY) ? 0.f : exp2f((S[nt][1] - new_m0) * scale_log2e);
            S[nt][2] = (S[nt][2] == -INFINITY) ? 0.f : exp2f((S[nt][2] - new_m1) * scale_log2e);
            S[nt][3] = (S[nt][3] == -INFINITY) ? 0.f : exp2f((S[nt][3] - new_m1) * scale_log2e);
            tl0 += S[nt][0] + S[nt][1];
            tl1 += S[nt][2] + S[nt][3];
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l0 = l0 * alpha0 + tl0;
        l1 = l1 * alpha1 + tl1;
        m0 = new_m0;
        m1 = new_m1;

        // O += P @ V [16, 128] (2 k16 steps across Bc = 32; P registers already match A fragment layout)
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t pa0 = pack2_bf16(S[2 * ks + 0][0], S[2 * ks + 0][1]);
            const uint32_t pa1 = pack2_bf16(S[2 * ks + 0][2], S[2 * ks + 0][3]);
            const uint32_t pa2 = pack2_bf16(S[2 * ks + 1][0], S[2 * ks + 1][1]);
            const uint32_t pa3 = pack2_bf16(S[2 * ks + 1][2], S[2 * ks + 1][3]);
            const int vr = ks * 16 + (lane & 15);
            const int vr_swz = (vr & 7) << 3;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t vb[2];
                tqllm_dev::ldsm<2, true>(vb, &sV[vr][(dt * 8) ^ vr_swz]);
                tqllm_dev::mma_bf16(O[dt], pa0, pa1, pa2, pa3, vb[0], vb[1]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
    const int gr0 = q_block + q_warp_row + gid;
    const int gr1 = gr0 + 8;
    if (gr0 < N) {
        __nv_bfloat16 * dst0 = out + int64_t(gr0) * ld_o + int64_t(h) * D;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t p = pack2_bf16(O[dt][0] * inv0, O[dt][1] * inv0);
            memcpy(dst0 + dt * 8 + tid4 * 2, &p, 4);
        }
    }
    if (gr1 < N) {
        __nv_bfloat16 * dst1 = out + int64_t(gr1) * ld_o + int64_t(h) * D;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t p = pack2_bf16(O[dt][2] * inv1, O[dt][3] * inv1);
            memcpy(dst1 + dt * 8 + tid4 * 2, &p, 4);
        }
    }
#else
    (void)qkv; (void)out; (void)N; (void)heads; (void)scale;
    tqllm_dev::sm70::no_tensor_mma();
#endif
}

}  // namespace

bool vis_flash_attn_bf16_128_tc(const __nv_bfloat16 * qkv, __nv_bfloat16 * out, int n, int heads, float scale,
                                cudaStream_t s) {
    if (n <= 0 || heads <= 0 || heads > 65535 || !std::isfinite(scale) || scale <= 0.0f) return false;
    const bool aligned = ((reinterpret_cast<uintptr_t>(qkv) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out) & 3u) == 0);
    if (!aligned || !tqllm::has_mma_m16n8()) return false;
    const int64_t gx = (int64_t(n) + 63) / 64;
    if (gx <= 0 || gx > int64_t(std::numeric_limits<uint32_t>::max()) / 128) return false;
    const dim3 grid{unsigned(gx), unsigned(heads)};
    flash_attn_bf16_128_k<<<grid, 128, 0, s>>>(qkv, out, n, heads, scale);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("vis_flash_attn_bf16_128_tc: ") + cudaGetErrorString(e));
    }
    return true;
}

}  // namespace tqllm_cuda
