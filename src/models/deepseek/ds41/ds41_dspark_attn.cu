// Bidirectional block + SWA ring context MQA attention kernel for DeepSeek-V4.1 DSpark (`mtp.0..2`).
#include "ds41_kernels.cuh"
#include "common.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

constexpr int kDsparkWarps = 4;
constexpr int kDsparkBlock = kDsparkWarps * 32;
constexpr int kDsparkTileK = 16;

// Bidirectional draft attention for B queries at positions anchor_pos + t (t in 0..B-1).
// Each query attends to:
//   - context keys [max(0, anchor_pos + t - win + 1), anchor_pos) in ctx_ring[k % ring_cap]
//   - all B block keys blk_kv[0..B-1] (bidirectional inside the draft block)
//   - learned per-head attention sink sinks[h]
template <int ELEMS_PER_LANE>
__global__ void k_dspark_swa_attn(const float * __restrict__ q, const float * __restrict__ sinks,
                                  const float * __restrict__ ctx_ring, const float * __restrict__ blk_kv,
                                  float * __restrict__ out, int nh, int D, int win, int ring_cap,
                                  int anchor_pos, const int * __restrict__ anchor_pos_dev, int B, float scale) {
    extern __shared__ float4 kv_s4[];
    float * kv_s = reinterpret_cast<float *>(kv_s4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * kDsparkWarps + warp;
    const int t = blockIdx.y;
    const int ap = anchor_pos_dev ? *anchor_pos_dev : anchor_pos;
    const int pos = ap + t;
    const int ctx_lo = max(0, pos - win + 1);
    const int n_ctx = max(0, ap - ctx_lo);
    const int n_total = n_ctx + B;
    const int n_elems = D >> 5;
    const int d4 = D >> 2;

    float q_reg[ELEMS_PER_LANE];
    float acc[ELEMS_PER_LANE];
    float m = -1e30f;
    float den = 0.0f;

    if (h < nh) {
        const float * qh = q + (size_t(t) * size_t(nh) + size_t(h)) * size_t(D);
#pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) {
                q_reg[e] = qh[e * 32 + lane];
                acc[e] = 0.0f;
            }
        }
        const float sink = sinks[h];
        m = fmaxf(sink, -1e30f);
        den = expf(sink - m);
    }

    for (int base = 0; base < n_total; base += kDsparkTileK) {
        const int count = min(kDsparkTileK, n_total - base);
        const int total_f4 = count * d4;
        for (int idx = threadIdx.x; idx < total_f4; idx += kDsparkBlock) {
            const int r = idx / d4;
            const int c4 = idx - r * d4;
            const int k = base + r;
            const float * src = (k < n_ctx)
                                    ? (ctx_ring + size_t((ctx_lo + k) % ring_cap) * size_t(D))
                                    : (blk_kv + size_t(k - n_ctx) * size_t(D));
            kv_s4[r * d4 + c4] = reinterpret_cast<const float4 *>(src)[c4];
        }
        __syncthreads();
        if (h < nh) {
            for (int r = 0; r < count; ++r) {
                const float * kv = kv_s + r * D;
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                    if (ELEMS_PER_LANE == 16 || e < n_elems) dot += q_reg[e] * kv[e * 32 + lane];
                }
                dot = common::warp_sum(dot);
                const float s = dot * scale;
                if (s > m) {
                    const float alpha = expf(m - s);
                    den = den * alpha + 1.0f;
#pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        if (ELEMS_PER_LANE == 16 || e < n_elems) acc[e] = acc[e] * alpha + kv[e * 32 + lane];
                    }
                    m = s;
                } else {
                    const float p = expf(s - m);
                    den += p;
#pragma unroll
                    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
                        if (ELEMS_PER_LANE == 16 || e < n_elems) acc[e] += p * kv[e * 32 + lane];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (h < nh) {
        const float inv = den > 0.0f ? (1.0f / den) : 0.0f;
        float * oh = out + (size_t(t) * size_t(nh) + size_t(h)) * size_t(D);
#pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) oh[e * 32 + lane] = acc[e] * inv;
        }
    }
}

}  // namespace

void ds41_dspark_swa_attn(const float * q, const float * sinks, const float * ctx_ring, const float * blk_kv,
                          float * out, int nh, int D, int win, int ring_cap, int anchor_pos, int B,
                          float scale, cudaStream_t s, const int * anchor_pos_dev) {
    if (B <= 0 || nh <= 0) return;
    if (ring_cap <= 0 || win <= 0)
        throw std::invalid_argument("ds41_dspark_swa_attn: invalid ring_cap or win");
    if ((D & 31) != 0 || (D != 512 && D > 256))
        throw std::invalid_argument("ds41_dspark_swa_attn: unsupported head_dim");
    const size_t smem = size_t(kDsparkTileK) * size_t(D) * sizeof(float);
    const dim3 grid(unsigned((nh + kDsparkWarps - 1) / kDsparkWarps), unsigned(B));
    if (D == 512) {
        k_dspark_swa_attn<16><<<grid, kDsparkBlock, smem, s>>>(
            q, sinks, ctx_ring, blk_kv, out, nh, D, win, ring_cap, anchor_pos, anchor_pos_dev, B, scale);
    } else {
        k_dspark_swa_attn<8><<<grid, kDsparkBlock, smem, s>>>(
            q, sinks, ctx_ring, blk_kv, out, nh, D, win, ring_cap, anchor_pos, anchor_pos_dev, B, scale);
    }
}

}  // namespace tqllm_cuda
