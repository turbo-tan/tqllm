#include "ds41_kernels.cuh"
#include "ds41_fp4_kv.cuh"
#include "common.cuh"
#include "common_kernels.cuh"
#include "device_caps.hpp"

#include <climits>
#include <cstdint>

namespace tqllm_cuda {
namespace {

constexpr int kMqaBlock = 256;
constexpr int kMqaWarps = kMqaBlock / 32;  // 8 heads per block
constexpr int kMqaTileK = 4;
constexpr int kMqaMaxIds = 512;

#if !TQLLM_SM70_PATH
// Interleave independent dots for four 512-wide rows (one for a tail). Keep the lane FMA chains,
// warp reductions and online softmax updates in exactly the same order as unsplit decode.
template <int N>
__device__ __forceinline__ void consume_512(const float * kv, const float * q, float scale,
                                            float & m, float & den, float * acc) {
    float v[N][16], dot[N] = {};
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        #pragma unroll
        for (int r = 0; r < N; ++r) {
            v[r][e] = kv[r * 512 + e * 32];
            dot[r] += q[e] * v[r][e];
        }
    }
    #pragma unroll
    for (int r = 0; r < N; ++r) dot[r] = common::warp_sum(dot[r]);
    bool raised[N];
    float weight[N];
    #pragma unroll
    for (int r = 0; r < N; ++r) {
        const float s = dot[r] * scale;
        raised[r] = s > m;
        weight[r] = expf(raised[r] ? m - s : s - m);
        if (raised[r]) m = s;
    }
    #pragma unroll
    for (int r = 0; r < N; ++r) {
        if (raised[r]) {
            den = den * weight[r] + 1.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] = acc[e] * weight[r] + v[r][e];
        } else {
            den += weight[r];
            #pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] += weight[r] * v[r][e];
        }
    }
}

__device__ __forceinline__ float4 load_swa_f4(const void * swa_ring, size_t slot, int D, int c4, bool swa_fp16) {
    if (swa_fp16) {
        const __half2 * hp = reinterpret_cast<const __half2 *>(static_cast<const __half *>(swa_ring) + slot * size_t(D));
        const float2 a = __half22float2(hp[c4 * 2 + 0]);
        const float2 b = __half22float2(hp[c4 * 2 + 1]);
        return make_float4(a.x, a.y, b.x, b.y);
    }
    return reinterpret_cast<const float4 *>(static_cast<const float *>(swa_ring) + slot * size_t(D))[c4];
}
#endif

// sm_80+ cp.async 4-row packed MQA path for D == 512, T > 1 (split verbatim from ds41_attn_mqa.cu so
// ds41_attn_mqa.cu stays free of PTX / common.cuh).
template <int ELEMS_PER_LANE, int TILE_K, bool PACK4, bool CKV_FP4>
__global__ void k_sparse_attn_mqa(const float * __restrict__ q, const float * __restrict__ sinks,
                                  const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache,
                                  const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
                                  float * __restrict__ out, int nh, int D, int win, int ring_cap,
                                  int pos0, int max_topk, float scale, bool has_ckv, int pos_mod = 0,
                                  bool swa_fp16 = false) {
    static_assert(PACK4 && ELEMS_PER_LANE == 16 && TILE_K == 4);
    extern __shared__ float4 kv_s4[];  // one or two 16-byte aligned tiles [TILE_K, D / 4]
    float * kv_s = reinterpret_cast<float *>(kv_s4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * kMqaWarps + warp;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int n_comp = (has_ckv && ckv_cache) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int n_elems = D >> 5;

    float q_reg[ELEMS_PER_LANE];
    float acc[ELEMS_PER_LANE];
    float m = -1e30f;
    float den = 0.0f;

    if (h < nh) {
        const float * qh = q + (size_t(t) * nh + h) * D;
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

#if TQLLM_SM70_PATH
    (void) kv_s;
    __trap();  // cp.async requires sm_80; the host selects the synchronous path here.
#else
    __shared__ int ids[kMqaMaxIds];
    if (n_comp) {
        for (int i = threadIdx.x; i < n_comp; i += kMqaBlock) ids[i] = topk_ids[size_t(t) * max_topk + i];
        __syncthreads();
    }
    // T and win are bounded by ring_cap. Correct the host remainder at most once in either direction.
    int first = pos_mod + t + 1 - n_swa;
    if (first < 0) first += ring_cap;
    if (first >= ring_cap) first -= ring_cap;
    const int total = n_swa + n_comp;
    if constexpr (CKV_FP4) {
        constexpr size_t kCkvFp4RowBytes = ds41_fp4_row_bytes(512, 16);
        for (int base = 0; base < total; base += TILE_K) {
            const int r = threadIdx.x >> 6;
            const int tr = threadIdx.x & 63;
            const int k = base + r;
            if (k < total) {
                if (k < n_swa) {
                    int slot = first + k;
                    if (slot >= ring_cap) slot -= ring_cap;
                    kv_s4[r * 128 + tr] = load_swa_f4(swa_ring, size_t(slot), 512, tr, swa_fp16);
                    kv_s4[r * 128 + tr + 64] = load_swa_f4(swa_ring, size_t(slot), 512, tr + 64, swa_fp16);
                } else {
                    const uint8_t * ptr =
                        static_cast<const uint8_t *>(ckv_cache) + size_t(ids[k - n_swa]) * kCkvFp4RowBytes;
                    const uint32_t pack = reinterpret_cast<const uint32_t *>(ptr)[tr];
                    const float sc = ds41_decode_e4m3_pos_f32(ptr[256 + (tr >> 1)]);
                    float4 v0, v1;
                    ds41_unpack8_e2m1_f4(pack, sc, v0, v1);
                    kv_s4[r * 128 + tr * 2 + 0] = v0;
                    kv_s4[r * 128 + tr * 2 + 1] = v1;
                }
            }
            __syncthreads();
            if (h < nh) {
                const float * kv = kv_s + lane;
                if (base + TILE_K <= total) {
                    consume_512<TILE_K>(kv, q_reg, scale, m, den, acc);
                } else {
                    for (int j = 0; j < total - base; ++j)
                        consume_512<1>(kv + j * 512, q_reg, scale, m, den, acc);
                }
            }
            __syncthreads();
        }
    } else {
        // Each half-block copies one row at a time. A tile can straddle the SWA / compressed boundary.
        const float * ckv_f = static_cast<const float *>(ckv_cache);
        auto stage = [&](int buf, int base) {
            constexpr int row4 = 512 / 4;
            float4 * dst = kv_s4 + buf * TILE_K * row4;
            #pragma unroll
            for (int i = 0; i < TILE_K * row4; i += kMqaBlock) {
                const unsigned idx = i + threadIdx.x;
                const int k = base + idx / row4;
                if (k >= total) continue;
                const float * src;
                if (k < n_swa) {
                    int slot = first + k;
                    if (slot >= ring_cap) slot -= ring_cap;
                    src = static_cast<const float *>(swa_ring) + size_t(slot) * 512;
                } else {
                    src = ckv_f + size_t(ids[k - n_swa]) * 512;
                }
                tqllm_dev::cp_async_cg16(dst + idx, src + (idx % row4) * 4);
            }
            tqllm_dev::cp_async_commit();
        };
        stage(0, 0);
        int buf = 0;
        for (int base = 0; base < total; base += TILE_K, buf ^= 1) {
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();  // current copy visible; all warps finished reading the other buffer
            if (base + TILE_K < total) stage(buf ^ 1, base + TILE_K);
            if (h < nh) {
                const float * kv = kv_s + buf * TILE_K * 512 + lane;
                if (base + TILE_K <= total) {
                    consume_512<TILE_K>(kv, q_reg, scale, m, den, acc);
                } else {
                    for (int r = 0; r < total - base; ++r)
                        consume_512<1>(kv + r * 512, q_reg, scale, m, den, acc);
                }
            }
        }
    }
#endif

    if (h < nh) {
        const float inv_den = 1.0f / den;
        float * oh = out + (size_t(t) * nh + h) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) oh[e * 32 + lane] = acc[e] * inv_den;
        }
    }
}

}  // namespace

bool ds41_sparse_attn_mqa_pack4(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                                const int * topk_ids, const int * topk_counts, float * out,
                                int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                                float scale, bool has_ckv, int T, cudaStream_t s, bool ckv_fp4, bool swa_fp16) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(swa_ring) & 15) == 0 &&
                           (!ckv_cache || (reinterpret_cast<uintptr_t>(ckv_cache) & 15) == 0);
    if (!q || !sinks || !swa_ring || !out || nh < 4 || !aligned16 ||
        (has_ckv && (!ckv_cache || !topk_counts || (max_topk > 0 && !topk_ids))) ||
        D != 512 || T <= 1 || T > 65535 || pos0 < 0 || pos0 > INT_MAX - T || win <= 0 ||
        ring_cap < win || ring_cap < T || ring_cap > INT_MAX / 2 ||
        max_topk < 0 || max_topk > kMqaMaxIds || !tqllm::has_mma_m16n8() || (!ckv_fp4 && swa_fp16))
        return false;
    const dim3 grid((unsigned(nh) + kMqaWarps - 1) / kMqaWarps, unsigned(T));
    const size_t smem = size_t(kMqaTileK) * size_t(D) * sizeof(float);
    if (ckv_fp4) {
        k_sparse_attn_mqa<16, kMqaTileK, true, true><<<grid, kMqaBlock, smem, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, swa_fp16);
    } else {
        k_sparse_attn_mqa<16, kMqaTileK, true, false><<<grid, kMqaBlock, 2 * smem, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, pos0 % ring_cap, false);
    }
    return true;
}

}  // namespace tqllm_cuda
