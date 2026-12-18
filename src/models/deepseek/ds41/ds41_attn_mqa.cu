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

// Multi-head MQA sparse attention: 8 warps (8 heads) per block share TILE_K KV rows loaded cooperatively via float4
// into 16-byte-aligned shared memory, using warp_sum (zero per-row block barriers). FP32 online softmax (differs only
// by FP32 associative reduction order from k_sparse_attn's block_sum).
template <int ELEMS_PER_LANE, int TILE_K, bool PACK4 = false, bool CKV_FP4 = false>
__global__ void k_sparse_attn_mqa(const float * __restrict__ q, const float * __restrict__ sinks,
                                  const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache,
                                  const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
                                  float * __restrict__ out, int nh, int D, int win, int ring_cap,
                                  int pos0, int max_topk, float scale, bool has_ckv, int pos_mod = 0,
                                  bool swa_fp16 = false) {
    extern __shared__ float4 kv_s4[];  // one or two 16-byte aligned tiles [TILE_K, D / 4]
    float * kv_s = reinterpret_cast<float *>(kv_s4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * kMqaWarps + warp;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int p_start = pos + 1 - n_swa;
    const int n_comp = (has_ckv && ckv_cache) ? min(max(topk_counts[t], 0), max_topk) : 0;
    const int n_elems = D >> 5;
    const int d4 = D >> 2;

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

    auto process_tile = [&](int count) {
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
    };

    if constexpr (PACK4) {
#if TQLLM_SM70_PATH
        __trap();  // cp.async requires sm_80; the host selects the synchronous path here.
#else
        static_assert(ELEMS_PER_LANE == 16 && TILE_K == 4);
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
    } else {
        for (int base = 0; base < n_swa; base += TILE_K) {
            const int count = min(TILE_K, n_swa - base);
            const int total_f4 = count * d4;
            for (int idx = threadIdx.x; idx < total_f4; idx += kMqaBlock) {
                const int r = idx / d4;
                const int c4 = idx - r * d4;
                const int slot = (p_start + base + r) % ring_cap;
                kv_s4[r * d4 + c4] = load_swa_f4(swa_ring, size_t(slot), D, c4, swa_fp16);
            }
            process_tile(count);
        }

        if (n_comp > 0) {
            const int * ids = topk_ids + size_t(t) * max_topk;
            if constexpr (CKV_FP4) {
                const int d8 = D >> 3;
                const size_t row_bytes = ds41_fp4_row_bytes(D, 16);
                for (int base = 0; base < n_comp; base += TILE_K) {
                    const int count = min(TILE_K, n_comp - base);
                    const int total_u32 = count * d8;
                    for (int idx = threadIdx.x; idx < total_u32; idx += kMqaBlock) {
                        const int r = idx / d8;
                        const int c8 = idx - r * d8;
                        const uint8_t * ptr =
                            static_cast<const uint8_t *>(ckv_cache) + size_t(ids[base + r]) * row_bytes;
                        const uint32_t pack = reinterpret_cast<const uint32_t *>(ptr)[c8];
                        const float sc = ds41_decode_e4m3_pos_f32(ptr[(D >> 1) + (c8 >> 1)]);
                        float4 v0, v1;
                        ds41_unpack8_e2m1_f4(pack, sc, v0, v1);
                        kv_s4[r * d4 + c8 * 2 + 0] = v0;
                        kv_s4[r * d4 + c8 * 2 + 1] = v1;
                    }
                    process_tile(count);
                }
            } else {
                const float * ckv_f = static_cast<const float *>(ckv_cache);
                for (int base = 0; base < n_comp; base += TILE_K) {
                    const int count = min(TILE_K, n_comp - base);
                    const int total_f4 = count * d4;
                    for (int idx = threadIdx.x; idx < total_f4; idx += kMqaBlock) {
                        const int r = idx / d4;
                        const int c4 = idx - r * d4;
                        const int row = ids[base + r];
                        kv_s4[r * d4 + c4] = reinterpret_cast<const float4 *>(ckv_f + size_t(row) * D)[c4];
                    }
                    process_tile(count);
                }
            }
        }
    }

    if (h < nh) {
        const float inv_den = 1.0f / den;
        float * oh = out + (size_t(t) * nh + h) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) oh[e * 32 + lane] = acc[e] * inv_den;
        }
    }
}

// Split-K FlashDecoding for T == 1: splits the n_swa + n_comp KV rows across `splits` blocks per head group
// so all SMs saturate memory bandwidth on single-token decode (128 blocks vs 8 blocks on RTX 3090).
template <int ELEMS_PER_LANE, int TILE_K, bool CKV_FP4 = false>
__global__ void k_sparse_attn_mqa_split(const float * __restrict__ q, const float * __restrict__ sinks,
                                        const void * __restrict__ swa_ring, const void * __restrict__ ckv_cache,
                                        const int * __restrict__ topk_ids, const int * __restrict__ topk_counts,
                                        float * __restrict__ part_acc, float * __restrict__ part_md,
                                        int nh, int D, int win, int ring_cap, int pos0,
                                        int max_topk, float scale, bool has_ckv, int splits, bool swa_fp16 = false) {
    extern __shared__ float4 kv_s4[];
    float * kv_s = reinterpret_cast<float *>(kv_s4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * kMqaWarps + warp;
    const int sp = blockIdx.y;
    const int n_swa = min(pos0 + 1, win);
    const int p_start = pos0 + 1 - n_swa;
    const int n_comp = (has_ckv && ckv_cache) ? min(max(topk_counts[0], 0), max_topk) : 0;
    const int n_total = n_swa + n_comp;
    const int chunk_k = (n_total + splits - 1) / splits;
    const int k0 = sp * chunk_k;
    const int k1 = min(n_total, k0 + chunk_k);
    const int n_elems = D >> 5;
    const int d4 = D >> 2;

    float q_reg[ELEMS_PER_LANE];
    float acc[ELEMS_PER_LANE];
    float m = -1e30f;
    float den = 0.0f;

    if (h < nh) {
        const float * qh = q + size_t(h) * D;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) {
                q_reg[e] = qh[e * 32 + lane];
                acc[e] = 0.0f;
            }
        }
        if (sp == 0) {
            const float sink = sinks[h];
            m = fmaxf(sink, -1e30f);
            den = expf(sink - m);
        }
    }

    for (int base = k0; base < k1; base += TILE_K) {
        const int count = min(TILE_K, k1 - base);
        if constexpr (CKV_FP4) {
            const int d8 = D >> 3;
            const size_t row_bytes = ds41_fp4_row_bytes(D, 16);
            const int total_u32 = count * d8;
            for (int idx = threadIdx.x; idx < total_u32; idx += kMqaBlock) {
                const int r = idx / d8;
                const int c8 = idx - r * d8;
                const int k = base + r;
                if (k < n_swa) {
                    const size_t slot = size_t((p_start + k) % ring_cap);
                    kv_s4[r * d4 + c8 * 2 + 0] = load_swa_f4(swa_ring, slot, D, c8 * 2 + 0, swa_fp16);
                    kv_s4[r * d4 + c8 * 2 + 1] = load_swa_f4(swa_ring, slot, D, c8 * 2 + 1, swa_fp16);
                } else {
                    const uint8_t * ptr =
                        static_cast<const uint8_t *>(ckv_cache) + size_t(topk_ids[k - n_swa]) * row_bytes;
                    const uint32_t pack = reinterpret_cast<const uint32_t *>(ptr)[c8];
                    const float sc = ds41_decode_e4m3_pos_f32(ptr[(D >> 1) + (c8 >> 1)]);
                    float4 v0, v1;
                    ds41_unpack8_e2m1_f4(pack, sc, v0, v1);
                    kv_s4[r * d4 + c8 * 2 + 0] = v0;
                    kv_s4[r * d4 + c8 * 2 + 1] = v1;
                }
            }
        } else {
            const float * ckv_f = static_cast<const float *>(ckv_cache);
            const int total_f4 = count * d4;
            for (int idx = threadIdx.x; idx < total_f4; idx += kMqaBlock) {
                const int r = idx / d4;
                const int c4 = idx - r * d4;
                const int k = base + r;
                if (k < n_swa) {
                    kv_s4[r * d4 + c4] = load_swa_f4(swa_ring, size_t((p_start + k) % ring_cap), D, c4, swa_fp16);
                } else {
                    kv_s4[r * d4 + c4] = reinterpret_cast<const float4 *>(ckv_f + size_t(topk_ids[k - n_swa]) * D)[c4];
                }
            }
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
        const size_t slot = size_t(sp) * nh + h;
        if (lane == 0) {
            part_md[slot * 2 + 0] = m;
            part_md[slot * 2 + 1] = den;
        }
        float * pa = part_acc + slot * D;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
            if (ELEMS_PER_LANE == 16 || e < n_elems) pa[e * 32 + lane] = acc[e];
        }
    }
}

__global__ void k_sparse_attn_mqa_reduce(const float * __restrict__ part_acc, const float * __restrict__ part_md,
                                         float * __restrict__ out, int nh, int D, int splits) {
    __shared__ float s_w[32];
    __shared__ float s_inv_den;
    const int h = blockIdx.x;
    const int t = int(blockIdx.y);
    if (h >= nh) return;
    const size_t t_base = size_t(t) * size_t(splits) * size_t(nh);
    if (threadIdx.x == 0) {
        float m_max = -1e30f;
        for (int sp = 0; sp < splits; ++sp) {
            const size_t slot = t_base + size_t(sp) * nh + h;
            if (part_md[slot * 2 + 1] > 0.0f) m_max = fmaxf(m_max, part_md[slot * 2 + 0]);
        }
        float den = 0.0f;
        for (int sp = 0; sp < splits; ++sp) {
            const size_t slot = t_base + size_t(sp) * nh + h;
            const float d = part_md[slot * 2 + 1];
            const float w = (d > 0.0f) ? expf(part_md[slot * 2 + 0] - m_max) : 0.0f;
            s_w[sp] = w;
            den += d * w;
        }
        s_inv_den = den <= 0.0f ? 0.0f : (1.0f / den);
    }
    __syncthreads();
    const float inv_den = s_inv_den;
    float * oh = out + (size_t(t) * nh + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int sp = 0; sp < splits; ++sp) {
            const float w = s_w[sp];
            if (w != 0.0f) sum += part_acc[(t_base + size_t(sp) * nh + h) * D + d] * w;
        }
        oh[d] = sum * inv_den;
    }
}

}  // namespace

bool ds41_sparse_attn_mqa(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                          const int * topk_ids, const int * topk_counts, float * out,
                          int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                          float scale, bool has_ckv, int T, cudaStream_t s,
                          float * split_scratch, int split_k, bool ckv_fp4, bool swa_fp16, const int * d_pos,
                          bool fast_fp16) {
    const bool aligned16 = (reinterpret_cast<uintptr_t>(swa_ring) & 15) == 0 &&
                           (!ckv_cache || (reinterpret_cast<uintptr_t>(ckv_cache) & 15) == 0);
    if (nh < 4 || (D & 31) != 0 || !aligned16) return false;
    const size_t smem = size_t(kMqaTileK) * size_t(D) * sizeof(float);
    const int max_rows = (T >= 1 && T <= 8) ? (pos0 + T < win ? pos0 + T : win) + (has_ckv && ckv_cache ? max_topk : 0) : 0;
    if (T >= 2 && T <= 8 && split_scratch && split_k >= 2 && split_k <= 32 && max_rows >= 128 &&
        D == 512 && ckv_fp4) {
        float * part_acc = split_scratch;
        float * part_md = split_scratch + size_t(T) * size_t(split_k) * size_t(nh) * size_t(D);
        if (ds41_sparse_attn_mqa_tc_split(q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts,
                                          part_acc, part_md, nh, D, win, ring_cap, pos0, max_topk,
                                          scale, has_ckv, split_k, s, true, swa_fp16, d_pos, T)) {
            k_sparse_attn_mqa_reduce<<<dim3(unsigned(nh), unsigned(T)), 256, 0, s>>>(
                part_acc, part_md, out, nh, D, split_k);
            return true;
        }
    }
    if (T == 1 && split_scratch && split_k >= 2 && split_k <= 32 && max_rows >= 128 && (D == 512 || D <= 256)) {
        float * part_acc = split_scratch;
        float * part_md = split_scratch + size_t(split_k) * size_t(nh) * size_t(D);
        if (D == 512 && ckv_fp4 &&
            ds41_sparse_attn_mqa_tc_split(q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts,
                                          part_acc, part_md, nh, D, win, ring_cap, pos0, max_topk,
                                          scale, has_ckv, split_k, s, true, swa_fp16, d_pos)) {
            k_sparse_attn_mqa_reduce<<<unsigned(nh), 256, 0, s>>>(part_acc, part_md, out, nh, D, split_k);
            return true;
        }
        if (d_pos) return false;
        const dim3 grid(unsigned((nh + kMqaWarps - 1) / kMqaWarps), unsigned(split_k));
        if (D == 512) {
            if (ckv_fp4) {
                k_sparse_attn_mqa_split<16, kMqaTileK, true><<<grid, kMqaBlock, smem, s>>>(
                    q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
                    nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, split_k, swa_fp16);
            } else {
                k_sparse_attn_mqa_split<16, kMqaTileK, false><<<grid, kMqaBlock, smem, s>>>(
                    q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
                    nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, split_k, swa_fp16);
            }
        } else {
            if (ckv_fp4) {
                k_sparse_attn_mqa_split<8, kMqaTileK, true><<<grid, kMqaBlock, smem, s>>>(
                    q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
                    nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, split_k, swa_fp16);
            } else {
                k_sparse_attn_mqa_split<8, kMqaTileK, false><<<grid, kMqaBlock, smem, s>>>(
                    q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, part_acc, part_md,
                    nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, split_k, swa_fp16);
            }
        }
        k_sparse_attn_mqa_reduce<<<unsigned(nh), 256, 0, s>>>(part_acc, part_md, out, nh, D, split_k);
        return true;
    }
    if (d_pos) return false;
    const dim3 grid((unsigned(nh) + kMqaWarps - 1) / kMqaWarps, unsigned(T));
    if (D == 512) {
        if (ckv_fp4 && ds41_sparse_attn_mqa_tc(q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                                               nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, s, true,
                                               swa_fp16, fast_fp16))
            return true;
        if (T > 1 && T <= 65535 && pos0 >= 0 && pos0 <= INT_MAX - T && win > 0 &&
            ring_cap >= win && ring_cap >= T && ring_cap <= INT_MAX / 2 &&
            max_topk >= 0 && max_topk <= kMqaMaxIds && tqllm::has_mma_m16n8() && (ckv_fp4 || !swa_fp16)) {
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
        if (ckv_fp4) {
            k_sparse_attn_mqa<16, kMqaTileK, false, true><<<grid, kMqaBlock, smem, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 0, swa_fp16);
        } else {
            k_sparse_attn_mqa<16, kMqaTileK, false, false><<<grid, kMqaBlock, smem, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 0, swa_fp16);
        }
        return true;
    }
    if (D <= 256) {
        if (ckv_fp4) {
            k_sparse_attn_mqa<8, kMqaTileK, false, true><<<grid, kMqaBlock, smem, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 0, swa_fp16);
        } else {
            k_sparse_attn_mqa<8, kMqaTileK, false, false><<<grid, kMqaBlock, smem, s>>>(
                q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 0, swa_fp16);
        }
        return true;
    }
    return false;
}

}  // namespace tqllm_cuda
