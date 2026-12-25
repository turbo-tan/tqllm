#include "ds41_kernels.cuh"
#include "ds41_fp4_kv.cuh"
#include "common_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

constexpr int kAttnBlock = 256;
constexpr int kMaxElemsPerThread = 8;  // supports head_dim up to 2048

__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f to +0.0f
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Block-wide exclusive prefix sum for 0/1 flags across 256 threads; returns block total to all threads.
__device__ __forceinline__ int block_excl_scan_256(int flag, int * warp_totals, int & out_off) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned mask = __ballot_sync(0xffffffffu, flag != 0);
    const unsigned below = (1u << lane) - 1u;
    const int lane_off = __popc(mask & below);
    const int wsum = __popc(mask);
    if (lane == 0) warp_totals[warp] = wsum;
    __syncthreads();
    int woff = 0, total = 0;
    for (int w = 0; w < 8; ++w) {
        if (w < warp) woff += warp_totals[w];
        total += warp_totals[w];
    }
    __syncthreads();
    out_off = woff + lane_off;
    return total;
}

__device__ __forceinline__ int lower_bound_dev(const int * arr, int n, int val) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < val) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Exact 4x8-bit MSB radix threshold selection for top-K largest floats in arr[0..N-1] (blockDim.x == 256).
// Uses warp-aggregated __match_any_sync histogramming, parallel 8-warp descending scan, and exact early-exit
// when the chosen bin contains exactly the remaining K elements (same selected ID set as running all 4 passes).
// Outputs thresh (sortable u32 of K-th largest) and eq_take (how many ties at thresh to take, lower index first).
__device__ void radix_topk_threshold(const float * arr, int N, int K, uint32_t * hist,
                                     uint32_t & thresh_out, int & eq_take_out,
                                     const int * active_blks = nullptr, int blk_size = 0,
                                     int valid_len_cap = 0, const uint8_t * cand_mask_row = nullptr,
                                     int max_blocks_stride = 0) {
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_warp[8];
    __shared__ int s_rem;
    __shared__ int s_gt;
    __shared__ int s_done;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = K;
        s_gt = 0;
        s_done = 0;
    }
    __syncthreads();

    const bool is_blk8 = (blk_size == 8);
    const bool blk8 = (active_blks != nullptr && is_blk8);
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t msk = s_mask;
        const int rem = s_rem;
        const int gt = s_gt;  // snapshot shared state before the chosen thread updates it below
        for (int base = 0; base < N; base += 256) {
            const int i = base + tid;
            bool active = false;
            uint32_t bin = 0u;
            if (i < N) {
                const int src_k = active_blks
                    ? (blk8 ? ((active_blks[i >> 3] << 3) | (i & 7))
                            : (active_blks[i / blk_size] * blk_size + (i % blk_size)))
                    : i;
                bool masked_out = false;
                if (!active_blks && cand_mask_row && blk_size > 0) {
                    const int blk = is_blk8 ? (src_k >> 3) : (src_k / blk_size);
                    masked_out = (blk >= max_blocks_stride || !cand_mask_row[blk]);
                }
                const float val = ((active_blks && src_k >= valid_len_cap) || masked_out) ? -INFINITY : arr[src_k];
                const uint32_t u = float_to_sortable_u32(val);
                if ((u & msk) == pref) {
                    active = true;
                    bin = (u >> shift) & 0xFFu;
                }
            }
            const unsigned act_mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                const unsigned peer = __match_any_sync(act_mask, bin);
                if (lane == __ffs(peer) - 1) atomicAdd(&hist[bin], uint32_t(__popc(peer)));
            }
        }
        __syncthreads();

        // Parallel 8-warp descending suffix scan over hist[255..0]: thread `tid` owns bin `b = 255 - tid`.
        const int b = 255 - tid;
        const uint32_t v = hist[b];
        uint32_t scan = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += up;
        }
        if (lane == 31) s_warp[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            uint32_t wv = lane < 8 ? s_warp[lane] : 0u;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += up;
            }
            if (lane < 8) s_warp[lane] = wv;
        }
        __syncthreads();

        const uint32_t woff = warp > 0 ? s_warp[warp - 1] : 0u;
        const uint32_t incl = woff + scan;
        const uint32_t excl = incl - v;
        if (excl < uint32_t(rem) && incl >= uint32_t(rem)) {
            const uint32_t pref_new = pref | (uint32_t(b) << shift);
            const int new_gt = gt + int(excl);
            const int new_rem = rem - int(excl);
            s_prefix = pref_new;
            s_mask = msk | (0xFFu << shift);
            s_gt = new_gt;
            s_rem = new_rem;
            if (int(v) == new_rem) s_done = 1;
        }
        __syncthreads();
        if (s_done) break;
    }
    thresh_out = s_prefix;
    eq_take_out = K - s_gt;
}

__global__ void k_swa_write_ring(const float * kv, float * ring, int D, int ring_cap, int pos0, int T,
                                 const int * d_pos) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(T) * D) return;
    const int t = int(idx / size_t(D));
    const int d = int(idx % size_t(D));
    const int p0 = d_pos ? *d_pos : pos0;
    const int slot = (p0 + t) % ring_cap;
    ring[size_t(slot) * D + d] = kv[idx];
}

__global__ void k_swa_write_ring_fp16(const float * kv, __half * ring, int D, int ring_cap, int pos0, int T,
                                      const int * d_pos) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(T) * D) return;
    const int t = int(idx / size_t(D));
    const int d = int(idx % size_t(D));
    const int p0 = d_pos ? *d_pos : pos0;
    const int slot = (p0 + t) % ring_cap;
    const float v = fminf(fmaxf(kv[idx], -65504.0f), 65504.0f);
    ring[size_t(slot) * D + d] = __float2half_rn(v);
}

__global__ void k_ckv_write(const float * ckv, const float * ik, float * ckv_dst, float * ik_dst,
                            int D, int idx_d, int dst_row0, int n_rows) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_c = size_t(n_rows) * D;
    const size_t total_i = size_t(n_rows) * idx_d;
    if (i < total_c) {
        const int r = int(i / size_t(D));
        const int d = int(i % size_t(D));
        ckv_dst[size_t(dst_row0 + r) * D + d] = ckv[i];
    }
    if (i < total_i) {
        const int r = int(i / size_t(idx_d));
        const int d = int(i % size_t(idx_d));
        ik_dst[size_t(dst_row0 + r) * idx_d + d] = ik[i];
    }
}

// One warp per (t, k): caches ik[k] in registers across all idx_h indexer heads.
template <bool IK_FP4>
__global__ void k_idx_score(const float * iq, const float * iw, const void * ik_cache,
                            const uint8_t * cand_blk_in, float * scores,
                            int idx_h, int idx_d, int cand_blk_size, bool use_cand_mask,
                            int ratio, int pos0, int max_valid_stride, int max_blocks_stride) {
    const int t = blockIdx.y;
    const int k = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    const int valid_len = (pos0 + t + 1) / ratio;
    if (k >= valid_len) return;

    float * out_row = scores + size_t(t) * max_valid_stride;
    if (use_cand_mask) {
        const int b = k / cand_blk_size;
        const uint8_t keep = (b < max_blocks_stride) ? cand_blk_in[size_t(t) * max_blocks_stride + b] : 0;
        if (!keep) {
            if (lane == 0) out_row[k] = -INFINITY;
            return;
        }
    }

    const size_t ik_row_b = IK_FP4 ? ds41_fp4_row_bytes(idx_d, 32) : size_t(idx_d) * sizeof(float);
    const uint8_t * ikk_b = static_cast<const uint8_t *>(ik_cache) + size_t(k) * ik_row_b;
    const float * ikk_f = reinterpret_cast<const float *>(ikk_b);
    auto load_ik = [&](int d) -> float {
        return IK_FP4 ? ds41_load_ik_fp4_elem(ikk_b, idx_d, d) : ikk_f[d];
    };

    float kv_reg[kMaxElemsPerThread];
    int ne = 0;
    for (int d = lane; d < idx_d && ne < kMaxElemsPerThread; d += 32, ++ne) kv_reg[ne] = load_ik(d);

    const float * iq_t = iq + size_t(t) * idx_h * idx_d;
    const float * iw_t = iw + size_t(t) * idx_h;
    float acc = 0.0f;
    for (int h = 0; h < idx_h; ++h) {
        const float * iqh = iq_t + size_t(h) * idx_d;
        float dot = 0.0f;
        int e = 0;
        for (int d = lane; d < idx_d && e < kMaxElemsPerThread; d += 32, ++e) dot += iqh[d] * kv_reg[e];
        for (int d = lane + kMaxElemsPerThread * 32; d < idx_d; d += 32) dot += iqh[d] * load_ik(d);
        dot = common::warp_sum(dot);
        if (lane == 0 && dot > 0.0f) acc += dot * iw_t[h];
    }
    if (lane == 0) out_row[k] = acc;
}

constexpr int kIdxHeads = 32, kIdxDim = 128, kIdxBlock = 8, kIdxPack = 4;

// Four adjacent keys share a mask bit and each query load. Interleave independent dots
// without changing the lane FMA chains, warp reduction or head order of k_idx_score.
template <bool IK_FP4>
__global__ void k_idx_score_4(const float * iq, const float * iw, const void * ik_cache,
                              const uint8_t * cand_blk_in, float * scores, bool use_cand_mask,
                              int ratio, int pos0, int max_valid_stride, int max_blocks_stride) {
    static_assert(kIdxBlock % kIdxPack == 0);
    const int t = blockIdx.y, lane = threadIdx.x;
    const int first = (blockIdx.x * blockDim.y + threadIdx.y) * kIdxPack;
    const int left = (pos0 + t + 1) / ratio - first;
    if (left <= 0) return;

    float * out = scores + size_t(t) * max_valid_stride + first;
    const int b = first / kIdxBlock;
    if (use_cand_mask && (b >= max_blocks_stride || !cand_blk_in[size_t(t) * max_blocks_stride + b])) {
        if (lane < kIdxPack && lane < left) out[lane] = -INFINITY;
        return;
    }

    float key[kIdxPack][kIdxDim / 32], acc[kIdxPack] = {};
    #pragma unroll
    for (int j = 0; j < kIdxPack; ++j) {
        // Reuse a visible row for unused tail slots; never read beyond the cache.
        const size_t row = size_t(first) + (j < left ? j : 0);
        if constexpr (IK_FP4) {
            constexpr size_t kIkFp4RowBytes = ds41_fp4_row_bytes(kIdxDim, 32);
            const uint8_t * row_p = static_cast<const uint8_t *>(ik_cache) + row * kIkFp4RowBytes;
            const uint32_t sc4 = *reinterpret_cast<const uint32_t *>(row_p + (kIdxDim / 2));
            #pragma unroll
            for (int e = 0; e < kIdxDim / 32; ++e) {
                const int d = lane + 32 * e;
                const uint8_t byte = row_p[d >> 1];
                const uint32_t nib = (uint32_t(byte) >> ((d & 1) << 2)) & 0xfu;
                key[j][e] = ds41_decode_e2m1_f32(nib) * ds41_decode_e8m0_f32((sc4 >> (e * 8)) & 0xffu);
            }
        } else {
            const float * ik_f = static_cast<const float *>(ik_cache);
            #pragma unroll
            for (int e = 0; e < kIdxDim / 32; ++e) key[j][e] = ik_f[row * kIdxDim + lane + 32 * e];
        }
    }
    #pragma unroll 4
    for (int h = 0; h < kIdxHeads; ++h) {
        const size_t head = size_t(t) * kIdxHeads + h;
        const float weight = iw[head];
        float dot[kIdxPack] = {};
        #pragma unroll
        for (int e = 0; e < kIdxDim / 32; ++e) {
            const float q = iq[head * kIdxDim + lane + 32 * e];
            #pragma unroll
            for (int j = 0; j < kIdxPack; ++j) dot[j] = __fmaf_rn(q, key[j][e], dot[j]);
        }
        #pragma unroll
        for (int j = 0; j < kIdxPack; ++j) {
            const float v = common::warp_sum(dot[j]);
            if (v > 0.0f) acc[j] = __fmaf_rn(v, weight, acc[j]);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < kIdxPack; ++j) if (j < left) out[j] = acc[j];
    }
}

__global__ void k_idx_cand_blocks(const float * scores, float * bmax_buf, uint8_t * cand_blk_out,
                                  int cand_blk_size, int cand_top_k_blocks, int ratio, int pos0,
                                  int max_valid_stride, int cand_stride, int bmax_stride, const int * d_pos) {
    __shared__ uint32_t hist[256];
    __shared__ int warp_tot[8];

    const int t = blockIdx.x;
    uint8_t * out_blk = cand_blk_out + size_t(t) * size_t(cand_stride);
    for (int b = threadIdx.x; b < cand_stride; b += 256) out_blk[b] = 0;
    __syncthreads();

    const int p0 = d_pos ? *d_pos : pos0;
    const int valid_len = (p0 + t + 1) / ratio;
    if (valid_len <= 0) return;

    const int nb = int((size_t(valid_len) - 1) / size_t(cand_blk_size) + 1);
    const float * sc = scores + size_t(t) * max_valid_stride;
    float * bmax = bmax_buf + size_t(t) * size_t(bmax_stride);

    const bool blk8_aligned = (cand_blk_size == 8) && ((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u);
    for (int b = threadIdx.x; b < nb; b += 256) {
        if (b == nb - 1) {
            bmax[b] = INFINITY;  // force newest visible block
        } else if (blk8_aligned) {
            const float4 * p4 = reinterpret_cast<const float4 *>(sc + (b << 3));
            const float4 a = p4[0], c = p4[1];
            bmax[b] = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)),
                            fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)));
        } else {
            float m = -INFINITY;
            const int end = min(valid_len, (b + 1) * cand_blk_size);
            for (int k = b * cand_blk_size; k < end; ++k) m = fmaxf(m, sc[k]);
            bmax[b] = m;
        }
    }
    __syncthreads();

    const int k_blk = min(cand_top_k_blocks, nb);
    if (k_blk <= 0) return;

    if (nb <= k_blk) {
        for (int b = threadIdx.x; b < nb; b += 256) {
            if (bmax[b] > -INFINITY) out_blk[b] = 1;
        }
        return;
    }

    uint32_t thresh = 0u;
    int eq_take = 0;
    radix_topk_threshold(bmax, nb, k_blk, hist, thresh, eq_take);

    int eq_seen = 0;
    for (int base = 0; base < nb; base += 256) {
        const int b = base + threadIdx.x;
        const bool in_range = b < nb;
        const float val = in_range ? bmax[b] : -INFINITY;
        const uint32_t u = in_range ? float_to_sortable_u32(val) : 0u;
        const int is_gt = in_range && (u > thresh);
        const int is_eq = in_range && (u == thresh);
        int eq_off = 0;
        const int blk_eq = block_excl_scan_256(is_eq, warp_tot, eq_off);
        const bool take = is_gt || (is_eq && (eq_seen + eq_off < eq_take));
        if (take && val > -INFINITY) out_blk[b] = 1;
        eq_seen += blk_eq;
    }
}

__global__ void k_idx_topk(const float * scores, int * topk_out, int * topk_count_out,
                           int top_k, int ratio, int pos0, int max_valid_stride, const int * d_pos,
                           const uint8_t * cand_blk_in, int cand_blk_size, int max_blocks_stride,
                           bool mask_unwritten = false) {
    constexpr int kHist12 = 4096;
    constexpr int kMaxBinCand = 2048;
    constexpr int kMaxFastTopK = 1024;
    __shared__ union {
        uint32_t hist12[kHist12];
        struct {
            uint32_t eq_u[kMaxBinCand];
            int eq_k[kMaxBinCand];
        } bin;
    } s_u;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_w8[8];
    __shared__ int s_gt_k[kMaxFastTopK];
    __shared__ int warp_tot[8];
    __shared__ int active_blks[2048];
    __shared__ uint32_t s_sub_prefix, s_sub_mask;
    __shared__ int s_bin_t, s_gt_cnt, s_bin_cnt, s_sub_rem, s_sub_gt, s_sub_done;

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t = blockIdx.x;
    const int p0 = d_pos ? *d_pos : pos0;
    const int valid_len = (p0 + t + 1) / ratio;
    const int k_take = min(top_k, valid_len);
    if (tid == 0) topk_count_out[t] = k_take;
    if (k_take <= 0) return;

    int * out = topk_out + size_t(t) * top_k;
    if (valid_len <= top_k) {
        for (int i = tid; i < valid_len; i += 256) out[i] = i;
        return;
    }

    const int * use_active = nullptr;
    int scan_N = valid_len;
    int n_act = 0;
    const uint8_t * crow = (cand_blk_in && cand_blk_size > 0 && max_blocks_stride > 0)
        ? (cand_blk_in + size_t(t) * size_t(max_blocks_stride))
        : nullptr;
    if (crow) {
        const int nb = min(max_blocks_stride, (valid_len + cand_blk_size - 1) / cand_blk_size);
        bool overflow = false;
        for (int base = 0; base < nb; base += 256) {
            const int b = base + tid;
            const bool keep = (b < nb) && (crow[b] != 0);
            int b_off = 0;
            const int blk_act = block_excl_scan_256(keep ? 1 : 0, warp_tot, b_off);
            if (n_act + blk_act > 2048) {
                overflow = true;
                break;
            }
            if (keep) active_blks[n_act + b_off] = b;
            n_act += blk_act;
        }
        __syncthreads();
        if (!overflow && n_act > 0 && n_act * cand_blk_size < valid_len) {
            const int last_blk = active_blks[n_act - 1];
            const int rem = valid_len % cand_blk_size;
            const int tail_trim = (last_blk == nb - 1 && rem != 0) ? (cand_blk_size - rem) : 0;
            const int act_keys = n_act * cand_blk_size - tail_trim;
            if (act_keys >= k_take) {
                use_active = active_blks;
                scan_N = n_act * cand_blk_size;
            }
        }
    }

    const float * sc = scores + size_t(t) * max_valid_stride;
    const bool blk8 = (use_active != nullptr && cand_blk_size == 8);
    auto read_sc = [&](int k) -> float {
        if (k >= valid_len) return -INFINITY;
        if (!use_active && mask_unwritten && crow) {
            const int b = (cand_blk_size == 8) ? (k >> 3) : (k / cand_blk_size);
            if (b >= max_blocks_stride || !crow[b]) return -INFINITY;
        }
        return sc[k];
    };
    if (k_take <= kMaxFastTopK) {
        for (int b = tid; b < kHist12; b += 256) s_u.hist12[b] = 0u;
        __syncthreads();

        const bool sc_aligned = (reinterpret_cast<uintptr_t>(sc) & 15u) == 0u;
        if (!use_active && !mask_unwritten && sc_aligned) {
            const int n_vec4 = scan_N >> 2;
            const float4 * sc4 = reinterpret_cast<const float4 *>(sc);
            for (int vi = tid; vi < n_vec4; vi += 256) {
                const float4 v = sc4[vi];
                atomicAdd(&s_u.hist12[float_to_sortable_u32(v.x) >> 20], 1u);
                atomicAdd(&s_u.hist12[float_to_sortable_u32(v.y) >> 20], 1u);
                atomicAdd(&s_u.hist12[float_to_sortable_u32(v.z) >> 20], 1u);
                atomicAdd(&s_u.hist12[float_to_sortable_u32(v.w) >> 20], 1u);
            }
            const int rem_i = (n_vec4 << 2) + tid;
            if (rem_i < scan_N) atomicAdd(&s_u.hist12[float_to_sortable_u32(sc[rem_i]) >> 20], 1u);
        } else if (blk8 && sc_aligned) {
            const int total_vec4 = n_act << 1;
            for (int vi = tid; vi < total_vec4; vi += 256) {
                const int b = use_active[vi >> 1];
                const int base_k = (b << 3) + ((vi & 1) << 2);
                if (base_k + 3 < valid_len) {
                    const float4 v = *reinterpret_cast<const float4 *>(sc + base_k);
                    atomicAdd(&s_u.hist12[float_to_sortable_u32(v.x) >> 20], 1u);
                    atomicAdd(&s_u.hist12[float_to_sortable_u32(v.y) >> 20], 1u);
                    atomicAdd(&s_u.hist12[float_to_sortable_u32(v.z) >> 20], 1u);
                    atomicAdd(&s_u.hist12[float_to_sortable_u32(v.w) >> 20], 1u);
                } else {
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        const float val = (k < valid_len) ? sc[k] : -INFINITY;
                        atomicAdd(&s_u.hist12[float_to_sortable_u32(val) >> 20], 1u);
                    }
                }
            }
        } else {
            for (int i = tid; i < scan_N; i += 256) {
                const int src_k = use_active
                    ? (blk8 ? ((use_active[i >> 3] << 3) | (i & 7))
                            : (use_active[i / cand_blk_size] * cand_blk_size + (i % cand_blk_size)))
                    : i;
                const float val = read_sc(src_k);
                atomicAdd(&s_u.hist12[float_to_sortable_u32(val) >> 20], 1u);
            }
        }
        __syncthreads();

        uint32_t g_sum = 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) g_sum += s_u.hist12[4095 - ((tid << 4) + j)];
        uint32_t scan = g_sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, o);
            if (lane >= o) scan += up;
        }
        if (lane == 31) s_w8[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            uint32_t wv = lane < 8 ? s_w8[lane] : 0u;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += up;
            }
            if (lane < 8) s_w8[lane] = wv;
        }
        __syncthreads();

        const uint32_t woff = warp > 0 ? s_w8[warp - 1] : 0u;
        const uint32_t incl = woff + scan;
        const uint32_t excl = incl - g_sum;
        if (excl < uint32_t(k_take) && incl >= uint32_t(k_take)) {
            uint32_t cum = excl;
            for (int j = 0; j < 16; ++j) {
                const int bin = 4095 - ((tid << 4) + j);
                const uint32_t c = s_u.hist12[bin];
                if (cum + c >= uint32_t(k_take)) {
                    s_bin_t = bin;
                    s_gt_cnt = int(cum);
                    s_bin_cnt = int(c);
                    break;
                }
                cum += c;
            }
        }
        __syncthreads();

        const int bin_t = s_bin_t;
        const int gt_cnt = s_gt_cnt;
        const int bin_cnt = s_bin_cnt;
        const uint32_t neg_inf_bin = float_to_sortable_u32(-INFINITY) >> 20;
        const bool use_fast2 = (bin_cnt <= kMaxBinCand) && !(use_active && uint32_t(bin_t) <= neg_inf_bin);
        if (use_fast2) {
            int gt_written = 0;
            int eq_written = 0;
            for (int base = 0; base < scan_N; base += 1024) {
                uint32_t us[4] = {0u, 0u, 0u, 0u};
                int ks[4] = {0, 0, 0, 0};
                uint8_t cls[4] = {0u, 0u, 0u, 0u};
                bool any_hit = false;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int idx = base + (sub << 8) + tid;
                    if (idx < scan_N) {
                        const int k = use_active
                            ? (blk8 ? ((use_active[idx >> 3] << 3) | (idx & 7))
                                    : (use_active[idx / cand_blk_size] * cand_blk_size + (idx % cand_blk_size)))
                            : idx;
                        if (k < valid_len) {
                            const uint32_t u = float_to_sortable_u32(read_sc(k));
                            const uint32_t b12 = u >> 20;
                            if (b12 >= uint32_t(bin_t)) {
                                us[sub] = u;
                                ks[sub] = k;
                                cls[sub] = (b12 > uint32_t(bin_t)) ? 2u : 1u;
                                any_hit = true;
                            }
                        }
                    }
                }
                if (__syncthreads_or(any_hit)) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int gt_off = 0, eq_off = 0;
                        const int blk_gt = block_excl_scan_256(cls[sub] == 2u ? 1 : 0, warp_tot, gt_off);
                        const int blk_eq = block_excl_scan_256(cls[sub] == 1u ? 1 : 0, warp_tot, eq_off);
                        if (cls[sub] == 2u) {
                            s_gt_k[gt_written + gt_off] = ks[sub];
                        } else if (cls[sub] == 1u) {
                            s_u.bin.eq_u[eq_written + eq_off] = us[sub];
                            s_u.bin.eq_k[eq_written + eq_off] = ks[sub];
                        }
                        gt_written += blk_gt;
                        eq_written += blk_eq;
                    }
                }
            }
            __syncthreads();

            const int rem = k_take - gt_cnt;
            if (rem > 0 && bin_cnt > rem) {
                if (tid == 0) {
                    s_sub_prefix = uint32_t(bin_t) << 20;
                    s_sub_mask = 0xFFF00000u;
                    s_sub_rem = rem;
                    s_sub_gt = 0;
                    s_sub_done = 0;
                }
                __syncthreads();

                constexpr int kSubShifts[3] = {12, 4, 0};
                constexpr uint32_t kSubMasks[3] = {0xFFu, 0xFFu, 0x0Fu};
                for (int pass = 0; pass < 3; ++pass) {
                    const int shift = kSubShifts[pass];
                    const uint32_t bmask = kSubMasks[pass];
                    hist[tid] = 0u;
                    __syncthreads();
                    const uint32_t pref = s_sub_prefix;
                    const uint32_t msk = s_sub_mask;
                    const int cur_rem = s_sub_rem;
                    const int cur_gt = s_sub_gt;
                    for (int base = 0; base < bin_cnt; base += 256) {
                        const int i = base + tid;
                        bool active = false;
                        uint32_t bin = 0u;
                        if (i < bin_cnt) {
                            const uint32_t u = s_u.bin.eq_u[i];
                            if ((u & msk) == pref) {
                                active = true;
                                bin = (u >> shift) & bmask;
                            }
                        }
                        const unsigned act_mask = __ballot_sync(0xffffffffu, active);
                        if (active) {
                            const unsigned peer = __match_any_sync(act_mask, bin);
                            if (lane == __ffs(peer) - 1) atomicAdd(&hist[bin], uint32_t(__popc(peer)));
                        }
                    }
                    __syncthreads();

                    const int b = 255 - tid;
                    const uint32_t v = hist[b];
                    uint32_t sscan = v;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const uint32_t up = __shfl_up_sync(0xffffffffu, sscan, o);
                        if (lane >= o) sscan += up;
                    }
                    if (lane == 31) s_w8[warp] = sscan;
                    __syncthreads();
                    if (warp == 0) {
                        uint32_t wv = lane < 8 ? s_w8[lane] : 0u;
#pragma unroll
                        for (int o = 1; o < 8; o <<= 1) {
                            const uint32_t up = __shfl_up_sync(0xffffffffu, wv, o);
                            if (lane >= o) wv += up;
                        }
                        if (lane < 8) s_w8[lane] = wv;
                    }
                    __syncthreads();

                    const uint32_t swoff = warp > 0 ? s_w8[warp - 1] : 0u;
                    const uint32_t sincl = swoff + sscan;
                    const uint32_t sexcl = sincl - v;
                    if (sexcl < uint32_t(cur_rem) && sincl >= uint32_t(cur_rem)) {
                        const int new_rem = cur_rem - int(sexcl);
                        s_sub_prefix = pref | (uint32_t(b) << shift);
                        s_sub_mask = msk | (bmask << shift);
                        s_sub_gt = cur_gt + int(sexcl);
                        s_sub_rem = new_rem;
                        if (int(v) == new_rem) s_sub_done = 1;
                    }
                    __syncthreads();
                    if (s_sub_done) break;
                }

                const uint32_t sub_thresh = s_sub_prefix;
                const int eq_take_sub = rem - s_sub_gt;
                int sub_eq_seen = 0;
                int win_written = 0;
                for (int base = 0; base < bin_cnt; base += 256) {
                    const int idx = base + tid;
                    const bool in = idx < bin_cnt;
                    const uint32_t u = in ? s_u.bin.eq_u[idx] : 0u;
                    const int k = in ? s_u.bin.eq_k[idx] : 0;
                    __syncthreads();
                    const int is_gt = in && (u > sub_thresh);
                    const int is_eq = in && (u == sub_thresh);
                    int eq_off = 0, out_off = 0;
                    const int blk_eq = block_excl_scan_256(is_eq, warp_tot, eq_off);
                    const int take = is_gt || (is_eq && (sub_eq_seen + eq_off < eq_take_sub));
                    const int blk_take = block_excl_scan_256(take, warp_tot, out_off);
                    if (take) s_u.bin.eq_k[win_written + out_off] = k;
                    __syncthreads();
                    sub_eq_seen += blk_eq;
                    win_written += blk_take;
                }
            }
            __syncthreads();

            for (int i = tid; i < gt_cnt; i += 256) {
                const int val = s_gt_k[i];
                out[i + lower_bound_dev(s_u.bin.eq_k, rem, val)] = val;
            }
            for (int j = tid; j < rem; j += 256) {
                const int val = s_u.bin.eq_k[j];
                out[j + lower_bound_dev(s_gt_k, gt_cnt, val)] = val;
            }
            return;
        }
    }

    uint32_t thresh = 0u;
    int eq_take = 0;
    const uint8_t * fb_mask = mask_unwritten ? crow : nullptr;
    radix_topk_threshold(sc, scan_N, k_take, hist, thresh, eq_take, use_active, cand_blk_size, valid_len,
                         fb_mask, max_blocks_stride);
    if (use_active && thresh <= float_to_sortable_u32(-INFINITY)) {
        use_active = nullptr;
        scan_N = valid_len;
        // The retry reinitializes the radix helper's shared state.
        __syncthreads();
        radix_topk_threshold(sc, scan_N, k_take, hist, thresh, eq_take, nullptr, cand_blk_size, valid_len,
                             fb_mask, max_blocks_stride);
    }

    const bool fallback_blk8 = (use_active != nullptr && cand_blk_size == 8);
    int eq_seen = 0;
    int out_written = 0;
    for (int base = 0; base < scan_N; base += 256) {
        const int idx = base + tid;
        const bool in_range = idx < scan_N;
        const int k = (in_range && use_active)
            ? (fallback_blk8 ? ((use_active[idx >> 3] << 3) | (idx & 7))
                             : (use_active[idx / cand_blk_size] * cand_blk_size + (idx % cand_blk_size)))
            : idx;
        const bool valid_k = in_range && (k < valid_len);
        const uint32_t u = valid_k ? float_to_sortable_u32(read_sc(k)) : 0u;
        const int is_gt = valid_k && (u > thresh);
        const int is_eq = valid_k && (u == thresh);
        int eq_off = 0;
        const int blk_eq = block_excl_scan_256(is_eq, warp_tot, eq_off);
        const int take = is_gt || (is_eq && (eq_seen + eq_off < eq_take));
        int out_off = 0;
        const int blk_take = block_excl_scan_256(take, warp_tot, out_off);
        if (take) out[out_written + out_off] = k;
        eq_seen += blk_eq;
        out_written += blk_take;
    }
}

template <bool CKV_FP4>
__global__ void k_sparse_attn(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                              const int * topk_ids, const int * topk_counts, float * out,
                              int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                              float scale, bool has_ckv, bool swa_fp16) {
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_swa = min(pos + 1, win);
    const int p_start = pos + 1 - n_swa;
    const int n_comp = (has_ckv && ckv_cache) ? min(max(topk_counts[t], 0), max_topk) : 0;

    const float * qh = q + (size_t(t) * nh + h) * D;
    float q_reg[kMaxElemsPerThread];
    float acc[kMaxElemsPerThread];
    float v_reg[kMaxElemsPerThread];
    int ne = 0;
    for (int d = threadIdx.x; d < D; d += kAttnBlock, ++ne) {
        q_reg[ne] = qh[d];
        acc[ne] = 0.0f;
    }

    const float sink = sinks[h];
    float m = fmaxf(sink, -1e30f);
    float den = expf(sink - m);

    auto attend_v = [&]() {
        float dot = 0.0f;
        int e = 0;
        for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) dot += q_reg[e] * v_reg[e];
        dot = common::block_sum(dot, red);
        const float s = dot * scale;
        if (s > m) {
            const float r = expf(m - s);
            den = den * r + 1.0f;
            e = 0;
            for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) acc[e] = acc[e] * r + v_reg[e];
            m = s;
        } else {
            const float p = expf(s - m);
            den += p;
            e = 0;
            for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) acc[e] += p * v_reg[e];
        }
    };

    for (int i = 0; i < n_swa; ++i) {
        const int slot = (p_start + i) % ring_cap;
        if (swa_fp16) {
            const __half * kv = static_cast<const __half *>(swa_ring) + size_t(slot) * D;
            int e = 0;
            for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) v_reg[e] = __half2float(kv[d]);
        } else {
            const float * kv = static_cast<const float *>(swa_ring) + size_t(slot) * D;
            int e = 0;
            for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) v_reg[e] = kv[d];
        }
        attend_v();
    }

    if (n_comp > 0 && ckv_cache) {
        const int * ids = topk_ids + size_t(t) * max_topk;
        const size_t ckv_row_b = CKV_FP4 ? ds41_fp4_row_bytes(D, 16) : size_t(D) * sizeof(float);
        for (int i = 0; i < n_comp; ++i) {
            const uint8_t * row_b = static_cast<const uint8_t *>(ckv_cache) + size_t(ids[i]) * ckv_row_b;
            const float * row_f = reinterpret_cast<const float *>(row_b);
            int e = 0;
            for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) {
                v_reg[e] = CKV_FP4 ? ds41_load_ckv_fp4_elem(row_b, D, d) : row_f[d];
            }
            attend_v();
        }
    }

    const float inv_den = 1.0f / den;
    float * oh = out + (size_t(t) * nh + h) * D;
    int e = 0;
    for (int d = threadIdx.x; d < D; d += kAttnBlock, ++e) oh[d] = acc[e] * inv_den;
}

}  // namespace

void ds41_swa_write_ring(const float * kv, void * ring, int D, int ring_cap, int pos0, int T, cudaStream_t s,
                         bool swa_fp16, const int * d_pos) {
    const size_t n = size_t(T) * D;
    if (!n) return;
    if (swa_fp16) {
        k_swa_write_ring_fp16<<<unsigned((n + 255) / 256), 256, 0, s>>>(kv, static_cast<__half *>(ring), D, ring_cap, pos0, T, d_pos);
    } else {
        k_swa_write_ring<<<unsigned((n + 255) / 256), 256, 0, s>>>(kv, static_cast<float *>(ring), D, ring_cap, pos0, T, d_pos);
    }
}

void ds41_ckv_write(const float * ckv, const float * ik, float * ckv_dst, float * ik_dst,
                    int D, int idx_d, int dst_row0, int n_rows, cudaStream_t s) {
    if (n_rows <= 0) return;
    const size_t n = size_t(n_rows) * size_t(D > idx_d ? D : idx_d);
    k_ckv_write<<<unsigned((n + 255) / 256), 256, 0, s>>>(ckv, ik, ckv_dst, ik_dst, D, idx_d, dst_row0, n_rows);
}

void ds41_indexer_select(const float * iq, const float * iw, const void * ik_cache,
                         const uint8_t * cand_blk_in, uint8_t * cand_blk_out,
                         int * topk_out, int * topk_count_out,
                         float * scores_scratch, float * bmax_scratch,
                         int idx_h, int idx_d, int top_k, int cand_blk_size, int cand_top_k_blocks,
                         bool is_cand_src, bool use_cand_mask, int ratio, int pos0,
                         int max_valid_stride, int max_blocks_stride, int T, cudaStream_t s,
                         int bmax_stride, bool ik_fp4, bool iq_fp4,
                         const int * d_pos, int max_valid_cap, const __half * ik_f16,
                         bool skip_masked_writes) {
    if (T <= 0) return;
    if (use_cand_mask && !cand_blk_in)
        throw std::invalid_argument("ds41_indexer_select: use_cand_mask requires cand_blk_in");
    if (ik_fp4 && (idx_d <= 0 || (idx_d % 32) != 0))
        throw std::runtime_error("ds41_indexer_select: ik_fp4 requires idx_d multiple of 32");
    const int max_valid = (d_pos && max_valid_cap > 0) ? max_valid_cap : (pos0 + T) / ratio;
    if (max_valid > max_valid_stride)
        throw std::runtime_error("ds41_indexer_select: max_valid exceeds scratch stride");
    const int bm_stride = bmax_stride > 0 ? bmax_stride : max_blocks_stride;
    if (is_cand_src && max_valid > 0) {
        if (cand_blk_size <= 0)
            throw std::runtime_error("ds41_indexer_select: invalid candidate block size");
        const size_t need_blocks = (size_t(max_valid) - 1) / size_t(cand_blk_size) + 1;
        if (need_blocks > size_t(max_blocks_stride) || need_blocks > size_t(bm_stride))
            throw std::runtime_error("ds41_indexer_select: candidate blocks exceed stride");
    }
    const bool allow_skip_masked =
        skip_masked_writes && use_cand_mask && !is_cand_src && cand_blk_in != nullptr &&
        cand_blk_size > 0 && max_blocks_stride > 0;
    if (max_valid > 0 && (is_cand_src || max_valid > top_k)) {
        if (!(ik_fp4 && iq_fp4 &&
              ds41_idx_score_tc_fp4(iq, iw, ik_cache, cand_blk_in, scores_scratch,
                                    idx_h, idx_d, cand_blk_size, use_cand_mask,
                                    ratio, pos0, max_valid, max_valid_stride, max_blocks_stride, T, s, d_pos,
                                    ik_f16, allow_skip_masked))) {
            if (d_pos)
                throw std::logic_error("ds41_indexer_select: d_pos requires TC FP4 indexer path");
            const int warps_per_blk = 4;
            const bool pack4 = idx_h == kIdxHeads && idx_d == kIdxDim && cand_blk_size == kIdxBlock &&
                               (!ik_fp4 || (reinterpret_cast<uintptr_t>(ik_cache) & 15) == 0);
            const int keys_per_blk = warps_per_blk * (pack4 ? kIdxPack : 1);
            const dim3 grid(unsigned(1 + (max_valid - 1) / keys_per_blk), unsigned(T));
            const dim3 block(32, warps_per_blk);
            if (pack4) {
                if (ik_fp4) {
                    k_idx_score_4<true><<<grid, block, 0, s>>>(iq, iw, ik_cache, cand_blk_in, scores_scratch, use_cand_mask,
                                                               ratio, pos0, max_valid_stride, max_blocks_stride);
                } else {
                    k_idx_score_4<false><<<grid, block, 0, s>>>(iq, iw, ik_cache, cand_blk_in, scores_scratch, use_cand_mask,
                                                                ratio, pos0, max_valid_stride, max_blocks_stride);
                }
            } else {
                if (ik_fp4) {
                    k_idx_score<true><<<grid, block, 0, s>>>(iq, iw, ik_cache, cand_blk_in, scores_scratch,
                                                             idx_h, idx_d, cand_blk_size, use_cand_mask,
                                                             ratio, pos0, max_valid_stride, max_blocks_stride);
                } else {
                    k_idx_score<false><<<grid, block, 0, s>>>(iq, iw, ik_cache, cand_blk_in, scores_scratch,
                                                              idx_h, idx_d, cand_blk_size, use_cand_mask,
                                                              ratio, pos0, max_valid_stride, max_blocks_stride);
                }
            }
        }
    }
    if (is_cand_src) {
        k_idx_cand_blocks<<<unsigned(T), 256, 0, s>>>(scores_scratch, bmax_scratch, cand_blk_out,
                                                      cand_blk_size, cand_top_k_blocks, ratio, pos0,
                                                      max_valid_stride, max_blocks_stride, bm_stride, d_pos);
    }
    // When this layer produces cand_blk_out (is_cand_src, unmasked) with cand_top_k_blocks > top_k
    // (at most top_k - 1 strictly better blocks + the top_k-th key's block + 1 forced newest block = top_k + 1)
    // and <= 2048 (active_blks cap), the exact top_k keys (including lowest-index tie breaks) are guaranteed to lie
    // inside cand_blk_out whenever >= top_k keys exceed -inf; k_idx_topk falls back to the full row otherwise.
    const bool reuse_cand_out = is_cand_src && !use_cand_mask && cand_blk_out != nullptr && cand_blk_size > 0 &&
                                cand_top_k_blocks > top_k && cand_top_k_blocks <= 2048;
    const uint8_t * topk_cand_mask = use_cand_mask ? cand_blk_in : (reuse_cand_out ? cand_blk_out : nullptr);
    k_idx_topk<<<unsigned(T), 256, 0, s>>>(scores_scratch, topk_out, topk_count_out,
                                           top_k, ratio, pos0, max_valid_stride, d_pos,
                                           topk_cand_mask, cand_blk_size, max_blocks_stride,
                                           allow_skip_masked);
}

void ds41_sparse_attn(const float * q, const float * sinks, const void * swa_ring, const void * ckv_cache,
                      const int * topk_ids, const int * topk_counts, float * out,
                      int nh, int D, int win, int ring_cap, int pos0, int max_topk,
                      float scale, bool has_ckv, int T, cudaStream_t s,
                      float * split_scratch, int split_k, bool ckv_fp4, bool swa_fp16, const int * d_pos,
                      bool fast_fp16) {
    if (T <= 0 || nh <= 0) return;
    if (D > kAttnBlock * kMaxElemsPerThread)
        throw std::runtime_error("ds41_sparse_attn: head_dim exceeds kernel limit (2048)");
    if (ckv_fp4 && has_ckv && ckv_cache && (D <= 0 || (D % 32) != 0))
        throw std::runtime_error("ds41_sparse_attn: ckv_fp4 requires head_dim multiple of 32");
    if (ds41_sparse_attn_mqa(q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
                             nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, s,
                             split_scratch, split_k, ckv_fp4, swa_fp16, d_pos, fast_fp16))
        return;
    if (d_pos)
        throw std::logic_error("ds41_sparse_attn: d_pos requires TC Split-K MQA path");
    if (ckv_fp4) {
        k_sparse_attn<true><<<dim3(unsigned(nh), unsigned(T)), kAttnBlock, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, swa_fp16);
    } else {
        k_sparse_attn<false><<<dim3(unsigned(nh), unsigned(T)), kAttnBlock, 0, s>>>(
            q, sinks, swa_ring, ckv_cache, topk_ids, topk_counts, out,
            nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, swa_fp16);
    }
}

}  // namespace tqllm_cuda
