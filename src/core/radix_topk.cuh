#pragma once
// Shared device primitives for exact MSB radix top-K threshold finding and ascending-index compaction
// across sparse-attention indexers (DeepSeek-V4.1, Mistral NemoChonk DSA, Qwen3.5 QSA).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace tqllm_cuda::common {
#ifdef __CUDACC__

// Order-preserving float -> uint32_t key with -0.0f canonicalized to +0.0f (0x80000000u).
// NanToZero=true maps NaN -> 0u (below -INFINITY = 0x007fffffu); NanToZero=false maps NaN -> 0x007fffffu (-INFINITY).
template <bool NanToZero = false>
__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (isnan(v)) {
        if constexpr (NanToZero) return 0u;
        return 0x007fffffu;
    }
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Block-wide exclusive prefix sum of uint32_t values over BlockThreads threads (multiple of 32, <= 1024).
// warp_tot must hold at least BlockThreads / 32 elements; returns block total to all threads.
template <int BlockThreads = 256>
__device__ __forceinline__ uint32_t block_excl_scan_u32(uint32_t v, uint32_t * warp_tot, uint32_t & excl) {
    static_assert(BlockThreads >= 32 && BlockThreads <= 1024 && (BlockThreads % 32) == 0,
                  "BlockThreads must be a warp multiple in [32, 1024]");
    constexpr int kWarps = BlockThreads / 32;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    uint32_t x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    if (lane == 31) warp_tot[warp] = x;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < kWarps) ? warp_tot[lane] : 0u;
#pragma unroll
        for (int off = 1; off < kWarps; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < kWarps) warp_tot[lane] = wt;
    }
    __syncthreads();
    const uint32_t warp_off = (warp > 0) ? warp_tot[warp - 1] : 0u;
    const uint32_t total = warp_tot[kWarps - 1];
    __syncthreads();
    excl = warp_off + (x - v);
    return total;
}

__device__ __forceinline__ uint32_t block_excl_scan_256_u32(uint32_t v, uint32_t * warp_tot, uint32_t & excl) {
    return block_excl_scan_u32<256>(v, warp_tot, excl);
}

// Fast 1-bit exclusive prefix sum over 256 threads via __ballot_sync + __popc; returns block total to all threads.
__device__ __forceinline__ uint32_t block_excl_scan_256_bit(int bit, uint32_t * warp_tot, uint32_t & excl) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const uint32_t mask = __ballot_sync(0xffffffffu, bit != 0);
    const uint32_t lane_excl = uint32_t(__popc(mask & ((1u << lane) - 1u)));
    if (lane == 31) warp_tot[warp] = uint32_t(__popc(mask));
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t total = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) warp_off += warp_tot[w];
        total += warp_tot[w];
    }
    __syncthreads();
    excl = warp_off + lane_excl;
    return total;
}

__device__ __forceinline__ int block_excl_scan_256_bit(int bit, int * warp_tot, int & excl) {
    uint32_t u_excl = 0u;
    const uint32_t tot = block_excl_scan_256_bit(bit, reinterpret_cast<uint32_t *>(warp_tot), u_excl);
    excl = int(u_excl);
    return int(tot);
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

// Descending suffix scan over hist[0..kNbins-1] across 256 threads (kNbins multiple of 256).
// Returns true on the single thread owning the bin that crosses cur_rem (1-based rank from top).
template <int kNbins>
__device__ __forceinline__ bool radix_find_bin_256(const uint32_t * __restrict__ hist,
                                                   uint32_t cur_rem,
                                                   uint32_t * warp_tot,
                                                   int & out_bin,
                                                   uint32_t & out_before,
                                                   uint32_t & out_count) {
    static_assert(kNbins >= 256 && (kNbins % 256) == 0, "kNbins must be a multiple of 256");
    constexpr int kBinsPerThread = kNbins / 256;
    const int tx = int(threadIdx.x);
    const int b_hi = kNbins - 1 - tx * kBinsPerThread;

    uint32_t my_sum = 0u;
#pragma unroll
    for (int i = 0; i < kBinsPerThread; ++i) my_sum += hist[b_hi - i];

    uint32_t excl = 0u;
    (void)block_excl_scan_256_u32(my_sum, warp_tot, excl);
    const uint32_t incl = excl + my_sum;

    if (excl < cur_rem && cur_rem <= incl) {
        uint32_t acc = excl;
#pragma unroll
        for (int i = 0; i < kBinsPerThread; ++i) {
            const int b = b_hi - i;
            const uint32_t c = hist[b];
            if (acc + c >= cur_rem) {
                out_bin = b;
                out_before = acc;
                out_count = c;
                return true;
            }
            acc += c;
        }
    }
    return false;
}

template <int kShift, int kNbins>
__device__ __forceinline__ void radix_reduce_bins_256(const uint32_t * __restrict__ hist,
                                                      uint32_t cur_pref, uint32_t cur_rem,
                                                      uint32_t * warp_tot,
                                                      uint32_t & out_pref, uint32_t & out_rem) {
    int b = 0;
    uint32_t before = 0u, count = 0u;
    if (radix_find_bin_256<kNbins>(hist, cur_rem, warp_tot, b, before, count)) {
        out_pref = cur_pref | (uint32_t(b) << kShift);
        out_rem = cur_rem - before;
    }
}

// One <=8-bit (256-bin) MSB radix pass on 256 threads with warp-aggregated histogramming and exact early-exit.
template <class KeyFn>
__device__ __forceinline__ bool radix_topk_pass_256(int n, int shift, uint32_t bmask,
                                                    uint32_t * hist256, uint32_t * warp_tot,
                                                    uint32_t & s_prefix, uint32_t & s_mask,
                                                    int & s_rem, int & s_gt, int & s_done,
                                                    KeyFn key_fn) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    hist256[tid] = 0u;
    __syncthreads();
    const uint32_t pref = s_prefix;
    const uint32_t msk = s_mask;
    const int rem = s_rem;
    const int gt = s_gt;
    for (int base = 0; base < n; base += 256) {
        const int i = base + tid;
        bool active = false;
        uint32_t bin = 0u;
        if (i < n) {
            const uint32_t u = key_fn(i);
            if ((u & msk) == pref) {
                active = true;
                bin = (u >> shift) & bmask;
            }
        }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        const unsigned act_mask = __ballot_sync(0xffffffffu, active);
        if (active) {
            const unsigned peer = __match_any_sync(act_mask, bin);
            if (lane == __ffs(peer) - 1) atomicAdd(&hist256[bin], uint32_t(__popc(peer)));
        }
#else
        (void)lane;
        if (active) atomicAdd(&hist256[bin], 1u);
#endif
    }
    __syncthreads();

    int chosen_b = 0;
    uint32_t excl = 0u, v = 0u;
    if (radix_find_bin_256<256>(hist256, uint32_t(rem), warp_tot, chosen_b, excl, v)) {
        const int new_rem = rem - int(excl);
        s_prefix = pref | (uint32_t(chosen_b) << shift);
        s_mask = msk | (bmask << shift);
        s_gt = gt + int(excl);
        s_rem = new_rem;
        if (int(v) == new_rem) s_done = 1;
    }
    __syncthreads();
    return s_done != 0;
}

// Exact 4x8-bit MSB radix threshold finder over n elements on a 256-thread block.
template <class KeyFn>
__device__ __forceinline__ void radix_topk_threshold_4x8_256(int n, int k,
                                                             uint32_t * hist256, uint32_t * warp_tot,
                                                             uint32_t & s_prefix, uint32_t & s_mask,
                                                             int & s_rem, int & s_gt, int & s_done,
                                                             uint32_t & thresh_out, int & eq_take_out,
                                                             KeyFn key_fn) {
    if (threadIdx.x == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = k;
        s_gt = 0;
        s_done = 0;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (radix_topk_pass_256(n, shift, 0xFFu, hist256, warp_tot, s_prefix, s_mask, s_rem, s_gt, s_done, key_fn)) {
            break;
        }
    }
    thresh_out = s_prefix;
    eq_take_out = k - s_gt;
}

// 1-block 3-pass (11, 11, 10)-bit MSB radix threshold finder on 256 threads (hist2048 has >= 2048 entries).
template <class KeyFn>
__device__ __forceinline__ void radix_topk_threshold_11_11_10_256(int n, int top_k,
                                                                  uint32_t * hist2048, uint32_t * warp_tot,
                                                                  uint32_t & s_pref, uint32_t & s_rem,
                                                                  KeyFn key_fn) {
    const int tx = int(threadIdx.x);
    if (tx == 0) {
        s_pref = 0u;
        s_rem = uint32_t(top_k);
    }
    __syncthreads();

    for (int i = tx; i < 2048; i += 256) hist2048[i] = 0u;
    __syncthreads();
    for (int j = tx; j < n; j += 256) {
        const uint32_t key = key_fn(j);
        atomicAdd(&hist2048[(key >> 21) & 0x7ffu], 1u);
    }
    __syncthreads();
    radix_reduce_bins_256<21, 2048>(hist2048, 0u, uint32_t(top_k), warp_tot, s_pref, s_rem);
    __syncthreads();

    for (int i = tx; i < 2048; i += 256) hist2048[i] = 0u;
    __syncthreads();
    {
        const uint32_t cur_pref = s_pref;
        for (int j = tx; j < n; j += 256) {
            const uint32_t key = key_fn(j);
            if ((key & 0xffe00000u) == cur_pref) atomicAdd(&hist2048[(key >> 10) & 0x7ffu], 1u);
        }
        __syncthreads();
        radix_reduce_bins_256<10, 2048>(hist2048, cur_pref, s_rem, warp_tot, s_pref, s_rem);
        __syncthreads();
    }

    for (int i = tx; i < 1024; i += 256) hist2048[i] = 0u;
    __syncthreads();
    {
        const uint32_t cur_pref = s_pref;
        for (int j = tx; j < n; j += 256) {
            const uint32_t key = key_fn(j);
            if ((key & 0xfffffc00u) == cur_pref) atomicAdd(&hist2048[key & 0x3ffu], 1u);
        }
        __syncthreads();
        radix_reduce_bins_256<0, 1024>(hist2048, cur_pref, s_rem, warp_tot, s_pref, s_rem);
        __syncthreads();
    }
}

// Single-pass ascending-index compaction across [b_lo, b_hi) on 256 threads given (thresh, eq_take).
template <class KeyFn, class EmitFn>
__device__ __forceinline__ void radix_compact_threshold_256(int b_lo, int b_hi,
                                                            uint32_t thresh, uint32_t eq_take,
                                                            uint32_t * warp_tot,
                                                            KeyFn key_fn, EmitFn emit_fn) {
    const int tx = int(threadIdx.x);
    uint32_t eq_seen = 0u;
    uint32_t out_written = 0u;
    for (int base = b_lo; base < b_hi; base += 256) {
        const int idx = base + tx;
        bool valid_item = (idx < b_hi);
        const uint32_t key = valid_item ? key_fn(idx, valid_item) : 0u;
        const int is_gt = (valid_item && key > thresh) ? 1 : 0;
        const int is_eq = (valid_item && key == thresh) ? 1 : 0;
        uint32_t eq_off = 0u;
        const uint32_t blk_eq = block_excl_scan_256_bit(is_eq, warp_tot, eq_off);
        const int take = (is_gt || (is_eq && (eq_seen + eq_off < eq_take))) ? 1 : 0;
        uint32_t out_off = 0u;
        const uint32_t blk_take = block_excl_scan_256_bit(take, warp_tot, out_off);
        if (take) emit_fn(out_written + out_off, idx);
        eq_seen += blk_eq;
        out_written += blk_take;
    }
}

// Complete 1-block 3-pass (11, 11, 10)-bit radix top-K + ascending-index selection for float scores (256 threads).
template <bool NanToZero = true, bool PadShortRows = true>
__device__ __forceinline__ void radix_select_topk_1b_256(const float * __restrict__ sc,
                                                         int valid, int top_k,
                                                         int * __restrict__ out_row,
                                                         uint32_t * hist2048, uint32_t * warp_tot,
                                                         uint32_t & s_pref, uint32_t & s_rem,
                                                         int pad_val = -1) {
    const int tx = int(threadIdx.x);
    if (valid <= top_k) {
        if constexpr (PadShortRows) {
            for (int i = tx; i < top_k; i += 256) out_row[i] = (i < valid) ? i : pad_val;
        } else {
            for (int i = tx; i < valid; i += 256) out_row[i] = i;
        }
        return;
    }
    struct FloatKey {
        const float * p;
        __device__ __forceinline__ uint32_t operator()(int j) const { return float_to_sortable_u32<NanToZero>(p[j]); }
        __device__ __forceinline__ uint32_t operator()(int j, bool &) const {
            return float_to_sortable_u32<NanToZero>(p[j]);
        }
    };
    struct RowEmit {
        int * out;
        int cap;
        __device__ __forceinline__ void operator()(uint32_t dst, int j) const {
            if (int(dst) < cap) out[dst] = j;
        }
    };
    const FloatKey kf{sc};
    radix_topk_threshold_11_11_10_256(valid, top_k, hist2048, warp_tot, s_pref, s_rem, kf);
    radix_compact_threshold_256(0, valid, s_pref, s_rem, warp_tot, kf, RowEmit{out_row, top_k});
}

// 1024-thread 3-pass (11, 11, 10)-bit radix top-K + contiguous-slice ascending-index selection over pre-encoded u32 keys.
// Expects blockDim.x == 1024 and 0 < need <= nb.
__device__ __forceinline__ void radix_select_topk_u32_1024(const uint32_t * __restrict__ bits,
                                                           int nb, int need,
                                                           int32_t * __restrict__ sel,
                                                           uint32_t * hist2048, uint32_t * warp_tot32,
                                                           uint32_t & prefix_s, int & remain_s) {
    const int tid = int(threadIdx.x);
    uint32_t prefix = 0u, mask = 0u;
    int remain = need;
    const int shifts[3] = {21, 10, 0}, width[3] = {11, 11, 10};
#pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t bm = (1u << width[p]) - 1u;
        const int bins = int(bm) + 1;
        for (int i = tid; i < 2048; i += 1024) hist2048[i] = 0u;
        __syncthreads();
        for (int i = tid; i < nb; i += 1024) {
            const uint32_t k = bits[i];
            if ((k & mask) == prefix) atomicAdd(&hist2048[(k >> shift) & bm], 1u);
        }
        __syncthreads();
        const int hi = bins - 1 - 2 * tid, lo = hi - 1;
        const uint32_t ch = hi >= 0 ? hist2048[hi] : 0u;
        const uint32_t cl = lo >= 0 ? hist2048[lo] : 0u;
        uint32_t before = 0u;
        (void)block_excl_scan_u32<1024>(ch + cl, warp_tot32, before);
        const uint32_t s_hi = before + ch, s_lo = s_hi + cl;
        const uint32_t urem = uint32_t(remain);
        if (hi >= 0 && s_hi >= urem && before < urem) {
            prefix_s = prefix | (uint32_t(hi) << shift);
            remain_s = remain - int(before);
        } else if (lo >= 0 && s_lo >= urem && s_hi < urem) {
            prefix_s = prefix | (uint32_t(lo) << shift);
            remain_s = remain - int(s_hi);
        }
        __syncthreads();
        prefix = prefix_s;
        remain = remain_s;
        mask |= bm << shift;
        __syncthreads();
    }
    const int per = (nb + 1023) / 1024, i0 = min(nb, tid * per), i1 = min(nb, i0 + per);
    int above = 0, equal = 0;
    for (int i = i0; i < i1; ++i) {
        above += bits[i] > prefix;
        equal += bits[i] == prefix;
    }
    uint32_t ties_before_u = 0u;
    (void)block_excl_scan_u32<1024>(uint32_t(equal), warp_tot32, ties_before_u);
    int ties = min(equal, max(0, remain - int(ties_before_u)));
    uint32_t at_u = 0u;
    (void)block_excl_scan_u32<1024>(uint32_t(above + ties), warp_tot32, at_u);
    int at = int(at_u);
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = bits[i];
        if (k > prefix || (k == prefix && ties-- > 0)) sel[at++] = i;
    }
}

#endif
}  // namespace tqllm_cuda::common
