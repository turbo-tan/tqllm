#pragma once
// Shared device primitives for exact MSB radix top-K threshold finding and ascending-index compaction
// across sparse-attention indexers (DeepSeek-V4.1, Mistral NemoChonk DSA, Qwen3.5 QSA).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace tqllm_cuda::common {
#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)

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
    (void)block_excl_scan_u32<256>(my_sum, warp_tot, excl);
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

// Warp-aggregated histogram increment for a single radix bin (scalar atomicAdd fallback below sm_70).
template <class HistT>
__device__ __forceinline__ void radix_hist_bin_warp(bool match, uint32_t bin, int lane, HistT * hist) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const uint32_t active = __ballot_sync(0xffffffffu, match);
    if (match) {
        const uint32_t peers = __match_any_sync(active, bin);
        if (lane == __ffs(int(peers)) - 1) atomicAdd(&hist[bin], HistT(__popc(peers)));
    }
#else
    (void)lane;
    if (match) atomicAdd(&hist[bin], HistT(1));
#endif
}

// One 256-thread histogram pass over keys matching (key & prev_mask) == prev_pref into hist[0..kNbins-1].
template <int kNbins, bool kWarpAgg = true, bool kCheckPrefix = true, class KeyFn>
__device__ __forceinline__ void radix_hist_pass_256(int n, int shift, uint32_t bmask,
                                                    uint32_t prev_pref, uint32_t prev_mask,
                                                    uint32_t * hist, KeyFn key_fn) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    for (int i = tid; i < kNbins; i += 256) hist[i] = 0u;
    __syncthreads();
    if constexpr (kWarpAgg) {
        for (int base = 0; base < n; base += 256) {
            const int i = base + tid;
            bool active = false;
            uint32_t bin = 0u;
            if (i < n) {
                const uint32_t u = key_fn(i);
                if (!kCheckPrefix || (u & prev_mask) == prev_pref) {
                    active = true;
                    bin = (u >> shift) & bmask;
                }
            }
            radix_hist_bin_warp(active, bin, lane, hist);
        }
    } else {
        (void)lane;
        for (int i = tid; i < n; i += 256) {
            const uint32_t u = key_fn(i);
            if (!kCheckPrefix || (u & prev_mask) == prev_pref) {
                atomicAdd(&hist[(u >> shift) & bmask], 1u);
            }
        }
    }
    __syncthreads();
}

// Descending bin reduction over hist[0..kNbins-1] at bit offset shift, updating (out_pref, out_rem).
template <int kNbins>
__device__ __forceinline__ bool radix_reduce_bins_256(const uint32_t * __restrict__ hist,
                                                      int shift,
                                                      uint32_t cur_pref, uint32_t cur_rem,
                                                      uint32_t * warp_tot,
                                                      uint32_t & out_pref, uint32_t & out_rem,
                                                      uint32_t * out_before = nullptr,
                                                      uint32_t * out_count = nullptr) {
    int b = 0;
    uint32_t before = 0u, count = 0u;
    if (radix_find_bin_256<kNbins>(hist, cur_rem, warp_tot, b, before, count)) {
        out_pref = cur_pref | (uint32_t(b) << shift);
        out_rem = cur_rem - before;
        if (out_before) *out_before = before;
        if (out_count) *out_count = count;
        return true;
    }
    return false;
}

template <int kShift, int kNbins>
__device__ __forceinline__ void radix_reduce_bins_256(const uint32_t * __restrict__ hist,
                                                      uint32_t cur_pref, uint32_t cur_rem,
                                                      uint32_t * warp_tot,
                                                      uint32_t & out_pref, uint32_t & out_rem) {
    (void)radix_reduce_bins_256<kNbins>(hist, kShift, cur_pref, cur_rem, warp_tot, out_pref, out_rem);
}

// One <=8-bit (256-bin) MSB radix pass on 256 threads with warp-aggregated histogramming and exact early-exit.
template <int kNbins = 256, bool kWarpAgg = true, class KeyFn>
__device__ __forceinline__ bool radix_topk_pass_256(int n, int shift, uint32_t bmask,
                                                    uint32_t * hist, uint32_t * warp_tot,
                                                    uint32_t & s_prefix, uint32_t & s_mask,
                                                    int & s_rem, int & s_gt, int & s_done,
                                                    KeyFn key_fn) {
    const uint32_t pref = s_prefix;
    const uint32_t msk = s_mask;
    const int rem = s_rem;
    const int gt = s_gt;
    radix_hist_pass_256<kNbins, kWarpAgg, true>(n, shift, bmask, pref, msk, hist, key_fn);

    uint32_t next_pref = 0u, next_rem = 0u, excl = 0u, v = 0u;
    if (radix_reduce_bins_256<kNbins>(hist, shift, pref, uint32_t(rem), warp_tot,
                                      next_pref, next_rem, &excl, &v)) {
        s_prefix = next_pref;
        s_mask = msk | (bmask << shift);
        s_gt = gt + int(excl);
        s_rem = int(next_rem);
        if (v == next_rem) s_done = 1;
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
    if (n <= 0 || k <= 0) {  // (UINT32_MAX, 0) selects nothing in radix_compact_threshold_256
        thresh_out = UINT32_MAX;
        eq_take_out = 0;
        return;
    }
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
    if (int(threadIdx.x) == 0) {
        s_pref = top_k > 0 ? 0u : UINT32_MAX;  // (UINT32_MAX, 0) selects nothing in radix_compact_threshold_256
        s_rem = top_k > 0 ? uint32_t(top_k) : 0u;
    }
    __syncthreads();
    if (n <= 0 || top_k <= 0) return;

    radix_hist_pass_256<2048, false, false>(n, 21, 0x7ffu, 0u, 0u, hist2048, key_fn);
    radix_reduce_bins_256<21, 2048>(hist2048, 0u, uint32_t(top_k), warp_tot, s_pref, s_rem);
    __syncthreads();

    {
        const uint32_t cur_pref = s_pref;
        radix_hist_pass_256<2048, false, true>(n, 10, 0x7ffu, cur_pref, 0xffe00000u, hist2048, key_fn);
        radix_reduce_bins_256<10, 2048>(hist2048, cur_pref, s_rem, warp_tot, s_pref, s_rem);
        __syncthreads();
    }

    {
        const uint32_t cur_pref = s_pref;
        radix_hist_pass_256<1024, false, true>(n, 0, 0x3ffu, cur_pref, 0xfffffc00u, hist2048, key_fn);
        radix_reduce_bins_256<0, 1024>(hist2048, cur_pref, s_rem, warp_tot, s_pref, s_rem);
        __syncthreads();
    }
}

// Single-pass ascending-index compaction across [b_lo, b_hi) on 256 threads given (thresh, eq_take).
// key_fn(idx, valid_item, item_val) may update valid_item and item_val (initialized to idx) while computing the key,
// so callers that remap idx (e.g. active-block indirection) compute it once and receive item_val in emit_fn.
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
        int item_val = idx;
        const uint32_t key = valid_item ? key_fn(idx, valid_item, item_val) : 0u;
        const int is_gt = (valid_item && key > thresh) ? 1 : 0;
        const int is_eq = (valid_item && key == thresh) ? 1 : 0;
        uint32_t eq_off = 0u;
        const uint32_t blk_eq = block_excl_scan_256_bit(is_eq, warp_tot, eq_off);
        const int take = (is_gt || (is_eq && (eq_seen + eq_off < eq_take))) ? 1 : 0;
        uint32_t out_off = 0u;
        const uint32_t blk_take = block_excl_scan_256_bit(take, warp_tot, out_off);
        if (take) emit_fn(out_written + out_off, item_val);
        eq_seen += blk_eq;
        out_written += blk_take;
    }
}

#endif
}  // namespace tqllm_cuda::common
