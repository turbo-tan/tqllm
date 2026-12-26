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
