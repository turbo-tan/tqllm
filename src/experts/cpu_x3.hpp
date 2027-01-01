#pragma once
// CPU exact matvec / matmul for X3 (EXL3 mul1 trellis) expert projections stored in the engine's
// uniform body layout: [trellis: (rows/16)*(cols/16)*(8*KH)*2 B][suh: cols*2 B][svh: rows*2 B].
// Matches src/formats/weight/x3/codec_mul1.cuh + reconstruct.cuh (W = diag(suh)*H128*W_hat*H128*diag(svh))
// for all mul1 bit widths KH in [2..12] and 16 (1.0..6.0 and 8.0 bpw), with exact FP32 accumulation (no extra activation
// quantization). Single-threaded per 128-row output block: callers parallelize across (expert, blk128).
#include "x3_record.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm { namespace cpu {

struct X3BodyView {
    const uint16_t * trellis = nullptr;
    const uint16_t * suh = nullptr;
    const uint16_t * svh = nullptr;
    int rows = 0;
    int cols = 0;
    int kh = 0;  // 2..12 (words per 16x16 tile = 8 * kh)
};

struct X3PackedInput {
    int cols = 0;
    int m = 0;
    std::vector<float> xpack;  // [m][cols/16][4][8]: H128(x * suh) permuted for lane-pair FMA
    std::vector<float> xbias;  // [m]: (1024 * k_inv + k_bias) * sum_k(xh[t, k])
};

// Returns KH (2..12, 16) if (rows, cols, body_bytes) is a valid uniform X3 mul1 body, else 0.
inline int x3_body_kh(int rows, int cols, size_t body_bytes) {
    if (rows <= 0 || cols <= 0 || (rows & 127) != 0 || (cols & 127) != 0) return 0;
    const size_t scale_bytes = (size_t(rows) + size_t(cols)) * 2u;
    if (body_bytes <= scale_bytes) return 0;
    const size_t tb = body_bytes - scale_bytes;
    const size_t tile_unit = size_t(rows / 16) * size_t(cols / 16) * 16u;  // bytes per KH=1 across all tiles
    if (tile_unit == 0 || (tb % tile_unit) != 0) return 0;
    const size_t kh = tb / tile_unit;
    return x3_mul1_words_ok(kh * 8u) ? int(kh) : 0;
}

// True for the byte count of a uniform body or of a padded slot (x3_record.hpp), whose width each expert's record names.
inline bool x3_slot_size_ok(int rows, int cols, size_t bytes) {
    return x3_body_kh(rows, cols, bytes) > 0 || x3_padded_slot_words(rows, cols, bytes) > 0;
}

// Parses a uniform X3 expert slot body, or a filled padded slot, into trellis / suh / svh pointers.
bool x3_body_parse(const void * body, size_t body_bytes, int rows, int cols, X3BodyView & out);

// Applies x * suh -> H128 and packs `m` activation rows (`x_ptrs[0..m-1]`, each length `cols`).
void x3_pack_inputs(const float * const * x_ptrs, int m, const uint16_t * suh, int cols, X3PackedInput & out);

// Applies H128(x * suh) to a single 128-element input block for one token, writing 128 floats to `xh128`
// and returning sum(xh128) for xbias accumulation. Thread-safe, zero heap allocation.
float x3_pack_block128(const float * x128, const uint16_t * suh128, float * xh128);

// Contiguous K-sliced matmul streaming over trellis[kt0..kt1-1][nt_lo..nt_hi-1] in linear memory order
// (nt_hi < 0 defaults to rows / 16). `xh_slice[t]` points to `(kt1 - kt0) * 16` Hadamard-transformed floats
// for token `t` (`0 <= t < m`). Writes (or accumulates when `accumulate` is true) unscaled natural-order
// partial sums `[(nt_hi - nt_lo) * 16]` to `acc_ptrs[t]`. Set `stream_once = false` when the caller reuses
// the same `[kt0, kt1)` weight tiles across multiple token chunks in L2 cache (prefetches with T0 instead of NTA).
void x3_matmul_kslice(const X3BodyView & w, const float * const * xh_slice, int m,
                      int kt0, int kt1, float * const * acc_ptrs, bool accumulate = false,
                      int nt_lo = 0, int nt_hi = -1, bool stream_once = true);

// Reduces `n_slices` partial K-slice buffers for 128-row output band `blk128`, applies mul1 scale/bias,
// H128, and `svh`, writing 128 floats into `y_blk`. `acc_blk` (< 0 defaults to `blk128`) selects the
// 128-float band offset inside each `slice_accs[s]` buffer (for N-sliced accumulators starting at `blk0`).
void x3_finalize_band(const X3BodyView & w, int blk128, const float * const * slice_accs, int n_slices,
                      float xsum_total, float * y_blk, int acc_blk = -1);

// Computes one 128-row output block `blk128` (rows [blk128*128, (blk128+1)*128)) for `xp.m` tokens.
// Each `y_blk_ptrs[j]` points to 128 floats for token `j`'s output block (applies H128 + svh).
void x3_matmul_block(const X3BodyView & w, const X3PackedInput & xp, int blk128, float * const * y_blk_ptrs);

// Portable scalar reference for one 128-row output block (also used on CPUs without AVX2+FMA).
void x3_matmul_block_scalar(const X3BodyView & w, const X3PackedInput & xp, int blk128, float * const * y_blk_ptrs);

// Reconstructs a uniform X3 mul1 body into row-major FP32 [rows, cols] (exact against x3_matmul_block_scalar).
void x3_dequant_f32(const X3BodyView & w, float * out_row_major);

// Decodes a concatenated X3Record stream (GGML_X3 tensor payload) into row-major FP32 [rows, cols].
void x3_dequant_records_f32(const void * raw, size_t raw_bytes, float * dst, int64_t rows, int64_t cols,
                            const std::string & name);

}}  // namespace tqllm::cpu
