#pragma once
// Quantized-weight kernels: TQ3_4S (TurboQuant 3-bit, four E3M5 scales per 32) and Q6_K, GGUF block layouts.
// Matvecs take N activation columns (N = 1..8) and read every weight byte once for all N.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <memory>

namespace tqllm_cuda {
void k_expert_gemm(int fmt, const uint8_t *, const void *, const __half *, __nv_bfloat16 *,
                   int rows, int cols, const int * counts, const int * groups,
                   int capacity, int experts, int topk, bool per_expert_input, cudaStream_t);
// INT8-activation grouped GEMM (prefill): xq int8 [rows][cols], xs float [rows][cols/32], xsum int16 [rows][cols/32][2]
void k_expert_gemm_i8(int fmt, const uint8_t *, const void *, const int8_t * xq, const float * xs, const int16_t * xsum,
                      __nv_bfloat16 *, int rows, int cols, const int * counts, const int * groups,
                      int capacity, int experts, int topk, bool per_expert_input, cudaStream_t, int mode = 1);  // mode 1: per-32 scales, 2: per token
// Activation quantiser (mode 1: per-32-block scales, 2: per-token); rows_of null: rows 0..nrows-1; else the grouped lists [slots][cap] with counts
void k_quant_act_rows(const __half * x, const int * rows_of, const int * counts, int cap, int slots, int nrows, int k,
                      int8_t * q, float * s, int16_t * qsum, cudaStream_t, int mode = 1);
bool u4h_family_gemm_i8_f32(int fmt, const uint8_t *, const void *, const int8_t * xq, const float * xs, const int16_t * xsum,
                            float * y, int rows, int k, int ncols, cudaStream_t, int ldy, int mode);
void k_expert_gemm_gateup(int fmt, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu, const __half * x,
                          __half * yh, int rows, int cols, const int * counts, const int * groups,
                          int capacity, int experts, int topk, cudaStream_t);
// Stacked K4/K5/K6 experts selected entirely on device; output [n * topk][rows].
// Dedup grouped matvec: per unique expert kDedupStride ints = slot, columns (<= kDedupCols), input rows, output rows.
constexpr int kDedupCols = 8, kDedupStride = 2 + 2 * kDedupCols;
// most groups per dedup launch grid; a block walks the groups past it (empty padding groups then cost no blocks)
constexpr int kDedupGridGroups = 128;
// u4h family members with a dedup kernel (k_expert_matvec_dedup / _dedup2)
inline bool k_expert_dedup_fmt(int fmt) {
    return fmt == 0 || fmt == 1 || fmt == 2 || (fmt >= 4 && fmt <= 19);
}
void k_expert_matvec_dedup(int fmt, const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                           int rows, int cols, const int * dmap, int groups, cudaStream_t stream);
// row tiles per CTA of the dedup launches for one u4h format (same bits for every value): paired gate / up 1 or 2,
// single 1, 2 or 4; 0 keeps the default (paired 1, single 2)
void set_dedup_mt(int fmt, int paired_mt, int single_mt);
// row tiles per CTA (and optional T=1 vector-dot kernel) for k_expert_matvec / k_expert_matvec2 (1 or 2; 0 keeps default 1). Opt-in per engine.
void set_expert_mt(int fmt, int mt);
int get_expert_mt(int fmt);
void acquire_expert_mt(int fmt, int mt);
void release_expert_mt(int fmt, int mt) noexcept;
// Layer-major prefill experts (src/experts/mmq_experts.cu): llama.cpp's MMQ on our expert banks. gate / act on the up
// projection fuse the SwiGLU into its epilogue (act = half silu(gate) * up, nothing stored in y). Activations quantised to q8_1 tiles once per
// input row (mmq_quantize_act: rows 0..rows-1; _rows: a pass's groups only); the GEMM reads slot z's columns
// groups[z cap + j] (j < counts[z]), input row groups[] / div, writes y[groups[] * rows + r] (bf16).
// MMQ q8_1 activation scale/sum layout for u4h format `fmt` (matches mmq_get_q8_1_ds_layout):
//   0 = D4   (one FP32 scale per 32 weights: Q3_K, Q6_K, Q8_0, IQ2_*, IQ3_*, IQ4_*)
//   1 = DS4  (FP16 scale + sum per 32 weights: Q4_K, Q5_K, IQ1_S)
//   2 = D2S6 (FP16 scale per 64 weights + 6x FP16 sums per 16 weights: Q2_K)
inline int mmq_act_layout(int fmt) {
    if (fmt == 12) return 2;
    if (fmt == 1 || fmt == 6 || fmt == 11) return 1;
    return 0;
}
size_t mmq_act_bytes(int rows, int k);
void mmq_quantize_act(const __half * x, int rows, int k, void * yq, cudaStream_t, int layout = 0);
void mmq_quantize_act_rows(const __half * x, int rows, int k, const int * rows_of, const int * counts, int cap, int slots, void * yq, cudaStream_t, int layout = 0);
int mmq_max_tiles(int cap, int slots);
// Makes `tiles` (any buffer type with a count) large enough for a pass of `slots` lists of up to `cap` rows. It replaces the
// buffer when it grows, so no queued work may still read the old one.
template <class Buf> void fit_tile_list(std::unique_ptr<Buf> & tiles, int cap, int slots) {
    const size_t need = size_t(std::max(1, mmq_max_tiles(cap, slots)));
    if (tiles && tiles->count >= need) return;
    tiles.reset(); tiles = std::make_unique<Buf>(need);
}
inline int mmq_device_tiles_bound(int total_assigns, int slots, int jb) {
    return (jb > 0 && slots > 0 && total_assigns > 0) ? (total_assigns + slots * (jb - 1)) / jb : 0;
}
void mmq_build_resident_pass(const int * routed, int total_assigns, const int * slot_of, int experts,
                             int cap, int * counts, int * groups, cudaStream_t);
void mmq_build_staged_passes(const int * routed, int total_assigns, int tail_start, int experts,
                             int stage_k, int cap, int * idx_out, int * cnt_out, int * tail_out, cudaStream_t);
void mmq_build_tiles_device(const int * counts, int slots, int jb, int2 * tiles, int tiles_bound, cudaStream_t);
size_t mmq_warm();  // load the MMQ kernels now; returns the device bytes it cost
bool mmq_supports(int fmt, int k);
bool mmq_expert_gemm(int fmt, const uint8_t * codes, const void * rec, bool tiled, int rows, int k, const int * counts,
                     const int * counts_host, const int * groups, int cap, int slots, int div, const void * yq, int ny,
                     __nv_bfloat16 * y, int2 * tiles, int tiles_cap, cudaStream_t,
                     const __nv_bfloat16 * gate = nullptr, __half * act = nullptr, int total_assigns = 0,
                     float swiglu_clamp = 0.f);
bool mmq_expert_gemm_pair(int fmt, const uint8_t * gate_codes, const void * gate_rec,
                          const uint8_t * up_codes, const void * up_rec, bool tiled, int rows, int k,
                          const int * counts, const int * counts_host, const int * groups, int cap, int slots,
                          int div, const void * yq, int ny, __half * act, int2 * tiles, int tiles_cap,
                          cudaStream_t, int total_assigns = 0, float swiglu_clamp = 0.f);
// TQFN_TILED: grouped expert kernels read lane-contiguous tiles (16 rows x 4 blocks); tile_expert_rows writes them.
void set_tiled_experts(bool on);
bool is_tiled_experts();
void acquire_tiled_experts(bool on);
void release_tiled_experts(bool on) noexcept;
// dense K6 / K5 matrices stored as 16-row x 4-block tiles (quant_u4h.inc dense_tiled_bpb): code bytes per 32 weights or 0
int dense_tiled_block_bytes(int fmt);
void u4h_dense_tile(void * w, int fmt, int rows, int k, cudaStream_t);  // in place; rows % 16 == 0, (k / 32) % 4 == 0
void k5_dense_tile_device(void * w, int rows, int k, cudaStream_t);
void u4h_dense_tiled_matvec_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k, int ncols,
                                cudaStream_t, int ldy = 0);
void u4h_dense_tiled_matvec_bf16(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                                 int ncols, cudaStream_t, int ldy = 0, int mt = -1);
void u4h_dense_tiled_tune(int fmt, const uint8_t * w, const void * aux, int rows, int k, cudaStream_t);
bool u4h_dense_tiled_gemm_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k, int ncols,
                              cudaStream_t, int ldy);
void u4h_dense_tiled_gemm(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                          cudaStream_t, int ldy);
void u4h_dense_tiled_dequant_h(int fmt, const uint8_t * w, const void * aux, __half * out, int rows, int k, cudaStream_t);
bool u4h_dense_tiled_dequant_i8(int fmt, const uint8_t * w, const void * aux, int8_t * w8, float * row_scale,
                                int rows, int k, cudaStream_t);
bool u4h_pair_matvec_f32(int fmt, bool dt, const uint8_t * wa, const void * auxa, int rows_a, float * ya,
                         const uint8_t * wb, const void * auxb, int rows_b, float * yb,
                         const __half * xh, int k, int ncols, cudaStream_t);
// Grouped NVF4T matvec across 4 disjoint slices of input `xh` ([ncols][ldx], group g at +g*x_stride) into
// `y` ([ncols][ldy], group g at +g*y_stride) in one launch (supports ncols <= 32).
bool u4h_group4_nvf4t_f32(const uint8_t * const * w, const void * const * aux, int rows, int k, int ncols,
                          const __half * xh, int ldx, int x_stride, float * y, int ldy, int y_stride, cudaStream_t);
int tiled_block_bytes(int fmt);  // code bytes per 32 weights of a tileable u4h format, else 0
void tile_expert_rows(const char * src, char * dst, int rows, int k, int bpb);
// after a caught allocation failure: the pending error of this thread, so that the next check does not report it
inline void clear_device_error() { (void) cudaGetLastError(); }
// the same layout in place on the device for `count` experts stored back to back (rows x k each, data only)
void tile_expert_rows_device(char * p, int count, int rows, int k, int bpb, cudaStream_t s);
// paired dedup launches switch to the prefetching variant from this many groups (per u4h format; both variants give the same
// bits). calibrate_dedup_pf times both on a real bank (slots experts, rows x cols each) and sets the threshold it returns
// (INT32_MAX: the prefetching variant never won); set_dedup_pf_min sets it directly (tests)
int calibrate_dedup_pf(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, int rows, int cols,
                       int slots, cudaStream_t stream);
void set_dedup_pf_min(int fmt, int groups);
// IQ3_XXS / IQ2_S dedup launches take the decode kernel of quant_u4h_dedup.inc (same bits); calibrate_dedup_pf keeps it only
// where it is faster; set_dedup_fast switches it (tests)
void set_dedup_fast(int fmt, bool on);
bool dedup_fast_enabled(int fmt);
int dedup_pf_threshold(int fmt);
void k_expert_matvec_dedup2(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
                            __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, cudaStream_t stream);
void k_expert_matvec_dedup2_swiglu(int fmt, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu, const __half * x,
                                   __half * ax, int rows, int cols, const int * dmap, int groups, cudaStream_t stream);
bool k_has_expert_matvec2_swiglu(int fmt);
void k_expert_matvec2_swiglu(int fmt, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu, const __half * x,
                             __half * ax, int rows, int cols, const int * ids, int n, int topk, cudaStream_t stream);
void k_expert_matvec(int fmt, const uint8_t *, const void *, const __half *, __nv_bfloat16 *,
                     int rows, int cols, const int * ids, int n, int topk, bool per_expert_input, cudaStream_t);
void calibrate_expert_matvec(int fmt, const uint8_t * w, const void * aux, int rows, int cols, int slots, int topk, cudaStream_t);
// gate + up of the same format in one launch (grid.z selects the matrix); per row the k_expert_matvec kernel
void k_expert_matvec2(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
                      __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * ids, int n, int topk, cudaStream_t);


constexpr int TQ3_BLOCK = 32;          // weights per TQ3_4S block
constexpr int TQ3_BLOCK_BYTES = 16;    // 4 scale bytes + 12 bytes of 3-bit indices
constexpr int Q6K_BLOCK = 256;
constexpr int Q6K_BLOCK_BYTES = 210;
constexpr int QMAX_COLS = 8;

// xr[n][k] = RHT_forward(x[n][k]) per 32-element block (sign flip, Walsh-Hadamard, 1/sqrt(32)); x: [n][k] BF16.
// TQ3_4S stores weights in the rotated basis, so dot(x, dequant(w)) = dot(xr, codes * scale).
void tq3_rotate(const __nv_bfloat16 * x, float * xr, int k, int ncols, cudaStream_t);
// F32 HC projections retain the residual precision. Weights use the original GGUF layout, not PRMT repacking.
void tq3_rotate_f32(const float * x, float * xr, int k, int ncols, cudaStream_t);
void tq3_matvec_f32_raw(const void * w, const float * xr, float * y, int rows, int k, int ncols, cudaStream_t);
// PRMT layout with the same exact centroids and F32 arithmetic as the raw path.
void tq3_matvec_f32_repacked(const void * w, const float * xr, float * y, int rows, int k, int ncols, cudaStream_t);
// y[n][r] = sum_k W[r][k] x[n][k]; W: TQ3_4S [rows][k/32 blocks]; xr from tq3_rotate. y BF16.
void tq3_matvec(const void * w, const float * xr, __nv_bfloat16 * y, int rows, int k, int ncols, cudaStream_t);
// y[k] = dequant(W[row]) as BF16 (embedding lookup from a TQ3_4S table).
void tq3_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t);
// y[k] = dequant(W[row]) as BF16 (embedding lookup from a Q6_K table).
void q6k_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t);
void iq3s_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t);
void iq4xs_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t);
// Q6_K: y[n][r] = sum_k W[r][k] x[n][k]; x FP32 [n][k]; y FP32 (used for the LM head -> logits).
void q6k_matvec(const void * w, const float * x, float * y, int rows, int k, int ncols, cudaStream_t);
// ---- int8 fast path (single column) ----
// Repack TQ3_4S blocks in place into the PRMT layout used by tq3_matvec_i8 (same 16 bytes per block).
void tq3_repack(void * w, int64_t nblocks, cudaStream_t);
// xq[k] int8 + xs[k/32] FP32 scale = int8 quantisation (per 32 block, max-abs) of RHT_forward(x); x BF16 [k].
void tq3_rotate_i8(const __nv_bfloat16 * x, int8_t * xq, float * xs, int k, cudaStream_t);
// y[r] = sum_k W[r][k] x[k] with W repacked (tq3_repack) and x from tq3_rotate_i8. y BF16.
void tq3_matvec_i8(const void * w, const int8_t * xq, const float * xs, __nv_bfloat16 * y, int rows, int k,
                   cudaStream_t);
// Fused residual + RMSNorm prologue for the quantized path. Partial sums of squares are kept per 256 elements
// (k / 256 floats), so the norm is a grid-wide kernel instead of a single-block reduction.
// x += y (BF16), partial[i] = sum over x[256 i .. 256 i + 255] of x^2 (after rounding).
void add_sumsq(__nv_bfloat16 * x, const __nv_bfloat16 * y, float * partial, int k, cudaStream_t);
// partial[i] = sum of x^2 over each 256 chunk (used after the embedding lookup).
void sumsq(const __nv_bfloat16 * x, float * partial, int k, cudaStream_t);
// xq/xs = tq3_rotate_i8(bf16(x * rsqrt(sum(partial)/k + eps) * w)); w FP32 (1 + weight baked in).
void norm_rotate_i8(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, int8_t * xq,
                    float * xs, int k, cudaStream_t);
// Two-stage argmax over n FP32 values (ties -> lowest index). scratch: 2 * 1024 words.
void argmax_big(const float * x, int n, uint32_t * out, void * scratch, cudaStream_t);
// ---- multi-column (verify) path: FP16 tensor cores ----
// xh[n][k] = RHT_forward(x[n][k]) as FP16, n = 0..ncols-1 (x BF16).
void tq3_rotate_h(const __nv_bfloat16 * x, __half * xh, int k, int ncols, cudaStream_t);
// xh[n] = RHT_forward(bf16(x[n] * rsqrt(sum(partial[n]) / k + eps) * w)) as FP16; partial: [ncols][k / 256].
void norm_rotate_h(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, __half * xh, int k,
                   int ncols, cudaStream_t);
// y[n][r] = sum_k W[r][k] x[n][k], W repacked TQ3_4S, xh from tq3_rotate_h / norm_rotate_h, ncols 1..12. y BF16.
void tq3_matvec_h(const void * w, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols, cudaStream_t);
// Test hook: <= 8 columns through one kernel variant (0 default, 1 / 2 prefetching with 1 / 2 row tiles, 4 row-tiled x4).
void tq3_matvec_h_variant(const void * w, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols, int variant,
                          cudaStream_t);
// Time the bit-identical <= 8-column variants for this matrix shape once and use the fastest.
void tq3_tune(const void * w, int rows, int k, cudaStream_t);
// Prefill GEMM: same as tq3_matvec_h for any number of columns (weights read once per 64 columns).
void tq3_gemm_h(const void * w, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols, cudaStream_t);
// Stacked TQ3_4S experts; input is already in Tq3Rot32 basis. Assignment maps stay on device.
void tq3_expert_matvec(const void *, const __half *, __nv_bfloat16 *, int rows, int k,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t);
void tq3_expert_gemm(const void *, const __half *, __nv_bfloat16 *, int rows, int k,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t);
// TQ3_4S (repacked) -> FP16 [rows][k] (rotated basis, true scale); large prefill chunks run these through cuBLAS.
void tq3_dequant_h(const void * w, __half * out, int rows, int k, cudaStream_t);
// W4A16 models (u4h weights, un-rotated activations): norm_rotate_h without the rotation; u4h -> FP16 [rows][k];
// Q8_0 embedding rows (dtok on device) -> BF16.
void norm_h(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, __half * xh, int k, int ncols,
            cudaStream_t);
void u4h_dequant_h(const uint8_t * w4, const __half2 * sm, __half * out, int rows, int k, cudaStream_t);
// iq3x: native IQ3_XXS (12 B per 32 weights: 8 grid-index bytes + scale/sign word; 4 B per 256: d)
void iq3x_matvec_bf16(const uint8_t * w3, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                      int ncols, cudaStream_t, int ldy = 0);  // ldy: output column stride (0 = rows)
void iq3x_matvec(const uint8_t * w3, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                 cudaStream_t);
void iq3x_tune(const uint8_t * w3, const uint8_t * rec, int rows, int k, cudaStream_t);
void iq3x_dequant_h(const uint8_t * w3, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t);
// iq3: native IQ3_S (12 B per 32 weights: 8 grid-index bytes + 4 sign bytes; 16 B per 256: d, qh[8], scales[4])
void iq3_matvec_bf16(const uint8_t * w3, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t, int ldy = 0);  // ldy: output column stride (0 = rows)
void iq3_matvec(const uint8_t * w3, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t);
void iq3_tune(const uint8_t * w3, const uint8_t * rec, int rows, int k, cudaStream_t);
void iq3_dequant_h(const uint8_t * w3, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t);
// k3: native Q3_K (3-bit planes, 12 B per 32 weights + 20 B per 256: 16 int8 scales + FP16 d)
void k3_matvec_bf16(const uint8_t * w3, const uint8_t * kr, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t, int ldy = 0);  // ldy: output column stride (0 = rows)
void k3_matvec(const uint8_t * w3, const uint8_t * kr, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t);
void k3_tune(const uint8_t * w3, const uint8_t * kr, int rows, int k, cudaStream_t);
void k3_dequant_h(const uint8_t * w3, const uint8_t * kr, __half * out, int rows, int k, cudaStream_t);
// k4: native Q4_K (u4h codes + the 16-byte Q4_K superblock header per 256 weights per row)
void k4_matvec_bf16(const uint8_t * w4, const uint8_t * kh, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t, int ldy = 0);  // ldy: output column stride (0 = rows)
void k4_matvec(const uint8_t * w4, const uint8_t * kh, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t);
void k4_tune(const uint8_t * w4, const uint8_t * kh, int rows, int k, cudaStream_t);
void k4_dequant_h(const uint8_t * w4, const uint8_t * kh, __half * out, int rows, int k, cudaStream_t);
// k5 (native Q5_K): per 32 weights 16 nibble bytes in k4 order + one word of high code bits (bit 16 h + e of 16-group h),
// per row and 256 weights the Q5_K header (d, dmin, 12 scale / min bytes)
void k5_matvec_bf16(const uint8_t * w5, const uint8_t * kh, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t, int ldy = 0);
void k5_matvec(const uint8_t * w5, const uint8_t * kh, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t);
void k5_tune(const uint8_t * w5, const uint8_t * kh, int rows, int k, cudaStream_t);
void k5_dequant_h(const uint8_t * w5, const uint8_t * kh, __half * out, int rows, int k, cudaStream_t);
void u5h_dequant_h(const uint8_t * w5, const void * aux, __half * out, int rows, int k, cudaStream_t);
void u5s_dequant_h(const uint8_t * w5, const void * aux, __half * out, int rows, int k, cudaStream_t);
// k6 (native Q6_K): per 32 weights 16 nibble bytes in k4 order + 2 words of 2-bit highs (code 4u + j of 16-group h at bits
// 2 (4u + j) of word h); per row and 256 weights the k3 record (16 int8 scales, FP16 d); value d * scale * (code - 32)
void k6_matvec_bf16(const uint8_t * w6, const uint8_t * kr, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                    int ncols, cudaStream_t, int ldy = 0);
void k6_matvec(const uint8_t * w6, const uint8_t * kr, const __half * xh, float * y, int rows, int k, int ncols,
               cudaStream_t);
void k6_tune(const uint8_t * w6, const uint8_t * kr, int rows, int k, cudaStream_t);
void k6_dequant_h(const uint8_t * w6, const uint8_t * kr, __half * out, int rows, int k, cudaStream_t);
// Prefill GEMM on any u4h-family format (fmt: 0 u4h, 1 k4, 2 k3, 4 iq3, 5 iq3x, 6 k5, 7 k6, 8-12 UD types, 13 iq4n,
// 14 iq4l, 15 i8h) straight from
// the quantised weights: y[n][ldy] (bf16) for n = ncols columns of xh [n][k]; the weights are read once per 64 columns.
void u4h_family_matvec_bf16(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows,
                            int k, int ncols, cudaStream_t, int ldy = 0, int mt = -1);
void u4h_family_matvec_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k,
                           int ncols, cudaStream_t);
void u4h_family_tune(int fmt, const uint8_t * w, const void * aux, int rows, int k, cudaStream_t);  // row tiling per shape
void u4h_family_gemm(int fmt, const uint8_t * w, const void * aux, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t, int ldy = 0);
bool u4h_family_gemm_f32(int fmt, const uint8_t * w, const void * aux, const __half * xh, float * y, int rows, int k,
                         int ncols, cudaStream_t s, int ldy);
// UD low-bit types on the u4h kernel, fmt 8 IQ2_XXS, 9 IQ2_XS, 10 IQ2_S, 11 IQ1_S, 12 Q2_K: per 32 weights the GGUF
// block's code bytes (8; IQ1_S 4), per row and 256 weights a record of its scalars (IQ2_XXS 4 B: d; IQ2_XS 12: d, pad,
// scales[8]; IQ2_S 20: d, qh[8], scales[8]; IQ1_S 20: d, qh[8] x uint16; Q2_K 20: scales[16], d, dmin)
void udq_matvec_bf16(int fmt, const uint8_t * w, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t, int ldy = 0);
void udq_matvec(int fmt, const uint8_t * w, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t);
void udq_tune(int fmt, const uint8_t * w, const uint8_t * rec, int rows, int k, cudaStream_t);
void udq_dequant_h(int fmt, const uint8_t * w, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t);
void i8h_dequant_h(const int8_t * w8, const __half * sc, __half * out, int rows, int k, cudaStream_t);
void q8e_dequant_h(const int8_t * w8, const __half * sc, __half * out, int rows, int k, cudaStream_t);
// y[n][rows] = W x[n] for BF16 W [rows][k] (k % 256 == 0), FP32 accumulation in a fixed order: each column is
// bit-identical for any ncols (small matrices where a cuBLAS GEMM would change algorithm with the column count).
void bf16_matvec_cols(const __nv_bfloat16 * w, const __nv_bfloat16 * x, __nv_bfloat16 * y, int rows, int k, int ncols,
                      cudaStream_t, int ldy = 0);  // ldy: output row stride (0 = rows)
// W4S: symmetric 4-bit in the u4h code layout, FP16 scale per 128 weights (sc [rows][k / 128]), w = (q - 8) s.
void w4s_matvec_bf16(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t);
void w4s_matvec(const uint8_t * w4, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t);
void w4s_dequant_h(const uint8_t * w4, const __half * sc, __half * out, int rows, int k, cudaStream_t);
// TQ4: rotated 4-bit (codes natural nibble order [rows][k / 2], FP16 scale per 128 [rows][k / 128]); inputs
// rotated per 128 by tq4_rotate_h / tq4_norm_rotate_h (Turbo4 s1 signs, Hadamard / sqrt(128)).
// int8 tensor-core prototype (per-128 int8 activations; not byte-identical to tq4_matvec_bf16)
// IQ4N: IQ4_XS in natural nibble order on the 16-row split-K kernel (<= 16 columns), pf = prefetch mode 0 / 1 / 2
void iq4n_matvec_bf16(const uint8_t * w, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                      int ncols, int pf, cudaStream_t, int ldy = 0);
void iq4n_matvec(const uint8_t * w, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols, int pf,
                 cudaStream_t);
// IQ4L: IQ4_NL in natural nibble order + FP16 scale per 32 weights, on the 16-row split-K kernel (<= 16 columns)
void iq4l_matvec(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, int pf,
                 cudaStream_t);
void iq4l_dequant_h(const uint8_t * w, const __half * sc, __half * out, int rows, int k, cudaStream_t);
// IQ3 (IQ3_S) on the 16-row split-K kernel (<= 16 columns)
void iq3_matvec_split_bf16(const uint8_t * w, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                           int ncols, int pf, cudaStream_t, int ldy = 0);
void iq3_matvec_split(const uint8_t * w, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                      int pf, cudaStream_t);
void iq4n_dequant_h(const uint8_t * w, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t);
// int8 prefill: IQ4N straight to int8 [rows][k] + row scales amax/127 (= iq4n_dequant_h, then int8_quant_rows);
// cm (k floats, optional): columns multiplied by cm before quantising
void iq4n_dequant_i8(const uint8_t * w, const uint8_t * rec, int8_t * out, float * scale, int rows, int k, cudaStream_t,
                     const float * cm = nullptr);
void tq4_matvec_i8_bf16(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                        cudaStream_t, int mt = 2);
void tq4_matvec_bf16(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t);
void tq4_matvec(const uint8_t * w4, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, cudaStream_t);
void tq4_dequant_h(const uint8_t * w4, const __half * sc, __half * out, int rows, int k, cudaStream_t);
// TQ3: same rotation / MMA path as TQ4, 3-bit codes as uint32 planes (lo0, lo1, hi) per 32 weights of a row
void tq4b3_matvec_bf16_ld(const uint8_t * w3, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                        int ncols, int ldy, cudaStream_t);
void tq4b3_matvec(const uint8_t * w3, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, cudaStream_t);
void tq4b3_matvec_variant(const uint8_t * w3, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                          int ncols, int v, cudaStream_t);
void tq4b3_dequant_h(const uint8_t * w3, const __half * sc, __half * out, int rows, int k, cudaStream_t);
// prefill GEMM on TQ4 / TQ3 weights (no FP16 copy of the matrix): y[c][r] (row stride ldy) = W xh[c], c < n; k % 128 == 0
void tq4_gemm_h(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                cudaStream_t);
void tq4b3_gemm_h(const uint8_t * w3, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                  cudaStream_t);
// TQ4 matvec variants (row tiles / prefetch, bit-identical per column) and the per-shape pick made at load
void tq4_matvec_variant(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                        int ncols, int variant, cudaStream_t);
// y rows ldy apart ([ncols][ldy]; the first `rows` of each written): matvec straight into a wider row layout
void tq4_matvec_bf16_ld(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                        int ncols, int ldy, cudaStream_t);
// TQV-12 (GGUF 302 + tqllm.tqv.codebook = tqv12-v1, engine id 305; src/formats/weight/tqv.cu): codes [rows][k / 32] x
// 16 B (8 x 12-bit codebook index + 32 permuted sign bits), FP16 scales [rows][k / 128]; x in the TQ4 rotated basis.
// 1..16 columns; y rows ldy apart. Same numbers for every variant and column count.
void tqv12_matvec_bf16(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                       int ldy, cudaStream_t);
void tqv12_matvec(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, cudaStream_t);
// variant 0: the per-shape pick; 1..8: forced (variant - 1 = mt2 * 4 + pf * 2 + persistent grid), tests / benches
void tqv12_matvec_variant(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                          int variant, cudaStream_t);
void tqv12_dequant_h(const uint8_t * w, const __half * sc, __half * out, int rows, int k, cudaStream_t);
// prefill GEMM on the codes (no FP16 copy): y[c][r] (row stride ldy) = W xh[c], c < n (tq4_gemm_h's kernel, TQV decode)
void tqv12_gemm_h(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                  cudaStream_t);
// int8 prefill: straight to int8 [rows][k] + row scales amax/127 (= tqv12_dequant_h, then int8_quant_rows)
void tqv12_dequant_i8(const uint8_t * w, const __half * sc, int8_t * out, float * scale, int rows, int k, cudaStream_t,
                      const float * cm = nullptr);
// TQT (GGUF 306 + tqllm.tqt.code = tqt-c2-v1; src/formats/weight/tqt.cu): codes [rows][k / 32] x 16 B (16 bytes of the
// block's trellis stream), FP16 scales [rows][k / 128]; x in the TQ4 rotated basis. 1..16 columns; y rows ldy apart.
// Same numbers for every variant and column count.
void tqt_matvec_bf16(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                     int ldy, cudaStream_t);
void tqt_matvec(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, cudaStream_t);
// variant 0: the per-shape pick; 1..8: forced (variant - 1 = mt2 * 4 + pf * 2 + persistent grid), tests / benches
void tqt_matvec_variant(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                        int variant, cudaStream_t);
void tqt_dequant_h(const uint8_t * w, const __half * sc, __half * out, int rows, int k, cudaStream_t);
// prefill GEMM on the codes (no FP16 copy): y[c][r] (row stride ldy) = W xh[c], c < n (tq4_gemm_h's kernel, TQT decode)
void tqt_gemm_h(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                cudaStream_t);
// int8 prefill: straight to int8 [rows][k] + row scales amax/127 (= tqt_dequant_h, then int8_quant_rows)
void tqt_dequant_i8(const uint8_t * w, const __half * sc, int8_t * out, float * scale, int rows, int k, cudaStream_t,
                    const float * cm = nullptr);
// NVFP4 (modelopt, Qwen3.8-Flash-Next experts): codes [rows][k / 2] (E2M1, low nibble = even column), E4M3 scale per
// 16 [rows][k / 16], FP32 global scale. x: [ncols][k] BF16 -> y: [ncols][rows] FP32. Reference kernel (not tuned).
// NVF4 (q4.cpp layout) rows [row0, row0 + nrows) -> FP16 [nrows][k]
void nvf4_dequant_h(const uint8_t * w, const void * aux, __half * out, int row0, int nrows, int k, cudaStream_t, bool tiled = false);
void nvf4_quantize_h(const __half * w, int rows, int k, uint8_t * codes, void * aux, cudaStream_t);
void nvfp4_matvec(const uint8_t * w, const uint8_t * sc, float gscale, const __nv_bfloat16 * x, float * y, int rows,
                  int k, int ncols, cudaStream_t);
void tq4_rotate_h(const __nv_bfloat16 * x, __half * xh, int k, int ncols, cudaStream_t);
// Fused op + TQ4 rotation (identical to the op followed by tq4_rotate_h): swiglu of gu [n][2F]; attention sigmoid gate.
void tq4_swiglu_rot_h(const __nv_bfloat16 * gu, int n, int F, __half * xh, cudaStream_t);
void tq4_swiglu_rot_from_h(const __half * gu, int n, int F, __half * xh, cudaStream_t);  // gu: FP16 (prefill GEMM)
void tq4_sigmoid_gate_rot_h(__nv_bfloat16 * o, const __nv_bfloat16 * qg0, int ts, int n, int heads, int dim, __half * xh,
                            cudaStream_t);
void tq4_norm_rotate_h(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, __half * xh, int k,
                       int ncols, cudaStream_t);
void embed_multi_tq3(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_q6k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_iq3s(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_q8_0(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_iq4xs(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_bf16(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);  // rows as stored (exl3 folders)
void embed_multi_q4k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_q3k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_q5k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_fq4(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void embed_multi_nvfp4g(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t);
void f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t);
void h_to_bf16(const __half * x, __nv_bfloat16 * y, int64_t n, cudaStream_t);
// Per-column two-stage argmax: out[n] = argmax(x[n][0..len)).
void argmax_cols(const float * x, int len, int ncols, uint32_t * out, void * scratch, cudaStream_t);
// ---- LM head for the verify path: Q6_K re-laid out as int8 (q - 32) + FP16 scale per 16 weights ----
// Converts Q6_K [rows][k] into w8 [rows][k] int8 and sc [rows][k / 16] half (= d * scale_j, rounded to FP16).
void q6k_to_i8(const void * q6k, int8_t * w8, __half * sc, int rows, int k, cudaStream_t);
// Q5_K [rows][k] -> int8 + FP16 scale per 16 (max-abs / 127; not exact: Q5_K values are affine)
void q5k_to_i8(const void * q5k, int8_t * w8, __half * sc, int rows, int k, cudaStream_t);
void q8_0_to_i8(const void * q8, int8_t * w8, __half * sc, int rows, int k, cudaStream_t);  // exact
// logits[n][r] = sum_k W[r][k] x[n][k], x BF16 [n][k] (not rotated), FP16 tensor cores, ncols 1..12. Output FP32.
void i8h_matvec(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t);
// High-CTA warp/block-per-row I8H matvec for ncols 1..8 (k % 64 == 0): saturates wide GPUs on short matrices (260/512 rows).
void i8h_matvec_fast(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                     cudaStream_t);
void i8h_matvec_fast_ld(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                        cudaStream_t, int ldy = 0);
void i8h_gate_up_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                        float * y, __half * yh, int rows, int k, int ncols, cudaStream_t);
void i8h_matvec_fast_split(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                           int lr, int streams, int k, int ncols, cudaStream_t);
void i8h_matvec_fast_pair(const int8_t * wa, const __half * sa, const int8_t * wb, const __half * sb,
                          const __half * xh, float * ya, float * yb, int rows, int k, int ncols, cudaStream_t);
// Bit-exact Tensor-Core I8H (FMT 15, m16n8k16) fused decode kernels (ncols 1..8, k % 64 == 0).
void i8h_mma_pair(const int8_t * wa, const __half * sa, const int8_t * wb, const __half * sb,
                  const __half * xh, float * ya, float * yb, int rows, int k, int ncols, cudaStream_t);
void i8h_mma_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                    float * y, __half * yh, int rows, int k, int ncols, cudaStream_t);
void i8h_mma_split_k4(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                      int lr, int streams, int k, int ncols, cudaStream_t);
void i8h_fast_split_1col(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                         int lr, int streams, int k, cudaStream_t);
void i8h_fast_swiglu_1col(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                          float * y, __half * yh, int rows, int k, cudaStream_t);
void i8h_fast_matvec_1col_f32(const int8_t * w8, const __half * sc, const __half * xh, float * y,
                              int rows, int k, cudaStream_t);
// Fused Q6_K hc_*_up (4*h x 256) + hc_mix_rs (4 streams -> h): zero logits DRAM round-trip, 100% active warps.
void k6_hc_up_mix_rs(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * lowh,
                     const float * rs_x, const float * rs, const float * rs_gamma,
                     float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t);
void k6_mma_hc_up_mix_rs(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * lowh,
                         const float * rs_x, const float * rs, const float * rs_gamma,
                         float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t);
// the same launch on the normalized rows, with the bits of the separate up projection followed by hc_mix (tests/mixer_rows.cu)
void k6_mma_hc_up_mix(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * lowh, const float * normalized,
                      float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t);
// the same for a Q8_0 up matrix: the bits of the dense launch at 256 columns + hc_mix (rs null: x holds the normalized rows) or
// hc_mix_rs (x the residual rows). Not for one column below sm_120, which the engine runs through i8h_fast_matvec_1col_f32
void i8h_mma_hc_up_mix(const int8_t * w8, const __half * sc, const __half * lowh, const float * x, const float * rs, const float * gamma,
                       float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s);
// FP32 [rows][k] -> int8 + FP16 scale per 16 (symmetric, max-abs / 127), the i8h_matvec format.
void i8h_quantize(const float * x, int8_t * w8, __half * sc, int64_t n, cudaStream_t);
// Same as i8h_matvec with BF16 output.
void i8h_matvec_bf16(const int8_t * w8, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t, int ldy = 0);  // ldy: output column stride (0 = rows)
// Two-stage top-16 per row (rows <= 8) for long rows: stage 1 top-16 per chunk, stage 2 over the candidates.
// scratch: rows * 64 * 16 * 8 bytes.
void topk16_big(const float * x, int len, int rows, float * vals, uint32_t * idx, void * scratch, cudaStream_t);
void k6_rescore_argmax(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * xh,
                       const uint32_t * cand, int k, int ncols, uint32_t * out, cudaStream_t, int fmt = 7);
// Fused merge of chunked top-16 candidates (from u4h_topk16_chunks / k3_topk16_chunks) + exact rescore argmax on a Q6_K head
// (fmt 7) or a Q5_K head (fmt 6: K5 codes and headers in w6 / kr, tiled = K5T).
void k6_merge_rescore_argmax(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * xh,
                             const void * scratch, int ncand, int k, int ncols, uint32_t * out, cudaStream_t, int fmt = 7);
// argmax over 16 candidate rows per column, re-scored exactly on the int8 head (w8/sc as i8h_matvec)
void i8h_rescore_argmax(const int8_t * w8, const __half * sc, const __half * xh, const uint32_t * cand, int k,
                        int ncols, uint32_t * out, cudaStream_t, float * scores = nullptr);  // scores: [ncols][16] exact logits
// u4h: w4 [rows][k / 2] 4-bit codes (group-of-16 nibble order, see quant.cu), sm [rows][k / 32] (scale, min) FP16
// pairs, w = q * scale + min. y[n][r] = sum_k W[r][k] x[n][k] (BF16 out), ncols 1..8, k % 64 == 0.
void u4h_matvec_bf16(const uint8_t * w4, const __half2 * sm, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t, int ldy = 0);  // ldy: output column stride (0 = rows)
// Row-tiled u4h matvec with MT row tiles per CTA (test hook; bit-identical to MT = 1) and per-shape tuning of MT.
void u4h_matvec_mt(const uint8_t * w4, const __half2 * sm, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                   int ncols, int mt, cudaStream_t);
void u4h_tune(const uint8_t * w4, const __half2 * sm, int rows, int k, cudaStream_t);
// Same with FP32 output (draft logits).
// rows rid[0 .. rows) of a larger u4h matrix (same results as on a gathered copy)
void u4h_matvec_ids(const uint8_t * w4, const __half2 * sm, const uint32_t * rid, const __half * xh, float * y, int rows,
                    int k, int ncols, cudaStream_t);
void u4h_matvec(const uint8_t * w4, const __half2 * sm, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t);
// Fused u4h / k3 matvec + per-column top-16 into vals [ncols][16], idx [ncols][16] (avoids writing full logits).
size_t u4h_topk16_scratch_bytes(int ncols);
void u4h_topk16(const uint8_t * w4, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                float * vals, uint32_t * idx, void * scratch, cudaStream_t, bool tiled = false);
void k3_topk16(const uint8_t * w3, const uint8_t * kr, const __half * xh, int rows, int k, int ncols,
               float * vals, uint32_t * idx, void * scratch, cudaStream_t, bool tiled = false);
void nvf4_topk16(const uint8_t * w4, const void * aux, const __half * xh, int rows, int k, int ncols,
                 float * vals, uint32_t * idx, void * scratch, cudaStream_t, bool tiled = false);
int u4h_topk16_chunks(const uint8_t * w4, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                      void * scratch, cudaStream_t, bool tiled = false);
int k3_topk16_chunks(const uint8_t * w3, const uint8_t * kr, const __half * xh, int rows, int k, int ncols,
                     void * scratch, cudaStream_t, bool tiled = false);
// i8h [n] -> k3 (Q3_K grid, symmetric 3-bit per 16 with int8 scales of an FP16 d per 256; lossy): the 3-bit LM-head
// first pass. w3 [n / 256][96], kr [n / 256][20] as the k3 format.
void k3_from_i8h(const int8_t * w8, const __half * sc, uint8_t * w3, uint8_t * kr, int64_t n, cudaStream_t);
// rows rid[0 .. rows) of a larger k3 matrix
void k3_matvec_ids(const uint8_t * w3, const uint8_t * kr, const uint32_t * rid, const __half * xh, float * y, int rows, int k,
                   int ncols, cudaStream_t);
// i8h [n] -> u4h (asymmetric 4-bit per 32; lossy, for draft-only copies).
void u4h_from_i8h(const int8_t * w8, const __half * sc, uint8_t * w4, __half2 * sm, int64_t n, cudaStream_t);
// BF16 -> FP16 copy.
void bf16_to_h(const __nv_bfloat16 * x, __half * y, int n, cudaStream_t);
// BF16 -> FP32 copy (activation feed for q6k_matvec).
void bf16_to_f32(const __nv_bfloat16 * x, float * y, int n, cudaStream_t);

// Dense BF16 (bf16 = true) or F16 matrices [rows, k]: y (BF16, or FP32 when f32_out) = W x for n >= 1 columns.
void fp_matvec(bool bf16, const void * w, const __half * x, void * y, bool f32_out, int rows, int k, int n, cudaStream_t,
               int ldy = 0);  // ldy: output column stride (0 = rows)
void fp_matvec_bf16(const void * w, const __nv_bfloat16 * x, void * y, bool f32_out, int rows, int k, int n, cudaStream_t,
                    int ldy = 0);
void fp_dequant_h(bool bf16, const void * w, __half * out, size_t n, cudaStream_t);
// Stacked BF16 / F16 experts [experts * rows][k]: y [n * topk][rows] BF16 for ids [n][topk] (negative ids skipped);
// x [n][k], or [n * topk][k] with per_expert_input.
void fp_expert_matvec(bool bf16, const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k,
                      const int * ids, int n, int topk, bool per_expert_input, cudaStream_t);
// Load-time block-32/16 requantizer from BF16/F16 [rows, k] to Q8E (dst_fmt == 0: w8 + fp16 scales),
// MXFP8 (dst_fmt == 1: packed row E4M3 + UE8M0), or NVF4 (dst_fmt == 2: E2M1 nibbles + E4M3/16 + row F32 global).
void dense_requant_from_fp(bool src_bf16, int dst_fmt, const void * src_dev, uint8_t * dst_w, void * dst_aux,
                           int rows, int k, cudaStream_t);
// MXFP8: rows of k E4M3 bytes then the row's k / 32 E8M0 scales (k % 512 == 0); ldy 0 = rows
void mxfp8_matvec(const void * w, const __half * x, void * y, bool f32_out, int rows, int k, int n, cudaStream_t, int ldy);
void mxfp8_dequant_h(const void * w, __half * out, int rows, int k, cudaStream_t);
// routed experts on a stacked MXFP8 bank [experts * rows][k + k / 32] (k % 32 == 0): y [n * topk][rows] for ids [n][topk]
// (negative ids skipped); x [n][k], or [n * topk][k] with per_expert_input
void mxfp8_expert_matvec(const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k, const int * ids, int n, int topk,
                         bool per_expert_input, cudaStream_t);
// prompt chunks, grouped by expert (moe_group: groups [experts][capacity] of assignment ids, counts [experts]): each
// expert's rows decoded once per 64 assignments to FP16 tiles, FP16 tensor-core GEMM, F32 accumulate
void mxfp8_expert_gemm(const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k, const int * counts, const int * groups, int capacity,
                       int experts, int topk, bool per_expert_input, cudaStream_t);
// GGML_MXFP4 (type 39): split 16-byte nibble blocks (w) + 1-byte E8M0 scales per 32 weights (aux); k % 32 == 0
void mxfp4_matvec(const void * w, const void * aux, const __half * x, void * y, bool f32_out,
                  int rows, int k, int n, cudaStream_t, int ldy = 0);
void mxfp4_dequant_h(const void * w, const void * aux, __half * out, int rows, int k, cudaStream_t);
void mxfp4_expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, const int * ids, int n, int topk, bool per_expert_input, cudaStream_t);
void mxfp4_expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, const int * ids, int n, int topk, cudaStream_t);
void mxfp4_expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                               int rows, int k, const int * dmap, int groups, cudaStream_t);
void mxfp4_expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                                const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                int rows, int k, const int * dmap, int groups, cudaStream_t);
void mxfp4_expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                       int rows, int k, const int * counts, const int * groups, int capacity,
                       int experts, int topk, bool per_expert_input, cudaStream_t);
void mxfp4_expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                        int rows, int k, const int * counts, const int * host_counts,
                                        const int * groups, int capacity, int experts, int topk,
                                        bool per_expert_input, cudaStream_t);
void mxfp4_expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                          int rows, int k, float clamp_scale, const int * counts,
                                          const int * host_counts, const int * groups, int capacity,
                                          int experts, int topk, bool per_expert_input, cudaStream_t);
// Bit-exact layout transpose between row-major split MXFP4 [rows, cols/2]+[rows, cols/32] and
// column-major split MXFP4 [cols, rows/2]+[cols/32, rows] (rows % 32 == 0, cols % 32 == 0).
void mxfp4_col_to_row(const void * src_w, const void * src_aux, void * dst_w, void * dst_aux,
                      int rows, int cols, cudaStream_t);
void mxfp4_row_to_col(const void * src_w, const void * src_aux, void * dst_w, void * dst_aux,
                      int rows, int cols, cudaStream_t);
// FP8T: rows of k E4M3 bytes, one F32 scale per row (k % 64 == 0); 1..16 columns, tensor cores; ldy 0 = rows
void fp8t_matvec(const void * w, const float * scale, const __half * x, void * y, bool f32_out, int rows, int k, int n,
                 cudaStream_t, int ldy);
void fp8t_dequant_h(const void * w, const float * scale, __half * out, int rows, int k, cudaStream_t);
int fp8t_split_k(int rows);  // warps that split K for a matrix of this many rows (fixed per shape)
// GGML_FQ4 (type 325, fractional_q4 group 256): m16n8k32 INT8 Tensor-Core A8W4 matvec + dequant_h / dequant_i8
struct alignas(8) Fq4ActGrp {
    float sx;
    int32_t xsum;
};
void fq4_ensure_scratch(int max_cols, int max_tokens = 64, cudaStream_t s = nullptr);
void fq4_row_amax_h(const __half * x, float * out_amax, int k, int n, cudaStream_t, bool sysmem_out = false);
void fq4_quant_act_h(const __half * x, void * x_tiles, Fq4ActGrp * meta, int k, int n, uint32_t act_mode, cudaStream_t,
                     const float * peer_amax = nullptr, bool sysmem_peer = false,
                     const float * local_amax = nullptr, bool sysmem_local = false);
void fq4_quant_act_bf16(const __nv_bfloat16 * x, void * x_tiles, Fq4ActGrp * meta, int k, int n, uint32_t act_mode, cudaStream_t);
void fq4_matvec_prequant(const void * w, const void * aux, const void * x_tiles, const Fq4ActGrp * act_meta,
                         void * y, bool f32_out, int rows, int k, int n, cudaStream_t, int ldy = 0);
int fq4_argmax_blocks(int rows);
void fq4_matvec_prequant_argmax(const void * w, const void * aux, const void * x_tiles, const Fq4ActGrp * act_meta,
                                int rows, int k, int n, uint32_t vocab_offset, float logit_scale, float softcap,
                                float * part_v, uint32_t * part_i, float * out_best_v, uint32_t * out_best_i,
                                uint32_t * out_amax, bool sysmem_best, cudaStream_t);
void fq4_matvec_prequant_topk16(const void * w, const void * aux, const void * x_tiles, const Fq4ActGrp * act_meta,
                                int rows, int k, int n, float * vals, uint32_t * idx, void * scratch,
                                bool sysmem_out, cudaStream_t);
void fq4_matvec(const void * w, const void * aux, const __half * x, void * y, bool f32_out,
                int rows, int k, int n, uint32_t act_mode, cudaStream_t, int ldy = 0);
void fq4_matvec_bf16(const void * w, const void * aux, const __nv_bfloat16 * x, void * y, bool f32_out,
                     int rows, int k, int n, uint32_t act_mode, cudaStream_t, int ldy = 0);
void fq4_gemm_h(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                int rows, int k, int n, uint32_t act_mode, cudaStream_t, int ldy = 0);
void fq4_dequant_h(const void * w, const void * aux, __half * out, int rows, int k, cudaStream_t);
void fq4_dequant_i8(const void * w, const void * aux, int8_t * w8, float * row_scale, int rows, int k, cudaStream_t);
} // namespace tqllm_cuda
