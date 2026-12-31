#pragma once
// Fast CPU matvec / matmul for FITQ 2.0 (GGML_FITQ2_EXPS) routed expert slots stored directly in
// HostExpertTier pinned RAM: [FitqMat 64B][in_signs][s_row F32][out_signs][16B pad][input_major streams].
// Matches fitq::fitq2_a8_block128_matvec and GPU Fitq2Experts (Block-128 A8 + FWHT-128 + F32 s_row)
// across all 15 FITQ 2.0 packed codes (fq0p5..fq6) via pure AVX2 SIMD kernels, with portable scalar fallback.
#include "fitq_mat.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace tqllm { namespace cpu {

struct Fitq2SlotView {
    FitqMat hdr{};
    const uint8_t * in_signs = nullptr;   // cols / 8 bytes (packed LE bitset)
    const float * row_scales = nullptr;   // rows F32 row scales (4B-aligned)
    const uint8_t * out_signs = nullptr;  // rows / 8 bytes when rot_out_log2 == 7, else nullptr
    const uint8_t * streams = nullptr;    // [cols/16][rows/16][tile_bytes] input-major
    uint32_t tile_bytes = 0;
};

struct Fitq2ActBlock {
    alignas(32) int8_t q[128];
    float step = 0.0f;  // peak / 127.0f
    int32_t qsum = 0;   // sum_i q[i]
};

struct Fitq2BandScratch {
    std::vector<Fitq2ActBlock> act_g, act_u, act_d;
    std::vector<float> ks_g;     // Stage 1 K-slice gate partials (only allocated for SwiGLU)
    std::vector<float> dn_fp32;  // Reused for Stage 1 K-slice up partials, then Stage 3 K-slice down partials
    std::vector<int> uniq_toks;
    std::vector<int> tok_idx;
    std::vector<int> fused_idx, par_idx, order, par_off, par_nts;
    std::vector<int> chunks, slot_off, split_idx;  // slot_off reused across Stage 1 and Stage 3 K-slicing
    std::vector<std::pair<int, int>> tasks;
};

struct Fitq2ExpertGroup {
    const char * gate_w = nullptr;
    size_t gate_bytes = 0;
    const char * up_w = nullptr;
    size_t up_bytes = 0;
    const char * down_w = nullptr;
    size_t down_bytes = 0;
    const int * tok = nullptr;
    const int * out_row = nullptr;
    int nt = 0;
    int off = 0;
};

using Fitq2Act128Fn = void (*)(const float * g128, const float * u128, float * dst128, float param);
using Fitq2StoreBf16Fn = void (*)(const float * src, uint16_t * dst, int n);
using Fitq2DispatchFn = const std::function<void(int, const std::function<void(int)> &)> &;

// True when this host executes FITQ 2.0 via the accelerated AVX2 SIMD kernels (not scalar fallback).
bool fitq2_cpu_fast() noexcept;

// Returns FITQ 2.0 packed code id (fq0p5..fq6) when (rows, cols, slot_bytes) matches a valid
// 64B-aligned <= 4 GiB FITQ 2.0 expert slot (rot_out = 128 or 1), else 0. Callers needing authoritative
// code or rot_out (including mixed-code padded slots) must inspect FitqMat via fitq2_slot_parse().
uint8_t fitq2_slot_code(int rows, int cols, size_t slot_bytes) noexcept;

inline bool fitq2_slot_size_ok(int rows, int cols, size_t slot_bytes) noexcept {
    return fitq2_slot_code(rows, cols, slot_bytes) != 0;
}

// Validates and parses a 4B-aligned, 64B-sized FITQ 2.0 expert slot body into non-owning pointers.
bool fitq2_slot_parse(const void * body, size_t body_bytes, int rows, int cols, Fitq2SlotView & out) noexcept;

// Initializes a valid synthetic FITQ 2.0 slot for HostTierCpuExec::calibrate() cold-RAM benchmarking.
void fitq2_seed_cal_slot(char * dst, size_t slot_bytes, int rows, int cols, int seed) noexcept;

// Block-128 A8 quantization matching fitq2_a8_block128_matvec (BF16 round -> *1/sqrt(128) -> in_signs ->
// FWHT-128 -> round-to-nearest-even int8 in [-127, 127] + step = peak/127.0f + qsum). NaN lanes clamp to 0.
void fitq2_quantize_block128(const float * x128, const uint8_t * in_signs16, Fitq2ActBlock & out) noexcept;
void fitq2_quantize_block128_scalar(const float * x128, const uint8_t * in_signs16, Fitq2ActBlock & out) noexcept;

// Quantizes `nt` rows (`x_f32 + toks[k] * cols`) across all `cols / 128` input blocks into `dst[nt * (cols/128)]`.
void fitq2_quantize_rows(const float * x_f32, const int * toks, int nt, int cols,
                         const uint8_t * in_signs, Fitq2ActBlock * dst) noexcept;

// Applies FITQ 2.0 epilogue to a 128-row output band `blk128`: y * ((unit * s_row) * gain_out), plus
// FWHT-128 + out_signs when rot_out == 128.
void fitq2_finalize_band(const Fitq2SlotView & w, int blk128, float * y128) noexcept;

// Unfinalized matmul over 16-row tile range `[rt_lo, rt_hi)` (rows `[rt_lo*16, rt_hi*16)`), writing
// `(rt_hi - rt_lo) * 16` pre-epilogue floats into distinct `y_ptrs[k]` with exact b = 0..nb-1 FP32 order.
void fitq2_matmul_tiles(const Fitq2SlotView & w, const Fitq2ActBlock * acts, int m,
                        int rt_lo, int rt_hi, float * const * y_ptrs);

// Band-sliced matmul for 128-row output bands `[b_lo, b_hi)` (rows `[b_lo*128, b_hi*128)`), writing
// `(b_hi - b_lo) * 128` finalized floats into distinct `y_ptrs[k]` (relative to `b_lo * 128`).
void fitq2_matmul_bands(const Fitq2SlotView & w, const Fitq2ActBlock * acts, int m,
                        int b_lo, int b_hi, float * const * y_ptrs);

// Full-matrix streaming matmul for `m` tokens (`m >= 1`) into distinct `y_ptrs[k][0..rows-1]`.
inline void fitq2_matmul_stream(const Fitq2SlotView & w, const Fitq2ActBlock * acts, int m, float * const * y_ptrs) {
    fitq2_matmul_bands(w, acts, m, 0, int(w.hdr.rows >> 7), y_ptrs);
}

// Pure scalar reference for 128-row output bands `[b_lo, b_hi)` (including scalar epilogue / FWHT-128).
void fitq2_matmul_bands_scalar(const Fitq2SlotView & w, const Fitq2ActBlock * acts, int m,
                               int b_lo, int b_hi, float * const * y_ptrs);

// Internal planner helpers (exposed for unit tests):

// Choose contiguous chunk count per expert for `n_units` units across `eff_threads` cores, minimizing
// predicted makespan with a contiguity penalty per extra split.
int fitq2_pick_chunks(int n_units, int ne, int eff_threads, bool hetero = false, int max_chunks = 0) noexcept;

// Choose per-expert chunk counts `out_chunks[0..ne-1]` for `n_units` units across `eff_threads` cores
// (greedy makespan minimization for heterogeneous `nts` with `ne < eff_threads`, falling back to
// `fitq2_pick_chunks` when uniform or `ne >= eff_threads`). Returns total tasks `sum(out_chunks)`.
int fitq2_plan_prop_chunks(const int * nts, int ne, int n_units, int eff_threads,
                           int max_chunks, int * out_chunks) noexcept;

// Maximum multi-wave LPT schedule simulations evaluated by fitq2_plan_lpt_kslice().
inline constexpr int kFitq2MaxLptSims = 16;

// Choose per-expert K-slice counts `out_chunks[0..ne-1]` for split SwiGLU gate+up (2 matrices/expert,
// `n_units` K-blocks) using a single-wave fast path for <= eff_threads tasks and bounded multi-wave
// LPT scheduling (at most kFitq2MaxLptSims simulations) above eff_threads, with a partial-slot
// reduction penalty. Returns total matrix-slice tasks (`2 * sum(out_chunks)`), or 0 on invalid /
// overflowing arguments. Optional `out_lpt_sims` reports multi-wave simulations run (0 on invalid
// or fallback paths).
int fitq2_plan_lpt_kslice(const int * nts, int ne, int n_units, int eff_threads,
                          int max_chunks, int * out_chunks, int * out_lpt_sims = nullptr) noexcept;

// Pure planner helper returning how many experts (0, eff_threads, or ne) run in the 0-barrier
// per-expert fused wave; the remaining (ne - fused) experts go to the K-sliced / band-parallel tail.
// `wave_max_nt` is the max `nt` among the `min(ne, eff_threads)` lightest experts (equals `max_nt`
// when `ne <= eff_threads`).
int fitq2_plan_fused_experts(int ne, int min_nt, int max_nt, int wave_max_nt, int eff_threads,
                             bool fast_2mat_fq3p5, int f_blks) noexcept;

// Full FITQ 2.0 MoE expert-batch executor used by HostTierCpuExec (balanced fused, contiguous K-sliced,
// and band-parallel dispatch; bit-deterministic across repeated runs at fixed `(ne, eff_threads)`,
// matching 1t bit-for-bit on fused/band/scalar paths and within FP32 K-slice reassociation error,
// typically <= 1 BF16 ULP, under AVX2 K-slicing).
void fitq2_exec_experts(const Fitq2ExpertGroup * groups, int ne, int total_flat, int hidden, int ff,
                        bool has_gate, int eff_threads, const float * x_f32,
                        Fitq2Act128Fn act128, float act_param, Fitq2StoreBf16Fn store_bf16,
                        uint16_t * out_bf16, Fitq2BandScratch & scratch, Fitq2DispatchFn dispatch,
                        double * prof_up_ms = nullptr, double * prof_dn_ms = nullptr);

}}  // namespace tqllm::cpu
