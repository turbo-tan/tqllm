#pragma once
// Weight formats as strategies. A format turns a GGUF tensor into a device matrix and supplies the kernels the engine
// needs for it; the engine never branches on a format. Add a format: one .cpp in src/formats/ (kernels in
// src/formats/weight/) plus one line in weight_registry.cpp. GGUF type ids >= 300 are reserved for TQLLM-only formats.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "device_caps.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

// How a matmul input must be prepared (applied once per input vector, shared by every matrix that reads it).
enum class Basis { Plain, Tq3Rot32, Tq4Rot128 };

struct WeightFormat;

struct Mat {
    const void * p = nullptr;
    uint32_t type = 30;  // GGUF type id of the source (BF16 = 30), or an engine-internal id >= 1000
    int rows = 0, cols = 0;
    const void * aux = nullptr;           // per-format side data (scales)
    const WeightFormat * fmt = nullptr;   // null: dense BF16, handled by the engine (cuBLAS)
    const void * meta = nullptr;          // optional device header, shared by row slices
    uint32_t layout = 0;                  // optional format-specific host launch information
    const uint8_t * slot_layouts = nullptr;  // host, bank of padded slots: what each slot holds (GgufTensor::slice_layouts)
    // Padded slots of their own size (src/experts/sized_slots.hpp): byte offset of each slot, `layout` the widest slot.
    // `meta` is the same table on the device. Null: slot * layout.
    const uint64_t * slot_offsets = nullptr;
};

enum class A8OutMode : uint8_t { F32, BF16, BF16AsF32, F16FromBf16 };

struct A8Act {
    int8_t * q = nullptr;    // [tokens][cols padded to 32]
    float * amax = nullptr;  // [tokens], over the whole vector
    int * sum = nullptr;     // [tokens][ceil(cols / 128)]
};

// Decode / verify supply slots[a] (-1 skips) and optionally moe_dedup_maps groups (stride 18, up to 8 cols/group).
// Grouped prefill supplies per-slot counts and assignment lists, plus optional:
// - host_counts: host mirror of device `counts` for exact grid/workspace sizing (must match device `counts`; omit
//   during CUDA graph capture when routing distribution varies across replays).
// - shared_row_map: 4B-aligned device map [assignment] -> shared A8 row index (grouped routes + shared A8 only,
//   replacing assignment / topk when the format sets has_expert_a8_shared_row_map()).
struct A8ExpertRoutes {
    const int * slots = nullptr;
    const int * counts = nullptr;
    const int * assignments = nullptr;
    int tokens = 0, topk = 0;
    int slot_count = 0, list_stride = 0;
    const int * dedup = nullptr;
    int dedup_groups = 0;
    const int * host_counts = nullptr;
    const int * shared_row_map = nullptr;
    int size() const { return tokens * topk; }
};

struct A8ExpertOutput {
    void * values = nullptr;
    int * dots = nullptr;  // optional raw signed integer products, for parity checks
};

// Returns `ws` when `need == 0` or `need <= cap`, or `nullptr` outside CUDA graph capture so format
// kernels may use stream-ordered scratch. Throws loudly if undersized during active stream capture.
inline void * a8_ws_or_null(void * ws, size_t cap, size_t need, cudaStream_t stream,
                             const char * tag = "tqllm") {
    if (need == 0u) return ws;
    if (ws && need <= cap) return ws;
    if (stream) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            throw std::runtime_error(std::string(tag) +
                                     ": pre-allocated FITQ A8 workspace too small during CUDA graph capture (" +
                                     std::to_string(need) + " > " + std::to_string(cap) + ")");
        }
    }
    return nullptr;
}

// Uploads host bytes to device memory owned by the engine; returns the device pointer.
using Upload = std::function<const void *(const void * host, size_t bytes)>;

struct WeightFormat {
    virtual ~WeightFormat() = default;
    virtual const char * name() const = 0;
    virtual Basis basis() const = 0;
    // `raw`: GGUF bytes of `rows` rows (one tensor or several row-concatenated tensors of this type).
    virtual Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const = 0;
    // Optional zero-allocation host repack straight into caller-owned buffers (MixedExpertCache misses):
    // writes row data into dst_p[dst_bytes] and optional side data into dst_aux[aux_bytes], fills `out`
    // (runtime fmt/type, p = dst_p, aux = dst_aux), and returns true. Runs serially on the calling thread;
    // false falls back to load().
    virtual bool has_load_into() const { return false; }
    // True when load_into() writes independent row-major halves: two rows/2 calls into half-sized slices
    // of raw/dst_p/dst_aux are byte-identical to one full rows call.
    virtual bool has_row_split_load_into() const { return false; }
    // Nonzero when the raw GGUF payload can be uploaded directly and split into data/aux planes on device:
    // 1 = IQ1_S (50 -> 32 + 20 per 256 weights), 2 = IQ2_XXS (66 -> 64 + 4).
    virtual int gpu_repack_kind() const { return 0; }
    virtual bool load_into(const char * /*raw*/, size_t /*raw_bytes*/, int /*rows*/, int /*cols*/,
                           void * /*dst_p*/, size_t /*dst_bytes*/, void * /*dst_aux*/, size_t /*aux_bytes*/,
                           Mat & /*out*/) const {
        return false;
    }
    virtual int max_matvec_cols() const { return 8; }
    // columns one matvec_f32 may take with each column's result equal to launches of max_matvec_cols() (tests/matvec_wide.cu):
    // a several-sequence verify block then reads the weights once, not once per max_matvec_cols() columns
    virtual int max_exact_cols() const { return max_matvec_cols(); }
    // Column limit of matvec() in a batched verify (per-column results identical to narrower calls).
    virtual int max_batch_cols() const { return max_matvec_cols(); }
    // y[n][rows] = W x[n] for n <= max_matvec_cols(); x in basis().
    virtual void matvec(const Mat &, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t) const = 0;
    virtual void matvec_f32(const Mat &, const __half * x, float * y, int n, cudaStream_t) const;
    // matvec_f32 (the same bits) on rot128_rows(x): the weights are read once per launch, not once per row of x
    virtual bool has_matvec_f32_rot() const { return false; }
    virtual void matvec_f32_rot(const Mat &, const __half * /*xr*/, float * /*y*/, int /*n*/, cudaStream_t) const {}
    // Grouped T=1 FP32 matvec over `groups` contiguous slices of `rows_per_group` rows (m.rows == groups * rows_per_group),
    // with per-group input x[g * m.cols] and slice index group_ids[g]; bitwise identical to per-slice matvec_f32(..., 1, s).
    // Returns false without launching when format, geometry, alignment, or device capability is unsupported.
    virtual bool grouped_matvec_f32_supported(const Mat & m, int groups, int rows_per_group,
                                              const __half * x = nullptr, const float * y = nullptr,
                                              const int * group_ids = nullptr) const;
    virtual bool grouped_matvec_f32(const Mat & m, const __half * x, float * y,
                                    int groups, int rows_per_group, const int * group_ids,
                                    cudaStream_t s) const;
    // Multi-token (1..8) grouped FP32 matvec driven by a dedup map [groups][kDedupStride].
    // Uses grouped_matvec_f32_supported() as its support check and returns false without launching when unsupported.
    virtual bool grouped_matvec_f32_dedup(const Mat & m, const __half * x, float * y,
                                          int groups, int rows_per_group, const int * dmap,
                                          cudaStream_t s) const;
    // Paired FP32-output matvec on two matrices of this format sharing the same input x[n][a.cols]:
    // bitwise identical to two matvec_f32() calls. Returns false without launching when unsupported.
    virtual bool pair_matvec_f32(const Mat & a, const Mat & b, const __half * x,
                                 float * ya, float * yb, int n, cudaStream_t s) const;
    // Grouped FP32-output matvec over `groups` separate same-shape slice matrices (`slices[0..groups-1]`):
    // input x[n][groups * cols], output y[n][groups * rows], bitwise identical to per-slice matvec_f32().
    // Returns false without launching when unsupported.
    virtual bool grouped_slices_matvec_f32_supported(const Mat * /*slices*/, int /*groups*/) const { return false; }
    virtual bool grouped_slices_matvec_f32(const Mat * /*slices*/, int /*groups*/, const __half * /*x*/,
                                           float * /*y*/, int /*n*/, cudaStream_t) const {
        return false;
    }
    // Pre-warm format scratch outside CUDA graph capture for pair_matvec_f32 / grouped_slices_matvec_f32.
    virtual void warm_pair_matvec(const Mat & /*a*/, const Mat & /*b*/) const {}
    virtual void warm_grouped_slices(const Mat * /*slices*/, int /*groups*/) const {}
    // Dynamic per-token INT8 activation path (FITQ A8): engines share one activation across matrices with equal
    // a8_input_key() and dispatch every dense projection through project_a8() without naming the format.
    virtual bool has_a8() const { return false; }
    virtual size_t a8_act_bytes(int /*cols*/, int /*tokens*/) const { return 0; }
    virtual A8Act a8_act_view(void * /*buf*/, int /*cols*/, int /*tokens*/) const;
    virtual A8Act a8_act_slice(const A8Act & /*a*/, int /*cols*/, int /*offset*/) const;
    virtual std::vector<char> a8_input_key(const char * /*raw*/, size_t /*bytes*/) const { return {}; }
    // Load a shared input-activation descriptor (e.g. shared expert input signs) suitable for act_a8().
    virtual Mat load_a8_input(const std::vector<char> & /*raw*/, int /*cols*/, const Upload & /*up*/, cudaStream_t) const { return {}; }
    virtual void act_a8(const Mat &, const float *, int tokens, int cols, A8Act, cudaStream_t) const;
    // Workspace bytes for project_a8(). Monotonic upper bound over 1..tokens so a caller reserving once for max_tokens
    // may reuse it for any narrower call; passing workspace != nullptr of at least this size performs zero allocations
    // (required inside CUDA graph capture). Calling project_a8(..., nullptr) uses stream scratch outside capture.
    virtual size_t a8_workspace_bytes(const Mat &, int /*tokens*/, bool /*has_shared_act*/ = false) const { return 0; }
    // matvec for engines that keep their inputs as half floats: any number of tokens, `ws` as for project_a8().
    virtual bool has_matvec_ws() const { return false; }
    virtual void matvec_ws(const Mat &, const __half * /*x*/, void * /*y*/, A8OutMode, int /*tokens*/, cudaStream_t, void * /*ws*/) const {
        throw std::logic_error(std::string(name()) + ": no matvec with a work buffer");
    }
    virtual void project_a8(const Mat &, const float * /*x*/, void * /*y*/, A8OutMode, int /*tokens*/, cudaStream_t,
                            void * /*workspace*/ = nullptr, const A8Act * /*shared_act*/ = nullptr) const;
    // Optional fused pre-activation y = (clamp_scale > 0 ? clamp_scale * tanh(max(x, 0) / clamp_scale) : max(x, 0))^2
    // (0 for x <= 0 or NaN) + dynamic A8 activation + dense projection. Returns false if unsupported (no GPU work launched);
    // when supported, uses the same a8_workspace_bytes(m, tokens, false) contract as project_a8().
    virtual bool project_a8_clamped_relu_sqr(const Mat &, const float * /*x*/, void * /*y*/, A8OutMode, int /*tokens*/,
                                             float /*clamp_scale*/, cudaStream_t, void * /*workspace*/ = nullptr) const {
        return false;
    }
    // Grouped A8 dense projection over `groups` separate same-shape slice matrices (`slices[0..groups-1]`):
    // input x[tokens][groups * cols], output y[tokens][groups * rows], bitwise identical to per-slice project_a8().
    // Monotonic workspace upper bound over 1..tokens; passing workspace != nullptr of at least that size performs zero
    // allocations (required inside CUDA graph capture). Returns false without launching when unsupported.
    virtual bool grouped_slices_a8_supported(const Mat * /*slices*/, int /*groups*/) const { return false; }
    virtual size_t grouped_slices_a8_workspace_bytes(const Mat * /*slices*/, int /*groups*/, int /*tokens*/) const {
        return 0;
    }
    virtual bool grouped_slices_project_a8(const Mat * /*slices*/, int /*groups*/, const float * /*x*/,
                                           void * /*y*/, A8OutMode, int /*tokens*/, cudaStream_t,
                                           void * /*workspace*/ = nullptr) const {
        return false;
    }
    // Extract a subset of rows (in caller order) from a host payload before load() (e.g. a draft-vocabulary sub-head).
    virtual std::vector<char> slice_host_rows(const char * /*raw*/, size_t /*bytes*/, const uint32_t * /*ids*/, size_t /*count*/) const;
    // Output rows ldy apart (y [n][ldy], first m.rows written); false: not supported (callers copy instead).
    virtual bool matvec_ld(const Mat &, const __half *, __nv_bfloat16 *, int, int, cudaStream_t) const { return false; }
    virtual bool has_matvec_ld() const { return false; }
    // True when this format's grouped expert_gemm() runs a native fused kernel for (m, rows) that should stay
    // preferred over dequant_h + cuBLAS FP16 GEMM (e.g. X3 register-direct pmoe_wide / pmoe_wide128 on sm_80+).
    virtual bool has_native_expert_gemm(const Mat & /*m*/, int /*rows*/) const { return false; }
    virtual bool expert_gemm(const Mat &, const __half *, __nv_bfloat16 *, int,
                              const int *, const int *, int, int,
                              int, bool, cudaStream_t) const { return false; }
    // Same as expert_gemm(), accepting optional host-side counts [experts] so formats whose host dispatch reads counts
    // (e.g. X3) avoid a per-launch D2H copy + cudaStreamSynchronize. Default forwards to expert_gemm().
    virtual bool expert_gemm_with_host_counts(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                                              const int * counts, const int * /*host_counts*/, const int * groups,
                                              int capacity, int experts, int topk, bool per_slot_input,
                                              cudaStream_t s) const {
        return expert_gemm(m, x, y, rows, counts, groups, capacity, experts, topk, per_slot_input, s);
    }
    // Same as expert_gemm_with_host_counts() with a fused BF16-rounded clamped ReLU^2 epilogue writing FP16 directly:
    //   bx = float(bf16(acc)); y[a][r] = half(bx > 0 ? (clamp_scale > 0 ? clamp_scale * tanh(bx / clamp_scale) : bx)^2 : 0)
    // (0 for bx <= 0 or NaN). `host_counts` is optional (nullptr uses device `counts`). Formats without this fused
    // kernel return false without launching; MMA-only formats enforce require_mma on cc < 80.
    virtual bool expert_gemm_clamped_relu_sqr_h(const Mat & /*m*/, const __half * /*x*/, __half * /*y*/,
                                                int /*rows*/, float /*clamp_scale*/,
                                                const int * /*counts*/, const int * /*host_counts*/,
                                                const int * /*groups*/, int /*capacity*/, int /*experts*/,
                                                int /*topk*/, bool /*per_slot_input*/, cudaStream_t) const {
        return false;
    }
    virtual bool has_expert_gemm_rot() const { return false; }
    virtual void rot128_rows(const __half *, __half *, int, int, cudaStream_t) const {}
    virtual void swiglu_bf16_h_rot128(const __nv_bfloat16 *, const __nv_bfloat16 *, __half *, int, int, cudaStream_t) const {}
    virtual bool expert_gemm_rot(const Mat &, const __half *, __nv_bfloat16 *, int,
                                 const int *, const int *, int, int,
                                 int, bool, cudaStream_t) const { return false; }
    // gate and up (same format) on pre-rotated inputs in one launch with BF16-rounded SwiGLU epilogue; y [assignments][rows] half
    virtual bool expert_gemm_gateup_rot(const Mat & /*g*/, const Mat & /*u*/, const __half * /*xr*/, __half * /*y*/, int /*rows*/,
                                        const int * /*counts*/, const int * /*groups*/, int /*capacity*/, int /*experts*/, int /*topk*/, cudaStream_t) const { return false; }
    // Pre-rotated decode matvec / dedup (reads xr directly from L1/L2, zero xs smem, full 8-col dedup MMA)
    virtual bool has_expert_matvec_rot() const { return false; }
    virtual void expert_matvec_rot(const Mat &, const __half *, __nv_bfloat16 *, int /*rows*/,
                                   const int *, int /*n*/, int /*topk*/, bool /*per_expert_input*/, cudaStream_t) const {}
    virtual void expert_matvec2_rot(const Mat &, const Mat &, const __half *, __nv_bfloat16 *, __nv_bfloat16 *, int /*rows*/,
                                    const int *, int /*n*/, int /*topk*/, cudaStream_t) const {}
    virtual void expert_matvec_dedup_rot(const Mat &, const __half *, __nv_bfloat16 *, int /*rows*/,
                                         const int * /*dmap*/, int /*groups*/, cudaStream_t) const {}
    virtual void expert_matvec_dedup2_rot(const Mat &, const Mat &, const __half *, __nv_bfloat16 *, __nv_bfloat16 *, int /*rows*/,
                                          const int * /*dmap*/, int /*groups*/, cudaStream_t) const {}
    // Same as expert_gemm with int8 activations (per-32-block scales + per-16 sums); false: no int8 kernel for this format.
    virtual bool expert_gemm_i8(const Mat &, const int8_t *, const float *, const int16_t *, __nv_bfloat16 *, int,
                                 const int *, const int *, int, int, int, bool, cudaStream_t, int mode) const;
    // gate and up (same format) in one launch with the swiglu epilogue; y [assignments][rows] half
    virtual bool expert_gemm_gateup(const Mat & g, const Mat & u, const __half * x, __half * y, int rows,
                                    const int * counts, const int * groups, int capacity, int experts, int topk, cudaStream_t) const;
    virtual bool has_expert_matvec() const { return false; }
    // Stacked weights [experts * rows][cols], device IDs [n][topk], output [n * topk][rows].
    virtual void expert_matvec(const Mat &, const __half *, __nv_bfloat16 *, int rows,
                               const int *, int n, int topk, bool per_expert_input, cudaStream_t) const;
    // Dynamic INT8 routed-expert path (FITQ A8): engines dispatch gate/up/down and fused MoE through these hooks.
    // Workspace contract (required non-null inside CUDA graph capture; null uses stream scratch outside capture;
    // extra_workspace / extra_ws must be 16-byte aligned; flat extra_bytes is monotonic over 1..tokens):
    //   expert_gateup_a8: workspace >= expert_a8_act_bytes(g.cols, a, true) when !shared.q; extra_workspace >= expert_a8_extra_bytes(rows, g.cols, routes, true)
    //   expert_down_a8:   workspace >= expert_a8_act_bytes(d.cols, a, false); extra_workspace >= expert_a8_extra_bytes(rows, d.cols, routes, false)
    //   expert_moe_a8_fused: gate_ws >= expert_a8_act_bytes(g.cols, a, true) when !shared.q;
    //                        down_ws >= expert_a8_act_bytes(d.cols, a, false);
    //                        extra_ws >= expert_moe_a8_fused_extra_bytes(ff, hidden, routes) (flat routes only; counts must be null)
    virtual bool has_expert_a8() const { return false; }
    virtual bool has_expert_a8_shared_row_map() const { return false; }
    virtual bool has_expert_moe_a8_fused() const { return false; }
    size_t expert_a8_act_bytes(int cols, int assignments, bool paired) const {
        return paired ? 2 * a8_act_bytes(cols, assignments) : a8_act_bytes(cols, assignments);
    }
    virtual size_t expert_a8_extra_bytes(int /*rows*/, int /*cols*/, const A8ExpertRoutes &, bool /*paired*/) const { return 0; }
    size_t expert_moe_a8_fused_extra_bytes(int ff, int hidden, const A8ExpertRoutes & r) const {
        A8ExpertRoutes flat = r;
        flat.counts = nullptr;
        return std::max(expert_a8_extra_bytes(ff, hidden, flat, true), expert_a8_extra_bytes(hidden, ff, flat, false));
    }
    virtual void expert_gateup_a8(const Mat & /*g*/, const Mat & /*u*/, int /*rows*/, const float * /*x*/,
                                  const A8ExpertRoutes &, A8ExpertOutput /*eg*/, A8ExpertOutput /*eu*/, bool /*bf16*/,
                                  cudaStream_t, void * /*workspace*/ = nullptr, A8Act /*shared*/ = {},
                                  void * /*extra_workspace*/ = nullptr) const;
    virtual void expert_down_a8(const Mat & /*d*/, int /*rows*/, const __half * /*x*/, const A8ExpertRoutes &,
                                A8ExpertOutput /*ed*/, bool /*bf16*/, cudaStream_t, void * /*workspace*/ = nullptr,
                                void * /*extra_workspace*/ = nullptr) const;
    // Optional fused pre-activation y = half((clamp_scale > 0 ? clamp_scale * tanh(max(bf16(x), 0) / clamp_scale)
    // : max(bf16(x), 0))^2) (0 for x <= 0 or NaN, rounded to FP16) + dynamic A8 activation + routed down projection.
    // Returns false if unsupported (no GPU work launched); uses identical workspace/extra_workspace contracts as expert_down_a8().
    virtual bool expert_down_a8_bf16_clamped_relu_sqr(const Mat & /*d*/, int /*rows*/, const __nv_bfloat16 * /*x*/,
                                                      float /*clamp_scale*/, const A8ExpertRoutes &,
                                                      A8ExpertOutput /*ed*/, bool /*bf16*/, cudaStream_t,
                                                      void * /*workspace*/ = nullptr,
                                                      void * /*extra_workspace*/ = nullptr) const {
        return false;
    }
    virtual void expert_moe_a8_fused(const Mat & /*g*/, const Mat & /*u*/, const Mat & /*d*/, int /*ff*/, int /*hidden*/,
                                     const float * /*x*/, const A8ExpertRoutes &, __nv_bfloat16 * /*ed*/, cudaStream_t,
                                     void * /*gate_ws*/, void * /*down_ws*/, A8Act /*shared*/, void * /*extra_ws*/) const;
    // u4h-family kernel id (-1: none). Dedup: one block per unique expert, map layout in quant_kernels.cuh.
    virtual int u4h_id() const { return -1; }
    virtual int pair_matvec_id(bool & tiled) const { tiled = false; return u4h_id(); }
    // kernel format the grouped expert kernels (k_expert_matvec / k_expert_gemm) run this format's banks with: u4h_id, or
    // the UD types' fmt 8..12 (no u4h_id); a TQFN_TILED bank is tiled by this id (packed_experts.hpp expert_tile_bpb)
    virtual int expert_kernel_id() const { return u4h_id(); }
    // expert_gemm() runs whole prefill groups of this format's banks
    virtual bool has_expert_gemm() const { return expert_kernel_id() >= 0; }
    virtual bool has_expert_dedup() const { return u4h_id() >= 0; }
    virtual void expert_matvec_dedup(const Mat &, const __half *, __nv_bfloat16 *, int rows, const int * dmap, int groups, cudaStream_t) const;
    // two matrices of this format (gate, up) over the same dedup map in one launch
    virtual void expert_matvec_dedup2(const Mat &, const Mat &, const __half *, __nv_bfloat16 *, __nv_bfloat16 *, int rows, const int * dmap, int groups, cudaStream_t) const;
    // two stacked matrices of this format (gate, up) over the same device IDs in one launch; per row expert_matvec.
    // Virtual: a format with its own paired expert path (x3) runs both matrices with one build and one launch set.
    virtual bool has_expert_matvec2() const { return u4h_id() >= 0; }
    // True when `a` and `b` can be paired into a single expert_matvec2() launch for `rows` output rows per expert.
    virtual bool can_expert_matvec2(const Mat & a, const Mat & b, int /*rows*/) const {
        return has_expert_matvec2() && a.fmt == this && b.fmt == this && a.cols == b.cols;
    }
    virtual void expert_matvec2(const Mat &, const Mat &, const __half *, __nv_bfloat16 *, __nv_bfloat16 *, int rows, const int * ids, int n,
                                int topk, cudaStream_t) const;
    virtual bool has_expert_matvec2_swiglu() const;
    virtual void expert_matvec2_swiglu(const Mat &, const Mat &, const __half *, __half *, int rows, const int * ids, int n,
                                       int topk, cudaStream_t) const;
    virtual bool has_expert_matvec_dedup2_swiglu() const;
    virtual void expert_matvec_dedup2_swiglu(const Mat &, const Mat &, const __half *, __half *, int rows, const int * dmap,
                                             int groups, cudaStream_t) const;
    // FP16 [rows][cols] in basis(), for the cuBLAS prefill GEMM.
    virtual void dequant_h(const Mat &, __half * out, cudaStream_t) const = 0;
    // Rows [row0, row0 + nrows) of dequant_h into out [nrows][cols], for an engine that has no whole-matrix FP16 scratch
    // (the target's 200K-row lm_head is dumped in 2048-row chunks for the drafter's trainer). false: no row-range kernel.
    virtual bool dequant_rows_h(const Mat &, __half * /*out*/, int /*row0*/, int /*nrows*/, cudaStream_t) const { return false; }
    // Required row alignment for dequant_rows_h (0 = unsupported; 1 = any row, 16 = 16-row tiles, 128 = X3 blocks).
    virtual int dequant_rows_h_align() const { return 0; }
    // int8 prefill without an FP16 round trip: weights quantised straight to int8 [rows][cols] (row-major) plus the
    // per-row scales row_scale[r] = amax/127 (1 for a zero row), the same rule as int8_quant_rows. false: use the
    // dequant_h + per-chunk quantise path (the default for every format).
    virtual bool dequant_i8(const Mat &, int8_t * /*w8*/, float * /*row_scale*/, cudaStream_t) const { return false; }
    // dequant_i8 above returns true (the engine then needs no FP16 scratch for this format's int8 GEMMs)
    virtual bool has_dequant_i8() const { return false; }
    // dequant_i8 of the weights times col_mul[column] (SmoothQuant column scales, cols floats on the device); false: not
    // supported (the engine then smooths through dequant_h, or not at all for a format with a plain dequant_i8)
    virtual bool dequant_i8_cm(const Mat &, const float * /*col_mul*/, int8_t * /*w8*/, float * /*row_scale*/, cudaStream_t) const {
        return false;
    }
    virtual bool has_dequant_i8_cm() const { return false; }
    // Device bytes per row of the data / aux arrays when rows are stored contiguously (a row range is then a Mat of its
    // own: p + r0 * row_bytes, aux + r0 * aux_row_bytes); 0 = not row-sliceable.
    virtual size_t row_bytes(int /*cols*/) const { return 0; }
    virtual size_t aux_row_bytes(int /*cols*/) const { return 0; }
    // rows [row0, row0 + rows) of m, in m's memory; throws when the format's rows are not contiguous
    Mat row_range(const Mat & m, int row0, int rows) const;
    // Optional kernel for max_matvec_cols() < n < the cuBLAS threshold; false = use dequant + GEMM.
    virtual bool gemm(const Mat &, const __half * /*x*/, __nv_bfloat16 * /*y*/, int /*n*/, cudaStream_t) const { return false; }
    // gemm() above is implemented (prefill dispatch, prefill_path.hpp); the native GEMMs need the m16n8 tensor-core shapes:
    // without them (Volta) prefill takes dequant + cuBLAS and short blocks the matvec
    virtual bool has_gemm() const { return fused_gemm_cols() > 0 && tqllm::has_mma_m16n8(); }
    // y [n][rows] F32 through the u4h-family GEMM (weights read once per 64 columns); false: no GEMM for this format
    virtual bool gemm_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const;
    // u4h kernel family id with an F32-output GEMM (u4h_family_gemm_f32), including the UD types that are not u4h_id()
    // formats (gemm_f32 above keeps u4h_id(), so engines that call it are unchanged)
    virtual int gemm_f32_id() const { return u4h_id(); }
    bool gemm_i8_f32(const Mat & m, const int8_t * xq, const float * xs, const int16_t * xsum, float * y, int n, cudaStream_t s, int mode) const;
    // gemm() also replaces the dequant + cuBLAS prefill up to this many columns (0: only below the cuBLAS threshold).
    virtual int fused_gemm_cols() const { return 0; }
    // gemm() with output rows ldy apart (y [n][ldy]); false: not supported.
    virtual bool gemm_ld(const Mat &, const __half *, __nv_bfloat16 *, int, int, cudaStream_t) const { return false; }
    // The format a stacked routed-expert bank of this GGUF type runs as (expert_weight_format): this one, or an expert view
    // of the same device layout in another basis (TQT: dense matrices in TQ4's rotated basis, experts in the plain basis
    // with kernels that rotate their inputs, tqt_experts.cu).
    virtual const WeightFormat * expert_format() const { return this; }
    // The runtime WeightFormat stored on Mat::fmt once this loader repacks an expert tensor (differs from `this` for
    // GGUF loaders such as Q4_K -> K4, IQ3_XXS -> IQ3X, UdqLoader -> Udq).
    virtual const WeightFormat * runtime_expert_format() const { return this; }
    // Non-row-sliceable expert formats may store one self-contained, fixed-size slot per payload.
    // On success load() uploads exactly slot_bytes at Mat::p and uses Mat::layout for the slot stride.
    virtual bool expert_slot_layout(uint32_t, int, int, size_t, size_t &) const { return false; }
    // Validates one already repacked slot payload before admitting an external prepacked file into the cache.
    virtual void validate_expert_slot(const char * /*slot*/, size_t /*bytes*/, int /*rows*/, int /*cols*/) const;
    // Throws a format-owned diagnostic when routed experts are unsupported on this GPU (AGENTS.md rule 14).
    virtual void check_expert_support() const;
    // Pre-warms format-owned routed-expert scratch for (rows, cols) on the current GPU outside graph capture.
    // slot_bytes: the bank's slot size, when it may need more than a uniform bank's (padded slots of several layouts).
    virtual void warm_expert_bank(int /*rows*/, int /*cols*/, size_t /*slot_bytes*/) const {}
    // Padded slots (GgufTensor::slot_bytes): the kernels run a slot of this layout.
    virtual bool expert_layout_supported(uint8_t /*layout*/) const { return false; }
    // Bytes of a padded slot just large enough for an expert of this layout; 0: the format has none.
    virtual size_t expert_layout_bytes(int /*rows*/, int /*cols*/, uint8_t /*layout*/) const { return 0; }
    // Throws when a kernel that finished found a padded slot whose content was not what the launch needed. Host-only.
    virtual void check_expert_slots() const {}
    // Row blocks of a composite matrix (non-null only for composite_format); each is a matrix of its own format.
    virtual const std::vector<Mat> * parts() const { return nullptr; }
};

inline bool a8_ws_fits(const void * ws, size_t cap, size_t need) noexcept {
    return need == 0u || (ws != nullptr && need <= cap);
}

// True when `m` is non-A8 or `ws[cap]` covers `m.fmt->a8_workspace_bytes(m, n, false)`.
inline bool a8_dense_ws_fits(const Mat & m, int n, const void * ws, size_t cap) {
    return !m.fmt || !m.fmt->has_a8() || a8_ws_fits(ws, cap, m.fmt->a8_workspace_bytes(m, n, false));
}

struct A8ExpertWsNeed {
    size_t act = 0;
    size_t extra = 0;
};

// Required activation and extra workspace bytes for routed-expert A8 projections (`up_fmt` / `down_fmt`)
// on `routes` (`paired`: 3-mat gate+up SwiGLU vs 2-mat up-only).
inline A8ExpertWsNeed a8_expert_ws_need(const WeightFormat * up_fmt, const WeightFormat * down_fmt,
                                        int in_dim, int ff_dim, const A8ExpertRoutes & routes, bool paired) {
    A8ExpertWsNeed out{};
    if (routes.tokens <= 0 || routes.topk <= 0) return out;
    const int64_t a64 = int64_t(routes.tokens) * int64_t(routes.topk);
    if (a64 > int64_t(std::numeric_limits<int>::max())) {
        const size_t big = std::numeric_limits<size_t>::max();
        return {big, big};
    }
    const int max_a = int(a64);
    if (up_fmt && up_fmt->has_expert_a8()) {
        out.act = std::max(out.act, up_fmt->expert_a8_act_bytes(in_dim, max_a, paired));
        out.extra = std::max(out.extra, up_fmt->expert_a8_extra_bytes(ff_dim, in_dim, routes, paired));
    }
    if (down_fmt && down_fmt->has_expert_a8()) {
        out.act = std::max(out.act, down_fmt->a8_act_bytes(ff_dim, max_a));
        out.extra = std::max(out.extra, down_fmt->expert_a8_extra_bytes(in_dim, ff_dim, routes, false));
    }
    return out;
}

// Base for WeightFormat implementations with contiguous row-major storage (p + r0 * row_bytes, aux + r0 * aux_row_bytes):
// inherits 1-row-aligned dequant_rows_h() with overflow-safe range, column-alignment, and aux-pointer validation.
struct ContiguousRowsWeightFormat : WeightFormat {
    static bool dequant_rows_strided(const WeightFormat & wf, const WeightFormat & stride_src,
                                     const Mat & m, __half * out, int row0, int nrows,
                                     int row_align, int min_col_align, cudaStream_t s);
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override;
};

// Format that loads GGUF type `gguf_type`, or null. The loaded Mat may point at a different (runtime) format,
// e.g. Q4_0 loads as W4S when every 128-group shares one scale.
const WeightFormat * weight_format(uint32_t gguf_type);
// weight_format(gguf_type)->expert_format(): what the shared expert banks (src/experts) load a routed-expert tensor with
const WeightFormat * expert_weight_format(uint32_t gguf_type);
// A resident K6 / K5 matrix (16-row multiple, 128-column multiple) rewritten in place as 16-row x 4-block tiles and switched to
// its tiled format: the same kernels and output bits, every warp load one contiguous run (GB10 decode matvec ~185 -> ~215
// GB/s). The tiled Mat is not row-sliceable and has no expert paths. false: format or shape without tiles (Mat unchanged).
bool tile_dense(Mat & m, cudaStream_t s = nullptr);
// Quantizes host BF16/F16 [rows, cols] into Q8E (dst_fmt == 0) or MXFP8 (dst_fmt == 1) using bounded device staging slabs.
Mat load_dense_requant(const void * raw_host, uint32_t src_type, int rows, int cols, int dst_fmt,
                       const std::function<void *(size_t)> & alloc_dev, cudaStream_t s = nullptr);
void register_weight_format(uint32_t gguf_type, std::unique_ptr<WeightFormat>);
// Replaces format `gguf_type` with wrap(old): the wrapper keeps the old format and forwards what it does not replace (plugin
// patches, plugin_format.hpp). Call before any model loads: matrices loaded earlier keep the old format.
void patch_weight_format(uint32_t gguf_type, const std::function<std::unique_ptr<WeightFormat>(std::unique_ptr<WeightFormat>)> & wrap);

// Row-concatenation of matrices of different formats (a fused group such as gate + up quantized to different types):
// null unless every part has a format with matvec_ld, all share cols and basis. The returned format owns the parts'
// descriptors (not their device memory) and must outlive the Mat from composite_mat().
std::unique_ptr<WeightFormat> composite_format(std::vector<Mat> parts);
Mat composite_mat(const WeightFormat & composite);

}  // namespace tqllm
