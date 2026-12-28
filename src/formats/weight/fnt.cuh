#pragma once
// Trellis expert kernels (FNT: fnt.cu / fnt_g512.cu / fnt_g768.cu; the TQT expert view: tqt_experts.cu; templates in fnt_kernels.cuh).
// A matrix: w = streams [rows][cols / 128][kb * 8 B], sc = FP16 scales [rows][cols / group]; inputs and outputs in the plain
// basis (the kernels rotate the inputs themselves). Codes: FNT-k (kb 2..7, group 640 or 512; kb 2..5, group 768), FNT-kX (mix: the 5 blocks of
// each 640-group also mixed, fnt_kernels.cuh mix5; group 640 only), TQT (kb 8, group 128: tqt-c2-v1, 18-bit window).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace tqllm_cuda {
struct Trellis {
    int kb = 4;
    int group = 640;
    bool mix = false;
    // Expert slots that carry their own rate (fnt_slots.hpp): kb 0, group 512 or 768; w / wb are the banks (no scale pointers),
    // `stride` the bytes per slot and at / at_b the slots' byte offsets on the device (null: slot * stride).
    size_t stride = 0;
    const uint64_t * at = nullptr, * at_b = nullptr;
    bool slots() const { return kb == 0; }
};
// stacked experts [experts * rows][cols], ids [n * topk] (null: expert 0), y [n * topk][rows]
void fnt_expert_matvec(Trellis, const void * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                       int experts, const int * ids, int n, int topk, bool per_expert, cudaStream_t);
void fnt_expert_matvec_rot(Trellis, const void * w, const __half * sc, const __half * xr, __nv_bfloat16 * y, int rows, int cols,
                           int experts, const int * ids, int n, int topk, bool per_expert, cudaStream_t);
// paired gate + up in one launch: stages and rotates x once in shared memory (bit-identical to two fnt_expert_matvec calls)
void fnt_expert_matvec2(Trellis, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * x,
                        __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t);
void fnt_expert_matvec2_swiglu(Trellis, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * x,
                               __half * yh, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t);
void fnt_expert_matvec2_rot(Trellis, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * xr,
                            __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t);
void fnt_matvec_f32(Trellis, const void * w, const __half * sc, const __half * x, float * y, int rows, int cols, int n, cudaStream_t);
// fnt_matvec_f32 on inputs rotated by fnt_rot128_rows, the weights read once per 8 rows of x (bit-identical; 128-weight groups, sm_80+)
void fnt_matvec_f32_rot(Trellis, const void * w, const __half * sc, const __half * xr, float * y, int rows, int cols, int n, cudaStream_t);
// dedup map (quant_kernels.cuh kDedupStride layout): per column the numbers of fnt_expert_matvec (bit-identical)
void fnt_expert_dedup(Trellis, const void * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                      const int * dmap, int groups, cudaStream_t);
void fnt_expert_dedup_rot(Trellis, const void * w, const __half * sc, const __half * xr, __nv_bfloat16 * y, int rows, int cols,
                          const int * dmap, int groups, cudaStream_t);
void fnt_expert_dedup2(Trellis, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * x,
                       __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, cudaStream_t);
void fnt_expert_dedup2_rot(Trellis, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * xr,
                           __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, cudaStream_t);
// moe_group lists (counts [experts], groups [experts][capacity]); per column the numbers of fnt_expert_matvec
void fnt_expert_grouped(Trellis, const void * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                        const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert, cudaStream_t);
void fnt_rot128_rows(const __half * x, __half * xr, int rows, int cols, cudaStream_t);
// fused BF16-input SwiGLU -> FP16 -> 128-Hadamard rotation (bit-identical to fn_swiglu_bf16_h + fnt_rot128_rows)
void fnt_swiglu_bf16_h_rot128(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * xr, int rows, int cols, cudaStream_t);
void fnt_expert_grouped_rot(Trellis, const void * w, const __half * sc, const __half * xr, __nv_bfloat16 * y, int rows, int cols,
                            const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert, cudaStream_t);
// fused pre-rotated gate + up + BF16-rounded SwiGLU into y [assignments][rows] FP16 (bit-identical to two grouped_rot + grouped swiglu)
void fnt_expert_grouped_gateup_rot(Trellis, const void * wg, const __half * scg, const void * wu, const __half * scu,
                                   const __half * xr, __half * y, int rows, int cols,
                                   const int * counts, const int * groups, int capacity, int experts, int topk, cudaStream_t);
// FP16 [rows][cols] in the plain basis
void fnt_dequant_h(Trellis, const void * w, const __half * sc, __half * out, int rows, int cols, cudaStream_t);
// Volta Tensor-Core MoE prefill pass (rotates nothing for weights, uses rotated xr + cublasGemmBatchedEx).
bool fnt_volta_prefill_pass(void * cublas_handle,
                            Trellis cg, const void * wg, const __half * scg,
                            Trellis cu, const void * wu, const __half * scu,
                            Trellis cd, const void * wd, const __half * scd,
                            const __half * xr, __nv_bfloat16 * ed,
                            int ff, int h, int topk,
                            const int * counts_host, const int * groups_dev, int cap, int W, cudaStream_t s);
}
