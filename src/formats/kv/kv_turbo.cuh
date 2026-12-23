#pragma once
// Turbo3 / Turbo4 K/V caches, head_dim 256: records, cache writers (kv_write.cu) and attention (kv_attn256.cu). Used by the
// KvFormats of kv_turbo.cpp.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tqllm_cuda {
// Turbo3 V cache record for one (position, kv head) of a head_dim-256 cache: GGML TURBO3_0 math (per 128 values:
// norm, sign flip + WHT rotation, 8-centroid codebook, corrected FP16 norm) in a layout made for the verify kernel.
// 32-value chunk c (dims 32c .. 32c + 31) is 96 bits in w[3c .. 3c + 2]; dim 32c + 8j + l (l = 0..7, j = 0..3) is
// the 3-bit field at bit 12 l + 3 j of the chunk. Field = (positive << 2) | rank, value = +-centroid_mag[rank] * norm
// (GGML index i: positive = i >= 4, rank = positive ? i - 4 : 3 - i).
struct Turbo3V256 {
    __half norm[2];  // per 128-value half
    uint32_t w[24];
};
static_assert(sizeof(Turbo3V256) == 100);

// Turbo4 K cache record for one (position, kv head), head_dim 256: per 128 values the Turbo3 rotation (sign flip,
// WHT, sign flip) of the unit vector, a 16-level codebook stored as int8 levels {6,18,31,44,58,75,96,127}
// x sign, and a corrected FP16 scale (value = level * scale in the rotated basis; ||k|| preserved). Nibble =
// (negative << 3) | rank. Word 4 kb + t (kb = 32-dim block, t = 0..3): low 16 bits dims 32 kb + 4t .. +3,
// high 16 bits dims 32 kb + 16 + 4t .. +3 (one word = one lane's int8 MMA operand pair).
struct Turbo4K256 {
    __half scale[2];
    uint32_t w[32];
};
static_assert(sizeof(Turbo4K256) == 132);
void cache_write_multi_q8_turbo3v(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, int8_t * kc,
                                  __half * ksc, Turbo3V256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t);
// Quality experiments: quantise -> dequantise n rows of K or V (row i at x + i * ts) in place with a KV format:
// 1 = Turbo3, 2 = Turbo4 (int8 16-level), 3 = llama.cpp-tq3 TQ3_0 (32-value blocks). Other modes: no-op.
void kv_fakequant(__nv_bfloat16 * x, int ts, int n, int kvheads, int dim, int mode, cudaStream_t);
// Turbo4 K + Turbo4 V (V records use the PV layout described in kv_write.cu).
void cache_write_multi_t4kv(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Turbo4K256 * kc,
                            Turbo4K256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t);
// QSA rows of a chain verify block on the turbo KV formats (one-part attention): a row whose split point is >= from
// attends to its selected blocks, then the positions from its split point to itself. kind: 0 int8 K + Turbo3 V (ksc:
// the K scales), 1 Turbo4 K + Turbo3 V, 2 Turbo4 K + Turbo4 V
void attention_ctv_qsa(int kind, const __nv_bfloat16 * q, const void * kc, const void * vc, const __half * ksc, __nv_bfloat16 * y,
                       float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit, cudaStream_t,
                       const int32_t * sel, int from, bool mixed);
void attention_mq256_t4kv(const __nv_bfloat16 * q, const Turbo4K256 * kc, const Turbo4K256 * vc, __nv_bfloat16 * y,
                          float * part, const int * dseq0, int nq, int heads, int kvheads, float scale, int nsplit,
                          cudaStream_t, int query_offset = 0);
// Prefill form: all nq queries of a chunk in one launch (FA-style, 128 rows per block, K/V tiles decoded once per
// block); nsplit and part are used only by the old path (TQLLM_PREFILL_ATTN_OLD=1).
void attention_mq256_t4kv_prefill(const __nv_bfloat16 * q, const Turbo4K256 * kc, const Turbo4K256 * vc,
                                  __nv_bfloat16 * y, float * part, const int * dseq0, int nq, int heads, int kvheads,
                                  float scale, int nsplit, cudaStream_t);
void cache_write_multi_t4k_turbo3v(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Turbo4K256 * kc,
                                   Turbo3V256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t);
void attention_mq256_t4k_turbo3v(const __nv_bfloat16 * q, const Turbo4K256 * kc, const Turbo3V256 * vc,
                                 __nv_bfloat16 * y, float * part, const int * dseq0, int nq, int heads, int kvheads,
                                 float scale, int nsplit, cudaStream_t, int query_offset = 0);
void attention_mq256_q8_turbo3v(const __nv_bfloat16 * q, const int8_t * kc, const Turbo3V256 * vc, const __half * ksc,
                               __nv_bfloat16 * y, float * part, const int * dseq0, int nq, int heads, int kvheads,
                               float scale, int nsplit, cudaStream_t, int query_offset = 0);
}  // namespace tqllm_cuda
