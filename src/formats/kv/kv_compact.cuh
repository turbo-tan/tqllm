#pragma once
// TqCache compaction of old K/V blocks (kv_compact.cu).
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kv_records.hpp"

namespace tqllm_cuda {
// TqCache compaction (src/formats/kv/kv_compact.cu). q_ring_write: the n query rows at positions *dpos0.. into a ring of
// ring_rows rows of `width` values. kv_compact_block: an old block of nb tq3 rows (hk / hv, any device-visible memory)
// -> m stand-in rows at row0 of ck / cv / cb, fitted to r_used ring queries; scratch of kv_compact_scratch_bytes.
void q_ring_write(const __nv_bfloat16 * q, int n, int width, const int * dpos0, int ring_rows, __nv_bfloat16 * ring,
                  cudaStream_t);
size_t kv_compact_scratch_bytes(int nb, int nq_rows, int m_max, int kvh);
// top-m of a block's key masses on the device (score desc, index asc), sel ascending; nb <= 8192
void kv_topm_select(const float * mass, int nb, int m, int succ, int * sel, cudaStream_t);
void kv_compact_block(const void * hk, const void * hv, KvCodec kcodec, KvCodec vcodec, int nb, int kvh, int heads, const __nv_bfloat16 * ring,
                      int r_used, float scale, int m, int row0, KvStandIn256 * ck, KvStandIn256 * cv, float * cb,
                      void * scratch, cublasHandle_t blas, cusolverDnHandle_t sol, cudaStream_t, int iters = 10,
                      float ridge = 1e-3f, int succ = 0, int ring_rows = 0,
                      int ring_end = 0,  // ring_rows > 0: ring written at position % ring_rows, newest row before ring_end
                      int solve = 0);    // value solve: 0 auto (nq x nq when nq < m), 1 m x m, 2 nq x nq
}  // namespace tqllm_cuda
