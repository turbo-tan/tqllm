#include "kv_tq3_attn.cuh"  // split from kv_tq3.cu: attention with Tq3 keys, every V codec

namespace tqllm_cuda {
TQ_KV_K(kvc::Tq3);

void tq3_blk_merge(const __nv_bfloat16 * q, const uint8_t * k, const uint8_t * v, const float * part, const int * dseq0,
                   const int * par, int nq, int h, int kh, float scale, int nsplit, int pstride, __nv_bfloat16 * y, cudaStream_t s) {
    blk_merge<kvc::Tq3, kvc::Tq3>(q, k, v, part, dseq0, par, nq, h, kh, scale, nsplit, pstride, y, s);
}
void tq3_inverse(__nv_bfloat16 * y, int nq, int h, cudaStream_t s) { inverse_v<kvc::Tq3>(y, nq, h, s); }
}  // namespace tqllm_cuda
