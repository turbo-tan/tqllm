// Multi-query attention with per-query key ranges and an optional sliding window / ring cache (drafters: DFlash2,
// DSpark), head_dim 128 or 256. In core so components (src/spec) can use it.
#include <cuda_bf16.h>
#include <stdexcept>

#include "attention_gen.cuh"
#include "attention_gen_kernels.cuh"
#include "device_caps.hpp"
using namespace tqllm_attn_gen;

namespace tqllm_cuda {

int attention_gen_partial_floats(int heads, int context, int nq) {
    return nq * heads * ((context + gen_chunk<128>() - 1) / gen_chunk<128>()) * (128 + 2);
}

void attention_gen128(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, const int * dpos, int nq, int max_seq, int h, int kh, float scale, bool causal,
                      int window, cudaStream_t s, int ring) {
    if (h % kh || h / kh > gen_maxg<128>()) throw std::invalid_argument("attention_gen128: <= 16 query heads per KV head");
    constexpr int CH = gen_chunk<128>();
    if (ring && (window <= 0 || ring % CH || ring < window + nq + CH))
        throw std::invalid_argument("attention_gen128: ring needs a window, ring % 64 == 0, ring >= window + nq + 64");
    const int nsplit = ring ? (window + nq + CH - 1) / CH + 1 : (max_seq + CH - 1) / CH;
    if (!causal && nq >= 2 && tqllm::has_bf16()) {
        if (const int nsplit_tc = attention_gen128_noncausal_tc(q, kc, vc, part, dpos, nq, h, kh, nsplit, scale, window, ring, s);
            nsplit_tc > 0) {
            attn_gen_merge_k<128><<<dim3(h, nq), 128, 0, s>>>(part, y, nsplit_tc, h);
            return;
        }
    }
    // Causal target decoding and verification must use the same reduction at every batch width.
    const int g = h / kh, q_per = 32 / g;
    if (!causal && q_per > 1) {
        const int nz = (nq + q_per - 1) / q_per;
        attn_gen_mq_k<128><<<dim3(kh, nsplit, nz), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit,
                                                                causal ? 1 : 0, window, ring);
    } else
        attn_gen_split_k<128><<<dim3(kh, nsplit, nq), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit,
                                                                   causal ? 1 : 0, window, ring);
    attn_gen_merge_k<128><<<dim3(h, nq), 128, 0, s>>>(part, y, nsplit, h);
}

// Multi-query form of attention_gen128 for causal prefill chunks: one CTA serves q_per query rows of a KV head, so each K/V chunk is
// read once per q_per queries instead of once per query. Same partials and merge as attention_gen128; the reduction order differs
// from the per-query kernel, so callers that must match single-token decode bit for bit keep attention_gen128.
void attention_gen128_mq(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                         float * part, const int * dpos, int nq, int max_seq, int h, int kh, float scale, cudaStream_t s) {
    if (h % kh || h / kh > GEN_MAXG) throw std::invalid_argument("attention_gen128_mq: <= 8 query heads per KV head");
    constexpr int CH = gen_chunk<128>();
    const int nsplit = (max_seq + CH - 1) / CH, g = h / kh, q_per = 32 / g, nz = (nq + q_per - 1) / q_per;
    attn_gen_mq_k<128><<<dim3(kh, nsplit, nz), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit, 1, 0, 0);
    attn_gen_merge_k<128><<<dim3(h, nq), 128, 0, s>>>(part, y, nsplit, h);
}

void attention_gen128_multi(const __nv_bfloat16 * q, const __nv_bfloat16 * const * kc_ptrs,
                            const __nv_bfloat16 * const * vc_ptrs, __nv_bfloat16 * y, float * part,
                            int q_seq_stride, int part_seq_stride, const int * dpos, int nq, int max_seq,
                            int h, int kh, float scale, bool causal, int window, int S,
                            cudaStream_t s, int ring) {
    if (S <= 0) return;
    if (h % kh || h / kh > gen_maxg<128>()) throw std::invalid_argument("attention_gen128_multi: <= 16 query heads per KV head");
    constexpr int CH = gen_chunk<128>();
    if (ring && (window <= 0 || ring % CH || ring < window + nq + CH))
        throw std::invalid_argument("attention_gen128_multi: ring needs a window, ring % 64 == 0, ring >= window + nq + 64");
    const int nsplit = ring ? (window + nq + CH - 1) / CH + 1 : (max_seq + CH - 1) / CH;
    if (!causal && nq >= 2 && tqllm::has_bf16()) {
        if (const int nsplit_tc = attention_gen128_noncausal_tc(q, nullptr, nullptr, part, dpos, nq, h, kh, nsplit,
                                                                scale, window, ring, s, kc_ptrs, vc_ptrs,
                                                                q_seq_stride, part_seq_stride, S);
            nsplit_tc > 0) {
            attn_gen_merge_multi_k<128><<<dim3(h, nq, S), 128, 0, s>>>(part, y, q_seq_stride, part_seq_stride, nsplit_tc, h);
            return;
        }
    }
    const int g = h / kh, q_per = 32 / g;
    if (!causal && q_per > 1) {
        const int nz = (nq + q_per - 1) / q_per;
        attn_gen_mq_multi_k<128><<<dim3(kh, nsplit, nz * S), 128, 0, s>>>(
            q, kc_ptrs, vc_ptrs, part, q_seq_stride, part_seq_stride, dpos, nq, h, kh, scale, nsplit, 0, window, ring, nz);
    } else {
        attn_gen_split_multi_k<128><<<dim3(kh, nsplit, nq * S), 128, 0, s>>>(
            q, kc_ptrs, vc_ptrs, part, q_seq_stride, part_seq_stride, dpos, nq, h, kh, scale, nsplit, causal ? 1 : 0, window, ring);
    }
    attn_gen_merge_multi_k<128><<<dim3(h, nq, S), 128, 0, s>>>(part, y, q_seq_stride, part_seq_stride, nsplit, h);
}

void attention_gen256(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, const int * dpos, int nq, int max_seq, int h, int kh, float scale, bool causal,
                      cudaStream_t s) {
    if (h % kh || h / kh > gen_maxg<256>()) throw std::invalid_argument("attention_gen256: <= 8 query heads per KV head");
    const int nsplit = (max_seq + gen_chunk<256>() - 1) / gen_chunk<256>();
    attn_gen_split_k<256><<<dim3(kh, nsplit, nq), 128, 0, s>>>(q, kc, vc, part, dpos, nq, h, kh, scale, nsplit,
                                                               causal ? 1 : 0, 0, 0);
    attn_gen_merge_k<256><<<dim3(h, nq), 256, 0, s>>>(part, y, nsplit, h);
}

int attention_gen256_partial_floats(int heads, int context, int nq) {
    return nq * heads * ((context + gen_chunk<256>() - 1) / gen_chunk<256>()) * (256 + 2);
}

void attention_merge256(const float * part, __nv_bfloat16 * y, int nsplit, int heads, int nq, cudaStream_t s) {
    attn_gen_merge_k<256><<<dim3(heads, nq), 256, 0, s>>>(part, y, nsplit, heads);
}

}  // namespace tqllm_cuda
