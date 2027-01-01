#pragma once
// QSA selected attention on BF16 K/V rows (kv_qsa.cu): the indexer's chosen positions in, attention out.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace tqllm_cuda {

struct QsaDeviceSelection {
    const int32_t * positions = nullptr;
    const uint8_t * valid = nullptr;
    int width = 0;
};

void qsa_set_split(int splits);  // TQFN_QSA_SPLIT override: S > 1 splits decode attention over the selected positions (numeric)
void qsa_set_split_grouped(bool on);  // false: the split decode attention per query head (tests: the grouped kernel's reference)
void qsa_set_tc(int on);  // 0: scalar instead of tensor-core prefill selected attention (12 heads per kv head, dim 256)
void qsa_reserve_split_scratch();  // allocate the split-attention scratch now (start-up)
void qsa_attention_direct(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                          const QsaDeviceSelection & selected, float * output, int tokens, int first_cells,
                          int heads, int kv_heads, int dim, cudaStream_t, int block = 0);  // block: KvSelected::block

// Same results as qsa_attention_direct, K/V rows read once per kv head: scores [tokens][heads][width] and inv
// [tokens][heads] are caller scratch.
// Causal dense attention on the tensor-core prefill kernel (query t sees cells 0 .. first_cells + t - 1): the numerics of the
// selected prefill path, so a prompt's first top-k tokens are computed as its later ones. false: shape not covered.
bool qsa_attention_dense_tc(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values, float * output,
                            int tokens, int first_cells, int heads, int kv_heads, int dim, cudaStream_t);
bool qsa_tc_ok(int heads, int kv_heads, int dim);
void qsa_attention_grouped(const float * query, const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                           const QsaDeviceSelection & selected, float * scores, float * inv, float * output, int tokens,
                           int first_cells, int heads, int kv_heads, int dim, cudaStream_t, bool any_host = false);

enum class QsaKvKind : int { Bf16 = 0, Q8 = 1, Q4 = 2 };

void qsa_quantize_kv(const __nv_bfloat16 * k_bf16, const __nv_bfloat16 * v_bf16, void * k_dst, void * v_dst,
                     int kv_heads, int dim, int n, int pos0, QsaKvKind k_kind, QsaKvKind v_kind,
                     cudaStream_t stream, const int * d_pos = nullptr,
                     __nv_bfloat16 * dense_k = nullptr, __nv_bfloat16 * dense_v = nullptr, int dense_cap = 0);

struct QsaQuantKvMulti {
    static constexpr int kMax = 32;
    int count = 0, off[kMax] = {}, n[kMax] = {}, pos[kMax] = {}, dense_cap[kMax] = {};
    void * k_dst[kMax] = {}, * v_dst[kMax] = {};
    __nv_bfloat16 * dense_k[kMax] = {}, * dense_v[kMax] = {};
    const int * d_pos = nullptr;
};
void qsa_quantize_kv_multi(const __nv_bfloat16 * k_bf16, const __nv_bfloat16 * v_bf16, const QsaQuantKvMulti & seqs,
                           int kv_heads, int dim, QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream);

void qsa_attention_selected_fmt(const float * query, const void * keys, const void * values,
                                const QsaDeviceSelection & selected, float * scores, float * inv, float * output,
                                int tokens, int first_cells, int heads, int kv_heads, int dim,
                                QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream, int block = 0);

bool qsa_attention_dense_tc_fmt(const float * query, const void * keys, const void * values, float * output,
                                int tokens, int first_cells, int heads, int kv_heads, int dim,
                                QsaKvKind k_kind, QsaKvKind v_kind, cudaStream_t stream);

}  // namespace tqllm_cuda
