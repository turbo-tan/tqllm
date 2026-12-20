#pragma once

#include "ds41_cuda_impl.hpp"

#include <chrono>
#include <cstddef>

namespace tqllm {

struct ScopedInputHalf {
    __half *&ptr;
    size_t &elems;
    __half *saved_ptr;
    size_t saved_elems;
    ScopedInputHalf(__half *&p, size_t &e, __half *alt, size_t alt_e)
        : ptr(p), elems(e), saved_ptr(p), saved_elems(e) {
        if (alt && alt_e > e) { ptr = alt; elems = alt_e; }
    }
    ~ScopedInputHalf() { ptr = saved_ptr; elems = saved_elems; }
};

struct Ds41SuperSubProf {
    double super_h2d_ms = 0.0;
    double engram_ms = 0.0;
    double attn_pre_ms = 0.0;
    double attn_dq_ms = 0.0;
    double attn_qb_ms = 0.0;
    double attn_mqa_ms = 0.0;
    double attn_out_ms = 0.0;
    double shared_exp_ms = 0.0;
    double super_d2h_ms = 0.0;
    double routed_moe_ms = 0.0;
};

struct Ds41CkvF16Cache {
    __half *buf = nullptr;
    int cap_rows = 0;
    int src = -1;
    int valid_rows = 0;
};

struct Ds41AttnLayerCache {
    int *topk_ids = nullptr;
    int *topk_counts = nullptr;
    const __half *ob_dq = nullptr;
    const __half *const *oa_dq = nullptr;
    bool oa_dq_contiguous = false;
    const __half *qb_dq = nullptr;
    const __half *qa_dq = nullptr;
    const __half *kv_dq = nullptr;
};

void ds41_dequant_oa_groups(const Ds41Config &cfg, const Ds41Layer &w, cudaStream_t s,
                            const std::function<__half *(size_t)> &alloc_dq,
                            std::vector<const __half *> &oa_dq, bool &oa_dq_contiguous,
                            bool allow_partial);
void run_prefill_attn_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int local_layer, int wpos, int n,
                               int attn_chunk, Ds41PrefillWork &pf, Ds41SuperSubProf *sub_prof = nullptr,
                               Ds41CkvF16Cache *ckv_f16 = nullptr,
                               const Ds41AttnLayerCache *layer_cache = nullptr);
void run_prefill_float_moe_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int wpos, int n, Ds41PrefillWork &pf);
void run_prefill_shared_expert_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int n, int attn_chunk,
                                        Ds41PrefillWork &pf, const __half *xh_in = nullptr,
                                        float *y_out = nullptr, const float *x_f32 = nullptr);
void run_prefill_shared_expert_whole(Ds41Cuda &e, const Ds41Layer &w, int l, int total,
                                     const __half *whole_xh, float *whole_y, Ds41PrefillWork &pf);
void run_prefill_routed_moe_lots(Ds41Cuda &e, int l, int local_layer, int wpos, int n_tokens, uint32_t cached,
                                 bool allow_cpu_lane, const int *routed_ids, const __half *src_xh,
                                 __nv_bfloat16 *down_b_dst, float *y_dst, const float *weights_dst,
                                 Ds41PrefillWork &pf, Ds41PrefillBorrow &borrow, Ds41CancelGate &gate,
                                 bool &xh_d2h_pending);

}  // namespace tqllm
