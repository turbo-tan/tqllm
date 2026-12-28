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

struct ScopedPfView {
    Ds41PrefillWork &pf;
    float *saved_h;
    float *saved_pre;
    int *saved_tk_counts;
    int *saved_tk_ids;
    uint8_t *saved_cand;
    ScopedPfView(Ds41PrefillWork &w, int off, int hc, int H, int idx_topk, bool shift_idx)
        : pf(w), saved_h(w.h), saved_pre(w.pre), saved_tk_counts(w.topk_counts),
          saved_tk_ids(w.topk_ids), saved_cand(w.cand) {
        if (off > 0) {
            pf.h += size_t(off) * size_t(hc) * size_t(H);
            pf.pre += size_t(off) * size_t(hc);
            if (shift_idx) {
                if (pf.topk_counts) pf.topk_counts += size_t(off);
                if (pf.topk_ids) pf.topk_ids += size_t(off) * size_t(idx_topk);
                if (pf.cand) pf.cand += size_t(off) * size_t(pf.cand_stride);
            }
        }
    }
    ~ScopedPfView() {
        pf.h = saved_h;
        pf.pre = saved_pre;
        pf.topk_counts = saved_tk_counts;
        pf.topk_ids = saved_tk_ids;
        pf.cand = saved_cand;
    }
    ScopedPfView(const ScopedPfView &) = delete;
    ScopedPfView &operator=(const ScopedPfView &) = delete;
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

struct Ds41SlabBump {
    uint8_t *base = nullptr;
    size_t cap = 0;
    size_t off = 0;

    void *alloc_bytes(size_t bytes) noexcept {
        const size_t aligned = ds41_align256(bytes);
        if (base && off + aligned <= cap) {
            void *out = base + off;
            off += aligned;
            return out;
        }
        return nullptr;
    }
    __half *alloc_half(size_t elems) noexcept {
        return static_cast<__half *>(alloc_bytes(elems * sizeof(__half)));
    }
    Ds41I8Mat try_dequant_i8(Ds41Cuda &e, const Mat &m) {
        const size_t saved = off;
        auto *w8 = static_cast<int8_t *>(alloc_bytes(size_t(m.rows) * size_t(m.cols)));
        auto *sw = static_cast<float *>(alloc_bytes(size_t(m.rows) * sizeof(float)));
        if (w8 && sw && e.dequant_to_i8(m, w8, sw)) return {w8, sw};
        off = saved;
        return {};
    }
    Ds41I8Mat try_dequant_oa_grouped_i8(Ds41Cuda &e, const Ds41Layer &w) {
        const int groups = e.cfg.o_groups;
        const int gw = e.cfg.n_heads * e.cfg.head_dim / groups, gr = e.cfg.o_lora_rank;
        const size_t g_elems = size_t(gr) * size_t(gw);
        const size_t saved = off;
        auto *w8 = static_cast<int8_t *>(alloc_bytes(size_t(groups) * g_elems));
        auto *sw = static_cast<float *>(alloc_bytes(size_t(groups) * size_t(gr) * sizeof(float)));
        bool ok = (w8 != nullptr && sw != nullptr);
        for (int g = 0; ok && g < groups; ++g)
            ok = e.dequant_to_i8(w.oa.groups[size_t(g)], w8 + size_t(g) * g_elems, sw + size_t(g) * size_t(gr));
        if (ok) return {w8, sw};
        off = saved;
        return {};
    }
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
    Ds41I8Mat ob_i8;
    Ds41I8Mat oa_i8;
    Ds41I8Mat qb_i8;
    Ds41I8Mat qa_i8;
    Ds41I8Mat kv_i8;
};

void run_prefill_attn_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int local_layer, int wpos, int n,
                               int attn_chunk, Ds41PrefillWork &pf, Ds41SuperSubProf *sub_prof = nullptr,
                               Ds41CkvF16Cache *ckv_f16 = nullptr,
                               const Ds41AttnLayerCache *layer_cache = nullptr);
void run_prefill_attn_kv_only(Ds41Cuda &e, const Ds41Layer &w, int l, int local_layer, int wpos, int n,
                              int attn_chunk, Ds41PrefillWork &pf, int write_swa_from, bool write_compress,
                              Ds41SuperSubProf *sub_prof = nullptr,
                              const Ds41AttnLayerCache *layer_cache = nullptr);
void run_prefill_float_moe_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int wpos, int n, Ds41PrefillWork &pf);
void run_prefill_shared_expert_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int n, int attn_chunk,
                                        Ds41PrefillWork &pf, const A8Act *shared_a8 = nullptr);
void run_prefill_shared_expert_whole(Ds41Cuda &e, const Ds41Layer &w, int l, int total,
                                     const __half *whole_xh, float *whole_y, Ds41PrefillWork &pf,
                                     const A8Act *shared_a8 = nullptr);
bool ds41_want_prefill_cpu_lane(const Ds41Cuda &e, int local_layer, int n_tokens, bool allow_cpu_lane,
                                bool layer_borrowed);
void run_prefill_routed_moe_lots(Ds41Cuda &e, int l, int local_layer, int wpos, int n_tokens, uint32_t cached,
                                 bool allow_cpu_lane, const int *routed_ids, const __half *src_xh,
                                 __nv_bfloat16 *down_b_dst, float *y_dst, const float *weights_dst,
                                 Ds41PrefillWork &pf, Ds41PrefillBorrow &borrow, Ds41CancelGate &gate,
                                 bool &xh_d2h_pending, const A8Act *shared_a8 = nullptr);

}  // namespace tqllm
