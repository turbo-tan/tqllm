#include "ds41_cuda_impl.hpp"
#include "ds41_cuda_prefill_internal.hpp"
#include "ds41_dspark.hpp"

#include "common_kernels.cuh"
#include "device_free_cuda.hpp"
#include "ds41_kernels.cuh"
#include "host_tier_attach.hpp"
#include "host_tier_rebalance.hpp"
#include "moe_common.cuh"
#include "prefill_observer_cuda.hpp"
#include "quant_kernels.cuh"
#include "tp_comm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <type_traits>

namespace tqllm {
using namespace tqllm_cuda;

namespace {
void swiglu_clamp_rows(const float *g, const float *u, float *out, int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        ds41_swiglu_clamp_f32_to_f32(g + size_t(d) * width, u + size_t(d) * width, out + size_t(d) * width,
                                     nd * width, limit, s);
    }
}
void swiglu_clamp_rows_half(const float *g, const float *u, __half *out, int rows, int width, float limit, cudaStream_t s) {
    if (rows <= 0 || width <= 0) return;
    const int step = std::max(1, std::numeric_limits<int>::max() / width);
    for (int d = 0; d < rows; d += step) {
        const int nd = std::min(step, rows - d);
        ds41_swiglu_clamp_f32_to_half(g + size_t(d) * width, u + size_t(d) * width, out + size_t(d) * width,
                                      nd * width, limit, s);
    }
}

void project_attn_xh(Ds41Cuda &e, const Mat &mat, bool pre_i8, Ds41I8Mat mat_i8, bool fly_i8, const __half *mat_dq,
                     const float *y_in, const __half *xh_in, float *out, int n,
                     const int8_t *shared_x8 = nullptr, const float *shared_sx = nullptr) {
    if (pre_i8 && e.project_i8_prequant(mat, mat_i8, y_in, xh_in, out, n, shared_x8, shared_sx)) return;
    if (fly_i8 && e.project_i8_on_the_fly(mat, y_in, xh_in, out, n, shared_x8, shared_sx)) return;
    if (mat_dq && mat.fmt && n > mat.fmt->max_matvec_cols()) {
        const float one = 1.f, zero = 0.f;
        const cublasStatus_t st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, mat.rows, n, mat.cols, &one,
                                               mat_dq, CUDA_R_16F, mat.cols, xh_in, CUDA_R_16F, mat.cols, &zero,
                                               out, CUDA_R_32F, mat.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("deepseek41: pre-dequantized attn GEMM failed with status " + std::to_string(st));
        return;
    }
    e.project_with_half_in(mat, y_in, xh_in, out, n);
}

void run_prefill_compress(Ds41Cuda &e, const Ds41Layer &w, int l, const float *freq, int wpos, int n, int attn_chunk,
                          Ds41PrefillWork &pf) {
    const int H = e.cfg.hidden, D = e.cfg.head_dim, heads = e.cfg.n_heads, ik_dim = e.cfg.indexer_head_dim;
    const size_t eff_q = size_t(std::min(n, attn_chunk)) * size_t(heads) * size_t(D);
    const bool fit_comp = size_t(n) * size_t(2 * D) <= eff_q && size_t(n) * size_t(std::max(D, ik_dim)) <= eff_q;
    if (fit_comp) {
        e.compress_into(w, l, freq, wpos, n, pf.y, pf.q, pf.attended, pf.q + size_t(n) * size_t(D), pf.attended, pf.xh);
    } else {
        for (int d = 0; d < n; d += e.chunk) {
            const int nd = std::min(e.chunk, n - d);
            e.compress_into(w, l, freq, wpos + d, nd, pf.y + size_t(d) * size_t(H),
                            e.comp_values, e.comp_gates, e.latent, e.ik, pf.xh + size_t(d) * size_t(H));
        }
    }
}

}  // namespace

void run_prefill_attn_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int local_layer, int wpos, int n,
                               int attn_chunk, Ds41PrefillWork &pf, Ds41SuperSubProf *sub_prof,
                               Ds41CkvF16Cache *ckv_f16, const Ds41AttnLayerCache *layer_cache) {
    using Clock = std::chrono::steady_clock;
    auto sub_lap = [&](Clock::time_point &tp, double &acc) {
        if (!sub_prof) return;
        e.synchronize();
        const auto now = Clock::now();
        acc += std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
    };
    Clock::time_point t_sub = sub_prof ? Clock::now() : Clock::time_point{};
    const int H = e.cfg.hidden, D = e.cfg.head_dim, heads = e.cfg.n_heads;
    const int ratio = e.cfg.compress_ratios[l], source = e.cfg.kv_src_of[l], rd = e.cfg.rope_dim;
    const float *freq = ratio ? e.compressed_freq : e.window_freq;
    e.prepare_into(w.attn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n, false, pf.xh, pf.h_ss);
    const bool qa_pre_i8 = layer_cache && layer_cache->qa_i8 && w.qa.mat.fmt && n > w.qa.mat.fmt->max_matvec_cols();
    const bool kv_pre_i8 = layer_cache && layer_cache->kv_i8 && w.kv.mat.fmt && n > w.kv.mat.fmt->max_matvec_cols();
    const bool qa_fly_i8 = !qa_pre_i8 && !(layer_cache && layer_cache->qa_dq) && e.dense_i8_ready(w.qa.mat, n);
    const bool kv_fly_i8 = !kv_pre_i8 && !(layer_cache && layer_cache->kv_dq) && e.dense_i8_ready(w.kv.mat, n);
    const bool qa_i8_any = qa_pre_i8 || qa_fly_i8;
    const bool kv_i8_any = kv_pre_i8 || kv_fly_i8;
    const int8_t *shared_x8 = nullptr;
    const float *shared_sx = nullptr;
    if ((qa_i8_any || kv_i8_any) && e.i8_gemm && pf.xh &&
        (!qa_i8_any || w.qa.mat.cols == H) && (!kv_i8_any || w.kv.mat.cols == H)) {
        const bool want_big_x8 = (qa_i8_any && kv_i8_any) || n > e.i8_gemm->max_tok();
        if (want_big_x8 && e.i8_ext_sx && size_t(n) <= e.i8_ext_sx_cap &&
            size_t(n) * size_t(H) <= e.input_half_elems * sizeof(__half)) {
            auto *x8 = reinterpret_cast<int8_t *>(e.input_half);
            tqllm_cuda::int8_quant_rows(pf.xh, n, H, H, x8, e.i8_ext_sx, e.s());
            shared_x8 = x8;
            shared_sx = e.i8_ext_sx;
        } else if (qa_i8_any && kv_i8_any && n <= e.i8_gemm->max_tok() &&
                   size_t(n) * size_t(H) <= e.i8_gemm->max_x()) {
            e.i8_gemm->quant_x(pf.xh, H, n, H, e.s());
            shared_x8 = e.i8_gemm->x8();
            shared_sx = e.i8_gemm->sx();
        }
    }
    project_attn_xh(e, w.qa.mat, qa_pre_i8, layer_cache ? layer_cache->qa_i8 : Ds41I8Mat{}, qa_fly_i8,
                    layer_cache ? layer_cache->qa_dq : nullptr, pf.y, pf.xh, pf.qr, n, shared_x8, shared_sx);
    common::rmsnorm(pf.qr, w.qa_norm, pf.qr, nullptr, e.cfg.q_lora_rank, e.cfg.rms_eps, e.s(), n);
    project_attn_xh(e, w.kv.mat, kv_pre_i8, layer_cache ? layer_cache->kv_i8 : Ds41I8Mat{}, kv_fly_i8,
                    layer_cache ? layer_cache->kv_dq : nullptr, pf.y, pf.xh, pf.kv, n, shared_x8, shared_sx);
    common::rmsnorm(pf.kv, w.kv_norm, pf.kv, nullptr, D, e.cfg.rms_eps, e.s(), n);
    ds41_rope_tail(pf.kv, 1, D, rd, freq, wpos, 1, false, n, e.s());
    if (e.reference_quant) ds41_fp8_round(pf.kv, n, D, e.s());

    if (e.cfg.is_kv_source(l)) run_prefill_compress(e, w, l, freq, wpos, n, attn_chunk, pf);

    int *tk_ids = (layer_cache && layer_cache->topk_ids) ? layer_cache->topk_ids : pf.topk_ids;
    int *tk_counts = (layer_cache && layer_cache->topk_counts) ? layer_cache->topk_counts : pf.topk_counts;
    if (e.cfg.is_topk_source(l)) {
        const Ds41IndexScratch idx_sc{
            pf.q, pf.q ? size_t(pf.attn_chunk) * size_t(heads) * size_t(D) : 0,
            pf.attended, pf.attended ? size_t(pf.attn_chunk) * size_t(heads) * size_t(D) : 0,
            reinterpret_cast<__half *>(pf.batch_slab), pf.batch_slab_halfs,
        };
        e.index_select_window(w, l, freq, wpos, n, pf.y, pf.qr, pf.iw, tk_ids, tk_counts, pf.cand,
                              pf.cand_stride, pf.xh, nullptr, 0, (pf.q && pf.attended) ? &idx_sc : nullptr);
    }
    const __half *comp_f16 = nullptr;
    if (source >= 0 && ckv_f16 && ckv_f16->buf && e.compact_ckv && e.reference_quant && D == 512) {
        const int need_rows = ratio > 0 ? (wpos + n) / ratio : 0;
        if (need_rows > 0 && need_rows <= ckv_f16->cap_rows) {
            if (ckv_f16->src != source) {
                ckv_f16->src = source;
                ckv_f16->valid_rows = 0;
            }
            if (need_rows > ckv_f16->valid_rows) {
                if (ds41_dequant_ckv_fp4_to_f16(e.compressed[source].row_raw(0, true, 0), ckv_f16->buf,
                                                ckv_f16->valid_rows, need_rows - ckv_f16->valid_rows, D, e.s())) {
                    ckv_f16->valid_rows = need_rows;
                }
            }
            if (ckv_f16->valid_rows >= need_rows) comp_f16 = ckv_f16->buf;
        }
    }
    if (sub_prof) sub_lap(t_sub, sub_prof->attn_pre_ms);

    const bool multi_attn = n > attn_chunk;
    const bool multi_oa = multi_attn || (e.cfg.o_groups > 1 && n > 1 &&
                                         size_t(n) * size_t(heads) * size_t(D) > e.input_half_elems);
    Ds41SlabBump slab{pf.dq_slab ? pf.dq_slab : pf.batch_slab,
                      (pf.dq_slab ? pf.dq_slab_halfs : pf.batch_slab_halfs) * sizeof(__half), 0};
    const __half *ob_dq = (layer_cache && layer_cache->ob_dq) ? layer_cache->ob_dq : nullptr;
    Ds41I8Mat ob_i8 = layer_cache ? layer_cache->ob_i8 : Ds41I8Mat{};
    if (!ob_i8 && !ob_dq && multi_attn && w.ob.mat.fmt && !w.ob.mat.fmt->has_a8()) {
        if (e.dense_i8_ready(w.ob.mat, n)) ob_i8 = slab.try_dequant_i8(e, w.ob.mat);
        if (!ob_i8) {
            if (__half *ob_dq_mut = slab.alloc_half(size_t(w.ob.mat.rows) * size_t(w.ob.mat.cols))) {
                w.ob.mat.fmt->dequant_h(w.ob.mat, ob_dq_mut, e.s());
                ob_dq = ob_dq_mut;
            }
        }
    }
    const __half *const *oa_dq_ptr = nullptr;
    std::vector<const __half *> oa_dq;
    bool oa_dq_contiguous = false;
    Ds41I8Mat oa_i8 = layer_cache ? layer_cache->oa_i8 : Ds41I8Mat{};
    if (layer_cache && layer_cache->oa_dq) {
        oa_dq_ptr = layer_cache->oa_dq;
        oa_dq_contiguous = layer_cache->oa_dq_contiguous;
    } else if (!oa_i8) {
        if (e.cfg.o_groups == 1) {
            if (multi_oa && w.oa.mat.fmt && !w.oa.mat.fmt->has_a8()) {
                if (e.dense_i8_ready(w.oa.mat, n)) oa_i8 = slab.try_dequant_i8(e, w.oa.mat);
                if (!oa_i8) {
                    if (__half *p = slab.alloc_half(size_t(w.oa.mat.rows) * size_t(w.oa.mat.cols))) {
                        w.oa.mat.fmt->dequant_h(w.oa.mat, p, e.s());
                        oa_dq.push_back(p);
                    }
                }
            }
        } else {
            const int g_width = heads * D / e.cfg.o_groups, g_rank = e.cfg.o_lora_rank;
            int min_oa_i8_n = 64, oa_max_mv = 0;
            if (e.oa_grouped_i8_eligible(w, &min_oa_i8_n, &oa_max_mv) &&
                n > oa_max_mv && (multi_oa || n >= min_oa_i8_n)) {
                oa_i8 = slab.try_dequant_oa_grouped_i8(e, w);
            }
            if (!oa_i8 && multi_oa) {
                bool all_uniform_quant = true;
                for (int g = 0; g < e.cfg.o_groups; ++g) {
                    const Mat &gm = w.oa.groups[g];
                    if (!gm.fmt || gm.fmt->has_a8() || gm.rows != g_rank || gm.cols != g_width) {
                        all_uniform_quant = false;
                        break;
                    }
                }
                const size_t group_elems = size_t(g_rank) * size_t(g_width);
                oa_dq.assign(size_t(e.cfg.o_groups), nullptr);
                __half *contig = all_uniform_quant ? slab.alloc_half(size_t(e.cfg.o_groups) * group_elems) : nullptr;
                if (contig) {
                    for (int g = 0; g < e.cfg.o_groups; ++g) {
                        __half *p = contig + size_t(g) * group_elems;
                        w.oa.groups[g].fmt->dequant_h(w.oa.groups[g], p, e.s());
                        oa_dq[size_t(g)] = p;
                    }
                    oa_dq_contiguous = true;
                } else {
                    for (int g = 0; g < e.cfg.o_groups; ++g) {
                        const Mat &gm = w.oa.groups[g];
                        if (!gm.fmt || gm.fmt->has_a8()) continue;
                        if (__half *p = slab.alloc_half(size_t(gm.rows) * size_t(gm.cols))) {
                            gm.fmt->dequant_h(gm, p, e.s());
                            oa_dq[size_t(g)] = p;
                        }
                    }
                }
            }
        }
        if (!oa_dq.empty()) oa_dq_ptr = oa_dq.data();
    }
    const __half *qb_dq = (layer_cache && layer_cache->qb_dq) ? layer_cache->qb_dq : nullptr;
    Ds41I8Mat qb_i8 = layer_cache ? layer_cache->qb_i8 : Ds41I8Mat{};
    const bool qb_want_i8 = e.dense_i8_ready(w.qb.mat, n);
    if (!qb_i8 && !qb_dq && multi_attn && qb_want_i8) {
        qb_i8 = slab.try_dequant_i8(e, w.qb.mat);
    }
    const bool pre_qb = !qb_i8 && !qb_dq && multi_attn && w.qb.mat.fmt && !w.qb.mat.fmt->has_a8() &&
                        !qb_want_i8 && e.dequant_once(w.qb.mat);
    if (sub_prof) sub_lap(t_sub, sub_prof->attn_dq_ms);
    void *ring = e.swa.row_raw(local_layer, true, 0);
    const void *comp = source < 0 ? nullptr : e.compressed[source].row_raw(0, true, 0);
    const bool oa_i8_fused_ok =
        bool(oa_i8) && e.i8_gemm && e.i8_ext_sx && e.cfg.o_groups > 1 &&
        ((heads * D / e.cfg.o_groups) % 16) == 0 && (e.cfg.o_lora_rank % 4) == 0 &&
        size_t(e.cfg.o_groups) <= e.i8_ext_sx_cap &&
        std::max(e.input_half_elems * sizeof(__half), e.i8_gemm->max_x()) >= size_t(heads) * size_t(D);
    for (int d = 0; d < n; d += attn_chunk) {
        const int ns = std::min(attn_chunk, n - d);
        if (qb_i8 && w.qb.mat.fmt && ns > w.qb.mat.fmt->max_matvec_cols() &&
            e.project_i8_prequant(w.qb.mat, qb_i8, pf.qr + size_t(d) * e.cfg.q_lora_rank, nullptr, pf.q, ns)) {
        } else if (!qb_i8 && !qb_dq && !(pre_qb && e.dequant_owner == w.qb.mat.p) &&
                   e.project_i8_on_the_fly(w.qb.mat, pf.qr + size_t(d) * e.cfg.q_lora_rank, nullptr, pf.q, ns)) {
        } else if (qb_dq && w.qb.mat.fmt && ns > w.qb.mat.fmt->max_matvec_cols()) {
            e.project_with_half_weights(w.qb.mat, qb_dq, pf.qr + size_t(d) * e.cfg.q_lora_rank, pf.q, ns);
        } else if (pre_qb && e.dequant_owner == w.qb.mat.p) {
            e.project_with_dequant(w.qb.mat, pf.qr + size_t(d) * e.cfg.q_lora_rank, pf.q, ns, true);
        } else {
            e.project(w.qb.mat, pf.qr + size_t(d) * e.cfg.q_lora_rank, pf.q, ns);
        }
        ds41_rope_tail(pf.q, heads, D, rd, freq, wpos + d, 1, false, ns, e.s());
        if (sub_prof) sub_lap(t_sub, sub_prof->attn_qb_ms);
        const int swa_step = (e.ring_rows >= int(e.capacity))
                                 ? ns
                                 : std::max(1, std::min(ns, e.ring_rows - e.cfg.sliding_window + 1));
        const bool oa_fast_ready = oa_i8_fused_ok ||
                                   (oa_dq_contiguous && oa_dq_ptr != nullptr && oa_dq_ptr[0] != nullptr);
        const bool can_fused_f16 = swa_step == ns && ns >= 256 && e.reference_quant && e.compact_ckv &&
                                   e.cfg.hidden >= 1024 && D == 512 && rd == 64 && heads >= 32 &&
                                   (heads % 32) == 0 && e.cfg.o_groups > 1 && oa_fast_ready;
        bool did_fused = false;
        if (can_fused_f16) {
            ds41_swa_write_ring(pf.kv + size_t(d) * D, ring, D, e.ring_rows, wpos + d, ns, e.s(), e.compact_ckv);
            did_fused = ds41_sparse_attn_mqa_tc_f16_fp8(
                pf.q, w.sinks, ring, comp, comp_f16, tk_ids + size_t(d) * e.cfg.indexer_top_k,
                tk_counts + d, reinterpret_cast<__half *>(pf.attended), freq, heads, D, rd,
                e.cfg.sliding_window, e.ring_rows, wpos + d, e.cfg.indexer_top_k,
                1.f / std::sqrt(float(D)), source >= 0, ns, e.s(), e.compact_ckv, e.compact_ckv);
        }
        if (!did_fused) {
            for (int sub = 0; sub < ns; sub += swa_step) {
                const int nsub = std::min(swa_step, ns - sub);
                const bool fast_fp16 = nsub >= 256 && e.reference_quant && e.compact_ckv && e.cfg.hidden >= 1024;
                ds41_swa_write_ring(pf.kv + size_t(d + sub) * D, ring, D, e.ring_rows, wpos + d + sub, nsub, e.s(),
                                    e.compact_ckv);
                if (comp_f16 && D == 512 && e.compact_ckv &&
                    ds41_sparse_attn_mqa_tc(pf.q + size_t(sub) * heads * D, w.sinks, ring, comp,
                                            tk_ids + size_t(d + sub) * e.cfg.indexer_top_k,
                                            tk_counts + d + sub, pf.attended + size_t(sub) * heads * D, heads, D,
                                            e.cfg.sliding_window, e.ring_rows, wpos + d + sub, e.cfg.indexer_top_k,
                                            1.f / std::sqrt(float(D)), source >= 0, nsub, e.s(), e.compact_ckv,
                                            e.compact_ckv, fast_fp16, comp_f16)) {
                    continue;
                }
                ds41_sparse_attn(pf.q + size_t(sub) * heads * D, w.sinks, ring, comp,
                                 tk_ids + size_t(d + sub) * e.cfg.indexer_top_k, tk_counts + d + sub,
                                 pf.attended + size_t(sub) * heads * D, heads, D, e.cfg.sliding_window,
                                 e.ring_rows, wpos + d + sub, e.cfg.indexer_top_k,
                                 1.f / std::sqrt(float(D)), source >= 0, nsub, e.s(), nullptr, 0,
                                 e.compact_ckv, e.compact_ckv, nullptr, fast_fp16);
            }
        }
        if (sub_prof) sub_lap(t_sub, sub_prof->attn_mqa_ms);
        e.attention_output_at(w, freq, wpos + d, ns, pf.attended, pf.o_mid, pf.group_in, pf.group_out,
                              pf.y + size_t(d) * H, oa_dq_ptr, ob_dq,
                              oa_dq_contiguous, nullptr, did_fused, oa_i8, ob_i8);
        if (sub_prof) sub_lap(t_sub, sub_prof->attn_out_ms);
    }
    e.hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
    if (sub_prof) sub_lap(t_sub, sub_prof->attn_out_ms);
    e.lap(Ds41Prof::attn);
}

void run_prefill_attn_kv_only(Ds41Cuda &e, const Ds41Layer &w, int l, int local_layer, int wpos, int n,
                              int attn_chunk, Ds41PrefillWork &pf, int write_swa_from, bool write_compress,
                              Ds41SuperSubProf *sub_prof, const Ds41AttnLayerCache *layer_cache) {
    // Clamp SWA rows to the trailing `ring_rows` so parallel ring writes never alias a slot or compute overwritten rows.
    const int swa_from = std::clamp(std::max(write_swa_from, n - e.ring_rows), 0, n);
    const bool do_compress = write_compress && e.cfg.is_kv_source(l);
    const bool do_swa = swa_from < n;
    if (n <= 0 || (!do_compress && !do_swa)) return;

    using Clock = std::chrono::steady_clock;
    Clock::time_point t_sub = sub_prof ? Clock::now() : Clock::time_point{};
    const int H = e.cfg.hidden, D = e.cfg.head_dim;
    const int ratio = e.cfg.compress_ratios[l], rd = e.cfg.rope_dim;
    const float *freq = ratio ? e.compressed_freq : e.window_freq;
    const int need_from = do_compress ? 0 : swa_from;
    const int need_n = n - need_from;
    const float *h_in = pf.h + size_t(need_from) * size_t(e.cfg.hc_mult) * size_t(H);
    const float *pre_in = pf.pre + size_t(need_from) * size_t(e.cfg.hc_mult);

    const bool fused_ss = pf.h_ss != nullptr &&
                          ds41_hc_pre_rmsnorm_ss(h_in, pre_in, w.attn.norm, pf.y, pf.xh, pf.h_ss,
                                                 e.cfg.hc_mult, H, e.cfg.rms_eps, need_n, e.s());
    if (!fused_ss) {
        ds41_hc_pre(h_in, pre_in, pf.y, e.cfg.hc_mult, H, need_n, e.s());
        common::rmsnorm(pf.y, w.attn.norm, pf.y, pf.xh, H, e.cfg.rms_eps, e.s(), need_n);
    }

    if (do_swa) {
        const int swa_off = swa_from - need_from;
        const int swa_n = n - swa_from;
        const float *y_swa = pf.y + size_t(swa_off) * size_t(H);
        const __half *xh_swa = pf.xh + size_t(swa_off) * size_t(H);
        const bool kv_pre_i8 = layer_cache && layer_cache->kv_i8 && w.kv.mat.fmt &&
                               swa_n > w.kv.mat.fmt->max_matvec_cols();
        const bool kv_fly_i8 = !kv_pre_i8 && !(layer_cache && layer_cache->kv_dq) &&
                               e.dense_i8_ready(w.kv.mat, swa_n);
        project_attn_xh(e, w.kv.mat, kv_pre_i8, layer_cache ? layer_cache->kv_i8 : Ds41I8Mat{}, kv_fly_i8,
                        layer_cache ? layer_cache->kv_dq : nullptr, y_swa, xh_swa, pf.kv, swa_n);
        common::rmsnorm(pf.kv, w.kv_norm, pf.kv, nullptr, D, e.cfg.rms_eps, e.s(), swa_n);
        ds41_rope_tail(pf.kv, 1, D, rd, freq, wpos + swa_from, 1, false, swa_n, e.s());
        if (e.reference_quant) ds41_fp8_round(pf.kv, swa_n, D, e.s());
        ds41_swa_write_ring(pf.kv, e.swa.row_raw(local_layer, true, 0),
                            D, e.ring_rows, wpos + swa_from, swa_n, e.s(), e.compact_ckv);
    }

    if (do_compress) run_prefill_compress(e, w, l, freq, wpos, n, attn_chunk, pf);

    if (sub_prof) {
        e.synchronize();
        sub_prof->attn_pre_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_sub).count();
    }
    e.lap(Ds41Prof::attn);
}

void run_prefill_float_moe_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int wpos, int n, Ds41PrefillWork &pf) {
    const int H = e.cfg.hidden, hc = e.cfg.hc_mult, F = e.cfg.ff_exp, K = e.cfg.n_experts_used, E = e.cfg.n_experts;
    const float limit = e.cfg.swiglu_clamp_exp[l];
    const auto &m = w.float_experts;
    for (int d = 0; d < n; d += e.chunk) {
        const int nd = std::min(e.chunk, n - d);
        e.prepare_at(w.ffn, pf.h + size_t(d) * hc * H, pf.pre + size_t(d) * hc,
                     pf.post + size_t(d) * hc, pf.comb + size_t(d) * hc * hc, nd);
        e.project(w.router.mat, e.x, e.route_scores, nd);
        moe_common::route_sqrt_softplus(e.route_scores, w.router_bias, e.expert_ids, e.route_weights, E, K,
                                        e.cfg.expert_weights_norm, e.cfg.expert_weights_scale, e.s(), nd);
        const float *shared_output = nullptr;
        if (e.cfg.n_expert_shared) {
            e.project(w.shared_gate.mat, e.x, e.gate_f, nd);
            e.project(w.shared_up.mat, e.x, e.up_f, nd);
            ds41_swiglu_clamp_f32_to_f32(e.gate_f, e.up_f, e.act_f, nd * F * e.cfg.n_expert_shared,
                                         e.cfg.swiglu_clamp_shexp[l], e.s());
            e.project(w.shared_down.mat, e.act_f, e.shared, nd);
            shared_output = e.shared;
        }
        moe_common::expert_matvec_f32(static_cast<const float *>(m[0].p), e.x, e.gate_f, F, H, e.expert_ids, nd, K,
                                      false, e.s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[1].p), e.x, e.up_f, F, H, e.expert_ids, nd, K,
                                      false, e.s());
        ds41_swiglu_clamp_f32_to_f32(e.gate_f, e.up_f, e.act_f, nd * K * F, limit, e.s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[2].p), e.act_f, e.down_f, H, F, e.expert_ids, nd,
                                      K, true, e.s());
        moe_common::moe_sum(e.down_f, e.route_weights, shared_output, pf.y + size_t(d) * H, K, H, e.s(), nd);
        if (e.route_trace.prefill) e.trace_unbanked_layer(l, wpos + d, nd, e.expert_ids, true);
    }
    e.hc_post_window(pf.y, pf.h, pf.post, pf.comb, n);
    e.lap(Ds41Prof::expert);
}

void run_prefill_shared_expert_sublayer(Ds41Cuda &e, const Ds41Layer &w, int l, int n, int attn_chunk,
                                        Ds41PrefillWork &pf, const A8Act *shared_a8) {
    if (!e.cfg.n_expert_shared) return;
    const int H = e.cfg.hidden, F = e.cfg.ff_exp, D = e.cfg.head_dim, heads = e.cfg.n_heads;
    const int sh_w = F * e.cfg.n_expert_shared;
    const size_t eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
    const int sh_step = int(eff_q / size_t(sh_w));
    const bool use_q = sh_step >= 1;
    // Shared gate/up run in INT8; shared_down stays FP16 (post-SwiGLU activations span [-100, +100] and
    // single-scale INT8 adds ~15% KLD for <1% wall-time gain, matching NemoChonk's FP16 FFN-down policy).
    if (use_q && e.i8_gemm && e.i8_ext_sx && pf.xh &&
        e.dense_i8_ready(w.shared_gate.mat, n) && e.dense_i8_ready(w.shared_up.mat, n) &&
        w.shared_down.mat.fmt && !w.shared_down.mat.fmt->has_a8() &&
        w.shared_gate.mat.rows == sh_w && w.shared_up.mat.rows == sh_w &&
        w.shared_gate.mat.cols == H && w.shared_up.mat.cols == H &&
        w.shared_down.mat.rows == H && w.shared_down.mat.cols == sh_w) {
        const size_t in_bytes = e.input_half_elems * sizeof(__half);
        const bool use_in = in_bytes >= e.i8_gemm->max_x();
        int8_t *x8_buf = use_in ? reinterpret_cast<int8_t *>(e.input_half) : e.i8_gemm->x8();
        const size_t x8_cap = use_in ? in_bytes : e.i8_gemm->max_x();
        const size_t step_sz = std::min<size_t>({
            size_t(n), size_t(sh_step), e.i8_ext_sx_cap,
            x8_cap / std::max<size_t>(size_t(H), size_t(sh_w) * sizeof(__half)),
            e.input_half_elems / size_t(sh_w),
        });
        if (step_sz >= 1) {
            const int i8_step = int(step_sz);
            const size_t sw_u_off = (size_t(sh_w) + 63u) & ~size_t(63u);
            float *sw_g = e.i8_sw;
            float *sw_u = e.i8_sw + sw_u_off;
            int8_t *w8 = e.i8_gemm->w8();
            auto *g_i32 = reinterpret_cast<int32_t *>(pf.q);
            auto *u_i32 = reinterpret_cast<int32_t *>(pf.attended);
            bool ok = true;
            for (int d = 0; d < n; d += i8_step) {
                const int nd = std::min(i8_step, n - d);
                tqllm_cuda::int8_quant_rows(pf.xh + size_t(d) * size_t(H), nd, H, H, x8_buf, e.i8_ext_sx, e.s());
                if (!e.dequant_to_i8(w.shared_gate.mat, w8, sw_g)) { ok = false; break; }
                e.i8_gemm->gemm_prequant_ext(w8, x8_buf, sh_w, H, nd, g_i32, sh_w, e.s());
                if (!e.dequant_to_i8(w.shared_up.mat, w8, sw_u)) { ok = false; break; }
                e.i8_gemm->gemm_prequant_ext(w8, x8_buf, sh_w, H, nd, u_i32, sh_w, e.s());
                ds41_swiglu_clamp_i32_to_half(g_i32, u_i32, sw_g, sw_u, e.i8_ext_sx,
                                              e.input_half, nd, sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
                e.project_with_half_in(w.shared_down.mat, nullptr, e.input_half, pf.y + size_t(d) * size_t(H), nd);
            }
            if (ok) return;
        }
    }
    const int step = use_q ? sh_step : e.chunk;
    float *g_buf = use_q ? pf.q : e.gate_f;
    float *u_buf = use_q ? pf.attended : e.up_f;
    float *a_buf = use_q ? pf.q : e.act_f;
    for (int d = 0; d < n; d += step) {
        const int nd = std::min(step, n - d);
        const bool fast_sh_f16 =
            use_q && w.shared_gate.mat.fmt && w.shared_up.mat.fmt && w.shared_down.mat.fmt &&
            !w.shared_gate.mat.fmt->has_a8() && !w.shared_up.mat.fmt->has_a8() && !w.shared_down.mat.fmt->has_a8() &&
            tqllm::has_mma_m16n8() && e.reference_quant && H >= 1024 &&
            e.dequant_half != nullptr && size_t(sh_w) * size_t(H) <= e.dequant_half_elems &&
            size_t(nd) * size_t(sh_w) <= e.input_half_elems &&
            nd > w.shared_gate.mat.fmt->fused_gemm_cols() &&
            nd > w.shared_up.mat.fmt->fused_gemm_cols() &&
            w.shared_gate.mat.rows == sh_w && w.shared_up.mat.rows == sh_w &&
            w.shared_gate.mat.cols == H && w.shared_up.mat.cols == H;
        if (fast_sh_f16) {
            __half *g_h = reinterpret_cast<__half *>(pf.q);
            __half *u_h = reinterpret_cast<__half *>(pf.attended);
            const __half *x_h = pf.xh + size_t(d) * H;
            const float one = 1.f, zero = 0.f;
            e.dequant_once(w.shared_gate.mat);
            cublasStatus_t st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                                             e.dequant_half, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                                             g_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: shared gate GEMM failed with status " + std::to_string(st));
            e.dequant_once(w.shared_up.mat);
            st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                              e.dequant_half, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                              u_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: shared up GEMM failed with status " + std::to_string(st));
            moe_common::swiglu_clamp_f16(g_h, u_h, e.input_half, nd * sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
            e.project_with_half_in(w.shared_down.mat, nullptr, e.input_half, pf.y + size_t(d) * H, nd);
        } else {
            const bool reuse_a8 =
                w.shared_gu_uses_moe_a8 && shared_a8 && shared_a8->q &&
                w.shared_gate.mat.fmt && w.shared_gate.mat.fmt->has_a8() &&
                w.shared_up.mat.fmt && w.shared_up.mat.fmt->has_a8();
            if (reuse_a8) {
                const A8Act sub_a8 = w.shared_gate.mat.fmt->a8_act_slice(*shared_a8, H, d);
                e.project(w.shared_gate.mat, nullptr, g_buf, nd, &sub_a8);
                e.project(w.shared_up.mat, nullptr, u_buf, nd, &sub_a8);
            } else {
                e.project_with_half_in(w.shared_gate.mat, pf.y + size_t(d) * H, pf.xh + size_t(d) * H, g_buf, nd);
                e.project_with_half_in(w.shared_up.mat, pf.y + size_t(d) * H, pf.xh + size_t(d) * H, u_buf, nd);
            }
            if (w.shared_down.mat.fmt && !w.shared_down.mat.fmt->has_a8() &&
                size_t(nd) * size_t(sh_w) <= e.input_half_elems) {
                swiglu_clamp_rows_half(g_buf, u_buf, e.input_half, nd, sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
                e.project_with_half_in(w.shared_down.mat, nullptr, e.input_half, pf.y + size_t(d) * H, nd);
            } else {
                swiglu_clamp_rows(g_buf, u_buf, a_buf, nd, sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
                e.project(w.shared_down.mat, a_buf, pf.y + size_t(d) * H, nd);
            }
        }
    }
}

void run_prefill_shared_expert_whole(Ds41Cuda &e, const Ds41Layer &w, int l, int total,
                                     const __half *whole_xh, float *whole_y, Ds41PrefillWork &pf,
                                     const A8Act *shared_a8) {
    if (!e.cfg.n_expert_shared || total <= 0) return;
    const int H = e.cfg.hidden, F = e.cfg.ff_exp, D = e.cfg.head_dim, heads = e.cfg.n_heads;
    const int sh_w = F * e.cfg.n_expert_shared;
    if (w.shared_gu_uses_moe_a8 && shared_a8 && shared_a8->q && pf.q && pf.attended &&
        w.shared_gate.mat.fmt && w.shared_gate.mat.fmt->has_a8() &&
        w.shared_up.mat.fmt && w.shared_up.mat.fmt->has_a8() &&
        w.shared_down.mat.fmt && w.shared_down.mat.fmt->has_a8()) {
        const size_t q_floats = size_t(pf.attn_chunk) * size_t(heads) * size_t(D);
        const int a8_step = sh_w > 0 ? int(std::min<size_t>(size_t(total), q_floats / size_t(sh_w))) : 0;
        if (a8_step >= 1) {
            for (int d = 0; d < total; d += a8_step) {
                const int nd = std::min(a8_step, total - d);
                const A8Act sub_a8 = w.shared_gate.mat.fmt->a8_act_slice(*shared_a8, H, d);
                e.project(w.shared_gate.mat, nullptr, pf.q, nd, &sub_a8);
                e.project(w.shared_up.mat, nullptr, pf.attended, nd, &sub_a8);
                swiglu_clamp_rows(pf.q, pf.attended, pf.q, nd, sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
                e.project(w.shared_down.mat, pf.q, whole_y + size_t(d) * size_t(H), nd);
            }
            return;
        }
    }
    if (e.i8_gemm && e.i8_ext_sx && pf.dq_slab && pf.q && pf.attended && pf.batch_xh &&
        e.dense_i8_ready(w.shared_gate.mat, total) && e.dense_i8_ready(w.shared_up.mat, total) &&
        w.shared_down.mat.fmt && !w.shared_down.mat.fmt->has_a8() &&
        w.shared_gate.mat.rows == sh_w && w.shared_up.mat.rows == sh_w &&
        w.shared_gate.mat.cols == H && w.shared_up.mat.cols == H &&
        w.shared_down.mat.rows == H && w.shared_down.mat.cols == sh_w) {
        const size_t q_i32_rows = (size_t(pf.attn_chunk) * size_t(heads) * size_t(D)) / size_t(sh_w);
        const size_t x8_cap = size_t(pf.batch_cap) * size_t(H) * sizeof(__half);
        const size_t x8_rows = x8_cap / std::max<size_t>(size_t(H), size_t(sh_w) * sizeof(__half));
        const size_t step_sz = std::min<size_t>({size_t(total), size_t(kDs41PlanPrefillBaseMax),
                                                 q_i32_rows, x8_rows, e.i8_ext_sx_cap});
        Ds41SlabBump sh_slab{pf.dq_slab, pf.dq_slab_halfs * sizeof(__half), 0};
        if (step_sz >= 1) {
            const Ds41I8Mat g_i8 = sh_slab.try_dequant_i8(e, w.shared_gate.mat);
            const Ds41I8Mat u_i8 = g_i8 ? sh_slab.try_dequant_i8(e, w.shared_up.mat) : Ds41I8Mat{};
            __half *d_h = u_i8 ? sh_slab.alloc_half(size_t(H) * size_t(sh_w)) : nullptr;
            if (d_h) {
                w.shared_down.mat.fmt->dequant_h(w.shared_down.mat, d_h, e.s());
                const int step = int(step_sz);
                auto *x8_buf = reinterpret_cast<int8_t *>(pf.batch_xh);
                auto *g_i32 = reinterpret_cast<int32_t *>(pf.q);
                auto *u_i32 = reinterpret_cast<int32_t *>(pf.attended);
                const float one = 1.f, zero = 0.f;
                for (int d = 0; d < total; d += step) {
                    const int nd = std::min(step, total - d);
                    tqllm_cuda::int8_quant_rows(whole_xh + size_t(d) * size_t(H), nd, H, H, x8_buf, e.i8_ext_sx, e.s());
                    e.i8_gemm->gemm_prequant_ext(g_i8.w8, x8_buf, sh_w, H, nd, g_i32, sh_w, e.s());
                    e.i8_gemm->gemm_prequant_ext(u_i8.w8, x8_buf, sh_w, H, nd, u_i32, sh_w, e.s());
                    ds41_swiglu_clamp_i32_to_half(g_i32, u_i32, g_i8.sw, u_i8.sw, e.i8_ext_sx,
                                                  pf.batch_xh, nd, sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
                    const cublasStatus_t st = cublasGemmEx(
                        e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, H, nd, sh_w, &one,
                        d_h, CUDA_R_16F, sh_w, pf.batch_xh, CUDA_R_16F, sh_w,
                        &zero, whole_y + size_t(d) * size_t(H), CUDA_R_32F, H,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("deepseek41: whole shared down GEMM failed with status " + std::to_string(st));
                }
                return;
            }
        }
    }
    auto align128 = [](size_t v) { return (v + 127u) & ~size_t(127u); };
    const size_t g_elems = align128(size_t(w.shared_gate.mat.rows) * size_t(w.shared_gate.mat.cols));
    const size_t u_elems = align128(size_t(w.shared_up.mat.rows) * size_t(w.shared_up.mat.cols));
    const size_t d_elems = align128(size_t(w.shared_down.mat.rows) * size_t(w.shared_down.mat.cols));
    const size_t q_halfs = size_t(pf.attn_chunk) * size_t(heads) * size_t(D) * 2u;
    const size_t act_halfs = size_t(pf.batch_cap) * size_t(H);
    const size_t sh_step_sz = sh_w > 0 ? std::min<size_t>({size_t(total), q_halfs / size_t(sh_w), act_halfs / size_t(sh_w)}) : 0u;
    const bool fast_whole =
        w.shared_gate.mat.fmt && w.shared_up.mat.fmt && w.shared_down.mat.fmt &&
        !w.shared_gate.mat.fmt->has_a8() && !w.shared_up.mat.fmt->has_a8() && !w.shared_down.mat.fmt->has_a8() &&
        tqllm::has_mma_m16n8() && e.reference_quant && H >= 1024 && pf.dq_slab &&
        (g_elems + u_elems + d_elems <= pf.dq_slab_halfs) && pf.q && pf.attended && pf.batch_xh &&
        sh_step_sz > 0 &&
        w.shared_gate.mat.rows == sh_w && w.shared_up.mat.rows == sh_w &&
        w.shared_gate.mat.cols == H && w.shared_up.mat.cols == H &&
        w.shared_down.mat.rows == H && w.shared_down.mat.cols == sh_w;
    if (fast_whole) {
        __half *dq_base = reinterpret_cast<__half *>(pf.dq_slab);
        __half *g_dq = dq_base;
        __half *u_dq = dq_base + g_elems;
        __half *d_dq = u_dq + u_elems;
        w.shared_gate.mat.fmt->dequant_h(w.shared_gate.mat, g_dq, e.s());
        w.shared_up.mat.fmt->dequant_h(w.shared_up.mat, u_dq, e.s());
        w.shared_down.mat.fmt->dequant_h(w.shared_down.mat, d_dq, e.s());
        __half *g_h = reinterpret_cast<__half *>(pf.q);
        __half *u_h = reinterpret_cast<__half *>(pf.attended);
        const int step = int(sh_step_sz);
        const float one = 1.f, zero = 0.f;
        for (int d = 0; d < total; d += step) {
            const int nd = std::min(step, total - d);
            const __half *x_h = whole_xh + size_t(d) * H;
            cublasStatus_t st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                                             g_dq, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                                             g_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: whole shared gate GEMM failed with status " + std::to_string(st));
            st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, sh_w, nd, H, &one,
                              u_dq, CUDA_R_16F, H, x_h, CUDA_R_16F, H, &zero,
                              u_h, CUDA_R_16F, sh_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: whole shared up GEMM failed with status " + std::to_string(st));
            moe_common::swiglu_clamp_f16(g_h, u_h, pf.batch_xh, nd * sh_w, e.cfg.swiglu_clamp_shexp[l], e.s());
            st = cublasGemmEx(e.blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, H, nd, sh_w, &one,
                              d_dq, CUDA_R_16F, sh_w, pf.batch_xh, CUDA_R_16F, sh_w, &zero,
                              whole_y + size_t(d) * H, CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("deepseek41: whole shared down GEMM failed with status " + std::to_string(st));
        }
        return;
    }
    const int fb_step = std::min(e.chunk, pf.win_cap);
    for (int d = 0; d < total; d += fb_step) {
        const int nd = std::min(fb_step, total - d);
        ds41_check(cudaMemcpyAsync(pf.xh, whole_xh + size_t(d) * H, size_t(nd) * H * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, e.s()),
                   "staging shared expert activations");
        if (!w.shared_gate.mat.fmt || !w.shared_up.mat.fmt ||
            w.shared_gate.mat.fmt->has_a8() || w.shared_up.mat.fmt->has_a8()) {
            common::half_to_f32(pf.xh, pf.y, nd * H, e.s());
        }
        run_prefill_shared_expert_sublayer(e, w, l, nd, pf.attn_chunk, pf);
        ds41_check(cudaMemcpyAsync(whole_y + size_t(d) * H, pf.y, size_t(nd) * H * sizeof(float),
                                   cudaMemcpyDeviceToDevice, e.s()),
                   "storing shared expert output");
    }
}

Ds41PrefillWork &Ds41Cuda::ensure_prefill_work(int win_cap, int cand_stride) {
    if (prefill_work_fits(win_cap, cand_stride)) {
        pf_work->cand_stride = cand_stride;
        return *pf_work;
    }
    pf_work.reset();
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim;
    const int max_slots = std::max(bank->slots(), bank->transient_scratch_slots());
    const Ds41PrefillLayout layout = ds41_prefill_layout(work_shape(), win_cap);
    auto w = std::make_unique<Ds41PrefillWork>();
    w->stream = s();
    w->miss_stream = bank_miss_stream;
    w->win_cap = win_cap;
    w->cand_stride = cand_stride;
    w->max_slots = max_slots;
    w->batch_cap = layout.batch_cap;
    w->tiles_cap = layout.tiles_cap;
    w->attn_chunk = layout.attn_chunk;
    w->h = w->alloc(size_t(win_cap) * hc * H);
    w->pre = w->alloc(size_t(win_cap) * hc);
    w->post = w->alloc(size_t(win_cap) * hc);
    w->comb = w->alloc(size_t(win_cap) * hc * hc);
    w->mix = w->alloc(size_t(win_cap) * hc * (2 + hc));
    w->y = w->alloc(size_t(win_cap) * H);
    w->h_ss = w->alloc<double>(size_t(win_cap));
    w->qr = w->alloc(size_t(win_cap) * cfg.q_lora_rank);
    w->kv = w->alloc(size_t(win_cap) * D);
    w->route_scores = w->alloc(size_t(win_cap) * E);
    w->iw = w->alloc(size_t(win_cap) * cfg.indexer_heads);
    // q+attended (attention + shared expert) and down_b (routed expert scatter/sum) have disjoint same-stream lifetimes.
    uint8_t *shared_buf = w->alloc<uint8_t>(layout.shared_bytes);
    w->q = layout.q_bytes ? reinterpret_cast<float *>(shared_buf) : nullptr;
    w->attended = layout.q_bytes ? reinterpret_cast<float *>(shared_buf + layout.q_pitch) : nullptr;
    if (layout.alias_q) {
        // o_mid, group_in and group_out are only live inside attention_output_at after sparse_attn finishes reading q.
        w->o_mid = layout.o_mid_elems ? reinterpret_cast<float *>(shared_buf) : nullptr;
        w->group_in = layout.gin_elems ? reinterpret_cast<float *>(shared_buf + layout.o_mid_pitch) : nullptr;
        w->group_out = layout.gout_elems ? reinterpret_cast<float *>(shared_buf + layout.o_mid_pitch + layout.gin_pitch) : nullptr;
    } else {
        w->o_mid = w->alloc(layout.o_mid_elems);
        w->group_in = layout.gin_elems ? w->alloc(layout.gin_elems) : nullptr;
        w->group_out = layout.gout_elems ? w->alloc(layout.gout_elems) : nullptr;
    }
    auto align256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    w->xh_halfs = size_t(win_cap) * H;
    w->down_b = layout.down_bytes ? reinterpret_cast<__nv_bfloat16 *>(shared_buf) : nullptr;
    w->ids = w->alloc<int>(size_t(win_cap) * K);
    w->weights = w->alloc(size_t(win_cap) * K);
    w->topk_ids = w->alloc<int>(size_t(win_cap) * cfg.indexer_top_k);
    w->topk_counts = w->alloc<int>(size_t(win_cap));
    const int alloc_cand = ds41_alloc_candidate_stride(block_stride, cand_stride);
    w->cand_bytes = alloc_cand ? size_t(win_cap) * size_t(alloc_cand) : 0;
    w->cand = w->cand_bytes ? w->alloc<uint8_t>(w->cand_bytes) : nullptr;
    w->batch_xh = w->alloc<__half>(size_t(w->batch_cap) * H);
    const size_t slab_bytes = layout.bg_b + layout.bu_b + layout.ba_b + layout.bd_b;
    const size_t xh_bytes = align256(w->xh_halfs * sizeof(__half));
    const size_t mq_x_bytes = (H % 128 == 0) ? align256(mmq_act_bytes(w->batch_cap, H)) : 0u;
    const size_t mq_a_bytes = (F % 128 == 0) ? align256(mmq_act_bytes(w->batch_cap, F)) : 0u;
    const size_t dq_total_bytes = align256(slab_bytes) + xh_bytes + mq_x_bytes + mq_a_bytes;
    w->dq_slab = w->alloc<uint8_t>(dq_total_bytes);
    w->dq_slab_halfs = dq_total_bytes / sizeof(__half);
    size_t dq_cur = 0;
    w->batch_slab = w->dq_slab + dq_cur;
    w->batch_slab_halfs = slab_bytes / sizeof(__half);
    dq_cur += align256(slab_bytes);
    w->xh = reinterpret_cast<__half *>(w->dq_slab + dq_cur);
    dq_cur += xh_bytes;
    w->batch_gate_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab);
    w->batch_up_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab + layout.bg_b);
    w->batch_act = reinterpret_cast<__half *>(w->batch_slab + layout.bg_b + layout.bu_b);
    w->batch_down_b = reinterpret_cast<__nv_bfloat16 *>(w->batch_slab + layout.bg_b + layout.bu_b + layout.ba_b);
    for (int b = 0; b < 2; ++b) {
        w->d_counts[b] = w->alloc<int>(size_t(max_slots));
        w->d_tok_of[b] = w->alloc<int>(size_t(w->batch_cap));
        w->d_asg_of[b] = w->alloc<int>(size_t(w->batch_cap));
    }
    w->d_tiles = w->alloc<int2>(size_t(w->tiles_cap));
    if (mq_x_bytes) {
        w->mq_x = w->dq_slab + dq_cur;
        w->mq_x_halfs = mq_x_bytes / sizeof(__half);
        dq_cur += mq_x_bytes;
    }
    if (mq_a_bytes) {
        w->mq_a = w->dq_slab + dq_cur;
        w->mq_a_halfs = mq_a_bytes / sizeof(__half);
        dq_cur += mq_a_bytes;
    }
    if (a8_exp_fmt) {
        const int dummy = 0;
        const size_t act_b = align256(std::max(a8_exp_fmt->a8_act_bytes(H, w->batch_cap),
                                               a8_exp_fmt->a8_act_bytes(F, w->batch_cap)));
        const A8ExpertRoutes r_grp{nullptr, &dummy, &dummy, w->batch_cap, 1, max_slots, w->batch_cap};
        const size_t ex_b = max_slots > 0
            ? align256(std::max(a8_exp_fmt->expert_a8_extra_bytes(F, H, r_grp, true),
                                a8_exp_fmt->expert_a8_extra_bytes(H, F, r_grp, false)))
            : 0u;
        const bool any_shared = std::any_of(moe_a8_in_desc.begin(), moe_a8_in_desc.end(),
                                            [](const Mat &m) { return m.meta != nullptr; });
        const size_t sh_b = any_shared ? align256(a8_exp_fmt->a8_act_bytes(H, win_cap)) : 0u;
        if (act_b) { w->a8_pf_act_ws = w->alloc<uint8_t>(act_b); w->a8_pf_act_ws_bytes = act_b; }
        if (ex_b) { w->a8_pf_extra_ws = w->alloc<uint8_t>(ex_b); w->a8_pf_extra_ws_bytes = ex_b; }
        if (sh_b) { w->a8_pf_shared_buf = w->alloc<uint8_t>(sh_b); w->a8_pf_shared_bytes = sh_b; }
    }
    (void)w->all_ids.reserve(size_t(win_cap) * K, "deepseek41: allocating pinned routed IDs");
    pf_work = std::move(w);
    return *pf_work;
}

Ds41PrefillBorrow Ds41Cuda::acquire_prefill_work(int win_cap, int cand_stride, size_t extra_dev_bytes,
                                                   size_t extra_host_reserve) {
    Ds41PrefillBorrow out;
    out.is_borrowed.assign(local.size(), 0);
    super_pf_work.reset();
    if (!bank) return out;
    for (int l = 0; l < int(local.size()); ++l) bank->queue_refill(l, {});  // a new prompt supersedes the last refill

    if (pf_work && !prefill_work_fits(win_cap, cand_stride)) pf_work.reset();
    const int alloc_cand = ds41_alloc_candidate_stride(block_stride, cand_stride);
    const size_t base_work = prefill_work_fits(win_cap, cand_stride) ? 0 : work_bytes_for(win_cap, alloc_cand);
    const size_t need_work = base_work + extra_dev_bytes;
    const int scr_half = (host_tier_enabled_in_bank && host_tier && !route_trace.on)
                             ? (bank->transient_scratch_slots() / 2)
                             : 0;
    const bool scratch_ready_for_borrowed = (scr_half > 0) && ensure_pf_nvme_ring(scr_half, extra_host_reserve);
    std::vector<size_t> planned_bytes(local.size(), 0);
    std::vector<uint8_t> built(local.size(), 0);
    size_t unbuilt_bytes = 0, max_temp_bank = 0;
    for (size_t l = 0; l < local.size(); ++l) {
        if (!layer_slot_bytes[l] || !layer_planned_slots[l]) continue;
        planned_bytes[l] = planned_bank_bytes_for(l, layer_planned_slots[l]) + kExpertBankMaxPadding;
        built[l] = bank->bank_ready(int(l)) ? 1 : 0;
        if (!built[l]) unbuilt_bytes += planned_bytes[l];
        const bool layer_can_scratch =
            scratch_ready_for_borrowed &&
            host_tier->has_layer(int(l)) &&
            pf_nvme_ring.holds(scr_half, layer_slot_bytes[l]) &&
            bank->has_layout(int(l));
        if (!layer_can_scratch) {
            const int temp_slots = std::min(layer_planned_slots[l], temp_bank_slots());
            max_temp_bank = std::max(max_temp_bank, planned_bank_bytes_for(l, temp_slots) + kExpertBankMaxPadding);
        }
    }
    const size_t free_now = device_free_bytes();
    const size_t effective_free = free_now > unbuilt_bytes ? free_now - unbuilt_bytes : 0;
    if (!force_borrow && effective_free >= need_work + kDs41BorrowSpare) return out;

    // Need temporary room for pf_work + one temporary bank while keeping VRAM safe.
    const size_t need_with_temp = need_work + max_temp_bank + kDs41BorrowSpare;
    const size_t deficit = force_borrow ? SIZE_MAX
                                        : (need_with_temp > effective_free ? need_with_temp - effective_free : 0);

    // On cold start, keep enough unbuilt layers on temporary banks instead of building full banks under pf_work.
    out.unbuilt_borrowed = ds41_select_unbuilt_borrow(planned_bytes, built, deficit);
    size_t covered = 0;
    for (int l : out.unbuilt_borrowed) {
        out.is_borrowed[size_t(l)] = 1;
        covered += planned_bytes[size_t(l)];
    }

    const size_t rem_release = deficit > covered ? deficit - covered : 0;
    if (force_borrow || rem_release > 0 || free_now < need_work + max_temp_bank + kDs41BorrowSpare) {
        const size_t raw_deficit = (need_work + max_temp_bank + kDs41BorrowSpare > free_now)
                                       ? (need_work + max_temp_bank + kDs41BorrowSpare - free_now) : 0;
        const size_t ask_release = std::max(rem_release, raw_deficit);
        auto ops = banks().loan_ops();
        ops.free_bytes = [] { return device_free_bytes(); };
        ops.remember = [this](int l) {
            return size_t(std::max(0, (size_t(l) < layer_planned_slots.size() && layer_planned_slots[size_t(l)] > 0)
                                          ? layer_planned_slots[size_t(l)] : bank->slots(l)));
        };
        ops.refill = [this](int l, const std::vector<int> &experts) {
            seed_refill(l, experts);
            return bank->bank_ready(l) ? BankReturn::Loaded : BankReturn::Later;
        };
        out.ledger = std::make_unique<BankLedger>(borrow_ops(out.hot, ops, [this](int l) { return bank->bank_bytes(l); }));
        const auto lru = bank->banks_lru();
        size_t lru_bytes = 0;
        for (int l : lru) lru_bytes += bank->bank_bytes(l);
        if (lru_bytes > 0) {
            const size_t clamped_release = std::min(ask_release, lru_bytes);
            const auto lent = out.ledger->borrow(clamped_release, force_borrow ? BorrowMode::All : BorrowMode::Auto, 0,
                                                 need_work + max_temp_bank, {}, kDs41BorrowSpare);
            for (int l : lent) out.is_borrowed[size_t(l)] = 1;
        }
    }
    out.release_work_after = !out.unbuilt_borrowed.empty() ||
                             (out.ledger && !out.ledger->borrowed_layers().empty());
    return out;
}

void Ds41Cuda::release_prefill_borrow(Ds41PrefillBorrow &borrow, bool allow_refill) {
    const bool freed_super = (super_pf_work != nullptr);
    super_pf_work.reset();
    // the prefill may dip below the fit target for its buffers; the decode after it keeps the target free
    const bool release_pf = borrow.release_work_after || (pf_work && device_free_bytes() < decode_keep_free);
    const bool freed_pf = pf_work && release_pf;
    if (release_pf) {
        pf_work.reset();
        if (borrow.ledger && borrow.ledger->state() == BankLedger::State::Borrowed)
            borrow.ledger->buffers_released();
    }
    if (freed_super || freed_pf) notify_memory_released(/*freed_resource=*/true);
    if (!allow_refill || !bank) {
        borrow = Ds41PrefillBorrow{};
        return;
    }
    if (borrow.ledger && borrow.ledger->state() == BankLedger::State::BuffersReleased) {
        borrow.ledger->refill();
    }
    // Rebuild unbuilt borrowed layers with immediate hot seed + background queue for remaining slots.
    for (int l : borrow.unbuilt_borrowed) {
        if (bank->bank_ready(l)) continue;
        const auto tit = borrow.hot->tail.find(l);
        if (tit == borrow.hot->tail.end() || tit->second.empty()) continue;
        try {
            seed_refill(l, tit->second);
        } catch (const std::exception &) {
            break;  // falls back to lazy rebuild on first decode step
        }
    }
    borrow = Ds41PrefillBorrow{};
}

// A prefill that cannot get its memory fails on this rank only: the peers are already past the lockstep call and would
// wait on the relay, so the split link goes down instead (as a failure inside a window does).
void Ds41Cuda::fail_prefill_setup(Ds41PrefillBorrow &borrow) {
    if (tp) {
        unusable = true;
        tp->shutdown();  // first: the cleanup below may fail too
    }
    valid = false;
    first_logits_ready = false;
    clear_session_state();
    release_prefill_borrow(borrow, /*allow_refill=*/false);
}

// Refill of lent banks while this rank waits: a failure (out of memory, an unreadable shard) drops the rest of the queue
// and leaves those experts to their misses; it never fails the token or the split.
int Ds41Cuda::drip_refill_quietly(size_t budget) {
    if (!bank || !bank->refill_queued() || !budget) return 0;
    try {
        return bank->drip_refill(budget, /*ram_only=*/host_tier_ram_only_refill());
    } catch (const std::exception &e) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "deepseek41: bank refill stopped: %s\n", e.what());
        for (int l = 0; l < int(local.size()); ++l) bank->queue_refill(l, {});
        return 0;
    }
}

void Ds41Cuda::fail_split_idle() noexcept {
    cluster_idle_pending.store(false, std::memory_order_release);
    if (tp) {
        unusable = true;
        tp->shutdown();
    }
}

bool Ds41Cuda::idle_pending() const {
    return !unusable.load(std::memory_order_acquire) &&
           cluster_idle_pending.load(std::memory_order_acquire);
}

bool Ds41Cuda::has_actionable_idle_work(bool include_refill) const noexcept {
    if (unusable.load(std::memory_order_acquire)) return false;
    const bool refill = include_refill && bank && bank->refill_queued() && current_peer_drip_budget() > 0;
    const bool lent = lent_retry_pending && bank_owner && !bank_owner->lent().empty();
    const bool reattach = host_tier && bank && host_tier_fitted_once &&
                          host_tier_reattach_block == Ds41HostTierBlock::None &&
                          host_tier_min_viable_chunks <= host_tier_target_chunks &&
                          host_tier->attached_chunks() < host_tier_target_chunks;
    return refill || lent || reattach;
}

void Ds41Cuda::notify_memory_released(bool freed_resource) noexcept {
    if (host_tier_reattach_block == Ds41HostTierBlock::Resource) {
        if (freed_resource) host_tier_reattach_block = Ds41HostTierBlock::None;
    } else if (host_tier_reattach_block == Ds41HostTierBlock::Ram) {
        if (host_tier_can_attach_now()) host_tier_reattach_block = Ds41HostTierBlock::None;
    }
    if (has_actionable_idle_work()) cluster_idle_pending.store(true, std::memory_order_release);
}

void Ds41Cuda::sync_idle_pending(bool include_refill) noexcept {
    if (unusable.load(std::memory_order_acquire)) {
        cluster_idle_pending.store(false, std::memory_order_release);
        if (tp) tp->shutdown();
        return;
    }
    const bool local_flag = has_actionable_idle_work(include_refill);
    if (!tp) {
        cluster_idle_pending.store(local_flag, std::memory_order_release);
        return;
    }
    if (!tp->alive()) {
        fail_split_idle();
        return;
    }
    int32_t mine = local_flag ? 1 : 0;
    std::array<int32_t, TpComm::kMaxRanks> all{};
    try {
        tp->ctl_all_gather(&mine, all.data(), sizeof(mine));
        if (!tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
    } catch (...) {
        fail_split_idle();
        return;
    }
    bool any = false;
    for (int r = 0; r < tp->world(); ++r)
        if (all[size_t(r)] != 0) any = true;
    cluster_idle_pending.store(any, std::memory_order_release);
}

size_t Ds41Cuda::host_tier_vram_keep_bytes() const noexcept {
    // Protects kDs41MinDecodeReserve (384 MiB, matching fit_host_tier / NemoChonk; the pre-load fit margin
    // is already partly consumed by post-load graphs/vision/workspaces) plus unbuilt lazy bank footprints.
    uint64_t keep = uint64_t(kDs41MinDecodeReserve);
    if (bank) {
        for (size_t ll = 0; ll < local.size(); ++ll) {
            if (!layer_slot_bytes[ll] || bank->bank_ready(int(ll))) continue;
            const uint64_t b = ds41_sat_add_u64(uint64_t(planned_bank_bytes_for(ll, layer_planned_slots[ll])),
                                                uint64_t(kExpertBankMaxPadding));
            keep = ds41_sat_add_u64(keep, b);
        }
    }
    return size_t(std::min<uint64_t>(keep, uint64_t(std::numeric_limits<size_t>::max())));
}

void Ds41Cuda::detach_host_tier_from_bank(const char *what) {
    if (!drain_streams()) {
        unusable = true;
        if (tp) tp->shutdown();
        throw std::runtime_error(std::string("deepseek41: CUDA stream drain failed ") + what);
    }
    if (host_tier_enabled_in_bank) {
        host_tier_enabled_in_bank = false;
        host_tier_copy_back = false;
        host_tier_discard_pages->store(false, std::memory_order_relaxed);
        bank->set_host_tier(nullptr);
    }
    ds41_check(cudaDeviceSynchronize(), what);
    host_tier->complete(host_tier->mark() + 1);
}

bool Ds41Cuda::apply_host_tier_bank_policy(int attached, Ds41HostTierMode *mode_out) {
    // Called with the bank detached and its policy flags cleared by detach_host_tier_from_bank().
    const int min_class_blocks = std::max(32, 4 * cfg.n_experts_used);
    if (attached < host_tier_min_viable_chunks || size_t(std::max(0, host_tier->blocks())) < host_tier_min_blocks ||
        !host_tier->layers_viable(min_class_blocks)) {
        host_tier_detach_all(*host_tier, host_tier_chunks);
        decode_miss_window.reset();
        return false;
    }
    const size_t attached_bytes = size_t(attached) * host_tier->chunk_bytes();
    const auto cov = host_tier->effective_coverage(host_tier_total_experts_b, host_tier_vram_bank_b);
    const Ds41HostTierMode mode = ds41_host_tier_mode(attached_bytes, cov.total_bytes, cov.vram_bytes);
    const bool discard_pages = ds41_host_tier_should_discard_pages(
        mode.partial_ram, attached_bytes, cov.total_bytes,
        host_tier_model_experts_b, host_ram_bytes(), model_exceeds_host_ram());
    host_tier->set_frequency_admission(mode.scan_guard);
    bank->set_host_tier(host_tier.get(), /*prefetch=*/false, /*copy_back=*/mode.copy_back,
                        /*scan_bypass=*/mode.scan_guard, /*decode_exclusive=*/mode.decode_exclusive);
    host_tier_copy_back = mode.copy_back;
    host_tier_discard_pages->store(discard_pages, std::memory_order_relaxed);
    host_tier_enabled_in_bank = true;
    if (mode_out) *mode_out = mode;
    return true;
}

void Ds41Cuda::rebalance_host_tier_across_ranks() {
    if (!tp || tp->world() <= 1 || tp->local_ranks() != tp->world()) return;
    const int max_steps = std::max(4, tp->world() * 2);
    if (host_tier_rebalance_steps >= max_steps) return;
    if (host_tier_rebalance_cooldown > 0) {
        --host_tier_rebalance_cooldown;
        decode_miss_window.reset();
        return;
    }
    const bool has_tier = (host_tier && bank && host_tier_enabled_in_bank && host_tier->attached_chunks() > 0);
    const size_t rebal_vram_keep = host_tier_vram_keep_bytes();
    const size_t rebal_vram_floor =
        size_t(std::min<uint64_t>(ds41_sat_add_u64(uint64_t(rebal_vram_keep), kDs41RebalanceVramPtSpare),
                                  uint64_t(std::numeric_limits<size_t>::max())));
    // Sample available host RAM before the barrier so donor munmap cannot inflate the receiver's floor.
    const size_t pre_avail = host_available_ram_bytes();
    HostTierRebalanceRank mine{};
    mine.attached = has_tier ? int32_t(host_tier->attached_chunks()) : 0;
    mine.max_chunks = has_tier ? int32_t(host_tier->chunks()) : 0;
    mine.min_viable = has_tier ? int32_t(host_tier_min_viable_chunks) : 0;
    if (has_tier) {
        const auto cov = host_tier->effective_coverage(host_tier_total_experts_b, host_tier_vram_bank_b);
        const int holds_all = ds41_host_tier_effective_holds_all(
            host_tier_disjoint_holds_all, host_tier_inclusive_holds_all,
            host_tier->chunk_bytes(), cov.total_bytes, cov.vram_bytes, host_tier_copy_back);
        const bool near_full = ds41_host_tier_disjoint_covers_rank(
            size_t(mine.attached) * host_tier->chunk_bytes(), cov.total_bytes,
            host_tier_copy_back ? cov.vram_bytes : 0u);
        const bool multi_class_est = host_tier->has_expert_classes() && host_tier->classes() > 1;
        // When `holds_all > attached` (e.g. compact multi-class SizedSlots), `protect_near` guards
        // `min_viable` at >=98% (`scan_guard=OFF`) without freezing `max_chunks` growth if a class is starved.
        // If `holds_all == 0`, never freeze an unproven multi-class pool's `max_chunks`.
        const bool protect_near = near_full && (holds_all > 0 || !multi_class_est);
        host_tier_apply_rebalance_full_guard(mine, holds_all, protect_near);
    }
    mine.decode_misses = has_tier ? decode_miss_window.capacity_misses() : 0u;
    if (!has_tier) decode_miss_window.reset();
    mine.chunk_bytes = has_tier ? uint64_t(host_tier->chunk_bytes()) : 0u;
    {
        const bool prev_clean = (cudaPeekAtLastError() == cudaSuccess);
        (void) trim_device_pool();
        if (prev_clean) (void) cudaGetLastError();
    }
    mine.vram_free = uint64_t(device_free_bytes());
    mine.vram_keep = uint64_t(rebal_vram_keep);

    std::array<HostTierRebalanceRank, TpComm::kMaxRanks> all_buf{};
    tp->ctl_all_gather(&mine, all_buf.data(), sizeof(mine));
    if (!tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
    const std::vector<HostTierRebalanceRank> all(all_buf.begin(), all_buf.begin() + tp->world());

    const std::vector<int> deltas = host_tier_plan_rebalance(
        all, host_tier_rebalance_max_shift(host_tier_rebalance_steps), 400u, kDs41RebalanceVramPtSpare);
    const bool any_shift = std::any_of(deltas.begin(), deltas.end(), [](int d) { return d != 0; });
    if (!any_shift) {
        uint64_t tot_m = 0;
        for (const auto & r : all) tot_m = ds41_sat_add_u64(tot_m, r.decode_misses);
        if (tot_m >= 2000u) decode_miss_window.decay_half();
        decode_miss_window.clear_pending();
        return;
    }

    const int my_delta = deltas[size_t(tp->rank())];
    const size_t rebal_ram_floor = std::min(host_tier_plan.reserve_bytes, pre_avail);
    auto gather_sum_u64 = [&](uint64_t local_b) -> uint64_t {
        std::array<uint64_t, TpComm::kMaxRanks> all_b{};
        tp->ctl_all_gather(&local_b, all_b.data(), sizeof(local_b));
        if (!tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        uint64_t sum = 0;
        for (int r = 0; r < tp->world(); ++r) sum = ds41_sat_add_u64(sum, all_b[size_t(r)]);
        return sum;
    };

    // Phase 1: donor detaches chunks and frees pinned RAM BEFORE receiver pins them.
    uint64_t freed_bytes = 0;
    int donor_before = 0;
    const int donor_target_before = host_tier_target_chunks;
    if (my_delta < 0) {
        donor_before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        detach_host_tier_from_bank("during host-tier rebalance (donor)");
        int detached = 0;
        for (int k = host_tier->chunks() - 1; k >= 0 && detached < -my_delta; --k) {
            if (!host_tier->attached(k)) continue;
            host_tier_chunks.free(k, host_tier->detach(k));
            ++detached;
        }
        (void) apply_host_tier_bank_policy(host_tier->attached_chunks());
        const int after_p1 = host_tier->attached_chunks();
        freed_bytes = uint64_t(std::max(0, donor_before - after_p1)) * uint64_t(chunk_b);
    }

    // Barrier 1: confirm exact bytes freed by donor before receiver pins them.
    const uint64_t total_freed = gather_sum_u64(freed_bytes);

    // Phase 2: receiver pins up to the freed byte budget (skip THP mid-serving to avoid compaction stalls).
    uint64_t pinned_bytes = 0;
    if (my_delta > 0 && host_tier && total_freed >= host_tier->chunk_bytes()) {
        const int before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        const int can_add = int(std::min<uint64_t>(uint64_t(my_delta), total_freed / chunk_b));
        if (can_add > 0 && tier_ram_covers(host_available_ram_bytes(), rebal_ram_floor, chunk_b, 0) &&
            device_free_bytes() > rebal_vram_floor) {
            detach_host_tier_from_bank("during host-tier rebalance (receiver)");
            const HostTierAttachOutcome att = host_tier_attach_chunks_loop(
                *host_tier, host_tier_chunks, host_tier->chunks(), can_add,
                rebal_ram_floor, rebal_vram_floor, rebal_ram_floor, /*allow_thp=*/false);
            const int attached = host_tier->attached_chunks();
            const bool policy_ok = apply_host_tier_bank_policy(attached);
            pinned_bytes = policy_ok ? (uint64_t(att.added) * uint64_t(chunk_b)) : 0u;
            if (policy_ok) {
                if (att.added > 0) {
                    std::fprintf(stderr,
                                 "deepseek41: layers %d..%d, host-tier rebalance receiver %d -> %d chunks (+%.2f GiB; misses=%llu)\n",
                                 lo, hi - 1, before, attached, double(pinned_bytes) / double(size_t(1) << 30),
                                 static_cast<unsigned long long>(mine.decode_misses));
                }
                host_tier_target_chunks = std::max(host_tier_target_chunks, attached);
                if (attached >= host_tier_target_chunks) host_tier_reattach_block = Ds41HostTierBlock::None;
            } else {
                host_tier_reattach_block = (att.vram_stopped || att.alloc_failed) ? Ds41HostTierBlock::Resource
                                                                                  : Ds41HostTierBlock::Ram;
            }
        }
    }

    // Barrier 2: let the donor reclaim whole chunks from the unpinned remainder.
    const uint64_t total_pinned = gather_sum_u64(pinned_bytes);

    if (my_delta < 0 && freed_bytes > 0) {
        const size_t chunk_b = host_tier->chunk_bytes();
        const uint64_t unpinned = freed_bytes > total_pinned ? (freed_bytes - total_pinned) : 0u;
        const int reclaim = int(std::min<uint64_t>(unpinned / chunk_b, uint64_t(std::numeric_limits<int>::max())));
        HostTierAttachOutcome rec_att{};
        bool rec_ram_ok = true;
        bool rec_vram_ok = true;
        if (reclaim > 0) {
            rec_ram_ok = tier_ram_covers(host_available_ram_bytes(), rebal_ram_floor, chunk_b, 0);
            rec_vram_ok = (device_free_bytes() > rebal_vram_keep);
            if (rec_ram_ok && rec_vram_ok) {
                detach_host_tier_from_bank("during host-tier rebalance (donor reclaim)");
                rec_att = host_tier_attach_chunks_loop(
                    *host_tier, host_tier_chunks, host_tier->chunks(), reclaim,
                    rebal_ram_floor, rebal_vram_keep, rebal_ram_floor, /*allow_thp=*/false);
                (void) apply_host_tier_bank_policy(host_tier->attached_chunks());
            }
        }
        const int final_attached = host_tier->attached_chunks();
        host_tier_target_chunks =
            host_tier_rebalance_donor_target(donor_target_before, final_attached, total_pinned, chunk_b);
        host_tier_reattach_block = ds41_host_tier_reattach_block(
            final_attached, host_tier_target_chunks, rec_att.added, reclaim, /*first_fit=*/false,
            rec_att.ram_stopped || !rec_ram_ok, rec_att.vram_stopped || rec_att.alloc_failed || !rec_vram_ok);
        if (final_attached < donor_before) {
            std::fprintf(stderr,
                         "deepseek41: layers %d..%d, host-tier rebalance donor %d -> %d chunks (-%.2f GiB; misses=%llu)\n",
                         lo, hi - 1, donor_before, final_attached,
                         double(size_t(donor_before - final_attached) * chunk_b) / double(size_t(1) << 30),
                         static_cast<unsigned long long>(mine.decode_misses));
        }
    }

    // Lockstep across all ranks so the step counter, cooldown, and miss window stay identical cluster-wide.
    decode_miss_window.reset();
    if (total_pinned > 0) ++host_tier_rebalance_steps;
    host_tier_rebalance_cooldown = 2;
}

void Ds41Cuda::finish_request_idle() noexcept {
    if (host_tier_reattach_block == Ds41HostTierBlock::Ram && host_tier_can_attach_now())
        host_tier_reattach_block = Ds41HostTierBlock::None;
    sync_idle_pending(/*include_refill=*/true);
}

// Between requests: refill the lent banks for at most kDs41IdleDrainMs (the server holds the generation lock meanwhile,
// so a request arriving now waits at most that long) and re-attach detached elastic HostTier chunks serially across
// local multi-GPU ranks; what is left continues on the next idle slice while idle_pending() stays true.
void Ds41Cuda::drain_idle() {
    if (unusable.load(std::memory_order_acquire)) {
        cluster_idle_pending.store(false, std::memory_order_release);
        if (tp) tp->shutdown();
        return;
    }
    try {
        release_mm_img_host();
        // Try returning any deferred loans once per idle wake; clear lent_retry_pending beforehand so
        // BankReturn::Later (VRAM still tight, zero progress) never spins idle_pending().
        lent_retry_pending = false;
        return_device_memory();
        pending_async_promotes.clear();
        bool hit_time_budget = false;
        const size_t budget = current_peer_drip_budget();
        if (budget > 0 && bank && bank->refill_queued()) {
            const auto start = std::chrono::steady_clock::now();
            const cudaStream_t copies = bank_miss_stream ? bank_miss_stream : s();
            const bool ram_only = host_tier_ram_only_refill();
            try {
                while (bank->drip_refill(budget, ram_only) > 0) {
                    ds41_check(cudaStreamSynchronize(copies), "draining idle expert refill copies");
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - start)
                                        .count();
                    if (us >= int64_t(kDs41IdleDrainMs) * 1000) {
                        hit_time_budget = true;
                        break;
                    }
                }
            } catch (const std::exception &e) {
                const bool is_oom = dynamic_cast<const std::bad_alloc *>(&e) != nullptr ||
                                    std::strstr(e.what(), "out of memory") != nullptr;
                const cudaError_t cerr = cudaGetLastError();
                const bool cuda_ok = (cerr == cudaSuccess || cerr == cudaErrorMemoryAllocation);
                const bool drained = cuda_ok && drain_streams();
                if (!drained) unusable = true;
                if (!is_oom || !drained || unusable || (tp && !tp->alive())) throw;
                std::fprintf(stderr, "deepseek41: bank refill stopped: %s\n", e.what());
                for (int l = 0; l < int(local.size()); ++l) bank->queue_refill(l, {});
            }
        }
        if (tp && tp->world() > 1) {
            if (!tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
            std::array<int32_t, TpComm::kMaxRanks> bars{};
            for (int turn = tp->world() - 1; turn >= 0; --turn) {
                if (tp->rank() == turn) fit_host_tier(0);
                int32_t bar = turn;
                tp->ctl_all_gather(&bar, bars.data(), sizeof(bar));
                if (!tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
            }
        } else {
            fit_host_tier(0);
        }
        sync_idle_pending(/*include_refill=*/hit_time_budget);
    } catch (...) {
        fail_split_idle();
        throw;
    }
}

void Ds41Cuda::finish_peer_prefill_borrow(Ds41PrefillBorrow &borrow) {
    // Final window sent to the next rank: once send completes, release pf_work and seed this rank's
    // borrowed banks while downstream ranks finish prefill. Under partial-RAM HostTier, drain all
    // RAM-resident queued experts asynchronously on bank_miss_stream (drip_from_loader keeps s() unblocked
    // so pick_next_token never stalls on refill H2D); otherwise cap refill to current_peer_drip_budget().
    synchronize_blocking("waiting for prefill peer relay send");
    release_prefill_borrow(borrow, /*allow_refill=*/true);
    const size_t drip_b = host_tier_ram_only_refill() ? (SIZE_MAX / 4) : current_peer_drip_budget();
    if (drip_b > 0) drip_refill_quietly(drip_b);
}

void Ds41Cuda::seed_refill(int l, const std::vector<int> &experts) {
    const size_t slots = size_t(std::max(0, bank->slots(l)));
    if (experts.empty() || slots == 0) return;
    if (host_tier_ram_only_refill() && host_tier->has_layer(l)) {
        std::vector<int> ram_first;
        ram_first.reserve(std::min(experts.size(), slots));
        for (int id : experts) {
            if (ram_first.size() >= slots) break;
            if (host_tier->peek(l, id) >= 0) ram_first.push_back(id);
        }
        ram_first = bank->fit_subset(l, ram_first);
        if (!ram_first.empty()) {
            load_bank(*bank, l, ram_first, size_t(kDs41RefillSeedSlots), slots);
            return;
        }
        // None of `experts` is RAM-resident: seed a single expert to allocate the bank without stalling on
        // kDs41RefillSeedSlots synchronous NVMe reads per borrowed layer; decode fills remaining slots from RAM hits.
        load_bank(*bank, l, experts, size_t(1), size_t(1));
        return;
    }
    const auto fitted = bank->fit_subset(l, experts);
    load_bank(*bank, l, fitted.empty() ? experts : fitted, size_t(kDs41RefillSeedSlots), slots);
}

uint32_t Ds41Cuda::prefill_layer_major_window(const uint32_t *ids, int wpos, int n, int widx, bool do_sample,
                                              uint32_t cached, uint32_t full_total, Ds41PrefillWork &pf,
                                              Ds41PrefillBorrow &borrow) {
    const int H = cfg.hidden, hc = cfg.hc_mult, F = cfg.ff_exp, K = cfg.n_experts_used, E = cfg.n_experts;
    const int D = cfg.head_dim, heads = cfg.n_heads;
    const int attn_chunk = std::min(n, pf.attn_chunk);
    const int dspark_total_end = std::max(int(full_total), wpos + n);
    const int dspark_keep_from = dspark ? std::max(0, dspark_total_end - dspark->ring_cap()) : dspark_total_end;
    const int dspark_keep_start = std::max(wpos, dspark_keep_from);
    const int dspark_keep_n = dspark ? std::max(0, (wpos + n) - dspark_keep_start) : 0;
    const int dspark_keep_off = dspark_keep_start - wpos;
    const Ds41YocoPlan yoco = plan_yoco(dspark_total_end);
    const size_t h_stride = size_t(hc) * size_t(H);
    auto relay_yoco = [&](const Ds41Cut &cut, bool send, int boundary_layer) {
        const int relay_off = std::clamp(yoco.start_in(boundary_layer) - wpos, 0, n);
        if (relay_off > 0) relay_ckv_only(cut, send, wpos, relay_off);
        if (relay_off < n) {
            relay_buffers(cut, send, wpos + relay_off, n - relay_off,
                          pf.h + size_t(relay_off) * h_stride, pf.pre + size_t(relay_off) * size_t(hc),
                          pf.topk_counts ? (pf.topk_counts + relay_off) : nullptr,
                          pf.topk_ids ? (pf.topk_ids + size_t(relay_off) * size_t(cfg.indexer_top_k)) : nullptr,
                          pf.cand ? (pf.cand + size_t(relay_off) * size_t(pf.cand_stride)) : nullptr,
                          pf.cand_stride);
        }
    };
    auto finish_layer = [&](int l) {
        lap(Ds41Prof::expert);
        if ((!tp || tp->rank() == 0) && prefill_observer) {
            const uint32_t layer_done =
                uint32_t(wpos) + uint32_t(uint64_t(n) * uint64_t(l - lo + 1) / uint64_t(cfg.n_layer));
            prefill_completed(s(), layer_done, full_total, cached);
        }
    };
    uint32_t next_out = 0;
    Ds41CancelGate gate{tp.get(), true};
    try {
        std::vector<uint8_t> img_mask;
        const bool has_img = pf_session.active && build_window_image_mask(pf_session.images, wpos, n, img_mask);
        if (prof.on) prof.begin_chunk(cache_stats(), bank ? bank->host_tier() : nullptr);
        pending_async_promotes.clear();
        valid = false;
        if (wpos == 0) history.clear();
        if (lo == 0) {
            gate.check();
            std::vector<int64_t> rows(static_cast<size_t>(n));
            for (int t = 0; t < n; ++t) rows[size_t(t)] = (has_img && img_mask[size_t(t)]) ? -1 : int64_t(ids[t]);
            const size_t emb_elems = size_t(n) * H;
            float *emb_buf = row_stage.take(emb_elems, "deepseek41: prefill row upload");
            embedding.gather_f32(rows.data(), size_t(n), emb_buf, reference_quant);
            ds41_check(cudaMemcpyAsync(pf.y, emb_buf, emb_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, s()), "uploading layer-major embeddings");
            row_stage.copied.record(s(), "deepseek41: prefill row upload");
            if (has_img) inject_window_image_embeddings(pf_session.images, wpos, n, pf.y);
            ds41_broadcast_embed(pf.y, pf.h, hc, H, n, s());
            ds41_init_pre(pf.pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            gate.follow();
            relay_yoco(incoming, false, lo);
            synchronize_blocking("waiting for incoming prefill peer relay");
            lap(Ds41Prof::relay_wait);
        }

        const std::vector<int64_t> hashes = advance_engram_hashes(ids, n, has_img ? img_mask.data() : nullptr);
        // Destroyed BEFORE `hashes` so any background prefill Engram gather drains before `hashes` goes out of scope.
        Ds41EngramPrefetcher::DrainGuard pf_engram_drain{engram_prefetch.get()};

        const int eng_cols = cfg.engram_cols;
        const size_t eng_w = size_t(eng_cols) * size_t(cfg.engram_head_dim);
        const size_t eng_eff_q = size_t(std::min(n, attn_chunk)) * heads * D;
        const bool fit_engram_in_q = eng_w > 0 && size_t(n) * eng_w <= eng_eff_q && size_t(hc + 1) * H <= eng_eff_q;
        const bool can_async_pf_engram = engram_prefetch && engram.is_open() && !hashes.empty() && fit_engram_in_q;
        // For long windows where full FP32 staging exceeds `pf.q`, warm the compact RowCache in the background
        // across all `n * eng_cols` hashes globally (zero extra staging memory, full scale-page dedup, overlaps L0 & L1..13).
        const bool can_cache_pf_engram = !fit_engram_in_q && engram_prefetch && engram.is_open() &&
                                         engram.cache_capacity_rows() > 0 && !hashes.empty() && eng_w > 0;
        std::vector<int> pf_engram_layers;
        if (can_async_pf_engram || can_cache_pf_engram) {
            for (int l = lo; l < hi; ++l)
                if (local[size_t(l - lo)].engram_gate && cfg.engram_index(l) >= 0) pf_engram_layers.push_back(l);
        }
        size_t next_pf_eng = 0;
        int prefetched_eidx = -1;
        float *prefetched_eng_buf = nullptr;
        auto maybe_prefetch_engram = [&](int cur_layer) {
            if ((!can_async_pf_engram && !can_cache_pf_engram) || prefetched_eidx >= 0) return;
            while (next_pf_eng < pf_engram_layers.size() && pf_engram_layers[next_pf_eng] <= cur_layer) ++next_pf_eng;
            if (next_pf_eng >= pf_engram_layers.size()) return;
            const int target_l = pf_engram_layers[next_pf_eng];
            // Full-staging prefetch launches 1..2 layers ahead so prior row_stage uploads have completed;
            // skip unoverlapped single-chunk cache-only prefetch when target_l == lo and n <= chunk.
            if (can_async_pf_engram && target_l > cur_layer + 2) return;
            if (can_cache_pf_engram && cur_layer < lo && target_l == lo && n <= chunk) return;
            const int eidx = cfg.engram_index(target_l);
            float *buf = can_async_pf_engram ? row_stage.take(size_t(n) * eng_w, "deepseek41: prefill row upload")
                                             : nullptr;
            const int64_t *layer_hashes = hashes.data() + size_t(eidx) * size_t(n) * size_t(eng_cols);
            engram_prefetch->start({{eidx, layer_hashes, size_t(n) * size_t(eng_cols), buf}},
                                   can_async_pf_engram && reference_quant);
            prefetched_eidx = eidx;
            prefetched_eng_buf = buf;
            ++next_pf_eng;
        };

        uint8_t *d_engram_skip = nullptr;
        if (has_img && engram.is_open()) {
            d_engram_skip = ensure_engram_skip(size_t(n));
            ds41_check(cudaMemcpyAsync(d_engram_skip, img_mask.data(), size_t(n),
                                      cudaMemcpyHostToDevice, s()), "uploading layer-major Engram image skip mask");
        }

        Ds41CkvF16Cache ckv_f16_cache{};
        if (compact_ckv && reference_quant && D == 512) {
            int need_ckv_rows = 0;
            for (int l = lo; l < hi; ++l) {
                if (cfg.kv_src_of[size_t(l)] >= 0 && cfg.compress_ratios[size_t(l)] > 0) {
                    const int rows = std::min<int>(max_compressed, (wpos + n) / cfg.compress_ratios[size_t(l)]);
                    need_ckv_rows = std::max(need_ckv_rows, rows);
                }
            }
            if (need_ckv_rows > 0) {
                const int alloc_rows = std::min<int>(max_compressed, ((need_ckv_rows + 1023) / 1024) * 1024);
                if (pf.try_ensure_ckv_f16(alloc_rows, D) && pf.ckv_f16_cap_rows >= need_ckv_rows) {
                    ckv_f16_cache.buf = pf.ckv_f16;
                    ckv_f16_cache.cap_rows = pf.ckv_f16_cap_rows;
                }
            }
        }

        if (can_cache_pf_engram) maybe_prefetch_engram(lo - 1);

        for (int l = lo; l < hi; ++l) {
            gate.check();
            const auto &w = local[l - lo];
            const int local_layer = l - lo;
            const int l_in_off = std::clamp(yoco.start_in(l) - wpos, 0, n);
            const int l_kv_off = std::clamp(yoco.start_kv(l) - wpos, 0, n);
            const int l_out_off = std::clamp(yoco.start_out(l) - wpos, 0, n);
            if (l_in_off >= n) {
                finish_layer(l);
                continue;
            }
            // DSpark taps the uniform stream mean ENTERING each target layer (before layer l runs).
            if (dspark_keep_n > 0) dspark->capture_tap(l, pf.h, nullptr, dspark_keep_off, dspark_keep_n);
            if (l_out_off > l_in_off) {
                const int pre_n = l_out_off - l_in_off;
                const size_t pre_big_in = (size_t(pre_n) * size_t(K) >= size_t(kDs41BatchAssign)) ? size_t(pf.batch_cap) * H : 0;
                ScopedPfView kv_view(pf, l_in_off, hc, H, cfg.indexer_top_k, /*shift_idx=*/false);
                ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, pre_big_in);
                run_prefill_attn_kv_only(*this, w, l, local_layer, wpos + l_in_off, pre_n,
                                         std::min(pre_n, pf.attn_chunk), pf, l_kv_off - l_in_off,
                                         l == yoco.cut_layer);
            }
            if (l_out_off >= n) {
                finish_layer(l);
                continue;
            }
            const int n_out = n - l_out_off;
            const int wpos_out = wpos + l_out_off;
            const int out_attn_chunk = std::min(n_out, pf.attn_chunk);
            ScopedPfView out_view(pf, l_out_off, hc, H, cfg.indexer_top_k, /*shift_idx=*/true);
            // Activate only when n_out * K >= kDs41BatchAssign so GEMM batching depends solely on n_out, never on retained pf_work size.
            const size_t big_in_elems = (size_t(n_out) * size_t(K) >= size_t(kDs41BatchAssign)) ? size_t(pf.batch_cap) * H : 0;
            {
            // Reuse pf.batch_xh (dead outside the routed expert lot loop) so dense prefill GEMMs run in one full batch.
            ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
            if (w.engram_gate) {
                if (l_out_off != 0) throw std::logic_error("deepseek41: YOCO pruned an Engram layer");
                const int cols = cfg.engram_cols;
                const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                const int eidx = cfg.engram_index(l);
                const int64_t *layer_hashes = hashes.data() + size_t(eidx) * size_t(n) * cols;
                const bool pre_dq = dequant_once(w.engram.mat);
                if (fit_engram_in_q) {
                    const size_t eng_elems = size_t(n) * engram_w;
                    float *eng_buf = nullptr;
                    if (prefetched_eidx == eidx && prefetched_eng_buf) {
                        engram_prefetch->wait(eidx);
                        eng_buf = prefetched_eng_buf;
                        prefetched_eidx = -1;
                        prefetched_eng_buf = nullptr;
                    } else {
                        eng_buf = row_stage.take(eng_elems, "deepseek41: prefill row upload");
                        engram.gather_f32(layer_hashes, size_t(n) * cols, eng_buf, reference_quant);
                    }
                    ds41_check(cudaMemcpyAsync(pf.q, eng_buf, eng_elems * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                    row_stage.copied.record(s(), "deepseek41: prefill row upload");
                    const int eng_step = int(std::min<size_t>(size_t(n), eng_eff_q / (size_t(hc + 1) * H)));
                    for (int d = 0; d < n; d += eng_step) {
                        const int nd = std::min(eng_step, n - d);
                        project_with_dequant(w.engram.mat, pf.q + size_t(d) * engram_w, pf.attended, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, pf.attended, w.engram_gate, hc, H, cfg.rms_eps, nd, s(),
                                          d_engram_skip ? d_engram_skip + d : nullptr);
                    }
                } else {
                    if (prefetched_eidx == eidx && !prefetched_eng_buf) {
                        engram_prefetch->wait(eidx);
                        prefetched_eidx = -1;
                    }
                    for (int d = 0; d < n; d += chunk) {
                        const int nd = std::min(chunk, n - d), count = nd * cols;
                        const size_t elems = size_t(count) * size_t(cfg.engram_head_dim);
                        float *eng_buf = row_stage.take(elems, "deepseek41: prefill row upload");
                        engram.gather_f32(layer_hashes + size_t(d) * cols, count, eng_buf, reference_quant);
                        ds41_check(cudaMemcpyAsync(engram_input, eng_buf, elems * sizeof(float),
                                                  cudaMemcpyHostToDevice, s()), "uploading layer-major Engram rows");
                        row_stage.copied.record(s(), "deepseek41: prefill row upload");
                        project_with_dequant(w.engram.mat, engram_input, engram_output, nd, pre_dq);
                        ds41_engram_apply(pf.h + size_t(d) * hc * H, engram_output, w.engram_gate, hc, H, cfg.rms_eps, nd, s(),
                                          d_engram_skip ? d_engram_skip + d : nullptr);
                    }
                }
                lap(Ds41Prof::embed);
            }
            // Prefetch upcoming Engram layer while this layer's GPU/CPU attention + MoE run.
            maybe_prefetch_engram(l);
            run_prefill_attn_sublayer(*this, w, l, local_layer, wpos_out, n_out, out_attn_chunk, pf, nullptr,
                                      ckv_f16_cache.buf ? &ckv_f16_cache : nullptr);
            }

            // FFN sublayer: mHC prepare, router, shared expert, and routed experts.
            const float limit = cfg.swiglu_clamp_exp[l];
            if (w.float_experts[0].p) {
                run_prefill_float_moe_sublayer(*this, w, l, wpos_out, n_out, pf);
            } else {
                // Full-window FFN prepare, router, pinned routed-ID D2H overlapped with shared expert GEMMs.
                const size_t total_asg = size_t(n_out) * K;
                const bool layer_borrowed = size_t(local_layer) < borrow.is_borrowed.size() && borrow.is_borrowed[size_t(local_layer)];
                const bool allow_window_cpu_lane = (n_out <= kDs41PlanPrefillMax);
                const bool want_cpu_pf_xh =
                    ds41_want_prefill_cpu_lane(*this, local_layer, n_out, allow_window_cpu_lane, layer_borrowed);
                bool xh_d2h_pending = false;
                A8Act win_shared_a8{};
                {
                ScopedInputHalf big_in(input_half, input_half_elems, pf.batch_xh, big_in_elems);
                prepare_into(w.ffn, pf.h, pf.pre, pf.y, pf.mix, pf.post, pf.comb, n_out, false, pf.xh, pf.h_ss);
                if (pf.a8_pf_shared_buf && size_t(local_layer) < moe_a8_in_desc.size() &&
                    moe_a8_in_desc[size_t(local_layer)].meta) {
                    const Mat &desc = moe_a8_in_desc[size_t(local_layer)];
                    const size_t sb = desc.fmt->a8_act_bytes(H, n_out);
                    if (sb > 0 && sb <= pf.a8_pf_shared_bytes) {
                        win_shared_a8 = desc.fmt->a8_act_view(pf.a8_pf_shared_buf, H, n_out);
                        desc.fmt->act_a8(desc, pf.y, n_out, H, win_shared_a8, s());
                    }
                }
                project_with_half_in(w.router.mat, pf.y, pf.xh, pf.route_scores, n_out);
                moe_common::route_sqrt_softplus(pf.route_scores, w.router_bias, pf.ids, pf.weights, E, K,
                                                cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n_out);
                ds41_check(cudaMemcpyAsync(pf.all_ids.data(), pf.ids, total_asg * sizeof(int),
                                          cudaMemcpyDeviceToHost, s()), "reading layer-major routed experts");
                ds41_check(cudaEventRecord(route_ev.get(), s()), "recording prefill router event");
                if (want_cpu_pf_xh) {
                    cudaStream_t d2h_s = bank_miss_stream ? bank_miss_stream : s();
                    if (d2h_s != s()) {
                        ds41_check(cudaStreamWaitEvent(d2h_s, route_ev.get(), 0),
                                   "ordering layer-major CPU activation D2H");
                    }
                    // on the stream: most layers do not use the CPU lane, and the host must not wait for their copy here
                    ds41_check(cudaMemcpyAsync(pf.cpu_xh.take_on(size_t(n_out) * size_t(H), d2h_s, "deepseek41: reading activations for the CPU lane"), pf.xh,
                                               size_t(n_out) * size_t(H) * sizeof(__half),
                                               cudaMemcpyDeviceToHost, d2h_s),
                               "reading layer-major activations for CPU lane");
                    pf.cpu_xh.copied.record(d2h_s, "deepseek41: reading activations for the CPU lane");
                    xh_d2h_pending = true;
                }
                run_prefill_shared_expert_sublayer(*this, w, l, n_out, out_attn_chunk, pf,
                                                   win_shared_a8.q ? &win_shared_a8 : nullptr);
                }

                // v3 full-bank fast path: 100% GPU resident routing + MMQ device tiles (zero D2H sync, zero CPU bucketing).
                bool used_gpu_resident = false;
                std::vector<int> full_slot_of;
                if (!layer_borrowed && !route_trace.prefill && !prof.on && has_mma_m16n8() &&
                    int(total_asg) <= pf.batch_cap && bank->full_bank(local_layer, full_slot_of)) {
                    const Mat gm = bank->bank_mat(local_layer, 0);
                    const Mat um = bank->bank_mat(local_layer, 1);
                    const Mat dm = bank->bank_mat(local_layer, 2);
                    const int gfid = gm.fmt ? gm.fmt->gemm_f32_id() : -1;
                    const int ufid = um.fmt ? um.fmt->gemm_f32_id() : -1;
                    const int dfid = dm.fmt ? dm.fmt->gemm_f32_id() : -1;
                    const bool all_mmq = pf.mq_x && pf.mq_a &&
                                         mmq_supports(gfid, H) && mmq_supports(ufid, H) && mmq_supports(dfid, F) &&
                                         mmq_act_layout(gfid) == mmq_act_layout(ufid);
                    const int tb_min = mmq_device_tiles_bound(int(total_asg), E, 8);
                    if (all_mmq && tb_min <= pf.tiles_cap) {
                        const uint64_t sig = bank->bank_gen(local_layer);
                        auto &ent = res_slot_cache[size_t(local_layer)];
                        if (!ent.dev || ent.count != E) {
                            void *p = nullptr;
                            ds41_check(cudaMalloc(&p, size_t(E) * sizeof(int)), "allocating full-bank slot map");
                            ent.dev.reset(p);
                            ent.count = E;
                            ent.sig = 0;
                            ent.host_slots.clear();
                        }
                        if (ent.sig != sig) {
                            ent.sig = sig;
                            if (ent.host_slots != full_slot_of) {
                                ent.host_slots = full_slot_of;
                                ds41_check(cudaMemcpyAsync(ent.dev.get(), ent.host_slots.data(), size_t(E) * sizeof(int),
                                                          cudaMemcpyHostToDevice, s()), "uploading full-bank slot map");
                            }
                        }
                        const size_t group_ints = size_t(E) * size_t(n_out);
                        pf.ensure_groups(0, group_ints);
                        mmq_build_resident_pass(pf.ids, int(total_asg), static_cast<const int *>(ent.dev.get()), E, n_out,
                                                pf.d_counts[0], pf.d_groups[0], s());
                        mmq_quantize_act(pf.xh, n_out, H, pf.mq_x, s(), mmq_act_layout(gfid));
                        const bool ok_g = mmq_expert_gemm(gfid, static_cast<const uint8_t *>(gm.p), gm.aux, tiled_experts && tiled_block_bytes(gfid) > 0, F, H,
                                                          pf.d_counts[0], nullptr, pf.d_groups[0], n_out, E, K, pf.mq_x, n_out,
                                                          pf.batch_gate_b, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr, int(total_asg));
                        const bool ok_u = ok_g && mmq_expert_gemm(ufid, static_cast<const uint8_t *>(um.p), um.aux, tiled_experts && tiled_block_bytes(ufid) > 0, F, H,
                                                                  pf.d_counts[0], nullptr, pf.d_groups[0], n_out, E, K, pf.mq_x, n_out,
                                                                  pf.batch_up_b, pf.d_tiles, pf.tiles_cap, s(), pf.batch_gate_b, pf.batch_act, int(total_asg), limit);
                        if (!ok_u)
                            throw std::runtime_error("deepseek41: full-bank MMQ gate/up GEMM failed");
                        mmq_quantize_act(pf.batch_act, int(total_asg), F, pf.mq_a, s(), mmq_act_layout(dfid));
                        if (!mmq_expert_gemm(dfid, static_cast<const uint8_t *>(dm.p), dm.aux, tiled_experts && tiled_block_bytes(dfid) > 0, H, F,
                                             pf.d_counts[0], nullptr, pf.d_groups[0], n_out, E, 1, pf.mq_a, int(total_asg),
                                             pf.down_b, pf.d_tiles, pf.tiles_cap, s(), nullptr, nullptr, int(total_asg)))
                            throw std::runtime_error("deepseek41: full-bank MMQ down GEMM failed");
                        if (auto *ht = bank->host_tier()) ht->mark_layer_seen(local_layer);
                        bank->det_tick();
                        used_gpu_resident = true;
                    }
                }

                if (used_gpu_resident) {
                    if (xh_d2h_pending) {
                        pf.cpu_xh.copied.before(s(), "deepseek41: unused activations for the CPU lane");
                        xh_d2h_pending = false;
                    }
                    moe_common::moe_sum(pf.down_b, pf.weights, cfg.n_expert_shared ? pf.y : nullptr, pf.y, K, H, s(), n_out);
                } else {
                    run_prefill_routed_moe_lots(*this, l, local_layer, wpos_out, n_out, cached,
                                                /*allow_cpu_lane=*/allow_window_cpu_lane, pf.all_ids.data(),
                                                pf.xh, pf.down_b, pf.y, pf.weights, pf, borrow, gate, xh_d2h_pending,
                                                win_shared_a8.q ? &win_shared_a8 : nullptr);
                }
                hc_post_window(pf.y, pf.h, pf.post, pf.comb, n_out);
            }
            finish_layer(l);
        }

        gate.commit();
        pf.cpu_out.copied.wait("deepseek41: CPU prefill outputs");
        if (cpu_exec) cpu_exec->park();
        if (hi < cfg.n_layer) {
            relay_yoco(outgoing, true, hi);
            lap(Ds41Prof::relay_send);
            if (do_sample && bank && (borrow.release_work_after || bank->refill_queued())) {
                finish_peer_prefill_borrow(borrow);
            }
        }

        if (hi == cfg.n_layer && do_sample) {
            ds41_hc_pre(pf.h + size_t(n - 1) * hc * H, pf.pre + size_t(n - 1) * hc, x, hc, H, 1, s());
            const bool head_half = head.mat.fmt && !head.mat.fmt->has_a8() &&
                                   1 <= head.mat.fmt->max_matvec_cols() &&
                                   size_t(H) <= input_half_elems;
            common::rmsnorm(x, final_norm, x, head_half ? input_half : nullptr, H, cfg.rms_eps, s());
            if (head_half) project_half(head.mat, x, input_half, scores);
            else project(head.mat, x, scores, 1);
        }
        // only spec_prefill_step samples here (prefill_state never asks for a token): the client's sampling
        if (do_sample) next_out = pick_next_token(uint32_t(wpos + n), /*need_logits_on_rank0=*/true, /*client=*/true);
        // Ingest retained prefill taps after pick_next_token so TTFT / Rank-0 broadcast is never delayed.
        if (dspark_keep_n > 0) {
            Ds41DsparkIngestScratch isc{};
            isc.blas = blas.get();
            isc.w_buf = reinterpret_cast<__half *>(pf.down_b);
            isc.w_halfs = pf.down_b ? size_t(pf.win_cap) * size_t(K) * size_t(H) : 0;
            isc.x_buf = reinterpret_cast<__half *>(pf.batch_slab);
            isc.x_halfs = pf.batch_slab_halfs;
            isc.y_buf = pf.y;
            isc.y_floats = size_t(pf.win_cap) * size_t(H);
            isc.scales_buf = pf.weights;
            isc.scales_floats = size_t(pf.win_cap) * size_t(K);
            dspark->ingest_context(dspark_keep_start, dspark_keep_n, &isc);
        }
        // On single-GPU or after rank 0 received the final sampled logits from the last rank,
        // every rank has completed up to wpos + n; on intermediate split windows keep layer-level progress.
        if (!tp || (tp->rank() == 0 && do_sample))
            prefill_completed(s(), uint32_t(wpos + n), full_total, cached);
        if (tp && (hi < cfg.n_layer || dspark_keep_n > 0)) synchronize_blocking("waiting for prefill peer completion");
        else synchronize();
        lap(Ds41Prof::head);
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        position = uint32_t(wpos + n);
        record_cached(ids, uint32_t(wpos), n, yoco.min_swa_retained(wpos, n));
        valid = true;
        if (prof.on) prof.end_chunk(tp ? tp->rank() : 0, widx, wpos, n, cache_stats(), bank ? bank->host_tier() : nullptr);
    } catch (const PrefillCancelled &) {
        finish_prefill_cancel(gate.broadcast);
        throw;
    } catch (...) {
        valid = false;
        first_logits_ready = false;
        clear_session_state();
        if (tp) tp->shutdown();
        const bool drained = drain_streams();
        if (!drained || tp) unusable = true;
        throw;
    }
    return next_out;
}

void Ds41Cuda::prefill_layer_major(const uint32_t *ids, int pos, int total) {
    const int win_cap = ds41_balanced_prefill_window(total, pf_window, chunk, kDs41PlanPrefillMax);
    const int cand_stride = request_cand_stride(size_t(pos) + size_t(total));
    const uint32_t full_total = uint32_t(pos) + uint32_t(total);
    Ds41PrefillBorrow borrow;
    Ds41PrefillWork *work = nullptr;
    int super_cap = win_cap;
    try {
        super_cap = prepare_super_prefill(total, win_cap, cand_stride, borrow, /*keep_dspark_last_win=*/false,
                                          int(full_total));
        work = &ensure_prefill_work(win_cap, cand_stride);
    } catch (...) {
        fail_prefill_setup(borrow);
        throw;
    }
    try {
        Ds41PrefillWork &pf = *work;
        for (int off = 0, widx = 0; off < total;) {
            const int n = ds41_super_prefill_step_tokens(pos + off, size_t(total - off), win_cap, super_cap, chunk,
                                                         int(full_total), cluster_dspark_ring_cap, true);
            if (super_pf_work && n > win_cap && n <= super_pf_work->super_cap) {
                (void)prefill_layer_major_super(ids + off, pos + off, n, false, 0, full_total, pf, *super_pf_work, borrow);
                ++widx;
            } else {
                for (int soff = 0; soff < n; soff += win_cap, ++widx) {
                    const int nw = std::min(win_cap, n - soff);
                    (void)prefill_layer_major_window(ids + off + soff, pos + off + soff, nw, widx, false, 0,
                                                     full_total, pf, borrow);
                }
            }
            off += n;
        }
        release_prefill_borrow(borrow, /*allow_refill=*/true);
        shrink_host_rows();
    } catch (...) {
        release_prefill_borrow(borrow, /*allow_refill=*/false);
        shrink_host_rows();
        throw;
    }
}

}  // namespace tqllm
