#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"

#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "device_free_cuda.hpp"
#include "ds41_kernels.cuh"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "prefill_observer_cuda.hpp"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>

namespace tqllm {
using namespace tqllm_cuda;

// Symmetric 1-byte cancel gate shared by forward() and prefill_layer_major_window().
// Rank 0 broadcasts exactly one byte per chunk/window (1 = cancel before NCCL, 0 = commit to relay);
// followers read it before posting NCCL recv. A predicate throw before ctl_send(1) leaves broadcast=false
// so the catch block shuts down TpComm instead of desynchronizing ranks.
void Ds41CancelGate::check() {
    if (!enabled || (tp && tp->rank() != 0)) return;
    if (!prefill_cancelled()) return;
    if (tp && !sent) {
        const uint8_t f = 1;
        tp->ctl_send(&f, 1);
        sent = true;
    }
    broadcast = true;
    throw PrefillCancelled();
}

void Ds41CancelGate::commit() {
    check();
    if (enabled && tp && tp->rank() == 0 && !sent) {
        const uint8_t f = 0;
        tp->ctl_send(&f, 1);
        sent = true;
    }
}

void Ds41CancelGate::follow() {
    if (!enabled || !tp || tp->rank() == 0) return;
    uint8_t cancelled = 0;
    tp->ctl_recv(&cancelled, 1);
    if (cancelled) {
        broadcast = true;
        throw PrefillCancelled();
    }
}

void Ds41Cuda::finish_prefill_cancel(bool broadcast) {
    valid = false;
    generated.clear();
    clear_session_state();
    first_logits_ready = false;
    if (!broadcast) {
        if (tp) {
            unusable = true;
            tp->shutdown();
        }
        if (!drain_streams()) unusable = true;
        if (pf_work) pf_work->cpu_out_pending = false;
        return;
    }
    if (!drain_streams()) {
        unusable = true;
        if (pf_work) pf_work->cpu_out_pending = false;
        if (tp) tp->shutdown();
        throw std::runtime_error("deepseek41: synchronizing CUDA streams after prefill cancel failed");
    }
    if (pf_work) pf_work->cpu_out_pending = false;
}

bool Ds41Cuda::dequant_once(const Mat &w) {
    if (!w.fmt) return false;
    w.fmt->dequant_h(w, dequant_half, s());
    dequant_owner = w.p;
    return true;
}

void Ds41Cuda::project_with_dequant(const Mat &w, const float *input, float *output, int n, bool already_dequantized) {
    if (n <= 0) return;
    const float one = 1.f, zero = 0.f;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    if (!w.fmt) {
        const auto *weights = static_cast<const float *>(w.p);
        if (n <= kDs41VerifyMax) {
            const int sp = main_split_buf
                               ? ds41_f32_mv_splits(w.rows, w.cols, 1, sm_count, main_split_cap / size_t(kDs41VerifyMax))
                               : 0;
            if (sp >= 2) {
                common::mv_f32_splitk(weights, input, output, main_split_buf, w.rows, w.cols, n, sp, s());
                return;
            }
            common::mv_f32(weights, input, output, w.rows, w.cols, n, s());
            return;
        }
        if (n >= 256 && reference_quant && w.rows >= 128 && w.cols >= 1024 && tqllm::has_mma_m16n8()) {
            status = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols, &one,
                                  weights, CUDA_R_32F, w.cols, input, CUDA_R_32F, w.cols, &zero,
                                  output, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
        } else {
            status = cublasSgemm(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                                 &one, weights, w.cols, input, w.cols, &zero, output, w.rows);
        }
    } else {
        if (size_t(w.cols) > input_half_elems)
            throw std::runtime_error("deepseek41: projection width exceeds input_half buffer");
        if (!already_dequantized && n <= w.fmt->max_matvec_cols()) {
            common::f32_to_half(input, input_half, n * w.cols, s());
            w.fmt->matvec_f32(w, input_half, output, n, s());
            return;
        }
        if (!already_dequantized && w.cols % 64 == 0 && w.fmt->has_gemm() &&
            n <= w.fmt->fused_gemm_cols() && size_t(n) * size_t(w.cols) <= input_half_elems) {
            common::f32_to_half(input, input_half, n * w.cols, s());
            if (w.fmt->gemm_f32(w, input_half, output, n, s())) return;
        }
        if (already_dequantized) {
            if (dequant_owner != w.p)
                throw std::logic_error("deepseek41: dequant_half does not hold the requested matrix");
        } else {
            dequant_once(w);
        }
        const int step = int(std::min<size_t>(input_half_elems / size_t(w.cols),
                                              size_t(std::numeric_limits<int>::max() / std::max(1, w.cols))));
        for (int d = 0; d < n; d += step) {
            const int nd = std::min(step, n - d);
            common::f32_to_half(input + size_t(d) * w.cols, input_half, nd * w.cols, s());
            status = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, nd, w.cols, &one,
                                 dequant_half, CUDA_R_16F, w.cols, input_half, CUDA_R_16F, w.cols,
                                 &zero, output + size_t(d) * w.rows, CUDA_R_32F, w.rows,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS) break;
        }
    }
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: projection GEMM failed with status " + std::to_string(status));
}

void Ds41Cuda::project_with_half_in(const Mat &w, const float *input_f32, const __half *input_h, float *output, int n) {
    if (n <= 0) return;
    if (!w.fmt || !input_h) {
        project(w, input_f32, output, n);
        return;
    }
    if (n <= w.fmt->max_matvec_cols()) {
        w.fmt->matvec_f32(w, input_h, output, n, s());
        return;
    }
    if (w.cols % 64 == 0 && w.fmt->has_gemm() && n <= w.fmt->fused_gemm_cols() &&
        w.fmt->gemm_f32(w, input_h, output, n, s())) {
        return;
    }
    dequant_once(w);
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t status = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols, &one,
                                               dequant_half, CUDA_R_16F, w.cols, input_h, CUDA_R_16F, w.cols,
                                               &zero, output, CUDA_R_32F, w.rows,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: projection GEMM failed with status " + std::to_string(status));
}

void Ds41Cuda::project_with_half_weights(const Mat &w, const __half *w_h, const float *input, float *output, int n) {
    if (n <= 0) return;
    if (!w.fmt || !w_h) {
        project(w, input, output, n);
        return;
    }
    if (size_t(w.cols) > input_half_elems)
        throw std::runtime_error("deepseek41: projection width exceeds input_half buffer");
    const float one = 1.f, zero = 0.f;
    const int step = int(std::min<size_t>(input_half_elems / size_t(w.cols),
                                          size_t(std::numeric_limits<int>::max() / std::max(1, w.cols))));
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    for (int d = 0; d < n; d += step) {
        const int nd = std::min(step, n - d);
        common::f32_to_half(input + size_t(d) * w.cols, input_half, nd * w.cols, s());
        status = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, nd, w.cols, &one,
                              w_h, CUDA_R_16F, w.cols, input_half, CUDA_R_16F, w.cols,
                              &zero, output + size_t(d) * w.rows, CUDA_R_32F, w.rows,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS) break;
    }
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41: projection GEMM failed with status " + std::to_string(status));
}

void Ds41Cuda::project(const Mat &w, const float *input, float *output, int n) {
    project_with_dequant(w, input, output, n, false);
}

void Ds41Cuda::project_half(const Mat &w, const float *input_f32, const __half *input_h, float *output) {
    if (w.fmt && size_t(w.cols) > input_half_elems)
        throw std::runtime_error("deepseek41: projection width exceeds input_half buffer");
    if (w.fmt && input_h && 1 <= w.fmt->max_matvec_cols()) {
        w.fmt->matvec_f32(w, input_h, output, 1, s());
        return;
    }
    project(w, input_f32, output, 1);
}

void Ds41Cuda::project_pair_half(const Mat &a, const Mat &b, const float *input_f32, const __half *input_h,
                                 float *out_a, float *out_b) {
    if (a.fmt && size_t(a.cols) > input_half_elems)
        throw std::runtime_error("deepseek41: projection width exceeds input_half buffer");
    if (b.fmt && size_t(b.cols) > input_half_elems)
        throw std::runtime_error("deepseek41: projection width exceeds input_half buffer");
    if (a.fmt && a.fmt == b.fmt && a.cols == b.cols && input_h && 1 <= a.fmt->max_matvec_cols() &&
        a.fmt->pair_matvec_f32(a, b, input_h, out_a, out_b, 1, s())) {
        return;
    }
    project_half(a, input_f32, input_h, out_a);
    project_half(b, input_f32, input_h, out_b);
}

void Ds41Cuda::prepare_into(const Ds41Mhc &w, const float *h_in, float *pre_io, float *x_out, float *mix_out,
                            float *post_out, float *comb_out, int n, bool overlap, __half *x_h_out,
                            double *h_ss_buf) {
    const bool fused_ss = !overlap && h_ss_buf != nullptr &&
                          ds41_hc_pre_rmsnorm_ss(h_in, pre_io, w.norm, x_out, x_h_out, h_ss_buf,
                                                 cfg.hc_mult, cfg.hidden, cfg.rms_eps, n, s());
    if (!fused_ss) {
        ds41_hc_pre(h_in, pre_io, x_out, cfg.hc_mult, cfg.hidden, n, s());
    }
    const auto mix_stream = overlap ? mhc_stream.get() : s();
    if (overlap) {
        // The previous post has produced h and this pre has consumed the lagged pre_io.
        ds41_check(cudaEventRecord(mhc_ready.get(), s()), "recording mHC input");
        ds41_check(cudaStreamWaitEvent(mix_stream, mhc_ready.get(), 0), "waiting for mHC input");
    }
    if (!fused_ss) {
        common::rmsnorm(x_out, w.norm, x_out, x_h_out, cfg.hidden, cfg.rms_eps, s(), n);
    }
    const auto &fn = w.fn.mat;
    if (overlap) {
        const int sp = (mhc_split_buf && n <= kDs41VerifyMax)
                           ? ds41_f32_mv_splits(fn.rows, fn.cols, 1, sm_count, mhc_split_cap / size_t(kDs41VerifyMax))
                           : 0;
        if (sp >= 2)
            common::mv_f32_splitk(static_cast<const float *>(fn.p), h_in, mix_out, mhc_split_buf, fn.rows, fn.cols, n, sp, mix_stream);
        else
            common::mv_f32(static_cast<const float *>(fn.p), h_in, mix_out, fn.rows, fn.cols, n, mix_stream);
    } else {
        project(fn, h_in, mix_out, n);
    }
    ds41_hc_mixes(h_in, mix_out, w.scale, w.base, pre_io, post_out, comb_out, cfg.hc_mult, cfg.hidden,
                  cfg.hc_sinkhorn_iters, cfg.rms_eps, cfg.hc_eps, n, mix_stream,
                  fused_ss ? h_ss_buf : nullptr);
    if (overlap) {
        ds41_check(cudaGetLastError(), "launching mHC mixes");
        ds41_check(cudaEventRecord(mhc_done.get(), mix_stream), "recording mHC mixes");
    }
}

void Ds41Cuda::prepare_at(const Ds41Mhc &w, const float *h_in, float *pre_io, float *post_out, float *comb_out, int n) {
    prepare_into(w, h_in, pre_io, x, mix, post_out, comb_out, n);
}

void Ds41Cuda::compress_into(const Ds41Layer &w, int layer, const float *freq, int pos, int n,
                             const float *x_in, float *vals, float *gates, float *lat, float *ik_out,
                             const __half *x_in_h, const int *pos_dev) {
    const int ratio = cfg.compress_ratios[layer], D = cfg.head_dim, ik_dim = cfg.indexer_head_dim;
    const int row = pos / ratio, count = (pos + n) / ratio - row;
    if (ratio == 2) {
        if (n == 1 && x_in_h) {
            project_pair_half(w.compressor.mat, w.compressor_gate.mat, x_in, x_in_h, vals, gates);
        } else if (x_in_h && w.compressor.mat.fmt && w.compressor.mat.fmt == w.compressor_gate.mat.fmt &&
                   w.compressor.mat.cols == w.compressor_gate.mat.cols &&
                   n <= w.compressor.mat.fmt->max_matvec_cols() &&
                   w.compressor.mat.fmt->pair_matvec_f32(w.compressor.mat, w.compressor_gate.mat,
                                                         x_in_h, vals, gates, n, s())) {
            // Fused pair_matvec_f32 reads x_in_h once across compressor + compressor_gate.
        } else if (x_in_h) {
            project_with_half_in(w.compressor.mat, x_in, x_in_h, vals, n);
            project_with_half_in(w.compressor_gate.mat, x_in, x_in_h, gates, n);
        } else {
            project(w.compressor.mat, x_in, vals, n);
            project(w.compressor_gate.mat, x_in, gates, n);
        }
        if (verify_recording && verify_pending_v[layer] && verify_pending_g[layer]) {
            const size_t row_bytes = size_t(D) * sizeof(float);
            ds41_check(cudaMemcpyAsync(verify_pending_snap_v[layer], pending_values[layer], row_bytes,
                                      cudaMemcpyDeviceToDevice, s()), "saving verify compressor value snapshot");
            ds41_check(cudaMemcpyAsync(verify_pending_snap_g[layer], pending_gates[layer], row_bytes,
                                      cudaMemcpyDeviceToDevice, s()), "saving verify compressor gate snapshot");
            ds41_check(cudaMemcpyAsync(verify_pending_v[layer], vals, size_t(n) * row_bytes,
                                      cudaMemcpyDeviceToDevice, s()), "saving verify compressor values");
            ds41_check(cudaMemcpyAsync(verify_pending_g[layer], gates, size_t(n) * row_bytes,
                                      cudaMemcpyDeviceToDevice, s()), "saving verify compressor gates");
        }
        ds41_compress_pairs(vals, gates, pending_values[layer], pending_gates[layer], pos % 2, lat, D, n, s());
        if ((pos + n) % 2) {
            const size_t last = size_t(n - 1) * D, bytes = size_t(D) * sizeof(float);
            ds41_check(cudaMemcpyAsync(pending_values[layer], vals + last, bytes, cudaMemcpyDeviceToDevice, s()),
                       "saving pending compressor values");
            ds41_check(cudaMemcpyAsync(pending_gates[layer], gates + last, bytes, cudaMemcpyDeviceToDevice, s()),
                       "saving pending compressor gates");
        }
    } else {
        if (n == 1 && x_in_h) project_half(w.compressor.mat, x_in, x_in_h, lat);
        else if (x_in_h) project_with_half_in(w.compressor.mat, x_in, x_in_h, lat, n);
        else project(w.compressor.mat, x_in, lat, n);
    }
    if (!count) return;
    const bool ik_half = count >= 1 && w.ik.mat.fmt && count <= w.ik.mat.fmt->max_matvec_cols() &&
                         size_t(count) * size_t(D) <= input_half_elems;
    common::rmsnorm(lat, w.compressor_norm, lat, ik_half ? input_half : nullptr, D, cfg.rms_eps, s(), count);
    if (ik_half) project_with_half_in(w.ik.mat, lat, input_half, ik_out, count);
    else project(w.ik.mat, lat, ik_out, count);
    common::rmsnorm(ik_out, w.ik_norm, ik_out, nullptr, ik_dim, cfg.rms_eps, s(), count);
    ds41_rope_tail(ik_out, 1, ik_dim, cfg.rope_dim, freq, row * ratio, ratio, false, count, s(), pos_dev, ratio);
    ds41_rope_tail(lat, 1, D, cfg.rope_dim, freq, row * ratio, ratio, false, count, s(), pos_dev, ratio);
    const auto &cache = compressed[layer];
    if (compact_ckv) {
        ds41_ckv_write_fp4(lat, ik_out, cache.row_raw(0, true, 0), cache.row_raw(0, false, 0),
                           D, ik_dim, row, count, s(), pos_dev, ratio);
    } else {
        if (reference_quant) {
            ds41_fp4_round(ik_out, count, ik_dim, 32, false, s());
            ds41_fp4_round(lat, count, D, 16, true, s());
        }
        ds41_ckv_write(lat, ik_out, cache.row(0, true, 0), cache.row(0, false, 0), D, ik_dim, row, count, s());
    }
}

void Ds41Cuda::compress(const Ds41Layer &w, int layer, const float *freq, int pos, int n,
                        const __half *x_in_h, const int *pos_dev) {
    compress_into(w, layer, freq, pos, n, x, comp_values, comp_gates, latent, ik, x_in_h, pos_dev);
}

void Ds41Cuda::index_select_window(const Ds41Layer &w, int layer, const float *freq, int wpos, int n,
                                   const float *x_in, const float *qr_in, float *iw_out,
                                   int *tk_ids, int *tk_counts, uint8_t *cand, int cand_stride,
                                   const __half *x_in_h, const int *pos_dev, int max_valid_cap,
                                   const Ds41IndexScratch *pf_idx) {
    const int ratio = cfg.compress_ratios[layer], source = cfg.kv_src_of[layer], rd = cfg.rope_dim;
    const bool candidate_source = layer == cfg.candidate_source_layer;
    const bool masked = cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer;
    const int ih = cfg.indexer_heads, id = cfg.indexer_head_dim;
    const int max_visible = (wpos + n) / ratio;
    const bool need_iq = max_visible && (candidate_source || max_visible > cfg.indexer_top_k);
    bool pre_dq = false;
    lap(Ds41Prof::attn);
    if (need_iq) {
        if (n == 1 && x_in_h) project_half(w.iw.mat, x_in, x_in_h, iw_out);
        else if (x_in_h) project_with_half_in(w.iw.mat, x_in, x_in_h, iw_out, n);
        else project(w.iw.mat, x_in, iw_out, n);
        ds41_scale_f32(iw_out, 1.f / (std::sqrt(float(id)) * std::sqrt(float(ih))), n * ih, s());
        pre_dq = w.iq.mat.fmt && n > w.iq.mat.fmt->max_matvec_cols() && dequant_once(w.iq.mat);
    }
    ds41_check(cudaMemsetAsync(tk_ids, 0, size_t(n) * cfg.indexer_top_k * sizeof(int), s()), "clearing indexer IDs");

    if (pf_idx && pf_idx->scores_buf && pf_idx->aux_buf && !pos_dev && need_iq && n >= 256 &&
        max_visible <= max_compressed) {
        auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63u); };
        const int scores_stride = int((size_t(max_visible) + 7u) & ~size_t(7u));
        const int bmax_stride_win = candidate_source
            ? int(((size_t(max_visible) - 1u) / size_t(cfg.candidate_block_size) + 1u + 7u) & ~size_t(7u))
            : 0;
        const size_t per_tok_aux = size_t(ih) * size_t(id) + size_t(bmax_stride_win);
        const void *ik_ptr = compressed[source].row_raw(0, false, 0);
        const size_t max_t_scores = pf_idx->scores_floats / size_t(scores_stride);
        const size_t max_t_aux = (pf_idx->aux_floats > 64u) ? ((pf_idx->aux_floats - 64u) / per_tok_aux) : 0u;
        const int big_T = int(std::min<size_t>({size_t(n), size_t(512), max_t_scores, max_t_aux}));
        if (big_T > index_group) {
            float *ext_iq = pf_idx->aux_buf;
            const size_t iq_floats = align64(size_t(big_T) * size_t(ih) * size_t(id));
            float *ext_bmax = candidate_source ? (pf_idx->aux_buf + iq_floats) : nullptr;
            const __half *ik_f16_ptr = nullptr;
            if (compact_ckv && reference_quant && pf_idx->ik_f16_buf &&
                size_t(max_visible) * size_t(id) <= pf_idx->ik_f16_halfs &&
                ds41_dequant_ik_fp4_to_f16(ik_ptr, pf_idx->ik_f16_buf, max_visible, id, s())) {
                ik_f16_ptr = pf_idx->ik_f16_buf;
            }
            for (int d = 0; d < n; d += big_T) {
                const int nd = std::min(big_T, n - d);
                const int mv = (wpos + d + nd) / ratio;
                if (mv && (candidate_source || mv > cfg.indexer_top_k)) {
                    project_with_dequant(w.iq.mat, qr_in + size_t(d) * cfg.q_lora_rank, ext_iq, nd, pre_dq);
                    ds41_rope_tail(ext_iq, ih, id, rd, freq, wpos + d, 1, false, nd, s(), pos_dev, 0);
                    if (reference_quant) ds41_fp4_round(ext_iq, nd * ih, id, 32, false, s());
                }
                uint8_t *cand_d = cand ? cand + size_t(d) * size_t(cand_stride) : nullptr;
                ds41_indexer_select(ext_iq, iw_out + size_t(d) * ih, ik_ptr, cand_d, cand_d,
                                    tk_ids + size_t(d) * cfg.indexer_top_k, tk_counts + d,
                                    pf_idx->scores_buf, ext_bmax, ih, id, cfg.indexer_top_k,
                                    cfg.candidate_block_size, cfg.candidate_top_k_blocks,
                                    candidate_source, masked, ratio, wpos + d,
                                    scores_stride, cand_stride, nd, s(), bmax_stride_win,
                                    compact_ckv, compact_ckv && reference_quant, pos_dev, max_visible,
                                    ik_f16_ptr);
            }
            lap(Ds41Prof::index);
            return;
        }
    }

    for (int d = 0; d < n; d += chunk) {
        const int nd = std::min(chunk, n - d);
        const int mv = (wpos + d + nd) / ratio;
        if (need_iq && mv && (candidate_source || mv > cfg.indexer_top_k)) {
            project_with_dequant(w.iq.mat, qr_in + size_t(d) * cfg.q_lora_rank, iq, nd, pre_dq);
            ds41_rope_tail(iq, ih, id, rd, freq, wpos + d, 1, false, nd, s(), pos_dev, 0);
            if (reference_quant) ds41_fp4_round(iq, nd * ih, id, 32, false, s());
        }
        for (int g = 0; g < nd; g += index_group) {
            const int ng = std::min(index_group, nd - g);
            uint8_t *cand_g = cand ? cand + size_t(d + g) * size_t(cand_stride) : nullptr;
            ds41_indexer_select(iq + size_t(g) * ih * id, iw_out + size_t(d + g) * ih,
                                compressed[source].row_raw(0, false, 0), cand_g, cand_g,
                                tk_ids + size_t(d + g) * cfg.indexer_top_k, tk_counts + d + g,
                                index_scores, block_max, ih, id, cfg.indexer_top_k,
                                cfg.candidate_block_size, cfg.candidate_top_k_blocks,
                                candidate_source, masked, ratio, wpos + d + g,
                                max_compressed, cand_stride, ng, s(), block_stride,
                                compact_ckv, compact_ckv && reference_quant, pos_dev, max_valid_cap);
        }
    }
    lap(Ds41Prof::index);
}

void Ds41Cuda::attention_output_at(const Ds41Layer &w, const float *freq, int pos, int n,
                                   float *att, float *mid, float *gin, float *gout, float *y_out,
                                   const __half *const *oa_dq, const __half *ob_dq, bool oa_dq_contiguous,
                                   const int *pos_dev, bool att_is_half_fp8) {
    const int D = cfg.head_dim, heads = cfg.n_heads, rd = cfg.rope_dim;
    if (!att_is_half_fp8) ds41_rope_tail(att, heads, D, rd, freq, pos, 1, true, n, s(), pos_dev, 0);
    const int groups = cfg.o_groups, width = heads * D / groups, rank = cfg.o_lora_rank;
    const int att_stride = heads * D, mid_stride = groups * rank;
    const int oa_step = att_stride > 0
                            ? int(std::min<size_t>(input_half_elems / size_t(att_stride),
                                                   size_t(std::numeric_limits<int>::max() / att_stride)))
                            : 0;
    bool mid_is_half = false;
    bool has_quant_oa = false, all_quant_oa = (groups > 1);
    int oa_max_mv = std::numeric_limits<int>::max();
    if (groups > 1) {
        for (int group = 0; group < groups; ++group) {
            const Mat &gm = w.oa.groups[size_t(group)];
            if (gm.fmt) {
                has_quant_oa = true;
                oa_max_mv = std::min(oa_max_mv, gm.fmt->max_matvec_cols());
            } else {
                all_quant_oa = false;
            }
        }
        if (!has_quant_oa) oa_max_mv = 0;
    }
    if (groups == 1) {
        if (reference_quant) ds41_fp8_round(att, n * groups, width, s());
        if (oa_dq && oa_dq[0] && w.oa.mat.fmt) project_with_half_weights(w.oa.mat, oa_dq[0], att, mid, n);
        else project(w.oa.mat, att, mid, n);
    } else if (n == 1 && o_group_ids && w.oa.mat.fmt && w.oa.mat.cols == width &&
               size_t(heads) * size_t(D) <= input_half_elems &&
               w.oa.mat.fmt->grouped_matvec_f32_supported(w.oa.mat, groups, rank, input_half, mid, o_group_ids)) {
        if (reference_quant) ds41_fp8_round_to_half(att, input_half, groups, width, s());
        else common::f32_to_half(att, input_half, heads * D, s());
        if (!w.oa.mat.fmt->grouped_matvec_f32(w.oa.mat, input_half, mid, groups, rank, o_group_ids, s()))
            throw std::logic_error("deepseek41: grouped attention output projection unexpectedly unsupported");
    } else if (n >= 2 && n <= kDs41VerifyMax && o_group_dmaps[size_t(n)] && w.oa.mat.fmt && w.oa.mat.cols == width &&
               n <= oa_max_mv && size_t(n) * size_t(heads) * size_t(D) <= input_half_elems &&
               w.oa.mat.fmt->grouped_matvec_f32_supported(w.oa.mat, groups, rank, input_half, mid, o_group_dmaps[size_t(n)])) {
        if (reference_quant) ds41_fp8_round_to_half(att, input_half, n * groups, width, s());
        else common::f32_to_half(att, input_half, n * heads * D, s());
        if (!w.oa.mat.fmt->grouped_matvec_f32_dedup(w.oa.mat, input_half, mid, groups, rank, o_group_dmaps[size_t(n)], s()))
            throw std::logic_error("deepseek41: batched grouped attention output projection unexpectedly unsupported");
    } else if (n == 1 && all_quant_oa && oa_max_mv >= 1 && size_t(heads) * size_t(D) <= input_half_elems) {
        if (reference_quant) ds41_fp8_round_to_half(att, input_half, groups, width, s());
        else common::f32_to_half(att, input_half, heads * D, s());
        for (int group = 0; group < groups; ++group)
            project_half(w.oa.groups[size_t(group)], att + size_t(group) * width,
                         input_half + size_t(group) * width, mid + size_t(group) * rank);
    } else if (n > 1 && att_is_half_fp8 && oa_dq_contiguous && all_quant_oa && oa_dq && oa_dq[0]) {
        const bool mid_f16 = ob_dq && w.ob.mat.fmt && n > w.ob.mat.fmt->max_matvec_cols() &&
                             w.ob.mat.cols == mid_stride;
        mid_is_half = mid_f16;
        const float one = 1.f, zero = 0.f;
        const long long stride_a = (long long)(rank) * (long long)(width);
        const __half * att_h = reinterpret_cast<const __half *>(att);
        const cublasStatus_t status = mid_f16
            ? cublasGemmStridedBatchedEx(
                  blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, rank, n, width, &one,
                  oa_dq[0], CUDA_R_16F, width, stride_a,
                  att_h, CUDA_R_16F, att_stride, (long long)(width),
                  &zero, reinterpret_cast<__half *>(mid), CUDA_R_16F, mid_stride,
                  (long long)(rank), groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
            : cublasGemmStridedBatchedEx(
                  blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, rank, n, width, &one,
                  oa_dq[0], CUDA_R_16F, width, stride_a,
                  att_h, CUDA_R_16F, att_stride, (long long)(width),
                  &zero, mid, CUDA_R_32F, mid_stride, (long long)(rank),
                  groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("deepseek41: strided batched OA GEMM failed with status " + std::to_string(status));
    } else if (n > 1 && oa_step >= 1 && (!has_quant_oa || n > oa_max_mv)) {
        // Strided direct cuBLAS GEMM on att -> mid: avoids 8x gather_cols, 8x scatter_cols, and 7x f32_to_half.
        const bool fused_fp8 = reference_quant && all_quant_oa;
        if (reference_quant && !fused_fp8) ds41_fp8_round(att, n * groups, width, s());
        const bool mid_f16 = oa_dq_contiguous && all_quant_oa && oa_dq && oa_dq[0] && ob_dq && w.ob.mat.fmt &&
                             n > w.ob.mat.fmt->max_matvec_cols() && w.ob.mat.cols == mid_stride;
        mid_is_half = mid_f16;
        const float one = 1.f, zero = 0.f;
        for (int d = 0; d < n; d += oa_step) {
            const int nd = std::min(oa_step, n - d);
            if (fused_fp8) ds41_fp8_round_to_half(att + size_t(d) * att_stride, input_half, nd * groups, width, s());
            else if (has_quant_oa) common::f32_to_half(att + size_t(d) * att_stride, input_half, nd * att_stride, s());
            if (oa_dq_contiguous && all_quant_oa && oa_dq && oa_dq[0]) {
                const long long stride_a = (long long)(rank) * (long long)(width);
                const cublasStatus_t status = mid_f16
                    ? cublasGemmStridedBatchedEx(
                          blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, rank, nd, width, &one,
                          oa_dq[0], CUDA_R_16F, width, stride_a,
                          input_half, CUDA_R_16F, att_stride, (long long)(width),
                          &zero, reinterpret_cast<__half *>(mid) + size_t(d) * mid_stride, CUDA_R_16F, mid_stride,
                          (long long)(rank), groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
                    : cublasGemmStridedBatchedEx(
                          blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, rank, nd, width, &one,
                          oa_dq[0], CUDA_R_16F, width, stride_a,
                          input_half, CUDA_R_16F, att_stride, (long long)(width),
                          &zero, mid + size_t(d) * mid_stride, CUDA_R_32F, mid_stride, (long long)(rank),
                          groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (status != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("deepseek41: strided batched OA GEMM failed with status " + std::to_string(status));
                continue;
            }
            for (int group = 0; group < groups; ++group) {
                const Mat &gm = w.oa.groups[group];
                cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
                if (!gm.fmt) {
                    status = cublasSgemm(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, gm.rows, nd, gm.cols, &one,
                                         static_cast<const float *>(gm.p), gm.cols,
                                         att + size_t(d) * att_stride + size_t(group) * width, att_stride,
                                         &zero, mid + size_t(d) * mid_stride + size_t(group) * rank, mid_stride);
                } else {
                    const __half *w_h = (oa_dq && oa_dq[size_t(group)]) ? oa_dq[size_t(group)] : nullptr;
                    if (!w_h) {
                        dequant_once(gm);
                        w_h = dequant_half;
                    }
                    status = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, gm.rows, nd, gm.cols, &one,
                                          w_h, CUDA_R_16F, gm.cols,
                                          input_half + size_t(group) * width, CUDA_R_16F, att_stride,
                                          &zero, mid + size_t(d) * mid_stride + size_t(group) * rank, CUDA_R_32F, mid_stride,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                if (status != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("deepseek41: strided OA GEMM failed with status " + std::to_string(status));
            }
        }
    } else {
        if (reference_quant) ds41_fp8_round(att, n * groups, width, s());
        for (int group = 0; group < groups; ++group) {
            common::gather_cols(att, heads * D, group * width, width, n, gin, s());
            if (oa_dq && oa_dq[size_t(group)] && w.oa.groups[group].fmt && n > w.oa.groups[group].fmt->max_matvec_cols())
                project_with_half_weights(w.oa.groups[group], oa_dq[size_t(group)], gin, gout, n);
            else
                project(w.oa.groups[group], gin, gout, n);
            ds41_scatter_cols(gout, rank, groups * rank, group * rank, n, mid, s());
        }
    }
    if (mid_is_half) {
        const float one = 1.f, zero = 0.f;
        const cublasStatus_t status = cublasGemmEx(
            blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.ob.mat.rows, n, w.ob.mat.cols, &one,
            ob_dq, CUDA_R_16F, w.ob.mat.cols,
            reinterpret_cast<const __half *>(mid), CUDA_R_16F, w.ob.mat.cols,
            &zero, y_out, CUDA_R_32F, w.ob.mat.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("deepseek41: projection GEMM failed with status " + std::to_string(status));
    } else if (ob_dq && w.ob.mat.fmt && n > w.ob.mat.fmt->max_matvec_cols()) {
        project_with_half_weights(w.ob.mat, ob_dq, mid, y_out, n);
    } else {
        project(w.ob.mat, mid, y_out, n);
    }
}

void Ds41Cuda::hc_post_window(const float *y_in, float *h_io, const float *post_in, const float *comb_in, int n) {
    ds41_hc_post(y_in, h_io, post_in, comb_in, h_io, cfg.hc_mult, cfg.hidden, n, s());
}

void Ds41Cuda::attention(const Ds41Layer &w, int layer, int pos, int n, const __half *x_h,
                         const int *pos_dev, int idx_cap) {
    const int D = cfg.head_dim, heads = cfg.n_heads, rd = cfg.rope_dim;
    const int ratio = cfg.compress_ratios[layer], source = cfg.kv_src_of[layer];
    const float *freq = ratio ? compressed_freq : window_freq;
    const __half *xh = x_h;
    bool paired_kv = false;
    if (n == 1) {
        if (!xh) {
            common::f32_to_half(x, expert_input, cfg.hidden, s());
            xh = expert_input;
        }
        project_pair_half(w.qa.mat, w.kv.mat, x, xh, qr, kv);
        paired_kv = true;
    } else if (xh && w.qa.mat.fmt && w.qa.mat.fmt == w.kv.mat.fmt && w.qa.mat.cols == w.kv.mat.cols &&
               n <= w.qa.mat.fmt->max_matvec_cols() &&
               w.qa.mat.fmt->pair_matvec_f32(w.qa.mat, w.kv.mat, xh, qr, kv, n, s())) {
        paired_kv = true;
    } else if (xh) {
        project_with_half_in(w.qa.mat, x, xh, qr, n);
    } else {
        project(w.qa.mat, x, qr, n);
    }
    const bool qb_half = n >= 1 && w.qb.mat.fmt && n <= w.qb.mat.fmt->max_matvec_cols() &&
                         size_t(n) * size_t(cfg.q_lora_rank) <= input_half_elems;
    common::rmsnorm(qr, w.qa_norm, qr, qb_half ? input_half : nullptr, cfg.q_lora_rank, cfg.rms_eps, s(), n);
    if (qb_half) project_with_half_in(w.qb.mat, qr, input_half, q, n);
    else project(w.qb.mat, qr, q, n);
    ds41_rope_tail(q, heads, D, rd, freq, pos, 1, false, n, s(), pos_dev, 0);
    if (!paired_kv) {
        if (xh) project_with_half_in(w.kv.mat, x, xh, kv, n);
        else project(w.kv.mat, x, kv, n);
    }
    common::rmsnorm(kv, w.kv_norm, kv, nullptr, D, cfg.rms_eps, s(), n);
    ds41_rope_tail(kv, 1, D, rd, freq, pos, 1, false, n, s(), pos_dev, 0);
    if (reference_quant) ds41_fp8_round(kv, n, D, s());
    void *ring = swa.row_raw(layer - lo, true, 0);
    ds41_swa_write_ring(kv, ring, D, ring_rows, pos, n, s(), compact_ckv, pos_dev);

    if (cfg.is_kv_source(layer)) compress(w, layer, freq, pos, n, xh, pos_dev);
    if (cfg.is_topk_source(layer))
        index_select_window(w, layer, freq, pos, n, x, qr, iw, topk_ids, topk_counts, candidates, block_stride,
                            xh, pos_dev, idx_cap);
    const void *comp = source < 0 ? nullptr : compressed[source].row_raw(0, true, 0);
    const int use_splits = (attn_splits > 0 && size_t(n) * size_t(attn_splits) <= size_t(attn_split_cap))
                               ? attn_splits
                               : ds41_verify_attn_splits(heads, sm_count, n, attn_split_cap);
    ds41_sparse_attn(q, w.sinks, ring, comp, topk_ids, topk_counts, attended, heads, D, cfg.sliding_window,
                     ring_rows, pos, cfg.indexer_top_k, 1.f / std::sqrt(float(D)), source >= 0, n, s(),
                     use_splits > 0 ? attn_split_buf : nullptr, use_splits, compact_ckv, compact_ckv, pos_dev);
    attention_output_at(w, freq, pos, n, attended, o_mid, group_input, group_output, y, nullptr, nullptr, false, pos_dev);
}

std::vector<int64_t> Ds41Cuda::advance_engram_hashes(const uint32_t *ids, int n, const uint8_t *is_image) {
    std::vector<int64_t> hashes;
    if (!engram.is_open()) return hashes;
    const int cols = cfg.engram_cols, keep = cfg.engram_ngram_size - 1;
    hashes.resize(cfg.engram_layers.size() * size_t(n) * size_t(cols));
    std::vector<int64_t> token_hash;
    for (int t = 0; t < n; ++t) {
        if (is_image && is_image[t]) {
            for (size_t e = 0; e < cfg.engram_layers.size(); ++e)
                std::fill_n(hashes.data() + (e * size_t(n) + size_t(t)) * size_t(cols), cols, int64_t(-1));
            if (keep > 0) {
                if (int(history.size()) == keep) history.erase(history.begin());
                history.push_back(-1);
            }
            continue;
        }
        ds41_engram_hash_step(cfg, int32_t(ids[t]), history, token_hash);
        for (size_t e = 0; e < cfg.engram_layers.size(); ++e)
            std::copy_n(token_hash.data() + e * size_t(cols), cols, hashes.data() + (e * size_t(n) + size_t(t)) * size_t(cols));
        if (keep > 0) {
            if (int(history.size()) == keep) history.erase(history.begin());
            history.push_back(int32_t(ids[t]));
        }
    }
    return hashes;
}

void Ds41Cuda::decode_shared_expert(const Ds41Layer &w, int layer, const __half *xh) {
    project_pair_half(w.shared_gate.mat, w.shared_up.mat, x, xh, gate_f, up_f);
    const int sh_w = cfg.ff_exp * cfg.n_expert_shared;
    if (w.shared_down.mat.fmt && 1 <= w.shared_down.mat.fmt->max_matvec_cols() && size_t(sh_w) <= input_half_elems) {
        ds41_swiglu_clamp_f32_to_half(gate_f, up_f, input_half, sh_w, cfg.swiglu_clamp_shexp[layer], s());
        project_half(w.shared_down.mat, nullptr, input_half, shared);
    } else {
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, sh_w, cfg.swiglu_clamp_shexp[layer], s());
        project(w.shared_down.mat, act_f, shared, 1);
    }
}

void Ds41Cuda::partition_decode_slots(const std::vector<int> &slots, const std::vector<uint8_t> &missed,
                                      int *slot_buf, int *asg_buf, int &n_hit, int &n_miss) const {
    const int K = cfg.n_experts_used;
    n_hit = 0;
    n_miss = 0;
    for (int k = 0; k < K; ++k) {
        if (missed[size_t(k)]) ++n_miss;
        else ++n_hit;
    }
    if (n_hit > 0 && n_miss > 0) {
        int hi_i = 0, mi_i = n_hit;
        for (int k = 0; k < K; ++k) {
            const int dst = missed[size_t(k)] ? mi_i++ : hi_i++;
            slot_buf[dst] = slots[size_t(k)];
            asg_buf[dst] = k;
        }
    } else {
        std::copy_n(slots.data(), K, slot_buf);
    }
}

void Ds41Cuda::project_experts(const Mat &g, const Mat &u, const Mat &d, const __half *xh,
                               const int *slot_ids, int n, int topk, float limit, __nv_bfloat16 *out_b) {
    const int F = cfg.ff_exp, H = cfg.hidden;
    if (g.fmt && g.fmt->can_expert_matvec2(g, u, F)) {
        g.fmt->expert_matvec2(g, u, xh, gate_b, up_b, F, slot_ids, n, topk, s());
    } else {
        g.fmt->expert_matvec(g, xh, gate_b, F, slot_ids, n, topk, false, s());
        u.fmt->expert_matvec(u, xh, up_b, F, slot_ids, n, topk, false, s());
    }
    const int elements = n * topk * F;
    if (elements > 0) moe_common::swiglu_clamp_bf16(gate_b, up_b, expert_act, elements, limit, s());
    d.fmt->expert_matvec(d, expert_act, out_b, H, slot_ids, n, topk, true, s());
}

void Ds41Cuda::seed_route_trace(uint32_t pos) noexcept {
    route_trace.seed_pending = false;
    try {
        for (int l = lo; bank && l < hi && route_trace.on; ++l) {
            if (local[l - lo].float_experts[0].p) continue;
            const auto st = bank->route_state(l - lo);
            route_trace.seed(l, pos, int(st.slots.size()), st.expert_bytes, st.by_heat, st.clock,
                             st.slots.data(), st.ages.data(), st.history.data(), cfg.n_experts);
        }
    } catch (const std::exception &e) {
        route_trace.disable(e.what());
    }
}

std::vector<int> Ds41Cuda::prepare_traced_experts(int layer, int pos, const std::vector<int> &ids, bool is_prefill,
                                                  int n_tokens, bool defer_heat) {
    if (!is_prefill && route_trace.seed_pending) seed_route_trace(pos);
    const int l = layer - lo;
    auto slots = (!is_prefill && (n_tokens > 1 || defer_heat))
                     ? bank->prepare_verify(l, ids, n_tokens, defer_heat)
                     : bank->prepare(l, ids);
    // prepare() has submitted the expert uploads. Record to memory while those copies can run.
    if (!route_trace.on) return slots;
    try {
        const auto &missed = bank->last_missed();
        uint32_t requests = 0, misses = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto end = ids.begin() + i;
            if (std::find(ids.begin(), end, ids[i]) != end) continue;
            ++requests;
            misses += missed[i];
        }
        const size_t bytes = bank->bank_layout(l).block * misses;
        route_trace.routes(is_prefill, layer, pos, uint32_t(std::max(1, n_tokens)), bank->slots(l), requests, misses,
                           bytes, ids.data(), ids.size(), missed.data());
    } catch (const std::exception &e) {
        route_trace.disable(e.what());
    }
    return slots;
}

void Ds41Cuda::trace_unbanked_layer(int layer, int pos, int n, const int *device_ids, bool is_prefill) noexcept {
    try {
        host_experts.resize(size_t(n) * cfg.n_experts_used);
        if (cudaMemcpyAsync(host_experts.data(), device_ids, host_experts.size() * sizeof(int),
                            cudaMemcpyDeviceToHost, s()) != cudaSuccess ||
            cudaStreamSynchronize(s()) != cudaSuccess)
            return route_trace.disable("reading unbanked router IDs failed");
        const auto count = uint32_t(host_experts.size());
        route_trace.routes(is_prefill, layer, pos, n, 0, count, 0, 0, host_experts.data(), count);
    } catch (const std::exception &e) {
        route_trace.disable(e.what());
    }
}

void Ds41Cuda::trace_prefill_layer(int layer, int pos, int n, const std::vector<int> &ids,
                                  const ExpertCacheStats &before) noexcept {
    const auto after = cache_stats();
    const uint64_t misses = after.misses - before.misses;
    route_trace.routes(true, layer, pos, n, bank->slots(layer - lo),
                       uint32_t(after.hits - before.hits + misses), uint32_t(misses),
                       after.transfer_bytes - before.transfer_bytes, ids.data(), size_t(n) * cfg.n_experts_used);
}

void Ds41Cuda::moe(const Ds41Layer &w, int layer, int pos, int n, bool is_prefill, const __half *x_h) {
    const int H = cfg.hidden, F = cfg.ff_exp, K = cfg.n_experts_used;
    const float limit = cfg.swiglu_clamp_exp[layer];
    const float *shared_output = nullptr;
    if (n == 1 && x_h) project_half(w.router.mat, x, x_h, route_scores);
    else if (x_h) project_with_half_in(w.router.mat, x, x_h, route_scores, n);
    else project(w.router.mat, x, route_scores, n);
    moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights, cfg.n_experts,
                                    K, cfg.expert_weights_norm, cfg.expert_weights_scale, s(), n);

    // Fast decode path (n == 1, quantized expert bank): overlap shared expert + resident VRAM hits
    // on compute stream s() with CPU repack + PCIe H2D DMA on miss_stream (or HostTierCpuExec on CPU).
    if (n == 1 && !w.float_experts[0].p) {
        const __half *xh = x_h;
        if (!xh) {
            common::f32_to_half(x, expert_input, H, s());
            xh = expert_input;
        }
        const int local_layer = layer - lo;
        ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(K) * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading routed experts");
        if (pinned_cpu_x && cpu_lane_active(local_layer)) {
            ds41_check(cudaMemcpyAsync(pinned_cpu_x, xh, size_t(H) * sizeof(__half),
                                      cudaMemcpyDeviceToHost, s()), "reading decode expert input");
        }
        ds41_check(cudaEventRecord(route_ev.get(), s()), "recording router event");
        if (cfg.n_expert_shared) {
            decode_shared_expert(w, layer, xh);
            shared_output = shared;
        }
        ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for routed experts");
        lap(Ds41Prof::route);

        const std::vector<int> req_ids(pinned_experts, pinned_experts + K);
        if (prof.on) {
            auto unique = req_ids;
            std::sort(unique.begin(), unique.end());
            prof.chunk.unique += uint64_t(std::unique(unique.begin(), unique.end()) - unique.begin());
            prof.chunk.waves += 1;
            prof.chunk.requested += unique.size();
        }
        if (run_moe_cpu_lane(local_layer, layer, 1, xh, req_ids, limit, shared_output,
                             /*defer_heat=*/false, /*do_hc_post=*/false, is_prefill)) {
            return;
        }
        const auto slots = route_trace.on && (!is_prefill || route_trace.prefill)
            ? prepare_traced_experts(layer, pos, req_ids, is_prefill)
            : bank->prepare(local_layer, req_ids);
        int *slot_buf = pinned_slots + size_t(local_layer) * K;
        int *asg_buf = pinned_asg + size_t(local_layer) * K;
        int n_hit = 0, n_miss = 0;
        partition_decode_slots(slots, bank->last_missed(), slot_buf, asg_buf, n_hit, n_miss);
        const auto g = bank->gate(), u = bank->up(), d = bank->down();
        if (n_hit > 0 && n_miss > 0) {
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading split expert slot IDs");
            ds41_check(cudaMemcpyAsync(decode_asg_ids, asg_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading split expert assignment IDs");
            auto run_split = [&](int offset, int count) {
                project_experts(g, u, d, xh, expert_ids + offset, 1, count, limit, decode_tmp_b);
                ds41_scatter_rows_bf16(decode_tmp_b, decode_asg_ids + offset, down_b, count, H, s());
            };
            run_split(0, n_hit);
            bank->wait_misses();
            lap(Ds41Prof::load);
            run_split(n_hit, n_miss);
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
            lap(Ds41Prof::expert);
        } else {
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
            if (n_miss > 0) bank->wait_misses();
            lap(Ds41Prof::load);
            project_experts(g, u, d, xh, expert_ids, 1, K, limit, down_b);
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
            lap(Ds41Prof::expert);
        }
        return;
    }

    if (n >= 2 && n <= kDs41VerifyMax && !is_prefill && !w.float_experts[0].p) {
        run_verify_moe(w, layer, pos, n, x_h);
        return;
    }

    if (w.float_experts[0].p) {
        if (cfg.n_expert_shared) {
            project(w.shared_gate.mat, x, gate_f, n);
            project(w.shared_up.mat, x, up_f, n);
            ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * F * cfg.n_expert_shared, cfg.swiglu_clamp_shexp[layer], s());
            project(w.shared_down.mat, act_f, shared, n);
            shared_output = shared;
        }
        const auto &m = w.float_experts;
        moe_common::expert_matvec_f32(static_cast<const float *>(m[0].p), x, gate_f, F, H, expert_ids, n, K, false, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[1].p), x, up_f, F, H, expert_ids, n, K, false, s());
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * K * F, limit, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(m[2].p), act_f, down_f, H, F, expert_ids, n, K, true, s());
        moe_common::moe_sum(down_f, route_weights, shared_output, y, K, H, s(), n);
        if (route_trace.on && (!is_prefill || route_trace.prefill))
            trace_unbanked_layer(layer, pos, n, expert_ids, is_prefill);
        return;
    }
    common::f32_to_half(x, expert_input, n * H, s());
    const int local_layer = layer - lo;
    const bool try_prefill_cpu = is_prefill && n <= std::min(chunk, HostTierCpuExec::kMaxTokens) &&
                                 cpu_lane_active(local_layer) && pinned_cpu_x && !route_trace.on &&
                                 bank && bank->bank_ready(local_layer);
    const size_t total_asg = size_t(n) * size_t(K);
    const bool use_pinned_route = pinned_experts && size_t(n) <= size_t(std::max(chunk, kDs41VerifyMax));
    host_experts.resize(total_asg);
    if (use_pinned_route) {
        ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, total_asg * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading routed experts");
    } else {
        ds41_check(cudaMemcpyAsync(host_experts.data(), expert_ids, total_asg * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading routed experts");
    }
    if (try_prefill_cpu) {
        ds41_check(cudaMemcpyAsync(pinned_cpu_x, expert_input, size_t(n) * size_t(H) * sizeof(__half),
                                  cudaMemcpyDeviceToHost, s()), "reading prefill chunk activations for CPU lane");
    }
    if (use_pinned_route) ds41_check(cudaEventRecord(route_ev.get(), s()), "recording chunk router event");
    if (cfg.n_expert_shared) {
        project(w.shared_gate.mat, x, gate_f, n);
        project(w.shared_up.mat, x, up_f, n);
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * F * cfg.n_expert_shared, cfg.swiglu_clamp_shexp[layer], s());
        project(w.shared_down.mat, act_f, shared, n);
        shared_output = shared;
    }
    if (use_pinned_route) {
        ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for chunk routed experts");
        std::copy_n(pinned_experts, total_asg, host_experts.data());
    } else {
        synchronize();
    }
    lap(Ds41Prof::route);
    if (try_prefill_cpu &&
        run_moe_cpu_lane(local_layer, layer, n, expert_input, host_experts, limit, shared_output,
                         /*defer_heat=*/false, /*do_hc_post=*/false, /*is_prefill_chunk=*/true)) {
        return;
    }
    if (is_prefill && bank && bank->bank_ready(local_layer)) {
        std::vector<int> chunk_cnt(size_t(cfg.n_experts), 0);
        for (int eid : host_experts)
            if (eid >= 0 && eid < cfg.n_experts) ++chunk_cnt[size_t(eid)];
        (void) bank->begin_prefill_window(local_layer, chunk_cnt, chunk_cnt, bank->slots(local_layer),
                                          /*borrowed=*/false, /*incremental=*/pos > 0);
    }
    const int tier_cap = host_tier_layer_max_miss(local_layer);
    const auto *ht = bank->host_tier();
    const bool short_scan_guard =
        is_prefill && (bank->decode_exclusive() || bank->scan_bypass()) && ht && ht->frequency_admission();
    const int wave_slots = ds41_short_prefill_wave_slots(
        bank->slots(local_layer), tier_cap, K, short_scan_guard, int(MixedExpertCache::kMaxHotStream));
    const size_t hot_stream_cap = std::max<size_t>(size_t(K), MixedExpertCache::kMaxHotStream);
    const bool protect_warm_decode = is_prefill && pos > 0;
    const auto waves = stacked_expert_waves(host_experts, K, wave_slots);
    if (prof.on) {
        auto unique = host_experts;
        std::sort(unique.begin(), unique.end());
        prof.chunk.unique += uint64_t(std::unique(unique.begin(), unique.end()) - unique.begin());
        prof.chunk.waves += waves.size();
        for (const auto &wave : waves) prof.chunk.requested += wave.ids.size();
    }
    host_slots.resize(host_experts.size());
    const auto before = route_trace.prefill ? cache_stats() : ExpertCacheStats{};
    for (const auto &wave : waves) {
        const int first = wave.first, count = wave.tokens;
        const size_t wave_asg = size_t(count) * size_t(K);
        const auto begin = host_experts.begin() + first * K;
        const auto slots = is_prefill
            ? bank->prepare_prefill_lot(local_layer, {begin, begin + count * K}, 0, protect_warm_decode, hot_stream_cap)
            : bank->prepare(local_layer, {begin, begin + count * K});
        const auto &missed = bank->last_missed();
        bool any_hit = false, any_miss = false;
        if (missed.size() == slots.size()) {
            for (uint8_t m : missed) {
                any_hit |= (m == 0);
                any_miss |= (m != 0);
            }
        }
        const auto g = bank->gate(), u = bank->up(), d = bank->down();
        if (any_hit && any_miss && pinned_dmap && verify_dmap &&
            size_t(count) <= size_t(std::max(chunk, kDs41VerifyMax))) {
            // Launch resident hit expert matvecs immediately while async direct-I/O + repack + H2D fill misses.
            for (size_t a = 0; a < wave_asg; ++a) {
                pinned_dmap[a] = missed[a] ? -1 : slots[a];
                pinned_dmap[wave_asg + a] = missed[a] ? slots[a] : -1;
            }
            ds41_check(cudaMemcpyAsync(verify_dmap, pinned_dmap, 2u * wave_asg * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading split prefill wave slot IDs");
            project_experts(g, u, d, expert_input + size_t(first) * H, verify_dmap, count, K, limit, down_b);
            bank->wait_misses();
            lap(Ds41Prof::load);
            project_experts(g, u, d, expert_input + size_t(first) * H, verify_dmap + wave_asg, count, K, limit, down_b);
        } else {
            std::copy(slots.begin(), slots.end(), host_slots.begin() + first * K);
            int *wave_ids = expert_ids + first * K;
            ds41_check(cudaMemcpyAsync(wave_ids, host_slots.data() + first * K, slots.size() * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
            if (any_miss || missed.size() != slots.size()) bank->wait_misses();
            lap(Ds41Prof::load);
            project_experts(g, u, d, expert_input + size_t(first) * H, wave_ids, count, K, limit, down_b);
        }
        moe_common::moe_sum(down_b, route_weights + first * K, shared_output ? shared_output + size_t(first) * H : nullptr,
                            y + size_t(first) * H, K, H, s(), count);
        lap(Ds41Prof::expert);
    }
    if (route_trace.prefill) trace_prefill_layer(layer, pos, n, host_experts, before);
}

void Ds41Cuda::relay_buffers(const Ds41Cut &cut, bool send, int pos, int n,
                             float *h_buf, float *pre_buf, int *tk_counts, int *tk_ids, uint8_t *cand, int cand_stride) {
    const int peer = tp->rank() + (send ? 1 : -1);
    auto transfer = [&](void *data, size_t bytes) {
        if (!bytes) return;
        if (send) tp->send(data, bytes, peer, s());
        else tp->recv(data, bytes, peer, s());
    };
    // Earlier chunks already live on the receiving rank. Only completed rows from this chunk travel.
    auto rows = [&](const std::vector<int> &sources, bool key, size_t row_bytes) {
        for (int l : sources) {
            const int ratio = cfg.compress_ratios[l];
            const int row = pos / ratio, count = (pos + n) / ratio - row;
            if (count) transfer(compressed[l].row_raw(0, key, row), size_t(count) * row_bytes);
        }
    };
    tp->group_begin();
    transfer(h_buf, size_t(n) * cfg.hc_mult * cfg.hidden * sizeof(float));
    transfer(pre_buf, size_t(n) * cfg.hc_mult * sizeof(float));
    rows(cut.kv, true, ckv_row_bytes);
    rows(cut.index_keys, false, ik_row_bytes);
    if (cut.topk) {
        transfer(tk_counts, size_t(n) * sizeof(int));
        transfer(tk_ids, size_t(n) * cfg.indexer_top_k * sizeof(int));
    }
    if (cut.candidates) transfer(cand, size_t(n) * size_t(cand_stride));
    tp->group_end();
}

void Ds41Cuda::relay(const Ds41Cut &cut, bool send, int pos, int n) {
    relay_buffers(cut, send, pos, n, h, pre, topk_counts, topk_ids, candidates, block_stride);
}

uint32_t Ds41Cuda::pick_next_token(uint32_t token_pos, bool need_logits_on_rank0, bool client) {
    // Penalties are sampling options (engine.hpp): temperature 0 is the plain argmax, as in the other engines.
    const bool use_sampling = client && samp.temperature > 0.f;
    const bool use_gpu_gumbel = use_sampling && full_vocab_draw(samp, cfg.vocab);
    const bool dev_sampled = !use_sampling || use_gpu_gumbel;
    int next = 0;
    if (hi == cfg.n_layer) {
        if (!use_sampling) {
            common::argmax(scores, cfg.vocab, next_token, s());
        } else if (use_gpu_gumbel) {
            if (!gumbel_sampler) gumbel_sampler = std::make_unique<GumbelGpuSampler>();
            gumbel_sampler->sample_rows(scores, cfg.vocab, 1, samp, &token_pos, generated, nullptr, next_token, s());
        } else {
            host_logits.resize(size_t(cfg.vocab));
            ds41_check(cudaMemcpyAsync(host_logits.data(), scores, size_t(cfg.vocab) * sizeof(float),
                                      cudaMemcpyDeviceToHost, s()), "reading logits for sampling");
            synchronize();
            if (!mask_nonfinite_logits(host_logits.data(), cfg.vocab))
                throw std::runtime_error("deepseek41: no finite logit to sample at position " + std::to_string(token_pos));
            next = int(sample_reference(host_logits.data(), cfg.vocab, samp, generated,
                                        gumbel_key(samp.seed, token_pos)));
            if (tp) {
                ds41_check(cudaMemcpyAsync(next_token, &next, sizeof(int), cudaMemcpyHostToDevice, s()),
                           "uploading sampled token for broadcast");
            }
        }
    }
    if (tp) {
        const int last = tp->world() - 1;
        if (need_logits_on_rank0 || full_logits_) {
            const size_t bytes = size_t(cfg.vocab) * sizeof(float);
            if (tp->rank() == last) tp->send(scores, bytes, 0, s());
            if (tp->rank() == 0) tp->recv(scores, bytes, last, s());
        }
        tp->broadcast(next_token, sizeof(int), last, s());
        ds41_check(cudaMemcpyAsync(&next, next_token, sizeof(int), cudaMemcpyDeviceToHost, s()), "reading next token");
    } else if (dev_sampled) {
        ds41_check(cudaMemcpyAsync(&next, next_token, sizeof(int), cudaMemcpyDeviceToHost, s()), "reading sampled token");
    }
    // an async copy to pageable memory is not guaranteed to be done on return: wait before reading `next`
    if (tp && hi < cfg.n_layer) synchronize_blocking("waiting for peer token broadcast");
    else if (tp || dev_sampled) synchronize();
    if (use_gpu_gumbel && next < 0)
        throw std::runtime_error("deepseek41: no finite logit to sample at position " + std::to_string(token_pos));
    return uint32_t(next);
}

uint32_t Ds41Cuda::forward(const uint32_t *ids, int pos, int n, bool sample, float *capture,
                           bool is_prefill, bool need_logits_on_rank0, bool client) {
    require_usable();
    const int H = cfg.hidden, hc = cfg.hc_mult;
    const bool decode = !is_prefill && n == 1;
    valid = false;
    Ds41CancelGate gate{tp.get(), is_prefill};
    auto fail = [&]() noexcept {
        valid = false;
        clear_session_state();
        // Ready may be downstream of a peer receive. Signal the split before blocking on either stream.
        if (tp) tp->shutdown();
        first_logits_ready = false;
        const bool drained = drain_streams();
        unusable = !drained || tp;
    };
    auto sublayer = [&](const Ds41Mhc &mhc, auto compute) {
        // Only a raw FP32 matvec needs neither the main stream's format scratch nor its BLAS handle.
        const bool overlap = decode && mhc.raw_f32();
        prepare_into(mhc, h, pre, x, mix, post, comb, n, overlap, n == 1 ? expert_input : nullptr);
        compute();
        if (overlap) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for mHC mixes");
        ds41_hc_post(y, h, post, comb, h, hc, H, n, s());
    };
    try {
        std::vector<uint8_t> img_mask;
        const bool has_img = is_prefill && pf_session.active &&
                             build_window_image_mask(pf_session.images, pos, n, img_mask);
        if (pos == 0) history.clear();
        if (lo == 0) {
            pending_async_promotes.clear();
            gate.check();
            if (has_img) {
                std::vector<int64_t> rows(static_cast<size_t>(n));
                for (int t = 0; t < n; ++t) rows[size_t(t)] = img_mask[size_t(t)] ? -1 : int64_t(ids[t]);
                embedding.gather_f32(rows.data(), size_t(n), host_rows.data(), reference_quant);
                ds41_check(cudaMemcpyAsync(y, host_rows.data(), size_t(n) * size_t(H) * sizeof(float),
                                          cudaMemcpyHostToDevice, s()), "uploading embeddings");
                synchronize();
                inject_window_image_embeddings(pf_session.images, pos, n, y);
                ds41_broadcast_embed(y, h, hc, H, n, s());
            } else if (n == 1 && pinned_embed) {
                const int64_t row = int64_t(ids[0]);
                embedding.gather_f32(&row, 1, pinned_embed, reference_quant);
                for (int c = 1; c < hc; ++c) std::copy_n(pinned_embed, H, pinned_embed + size_t(c) * H);
                ds41_check(cudaMemcpyAsync(h, pinned_embed, size_t(hc) * H * sizeof(float),
                                          cudaMemcpyHostToDevice, s()), "uploading decode embedding");
            } else {
                const std::vector<int64_t> rows(ids, ids + n);
                embedding.gather_f32(rows.data(), n, host_rows.data(), reference_quant);
                for (int t = n - 1; t >= 0; --t)
                    for (int c = hc - 1; c >= 0; --c) {
                        const size_t dst = size_t(t) * hc + c;
                        if (dst != size_t(t)) std::copy_n(host_rows.data() + size_t(t) * H, H, host_rows.data() + dst * H);
                    }
                ds41_check(cudaMemcpyAsync(h, host_rows.data(), size_t(n) * hc * H * sizeof(float),
                                          cudaMemcpyHostToDevice, s()), "uploading embeddings");
                synchronize();
            }
            ds41_init_pre(pre, hc, n, s());
            lap(Ds41Prof::embed);
        } else {
            gate.follow();
            // Hide background refill and paced async promotions behind the upstream rank's forward pass during decode.
            const auto t_wait0 = std::chrono::steady_clock::now();
            if (decode) run_peer_wait_work();
            else pending_async_promotes.clear();
            relay(incoming, false, pos, n);
            // Block (0% CPU) until upstream peer relay completes so idle local ranks never spin-steal
            // a physical CPU core from the active rank's HostTierCpuExec worker pool.
            synchronize_blocking("waiting for incoming peer relay");
            if (decode) {
                const double dt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_wait0).count();
                if (dt_us > 10.0) last_relay_wait_us = last_relay_wait_us > 0.0 ? (0.75 * last_relay_wait_us + 0.25 * dt_us) : dt_us;
            }
            lap(Ds41Prof::relay_wait);
        }
        const std::vector<int64_t> hashes = advance_engram_hashes(ids, n, has_img ? img_mask.data() : nullptr);
        const size_t eng_pin_cap = engram_pin_toks();
        const bool async_engram = ((decode && sample) || (is_prefill && size_t(n) <= eng_pin_cap)) &&
                                  !capture && pinned_engram && engram_prefetch && !has_img &&
                                  engram.is_open() && !hashes.empty();
        struct EngramDrainGuard {
            Ds41EngramPrefetcher *pf = nullptr;
            ~EngramDrainGuard() {
                if (pf) pf->drain();
            }
        } engram_drain{async_engram ? engram_prefetch.get() : nullptr};
        if (async_engram) {
            const int cols = cfg.engram_cols;
            const size_t count = size_t(n) * size_t(cols);
            const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
            std::vector<Ds41EngramPrefetcher::Task> tasks;
            for (int l = lo; l < hi; ++l) {
                if (!local[size_t(l - lo)].engram_gate) continue;
                const int eidx = cfg.engram_index(l);
                if (eidx < 0) continue;
                float *ebuf = pinned_engram + size_t(eidx) * eng_pin_cap * engram_w;
                tasks.push_back({eidx, hashes.data() + size_t(eidx) * count, count, ebuf});
            }
            if (!tasks.empty()) engram_prefetch->start(std::move(tasks), reference_quant);
        }
        uint8_t *d_engram_skip = nullptr;
        if (has_img && engram.is_open()) {
            d_engram_skip = ensure_engram_skip(size_t(n));
            ds41_check(cudaMemcpyAsync(d_engram_skip, img_mask.data(), size_t(n),
                                      cudaMemcpyHostToDevice, s()), "uploading Engram image skip mask");
        }
        if (decode && !capture && !disable_decode_graphs && d_pos && pinned_pos) {
            if (pos_ev_pending) {
                ds41_check(cudaEventSynchronize(pos_ev.get()), "waiting for decode position upload");
                pos_ev_pending = false;
            }
            *pinned_pos = pos;
            ds41_check(cudaMemcpyAsync(d_pos, pinned_pos, sizeof(int), cudaMemcpyHostToDevice, s()),
                       "uploading decode position");
            ds41_check(cudaEventRecord(pos_ev.get(), s()), "recording decode position upload");
            pos_ev_pending = true;
        }
        const int dspark_keep = (dspark && !capture) ? std::min(n, dspark->ring_cap()) : 0;
        const int dspark_off = n - dspark_keep;
        {
        const HostTierCpuExec::ScopedCallerPin caller_pin(cpu_exec.get());
        for (int l = lo; l < hi; ++l) {
            gate.check();
            const auto &w = local[l - lo];
            // DSpark taps the uniform stream mean ENTERING each target layer (before layer l runs).
            if (dspark_keep > 0) dspark->capture_tap(l, h, nullptr, dspark_off, dspark_keep);
            if (w.engram_gate) {
                const int cols = cfg.engram_cols, count = n * cols;
                const int eidx = cfg.engram_index(l);
                const size_t engram_w = size_t(cols) * size_t(cfg.engram_head_dim);
                if (size_t(n) <= eng_pin_cap && pinned_engram) {
                    float *ebuf = pinned_engram + size_t(eidx) * eng_pin_cap * engram_w;
                    if (async_engram) engram_prefetch->wait(eidx);
                    else engram.gather_f32(hashes.data() + size_t(eidx) * count, count, ebuf, reference_quant);
                    ds41_check(cudaMemcpyAsync(engram_input, ebuf, size_t(count) * cfg.engram_head_dim * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading Engram rows");
                } else {
                    engram.gather_f32(hashes.data() + size_t(eidx) * count, count, host_rows.data(), reference_quant);
                    ds41_check(cudaMemcpyAsync(engram_input, host_rows.data(), size_t(count) * cfg.engram_head_dim * sizeof(float),
                                              cudaMemcpyHostToDevice, s()), "uploading Engram rows");
                    synchronize();
                }
                project(w.engram.mat, engram_input, engram_output, n);
                ds41_engram_apply(h, engram_output, w.engram_gate, hc, H, cfg.rms_eps, n, s(), d_engram_skip);
                lap(Ds41Prof::embed);
            }
            if (decode && !capture && can_graph_decode_layer(w, l, pos)) {
                forward_decode_layer_graphed(w, l, pos);
            } else {
                sublayer(w.attn, [&] { attention(w, l, pos, n, n == 1 ? expert_input : nullptr); });
                lap(Ds41Prof::attn);
                sublayer(w.ffn, [&] { moe(w, l, pos, n, is_prefill, n == 1 ? expert_input : nullptr); });
                lap(Ds41Prof::expert);
            }
            if (capture && l + 1 < cfg.n_layer) {
                ds41_hc_pre(h, pre, x, hc, H, 1, s());
                ds41_check(cudaMemcpyAsync(capture + size_t(l) * H, x, H * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "capturing hidden state");
            }
        }
        }
        if (cpu_exec) cpu_exec->park();
        gate.commit();
        auto t_post_relay = std::chrono::steady_clock::time_point{};
        if (hi < cfg.n_layer) {
            relay(outgoing, true, pos, n);
            lap(Ds41Prof::relay_send);
            t_post_relay = std::chrono::steady_clock::now();
            // Downstream rank is now running its layers; refill empty slots of borrowed banks or flush paced promotions.
            if (decode) run_peer_wait_work();
        }
        uint32_t next = 0;
        if (hi == cfg.n_layer && (sample || capture)) {
            ds41_hc_pre(h + size_t(n - 1) * hc * H, pre + size_t(n - 1) * hc, x, hc, H, 1, s());
            const bool head_half = sample && head.mat.fmt && 1 <= head.mat.fmt->max_matvec_cols() &&
                                   size_t(H) <= input_half_elems;
            common::rmsnorm(x, final_norm, x, head_half ? input_half : nullptr, H, cfg.rms_eps, s());
            if (capture)
                ds41_check(cudaMemcpyAsync(capture + size_t(cfg.n_layer - 1) * H, x, H * sizeof(float), cudaMemcpyDeviceToHost, s()),
                           "capturing normalized head input");
            if (sample) {
                if (head_half) project_half(head.mat, x, input_half, scores);
                else project(head.mat, x, scores, 1);
            }
        }
        if (sample) {
            next = pick_next_token(uint32_t(pos + n), need_logits_on_rank0, client);
            if (decode && hi < cfg.n_layer) {
                const double dt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_post_relay).count();
                if (dt_us > 10.0) last_relay_wait_us = last_relay_wait_us > 0.0 ? (0.75 * last_relay_wait_us + 0.25 * dt_us) : dt_us;
            }
        }
        // Run DSpark context ingestion AFTER pick_next_token / broadcast so peer ranks are never stalled.
        if (dspark_keep > 0) dspark->ingest_context(pos + dspark_off, dspark_keep);
        if (tp && dspark_keep > 0) synchronize_blocking("waiting for DSpark context ingest");
        else synchronize();
        lap(Ds41Prof::head);
        if (tp && !tp->alive()) throw std::runtime_error("deepseek41: layer split lost a rank");
        if (decode && lo == 0 && hi == cfg.n_layer) flush_deferred_async_promotes();
        position = uint32_t(pos + n);
        record_cached(ids, uint32_t(pos), n);
        valid = true;
        return next;
    } catch (const PrefillCancelled &) {
        if (is_prefill) finish_prefill_cancel(gate.broadcast);
        else fail();
        throw;
    } catch (...) {
        fail();
        throw;
    }
}

void Ds41Cuda::verify_shared_expert(const Ds41Layer &w, int layer, int n, const __half *xh) {
    const int F = cfg.ff_exp;
    if (!(xh && w.shared_gate.mat.fmt && w.shared_gate.mat.fmt == w.shared_up.mat.fmt &&
          w.shared_gate.mat.cols == w.shared_up.mat.cols && n <= w.shared_gate.mat.fmt->max_matvec_cols() &&
          w.shared_gate.mat.fmt->pair_matvec_f32(w.shared_gate.mat, w.shared_up.mat, xh, gate_f, up_f, n, s()))) {
        project_with_half_in(w.shared_gate.mat, x, xh, gate_f, n);
        project_with_half_in(w.shared_up.mat, x, xh, up_f, n);
    }
    const int sh_w = F * cfg.n_expert_shared;
    if (w.shared_down.mat.fmt && n <= w.shared_down.mat.fmt->max_matvec_cols() &&
        size_t(n) * size_t(sh_w) <= input_half_elems) {
        ds41_swiglu_clamp_f32_to_half(gate_f, up_f, input_half, n * sh_w, cfg.swiglu_clamp_shexp[layer], s());
        project_with_half_in(w.shared_down.mat, nullptr, input_half, shared, n);
    } else {
        ds41_swiglu_clamp_f32_to_f32(gate_f, up_f, act_f, n * sh_w, cfg.swiglu_clamp_shexp[layer], s());
        project(w.shared_down.mat, act_f, shared, n);
    }
}

bool Ds41Cuda::can_graph_decode_layer(const Ds41Layer &w, int layer, int pos) const {
    if (disable_decode_graphs || !compact_ckv || !reference_quant || w.float_experts[0].p ||
        prof.on || route_trace.on || !has_mma_m16n8() || !bank || !d_pos || !pinned_pos)
        return false;
    if (!attn_split_buf || attn_splits < 2 || attn_splits > 32 || cfg.head_dim != 512 || cfg.n_heads < 16 ||
        cfg.sliding_window <= 0 || ring_rows < cfg.sliding_window || ring_rows > INT_MAX / 2)
        return false;
    const int source = cfg.kv_src_of[layer];
    const void *ring = swa.row_raw(layer - lo, true, 0);
    const void *comp = source < 0 ? nullptr : compressed[source].row_raw(0, true, 0);
    if ((reinterpret_cast<uintptr_t>(ring) & 15) != 0 || (comp && (reinterpret_cast<uintptr_t>(comp) & 15) != 0))
        return false;
    const int max_rows = std::min(pos + 1, cfg.sliding_window) + (source >= 0 ? cfg.indexer_top_k : 0);
    if (max_rows < 128) return false;
    if (cfg.is_topk_source(layer)) {
        if (cfg.indexer_heads != 32 || cfg.indexer_head_dim != 128 || cfg.candidate_block_size != 8)
            return false;
        const int mv = (pos + 1) / cfg.compress_ratios[layer];
        if (mv <= 0) return false;
    }
    auto mv_ok = [](const Mat &m) { return !m.fmt || 1 <= m.fmt->max_matvec_cols(); };
    if (!mv_ok(w.qa.mat) || !mv_ok(w.qb.mat) || !mv_ok(w.kv.mat) || !mv_ok(w.ob.mat) || !mv_ok(w.router.mat))
        return false;
    if (cfg.o_groups == 1 && !mv_ok(w.oa.mat)) return false;
    if (cfg.o_groups > 1) {
        const bool grouped_ok = o_group_ids && w.oa.mat.fmt &&
                                w.oa.mat.cols == cfg.n_heads * cfg.head_dim / cfg.o_groups &&
                                size_t(cfg.n_heads) * size_t(cfg.head_dim) <= input_half_elems &&
                                w.oa.mat.fmt->grouped_matvec_f32_supported(w.oa.mat, cfg.o_groups, cfg.o_lora_rank,
                                                                           input_half, o_mid, o_group_ids);
        if (!grouped_ok) {
            for (int g = 0; g < cfg.o_groups; ++g)
                if (!mv_ok(w.oa.groups[size_t(g)])) return false;
        }
    }
    if (cfg.is_kv_source(layer)) {
        if (!mv_ok(w.compressor.mat) || !mv_ok(w.ik.mat)) return false;
        if (cfg.compress_ratios[layer] == 2 && !mv_ok(w.compressor_gate.mat)) return false;
    }
    if (cfg.is_topk_source(layer) && (!mv_ok(w.iw.mat) || !mv_ok(w.iq.mat))) return false;
    if (cfg.n_expert_shared &&
        (!mv_ok(w.shared_gate.mat) || !mv_ok(w.shared_up.mat) || !mv_ok(w.shared_down.mat)))
        return false;
    return true;
}

bool Ds41Cuda::can_graph_verify_layer(const Ds41Layer &w, int layer, int pos, int n) const {
    if (n < 2 || n > kDs41VerifyMax || n > chunk || n > index_group) return false;
    if (disable_decode_graphs || !compact_ckv || !reference_quant || w.float_experts[0].p ||
        prof.on || route_trace.on || !has_mma_m16n8() || !bank || !d_pos || !pinned_pos)
        return false;
    const int v_splits = (attn_splits > 0 && size_t(n) * size_t(attn_splits) <= size_t(attn_split_cap))
                             ? attn_splits
                             : ds41_verify_attn_splits(cfg.n_heads, sm_count, n, attn_split_cap);
    if (!attn_split_buf || v_splits < 2 || v_splits > 32 || cfg.head_dim != 512 || cfg.n_heads < 16 ||
        cfg.sliding_window <= 0 || ring_rows < cfg.sliding_window || ring_rows > INT_MAX / 2)
        return false;
    const int source = cfg.kv_src_of[layer];
    const void *ring = swa.row_raw(layer - lo, true, 0);
    const void *comp = source < 0 ? nullptr : compressed[source].row_raw(0, true, 0);
    if ((reinterpret_cast<uintptr_t>(ring) & 15) != 0 || (comp && (reinterpret_cast<uintptr_t>(comp) & 15) != 0))
        return false;
    const int max_rows = std::min(pos + 1, cfg.sliding_window) + (source >= 0 ? cfg.indexer_top_k : 0);
    if (max_rows < 128) return false;
    if (cfg.is_topk_source(layer)) {
        if (cfg.indexer_heads != 32 || cfg.indexer_head_dim != 128 || cfg.candidate_block_size != 8)
            return false;
        const int mv = (pos + 1) / cfg.compress_ratios[layer];
        if (mv <= 0) return false;
    }
    auto mv_ok = [n](const Mat &m) { return !m.fmt || n <= m.fmt->max_matvec_cols(); };
    if (!mv_ok(w.qa.mat) || !mv_ok(w.qb.mat) || !mv_ok(w.kv.mat) || !mv_ok(w.ob.mat) || !mv_ok(w.router.mat))
        return false;
    if (cfg.o_groups == 1 && !mv_ok(w.oa.mat)) return false;
    if (cfg.o_groups > 1) {
        const bool grouped_ok = o_group_dmaps[size_t(n)] && w.oa.mat.fmt &&
                                w.oa.mat.cols == cfg.n_heads * cfg.head_dim / cfg.o_groups &&
                                n <= w.oa.mat.fmt->max_matvec_cols() &&
                                size_t(n) * size_t(cfg.n_heads) * size_t(cfg.head_dim) <= input_half_elems &&
                                w.oa.mat.fmt->grouped_matvec_f32_supported(w.oa.mat, cfg.o_groups, cfg.o_lora_rank,
                                                                           input_half, o_mid, o_group_dmaps[size_t(n)]);
        if (!grouped_ok) {
            for (int g = 0; g < cfg.o_groups; ++g)
                if (!mv_ok(w.oa.groups[size_t(g)])) return false;
        }
    }
    if (cfg.is_kv_source(layer)) {
        const int ratio = cfg.compress_ratios[layer];
        if (ratio != 1 && ratio != 2) return false;
        if (!mv_ok(w.compressor.mat) || !mv_ok(w.ik.mat)) return false;
        if (ratio == 2 && !mv_ok(w.compressor_gate.mat)) return false;
    }
    if (cfg.is_topk_source(layer) && (!mv_ok(w.iw.mat) || !mv_ok(w.iq.mat))) return false;
    if (cfg.n_expert_shared &&
        (!mv_ok(w.shared_gate.mat) || !mv_ok(w.shared_up.mat) || !mv_ok(w.shared_down.mat)))
        return false;
    return true;
}

void Ds41Cuda::run_or_capture_layer_graph(GraphExec &slot, bool need_capture, const std::function<void()> &on_captured,
                                          const std::function<void()> &body, const std::function<void()> &eager_fallback,
                                          bool drain_before_capture, const char *label) {
    auto drain_or_fail = [&](const char *where) {
        if (!drain_streams()) {
            unusable = true;
            if (tp) tp->shutdown();
            throw std::runtime_error(std::string("deepseek41: CUDA stream drain failed ") + where);
        }
    };
    if (disable_decode_graphs) {
        eager_fallback();
        return;
    }
    if (need_capture) {
        if (drain_before_capture) drain_or_fail(label);
        try {
            cudaGraph_t raw = capture_graph(s(), body);
            slot.reset(instantiate_graph(raw));
            on_captured();
        } catch (const std::exception &e) {
            if (mhc_stream) {
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(mhc_stream.get(), &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
                    cudaGraph_t orphan = nullptr;
                    (void)cudaStreamEndCapture(mhc_stream.get(), &orphan);
                    if (orphan) (void)cudaGraphDestroy(orphan);
                }
            }
            (void)cudaGetLastError();
            std::fprintf(stderr, "deepseek41: %s CUDA graph disabled after capture error: %s\n", label, e.what());
            disable_decode_graphs = true;
            drain_or_fail("during CUDA graph fallback");
            clear_decode_graphs();
            eager_fallback();
            return;
        }
    }
    ds41_check(cudaGraphLaunch(slot.get(), s()), "launching decode/verify CUDA graph");
}

void Ds41Cuda::forward_decode_layer_graphed(const Ds41Layer &w, int layer, int pos) {
    const int local_layer = layer - lo;
    const int H = cfg.hidden, hc = cfg.hc_mult, K = cfg.n_experts_used;
    const float limit = cfg.swiglu_clamp_exp[layer];
    const int parity = (cfg.is_kv_source(layer) && cfg.compress_ratios[layer] == 2) ? (pos & 1) : 0;
    constexpr int kIdxGraphBucket = 4096;
    int idx_cap = 0;
    bool idx_need_iq = false;
    if (cfg.is_topk_source(layer)) {
        const int mv = (pos + 1) / cfg.compress_ratios[layer];
        idx_need_iq = (layer == cfg.candidate_source_layer) || (mv > cfg.indexer_top_k);
        if (idx_need_iq)
            idx_cap = std::min(max_compressed, ((mv + kIdxGraphBucket - 1) / kIdxGraphBucket) * kIdxGraphBucket);
    }
    const uint64_t pre_key = (uint64_t(idx_cap) << 2) | (idx_need_iq ? 2ull : 0ull) | 1ull;
    auto &dg = decode_graphs[size_t(local_layer)];

    auto run_pre = [&](const int *pos_ptr, int cap_override, bool allow_inject) {
        const bool attn_ov = mhc_stream && w.attn.raw_f32();
        prepare_into(w.attn, h, pre, x, mix, post, comb, 1, attn_ov, expert_input);
        if (allow_inject && fail_next_graph_capture) {
            fail_next_graph_capture = false;
            throw std::runtime_error("injected decode graph capture failure");
        }
        attention(w, layer, pos, 1, expert_input, pos_ptr, cap_override);
        if (attn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for mHC mixes");
        ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
        const bool ffn_ov = mhc_stream && w.ffn.raw_f32();
        prepare_into(w.ffn, h, pre, x, mix, post, comb, 1, ffn_ov, expert_input);
        if (pinned_cpu_x && local_layer >= 0 && size_t(local_layer) < layer_cpu_eligible.size() &&
            layer_cpu_eligible[size_t(local_layer)]) {
            ds41_check(cudaMemcpyAsync(pinned_cpu_x, expert_input, size_t(H) * sizeof(__half),
                                      cudaMemcpyDeviceToHost, s()), "reading decode expert input");
        }
        project_half(w.router.mat, x, expert_input, route_scores);
        moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights,
                                        cfg.n_experts, K, cfg.expert_weights_norm,
                                        cfg.expert_weights_scale, s(), 1);
        ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(K) * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading routed experts");
        if (ffn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for mHC mixes");
    };
    run_or_capture_layer_graph(
        dg.pre[parity], !dg.pre[parity] || dg.pre_key[parity] != pre_key,
        [&] { dg.pre_key[parity] = pre_key; },
        [&] { run_pre(d_pos, idx_cap, /*allow_inject=*/true); },
        [&] { run_pre(nullptr, 0, /*allow_inject=*/false); },
        /*drain_before_capture=*/true, "decode");
    ds41_check(cudaEventRecord(route_ev.get(), s()), "recording router event");

    const float *shared_output = nullptr;
    if (cfg.n_expert_shared) {
        auto shared_body = [&] { decode_shared_expert(w, layer, expert_input); };
        run_or_capture_layer_graph(dg.shared, !dg.shared, [] {}, shared_body, shared_body, false, "decode");
        shared_output = shared;
    }

    ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for routed experts");
    const std::vector<int> req_ids(pinned_experts, pinned_experts + K);
    if (run_moe_cpu_lane(local_layer, layer, 1, expert_input, req_ids, limit, shared_output,
                         /*defer_heat=*/false, /*do_hc_post=*/true)) {
        return;
    }
    const auto slots = bank->prepare(local_layer, req_ids);
    int *slot_buf = pinned_slots + size_t(local_layer) * K;
    int *asg_buf = pinned_asg + size_t(local_layer) * K;
    int n_hit = 0, n_miss = 0;
    partition_decode_slots(slots, bank->last_missed(), slot_buf, asg_buf, n_hit, n_miss);
    const auto g = bank->gate(), u = bank->up(), d = bank->down();
    if (n_hit > 0 && n_miss > 0) {
        ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading split expert slot IDs");
        ds41_check(cudaMemcpyAsync(decode_asg_ids, asg_buf, size_t(K) * sizeof(int),
                                  cudaMemcpyHostToDevice, s()), "uploading split expert assignment IDs");
        auto run_split = [&](int offset, int count) {
            project_experts(g, u, d, expert_input, expert_ids + offset, 1, count, limit, decode_tmp_b);
            ds41_scatter_rows_bf16(decode_tmp_b, decode_asg_ids + offset, down_b, count, H, s());
        };
        run_split(0, n_hit);
        bank->wait_misses();
        run_split(n_hit, n_miss);
        moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
        ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
    } else {
        if (n_miss > 0) bank->wait_misses();
        const uint64_t sig = bank->bank_gen(local_layer);
        const void *ptrs[6] = {g.p, g.aux, u.p, u.aux, d.p, d.aux};
        const bool need_moe = !dg.moe_hit || dg.moe_sig != sig || !std::equal(ptrs, ptrs + 6, dg.moe_ptrs);
        auto moe_body = [&] {
            ds41_check(cudaMemcpyAsync(expert_ids, slot_buf, size_t(K) * sizeof(int),
                                      cudaMemcpyHostToDevice, s()), "uploading expert slot IDs");
            project_experts(g, u, d, expert_input, expert_ids, 1, K, limit, down_b);
            moe_common::moe_sum(down_b, route_weights, shared_output, y, K, H, s(), 1);
            ds41_hc_post(y, h, post, comb, h, hc, H, 1, s());
        };
        run_or_capture_layer_graph(
            dg.moe_hit, need_moe, [&] { dg.moe_sig = sig; std::copy_n(ptrs, 6, dg.moe_ptrs); },
            moe_body, moe_body, false, "decode");
    }
}

void Ds41Cuda::forward_verify_layer_graphed(const Ds41Layer &w, int layer, int pos, int n) {
    const int local_layer = layer - lo;
    const int H = cfg.hidden, hc = cfg.hc_mult, K = cfg.n_experts_used;
    const int total_asg = n * K;
    const int parity = (cfg.is_kv_source(layer) && cfg.compress_ratios[layer] == 2) ? (pos & 1) : 0;
    constexpr int kIdxGraphBucket = 4096;
    int idx_cap = 0;
    bool idx_need_iq = false;
    if (cfg.is_topk_source(layer)) {
        const int mv_hi = (pos + n) / cfg.compress_ratios[layer];
        idx_need_iq = (layer == cfg.candidate_source_layer) || (mv_hi > cfg.indexer_top_k);
        if (idx_need_iq)
            idx_cap = std::min(max_compressed, ((mv_hi + kIdxGraphBucket - 1) / kIdxGraphBucket) * kIdxGraphBucket);
    }
    const uint64_t pre_key = (uint64_t(idx_cap) << 2) | (idx_need_iq ? 2ull : 0ull) | 1ull;
    auto &vg = decode_graphs[size_t(local_layer)].verify[size_t(n - 2)];

    const bool copy_cpu_x = pinned_cpu_x && local_layer >= 0 &&
                            size_t(local_layer) < layer_cpu_eligible.size() &&
                            layer_cpu_eligible[size_t(local_layer)] &&
                            n <= std::min(chunk, HostTierCpuExec::kMaxTokens);
    auto run_pre = [&](const int *pos_ptr, int cap_override, bool allow_inject) {
        const bool attn_ov = mhc_stream && w.attn.raw_f32();
        prepare_into(w.attn, h, pre, x, mix, post, comb, n, attn_ov, expert_input);
        if (allow_inject && fail_next_graph_capture) {
            fail_next_graph_capture = false;
            throw std::runtime_error("injected verify graph capture failure");
        }
        attention(w, layer, pos, n, expert_input, pos_ptr, cap_override);
        if (attn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for verify mHC mixes");
        ds41_hc_post(y, h, post, comb, h, hc, H, n, s());
        const bool ffn_ov = mhc_stream && w.ffn.raw_f32();
        prepare_into(w.ffn, h, pre, x, mix, post, comb, n, ffn_ov, expert_input);
        if (copy_cpu_x) {
            ds41_check(cudaMemcpyAsync(pinned_cpu_x, expert_input, size_t(n) * size_t(H) * sizeof(__half),
                                      cudaMemcpyDeviceToHost, s()), "reading verify expert input");
        }
        project_with_half_in(w.router.mat, x, expert_input, route_scores, n);
        moe_common::route_sqrt_softplus(route_scores, w.router_bias, expert_ids, route_weights,
                                        cfg.n_experts, K, cfg.expert_weights_norm,
                                        cfg.expert_weights_scale, s(), n);
        ds41_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(total_asg) * sizeof(int),
                                  cudaMemcpyDeviceToHost, s()), "reading verify routed experts");
        if (ffn_ov) ds41_check(cudaStreamWaitEvent(s(), mhc_done.get(), 0), "waiting for verify mHC mixes");
    };
    run_or_capture_layer_graph(
        vg.pre[parity], !vg.pre[parity] || vg.pre_key[parity] != pre_key,
        [&] { vg.pre_key[parity] = pre_key; },
        [&] { run_pre(d_pos, idx_cap, /*allow_inject=*/true); },
        [&] { run_pre(nullptr, 0, /*allow_inject=*/false); },
        /*drain_before_capture=*/true, "verify");
    ds41_check(cudaEventRecord(route_ev.get(), s()), "recording verify router event");

    const float *shared_output = nullptr;
    if (cfg.n_expert_shared) {
        auto shared_body = [&] { verify_shared_expert(w, layer, n, expert_input); };
        run_or_capture_layer_graph(vg.shared, !vg.shared, [] {}, shared_body, shared_body, false, "verify");
        shared_output = shared;
    }

    ds41_check(cudaEventSynchronize(route_ev.get()), "waiting for verify routed experts");
    run_verify_moe_routed(w, layer, pos, n, expert_input, shared_output, /*do_hc_post=*/true);
}

}  // namespace tqllm
