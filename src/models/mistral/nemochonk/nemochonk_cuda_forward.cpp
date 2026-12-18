#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "expert_heat_policy.hpp"
#include "moe_common.cuh"
#include "moe_kernels.cuh"
#include "nemochonk_kernels.cuh"
#include "quant_kernels.cuh"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tqllm {
using namespace tqllm_cuda;

namespace {

struct CpuLanePinGuard {
    MixedExpertCache * bank = nullptr;
    HostExpertTier::CpuLaneFetch * fetch = nullptr;
    bool fetched = false;
    ~CpuLanePinGuard() {
        if (bank && fetch && !fetched) bank->abort_cpu_lane_fetch(*fetch);
        if (bank) bank->release_host_tier_pins();
    }
};

}  // namespace

bool NemoChonkCuda::mat_wants_half(const Mat & m, int n) const {
    return m.fmt && n <= m.fmt->max_matvec_cols() && size_t(n) * size_t(m.cols) <= input_half_elems;
}

void NemoChonkCuda::project(const Mat & w, const float * input_f32, const __half * input_h, float * output, int n) {
    if (n <= 0) return;
    const float one = 1.0f, zero = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;

    if (!w.fmt) {
        const auto * weights = static_cast<const float *>(w.p);
        if (n <= 8) {
            common::mv_f32(weights, input_f32, output, w.rows, w.cols, n, s());
            return;
        }
        st = cublasSgemm(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                         &one, weights, w.cols, input_f32, w.cols, &zero, output, w.rows);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: cublasSgemm failed with status " + std::to_string(st));
        return;
    }

    const size_t need = size_t(n) * size_t(w.cols);
    auto ensure_half = [&]() -> const __half * {
        if (input_h) return input_h;
        common::f32_to_half(input_f32, input_half, int(need), s());
        return input_half;
    };
    if (n <= w.fmt->max_matvec_cols() && need <= input_half_elems) {
        w.fmt->matvec_f32(w, ensure_half(), output, n, s());
        return;
    }

    // Native BF16 / F16 cuBLAS GEMM without dequant_half scratch (saves 1.6 GiB on output.weight & speeds up prefill).
    if (w.type == GGML_BF16 && need <= input_half_elems) {
        tqllm_cuda::f32_to_bf16(input_f32, input_bf16, int64_t(need), s());
        st = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                          &one, w.p, CUDA_R_16BF, w.cols, input_bf16, CUDA_R_16BF, w.cols,
                          &zero, output, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: BF16 cublasGemmEx failed with status " + std::to_string(st));
        return;
    }
    if (w.type == GGML_F16 && need <= input_half_elems) {
        const __half * xh = ensure_half();
        st = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                          &one, w.p, CUDA_R_16F, w.cols, xh, CUDA_R_16F, w.cols,
                          &zero, output, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: F16 cublasGemmEx failed with status " + std::to_string(st));
        return;
    }

    if (w.cols % 64 == 0 && w.fmt->has_gemm() && n <= w.fmt->fused_gemm_cols() && need <= input_half_elems) {
        if (w.fmt->gemm_f32(w, ensure_half(), output, n, s())) return;
    }

    if (size_t(w.rows) * size_t(w.cols) > dequant_half_elems || !dequant_half)
        throw std::runtime_error("nemochonk: quantized matrix exceeds dequant_half capacity");
    w.fmt->dequant_h(w, dequant_half, s());
    const int step = int(std::min<size_t>(input_half_elems / size_t(std::max(1, w.cols)),
                                          size_t(std::numeric_limits<int>::max() / std::max(1, w.cols))));
    if (step <= 0) throw std::runtime_error("nemochonk: projection width exceeds input_half buffer");
    for (int d = 0; d < n; d += step) {
        const int nd = std::min(step, n - d);
        common::f32_to_half(input_f32 + size_t(d) * size_t(w.cols), input_half, nd * w.cols, s());
        st = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, nd, w.cols,
                          &one, dequant_half, CUDA_R_16F, w.cols, input_half, CUDA_R_16F, w.cols,
                          &zero, output + size_t(d) * size_t(w.rows), CUDA_R_32F, w.rows,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: dequant cublasGemmEx failed with status " + std::to_string(st));
    }
}

void NemoChonkCuda::project_head_rows(const float * x_in, const __half * x_h, float * out, int n) {
    // Quantized LM head (not BF16/F16/F32) is intentionally excluded from dequant_half:
    // try fused gemm_f32 if eligible, otherwise chunk by max_matvec_cols().
    if (head.fmt && head.type != GGML_BF16 && head.type != GGML_F16 && n > head.fmt->max_matvec_cols()) {
        if (head.cols % 64 == 0 && head.fmt->has_gemm() && n <= head.fmt->fused_gemm_cols() &&
            size_t(n) * size_t(head.cols) <= input_half_elems) {
            const __half * xh = x_h;
            if (!xh) {
                common::f32_to_half(x_in, input_half, n * head.cols, s());
                xh = input_half;
            }
            if (head.fmt->gemm_f32(head, xh, out, n, s())) return;
        }
        const int step = std::max(1, head.fmt->max_matvec_cols());
        for (int d = 0; d < n; d += step) {
            const int nd = std::min(step, n - d);
            project(head, x_in + size_t(d) * size_t(cfg.hidden), nullptr, out + size_t(d) * size_t(cfg.vocab), nd);
        }
        return;
    }
    project(head, x_in, x_h, out, n);
}

void NemoChonkCuda::run_gdp_layer(const NemoChonkLayer & w, int n, const __half * x_h, bool save_verify) {
    auto & gs = gdp_states[size_t(w.gdp_idx)];
    const int qd = cfg.gdp_n_head * cfg.gdp_dk;
    const int kd = cfg.gdp_r * qd;
    const int vd = cfg.gdp_r * cfg.gdp_inner;
    const int gd = cfg.gdp_inner;
    const int ad = cfg.gdp_n_head;
    const int bd = cfg.gdp_r * cfg.gdp_n_head;

    const float * q_p = gdp_q_raw;
    const float * k_p = gdp_k_raw;
    const float * v_p = gdp_v_raw;
    const float * g_p = gdp_gate;
    const float * a_p = gdp_alpha;
    const float * b_p = gdp_beta;

    if (w.gdp_fused.p) {
        project(w.gdp_fused, x_buf, x_h, gdp_fused_out, n);
        if (n == 1) {
            q_p = gdp_fused_out;
            k_p = q_p + qd;
            v_p = k_p + kd;
            g_p = v_p + vd;
            a_p = g_p + gd;
            b_p = a_p + ad;
        } else {
            nemochonk_cuda::split_6_f32(gdp_fused_out, gdp_q_raw, qd, gdp_k_raw, kd, gdp_v_raw, vd,
                                        gdp_gate, gd, gdp_alpha, ad, gdp_beta, bd, n, s());
        }
    } else {
        if (w.gdp_qk_fused.p) {
            project(w.gdp_qk_fused, x_buf, x_h, gdp_fused_out, n);
            if (n == 1) {
                q_p = gdp_fused_out;
                k_p = q_p + qd;
            } else {
                nemochonk_cuda::split_2_f32(gdp_fused_out, gdp_q_raw, qd, gdp_k_raw, kd, n, s());
            }
        } else {
            project(w.wq, x_buf, x_h, gdp_q_raw, n);
            project(w.wk, x_buf, x_h, gdp_k_raw, n);
        }
        if (w.gdp_v_fused.p) {
            float * v_dst = (n == 1 && w.gdp_qk_fused.p) ? (gdp_fused_out + qd + kd) : gdp_fused_out;
            project(w.gdp_v_fused, x_buf, x_h, v_dst, n);
            if (n == 1) {
                v_p = v_dst;
                g_p = v_p + vd;
                a_p = g_p + gd;
                b_p = a_p + ad;
            } else {
                nemochonk_cuda::split_4_f32(v_dst, gdp_v_raw, vd, gdp_gate, gd, gdp_alpha, ad, gdp_beta, bd, n, s());
            }
        } else {
            project(w.wv, x_buf, x_h, gdp_v_raw, n);
            project(w.wg, x_buf, x_h, gdp_gate, n);
            project(w.w_alpha, x_buf, x_h, gdp_alpha, n);
            project(w.w_beta, x_buf, x_h, gdp_beta, n);
        }
    }

    if (save_verify) {
        const size_t conv_b = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1) * sizeof(float);
        const size_t s_b = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv) * sizeof(float);
        nemochonk_check(cudaMemcpyAsync(gs.snap_conv, gs.conv, conv_b, cudaMemcpyDeviceToDevice, s()), "snap GDP conv");
        nemochonk_check(cudaMemcpyAsync(gs.snap_s, gs.s, s_b, cudaMemcpyDeviceToDevice, s()), "snap GDP state");
        nemochonk_check(cudaMemcpyAsync(gs.ver_q_raw, q_p, size_t(n) * size_t(qd) * sizeof(float), cudaMemcpyDeviceToDevice, s()), "snap GDP q");
        nemochonk_check(cudaMemcpyAsync(gs.ver_k_raw, k_p, size_t(n) * size_t(kd) * sizeof(float), cudaMemcpyDeviceToDevice, s()), "snap GDP k");
        nemochonk_check(cudaMemcpyAsync(gs.ver_v_raw, v_p, size_t(n) * size_t(vd) * sizeof(float), cudaMemcpyDeviceToDevice, s()), "snap GDP v");
        nemochonk_check(cudaMemcpyAsync(gs.ver_alpha, a_p, size_t(n) * size_t(ad) * sizeof(float), cudaMemcpyDeviceToDevice, s()), "snap GDP alpha");
        nemochonk_check(cudaMemcpyAsync(gs.ver_beta, b_p, size_t(n) * size_t(bd) * sizeof(float), cudaMemcpyDeviceToDevice, s()), "snap GDP beta");
    }

    nemochonk_cuda::gdp_conv1d_silu(q_p, k_p, v_p, w.conv_w, gs.conv,
                                    gdp_q_act, gdp_k_act, gdp_v_act,
                                    cfg.gdp_n_head, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_r, cfg.gdp_conv_k, n, s());
    nemochonk_cuda::gdp_recurrence_mamba2(gdp_q_act, gdp_k_act, gdp_v_act, g_p, a_p, b_p,
                                          w.ssm_a, w.dt_bias, w.ssm_norm, gs.s, gdp_out,
                                          cfg.gdp_n_head, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_r,
                                          cfg.gdp_decay_min, cfg.rms_eps, n, s());
    project(w.wo, gdp_out, nullptr, y_buf, n);
}

void NemoChonkCuda::run_dsa_layer(const NemoChonkLayer & w, int pos, int n, const __half * x_h,
                                  bool kv_only, bool last_row_only) {
    auto & ac = attn_caches[size_t(w.attn_idx)];
    const int qd = cfg.n_head * cfg.head_dim;
    const int hd = cfg.head_dim;
    const int id = cfg.idx_head_dim;
    const int ih = cfg.idx_n_head;

    const float * q_p = dsa_q;
    const float * k_p = dsa_k;
    const float * v_p = dsa_v;
    const float * ik_raw_p = dsa_ik_raw;
    const float * iw_p = dsa_iw;

    if (w.dsa_fused.p) {
        project(w.dsa_fused, x_buf, x_h, dsa_fused_out, n);
        if (n == 1) {
            q_p = dsa_fused_out;
            k_p = q_p + qd;
            v_p = k_p + hd;
            ik_raw_p = v_p + hd;
            iw_p = ik_raw_p + id;
        } else {
            nemochonk_cuda::split_5_f32(dsa_fused_out, dsa_q, qd, dsa_k, hd, dsa_v, hd,
                                        dsa_ik_raw, id, dsa_iw, ih, n, s());
        }
    } else {
        project(w.wk, x_buf, x_h, dsa_k, n);
        project(w.wv, x_buf, x_h, dsa_v, n);
        project(w.idx_wk, x_buf, x_h, dsa_ik_raw, n);
    }

    nemochonk_cuda::layernorm_f32(ik_raw_p, w.idx_k_norm_w, w.idx_k_norm_b, dsa_ik, nullptr,
                                  id, cfg.idx_norm_eps, n, s());
    nemochonk_cuda::dsa_kv_write(k_p, v_p, dsa_ik, ac.k, ac.v, ac.ik,
                                 hd, id, pos, n, s());
    if (kv_only) return;

    const int q_off = (last_row_only && n > 1) ? (n - 1) : 0;
    const int n_q = (last_row_only && n > 1) ? 1 : n;
    const int q_pos = pos + q_off;
    const float * x_q = x_buf + size_t(q_off) * size_t(cfg.hidden);
    const __half * x_qh = x_h ? (x_h + size_t(q_off) * size_t(cfg.hidden)) : nullptr;
    if (w.dsa_fused.p) {
        if (q_off > 0) {
            q_p = dsa_q + size_t(q_off) * size_t(qd);
            iw_p = dsa_iw + size_t(q_off) * size_t(ih);
        }
    } else {
        project(w.wq, x_q, x_qh, dsa_q, n_q);
    }

    const int seq_len = pos + n;
    const float scale = 1.0f / std::sqrt(float(hd));
    if (seq_len <= cfg.idx_top_k) {
        nemochonk_cuda::dsa_dense_mqa(q_p, ac.k, ac.v, dsa_out, cfg.n_head, hd, q_pos, n_q, scale, s(),
                                      dsa_mqa_split_scratch);
    } else {
        if (!w.dsa_fused.p) project(w.idx_proj, x_q, x_qh, dsa_iw, n_q);
        const bool q_half = mat_wants_half(w.idx_wqb, n_q);
        nemochonk_cuda::layernorm_f32(x_q, w.idx_q_norm_w, w.idx_q_norm_b, dsa_x_ln,
                                      q_half ? input_half : nullptr, cfg.hidden, cfg.idx_norm_eps, n_q, s());
        project(w.idx_wqb, dsa_x_ln, q_half ? input_half : nullptr, dsa_iq, n_q);
        ensure_indexer_scores(std::min(n_q, kNemoChonkIdxChunk), seq_len);
        for (int t0 = 0; t0 < n_q; t0 += kNemoChonkIdxChunk) {
            const int step = std::min(kNemoChonkIdxChunk, n_q - t0);
            nemochonk_cuda::dsa_indexer_topk(dsa_iq + size_t(t0) * size_t(ih * id),
                                             iw_p + size_t(t0) * size_t(ih),
                                             ac.ik, dsa_idx_scores,
                                             dsa_topk_ids + size_t(t0) * size_t(cfg.idx_top_k),
                                             ih, id, q_pos + t0, step, cfg.idx_top_k, s(), dsa_topk_scratch);
        }
        nemochonk_cuda::dsa_sparse_mqa(q_p, ac.k, ac.v, dsa_topk_ids, dsa_out,
                                       cfg.n_head, hd, q_pos, n_q, cfg.idx_top_k, scale, s(),
                                       dsa_mqa_split_scratch);
    }
    project(w.wo, dsa_out, nullptr, y_buf, n_q);
}

void NemoChonkCuda::run_mixer(const NemoChonkLayer & w, int pos, int n, bool save_verify) {
    const Mat & m_in = w.is_gdp ? (w.gdp_fused.p ? w.gdp_fused : (w.gdp_qk_fused.p ? w.gdp_qk_fused : w.wq))
                                : (w.dsa_fused.p ? w.dsa_fused : w.wq);
    const bool attn_h = mat_wants_half(m_in, n);
    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_attn_read, w.attn_norm, x_buf,
                                    attn_h ? input_half : nullptr, cfg.hidden, cfg.rms_eps, n, s());
    if (w.is_gdp) run_gdp_layer(w, n, attn_h ? input_half : nullptr, save_verify);
    else run_dsa_layer(w, pos, n, attn_h ? input_half : nullptr);
    nemochonk_cuda::hc_write_inplace(streams_buf, y_buf, w.hc_attn_mix, w.hc_attn_write,
                                     cfg.hidden, n, s());
}

void NemoChonkCuda::run_2mat_ffn(const Mat & up, const Mat & down, float * out, int n, const __half * x_h) {
    const int F = up.rows;
    project(up, x_buf, x_h, ffn_hid_buf, n);
    const bool dn_half = mat_wants_half(down, n);
    nemochonk_cuda::clamped_relu_sqr_f32(ffn_hid_buf, ffn_hid_buf, dn_half ? input_half : nullptr,
                                         n * F, cfg.relu_clamp, s());
    project(down, ffn_hid_buf, dn_half ? input_half : nullptr, out, n);
}

void NemoChonkCuda::project_2mat_experts(const Mat & u, const Mat & d, const __half * xh, const int * slot_ids,
                                         int n, int topk, __nv_bfloat16 * out_b) {
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;
    u.fmt->expert_matvec(u, xh, expert_up_b, F, slot_ids, n, topk, /*per_expert_input=*/false, s());
    nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, n * topk * F, cfg.relu_clamp, s());
    d.fmt->expert_matvec(d, expert_act_h, out_b, L, slot_ids, n, topk, /*per_expert_input=*/true, s());
}

void NemoChonkCuda::project_2mat_experts_gemm(const Mat & u, const Mat & d, const __half * xh, const int * slot_ids,
                                              int n, int topk, int n_slots, __nv_bfloat16 * out_b,
                                              const int * host_counts) {
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;
    if (!u.fmt || !d.fmt || !moe_slot_counts || !moe_slot_groups || n_slots <= 0 || n <= 0) {
        project_2mat_experts(u, d, xh, slot_ids, n, topk, out_b);
        return;
    }
    tqllm_cuda::moe_group_slots(slot_ids, n * topk, n_slots, n, moe_slot_counts, moe_slot_groups, s());
    const bool u_ok = host_counts
        ? u.fmt->expert_gemm_with_host_counts(u, xh, expert_up_b, F, moe_slot_counts, host_counts,
                                              moe_slot_groups, n, n_slots, topk, /*per_expert_input=*/false, s())
        : u.fmt->expert_gemm(u, xh, expert_up_b, F, moe_slot_counts, moe_slot_groups,
                             n, n_slots, topk, /*per_expert_input=*/false, s());
    if (!u_ok) {
        u.fmt->expert_matvec(u, xh, expert_up_b, F, slot_ids, n, topk, /*per_expert_input=*/false, s());
    }
    nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, n * topk * F, cfg.relu_clamp, s());
    const bool d_ok = host_counts
        ? d.fmt->expert_gemm_with_host_counts(d, expert_act_h, out_b, L, moe_slot_counts, host_counts,
                                              moe_slot_groups, n, n_slots, topk, /*per_expert_input=*/true, s())
        : d.fmt->expert_gemm(d, expert_act_h, out_b, L, moe_slot_counts, moe_slot_groups,
                             n, n_slots, topk, /*per_expert_input=*/true, s());
    if (!d_ok) {
        d.fmt->expert_matvec(d, expert_act_h, out_b, L, slot_ids, n, topk, /*per_expert_input=*/true, s());
    }
}

void NemoChonkCuda::project_2mat_experts_dedup(const Mat & u, const Mat & d, const __half * xh,
                                               const std::vector<int> & slot_ids, const std::vector<int> & asg_ids,
                                               int topk, int * h_gu, int * h_dn, int * h_slots, int * h_asg,
                                               __nv_bfloat16 * out_b, int dmap_off) {
    const int ng = int(slot_ids.size());
    if (ng <= 0) return;
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;

    if (u.fmt && d.fmt && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup() &&
        dmap_gu && dmap_dn && h_gu && h_dn) {
        const size_t base_el = size_t(dmap_off) * size_t(tqllm_cuda::kDedupStride);
        int * hg = h_gu + base_el;
        int * hd = h_dn + base_el;
        int * dg = dmap_gu + base_el;
        int * dd = dmap_dn + base_el;
        int n_groups = 0;
        for (int i = 0; i < ng; ++i) {
            const int slot = slot_ids[size_t(i)];
            const int dst_asg = asg_ids[size_t(i)];
            const int tok = dst_asg / topk;
            int g = -1;
            for (int j = 0; j < n_groups; ++j) {
                int * r = hg + size_t(j) * size_t(tqllm_cuda::kDedupStride);
                if (r[0] == slot && r[1] < tqllm_cuda::kDedupCols) { g = j; break; }
            }
            if (g < 0) {
                g = n_groups++;
                int * r_gu = hg + size_t(g) * size_t(tqllm_cuda::kDedupStride);
                int * r_dn = hd + size_t(g) * size_t(tqllm_cuda::kDedupStride);
                std::fill_n(r_gu, tqllm_cuda::kDedupStride, 0);
                std::fill_n(r_dn, tqllm_cuda::kDedupStride, 0);
                r_gu[0] = slot;
                r_dn[0] = slot;
            }
            int * r_gu = hg + size_t(g) * size_t(tqllm_cuda::kDedupStride);
            int * r_dn = hd + size_t(g) * size_t(tqllm_cuda::kDedupStride);
            const int c = r_gu[1]++;
            r_dn[1] = c + 1;
            r_gu[2 + c] = tok;
            r_gu[2 + tqllm_cuda::kDedupCols + c] = i;
            r_dn[2 + c] = i;
            r_dn[2 + tqllm_cuda::kDedupCols + c] = dst_asg;
        }
        const size_t map_bytes = size_t(n_groups) * size_t(tqllm_cuda::kDedupStride) * sizeof(int);
        nemochonk_check(cudaMemcpyAsync(dg, hg, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup gu map");
        nemochonk_check(cudaMemcpyAsync(dd, hd, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup dn map");
        u.fmt->expert_matvec_dedup(u, xh, expert_up_b, F, dg, n_groups, s());
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, ng * F, cfg.relu_clamp, s());
        d.fmt->expert_matvec_dedup(d, expert_act_h, out_b, L, dd, n_groups, s());
        return;
    }

    int max_tok = 0;
    for (int a : asg_ids) max_tok = std::max(max_tok, a / topk);
    int out_pos = 0;
    std::vector<int> tok_off(size_t(max_tok + 1), 0), tok_cnt(size_t(max_tok + 1), 0);
    for (int t = 0; t <= max_tok; ++t) {
        tok_off[size_t(t)] = out_pos;
        for (int i = 0; i < ng; ++i) {
            if (asg_ids[size_t(i)] / topk == t) {
                h_slots[out_pos] = slot_ids[size_t(i)];
                h_asg[out_pos] = asg_ids[size_t(i)];
                ++out_pos;
                ++tok_cnt[size_t(t)];
            }
        }
    }
    nemochonk_check(cudaMemcpyAsync(expert_ids + dmap_off, h_slots, size_t(ng) * sizeof(int), cudaMemcpyHostToDevice, s()),
                    "uploading fallback dedup slot IDs");
    nemochonk_check(cudaMemcpyAsync(decode_asg_ids + dmap_off, h_asg, size_t(ng) * sizeof(int), cudaMemcpyHostToDevice, s()),
                    "uploading fallback dedup asg IDs");
    for (int t = 0; t <= max_tok; ++t) {
        const int cnt = tok_cnt[size_t(t)];
        if (cnt <= 0) continue;
        const int off = dmap_off + tok_off[size_t(t)];
        project_2mat_experts(u, d, xh + size_t(t) * size_t(L), expert_ids + off, 1, cnt, expert_tmp_b);
        nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + off, out_b, cnt, L, s());
    }
}

bool NemoChonkCuda::try_activate_full_bank(int mi) {
    if (!bank || !full_dev_slots || mi < 0 || size_t(mi) >= moe_full_gen.size()) return false;
    int * dev_tbl = moe_full_slot_of_dev[size_t(mi)];
    if (!dev_tbl) return false;
    if (!bank->bank_ready(mi)) {
        moe_full_gen[size_t(mi)] = 0;
        return false;
    }
    const uint64_t gen = bank->bank_gen(mi);
    if (gen != 0 && moe_full_gen[size_t(mi)] == gen) return true;
    std::vector<int> slot_of;
    if (!bank->full_bank(mi, slot_of) || slot_of.size() != size_t(cfg.n_expert)) {
        moe_full_gen[size_t(mi)] = 0;
        return false;
    }
    nemochonk_check(cudaMemcpyAsync(dev_tbl, slot_of.data(), slot_of.size() * sizeof(int),
                                    cudaMemcpyHostToDevice, s()),
                    "uploading full-bank expert slot_of table");
    synchronize();
    moe_full_gen[size_t(mi)] = gen;
    return true;
}

void NemoChonkCuda::run_full_bank_experts(int mi, int n) {
    const int L = cfg.moe_latent_dim, F = cfg.ff_exp_default;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const Mat u = bank->bank_mat(mi, 1);
    const Mat d = bank->bank_mat(mi, 2);
    const int * dev_tbl = moe_full_slot_of_dev[size_t(mi)];
    const int groups = n * K;
    if (n == 1) {
        tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, K, K, full_dev_slots, nullptr, nullptr, 0, s());
        project_2mat_experts(u, d, expert_lat_h, full_dev_slots, 1, K, expert_down_b);
        return;
    }
    if (n <= kNemoChonkCpuSmallMax && groups <= 1024 &&
        u.fmt && d.fmt && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup() && dmap_gu && dmap_dn) {
        tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, groups, K, full_dev_slots, dmap_gu, dmap_dn, groups, s());
        u.fmt->expert_matvec_dedup(u, expert_lat_h, expert_up_b, F, dmap_gu, groups, s());
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, groups * F, cfg.relu_clamp, s());
        d.fmt->expert_matvec_dedup(d, expert_act_h, expert_down_b, L, dmap_dn, groups, s());
        return;
    }
    tqllm_cuda::moe_dedup_maps(expert_ids, dev_tbl, groups, K, full_dev_slots, nullptr, nullptr, 0, s());
    project_2mat_experts_gemm(u, d, expert_lat_h, full_dev_slots, n, K, E, expert_down_b);
}

bool NemoChonkCuda::run_cpu_lane_misses(int mi, int n, const std::vector<int> & host_ids,
                                        bool save_verify, bool is_prefill) {
    const int K = cfg.n_expert_used, L = cfg.moe_latent_dim;
    const int total_asg = n * K;
    std::vector<int> raw_miss_ids, uniq_hit_ids;
    raw_miss_ids.reserve(size_t(total_asg));
    uniq_hit_ids.reserve(size_t(total_asg));
    for (int a = 0; a < total_asg; ++a) {
        const int id = host_ids[size_t(a)];
        if (bank->resident(mi, id)) uniq_hit_ids.push_back(id);
        else raw_miss_ids.push_back(id);
    }
    if (raw_miss_ids.empty()) return false;
    std::sort(uniq_hit_ids.begin(), uniq_hit_ids.end());
    const int n_uniq_hits = int(std::unique(uniq_hit_ids.begin(), uniq_hit_ids.end()) - uniq_hit_ids.begin());
    const int max_prom = is_prefill
        ? 0
        : (n_uniq_hits < bank->slots(mi) ? (host_tier_partial_ram ? 1 : (n == 1 ? 1 : 2)) : 0);

    std::vector<int> async_prom;
    float async_gain = 0.0f;
    const auto sync_prom = bank->plan_cpu_lane_promotions(
        mi, raw_miss_ids, n, /*defer_heat=*/save_verify, /*has_gpu_hits=*/n_uniq_hits > 0, max_prom,
        /*require_in_tier=*/bank->host_tier() != nullptr, &async_prom, &async_gain);
    auto is_prom = [&](int id) {
        return std::find(sync_prom.begin(), sync_prom.end(), id) != sync_prom.end();
    };
    std::vector<int> gpu_ids, gpu_asg, miss_ids, miss_asg;
    gpu_ids.reserve(size_t(total_asg));
    gpu_asg.reserve(size_t(total_asg));
    miss_ids.reserve(size_t(total_asg));
    miss_asg.reserve(size_t(total_asg));
    for (int a = 0; a < total_asg; ++a) {
        const int id = host_ids[size_t(a)];
        if (bank->resident(mi, id) || is_prom(id)) {
            gpu_ids.push_back(id);
            gpu_asg.push_back(a);
        } else {
            miss_ids.push_back(id);
            miss_asg.push_back(a);
        }
    }
    if (miss_ids.empty()) return false;
    std::vector<int> uniq_gpu = gpu_ids;
    std::sort(uniq_gpu.begin(), uniq_gpu.end());
    const int n_uniq_gpu = int(std::unique(uniq_gpu.begin(), uniq_gpu.end()) - uniq_gpu.begin());
    if (n_uniq_gpu > bank->slots(mi)) return false;

    // 1) Queue VRAM hits + any synchronously promoted GPU miss FIRST so s() and miss_stream stay strictly FIFO
    //    when transient GPU scratch waves are queued next; flush GPU stream before CPU threads saturate cores.
    int dmap_off = 0;
    Mat gpu_u{}, gpu_d{};
    if (!gpu_ids.empty()) {
        const auto slots = (n > 1 || save_verify)
            ? bank->prepare_verify(mi, gpu_ids, n, /*defer_heat=*/save_verify)
            : bank->prepare(mi, gpu_ids);
        gpu_u = bank->up();
        gpu_d = bank->down();
        const auto & gpu_missed = bank->last_missed();
        if (n == 1) {
            int n_gpu_hit_1 = 0, n_gpu_prom_1 = 0;
            for (size_t i = 0; i < slots.size(); ++i) (gpu_missed[i] ? ++n_gpu_prom_1 : ++n_gpu_hit_1);
            int hi_i = 0, pi_i = n_gpu_hit_1;
            for (size_t i = 0; i < slots.size(); ++i) {
                const int dst = gpu_missed[i] ? pi_i++ : hi_i++;
                pinned_slots[dst] = slots[i];
                pinned_asg[dst] = gpu_asg[i];
            }
            const int ng = n_gpu_hit_1 + n_gpu_prom_1;
            nemochonk_check(cudaMemcpyAsync(expert_ids, pinned_slots, size_t(ng) * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading GPU subset slot IDs");
            nemochonk_check(cudaMemcpyAsync(decode_asg_ids, pinned_asg, size_t(ng) * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading GPU subset asg IDs");
            if (n_gpu_hit_1 > 0) {
                project_2mat_experts(gpu_u, gpu_d, expert_lat_h, expert_ids, 1, n_gpu_hit_1, expert_tmp_b);
                nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids, expert_down_b, n_gpu_hit_1, L, s());
            }
            if (n_gpu_prom_1 > 0) {
                bank->wait_misses();
                project_2mat_experts(gpu_u, gpu_d, expert_lat_h, expert_ids + n_gpu_hit_1, 1, n_gpu_prom_1, expert_tmp_b);
                nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + n_gpu_hit_1, expert_down_b, n_gpu_prom_1, L, s());
            }
            dmap_off = ng;
        } else {
            std::vector<int> hit_slots, hit_asg, prom_slots, prom_asg;
            hit_slots.reserve(slots.size());
            hit_asg.reserve(slots.size());
            for (size_t i = 0; i < slots.size(); ++i) {
                if (gpu_missed[i]) {
                    prom_slots.push_back(slots[i]);
                    prom_asg.push_back(gpu_asg[i]);
                } else {
                    hit_slots.push_back(slots[i]);
                    hit_asg.push_back(gpu_asg[i]);
                }
            }
            if (!hit_slots.empty()) {
                project_2mat_experts_dedup(gpu_u, gpu_d, expert_lat_h, hit_slots, hit_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots, pinned_asg, expert_down_b, 0);
                dmap_off += int(hit_slots.size());
            }
            if (!prom_slots.empty()) {
                bank->wait_misses();
                project_2mat_experts_dedup(gpu_u, gpu_d, expert_lat_h, prom_slots, prom_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots + dmap_off,
                                           pinned_asg + dmap_off, expert_down_b, dmap_off);
                dmap_off += int(prom_slots.size());
            }
        }
        (void)cudaStreamQuery(s());
    }

    // 2) Deduplicate, pin & co-execute cold misses across GPU transient scratch (0 evictions) and CPU worker pool,
    //    streaming NVMe disk misses as ReadPool completes them.
    std::vector<int> miss_uniq_ids;
    miss_uniq_ids.reserve(miss_ids.size());
    for (int id : miss_ids) {
        if (std::find(miss_uniq_ids.begin(), miss_uniq_ids.end(), id) == miss_uniq_ids.end())
            miss_uniq_ids.push_back(id);
    }
    const size_t n_uniq = miss_uniq_ids.size();
    std::vector<std::vector<int>> asgs_of_u(n_uniq);
    for (size_t i = 0; i < miss_ids.size(); ++i) {
        const auto it = std::find(miss_uniq_ids.begin(), miss_uniq_ids.end(), miss_ids[i]);
        if (it != miss_uniq_ids.end()) asgs_of_u[size_t(it - miss_uniq_ids.begin())].push_back(miss_asg[i]);
    }

    const size_t slot_b = size_t(mi) < moe_slot_bytes.size() ? moe_slot_bytes[size_t(mi)] : 0;
    const double pcie_gbps = pcie_h2d_gbps > 0.0 ? pcie_h2d_gbps : 12.0;
    const HostTierCpuTiming * cpu_cost = (size_t(mi) < moe_cpu_cost.size() && moe_cpu_cost[size_t(mi)].valid())
                                             ? &moe_cpu_cost[size_t(mi)]
                                             : nullptr;

    if (mtp.loaded && mi == mtp.layer.moe_idx && host_tier_enabled_in_bank && host_tier &&
        host_tier->frequency_admission() && host_tier->has_layer(mi)) {
        // Keep the single MTP drafter layer hot in shared HostTier RAM so drafting avoids NVMe misses.
        for (int id : miss_uniq_ids) host_tier->credit(mi, id, 4);
    }
    std::vector<int> cpu_out_asg;
    cpu_out_asg.reserve(miss_ids.size());
    {
        HostExpertTier::CpuLaneFetch fetch;
        CpuLanePinGuard guard{bank.get(), &fetch, false};
        bank->begin_cpu_lane_fetch(mi, miss_uniq_ids, fetch);

        std::vector<size_t> ram_u, disk_u;
        ram_u.reserve(n_uniq);
        disk_u.reserve(n_uniq);
        for (size_t u = 0; u < n_uniq; ++u) {
            if (u < fetch.ptrs.size() && fetch.ptrs[u]) ram_u.push_back(u);
            else disk_u.push_back(u);
        }

        const int scr_slots = (bank->host_tier() && bank->bank_ready(mi)) ? bank->transient_scratch_slots() : 0;
        const int scr_half = scr_slots / 2;
        int scr_wave_seq = 0;

        auto launch_gpu_scratch_waves = [&](const std::vector<size_t> & gpu_u) {
            if (gpu_u.empty() || scr_half <= 0) return;
            const size_t n_waves = (gpu_u.size() + size_t(scr_half) - 1u) / size_t(scr_half);
            auto stage_wave = [&](size_t wi, int grp) -> MixedExpertCache::TransientScratchBatch {
                const size_t beg = wi * size_t(scr_half);
                const size_t cnt = std::min(size_t(scr_half), gpu_u.size() - beg);
                std::vector<int> we;
                std::vector<const char *> wp;
                we.reserve(cnt);
                wp.reserve(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    const size_t u = gpu_u[beg + i];
                    we.push_back(miss_uniq_ids[u]);
                    wp.push_back(fetch.ptrs[u]);
                }
                return bank->stage_transient_scratch(mi, we, wp, grp);
            };
            int cur_grp = (scr_wave_seq++) & 1;
            MixedExpertCache::TransientScratchBatch cur_b = stage_wave(0, cur_grp);
            for (size_t wi = 0; wi < n_waves; ++wi) {
                const int grp = cur_grp;
                int next_grp = 0;
                MixedExpertCache::TransientScratchBatch next_b{};
                if (wi + 1u < n_waves) {
                    next_grp = (scr_wave_seq++) & 1;
                    next_b = stage_wave(wi + 1u, next_grp);
                }
                const size_t beg = wi * size_t(scr_half);
                const size_t cnt = std::min(size_t(scr_half), gpu_u.size() - beg);
                std::vector<int> w_slots, w_asg;
                w_slots.reserve(cnt * size_t(n));
                w_asg.reserve(cnt * size_t(n));
                for (size_t i = 0; i < cnt; ++i) {
                    const int slot = cur_b.slot_base + int(i);
                    for (int a : asgs_of_u[gpu_u[beg + i]]) {
                        w_slots.push_back(slot);
                        w_asg.push_back(a);
                    }
                }
                bank->wait_transient_scratch(grp);
                project_2mat_experts_dedup(cur_b.up, cur_b.down, expert_lat_h, w_slots, w_asg, K,
                                           pinned_dmap_gu, pinned_dmap_dn, pinned_slots + dmap_off,
                                           pinned_asg + dmap_off, expert_down_b, dmap_off);
                dmap_off += int(w_asg.size());
                bank->release_transient_scratch(grp);
                if (wi + 1u < n_waves) {
                    cur_b = next_b;
                    cur_grp = next_grp;
                }
            }
            (void)cudaStreamQuery(s());
            if (bank_miss_stream) (void)cudaStreamQuery(bank_miss_stream);
        };

        std::vector<size_t> gpu_scr_u, cpu_ram_u;
        const size_t min_scr_ram = host_tier_partial_ram ? 2u : 5u;
        if (scr_half > 0 && slot_b > 0 && ram_u.size() >= min_scr_ram) {
            std::vector<int> counts(ram_u.size());
            for (size_t i = 0; i < ram_u.size(); ++i) counts[i] = int(asgs_of_u[ram_u[i]].size());
            const double prom_ms = double(sync_prom.size()) * (double(slot_b) / (pcie_gbps * 1.0e6));
            const double gpu_pre_ms = (gpu_ids.empty() ? 0.0 : 0.35) + prom_ms;
            const auto part = host_tier_partition_cpu_gpu_misses(
                counts, slot_b, cpu_exec->threads(), pcie_gbps, gpu_pre_ms, 0.0, 64, cpu_cost, host_ddr_gbps);
            gpu_scr_u.reserve(part.gpu_idx.size());
            cpu_ram_u.reserve(part.cpu_idx.size());
            for (int idx : part.gpu_idx) gpu_scr_u.push_back(ram_u[size_t(idx)]);
            for (int idx : part.cpu_idx) cpu_ram_u.push_back(ram_u[size_t(idx)]);
        } else {
            cpu_ram_u = std::move(ram_u);
        }

        // 2a) Launch GPU transient-scratch waves BEFORE CPU execution so PCIe H2D + GPU GEMV overlap with CPU!
        launch_gpu_scratch_waves(gpu_scr_u);

        // 2b) Run CPU RAM-hit misses while GPU runs VRAM hits + transient scratch waves in parallel
        bool x_ready = false;
        auto ensure_cpu_x = [&]() {
            if (x_ready) return;
            if (cpu_out_pending && cpu_out_ev) {
                nemochonk_check(cudaEventSynchronize(cpu_out_ev.get()), "waiting for prior CPU-lane output upload");
                cpu_out_pending = false;
            }
            const size_t x_elems = size_t(n) * size_t(L);
            if (cpu_x_f32.size() < x_elems) cpu_x_f32.resize(x_elems);
            HostTierCpuExec::f16_to_f32(reinterpret_cast<const uint16_t *>(pinned_cpu_x), cpu_x_f32.data(), x_elems);
            x_ready = true;
        };

        std::vector<HostTierCpuAssignment> ram_asgs;
        ram_asgs.reserve(miss_ids.size());
        for (size_t u : cpu_ram_u) {
            const int id = miss_uniq_ids[u];
            const char * ptr = fetch.ptrs[u];
            for (int a : asgs_of_u[u]) {
                ram_asgs.push_back({a / K, int(cpu_out_asg.size()), id, ptr});
                cpu_out_asg.push_back(a);
            }
        }
        if (!ram_asgs.empty()) {
            ensure_cpu_x();
            cpu_exec->run(moe_cpu_desc[size_t(mi)], cpu_x_f32.data(), n,
                          ram_asgs.data(), int(ram_asgs.size()), pinned_cpu_out);
        }

        // 2c) Stream completed NVMe disk misses one arrival batch at a time so CPU/GPU execution of expert i
        //     overlaps with ReadPool reading experts i+1..k in the background.
        const auto * ht = bank->host_tier();
        std::vector<HostTierCpuAssignment> disk_asgs;
        disk_asgs.reserve(miss_ids.size());
        auto execute_disk_batch = [&](const std::vector<size_t> & batch_u) {
            if (batch_u.empty()) return;
            std::vector<size_t> disk_pinned_u, disk_cpu_u;
            disk_pinned_u.reserve(batch_u.size());
            disk_cpu_u.reserve(batch_u.size());
            for (size_t u : batch_u) {
                const int id = miss_uniq_ids[u];
                const char * blk = fetch.ptrs[u];
                if (scr_half > 0 && slot_b > 0 && ht && ht->peek_ptr(mi, id) == blk)
                    disk_pinned_u.push_back(u);
                else
                    disk_cpu_u.push_back(u);
            }
            if (!disk_pinned_u.empty()) {
                std::vector<int> counts(disk_pinned_u.size());
                for (size_t i = 0; i < disk_pinned_u.size(); ++i) counts[i] = int(asgs_of_u[disk_pinned_u[i]].size());
                double cpu_pre_ms = 0.0;
                for (size_t u : disk_cpu_u) {
                    const int nt = int(asgs_of_u[u].size());
                    cpu_pre_ms += cpu_cost ? cpu_cost->estimate_ms(nt)
                                           : ((double(slot_b) / 12.0e6) * (8.0 / double(std::max(1, cpu_exec->threads()))) * 0.62);
                }
                const auto part = host_tier_partition_cpu_gpu_misses(
                    counts, slot_b, cpu_exec->threads(), pcie_gbps, 0.0, cpu_pre_ms, 64, cpu_cost, host_ddr_gbps);
                std::vector<size_t> disk_gpu_u;
                disk_gpu_u.reserve(part.gpu_idx.size());
                for (int idx : part.gpu_idx) disk_gpu_u.push_back(disk_pinned_u[size_t(idx)]);
                for (int idx : part.cpu_idx) disk_cpu_u.push_back(disk_pinned_u[size_t(idx)]);
                launch_gpu_scratch_waves(disk_gpu_u);
            }
            disk_asgs.clear();
            for (size_t u : disk_cpu_u) {
                const int id = miss_uniq_ids[u];
                const char * ptr = fetch.ptrs[u];
                for (int a : asgs_of_u[u]) {
                    disk_asgs.push_back({a / K, int(cpu_out_asg.size()), id, ptr});
                    cpu_out_asg.push_back(a);
                }
            }
            if (!disk_asgs.empty()) {
                ensure_cpu_x();
                cpu_exec->run(moe_cpu_desc[size_t(mi)], cpu_x_f32.data(), n,
                              disk_asgs.data(), int(disk_asgs.size()), pinned_cpu_out);
            }
        };

        std::vector<uint8_t> disk_handled(n_uniq, 0);
        if (fetch.async_active && fetch.miss_pos.size() > 1u) {
            std::vector<size_t> ready_u, batch_u;
            while (bank->take_ready_cpu_lane_misses(fetch, ready_u)) {
                batch_u.clear();
                for (size_t u : ready_u) {
                    if (u < n_uniq && !disk_handled[u] && u < fetch.ptrs.size() && fetch.ptrs[u]) {
                        disk_handled[u] = 1;
                        batch_u.push_back(u);
                    }
                }
                if (!batch_u.empty()) execute_disk_batch(batch_u);
            }
        }
        bank->finish_cpu_lane_fetch(fetch);
        guard.fetched = true;
        if (!disk_u.empty()) {
            std::vector<size_t> rem_disk_u;
            rem_disk_u.reserve(disk_u.size());
            for (size_t u : disk_u) {
                if (disk_handled[u]) continue;
                const char * ptr = (u < fetch.ptrs.size()) ? fetch.ptrs[u] : nullptr;
                if (!ptr) throw std::logic_error("nemochonk: host tier returned null block after finish_cpu_lane_fetch");
                rem_disk_u.push_back(u);
            }
            execute_disk_batch(rem_disk_u);
        }
    }  // releases host-tier pins safely

    if (!cpu_out_asg.empty()) {
        const int nc = int(cpu_out_asg.size());
        std::copy_n(cpu_out_asg.data(), nc, pinned_cpu_asg);
        nemochonk_check(cudaMemcpyAsync(cpu_out_dev_b, pinned_cpu_out,
                                        size_t(nc) * size_t(L) * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU expert outputs");
        nemochonk_check(cudaMemcpyAsync(cpu_asg_dev_ids, pinned_cpu_asg, size_t(nc) * sizeof(int),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU asg IDs");
        if (cpu_out_ev) {
            nemochonk_check(cudaEventRecord(cpu_out_ev.get(), s()), "recording CPU-lane output upload event");
            cpu_out_pending = true;
        }
        nemochonk_cuda::scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, expert_down_b, nc, L, s());
    }

    if (!is_prefill && !async_prom.empty() && bank->can_promote_async(mi)) {
        const size_t row0_lim = std::min(host_ids.size(), size_t(K));
        for (int pid : async_prom) {
            const bool in_row0 = !save_verify ||
                (std::find(host_ids.begin(), host_ids.begin() + ptrdiff_t(row0_lim), pid) !=
                 host_ids.begin() + ptrdiff_t(row0_lim));
            pending_async_promotes.push_back({mi, pid, async_gain, save_verify, in_row0});
        }
    }
    return true;
}

void NemoChonkCuda::flush_deferred_async_promotes(bool committed_only, int max_promotes) {
    if (pending_async_promotes.empty()) return;
    std::vector<PendingAsyncPromote> cands;
    if (committed_only) {
        std::vector<PendingAsyncPromote> rem;
        cands.reserve(pending_async_promotes.size());
        rem.reserve(pending_async_promotes.size());
        for (const auto & c : pending_async_promotes) {
            if (c.committed_row0) cands.push_back(c);
            else rem.push_back(c);
        }
        pending_async_promotes = std::move(rem);
    } else {
        cands = std::move(pending_async_promotes);
        pending_async_promotes.clear();
    }
    if (cands.empty() || !bank || unusable) return;

    auto clean_gain = [](float g) { return (std::isfinite(g) && g > 0.0f) ? g : 0.0f; };
    std::stable_sort(cands.begin(), cands.end(), [&](const PendingAsyncPromote & a, const PendingAsyncPromote & b) {
        return clean_gain(a.gain) > clean_gain(b.gain);
    });
    if (max_promotes > 0 && int(cands.size()) > max_promotes) cands.resize(size_t(max_promotes));

    std::vector<MixedExpertCache::AsyncPromoteItem> batch;
    batch.reserve(cands.size());
    for (const auto & c : cands) batch.push_back({c.moe_idx, c.expert_id, c.defer_heat});

    const bool multi_gpu = tp && tp->world() > 1;
    size_t max_bytes = host_tier_peer_async_promote_budget(
        multi_gpu, last_relay_wait_us, pcie_h2d_gbps, 0.0, max_moe_slot_bytes);
    if (max_promotes > 0 && max_moe_slot_bytes > 0) {
        max_bytes = std::min(max_bytes, size_t(max_promotes) * max_moe_slot_bytes);
    }
    (void)bank->promote_async_batch(batch, max_bytes);
}

void NemoChonkCuda::run_moe_routed_experts(const NemoChonkLayer & w, const float * lat_p, int n,
                                           bool is_prefill, bool save_verify, bool overlap_ready, bool full_gpu) {
    const int L = cfg.moe_latent_dim, F = cfg.ff_exp_default;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const int mi = w.moe_idx;
    const bool unbanked = (w.float_experts[0].p != nullptr);
    const bool use_cpu = !unbanked && !full_gpu && overlap_ready && n <= kNemoChonkCpuSmallMax &&
                         n * K <= HostTierCpuExec::kMaxAssign && bank != nullptr &&
                         cpu_lane_active(mi) && bank->bank_ready(mi);
    const bool lu_h = mat_wants_half(w.latent_up, n);

    if (unbanked) {
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[0].p), lat_p, expert_up_f,
                                      F, L, expert_ids, n, K, false, s());
        nemochonk_cuda::clamped_relu_sqr_f32(expert_up_f, expert_act_f, nullptr, n * K * F, cfg.relu_clamp, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[1].p), expert_act_f, routed_lat_f,
                                      L, F, expert_ids, n, K, true, s());
        nemochonk_cuda::moe_combine_rmsnorm_f32(routed_lat_f, route_weights, w.routed_norm, routed_norm_buf,
                                                lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
    } else if (full_gpu) {
        run_full_bank_experts(mi, n);
        nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                 lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
    } else {
        std::vector<int> host_ids;
        if (overlap_ready) {
            nemochonk_check(cudaEventSynchronize(route_ev.get()), "waiting for shortcut router");
            lot_slots_pending = {false, false};
            host_ids.assign(pinned_experts, pinned_experts + size_t(n) * size_t(K));
        } else {
            common::f32_to_half(lat_p, expert_lat_h, n * L, s());
            host_ids.resize(size_t(n) * size_t(K));
            nemochonk_check(cudaMemcpyAsync(host_ids.data(), expert_ids, host_ids.size() * sizeof(int),
                                            cudaMemcpyDeviceToHost, s()), "reading batch routed IDs");
            synchronize();
            lot_slots_pending = {false, false};
        }
        if (save_verify && size_t(mi) < verify_pending.moe_routes.size()) {
            verify_pending.moe_routes[size_t(mi)] = host_ids;
        }

        const bool handled = use_cpu && run_cpu_lane_misses(mi, n, host_ids, save_verify, is_prefill);
        if (!handled) {
            if (n == 1 && !save_verify) {
                const auto slots = is_prefill
                    ? bank->prepare_prefill_lot(mi, host_ids, 0, host_tier_partial_ram)
                    : bank->prepare(mi, host_ids);
                const auto & missed = bank->last_missed();
                int n_hit = 0, n_miss = 0;
                for (int k = 0; k < K; ++k) (missed[size_t(k)] ? ++n_miss : ++n_hit);
                const Mat u = bank->up(), d = bank->down();
                if (n_hit > 0 && n_miss > 0) {
                    int hi_i = 0, mi_i = n_hit;
                    for (int k = 0; k < K; ++k) {
                        const int dst = missed[size_t(k)] ? mi_i++ : hi_i++;
                        pinned_slots[dst] = slots[size_t(k)];
                        pinned_asg[dst] = k;
                    }
                    nemochonk_check(cudaMemcpyAsync(expert_ids, pinned_slots, size_t(K) * sizeof(int),
                                                    cudaMemcpyHostToDevice, s()), "uploading split slot IDs");
                    nemochonk_check(cudaMemcpyAsync(decode_asg_ids, pinned_asg, size_t(K) * sizeof(int),
                                                    cudaMemcpyHostToDevice, s()), "uploading split asg IDs");
                    project_2mat_experts(u, d, expert_lat_h, expert_ids, 1, n_hit, expert_tmp_b);
                    nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids, expert_down_b, n_hit, L, s());
                    bank->wait_misses();
                    project_2mat_experts(u, d, expert_lat_h, expert_ids + n_hit, 1, n_miss, expert_tmp_b);
                    nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + n_hit, expert_down_b, n_miss, L, s());
                } else {
                    std::copy_n(slots.data(), K, pinned_slots);
                    nemochonk_check(cudaMemcpyAsync(expert_ids, pinned_slots, size_t(K) * sizeof(int),
                                                    cudaMemcpyHostToDevice, s()), "uploading slot IDs");
                    if (n_miss > 0) bank->wait_misses();
                    project_2mat_experts(u, d, expert_lat_h, expert_ids, 1, K, expert_down_b);
                }
            } else {
                const int bank_cap = bank->slots(mi);
                const int tier_wave_cap = (host_tier_enabled_in_bank && host_tier)
                    ? std::max(K, host_tier->class_active_blocks(mi) / (host_tier_copy_back ? 2 : 1))
                    : bank_cap;
                int wave_slots = bank_cap;
                if (host_tier_enabled_in_bank && host_tier && (!is_prefill || !host_tier_scan_bypass)) {
                    wave_slots = std::min(wave_slots, tier_wave_cap);
                }

                // Resident-first expert-major prefill partitioning: for n > verify_max when experts exceed bank_cap,
                // run all VRAM-resident assignments across all n tokens in 1 pass (0 misses/evictions), then batch
                // only the remaining cold unique experts (<= E - bank_cap) into <= wave_slots lots so each expert is
                // loaded and scanned at most ONCE per chunk instead of repeatedly across token waves.
                bool did_res_first = false;
                if (is_prefill && n > kNemoChonkVerifyMax && bank_cap < E && moe_slot_counts && moe_slot_groups) {
                    const int total_asg = n * K;
                    std::vector<uint8_t> seen(size_t(E), 0);
                    std::vector<int> res_uniq, cold_uniq;
                    res_uniq.reserve(size_t(E));
                    cold_uniq.reserve(size_t(E));
                    const bool ready = bank->bank_ready(mi);
                    for (int a = 0; a < total_asg; ++a) {
                        const int e = host_ids[size_t(a)];
                        if (e < 0 || e >= E || seen[size_t(e)]) continue;
                        seen[size_t(e)] = 1;
                        if (ready && bank->resident(mi, e)) res_uniq.push_back(e);
                        else cold_uniq.push_back(e);
                    }

                    // Stream cold prefill experts through the ARC-Heat scan window so long prefills do not evict
                    // hot decode experts from VRAM, and keep scan_bypass active whenever host_tier_scan_bypass is set.
                    const int scan_slots = ExpertHeatPolicy::scan_slots_for(bank_cap);
                    const bool protect_vram = ready && scan_slots >= 2;
                    const bool protect_scan = protect_vram || host_tier_scan_bypass;
                    int cold_wave = protect_vram ? std::min(wave_slots, scan_slots) : wave_slots;
                    if (!host_tier_scan_bypass && host_tier_enabled_in_bank && host_tier) {
                        cold_wave = std::min(cold_wave, tier_wave_cap);
                    }

                    // Concurrent CPU-lane prefill: offload the lightest RAM-resident cold experts asynchronously
                    // onto the CPU worker pool while the GPU executes VRAM-resident + heavy cold waves in parallel.
                    struct AsyncCpuPrefillGuard {
                        HostTierCpuExec * exec = nullptr;
                        MixedExpertCache * cache = nullptr;
                        int layer = -1;
                        std::vector<int> ext_blocks;
                        ~AsyncCpuPrefillGuard() {
                            if (exec && exec->async_active()) {
                                try { exec->wait_async(); } catch (...) {}
                            }
                            if (cache && !ext_blocks.empty()) {
                                try { cache->unpin_host_tier_ext(layer, ext_blocks); } catch (...) {}
                            }
                        }
                    } async_cpu_guard;

                    std::vector<int> gpu_cold_uniq = cold_uniq;
                    std::vector<int> cpu_pf_out_asg;
                    const bool res_first_ok = size_t(mi) < moe_res_first_eligible.size() && moe_res_first_eligible[size_t(mi)] != 0;
                    if (res_first_ok && overlap_ready && ready && cpu_lane_active(mi) && !cold_uniq.empty() &&
                        pinned_cpu_x && pinned_cpu_out && pinned_cpu_asg && cpu_out_dev_b && cpu_asg_dev_ids) {
                        std::vector<std::vector<int>> buckets(static_cast<size_t>(E));
                        for (int a = 0; a < total_asg; ++a) {
                            const int e = host_ids[size_t(a)];
                            if (e >= 0 && e < E && !bank->resident(mi, e)) buckets[size_t(e)].push_back(a);
                        }
                        std::vector<int> by_load = cold_uniq;
                        std::sort(by_load.begin(), by_load.end(), [&](int a, int b) {
                            return buckets[size_t(a)].size() < buckets[size_t(b)].size();
                        });
                        const int active_blocks = host_tier->class_active_blocks(mi);
                        const int pin_budget = std::max(0, active_blocks - std::max(cold_wave, K));
                        const size_t cpu_num = (!tp || cold_uniq.size() > 200u) ? 1u : 2u;
                        const size_t cpu_den = (!tp || cold_uniq.size() > 200u) ? 2u : 5u;
                        const size_t max_cpu_exp = std::min<size_t>((by_load.size() * cpu_num) / cpu_den, size_t(pin_budget));
                        std::vector<int> cpu_cand;
                        cpu_cand.reserve(max_cpu_exp);
                        size_t planned_asg = 0;
                        for (int e : by_load) {
                            if (cpu_cand.size() >= max_cpu_exp) break;
                            const size_t cnt = buckets[size_t(e)].size();
                            if (cnt == 0 || cnt > 32u || planned_asg + cnt > size_t(kNemoChonkCpuPfMaxAsg)) break;
                            cpu_cand.push_back(e);
                            planned_asg += cnt;
                        }
                        if (!cpu_cand.empty()) {
                            std::vector<const char *> cpu_ptrs;
                            async_cpu_guard.cache = bank.get();
                            async_cpu_guard.layer = mi;
                            bank->pin_host_tier_ram_hits_ext(mi, cpu_cand, cpu_ptrs, async_cpu_guard.ext_blocks);

                            std::vector<uint8_t> on_cpu(size_t(E), 0);
                            std::vector<HostTierCpuAssignment> cpu_asgs;
                            cpu_asgs.reserve(planned_asg);
                            cpu_pf_out_asg.reserve(planned_asg);
                            for (size_t i = 0; i < cpu_cand.size(); ++i) {
                                if (i >= cpu_ptrs.size() || !cpu_ptrs[i]) continue;
                                const int e = cpu_cand[i];
                                on_cpu[size_t(e)] = 1;
                                for (int a : buckets[size_t(e)]) {
                                    cpu_asgs.push_back({a / K, int(cpu_asgs.size()), e, cpu_ptrs[i]});
                                    cpu_pf_out_asg.push_back(a);
                                }
                            }
                            if (!cpu_asgs.empty()) {
                                gpu_cold_uniq.clear();
                                gpu_cold_uniq.reserve(cold_uniq.size());
                                for (int e : cold_uniq) {
                                    if (!on_cpu[size_t(e)]) gpu_cold_uniq.push_back(e);
                                }
                                if (cpu_out_pending && cpu_out_ev) {
                                    nemochonk_check(cudaEventSynchronize(cpu_out_ev.get()),
                                                    "waiting for prior CPU-lane output upload");
                                    cpu_out_pending = false;
                                }
                                async_cpu_guard.exec = cpu_exec.get();
                                cpu_exec->start_async_f16(moe_cpu_desc[size_t(mi)],
                                                          reinterpret_cast<const uint16_t *>(pinned_cpu_x), n,
                                                          std::move(cpu_asgs), pinned_cpu_out);
                            }
                        }
                    }

                    // Double-buffered pinned_slots upload + host per-slot tally (eliminates empty GEMM CTAs).
                    std::vector<int> lot_h_counts;
                    auto upload_lot_slots = [&](const std::vector<int> & slot_of, int n_slots) {
                        const int buf = lot_slots_buf;
                        lot_slots_buf ^= 1;
                        if (lot_slots_pending[size_t(buf)] && lot_slots_ev[size_t(buf)]) {
                            nemochonk_check(cudaEventSynchronize(lot_slots_ev[size_t(buf)].get()),
                                            "waiting for prior prefill slot upload");
                            lot_slots_pending[size_t(buf)] = false;
                        }
                        lot_h_counts.assign(size_t(n_slots), 0);
                        int * ps = pinned_slots + size_t(buf) * size_t(chunk) * size_t(K);
                        for (int a = 0; a < total_asg; ++a) {
                            const int sl = slot_of[size_t(host_ids[size_t(a)])];
                            ps[a] = sl;
                            if (sl >= 0 && sl < n_slots) ++lot_h_counts[size_t(sl)];
                        }
                        nemochonk_check(cudaMemcpyAsync(expert_ids, ps, size_t(total_asg) * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()), "uploading prefill lot slot IDs");
                        if (lot_slots_ev[size_t(buf)]) {
                            nemochonk_check(cudaEventRecord(lot_slots_ev[size_t(buf)].get(), s()),
                                            "recording prefill slot upload event");
                            lot_slots_pending[size_t(buf)] = true;
                        }
                    };

                    // Partition remaining GPU cold experts: RAM-resident ones stream via double-buffered transient
                    // scratch (overlapping H2D with GEMM, 0 VRAM bank evictions); disk misses use bank lots.
                    std::vector<int> scr_cold_ids, lot_cold_ids;
                    std::vector<const char *> scr_cold_ptrs;
                    const int scr_slots = (res_first_ok && ready && host_tier_enabled_in_bank && host_tier)
                                              ? bank->transient_scratch_slots()
                                              : 0;
                    const int scr_half = scr_slots / 2;
                    if (scr_half > 0 && !gpu_cold_uniq.empty()) {
                        const int active_blocks = host_tier->class_active_blocks(mi);
                        const int rem_pin = std::max(0, active_blocks - int(async_cpu_guard.ext_blocks.size()) - std::max(cold_wave, K));
                        const size_t n_try = std::min(gpu_cold_uniq.size(), size_t(rem_pin));
                        if (n_try > 0) {
                            std::vector<int> try_ids(gpu_cold_uniq.begin(), gpu_cold_uniq.begin() + ptrdiff_t(n_try));
                            std::vector<const char *> try_ptrs;
                            std::vector<int> scr_ext;
                            async_cpu_guard.cache = bank.get();
                            async_cpu_guard.layer = mi;
                            async_cpu_guard.ext_blocks.reserve(async_cpu_guard.ext_blocks.size() + n_try);
                            bank->pin_host_tier_ram_hits_ext(mi, try_ids, try_ptrs, scr_ext);
                            async_cpu_guard.ext_blocks.insert(async_cpu_guard.ext_blocks.end(), scr_ext.begin(), scr_ext.end());
                            scr_cold_ids.reserve(n_try);
                            scr_cold_ptrs.reserve(n_try);
                            lot_cold_ids.reserve(gpu_cold_uniq.size());
                            for (size_t i = 0; i < n_try; ++i) {
                                if (i < try_ptrs.size() && try_ptrs[i]) {
                                    scr_cold_ids.push_back(try_ids[i]);
                                    scr_cold_ptrs.push_back(try_ptrs[i]);
                                } else {
                                    lot_cold_ids.push_back(try_ids[i]);
                                }
                            }
                            for (size_t i = n_try; i < gpu_cold_uniq.size(); ++i) lot_cold_ids.push_back(gpu_cold_uniq[i]);
                        } else {
                            lot_cold_ids = gpu_cold_uniq;
                        }
                    } else {
                        lot_cold_ids = gpu_cold_uniq;
                    }

                    auto stage_scr_wave = [&](size_t wi, int grp) -> MixedExpertCache::TransientScratchBatch {
                        const size_t beg = wi * size_t(scr_half);
                        const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                        std::vector<int> we(scr_cold_ids.begin() + ptrdiff_t(beg), scr_cold_ids.begin() + ptrdiff_t(beg + cnt));
                        std::vector<const char *> wp(scr_cold_ptrs.begin() + ptrdiff_t(beg), scr_cold_ptrs.begin() + ptrdiff_t(beg + cnt));
                        return bank->stage_transient_scratch(mi, we, wp, grp);
                    };

                    auto run_expert_lot = [&](const std::vector<int> & lot_experts, bool protect) -> bool {
                        if (lot_experts.empty()) return true;
                        const auto lot_slots = bank->prepare_prefill_lot(mi, lot_experts, 0, protect);
                        bank->wait_misses();
                        const Mat u = bank->up(), d = bank->down();
                        if (!u.fmt || !d.fmt ||
                            (u.type != GGML_MXFP4 && u.fmt->expert_kernel_id() < 0) ||
                            (d.type != GGML_MXFP4 && d.fmt->expert_kernel_id() < 0)) return false;
                        std::vector<int> slot_of(size_t(E), -1);
                        for (size_t i = 0; i < lot_experts.size(); ++i) slot_of[size_t(lot_experts[i])] = lot_slots[i];
                        upload_lot_slots(slot_of, bank_cap);
                        project_2mat_experts_gemm(u, d, expert_lat_h, expert_ids, n, K, bank_cap, expert_down_b,
                                                  lot_h_counts.data());
                        return true;
                    };

                    did_res_first = true;
                    const size_t n_scr_waves = scr_cold_ids.empty() ? 0u : (scr_cold_ids.size() + size_t(scr_half) - 1u) / size_t(scr_half);
                    MixedExpertCache::TransientScratchBatch cur_scr{};
                    if (n_scr_waves > 0) cur_scr = stage_scr_wave(0, 0);

                    if (!res_uniq.empty()) {
                        if (!run_expert_lot(res_uniq, false)) did_res_first = false;
                    }
                    if (did_res_first && n_scr_waves > 0) {
                        for (size_t wi = 0; wi < n_scr_waves; ++wi) {
                            const int grp = int(wi & 1u);
                            MixedExpertCache::TransientScratchBatch next_scr{};
                            if (wi + 1u < n_scr_waves) next_scr = stage_scr_wave(wi + 1u, int((wi + 1u) & 1u));
                            const size_t beg = wi * size_t(scr_half);
                            const size_t cnt = std::min(size_t(scr_half), scr_cold_ids.size() - beg);
                            std::vector<int> slot_of(size_t(E), -1);
                            for (size_t i = 0; i < cnt; ++i) slot_of[size_t(scr_cold_ids[beg + i])] = cur_scr.slot_base + int(i);
                            bank->wait_transient_scratch(grp);
                            upload_lot_slots(slot_of, scr_slots);
                            project_2mat_experts_gemm(cur_scr.up, cur_scr.down, expert_lat_h, expert_ids,
                                                      n, K, scr_slots, expert_down_b, lot_h_counts.data());
                            bank->release_transient_scratch(grp);
                            if (wi + 1u < n_scr_waves) cur_scr = next_scr;
                        }
                    }
                    const int rem_blocks = host_tier_enabled_in_bank && host_tier
                        ? std::max(0, host_tier->class_active_blocks(mi) - int(async_cpu_guard.ext_blocks.size()))
                        : cold_wave;
                    const int avail_blocks = (host_tier_enabled_in_bank && host_tier)
                        ? std::max(1, rem_blocks / ((!host_tier_scan_bypass && host_tier_copy_back) ? 2 : 1))
                        : cold_wave;
                    int eff_cold_wave = std::max(1, std::min(cold_wave, avail_blocks));
                    if (host_tier_scan_bypass) eff_cold_wave = std::min(eff_cold_wave, 8);
                    for (size_t off = 0; did_res_first && off < lot_cold_ids.size(); off += size_t(eff_cold_wave)) {
                        const size_t cnt = std::min(size_t(eff_cold_wave), lot_cold_ids.size() - off);
                        std::vector<int> batch(lot_cold_ids.begin() + ptrdiff_t(off),
                                               lot_cold_ids.begin() + ptrdiff_t(off + cnt));
                        if (!run_expert_lot(batch, protect_scan)) did_res_first = false;
                    }
                    if (!cpu_pf_out_asg.empty()) {
                        cpu_exec->wait_async();
                        if (did_res_first) {
                            const int nc = int(cpu_pf_out_asg.size());
                            std::copy_n(cpu_pf_out_asg.data(), nc, pinned_cpu_asg);
                            nemochonk_check(cudaMemcpyAsync(cpu_out_dev_b, pinned_cpu_out,
                                                            size_t(nc) * size_t(L) * sizeof(__nv_bfloat16),
                                                            cudaMemcpyHostToDevice, s()), "uploading CPU prefill outputs");
                            nemochonk_check(cudaMemcpyAsync(cpu_asg_dev_ids, pinned_cpu_asg, size_t(nc) * sizeof(int),
                                                            cudaMemcpyHostToDevice, s()), "uploading CPU prefill asg IDs");
                            if (cpu_out_ev) {
                                nemochonk_check(cudaEventRecord(cpu_out_ev.get(), s()), "recording CPU prefill upload event");
                                cpu_out_pending = true;
                            }
                            nemochonk_cuda::scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, expert_down_b, nc, L, s());
                        }
                    }
                }

                if (!did_res_first) {
                    const auto waves = stacked_expert_waves(host_ids, K, wave_slots);
                    for (size_t wi = 0; wi < waves.size(); ++wi) {
                        const auto & wave = waves[wi];
                        const int first = wave.first;
                        const int count = wave.tokens;
                        const std::vector<int> slice(host_ids.begin() + ptrdiff_t(first * K),
                                                     host_ids.begin() + ptrdiff_t((first + count) * K));
                        const auto slots = is_prefill
                            ? bank->prepare_prefill_lot(mi, slice, 0, host_tier_partial_ram)
                            : (save_verify ? bank->prepare_verify(mi, slice, count, /*defer_heat=*/true)
                                           : bank->prepare(mi, slice));
                        bank->wait_misses();
                        if (wi > 0) synchronize();
                        const Mat u = bank->up(), d = bank->down();
                        const __half * wave_xh = expert_lat_h + size_t(first) * size_t(L);
                        __nv_bfloat16 * wave_out = expert_down_b + size_t(first) * size_t(K) * size_t(L);

                        if (count >= 2 && count <= kNemoChonkVerifyMax && u.fmt && d.fmt &&
                            u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup()) {
                            std::vector<int> wave_asg(size_t(count) * size_t(K));
                            for (size_t i = 0; i < wave_asg.size(); ++i) wave_asg[i] = int(i);
                            project_2mat_experts_dedup(u, d, wave_xh, slots, wave_asg, K,
                                                       pinned_dmap_gu, pinned_dmap_dn, pinned_slots, pinned_asg, wave_out);
                        } else {
                            int * wave_ids = expert_ids + first * K;
                            std::copy_n(slots.data(), slots.size(), pinned_slots);
                            nemochonk_check(cudaMemcpyAsync(wave_ids, pinned_slots, slots.size() * sizeof(int),
                                                            cudaMemcpyHostToDevice, s()), "uploading wave slot IDs");
                            if (count > kNemoChonkVerifyMax) {
                                std::vector<int> wave_counts(size_t(bank_cap), 0);
                                for (int sl : slots) {
                                    if (sl >= 0 && sl < bank_cap) ++wave_counts[size_t(sl)];
                                }
                                project_2mat_experts_gemm(u, d, wave_xh, wave_ids, count, K, bank_cap, wave_out,
                                                          wave_counts.data());
                            } else {
                                project_2mat_experts(u, d, wave_xh, wave_ids, count, K, wave_out);
                            }
                        }
                    }
                }
            }
        }

        nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                 lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
    }
    project(w.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, n);
}

// Unified Shortcut-MoE block (decode n == 1, verify n = 2..8, and chunked prefill n = 1..1024).
void NemoChonkCuda::run_block_moe(const NemoChonkLayer & w, int pos, int n, bool is_prefill, bool save_verify) {
    const int H = cfg.hidden, L = cfg.moe_latent_dim;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const int mi = w.moe_idx;
    const bool unbanked = (w.float_experts[0].p != nullptr);
    const bool overlap_ready = !unbanked && bank != nullptr;
    const bool full_gpu = overlap_ready && try_activate_full_bank(mi);
    const bool use_cpu = overlap_ready && !full_gpu && cpu_lane_active(mi) && bank->bank_ready(mi) &&
                         (n <= kNemoChonkCpuSmallMax || (is_prefill && bank->slots(mi) < E));

    // 1. Pre-mixer shortcut readout + router + latent_down (MUST read streams_buf before mixer writes it!)
    const bool sc_h = w.moe_pre_fused.p ? mat_wants_half(w.moe_pre_fused, n)
                                        : (mat_wants_half(w.router, n) || mat_wants_half(w.latent_down, n));
    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_moe_read, w.ffn_pre_exp_norm, shortcut_buf,
                                    sc_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
    const float * rl_p = route_logits;
    const float * lat_p = lat_buf;
    if (w.moe_pre_fused.p) {
        project(w.moe_pre_fused, shortcut_buf, sc_h ? input_half : nullptr, moe_pre_out, n);
        if (n == 1) {
            rl_p = moe_pre_out;
            lat_p = moe_pre_out + E;
        } else {
            nemochonk_cuda::split_2_f32(moe_pre_out, route_logits, E, lat_buf, L, n, s());
        }
    } else {
        project(w.router, shortcut_buf, sc_h ? input_half : nullptr, route_logits, n);
        project(w.latent_down, shortcut_buf, sc_h ? input_half : nullptr, lat_buf, n);
    }
    moe_common::route_sigmoid_topk(rl_p, w.router_bias, expert_ids, route_weights, E, K,
                                   cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, n, s());

    if (overlap_ready) {
        common::f32_to_half(lat_p, expert_lat_h, n * L, s());
        if (!full_gpu) {
            // Overlap D2H of routed IDs (+ latent inputs for CPU lane) behind Mixer + Shared Expert!
            nemochonk_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(n) * size_t(K) * sizeof(int),
                                            cudaMemcpyDeviceToHost, s()), "reading routed IDs");
            if (use_cpu && pinned_cpu_x) {
                nemochonk_check(cudaMemcpyAsync(pinned_cpu_x, expert_lat_h, size_t(n) * size_t(L) * sizeof(__half),
                                                cudaMemcpyDeviceToHost, s()), "reading latent inputs");
            }
            nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording shortcut route event");
        }
    }

    // 2. Enqueue Mixer + residual write + Shared Expert on main GPU stream IMMEDIATELY
    run_mixer(w, pos, n, save_verify);
    if (cfg.n_expert_shared > 0) {
        const bool sh_h = mat_wants_half(w.shared_up, n);
        nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                        sh_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
        run_2mat_ffn(w.shared_up, w.shared_down, shared_buf, n, sh_h ? input_half : nullptr);
    }

    // 3. Routed experts -> combine + RMSNorm -> latent_up
    run_moe_routed_experts(w, lat_p, n, is_prefill, save_verify, overlap_ready, full_gpu);

    // 4. shared + routed -> residual write
    float * ffn_total = routed_out_buf;
    if (cfg.n_expert_shared > 0) {
        common::add(shared_buf, routed_out_buf, n * H, s());
        ffn_total = shared_buf;
    }
    nemochonk_cuda::hc_write_inplace(streams_buf, ffn_total, w.hc_ffn_mix, w.hc_ffn_write, H, n, s());
}

void NemoChonkCuda::overlay_prompt_images(const std::vector<NemoChonkPendingImage> & imgs,
                                          int pos, int n, float * dst_host) {
    if (imgs.empty() || n <= 0 || mm_img_host.empty()) return;
    const uint64_t w0 = uint64_t(pos);
    const uint64_t w1 = w0 + uint64_t(n);
    const int H = cfg.hidden;
    const float * src_base = mm_img_host.data();
    for (const auto & im : imgs) {
        const uint64_t a = std::max<uint64_t>(w0, im.at);
        const uint64_t b = std::min<uint64_t>(w1, uint64_t(im.at) + uint64_t(im.count));
        if (a >= b) continue;
        const size_t dst_off = size_t(a - w0) * size_t(H);
        const size_t src_off = (im.row0 + size_t(a - im.at)) * size_t(H);
        const size_t rows = size_t(b - a);
        std::memcpy(dst_host + dst_off, src_base + src_off, rows * size_t(H) * sizeof(float));
    }
}

void NemoChonkCuda::run_mtp_layer(const float * h_in, const uint32_t * toks, int kv_pos, int n,
                                  bool is_prefill, float * h_out, bool compute_logits, int tok_prompt_pos) {
    if (!mtp.loaded || n <= 0) return;
    const int H = cfg.hidden, L = cfg.moe_latent_dim;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const auto & mw = mtp.layer;

    // 1. Gather embeddings + fuse [enorm(e), hnorm(h)] via mtp_linear -> standard 1-stream residual mtp.x_buf
    if (mtp_embed_pending && mtp_embed_ev) {
        nemochonk_check(cudaEventSynchronize(mtp_embed_ev.get()), "waiting for prior MTP embed upload");
        mtp_embed_pending = false;
    }
    embedding.gather_f32(toks, size_t(n), mtp.pinned_embed);
    if (is_prefill && tok_prompt_pos >= 0 && !active_images.empty()) {
        overlay_prompt_images(active_images, tok_prompt_pos, n, mtp.pinned_embed);
    }
    nemochonk_check(cudaMemcpyAsync(mtp.emb_buf, mtp.pinned_embed, size_t(n) * size_t(H) * sizeof(float),
                                    cudaMemcpyHostToDevice, s()), "uploading MTP embeddings");
    if (mtp_embed_ev) {
        nemochonk_check(cudaEventRecord(mtp_embed_ev.get(), s()), "recording MTP embed upload");
        mtp_embed_pending = true;
    }
    const bool eh_h = mat_wants_half(mtp.eh_proj, n);
    nemochonk_cuda::mtp_cat_norms_f32(mtp.emb_buf, h_in, mtp.enorm, mtp.hnorm, mtp.cat_buf,
                                      eh_h ? input_half : nullptr, H, cfg.rms_eps, mtp.h_first, n, s());
    project(mtp.eh_proj, mtp.cat_buf, eh_h ? input_half : nullptr, mtp.x_buf, n);

    // KV-only fast path (prefill & live-resume catchup): only K/V/indexer-K are persistent in the 1-layer MTP head;
    // when neither hidden output nor logits are requested, skip MQA, indexer top-K, shared expert, and all routed experts!
    if (!h_out && !compute_logits) {
        const Mat & m_in = mw.dsa_fused.p ? mw.dsa_fused : mw.wk;
        const bool attn_h = mat_wants_half(m_in, n);
        common::rmsnorm(mtp.x_buf, mw.attn_norm, x_buf, attn_h ? input_half : nullptr, H, cfg.rms_eps, s(), n);
        run_dsa_layer(mw, kv_pos, n, attn_h ? input_half : nullptr, /*kv_only=*/true);
        return;
    }

    // 2. MTP DSA + MoE (only row n - 1 produces h_out / logits; rows 0..n-2 only populate DSA KV!):
    //    - Nano (mw.ffn_pre_exp_norm != nullptr): pre-attention Shortcut-MoE routed from RMSNorm(x, ffn_pre_exp_norm)
    //    - Flash (mw.ffn_pre_exp_norm == nullptr): standard post-attention MoE routed from RMSNorm(residual, ffn_norm)
    const bool unbanked = (mw.float_experts[0].p != nullptr);
    const bool overlap_ready = !unbanked && bank != nullptr;
    const bool full_gpu = overlap_ready && try_activate_full_bank(mw.moe_idx);
    const bool use_cpu = overlap_ready && !full_gpu && cpu_lane_active(mw.moe_idx) && bank->bank_ready(mw.moe_idx);
    const bool sc_h = mw.moe_pre_fused.p ? mat_wants_half(mw.moe_pre_fused, 1)
                                         : (mat_wants_half(mw.router, 1) || mat_wants_half(mw.latent_down, 1));
    const float * lat_p = lat_buf;
    auto route_and_stage = [&](const float * norm_in, const __half * norm_h) {
        const float * rl_p = route_logits;
        lat_p = lat_buf;
        if (mw.moe_pre_fused.p) {
            project(mw.moe_pre_fused, norm_in, norm_h, moe_pre_out, 1);
            rl_p = moe_pre_out;
            lat_p = moe_pre_out + E;
        } else {
            project(mw.router, norm_in, norm_h, route_logits, 1);
            project(mw.latent_down, norm_in, norm_h, lat_buf, 1);
        }
        moe_common::route_sigmoid_topk(rl_p, mw.router_bias, expert_ids, route_weights, E, K,
                                       cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, 1, s());
        if (overlap_ready) {
            common::f32_to_half(lat_p, expert_lat_h, L, s());
            if (!full_gpu) {
                nemochonk_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(K) * sizeof(int),
                                                cudaMemcpyDeviceToHost, s()), "reading MTP routed IDs");
                if (use_cpu && pinned_cpu_x) {
                    nemochonk_check(cudaMemcpyAsync(pinned_cpu_x, expert_lat_h, size_t(L) * sizeof(__half),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP latent inputs");
                }
                nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording MTP shortcut route event");
            }
        }
    };

    float * last_h = mtp.x_buf + size_t(n - 1) * size_t(H);
    const bool mtp_shortcut = (mw.ffn_pre_exp_norm != nullptr);
    if (mtp_shortcut) {
        common::rmsnorm(last_h, mw.ffn_pre_exp_norm, shortcut_buf, sc_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
        route_and_stage(shortcut_buf, sc_h ? input_half : nullptr);
    }

    // 3. DSA NoPE Sparse MQA (KV written for all n rows; attention computed only for row n - 1) + residual add
    const Mat & m_in = mw.dsa_fused.p ? mw.dsa_fused : mw.wk;
    const bool attn_h = mat_wants_half(m_in, n);
    common::rmsnorm(mtp.x_buf, mw.attn_norm, x_buf, attn_h ? input_half : nullptr, H, cfg.rms_eps, s(), n);
    run_dsa_layer(mw, kv_pos, n, attn_h ? input_half : nullptr, /*kv_only=*/false, /*last_row_only=*/true);
    common::add(last_h, y_buf, H, s());

    // 4. Shared expert + Routed experts + residual add on row n - 1 only
    if (!mtp_shortcut) {
        const bool ffn_h = sc_h || (cfg.n_expert_shared > 0 && mat_wants_half(mw.shared_up, 1));
        common::rmsnorm(last_h, mw.ffn_norm, x_buf, ffn_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
        route_and_stage(x_buf, ffn_h ? input_half : nullptr);
        if (cfg.n_expert_shared > 0) {
            run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, ffn_h ? input_half : nullptr);
        }
    } else if (cfg.n_expert_shared > 0) {
        const bool sh_h = mat_wants_half(mw.shared_up, 1);
        common::rmsnorm(last_h, mw.ffn_norm, x_buf, sh_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
        run_2mat_ffn(mw.shared_up, mw.shared_down, shared_buf, 1, sh_h ? input_half : nullptr);
    }
    run_moe_routed_experts(mw, lat_p, 1, /*is_prefill=*/false, /*save_verify=*/false, overlap_ready, full_gpu);
    if (cfg.n_expert_shared > 0) {
        common::add(shared_buf, routed_out_buf, H, s());
        common::add(last_h, shared_buf, H, s());
    } else {
        common::add(last_h, routed_out_buf, H, s());
    }

    if (h_out) {
        nemochonk_check(cudaMemcpyAsync(h_out, last_h, size_t(H) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, s()), "saving MTP hidden state");
    }
    if (compute_logits) {
        const bool head_h = mat_wants_half(head, 1);
        common::rmsnorm(last_h, mtp.final_norm, x_buf, head_h ? input_half : nullptr, H, cfg.rms_eps, s(), 1);
        project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
    }
}

void NemoChonkCuda::mtp_draft_tokens(int count, std::vector<uint32_t> & out, bool client) {
    out.clear();
    if (!mtp_enabled || count <= 0) return;
    if (mtp_live_ok && position <= capacity) mtp_pending_count = 0;
    const bool use_sampling = client && samp.temperature > 0.0f;
    const bool use_gpu_gumbel = use_sampling && full_vocab_draw(samp, cfg.vocab);

    if (hi == cfg.n_layer && mtp.loaded) {
        const HostTierCpuExec::ScopedCallerPin caller_pin(cpu_exec.get());
        auto build_recent = [&](const std::vector<uint32_t> & extra) {
            std::vector<uint32_t> recent;
            if (continuation_phase == 2 && !cont_recent.empty()) {
                recent = cont_recent;
                recent.insert(recent.end(), generated.begin(), generated.end());
            } else {
                recent = generated;
            }
            recent.insert(recent.end(), extra.begin(), extra.end());
            if (recent.size() > size_t(kPresenceLastN)) {
                recent.erase(recent.begin(), recent.end() - ptrdiff_t(kPresenceLastN));
            }
            return recent;
        };
        auto pick_draft = [&](uint32_t tok_pos, const std::vector<uint32_t> & drafted,
                              bool want_prob, float & out_prob) -> uint32_t {
            out_prob = 1.0f;
            const bool do_prob = want_prob && mtp.d_draft_prob && mtp.h_draft_prob;
            if (!use_sampling) {
                if (do_prob) {
                    nemochonk_cuda::argmax_top1_prob(scores, cfg.vocab, next_token, mtp.d_draft_prob, s());
                    nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, sizeof(int),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP argmax draft");
                    nemochonk_check(cudaMemcpyAsync(mtp.h_draft_prob, mtp.d_draft_prob, sizeof(float),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP draft prob");
                    synchronize();
                    out_prob = *mtp.h_draft_prob;
                } else {
                    common::argmax_finite_rows(scores, cfg.vocab, 1, next_token, s());
                    nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, sizeof(int),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP argmax draft");
                    synchronize();
                }
                return (pinned_next_tokens[0] >= 0 && pinned_next_tokens[0] < cfg.vocab) ? uint32_t(pinned_next_tokens[0]) : 0u;
            }
            if (use_gpu_gumbel) {
                if (!gumbel_sampler) gumbel_sampler = std::make_unique<GumbelGpuSampler>();
                const auto recent = build_recent(drafted);
                gumbel_sampler->sample_rows(scores, cfg.vocab, 1, samp, &tok_pos, recent, nullptr, next_token, s());
                if (do_prob) {
                    nemochonk_cuda::token_softmax_prob(scores, cfg.vocab, next_token,
                                                       1.0f / samp.temperature, mtp.d_draft_prob, s());
                    nemochonk_check(cudaMemcpyAsync(mtp.h_draft_prob, mtp.d_draft_prob, sizeof(float),
                                                    cudaMemcpyDeviceToHost, s()), "reading MTP sampled prob");
                }
                nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, sizeof(int),
                                                cudaMemcpyDeviceToHost, s()), "reading MTP gumbel draft");
                synchronize();
                if (do_prob) out_prob = *mtp.h_draft_prob;
                return (pinned_next_tokens[0] >= 0 && pinned_next_tokens[0] < cfg.vocab) ? uint32_t(pinned_next_tokens[0]) : 0u;
            }
            host_logits.resize(size_t(cfg.vocab));
            nemochonk_check(cudaMemcpyAsync(host_logits.data(), scores, size_t(cfg.vocab) * sizeof(float),
                                            cudaMemcpyDeviceToHost, s()), "reading MTP host logits");
            synchronize();
            if (!mask_nonfinite_logits(host_logits.data(), cfg.vocab)) {
                out_prob = 0.0f;
                return 0u;
            }
            const auto recent = build_recent(drafted);
            const uint32_t tok = sample_reference(host_logits.data(), cfg.vocab, samp, recent, gumbel_key(samp.seed, tok_pos));
            if (want_prob) {
                out_prob = 0.0f;
                if (samp.temperature > 0.0f) {
                    const double inv_t = 1.0 / double(samp.temperature);
                    const bool inf_t = std::isinf(inv_t);
                    float m = -INFINITY;
                    for (float v : host_logits) if (std::isfinite(v)) m = std::max(m, v);
                    if (std::isfinite(m)) {
                        double denom = 0.0;
                        for (float v : host_logits) {
                            if (!std::isfinite(v)) continue;
                            denom += (v >= m) ? 1.0 : (inf_t ? 0.0 : std::exp((double(v) - double(m)) * inv_t));
                        }
                        if (denom > 0.0 && tok < uint32_t(cfg.vocab) && std::isfinite(host_logits[tok])) {
                            const float tv = host_logits[tok];
                            const double num = (tv >= m) ? 1.0 : (inf_t ? 0.0 : std::exp((double(tv) - double(m)) * inv_t));
                            out_prob = float(num / denom);
                        }
                    }
                }
            }
            return tok;
        };

        std::vector<uint32_t> drafted;
        drafted.reserve(size_t(count));
        // Step d = 0: batched catch-up over committed trunk hidden states + pending_token -> draft[0]
        const int batch_n = int(mtp.pending_toks.size());
        if (batch_n <= 0) {
            // Fallback if pending_toks wasn't populated (e.g., after single-token decode)
            nemochonk_check(cudaMemcpyAsync(mtp.h_in, mtp.h_prev_last, size_t(cfg.hidden) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, s()), "staging fallback MTP h_in");
            mtp.pending_toks = {pending_token};
        }
        const int bn = int(mtp.pending_toks.size());
        if (mtp.kv_pos + bn <= int(capacity)) {
            ensure_kv_mapped(std::min<int>(int(capacity), mtp.kv_pos + bn + std::max(0, count - 1)));
            run_mtp_layer(mtp.h_in, mtp.pending_toks.data(), mtp.kv_pos, bn, /*is_prefill=*/false,
                          mtp.h_cur, /*compute_logits=*/true);
            mtp.kv_pos += bn;
            mtp.pending_toks.clear();
            const bool adaptive_tau = !spec_draft_explicit;
            const bool nvme_spill = cluster_nvme_spill;
            float prob = 1.0f;
            const uint32_t d0 = pick_draft(position + 1u, {}, adaptive_tau && (nvme_spill || count > 1), prob);
            if (!adaptive_tau || !nvme_spill || prob >= nemochonk_mtp_draft_tau(0, true)) {
                drafted.push_back(d0);
                // Steps d = 1 .. count - 1: autoregressive MTP rollout (speculative KV positions overwritten next step)
                for (int d = 1; d < count; ++d) {
                    if (adaptive_tau && prob < nemochonk_mtp_draft_tau(d, nvme_spill)) break;
                    const uint32_t prev_tok = drafted.back();
                    if (!ignore_eos && prev_tok == eos()) break;
                    const int tmp_kv = mtp.kv_pos + (d - 1);
                    if (tmp_kv >= int(capacity)) break;
                    run_mtp_layer(mtp.h_cur, &prev_tok, tmp_kv, 1, /*is_prefill=*/false,
                                  mtp.h_cur, /*compute_logits=*/true);
                    drafted.push_back(pick_draft(position + 1u + uint32_t(d), drafted, adaptive_tau && (d + 1 < count), prob));
                }
            }
        }
        if (cpu_exec) cpu_exec->park();

        out = std::move(drafted);
    }

    if (tp) {
        if (hi < cfg.n_layer) flush_deferred_async_promotes(/*committed_only=*/false, /*max_promotes=*/1);
        const int last = tp->world() - 1;
        std::array<int, kNemoChonkVerifyMax> mine;
        mine.fill(-1);
        if (hi == cfg.n_layer) {
            for (size_t d = 0; d < out.size() && d < mine.size(); ++d) mine[d] = int(out[d]);
        }
        std::vector<int> all(size_t(tp->world()) * size_t(kNemoChonkVerifyMax), -1);
        tp->ctl_all_gather(mine.data(), all.data(), sizeof(mine));
        if (hi < cfg.n_layer) {
            const int * src = all.data() + size_t(last) * size_t(kNemoChonkVerifyMax);
            out.clear();
            out.reserve(size_t(count));
            for (int d = 0; d < count && d < kNemoChonkVerifyMax; ++d) {
                if (src[d] < 0) break;
                out.push_back(uint32_t(src[d]));
            }
        }
        if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank during MTP draft");
    }
    if (!ignore_eos) {
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == eos()) {
                out.resize(i);
                break;
            }
        }
    }
}

void NemoChonkCuda::run_trunk(const uint32_t * ids, int pos, int n, bool is_prefill, bool save_verify, float * capture) {
    const int H = cfg.hidden, S = cfg.hc_mult;
    if (is_prefill || pos == 0) pending_async_promotes.clear();
    if (pos == 0) reset_recurrent_state();

    if (lo == 0) {
        embedding.gather_f32(ids, size_t(n), pinned_embed);
        if (is_prefill && !active_images.empty()) {
            overlay_prompt_images(active_images, pos, n, pinned_embed);
        }
        nemochonk_check(cudaMemcpyAsync(x_buf, pinned_embed, size_t(n) * size_t(H) * sizeof(float),
                                        cudaMemcpyHostToDevice, s()), "uploading token embeddings");
        nemochonk_cuda::hc_init_streams(x_buf, streams_buf, S, H, n, s());
    } else {
        const auto t_wait0 = std::chrono::steady_clock::now();
        if (!is_prefill) flush_deferred_async_promotes();
        relay_streams(/*send=*/false, n);
        // Block (0% CPU) until upstream peer relay completes so idle local ranks never spin-steal
        // physical CPU cores from the active rank's HostTierCpuExec worker pool (decode, incremental, or async prefill).
        if (cpu_exec || n <= kNemoChonkCpuSmallMax) {
            synchronize_blocking("waiting for incoming peer relay");
            if (!is_prefill) {
                const double dt_us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t_wait0).count();
                if (dt_us > 10.0) {
                    last_relay_wait_us = last_relay_wait_us > 0.0
                                             ? (0.75 * last_relay_wait_us + 0.25 * dt_us)
                                             : dt_us;
                }
            }
        }
    }

    {
        // Only pin the main thread to pin_cpus_[0] when synchronous CPU-lane runs on it (avoid colliding with async_thread_ on n > 16).
        const HostTierCpuExec::ScopedCallerPin caller_pin(n <= kNemoChonkCpuSmallMax ? cpu_exec.get() : nullptr);
        for (int blk = lo; blk < hi; ++blk) {
            const auto & w = local[size_t(blk - lo)];
            if (w.has_moe) {
                run_block_moe(w, pos, n, is_prefill, save_verify);
            } else {
                run_mixer(w, pos, n, save_verify);
                if (w.has_dense_ffn) {
                    const bool ffn_h = mat_wants_half(w.ffn_up, n);
                    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                                    ffn_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
                    run_2mat_ffn(w.ffn_up, w.ffn_down, y_buf, n, ffn_h ? input_half : nullptr);
                    nemochonk_cuda::hc_write_inplace(streams_buf, y_buf, w.hc_ffn_mix, w.hc_ffn_write, H, n, s());
                }
            }
            if (capture && blk + 1 < cfg.n_layer) {
                nemochonk_check(cudaMemcpyAsync(capture + size_t(blk) * size_t(H),
                                                streams_buf + size_t(n - 1) * size_t(S * H),
                                                size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                                "capturing layer state");
            }
        }
    }
    if (cpu_exec) cpu_exec->park();

    if (hi < cfg.n_layer) {
        relay_streams(/*send=*/true, n);
        if (!is_prefill) flush_deferred_async_promotes(/*committed_only=*/save_verify);
    } else if (!tp && !is_prefill && !save_verify) {
        flush_deferred_async_promotes(/*committed_only=*/false);
    }
}

void NemoChonkCuda::relay_streams(bool send, int n) {
    if (!tp) return;
    const int peer = tp->rank() + (send ? 1 : -1);
    const size_t bytes = size_t(n) * size_t(cfg.hc_mult) * size_t(cfg.hidden) * sizeof(float);
    tp->group_begin();
    if (send) tp->send(streams_buf, bytes, peer, s());
    else tp->recv(streams_buf, bytes, peer, s());
    tp->group_end();
}

void NemoChonkCuda::sample_tokens(int n, uint32_t first_pos, const uint32_t * verify_ids, uint32_t * out,
                                  bool need_logits_on_rank0, bool client, bool is_prefill) {
    const bool use_sampling = client && samp.temperature > 0.0f;
    const bool use_gpu_gumbel = use_sampling && full_vocab_draw(samp, cfg.vocab);
    const bool gpu_sampled = !use_sampling || use_gpu_gumbel;

    if (hi == cfg.n_layer) {
        auto build_recent = [&]() {
            std::vector<uint32_t> recent;
            if (continuation_phase == 2 && !cont_recent.empty()) {
                recent = cont_recent;
                recent.insert(recent.end(), generated.begin(), generated.end());
            } else {
                recent = generated;
            }
            if (recent.size() > size_t(kPresenceLastN)) {
                recent.erase(recent.begin(), recent.end() - ptrdiff_t(kPresenceLastN));
            }
            return recent;
        };
        if (!use_sampling) {
            common::argmax_finite_rows(scores, cfg.vocab, n, next_token, s());
        } else if (use_gpu_gumbel) {
            if (!gumbel_sampler) gumbel_sampler = std::make_unique<GumbelGpuSampler>();
            std::vector<uint32_t> pos_vec(static_cast<size_t>(n));
            for (int t = 0; t < n; ++t) pos_vec[size_t(t)] = first_pos + uint32_t(t);
            const auto recent = build_recent();
            gumbel_sampler->sample_rows(scores, cfg.vocab, n, samp, pos_vec.data(), recent, verify_ids, next_token, s());
        } else {
            host_logits.resize(size_t(n) * size_t(cfg.vocab));
            nemochonk_check(cudaMemcpyAsync(host_logits.data(), scores, host_logits.size() * sizeof(float),
                                            cudaMemcpyDeviceToHost, s()), "reading logits for sampling");
            synchronize();
            auto recent = build_recent();
            recent.reserve(recent.size() + size_t(n));
            for (int t = 0; t < n; ++t) {
                if (t > 0 && verify_ids) recent.push_back(verify_ids[t]);
                float * row = host_logits.data() + size_t(t) * size_t(cfg.vocab);
                pinned_next_tokens[t] = mask_nonfinite_logits(row, cfg.vocab)
                    ? int(sample_reference(row, cfg.vocab, samp, recent, gumbel_key(samp.seed, first_pos + uint32_t(t))))
                    : -1;
            }
        }
    }

    if (tp) {
        const auto t_wait0 = std::chrono::steady_clock::now();
        const int last = tp->world() - 1;
        const bool send_logits = (n == 1 && (need_logits_on_rank0 || full_logits_));
        if (send_logits) {
            const size_t bytes = size_t(cfg.vocab) * sizeof(float);
            if (tp->rank() == last) tp->send(scores, bytes, 0, s());
            if (tp->rank() == 0) tp->recv(scores, bytes, last, s());
        }
        if (hi == cfg.n_layer && gpu_sampled) {
            nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, size_t(n) * sizeof(int),
                                            cudaMemcpyDeviceToHost, s()), "reading sampled next tokens");
            synchronize();
        } else if (hi == cfg.n_layer && send_logits) {
            synchronize();
        }
        std::vector<int> mine(size_t(n), -1);
        if (hi == cfg.n_layer) {
            for (int t = 0; t < n; ++t) mine[size_t(t)] = pinned_next_tokens[t];
        }
        std::vector<int> all(size_t(tp->world()) * size_t(n), -1);
        tp->ctl_all_gather(mine.data(), all.data(), size_t(n) * sizeof(int));
        if (hi < cfg.n_layer) {
            if (send_logits && tp->rank() == 0) synchronize_blocking("waiting for peer logits");
            if (!is_prefill) {
                const double dt_us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t_wait0).count();
                if (dt_us > 10.0) {
                    last_relay_wait_us = last_relay_wait_us > 0.0
                                             ? (0.75 * last_relay_wait_us + 0.25 * dt_us)
                                             : dt_us;
                }
            }
            const int * src = all.data() + size_t(last) * size_t(n);
            for (int t = 0; t < n; ++t) pinned_next_tokens[t] = src[t];
        }
    } else if (gpu_sampled) {
        nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, size_t(n) * sizeof(int),
                                        cudaMemcpyDeviceToHost, s()), "reading next tokens");
        synchronize();
    }
    if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    for (int t = 0; t < n; ++t) {
        if (pinned_next_tokens[t] < 0 || pinned_next_tokens[t] >= cfg.vocab)
            throw std::runtime_error("nemochonk: non-finite logits at position " + std::to_string(first_pos + uint32_t(t)));
        out[t] = uint32_t(pinned_next_tokens[t]);
    }
}

uint32_t NemoChonkCuda::forward(const uint32_t * ids, int pos, int n, bool sample, float * capture,
                                bool is_prefill, bool need_logits_on_rank0, bool client, bool ingest_mtp) {
    require_usable();
    if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    valid = false;
    try {
        ensure_kv_mapped(pos + n);
        run_trunk(ids, pos, n, is_prefill, /*save_verify=*/false, capture);
        uint32_t next = 0;
        if (hi == cfg.n_layer) {
            const int H = cfg.hidden, S = cfg.hc_mult;
            if (mtp.loaded && ingest_mtp) {
                nemochonk_cuda::hc_read_rmsnorm(streams_buf, hc_head_read, nullptr, nullptr, nullptr,
                                                H, cfg.rms_eps, n, s(), mtp.h_trunk_buf);
            }
            if (sample || capture) {
                const float * last_stream = streams_buf + size_t(n - 1) * size_t(S * H);
                const bool head_h = sample && mat_wants_half(head, 1);
                nemochonk_cuda::hc_read_rmsnorm(last_stream, hc_head_read, output_norm, x_buf,
                                                head_h ? input_half : nullptr, H, cfg.rms_eps, 1, s(),
                                                (mtp.loaded && !is_prefill) ? mtp.h_prev_last : nullptr);
                if (capture) {
                    nemochonk_check(cudaMemcpyAsync(capture + size_t(cfg.n_layer - 1) * size_t(H), x_buf,
                                                    size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                                    "capturing final norm");
                }
                if (sample) project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
            }
            if (mtp.loaded && ingest_mtp) {
                mtp_ingest_prefill(ids, pos, n);
            }
        }
        if (sample) sample_tokens(1, uint32_t(pos + n), nullptr, &next, need_logits_on_rank0, client, is_prefill);
        else synchronize();
        if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
        position = uint32_t(pos + n);
        valid = true;
        return next;
    } catch (...) {
        fail();
        throw;
    }
}

void NemoChonkCuda::forward_verify(const uint32_t * ids, int pos, int n, uint32_t * next_out, bool client) {
    require_usable();
    if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    valid = false;
    try {
        ensure_kv_mapped(pos + n);
        ensure_verify_snapshots();
        verify_pending.active = true;
        verify_pending.pos = uint32_t(pos);
        verify_pending.n = n;
        verify_pending.moe_routes.assign(size_t(n_local_moe), {});

        run_trunk(ids, pos, n, /*is_prefill=*/false, /*save_verify=*/true, nullptr);

        if (hi == cfg.n_layer) {
            const int H = cfg.hidden;
            const bool head_h = mat_wants_half(head, n);
            nemochonk_cuda::hc_read_rmsnorm(streams_buf, hc_head_read, output_norm, x_buf,
                                            head_h ? input_half : nullptr, H, cfg.rms_eps, n, s(),
                                            mtp.loaded ? mtp.h_trunk_buf : nullptr);
            project_head_rows(x_buf, head_h ? input_half : nullptr, scores, n);
        }
        sample_tokens(n, uint32_t(pos + 1), ids, next_out, /*need_logits_on_rank0=*/false, client);
        position = uint32_t(pos + n);
        valid = true;
    } catch (...) {
        fail();
        throw;
    }
}

void NemoChonkCuda::commit_verify(int k) {
    require_usable();
    if (!verify_pending.active)
        throw std::logic_error("nemochonk: commit() called without an active verify()");
    if (k < 0 || k > verify_pending.n)
        throw std::invalid_argument("nemochonk: commit(k) out of range [0, n]");

    try {
        const int n = verify_pending.n;
        if (bank) {
            for (int mi = 0; mi < n_local_moe; ++mi) {
                const auto & routes = verify_pending.moe_routes[size_t(mi)];
                if (routes.empty()) continue;
                bank->commit_verify_heat(mi, routes.data(), size_t(k) * size_t(cfg.n_expert_used), k);
            }
        }
        if (!pending_async_promotes.empty()) {
            // Resolve speculative promotions against committed tokens so rejected draft experts are dropped
            // and accepted experts receive normal LRU insertion recency when flushed.
            const size_t committed_asgs = size_t(k) * size_t(cfg.n_expert_used);
            std::vector<PendingAsyncPromote> kept;
            kept.reserve(pending_async_promotes.size());
            for (auto c : pending_async_promotes) {
                if (!c.defer_heat) {
                    kept.push_back(c);
                    continue;
                }
                if (k <= 0 || c.moe_idx < 0 || size_t(c.moe_idx) >= verify_pending.moe_routes.size()) continue;
                const auto & routes = verify_pending.moe_routes[size_t(c.moe_idx)];
                const size_t lim = std::min(routes.size(), committed_asgs);
                if (std::find(routes.begin(), routes.begin() + ptrdiff_t(lim), c.expert_id) !=
                    routes.begin() + ptrdiff_t(lim)) {
                    c.defer_heat = false;
                    c.committed_row0 = true;
                    kept.push_back(c);
                }
            }
            pending_async_promotes = std::move(kept);
        }
        if (!tp) flush_deferred_async_promotes();

        // If k < n, restore pre-verify GDP recurrent/conv state and replay exact first k tokens
        // (with gdp_out == nullptr to skip gate/norm/readout). DSA KV entries >= pos + k are overwritten later.
        if (k < n && !gdp_states.empty()) {
            const size_t conv_b = size_t(cfg.gdp_conv_channels()) * size_t(cfg.gdp_conv_k - 1) * sizeof(float);
            const size_t s_b = size_t(cfg.gdp_n_head) * size_t(cfg.gdp_dk) * size_t(cfg.gdp_dv) * sizeof(float);
            for (int blk = lo; blk < hi; ++blk) {
                const auto & w = local[size_t(blk - lo)];
                if (!w.is_gdp) continue;
                auto & gs = gdp_states[size_t(w.gdp_idx)];
                nemochonk_check(cudaMemcpyAsync(gs.conv, gs.snap_conv, conv_b, cudaMemcpyDeviceToDevice, s()),
                                "restoring GDP conv state");
                nemochonk_check(cudaMemcpyAsync(gs.s, gs.snap_s, s_b, cudaMemcpyDeviceToDevice, s()),
                                "restoring GDP recurrent state");
                if (k > 0) {
                    nemochonk_cuda::gdp_conv1d_silu(gs.ver_q_raw, gs.ver_k_raw, gs.ver_v_raw, w.conv_w, gs.conv,
                                                    gdp_q_act, gdp_k_act, gdp_v_act,
                                                    cfg.gdp_n_head, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_r,
                                                    cfg.gdp_conv_k, k, s());
                    nemochonk_cuda::gdp_recurrence_mamba2(gdp_q_act, gdp_k_act, gdp_v_act, nullptr, gs.ver_alpha,
                                                          gs.ver_beta, w.ssm_a, w.dt_bias, nullptr, gs.s, nullptr,
                                                          cfg.gdp_n_head, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_r,
                                                          cfg.gdp_decay_min, cfg.rms_eps, k, s());
                }
            }
            synchronize();
        }

        position = verify_pending.pos + uint32_t(k);
        verify_pending = VerifyPending{};
    } catch (...) {
        fail();
        throw;
    }
}

}  // namespace tqllm
