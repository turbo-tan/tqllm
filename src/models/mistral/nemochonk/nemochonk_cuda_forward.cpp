#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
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
    if (n <= w.fmt->max_matvec_cols() && need <= input_half_elems) {
        const __half * xh = input_h;
        if (!xh) {
            common::f32_to_half(input_f32, input_half, int(need), s());
            xh = input_half;
        }
        w.fmt->matvec_f32(w, xh, output, n, s());
        return;
    }

    // Native BF16 / F16 cuBLAS GEMM without dequant_half scratch (saves 1.6 GiB on output.weight & speeds up prefill).
    if (w.type == GGML_BF16 && need <= input_bf16_elems) {
        nemochonk_cuda::f32_to_bf16(input_f32, input_bf16, int(need), s());
        st = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                          &one, w.p, CUDA_R_16BF, w.cols, input_bf16, CUDA_R_16BF, w.cols,
                          &zero, output, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: BF16 cublasGemmEx failed with status " + std::to_string(st));
        return;
    }
    if (w.type == GGML_F16 && need <= input_half_elems) {
        const __half * xh = input_h;
        if (!xh) {
            common::f32_to_half(input_f32, input_half, int(need), s());
            xh = input_half;
        }
        st = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, n, w.cols,
                          &one, w.p, CUDA_R_16F, w.cols, xh, CUDA_R_16F, w.cols,
                          &zero, output, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: F16 cublasGemmEx failed with status " + std::to_string(st));
        return;
    }

    if (w.cols % 64 == 0 && w.fmt->has_gemm() && n <= w.fmt->fused_gemm_cols() && need <= input_half_elems) {
        const __half * xh = input_h;
        if (!xh) {
            common::f32_to_half(input_f32, input_half, int(need), s());
            xh = input_half;
        }
        if (w.fmt->gemm_f32(w, xh, output, n, s())) return;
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
    // Quantized LM head (not BF16/F16/F32) is intentionally excluded from dequant_half: chunk by max_matvec_cols().
    if (head.fmt && head.type != GGML_BF16 && head.type != GGML_F16 &&
        n > head.fmt->max_matvec_cols() && !head.fmt->has_gemm()) {
        const int step = std::max(1, head.fmt->max_matvec_cols());
        for (int d = 0; d < n; d += step) {
            const int nd = std::min(step, n - d);
            project(head, x_in + size_t(d) * size_t(cfg.hidden), nullptr, out + size_t(d) * size_t(cfg.vocab), nd);
        }
        return;
    }
    project(head, x_in, x_h, out, n);
}

void NemoChonkCuda::run_gdp_layer(const NemoChonkLayer & w, int /*pos*/, int n, const __half * x_h, bool save_verify) {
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
        project(w.wq, x_buf, x_h, gdp_q_raw, n);
        project(w.wk, x_buf, x_h, gdp_k_raw, n);
        project(w.wv, x_buf, x_h, gdp_v_raw, n);
        project(w.wg, x_buf, x_h, gdp_gate, n);
        project(w.w_alpha, x_buf, x_h, gdp_alpha, n);
        project(w.w_beta, x_buf, x_h, gdp_beta, n);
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

void NemoChonkCuda::run_dsa_layer(const NemoChonkLayer & w, int pos, int n, const __half * x_h) {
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
        project(w.wq, x_buf, x_h, dsa_q, n);
        project(w.wk, x_buf, x_h, dsa_k, n);
        project(w.wv, x_buf, x_h, dsa_v, n);
        project(w.idx_wk, x_buf, x_h, dsa_ik_raw, n);
    }

    nemochonk_cuda::layernorm_f32(ik_raw_p, w.idx_k_norm_w, w.idx_k_norm_b, dsa_ik, nullptr,
                                  id, cfg.idx_norm_eps, n, s());
    nemochonk_cuda::dsa_kv_write(k_p, v_p, dsa_ik, ac.k, ac.v, ac.ik,
                                 hd, id, pos, n, s());

    const int seq_len = pos + n;
    const float scale = 1.0f / std::sqrt(float(hd));
    if (seq_len <= cfg.idx_top_k) {
        nemochonk_cuda::dsa_dense_mqa(q_p, ac.k, ac.v, dsa_out, cfg.n_head, hd, pos, n, scale, s());
    } else {
        ensure_indexer_scores(n, seq_len);
        if (!w.dsa_fused.p) project(w.idx_proj, x_buf, x_h, dsa_iw, n);
        const bool q_half = mat_wants_half(w.idx_wqb, n);
        nemochonk_cuda::layernorm_f32(x_buf, w.idx_q_norm_w, w.idx_q_norm_b, dsa_x_ln,
                                      q_half ? input_half : nullptr, cfg.hidden, cfg.idx_norm_eps, n, s());
        project(w.idx_wqb, dsa_x_ln, q_half ? input_half : nullptr, dsa_iq, n);
        nemochonk_cuda::dsa_indexer_topk(dsa_iq, iw_p, ac.ik, dsa_idx_scores, dsa_topk_ids,
                                         ih, id, pos, n, cfg.idx_top_k, s());
        nemochonk_cuda::dsa_sparse_mqa(q_p, ac.k, ac.v, dsa_topk_ids, dsa_out,
                                       cfg.n_head, hd, pos, n, cfg.idx_top_k, scale, s());
    }
    project(w.wo, dsa_out, nullptr, y_buf, n);
}

void NemoChonkCuda::run_mixer(const NemoChonkLayer & w, int pos, int n, bool save_verify) {
    const Mat & m_in = w.is_gdp ? (w.gdp_fused.p ? w.gdp_fused : w.wq)
                                : (w.dsa_fused.p ? w.dsa_fused : w.wq);
    const bool attn_h = mat_wants_half(m_in, n);
    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_attn_read, w.attn_norm, x_buf,
                                    attn_h ? input_half : nullptr, cfg.hc_mult, cfg.hidden, cfg.rms_eps, n, s());
    if (w.is_gdp) run_gdp_layer(w, pos, n, attn_h ? input_half : nullptr, save_verify);
    else run_dsa_layer(w, pos, n, attn_h ? input_half : nullptr);
    nemochonk_cuda::hc_write_inplace(streams_buf, y_buf, w.hc_attn_mix, w.hc_attn_write,
                                     cfg.hc_mult, cfg.hidden, n, s());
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
                                              int n, int topk, int n_slots, __nv_bfloat16 * out_b) {
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;
    if (!u.fmt || !d.fmt || !moe_slot_counts || !moe_slot_groups || n_slots <= 0 || n <= 0) {
        project_2mat_experts(u, d, xh, slot_ids, n, topk, out_b);
        return;
    }
    tqllm_cuda::moe_group_slots(slot_ids, n * topk, n_slots, n, moe_slot_counts, moe_slot_groups, s());
    if (!u.fmt->expert_gemm(u, xh, expert_up_b, F, moe_slot_counts, moe_slot_groups,
                            n, n_slots, topk, /*per_expert_input=*/false, s())) {
        u.fmt->expert_matvec(u, xh, expert_up_b, F, slot_ids, n, topk, /*per_expert_input=*/false, s());
    }
    nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, n * topk * F, cfg.relu_clamp, s());
    if (!d.fmt->expert_gemm(d, expert_act_h, out_b, L, moe_slot_counts, moe_slot_groups,
                            n, n_slots, topk, /*per_expert_input=*/true, s())) {
        d.fmt->expert_matvec(d, expert_act_h, out_b, L, slot_ids, n, topk, /*per_expert_input=*/true, s());
    }
}

void NemoChonkCuda::project_2mat_experts_dedup(const Mat & u, const Mat & d, const __half * xh,
                                               const std::vector<int> & slot_ids, const std::vector<int> & asg_ids,
                                               int topk, int * h_gu, int * h_dn, int * h_slots, int * h_asg,
                                               __nv_bfloat16 * out_b) {
    const int ng = int(slot_ids.size());
    if (ng <= 0) return;
    const int F = cfg.ff_exp_default;
    const int L = cfg.moe_latent_dim;

    if (u.fmt && d.fmt && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup() &&
        dmap_gu && dmap_dn && h_gu && h_dn) {
        int n_groups = 0;
        for (int i = 0; i < ng; ++i) {
            const int slot = slot_ids[size_t(i)];
            const int dst_asg = asg_ids[size_t(i)];
            const int tok = dst_asg / topk;
            int g = -1;
            for (int j = 0; j < n_groups; ++j) {
                int * r = h_gu + size_t(j) * size_t(tqllm_cuda::kDedupStride);
                if (r[0] == slot && r[1] < tqllm_cuda::kDedupCols) { g = j; break; }
            }
            if (g < 0) {
                g = n_groups++;
                int * r_gu = h_gu + size_t(g) * size_t(tqllm_cuda::kDedupStride);
                int * r_dn = h_dn + size_t(g) * size_t(tqllm_cuda::kDedupStride);
                std::fill_n(r_gu, tqllm_cuda::kDedupStride, 0);
                std::fill_n(r_dn, tqllm_cuda::kDedupStride, 0);
                r_gu[0] = slot;
                r_dn[0] = slot;
            }
            int * r_gu = h_gu + size_t(g) * size_t(tqllm_cuda::kDedupStride);
            int * r_dn = h_dn + size_t(g) * size_t(tqllm_cuda::kDedupStride);
            const int c = r_gu[1]++;
            r_dn[1] = c + 1;
            r_gu[2 + c] = tok;
            r_gu[2 + tqllm_cuda::kDedupCols + c] = i;
            r_dn[2 + c] = i;
            r_dn[2 + tqllm_cuda::kDedupCols + c] = dst_asg;
        }
        const size_t map_bytes = size_t(n_groups) * size_t(tqllm_cuda::kDedupStride) * sizeof(int);
        nemochonk_check(cudaMemcpyAsync(dmap_gu, h_gu, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup gu map");
        nemochonk_check(cudaMemcpyAsync(dmap_dn, h_dn, map_bytes, cudaMemcpyHostToDevice, s()), "uploading dedup dn map");
        u.fmt->expert_matvec_dedup(u, xh, expert_up_b, F, dmap_gu, n_groups, s());
        nemochonk_cuda::clamped_relu_sqr_bf16_to_half(expert_up_b, expert_act_h, ng * F, cfg.relu_clamp, s());
        d.fmt->expert_matvec_dedup(d, expert_act_h, out_b, L, dmap_dn, n_groups, s());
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
    nemochonk_check(cudaMemcpyAsync(expert_ids, h_slots, size_t(ng) * sizeof(int), cudaMemcpyHostToDevice, s()),
                    "uploading fallback dedup slot IDs");
    nemochonk_check(cudaMemcpyAsync(decode_asg_ids, h_asg, size_t(ng) * sizeof(int), cudaMemcpyHostToDevice, s()),
                    "uploading fallback dedup asg IDs");
    for (int t = 0; t <= max_tok; ++t) {
        const int cnt = tok_cnt[size_t(t)];
        if (cnt <= 0) continue;
        const int off = tok_off[size_t(t)];
        project_2mat_experts(u, d, xh + size_t(t) * size_t(L), expert_ids + off, 1, cnt, expert_tmp_b);
        nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids + off, out_b, cnt, L, s());
    }
}

bool NemoChonkCuda::run_cpu_lane_misses(int mi, int n, const std::vector<int> & host_ids, bool save_verify) {
    const int K = cfg.n_expert_used, L = cfg.moe_latent_dim;
    const int total_asg = n * K;
    std::vector<int> raw_miss_ids;
    raw_miss_ids.reserve(size_t(total_asg));
    int n_vram_hit = 0;
    for (int a = 0; a < total_asg; ++a) {
        const int id = host_ids[size_t(a)];
        if (bank->resident(mi, id)) ++n_vram_hit;
        else raw_miss_ids.push_back(id);
    }
    if (raw_miss_ids.empty()) return false;

    std::vector<int> async_prom;
    const auto sync_prom = bank->plan_cpu_lane_promotions(
        mi, raw_miss_ids, n, /*defer_heat=*/save_verify, /*has_gpu_hits=*/n_vram_hit > 0,
        /*max_promote=*/std::min(2, n), /*require_in_tier=*/bank->host_tier() != nullptr, &async_prom);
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

    const size_t max_va = size_t(kNemoChonkVerifyMax) * size_t(K);
    const size_t dmap_half = max_va * size_t(tqllm_cuda::kDedupStride);
    auto run_gpu_subset = [&](const std::vector<int> & ids, const std::vector<int> & asgs, int slice_idx) {
        const auto slots = save_verify
            ? bank->prepare_verify(mi, ids, n, /*defer_heat=*/true)
            : bank->prepare(mi, ids);
        bank->wait_misses();
        int * h_slots = pinned_slots + size_t(slice_idx) * max_va;
        int * h_asg = pinned_asg + size_t(slice_idx) * max_va;
        if (n == 1) {
            const int ng = int(ids.size());
            std::copy_n(slots.data(), ng, h_slots);
            std::copy_n(asgs.data(), ng, h_asg);
            nemochonk_check(cudaMemcpyAsync(expert_ids, h_slots, size_t(ng) * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading GPU subset slot IDs");
            nemochonk_check(cudaMemcpyAsync(decode_asg_ids, h_asg, size_t(ng) * sizeof(int),
                                            cudaMemcpyHostToDevice, s()), "uploading GPU subset asg IDs");
            project_2mat_experts(bank->up(), bank->down(), expert_lat_h, expert_ids, 1, ng, expert_tmp_b);
            nemochonk_cuda::scatter_rows_bf16(expert_tmp_b, decode_asg_ids, expert_down_b, ng, L, s());
        } else {
            project_2mat_experts_dedup(bank->up(), bank->down(), expert_lat_h, slots, asgs, K,
                                       pinned_dmap_gu + size_t(slice_idx) * dmap_half,
                                       pinned_dmap_dn + size_t(slice_idx) * dmap_half,
                                       h_slots, h_asg, expert_down_b);
        }
    };

    // 1) Queue VRAM hits (+ any empty-slot fills) onto GPU stream FIRST (behind Mixer + Shared Expert)
    if (!gpu_ids.empty()) run_gpu_subset(gpu_ids, gpu_asg, 0);

    // 2) Pin & execute cold misses on CPU in parallel with GPU Mixer + Shared + VRAM Hits
    std::vector<int> fallback_ids, fallback_asg, cpu_out_asg;
    {
        HostExpertTier::CpuLaneFetch fetch;
        CpuLanePinGuard guard{bank.get(), &fetch, false};
        bank->begin_cpu_lane_fetch(mi, miss_ids, fetch);
        bank->finish_cpu_lane_fetch(fetch);
        guard.fetched = true;

        std::vector<HostTierCpuAssignment> cpu_asgs;
        cpu_asgs.reserve(miss_ids.size());
        for (size_t i = 0; i < miss_ids.size(); ++i) {
            const char * ptr = (i < fetch.ptrs.size()) ? fetch.ptrs[i] : nullptr;
            if (ptr) {
                cpu_asgs.push_back({miss_asg[i] / K, int(cpu_asgs.size()), miss_ids[i], ptr});
                cpu_out_asg.push_back(miss_asg[i]);
            } else {
                fallback_ids.push_back(miss_ids[i]);
                fallback_asg.push_back(miss_asg[i]);
            }
        }
        if (!cpu_asgs.empty()) {
            cpu_exec->start_async_f16(moe_cpu_desc[size_t(mi)],
                                      reinterpret_cast<const uint16_t *>(pinned_cpu_x), n,
                                      std::move(cpu_asgs), pinned_cpu_out);
            (void)cpu_exec->wait_async();
        }
    }  // releases host-tier pins safely before any fallback bank->prepare()

    if (!cpu_out_asg.empty()) {
        const int nc = int(cpu_out_asg.size());
        std::copy_n(cpu_out_asg.data(), nc, pinned_cpu_asg);
        nemochonk_check(cudaMemcpyAsync(cpu_out_dev_b, pinned_cpu_out,
                                        size_t(nc) * size_t(L) * sizeof(__nv_bfloat16),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU expert outputs");
        nemochonk_check(cudaMemcpyAsync(cpu_asg_dev_ids, pinned_cpu_asg, size_t(nc) * sizeof(int),
                                        cudaMemcpyHostToDevice, s()), "uploading CPU asg IDs");
        nemochonk_cuda::scatter_rows_bf16(cpu_out_dev_b, cpu_asg_dev_ids, expert_down_b, nc, L, s());
    }

    if (!fallback_ids.empty()) {
        int cap = bank->slots(mi);
        if (host_tier_enabled_in_bank && host_tier) cap = std::min(cap, std::max(K, host_tier->blocks()));
        size_t off = 0;
        bool first_fb = true;
        while (off < fallback_ids.size()) {
            if (!first_fb) synchronize();
            first_fb = false;
            std::vector<int> sub_ids, sub_asg, uniq;
            while (off < fallback_ids.size()) {
                const int id = fallback_ids[off];
                const bool seen = std::find(uniq.begin(), uniq.end(), id) != uniq.end();
                if (!seen && int(uniq.size()) >= cap) break;
                if (!seen) uniq.push_back(id);
                sub_ids.push_back(id);
                sub_asg.push_back(fallback_asg[off]);
                ++off;
            }
            run_gpu_subset(sub_ids, sub_asg, 1);
        }
    }

    if (!async_prom.empty() && bank->can_promote_async(mi)) {
        (void)bank->promote_async(mi, async_prom, save_verify);
    }
    return true;
}

// Unified Shortcut-MoE block (decode n == 1, verify n = 2..8, and chunked prefill n = 1..64).
void NemoChonkCuda::run_block_moe(const NemoChonkLayer & w, int pos, int n, bool is_prefill, bool save_verify) {
    const int H = cfg.hidden, S = cfg.hc_mult, L = cfg.moe_latent_dim, F = cfg.ff_exp_default;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const int mi = w.moe_idx;
    const bool unbanked = (w.float_experts[0].p != nullptr);
    const bool fast_overlap = !unbanked && !is_prefill && n <= kNemoChonkVerifyMax && bank != nullptr;
    const bool use_cpu = fast_overlap && cpu_lane_active(mi) && bank->bank_ready(mi);

    // 1. Pre-mixer shortcut readout + router + latent_down (MUST read streams_buf before mixer writes it!)
    const bool sc_h = w.moe_pre_fused.p ? mat_wants_half(w.moe_pre_fused, n)
                                        : (mat_wants_half(w.router, n) || mat_wants_half(w.latent_down, n));
    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_moe_read, w.ffn_pre_exp_norm, shortcut_buf,
                                    sc_h ? input_half : nullptr, S, H, cfg.rms_eps, n, s());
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
    nemochonk_cuda::router_topk(rl_p, w.router_bias, expert_ids, route_weights, E, K,
                                cfg.expert_weights_norm, cfg.routed_scale, cfg.router_bias_on_logits, n, s());

    if (fast_overlap) {
        // Overlap D2H of routed IDs (+ latent inputs for CPU lane) behind Mixer + Shared Expert!
        common::f32_to_half(lat_p, expert_lat_h, n * L, s());
        nemochonk_check(cudaMemcpyAsync(pinned_experts, expert_ids, size_t(n) * size_t(K) * sizeof(int),
                                        cudaMemcpyDeviceToHost, s()), "reading routed IDs");
        if (use_cpu && pinned_cpu_x) {
            nemochonk_check(cudaMemcpyAsync(pinned_cpu_x, expert_lat_h, size_t(n) * size_t(L) * sizeof(__half),
                                            cudaMemcpyDeviceToHost, s()), "reading latent inputs");
        }
        nemochonk_check(cudaEventRecord(route_ev.get(), s()), "recording shortcut route event");
    }

    // 2. Enqueue Mixer + residual write + Shared Expert on main GPU stream IMMEDIATELY
    run_mixer(w, pos, n, save_verify);
    if (cfg.n_expert_shared > 0) {
        const bool sh_h = mat_wants_half(w.shared_up, n);
        nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                        sh_h ? input_half : nullptr, S, H, cfg.rms_eps, n, s());
        run_2mat_ffn(w.shared_up, w.shared_down, shared_buf, n, sh_h ? input_half : nullptr);
    }

    // 3. Routed experts
    if (unbanked) {
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[0].p), lat_p, expert_up_f,
                                      F, L, expert_ids, n, K, false, s());
        nemochonk_cuda::clamped_relu_sqr_f32(expert_up_f, expert_act_f, nullptr, n * K * F, cfg.relu_clamp, s());
        moe_common::expert_matvec_f32(static_cast<const float *>(w.float_experts[1].p), expert_act_f, routed_lat_f,
                                      L, F, expert_ids, n, K, true, s());
        const bool lu_h = mat_wants_half(w.latent_up, n);
        nemochonk_cuda::moe_combine_rmsnorm_f32(routed_lat_f, route_weights, w.routed_norm, routed_norm_buf,
                                                lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
        project(w.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, n);
    } else {
        std::vector<int> host_ids;
        if (fast_overlap) {
            nemochonk_check(cudaEventSynchronize(route_ev.get()), "waiting for shortcut router");
            host_ids.assign(pinned_experts, pinned_experts + size_t(n) * size_t(K));
        } else {
            common::f32_to_half(lat_p, expert_lat_h, n * L, s());
            host_ids.resize(size_t(n) * size_t(K));
            nemochonk_check(cudaMemcpyAsync(host_ids.data(), expert_ids, host_ids.size() * sizeof(int),
                                            cudaMemcpyDeviceToHost, s()), "reading batch routed IDs");
            synchronize();
        }
        if (save_verify && size_t(mi) < verify_pending.moe_routes.size()) {
            verify_pending.moe_routes[size_t(mi)] = host_ids;
        }

        const bool handled = use_cpu && run_cpu_lane_misses(mi, n, host_ids, save_verify);
        if (!handled) {
            if (n == 1 && !save_verify) {
                // Single-token GPU hit/miss split overlap behind miss_stream H2D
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
                int wave_slots = bank_cap;
                if (host_tier_enabled_in_bank && host_tier && (!is_prefill || !host_tier_partial_ram)) {
                    wave_slots = std::min(wave_slots, std::max(K, host_tier->blocks()));
                }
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
                    const Mat u = bank->up(), d = bank->down();
                    const __half * wave_xh = expert_lat_h + size_t(first) * size_t(L);
                    __nv_bfloat16 * wave_out = expert_down_b + size_t(first) * size_t(K) * size_t(L);

                    if (count > kNemoChonkVerifyMax) {
                        int * wave_ids = expert_ids + first * K;
                        nemochonk_check(cudaMemcpyAsync(wave_ids, slots.data(), slots.size() * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()), "uploading wave slot IDs");
                        project_2mat_experts_gemm(u, d, wave_xh, wave_ids, count, K, bank_cap, wave_out);
                    } else if (count >= 2 && u.fmt && d.fmt && u.fmt->has_expert_dedup() && d.fmt->has_expert_dedup()) {
                        if (wi > 0) synchronize();
                        std::vector<int> wave_asg(size_t(count) * size_t(K));
                        for (size_t i = 0; i < wave_asg.size(); ++i) wave_asg[i] = int(i);
                        project_2mat_experts_dedup(u, d, wave_xh, slots, wave_asg, K,
                                                   pinned_dmap_gu, pinned_dmap_dn, pinned_slots, pinned_asg, wave_out);
                    } else {
                        int * wave_ids = expert_ids + first * K;
                        nemochonk_check(cudaMemcpyAsync(wave_ids, slots.data(), slots.size() * sizeof(int),
                                                        cudaMemcpyHostToDevice, s()), "uploading wave slot IDs");
                        project_2mat_experts(u, d, wave_xh, wave_ids, count, K, wave_out);
                    }
                }
            }
        }

        const bool lu_h = mat_wants_half(w.latent_up, n);
        nemochonk_cuda::moe_combine_rmsnorm_bf16(expert_down_b, route_weights, w.routed_norm, routed_norm_buf,
                                                 lu_h ? input_half : nullptr, K, L, cfg.rms_eps, n, s());
        project(w.latent_up, routed_norm_buf, lu_h ? input_half : nullptr, routed_out_buf, n);
    }

    // 4. shared + routed -> residual write
    float * ffn_total = routed_out_buf;
    if (cfg.n_expert_shared > 0) {
        common::add(shared_buf, routed_out_buf, n * H, s());
        ffn_total = shared_buf;
    }
    nemochonk_cuda::hc_write_inplace(streams_buf, ffn_total, w.hc_ffn_mix, w.hc_ffn_write, S, H, n, s());
}

void NemoChonkCuda::run_trunk(const uint32_t * ids, int pos, int n, bool is_prefill, bool save_verify, float * capture) {
    const int H = cfg.hidden, S = cfg.hc_mult;
    if (pos == 0) reset_recurrent_state();

    if (lo == 0) {
        embedding.gather_f32(ids, size_t(n), pinned_embed);
        nemochonk_check(cudaMemcpyAsync(x_buf, pinned_embed, size_t(n) * size_t(H) * sizeof(float),
                                        cudaMemcpyHostToDevice, s()), "uploading token embeddings");
        nemochonk_cuda::hc_init_streams(x_buf, streams_buf, S, H, n, s());
    } else {
        relay_streams(/*send=*/false, n);
        // Block (0% CPU) until upstream peer relay completes so idle local ranks never spin-steal
        // physical CPU cores from the active rank's HostTierCpuExec worker pool.
        if (n <= kNemoChonkVerifyMax) synchronize_blocking("waiting for incoming peer relay");
    }

    {
        const HostTierCpuExec::ScopedCallerPin caller_pin(cpu_exec.get());
        for (int blk = lo; blk < hi; ++blk) {
            const auto & w = local[size_t(blk - lo)];
            if (w.has_moe) {
                run_block_moe(w, pos, n, is_prefill, save_verify);
            } else {
                run_mixer(w, pos, n, save_verify);
                if (w.has_dense_ffn) {
                    const bool ffn_h = mat_wants_half(w.ffn_up, n);
                    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                                    ffn_h ? input_half : nullptr, S, H, cfg.rms_eps, n, s());
                    run_2mat_ffn(w.ffn_up, w.ffn_down, y_buf, n, ffn_h ? input_half : nullptr);
                    nemochonk_cuda::hc_write_inplace(streams_buf, y_buf, w.hc_ffn_mix, w.hc_ffn_write, S, H, n, s());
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

uint32_t NemoChonkCuda::pick_next_token(uint32_t token_pos, bool need_logits_on_rank0, bool client) {
    const bool use_sampling = client && samp.temperature > 0.0f;
    const bool use_gpu_gumbel = use_sampling && full_vocab_draw(samp, cfg.vocab);
    int next = -1;
    if (hi == cfg.n_layer) {
        if (!use_sampling) {
            common::argmax(scores, cfg.vocab, next_token, s());
        } else if (use_gpu_gumbel) {
            if (!gumbel_sampler) gumbel_sampler = std::make_unique<GumbelGpuSampler>();
            gumbel_sampler->sample_rows(scores, cfg.vocab, 1, samp, &token_pos, generated, nullptr, next_token, s());
        } else {
            host_logits.resize(size_t(cfg.vocab));
            nemochonk_check(cudaMemcpyAsync(host_logits.data(), scores, size_t(cfg.vocab) * sizeof(float),
                                            cudaMemcpyDeviceToHost, s()), "reading logits for sampling");
            synchronize();
            // On non-finite logits, broadcast -1 across split ranks so every rank fails in lockstep without deadlock.
            next = mask_nonfinite_logits(host_logits.data(), cfg.vocab)
                ? int(sample_reference(host_logits.data(), cfg.vocab, samp, generated, gumbel_key(samp.seed, token_pos)))
                : -1;
            if (tp) {
                nemochonk_check(cudaMemcpyAsync(next_token, &next, sizeof(int),
                                                cudaMemcpyHostToDevice, s()), "uploading sampled token");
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
        nemochonk_check(cudaMemcpyAsync(&next, next_token, sizeof(int), cudaMemcpyDeviceToHost, s()),
                        "reading broadcast next token");
        synchronize();
    } else if (!use_sampling || use_gpu_gumbel) {
        nemochonk_check(cudaMemcpyAsync(&next, next_token, sizeof(int), cudaMemcpyDeviceToHost, s()),
                        "reading next token");
        synchronize();
    }
    if (next < 0 || next >= cfg.vocab)
        throw std::runtime_error("nemochonk: non-finite logits at position " + std::to_string(token_pos));
    return uint32_t(next);
}

uint32_t NemoChonkCuda::forward(const uint32_t * ids, int pos, int n, bool sample, float * capture,
                                bool is_prefill, bool need_logits_on_rank0, bool client) {
    require_usable();
    if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    valid = false;
    try {
        run_trunk(ids, pos, n, is_prefill, /*save_verify=*/false, capture);
        uint32_t next = 0;
        if (hi == cfg.n_layer && (sample || capture)) {
            const int H = cfg.hidden, S = cfg.hc_mult;
            const float * last_stream = streams_buf + size_t(n - 1) * size_t(S * H);
            const bool head_h = sample && mat_wants_half(head, 1);
            nemochonk_cuda::hc_read_rmsnorm(last_stream, hc_head_read, output_norm, x_buf,
                                            head_h ? input_half : nullptr, S, H, cfg.rms_eps, 1, s());
            if (capture) {
                nemochonk_check(cudaMemcpyAsync(capture + size_t(cfg.n_layer - 1) * size_t(H), x_buf,
                                                size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                                "capturing final norm");
            }
            if (sample) project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
        }
        if (sample) next = pick_next_token(uint32_t(pos + n), need_logits_on_rank0, client);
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
        ensure_verify_snapshots();
        verify_pending.active = true;
        verify_pending.pos = uint32_t(pos);
        verify_pending.n = n;
        verify_pending.moe_routes.assign(size_t(n_local_moe), {});

        run_trunk(ids, pos, n, /*is_prefill=*/false, /*save_verify=*/true, nullptr);

        if (hi == cfg.n_layer) {
            const int H = cfg.hidden, S = cfg.hc_mult;
            const bool head_h = mat_wants_half(head, n);
            nemochonk_cuda::hc_read_rmsnorm(streams_buf, hc_head_read, output_norm, x_buf,
                                            head_h ? input_half : nullptr, S, H, cfg.rms_eps, n, s());
            project_head_rows(x_buf, head_h ? input_half : nullptr, scores, n);

            const bool use_sampling = client && samp.temperature > 0.0f;
            if (!use_sampling) {
                common::argmax_rows(scores, cfg.vocab, n, next_token, s());
            } else if (full_vocab_draw(samp, cfg.vocab)) {
                if (!gumbel_sampler) gumbel_sampler = std::make_unique<GumbelGpuSampler>();
                std::vector<uint32_t> pos_vec(static_cast<size_t>(n));
                for (int t = 0; t < n; ++t) pos_vec[size_t(t)] = uint32_t(pos + t + 1);
                gumbel_sampler->sample_rows(scores, cfg.vocab, n, samp, pos_vec.data(), generated, ids, next_token, s());
            } else {
                host_logits.resize(size_t(n) * size_t(cfg.vocab));
                nemochonk_check(cudaMemcpyAsync(host_logits.data(), scores, host_logits.size() * sizeof(float),
                                                cudaMemcpyDeviceToHost, s()), "reading verify logits");
                synchronize();
                std::vector<uint32_t> recent = generated;
                recent.reserve(generated.size() + size_t(n));
                for (int t = 0; t < n; ++t) {
                    if (t > 0) recent.push_back(ids[t]);
                    float * row = host_logits.data() + size_t(t) * size_t(cfg.vocab);
                    pinned_next_tokens[t] = mask_nonfinite_logits(row, cfg.vocab)
                        ? int(sample_reference(row, cfg.vocab, samp, recent,
                                               gumbel_key(samp.seed, uint32_t(pos + t + 1))))
                        : -1;
                }
                nemochonk_check(cudaMemcpyAsync(next_token, pinned_next_tokens, size_t(n) * sizeof(int),
                                                cudaMemcpyHostToDevice, s()), "uploading verify sampled tokens");
            }
        }

        if (tp) {
            const int last = tp->world() - 1;
            tp->broadcast(next_token, size_t(n) * sizeof(int), last, s());
        }
        nemochonk_check(cudaMemcpyAsync(pinned_next_tokens, next_token, size_t(n) * sizeof(int),
                                        cudaMemcpyDeviceToHost, s()), "reading verify next tokens");
        synchronize();
        if (tp && !tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
        for (int t = 0; t < n; ++t) {
            if (pinned_next_tokens[t] < 0 || pinned_next_tokens[t] >= cfg.vocab)
                throw std::runtime_error("nemochonk: non-finite verify logits");
            next_out[t] = uint32_t(pinned_next_tokens[t]);
        }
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
