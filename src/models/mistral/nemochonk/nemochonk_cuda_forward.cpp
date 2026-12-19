#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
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

bool NemoChonkCuda::mat_wants_half(const Mat & m, int n) const {
    return m.fmt && n <= m.fmt->max_matvec_cols() && size_t(n) * size_t(m.cols) <= input_half_elems;
}

void NemoChonkCuda::project(const Mat & w, const float * input_f32, const __half * input_h, float * output, int n,
                            bool allow_i8) {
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
    if (w.type == GGML_BF16 && input_bf16 && need <= input_half_elems) {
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

    if (w.cols % 64 == 0 && w.fmt->has_gemm()) {
        const int fuse_lim = std::max(1, w.fmt->fused_gemm_cols());
        if (n <= fuse_lim && need <= input_half_elems) {
            if (w.fmt->gemm_f32(w, ensure_half(), output, n, s())) return;
        } else if (!dequant_half || size_t(w.rows) * size_t(w.cols) > dequant_half_elems) {
            const int step = int(std::min<size_t>(
                size_t(fuse_lim),
                std::min<size_t>(input_half_elems / size_t(std::max(1, w.cols)),
                                 size_t(std::numeric_limits<int>::max() / std::max(1, w.cols)))));
            if (step > 0) {
                bool ok = true;
                for (int d = 0; d < n; d += step) {
                    const int nd = std::min(step, n - d);
                    const __half * xh = input_h
                                            ? (input_h + size_t(d) * size_t(w.cols))
                                            : (common::f32_to_half(input_f32 + size_t(d) * size_t(w.cols),
                                                                   input_half, nd * w.cols, s()),
                                               input_half);
                    if (!w.fmt->gemm_f32(w, xh, output + size_t(d) * size_t(w.rows), nd, s())) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return;
            }
        }
    }

    // Dense INT8 prefill GEMM (e.g. EXL3 via dequant_i8 on Ampere+/RTX 30-50): ~2x Tensor Core throughput and
    // half the weight scratch vs FP16 dequant_half. Small batches (16 < n < 64) stay on chunked matvec_f32, and
    // ClampedReluSqr down projections (allow_i8 == false) alias i8_gemm->w8() as 128-row FP16 slabs (0 extra VRAM).
    constexpr int kDenseI8MinN = 64;
    if (i8_gemm && w.fmt->has_dequant_i8() && (w.cols % 128) == 0 && (w.rows % 128) == 0 &&
        size_t(w.rows) * size_t(w.cols) <= i8_max_w && (!dequant_half || allow_i8)) {
        if (n < kDenseI8MinN && !dequant_half) {
            const int step = std::max(1, w.fmt->max_matvec_cols());
            for (int d = 0; d < n; d += step) {
                const int nd = std::min(step, n - d);
                const __half * xh = input_h
                                        ? (input_h + size_t(d) * size_t(w.cols))
                                        : (common::f32_to_half(input_f32 + size_t(d) * size_t(w.cols),
                                                               input_half, nd * w.cols, s()),
                                           input_half);
                w.fmt->matvec_f32(w, xh, output + size_t(d) * size_t(w.rows), nd, s());
            }
            return;
        }
        if (allow_i8 && n >= kDenseI8MinN && w.rows <= i8_max_rows) {
            if (w.fmt->dequant_i8(w, i8_gemm->w8(), i8_sw, s())) {
                const int step = int(std::min<size_t>(
                    size_t(chunk),
                    std::min<size_t>(input_half_elems / size_t(std::max(1, w.cols)),
                                     size_t(std::numeric_limits<int>::max() / std::max(1, w.cols)))));
                if (step <= 0) throw std::runtime_error("nemochonk: projection width exceeds input_half buffer");
                for (int d = 0; d < n; d += step) {
                    const int nd = std::min(step, n - d);
                    const __half * xh = input_h
                                            ? (input_h + size_t(d) * size_t(w.cols))
                                            : (common::f32_to_half(input_f32 + size_t(d) * size_t(w.cols),
                                                                   input_half, nd * w.cols, s()),
                                               input_half);
                    float * out_d = output + size_t(d) * size_t(w.rows);
                    i8_gemm->quant_x(xh, w.cols, nd, w.cols, s());
                    i8_gemm->gemm_prequant(w.rows, w.cols, nd, reinterpret_cast<int32_t *>(out_d), w.rows, s());
                    tqllm_cuda::int8_i32_to_f32_scaled(reinterpret_cast<const int32_t *>(out_d), out_d,
                                                       nd, w.rows, i8_sw, i8_gemm->sx(), s());
                }
                return;
            }
        }
        if (!allow_i8 && !dequant_half) {
            auto * dq_h = reinterpret_cast<__half *>(i8_gemm->w8());
            const size_t cap_h = i8_max_w / sizeof(__half);
            const int step = int(std::min<size_t>(input_half_elems / size_t(std::max(1, w.cols)),
                                                  size_t(std::numeric_limits<int>::max() / std::max(1, w.cols))));
            if (step <= 0) throw std::runtime_error("nemochonk: projection width exceeds input_half buffer");
            const int cap_rows = int((cap_h / size_t(w.cols)) & ~size_t(127));
            if (cap_rows >= 128) {
                for (int r0 = 0; r0 < w.rows; r0 += cap_rows) {
                    const int nr = std::min(cap_rows, w.rows - r0);
                    if (r0 == 0 && nr == w.rows) {
                        w.fmt->dequant_h(w, dq_h, s());
                    } else if (!w.fmt->dequant_rows_h(w, dq_h, r0, nr, s())) {
                        throw std::runtime_error("nemochonk: dequant_rows_h refused FP16 down slab");
                    }
                    for (int d = 0; d < n; d += step) {
                        const int nd = std::min(step, n - d);
                        const __half * xh = input_h
                                                ? (input_h + size_t(d) * size_t(w.cols))
                                                : (common::f32_to_half(input_f32 + size_t(d) * size_t(w.cols),
                                                                       input_half, nd * w.cols, s()),
                                                   input_half);
                        st = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, nr, nd, w.cols,
                                          &one, dq_h, CUDA_R_16F, w.cols, xh, CUDA_R_16F, w.cols,
                                          &zero, output + size_t(d) * size_t(w.rows) + r0, CUDA_R_32F, w.rows,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        if (st != CUBLAS_STATUS_SUCCESS)
                            throw std::runtime_error("nemochonk: FP16 slab cublasGemmEx failed with status " +
                                                     std::to_string(st));
                    }
                }
                return;
            }
        }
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
            if (w.gdp_vg_fused.p) {
                float * vg_dst = (n == 1 && w.gdp_qk_fused.p) ? (gdp_fused_out + qd + kd) : gdp_fused_out;
                project(w.gdp_vg_fused, x_buf, x_h, vg_dst, n);
                if (n == 1) {
                    v_p = vg_dst;
                    g_p = v_p + vd;
                } else {
                    nemochonk_cuda::split_2_f32(vg_dst, gdp_v_raw, vd, gdp_gate, gd, n, s());
                }
            } else {
                project(w.wv, x_buf, x_h, gdp_v_raw, n);
                project(w.wg, x_buf, x_h, gdp_gate, n);
            }
            if (w.gdp_ab_fused.p) {
                float * ab_dst = (n == 1 && (w.gdp_qk_fused.p || w.gdp_vg_fused.p))
                                     ? (gdp_fused_out + qd + kd + vd + gd)
                                     : gdp_fused_out;
                project(w.gdp_ab_fused, x_buf, x_h, ab_dst, n);
                if (n == 1) {
                    a_p = ab_dst;
                    b_p = a_p + ad;
                } else {
                    nemochonk_cuda::split_2_f32(ab_dst, gdp_alpha, ad, gdp_beta, bd, n, s());
                }
            } else {
                project(w.w_alpha, x_buf, x_h, gdp_alpha, n);
                project(w.w_beta, x_buf, x_h, gdp_beta, n);
            }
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
                                          cfg.gdp_decay_min, cfg.rms_eps, n, s(),
                                          cfg.gdp_v_hr_order, cfg.gdp_beta_hr_order);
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
        if (w.dsa_qkv_fused.p) {
            project(w.dsa_qkv_fused, x_buf, x_h, dsa_fused_out, n);
            if (n == 1) {
                q_p = dsa_fused_out;
                k_p = q_p + qd;
                v_p = k_p + hd;
            } else {
                nemochonk_cuda::split_3_f32(dsa_fused_out, dsa_q, qd, dsa_k, hd, dsa_v, hd, n, s());
            }
        } else {
            project(w.wk, x_buf, x_h, dsa_k, n);
            project(w.wv, x_buf, x_h, dsa_v, n);
        }
        if (w.dsa_idx_fused.p) {
            float * idx_dst = (n == 1 && w.dsa_qkv_fused.p) ? (dsa_fused_out + qd + 2 * hd) : dsa_fused_out;
            project(w.dsa_idx_fused, x_buf, x_h, idx_dst, n);
            if (n == 1) {
                ik_raw_p = idx_dst;
                iw_p = ik_raw_p + id;
            } else {
                nemochonk_cuda::split_2_f32(idx_dst, dsa_ik_raw, id, dsa_iw, ih, n, s());
            }
        } else {
            project(w.idx_wk, x_buf, x_h, dsa_ik_raw, n);
        }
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
    if (w.dsa_fused.p || w.dsa_qkv_fused.p) {
        if (q_off > 0) q_p = dsa_q + size_t(q_off) * size_t(qd);
    } else {
        project(w.wq, x_q, x_qh, dsa_q, n_q);
    }
    if ((w.dsa_fused.p || w.dsa_idx_fused.p) && q_off > 0) {
        iw_p = dsa_iw + size_t(q_off) * size_t(ih);
    }

    const int seq_len = pos + n;
    const float scale = 1.0f / std::sqrt(float(hd));
    if (seq_len <= cfg.idx_top_k) {
        nemochonk_cuda::dsa_dense_mqa(q_p, ac.k, ac.v, dsa_out, cfg.n_head, hd, q_pos, n_q, scale, s(),
                                      dsa_mqa_split_scratch);
    } else {
        if (!w.dsa_fused.p && !w.dsa_idx_fused.p) project(w.idx_proj, x_q, x_qh, dsa_iw, n_q);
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
    bool attn_h = false;
    if (w.is_gdp) {
        if (w.gdp_fused.p) {
            attn_h = mat_wants_half(w.gdp_fused, n);
        } else {
            attn_h = (w.gdp_qk_fused.p ? mat_wants_half(w.gdp_qk_fused, n)
                                       : (mat_wants_half(w.wq, n) || mat_wants_half(w.wk, n))) ||
                     (w.gdp_v_fused.p
                          ? mat_wants_half(w.gdp_v_fused, n)
                          : ((w.gdp_vg_fused.p ? mat_wants_half(w.gdp_vg_fused, n)
                                               : (mat_wants_half(w.wv, n) || mat_wants_half(w.wg, n))) ||
                             (w.gdp_ab_fused.p ? mat_wants_half(w.gdp_ab_fused, n)
                                               : (mat_wants_half(w.w_alpha, n) || mat_wants_half(w.w_beta, n)))));
        }
    } else {
        attn_h = w.dsa_fused.p
                     ? mat_wants_half(w.dsa_fused, n)
                     : ((w.dsa_qkv_fused.p ? mat_wants_half(w.dsa_qkv_fused, n)
                                           : (mat_wants_half(w.wq, n) || mat_wants_half(w.wk, n) || mat_wants_half(w.wv, n))) ||
                        (w.dsa_idx_fused.p ? mat_wants_half(w.dsa_idx_fused, n)
                                           : (mat_wants_half(w.idx_wk, n) || mat_wants_half(w.idx_proj, n))));
    }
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
    project(down, ffn_hid_buf, dn_half ? input_half : nullptr, out, n, /*allow_i8=*/false);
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

namespace {
void record_relay_wait(std::chrono::steady_clock::time_point t_wait0, bool profile,
                       double & relay_ms, double & ewma_us) {
    const double dt_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t_wait0).count();
    if (profile) relay_ms += dt_us * 1.0e-3;
    if (dt_us > 10.0) ewma_us = ewma_us > 0.0 ? (0.75 * ewma_us + 0.25 * dt_us) : dt_us;
}
}  // namespace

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
                record_relay_wait(t_wait0, debug_on("profile"), dec_prof.relay_ms, last_relay_wait_us);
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
                record_relay_wait(t_wait0, debug_on("profile"), dec_prof.relay_ms, last_relay_wait_us);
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
                                                          cfg.gdp_decay_min, cfg.rms_eps, k, s(),
                                                          cfg.gdp_v_hr_order, cfg.gdp_beta_hr_order);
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
