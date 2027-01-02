#include "nemochonk_cuda_impl.hpp"

#include "common_kernels.cuh"
#include "debug.hpp"
#include "formats/weight/nvfp4_mma_experts.cuh"
#include "nemochonk_kernels.cuh"
#include "quant_kernels.cuh"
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
// Narrow BF16 control, DSA indexer, and MoE router projections (ssm_alpha/beta, indexer wk/proj/wq_b, router gate,
// all <= 1024 rows up to Flash 422B) run fp_matvec across all n so reading (n > 8) and writing (n = 1) share identical
// 10-bit FP16 activations and column-invariant FP32 accumulation instead of 7-bit BF16 cuBLAS Tensor Core rounding.
constexpr int kNemoChonkBf16MatvecMaxRows = 1024;

bool mat_uses_matvec(const Mat & m, int n) noexcept {
    return m.fmt && !m.fmt->has_a8() &&
           (n <= m.fmt->max_matvec_cols() || (m.type == GGML_BF16 && m.rows <= kNemoChonkBf16MatvecMaxRows));
}
}  // namespace

bool NemoChonkCuda::mat_wants_half(const Mat & m, int n) const {
    return mat_uses_matvec(m, n) && size_t(n) * size_t(m.cols) <= input_half_elems;
}

bool NemoChonkCuda::prepare_shared_a8(const Mat & anchor, const float * x_f32, int n, A8Act & out) {
    if (!anchor.fmt || !anchor.fmt->has_a8() || !a8_shared_act_buf || !x_f32 || n <= 0) return false;
    const size_t need = anchor.fmt->a8_act_bytes(anchor.cols, n);
    if (!need || need > a8_shared_act_bytes) return false;
    out = anchor.fmt->a8_act_view(a8_shared_act_buf, anchor.cols, n);
    anchor.fmt->act_a8(anchor, x_f32, n, anchor.cols, out, s());
    return true;
}

bool NemoChonkCuda::prepare_shared_a8(const Mat * const * ms, int count, uint8_t mask,
                                      const float * x_f32, int n, A8Act & out) {
    if (!ms || count < 2) return false;
    const int lim = std::min(count, 8);
    const uint8_t valid = (lim == 8) ? uint8_t(0xFFu) : uint8_t((1u << lim) - 1u);
    mask &= valid;
    uint8_t present = 0u;
    const Mat * anchor = nullptr;
    for (int i = 0; i < lim; ++i) {
        if ((mask & (1u << i)) && ms[i]) {
            present |= uint8_t(1u << i);
            if (!anchor) anchor = ms[i];
        }
    }
    if ((present & (present - 1u)) == 0u || !anchor) return false;
    return prepare_shared_a8(*anchor, x_f32, n, out);
}

void NemoChonkCuda::project_moe_pre(const NemoChonkLayer & w, const float * x_in, const __half * x_h, int n,
                                    const float *& rl_p, const float *& lat_p, bool allow_bf16_reuse) {
    const int E = cfg.n_expert, L = cfg.moe_latent_dim;
    rl_p = route_logits;
    lat_p = lat_buf;
    if (w.moe_pre_fused.p) {
        project(w.moe_pre_fused, x_in, x_h, moe_pre_out, n);
        if (n == 1) {
            rl_p = moe_pre_out;
            lat_p = moe_pre_out + E;
        } else {
            nemochonk_cuda::split_2_f32(moe_pre_out, route_logits, E, lat_buf, L, n, s());
        }
        return;
    }
    const bool both_bf16 = allow_bf16_reuse && w.router.type == GGML_BF16 && w.latent_down.type == GGML_BF16 &&
                           !mat_uses_matvec(w.router, n) && !mat_uses_matvec(w.latent_down, n) &&
                           input_bf16 && size_t(n) * size_t(cfg.hidden) <= input_half_elems;
    A8Act pre_a8{};
    const A8Act * sa = (w.moe_pre_a8_share && prepare_shared_a8(w.router, x_in, n, pre_a8)) ? &pre_a8 : nullptr;
    project(w.router, x_in, x_h, route_logits, n, sa);
    project(w.latent_down, x_in, x_h, lat_buf, n, true, false, /*reuse_bf16_x=*/both_bf16, nullptr, nullptr, sa);
}

bool NemoChonkCuda::dsa_wants_half(const NemoChonkLayer & w, int n) const {
    if (w.dsa_fused.p) return mat_wants_half(w.dsa_fused, n);
    const bool qkv_h = w.dsa_qkv_fused.p
                           ? mat_wants_half(w.dsa_qkv_fused, n)
                           : (mat_wants_half(w.wq, n) || mat_wants_half(w.wk, n) || mat_wants_half(w.wv, n));
    const bool idx_h = w.dsa_idx_fused.p
                           ? mat_wants_half(w.dsa_idx_fused, n)
                           : (mat_wants_half(w.idx_wk, n) || mat_wants_half(w.idx_proj, n));
    return qkv_h || idx_h;
}

void NemoChonkCuda::project(const Mat & w, const float * input_f32, const __half * input_h, float * output, int n,
                            bool allow_i8, bool reuse_i8_x, bool reuse_bf16_x,
                            const tqllm_cuda::Int8SplitDesc * splits, bool * split_done,
                            const A8Act * shared_a8) {
    if (split_done) *split_done = false;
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

    if (w.fmt->has_a8()) {
        const size_t need_ws = w.fmt->a8_workspace_bytes(w, n, shared_a8 != nullptr);
        w.fmt->project_a8(w, input_f32, output, A8OutMode::F32, n, s(),
                          a8_ws_or_null(a8_dense_ws, a8_dense_ws_bytes, need_ws, s()), shared_a8);
        return;
    }

    const size_t need = size_t(n) * size_t(w.cols);
    auto max_half_step = [&](int cap) -> int {
        const size_t cols = size_t(std::max(1, w.cols));
        return int(std::min<size_t>({size_t(cap), input_half_elems / cols,
                                     size_t(std::numeric_limits<int>::max()) / cols}));
    };
    auto slice_half = [&](int d, int nd) -> const __half * {
        const size_t off = size_t(d) * size_t(w.cols);
        if (input_h) return input_h + off;
        common::f32_to_half(input_f32 + off, input_half, nd * w.cols, s());
        return input_half;
    };
    auto ensure_half = [&]() -> const __half * { return slice_half(0, n); };
    auto gemm_f16_rows = [&](const __half * w_h, int r0, int nr, const __half * pre_xh, const char * tag) {
        const int step = max_half_step(n);
        if (step <= 0) throw std::runtime_error("nemochonk: projection width exceeds input_half buffer");
        for (int d = 0; d < n; d += step) {
            const int nd = std::min(step, n - d);
            const __half * xh = pre_xh ? (pre_xh + size_t(d) * size_t(w.cols)) : slice_half(d, nd);
            st = cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, nr, nd, w.cols,
                              &one, w_h, CUDA_R_16F, w.cols, xh, CUDA_R_16F, w.cols,
                              &zero, output + size_t(d) * size_t(w.rows) + r0, CUDA_R_32F, w.rows,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error(std::string("nemochonk: ") + tag + " cublasGemmEx failed with status " +
                                         std::to_string(st));
        }
    };

    if (mat_wants_half(w, n)) {
        w.fmt->matvec_f32(w, ensure_half(), output, n, s());
        return;
    }

    // Native BF16 / F16 cuBLAS GEMM without dequant_half scratch (saves 1.6 GiB on output.weight & speeds up prefill).
    if (w.type == GGML_BF16 && input_bf16 && need <= input_half_elems) {
        if (!reuse_bf16_x) tqllm_cuda::f32_to_bf16(input_f32, input_bf16, int64_t(need), s());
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

    if (fp8_gemm && fp8_gemm->mxfp8() && w.type == GGML_MXFP8 &&
        (w.rows % 16) == 0 && (w.cols % 32) == 0) {
        const int n_mma = (n >= 16) ? (n & ~15) : 0;
        const int step = max_half_step(chunk) & ~15;
        if (n_mma == 0 || step >= 16) {
            for (int d = 0; d < n_mma; d += step) {
                const int nd = std::min(step, n_mma - d);
                const __half * xh = slice_half(d, nd);
                fp8_gemm->quant_x(xh, w.cols, nd, w.cols, s());
                fp8_gemm->gemm_mxfp8_packed_f32(static_cast<const uint8_t *>(w.p), w.rows, w.cols, nd,
                                                output + size_t(d) * size_t(w.rows), w.rows, s());
            }
            if (n > n_mma) {
                const int mv_step = std::max(1, std::min(w.fmt->max_matvec_cols(), max_half_step(n - n_mma)));
                for (int d = n_mma; d < n; d += mv_step) {
                    const int nd = std::min(mv_step, n - d);
                    w.fmt->matvec_f32(w, slice_half(d, nd), output + size_t(d) * size_t(w.rows), nd, s());
                }
            }
            return;
        }
    }

    if (nvfp4_xcodes && allow_i8 && w.type == 1018u && n >= 32 &&
        (w.rows % 16) == 0 && (w.cols % 128) == 0) {
        bool tiled = false;
        (void)w.fmt->pair_matvec_id(tiled);
        const int step = max_half_step(chunk);
        if (step > 0) {
            for (int d = 0; d < n; d += step) {
                const int nd = std::min(step, n - d);
                const __half * xh = slice_half(d, nd);
                tqllm_cuda::nvfp4_quantize_act_h(xh, nd, w.cols, nvfp4_xcodes, nvfp4_xscales, nvfp4_xrow, s());
                tqllm_cuda::nvfp4_dense_mma_f32(static_cast<const uint8_t *>(w.p), w.aux, w.rows, w.cols, tiled,
                                                nvfp4_xcodes, nvfp4_xscales, nvfp4_xrow, nd,
                                                output + size_t(d) * size_t(w.rows), s());
            }
            return;
        }
    }

    const size_t w_elems = size_t(w.rows) * size_t(w.cols);
    const bool fits_dq = (dequant_half != nullptr) && (w_elems <= dequant_half_elems);
    const int dq_align = w.fmt->dequant_rows_h_align();
    auto slab_rows_for = [&](size_t elems) -> int {
        if (dq_align <= 0 || (w.rows % dq_align) != 0) return 0;
        return int((elems / size_t(w.cols)) / size_t(dq_align) * size_t(dq_align));
    };
    auto dequant_slab = [&](__half * dst, int r0, int nr) -> bool {
        if (r0 == 0 && nr == w.rows) {
            w.fmt->dequant_h(w, dst, s());
            return true;
        }
        return w.fmt->dequant_rows_h(w, dst, r0, nr, s());
    };
    const int fp16_slab_rows = i8_gemm ? slab_rows_for(i8_max_w / sizeof(__half)) : 0;

    // Dense INT8 prefill GEMM (Ampere+/RTX 30-50): ~2x Tensor Core throughput and half the weight scratch
    // vs FP16 dequant_half. Direct dequant_i8 (EXL3, IQ4N) runs at n >= 64 (128 if native GEMM exists);
    // slabbed dequant_rows_h -> int8_quant_rows (IQ4L, K6T, K5T, K4, Q8ET, ...) runs at n >= 128 before
    // slower FP16 fused GEMM kernels. ClampedReluSqr down projections pass allow_i8 == false.
    const int min_i8_n = w.fmt->has_gemm() ? 128 : 64;
    const auto i8_path = nemochonk_dense_i8_path(w.rows, w.cols, dq_align, w.fmt->has_dequant_i8());
    const bool i8_shape_ok = (i8_gemm && allow_i8 && i8_path != NemoChonkDenseI8Path::None &&
                              w_elems <= i8_max_w && w.rows <= i8_max_rows);
    if (i8_shape_ok && n >= min_i8_n) {
        const int8_t * w8_ptr = nullptr;
        const float * sw_ptr = nullptr;
        bool w8_ready = false;
        if (active_layer_dq) {
            if (const auto * ce = active_layer_dq->lookup(w, /*is_i8=*/true)) {
                w8_ptr = static_cast<const int8_t *>(ce->data);
                sw_ptr = ce->sw;
                w8_ready = true;
            }
        }
        if (!w8_ready) {
            auto pending = active_layer_dq ? active_layer_dq->reserve(w, /*is_i8=*/true) : LayerDqCache::Pending{};
            int8_t * const dst_w8 = pending ? static_cast<int8_t *>(pending.data) : i8_gemm->w8();
            float * const dst_sw = pending ? pending.sw : i8_sw;
            if (i8_path == NemoChonkDenseI8Path::Direct) {
                w8_ready = w.fmt->dequant_i8(w, dst_w8, dst_sw, s());
            } else if (const int slab_rows = i8_dq_slab ? slab_rows_for(i8_dq_slab_elems) : 0; slab_rows > 0) {
                w8_ready = true;
                for (int r0 = 0; r0 < w.rows; r0 += slab_rows) {
                    const int nr = std::min(slab_rows, w.rows - r0);
                    if (!dequant_slab(i8_dq_slab, r0, nr)) {
                        w8_ready = false;
                        break;
                    }
                    tqllm_cuda::int8_quant_rows(i8_dq_slab, nr, w.cols, w.cols,
                                                dst_w8 + size_t(r0) * size_t(w.cols),
                                                dst_sw + r0, s());
                }
            }
            if (w8_ready) {
                if (active_layer_dq) ++active_layer_dq->misses;
                w8_ptr = dst_w8;
                sw_ptr = dst_sw;
                pending.commit(w);
            }
        }
        if (w8_ready) {
            const int step = max_half_step(chunk);
            if (step <= 0) throw std::runtime_error("nemochonk: projection width exceeds input_half buffer");
            const bool do_split = (splits != nullptr && splits->count >= 2);
            for (int d = 0; d < n; d += step) {
                const int nd = std::min(step, n - d);
                float * out_d = output + size_t(d) * size_t(w.rows);
                if (!reuse_i8_x || n > step) {
                    i8_gemm->quant_x(slice_half(d, nd), w.cols, nd, w.cols, s());
                }
                i8_gemm->gemm_prequant_ext(w8_ptr, nullptr, w.rows, w.cols, nd, reinterpret_cast<int32_t *>(out_d), w.rows, s());
                if (do_split) {
                    tqllm_cuda::Int8SplitDesc ds = *splits;
                    for (int k = 0; k < ds.count; ++k) ds.dst[k] += size_t(d) * size_t(ds.width[k]);
                    tqllm_cuda::int8_i32_to_f32_scaled_split(reinterpret_cast<const int32_t *>(out_d), ds,
                                                             nd, w.rows, sw_ptr, i8_gemm->sx(), s());
                } else {
                    tqllm_cuda::int8_i32_to_f32_scaled(reinterpret_cast<const int32_t *>(out_d), out_d,
                                                       nd, w.rows, sw_ptr, i8_gemm->sx(), s());
                }
            }
            if (do_split && split_done) *split_done = true;
            return;
        }
    }

    if (w.cols % 64 == 0 && w.fmt->has_gemm()) {
        const int fuse_lim = std::max(1, w.fmt->fused_gemm_cols());
        if (n <= fuse_lim && need <= input_half_elems) {
            if (w.fmt->gemm_f32(w, ensure_half(), output, n, s())) return;
        } else if (!fits_dq && fp16_slab_rows == 0) {
            const int step = max_half_step(fuse_lim);
            if (step > 0) {
                bool ok = true;
                for (int d = 0; d < n; d += step) {
                    const int nd = std::min(step, n - d);
                    if (!w.fmt->gemm_f32(w, slice_half(d, nd), output + size_t(d) * size_t(w.rows), nd, s())) {
                        ok = false;
                        break;
                    }
                }
                if (ok) return;
            }
        }
    }

    // FP16 slab path aliasing i8_gemm->w8() (0 extra VRAM) or full dequant_half: handles ClampedReluSqr
    // down projections (allow_i8 == false), small-batch EXL3 (n < 64), and large-n K6T/Q8ET.
    const bool use_slab = (!fits_dq && fp16_slab_rows > 0);
    if (!use_slab && !fits_dq) throw std::runtime_error("nemochonk: quantized matrix exceeds dequant_half capacity");
    const __half * pre_xh = input_h;
    if (use_slab && !pre_xh && fp16_slab_rows < w.rows && n <= max_half_step(n)) {
        common::f32_to_half(input_f32, input_half, n * w.cols, s());
        pre_xh = input_half;
    }
    auto run_f16_gemm = [&](const __half * base_h) {
        if (use_slab) {
            for (int r0 = 0; r0 < w.rows; r0 += fp16_slab_rows) {
                const int nr = std::min(fp16_slab_rows, w.rows - r0);
                gemm_f16_rows(base_h + size_t(r0) * size_t(w.cols), r0, nr, pre_xh, "FP16 slab");
            }
        } else {
            gemm_f16_rows(base_h, 0, w.rows, input_h, "dequant");
        }
    };
    const bool allow_f16_cache = active_layer_dq && !(active_layer_dq->skip_i8_as_f16 && i8_shape_ok);
    if (allow_f16_cache) {
        if (const auto * ce = active_layer_dq->lookup(w, /*is_i8=*/false)) {
            run_f16_gemm(static_cast<const __half *>(ce->data));
            return;
        }
        ++active_layer_dq->misses;
        if (auto pending = active_layer_dq->reserve(w, /*is_i8=*/false)) {
            auto * dst_h = static_cast<__half *>(pending.data);
            if (use_slab) {
                for (int r0 = 0; r0 < w.rows; r0 += fp16_slab_rows) {
                    const int nr = std::min(fp16_slab_rows, w.rows - r0);
                    if (!dequant_slab(dst_h + size_t(r0) * size_t(w.cols), r0, nr))
                        throw std::runtime_error("nemochonk: dequant_rows_h refused FP16 slab");
                }
            } else {
                w.fmt->dequant_h(w, dst_h, s());
            }
            pending.commit(w);
            run_f16_gemm(dst_h);
            return;
        }
    }
    if (use_slab) {
        auto * dq_h = reinterpret_cast<__half *>(i8_gemm->w8());
        for (int r0 = 0; r0 < w.rows; r0 += fp16_slab_rows) {
            const int nr = std::min(fp16_slab_rows, w.rows - r0);
            if (!dequant_slab(dq_h, r0, nr))
                throw std::runtime_error("nemochonk: dequant_rows_h refused FP16 slab");
            gemm_f16_rows(dq_h, r0, nr, pre_xh, "FP16 slab");
        }
    } else {
        w.fmt->dequant_h(w, dequant_half, s());
        gemm_f16_rows(dequant_half, 0, w.rows, input_h, "dequant");
    }
}

size_t NemoChonkCuda::peak_layer_dq_bytes(bool include_mtp) const noexcept {
    auto mat_dq_bytes = [&](const Mat & m, bool allow_i8) noexcept -> size_t {
        if (!m.p || !m.fmt || m.rows <= 0 || m.cols <= 0 || m.fmt->has_a8() ||
            m.type == GGML_BF16 || m.type == GGML_F16 || m.type == GGML_F32) return 0u;
        if (m.type == GGML_MXFP8 && fp8_gemm && fp8_gemm->mxfp8() &&
            (m.rows % 16) == 0 && (m.cols % 32) == 0) return 0u;
        if (m.type == 1018u && nvfp4_xcodes && allow_i8 &&
            (m.rows % 16) == 0 && (m.cols % 128) == 0) return 0u;
        const size_t r = size_t(m.rows), c = size_t(m.cols);
        if (r > std::numeric_limits<size_t>::max() / c) return 0u;
        const size_t elems = r * c;
        const int dq_align = m.fmt->dequant_rows_h_align();
        const auto i8_path = nemochonk_dense_i8_path(m.rows, m.cols, dq_align, m.fmt->has_dequant_i8());
        bool i8_ok = (allow_i8 && i8_gemm && i8_path != NemoChonkDenseI8Path::None &&
                      elems <= i8_max_w && m.rows <= i8_max_rows);
        if (i8_ok && i8_path == NemoChonkDenseI8Path::Slab) {
            i8_ok = (i8_dq_slab != nullptr && dq_align > 0 && (m.rows % dq_align) == 0 &&
                     (i8_dq_slab_elems / c) >= size_t(dq_align));
        }
        if (i8_ok) {
            return LayerDqCache::align256(elems) + LayerDqCache::align256(r * sizeof(float));
        }
        if ((m.cols % 64) == 0 && m.fmt->has_gemm() && chunk <= std::max(1, m.fmt->fused_gemm_cols())) {
            return 0u;
        }
        if (elems > std::numeric_limits<size_t>::max() / sizeof(__half)) return 0u;
        return LayerDqCache::align256(elems * sizeof(__half));
    };
    auto add_dsa_mats = [&](const NemoChonkLayer & lw, bool kv_only) noexcept -> size_t {
        size_t lb = 0;
        if (lw.dsa_fused.p) {
            lb += mat_dq_bytes(lw.dsa_fused, true);
        } else {
            if (lw.dsa_qkv_fused.p) lb += mat_dq_bytes(lw.dsa_qkv_fused, true);
            else {
                if (!kv_only) lb += mat_dq_bytes(lw.wq, true);
                lb += mat_dq_bytes(lw.wk, true) + mat_dq_bytes(lw.wv, true);
            }
            if (lw.dsa_idx_fused.p) lb += mat_dq_bytes(lw.dsa_idx_fused, true);
            else {
                lb += mat_dq_bytes(lw.idx_wk, true);
                if (!kv_only) lb += mat_dq_bytes(lw.idx_proj, true);
            }
        }
        if (!kv_only) lb += mat_dq_bytes(lw.idx_wqb, true) + mat_dq_bytes(lw.wo, true);
        return lb;
    };
    size_t peak = 0;
    for (int blk = lo; blk < hi; ++blk) {
        const auto & lw = local[size_t(blk - lo)];
        size_t lb = 0;
        if (lw.is_gdp) {
            if (lw.gdp_fused.p) {
                lb += mat_dq_bytes(lw.gdp_fused, true);
            } else if (lw.gdp_qkvg_fused.p) {
                lb += mat_dq_bytes(lw.gdp_qkvg_fused, true);
                lb += lw.gdp_ab_fused.p
                          ? mat_dq_bytes(lw.gdp_ab_fused, true)
                          : (mat_dq_bytes(lw.w_alpha, true) + mat_dq_bytes(lw.w_beta, true));
            } else {
                lb += lw.gdp_qk_fused.p
                          ? mat_dq_bytes(lw.gdp_qk_fused, true)
                          : (mat_dq_bytes(lw.wq, true) + mat_dq_bytes(lw.wk, true));
                if (lw.gdp_v_fused.p) {
                    lb += mat_dq_bytes(lw.gdp_v_fused, true);
                } else {
                    lb += lw.gdp_vg_fused.p
                              ? mat_dq_bytes(lw.gdp_vg_fused, true)
                              : (mat_dq_bytes(lw.wv, true) + mat_dq_bytes(lw.wg, true));
                    lb += lw.gdp_ab_fused.p
                              ? mat_dq_bytes(lw.gdp_ab_fused, true)
                              : (mat_dq_bytes(lw.w_alpha, true) + mat_dq_bytes(lw.w_beta, true));
                }
            }
            lb += mat_dq_bytes(lw.wo, true);
        } else {
            lb += add_dsa_mats(lw, /*kv_only=*/false);
        }
        if (lw.has_dense_ffn) {
            lb += mat_dq_bytes(lw.ffn_up, true) + mat_dq_bytes(lw.ffn_down, false);
        } else if (lw.has_moe) {
            lb += lw.moe_pre_fused.p
                      ? mat_dq_bytes(lw.moe_pre_fused, true)
                      : (mat_dq_bytes(lw.router, true) + mat_dq_bytes(lw.latent_down, true));
            if (cfg.n_expert_shared > 0) {
                lb += mat_dq_bytes(lw.shared_up, true) + mat_dq_bytes(lw.shared_down, false);
            }
        }
        if (blk > lo && local[size_t(blk - 1 - lo)].has_moe) {
            lb += mat_dq_bytes(local[size_t(blk - 1 - lo)].latent_up, true);
        }
        peak = std::max(peak, lb);
    }
    size_t fin_b = (hi > lo && local[size_t(hi - 1 - lo)].has_moe)
                       ? mat_dq_bytes(local[size_t(hi - 1 - lo)].latent_up, true)
                       : 0u;
    if (include_mtp && mtp.loaded) {
        fin_b += mat_dq_bytes(mtp.eh_proj, true) + add_dsa_mats(mtp.layer, /*kv_only=*/true);
    }
    return std::max(peak, fin_b);
}

void NemoChonkCuda::project_head_rows(const float * x_in, const __half * x_h, float * out, int n) {
    // Quantized LM head (not BF16/F16/F32/A8) is intentionally excluded from dequant_half:
    // try fused gemm_f32 if eligible, otherwise chunk by max_matvec_cols().
    if (head.fmt && !head.fmt->has_a8() && head.type != GGML_BF16 && head.type != GGML_F16 && n > head.fmt->max_matvec_cols()) {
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
            const size_t off = size_t(d) * size_t(head.cols);
            project(head, x_in + off, x_h ? x_h + off : nullptr, out + size_t(d) * size_t(cfg.vocab), nd);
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
    int qkv_stride = 0;
    int gate_stride = 0;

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
    } else if (w.gdp_qkvg_fused.p) {
        project(w.gdp_qkvg_fused, x_buf, x_h, gdp_fused_out, n);
        // Zero-copy strided prefill: when !save_verify, feed [q, k, v, g] straight from gdp_fused_out
        // (using disjoint unused gdp_q_raw as scratch for tiny gdp_ab_fused when ad + bd <= qd).
        const bool strided_qkvg = (n == 1) || (!save_verify && (!w.gdp_ab_fused.p || (ad + bd) <= qd));
        if (strided_qkvg) {
            q_p = gdp_fused_out;
            k_p = q_p + qd;
            v_p = k_p + kd;
            g_p = v_p + vd;
            if (n > 1) {
                qkv_stride = qd + kd + vd + gd;
                gate_stride = qkv_stride;
            }
        } else {
            nemochonk_cuda::split_4_f32(gdp_fused_out, gdp_q_raw, qd, gdp_k_raw, kd, gdp_v_raw, vd, gdp_gate, gd, n, s());
        }
        if (w.gdp_ab_fused.p) {
            float * ab_dst = (n == 1) ? (gdp_fused_out + qd + kd + vd + gd)
                                      : (strided_qkvg ? gdp_q_raw : gdp_fused_out);
            project(w.gdp_ab_fused, x_buf, x_h, ab_dst, n);
            if (n == 1) {
                a_p = ab_dst;
                b_p = a_p + ad;
            } else {
                nemochonk_cuda::split_2_f32(ab_dst, gdp_alpha, ad, gdp_beta, bd, n, s());
            }
        } else {
            A8Act gdp_a8{};
            const Mat * const ms[2] = {&w.w_alpha, &w.w_beta};
            const uint8_t ab_mask = uint8_t((w.mixer_a8_share >> 4) & 0x3u);
            const bool has_gdp_a8 = prepare_shared_a8(ms, 2, ab_mask, x_buf, n, gdp_a8);
            project(w.w_alpha, x_buf, x_h, gdp_alpha, n, (has_gdp_a8 && (ab_mask & 1u)) ? &gdp_a8 : nullptr);
            project(w.w_beta, x_buf, x_h, gdp_beta, n, (has_gdp_a8 && (ab_mask & 2u)) ? &gdp_a8 : nullptr);
        }
    } else {
        if (!x_h && n > 16 && w.gdp_qk_fused.p &&
            (w.gdp_v_fused.p || w.gdp_vg_fused.p || w.gdp_ab_fused.p) &&
            size_t(n) * size_t(cfg.hidden) <= input_half_elems) {
            common::f32_to_half(x_buf, input_half, n * cfg.hidden, s());
            x_h = input_half;
        }
        A8Act gdp_a8{};
        const Mat * const ms[6] = {&w.wq, &w.wk, &w.wv, &w.wg, &w.w_alpha, &w.w_beta};
        const bool has_gdp_a8 = prepare_shared_a8(ms, 6, w.mixer_a8_share, x_buf, n, gdp_a8);
        auto sa = [&](int bit) -> const A8Act * { return (has_gdp_a8 && (w.mixer_a8_share & (1u << bit))) ? &gdp_a8 : nullptr; };
        bool qk_used_i8 = false;
        if (w.gdp_qk_fused.p) {
            if (n == 1) {
                project(w.gdp_qk_fused, x_buf, x_h, gdp_fused_out, n);
                q_p = gdp_fused_out;
                k_p = q_p + qd;
            } else {
                const tqllm_cuda::Int8SplitDesc sp{{gdp_q_raw, gdp_k_raw}, {qd, kd}, 2};
                bool split_done = false;
                project(w.gdp_qk_fused, x_buf, x_h, gdp_fused_out, n, true, false, false, &sp, &split_done);
                qk_used_i8 = split_done;
                if (!split_done) {
                    nemochonk_cuda::split_2_f32(gdp_fused_out, gdp_q_raw, qd, gdp_k_raw, kd, n, s());
                }
            }
        } else {
            project(w.wq, x_buf, x_h, gdp_q_raw, n, sa(0));
            project(w.wk, x_buf, x_h, gdp_k_raw, n, sa(1));
        }
        if (w.gdp_v_fused.p) {
            float * v_dst = (n == 1 && w.gdp_qk_fused.p) ? (gdp_fused_out + qd + kd) : gdp_fused_out;
            if (n == 1) {
                project(w.gdp_v_fused, x_buf, x_h, v_dst, n, true, /*reuse_i8_x=*/qk_used_i8);
                v_p = v_dst;
                g_p = v_p + vd;
                a_p = g_p + gd;
                b_p = a_p + ad;
            } else {
                const tqllm_cuda::Int8SplitDesc sp{{gdp_v_raw, gdp_gate, gdp_alpha, gdp_beta}, {vd, gd, ad, bd}, 4};
                bool split_done = false;
                project(w.gdp_v_fused, x_buf, x_h, v_dst, n, true, /*reuse_i8_x=*/qk_used_i8, false, &sp, &split_done);
                if (!split_done) {
                    nemochonk_cuda::split_4_f32(v_dst, gdp_v_raw, vd, gdp_gate, gd, gdp_alpha, ad, gdp_beta, bd, n, s());
                }
            }
        } else {
            if (w.gdp_vg_fused.p) {
                float * vg_dst = (n == 1 && w.gdp_qk_fused.p) ? (gdp_fused_out + qd + kd) : gdp_fused_out;
                project(w.gdp_vg_fused, x_buf, x_h, vg_dst, n, true, /*reuse_i8_x=*/qk_used_i8);
                if (n == 1) {
                    v_p = vg_dst;
                    g_p = v_p + vd;
                } else {
                    nemochonk_cuda::split_2_f32(vg_dst, gdp_v_raw, vd, gdp_gate, gd, n, s());
                }
            } else {
                project(w.wv, x_buf, x_h, gdp_v_raw, n, sa(2));
                project(w.wg, x_buf, x_h, gdp_gate, n, sa(3));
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
                project(w.w_alpha, x_buf, x_h, gdp_alpha, n, sa(4));
                project(w.w_beta, x_buf, x_h, gdp_beta, n, sa(5));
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
                                    cfg.gdp_n_head, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_r, cfg.gdp_conv_k, n, s(),
                                    qkv_stride);
    nemochonk_cuda::gdp_recurrence_mamba2(gdp_q_act, gdp_k_act, gdp_v_act, g_p, a_p, b_p,
                                          w.ssm_a, w.dt_bias, w.ssm_norm, gs.s, gdp_out,
                                          cfg.gdp_n_head, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_r,
                                          cfg.gdp_decay_min, cfg.rms_eps, n, s(),
                                          cfg.gdp_v_hr_order, cfg.gdp_beta_hr_order, gate_stride);
    project(w.wo, gdp_out, nullptr, y_buf, n);
}

void NemoChonkCuda::run_dsa_layer(const NemoChonkLayer & w, int pos, int n, const __half * x_h,
                                  bool kv_only, bool last_row_only,
                                  const int * d_pos, const NemoChonkDsaGraphPlan * dsa_plan) {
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

    const int seq_len = pos + n;
    const bool use_sparse = dsa_plan ? dsa_plan->sparse : (seq_len > cfg.idx_top_k);
    A8Act dsa_a8{};
    bool has_dsa_a8 = false;
    auto dsa_sa = [&](int bit) -> const A8Act * { return (has_dsa_a8 && (w.mixer_a8_share & (1u << bit))) ? &dsa_a8 : nullptr; };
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
        if (w.mixer_a8_share) {
            uint8_t need_mask = (kv_only || (last_row_only && n > 1)) ? uint8_t(w.mixer_a8_share & 0x0eu) : w.mixer_a8_share;
            if (!use_sparse) need_mask &= uint8_t(~0x10u);
            const Mat * const ms[5] = {&w.wq, &w.wk, &w.wv, &w.idx_wk, &w.idx_proj};
            has_dsa_a8 = prepare_shared_a8(ms, 5, need_mask, x_buf, n, dsa_a8);
        }
        if (!x_h && n > 16 && w.dsa_qkv_fused.p && w.dsa_idx_fused.p &&
            size_t(n) * size_t(cfg.hidden) <= input_half_elems) {
            common::f32_to_half(x_buf, input_half, n * cfg.hidden, s());
            x_h = input_half;
        }
        bool qkv_used_i8 = false;
        if (w.dsa_qkv_fused.p) {
            if (n == 1) {
                project(w.dsa_qkv_fused, x_buf, x_h, dsa_fused_out, n);
                q_p = dsa_fused_out;
                k_p = q_p + qd;
                v_p = k_p + hd;
            } else {
                const tqllm_cuda::Int8SplitDesc sp{{dsa_q, dsa_k, dsa_v}, {qd, hd, hd}, 3};
                bool split_done = false;
                project(w.dsa_qkv_fused, x_buf, x_h, dsa_fused_out, n, true, false, false, &sp, &split_done);
                qkv_used_i8 = split_done;
                if (!split_done) {
                    nemochonk_cuda::split_3_f32(dsa_fused_out, dsa_q, qd, dsa_k, hd, dsa_v, hd, n, s());
                }
            }
        } else {
            project(w.wk, x_buf, x_h, dsa_k, n, dsa_sa(1));
            project(w.wv, x_buf, x_h, dsa_v, n, dsa_sa(2));
        }
        if (w.dsa_idx_fused.p) {
            float * idx_dst = (n == 1 && w.dsa_qkv_fused.p) ? (dsa_fused_out + qd + 2 * hd) : dsa_fused_out;
            if (n == 1) {
                project(w.dsa_idx_fused, x_buf, x_h, idx_dst, n, true, /*reuse_i8_x=*/qkv_used_i8);
                ik_raw_p = idx_dst;
                iw_p = ik_raw_p + id;
            } else {
                const tqllm_cuda::Int8SplitDesc sp{{dsa_ik_raw, dsa_iw}, {id, ih}, 2};
                bool split_done = false;
                project(w.dsa_idx_fused, x_buf, x_h, idx_dst, n, true, /*reuse_i8_x=*/qkv_used_i8, false, &sp, &split_done);
                if (!split_done) {
                    nemochonk_cuda::split_2_f32(idx_dst, dsa_ik_raw, id, dsa_iw, ih, n, s());
                }
            }
        } else {
            project(w.idx_wk, x_buf, x_h, dsa_ik_raw, n, dsa_sa(3));
        }
    }

    nemochonk_cuda::layernorm_f32(ik_raw_p, w.idx_k_norm_w, w.idx_k_norm_b, dsa_ik, nullptr,
                                  id, cfg.idx_norm_eps, n, s());
    nemochonk_cuda::dsa_kv_write(k_p, v_p, dsa_ik, ac.k, ac.v, ac.ik,
                                 hd, id, pos, n, s(), d_pos);
    if (kv_only) return;

    const int q_off = (last_row_only && n > 1) ? (n - 1) : 0;
    const int n_q = (last_row_only && n > 1) ? 1 : n;
    const int q_pos = pos + q_off;
    const int * d_pos_q = (d_pos && q_off > 0) ? (d_pos + 1) : d_pos;
    const float * x_q = x_buf + size_t(q_off) * size_t(cfg.hidden);
    const __half * x_qh = x_h ? (x_h + size_t(q_off) * size_t(cfg.hidden)) : nullptr;
    if (w.dsa_fused.p || w.dsa_qkv_fused.p) {
        if (q_off > 0) q_p = dsa_q + size_t(q_off) * size_t(qd);
    } else {
        project(w.wq, x_q, x_qh, dsa_q, n_q, q_off == 0 ? dsa_sa(0) : nullptr);
    }
    if ((w.dsa_fused.p || w.dsa_idx_fused.p) && q_off > 0) {
        iw_p = dsa_iw + size_t(q_off) * size_t(ih);
    }

    const float scale = 1.0f / std::sqrt(float(hd));
    if (!use_sparse) {
        nemochonk_cuda::dsa_dense_mqa(q_p, ac.k, ac.v, dsa_out, cfg.n_head, hd, q_pos, n_q, scale, s(),
                                      dsa_mqa_split_scratch, d_pos_q);
    } else {
        if (!w.dsa_fused.p && !w.dsa_idx_fused.p)
            project(w.idx_proj, x_q, x_qh, dsa_iw, n_q, q_off == 0 ? dsa_sa(4) : nullptr);
        const bool q_half = mat_wants_half(w.idx_wqb, n_q);
        nemochonk_cuda::layernorm_f32(x_q, w.idx_q_norm_w, w.idx_q_norm_b, dsa_x_ln,
                                      q_half ? input_half : nullptr, cfg.hidden, cfg.idx_norm_eps, n_q, s());
        project(w.idx_wqb, dsa_x_ln, q_half ? input_half : nullptr, dsa_iq, n_q);
        if (!dsa_plan) {
            ensure_indexer_scores(std::min(n_q, kNemoChonkIdxChunk), seq_len);
        }
        const int idx_stride = dsa_plan ? dsa_plan->seq_stride : 0;
        const int force_mb = dsa_plan ? (dsa_plan->use_mb ? 1 : 0) : -1;
        for (int t0 = 0; t0 < n_q; t0 += kNemoChonkIdxChunk) {
            const int step = std::min(kNemoChonkIdxChunk, n_q - t0);
            nemochonk_cuda::dsa_indexer_topk(dsa_iq + size_t(t0) * size_t(ih * id),
                                             iw_p + size_t(t0) * size_t(ih),
                                             ac.ik, dsa_idx_scores,
                                             dsa_topk_ids + size_t(t0) * size_t(cfg.idx_top_k),
                                             ih, id, q_pos + t0, step, cfg.idx_top_k, s(), dsa_topk_scratch,
                                             d_pos_q, idx_stride, force_mb);
        }
        nemochonk_cuda::dsa_sparse_mqa(q_p, ac.k, ac.v, dsa_topk_ids, dsa_out,
                                       cfg.n_head, hd, q_pos, n_q, cfg.idx_top_k, scale, s(),
                                       dsa_mqa_split_scratch, d_pos_q);
    }
    project(w.wo, dsa_out, nullptr, y_buf, n_q);
}

void NemoChonkCuda::run_mixer(const NemoChonkLayer & w, int pos, int n, bool save_verify,
                              const int * d_pos, const NemoChonkDsaGraphPlan * dsa_plan) {
    bool attn_h = false;
    if (w.is_gdp) {
        if (w.gdp_fused.p) {
            attn_h = mat_wants_half(w.gdp_fused, n);
        } else if (w.gdp_qkvg_fused.p) {
            attn_h = mat_wants_half(w.gdp_qkvg_fused, n) ||
                     (w.gdp_ab_fused.p ? mat_wants_half(w.gdp_ab_fused, n)
                                       : (mat_wants_half(w.w_alpha, n) || mat_wants_half(w.w_beta, n)));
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
        attn_h = dsa_wants_half(w, n);
    }
    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_attn_read, w.attn_norm, x_buf,
                                    attn_h ? input_half : nullptr, cfg.hidden, cfg.rms_eps, n, s());
    if (w.is_gdp) run_gdp_layer(w, n, attn_h ? input_half : nullptr, save_verify);
    else run_dsa_layer(w, pos, n, attn_h ? input_half : nullptr, false, false, d_pos, dsa_plan);
    nemochonk_cuda::hc_write_inplace(streams_buf, y_buf, w.hc_attn_mix, w.hc_attn_write,
                                     cfg.hidden, n, s());
}

void NemoChonkCuda::run_2mat_ffn(const Mat & up, const Mat & down, float * out, int n, const __half * x_h) {
    const int F = up.rows;
    project(up, x_buf, x_h, ffn_hid_buf, n);
    if (down.fmt && down.fmt->has_a8()) {
        const size_t need_ws = down.fmt->a8_workspace_bytes(down, n, /*has_shared_act=*/false);
        if (down.fmt->project_a8_clamped_relu_sqr(down, ffn_hid_buf, out, A8OutMode::F32, n, cfg.relu_clamp, s(),
                                                  a8_ws_or_null(a8_dense_ws, a8_dense_ws_bytes, need_ws, s()))) {
            return;
        }
    }
    const size_t dn_elems = size_t(n) * size_t(down.cols);
    const bool dn_a8 = down.fmt && down.fmt->has_a8();
    // project() tries mat_wants_half() before native BF16 GEMM (covers small batches and rows <= 1024),
    // so BF16 input reuse is valid only when project() enters the native BF16 GEMM path.
    const bool dn_bf16 = down.fmt && !dn_a8 && down.type == GGML_BF16 && input_bf16 &&
                         !mat_wants_half(down, n) && dn_elems <= input_half_elems;
    const bool dn_half = down.fmt && !dn_a8 && !dn_bf16 &&
                         (mat_wants_half(down, n) || (down.type != GGML_BF16 && dn_elems <= input_half_elems));
    if (dn_bf16) {
        nemochonk_cuda::clamped_relu_sqr_f32_to_bf16(ffn_hid_buf, input_bf16, size_t(n) * size_t(F), cfg.relu_clamp, s());
        project(down, ffn_hid_buf, nullptr, out, n, /*allow_i8=*/false, /*reuse_i8_x=*/false,
                /*reuse_bf16_x=*/true);
        return;
    }
    // Every dn_half dispatch consumes input_half directly; skip writing the unread FP32 activation copy.
    nemochonk_cuda::clamped_relu_sqr_f32(ffn_hid_buf, dn_half ? nullptr : ffn_hid_buf,
                                         dn_half ? input_half : nullptr, size_t(n) * size_t(F), cfg.relu_clamp, s());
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

void NemoChonkCuda::run_trunk_layers(int n, int pos, bool is_prefill, bool save_verify, float * capture,
                                     const int * d_pos, const NemoChonkDsaGraphPlan * dsa_plan,
                                     bool assume_full_gpu, bool use_layer_graphs) {
    const int H = cfg.hidden, S = cfg.hc_mult;
    for (int blk = lo; blk < hi; ++blk) {
        const int li = blk - lo;
        const auto & w = local[size_t(li)];
        if (w.has_moe) {
            run_block_moe(w, pos, n, is_prefill, save_verify, d_pos, dsa_plan, assume_full_gpu,
                          use_layer_graphs ? li : -1);
        } else {
            auto emit_dense = [&](const int * dp, const NemoChonkDsaGraphPlan * pl) {
                run_mixer(w, pos, n, save_verify, dp, pl);
                if (w.has_dense_ffn) {
                    const bool ffn_h = mat_wants_half(w.ffn_up, n);
                    nemochonk_cuda::hc_read_rmsnorm(streams_buf, w.hc_ffn_read, w.ffn_norm, x_buf,
                                                    ffn_h ? input_half : nullptr, H, cfg.rms_eps, n, s());
                    run_2mat_ffn(w.ffn_up, w.ffn_down, y_buf, n, ffn_h ? input_half : nullptr);
                    nemochonk_cuda::hc_write_inplace(streams_buf, y_buf, w.hc_ffn_mix, w.hc_ffn_write, H, n, s());
                }
            };
            if (use_layer_graphs && layer_graphs_enabled() && layer_a8_dense_ws_fits(w, n)) {
                auto & slot = decode_graphs.layer_graphs[size_t(li)][size_t(n - 1)].pre;
                const auto key = DecodeGraphState::make_key(
                    save_verify ? DecodeGraphState::kLgSaveVerify : 0u, w.is_gdp ? nullptr : dsa_plan);
                (void)run_layer_graph(slot, key, 0u,
                                      [&]() { emit_dense(d_pos, dsa_plan); },
                                      [&]() { emit_dense(nullptr, nullptr); });
            } else {
                emit_dense(d_pos, dsa_plan);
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

void NemoChonkCuda::run_trunk(const uint32_t * ids, int pos, int n, bool is_prefill, bool save_verify, float * capture) {
    const int H = cfg.hidden, S = cfg.hc_mult;
    if (is_prefill || pos == 0) pending_async_promotes.clear();
    if (pos == 0) reset_recurrent_state();

    decode_graphs.step_free_vram = std::numeric_limits<size_t>::max();
    bool use_lg = !is_prefill && !capture && pos > 0 && n >= 1 && n <= kNemoChonkVerifyMax &&
                  layer_graphs_enabled() && !graph_trace_on();
    NemoChonkDsaGraphPlan dsa_plan{};
    const int * d_pos_ptr = nullptr;
    const NemoChonkDsaGraphPlan * plan_ptr = nullptr;
    if (use_lg) {
        use_lg = prepare_layer_graph_pos(pos, n, dsa_plan);
    }

    if (lo == 0) {
        embedding.gather_f32(ids, size_t(n), pinned_embed);
        if (is_prefill && !active_images.empty()) {
            overlay_prompt_images(active_images, pos, n, pinned_embed);
        }
        nemochonk_check(cudaMemcpyAsync(x_buf, pinned_embed, size_t(n) * size_t(H) * sizeof(float),
                                        cudaMemcpyHostToDevice, s()), "uploading token embeddings");
        nemochonk_cuda::hc_init_streams(x_buf, streams_buf, S, H, n, s());
    } else {
        const auto t_wait0 = (!is_prefill && debug_on("profile"))
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
        if (!is_prefill) flush_deferred_async_promotes();
        relay_streams(/*send=*/false, n);
        // Block (0% CPU) until upstream peer relay completes so idle local ranks never spin-steal
        // physical CPU cores from the active rank's HostTierCpuExec worker pool (decode, incremental, or async prefill).
        if (cpu_exec || n <= kNemoChonkCpuSmallMax) {
            synchronize_blocking("waiting for incoming peer relay");
            note_relay_wait(t_wait0);
        }
    }

    if (use_lg && layer_graphs_enabled()) {
        upload_layer_graph_pos(pos, n, "nemochonk: layer graph position");
        d_pos_ptr = decode_graphs.d_pos;
        plan_ptr = &dsa_plan;
    }

    {
        // Only pin the main thread to pin_cpus_[0] when synchronous CPU-lane runs on it (avoid colliding with async_thread_ on n > 16).
        const HostTierCpuExec::ScopedCallerPin caller_pin(n <= kNemoChonkCpuSmallMax ? cpu_exec.get() : nullptr);
        run_trunk_layers(n, pos, is_prefill, save_verify, capture, d_pos_ptr, plan_ptr, false, d_pos_ptr != nullptr);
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
            const size_t n_elems = size_t(n) * size_t(cfg.vocab);
            float * hl = ensure_host_logits(n_elems);
            nemochonk_check(cudaMemcpyAsync(hl, scores, n_elems * sizeof(float),
                                            cudaMemcpyDeviceToHost, s()), "reading logits for sampling");
            synchronize();
            auto recent = build_recent();
            recent.reserve(recent.size() + size_t(n));
            for (int t = 0; t < n; ++t) {
                if (t > 0 && verify_ids) recent.push_back(verify_ids[t]);
                float * row = hl + size_t(t) * size_t(cfg.vocab);
                pinned_next_tokens[t] = mask_nonfinite_logits(row, cfg.vocab)
                    ? int(sample_reference(row, cfg.vocab, samp, recent, gumbel_key(samp.seed, first_pos + uint32_t(t))))
                    : -1;
            }
        }
    }

    if (tp) {
        const auto t_wait0 = (!is_prefill && debug_on("profile"))
                                 ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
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
            else check_expert_slots();  // the peer's token used this rank's streams, so its experts have run
            note_relay_wait(t_wait0);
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
    // Declare borrowed chunked-prefill transient scratch BEFORE `try` so `catch -> fail() -> drain_streams()`
    // finishes all in-flight kernels/DMAs before detaching and freeing the temporary buffer.
    struct ChunkedExtScratchGuard {
        MixedExpertCache * cache = nullptr;
        cudaStream_t s_main = nullptr;
        cudaStream_t s_miss = nullptr;
        NemoChonkAlloc mem;
        bool attached = false;
        void try_attach(size_t sb, int sl) {
            void * p_scr = nullptr;
            if (cudaMalloc(&p_scr, sb) == cudaSuccess && p_scr) {
                mem.reset(p_scr);
                cache->attach_external_transient_scratch(p_scr, sb, sl);
                attached = (cache->transient_scratch_slots() >= 2);
                if (!attached) mem.reset();
            } else {
                (void)cudaGetLastError();
            }
        }
        void detach() {
            if (!attached || !cache) return;
            if (s_miss && s_miss != s_main)
                nemochonk_check(cudaStreamSynchronize(s_miss), "draining chunked scratch miss stream");
            if (s_main)
                nemochonk_check(cudaStreamSynchronize(s_main), "draining chunked scratch stream");
            cache->detach_external_transient_scratch();
            attached = false;
            mem.reset();
        }
        ~ChunkedExtScratchGuard() noexcept {
            if (attached && cache) {
                if (s_miss && s_miss != s_main) (void)cudaStreamSynchronize(s_miss);
                if (s_main) (void)cudaStreamSynchronize(s_main);
                cache->detach_external_transient_scratch();
            }
        }
    } chunked_scr_guard{bank.get(), s(), bank_miss_stream, {}, false};
    try {
        if (!is_prefill && !capture && !ingest_mtp && n == 1) {
            uint32_t next = 0;
            if (try_run_decode_graph(ids, pos, n, sample, /*save_verify=*/false,
                                     need_logits_on_rank0, client, &next)) {
                return next;
            }
        }
        ensure_kv_mapped(pos + n);
        if (is_prefill && n > kNemoChonkCpuSmallMax && !capture &&
            can_borrow_ext_scratch() && has_ready_partial_trunk_bank()) {
            const size_t pad = sw_borrow_pad(uint32_t(pos + n), /*protect_unbuilt_tiers=*/true);
            auto pick_slots = [&]() {
                return nemochonk_borrow_ext_scratch_slots(
                    sw_transient_slots, uint64_t(max_moe_slot_bytes), uint64_t(device_free_bytes()), uint64_t(pad));
            };
            int sl = pick_slots();
            if (sl < 2) {
                trim_cuda_mempool();
                sl = pick_slots();
            }
            if (sl >= 2) {
                const size_t sb = size_t(nemochonk_super_ext_scratch_bytes(sl, uint64_t(max_moe_slot_bytes)));
                chunked_scr_guard.try_attach(sb, sl);
            }
        }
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
                auto emit_head = [&]() {
                    nemochonk_cuda::hc_read_rmsnorm(last_stream, hc_head_read, output_norm, x_buf,
                                                    head_h ? input_half : nullptr, H, cfg.rms_eps, 1, s(),
                                                    (mtp.loaded && !is_prefill) ? mtp.h_prev_last : nullptr);
                    if (capture) {
                        nemochonk_check(cudaMemcpyAsync(capture + size_t(cfg.n_layer - 1) * size_t(H), x_buf,
                                                        size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, s()),
                                        "capturing final norm");
                    }
                    if (sample) project_head_rows(x_buf, head_h ? input_half : nullptr, scores, 1);
                };
                if (!is_prefill && !capture && !ingest_mtp && sample && n == 1 && pos > 0 &&
                    layer_graphs_enabled() && !graph_trace_on() &&
                    a8_dense_ws_fits(head, 1, a8_dense_ws, a8_dense_ws_bytes)) {
                    const auto hkey = DecodeGraphState::make_key(mtp.loaded ? DecodeGraphState::kLgMtpHOut : 0u);
                    (void)run_layer_graph(decode_graphs.head_graphs[0], hkey, 0u, emit_head, emit_head);
                } else {
                    emit_head();
                }
            }
            if (mtp.loaded && ingest_mtp) {
                mtp_ingest_prefill(ids, pos, n);
            }
        }
        if (sample) sample_tokens(1, uint32_t(pos + n), nullptr, &next, need_logits_on_rank0, client, is_prefill);
        else synchronize();
        chunked_scr_guard.detach();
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

        std::vector<uint32_t> graphed_next(size_t(n), 0u);
        if (try_run_decode_graph(ids, pos, n, /*sample=*/true, /*save_verify=*/true,
                                 /*need_logits_on_rank0=*/false, client, graphed_next.data())) {
            for (int t = 0; t < n; ++t) next_out[t] = graphed_next[size_t(t)];
            return;
        }

        run_trunk(ids, pos, n, /*is_prefill=*/false, /*save_verify=*/true, nullptr);

        if (hi == cfg.n_layer) {
            const int H = cfg.hidden;
            const bool head_h = mat_wants_half(head, n);
            auto emit_vhead = [&]() {
                nemochonk_cuda::hc_read_rmsnorm(streams_buf, hc_head_read, output_norm, x_buf,
                                                head_h ? input_half : nullptr, H, cfg.rms_eps, n, s(),
                                                mtp.loaded ? mtp.h_trunk_buf : nullptr);
                project_head_rows(x_buf, head_h ? input_half : nullptr, scores, n);
            };
            if (pos > 0 && n >= 1 && n <= kNemoChonkVerifyMax && layer_graphs_enabled() && !graph_trace_on() &&
                a8_dense_ws_fits(head, n, a8_dense_ws, a8_dense_ws_bytes)) {
                const auto hkey = DecodeGraphState::make_key(
                    DecodeGraphState::kLgSaveVerify | (mtp.loaded ? DecodeGraphState::kLgMtpHOut : 0u));
                (void)run_layer_graph(decode_graphs.head_graphs[size_t(n - 1)], hkey, 0u, emit_vhead, emit_vhead);
            } else {
                emit_vhead();
            }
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
            gdp_rollback_pending = true;
        }

        position = verify_pending.pos + uint32_t(k);
        verify_pending = VerifyPending{};
    } catch (...) {
        fail();
        throw;
    }
}

}  // namespace tqllm
