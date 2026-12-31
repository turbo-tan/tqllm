// GPU parity unit test for Gemma 4 CUDA kernels against CPU FP64 references.
// Registered with ctest label "gpu" (compile-only when GPUs are busy; run with `ctest -L gpu -R gemma4-kernels`).
#include "gemma4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using tqllm_gemma4::bf16;

void ck(cudaError_t e, const char * expr) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", expr, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CK(x) ck((x), #x)

bf16 f32_to_bf16(float f) {
    return __float2bfloat16_rn(f);
}

float bf16_to_f32(bf16 b) {
    return __bfloat162float(b);
}

double ref_gelu_tanh(double x) {
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    constexpr double kCoeff = 0.044715;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

void check_close(const char * name, const std::vector<float> & got, const std::vector<double> & ref, double tol) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
        std::exit(1);
    }
    double max_err = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite value at %zu\n", name, i);
            std::exit(1);
        }
        const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (err > max_err) {
            max_err = err;
            worst_i = i;
        }
    }
    if (max_err > tol) {
        std::fprintf(stderr, "FAIL %s: max_err=%.6g (tol=%.6g) at idx=%zu (got=%.6g ref=%.6g)\n",
                     name, max_err, tol, worst_i, static_cast<double>(got[worst_i]), ref[worst_i]);
        std::exit(1);
    }
    std::printf("PASS %-32s max_err=%.3e (tol=%.1e)\n", name, max_err, tol);
}

template <class T>
T * dalloc(size_t n) {
    T * p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

std::vector<bf16> rand_bf16(size_t n, std::mt19937 & rng, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<bf16> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = f32_to_bf16(dist(rng));
    }
    return out;
}

std::vector<float> rand_f32(size_t n, std::mt19937 & rng, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

void test_rmsnorm(std::mt19937 & rng, cudaStream_t stream) {
    const int rows = 5;
    const int dim = 1536;
    const float eps = 1e-6f;
    const auto hx = rand_bf16(static_cast<size_t>(rows) * dim, rng);
    const auto hw = rand_f32(dim, rng, 0.2f, 2.0f);

    bf16 * dx = dalloc<bf16>(hx.size());
    bf16 * dy = dalloc<bf16>(hx.size());
    float * dw = dalloc<float>(hw.size());
    CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));  // the copies are on this stream, the kernel on `stream`

    // 1. Scaled direct-weight RMSNorm (no +1.0 offset)
    tqllm_gemma4::rmsnorm_f32w(dx, dw, dy, rows, dim, eps, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<bf16> hy(hx.size());
    CK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(bf16), cudaMemcpyDeviceToHost));

    std::vector<float> got(hx.size());
    std::vector<double> ref(hx.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int j = 0; j < dim; ++j) {
            const double v = bf16_to_f32(hx[static_cast<size_t>(r) * dim + j]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / dim + eps);
        for (int j = 0; j < dim; ++j) {
            const size_t idx = static_cast<size_t>(r) * dim + j;
            got[idx] = bf16_to_f32(hy[idx]);
            ref[idx] = bf16_to_f32(hx[idx]) * inv * static_cast<double>(hw[j]);
        }
    }
    check_close("rmsnorm_f32w_direct", got, ref, 2.5e-2);

    // 2. Verify zero weight gives exact zero (proves NO +1.0 offset)
    CK(cudaMemset(dw, 0, hw.size() * sizeof(float)));
    CK(cudaDeviceSynchronize());  // cudaMemset may return before it has run; the kernel below is on another stream
    tqllm_gemma4::rmsnorm_f32w(dx, dw, dy, rows, dim, eps, stream);
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hy.data(), dy, hy.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < hy.size(); ++i) {
        got[i] = bf16_to_f32(hy[i]);
        ref[i] = 0.0;
    }
    check_close("rmsnorm_zero_weight_no_plus1", got, ref, 0.0);

    // 3. Unscaled RMSNorm (with_scale = false, v_norm) in place (y == x)
    tqllm_gemma4::rmsnorm_f32w(dx, nullptr, dx, rows, dim, eps, stream);
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hy.data(), dx, hy.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int j = 0; j < dim; ++j) {
            const double v = bf16_to_f32(hx[static_cast<size_t>(r) * dim + j]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / dim + eps);
        for (int j = 0; j < dim; ++j) {
            const size_t idx = static_cast<size_t>(r) * dim + j;
            got[idx] = bf16_to_f32(hy[idx]);
            ref[idx] = bf16_to_f32(hx[idx]) * inv;
        }
    }
    check_close("rmsnorm_unscaled_inplace", got, ref, 2.0e-2);

    CK(cudaFree(dx));
    CK(cudaFree(dy));
    CK(cudaFree(dw));
}

void test_geglu(std::mt19937 & rng, cudaStream_t stream) {
    const int rows = 3;
    const int n = 512;
    const size_t total = static_cast<size_t>(rows) * n;
    const auto hg = rand_bf16(total, rng, -3.0f, 3.0f);
    const auto hu = rand_bf16(total, rng, -2.0f, 2.0f);

    bf16 * dg = dalloc<bf16>(total);
    bf16 * du = dalloc<bf16>(total);
    bf16 * dy = dalloc<bf16>(total);
    __half * dxh = dalloc<__half>(total);
    CK(cudaMemcpy(dg, hg.data(), total * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(du, hu.data(), total * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));

    tqllm_gemma4::geglu(dg, du, dy, total, stream);
    tqllm_gemma4::geglu_rot128(dg, du, dxh, rows, n, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<bf16> hy(total);
    std::vector<__half> hxh(total);
    CK(cudaMemcpy(hy.data(), dy, total * sizeof(bf16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hxh.data(), dxh, total * sizeof(__half), cudaMemcpyDeviceToHost));

    std::vector<float> got(total);
    std::vector<double> ref(total);
    for (size_t i = 0; i < total; ++i) {
        got[i] = bf16_to_f32(hy[i]);
        ref[i] = ref_gelu_tanh(bf16_to_f32(hg[i])) * bf16_to_f32(hu[i]);
    }
    check_close("geglu_pytorch_tanh", got, ref, 3.0e-2);

    // CPU reference for TQ4 128-element Hadamard rotation of BF16-rounded geglu output
    const uint32_t s1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
    std::vector<float> got_rot(total);
    std::vector<double> ref_rot(total);
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < n; c += 128) {
            double blk[128];
            for (int j = 0; j < 128; ++j) {
                const size_t idx = static_cast<size_t>(r) * n + c + j;
                double v = bf16_to_f32(hy[idx]);
                if ((s1[j / 32] >> (j % 32)) & 1u) {
                    v = -v;
                }
                blk[j] = v;
            }
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += 2 * len) {
                    for (int j = 0; j < len; ++j) {
                        const double a = blk[i + j];
                        const double b = blk[i + j + len];
                        blk[i + j] = a + b;
                        blk[i + j + len] = a - b;
                    }
                }
            }
            for (int j = 0; j < 128; ++j) {
                const size_t idx = static_cast<size_t>(r) * n + c + j;
                got_rot[idx] = __half2float(hxh[idx]);
                ref_rot[idx] = blk[j] * inv_sqrt128;
            }
        }
    }
    check_close("geglu_rot128", got_rot, ref_rot, 2.0e-2);

    CK(cudaFree(dg));
    CK(cudaFree(du));
    CK(cudaFree(dy));
    CK(cudaFree(dxh));
}

void test_proportional_rope_and_kv_prep(std::mt19937 & rng, cudaStream_t stream) {
    const int rows = 3;
    const int heads = 4;
    const int head_dim = 512;
    const int half = head_dim / 2;
    const int pos0 = 17;
    const float freq_base = 1000000.0f;
    const float eps = 1e-6f;

    // Proportional RoPE: rotate first 64 pairs (25% of 512), leave remaining 192 pairs unrotated (+inf freq_factor)
    std::vector<float> hff(half, std::numeric_limits<float>::infinity());
    for (int d = 0; d < 64; ++d) {
        hff[d] = (d % 2 == 0) ? 1.0f : 1.25f;
    }
    const auto hq_in = rand_bf16(static_cast<size_t>(rows) * heads * head_dim, rng);
    const auto hqw = rand_f32(head_dim, rng, 0.5f, 1.5f);

    bf16 * dq = dalloc<bf16>(hq_in.size());
    float * dff = dalloc<float>(half);
    float * dqw = dalloc<float>(head_dim);
    int * dpos = dalloc<int>(1);
    CK(cudaMemcpy(dq, hq_in.data(), hq_in.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dff, hff.data(), hff.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqw, hqw.data(), hqw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));

    tqllm_gemma4::prep_q_norm_rope(dq, dqw, rows, heads, head_dim, dpos, eps, freq_base, dff, head_dim, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<bf16> hq_out(hq_in.size());
    CK(cudaMemcpy(hq_out.data(), dq, hq_out.size() * sizeof(bf16), cudaMemcpyDeviceToHost));

    std::vector<float> got(hq_in.size());
    std::vector<double> ref(hq_in.size());
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(r) * heads + h) * head_dim;
            double ss = 0.0;
            for (int i = 0; i < head_dim; ++i) {
                const double v = bf16_to_f32(hq_in[base + i]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / head_dim + eps);
            for (int d = 0; d < half; ++d) {
                const double x0 = bf16_to_f32(hq_in[base + d]) * inv * hqw[d];
                const double x1 = bf16_to_f32(hq_in[base + d + half]) * inv * hqw[d + half];
                const double ff = hff[d];
                const double ang = std::isfinite(ff)
                                       ? (static_cast<double>(pos0 + r) *
                                          std::pow(static_cast<double>(freq_base), -2.0 * d / head_dim) / ff)
                                       : 0.0;
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                ref[base + d] = x0 * c - x1 * s;
                ref[base + d + half] = x1 * c + x0 * s;
                got[base + d] = bf16_to_f32(hq_out[base + d]);
                got[base + d + half] = bf16_to_f32(hq_out[base + d + half]);
            }
        }
    }
    check_close("prep_q_norm_rope_proportional", got, ref, 2.5e-2);

    // Test k_eq_v prep_kv_write (v_raw == k_raw): K gets k_norm + RoPE, V gets unscaled v_norm without RoPE
    const int kv_cap = 8;
    const size_t cache_elems = static_cast<size_t>(kv_cap) * heads * head_dim;
    bf16 * dkc = dalloc<bf16>(cache_elems);
    bf16 * dvc = dalloc<bf16>(cache_elems);
    CK(cudaMemcpy(dq, hq_in.data(), hq_in.size() * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));

    tqllm_gemma4::prep_kv_write(dq, dq, dqw, dkc, dvc, rows, heads, head_dim, dpos, kv_cap, eps, freq_base, dff,
                                head_dim, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<bf16> hkc(cache_elems);
    std::vector<bf16> hvc(cache_elems);
    CK(cudaMemcpy(hkc.data(), dkc, cache_elems * sizeof(bf16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hvc.data(), dvc, cache_elems * sizeof(bf16), cudaMemcpyDeviceToHost));

    std::vector<float> got_k(hq_in.size()), got_v(hq_in.size());
    std::vector<double> ref_v(hq_in.size());
    for (int r = 0; r < rows; ++r) {
        const int slot = (pos0 + r) % kv_cap;
        for (int h = 0; h < heads; ++h) {
            const size_t src_b = (static_cast<size_t>(r) * heads + h) * head_dim;
            const size_t dst_b = (static_cast<size_t>(slot) * heads + h) * head_dim;
            double ss = 0.0;
            for (int i = 0; i < head_dim; ++i) {
                const double v = bf16_to_f32(hq_in[src_b + i]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / head_dim + eps);
            for (int i = 0; i < head_dim; ++i) {
                got_k[src_b + i] = bf16_to_f32(hkc[dst_b + i]);
                got_v[src_b + i] = bf16_to_f32(hvc[dst_b + i]);
                ref_v[src_b + i] = bf16_to_f32(hq_in[src_b + i]) * inv;
            }
        }
    }
    check_close("prep_kv_write_keqv_k_rope", got_k, ref, 2.5e-2);
    check_close("prep_kv_write_keqv_v_unscaled", got_v, ref_v, 2.0e-2);

    CK(cudaFree(dq));
    CK(cudaFree(dff));
    CK(cudaFree(dqw));
    CK(cudaFree(dpos));
    CK(cudaFree(dkc));
    CK(cudaFree(dvc));
}

void test_ple_and_softcap(std::mt19937 & rng, cudaStream_t stream) {
    const int rows = 4;
    const int n_layer = 6;
    const int ple_dim = 256;
    const int n_embd = 1536;
    const float eps = 1e-6f;
    const size_t ple_total = static_cast<size_t>(rows) * n_layer * ple_dim;

    const auto h_mproj = rand_bf16(ple_total, rng);
    const auto h_tok = rand_bf16(ple_total, rng);
    const auto h_pnorm = rand_f32(ple_dim, rng, 0.5f, 1.5f);

    bf16 * d_mproj = dalloc<bf16>(ple_total);
    bf16 * d_tok = dalloc<bf16>(ple_total);
    float * d_pnorm = dalloc<float>(ple_dim);
    bf16 * d_out = dalloc<bf16>(ple_total);
    CK(cudaMemcpy(d_mproj, h_mproj.data(), ple_total * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, h_tok.data(), ple_total * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pnorm, h_pnorm.data(), ple_dim * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));

    tqllm_gemma4::ple_prepare_inputs(d_mproj, d_tok, d_pnorm, d_out, rows, n_layer, ple_dim, n_embd, eps, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<bf16> h_out(ple_total);
    CK(cudaMemcpy(h_out.data(), d_out, ple_total * sizeof(bf16), cudaMemcpyDeviceToHost));

    std::vector<float> got(ple_total);
    std::vector<double> ref(ple_total);
    const double proj_scale = 1.0 / std::sqrt(static_cast<double>(n_embd));
    const double tok_scale = std::sqrt(static_cast<double>(ple_dim));
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    for (int l = 0; l < n_layer; ++l) {
        for (int r = 0; r < rows; ++r) {
            const size_t in_b = (static_cast<size_t>(r) * n_layer + l) * ple_dim;
            const size_t out_b = (static_cast<size_t>(l) * rows + r) * ple_dim;
            double ss = 0.0;
            for (int d = 0; d < ple_dim; ++d) {
                const double v = bf16_to_f32(h_mproj[in_b + d]) * proj_scale;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / ple_dim + eps);
            for (int d = 0; d < ple_dim; ++d) {
                const double pn = (bf16_to_f32(h_mproj[in_b + d]) * proj_scale) * inv * h_pnorm[d];
                const double tv = bf16_to_f32(h_tok[in_b + d]) * tok_scale;
                ref[out_b + d] = (pn + tv) * inv_sqrt2;
                got[out_b + d] = bf16_to_f32(h_out[out_b + d]);
            }
        }
    }
    check_close("ple_prepare_inputs", got, ref, 1.2e-1);

    // PLE combine residual + layer_output_scale
    const size_t h_elems = static_cast<size_t>(rows) * n_embd;
    const auto h_res = rand_bf16(h_elems, rng);
    const auto h_proj = rand_bf16(h_elems, rng);
    const auto h_postw = rand_f32(n_embd, rng, 0.5f, 1.5f);
    const float out_scale = 0.73f;

    bf16 * d_res = dalloc<bf16>(h_elems);
    bf16 * d_proj = dalloc<bf16>(h_elems);
    float * d_postw = dalloc<float>(n_embd);
    CK(cudaMemcpy(d_res, h_res.data(), h_elems * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_proj, h_proj.data(), h_elems * sizeof(bf16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_postw, h_postw.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));

    tqllm_gemma4::ple_combine_residual(d_res, d_proj, d_postw, rows, n_embd, eps, out_scale, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<bf16> h_res_out(h_elems);
    CK(cudaMemcpy(h_res_out.data(), d_res, h_elems * sizeof(bf16), cudaMemcpyDeviceToHost));

    std::vector<float> got_c(h_elems);
    std::vector<double> ref_c(h_elems);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int j = 0; j < n_embd; ++j) {
            const double v = bf16_to_f32(h_proj[static_cast<size_t>(r) * n_embd + j]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / n_embd + eps);
        for (int j = 0; j < n_embd; ++j) {
            const size_t idx = static_cast<size_t>(r) * n_embd + j;
            const double pn = bf16_to_f32(h_proj[idx]) * inv * h_postw[j];
            ref_c[idx] = (bf16_to_f32(h_res[idx]) + pn) * out_scale;
            got_c[idx] = bf16_to_f32(h_res_out[idx]);
        }
    }
    check_close("ple_combine_residual_scaled", got_c, ref_c, 3.0e-2);

    // Logit softcapping (softcap = 30.0)
    const int n_logits = 4096;
    const float softcap = 30.0f;
    const auto h_log = rand_f32(n_logits, rng, -90.0f, 90.0f);
    float * d_log = dalloc<float>(n_logits);
    CK(cudaMemcpy(d_log, h_log.data(), n_logits * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    tqllm_gemma4::logit_softcap(d_log, n_logits, softcap, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<float> got_l(n_logits);
    CK(cudaMemcpy(got_l.data(), d_log, n_logits * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<double> ref_l(n_logits);
    for (int i = 0; i < n_logits; ++i) {
        ref_l[i] = static_cast<double>(softcap) * std::tanh(static_cast<double>(h_log[i]) / softcap);
    }
    check_close("logit_softcap_30", got_l, ref_l, 1.0e-5);

    CK(cudaFree(d_mproj));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_pnorm));
    CK(cudaFree(d_out));
    CK(cudaFree(d_res));
    CK(cudaFree(d_proj));
    CK(cudaFree(d_postw));
    CK(cudaFree(d_log));
}

void test_attention_swa_and_splitk(std::mt19937 & rng, cudaStream_t stream) {
    // Case A: SWA ring-buffer prefill (head_dim=256, sliding_window=4, kv_cap=8, pos0=7, rows=3)
    {
        const int rows = 3;
        const int n_head = 8;
        const int n_head_kv = 2;
        const int head_dim = 256;
        const int kv_cap = 8;
        const int swa = 4;
        const int pos0 = 7;
        const float scale = 1.0f;

        const auto hq = rand_bf16(static_cast<size_t>(rows) * n_head * head_dim, rng, -0.3f, 0.3f);
        const auto hkc = rand_bf16(static_cast<size_t>(kv_cap) * n_head_kv * head_dim, rng, -0.3f, 0.3f);
        const auto hvc = rand_bf16(static_cast<size_t>(kv_cap) * n_head_kv * head_dim, rng, -0.5f, 0.5f);

        bf16 * dq = dalloc<bf16>(hq.size());
        bf16 * dkc = dalloc<bf16>(hkc.size());
        bf16 * dvc = dalloc<bf16>(hvc.size());
        bf16 * dout = dalloc<bf16>(hq.size());
        int * dpos = dalloc<int>(1);
        CK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkc, hkc.data(), hkc.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvc, hvc.data(), hvc.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(cudaStreamPerThread));

        tqllm_gemma4::attention_swa(dq, dkc, dvc, dout, rows, n_head, n_head_kv, head_dim, dpos, kv_cap, swa, scale,
                                    nullptr, 0, pos0 + rows, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<bf16> hout(hq.size());
        CK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(bf16), cudaMemcpyDeviceToHost));

        std::vector<float> got(hq.size());
        std::vector<double> ref(hq.size(), 0.0);
        for (int r = 0; r < rows; ++r) {
            const int q_pos = pos0 + r;
            const int k_start = std::max(0, q_pos + 1 - swa);
            for (int h = 0; h < n_head; ++h) {
                const int kv_h = (h * n_head_kv) / n_head;
                const size_t q_off = (static_cast<size_t>(r) * n_head + h) * head_dim;
                std::vector<double> scores;
                double m = -1e300;
                for (int kp = k_start; kp <= q_pos; ++kp) {
                    const int slot = kp % kv_cap;
                    const size_t k_off = (static_cast<size_t>(slot) * n_head_kv + kv_h) * head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(bf16_to_f32(hq[q_off + d])) * bf16_to_f32(hkc[k_off + d]);
                    }
                    scores.push_back(dot * scale);
                    m = std::max(m, dot * scale);
                }
                double l = 0.0;
                for (double & s : scores) {
                    s = std::exp(s - m);
                    l += s;
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int kp = k_start; kp <= q_pos; ++kp) {
                        const int slot = kp % kv_cap;
                        const size_t v_off = (static_cast<size_t>(slot) * n_head_kv + kv_h) * head_dim;
                        acc += scores[static_cast<size_t>(kp - k_start)] * bf16_to_f32(hvc[v_off + d]);
                    }
                    ref[q_off + d] = acc / l;
                    got[q_off + d] = bf16_to_f32(hout[q_off + d]);
                }
            }
        }
        check_close("attention_swa_ring_prefill_256", got, ref, 1.5e-2);

        CK(cudaFree(dq));
        CK(cudaFree(dkc));
        CK(cudaFree(dvc));
        CK(cudaFree(dout));
        CK(cudaFree(dpos));
    }

    // Case B: Global decode split-K (head_dim=512, sliding_window=0, seq=300, rows=1)
    {
        const int n_head = 8;
        const int n_head_kv = 2;
        const int head_dim = 512;
        const int seq = 300;
        const int pos0 = seq - 1;
        const int max_splits = 16;
        const float scale = 1.0f;

        const auto hq = rand_bf16(static_cast<size_t>(n_head) * head_dim, rng, -0.2f, 0.2f);
        const auto hkc = rand_bf16(static_cast<size_t>(seq) * n_head_kv * head_dim, rng, -0.2f, 0.2f);
        const auto hvc = rand_bf16(static_cast<size_t>(seq) * n_head_kv * head_dim, rng, -0.5f, 0.5f);

        bf16 * dq = dalloc<bf16>(hq.size());
        bf16 * dkc = dalloc<bf16>(hkc.size());
        bf16 * dvc = dalloc<bf16>(hvc.size());
        bf16 * dout = dalloc<bf16>(hq.size());
        float * dpart = dalloc<float>(tqllm_gemma4::attention_swa_split_floats(n_head, head_dim, max_splits));
        int * dpos = dalloc<int>(1);
        CK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkc, hkc.data(), hkc.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvc, hvc.data(), hvc.size() * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(cudaStreamPerThread));

        tqllm_gemma4::attention_swa(dq, dkc, dvc, dout, 1, n_head, n_head_kv, head_dim, dpos, seq, 0, scale, dpart,
                                    max_splits, seq, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<bf16> hout(hq.size());
        CK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(bf16), cudaMemcpyDeviceToHost));

        std::vector<float> got(hq.size());
        std::vector<double> ref(hq.size(), 0.0);
        for (int h = 0; h < n_head; ++h) {
            const int kv_h = (h * n_head_kv) / n_head;
            const size_t q_off = static_cast<size_t>(h) * head_dim;
            std::vector<double> scores(seq);
            double m = -1e300;
            for (int kp = 0; kp < seq; ++kp) {
                const size_t k_off = (static_cast<size_t>(kp) * n_head_kv + kv_h) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(bf16_to_f32(hq[q_off + d])) * bf16_to_f32(hkc[k_off + d]);
                }
                scores[kp] = dot * scale;
                m = std::max(m, scores[kp]);
            }
            double l = 0.0;
            for (double & s : scores) {
                s = std::exp(s - m);
                l += s;
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int kp = 0; kp < seq; ++kp) {
                    const size_t v_off = (static_cast<size_t>(kp) * n_head_kv + kv_h) * head_dim;
                    acc += scores[kp] * bf16_to_f32(hvc[v_off + d]);
                }
                ref[q_off + d] = acc / l;
                got[q_off + d] = bf16_to_f32(hout[q_off + d]);
            }
        }
        check_close("attention_global_splitk_512", got, ref, 1.5e-2);

        CK(cudaFree(dq));
        CK(cudaFree(dkc));
        CK(cudaFree(dvc));
        CK(cudaFree(dout));
        CK(cudaFree(dpart));
        CK(cudaFree(dpos));
    }
}

void test_attention_swa_d_k_min_pos(std::mt19937 & rng, cudaStream_t stream) {
    // Pure sizing helper checks: host k_min_pos reduces span in eager mode, 0 keeps graph bucket intact.
    if (tqllm_gemma4::attention_swa_effective_seq(200, 256, 0) != 200 ||
        tqllm_gemma4::attention_swa_effective_seq(200, 256, 190) != 10 ||
        tqllm_gemma4::attention_swa_effective_seq(600, 512, 0) != 512 ||
        tqllm_gemma4::attention_swa_effective_seq(600, 512, 580) != 20 ||
        tqllm_gemma4::attention_swa_effective_seq(100, 256, 100) != 100 ||
        tqllm_gemma4::attention_swa_effective_seq(100, 256, 150) != 100) {
        std::fprintf(stderr, "FAIL attention_swa_effective_seq helper check\n");
        std::exit(1);
    }
    std::printf("PASS %-32s\n", "attention_swa_effective_seq");

    auto run_case = [&](const char * name, int rows, int n_head, int n_head_kv, int head_dim, int kv_cap,
                        int swa, int pos0, int max_splits, int host_k_min, int dev_k_min,
                        bool poison_prefix, bool expect_split_untouched, bool check_split_written) {
        const float scale = 1.0f;
        const size_t q_elems = static_cast<size_t>(rows) * n_head * head_dim;
        const size_t kv_elems = static_cast<size_t>(kv_cap) * n_head_kv * head_dim;
        const auto hq = rand_bf16(q_elems, rng, -0.25f, 0.25f);
        auto hkc = rand_bf16(kv_elems, rng, -0.25f, 0.25f);
        auto hvc = rand_bf16(kv_elems, rng, -0.5f, 0.5f);
        const auto hkc_clean = hkc;
        const auto hvc_clean = hvc;

        if (poison_prefix && dev_k_min > 0) {
            bf16 qnan;
            const uint16_t qnan_bits = 0x7fc0u;
            std::memcpy(&qnan, &qnan_bits, sizeof(qnan));
            for (int kp = 0; kp < dev_k_min && kp < kv_cap; ++kp) {
                const size_t off = static_cast<size_t>(kp) * n_head_kv * head_dim;
                for (int i = 0; i < n_head_kv * head_dim; ++i) {
                    hkc[off + i] = qnan;
                    hvc[off + i] = qnan;
                }
            }
        }

        bf16 * dq = dalloc<bf16>(q_elems);
        bf16 * dkc = dalloc<bf16>(kv_elems);
        bf16 * dvc = dalloc<bf16>(kv_elems);
        bf16 * dout = dalloc<bf16>(q_elems);
        int * dpos = dalloc<int>(1);
        int * dmin = dalloc<int>(1);
        const size_t split_elems =
            (max_splits > 0) ? tqllm_gemma4::attention_swa_split_floats(n_head, head_dim, max_splits) : 0u;
        float * dpart = (split_elems > 0) ? dalloc<float>(split_elems) : nullptr;
        constexpr float kSentinel = 12345.0f;
        std::vector<float> hpart_init(split_elems, kSentinel);

        CK(cudaMemcpy(dq, hq.data(), q_elems * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dkc, hkc.data(), kv_elems * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvc, hvc.data(), kv_elems * sizeof(bf16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dmin, &dev_k_min, sizeof(int), cudaMemcpyHostToDevice));
        if (dpart) CK(cudaMemcpy(dpart, hpart_init.data(), split_elems * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(cudaStreamPerThread));

        tqllm_gemma4::attention_swa(dq, dkc, dvc, dout, rows, n_head, n_head_kv, head_dim, dpos, kv_cap, swa,
                                    scale, dpart, max_splits, pos0 + rows, stream, host_k_min, dmin);
        CK(cudaStreamSynchronize(stream));

        std::vector<bf16> hout(q_elems);
        CK(cudaMemcpy(hout.data(), dout, q_elems * sizeof(bf16), cudaMemcpyDeviceToHost));
        if (dpart && (expect_split_untouched || check_split_written)) {
            std::vector<float> hpart(split_elems);
            CK(cudaMemcpy(hpart.data(), dpart, split_elems * sizeof(float), cudaMemcpyDeviceToHost));
            bool any_changed = false;
            for (float v : hpart) {
                if (v != kSentinel) {
                    any_changed = true;
                    break;
                }
            }
            if (expect_split_untouched && any_changed) {
                std::fprintf(stderr, "FAIL %s: expected direct path (split_part untouched), but split_p1 ran\n", name);
                std::exit(1);
            }
            if (check_split_written && !any_changed) {
                std::fprintf(stderr, "FAIL %s: expected split-K path (split_part written), but stayed untouched\n",
                             name);
                std::exit(1);
            }
        }

        std::vector<float> got(q_elems);
        std::vector<double> ref(q_elems, 0.0);
        for (int r = 0; r < rows; ++r) {
            const int q_pos = pos0 + r;
            int k_start = (swa > 0 && q_pos + 1 > swa) ? (q_pos + 1 - swa) : 0;
            const int eff_min = (dev_k_min > 0 && q_pos >= dev_k_min) ? dev_k_min : 0;
            if (eff_min > k_start) k_start = eff_min;
            for (int h = 0; h < n_head; ++h) {
                const int kv_h = (h * n_head_kv) / n_head;
                const size_t q_off = (static_cast<size_t>(r) * n_head + h) * head_dim;
                std::vector<double> scores;
                double m = -1e300;
                for (int kp = k_start; kp <= q_pos; ++kp) {
                    const int slot = kp % kv_cap;
                    const size_t k_off = (static_cast<size_t>(slot) * n_head_kv + kv_h) * head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(bf16_to_f32(hq[q_off + d])) * bf16_to_f32(hkc_clean[k_off + d]);
                    }
                    scores.push_back(dot * scale);
                    m = std::max(m, dot * scale);
                }
                double l = 0.0;
                for (double & s : scores) {
                    s = std::exp(s - m);
                    l += s;
                }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int kp = k_start; kp <= q_pos; ++kp) {
                        const int slot = kp % kv_cap;
                        const size_t v_off = (static_cast<size_t>(slot) * n_head_kv + kv_h) * head_dim;
                        acc += scores[static_cast<size_t>(kp - k_start)] * bf16_to_f32(hvc_clean[v_off + d]);
                    }
                    ref[q_off + d] = acc / l;
                    got[q_off + d] = bf16_to_f32(hout[q_off + d]);
                }
            }
        }
        check_close(name, got, ref, 1.5e-2);

        CK(cudaFree(dq));
        CK(cudaFree(dkc));
        CK(cudaFree(dvc));
        CK(cudaFree(dout));
        CK(cudaFree(dpos));
        CK(cudaFree(dmin));
        if (dpart) CK(cudaFree(dpart));
    };

    // Fast GQA decode direct (HD=256 and HD=512, effective_seq <= 64) with qNaN-poisoned prefix < d_k_min_pos.
    run_case("swa_dmin_dec_gqa_direct_256", 1, 8, 2, 256, 128, 64, 80, 16, 0, 68, true, true, false);
    run_case("swa_dmin_dec_gqa_direct_512", 1, 8, 2, 512, 128, 64, 80, 16, 0, 70, true, true, false);
    // Fast GQA decode split-K (HD=256 and HD=512, effective_seq > 64) with qNaN-poisoned prefix < d_k_min_pos.
    run_case("swa_dmin_dec_gqa_split_256", 1, 8, 2, 256, 256, 256, 199, 16, 0, 96, true, false, true);
    run_case("swa_dmin_dec_gqa_split_512", 1, 8, 2, 512, 256, 0, 199, 16, 0, 80, true, false, true);
    // Generic split-K decode (HD=64, effective_seq > 128 -> attention_swa_split_p1_k) with qNaN prefix.
    run_case("swa_dmin_dec_split_p1_64", 1, 8, 2, 64, 256, 256, 199, 16, 0, 100, true, false, true);
    // Generic split-K decode with short suffix (n_keys < n_splits -> empty-split early return in split_p1_k).
    run_case("swa_dmin_dec_split_p1_empty_64", 1, 8, 2, 64, 256, 256, 199, 16, 0, 198, true, false, true);
    // Fast GQA prefill (HD=256 and HD=512) with qNaN prefix < d_k_min_pos, plus block-straddling non-poisoned case.
    run_case("swa_dmin_prefill_gqa_256", 6, 8, 2, 256, 192, 128, 120, 0, 0, 120, true, false, false);
    run_case("swa_dmin_prefill_gqa_straddle", 5, 8, 2, 256, 192, 128, 119, 0, 0, 120, false, false, false);
    run_case("swa_dmin_prefill_gqa_512", 4, 8, 2, 512, 128, 0, 70, 0, 0, 64, true, false, false);
    // Eager sizing hint vs graph mode: same d_k_min_pos=190, host hint=190 keeps direct path (split_part untouched),
    // host hint=0 preserves split-K topology (split_part written) while still masking qNaN prefix < 190.
    run_case("swa_dmin_eager_hint_direct_256", 1, 8, 2, 256, 256, 256, 199, 16, 190, 190, true, true, false);
    run_case("swa_dmin_graph_zero_split_256", 1, 8, 2, 256, 256, 256, 199, 16, 0, 190, true, false, true);
}

void test_argmax(cudaStream_t stream) {
    const int n = 262144;
    std::vector<float> h(n, -10.0f);
    h[12345] = 7.25f;
    h[99999] = 7.25f;  // tie: lowest index (12345) must win

    float * dx = dalloc<float>(n);
    uint32_t * dout = dalloc<uint32_t>(1);
    CK(cudaMemcpy(dx, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    tqllm_gemma4::argmax_f32(dx, n, dout, stream);
    CK(cudaStreamSynchronize(stream));
    uint32_t got = 0;
    CK(cudaMemcpy(&got, dout, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got != 12345u) {
        std::fprintf(stderr, "FAIL argmax_f32_tie: got=%u expected=12345\n", got);
        std::exit(1);
    }
    std::printf("PASS %-32s idx=%u\n", "argmax_f32_tie_262k", got);
    CK(cudaFree(dx));
    CK(cudaFree(dout));
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_rmsnorm(rng, stream);
    test_geglu(rng, stream);
    test_proportional_rope_and_kv_prep(rng, stream);
    test_ple_and_softcap(rng, stream);
    test_attention_swa_and_splitk(rng, stream);
    test_attention_swa_d_k_min_pos(rng, stream);
    test_argmax(stream);

    CK(cudaStreamDestroy(stream));
    std::printf("gemma4-kernels: all parity tests passed\n");
    return 0;
}
