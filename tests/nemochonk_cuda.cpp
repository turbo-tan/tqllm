// GPU kernel unit tests for NemoChonk:
//   - Wide Residual 3-stream init / read+RMSNorm / write (diagonal & general 3x3)
//   - Clamped squared-ReLU (F32 & BF16->FP16)
//   - Router top-K (score-space & logit-space bias, tie-break, renorm * scale)
//   - GDP Conv1d + 3-Householder Recurrence on EXACT production shape (H=24, dk=128, dv=64, R=3)
//   - DSA Lightning Indexer (with tied scores) + Dense/Sparse NoPE MQA (n_head=16, head_dim=256, idx_dim=128)
//   - 2-matrix HostTierCpuExec ClampedReluSqr MXFP4 parity vs FP32 reference
#include "common_kernels.cuh"
#include "dequant.hpp"
#include "device_caps.hpp"
#include "gguf.hpp"
#include "host_tier_cpu_exec.hpp"
#include "moe_common.cuh"
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_plan.hpp"
#include "nemochonk_super_work.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <vector>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

using namespace tqllm;
using namespace tqllm::nemochonk_cuda;
using nemochonk_cuda_test::DevBuf;
using nemochonk_cuda_test::max_diff;
using nemochonk_cuda_test::Rng;

namespace {

void test_wide_residual_and_clamped_relu() {
    Rng rng;
    const int T = 4, S = 3, H = 256;
    const auto emb = rng.vec(size_t(T * H), 1.0f);
    const auto w_read = rng.vec(S, 0.8f);
    const auto w_write = rng.vec(S, 0.8f);
    const auto mix = rng.vec(size_t(S * S), 0.5f);
    auto norm_w = rng.vec(H, 0.2f);
    for (float & x : norm_w) x += 1.0f;
    const auto upd = rng.vec(size_t(T * H), 0.5f);

    // CPU oracle
    std::vector<float> streams(size_t(T * S * H));
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < S; ++s)
            std::memcpy(streams.data() + (t * S + s) * H, emb.data() + t * H, size_t(H) * 4);
    std::vector<float> ref_read(size_t(T * H));
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s) acc += w_read[size_t(s)] * streams[size_t((t * S + s) * H + d)];
            ref_read[size_t(t * H + d)] = acc;
            ss += double(acc) * double(acc);
        }
        const float inv = float(1.0 / std::sqrt(ss / double(H) + 1e-5));
        for (int d = 0; d < H; ++d) ref_read[size_t(t * H + d)] *= inv * norm_w[size_t(d)];
    }
    std::vector<float> ref_streams = streams;
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < H; ++d) {
            float tmp[3];
            for (int s = 0; s < S; ++s) {
                float acc = w_write[size_t(s)] * upd[size_t(t * H + d)];
                for (int k = 0; k < S; ++k) acc += mix[size_t(s * S + k)] * ref_streams[size_t((t * S + k) * H + d)];
                tmp[s] = acc;
            }
            for (int s = 0; s < S; ++s) ref_streams[size_t((t * S + s) * H + d)] = tmp[s];
        }
    }

    DevBuf<float> d_emb(emb.size()), d_st(streams.size()), d_wr(S), d_ww(S), d_mix(S * S), d_nw(H), d_out(T * H), d_upd(T * H);
    d_emb.upload(emb); d_wr.upload(w_read); d_ww.upload(w_write); d_mix.upload(mix); d_nw.upload(norm_w); d_upd.upload(upd);

    hc_init_streams(d_emb.p, d_st.p, S, H, T, nullptr);
    hc_read_rmsnorm(d_st.p, d_wr.p, d_nw.p, d_out.p, nullptr, H, 1e-5f, T, nullptr);
    hc_write_inplace(d_st.p, d_upd.p, d_mix.p, d_ww.p, H, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    CHECK(max_diff(ref_read, d_out.download(ref_read.size())) < 1e-5);
    CHECK(max_diff(ref_streams, d_st.download(ref_streams.size())) < 1e-5);

    // Clamped ReLU^2 test (including negatives, moderate positives, and saturated large positives > 16)
    const std::vector<float> x = {-5.0f, -0.01f, 0.0f, 0.5f, 4.0f, 16.0f, 100.0f, 1000.0f};
    std::vector<float> ref_act(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] <= 0.0f) ref_act[i] = 0.0f;
        else { float c = 16.0f * std::tanh(x[i] / 16.0f); ref_act[i] = c * c; }
    }
    DevBuf<float> d_x(x.size()), d_act(x.size());
    d_x.upload(x);
    clamped_relu_sqr_f32(d_x.p, d_act.p, nullptr, int(x.size()), 16.0f, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(max_diff(ref_act, d_act.download(x.size())) < 1e-4);

    // split_2_f32 / split_4_f32 vec4 + scalar parity
    {
        const int sn = 5, w0 = 32, w1 = 64, w2 = 8, w3 = 24, tot = w0 + w1 + w2 + w3;
        const auto src = rng.vec(size_t(sn * tot), 1.0f);
        DevBuf<float> d_src(src.size()), d0(sn * w0), d1(sn * w1), d2(sn * w2), d3(sn * w3);
        d_src.upload(src);
        split_4_f32(d_src.p, d0.p, w0, d1.p, w1, d2.p, w2, d3.p, w3, sn, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto g0 = d0.download(size_t(sn * w0)), g1 = d1.download(size_t(sn * w1)),
                   g2 = d2.download(size_t(sn * w2)), g3 = d3.download(size_t(sn * w3));
        for (int t = 0; t < sn; ++t) {
            for (int i = 0; i < w0; ++i) CHECK(g0[size_t(t * w0 + i)] == src[size_t(t * tot + i)]);
            for (int i = 0; i < w1; ++i) CHECK(g1[size_t(t * w1 + i)] == src[size_t(t * tot + w0 + i)]);
            for (int i = 0; i < w2; ++i) CHECK(g2[size_t(t * w2 + i)] == src[size_t(t * tot + w0 + w1 + i)]);
            for (int i = 0; i < w3; ++i) CHECK(g3[size_t(t * w3 + i)] == src[size_t(t * tot + w0 + w1 + w2 + i)]);
        }
    }
    std::fprintf(stderr, "nemochonk-cuda: wide_residual + clamped_relu_sqr OK\n");
}

void test_router_topk() {
    Rng rng;
    const int T = 3, E = 512, K = 10;
    const auto logits = rng.vec(size_t(T * E), 2.0f);
    const auto bias = rng.vec(E, 0.2f);
    DevBuf<float> d_l(logits.size()), d_b(E), d_w(size_t(T * K));
    DevBuf<int> d_id(size_t(T * K));
    d_l.upload(logits); d_b.upload(bias);

    for (bool bias_on_logits : {false, true}) {
        tqllm_cuda::moe_common::route_sigmoid_topk(d_l.p, d_b.p, d_id.p, d_w.p, E, K, true, 3.16f, bias_on_logits, T, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto ids = d_id.download(size_t(T * K));
        const auto wts = d_w.download(size_t(T * K));
        for (int t = 0; t < T; ++t) {
            std::vector<float> probs(E), sel(E);
            std::vector<int> ord(E);
            for (int e = 0; e < E; ++e) {
                const float l = logits[size_t(t * E + e)];
                probs[size_t(e)] = 1.0f / (1.0f + std::exp(-l));
                sel[size_t(e)] = (bias_on_logits ? l : probs[size_t(e)]) + bias[size_t(e)];
                ord[size_t(e)] = e;
            }
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) {
                if (sel[size_t(a)] != sel[size_t(b)]) return sel[size_t(a)] > sel[size_t(b)];
                return a < b;
            });
            double ws = 0.0;
            for (int k = 0; k < K; ++k) ws += double(probs[size_t(ord[size_t(k)])]);
            for (int k = 0; k < K; ++k) {
                CHECK(ids[size_t(t * K + k)] == ord[size_t(k)]);
                const float exp_w = float(double(probs[size_t(ord[size_t(k)])]) / ws * 3.16);
                CHECK(std::fabs(wts[size_t(t * K + k)] - exp_w) < 1e-5f);
            }
        }
    }
    std::fprintf(stderr, "nemochonk-cuda: router_topk (E=512, K=10) OK\n");
}

void test_router_topk_nan_and_neginf() {
    const int T = 3, E = 128, K = 10;
    std::vector<float> logits(size_t(T * E), 0.0f);
    std::vector<float> bias(E, 0.0f);
    // Token 0: all NaN; Token 1: all -Inf; Token 2: 3 finite + rest -Inf/-FLT_MAX
    for (int e = 0; e < E; ++e) {
        logits[size_t(e)] = std::numeric_limits<float>::quiet_NaN();
        logits[size_t(E + e)] = -std::numeric_limits<float>::infinity();
        logits[size_t(2 * E + e)] = (e == 7 || e == 19 || e == 100) ? float(e) * 0.01f : -3.402823466e+38f;
    }
    DevBuf<float> d_l(logits.size()), d_b(E), d_w(size_t(T * K));
    DevBuf<int> d_id(size_t(T * K));
    d_l.upload(logits);
    d_b.upload(bias);
    tqllm_cuda::moe_common::route_sigmoid_topk(d_l.p, d_b.p, d_id.p, d_w.p, E, K, true, 3.16f, true, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const auto ids = d_id.download(size_t(T * K));
    const auto wts = d_w.download(size_t(T * K));
    for (int t = 0; t < T; ++t) {
        std::vector<uint8_t> seen(size_t(E), 0);
        for (int k = 0; k < K; ++k) {
            const int id = ids[size_t(t * K + k)];
            CHECK(id >= 0 && id < E);
            CHECK(!seen[size_t(id)]);
            seen[size_t(id)] = 1;
            CHECK(std::isfinite(wts[size_t(t * K + k)]));
        }
    }
    CHECK(ids[size_t(2 * K + 0)] == 100 && ids[size_t(2 * K + 1)] == 19 && ids[size_t(2 * K + 2)] == 7);
    std::fprintf(stderr, "nemochonk-cuda: router_topk NaN/-Inf safety OK\n");
}

void test_argmax_finite_rows() {
    const int n_rows = 4, V = 1024;
    std::vector<float> logits(size_t(n_rows * V), -1.0f);
    // Row 0: tie at indices 17 and 513 -> lowest index (17) must win
    logits[17] = 5.5f;
    logits[513] = 5.5f;
    // Row 1: +Inf and NaN must be ignored; finite winner at 400
    logits[size_t(V + 3)] = std::numeric_limits<float>::infinity();
    logits[size_t(V + 9)] = std::numeric_limits<float>::quiet_NaN();
    logits[size_t(V + 400)] = 2.25f;
    // Row 2: all NaN -> -1
    for (int i = 0; i < V; ++i) logits[size_t(2 * V + i)] = std::numeric_limits<float>::quiet_NaN();
    // Row 3: all +/-Inf -> -1
    for (int i = 0; i < V; ++i)
        logits[size_t(3 * V + i)] = (i & 1) ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();

    DevBuf<float> d_l(logits.size());
    DevBuf<int> d_out(n_rows);
    d_l.upload(logits);
    tqllm_cuda::common::argmax_finite_rows(d_l.p, V, n_rows, d_out.p, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const auto got = d_out.download(n_rows);
    CHECK(got[0] == 17);
    CHECK(got[1] == 400);
    CHECK(got[2] == -1);
    CHECK(got[3] == -1);
    std::fprintf(stderr, "nemochonk-cuda: argmax_finite_rows (ties, NaN, +/-Inf) OK\n");
}

void test_layernorm_production_dim() {
    Rng rng;
    const int T = 4, D = 3072;
    const float eps = 1e-6f;
    const auto x = rng.vec(size_t(T * D), 2.0f);
    auto w = rng.vec(D, 0.2f);
    for (float & v : w) v += 1.0f;
    const auto b = rng.vec(D, 0.3f);

    std::vector<float> ref(size_t(T * D));
    for (int t = 0; t < T; ++t) {
        double sum = 0.0;
        for (int d = 0; d < D; ++d) sum += double(x[size_t(t * D + d)]);
        const double mean = sum / double(D);
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            const double diff = double(x[size_t(t * D + d)]) - mean;
            var += diff * diff;
        }
        const double inv = 1.0 / std::sqrt(var / double(D) + double(eps));
        for (int d = 0; d < D; ++d)
            ref[size_t(t * D + d)] = float((double(x[size_t(t * D + d)]) - mean) * inv * double(w[size_t(d)]) + double(b[size_t(d)]));
    }

    DevBuf<float> d_x(x.size()), d_w(D), d_b(D), d_out(ref.size());
    d_x.upload(x); d_w.upload(w); d_b.upload(b);
    layernorm_f32(d_x.p, d_w.p, d_b.p, d_out.p, nullptr, D, eps, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const double d_ln = max_diff(ref, d_out.download(ref.size()));
    std::fprintf(stderr, "nemochonk-cuda: layernorm_f32 (D=%d, T=%d) max_diff=%.7f\n", D, T, d_ln);
    CHECK(d_ln < 1e-5);
}

// Tests the specialized 128x64 register-resident GDP kernel at EXACT NemoChonk Nano production dimensions!
void test_gdp_128x64_production_shape() {
    Rng rng;
    const int H = 24, dk = 128, dv = 64, R = 3, ck = 4, T = 24;
    const int q_dim = H * dk, k_dim = R * H * dk, v_dim = R * H * dv;
    const int ch = q_dim + k_dim + v_dim;

    const auto q_raw = rng.vec(size_t(T * q_dim), 0.3f);
    const auto k_raw = rng.vec(size_t(T * k_dim), 0.3f);
    const auto v_raw = rng.vec(size_t(T * v_dim), 0.3f);
    const auto gate = rng.vec(size_t(T * H * dv), 0.5f);
    const auto alpha = rng.vec(size_t(T * H), 0.5f);
    const auto beta = rng.vec(size_t(T * R * H), 0.5f);
    const auto conv_w = rng.vec(size_t(ch * ck), 0.25f);
    auto ssm_a = rng.vec(H, 0.3f);
    for (float & x : ssm_a) x = -std::exp(x);
    const auto dt_bias = rng.vec(H, 0.2f);
    auto ssm_norm = rng.vec(size_t(H * dv), 0.1f);
    for (float & x : ssm_norm) x += 1.0f;

    // CPU reference
    std::vector<float> conv_st(size_t(ch * (ck - 1)), 0.0f);
    std::vector<float> S_cpu(size_t(H * dk * dv), 0.0f);
    std::vector<float> ref_out(size_t(T * H * dv), 0.0f);
    std::vector<float> qkv(static_cast<size_t>(ch)), act(static_cast<size_t>(ch)),
                       kn(static_cast<size_t>(dk)), qn(static_cast<size_t>(dk)), mem(static_cast<size_t>(dv));
    auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto sp = [](float x) { return x > 20.f ? x : std::log1p(std::exp(x)); };
    const float q_scale = 1.0f / std::sqrt(float(dk));

    for (int t = 0; t < T; ++t) {
        std::memcpy(qkv.data(), q_raw.data() + size_t(t * q_dim), size_t(q_dim) * 4);
        std::memcpy(qkv.data() + q_dim, k_raw.data() + size_t(t * k_dim), size_t(k_dim) * 4);
        std::memcpy(qkv.data() + q_dim + k_dim, v_raw.data() + size_t(t * v_dim), size_t(v_dim) * 4);
        for (int c = 0; c < ch; ++c) {
            float * st = conv_st.data() + size_t(c * (ck - 1));
            const float * w = conv_w.data() + size_t(c * ck);
            float acc = qkv[size_t(c)] * w[ck - 1];
            for (int j = 0; j < ck - 1; ++j) acc += st[j] * w[j];
            for (int j = 0; j + 1 < ck - 1; ++j) st[j] = st[j + 1];
            st[ck - 2] = qkv[size_t(c)];
            act[size_t(c)] = silu(acc);
        }
        for (int h = 0; h < H; ++h) {
            float * sh = S_cpu.data() + size_t(h * dk * dv);
            const float decay = std::exp(sp(alpha[size_t(t * H + h)] + dt_bias[size_t(h)]) * ssm_a[size_t(h)]);
            for (int idx = 0; idx < dk * dv; ++idx) sh[idx] *= decay;
            for (int r = 0; r < R; ++r) {
                const float * kr = act.data() + q_dim + size_t((r * H + h) * dk);
                const float * vr = act.data() + q_dim + k_dim + size_t((r * H + h) * dv);
                double ss = 0.0;
                for (int i = 0; i < dk; ++i) ss += double(kr[i]) * double(kr[i]);
                const float ik = float(1.0 / std::sqrt(ss + 1e-6));
                for (int i = 0; i < dk; ++i) kn[size_t(i)] = kr[i] * ik;
                const float b = sig(beta[size_t((t * R + r) * H + h)]);
                std::fill(mem.begin(), mem.end(), 0.0f);
                for (int i = 0; i < dk; ++i)
                    for (int j = 0; j < dv; ++j) mem[size_t(j)] += sh[i * dv + j] * kn[size_t(i)];
                for (int j = 0; j < dv; ++j) mem[size_t(j)] = b * (vr[j] - mem[size_t(j)]);
                for (int i = 0; i < dk; ++i)
                    for (int j = 0; j < dv; ++j) sh[i * dv + j] += kn[size_t(i)] * mem[size_t(j)];
            }
            const float * qh = act.data() + size_t(h * dk);
            double qss = 0.0;
            for (int i = 0; i < dk; ++i) qss += double(qh[i]) * double(qh[i]);
            const float iq = float(1.0 / std::sqrt(qss + 1e-6)) * q_scale;
            for (int i = 0; i < dk; ++i) qn[size_t(i)] = qh[i] * iq;
            float * oh = ref_out.data() + size_t((t * H + h) * dv);
            double oss = 0.0;
            for (int j = 0; j < dv; ++j) {
                double acc = 0.0;
                for (int i = 0; i < dk; ++i) acc += double(sh[i * dv + j]) * double(qn[size_t(i)]);
                oh[j] = float(acc) * silu(gate[size_t((t * H + h) * dv + j)]);
                oss += double(oh[j]) * double(oh[j]);
            }
            const float io = float(1.0 / std::sqrt(oss / double(dv) + 1e-5));
            for (int j = 0; j < dv; ++j) oh[j] *= io * ssm_norm[size_t(h * dv + j)];
        }
    }

    DevBuf<float> d_qr(q_raw.size()), d_kr(k_raw.size()), d_vr(v_raw.size());
    DevBuf<float> d_qa(q_raw.size()), d_ka(k_raw.size()), d_va(v_raw.size());
    DevBuf<float> d_g(gate.size()), d_al(alpha.size()), d_be(beta.size());
    DevBuf<float> d_cw(conv_w.size()), d_cs(size_t(ch * (ck - 1))), d_a(H), d_dt(H), d_sn(size_t(H * dv));
    DevBuf<float> d_s(size_t(H * dk * dv)), d_out(ref_out.size());
    d_qr.upload(q_raw); d_kr.upload(k_raw); d_vr.upload(v_raw);
    d_g.upload(gate); d_al.upload(alpha); d_be.upload(beta);
    d_cw.upload(conv_w); d_a.upload(ssm_a); d_dt.upload(dt_bias); d_sn.upload(ssm_norm);

    // 1) Multi-token prefill launch (T = 24 >= 16 -> 384-CTA 4-reg warp-shuffle prefill kernel + in-place RMSNorm)
    CHECK(cudaMemset(d_cs.p, 0, d_cs.n * 4) == cudaSuccess);
    CHECK(cudaMemset(d_s.p, 0, d_s.n * 4) == cudaSuccess);
    gdp_conv1d_silu(d_qr.p, d_kr.p, d_vr.p, d_cw.p, d_cs.p, d_qa.p, d_ka.p, d_va.p, H, dk, dv, R, ck, T, nullptr);
    gdp_recurrence_mamba2(d_qa.p, d_ka.p, d_va.p, d_g.p, d_al.p, d_be.p, d_a.p, d_dt.p, d_sn.p,
                          d_s.p, d_out.p, H, dk, dv, R, 0.0f, 1e-5f, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const double d_chunk = max_diff(ref_out, d_out.download(ref_out.size()));
    const double d_state = max_diff(S_cpu, d_s.download(S_cpu.size()));
    std::fprintf(stderr, "nemochonk-cuda: GDP 24x128x64 prefill(T=%d) max_diff=%.7f state_diff=%.7f\n", T, d_chunk, d_state);
    CHECK(d_chunk < 1e-4);
    CHECK(d_state < 1e-4);

    // 2) Verify-sized sub-batches (4 x n=6 < 16 -> 24-CTA register-resident decode/verify kernel) == prefill(n=24)
    CHECK(cudaMemset(d_cs.p, 0, d_cs.n * 4) == cudaSuccess);
    CHECK(cudaMemset(d_s.p, 0, d_s.n * 4) == cudaSuccess);
    for (int t0 = 0; t0 < T; t0 += 6) {
        gdp_conv1d_silu(d_qr.p + t0 * q_dim, d_kr.p + t0 * k_dim, d_vr.p + t0 * v_dim, d_cw.p, d_cs.p,
                        d_qa.p + t0 * q_dim, d_ka.p + t0 * k_dim, d_va.p + t0 * v_dim, H, dk, dv, R, ck, 6, nullptr);
        gdp_recurrence_mamba2(d_qa.p + t0 * q_dim, d_ka.p + t0 * k_dim, d_va.p + t0 * v_dim,
                              d_g.p + t0 * H * dv, d_al.p + t0 * H, d_be.p + t0 * R * H,
                              d_a.p, d_dt.p, d_sn.p, d_s.p, d_out.p + t0 * H * dv, H, dk, dv, R, 0.0f, 1e-5f, 6, nullptr);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(max_diff(ref_out, d_out.download(ref_out.size())) < 1e-4);
    CHECK(max_diff(S_cpu, d_s.download(S_cpu.size())) < 1e-4);

    // 3) Single-token incremental steps (24 x n=1) == prefill(n=24)
    CHECK(cudaMemset(d_cs.p, 0, d_cs.n * 4) == cudaSuccess);
    CHECK(cudaMemset(d_s.p, 0, d_s.n * 4) == cudaSuccess);
    for (int t = 0; t < T; ++t) {
        gdp_conv1d_silu(d_qr.p + t * q_dim, d_kr.p + t * k_dim, d_vr.p + t * v_dim, d_cw.p, d_cs.p,
                        d_qa.p + t * q_dim, d_ka.p + t * k_dim, d_va.p + t * v_dim, H, dk, dv, R, ck, 1, nullptr);
        gdp_recurrence_mamba2(d_qa.p + t * q_dim, d_ka.p + t * k_dim, d_va.p + t * v_dim,
                              d_g.p + t * H * dv, d_al.p + t * H, d_be.p + t * R * H,
                              d_a.p, d_dt.p, d_sn.p, d_s.p, d_out.p + t * H * dv, H, dk, dv, R, 0.0f, 1e-5f, 1, nullptr);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(max_diff(ref_out, d_out.download(ref_out.size())) < 1e-4);

    // 3) Flash GDP shape (H=40, dk=128, dv=64) with decay_min = -20.0f lower-bound clamp
    {
        const int FH = 40, FT = 3;
        const int fq = FH * dk, fk = FH * R * dk, fv = FH * R * dv, fch = fq + fk + fv;
        const auto fq_r = rng.vec(size_t(FT * fq), 0.3f);
        const auto fk_r = rng.vec(size_t(FT * fk), 0.3f);
        const auto fv_r = rng.vec(size_t(FT * fv), 0.3f);
        const auto fg = rng.vec(size_t(FT * FH * dv), 0.4f);
        auto fal = rng.vec(size_t(FT * FH), 0.5f);
        for (float & v : fal) v += 15.0f;  // force softplus(al + dt) * ssm_a < -20.0f on several heads
        const auto fbe = rng.vec(size_t(FT * R * FH), 0.5f);
        const auto fcw = rng.vec(size_t(fch * ck), 0.25f);
        auto fa = rng.vec(FH, 0.5f);
        for (float & v : fa) v = -2.0f - std::fabs(v);
        const auto fdt = rng.vec(FH, 0.3f);
        auto fsn = rng.vec(size_t(FH * dv), 0.1f);
        for (float & v : fsn) v += 1.0f;
        const float decay_min = -20.0f;

        std::vector<float> fcs(size_t(fch * (ck - 1)), 0.0f), fS(size_t(FH * dk * dv), 0.0f);
        std::vector<float> fref(size_t(FT * FH * dv), 0.0f);
        std::vector<float> fqkv(static_cast<size_t>(fch)), fact(static_cast<size_t>(fch));
        for (int t = 0; t < FT; ++t) {
            std::memcpy(fqkv.data(), fq_r.data() + size_t(t * fq), size_t(fq) * 4);
            std::memcpy(fqkv.data() + fq, fk_r.data() + size_t(t * fk), size_t(fk) * 4);
            std::memcpy(fqkv.data() + fq + fk, fv_r.data() + size_t(t * fv), size_t(fv) * 4);
            for (int c = 0; c < fch; ++c) {
                float * st = fcs.data() + size_t(c * (ck - 1));
                const float * w = fcw.data() + size_t(c * ck);
                float acc = fqkv[size_t(c)] * w[ck - 1];
                for (int j = 0; j < ck - 1; ++j) acc += st[j] * w[j];
                for (int j = 0; j + 1 < ck - 1; ++j) st[j] = st[j + 1];
                st[ck - 2] = fqkv[size_t(c)];
                fact[size_t(c)] = silu(acc);
            }
            for (int h = 0; h < FH; ++h) {
                float * sh = fS.data() + size_t(h * dk * dv);
                float log_d = sp(fal[size_t(t * FH + h)] + fdt[size_t(h)]) * fa[size_t(h)];
                if (log_d < decay_min) log_d = decay_min;
                const float decay = std::exp(log_d);
                for (int idx = 0; idx < dk * dv; ++idx) sh[idx] *= decay;
                for (int r = 0; r < R; ++r) {
                    const float * kr = fact.data() + fq + size_t((r * FH + h) * dk);
                    const float * vr = fact.data() + fq + fk + size_t((r * FH + h) * dv);
                    double ss = 0.0;
                    for (int i = 0; i < dk; ++i) ss += double(kr[i]) * double(kr[i]);
                    const float ik = float(1.0 / std::sqrt(ss + 1e-6));
                    for (int i = 0; i < dk; ++i) kn[size_t(i)] = kr[i] * ik;
                    const float b = sig(fbe[size_t((t * R + r) * FH + h)]);
                    std::fill(mem.begin(), mem.end(), 0.0f);
                    for (int i = 0; i < dk; ++i)
                        for (int j = 0; j < dv; ++j) mem[size_t(j)] += sh[i * dv + j] * kn[size_t(i)];
                    for (int j = 0; j < dv; ++j) mem[size_t(j)] = b * (vr[j] - mem[size_t(j)]);
                    for (int i = 0; i < dk; ++i)
                        for (int j = 0; j < dv; ++j) sh[i * dv + j] += kn[size_t(i)] * mem[size_t(j)];
                }
                const float * qh = fact.data() + size_t(h * dk);
                double qss = 0.0;
                for (int i = 0; i < dk; ++i) qss += double(qh[i]) * double(qh[i]);
                const float iq = float(1.0 / std::sqrt(qss + 1e-6)) * q_scale;
                for (int i = 0; i < dk; ++i) qn[size_t(i)] = qh[i] * iq;
                float * oh = fref.data() + size_t((t * FH + h) * dv);
                double oss = 0.0;
                for (int j = 0; j < dv; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += double(sh[i * dv + j]) * double(qn[size_t(i)]);
                    oh[j] = float(acc) * silu(fg[size_t((t * FH + h) * dv + j)]);
                    oss += double(oh[j]) * double(oh[j]);
                }
                const float io = float(1.0 / std::sqrt(oss / double(dv) + 1e-5));
                for (int j = 0; j < dv; ++j) oh[j] *= io * fsn[size_t(h * dv + j)];
            }
        }
        DevBuf<float> df_qr(fq_r.size()), df_kr(fk_r.size()), df_vr(fv_r.size());
        DevBuf<float> df_qa(fq_r.size()), df_ka(fk_r.size()), df_va(fv_r.size());
        DevBuf<float> df_g(fg.size()), df_al(fal.size()), df_be(fbe.size());
        DevBuf<float> df_cw(fcw.size()), df_cs(size_t(fch * (ck - 1))), df_a(FH), df_dt(FH), df_sn(fsn.size());
        DevBuf<float> df_s(fS.size()), df_out(fref.size());
        df_qr.upload(fq_r); df_kr.upload(fk_r); df_vr.upload(fv_r);
        df_g.upload(fg); df_al.upload(fal); df_be.upload(fbe);
        df_cw.upload(fcw); df_a.upload(fa); df_dt.upload(fdt); df_sn.upload(fsn);
        CHECK(cudaMemset(df_cs.p, 0, df_cs.n * 4) == cudaSuccess);
        CHECK(cudaMemset(df_s.p, 0, df_s.n * 4) == cudaSuccess);
        gdp_conv1d_silu(df_qr.p, df_kr.p, df_vr.p, df_cw.p, df_cs.p, df_qa.p, df_ka.p, df_va.p, FH, dk, dv, R, ck, FT, nullptr);
        gdp_recurrence_mamba2(df_qa.p, df_ka.p, df_va.p, df_g.p, df_al.p, df_be.p, df_a.p, df_dt.p, df_sn.p,
                              df_s.p, df_out.p, FH, dk, dv, R, decay_min, 1e-5f, FT, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const double df_diff = max_diff(fref, df_out.download(fref.size()));
        const double dfs_diff = max_diff(fS, df_s.download(fS.size()));
        std::fprintf(stderr, "nemochonk-cuda: Flash GDP 40x128x64 (decay_min=-20) max_diff=%.7f state_diff=%.7f\n", df_diff, dfs_diff);
        CHECK(df_diff < 1e-4);
        CHECK(dfs_diff < 1e-4);
    }
}

void test_dsa_indexer_and_sparse_mqa() {
    Rng rng;
    auto round_bf16 = [](float x) -> float {
        return __bfloat162float(__float2bfloat16_rn(x));
    };

    const int n_head = 16, head_dim = 256, idx_h = 4, idx_d = 128, top_k = 16, seq = 48;
    const auto k_all = rng.vec(size_t(seq * head_dim), 0.3f);
    const auto v_all = rng.vec(size_t(seq * head_dim), 0.3f);
    auto ik_all = rng.vec(size_t(seq * idx_d), 0.3f);
    // Inject deliberate ties (all-zero indexer keys at positions 10..15) to verify deterministic ascending tie-break!
    for (int j = 10; j <= 15; ++j) std::fill_n(ik_all.data() + size_t(j * idx_d), idx_d, 0.0f);
    // Quantize CPU oracle IK to BF16 to match BF16 ik_cache exactly.
    std::vector<float> ik_bf16(ik_all.size());
    for (size_t i = 0; i < ik_all.size(); ++i) ik_bf16[i] = round_bf16(ik_all[i]);

    const auto q = rng.vec(size_t(n_head * head_dim), 0.3f);
    const auto iq = rng.vec(size_t(idx_h * idx_d), 0.3f);
    const auto iw = rng.vec(idx_h, 0.5f);

    // CPU oracle at pos = seq - 1
    const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
    std::vector<std::pair<float, int>> scored(seq);
    for (int j = 0; j < seq; ++j) {
        float s = 0.0f;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < idx_d; ++d) dot += iq[size_t(h * idx_d + d)] * ik_bf16[size_t(j * idx_d + d)];
            if (dot > 0.0f) s += dot * (iw[size_t(h)] * w_scale);
        }
        scored[size_t(j)] = {s, j};
    }
    std::stable_sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    std::vector<int> ref_topk(top_k);
    for (int i = 0; i < top_k; ++i) ref_topk[size_t(i)] = scored[size_t(i)].second;
    std::sort(ref_topk.begin(), ref_topk.end());

    const float scale = 1.0f / std::sqrt(float(head_dim));
    std::vector<float> ref_out(size_t(n_head * head_dim), 0.0f);
    for (int h = 0; h < n_head; ++h) {
        std::vector<float> sc(top_k);
        float mx = -1e30f;
        for (int i = 0; i < top_k; ++i) {
            const int j = ref_topk[size_t(i)];
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += q[size_t(h * head_dim + d)] * k_all[size_t(j * head_dim + d)];
            sc[size_t(i)] = dot * scale;
            mx = std::max(mx, sc[size_t(i)]);
        }
        float sum = 0.0f;
        for (float & v : sc) { v = std::exp(v - mx); sum += v; }
        for (int i = 0; i < top_k; ++i) {
            const float p = sc[size_t(i)] / sum;
            const int j = ref_topk[size_t(i)];
            for (int d = 0; d < head_dim; ++d) ref_out[size_t(h * head_dim + d)] += p * v_all[size_t(j * head_dim + d)];
        }
    }

    DevBuf<float> d_k_in(k_all.size()), d_v_in(v_all.size()), d_ik_in(ik_all.size());
    DevBuf<__nv_bfloat16> d_kc(k_all.size()), d_vc(v_all.size()), d_ikc(ik_all.size());
    DevBuf<float> d_q(q.size()), d_iq(iq.size()), d_iw(iw.size()), d_scores(seq), d_out(ref_out.size());
    DevBuf<int> d_topk(top_k);
    d_k_in.upload(k_all); d_v_in.upload(v_all); d_ik_in.upload(ik_all);
    d_q.upload(q); d_iq.upload(iq); d_iw.upload(iw);

    dsa_kv_write(d_k_in.p, d_v_in.p, d_ik_in.p, d_kc.p, d_vc.p, d_ikc.p, head_dim, idx_d, 0, seq, nullptr);
    dsa_indexer_topk(d_iq.p, d_iw.p, d_ikc.p, d_scores.p, d_topk.p, idx_h, idx_d, seq - 1, 1, top_k, nullptr);
    dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_topk.p, d_out.p, n_head, head_dim, seq - 1, 1, top_k, scale, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    auto gpu_topk = d_topk.download(top_k);
    CHECK(gpu_topk == ref_topk);  // already in exact ascending order!
    const double d_mqa = max_diff(ref_out, d_out.download(ref_out.size()));
    std::fprintf(stderr, "nemochonk-cuda: DSA 16x256 indexer+sparse MQA max_diff=%.6f\n", d_mqa);
    CHECK(d_mqa < 5e-3);

    // Multi-block long-context top-K (> 16384) + Split-K 16x256 sparse MQA parity (with ties across blocks!)
    const int long_seq = 20000, long_k = 2048, n_tok = 3;
    std::vector<float> l_k(size_t(long_seq * head_dim)), l_v(size_t(long_seq * head_dim)), l_ik(size_t(long_seq * idx_d));
    for (size_t i = 0; i < l_k.size(); ++i) {
        l_k[i] = 0.25f * std::sin(float(i % 257) * 0.13f + float(i / 256) * 0.01f);
        l_v[i] = 0.25f * std::cos(float(i % 257) * 0.11f + float(i / 256) * 0.02f);
    }
    for (int j = 0; j < long_seq; ++j) {
        const bool tie_band = (j >= 1000 && j < 4000);
        for (int d = 0; d < idx_d; ++d) {
            l_ik[size_t(j * idx_d + d)] = tie_band ? 0.0f : (0.3f * std::sin(float(j * 7 + d * 13) * 0.01f));
        }
    }
    const auto l_q = rng.vec(size_t(n_tok * n_head * head_dim), 0.3f);
    const auto l_iq = rng.vec(size_t(n_tok * idx_h * idx_d), 0.3f);
    const auto l_iw = rng.vec(size_t(n_tok * idx_h), 0.5f);

    DevBuf<float> dl_k(l_k.size()), dl_v(l_v.size()), dl_ik(l_ik.size());
    DevBuf<__nv_bfloat16> dl_kc(l_k.size()), dl_vc(l_v.size()), dl_ikc(l_ik.size());
    DevBuf<float> dl_q(l_q.size()), dl_iq(l_iq.size()), dl_iw(l_iw.size());
    DevBuf<float> dl_scores(size_t(n_tok) * size_t(long_seq));
    DevBuf<int> dl_topk_1b(size_t(n_tok * long_k)), dl_topk_mb(size_t(n_tok * long_k));
    DevBuf<uint32_t> dl_topk_scr(size_t(n_tok) * size_t(kDsaTopkScratchStride));
    DevBuf<float> dl_out_nosplit(l_q.size()), dl_out_split(l_q.size());
    DevBuf<float> dl_mqa_scr(size_t(n_tok) * size_t(kDsaMqaMaxSplits) * 16u * size_t(kDsaMqaSplitStride));
    dl_k.upload(l_k); dl_v.upload(l_v); dl_ik.upload(l_ik);
    dl_q.upload(l_q); dl_iq.upload(l_iq); dl_iw.upload(l_iw);

    dsa_kv_write(dl_k.p, dl_v.p, dl_ik.p, dl_kc.p, dl_vc.p, dl_ikc.p, head_dim, idx_d, 0, long_seq, nullptr);
    // Compare single-block vs 32-block multi-block top-K bit-for-bit
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_scores.p, dl_topk_1b.p, idx_h, idx_d,
                     long_seq - n_tok, n_tok, long_k, nullptr, nullptr);
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_scores.p, dl_topk_mb.p, idx_h, idx_d,
                     long_seq - n_tok, n_tok, long_k, nullptr, dl_topk_scr.p);
    // Compare non-split vs Split-K 16x256 sparse MQA
    dsa_sparse_mqa(dl_q.p, dl_kc.p, dl_vc.p, dl_topk_mb.p, dl_out_nosplit.p,
                   n_head, head_dim, long_seq - n_tok, n_tok, long_k, scale, nullptr, nullptr);
    dsa_sparse_mqa(dl_q.p, dl_kc.p, dl_vc.p, dl_topk_mb.p, dl_out_split.p,
                   n_head, head_dim, long_seq - n_tok, n_tok, long_k, scale, nullptr, dl_mqa_scr.p);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    CHECK(dl_topk_1b.download(size_t(n_tok * long_k)) == dl_topk_mb.download(size_t(n_tok * long_k)));
    const double d_split = max_diff(dl_out_nosplit.download(l_q.size()), dl_out_split.download(l_q.size()));
    std::fprintf(stderr, "nemochonk-cuda: DSA 20K multi-block topk=EXACT, Split-K 16x256 MQA diff=%.7f\n", d_split);
    CHECK(d_split < 1e-5);
}

void test_dsa_flash_32x256_and_128x8() {
    // Flash 422B specialized kernels: n_head = 32, head_dim = 256 (2x16 head groups) + idx_h = 8, idx_d = 128 (tile_t = 4).
    Rng rng;
    auto round_bf16 = [](float x) -> float {
        return __bfloat162float(__float2bfloat16_rn(x));
    };

    const int n_head = 32, head_dim = 256, idx_h = 8, idx_d = 128, top_k = 16, seq = 48, n_tok = 6;  // n_tok=6 > tile 4
    const int pos = seq - n_tok;
    const auto k_all = rng.vec(size_t(seq * head_dim), 0.3f);
    const auto v_all = rng.vec(size_t(seq * head_dim), 0.3f);
    auto ik_all = rng.vec(size_t(seq * idx_d), 0.3f);
    for (int j = 8; j <= 13; ++j) std::fill_n(ik_all.data() + size_t(j * idx_d), idx_d, 0.0f);
    std::vector<float> ik_bf16(ik_all.size());
    for (size_t i = 0; i < ik_all.size(); ++i) ik_bf16[i] = round_bf16(ik_all[i]);

    const auto q = rng.vec(size_t(n_tok * n_head * head_dim), 0.3f);
    const auto iq = rng.vec(size_t(n_tok * idx_h * idx_d), 0.3f);
    const auto iw = rng.vec(size_t(n_tok * idx_h), 0.5f);

    const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
    const float scale = 1.0f / std::sqrt(float(head_dim));
    std::vector<int> ref_topk(size_t(n_tok * top_k));
    std::vector<float> ref_sparse(size_t(n_tok * n_head * head_dim), 0.0f);
    std::vector<float> ref_dense(size_t(n_tok * n_head * head_dim), 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        const int vlen = pos + t + 1;
        std::vector<std::pair<float, int>> scored(vlen);
        for (int j = 0; j < vlen; ++j) {
            float s = 0.0f;
            for (int h = 0; h < idx_h; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < idx_d; ++d)
                    dot += iq[size_t((t * idx_h + h) * idx_d + d)] * ik_bf16[size_t(j * idx_d + d)];
                if (dot > 0.0f) s += dot * (iw[size_t(t * idx_h + h)] * w_scale);
            }
            scored[size_t(j)] = {s, j};
        }
        std::stable_sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        int * row_k = ref_topk.data() + size_t(t * top_k);
        for (int i = 0; i < top_k; ++i) row_k[i] = scored[size_t(i)].second;
        std::sort(row_k, row_k + top_k);

        for (int h = 0; h < n_head; ++h) {
            const float * qh = q.data() + size_t((t * n_head + h) * head_dim);
            // Sparse MQA
            std::vector<float> sc(top_k);
            float mx = -1e30f;
            for (int i = 0; i < top_k; ++i) {
                const int j = row_k[i];
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qh[d] * k_all[size_t(j * head_dim + d)];
                sc[size_t(i)] = dot * scale;
                mx = std::max(mx, sc[size_t(i)]);
            }
            float sum = 0.0f;
            for (float & v : sc) { v = std::exp(v - mx); sum += v; }
            for (int i = 0; i < top_k; ++i) {
                const float p = sc[size_t(i)] / sum;
                const int j = row_k[i];
                for (int d = 0; d < head_dim; ++d)
                    ref_sparse[size_t((t * n_head + h) * head_dim + d)] += p * v_all[size_t(j * head_dim + d)];
            }
            // Dense MQA
            std::vector<float> dsc(vlen);
            float dmx = -1e30f;
            for (int j = 0; j < vlen; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qh[d] * k_all[size_t(j * head_dim + d)];
                dsc[size_t(j)] = dot * scale;
                dmx = std::max(dmx, dsc[size_t(j)]);
            }
            float dsum = 0.0f;
            for (float & v : dsc) { v = std::exp(v - dmx); dsum += v; }
            for (int j = 0; j < vlen; ++j) {
                const float p = dsc[size_t(j)] / dsum;
                for (int d = 0; d < head_dim; ++d)
                    ref_dense[size_t((t * n_head + h) * head_dim + d)] += p * v_all[size_t(j * head_dim + d)];
            }
        }
    }

    DevBuf<float> d_k(k_all.size()), d_v(v_all.size()), d_ik(ik_all.size());
    DevBuf<__nv_bfloat16> d_kc(k_all.size()), d_vc(v_all.size()), d_ikc(ik_all.size());
    DevBuf<float> d_q(q.size()), d_iq(iq.size()), d_iw(iw.size());
    DevBuf<float> d_scores(size_t(n_tok * seq)), d_out_s(ref_sparse.size()), d_out_d(ref_dense.size());
    DevBuf<int> d_topk(ref_topk.size());
    d_k.upload(k_all); d_v.upload(v_all); d_ik.upload(ik_all);
    d_q.upload(q); d_iq.upload(iq); d_iw.upload(iw);

    dsa_kv_write(d_k.p, d_v.p, d_ik.p, d_kc.p, d_vc.p, d_ikc.p, head_dim, idx_d, 0, seq, nullptr);
    dsa_indexer_topk(d_iq.p, d_iw.p, d_ikc.p, d_scores.p, d_topk.p, idx_h, idx_d, pos, n_tok, top_k, nullptr);
    dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_topk.p, d_out_s.p, n_head, head_dim, pos, n_tok, top_k, scale, nullptr);
    dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_out_d.p, n_head, head_dim, pos, n_tok, scale, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    CHECK(d_topk.download(ref_topk.size()) == ref_topk);
    const double ds = max_diff(ref_sparse, d_out_s.download(ref_sparse.size()));
    const double dd = max_diff(ref_dense, d_out_d.download(ref_dense.size()));
    std::fprintf(stderr, "nemochonk-cuda: Flash DSA 32x256 + 128x8 (n=%d) sparse_diff=%.6f dense_diff=%.6f\n", n_tok, ds, dd);
    CHECK(ds < 5e-3 && dd < 5e-3);

    // Long-context (>16K) multi-block top-K + Split-K 32x256 sparse MQA parity (n=5 > tile 4)
    const int long_seq = 20000, long_k = 2048, ln = 5;
    std::vector<float> l_k(size_t(long_seq * head_dim)), l_v(size_t(long_seq * head_dim)), l_ik(size_t(long_seq * idx_d));
    for (size_t i = 0; i < l_k.size(); ++i) {
        l_k[i] = 0.25f * std::sin(float(i % 257) * 0.13f + float(i / 256) * 0.01f);
        l_v[i] = 0.25f * std::cos(float(i % 257) * 0.11f + float(i / 256) * 0.02f);
    }
    for (int j = 0; j < long_seq; ++j) {
        const bool tie_band = (j >= 1000 && j < 4000);
        for (int d = 0; d < idx_d; ++d) {
            l_ik[size_t(j * idx_d + d)] = tie_band ? 0.0f : (0.3f * std::sin(float(j * 7 + d * 13) * 0.01f));
        }
    }
    const auto l_q = rng.vec(size_t(ln * n_head * head_dim), 0.3f);
    const auto l_iq = rng.vec(size_t(ln * idx_h * idx_d), 0.3f);
    const auto l_iw = rng.vec(size_t(ln * idx_h), 0.5f);

    DevBuf<float> dl_k(l_k.size()), dl_v(l_v.size()), dl_ik(l_ik.size());
    DevBuf<__nv_bfloat16> dl_kc(l_k.size()), dl_vc(l_v.size()), dl_ikc(l_ik.size());
    DevBuf<float> dl_q(l_q.size()), dl_iq(l_iq.size()), dl_iw(l_iw.size());
    DevBuf<float> dl_scores(size_t(ln) * size_t(long_seq));
    DevBuf<int> dl_topk_1b(size_t(ln * long_k)), dl_topk_mb(size_t(ln * long_k));
    DevBuf<uint32_t> dl_topk_scr(size_t(ln) * size_t(kDsaTopkScratchStride));
    DevBuf<float> dl_out_nosplit(l_q.size()), dl_out_split(l_q.size());
    DevBuf<float> dl_mqa_scr(size_t(ln) * size_t(kDsaMqaMaxSplits) * size_t(n_head) * size_t(kDsaMqaSplitStride));
    dl_k.upload(l_k); dl_v.upload(l_v); dl_ik.upload(l_ik);
    dl_q.upload(l_q); dl_iq.upload(l_iq); dl_iw.upload(l_iw);

    dsa_kv_write(dl_k.p, dl_v.p, dl_ik.p, dl_kc.p, dl_vc.p, dl_ikc.p, head_dim, idx_d, 0, long_seq, nullptr);
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_scores.p, dl_topk_1b.p, idx_h, idx_d,
                     long_seq - ln, ln, long_k, nullptr, nullptr);
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_scores.p, dl_topk_mb.p, idx_h, idx_d,
                     long_seq - ln, ln, long_k, nullptr, dl_topk_scr.p);
    dsa_sparse_mqa(dl_q.p, dl_kc.p, dl_vc.p, dl_topk_mb.p, dl_out_nosplit.p,
                   n_head, head_dim, long_seq - ln, ln, long_k, scale, nullptr, nullptr);
    dsa_sparse_mqa(dl_q.p, dl_kc.p, dl_vc.p, dl_topk_mb.p, dl_out_split.p,
                   n_head, head_dim, long_seq - ln, ln, long_k, scale, nullptr, dl_mqa_scr.p);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    CHECK(dl_topk_1b.download(size_t(ln * long_k)) == dl_topk_mb.download(size_t(ln * long_k)));
    const double d_split = max_diff(dl_out_nosplit.download(l_q.size()), dl_out_split.download(l_q.size()));
    std::fprintf(stderr, "nemochonk-cuda: Flash DSA 20K multi-block 128x8 topk=EXACT, Split-K 32x256 MQA diff=%.7f\n", d_split);
    CHECK(d_split < 1e-5);

    // Mid-context (4096 < seq_len <= 16384) multi-block top-K threshold at n in {1, 8, 9} with ties.
    const int mid_seq = 5000, mid_k = 2048;
    for (int mn : {1, 8, 9}) {
        const auto m_iq = rng.vec(size_t(mn * idx_h * idx_d), 0.3f);
        const auto m_iw = rng.vec(size_t(mn * idx_h), 0.5f);
        DevBuf<float> dm_iq(m_iq.size()), dm_iw(m_iw.size()), dm_scores(size_t(mn) * size_t(mid_seq));
        DevBuf<int> dm_1b(size_t(mn * mid_k)), dm_mb(size_t(mn * mid_k));
        DevBuf<uint32_t> dm_scr(size_t(mn) * size_t(kDsaTopkScratchStride));
        dm_iq.upload(m_iq);
        dm_iw.upload(m_iw);
        dsa_indexer_topk(dm_iq.p, dm_iw.p, dl_ikc.p, dm_scores.p, dm_1b.p, idx_h, idx_d,
                         mid_seq - mn, mn, mid_k, nullptr, nullptr);
        dsa_indexer_topk(dm_iq.p, dm_iw.p, dl_ikc.p, dm_scores.p, dm_mb.p, idx_h, idx_d,
                         mid_seq - mn, mn, mid_k, nullptr, dm_scr.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(dm_1b.download(size_t(mn * mid_k)) == dm_mb.download(size_t(mn * mid_k)));
    }
    std::fprintf(stderr, "nemochonk-cuda: Flash DSA 5K multi-block topk (n=1,8,9)=EXACT\n");
}

void test_2mat_host_tier_cpu_exec_mxfp4() {
    // Directly verifies our 2-matrix ClampedReluSqr extension in HostTierCpuExec on GGML_MXFP4 split blocks!
    Rng rng;
    const int L = 128, F = 256;
    const WeightFormat * wf = expert_weight_format(GGML_MXFP4);
    CHECK(wf && wf->has_load_into());

    auto make_raw_mxfp4 = [&](int rows, int cols) {
        const int nb = cols / 32;
        std::vector<char> raw(size_t(rows) * size_t(nb) * 17u);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                char * dst = raw.data() + (size_t(r) * size_t(nb) + size_t(b)) * 17u;
                dst[0] = char(uint8_t(125));  // E8M0 scale = 2^-2 = 0.25
                for (int j = 0; j < 16; ++j) dst[1 + j] = char(uint8_t(rng.next() & 0xffu));
            }
        }
        return raw;
    };
    const auto raw_up = make_raw_mxfp4(F, L);
    const auto raw_dn = make_raw_mxfp4(L, F);

    const size_t up_st = wf->row_bytes(L) * size_t(F);
    const size_t up_ax = wf->aux_row_bytes(L) * size_t(F);
    const size_t dn_st = wf->row_bytes(F) * size_t(L);
    const size_t dn_ax = wf->aux_row_bytes(F) * size_t(L);
    std::vector<char> block(up_st + up_ax + dn_st + dn_ax);
    Mat m_up{}, m_dn{};
    CHECK(wf->load_into(raw_up.data(), raw_up.size(), F, L, block.data(), up_st, block.data() + up_st, up_ax, m_up));
    CHECK(wf->load_into(raw_dn.data(), raw_dn.size(), L, F, block.data() + up_st + up_ax, dn_st,
                         block.data() + up_st + up_ax + dn_st, dn_ax, m_dn));

    HostTierCpuLayerDesc desc{};
    desc.gate_type = 0;
    desc.up_type = GGML_MXFP4;
    desc.down_type = GGML_MXFP4;
    desc.piece[0] = 0; desc.piece[1] = 0;
    desc.piece[2] = up_st; desc.piece[3] = up_ax;
    desc.piece[4] = dn_st; desc.piece[5] = dn_ax;
    desc.activation = HostTierMoeAct::ClampedReluSqr;
    desc.relu_clamp = 16.0f;
    CHECK(HostTierCpuExec::supports_layer(desc, L, F));

    // Reference FP32
    std::vector<float> w_up(size_t(F * L)), w_dn(size_t(L * F));
    dequantize_host(GGML_MXFP4, raw_up.data(), w_up.data(), int64_t(w_up.size()));
    dequantize_host(GGML_MXFP4, raw_dn.data(), w_dn.data(), int64_t(w_dn.size()));
    const auto x = rng.vec(L, 0.5f);
    std::vector<float> hid(F);
    for (int f = 0; f < F; ++f) {
        float acc = 0.0f;
        for (int i = 0; i < L; ++i) acc += x[size_t(i)] * w_up[size_t(f * L + i)];
        if (acc <= 0.0f) hid[size_t(f)] = 0.0f;
        else { float c = 16.0f * std::tanh(acc / 16.0f); hid[size_t(f)] = c * c; }
    }
    std::vector<float> ref_y(L, 0.0f);
    for (int o = 0; o < L; ++o) {
        float acc = 0.0f;
        for (int f = 0; f < F; ++f) acc += hid[size_t(f)] * w_dn[size_t(o * F + f)];
        ref_y[size_t(o)] = acc;
    }

    HostTierCpuExec exec(L, F, 4);
    std::vector<uint16_t> out_bf16(L, 0);
    HostTierCpuAssignment asg{0, 0, 0, block.data()};
    exec.run(desc, x.data(), 1, &asg, 1, out_bf16.data());
    std::vector<float> got_y(L);
    for (int i = 0; i < L; ++i) {
        const uint32_t u = uint32_t(out_bf16[size_t(i)]) << 16;
        std::memcpy(&got_y[size_t(i)], &u, 4);
    }

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < L; ++i) {
        dot += double(ref_y[size_t(i)]) * double(got_y[size_t(i)]);
        na += double(ref_y[size_t(i)]) * double(ref_y[size_t(i)]);
        nb += double(got_y[size_t(i)]) * double(got_y[size_t(i)]);
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
    std::fprintf(stderr, "nemochonk-cuda: 2-matrix HostTierCpuExec MXFP4 ClampedReluSqr cos=%.6f\n", cos);
    CHECK(cos > 0.999);

    // Small positive relu_clamp (1e-6f) must still clamp (not fall back to unclamped x^2).
    desc.relu_clamp = 1e-6f;
    exec.run(desc, x.data(), 1, &asg, 1, out_bf16.data());
    for (int i = 0; i < L; ++i) {
        const uint32_t u = uint32_t(out_bf16[size_t(i)]) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        CHECK(std::isfinite(v) && std::fabs(v) < 1e-6f);
    }

    // Large rclamp (1e8f): exercises small-t blend in clamped_relu_sqr_avx2 without catastrophic cancellation to 0.
    desc.relu_clamp = 1e8f;
    exec.run(desc, x.data(), 1, &asg, 1, out_bf16.data());
    float max_large_c = 0.0f;
    for (int i = 0; i < L; ++i) {
        const uint32_t u = uint32_t(out_bf16[size_t(i)]) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        CHECK(std::isfinite(v));
        max_large_c = std::max(max_large_c, std::fabs(v));
    }
    CHECK(max_large_c > 1e-3f);

    // Multi-token batch (nt=10 > old kKqMatChunk=8): verifies 6-wide MXFP4 batching matches solo row-0.
    desc.relu_clamp = 16.0f;
    const int n_batch = 10;
    std::vector<float> xb(size_t(n_batch * L));
    std::copy(x.begin(), x.end(), xb.begin());
    for (int t = 1; t < n_batch; ++t) {
        const auto xt = rng.vec(L, 0.5f);
        std::copy(xt.begin(), xt.end(), xb.begin() + ptrdiff_t(t * L));
    }
    std::vector<HostTierCpuAssignment> basgs;
    for (int t = 0; t < n_batch; ++t) basgs.push_back({t, t, 0, asg.block});
    std::vector<uint16_t> bout(size_t(n_batch * L), 0);
    std::vector<uint16_t> solo_out(size_t(L), 0);
    exec.run(desc, xb.data(), n_batch, basgs.data(), n_batch, bout.data());
    exec.run(desc, xb.data(), 1, &basgs[0], 1, solo_out.data());
    for (int i = 0; i < L; ++i) CHECK(bout[size_t(i)] == solo_out[size_t(i)]);

    // Planner policy checks: MTP tau/depth/spread & 32K partial-RAM super-window host bytes.
    CHECK(nemochonk_mtp_draft_tau(0, false) == 0.0f);
    CHECK(nemochonk_mtp_draft_tau(1, false) < nemochonk_mtp_draft_tau(2, false));
    CHECK(nemochonk_mtp_draft_tau(2, false) < nemochonk_mtp_draft_tau(3, false));
    CHECK(nemochonk_mtp_draft_tau(0, true) > 0.15f);
    CHECK(nemochonk_mtp_draft_tau(1, true) > nemochonk_mtp_draft_tau(0, true));
    CHECK(nemochonk_mtp_draft_tau(2, true) > nemochonk_mtp_draft_tau(1, true));
    CHECK(nemochonk_mtp_draft_tau(3, true) > nemochonk_mtp_draft_tau(2, true));
    CHECK(nemochonk_mtp_draft_tau(4, true) > nemochonk_mtp_draft_tau(3, true));
    CHECK(nemochonk_mtp_max_depth(5, false) == 5);
    CHECK(nemochonk_mtp_max_depth(8, true) == 6);
    CHECK(nemochonk_mtp_vram_spread(false) < nemochonk_mtp_vram_spread(true));
    CHECK(kNemoChonkSuperMaxPartialRam == 32768);
    CHECK(nemochonk_super_prefill_host_bytes(32768, 5632, 3, 10, 512) > (uint64_t(2) << 30));
}

void test_2mat_host_tier_cpu_exec_mixed_iq_kquant() {
    // Verifies 8 GB TQ_Compact mixed routed-expert CPU-lane execution (IQ3_XXS up + Q2_K down, 256-aligned).
    Rng rng;
    const int L = 256, F = 512;
    const WeightFormat * wf_up = expert_weight_format(GGML_IQ3_XXS);
    const WeightFormat * wf_dn = expert_weight_format(GGML_Q2_K);
    CHECK(wf_up && wf_up->has_load_into() && wf_dn && wf_dn->has_load_into());

    auto make_raw_iq3xxs = [&](int rows, int cols) {
        const int nb = cols / 256;
        std::vector<char> raw(size_t(rows) * size_t(nb) * 98u, 0);
        const uint16_t hd = float_to_half(0.01f);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t * dst = reinterpret_cast<uint8_t *>(raw.data()) + (size_t(r) * size_t(nb) + size_t(b)) * 98u;
                std::memcpy(dst, &hd, 2);
                for (int j = 0; j < 64; ++j) dst[2 + j] = uint8_t(rng.next() & 0xffu);
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t a = (uint32_t(5u) << 28) | (rng.next() & 0x0fffffffu);
                    std::memcpy(dst + 66 + 4 * ib, &a, 4);
                }
            }
        }
        return raw;
    };
    auto make_raw_q2k = [&](int rows, int cols) {
        const int nb = cols / 256;
        std::vector<char> raw(size_t(rows) * size_t(nb) * 84u, 0);
        const uint16_t hd = float_to_half(0.02f), hm = float_to_half(0.01f);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t * dst = reinterpret_cast<uint8_t *>(raw.data()) + (size_t(r) * size_t(nb) + size_t(b)) * 84u;
                for (int j = 0; j < 16; ++j) dst[j] = uint8_t(0x23u + (j & 3u));
                for (int j = 0; j < 64; ++j) dst[16 + j] = uint8_t(rng.next() & 0xffu);
                std::memcpy(dst + 80, &hd, 2);
                std::memcpy(dst + 82, &hm, 2);
            }
        }
        return raw;
    };

    const auto raw_up = make_raw_iq3xxs(F, L);
    const auto raw_dn = make_raw_q2k(L, F);
    const size_t up_st = wf_up->row_bytes(L) * size_t(F);
    const size_t up_ax = wf_up->aux_row_bytes(L) * size_t(F);
    const size_t dn_st = wf_dn->row_bytes(F) * size_t(L);
    const size_t dn_ax = wf_dn->aux_row_bytes(F) * size_t(L);
    std::vector<char> block(up_st + up_ax + dn_st + dn_ax);
    Mat m_up{}, m_dn{};
    CHECK(wf_up->load_into(raw_up.data(), raw_up.size(), F, L, block.data(), up_st, block.data() + up_st, up_ax, m_up));
    CHECK(wf_dn->load_into(raw_dn.data(), raw_dn.size(), L, F, block.data() + up_st + up_ax, dn_st,
                           block.data() + up_st + up_ax + dn_st, dn_ax, m_dn));

    HostTierCpuLayerDesc desc{};
    desc.up_type = GGML_IQ3_XXS;
    desc.down_type = GGML_Q2_K;
    desc.piece[2] = up_st; desc.piece[3] = up_ax;
    desc.piece[4] = dn_st; desc.piece[5] = dn_ax;
    desc.activation = HostTierMoeAct::ClampedReluSqr;
    desc.relu_clamp = 16.0f;
    CHECK(HostTierCpuExec::supports_layer(desc, L, F));

    std::vector<float> w_up(size_t(F * L)), w_dn(size_t(L * F));
    dequantize_host(GGML_IQ3_XXS, raw_up.data(), w_up.data(), int64_t(w_up.size()));
    dequantize_host(GGML_Q2_K, raw_dn.data(), w_dn.data(), int64_t(w_dn.size()));
    const auto x = rng.vec(L, 0.5f);
    std::vector<float> hid(F);
    for (int f = 0; f < F; ++f) {
        float acc = 0.0f;
        for (int i = 0; i < L; ++i) acc += x[size_t(i)] * w_up[size_t(f * L + i)];
        if (acc <= 0.0f) hid[size_t(f)] = 0.0f;
        else { float c = 16.0f * std::tanh(acc / 16.0f); hid[size_t(f)] = c * c; }
    }
    std::vector<float> ref_y(L, 0.0f);
    for (int o = 0; o < L; ++o) {
        float acc = 0.0f;
        for (int f = 0; f < F; ++f) acc += hid[size_t(f)] * w_dn[size_t(o * F + f)];
        ref_y[size_t(o)] = acc;
    }

    HostTierCpuExec exec(L, F, 4);
    std::vector<uint16_t> out_bf16(L, 0);
    HostTierCpuAssignment asg{0, 0, 0, block.data()};
    exec.run(desc, x.data(), 1, &asg, 1, out_bf16.data());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < L; ++i) {
        const uint32_t u = uint32_t(out_bf16[size_t(i)]) << 16;
        float gy = 0.0f;
        std::memcpy(&gy, &u, 4);
        dot += double(ref_y[size_t(i)]) * double(gy);
        na += double(ref_y[size_t(i)]) * double(ref_y[size_t(i)]);
        nb += double(gy) * double(gy);
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    std::fprintf(stderr, "nemochonk-cuda: 2-matrix HostTierCpuExec mixed IQ3_XXS+Q2_K cos=%.6f\n", cos_sim);
    CHECK(cos_sim > 0.999);
}

void test_2mat_gpu_and_cpu_q3k_q2k_parity() {
    const int L = 256, F = 256;
    Rng rng;
    const WeightFormat * wf_up = expert_weight_format(GGML_Q3_K);
    const WeightFormat * wf_dn = expert_weight_format(GGML_Q2_K);
    CHECK(wf_up != nullptr && wf_dn != nullptr);
    CHECK(wf_up->expert_kernel_id() >= 0 && wf_dn->expert_kernel_id() >= 0);

    const uint16_t hd = 0x2c00u;  // 0.0625f
    const uint16_t hm = 0x2800u;  // 0.03125f
    std::vector<char> raw_up(size_t(F * (L / 256)) * 110u, 0);
    for (int r = 0; r < F; ++r) {
        uint8_t * dst = reinterpret_cast<uint8_t *>(raw_up.data()) + size_t(r) * 110u;
        for (int j = 0; j < 96; ++j) dst[j] = uint8_t(rng.next() & 0xffu);
        for (int j = 0; j < 12; ++j) dst[96 + j] = uint8_t(0x25u + (j & 7u));
        std::memcpy(dst + 108, &hd, 2);
    }
    std::vector<char> raw_dn(size_t(L * (F / 256)) * 84u, 0);
    for (int r = 0; r < L; ++r) {
        uint8_t * dst = reinterpret_cast<uint8_t *>(raw_dn.data()) + size_t(r) * 84u;
        for (int j = 0; j < 16; ++j) dst[j] = uint8_t(0x23u + (j & 3u));
        for (int j = 0; j < 64; ++j) dst[16 + j] = uint8_t(rng.next() & 0xffu);
        std::memcpy(dst + 80, &hd, 2);
        std::memcpy(dst + 82, &hm, 2);
    }

    const size_t up_st = wf_up->row_bytes(L) * size_t(F);
    const size_t up_ax = wf_up->aux_row_bytes(L) * size_t(F);
    const size_t dn_st = wf_dn->row_bytes(F) * size_t(L);
    const size_t dn_ax = wf_dn->aux_row_bytes(F) * size_t(L);
    std::vector<char> block(up_st + up_ax + dn_st + dn_ax, 0);
    Mat h_up{}, h_dn{};
    CHECK(wf_up->load_into(raw_up.data(), raw_up.size(), F, L, block.data(), up_st, block.data() + up_st, up_ax, h_up));
    CHECK(wf_dn->load_into(raw_dn.data(), raw_dn.size(), L, F, block.data() + up_st + up_ax, dn_st,
                           block.data() + up_st + up_ax + dn_st, dn_ax, h_dn));

    // Exact FP32 reference from dequantize_host
    std::vector<float> w_up(size_t(F * L)), w_dn(size_t(L * F));
    dequantize_host(GGML_Q3_K, raw_up.data(), w_up.data(), int64_t(w_up.size()));
    dequantize_host(GGML_Q2_K, raw_dn.data(), w_dn.data(), int64_t(w_dn.size()));
    const auto x_f = rng.vec(L, 0.5f);
    std::vector<__half> x_h(L);
    for (int i = 0; i < L; ++i) x_h[size_t(i)] = __float2half(x_f[size_t(i)]);
    std::vector<float> x_hf(L);
    for (int i = 0; i < L; ++i) x_hf[size_t(i)] = __half2float(x_h[size_t(i)]);

    std::vector<float> hid(F);
    for (int f = 0; f < F; ++f) {
        float acc = 0.0f;
        for (int i = 0; i < L; ++i) acc += x_hf[size_t(i)] * w_up[size_t(f * L + i)];
        if (acc <= 0.0f) hid[size_t(f)] = 0.0f;
        else { float c = 16.0f * std::tanh(acc / 16.0f); hid[size_t(f)] = c * c; }
    }
    std::vector<float> ref_y(L, 0.0f);
    for (int o = 0; o < L; ++o) {
        float acc = 0.0f;
        for (int f = 0; f < F; ++f) acc += hid[size_t(f)] * w_dn[size_t(o * F + f)];
        ref_y[size_t(o)] = acc;
    }

    // 1) CPU lane (HostTierCpuExec) parity
    HostTierCpuLayerDesc desc{};
    desc.up_type = GGML_Q3_K;
    desc.down_type = GGML_Q2_K;
    desc.piece[2] = up_st; desc.piece[3] = up_ax;
    desc.piece[4] = dn_st; desc.piece[5] = dn_ax;
    desc.activation = HostTierMoeAct::ClampedReluSqr;
    desc.relu_clamp = 16.0f;
    CHECK(HostTierCpuExec::supports_layer(desc, L, F));
    HostTierCpuExec exec(L, F, 4);
    std::vector<uint16_t> cpu_bf16(L, 0);
    HostTierCpuAssignment asg{0, 0, 0, block.data()};
    exec.run(desc, x_hf.data(), 1, &asg, 1, cpu_bf16.data());

    // 2) GPU lane (expert_matvec + ClampedReluSqr + expert_matvec) parity
    DevBuf<uint8_t> d_up_w(up_st), d_up_ax(up_ax), d_dn_w(dn_st), d_dn_ax(dn_ax);
    CHECK(cudaMemcpy(d_up_w.p, block.data(), up_st, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_up_ax.p, block.data() + up_st, up_ax, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_dn_w.p, block.data() + up_st + up_ax, dn_st, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_dn_ax.p, block.data() + up_st + up_ax + dn_st, dn_ax, cudaMemcpyHostToDevice) == cudaSuccess);
    Mat g_up{d_up_w.p, h_up.type, F, L, d_up_ax.p, h_up.fmt};
    Mat g_dn{d_dn_w.p, h_dn.type, L, F, d_dn_ax.p, h_dn.fmt};
    DevBuf<__half> d_x(L), d_act(F);
    d_x.upload(x_h);
    DevBuf<int> d_ids(1);
    d_ids.upload(std::vector<int>{0});
    DevBuf<__nv_bfloat16> d_up_out(F), d_dn_out(L);
    g_up.fmt->expert_matvec(g_up, d_x.p, d_up_out.p, F, d_ids.p, 1, 1, false, nullptr);
    clamped_relu_sqr_bf16_to_half(d_up_out.p, d_act.p, F, 16.0f, nullptr);
    g_dn.fmt->expert_matvec(g_dn, d_act.p, d_dn_out.p, L, d_ids.p, 1, 1, true, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const auto gpu_bf16 = d_dn_out.download(L);

    double dot_cpu = 0.0, dot_gpu = 0.0, n_ref = 0.0, n_cpu = 0.0, n_gpu = 0.0;
    for (int i = 0; i < L; ++i) {
        const uint32_t uc = uint32_t(cpu_bf16[size_t(i)]) << 16;
        float cy = 0.0f;
        std::memcpy(&cy, &uc, 4);
        const float gy = __bfloat162float(gpu_bf16[size_t(i)]);
        dot_cpu += double(ref_y[size_t(i)]) * double(cy);
        dot_gpu += double(ref_y[size_t(i)]) * double(gy);
        n_ref += double(ref_y[size_t(i)]) * double(ref_y[size_t(i)]);
        n_cpu += double(cy) * double(cy);
        n_gpu += double(gy) * double(gy);
    }
    const double cos_cpu = dot_cpu / (std::sqrt(n_ref) * std::sqrt(n_cpu));
    const double cos_gpu = dot_gpu / (std::sqrt(n_ref) * std::sqrt(n_gpu));
    std::fprintf(stderr, "nemochonk-cuda: Q3_K+Q2_K GPU cos=%.6f CPU cos=%.6f\n", cos_gpu, cos_cpu);
    CHECK(cos_gpu > 0.9999 && cos_cpu > 0.999);
}

void test_mtp_cat_norms_and_hc_raw_out() {
    Rng rng;
    const int n = 4, H = 256, S = 3;
    const float eps = 1e-5f;
    const auto emb = rng.vec(size_t(n * H), 1.0f);
    const auto h = rng.vec(size_t(n * H), 1.0f);
    auto enorm = rng.vec(H, 0.2f);
    auto hnorm = rng.vec(H, 0.2f);
    for (float & x : enorm) x += 1.0f;
    for (float & x : hnorm) x += 1.0f;

    auto rms_ref = [&](const std::vector<float> & x, const std::vector<float> & w, int t) {
        double ss = 0.0;
        for (int d = 0; d < H; ++d) {
            const double v = x[size_t(t * H + d)];
            ss += v * v;
        }
        const float inv = float(1.0 / std::sqrt(ss / double(H) + double(eps)));
        std::vector<float> out(static_cast<size_t>(H));
        for (int d = 0; d < H; ++d) out[size_t(d)] = x[size_t(t * H + d)] * inv * w[size_t(d)];
        return out;
    };

    DevBuf<float> d_emb(size_t(n * H)), d_h(size_t(n * H)), d_en(H), d_hn(H), d_out(size_t(n * 2 * H));
    DevBuf<__half> d_outh(size_t(n * 2 * H));
    d_emb.upload(emb);
    d_h.upload(h);
    d_en.upload(enorm);
    d_hn.upload(hnorm);

    for (bool h_first : {false, true}) {
        mtp_cat_norms_f32(d_emb.p, d_h.p, d_en.p, d_hn.p, d_out.p, d_outh.p, H, eps, h_first, n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got = d_out.download(size_t(n * 2 * H));
        const auto goth = d_outh.download(size_t(n * 2 * H));
        std::vector<float> ref(size_t(n * 2 * H));
        for (int t = 0; t < n; ++t) {
            const auto re = rms_ref(emb, enorm, t);
            const auto rh = rms_ref(h, hnorm, t);
            const int oe = h_first ? H : 0;
            const int oh = h_first ? 0 : H;
            std::copy(re.begin(), re.end(), ref.begin() + ptrdiff_t(t * 2 * H + oe));
            std::copy(rh.begin(), rh.end(), ref.begin() + ptrdiff_t(t * 2 * H + oh));
        }
        CHECK(max_diff(got, ref) < 1e-5);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::fabs(__half2float(goth[i]) - ref[i]) < 5e-3f);
        }
    }

    // hc_read_rmsnorm with raw_out != nullptr (both norm_w != nullptr and norm_w == nullptr).
    const auto streams = rng.vec(size_t(n * S * H), 1.0f);
    const auto w_read = rng.vec(S, 0.8f);
    DevBuf<float> d_st(size_t(n * S * H)), d_wr(S), d_y(size_t(n * H)), d_raw(size_t(n * H));
    d_st.upload(streams);
    d_wr.upload(w_read);
    hc_read_rmsnorm(d_st.p, d_wr.p, d_en.p, d_y.p, nullptr, H, eps, n, nullptr, d_raw.p);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const auto got_raw1 = d_raw.download(size_t(n * H));
    const auto got_y1 = d_y.download(size_t(n * H));
    std::vector<float> ref_raw(size_t(n * H));
    for (int t = 0; t < n; ++t) {
        for (int d = 0; d < H; ++d) {
            ref_raw[size_t(t * H + d)] =
                w_read[0] * streams[size_t((t * S + 0) * H + d)] +
                w_read[1] * streams[size_t((t * S + 1) * H + d)] +
                w_read[2] * streams[size_t((t * S + 2) * H + d)];
        }
    }
    CHECK(max_diff(got_raw1, ref_raw) < 1e-5);
    for (int t = 0; t < n; ++t) {
        const auto ry = rms_ref(ref_raw, enorm, t);
        const std::vector<float> gy(got_y1.begin() + ptrdiff_t(t * H), got_y1.begin() + ptrdiff_t((t + 1) * H));
        CHECK(max_diff(gy, ry) < 1e-5);
    }

    // raw_out-only mode (norm_w == nullptr, out_f32 == nullptr).
    CHECK(cudaMemset(d_raw.p, 0, size_t(n * H) * sizeof(float)) == cudaSuccess);
    hc_read_rmsnorm(d_st.p, d_wr.p, nullptr, nullptr, nullptr, H, eps, n, nullptr, d_raw.p);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(max_diff(d_raw.download(size_t(n * H)), ref_raw) < 1e-5);
}

void test_mxfp4_subwarp_tail_rows() {
    // Regression guard for kW=8 (k=768, nb=24) and kW=16 (k=1536, nb=48) sub-warp specializations
    // when rows % 8 != 0: verifies zero warp-shuffle UB and bit-exact matvec == dedup across nc = 1, 2, 3.
    const WeightFormat * wf = expert_weight_format(GGML_MXFP4);
    CHECK(wf != nullptr && wf->has_expert_dedup());

    for (int k : {768, 1536}) {
    const int E = 3, rows = 13;  // odd rows exercises trailing sub-warp exit path
    const size_t raw_exp_b = size_t(rows) * size_t(k / 32) * 17u;
    const size_t st_b = wf->row_bytes(k) * size_t(rows);
    const size_t ax_b = wf->aux_row_bytes(k) * size_t(rows);
    CHECK(st_b > 0 && ax_b > 0);

    std::vector<char> host_w(size_t(E) * st_b, 0), host_aux(size_t(E) * ax_b, 0);
    std::vector<float> ref_w(size_t(E) * size_t(rows) * size_t(k), 0.0f);
    uint32_t seed = 0x51a7c0deu;
    auto next_u8 = [&]() -> uint8_t {
        seed = seed * 1664525u + 1013904223u;
        return uint8_t(seed >> 24);
    };
    for (int e = 0; e < E; ++e) {
        std::vector<char> raw(raw_exp_b);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < k / 32; ++b) {
                char * blk = raw.data() + (size_t(r) * size_t(k / 32) + size_t(b)) * 17u;
                blk[0] = char(uint8_t(125 + (next_u8() % 5)));
                for (int j = 1; j < 17; ++j) blk[j] = char(next_u8());
            }
        }
        Mat tmp{};
        CHECK(wf->load_into(raw.data(), raw.size(), rows, k,
                            host_w.data() + size_t(e) * st_b, st_b,
                            host_aux.data() + size_t(e) * ax_b, ax_b, tmp));
        dequantize_host(GGML_MXFP4, raw.data(),
                        ref_w.data() + size_t(e) * size_t(rows) * size_t(k),
                        int64_t(rows) * int64_t(k));
    }

    DevBuf<uint8_t> d_w(host_w.size()), d_aux(host_aux.size());
    CHECK(cudaMemcpy(d_w.p, host_w.data(), host_w.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_aux.p, host_aux.data(), host_aux.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    Mat m{d_w.p, GGML_MXFP4, rows, k, d_aux.p, wf};

    // 3 tokens, topk = 2 -> assignments: tok0:(e0,e1), tok1:(e0,e2), tok2:(e0,e1) -> nc=3 for e0, nc=2 for e1, nc=1 for e2
    const int n_tok = 3, topk = 2, n_asg = n_tok * topk;
    Rng rng;
    const auto x_f = rng.vec(size_t(n_tok * k), 0.5f);
    std::vector<__half> x_h(x_f.size());
    for (size_t i = 0; i < x_f.size(); ++i) x_h[i] = __float2half(x_f[i]);
    DevBuf<__half> d_x(x_h.size());
    d_x.upload(x_h);

    const std::vector<int> ids = {0, 1, 0, 2, 0, 1};
    DevBuf<int> d_ids{size_t(n_asg)};
    d_ids.upload(ids);
    DevBuf<__nv_bfloat16> d_ymv(size_t(n_asg * rows)), d_ydd(size_t(n_asg * rows));
    wf->expert_matvec(m, d_x.p, d_ymv.p, rows, d_ids.p, n_tok, topk, false, nullptr);

    // Build dedup map: group 0 = e0 (nc=3), group 1 = e1 (nc=2), group 2 = e2 (nc=1)
    std::vector<int> dmap(3u * size_t(tqllm_cuda::kDedupStride), 0);
    auto set_grp = [&](int g, int e, std::initializer_list<int> toks, std::initializer_list<int> outs) {
        int * r = dmap.data() + size_t(g) * size_t(tqllm_cuda::kDedupStride);
        r[0] = e;
        r[1] = int(toks.size());
        int c = 0;
        for (int t : toks) r[2 + c++] = t;
        c = 0;
        for (int o : outs) r[2 + tqllm_cuda::kDedupCols + c++] = o;
    };
    set_grp(0, 0, {0, 1, 2}, {0, 2, 4});
    set_grp(1, 1, {0, 2}, {1, 5});
    set_grp(2, 2, {1}, {3});
    DevBuf<int> d_dmap(dmap.size());
    d_dmap.upload(dmap);
    wf->expert_matvec_dedup(m, d_x.p, d_ydd.p, rows, d_dmap.p, 3, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    const auto got_mv = d_ymv.download(size_t(n_asg * rows));
    const auto got_dd = d_ydd.download(size_t(n_asg * rows));
    for (int a = 0; a < n_asg; ++a) {
        const int tok = a / topk;
        const int e = ids[size_t(a)];
        for (int r = 0; r < rows; ++r) {
            const size_t idx = size_t(a * rows + r);
            // Bit-identical matvec vs dedup
            uint16_t b_mv = 0, b_dd = 0;
            std::memcpy(&b_mv, &got_mv[idx], 2);
            std::memcpy(&b_dd, &got_dd[idx], 2);
            CHECK(b_mv == b_dd);
            float ref = 0.0f;
            for (int c = 0; c < k; ++c) {
                ref += __half2float(x_h[size_t(tok * k + c)]) * ref_w[(size_t(e) * size_t(rows) + size_t(r)) * size_t(k) + size_t(c)];
            }
            CHECK(std::fabs(__bfloat162float(got_mv[idx]) - ref) < 0.05f * (1.0f + std::fabs(ref)));
        }
    }
    }
}

void test_mtp_draft_prob_kernels() {
    Rng rng;
    const int V = 8192;
    auto logits = rng.vec(size_t(V), 1.5f);
    logits[123] = NAN;
    logits[456] = INFINITY;
    logits[789] = -INFINITY;
    logits[2048] = 6.5f;
    logits[5000] = 6.5f;  // tie: lowest index (2048) must win

    double m = -INFINITY;
    for (float v : logits) if (std::isfinite(v)) m = std::max(m, double(v));
    double denom = 0.0;
    for (float v : logits) if (std::isfinite(v)) denom += std::exp(double(v) - m);
    const double ref_p1 = 1.0 / denom;

    const float temp = 0.7f, inv_t = 1.0f / temp;
    const int pick = 1000;
    double ms = -INFINITY;
    for (float v : logits) if (std::isfinite(v)) ms = std::max(ms, double(v) * inv_t);
    double ds = 0.0;
    for (float v : logits) if (std::isfinite(v)) ds += std::exp(double(v) * inv_t - ms);
    const double ref_ps = std::exp(double(logits[pick]) * inv_t - ms) / ds;

    DevBuf<float> d_logits(static_cast<size_t>(V)), d_prob(1), d_scr(kProbScratchFloats);
    DevBuf<int> d_id(1);
    for (float * scr : {static_cast<float *>(nullptr), d_scr.p}) {
        std::vector<float> lc = logits;
        d_logits.upload(lc);
        argmax_top1_prob(d_logits.p, V, d_id.p, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_id.download(1)[0] == 2048);
        CHECK(std::fabs(double(d_prob.download(1)[0]) - ref_p1) < 1e-5);

        d_id.upload(std::vector<int>{pick});
        token_softmax_prob(d_logits.p, V, d_id.p, inv_t, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(std::fabs(double(d_prob.download(1)[0]) - ref_ps) < 1e-5);

        // Cross-block & cross-warp tie: index 1023 vs 1024 -> lower index 1023 must win
        lc[2048] = 0.0f; lc[5000] = 0.0f; lc[1023] = 9.0f; lc[1024] = 9.0f;
        d_logits.upload(lc);
        argmax_top1_prob(d_logits.p, V, d_id.p, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_id.download(1)[0] == 1023);

        d_id.upload(std::vector<int>{1023});
        token_softmax_prob(d_logits.p, V, d_id.p, 1e38f, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(std::fabs(d_prob.download(1)[0] - 0.5f) < 1e-5f);
        token_softmax_prob(d_logits.p, V, d_id.p, INFINITY, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(std::fabs(d_prob.download(1)[0] - 0.5f) < 1e-5f);

        for (float bad_t : {-1.0f, 0.0f, float(NAN)}) {
            token_softmax_prob(d_logits.p, V, d_id.p, bad_t, d_prob.p, nullptr, scr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess && d_prob.download(1)[0] == 0.0f);
        }
        for (int bad_i : {-1, 123}) {  // OOB and NaN logit at index 123
            d_id.upload(std::vector<int>{bad_i});
            token_softmax_prob(d_logits.p, V, d_id.p, 1.0f, d_prob.p, nullptr, scr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess && d_prob.download(1)[0] == 0.0f);
        }
        for (int vn : {4096, 4097, 16385}) {  // 1-block/2-stage threshold & non-4-multiple tail
            std::vector<float> lv(size_t(vn), -3.0f);
            lv[size_t(vn - 1)] = 4.0f; lv[size_t(vn / 2)] = 4.0f;
            DevBuf<float> dlv(lv.size()); dlv.upload(lv);
            argmax_top1_prob(dlv.p, vn, d_id.p, d_prob.p, nullptr, scr);
            const float ref_p = 1.0f / (2.0f + float(vn - 2) * std::exp(-7.0f));
            CHECK(cudaDeviceSynchronize() == cudaSuccess && d_id.download(1)[0] == vn / 2 && std::fabs(d_prob.download(1)[0] - ref_p) < 1e-4f);
        }

        std::vector<float> tiny_neg(100, -50.0f);
        tiny_neg[7] = -40.0f;
        d_logits.upload(tiny_neg);
        argmax_top1_prob(d_logits.p, 1, d_id.p, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_id.download(1)[0] == 0 && std::fabs(d_prob.download(1)[0] - 1.0f) < 1e-6f);
        argmax_top1_prob(d_logits.p, 100, d_id.p, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_id.download(1)[0] == 7 && d_prob.download(1)[0] > 0.99f);

        std::vector<float> all_nan(size_t(V), NAN);
        d_logits.upload(all_nan);
        argmax_top1_prob(d_logits.p, V, d_id.p, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_id.download(1)[0] == -1 && d_prob.download(1)[0] == 0.0f);
        d_id.upload(std::vector<int>{0});
        token_softmax_prob(d_logits.p, V, d_id.p, 1.0f, d_prob.p, nullptr, scr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_prob.download(1)[0] == 0.0f);
    }
    std::fprintf(stderr, "nemochonk-cuda: argmax_top1_prob + token_softmax_prob OK\n");
}

void test_mxfp4_expert_gemm() {
    Rng rng;
    static constexpr float kE2m1[16] = {
        0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
        0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
    };
    auto e8m0_cpu = [](uint8_t e) -> float {
        return std::ldexp(1.0f, int(e) - 128);
    };

    struct Case { int rows, k, experts, topk; bool per_expert; bool exhaustive; };
    const Case cases[] = {
        {195, 96, 6, 2, false, true},      // non-128-multiple & odd rows (scalar epilogue, exhaustive oracle over all warps)
        {132, 32, 4, 1, false, true},      // nb == 1 (k=32) + mixed vectorized/scalar M-tiles + pure subnormal/overflow E8M0 rows
        {256, 1536, 8, 1, true, false},    // Flash latent dim k=1536 (vectorized uint2 epilogue, multi-tile)
    };
    for (const auto & tc : cases) {
        const int nb = tc.k / 32;
        const size_t total_rows = size_t(tc.experts) * size_t(tc.rows);
        std::vector<uint8_t> h_w(total_rows * size_t(tc.k / 2));
        std::vector<uint8_t> h_aux(total_rows * size_t(nb));
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = uint8_t(rng.next() & 0xFFu);
        for (size_t r = 0; r < total_rows; ++r) {
            const int local_r = int(r % size_t(tc.rows));
            for (int b = 0; b < nb; ++b) {
                uint8_t sc = uint8_t(120 + (rng.next() % 9));
                // Dedicated all-subnormal / FP16-underflowing rows and FP16-overflowing rows (scale applied in FP32)
                if (local_r == 1) sc = uint8_t(100 + (b % 5));       // 2^-28 .. 2^-24 (would underflow to 0 in FP16)
                else if (local_r == 2) sc = uint8_t(b & 1);          // true FP32 subnormal e8m0 (0 -> 2^-128, 1 -> 2^-127)
                else if (local_r == 3) sc = 142u;                    // 2^+14 (would overflow FP16 with E2M1=12 -> 196608)
                h_aux[r * size_t(nb) + size_t(b)] = sc;
            }
        }

        // Counts include 0 (empty expert), 1, 17, 64, and 79 (> BN=64 -> 2 tiles for same expert)
        std::vector<int> counts(size_t(tc.experts), 0);
        const int pattern[] = {0, 79, 1, 64, 0, 17, 5, 65};
        int total_asg = 0;
        int cap = 0;
        for (int e = 0; e < tc.experts; ++e) {
            counts[size_t(e)] = pattern[e % 8];
            total_asg += counts[size_t(e)];
            cap = std::max(cap, counts[size_t(e)]);
        }
        const int n_xrows = tc.per_expert ? total_asg : ((total_asg + tc.topk - 1) / tc.topk + 1);
        std::vector<int> groups(size_t(tc.experts) * size_t(cap), -1);
        int next_a = 0;
        for (int e = 0; e < tc.experts; ++e) {
            for (int j = 0; j < counts[size_t(e)]; ++j) {
                groups[size_t(e) * size_t(cap) + size_t(j)] = next_a++;
            }
        }
        // Inject a negative sentinel entry inside an active expert group to test `a < 0` handling
        int skip_a = -1;
        if (tc.experts >= 2 && counts[1] > 10) {
            skip_a = groups[size_t(cap) + 5u];
            groups[size_t(cap) + 5u] = -1;
        }
        std::vector<__half> h_x(size_t(n_xrows) * size_t(tc.k));
        for (size_t i = 0; i < h_x.size(); ++i) {
            const float v = (float(int(rng.next() % 2001) - 1000) / 1000.0f) * 0.5f;
            h_x[i] = __float2half_rn(v);
        }

        DevBuf<uint8_t> d_w(h_w.size()), d_aux(h_aux.size());
        DevBuf<__half> d_x(h_x.size());
        DevBuf<int> d_counts(counts.size()), d_groups(groups.size());
        DevBuf<__nv_bfloat16> d_y_std(size_t(total_asg) * size_t(tc.rows));
        DevBuf<__nv_bfloat16> d_y_cmp(size_t(total_asg) * size_t(tc.rows));
        d_w.upload(h_w); d_aux.upload(h_aux); d_x.upload(h_x);
        d_counts.upload(counts); d_groups.upload(groups);
        CHECK(cudaMemset(d_y_std.p, 0, size_t(total_asg) * size_t(tc.rows) * sizeof(__nv_bfloat16)) == cudaSuccess);
        CHECK(cudaMemset(d_y_cmp.p, 0, size_t(total_asg) * size_t(tc.rows) * sizeof(__nv_bfloat16)) == cudaSuccess);

        // Compact path must work with counts == nullptr when host_counts != nullptr
        tqllm_cuda::mxfp4_expert_gemm(d_w.p, d_aux.p, d_x.p, d_y_std.p, tc.rows, tc.k,
                                      d_counts.p, d_groups.p, cap, tc.experts, tc.topk, tc.per_expert, nullptr);
        tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_w.p, d_aux.p, d_x.p, d_y_cmp.p, tc.rows, tc.k,
                                                       nullptr, counts.data(), d_groups.p, cap,
                                                       tc.experts, tc.topk, tc.per_expert, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto y_std = d_y_std.download(size_t(total_asg) * size_t(tc.rows));
        const auto y_cmp = d_y_cmp.download(size_t(total_asg) * size_t(tc.rows));
        for (size_t i = 0; i < y_std.size(); ++i) {
            CHECK(std::memcmp(&y_std[i], &y_cmp[i], sizeof(__nv_bfloat16)) == 0);
        }
        if (skip_a >= 0) {
            for (int r = 0; r < tc.rows; ++r) {
                CHECK(__bfloat162float(y_cmp[size_t(skip_a) * size_t(tc.rows) + size_t(r)]) == 0.0f);
            }
        }

        double max_rel = 0.0;
        double max_sub_rel = 0.0;
        for (int e = 0; e < tc.experts; ++e) {
            const int cnt = counts[size_t(e)];
            for (int j = 0; j < cnt; ++j) {
                if (!tc.exhaustive && j != 0 && j != 1 && j != 33 && j != 63 && j != 64 && j != cnt - 1) continue;
                const int a = groups[size_t(e) * size_t(cap) + size_t(j)];
                if (a < 0) continue;
                const int xr = tc.per_expert ? a : (a / tc.topk);
                for (int r = 0; r < tc.rows; ++r) {
                    if (!tc.exhaustive && r != 0 && r != 1 && r != 2 && r != 3 && r != 37 && r != 127 && r != 128 && r != tc.rows - 1) continue;
                    const size_t ridx = size_t(e) * size_t(tc.rows) + size_t(r);
                    double ref = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const float sc = e8m0_cpu(h_aux[ridx * size_t(nb) + size_t(b)]);
                        double bsum = 0.0;
                        const uint8_t * wp = h_w.data() + ridx * size_t(tc.k / 2) + size_t(b) * 16u;
                        const __half * xp = h_x.data() + size_t(xr) * size_t(tc.k) + size_t(b) * 32u;
                        for (int q = 0; q < 16; ++q) {
                            bsum += double(kE2m1[wp[q] & 0xFu]) * double(__half2float(xp[q]));
                            bsum += double(kE2m1[wp[q] >> 4]) * double(__half2float(xp[16 + q]));
                        }
                        ref += double(sc) * bsum;
                    }
                    const float got = __bfloat162float(y_cmp[size_t(a) * size_t(tc.rows) + size_t(r)]);
                    if (r == 1 || r == 2) {
                        // Subnormal / FP16-underflow rows: check true relative error against ref (not clamped at 1.0)
                        const double s_err = std::fabs(double(got) - ref) / std::max(1e-36, std::fabs(ref));
                        if (std::fabs(ref) > 1e-35) max_sub_rel = std::max(max_sub_rel, s_err);
                    } else {
                        const double err = std::fabs(double(got) - ref) / std::max(1.0, std::fabs(ref));
                        max_rel = std::max(max_rel, err);
                    }
                }
            }
        }
        std::fprintf(stderr, "nemochonk-cuda: mxfp4_expert_gemm [%dx%d per_exp=%d] exact std==compact, max_rel=%.6f sub_rel=%.6f\n",
                     tc.rows, tc.k, tc.per_expert ? 1 : 0, max_rel, max_sub_rel);
        CHECK(max_rel < 1e-2);
        CHECK(max_sub_rel < 2e-2);
    }

    // Multi-batch flush test (> 256 active tiles) + counts > capacity clamping + 16-byte alignment rejection
    {
        const int E = 300, rows = 32, k = 32, cap = 1;
        std::vector<uint8_t> h_w(size_t(E) * size_t(rows) * size_t(k / 2), 0x11u);  // all +1.0 E2M1
        std::vector<uint8_t> h_aux(size_t(E) * size_t(rows), 128u);                 // scale 1.0
        std::vector<__half> h_x(size_t(E) * size_t(k), __float2half_rn(0.5f));
        std::vector<int> counts(size_t(E), 5);  // > cap=1 to test clamping
        std::vector<int> groups(size_t(E), 0);
        for (int e = 0; e < E; ++e) groups[size_t(e)] = e;
        DevBuf<uint8_t> d_w(h_w.size()), d_aux(h_aux.size());
        DevBuf<__half> d_x(h_x.size());
        DevBuf<int> d_counts(counts.size()), d_groups(groups.size());
        DevBuf<__nv_bfloat16> d_y(size_t(E) * size_t(rows));
        d_w.upload(h_w); d_aux.upload(h_aux); d_x.upload(h_x);
        d_counts.upload(counts); d_groups.upload(groups);
        tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_w.p, d_aux.p, d_x.p, d_y.p, rows, k,
                                                       nullptr, counts.data(), d_groups.p, cap, E, 1, true, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto y_mb = d_y.download(size_t(E) * size_t(rows));
        for (int e = 0; e < E; ++e) {
            // 32 elements of 1.0 * 0.5 = 16.0
            CHECK(std::fabs(__bfloat162float(y_mb[size_t(e) * size_t(rows)]) - 16.0f) < 0.25f);
        }
        bool caught_align = false;
        try {
            tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_w.p, d_aux.p, d_x.p + 1, d_y.p, rows, k,
                                                           nullptr, counts.data(), d_groups.p, cap, E, 1, true, nullptr);
        } catch (const std::invalid_argument &) {
            caught_align = true;
        }
        CHECK(caught_align);
    }
}

void test_lazy_vmm_kv_grow_rollback_and_shrink() {
    struct MockVmmKvMemory final : KvMemory {
        size_t gran = 16384;
        int fail_after = -1;
        uintptr_t next_va = 0x10000000u;
        std::map<void *, size_t> reserved;
        std::map<void *, size_t> active_maps;

        void * device_alloc(size_t) override { return nullptr; }
        void device_free(void *) override {}
        void * host_alloc(size_t) override { return nullptr; }
        void host_free(void *) override {}
        void copy(void *, const void *, size_t) override {}
        size_t granule() const override { return gran; }
        void * reserve(size_t n) override {
            CHECK(n > 0 && (n % gran) == 0);
            void * p = reinterpret_cast<void *>(next_va);
            next_va += n + gran;
            reserved[p] = n;
            return p;
        }
        bool map(void * at, size_t n, KvTier tier) override {
            CHECK(tier == KvTier::device && n == gran);
            if (fail_after == 0) return false;
            if (fail_after > 0) --fail_after;
            CHECK(active_maps.find(at) == active_maps.end());
            active_maps[at] = n;
            return true;
        }
        void unmap(void * at, size_t n) override {
            auto it = active_maps.find(at);
            CHECK(it != active_maps.end() && it->second == n);
            active_maps.erase(it);
        }
        void unreserve(void * base, size_t n) override {
            auto rit = reserved.find(base);
            CHECK(rit != reserved.end() && rit->second == n);
            const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
            const uintptr_t hi = lo + n;
            for (auto it = active_maps.begin(); it != active_maps.end();) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(it->first);
                if (a >= lo && a + it->second <= hi) it = active_maps.erase(it);
                else ++it;
            }
            reserved.erase(rit);
        }
    };

    MockVmmKvMemory mock;
    NemoChonkKv kv;
    kv.init(mock, /*layers=*/2, /*rows=*/128, /*key_row=*/512, /*value_row=*/512, /*init_rows=*/32);
    CHECK(kv.lazy());
    CHECK(kv.mapped_bytes() == 2u * 2u * 16384u);
    CHECK(kv.full_bytes() == 2u * 8u * 16384u);
    CHECK(kv.bytes_needed_for(32) == 0u);
    CHECK(kv.bytes_needed_for(96) == 2u * 4u * 16384u);
    void * const k0 = kv.base(0, true);
    void * const v1 = kv.base(1, false);
    CHECK(k0 != nullptr && v1 != nullptr);

    // Grow 32 -> 96 rows (adds 2 granules per layer/side = 8 maps)
    kv.ensure_mapped(96);
    CHECK(kv.mapped_bytes() == 2u * 6u * 16384u);
    CHECK(mock.active_maps.size() == 12u);
    CHECK(kv.base(0, true) == k0 && kv.base(1, false) == v1);

    // Inject mid-grow OOM on 96 -> 128 rows: must roll back atomically to exact prior state
    mock.fail_after = 2;
    bool threw_oom = false;
    try {
        kv.ensure_mapped(128);
    } catch (const std::runtime_error &) {
        threw_oom = true;
    }
    CHECK(threw_oom);
    CHECK(kv.mapped_bytes() == 2u * 6u * 16384u);
    CHECK(mock.active_maps.size() == 12u);

    // Clear OOM fault and finish growing to 128 rows
    mock.fail_after = -1;
    kv.ensure_mapped(128);
    CHECK(kv.mapped_bytes() == kv.full_bytes());
    CHECK(kv.bytes_needed_for(128) == 0u);
    CHECK(mock.active_maps.size() == 16u);

    // Shrink back to 32 rows (unmaps exact granules, preserves base pointers)
    CHECK(kv.can_shrink_to(32));
    const size_t freed = kv.shrink_to_rows(32);
    CHECK(freed == 2u * 6u * 16384u);
    CHECK(kv.mapped_bytes() == 2u * 2u * 16384u);
    CHECK(mock.active_maps.size() == 4u);
    CHECK(!kv.can_shrink_to(32));
    CHECK(kv.base(0, true) == k0 && kv.base(1, false) == v1);

    kv.reset();
    CHECK(!kv.lazy());
    CHECK(mock.active_maps.empty());
    CHECK(mock.reserved.empty());

    // RAII destructor cleanup without explicit reset() + value_row == 0 (dsa_ik_kv) + flat fallback (init_rows == rows).
    {
        NemoChonkKv ik_kv;
        ik_kv.init(mock, /*layers=*/2, /*rows=*/128, /*key_row=*/256, /*value_row=*/0, /*init_rows=*/64);
        CHECK(ik_kv.lazy());
        CHECK(ik_kv.base(0, true) != nullptr && ik_kv.base(0, false) == nullptr);
        CHECK(ik_kv.mapped_bytes() == 2u * 16384u && ik_kv.full_bytes() == 4u * 16384u);
        ik_kv.ensure_mapped(128);
        CHECK(ik_kv.mapped_bytes() == ik_kv.full_bytes());
        // Intentionally omit ik_kv.reset(): ~NemoChonkKv() must unreserve all VA/maps cleanly!
    }
    CHECK(mock.active_maps.empty());
    CHECK(mock.reserved.empty());

    // Real CUDA VMM smoke check (grow, write/read sentinel past init_rows, shrink, reset)
    auto cu_mem = make_cuda_kv_memory(nullptr);
    if (cu_mem && cu_mem->granule() > 0) {
        const size_t gran = cu_mem->granule();
        const size_t row_b = 512u;
        const int init_r = int((gran + row_b - 1u) / row_b);
        const int max_r = init_r * 3;
        NemoChonkKv rkv;
        rkv.init(*cu_mem, /*layers=*/1, max_r, row_b, row_b, init_r);
        CHECK(rkv.lazy());
        CHECK(rkv.mapped_bytes() == 2u * gran);
        rkv.ensure_mapped(init_r * 2);
        CHECK(rkv.mapped_bytes() == 4u * gran);
        const uint32_t pat = 0x5A3C96E1u;
        uint32_t got = 0u;
        char * dst = static_cast<char *>(rkv.base(0, true)) + size_t(init_r + 17) * row_b;
        CHECK(cudaMemcpy(dst, &pat, sizeof(pat), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemcpy(&got, dst, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(got == pat);
        CHECK(rkv.shrink_to_rows(init_r) == 2u * gran);
        CHECK(rkv.mapped_bytes() == 2u * gran);
        rkv.reset();
    }
    std::fprintf(stderr, "nemochonk-cuda: lazy VMM KV grow/rollback/shrink OK\n");
}

void test_mxfp4_large_load_into_and_borrow_scratch() {
    // 1) Large MXFP4 load_into (>= 64 KiB -> NT-store AVX2 path) exact byte verification.
    const WeightFormat * wf = expert_weight_format(GGML_MXFP4);
    CHECK(wf && wf->has_load_into());
    constexpr int R = 512, C = 512;
    const int nb = C / 32;
    Rng rng(1337u);
    std::vector<uint8_t> raw(size_t(R) * size_t(nb) * 17u);
    for (uint8_t & b : raw) b = uint8_t(rng.next() & 0xffu);
    const size_t w_b = wf->row_bytes(C) * size_t(R);
    const size_t a_b = wf->aux_row_bytes(C) * size_t(R);
    CHECK(w_b == size_t(R) * size_t(C / 2) && w_b >= 65536u && a_b == size_t(R) * size_t(nb));
    std::vector<uint8_t> w_out(w_b, 0x55u), a_out(a_b, 0xAAu);
    Mat m{};
    CHECK(wf->load_into(reinterpret_cast<const char *>(raw.data()), raw.size(), R, C,
                        reinterpret_cast<char *>(w_out.data()), w_b,
                        reinterpret_cast<char *>(a_out.data()), a_b, m));
    for (int blk = 0; blk < R * nb; ++blk) {
        CHECK(a_out[size_t(blk)] == raw[size_t(blk) * 17u]);
        CHECK(std::memcmp(w_out.data() + size_t(blk) * 16u, raw.data() + size_t(blk) * 17u + 1u, 16u) == 0);
    }

    // 2) NemoChonkSuperWork::borrow_dequant_and_scratch: null bank, odd sw_slots, separate vs aliased vs OOM.
    constexpr int E = 8, H = 128, F = 128, slots = 4;
    const size_t up_raw_b = size_t(F) * size_t(H / 32) * 17u;
    std::vector<char> dummy(up_raw_b, 0);
    auto payload = [&](int, int) {
        std::array<ExpertPayload, 3> pl{};
        pl[1] = {GGML_MXFP4, {dummy.data(), dummy.size()}};
        pl[2] = {GGML_MXFP4, {dummy.data(), dummy.size()}};
        return pl;
    };
    MixedExpertCache bank(1, E, H, F, slots, size_t(64) << 20, payload, nullptr);
    const size_t slot_b = 2u * (size_t(F) * size_t(H / 2) + size_t(F) * size_t(H / 32));
    const size_t dq_elems = 1u << 20;  // 2 MiB FP16
    const size_t dq_b = dq_elems * sizeof(__half);
    const size_t scr4_b = slot_b * 4u + 6u * (size_t(65536) + 256u);
    const size_t pad = size_t(4) << 20;

    // 2a) Null bank disables scratch cleanly while still borrowing dequant_half.
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        __half * dq = nullptr;
        size_t dq_n = 0;
        bool att = true;
        const bool aliased = sp.borrow_dequant_and_scratch(true, dq_elems, true, 4, slot_b,
                                                           pad + dq_b + scr4_b + (size_t(1) << 20), pad,
                                                           dq, dq_n, nullptr, att);
        CHECK(!aliased && !att && dq != nullptr && dq_n == dq_elems);
    }
    // 2b) Odd sw_slots=5 normalizes to 4 (separate buffers); sw_slots=1 disables scratch.
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        __half * dq = nullptr;
        size_t dq_n = 0;
        bool att = false;
        const bool aliased = sp.borrow_dequant_and_scratch(true, dq_elems, true, 5, slot_b,
                                                           pad + dq_b + scr4_b + (size_t(1) << 20), pad,
                                                           dq, dq_n, &bank, att);
        CHECK(!aliased && att && dq != nullptr && dq_n == dq_elems && bank.transient_scratch_slots() == 4);
        bank.detach_external_transient_scratch();
        CHECK(bank.transient_scratch_slots() == 0);
    }
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        __half * dq = nullptr;
        size_t dq_n = 0;
        bool att = true;
        const bool aliased = sp.borrow_dequant_and_scratch(false, 0, true, 1, slot_b,
                                                           pad + scr4_b + (size_t(1) << 20), pad,
                                                           dq, dq_n, &bank, att);
        CHECK(!aliased && !att && dq == nullptr && bank.transient_scratch_slots() == 0);
    }
    // 2c) Tight free_v (fits max(dq, scr4) but not dq + scr4) aliases into one shared buffer.
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        __half * dq = nullptr;
        size_t dq_n = 0;
        bool att = false;
        const size_t tight_free = pad + std::max(dq_b, scr4_b) + 4096u;
        CHECK(tight_free < pad + dq_b + scr4_b);
        const bool aliased = sp.borrow_dequant_and_scratch(true, dq_elems, true, 4, slot_b,
                                                           tight_free, pad, dq, dq_n, &bank, att);
        CHECK(aliased && att && dq != nullptr && dq_n == dq_elems && bank.transient_scratch_slots() == 4);
        bank.detach_external_transient_scratch();
    }
    // 2d) Insufficient free_v (<= pad) is a clean no-op.
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        __half * dq = nullptr;
        size_t dq_n = 0;
        bool att = true;
        const bool aliased = sp.borrow_dequant_and_scratch(true, dq_elems, true, 4, slot_b,
                                                           pad, pad, dq, dq_n, &bank, att);
        CHECK(!aliased && !att && dq == nullptr && dq_n == 0 && bank.transient_scratch_slots() == 0);
    }
    std::fprintf(stderr, "nemochonk-cuda: MXFP4 large load_into & borrow_dequant_and_scratch OK\n");
}

void test_gdp_hr_order() {
    Rng rng;
    rng.s = 0xCAFEBABE12345678ull;
    auto run_case = [&](int H, int dk, int dv, const char * tag) {
        constexpr int R = 3, N = 4;
        const float decay_min = -20.0f, eps = 1e-5f;
        const auto q = rng.vec(size_t(N * H * dk), 0.3f);
        const auto k = rng.vec(size_t(N * R * H * dk), 0.3f);
        const auto v_rh = rng.vec(size_t(N * R * H * dv), 0.3f);
        const auto g = rng.vec(size_t(N * H * dv), 0.3f);
        const auto alpha = rng.vec(size_t(N * H), 0.5f);
        const auto beta_rh = rng.vec(size_t(N * R * H), 0.5f);
        auto a = rng.vec(size_t(H), 0.2f);
        for (float & x : a) x -= 1.5f;
        const auto dt = rng.vec(size_t(H), 0.5f);
        auto norm = rng.vec(size_t(H * dv), 0.1f);
        for (float & x : norm) x += 1.0f;
        const auto s0 = rng.vec(size_t(H * dk * dv), 0.1f);

        // Permute v_rh [N, R, H, dv] -> v_hr [N, H, R, dv] and beta_rh [N, R, H] -> beta_hr [N, H, R].
        std::vector<float> v_hr(v_rh.size()), beta_hr(beta_rh.size());
        for (int t = 0; t < N; ++t) {
            for (int r = 0; r < R; ++r) {
                for (int h = 0; h < H; ++h) {
                    const size_t rh = (size_t(t) * size_t(R) + size_t(r)) * size_t(H) + size_t(h);
                    const size_t hr = (size_t(t) * size_t(H) + size_t(h)) * size_t(R) + size_t(r);
                    std::memcpy(v_hr.data() + hr * size_t(dv), v_rh.data() + rh * size_t(dv), size_t(dv) * sizeof(float));
                    beta_hr[hr] = beta_rh[rh];
                }
            }
        }

        DevBuf<float> dq(q.size()), dk_b(k.size()), dv_rh(v_rh.size()), dv_hr(v_hr.size()), dg(g.size());
        DevBuf<float> dal(alpha.size()), dbe_rh(beta_rh.size()), dbe_hr(beta_hr.size());
        DevBuf<float> da(a.size()), ddt(dt.size()), dnm(norm.size());
        DevBuf<float> ds_ref(s0.size()), ds_got(s0.size()), do_ref(size_t(N * H * dv)), do_got(size_t(N * H * dv));
        dq.upload(q); dk_b.upload(k); dv_rh.upload(v_rh); dv_hr.upload(v_hr); dg.upload(g);
        dal.upload(alpha); dbe_rh.upload(beta_rh); dbe_hr.upload(beta_hr);
        da.upload(a); ddt.upload(dt); dnm.upload(norm);

        ds_ref.upload(s0);
        gdp_recurrence_mamba2(dq.p, dk_b.p, dv_rh.p, dg.p, dal.p, dbe_rh.p, da.p, ddt.p, dnm.p,
                              ds_ref.p, do_ref.p, H, dk, dv, R, decay_min, eps, N, nullptr, false, false);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto ref_o = do_ref.download(size_t(N * H * dv));
        const auto ref_s = ds_ref.download(s0.size());

        for (bool b_hr : {false, true}) {
            ds_got.upload(s0);
            gdp_recurrence_mamba2(dq.p, dk_b.p, dv_hr.p, dg.p, dal.p, b_hr ? dbe_hr.p : dbe_rh.p,
                                  da.p, ddt.p, dnm.p, ds_got.p, do_got.p,
                                  H, dk, dv, R, decay_min, eps, N, nullptr, /*v_hr_order=*/true, b_hr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_o = do_got.download(size_t(N * H * dv));
            const auto got_s = ds_got.download(s0.size());
            CHECK(max_diff(got_o, ref_o) < 1e-6);
            CHECK(max_diff(got_s, ref_s) < 1e-6);
        }
        std::fprintf(stderr, "nemochonk-cuda: GDP HR-order (%s %dx%dx%d) EXACT\n", tag, H, dk, dv);
    };
    run_case(40, 128, 64, "128x64");
    run_case(4, 32, 16, "generic");
}

void test_host_chunk_mmap_returns_ram_under_mallopt() {
    size_t mapped = 123;
    CHECK(nemochonk_mmap_host_chunk(0, true, mapped) == nullptr && mapped == 0);
    CHECK(nemochonk_mmap_host_chunk(std::numeric_limits<size_t>::max() - 1024u, true, mapped) == nullptr && mapped == 0);

#if defined(__linux__)
    auto read_vm_rss_bytes = []() -> size_t {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                const char * p = line.c_str() + 6;
                while (*p == ' ' || *p == '\t') ++p;
                const unsigned long long kb = std::strtoull(p, nullptr, 10);
                return size_t(kb) * 1024u;
            }
        }
        return 0u;
    };

#if defined(__GLIBC__)
    // Reproduce tqserve's 1 GiB load-time heap thresholds: posix_memalign/free retained freed
    // 512 MiB chunks inside glibc's arena; mmap/munmap must return pages to Linux synchronously.
    (void) mallopt(M_MMAP_THRESHOLD, 1 << 30);
    (void) mallopt(M_TRIM_THRESHOLD, 1 << 30);
#endif

    constexpr size_t kChunkB = size_t(64) << 20;
    constexpr size_t kThpAlign = size_t(2) << 20;
    const size_t rss0 = read_vm_rss_bytes();
    void * p = nemochonk_mmap_host_chunk(kChunkB, /*align_2m=*/true, mapped);
    CHECK(p != nullptr && mapped == kChunkB);
    CHECK((reinterpret_cast<uintptr_t>(p) & (kThpAlign - 1u)) == 0);
    std::memset(p, 0x5A, mapped);
    CHECK(cudaHostRegister(p, mapped, cudaHostRegisterPortable) == cudaSuccess);
    const size_t rss_peak = read_vm_rss_bytes();
    CHECK(cudaHostUnregister(p) == cudaSuccess);
    nemochonk_munmap_host_chunk(p, mapped);
    const size_t rss_after = read_vm_rss_bytes();
    if (rss0 > 0) {
        CHECK(rss_peak >= rss0 + (size_t(48) << 20));
        CHECK(rss_after <= rss0 + (size_t(16) << 20));
    }

    // Non-2M page-aligned chunk check
    const size_t odd_b = (size_t(5) << 20) + 123u;
    void * p2 = nemochonk_mmap_host_chunk(odd_b, /*align_2m=*/false, mapped);
    CHECK(p2 != nullptr && mapped >= odd_b && (mapped % 4096u) == 0);
    std::memset(p2, 0xA5, odd_b);
    nemochonk_munmap_host_chunk(p2, mapped);

    // Super-window h_host (96 MiB) must be released back to Linux on ~NemoChonkSuperWork(),
    // even while SuperStageCache remains alive across decode/rebalance.
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    NemoChonkCuda::SuperStageCache sw_cache;
    // Warm SuperStageCache pinned metadata once so only transient h_host changes RSS in the second scope.
    for (int iter = 0; iter < 2; ++iter) {
        const size_t sw_rss0 = read_vm_rss_bytes();
        size_t sw_rss_peak = 0;
        {
            nemochonk_detail::NemoChonkSuperWork sp;
            sp.allocate(/*tokens=*/2048, /*chunk=*/512, /*H=*/4096, /*S=*/3, /*L=*/128, /*E=*/16, /*K=*/2,
                        st, nullptr, nullptr, sw_cache, /*scr_half=*/0, /*max_expert_slot_bytes=*/0,
                        /*in_vram_streams=*/false, /*want_cpu_stage=*/false, nullptr, /*n_subs=*/4, false);
            CHECK(sp.h_host != nullptr && sp.h_host_bytes >= (size_t(96) << 20));
            std::memset(sp.h_host, 0x3C, sp.h_host_bytes);
            sw_rss_peak = read_vm_rss_bytes();
        }
        const size_t sw_rss_after = read_vm_rss_bytes();
        if (iter == 1 && sw_rss0 > 0) {
            CHECK(sw_rss_peak >= sw_rss0 + (size_t(72) << 20));
            CHECK(sw_rss_after <= sw_rss0 + (size_t(24) << 20));
        }
    }
    sw_cache.release();
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::fprintf(stderr, "nemochonk-cuda: mmap HostTier chunk & transient h_host RSS release under mallopt OK\n");
#endif
}

}  // namespace

void run_nemochonk_dsa_tc_tests();

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return 77;
    tqllm::skip_test_without_mma("nemochonk-cuda");

    test_wide_residual_and_clamped_relu();
    test_router_topk();
    test_router_topk_nan_and_neginf();
    test_argmax_finite_rows();
    test_layernorm_production_dim();
    test_gdp_128x64_production_shape();
    test_gdp_hr_order();
    test_dsa_indexer_and_sparse_mqa();
    test_dsa_flash_32x256_and_128x8();
    run_nemochonk_dsa_tc_tests();
    test_2mat_host_tier_cpu_exec_mxfp4();
    test_2mat_host_tier_cpu_exec_mixed_iq_kquant();
    test_2mat_gpu_and_cpu_q3k_q2k_parity();
    test_mtp_cat_norms_and_hc_raw_out();
    test_mtp_draft_prob_kernels();
    test_mxfp4_subwarp_tail_rows();
    test_mxfp4_expert_gemm();
    test_lazy_vmm_kv_grow_rollback_and_shrink();
    test_mxfp4_large_load_into_and_borrow_scratch();
    test_host_chunk_mmap_returns_ram_under_mallopt();

    std::printf("nemochonk-cuda: PASS (%d GPU(s) detected)\n", ndev);
    return 0;
}
