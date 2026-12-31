#include "qwen4exp_kernels.cuh"
#include "qwen35_kernels.cuh"
#include "common.cuh"
#include "device_caps.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
template<class T> struct Device {
    T * p = nullptr; size_t n;
    explicit Device(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & v) {
        require(v.size() == n, "upload size differs");
        ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v;
    }
};
static void compare(const std::vector<float> & a, const std::vector<double> & b, double atol = 2e-6, double rtol = 2e-5) {
    require(a.size() == b.size(), "oracle size differs");
    for (size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a[i]) || std::abs(a[i] - b[i]) > atol + rtol * std::abs(b[i])) {
            std::fprintf(stderr, "element=%zu actual=%.9g expected=%.12g\n", i, a[i], b[i]);
            throw std::runtime_error("Flash-Next recurrence differs from double oracle");
        }
}
static void gate_test(bool legacy) {
    constexpr int dim = 128;
    const float eps = 1e-6f;
    if (legacy) {
        Device<__nv_bfloat16> x(dim), z(dim), y(dim); Device<float> w(dim);
        x.put(std::vector<__nv_bfloat16>(dim, __float2bfloat16(1.f)));
        z.put(std::vector<__nv_bfloat16>(dim, __float2bfloat16(0.f))); w.put(std::vector<float>(dim, 1.f));
        tqllm_cuda::gated_rms(x.p, z.p, w.p, y.p, 1, dim, eps, nullptr);
        const auto got = y.get();
        require(std::abs(__bfloat162float(got[0]) - .5f) < .001f,
                "Qwen35 SiLU gate returns zero at z=0; Flash-Next requires sigmoid(z)=0.5");
        return;
    }
    constexpr int heads = 3, tokens = 5;
    const int count = dim * heads * tokens;
    std::vector<float> x(count), z(count), w(dim); std::vector<double> expected(count);
    for (int i = 0; i < count; ++i) {
        x[i] = 1.f + .05f * std::sin(float(i));
        z[i] = i < dim ? 0.f : i < 2 * dim ? 100.f : i < 3 * dim ? -100.f : std::cos(float(i));
    }
    for (int i = 0; i < dim; ++i) w[i] = .7f + .03f * std::cos(float(i));
    for (int r = 0; r < heads * tokens; ++r) {
        double ss = 0.; for (int j = 0; j < dim; ++j) ss += double(x[r * dim + j]) * x[r * dim + j];
        for (int j = 0; j < dim; ++j) {
            const int i = r * dim + j;
            expected[i] = x[i] / std::sqrt(ss / dim + eps) * w[j] / (1. + std::exp(-double(z[i])));
        }
    }
    Device<float> dx(count), dz(count), dw(dim), dy(count); dx.put(x); dz.put(z); dw.put(w);
    tqllm_cuda::fn_gated_rms(dx.p, dz.p, dw.p, dy.p, heads, dim, tokens, eps, nullptr);
    const auto got = dy.get(); compare(got, expected);
    tqllm_cuda::fn_gated_rms(dx.p, dz.p, dw.p, dx.p, heads, dim, tokens, eps, nullptr);
    require(dx.get() == got, "in-place gated RMS differs");
    std::puts("Flash-Next sigmoid output gate (zero/saturated/mixed/in-place): PASS");
}
static void legacy_normalization_test() {
    constexpr int dim = 128;
    Device<__nv_bfloat16> x(3 * dim), a(1), b(1), y(dim);
    Device<float> neg(1), bias(1), state(dim * dim), next(dim * dim);
    std::vector<__nv_bfloat16> qkv(3 * dim, __float2bfloat16(1e-8f));
    std::fill(qkv.begin() + 2 * dim, qkv.end(), __float2bfloat16(1.f));
    x.put(qkv); a.put({__float2bfloat16(0.f)}); b.put({__float2bfloat16(0.f)});
    neg.put({-1.f}); bias.put({0.f}); state.put(std::vector<float>(dim * dim, 0.f));
    tqllm_cuda::gdn_step2(x.p, a.p, b.p, neg.p, bias.p, state.p, next.p, y.p, 1, 1, dim, dim, true, nullptr);
    const double expected = .5 * dim * 1e-4 / std::sqrt(double(dim));
    require(std::abs(__bfloat162float(y.get()[0]) - expected) < 1e-6,
            "Qwen35 sum-plus-1e-6 L2 normalization does not implement Flash-Next max(norm,epsilon)");
}
static void attention_test(int heads, int kvheads, int dim, int pos, int n) {
    const int count = heads * dim * n, rot = 64, total = pos + n;
    const float eps = 1e-6f, theta = 10000000.f;
    std::vector<float> qg(size_t(count) * 2), gamma(dim);
    for (size_t i = 0; i < qg.size(); ++i) qg[i] = .3f * std::sin(float(i) * .071f);
    for (int d = 0; d < dim; ++d) gamma[d] = .8f + .13f * std::cos(float(d));
    Device<float> dx(qg.size()), dw(dim), dq(count), out(count); dx.put(qg); dw.put(gamma);
    tqllm_cuda::fn_norm_rope(dx.p, dw.p, dq.p, heads, dim, n, pos, rot, theta, eps, true, nullptr);
    const auto q = dq.get(); std::vector<double> norm_expected(count);
    for (int t = 0; t < n; ++t) for (int h = 0; h < heads; ++h) {
        const size_t base = (size_t(t) * heads + h) * dim;
        double ss = 0.; for (int d = 0; d < dim; ++d) ss += double(qg[2 * base + d]) * qg[2 * base + d];
        const double inv = 1. / std::sqrt(ss / dim + eps);
        for (int d = 0; d < dim; ++d) {
            double value = qg[2 * base + d] * inv * gamma[d];
            if (d < rot) {
                const double angle = (pos + t) / std::pow(double(theta), double(2 * (d % (rot / 2))) / rot);
                const int pair = d < rot / 2 ? d + rot / 2 : d - rot / 2;
                const double other = qg[2 * base + pair] * inv * gamma[pair];
                value = value * std::cos(angle) + (d < rot / 2 ? -other : other) * std::sin(angle);
            }
            norm_expected[base + d] = value;
        }
    }
    compare(q, norm_expected, 2e-6, 2e-5);
    std::vector<__nv_bfloat16> k(size_t(total) * kvheads * dim), v(k.size());
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = __float2bfloat16(.5f * std::sin(float(i) * .049f));
        v[i] = __float2bfloat16(.6f * std::cos(float(i) * .073f));
    }
    Device<__nv_bfloat16> dk(k.size()), dv(v.size()); dk.put(k); dv.put(v);
    std::vector<double> expected(count);
    for (int t = 0; t < n; ++t) for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kvheads), seq = pos + t + 1;
        const size_t base = (size_t(t) * heads + h) * dim;
        std::vector<double> scores(seq); double maximum = -INFINITY, sum = 0.;
        for (int j = 0; j < seq; ++j) {
            double dot = 0.;
            for (int d = 0; d < dim; ++d) dot += double(q[base + d]) * __bfloat162float(k[(size_t(j) * kvheads + kh) * dim + d]);
            scores[j] = dot / std::sqrt(double(dim)); maximum = std::max(maximum, scores[j]);
        }
        for (auto & score : scores) { score = std::exp(score - maximum); sum += score; }
        for (int d = 0; d < dim; ++d) {
            double value = 0.;
            for (int j = 0; j < seq; ++j) value += scores[j] / sum * __bfloat162float(v[(size_t(j) * kvheads + kh) * dim + d]);
            expected[base + d] = value;
        }
    }
    cudaStream_t stream = cudaStreamPerThread;
    auto run = [&] { tqllm_cuda::fn_dense_attention(dq.p, dk.p, dv.p, out.p, heads, kvheads, dim, n, pos, stream); };
    run(); ck(cudaStreamSynchronize(stream)); const auto got = out.get(); compare(got, expected);
    cudaGraph_t graph; cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)); run(); ck(cudaStreamEndCapture(stream, &graph));
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0)); ck(cudaGraphLaunch(exec, stream)); ck(cudaStreamSynchronize(stream));
    require(out.get() == got, "attention CUDA graph replay differs");
    tqllm_cuda::fn_attention_gate(out.p, dx.p, heads, dim, n, stream); ck(cudaStreamSynchronize(stream));
    for (int i = 0; i < count; ++i) expected[i] /= 1. + std::exp(-double(qg[(size_t(i) / dim) * 2 * dim + dim + i % dim]));
    compare(out.get(), expected);
    bool rejected = false;
    try { tqllm_cuda::fn_dense_attention(dq.p, dk.p, dv.p, out.p, heads, kvheads, dim, n, 1 << 20, stream); }  // past the 1M-position budget
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "a context past the dense-attention budget was accepted");
    ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
    std::printf("Flash-Next text attention heads=%d kv=%d dim=%d pos=%d n=%d BF16/causal/gate/oracle/graph: PASS\n", heads, kvheads, dim, pos, n);
}

static void recurrence_test(int kh, int vh, int dim, int n, float input_scale, bool grouped = false) {
    const int channels = (2 * kh + vh) * dim, state_count = vh * dim * dim;
    const float eps = 1e-6f;
    std::vector<float> x(size_t(n) * channels), a(n * vh), b(a.size()), neg(vh), bias(vh), initial(state_count);
    for (size_t i = 0; i < x.size(); ++i) x[i] = input_scale * std::sin(float(i) * .017f + .03f);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = i % 11 == 0 ? 100.f : i % 13 == 0 ? -100.f : .3f * std::cos(float(i));
        b[i] = i % 7 == 0 ? -100.f : i % 17 == 0 ? 100.f : .7f * std::sin(float(i));
    }
    for (int i = 0; i < vh; ++i) { neg[i] = -.2f - .017f * i; bias[i] = .1f * std::cos(float(i)); }
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = .03f * std::sin(float(i) * .021f);
    std::vector<double> state(initial.begin(), initial.end()), expected(size_t(n) * vh * dim);
    for (int t = 0; t < n; ++t) for (int h = 0; h < vh; ++h) {
        std::vector<double> q(dim), k(dim); double qq = 0., kk = 0.;
        const int key = grouped ? h / (vh / kh) : h % kh;
        for (int i = 0; i < dim; ++i) {
            q[i] = x[size_t(t) * channels + key * dim + i];
            k[i] = x[size_t(t) * channels + (kh + key) * dim + i]; qq += q[i] * q[i]; kk += k[i] * k[i];
        }
        for (int i = 0; i < dim; ++i) {
            q[i] /= std::max(std::sqrt(qq), double(eps)) * std::sqrt(double(dim));
            k[i] /= std::max(std::sqrt(kk), double(eps));
        }
        const double av = double(a[t * vh + h]) + bias[h];
        const double decay = std::exp(neg[h] * (std::max(av, 0.) + std::log1p(std::exp(-std::abs(av)))));
        const double beta = 1. / (1. + std::exp(-double(b[t * vh + h])));
        for (int value = 0; value < dim; ++value) {
            const size_t base = (size_t(h) * dim + value) * dim;
            double memory = 0.; for (int i = 0; i < dim; ++i) { state[base + i] *= decay; memory += state[base + i] * k[i]; }
            const double delta = (x[size_t(t) * channels + 2 * kh * dim + h * dim + value] - memory) * beta;
            double out = 0.;
            for (int i = 0; i < dim; ++i) { state[base + i] += k[i] * delta; out += state[base + i] * q[i]; }
            expected[(size_t(t) * vh + h) * dim + value] = out;
        }
    }
    Device<float> dx(x.size()), da(a.size()), db(b.size()), dn(vh), dw(vh), ds(state_count), next(state_count), dy(expected.size());
    dx.put(x); da.put(a); db.put(b); dn.put(neg); dw.put(bias); ds.put(initial);
    cudaStream_t stream = cudaStreamPerThread;
    auto run = [&] { tqllm_cuda::fn_gdn(dx.p, da.p, db.p, dn.p, dw.p, ds.p, next.p, dy.p, kh, vh, dim, n, eps, stream, false, grouped); };
    run(); ck(cudaStreamSynchronize(stream)); const auto got = dy.get(), final = next.get();
    compare(got, expected); compare(final, state);
    // Stateful chunking uses the same sequence state, without recomputing any prefix.
    if (n > 1) {
        const int first = n / 2;
        tqllm_cuda::fn_gdn(dx.p, da.p, db.p, dn.p, dw.p, ds.p, next.p, dy.p, kh, vh, dim, first, eps, stream, false, grouped);
        tqllm_cuda::fn_gdn(dx.p + size_t(first) * channels, da.p + first * vh, db.p + first * vh, dn.p, dw.p,
                          next.p, next.p, dy.p + size_t(first) * vh * dim, kh, vh, dim, n - first, eps, stream, false, grouped);
        ck(cudaStreamSynchronize(stream));
        if (n < 64) require(dy.get() == got && next.get() == final, "chunked recurrence/state differs from one batch");
        else { compare(dy.get(), expected); compare(next.get(), state); }
    }
    cudaGraph_t graph; cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)); run(); ck(cudaStreamEndCapture(stream, &graph));
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    ck(cudaGraphLaunch(exec, stream)); ck(cudaStreamSynchronize(stream));
    require(dy.get() == got && next.get() == final, "graph recurrence replay differs");
    // Changing the live state must affect a captured graph, then resetting it must restore output.
    ds.put(std::vector<float>(state_count, 0.f)); ck(cudaGraphLaunch(exec, stream)); ck(cudaStreamSynchronize(stream));
    if (input_scale > 0.f) require(dy.get() != got, "captured graph ignores updated state");
    ds.put(initial); ck(cudaGraphLaunch(exec, stream)); ck(cudaStreamSynchronize(stream));
    require(dy.get() == got && next.get() == final, "sequence reset does not restore graph output");
    bool rejected = false;
    try { tqllm_cuda::fn_gdn(dx.p, da.p, db.p, dn.p, dw.p, ds.p, next.p, dy.p, kh, vh, 31, n, eps, stream); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "invalid GDN width accepted");
    rejected = false;
    try { tqllm_cuda::fn_gdn(dx.p, da.p, db.p, dn.p, dw.p, ds.p, next.p, dy.p, kh, vh, dim, n, 0.f, stream); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "zero L2 epsilon accepted");
    rejected = false;
    try { tqllm_cuda::fn_gdn(dx.p, da.p, db.p, dn.p, dw.p, ds.p, dy.p, dy.p, kh, vh, dim, n, eps, stream); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "aliased GDN state/output accepted");
    ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
    std::printf("Flash-Next GDN kh=%d vh=%d dim=%d n=%d scale=%g %s oracle/chunk/reset/graph: PASS\n",
                kh, vh, dim, n, input_scale, grouped ? "grouped" : "tiled");
}
static void fused_vs_unfused_test(int kh, int vh, int n, bool grouped) {
    constexpr int dim = 128, taps = 4, hist_rows = taps - 1;
    const int channels = (2 * kh + vh) * dim, state_count = vh * dim * dim;
    const float eps = 1e-6f;
    std::vector<float> qkv(size_t(n) * channels), hist(size_t(hist_rows) * channels), cw(size_t(channels) * taps);
    std::vector<float> alpha(size_t(n) * vh), beta(size_t(n) * vh), neg(vh), bias(vh), st(state_count);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = .35f * std::sin(float(i) * .019f + .11f);
    for (size_t i = 0; i < hist.size(); ++i) hist[i] = .25f * std::cos(float(i) * .023f - .07f);
    for (size_t i = 0; i < cw.size(); ++i) cw[i] = .4f * std::sin(float(i) * .031f + .2f);
    for (size_t i = 0; i < alpha.size(); ++i) {
        alpha[i] = .3f * std::cos(float(i) * .17f);
        beta[i] = .6f * std::sin(float(i) * .13f);
    }
    for (int i = 0; i < vh; ++i) { neg[i] = -.2f - .015f * i; bias[i] = .09f * std::cos(float(i)); }
    for (size_t i = 0; i < st.size(); ++i) st[i] = .02f * std::sin(float(i) * .029f);

    Device<float> dqkv(qkv.size()), dhist(hist.size()), dcw(cw.size());
    Device<float> da(alpha.size()), db(beta.size()), dn(vh), dbias(vh), dst(state_count);
    Device<float> ref_conv(qkv.size()), ref_nhist(hist.size()), ref_nst(state_count), ref_out(size_t(n) * vh * dim);
    Device<float> fus_conv(qkv.size()), fus_nhist(hist.size()), fus_nst(state_count), fus_out(size_t(n) * vh * dim);
    dqkv.put(qkv); dhist.put(hist); dcw.put(cw); da.put(alpha); db.put(beta); dn.put(neg); dbias.put(bias); dst.put(st);
    fus_conv.put(std::vector<float>(qkv.size(), -777.f));
    fus_nhist.put(std::vector<float>(hist.size(), -777.f));

    cudaStream_t stream = cudaStreamPerThread;
    tqllm_cuda::ple_conv(dqkv.p, dhist.p, dcw.p, ref_conv.p, ref_nhist.p, channels, n, taps, 1, stream);
    tqllm_cuda::fn_gdn(ref_conv.p, da.p, db.p, dn.p, dbias.p, dst.p, ref_nst.p, ref_out.p, kh, vh, dim, n, eps, stream, false, grouped);
    tqllm_cuda::fn_gdn_fused(dqkv.p, dhist.p, dcw.p, fus_nhist.p, fus_conv.p, da.p, db.p, dn.p, dbias.p,
                             dst.p, fus_nst.p, fus_out.p, kh, vh, dim, n, eps, stream, false, grouped);
    ck(cudaStreamSynchronize(stream));

    const auto r_nh = ref_nhist.get(), f_nh = fus_nhist.get();
    require(f_nh == r_nh, "fn_gdn_fused next_history differs from unfused ple_conv");
    const auto r_c = ref_conv.get(), f_c = fus_conv.get();
    const auto r_s = ref_nst.get(), f_s = fus_nst.get();
    const auto r_o = ref_out.get(), f_o = fus_out.get();
    compare(f_c, std::vector<double>(r_c.begin(), r_c.end()), 2e-6, 2e-5);
    compare(f_s, std::vector<double>(r_s.begin(), r_s.end()), 2e-6, 2e-5);
    compare(f_o, std::vector<double>(r_o.begin(), r_o.end()), 2e-6, 2e-5);

    // Multi-sequence fused kernel with 2 distinct sequences.
    std::vector<float> qkv2(2 * qkv.size()), hist2(hist.size()), a2(2 * alpha.size()), b2(2 * beta.size()), st2(state_count);
    for (size_t i = 0; i < qkv.size(); ++i) { qkv2[i] = qkv[i]; qkv2[qkv.size() + i] = -0.7f * qkv[i] + 0.05f; }
    for (size_t i = 0; i < hist.size(); ++i) hist2[i] = -0.5f * hist[i] + 0.03f;
    for (size_t i = 0; i < alpha.size(); ++i) {
        a2[i] = alpha[i]; a2[alpha.size() + i] = -alpha[i];
        b2[i] = beta[i]; b2[beta.size() + i] = 0.5f * beta[i];
    }
    for (size_t i = 0; i < st2.size(); ++i) st2[i] = -0.8f * st[i];
    Device<float> dqkv2(qkv2.size()), dhist2(hist2.size()), da2(a2.size()), db2(b2.size()), dst2(st2.size());
    Device<float> r2_conv(qkv.size()), r2_nhist(hist.size()), r2_nst(state_count), r2_out(size_t(n) * vh * dim);
    Device<float> m_conv1(qkv.size()), m_conv2(qkv.size()), m_nh1(hist.size()), m_nh2(hist.size());
    Device<float> m_nst1(state_count), m_nst2(state_count), m_out(2 * size_t(n) * vh * dim);
    dqkv2.put(qkv2); dhist2.put(hist2); da2.put(a2); db2.put(b2); dst2.put(st2);
    m_conv1.put(std::vector<float>(qkv.size(), -777.f)); m_conv2.put(std::vector<float>(qkv.size(), -777.f));
    m_nh1.put(std::vector<float>(hist.size(), -777.f)); m_nh2.put(std::vector<float>(hist.size(), -777.f));

    tqllm_cuda::ple_conv(dqkv2.p + qkv.size(), dhist2.p, dcw.p, r2_conv.p, r2_nhist.p, channels, n, taps, 1, stream);
    tqllm_cuda::fn_gdn(r2_conv.p, da2.p + alpha.size(), db2.p + beta.size(), dn.p, dbias.p, dst2.p, r2_nst.p, r2_out.p,
                       kh, vh, dim, n, eps, stream, false, grouped);
    tqllm_cuda::GdnFusedSeqs seqs{};
    seqs.count = 2;
    seqs.off[0] = 0; seqs.n[0] = n; seqs.history[0] = dhist.p; seqs.next_history[0] = m_nh1.p;
    seqs.conv_out[0] = m_conv1.p; seqs.state[0] = dst.p; seqs.next_state[0] = m_nst1.p;
    seqs.off[1] = n; seqs.n[1] = n; seqs.history[1] = dhist2.p; seqs.next_history[1] = m_nh2.p;
    seqs.conv_out[1] = m_conv2.p; seqs.state[1] = dst2.p; seqs.next_state[1] = m_nst2.p;
    tqllm_cuda::fn_gdn_fused_multi(dqkv2.p, dcw.p, da2.p, db2.p, dn.p, dbias.p, seqs, m_out.p, kh, vh, dim, eps, stream, grouped);
    ck(cudaStreamSynchronize(stream));

    require(m_nh1.get() == r_nh && m_nh2.get() == r2_nhist.get(), "fn_gdn_fused_multi next_history differs from unfused");
    const auto m_o = m_out.get(), r2_o = r2_out.get(), r2_s = r2_nst.get(), r2_c = r2_conv.get();
    compare(m_conv1.get(), std::vector<double>(r_c.begin(), r_c.end()), 2e-6, 2e-5);
    compare(m_conv2.get(), std::vector<double>(r2_c.begin(), r2_c.end()), 2e-6, 2e-5);
    compare(m_nst1.get(), std::vector<double>(r_s.begin(), r_s.end()), 2e-6, 2e-5);
    compare(m_nst2.get(), std::vector<double>(r2_s.begin(), r2_s.end()), 2e-6, 2e-5);
    compare(std::vector<float>(m_o.begin(), m_o.begin() + r_o.size()), std::vector<double>(r_o.begin(), r_o.end()), 2e-6, 2e-5);
    compare(std::vector<float>(m_o.begin() + r_o.size(), m_o.end()), std::vector<double>(r2_o.begin(), r2_o.end()), 2e-6, 2e-5);
    std::printf("Flash-Next GDN fused vs unfused kh=%d vh=%d n=%d %s (conv/next_history/state/out/multi): PASS\n",
                kh, vh, n, grouped ? "grouped" : "tiled");
}
static void shape_overflow_test() {
    Device<float> buffers(4);
    constexpr int huge = std::numeric_limits<int>::max();
    bool rejected = false;
    try { tqllm_cuda::fn_gated_rms(buffers.p, buffers.p + 1, buffers.p + 2, buffers.p + 3,
                                 huge, huge, 3, 1e-6f, nullptr); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "overflowed gated RMS element count accepted");
    rejected = false;
    try { tqllm_cuda::fn_norm_rope(buffers.p, buffers.p + 1, buffers.p + 2, huge, huge, 3,
                                 0, 64, 10000000.f, 1e-6f, false, nullptr); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "overflowed norm/RoPE element count accepted");
    rejected = false;
    try { tqllm_cuda::fn_attention_gate(buffers.p, buffers.p + 1, huge, huge, 3, nullptr); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "overflowed attention gate element count accepted");
    ck(cudaGetLastError());
    std::puts("Flash-Next shape overflow rejection: PASS");
}
static void graph_workspace_lifetime_test() {
    // Regression test: captured fn_gdn / fn_gdn_multi graphs must survive larger batches and workspace release.
    constexpr int kh = 16, vh = 32, dim = 128;
    constexpr float eps = 1e-6f;
    const int channels = (2 * kh + vh) * dim;
    const int state_count = vh * dim * dim;
    constexpr int big_n = 512;
    Device<float> dx(size_t(big_n) * channels), da(big_n * vh), db(big_n * vh), dn(vh), dw(vh);
    Device<float> ds(state_count), next(state_count), dy(size_t(big_n) * vh * dim);
    std::vector<float> hx(size_t(big_n) * channels), ha(big_n * vh), hb(big_n * vh), hn(vh), hw(vh), hs(state_count);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.01f * float((int(i * 17) % 19) - 9);
    for (size_t i = 0; i < ha.size(); ++i) { ha[i] = 0.05f * float((int(i * 7) % 11) - 5); hb[i] = 0.03f * float((int(i * 13) % 9) - 4); }
    for (int h = 0; h < vh; ++h) { hn[h] = -0.1f - 0.01f * h; hw[h] = 0.05f * h; }
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = 0.002f * float((int(i * 5) % 13) - 6);
    dx.put(hx); da.put(ha); db.put(hb); dn.put(hn); dw.put(hw); ds.put(hs);

    cudaStream_t stream = cudaStreamPerThread;
    tqllm_cuda::fn_gdn_release_workspaces();

    auto run_single = [&] {
        tqllm_cuda::fn_gdn(dx.p, da.p, db.p, dn.p, dw.p, ds.p, next.p, dy.p, kh, vh, dim, 1, eps, stream);
    };
    run_single(); run_single();
    ck(cudaStreamSynchronize(stream));
    const std::vector<float> ref_y = dy.get(), ref_next = next.get();

    cudaGraph_t g1 = nullptr; cudaGraphExec_t e1 = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run_single();
    ck(cudaStreamEndCapture(stream, &g1));
    ck(cudaGraphInstantiate(&e1, g1, nullptr, nullptr, 0));
    ck(cudaGraphDestroy(g1));

    // Also capture fn_gdn_multi before any large prefill or workspace release.
    Device<float> ds2(state_count), next2(state_count); ds2.put(hs);
    tqllm_cuda::GdnSeqs seqs{}; seqs.count = 2;
    seqs.off[0] = 0; seqs.n[0] = 1; seqs.state[0] = ds.p; seqs.next[0] = next.p;
    seqs.off[1] = 1; seqs.n[1] = 1; seqs.state[1] = ds2.p; seqs.next[1] = next2.p;
    auto run_multi = [&] {
        tqllm_cuda::fn_gdn_multi(dx.p, da.p, db.p, dn.p, dw.p, seqs, dy.p, kh, vh, dim, eps, stream);
    };
    run_multi(); run_multi();
    ck(cudaStreamSynchronize(stream));
    const std::vector<float> ref_my = dy.get(), ref_mn1 = next.get(), ref_mn2 = next2.get();

    cudaGraph_t gm = nullptr; cudaGraphExec_t em = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run_multi();
    ck(cudaStreamEndCapture(stream, &gm));
    ck(cudaGraphInstantiate(&em, gm, nullptr, nullptr, 0));
    ck(cudaGraphDestroy(gm));

    // Grow and then release workspaces while both graphs stay alive.
    tqllm_cuda::fn_gdn(dx.p, da.p, db.p, dn.p, dw.p, ds.p, next.p, dy.p, kh, vh, dim, big_n, eps, stream);
    ck(cudaStreamSynchronize(stream));
    tqllm_cuda::fn_gdn_release_workspaces();

    // Allocate device buffers over freed space with sentinel values to catch stale writes.
    constexpr float kSentinel = -98765.f;
    const size_t pcount = 256 * 1024;
    Device<float> poison1(pcount), poison2(pcount);
    poison1.put(std::vector<float>(pcount, kSentinel));
    poison2.put(std::vector<float>(pcount, kSentinel));

    ck(cudaMemsetAsync(dy.p, 0, dy.n * sizeof(float), stream));
    ck(cudaMemsetAsync(next.p, 0, next.n * sizeof(float), stream));
    ck(cudaGraphLaunch(e1, stream));
    ck(cudaStreamSynchronize(stream));
    require(dy.get() == ref_y && next.get() == ref_next, "captured fn_gdn corrupted after workspace release");

    ck(cudaMemsetAsync(dy.p, 0, dy.n * sizeof(float), stream));
    ck(cudaMemsetAsync(next.p, 0, next.n * sizeof(float), stream));
    ck(cudaMemsetAsync(next2.p, 0, next2.n * sizeof(float), stream));
    ck(cudaGraphLaunch(em, stream));
    ck(cudaStreamSynchronize(stream));
    require(dy.get() == ref_my && next.get() == ref_mn1 && next2.get() == ref_mn2,
            "captured fn_gdn_multi corrupted after workspace release");

    for (const auto & pv : {poison1.get(), poison2.get()})
        for (float v : pv) require(v == kSentinel, "captured GDN graph overwrote unrelated buffer");

    ck(cudaGraphExecDestroy(em));
    ck(cudaGraphExecDestroy(e1));
    std::puts("Flash-Next GDN captured graph workspace lifetime: PASS");
}

static void wy_c16_and_pool_test() {
    // 1. Force C=16 WY path (<= 64 KB opt-in smem) with fn_gdn_set_kh(0) across grouped and tiled layouts.
    {
        struct OptinGuard {
            size_t prev = tqllm_dev::smem_optin_override();
            OptinGuard() { tqllm_dev::smem_optin_override() = 64u * 1024u; tqllm_cuda::fn_gdn_set_kh(0); }
            ~OptinGuard() { tqllm_cuda::fn_gdn_set_kh(1); tqllm_dev::smem_optin_override() = prev; }
        } guard;
        recurrence_test(2, 4, 128, 73, .4f, false);
        recurrence_test(2, 4, 128, 73, .4f, true);
    }

    // 2. Concurrent dual-stream fn_gdn + side-stream capture + multi-thread fn_gdn_release_workspaces isolation.
    {
        constexpr int kh = 2, vh = 4, dim = 128, n = 4;
        const int ch = (2 * kh + vh) * dim, sc = vh * dim * dim;
        std::vector<float> hx1(size_t(n) * ch), hx2(size_t(n) * ch), ha(size_t(n) * vh, 0.2f), hb(size_t(n) * vh, 0.3f),
                           hn(vh, -0.15f), hw(vh, 0.05f), hs(sc, 0.01f);
        for (size_t i = 0; i < hx1.size(); ++i) {
            hx1[i] = 0.25f * std::sin(float(i) * 0.031f);
            hx2[i] = 0.25f * std::cos(float(i) * 0.027f);
        }
        Device<float> dx1(hx1.size()), dx2(hx2.size()), da(ha.size()), db(hb.size()), dn(vh), dw(vh), ds(sc),
                      dn1(sc), dn2(sc), dy1(size_t(n) * vh * dim), dy2(size_t(n) * vh * dim),
                      ref1(size_t(n) * vh * dim), ref2(size_t(n) * vh * dim);
        dx1.put(hx1); dx2.put(hx2); da.put(ha); db.put(hb); dn.put(hn); dw.put(hw); ds.put(hs);
        cudaStream_t s1 = nullptr, s2 = nullptr, s3 = nullptr;
        ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        ck(cudaStreamCreateWithFlags(&s3, cudaStreamNonBlocking));
        try {
            tqllm_cuda::fn_gdn(dx1.p, da.p, db.p, dn.p, dw.p, ds.p, dn1.p, ref1.p, kh, vh, dim, n, 1e-6f, s1, false, true);
            tqllm_cuda::fn_gdn(dx2.p, da.p, db.p, dn.p, dw.p, ds.p, dn2.p, ref2.p, kh, vh, dim, n, 1e-6f, s2, false, true);
            ck(cudaStreamSynchronize(s1)); ck(cudaStreamSynchronize(s2));
            const auto r1 = ref1.get(), r2 = ref2.get();
            for (int iter = 0; iter < 4; ++iter) {
                tqllm_cuda::fn_gdn(dx1.p, da.p, db.p, dn.p, dw.p, ds.p, dn1.p, dy1.p, kh, vh, dim, n, 1e-6f, s1, false, true);
                tqllm_cuda::fn_gdn(dx2.p, da.p, db.p, dn.p, dw.p, ds.p, dn2.p, dy2.p, kh, vh, dim, n, 1e-6f, s2, false, true);
            }
            ck(cudaStreamSynchronize(s1)); ck(cudaStreamSynchronize(s2));
            require(dy1.get() == r1 && dy2.get() == r2, "concurrent dual-stream fn_gdn workspace race");

            // Cold capture on fresh side stream s3 + cross-thread release isolation.
            cudaGraph_t g3 = nullptr; cudaGraphExec_t e3 = nullptr;
            ck(cudaStreamBeginCapture(s3, cudaStreamCaptureModeThreadLocal));
            tqllm_cuda::fn_gdn(dx1.p, da.p, db.p, dn.p, dw.p, ds.p, dn1.p, dy1.p, kh, vh, dim, n, 1e-6f, s3, false, true);
            ck(cudaStreamEndCapture(s3, &g3));
            ck(cudaGraphInstantiate(&e3, g3, 0));
            ck(cudaGraphDestroy(g3));
            std::thread other([&] { tqllm_cuda::fn_gdn_release_workspaces(); });
            other.join();
            ck(cudaMemsetAsync(dy1.p, 0, dy1.n * sizeof(float), s3));
            ck(cudaGraphLaunch(e3, s3));
            ck(cudaStreamSynchronize(s3));
            require(dy1.get() == r1, "cold side-stream capture or cross-thread release corrupted output");
            ck(cudaGraphExecDestroy(e3));

            // A worker thread's per-thread default-stream 6 MB decode slot is returned when the thread exits.
            const size_t bytes_before_worker = tqllm_cuda::fn_gdn_workspace_bytes();
            std::thread worker([&] {
                tqllm_cuda::fn_gdn(dx1.p, da.p, db.p, dn.p, dw.p, ds.p, dn1.p, dy1.p, kh, vh, dim, n, 1e-6f, nullptr, false, true);
                ck(cudaDeviceSynchronize());
            });
            worker.join();
            require(tqllm_cuda::fn_gdn_workspace_bytes() == bytes_before_worker,
                    "worker thread exit must release its default-stream GDN workspace");

            // Every chat has its own accept stream: the workspace of a stream goes with it.
            for (int iter = 0; iter < 4; ++iter) {
                cudaStream_t own = nullptr;
                ck(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking));
                tqllm_cuda::fn_gdn(dx1.p, da.p, db.p, dn.p, dw.p, ds.p, dn1.p, dy1.p, kh, vh, dim, n, 1e-6f, own, false, true);
                ck(cudaStreamSynchronize(own));
                require(dy1.get() == r1, "fn_gdn on a fresh stream");
                tqllm_cuda::fn_gdn_release_stream(own);
                ck(cudaStreamDestroy(own));
            }
            require(tqllm_cuda::fn_gdn_workspace_bytes() == bytes_before_worker, "a finished stream must release its GDN workspace");
        } catch (...) {
            cudaStreamDestroy(s3); cudaStreamDestroy(s2); cudaStreamDestroy(s1);
            throw;
        }
        ck(cudaStreamDestroy(s3)); ck(cudaStreamDestroy(s2)); ck(cudaStreamDestroy(s1));
    }

    // 3. seqs.count > kMax and seqs.off < 0 validation on fn_gdn_multi / fn_gdn_fused_multi.
    {
        Device<float> buf(16);
        tqllm_cuda::GdnSeqs bad_s{};
        bad_s.count = tqllm_cuda::GdnSeqs::kMax + 1;
        bool threw = false;
        try { tqllm_cuda::fn_gdn_multi(buf.p, buf.p, buf.p, buf.p, buf.p, bad_s, buf.p, 2, 4, 128, 1e-6f, nullptr); }
        catch (const std::invalid_argument &) { threw = true; }
        require(threw, "fn_gdn_multi accepted seqs.count > kMax");

        tqllm_cuda::GdnFusedSeqs bad_f{};
        bad_f.count = tqllm_cuda::GdnFusedSeqs::kMax + 1;
        threw = false;
        try { tqllm_cuda::fn_gdn_fused_multi(buf.p, buf.p, buf.p, buf.p, buf.p, buf.p, bad_f, buf.p, 2, 4, 128, 1e-6f, nullptr); }
        catch (const std::invalid_argument &) { threw = true; }
        require(threw, "fn_gdn_fused_multi accepted seqs.count > kMax");

        bad_f.count = 1;
        bad_f.off[0] = -1;
        bad_f.n[0] = 1;
        bad_f.history[0] = buf.p;
        bad_f.next_history[0] = buf.p + 1;
        bad_f.state[0] = buf.p + 2;
        bad_f.next_state[0] = buf.p + 3;
        threw = false;
        try { tqllm_cuda::fn_gdn_fused_multi(buf.p, buf.p, buf.p, buf.p, buf.p, buf.p, bad_f, buf.p, 2, 4, 128, 1e-6f, nullptr); }
        catch (const std::invalid_argument &) { threw = true; }
        require(threw, "fn_gdn_fused_multi accepted negative seqs.off");
    }
    std::puts("Flash-Next GDN C=16 WY + dual-stream/capture pool + seqs validation: PASS");
}
int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--shape-overflow") { shape_overflow_test(); return 0; }
        if (argc == 2 && std::string(argv[1]) == "--legacy-normalization") { legacy_normalization_test(); return 0; }
        const bool legacy = argc == 2 && std::string(argv[1]) == "--legacy-gate";
        gate_test(legacy); if (legacy) return 0;
        shape_overflow_test();
        graph_workspace_lifetime_test();
        wy_c16_and_pool_test();
        for (int n : {1, 5, 17}) for (float scale : {0.f, 1e-8f, .4f}) recurrence_test(2, 6, 32, n, scale);
        recurrence_test(4, 12, 256, 5, .4f);
        recurrence_test(16, 48, 128, 5, .4f);
        if (tqllm::has_mma_m16n8()) {
            recurrence_test(2, 4, 128, 5, .4f, true);
            recurrence_test(2, 4, 128, 65, .4f, true);
            recurrence_test(2, 8, 128, 65, .4f, true);
            tqllm_cuda::fn_gdn_set_kh(0);
            recurrence_test(2, 4, 128, 65, .4f, true);
            tqllm_cuda::fn_gdn_set_kh(1);
        }
        // Grouped fn_gdn_multi must match per-sequence grouped fn_gdn.
        {
            constexpr int kh = 2, vh = 4, dim = 64, n1 = 3, n2 = 2, tot = n1 + n2;
            const int ch = (2 * kh + vh) * dim, sc = vh * dim * dim;
            auto make_v = [](size_t n, int seed, float s) {
                std::vector<float> v(n);
                for (size_t i = 0; i < n; ++i) v[i] = float(int((i * 17 + seed) % 29) - 14) * s * 0.1f;
                return v;
            };
            const auto hqkv = make_v(size_t(tot) * ch, 71, .3f), ha = make_v(size_t(tot) * vh, 72, .3f),
                       hb = make_v(size_t(tot) * vh, 73, .3f), hneg = make_v(vh, 74, .2f),
                       hbias = make_v(vh, 75, .2f), hs1 = make_v(sc, 76, .2f), hs2 = make_v(sc, 77, .2f);
            Device<float> dqkv(hqkv.size()), da(ha.size()), db(hb.size()), dn(vh), dw(vh),
                          ds1(sc), ds2(sc), dn1(sc), dn2(sc), dym(size_t(tot) * vh * dim),
                          dy1(size_t(n1) * vh * dim), dy2(size_t(n2) * vh * dim), rn1(sc), rn2(sc);
            dqkv.put(hqkv); da.put(ha); db.put(hb); dn.put(hneg); dw.put(hbias); ds1.put(hs1); ds2.put(hs2);
            tqllm_cuda::GdnSeqs seqs{}; seqs.count = 2;
            seqs.off[0] = 0; seqs.n[0] = n1; seqs.state[0] = ds1.p; seqs.next[0] = dn1.p;
            seqs.off[1] = n1; seqs.n[1] = n2; seqs.state[1] = ds2.p; seqs.next[1] = dn2.p;
            tqllm_cuda::fn_gdn_multi(dqkv.p, da.p, db.p, dn.p, dw.p, seqs, dym.p, kh, vh, dim, 1e-6f, nullptr, true);
            tqllm_cuda::fn_gdn(dqkv.p, da.p, db.p, dn.p, dw.p, ds1.p, rn1.p, dy1.p, kh, vh, dim, n1, 1e-6f, nullptr, false, true);
            tqllm_cuda::fn_gdn(dqkv.p + size_t(n1) * ch, da.p + size_t(n1) * vh, db.p + size_t(n1) * vh, dn.p, dw.p,
                               ds2.p, rn2.p, dy2.p, kh, vh, dim, n2, 1e-6f, nullptr, false, true);
            ck(cudaDeviceSynchronize());
            const auto gm = dym.get(), g1 = dy1.get(), g2 = dy2.get();
            std::vector<double> ref_y, r1_d, r2_d;
            ref_y.reserve(gm.size());
            for (float v : g1) ref_y.push_back(v);
            for (float v : g2) ref_y.push_back(v);
            const auto r1 = rn1.get(), r2 = rn2.get();
            for (float v : r1) r1_d.push_back(v);
            for (float v : r2) r2_d.push_back(v);
            compare(gm, ref_y, 1e-5, 1e-5);
            compare(dn1.get(), r1_d, 1e-5, 1e-5);
            compare(dn2.get(), r2_d, 1e-5, 1e-5);
        }
        for (bool grouped : {false, true}) {
            for (int n : {1, 5}) {
                fused_vs_unfused_test(2, 4, n, grouped);
                fused_vs_unfused_test(4, 12, n, grouped);
            }
        }
        attention_test(4, 2, 128, 0, 5);
        attention_test(24, 2, 256, 37, 5);
        attention_test(4, 2, 256, 2047, 1);
        std::puts("FLASHNEXT_RECURRENT_ATTENTION_DONE"); return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
