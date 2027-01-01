#include "qwen4exp_kernels.cuh"
#include "qwen4exp.hpp"
#include "decode_rules.hpp"
#include "kv_qsa.cuh"
#include "spec/dflash_kernels.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void ck(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template <class T> struct Dev {
    T * p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T))); }
    explicit Dev(const std::vector<T> & v) : Dev(v.size()) { put(v); }
    ~Dev() { cudaFree(p); }
    void put(const std::vector<T> & v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void put_zero() { ck(cudaMemset(p, 0, n * sizeof(T))); }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        ck(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

std::vector<float> randf(std::mt19937 & rng, size_t n, float lo = -1.f, float hi = 1.f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto & x : v) x = dist(rng);
    return v;
}

std::vector<int> random_tree(std::mt19937 & rng, int n) {
    std::vector<int> par(size_t(n), -1);
    for (int i = 1; i < n; ++i) par[size_t(i)] = std::uniform_int_distribution<int>(0, i - 1)(rng);
    return par;
}

std::vector<int> depths_of(const std::vector<int> & par) {
    std::vector<int> dep(par.size(), 0);
    for (size_t i = 1; i < par.size(); ++i) dep[i] = dep[size_t(par[i])] + 1;
    return dep;
}

std::vector<int> path_of(const std::vector<int> & par, int z) {
    std::vector<int> p;
    for (int a = z; a >= 0; a = par[size_t(a)]) p.push_back(a);
    std::reverse(p.begin(), p.end());
    return p;
}

void test_ple_conv_tree() {
    std::mt19937 rng(101);
    const int ch = 256, taps = 4;
    for (int dilation : {1, 3}) {
        for (int n : {8, 12}) {
            const auto par = random_tree(rng, n);
            const auto x = randf(rng, size_t(n) * ch);
            const auto hist = randf(rng, size_t(taps - 1) * dilation * ch);
            const auto kern = randf(rng, size_t(ch) * taps, -0.5f, 0.5f);
            Dev<float> dx(x), dh(hist), dk(kern), dout(size_t(n) * ch);
            Dev<int> dpar(par);
            tqllm_cuda::ple_conv_tree(dx.p, dh.p, dk.p, dpar.p, dout.p, ch, n, taps, dilation, nullptr);
            const auto got = dout.get(size_t(n) * ch);

            for (int z = 0; z < n; ++z) {
                const auto p = path_of(par, z);
                const int m = int(p.size());
                std::vector<float> xp(size_t(m) * ch);
                for (int i = 0; i < m; ++i)
                    std::memcpy(&xp[size_t(i) * ch], &x[size_t(p[size_t(i)]) * ch], size_t(ch) * sizeof(float));
                Dev<float> dxp(xp), dhp(hist), dhn(hist.size()), dr(xp.size());
                tqllm_cuda::ple_conv(dxp.p, dhp.p, dk.p, dr.p, dhn.p, ch, m, taps, dilation, nullptr);
                const auto ref = dr.get(xp.size());
                if (std::memcmp(&got[size_t(z) * ch], &ref[size_t(m - 1) * ch], size_t(ch) * sizeof(float)) != 0)
                    throw std::runtime_error("ple_conv_tree mismatch vs chain");
            }
        }
    }
    std::printf("ple_conv_tree: PASS\n");
}

void test_gdn_tree() {
    std::mt19937 rng(202);
    const int kh = 4, vh = 8, dim = 128, ch = (2 * kh + vh) * dim;
    for (int n : {8, 12}) {
        const auto par = random_tree(rng, n);
        const auto qkv = randf(rng, size_t(n) * ch, -0.5f, 0.5f);
        const auto a = randf(rng, size_t(n) * vh), b = randf(rng, size_t(n) * vh);
        const auto neg_a = randf(rng, vh, -1.f, -0.1f), bias = randf(rng, vh, -0.5f, 0.5f);
        const auto st = randf(rng, size_t(vh) * dim * dim, -0.1f, 0.1f);
        Dev<float> dqkv(qkv), da(a), db(b), dna(neg_a), dbi(bias), dst(st);
        Dev<float> dout(size_t(n) * vh * dim), qkws(size_t(n) * 2 * kh * dim), gws(size_t(n) * 2 * vh);
        Dev<int> dpar(par);
        tqllm_cuda::fn_gdn_tree(dqkv.p, da.p, db.p, dna.p, dbi.p, dst.p, dout.p, dpar.p, qkws.p, gws.p,
                                kh, vh, dim, n, 1e-6f, nullptr);
        const auto got = dout.get(size_t(n) * vh * dim);

        for (int z = 0; z < n; ++z) {
            const auto p = path_of(par, z);
            const int m = int(p.size());
            std::vector<float> qkvp(size_t(m) * ch), ap(size_t(m) * vh), bp(size_t(m) * vh);
            for (int i = 0; i < m; ++i) {
                std::memcpy(&qkvp[size_t(i) * ch], &qkv[size_t(p[size_t(i)]) * ch], size_t(ch) * sizeof(float));
                std::memcpy(&ap[size_t(i) * vh], &a[size_t(p[size_t(i)]) * vh], size_t(vh) * sizeof(float));
                std::memcpy(&bp[size_t(i) * vh], &b[size_t(p[size_t(i)]) * vh], size_t(vh) * sizeof(float));
            }
            Dev<float> dqkvp(qkvp), dap(ap), dbp(bp), dstp(st), dnext(st.size()), dr(size_t(m) * vh * dim);
            tqllm_cuda::fn_gdn(dqkvp.p, dap.p, dbp.p, dna.p, dbi.p, dstp.p, dnext.p, dr.p, kh, vh, dim, m, 1e-6f, nullptr);
            const auto ref = dr.get(size_t(m) * vh * dim);
            if (std::memcmp(&got[size_t(z) * vh * dim], &ref[size_t(m - 1) * vh * dim], size_t(vh * dim) * sizeof(float)) != 0)
                throw std::runtime_error("fn_gdn_tree mismatch vs chain");
        }
    }
    std::printf("fn_gdn_tree: PASS\n");
}

void test_dense_attention_tree() {
    std::mt19937 rng(303);
    const int kvheads = 2, dim = 256, rot = 64;
    const float theta = 1e6f, eps = 1e-6f;
    for (int heads : {8, 16}) {
        for (int pos : {0, 5, 125, 259}) {
            const int n = 8, ctx = pos + n + 8;
            const auto par = random_tree(rng, n);
            const auto dep = depths_of(par);
            const auto qg = randf(rng, size_t(n) * heads * dim * 2);
            const auto k = randf(rng, size_t(n) * kvheads * dim), v = randf(rng, size_t(n) * kvheads * dim);
            const auto qw = randf(rng, dim, 0.5f, 1.5f), kw = randf(rng, dim, 0.5f, 1.5f);
            const auto kc_f = randf(rng, size_t(ctx) * kvheads * dim), vc_f = randf(rng, size_t(ctx) * kvheads * dim);
            std::vector<__nv_bfloat16> kc(kc_f.size()), vc(vc_f.size());
            for (size_t i = 0; i < kc.size(); ++i) {
                kc[i] = __float2bfloat16_rn(kc_f[i]);
                vc[i] = __float2bfloat16_rn(vc_f[i]);
            }
            Dev<__nv_bfloat16> dkc(kc), dvc(vc);
            Dev<float> dqg(qg), dk(k), dv(v), dqw(qw), dkw(kw), dq(size_t(n) * heads * dim), dout(size_t(n) * heads * dim);
            Dev<int> dpos(std::vector<int>{pos}), dpar(par), ddep(dep);
            const int dpos_max = std::max(pos, 512);
            Dev<float> ws(tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, dpos_max));
            if (!tqllm_cuda::fn_attention_prep_tree(dqg.p, dk.p, dv.p, dqw.p, dkw.p, dq.p, dkc.p, dvc.p,
                                                    heads, kvheads, dim, n, dpos.p, ddep.p, dpos_max, rot, theta, eps, nullptr))
                throw std::runtime_error("fn_attention_prep_tree failed");
            tqllm_cuda::fn_dense_attention_tree(dq.p, dkc.p, dvc.p, dout.p, heads, kvheads, dim, n, dpos.p, dpar.p, dpos_max, nullptr, ws.p);
            const auto got = dout.get(size_t(n) * heads * dim);

            for (int z = 0; z < n; ++z) {
                const auto p = path_of(par, z);
                const int m = int(p.size());
                std::vector<float> qgp(size_t(m) * heads * dim * 2), kp(size_t(m) * kvheads * dim), vp(size_t(m) * kvheads * dim);
                for (int i = 0; i < m; ++i) {
                    const int node = p[size_t(i)];
                    std::memcpy(&qgp[size_t(i) * heads * dim * 2], &qg[size_t(node) * heads * dim * 2], size_t(heads * dim * 2) * 4);
                    std::memcpy(&kp[size_t(i) * kvheads * dim], &k[size_t(node) * kvheads * dim], size_t(kvheads * dim) * 4);
                    std::memcpy(&vp[size_t(i) * kvheads * dim], &v[size_t(node) * kvheads * dim], size_t(kvheads * dim) * 4);
                }
                Dev<__nv_bfloat16> dkcp(kc), dvcp(vc);
                Dev<float> dqgp(qgp), dkp(kp), dvp(vp), dqp(size_t(m) * heads * dim), drout(size_t(m) * heads * dim);
                Dev<float> wsp(tqllm_cuda::fn_dense_attention_workspace(heads, dim, m, pos));
                if (!tqllm_cuda::fn_attention_prep(dqgp.p, dkp.p, dvp.p, dqw.p, dkw.p, dqp.p,
                                                   dkcp.p + size_t(pos) * kvheads * dim, dvcp.p + size_t(pos) * kvheads * dim,
                                                   heads, kvheads, dim, m, pos, rot, theta, eps, nullptr))
                    throw std::runtime_error("fn_attention_prep failed");
                tqllm_cuda::fn_dense_attention(dqp.p, dkcp.p, dvcp.p, drout.p, heads, kvheads, dim, m, pos, nullptr, wsp.p);
                const auto ref = drout.get(size_t(m) * heads * dim);
                if (std::memcmp(&got[size_t(z) * heads * dim], &ref[size_t(m - 1) * heads * dim], size_t(heads * dim) * 4) != 0)
                    throw std::runtime_error("dense attention tree mismatch at heads=" + std::to_string(heads) + " pos=" + std::to_string(pos));
            }
        }
    }
    std::printf("dense_attention_tree: PASS\n");
}

void test_dense_attention_workspace_cap() {
    // Regression: fn_dense_attention_workspace caps split storage to 64 MiB (block < n queries).
    // Both fn_dense_attention_tree and fn_dense_attention_dpos must batch in <= block chunks without overrunning ws.
    // With n=7, max_pos=131072 (splits=1025), block=3 for all 3 shapes -> batches [0..3), [3..6), [6..7),
    // exercising both BN=2 (with odd tail) at tok_off=3 and BN=1 at tok_off=6.
    std::mt19937 rng(304);
    const int dim = 256, n = 7, max_pos = 131072, pos = 192;
    const int splits = (max_pos + n + 127) / 128;
    constexpr size_t kGuard = 4096;
    constexpr float kSentinel = 12345.625f;
    const std::vector<float> guard_init(kGuard, kSentinel);
    Dev<float> dws((size_t(64) << 20) / sizeof(float) + kGuard);

    // Covers GQA-8 (fn_attention_split_gqa8_k), GQA-4 (tree_k<4> / split_gqa_k), and GQA-6 (tree_k<2> / split_dpos_k).
    const struct { int heads, kvheads; } shapes[] = {{16, 2}, {16, 4}, {18, 3}};
    for (const auto & sh : shapes) {
        const int heads = sh.heads, kvheads = sh.kvheads;
        const size_t per_query = size_t(heads) * size_t(splits) * size_t(dim + 2);
        const size_t ws_floats = tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, max_pos);
        const int block = int(ws_floats / per_query);
        if (block <= 0 || block >= n || ws_floats + kGuard > dws.n)
            throw std::runtime_error("workspace cap test shape did not clamp below full n");

        const int kv_len = pos + n;
        const auto q = randf(rng, size_t(n) * heads * dim, -0.5f, 0.5f);
        const auto kf = randf(rng, size_t(kv_len) * kvheads * dim, -0.5f, 0.5f);
        const auto vf = randf(rng, size_t(kv_len) * kvheads * dim, -0.5f, 0.5f);
        std::vector<__nv_bfloat16> kc(kf.size()), vc(vf.size());
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = __float2bfloat16_rn(kf[i]);
            vc[i] = __float2bfloat16_rn(vf[i]);
        }
        const auto par = random_tree(rng, n);

        Dev<float> dq(q), dout_dpos(q.size()), dout_tree(q.size()), dref(q.size());
        Dev<__nv_bfloat16> dkc(kc), dvc(vc);
        Dev<int> dpos(std::vector<int>{pos}), dpar(par);
        ck(cudaMemcpy(dws.p + ws_floats, guard_init.data(), kGuard * sizeof(float), cudaMemcpyHostToDevice));

        auto check_guard = [&](const char * what) {
            std::vector<float> guard(kGuard);
            ck(cudaMemcpy(guard.data(), dws.p + ws_floats, kGuard * sizeof(float), cudaMemcpyDeviceToHost));
            for (float g : guard)
                if (g != kSentinel) throw std::runtime_error(std::string(what) + " overran clamped workspace");
        };

        // 1) fn_dense_attention_dpos vs fn_dense_attention (all n queries across all 3 batches)
        tqllm_cuda::fn_dense_attention_dpos(dq.p, dkc.p, dvc.p, dout_dpos.p, heads, kvheads, dim, n, dpos.p, max_pos, nullptr, dws.p);
        ck(cudaDeviceSynchronize());
        check_guard("fn_dense_attention_dpos");
        Dev<float> ws_ref(tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, pos));
        tqllm_cuda::fn_dense_attention(dq.p, dkc.p, dvc.p, dref.p, heads, kvheads, dim, n, pos, nullptr, ws_ref.p);
        const auto got_dpos = dout_dpos.get(q.size()), ref_dpos = dref.get(q.size());
        if (std::memcmp(got_dpos.data(), ref_dpos.data(), got_dpos.size() * sizeof(float)) != 0)
            throw std::runtime_error("fn_dense_attention_dpos clamped mismatch at heads=" + std::to_string(heads) + " kvheads=" + std::to_string(kvheads));

        // 2) fn_dense_attention_tree vs fn_dense_attention on root-to-node paths across all 3 batches
        tqllm_cuda::fn_dense_attention_tree(dq.p, dkc.p, dvc.p, dout_tree.p, heads, kvheads, dim, n, dpos.p, dpar.p, max_pos, nullptr, dws.p);
        ck(cudaDeviceSynchronize());
        check_guard("fn_dense_attention_tree");
        const auto got_tree = dout_tree.get(q.size());
        for (int z : {0, block, n - 1}) {
            const auto p = path_of(par, z);
            const int m = int(p.size());
            std::vector<float> qp(size_t(m) * heads * dim);
            auto kcp = kc, vcp = vc;
            for (int i = 0; i < m; ++i) {
                const int node = p[size_t(i)];
                std::memcpy(&qp[size_t(i) * heads * dim], &q[size_t(node) * heads * dim], size_t(heads * dim) * sizeof(float));
                std::memcpy(&kcp[size_t(pos + i) * kvheads * dim], &kc[size_t(pos + node) * kvheads * dim], size_t(kvheads * dim) * sizeof(__nv_bfloat16));
                std::memcpy(&vcp[size_t(pos + i) * kvheads * dim], &vc[size_t(pos + node) * kvheads * dim], size_t(kvheads * dim) * sizeof(__nv_bfloat16));
            }
            Dev<float> dqp(qp), drout(qp.size()), wsp(tqllm_cuda::fn_dense_attention_workspace(heads, dim, m, pos));
            Dev<__nv_bfloat16> dkcp(kcp), dvcp(vcp);
            tqllm_cuda::fn_dense_attention(dqp.p, dkcp.p, dvcp.p, drout.p, heads, kvheads, dim, m, pos, nullptr, wsp.p);
            const auto ref = drout.get(qp.size());
            if (std::memcmp(&got_tree[size_t(z) * heads * dim], &ref[size_t(m - 1) * heads * dim], size_t(heads * dim) * sizeof(float)) != 0)
                throw std::runtime_error("fn_dense_attention_tree clamped mismatch at heads=" + std::to_string(heads) + " kvheads=" + std::to_string(kvheads));
        }
    }
    std::printf("dense_attention_workspace_cap: PASS\n");
}

void test_qsa_tree(int max_cells, int pos0) {
    std::mt19937 rng(404);
    const int ratio = 4, top_k = 2048, iheads = 4, idim = 128, rot = 128;
    const int heads = 8, kvheads = 2, dim = 256, n = 8;
    const float theta = 1e6f, eps = 1e-6f;
    const auto knorm = randf(rng, idim, 0.5f, 1.5f), qnorm = randf(rng, idim, 0.5f, 1.5f);
    const auto init_ik = randf(rng, size_t(pos0) * idim);
    const auto kv_k = randf(rng, size_t(pos0 + n) * kvheads * dim), kv_v = randf(rng, size_t(pos0 + n) * kvheads * dim);
    std::vector<__nv_bfloat16> kc(kv_k.size()), vc(kv_v.size());
    for (size_t i = 0; i < kc.size(); ++i) { kc[i] = __float2bfloat16_rn(kv_k[i]); vc[i] = __float2bfloat16_rn(kv_v[i]); }
    Dev<float> dkn(knorm), dqn(qnorm), dik0(init_ik);
    Dev<__nv_bfloat16> dkc(kc), dvc(vc);

    tqllm_cuda::QsaIndexer qsa(max_cells, ratio, top_k, iheads, idim, rot, theta, eps);
    qsa.append(dik0.p, pos0, dkn.p, nullptr);
    qsa.reserve_dpos(n, nullptr);
    tqllm_cuda::QsaBatchScratch scratch(n, max_cells, ratio, top_k);

    const auto par = random_tree(rng, n);
    const auto dep = depths_of(par);
    const auto tree_ik = randf(rng, size_t(n) * idim);
    const auto tree_iq = randf(rng, size_t(n) * iheads * idim);
    const auto tree_q = randf(rng, size_t(n) * heads * dim);
    Dev<float> d_ik(tree_ik), d_iq(tree_iq), d_q(tree_q), d_out(size_t(n) * heads * dim);
    Dev<int> d_pos(std::vector<int>{pos0}), d_par(par), d_dep(dep);
    const auto sel = qsa.select_batch_tree_dpos(d_iq.p, dqn.p, d_ik.p, d_pos.p, d_dep.p, d_par.p, dkn.p, pos0 + n, n, scratch, nullptr);
    tqllm_cuda::qsa_attention_direct(d_q.p, dkc.p, dvc.p, sel, d_out.p, n, pos0 + n, heads, kvheads, dim, nullptr);
    const auto got = d_out.get(size_t(n) * heads * dim);
    const auto got_pos = [&] {
        std::vector<int32_t> p(size_t(n) * sel.width);
        ck(cudaMemcpy(p.data(), sel.positions, p.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        return p;
    }();
    const auto got_val = [&] {
        std::vector<uint8_t> v(size_t(n) * sel.width);
        ck(cudaMemcpy(v.data(), sel.valid, v.size(), cudaMemcpyDeviceToHost));
        return v;
    }();

    float max_diff = 0.f;
    for (int z = 0; z < n; ++z) {
        const auto p = path_of(par, z);
        const int m = int(p.size());
        std::vector<float> ikp(size_t(m) * idim), iqp(size_t(m) * iheads * idim), qp(size_t(m) * heads * dim);
        auto kc_p = kc, vc_p = vc;
        for (int i = 0; i < m; ++i) {
            const int node = p[size_t(i)];
            std::memcpy(&ikp[size_t(i) * idim], &tree_ik[size_t(node) * idim], size_t(idim) * 4);
            std::memcpy(&iqp[size_t(i) * iheads * idim], &tree_iq[size_t(node) * iheads * idim], size_t(iheads * idim) * 4);
            std::memcpy(&qp[size_t(i) * heads * dim], &tree_q[size_t(node) * heads * dim], size_t(heads * dim) * 4);
            std::memcpy(&kc_p[size_t(pos0 + i) * kvheads * dim], &kc[size_t(pos0 + node) * kvheads * dim], size_t(kvheads * dim) * 2);
            std::memcpy(&vc_p[size_t(pos0 + i) * kvheads * dim], &vc[size_t(pos0 + node) * kvheads * dim], size_t(kvheads * dim) * 2);
        }
        tqllm_cuda::QsaIndexer qref(max_cells, ratio, top_k, iheads, idim, rot, theta, eps);
        qref.append(dik0.p, pos0, dkn.p, nullptr);
        Dev<float> dikp(ikp), diqp(iqp), dqp(qp), doutp(size_t(m) * heads * dim);
        Dev<__nv_bfloat16> dkcp(kc_p), dvcp(vc_p);
        qref.append(dikp.p, m, dkn.p, nullptr);
        const auto rsel = qref.select_batch(diqp.p, dqn.p, pos0, m, scratch, nullptr);
        tqllm_cuda::qsa_attention_direct(dqp.p, dkcp.p, dvcp.p, rsel, doutp.p, m, pos0 + 1, heads, kvheads, dim, nullptr);
        const auto ref = doutp.get(size_t(m) * heads * dim);
        const auto rpos = [&] {
            std::vector<int32_t> r(size_t(m) * rsel.width);
            ck(cudaMemcpy(r.data(), rsel.positions, r.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            return r;
        }();
        const auto rval = [&] {
            std::vector<uint8_t> r(size_t(m) * rsel.width);
            ck(cudaMemcpy(r.data(), rsel.valid, r.size(), cudaMemcpyDeviceToHost));
            return r;
        }();
        if (sel.width != rsel.width) throw std::runtime_error("QSA tree width mismatch");
        for (int i = 0; i < sel.width; ++i) {
            const uint8_t gv = got_val[size_t(z) * sel.width + size_t(i)];
            const uint8_t rv = rval[size_t(m - 1) * rsel.width + size_t(i)];
            if (gv != rv) throw std::runtime_error("QSA tree valid mismatch at node " + std::to_string(z));
            if (gv) {
                const int gp = got_pos[size_t(z) * sel.width + size_t(i)];
                const int rp = rpos[size_t(m - 1) * rsel.width + size_t(i)];
                const int exp_gp = rp < pos0 ? rp : (pos0 + p[size_t(rp - pos0)]);
                if (gp != exp_gp) throw std::runtime_error("QSA tree position mismatch at node " + std::to_string(z));
            }
        }
        for (int e = 0; e < heads * dim; ++e)
            max_diff = std::max(max_diff, std::fabs(got[size_t(z) * heads * dim + size_t(e)] - ref[size_t(m - 1) * heads * dim + size_t(e)]));
    }
    if (max_diff != 0.f) throw std::runtime_error("QSA tree attention diff " + std::to_string(max_diff));
    std::printf("qsa_tree: PASS at %d of %d positions (bit-exact, max_diff=%.3e)\n", pos0, max_cells, max_diff);
}

void test_ple_history_tree() {
    tqllm::PleHashConfig cfg;
    cfg.ngram = 4; cfg.heads_per_ngram = 2; cfg.eos = 999; cfg.image = 998;
    cfg.multipliers = {1315423911ULL, 2654435761ULL, 2246822519ULL, 3266489917ULL};
    cfg.vocab_sizes = {1024, 1024, 2048, 2048, 4096, 4096};
    cfg.offsets = {0, 1024, 2048, 4096, 6144, 10240};
    const int nheads = int(cfg.offsets.size());
    std::mt19937 rng(404);
    for (int trial = 0; trial < 4; ++trial) {
        const std::vector<int32_t> prefix = trial == 0 ? std::vector<int32_t>{}
            : std::vector<int32_t>{12, (trial == 2 ? 999 : 34), 56, 78, 90};
        const int n = 10;
        const auto par = random_tree(rng, n);
        std::vector<int32_t> toks(n);
        for (int i = 0; i < n; ++i) toks[size_t(i)] = std::uniform_int_distribution<int32_t>(1, 900)(rng);
        tqllm::PleTokenHistory tree_h(cfg, 64), ref_h(cfg, 64);
        tree_h.append_batch(prefix); ref_h.append_batch(prefix);
        const auto got = tree_h.append_tree(toks, par);
        if (tree_h.size() != prefix.size() + size_t(n)) throw std::runtime_error("PLE tree size mismatch");
        for (int z = 0; z < n; ++z) {
            ref_h.rollback(prefix.size());
            const auto p = path_of(par, z);
            std::vector<int32_t> pt(p.size());
            for (size_t i = 0; i < p.size(); ++i) pt[i] = toks[size_t(p[i])];
            const auto ref = ref_h.append_batch(pt);
            for (int g = 0; g < nheads; ++g) {
                if (got[size_t(z * nheads + g)] != ref[size_t((int(p.size()) - 1) * nheads + g)])
                    throw std::runtime_error("PLE tree hash mismatch at node " + std::to_string(z));
            }
        }
    }
    std::printf("ple_history_tree: PASS\n");
}

void test_gdn_fused() {
    std::mt19937 rng(9911);
    const int kh = 16, vh = 32, dim = 128, channels = (2 * kh + vh) * dim;
    const float eps = 1e-6f;
    for (int n : {1, 8, 15}) {
        const auto qkv = randf(rng, size_t(n) * channels, -0.8f, 0.8f);
        const auto hist = randf(rng, size_t(3) * channels, -0.5f, 0.5f);
        const auto cw = randf(rng, size_t(channels) * 4, -0.4f, 0.4f);
        const auto alpha = randf(rng, size_t(n) * vh, -1.f, 1.f);
        const auto beta = randf(rng, size_t(n) * vh, -1.f, 1.f);
        const auto nega = randf(rng, vh, -1.5f, -0.1f);
        const auto bias = randf(rng, vh, -0.5f, 0.5f);
        const auto st = randf(rng, size_t(vh) * dim * dim, -0.3f, 0.3f);

        Dev<float> dqkv(qkv), dhist(hist), dcw(cw), dalpha(alpha), dbeta(beta), dnega(nega), dbias(bias), dst(st);
        Dev<float> r_hist(size_t(3) * channels), r_conv(size_t(n) * channels), r_state(size_t(vh) * dim * dim), r_out(size_t(n) * vh * dim);
        Dev<float> f_hist(size_t(3) * channels), f_conv(size_t(n) * channels), f_state(size_t(vh) * dim * dim), f_out(size_t(n) * vh * dim);

        tqllm_cuda::ple_conv(dqkv.p, dhist.p, dcw.p, r_conv.p, r_hist.p, channels, n, 4, 1, nullptr);
        tqllm_cuda::fn_gdn(r_conv.p, dalpha.p, dbeta.p, dnega.p, dbias.p, dst.p, r_state.p, r_out.p, kh, vh, dim, n, eps, nullptr);

        tqllm_cuda::fn_gdn_fused(dqkv.p, dhist.p, dcw.p, f_hist.p, f_conv.p, dalpha.p, dbeta.p, dnega.p, dbias.p, dst.p, f_state.p, f_out.p, kh, vh, dim, n, eps, nullptr);
        ck(cudaDeviceSynchronize());

        auto check_vec = [&](const char * what, const Dev<float> & a, const Dev<float> & b, size_t cnt) {
            const auto va = a.get(cnt), vb = b.get(cnt);
            float md = 0.f;
            for (size_t i = 0; i < cnt; ++i) {
                if (!std::isfinite(va[i]) || !std::isfinite(vb[i])) throw std::runtime_error(std::string("non-finite ") + what);
                md = std::max(md, std::fabs(va[i] - vb[i]));
            }
            if (md > 1e-5f) throw std::runtime_error(std::string("gdn_fused mismatch on ") + what + ": " + std::to_string(md));
        };
        check_vec("hist", r_hist, f_hist, size_t(3) * channels);
        check_vec("conv", r_conv, f_conv, size_t(n) * channels);
        check_vec("state", r_state, f_state, size_t(vh) * dim * dim);
        check_vec("out", r_out, f_out, size_t(n) * vh * dim);
        if (n == 8) {
            std::vector<__half> sth(st.size());
            for (size_t i = 0; i < st.size(); ++i) sth[i] = __float2half_rn(st[i]);
            Dev<__half> dst_h(sth), r_sh(st.size()), f_sh(st.size());
            tqllm_cuda::fn_gdn(r_conv.p, dalpha.p, dbeta.p, dnega.p, dbias.p,
                               reinterpret_cast<const float *>(dst_h.p), reinterpret_cast<float *>(r_sh.p),
                               r_out.p, kh, vh, dim, n, eps, nullptr, true);
            tqllm_cuda::fn_gdn_fused(dqkv.p, dhist.p, dcw.p, f_hist.p, f_conv.p, dalpha.p, dbeta.p, dnega.p, dbias.p,
                                     reinterpret_cast<const float *>(dst_h.p), reinterpret_cast<float *>(f_sh.p),
                                     f_out.p, kh, vh, dim, n, eps, nullptr, true);
            ck(cudaDeviceSynchronize());
            check_vec("out_f16", r_out, f_out, size_t(n) * vh * dim);
            const auto rs = r_sh.get(st.size()), fs = f_sh.get(st.size());
            float mds = 0.f;
            for (size_t i = 0; i < st.size(); ++i) mds = std::max(mds, std::fabs(__half2float(rs[i]) - __half2float(fs[i])));
            if (mds > 1e-4f) throw std::runtime_error("gdn_fused state_f16 diff: " + std::to_string(mds));

            // Fused GDN tree verify parity vs ple_conv_tree + fn_gdn_tree
            const auto par = random_tree(rng, n);
            Dev<int> dpar(par);
            Dev<float> qk_ws(size_t(n) * 2 * kh * dim), gates_ws(size_t(n) * 2 * vh);
            Dev<float> t_conv(size_t(n) * channels), t_out(size_t(n) * vh * dim);
            tqllm_cuda::ple_conv_tree(dqkv.p, dhist.p, dcw.p, dpar.p, t_conv.p, channels, n, 4, 1, nullptr);
            tqllm_cuda::fn_gdn_tree(t_conv.p, dalpha.p, dbeta.p, dnega.p, dbias.p, dst.p, t_out.p, dpar.p,
                                    qk_ws.p, gates_ws.p, kh, vh, dim, n, eps, nullptr, false);
            tqllm_cuda::fn_gdn_fused(dqkv.p, dhist.p, dcw.p, nullptr, f_conv.p, dalpha.p, dbeta.p, dnega.p, dbias.p,
                                     dst.p, nullptr, f_out.p, kh, vh, dim, n, eps, nullptr, false, false, dpar.p);
            ck(cudaDeviceSynchronize());
            check_vec("tree_conv", t_conv, f_conv, size_t(n) * channels);
            check_vec("tree_out", t_out, f_out, size_t(n) * vh * dim);
        }
    }
    std::printf("gdn_fused: PASS\n");
}

void test_accept_tree_dense_kv_bounds() {
    // 1. Chain-parity across the read limit: dense_read_cap=2112, dense_alloc_cap=2128, pos0=2100, n=13,
    // accepted path {0, 3, 5, 8, 12} (row 2112 is written into the +kFullStepMaxN tail and compacted into 2104).
    // A subsequent dense attention read at pos=2105 (n=5) must match a linear chain step bit-for-bit.
    const int heads = 16, kvheads = 2, dim = 256, kv_cap = 4096, sparse_from = 2048;
    const auto caps = tqllm::flashnext::dense_kv_caps(kv_cap, sparse_from);
    if (caps.read_rows != 2112 || caps.alloc_rows != 2128)
        throw std::runtime_error("unexpected dense_kv_caps");
    const size_t row_elems = size_t(kvheads) * size_t(dim);
    const size_t row_bytes = row_elems * sizeof(__nv_bfloat16);
    const int pos0 = 2100, n_tree = 13;
    const std::vector<int> path = {0, 3, 5, 8, 12};
    const int m = int(path.size());

    std::mt19937 rng(2112);
    const auto base_k_f = randf(rng, size_t(pos0) * row_elems, -0.5f, 0.5f);
    const auto base_v_f = randf(rng, size_t(pos0) * row_elems, -0.5f, 0.5f);
    const auto tree_k_f = randf(rng, size_t(n_tree) * row_elems, -0.5f, 0.5f);
    const auto tree_v_f = randf(rng, size_t(n_tree) * row_elems, -0.5f, 0.5f);
    const auto next_k_f = randf(rng, size_t(5) * row_elems, -0.5f, 0.5f);
    const auto next_v_f = randf(rng, size_t(5) * row_elems, -0.5f, 0.5f);
    const auto next_q_f = randf(rng, size_t(5) * size_t(heads) * size_t(dim), -0.5f, 0.5f);

    auto to_bf16 = [](const std::vector<float> & src) {
        std::vector<__nv_bfloat16> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16_rn(src[i]);
        return out;
    };
    const auto base_k = to_bf16(base_k_f), base_v = to_bf16(base_v_f);
    const auto tree_k = to_bf16(tree_k_f), tree_v = to_bf16(tree_v_f);
    const auto next_k = to_bf16(next_k_f), next_v = to_bf16(next_v_f);

    std::vector<__nv_bfloat16> chain_k(size_t(m) * row_elems), chain_v(size_t(m) * row_elems);
    for (int i = 0; i < m; ++i) {
        const size_t src = size_t(path[size_t(i)]) * row_elems;
        std::memcpy(&chain_k[size_t(i) * row_elems], &tree_k[src], row_bytes);
        std::memcpy(&chain_v[size_t(i) * row_elems], &tree_v[src], row_bytes);
    }

    const int canary_rows = 32;
    const uint16_t kCanary = 0x5A5Au;
    std::vector<__nv_bfloat16> init_k(size_t(caps.alloc_rows + canary_rows) * row_elems);
    std::vector<__nv_bfloat16> init_v(size_t(caps.alloc_rows + canary_rows) * row_elems);
    std::memcpy(init_k.data(), base_k.data(), base_k.size() * sizeof(__nv_bfloat16));
    std::memcpy(init_v.data(), base_v.data(), base_v.size() * sizeof(__nv_bfloat16));
    auto fill_canary = [&](std::vector<__nv_bfloat16> & buf) {
        uint16_t * u = reinterpret_cast<uint16_t *>(buf.data() + size_t(caps.alloc_rows) * row_elems);
        std::fill(u, u + size_t(canary_rows) * row_elems, kCanary);
    };
    fill_canary(init_k);
    fill_canary(init_v);

    const size_t qk_bytes = size_t(kv_cap) * size_t(kvheads) * 272;
    const size_t qv_bytes = size_t(kv_cap) * size_t(kvheads) * 144;
    Dev<uint8_t> d_qk_t(qk_bytes), d_qv_t(qv_bytes), d_qk_c(qk_bytes), d_qv_c(qv_bytes);
    Dev<__nv_bfloat16> dk_tree(init_k), dv_tree(init_v), dk_chain(init_k), dv_chain(init_v);
    Dev<__nv_bfloat16> d_tk(tree_k), d_tv(tree_v), d_ck(chain_k), d_cv(chain_v), d_nk(next_k), d_nv(next_v);
    Dev<float> d_nq(next_q_f);
    Dev<int> d_cols(path);

    // Tree write + accept_tree dense gather
    tqllm_cuda::qsa_quantize_kv(d_tk.p, d_tv.p, d_qk_t.p, d_qv_t.p, kvheads, dim, n_tree, pos0,
                                tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr, nullptr,
                                dk_tree.p, dv_tree.p, caps.alloc_rows);
    if (!tqllm::flashnext::accept_gather_dense_kv(pos0, path.back(), caps.read_rows, caps.alloc_rows))
        throw std::runtime_error("accept_gather_dense_kv unexpectedly false at pos0=2100");
    std::vector<tqllm_cuda::PathGather> descs = {
        {dk_tree.p, int64_t(row_bytes), 1},
        {dv_tree.p, int64_t(row_bytes), 1},
    };
    Dev<tqllm_cuda::PathGather> d_desc(descs);
    tqllm_cuda::gather_path(d_desc.p, int(descs.size()), d_cols.p, m, pos0, nullptr);

    // Reference linear chain write of the same accepted path
    tqllm_cuda::qsa_quantize_kv(d_ck.p, d_cv.p, d_qk_c.p, d_qv_c.p, kvheads, dim, m, pos0,
                                tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr, nullptr,
                                dk_chain.p, dv_chain.p, caps.alloc_rows);
    ck(cudaDeviceSynchronize());

    const auto hk_t = dk_tree.get(size_t(pos0 + m) * row_elems), hk_c = dk_chain.get(size_t(pos0 + m) * row_elems);
    const auto hv_t = dv_tree.get(size_t(pos0 + m) * row_elems), hv_c = dv_chain.get(size_t(pos0 + m) * row_elems);
    if (std::memcmp(hk_t.data() + size_t(pos0) * row_elems, hk_c.data() + size_t(pos0) * row_elems, size_t(m) * row_bytes) != 0 ||
        std::memcmp(hv_t.data() + size_t(pos0) * row_elems, hv_c.data() + size_t(pos0) * row_elems, size_t(m) * row_bytes) != 0)
        throw std::runtime_error("accept_tree dense KV mismatch vs linear chain at pos0=2100");

    // Next step at pos=2105 (n=5) reading dense rows 0..2109 must be bit-identical
    const int pos_next = pos0 + m;
    tqllm_cuda::qsa_quantize_kv(d_nk.p, d_nv.p, d_qk_t.p, d_qv_t.p, kvheads, dim, 5, pos_next,
                                tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr, nullptr,
                                dk_tree.p, dv_tree.p, caps.alloc_rows);
    tqllm_cuda::qsa_quantize_kv(d_nk.p, d_nv.p, d_qk_c.p, d_qv_c.p, kvheads, dim, 5, pos_next,
                                tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr, nullptr,
                                dk_chain.p, dv_chain.p, caps.alloc_rows);
    Dev<float> ws(tqllm_cuda::fn_dense_attention_workspace(heads, dim, 5, pos_next));
    Dev<float> out_t(size_t(5) * heads * dim), out_c(size_t(5) * heads * dim);
    tqllm_cuda::fn_dense_attention(d_nq.p, dk_tree.p, dv_tree.p, out_t.p, heads, kvheads, dim, 5, pos_next, nullptr, ws.p);
    tqllm_cuda::fn_dense_attention(d_nq.p, dk_chain.p, dv_chain.p, out_c.p, heads, kvheads, dim, 5, pos_next, nullptr, ws.p);
    ck(cudaDeviceSynchronize());
    const auto ot = out_t.get(size_t(5) * heads * dim), oc = out_c.get(size_t(5) * heads * dim);
    if (std::memcmp(ot.data(), oc.data(), ot.size() * sizeof(float)) != 0)
        throw std::runtime_error("next-step dense attention after pos0=2100 gather differs from chain");

    // 2. Canary check at pos0 = 2111, 2112, 2120 with non-contiguous path {0, 3, 7, 12}
    const std::vector<int> cpath = {0, 3, 7, 12};
    Dev<int> d_ccols(cpath);
    auto check_canary = [&](const char * label) {
        const auto fk = dk_tree.get(size_t(caps.alloc_rows + canary_rows) * row_elems);
        const auto fv = dv_tree.get(size_t(caps.alloc_rows + canary_rows) * row_elems);
        const uint16_t * uk = reinterpret_cast<const uint16_t *>(fk.data() + size_t(caps.alloc_rows) * row_elems);
        const uint16_t * uv = reinterpret_cast<const uint16_t *>(fv.data() + size_t(caps.alloc_rows) * row_elems);
        for (size_t i = 0; i < size_t(canary_rows) * row_elems; ++i)
            if (uk[i] != kCanary || uv[i] != kCanary)
                throw std::runtime_error(std::string("dense_k/dense_v canary corrupted at ") + label);
    };
    for (int p : {2111, 2112, 2120}) {
        tqllm_cuda::qsa_quantize_kv(d_tk.p, d_tv.p, d_qk_t.p, d_qv_t.p, kvheads, dim, n_tree, p,
                                    tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, nullptr, nullptr,
                                    dk_tree.p, dv_tree.p, caps.alloc_rows);
        if (tqllm::flashnext::accept_gather_dense_kv(p, cpath.back(), caps.read_rows, caps.alloc_rows))
            tqllm_cuda::gather_path(d_desc.p, int(descs.size()), d_ccols.p, int(cpath.size()), p, nullptr);
        ck(cudaDeviceSynchronize());
        check_canary(p == 2111 ? "pos0=2111" : (p == 2112 ? "pos0=2112" : "pos0=2120"));
    }
    std::printf("accept_tree_dense_kv_bounds: PASS (chain parity at pos0=2100, canary clean at 2111/2112/2120)\n");
}

void test_ple_conv_multi() {
    std::mt19937 rng(303);
    const int ch = 256, taps = 4, dilation = 1, hist = 3;
    const int ns[] = {1, 5, 16, 20};
    int tot = 0; for (int k : ns) tot += k;
    const auto x = randf(rng, size_t(tot) * ch);
    const auto kern = randf(rng, size_t(ch) * taps, -0.5f, 0.5f);
    std::vector<std::vector<float>> hists(4);
    for (int s = 0; s < 4; ++s) hists[size_t(s)] = randf(rng, size_t(hist) * ch);
    Dev<float> dx(x), dk(kern), dout_m(size_t(tot) * ch), dout_s(size_t(tot) * ch);
    std::vector<std::unique_ptr<Dev<float>>> dhist, dnext_m, dnext_s;
    tqllm_cuda::PleConvSeqs seqs;
    seqs.count = 4;
    int off = 0;
    for (int s = 0; s < 4; ++s) {
        dhist.push_back(std::make_unique<Dev<float>>(hists[size_t(s)]));
        dnext_m.push_back(std::make_unique<Dev<float>>(size_t(hist) * ch));
        dnext_s.push_back(std::make_unique<Dev<float>>(size_t(hist) * ch));
        seqs.off[s] = off; seqs.n[s] = ns[s];
        seqs.hist[s] = dhist.back()->p; seqs.next[s] = dnext_m.back()->p;
        tqllm_cuda::ple_conv(dx.p + size_t(off) * ch, dhist.back()->p, dk.p,
                             dout_s.p + size_t(off) * ch, dnext_s.back()->p, ch, ns[s], taps, dilation, nullptr);
        off += ns[s];
    }
    tqllm_cuda::ple_conv_multi(dx.p, seqs, dk.p, dout_m.p, ch, taps, dilation, nullptr);
    ck(cudaDeviceSynchronize());
    const auto gm = dout_m.get(size_t(tot) * ch), gs = dout_s.get(size_t(tot) * ch);
    if (std::memcmp(gm.data(), gs.data(), gm.size() * sizeof(float)) != 0)
        throw std::runtime_error("ple_conv_multi output mismatch vs serial");
    for (int s = 0; s < 4; ++s) {
        const auto nm = dnext_m[size_t(s)]->get(size_t(hist) * ch), ns_v = dnext_s[size_t(s)]->get(size_t(hist) * ch);
        if (std::memcmp(nm.data(), ns_v.data(), nm.size() * sizeof(float)) != 0)
            throw std::runtime_error("ple_conv_multi next history mismatch vs serial");
    }
    std::printf("ple_conv_multi: PASS\n");
}

}  // namespace

int main() {
    test_ple_history_tree();
    test_ple_conv_tree();
    test_ple_conv_multi();
    test_gdn_tree();
    test_gdn_fused();
    test_dense_attention_tree();
    test_dense_attention_workspace_cap();
    test_qsa_tree(8192, 4101);
    test_qsa_tree(3000, 2885);  // a sequence sized for its own prompt (--prompt-cache off): fewer blocks than the top-k keeps
    test_accept_tree_dense_kv_bounds();
    return 0;
}
