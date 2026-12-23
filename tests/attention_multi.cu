// fn_rope_table_multi + fn_norm_rope_table and fn_dense_attention_multi (several decode blocks in one launch) must give the
// same bits as fn_norm_rope and fn_dense_attention per sequence: query / key rows and attention outputs, mixed block sizes
// and positions (split counts 1..17, a sequence at position 0), at the Flash-Next shape.
#include "qwen4exp_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
int main() {
    const int heads = 24, kvheads = 2, dim = 256, rot = 64; const float theta = 1e7f, eps = 1e-6f;
    const size_t qrow = size_t(heads) * dim, krow = size_t(kvheads) * dim;
    const std::vector<std::vector<std::pair<int, int>>> cases = {  // (position, tokens) per sequence
        {{0, 1}, {5, 3}}, {{100, 1}, {300, 3}}, {{500, 3}, {70, 1}}, {{127, 1}, {128, 3}, {300, 2}, {1000, 4}},
        {{2045, 3}, {0, 3}, {64, 1}}, {{17, 2}}, {{511, 3}, {512, 3}, {513, 3}, {1, 3}, {2000, 2}}};
    auto up = [](const std::vector<float> & v) { float * p; cudaMalloc(&p, v.size() * 4); cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice); return p; };
    auto down = [](const float * p, size_t n) { std::vector<float> v(n); cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost); return v; };
    std::vector<float> wq(dim), wk(dim);
    for (int i = 0; i < dim; ++i) { wq[i] = 1.f + .3f * std::sin(float(i)); wk[i] = .9f + .2f * std::cos(float(i) * .7f); }
    float * dwq = up(wq), * dwk = up(wk);
    bool ok = true;
    for (const auto & cs : cases) {
        int rows = 0; for (const auto & [p, n] : cs) rows += n;
        std::vector<float> qg(size_t(rows) * qrow * 2), k(size_t(rows) * krow);
        for (size_t i = 0; i < qg.size(); ++i) qg[i] = .8f * std::sin(float(i) * .0131f) + .1f * std::cos(float(i) * .00077f);
        for (size_t i = 0; i < k.size(); ++i) k[i] = .7f * std::cos(float(i) * .0219f);
        float * dqg = up(qg), * dk = up(k), * q1, * q2, * k1, * k2, * o1, * o2;
        for (float ** p : {&q1, &q2, &o1, &o2}) cudaMalloc(p, size_t(rows) * qrow * 4);
        for (float ** p : {&k1, &k2}) cudaMalloc(p, size_t(rows) * krow * 4);
        tqllm_cuda::AttnSeqs seqs; int off = 0;
        std::vector<__nv_bfloat16 *> caches;
        for (const auto & [pos, n] : cs) {
            const size_t len = size_t(pos + n) * krow;
            std::vector<__nv_bfloat16> kc(len), vc(len);
            for (size_t i = 0; i < len; ++i) { kc[i] = __float2bfloat16(std::sin(float(i) * .0071f + off)); vc[i] = __float2bfloat16(std::cos(float(i) * .0043f - off)); }
            __nv_bfloat16 * dkc, * dvc; cudaMalloc(&dkc, len * 2); cudaMalloc(&dvc, len * 2);
            cudaMemcpy(dkc, kc.data(), len * 2, cudaMemcpyHostToDevice); cudaMemcpy(dvc, vc.data(), len * 2, cudaMemcpyHostToDevice);
            caches.push_back(dkc); caches.push_back(dvc);
            tqllm_cuda::fn_norm_rope(dqg + size_t(off) * qrow * 2, dwq, q1 + size_t(off) * qrow, heads, dim, n, pos, rot, theta, eps, true, nullptr);
            tqllm_cuda::fn_norm_rope(dk + size_t(off) * krow, dwk, k1 + size_t(off) * krow, kvheads, dim, n, pos, rot, theta, eps, false, nullptr);
            float * ws; cudaMalloc(&ws, std::max<size_t>(1, tqllm_cuda::fn_dense_attention_workspace(heads, dim, n, pos)) * 4);
            tqllm_cuda::fn_dense_attention(q1 + size_t(off) * qrow, dkc, dvc, o1 + size_t(off) * qrow, heads, kvheads, dim, n, pos, nullptr, ws);
            cudaDeviceSynchronize(); cudaFree(ws);
            const int i = seqs.count++;
            seqs.off[i] = off; seqs.n[i] = n; seqs.pos[i] = pos; seqs.k[i] = dkc; seqs.v[i] = dvc; off += n;
        }
        float2 * tab; cudaMalloc(&tab, size_t(rows) * (rot / 2) * sizeof(float2));
        tqllm_cuda::fn_rope_table_multi(tab, seqs, rot, theta, nullptr);
        tqllm_cuda::fn_norm_rope_table(dqg, dwq, q2, tab, heads, dim, rows, rot, eps, true, nullptr);
        tqllm_cuda::fn_norm_rope_table(dk, dwk, k2, tab, kvheads, dim, rows, rot, eps, false, nullptr);
        float * ws; cudaMalloc(&ws, tqllm_cuda::fn_dense_attention_multi_workspace(heads, dim, seqs) * 4);
        tqllm_cuda::fn_dense_attention_multi(q2, seqs, o2, heads, kvheads, dim, ws, nullptr);
        cudaDeviceSynchronize();
        const auto a1 = down(q1, size_t(rows) * qrow), a2 = down(q2, a1.size()), b1 = down(k1, size_t(rows) * krow), b2 = down(k2, b1.size());
        const auto c1 = down(o1, size_t(rows) * qrow), c2 = down(o2, c1.size());
        const bool same_q = !std::memcmp(a1.data(), a2.data(), a1.size() * 4), same_k = !std::memcmp(b1.data(), b2.data(), b1.size() * 4),
                   same_o = !std::memcmp(c1.data(), c2.data(), c1.size() * 4);
        if (!same_q || !same_k || !same_o) {
            std::printf("FAIL: %d sequences, %d rows: query %s, key %s, attention %s\n", seqs.count, rows, same_q ? "same" : "differs",
                        same_k ? "same" : "differs", same_o ? "same" : "differs");
            ok = false;
        }
        for (auto * p : caches) cudaFree(p);
        for (float * p : {dqg, dk, q1, q2, k1, k2, o1, o2, ws}) cudaFree(p);
        cudaFree(tab);
    }
    if (cudaGetLastError() != cudaSuccess) { std::puts("FAIL: CUDA error"); ok = false; }
    // Also test GQA-8 (heads=16, kvheads=2, dim=256) with static pos AND device d_pos multi-seq prep + attention (bit-identical)
    for (bool use_dpos : {false, true}) {
        const int g8_heads = 16, g8_kvh = 2;
        const size_t g8_qrow = size_t(g8_heads) * dim, g8_krow = size_t(g8_kvh) * dim;
        for (const auto & cs : cases) {
            int rows = 0; for (const auto & [p, n] : cs) rows += n;
            std::vector<float> qg(size_t(rows) * g8_qrow * 2), k(size_t(rows) * g8_krow), v(size_t(rows) * g8_krow);
            for (size_t i = 0; i < qg.size(); ++i) qg[i] = .8f * std::sin(float(i) * .0131f) + .1f * std::cos(float(i) * .00077f);
            for (size_t i = 0; i < k.size(); ++i) { k[i] = .7f * std::cos(float(i) * .0219f); v[i] = .6f * std::sin(float(i) * .0173f); }
            float * dqg = up(qg), * dk = up(k), * dv = up(v), * q1, * q2, * o1, * o2;
            for (float ** p : {&q1, &q2, &o1, &o2}) cudaMalloc(p, size_t(rows) * g8_qrow * 4);
            tqllm_cuda::AttnSeqs seqs; tqllm_cuda::AttnPrepSeqs pseqs; int off = 0;
            std::vector<__nv_bfloat16 *> caches;
            std::vector<int> h_pos;
            for (const auto & [pos, n] : cs) {
                const size_t len = size_t(pos + n + 8) * g8_krow;
                std::vector<__nv_bfloat16> kc(len), vc(len);
                for (size_t i = 0; i < len; ++i) { kc[i] = __float2bfloat16(std::sin(float(i) * .0071f + off)); vc[i] = __float2bfloat16(std::cos(float(i) * .0043f - off)); }
                __nv_bfloat16 * dkc, * dvc, * dkc2, * dvc2;
                cudaMalloc(&dkc, len * 2); cudaMalloc(&dvc, len * 2);
                cudaMalloc(&dkc2, len * 2); cudaMalloc(&dvc2, len * 2);
                cudaMemcpy(dkc, kc.data(), len * 2, cudaMemcpyHostToDevice); cudaMemcpy(dvc, vc.data(), len * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(dkc2, kc.data(), len * 2, cudaMemcpyHostToDevice); cudaMemcpy(dvc2, vc.data(), len * 2, cudaMemcpyHostToDevice);
                caches.push_back(dkc); caches.push_back(dvc); caches.push_back(dkc2); caches.push_back(dvc2);
                tqllm_cuda::fn_attention_prep(dqg + size_t(off) * g8_qrow * 2, dk + size_t(off) * g8_krow, dv + size_t(off) * g8_krow,
                                              dwq, dwk, q1 + size_t(off) * g8_qrow, dkc + size_t(pos) * g8_krow, dvc + size_t(pos) * g8_krow,
                                              g8_heads, g8_kvh, dim, n, pos, rot, theta, eps, nullptr);
                float * ws; cudaMalloc(&ws, std::max<size_t>(1, tqllm_cuda::fn_dense_attention_workspace(g8_heads, dim, n, pos)) * 4);
                tqllm_cuda::fn_dense_attention(q1 + size_t(off) * g8_qrow, dkc, dvc, o1 + size_t(off) * g8_qrow, g8_heads, g8_kvh, dim, n, pos, nullptr, ws);
                cudaDeviceSynchronize(); cudaFree(ws);
                const int i = seqs.count++; pseqs.count = seqs.count;
                seqs.off[i] = off; seqs.n[i] = n; seqs.pos[i] = use_dpos ? (pos + 64) : pos; seqs.k[i] = dkc2; seqs.v[i] = dvc2;
                pseqs.off[i] = off; pseqs.n[i] = n; pseqs.pos[i] = seqs.pos[i]; pseqs.k[i] = dkc2; pseqs.v[i] = dvc2;
                h_pos.push_back(pos);
                off += n;
            }
            int * d_pos = nullptr;
            if (use_dpos) {
                cudaMalloc(&d_pos, h_pos.size() * sizeof(int));
                cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int), cudaMemcpyHostToDevice);
                seqs.d_pos = d_pos; pseqs.d_pos = d_pos;
                tqllm_cuda::fn_attention_prep_multi_dpos(dqg, dk, dv, dwq, dwk, q2, pseqs, nullptr, nullptr,
                                                         g8_heads, g8_kvh, dim, rot, theta, eps, nullptr, false);
            } else {
                float2 * tab; cudaMalloc(&tab, size_t(rows) * (rot / 2) * sizeof(float2));
                tqllm_cuda::fn_rope_table_multi(tab, seqs, rot, theta, nullptr);
                tqllm_cuda::fn_norm_rope_table(dqg, dwq, q2, tab, g8_heads, dim, rows, rot, eps, true, nullptr);
                for (size_t q = 0; q < cs.size(); ++q) {
                    const int pos = cs[q].first, n = cs[q].second;
                    tqllm_cuda::fn_attention_prep(dqg + size_t(seqs.off[q]) * g8_qrow * 2, dk + size_t(seqs.off[q]) * g8_krow, dv + size_t(seqs.off[q]) * g8_krow,
                                                  dwq, dwk, q2 + size_t(seqs.off[q]) * g8_qrow,
                                                  caches[4 * q + 2] + size_t(pos) * g8_krow, caches[4 * q + 3] + size_t(pos) * g8_krow,
                                                  g8_heads, g8_kvh, dim, n, pos, rot, theta, eps, nullptr);
                }
                cudaFree(tab);
            }
            float * ws; cudaMalloc(&ws, tqllm_cuda::fn_dense_attention_multi_workspace(g8_heads, dim, seqs) * 4);
            tqllm_cuda::fn_dense_attention_multi(q2, seqs, o2, g8_heads, g8_kvh, dim, ws, nullptr);
            cudaDeviceSynchronize();
            const auto c1 = down(o1, size_t(rows) * g8_qrow), c2 = down(o2, c1.size());
            if (std::memcmp(c1.data(), c2.data(), c1.size() * 4) != 0) {
                std::printf("FAIL: GQA-8 (%s) %d sequences, %d rows: attention differs\n", use_dpos ? "dpos" : "static", seqs.count, rows);
                ok = false;
            }
            if (d_pos) cudaFree(d_pos);
            for (auto * p : caches) cudaFree(p);
            for (float * p : {dqg, dk, dv, q1, q2, o1, o2, ws}) cudaFree(p);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { std::puts("FAIL: CUDA error (GQA-8)"); ok = false; }
    // Verify fn_attention_split_gqa8 (heads=16, kvheads=2, dim=256) against exact CPU causal attention
    {
        const int g8_heads = 16, g8_kvh = 2, g8_gqa = g8_heads / g8_kvh;
        const size_t g8_qrow = size_t(g8_heads) * dim, g8_krow = size_t(g8_kvh) * dim;
        const float scale = 1.f / 16.f;
        for (const auto & [pos, n] : std::vector<std::pair<int, int>>{{0, 8}, {125, 8}, {256, 8}}) {
            const int total = pos + n;
            std::vector<float> q_h(size_t(n) * g8_qrow);
            std::vector<__nv_bfloat16> kc(size_t(total) * g8_krow), vc(size_t(total) * g8_krow);
            for (size_t i = 0; i < q_h.size(); ++i) q_h[i] = 0.6f * std::sin(float(i) * .0193f + float(pos)) - 0.1f * std::cos(float(i) * .0031f);
            for (size_t i = 0; i < kc.size(); ++i) {
                kc[i] = __float2bfloat16(0.5f * std::cos(float(i) * .0117f + 0.3f * float(n)));
                vc[i] = __float2bfloat16(0.5f * std::sin(float(i) * .0089f - 0.2f * float(pos)));
            }
            float * dq = up(q_h), * do_gpu = nullptr, * ws = nullptr;
            cudaMalloc(&do_gpu, size_t(n) * g8_qrow * sizeof(float));
            cudaMalloc(&ws, std::max<size_t>(1, tqllm_cuda::fn_dense_attention_workspace(g8_heads, dim, n, pos)) * sizeof(float));
            __nv_bfloat16 * dkc = nullptr, * dvc = nullptr;
            cudaMalloc(&dkc, kc.size() * sizeof(__nv_bfloat16));
            cudaMalloc(&dvc, vc.size() * sizeof(__nv_bfloat16));
            cudaMemcpy(dkc, kc.data(), kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
            cudaMemcpy(dvc, vc.data(), vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
            tqllm_cuda::fn_dense_attention(dq, dkc, dvc, do_gpu, g8_heads, g8_kvh, dim, n, pos, nullptr, ws);
            cudaDeviceSynchronize();
            const auto gpu_out = down(do_gpu, size_t(n) * g8_qrow);
            float max_diff = 0.f;
            for (int t = 0; t < n; ++t) {
                const int count = pos + t + 1;
                for (int h = 0; h < g8_heads; ++h) {
                    const int kh = h / g8_gqa;
                    const float * qp = q_h.data() + (size_t(t) * g8_heads + h) * dim;
                    std::vector<double> sc(size_t(count), 0.0);
                    double m = -INFINITY;
                    for (int k_idx = 0; k_idx < count; ++k_idx) {
                        const __nv_bfloat16 * kr = kc.data() + (size_t(k_idx) * g8_kvh + kh) * dim;
                        double dot = 0.0;
                        for (int d = 0; d < dim; ++d) dot += double(qp[d]) * double(__bfloat162float(kr[d]));
                        sc[size_t(k_idx)] = dot * double(scale);
                        if (sc[size_t(k_idx)] > m) m = sc[size_t(k_idx)];
                    }
                    double sum_e = 0.0;
                    for (int k_idx = 0; k_idx < count; ++k_idx) sum_e += std::exp(sc[size_t(k_idx)] - m);
                    for (int d = 0; d < dim; ++d) {
                        double acc = 0.0;
                        for (int k_idx = 0; k_idx < count; ++k_idx) {
                            const __nv_bfloat16 * vr = vc.data() + (size_t(k_idx) * g8_kvh + kh) * dim;
                            acc += (std::exp(sc[size_t(k_idx)] - m) / sum_e) * double(__bfloat162float(vr[d]));
                        }
                        const float got = gpu_out[(size_t(t) * g8_heads + h) * dim + d];
                        const float diff = std::fabs(got - float(acc));
                        if (diff > max_diff || std::isnan(diff)) max_diff = std::isnan(diff) ? 1.f : diff;
                    }
                }
            }
            if (max_diff >= 1e-4f) {
                std::printf("FAIL: GQA-8 CPU ref pos=%d n=%d max_abs_diff=%.6g\n", pos, n, max_diff);
                ok = false;
            } else {
                std::printf("GQA-8 CPU ref pos=%d n=%d: PASS (max_abs_diff=%.3e)\n", pos, n, max_diff);
            }
            cudaFree(dkc); cudaFree(dvc); cudaFree(dq); cudaFree(do_gpu); cudaFree(ws);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { std::puts("FAIL: CUDA error (GQA-8 CPU ref)"); ok = false; }
    std::puts(ok ? "attention multi: PASS (one launch for several sequences bit-identical to per-sequence norm / RoPE and attention)" : "attention multi: FAIL");
    return ok ? 0 : 1;
}
