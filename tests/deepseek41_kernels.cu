// Unit tests comparing every DeepSeek-V4.1 CUDA kernel against FP32 CPU reference math.
#include "deepseek41_cpu.hpp"
#include "deepseek41_kernels.cuh"
#include "common_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void check_near(const std::vector<float> & got, const std::vector<float> & want, float tol, const std::string & name) {
    if (got.size() != want.size()) {
        std::cerr << "FAIL " << name << ": size mismatch\n";
        ++failures;
        return;
    }
    float mx = 0.f;
    for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, std::fabs(got[i] - want[i]));
    if (!(mx < tol)) {
        std::cerr << "FAIL " << name << ": max_abs_diff=" << mx << " >= tol=" << tol << "\n";
        ++failures;
    }
}

template <class T>
T * dev_upload(const std::vector<T> & v) {
    T * p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(T)));
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <class T>
std::vector<T> dev_download(const T * p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

void test_mhc_and_engram(cudaStream_t s) {
    const uint32_t hc = 4, H = 64, mix_hc = 24;
    std::vector<float> h(hc * H), mixes_raw(mix_hc), base(mix_hc), scale = {0.2f, 0.3f, 0.4f}, norm_w(H, 1.0f);
    for (size_t i = 0; i < h.size(); ++i) h[i] = 0.05f * std::sin(float(i) * 0.13f);
    for (size_t i = 0; i < mix_hc; ++i) {
        mixes_raw[i] = 0.3f * std::cos(float(i) * 0.37f);
        base[i] = -0.1f + 0.02f * float(i);
    }

    // CPU reference
    double ss = 0.0;
    for (float v : h) ss += double(v) * double(v);
    const float rs = float(1.0 / std::sqrt(ss / double(h.size()) + 1e-20));
    std::vector<float> mixes(mix_hc);
    for (size_t i = 0; i < mix_hc; ++i) mixes[i] = mixes_raw[i] * rs;
    std::vector<float> pre_cpu(hc), post_cpu(hc), comb_cpu(hc * hc);
    tqllm::deepseek41_hc_sinkhorn(mixes.data(), scale.data(), base.data(), hc, 20, 1e-6f, pre_cpu.data(),
                                   post_cpu.data(), comb_cpu.data());

    float * d_h = dev_upload(h), * d_m = dev_upload(mixes_raw), * d_s = dev_upload(scale), * d_b = dev_upload(base);
    float * d_nw = dev_upload(norm_w);
    float * d_pre = nullptr, * d_post = nullptr, * d_comb = nullptr, * d_x = nullptr, * d_hout = nullptr;
    ck(cudaMalloc(&d_pre, hc * 4));
    ck(cudaMalloc(&d_post, hc * 4));
    ck(cudaMalloc(&d_comb, hc * hc * 4));
    ck(cudaMalloc(&d_x, H * 4));
    ck(cudaMalloc(&d_hout, hc * H * 4));

    tqllm_cuda::ds41_hc_mixes(d_h, d_m, d_s, d_b, hc, H, 20, 1e-6f, 1e-20f, d_pre, d_post, d_comb, s);
    tqllm_cuda::ds41_hc_pre_rmsnorm(d_h, d_pre, d_nw, hc, H, 1e-20f, d_x, nullptr, s);
    tqllm_cuda::ds41_hc_post(d_x, d_h, d_post, d_comb, hc, H, d_hout, s);
    ck(cudaStreamSynchronize(s));

    check_near(dev_download(d_pre, hc), pre_cpu, 1e-5f, "hc_mixes_pre");
    check_near(dev_download(d_post, hc), post_cpu, 1e-5f, "hc_mixes_post");
    check_near(dev_download(d_comb, hc * hc), comb_cpu, 1e-5f, "hc_mixes_comb");

    // CPU hc_pre_rmsnorm & hc_post
    std::vector<float> x_cpu(H, 0.f);
    double xss = 0.0;
    for (uint32_t j = 0; j < H; ++j) {
        for (uint32_t c = 0; c < hc; ++c) x_cpu[j] += pre_cpu[c] * h[c * H + j];
        xss += double(x_cpu[j]) * double(x_cpu[j]);
    }
    const float xinv = float(1.0 / std::sqrt(xss / H + 1e-20));
    for (float & v : x_cpu) v *= xinv;
    check_near(dev_download(d_x, H), x_cpu, 1e-5f, "hc_pre_rmsnorm");

    std::vector<float> hout_cpu(hc * H, 0.f);
    for (uint32_t d = 0; d < hc; ++d) {
        for (uint32_t j = 0; j < H; ++j) {
            hout_cpu[d * H + j] = post_cpu[d] * x_cpu[j];
            for (uint32_t sr = 0; sr < hc; ++sr) hout_cpu[d * H + j] += comb_cpu[sr * hc + d] * h[sr * H + j];
        }
    }
    check_near(dev_download(d_hout, hc * H), hout_cpu, 1e-5f, "hc_post");

    // Engram gate add
    std::vector<float> ekv((hc + 1) * H), egate(hc * H);
    for (size_t i = 0; i < ekv.size(); ++i) ekv[i] = 0.1f * std::sin(float(i) * 0.21f);
    for (size_t i = 0; i < egate.size(); ++i) egate[i] = 0.5f * std::cos(float(i) * 0.07f);
    std::vector<float> h_eng_cpu = h;
    for (uint32_t c = 0; c < hc; ++c) {
        double sh = 0.0, sk = 0.0, dp = 0.0;
        for (uint32_t j = 0; j < H; ++j) {
            sh += double(h_eng_cpu[c * H + j]) * h_eng_cpu[c * H + j];
            sk += double(ekv[c * H + j]) * ekv[c * H + j];
            dp += double(h_eng_cpu[c * H + j]) * egate[c * H + j] * ekv[c * H + j];
        }
        const float rsh = float(1.0 / std::sqrt(sh / H + 1e-20));
        const float rsk = float(1.0 / std::sqrt(sk / H + 1e-20));
        const float ndot = float(dp) * rsh * rsk / std::sqrt(float(H));
        const float sg = std::copysign(std::sqrt(std::max(std::fabs(ndot), 1e-6f)), ndot);
        const float g = 1.f / (1.f + std::exp(-sg));
        for (uint32_t j = 0; j < H; ++j) h_eng_cpu[c * H + j] += g * ekv[hc * H + j];
    }
    float * d_ekv = dev_upload(ekv), * d_egate = dev_upload(egate);
    tqllm_cuda::ds41_engram_gate_add(d_h, d_ekv, d_egate, hc, H, 1e-20f, s);
    ck(cudaStreamSynchronize(s));
    check_near(dev_download(d_h, hc * H), h_eng_cpu, 1e-5f, "engram_gate_add");

    cudaFree(d_h); cudaFree(d_m); cudaFree(d_s); cudaFree(d_b); cudaFree(d_nw);
    cudaFree(d_pre); cudaFree(d_post); cudaFree(d_comb); cudaFree(d_x); cudaFree(d_hout);
    cudaFree(d_ekv); cudaFree(d_egate);
}

void test_attention_and_moe_kernels(cudaStream_t s) {
    // 1. Indexer score + candidate blocks + topk with zero ties
    const uint32_t clen = 6, ih = 4, ikd = 32, bs = 2, topk_blks = 2, itopk = 3;
    std::vector<float> iq(ih * ikd, 0.f), iw(ih, 0.25f), ik_cache(clen * ikd, 0.f);
    for (uint32_t d = 0; d < ikd; ++d) iq[d] = 0.5f;
    // t=0: dot > 0, t=1,2: 0 (tie!), t=3: -neg -> relu 0? use negative iw[1] to produce negative score on t=3
    iw[1] = -0.5f;
    for (uint32_t d = 0; d < ikd; ++d) {
        iq[1 * ikd + d] = 1.f;
        ik_cache[0 * ikd + d] = 1.f;    // iq0=+16, iq1=+32 -> wait: let's test direct values
    }
    // Cleaner orthogonal heads: head 0 on dims 0..7, head 1 on dims 8..15
    std::fill(iq.begin(), iq.end(), 0.f);
    std::fill(ik_cache.begin(), ik_cache.end(), 0.f);
    iq[0] = 1.f; iw[0] = 1.f;
    iq[ikd + 8] = 1.f; iw[1] = -2.f;
    ik_cache[0 * ikd + 0] = 3.f;   // score 3.0
    ik_cache[1 * ikd + 0] = 0.f;   // score 0.0
    ik_cache[2 * ikd + 0] = 0.f;   // score 0.0
    ik_cache[3 * ikd + 8] = 1.f;   // score -2.0
    ik_cache[4 * ikd + 0] = 1.f;   // score 1.0
    ik_cache[5 * ikd + 8] = 0.5f;  // score -1.0

    float * d_iq = dev_upload(iq), * d_iw = dev_upload(iw), * d_ikc = dev_upload(ik_cache);
    float * d_sc = nullptr;
    uint8_t * d_cm = nullptr;
    int32_t * d_out_idx = nullptr;
    void * d_scr = nullptr;
    const size_t scr_b = tqllm_cuda::ds41_select_scratch_bytes(clen);
    ck(cudaMalloc(&d_sc, clen * 4));
    ck(cudaMalloc(&d_cm, clen));
    ck(cudaMalloc(&d_out_idx, itopk * 4));
    ck(cudaMalloc(&d_scr, scr_b));

    tqllm_cuda::ds41_indexer_score(d_iq, d_iw, d_ikc, clen, ih, ikd, 1.0f, d_sc, s);
    ck(cudaStreamSynchronize(s));
    check_near(dev_download(d_sc, clen), {3.f, 0.f, 0.f, -2.f, 1.f, -1.f}, 1e-5f, "indexer_score");

    tqllm_cuda::ds41_select_topk(d_sc, clen, itopk, true, false, bs, topk_blks, d_cm, d_scr, scr_b, d_out_idx, s);
    ck(cudaStreamSynchronize(s));
    const auto cm = dev_download(d_cm, clen);
    // Block 0 max=3.0, Block 1 max=0.0, Block 2 (last) pinned=+inf -> keep Block 0 and Block 2 (drop Block 1)
    if (cm != std::vector<uint8_t>{1, 1, 0, 0, 1, 1}) {
        std::cerr << "FAIL cand_mask\n";
        ++failures;
    }
    const auto picked = dev_download(d_out_idx, itopk);
    // Scores [3, 0, 0, -2, 1, -1], top 3 with tie-break smaller index: [0, 1, 4]
    if (picked != std::vector<int32_t>{0, 1, 4}) {
        std::cerr << "FAIL topk_indices got " << picked[0] << " " << picked[1] << " " << picked[2] << "\n";
        ++failures;
    }

    // 2. Sparse attention + sink vs CPU
    const uint32_t heads = 4, kd = 32, win = 4, pos = 5;
    std::vector<float> q(heads * kd), wkv(win * kd), ckv(clen * kd), sinks = {-1.f, 0.f, 2.f, 5.f};
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.2f * std::sin(float(i));
    for (size_t i = 0; i < wkv.size(); ++i) wkv[i] = 0.1f * std::cos(float(i) * 0.3f);
    for (size_t i = 0; i < ckv.size(); ++i) ckv[i] = 0.15f * std::sin(float(i) * 0.5f);
    std::vector<float> o_cpu(heads * kd, 0.f);
    const std::vector<int32_t> idxs = {0, 1, 4};
    for (uint32_t h = 0; h < heads; ++h) {
        std::vector<const float *> rows = {&wkv[(2 % win) * kd], &wkv[(3 % win) * kd], &wkv[(4 % win) * kd],
                                           &wkv[(5 % win) * kd], &ckv[0 * kd], &ckv[1 * kd], &ckv[4 * kd]};
        float mx = sinks[h];
        std::vector<float> sc(rows.size());
        for (size_t m = 0; m < rows.size(); ++m) {
            float dp = 0.f;
            for (uint32_t d = 0; d < kd; ++d) dp += q[h * kd + d] * rows[m][d];
            sc[m] = dp / std::sqrt(float(kd));
            mx = std::max(mx, sc[m]);
        }
        float se = std::exp(sinks[h] - mx);
        for (size_t m = 0; m < rows.size(); ++m) {
            const float ew = std::exp(sc[m] - mx);
            se += ew;
            for (uint32_t d = 0; d < kd; ++d) o_cpu[h * kd + d] += ew * rows[m][d];
        }
        for (uint32_t d = 0; d < kd; ++d) o_cpu[h * kd + d] /= se;
    }
    float * d_q = dev_upload(q), * d_wkv = dev_upload(wkv), * d_ckv = dev_upload(ckv), * d_sk = dev_upload(sinks);
    float * d_o = nullptr;
    ck(cudaMalloc(&d_o, heads * kd * 4));
    tqllm_cuda::ds41_sparse_attn_sink(d_q, d_wkv, d_ckv, d_out_idx, d_sk, pos, win, kd, heads, itopk, d_o, s);
    ck(cudaStreamSynchronize(s));
    check_near(dev_download(d_o, heads * kd), o_cpu, 1e-5f, "sparse_attn_sink");

    // 3. sqrtsoftplus MoE router
    const std::vector<float> rlog = {-2.f, 0.f, 2.f, 4.f};
    const std::vector<float> rbias = {10.f, 0.f, 0.f, 0.f};
    int32_t c_ids[2] = {};
    float c_w[2] = {};
    tqllm::deepseek41_route_sqrtsoftplus(rlog.data(), rbias.data(), 4, 2, true, 1.5f, c_ids, c_w);
    float * d_rl = dev_upload(rlog), * d_rb = dev_upload(rbias), * d_rw = nullptr;
    int32_t * d_ri = nullptr;
    ck(cudaMalloc(&d_ri, 8));
    ck(cudaMalloc(&d_rw, 8));
    tqllm_cuda::ds41_route_sqrtsoftplus(d_rl, d_rb, 4, 2, true, 1.5f, d_ri, d_rw, s);
    ck(cudaStreamSynchronize(s));
    const auto g_ids = dev_download(d_ri, 2);
    if (g_ids[0] != c_ids[0] || g_ids[1] != c_ids[1]) {
        std::cerr << "FAIL route ids\n";
        ++failures;
    }
    check_near(dev_download(d_rw, 2), {c_w[0], c_w[1]}, 1e-5f, "route_sqrtsoftplus");

    cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_ikc); cudaFree(d_sc); cudaFree(d_cm);
    cudaFree(d_out_idx); cudaFree(d_scr); cudaFree(d_q); cudaFree(d_wkv); cudaFree(d_ckv);
    cudaFree(d_sk); cudaFree(d_o); cudaFree(d_rl); cudaFree(d_rb); cudaFree(d_ri); cudaFree(d_rw);

    // 4. Batched Tensor Core sparse attention (heads=32, kd=512, pos0=3, n=4, win=4, ratio=2) vs CPU FP32
    {
        const uint32_t bheads = 32, bkd = 512, bwin = 4, bpos0 = 3, bn = 4, bratio = 2, btopk = 2;
        std::vector<float> bq(bn * bheads * bkd), bw(bwin * bkd), bchk(bn * bkd), bc((bpos0 + bn) * bkd), bsk(bheads);
        for (size_t i = 0; i < bq.size(); ++i) bq[i] = 0.08f * std::sin(float(i) * 0.17f);
        for (size_t i = 0; i < bw.size(); ++i) bw[i] = 0.09f * std::cos(float(i) * 0.23f);
        for (size_t i = 0; i < bchk.size(); ++i) bchk[i] = 0.07f * std::sin(float(i) * 0.31f);
        for (size_t i = 0; i < bc.size(); ++i) bc[i] = 0.06f * std::cos(float(i) * 0.11f);
        for (uint32_t h = 0; h < bheads; ++h) bsk[h] = -0.5f + 0.05f * float(h);
        std::vector<float> bo_cpu(bn * bheads * bkd, 0.f);
        for (uint32_t t = 0; t < bn; ++t) {
            const uint32_t p = bpos0 + t, nw = std::min(p + 1, bwin), ws = p + 1 - nw;
            const uint32_t nc = std::min(btopk, (p + 1) / bratio);
            for (uint32_t h = 0; h < bheads; ++h) {
                std::vector<const float *> rows;
                for (uint32_t m = 0; m < nw; ++m) {
                    const uint32_t w = ws + m;
                    rows.push_back(w >= bpos0 ? &bchk[(w - bpos0) * bkd] : &bw[(w % bwin) * bkd]);
                }
                for (uint32_t j = 0; j < nc; ++j) rows.push_back(&bc[j * bkd]);
                float mx = bsk[h];
                std::vector<float> sc(rows.size());
                for (size_t m = 0; m < rows.size(); ++m) {
                    float dp = 0.f;
                    for (uint32_t d = 0; d < bkd; ++d) dp += bq[(t * bheads + h) * bkd + d] * rows[m][d];
                    sc[m] = dp / std::sqrt(float(bkd));
                    mx = std::max(mx, sc[m]);
                }
                float se = std::exp(bsk[h] - mx);
                for (size_t m = 0; m < rows.size(); ++m) {
                    const float ew = std::exp(sc[m] - mx);
                    se += ew;
                    for (uint32_t d = 0; d < bkd; ++d) bo_cpu[(t * bheads + h) * bkd + d] += ew * rows[m][d];
                }
                for (uint32_t d = 0; d < bkd; ++d) bo_cpu[(t * bheads + h) * bkd + d] /= se;
            }
        }
        float * dbq = dev_upload(bq), * dbw = dev_upload(bw), * dbchk = dev_upload(bchk), * dbc = dev_upload(bc),
              * dbsk = dev_upload(bsk), * dbo = nullptr;
        ck(cudaMalloc(&dbo, bo_cpu.size() * sizeof(float)));
        tqllm_cuda::ds41_sparse_attn_sink_batch(dbq, dbw, dbchk, dbc, nullptr, btopk, dbsk, bpos0, bn, bwin, bkd,
                                                bheads, bratio, dbo, s);
        ck(cudaStreamSynchronize(s));
        check_near(dev_download(dbo, bo_cpu.size()), bo_cpu, 1e-2f, "sparse_attn_tc_512");
        cudaFree(dbq); cudaFree(dbw); cudaFree(dbchk); cudaFree(dbc); cudaFree(dbsk); cudaFree(dbo);
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "deepseek41_kernels: no CUDA device, skipping\n";
        return 77;
    }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s));
    test_mhc_and_engram(s);
    test_attention_and_moe_kernels(s);
    cudaStreamDestroy(s);
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "deepseek41_kernels: ok\n";
    return 0;
}
