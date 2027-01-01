#pragma once
// Regression tests for wave32 BF16 WMMA DSA attention & Lightning Indexer prefill optimizations in nemochonk_attn_hip.hip.
#include "device_caps.hpp"
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace nemochonk_hip_tests {

inline void run_dsa_wmma_opt_tests() {
    using namespace tqllm::nemochonk_cuda;
    using nemochonk_cuda_test::DevBuf;
    using nemochonk_cuda_test::Rng;
    using nemochonk_cuda_test::max_diff;
    using nemochonk_cuda_test::round_bf16;

    Rng rng{0x91a7c3u};

    const __nv_bfloat16 kBf16Nan = __ushort_as_bfloat16(0x7fc0u);
    auto to_bf16 = [](const std::vector<float> & src) {
        std::vector<__nv_bfloat16> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16_rn(src[i]);
        return dst;
    };
    auto poison = [](DevBuf<float> & b) {
        CHECK(cudaMemset(b.p, 0xFF, b.n * sizeof(float)) == cudaSuccess);
    };

    constexpr int hd = 256, top_k = 73, pos = 68;
    const float scale = 1.0f / std::sqrt(float(hd));
    const int sm = std::max(1, tqllm::device_caps().sm_count);

    // 1. kHeads=32 path (n_big > 2*sm_count) vs kHeads=16 path (n_small <= 2*sm_count) parity, sparse/dense,
    //    d_pos bit-exactness, all-masked -1 token, OOB positive topk_id, multi-tile NaN isolation, and
    //    branchless row-0 NaN non-leakage on kHeads=32.
    {
        const int n_big = std::max(12, 2 * sm + 3);
        const int n_small = std::min(11, 2 * sm);
        const int cur_seq = pos + n_big;
        const auto k_all = rng.vec(size_t(cur_seq) * hd, 0.3f);
        const auto v_all = rng.vec(size_t(cur_seq) * hd, 0.3f);
        const auto q_big = rng.vec(size_t(n_big) * 32u * hd, 0.3f);
        std::vector<int> tk_big(size_t(n_big) * top_k, -1);
        for (int t = 0; t < n_big; ++t) {
            const int vlen = pos + t + 1;
            if (vlen <= top_k) continue;
            for (int i = 0; i < top_k; ++i) {
                const bool mask = (t == n_big - 1) || ((t & 1) && (i == 0 || i == 16 || i == top_k - 1));
                // t == 6 has vlen = 75 > top_k (73), exercising upper-bound masking on both kHeads=32 and kHeads=16.
                tk_big[size_t(t) * top_k + size_t(i)] = (t == 6 && i == 3) ? (vlen + 5)
                                                      : (mask ? -1 : ((i * 5 + t) % vlen));
            }
        }
        const auto k_bf = to_bf16(k_all), v_bf = to_bf16(v_all);
        DevBuf<__nv_bfloat16> d_kc{k_bf.size()}, d_vc{v_bf.size()};
        DevBuf<float> d_q{q_big.size()}, d_os_big{q_big.size()}, d_od_big{q_big.size()}, d_od_dp{q_big.size()};
        DevBuf<float> d_os_sm{size_t(n_small) * 32u * hd}, d_od_sm{size_t(n_small) * 32u * hd};
        DevBuf<int> d_tk{tk_big.size()}, d_pos_dev{1u};
        d_kc.upload(k_bf);
        d_vc.upload(v_bf);
        d_q.upload(q_big);
        d_tk.upload(tk_big);
        d_pos_dev.upload(std::vector<int>{pos});
        poison(d_os_big); poison(d_od_big); poison(d_od_dp);
        poison(d_os_sm);  poison(d_od_sm);

        dsa_mqa_16x256_tc(true,  d_q.p, d_kc.p, d_vc.p, d_tk.p,  d_os_big.p, 32, pos, n_big,   top_k, scale, nullptr, nullptr);
        dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p, nullptr, d_od_big.p, 32, pos, n_big,   0,     scale, nullptr, nullptr);
        dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p, nullptr, d_od_dp.p,  32, 0,   n_big,   0,     scale, nullptr, d_pos_dev.p);
        dsa_mqa_16x256_tc(true,  d_q.p, d_kc.p, d_vc.p, d_tk.p,  d_os_sm.p,  32, pos, n_small, top_k, scale, nullptr, nullptr);
        dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p, nullptr, d_od_sm.p,  32, pos, n_small, 0,     scale, nullptr, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_os_big = d_os_big.download(q_big.size());
        const auto got_od_big = d_od_big.download(q_big.size());
        const auto got_od_dp  = d_od_dp.download(q_big.size());
        const auto got_os_sm  = d_os_sm.download(d_os_sm.n);
        const auto got_od_sm  = d_od_sm.download(d_od_sm.n);
        CHECK(std::memcmp(got_od_big.data(), got_od_dp.data(), q_big.size() * sizeof(float)) == 0);
        for (size_t i = size_t(n_big - 1) * 32u * hd; i < q_big.size(); ++i) CHECK(got_os_big[i] == 0.0f);
        CHECK(max_diff(std::vector<float>(got_os_big.begin(), got_os_big.begin() + got_os_sm.size()), got_os_sm) < 1e-4);
        CHECK(max_diff(std::vector<float>(got_od_big.begin(), got_od_big.begin() + got_od_sm.size()), got_od_sm) < 1e-4);

        // Multi-tile NaN head isolation on kHeads=32
        auto q_nan32 = q_big;
        q_nan32[size_t(3 * hd + 11)] = std::numeric_limits<float>::quiet_NaN();
        d_q.upload(q_nan32);
        poison(d_od_big);
        dsa_mqa_16x256_tc(false, d_q.p, d_kc.p, d_vc.p, nullptr, d_od_big.p, 32, pos, n_big, 0, scale, nullptr, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_n32 = d_od_big.download(size_t(32u * hd));
        for (int d = 0; d < hd; ++d) {
            CHECK(std::isnan(got_n32[size_t(3 * hd + d)]));
            CHECK(std::isfinite(got_n32[size_t(2 * hd + d)]) && std::isfinite(got_n32[size_t(19 * hd + d)]));
        }

        // Branchless row-0 NaN non-leakage + independent OOB positive topk_id rejection on kHeads=32
        auto k_nan0 = k_bf, v_nan0 = v_bf;
        std::fill_n(k_nan0.data(), hd, kBf16Nan);
        std::fill_n(v_nan0.data(), hd, kBf16Nan);
        d_kc.upload(k_nan0);
        d_vc.upload(v_nan0);
        d_q.upload(q_big);
        std::vector<int> tk_m32(size_t(n_big) * top_k, -1);
        tk_m32[3] = top_k + 1;  // == valid_len for token 0 (pos=top_k -> valid_len=top_k+1); must be masked out
        tk_m32[17] = 1;         // token 0 selects only key 1; all other slots and all other tokens are masked -1
        d_tk.upload(tk_m32);
        poison(d_os_big);
        dsa_mqa_16x256_tc(true, d_q.p, d_kc.p, d_vc.p, d_tk.p, d_os_big.p, 32, top_k, n_big, top_k, scale, nullptr, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_m32 = d_os_big.download(size_t(2u * 32u * hd));
        for (int h = 0; h < 32; ++h) {
            for (int d = 0; d < hd; ++d) {
                CHECK(std::isfinite(got_m32[size_t(h * hd + d)]) &&
                      std::abs(got_m32[size_t(h * hd + d)] - round_bf16(v_all[size_t(hd + d)])) < 1e-3f);
                CHECK(got_m32[size_t((32 + h) * hd + d)] == 0.0f);
            }
        }
    }

    // 2. kHeads=16 K-half boundaries (n_sel in {1,15,16,17,32,33}) + wk=1 v_cache NaN merge + row-0 NaN non-leakage.
    {
        constexpr int bseq = 40;
        const auto bk = rng.vec(size_t(bseq) * hd, 0.3f), bv = rng.vec(size_t(bseq) * hd, 0.3f);
        const auto bq = rng.vec(size_t(16u * hd), 0.3f);
        const auto bk_bf = to_bf16(bk), bv_bf = to_bf16(bv);
        DevBuf<__nv_bfloat16> db_k{bk_bf.size()}, db_v{bv_bf.size()};
        DevBuf<float> db_q{bq.size()}, db_o{bq.size()};
        db_k.upload(bk_bf);
        db_v.upload(bv_bf);
        db_q.upload(bq);
        for (int n_sel : {1, 15, 16, 17, 32, 33}) {
            poison(db_o);
            dsa_mqa_16x256_tc(false, db_q.p, db_k.p, db_v.p, nullptr, db_o.p, 16, n_sel - 1, 1, 0, scale, nullptr, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> ref(size_t(16u * hd), 0.0f);
            for (int h = 0; h < 16; ++h) {
                std::vector<float> sc(size_t(n_sel), 0.0f);
                float mx = -INFINITY;
                for (int j = 0; j < n_sel; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d)
                        dot += round_bf16(bq[size_t(h * hd + d)] * scale) * round_bf16(bk[size_t(j * hd + d)]);
                    sc[size_t(j)] = dot;
                    mx = std::max(mx, dot);
                }
                float sum = 0.0f;
                for (int j = 0; j < n_sel; ++j) {
                    const float p = std::exp(sc[size_t(j)] - mx);
                    sum += p;
                    const float pb = round_bf16(p);
                    for (int d = 0; d < hd; ++d) ref[size_t(h * hd + d)] += pb * round_bf16(bv[size_t(j * hd + d)]);
                }
                for (int d = 0; d < hd; ++d) ref[size_t(h * hd + d)] /= sum;
            }
            CHECK(max_diff(ref, db_o.download(bq.size())) < 1e-3);
        }
        // wk=1 v_cache[16] NaN must propagate across epilogue merge when n_sel=17.
        auto bv_nan16 = bv_bf;
        bv_nan16[size_t(16 * hd + 5)] = kBf16Nan;
        db_v.upload(bv_nan16);
        dsa_mqa_16x256_tc(false, db_q.p, db_k.p, db_v.p, nullptr, db_o.p, 16, 16, 1, 0, scale, nullptr, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_v16 = db_o.download(bq.size());
        for (int h = 0; h < 16; ++h) CHECK(std::isnan(got_v16[size_t(h * hd + 5)]) && std::isfinite(got_v16[size_t(h * hd + 4)]));

        // Branchless row-0 NaN non-leakage on masked -1 slots (all-masked -1 + single valid key in wk=1 half).
        auto bk_nan0 = bk_bf, bv_nan0 = bv_bf;
        std::fill_n(bk_nan0.data(), hd, kBf16Nan);
        std::fill_n(bv_nan0.data(), hd, kBf16Nan);
        db_k.upload(bk_nan0);
        db_v.upload(bv_nan0);
        DevBuf<int> db_tk{35u};
        db_tk.upload(std::vector<int>(35u, -1));
        poison(db_o);
        dsa_mqa_16x256_tc(true, db_q.p, db_k.p, db_v.p, db_tk.p, db_o.p, 16, 39, 1, 35, scale, nullptr, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        for (float v : db_o.download(bq.size())) CHECK(v == 0.0f);
        std::vector<int> tk_one(35u, -1);
        tk_one[17] = 1;
        db_tk.upload(tk_one);
        poison(db_o);
        dsa_mqa_16x256_tc(true, db_q.p, db_k.p, db_v.p, db_tk.p, db_o.p, 16, 39, 1, 35, scale, nullptr, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_one = db_o.download(bq.size());
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < hd; ++d)
                CHECK(std::isfinite(got_one[size_t(h * hd + d)]) &&
                      std::abs(got_one[size_t(h * hd + d)] - round_bf16(bv[size_t(hd + d)])) < 1e-3f);
    }

    // 3. Pipelined dsa_indexer_scores_tc128 (> 8*sm_count*64 keys, active causal tail jn=2 + 1 masked key,
    //    iw[0] NaN non-leakage into tok 1 / padded rows).
    {
        constexpr int idx_d = 128;
        constexpr float kNegInf = -3.402823466e+38f;
        const int seq_p = 8 * sm * 64 + 67;
        const auto ik_p = rng.vec(size_t(seq_p) * idx_d, 0.25f);
        const auto ik_bf = to_bf16(ik_p);
        DevBuf<__nv_bfloat16> d_ikp{ik_bf.size()};
        d_ikp.upload(ik_bf);
        for (int idx_h : {4, 8}) {
            const float ws = 1.0f / std::sqrt(float(idx_h * idx_d));
            const auto iq_p = rng.vec(size_t(2 * idx_h * idx_d), 0.25f);
            auto iw_p = rng.vec(size_t(2 * idx_h), 0.5f);
            iw_p[0] = std::numeric_limits<float>::quiet_NaN();
            DevBuf<float> d_iqp{iq_p.size()}, d_iwp{iw_p.size()}, d_scp{size_t(2) * size_t(seq_p)};
            d_iqp.upload(iq_p);
            d_iwp.upload(iw_p);
            poison(d_scp);
            dsa_indexer_scores_tc128(d_iqp.p, d_iwp.p, d_ikp.p, d_scp.p, idx_h, seq_p - 3, 2, seq_p, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got = d_scp.download(d_scp.n);
            const float * row1 = got.data() + size_t(seq_p);
            CHECK(row1[seq_p - 1] == kNegInf);
            double md = 0.0;
            for (int j : {0, 63, 64, 8 * sm * 64 - 1, 8 * sm * 64, seq_p - 3, seq_p - 2}) {
                CHECK(std::isfinite(row1[j]));
                float tot = 0.0f;
                for (int h = 0; h < idx_h; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < idx_d; ++d)
                        dot += round_bf16(iq_p[size_t((idx_h + h) * idx_d + d)]) * round_bf16(ik_p[size_t(j) * idx_d + d]);
                    if (dot > 0.0f) tot += dot * (iw_p[size_t(idx_h + h)] * ws);
                }
                md = std::max(md, std::abs(double(row1[j]) - double(tot)));
            }
            CHECK(md < 1e-5);
        }
    }

    std::printf("nemochonk-hip: DSA WMMA opt (kHeads=16/32 crossover, K-half, row-0 NaN, pipelined idx128) OK\n");
}

}  // namespace nemochonk_hip_tests
