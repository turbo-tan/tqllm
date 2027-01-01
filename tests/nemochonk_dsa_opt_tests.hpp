#pragma once
// Shared CUDA + HIP regression tests for NemoChonk DSA kernels (src/models/mistral/nemochonk/nemochonk_attn.cu).
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_kernels.cuh"
#include "device_caps.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace nemochonk_cuda_test {

inline void run_nemochonk_dsa_opt_tests(const char * tag) {
    using namespace tqllm::nemochonk_cuda;
    constexpr float kNegInf = -3.402823466e+38f;
    Rng rng{0xD5A0B7C3E1F20987ull};

    auto poison_f32 = [](float * p, size_t count) {
        CHECK(cudaMemset(p, 0xFF, count * sizeof(float)) == cudaSuccess);
    };
    auto to_bf16_vec = [](const std::vector<float> & v, std::vector<float> * rounded = nullptr) {
        std::vector<__nv_bfloat16> out(v.size());
        if (rounded) rounded->resize(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            out[i] = __float2bfloat16_rn(v[i]);
            if (rounded) (*rounded)[i] = __bfloat162float(out[i]);
        }
        return out;
    };
    auto eval_mqa_ref = [](const std::vector<float> & q, const std::vector<float> & k_bf,
                           const std::vector<float> & v_bf, const int * ids,
                           int n_tok, int n_head, int hd, int pos, int top_k, float scale) {
        std::vector<float> out(size_t(n_tok) * size_t(n_head) * size_t(hd), 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            const int vlen = pos + t + 1;
            const bool use_sp = (ids != nullptr) && (vlen > top_k);
            const int cnt = use_sp ? top_k : vlen;
            for (int h = 0; h < n_head; ++h) {
                const float * qh = q.data() + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(hd);
                double mx = -std::numeric_limits<double>::infinity();
                std::vector<double> sc(size_t(cnt), -std::numeric_limits<double>::infinity());
                for (int i = 0; i < cnt; ++i) {
                    const int j = use_sp ? ids[size_t(t * top_k + i)] : i;
                    if (j < 0) continue;
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += double(qh[d] * scale) * double(k_bf[size_t(j) * size_t(hd) + size_t(d)]);
                    sc[size_t(i)] = dot;
                    mx = std::max(mx, dot);
                }
                double sum = 0.0;
                for (int i = 0; i < cnt; ++i) {
                    if ((use_sp ? ids[size_t(t * top_k + i)] : i) < 0) continue;
                    sc[size_t(i)] = std::exp(sc[size_t(i)] - mx);
                    sum += sc[size_t(i)];
                }
                float * dst = out.data() + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(hd);
                if (sum > 0.0) {
                    for (int d = 0; d < hd; ++d) {
                        double acc = 0.0;
                        for (int i = 0; i < cnt; ++i) {
                            const int j = use_sp ? ids[size_t(t * top_k + i)] : i;
                            if (j >= 0) acc += (sc[size_t(i)] / sum) * double(v_bf[size_t(j) * size_t(hd) + size_t(d)]);
                        }
                        dst[d] = float(acc);
                    }
                }
            }
        }
        return out;
    };

    // 1. Indexer: bit-exact n=1 (n1_k) vs n=2..8 (n2_k, n34_k, 128_k) & n=9 (d_pos, blockIdx.y>0),
    //    persistent multi-step (> 8*sm*128 keys, host-uploaded BF16 to stay portable on >=128-SM GPUs),
    //    negative pos (including multi-step tail fill), NaN/+Inf parity, and aligned vs misaligned parity.
    {
        constexpr int idx_d = 128, hist = 317, stride = 403, top_k = 16, long_seq = 32768;
        std::vector<float> ik_bf;
        const auto ik_h = to_bf16_vec(rng.vec(size_t(hist) * idx_d, 0.35f), &ik_bf);
        DevBuf<__nv_bfloat16> d_ikc{ik_h.size()};
        d_ikc.upload(ik_h);

        const int sm = std::max(1, tqllm::device_caps().sm_count);
        const int p_hist = std::max(long_seq, 8 * sm * 128) + 195;
        const int p_stride = p_hist + 173;
        const auto p_ik_h = to_bf16_vec(rng.vec(size_t(p_hist) * idx_d, 0.3f));
        DevBuf<__nv_bfloat16> dp_ikc{p_ik_h.size()};
        dp_ikc.upload(p_ik_h);
        DevBuf<float> d_sc1{size_t(p_stride)};
        DevBuf<int> d_tk1{size_t(top_k)};

        auto check_indexer_row = [&](const float * row, const float * iq_t, const float * iw_t,
                                     const float * ik_ref, int idx_h, int vlen, int row_stride, float w_scale) {
            double max_err = 0.0;
            for (int j = 0; j < row_stride; ++j) {
                if (j >= vlen) {
                    CHECK(row[j] == kNegInf);
                    continue;
                }
                CHECK(std::isfinite(row[j]));
                double tot = 0.0;
                for (int h = 0; h < idx_h; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < idx_d; ++d) dot += double(iq_t[h * idx_d + d]) * double(ik_ref[size_t(j) * idx_d + d]);
                    if (dot > 0.0) tot += dot * double(iw_t[h] * w_scale);
                }
                max_err = std::max(max_err, std::fabs(double(row[j]) - tot));
            }
            CHECK(max_err < 1e-5);
        };

        auto check_solo_bit_exact = [&](const float * d_iq, const float * d_iw, const __nv_bfloat16 * d_k,
                                        const std::vector<float> & got_sc, const std::vector<int> & got_tk,
                                        int idx_h, int pos, int t, int row_stride, bool require_finite) {
            poison_f32(d_sc1.p, size_t(row_stride));
            dsa_indexer_topk(d_iq + size_t(t) * size_t(idx_h) * idx_d, d_iw + size_t(t) * size_t(idx_h),
                             d_k, d_sc1.p, d_tk1.p, idx_h, idx_d, pos + t, 1, top_k,
                             nullptr, nullptr, nullptr, row_stride);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto solo_sc = d_sc1.download(size_t(row_stride));
            const auto solo_tk = d_tk1.download(size_t(top_k));
            const float * row = got_sc.data() + size_t(t) * size_t(row_stride);
            CHECK(std::memcmp(row, solo_sc.data(), size_t(row_stride) * sizeof(float)) == 0);
            CHECK(std::memcmp(got_tk.data() + size_t(t) * top_k, solo_tk.data(), size_t(top_k) * sizeof(int)) == 0);
            for (int j = 0; j < row_stride; ++j) {
                if (j > pos + t) CHECK(row[j] == kNegInf);
                else if (require_finite) CHECK(std::isfinite(row[j]));
            }
        };

        for (int idx_h : {4, 8}) {
            const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));

            // 1a. All n in {2..9} with tight ik_cache (hist=317) and padded seq_stride=403.
            for (int n = 2; n <= 9; ++n) {
                const int pos = hist - n;
                const auto iq = rng.vec(size_t(n) * size_t(idx_h) * idx_d, 0.35f);
                const auto iw = rng.vec(size_t(n) * size_t(idx_h), 0.6f);
                DevBuf<float> d_iq{iq.size()}, d_iw{iw.size()}, d_sc{size_t(n) * stride};
                DevBuf<int> d_tk{size_t(n) * top_k}, d_pos_dev{1u};
                d_iq.upload(iq); d_iw.upload(iw); d_pos_dev.upload(std::vector<int>{pos});
                poison_f32(d_sc.p, size_t(n) * stride);
                const int * dp = (n > 8 || n == 2 || n == 3) ? d_pos_dev.p : nullptr;  // n=2/3/9 also exercise d_pos
                dsa_indexer_topk(d_iq.p, d_iw.p, d_ikc.p, d_sc.p, d_tk.p, idx_h, idx_d, dp ? 0 : pos, n, top_k,
                                 nullptr, nullptr, dp, stride);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto got_sc = d_sc.download(size_t(n) * stride);
                const auto got_tk = d_tk.download(size_t(n) * top_k);
                for (int t = 0; t < n; ++t) {
                    check_solo_bit_exact(d_iq.p, d_iw.p, d_ikc.p, got_sc, got_tk, idx_h, pos, t, stride, true);
                    check_indexer_row(got_sc.data() + size_t(t) * stride,
                                      iq.data() + size_t(t) * size_t(idx_h) * idx_d,
                                      iw.data() + size_t(t) * size_t(idx_h),
                                      ik_bf.data(), idx_h, pos + t + 1, stride, w_scale);
                }
            }

            // 1b. Persistent multi-step (>= 32768 and > 8*sm*128 keys) bit-exact n in {2..5} vs n=1 + trailing kNegInf.
            //     Exercises multi-tile persistence in n2_k (n=2), n34_k (n=3 and n=4 at seq>=32768), and 128_k (n=5).
            constexpr int p_max_n = 5;
            const auto p_iq = rng.vec(size_t(p_max_n) * size_t(idx_h) * idx_d, 0.3f);
            const auto p_iw = rng.vec(size_t(p_max_n) * size_t(idx_h), 0.5f);
            DevBuf<float> dp_iq{p_iq.size()}, dp_iw{p_iw.size()}, dp_sc{size_t(p_max_n) * size_t(p_stride)};
            DevBuf<int> dp_tk{size_t(p_max_n) * top_k};
            dp_iq.upload(p_iq); dp_iw.upload(p_iw);
            for (int p_n = 2; p_n <= p_max_n; ++p_n) {
                const int p_pos = p_hist - p_n;
                poison_f32(dp_sc.p, size_t(p_n) * size_t(p_stride));
                dsa_indexer_topk(dp_iq.p, dp_iw.p, dp_ikc.p, dp_sc.p, dp_tk.p, idx_h, idx_d, p_pos, p_n, top_k,
                                 nullptr, nullptr, nullptr, p_stride);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto p_sc = dp_sc.download(size_t(p_n) * size_t(p_stride));
                const auto p_tk = dp_tk.download(size_t(p_n) * top_k);
                for (int t : {0, p_n - 1}) {
                    check_solo_bit_exact(dp_iq.p, dp_iw.p, dp_ikc.p, p_sc, p_tk, idx_h, p_pos, t, p_stride, true);
                }
            }

            // 1c. Negative pos (active_keys == 0 -> pure kNegInf tail fill, including multi-step wrap at p_stride)
            //     across n1_k, n2_k, n34_k (n=3 & n=4 long), and 128_k.
            for (int neg_n = 1; neg_n <= p_max_n; ++neg_n) {
                const int neg_stride = (neg_n >= 2) ? p_stride : 263;
                poison_f32(dp_sc.p, size_t(neg_n) * size_t(neg_stride));
                dsa_indexer_topk(dp_iq.p, dp_iw.p, dp_ikc.p, dp_sc.p, dp_tk.p, idx_h, idx_d, -20, neg_n, 4,
                                 nullptr, nullptr, nullptr, neg_stride);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                for (float v : dp_sc.download(size_t(neg_n) * size_t(neg_stride))) CHECK(v == kNegInf);
            }

            // 1d. Non-finite iq/iw parity (NaN dot skips ReLU; NaN/+Inf iw propagates on positive dot) n=2,3,5 vs n=1.
            for (int nf_n : {2, 3, 5}) {
                constexpr int nf_seq = 64;
                const int nf_pos = nf_seq - nf_n;
                auto nf_iq = rng.vec(size_t(nf_n) * size_t(idx_h) * idx_d, 0.3f);
                auto nf_iw = rng.vec(size_t(nf_n) * size_t(idx_h), 0.5f);
                nf_iq[0] = std::numeric_limits<float>::quiet_NaN();
                nf_iw[1] = std::numeric_limits<float>::infinity();
                nf_iw[size_t(idx_h)] = std::numeric_limits<float>::quiet_NaN();
                DevBuf<float> dnf_iq{nf_iq.size()}, dnf_iw{nf_iw.size()}, dnf_sc{size_t(nf_n) * nf_seq};
                DevBuf<int> dnf_tk{size_t(nf_n) * top_k};
                dnf_iq.upload(nf_iq); dnf_iw.upload(nf_iw);
                poison_f32(dnf_sc.p, size_t(nf_n) * nf_seq);
                dsa_indexer_topk(dnf_iq.p, dnf_iw.p, d_ikc.p, dnf_sc.p, dnf_tk.p, idx_h, idx_d, nf_pos, nf_n, top_k, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto nf_sc = dnf_sc.download(size_t(nf_n) * nf_seq);
                const auto nf_tk = dnf_tk.download(size_t(nf_n) * top_k);
                for (int t = 0; t < nf_n; ++t) {
                    check_solo_bit_exact(dnf_iq.p, dnf_iw.p, d_ikc.p, nf_sc, nf_tk, idx_h, nf_pos, t, nf_seq, false);
                }
            }

            // 1e. Aligned vs misaligned (iq+1, ik_cache+1) bit-exact parity including catastrophic-cancellation probe.
            {
                constexpr int m_n = 3, m_seq = 73, m_pos = m_seq - m_n;
                std::vector<float> m_iq(size_t(m_n) * size_t(idx_h) * idx_d, 0.0f);
                std::vector<float> m_iw(size_t(m_n) * size_t(idx_h), 0.0f);
                // Token 0: cancellation probe q=(1, 2^-24, -1) at coords (0,4,8); tokens 1..2: random FP32.
                m_iq[0] = 1.0f; m_iq[4] = std::ldexp(1.0f, -24); m_iq[8] = -1.0f;
                m_iw[0] = 32.0f;
                for (int t = 1; t < m_n; ++t) {
                    const auto qt = rng.vec(size_t(idx_h) * idx_d, 0.35f);
                    const auto wt = rng.vec(size_t(idx_h), 0.6f);
                    std::copy(qt.begin(), qt.end(), m_iq.begin() + ptrdiff_t(size_t(t) * size_t(idx_h) * idx_d));
                    std::copy(wt.begin(), wt.end(), m_iw.begin() + ptrdiff_t(size_t(t) * size_t(idx_h)));
                }
                std::vector<float> m_ik_f(size_t(m_seq) * idx_d, 0.0f);
                m_ik_f[0] = 1.0f; m_ik_f[4] = 1.0f; m_ik_f[8] = 1.0f;           // key 0: sequential dot == 0
                m_ik_f[size_t(idx_d) + 4] = 0.5f;                               // key 1: dot == 2^-25 > key 0
                for (size_t i = 2u * idx_d; i < m_ik_f.size(); ++i) m_ik_f[i] = ik_bf[i];
                std::vector<float> m_ik_bf;
                const auto m_ik_h = to_bf16_vec(m_ik_f, &m_ik_bf);

                std::vector<float> iq_shift(m_iq.size() + 1u, 0.0f);
                std::copy(m_iq.begin(), m_iq.end(), iq_shift.begin() + 1);
                std::vector<__nv_bfloat16> ik_shift(m_ik_h.size() + 1u, __float2bfloat16_rn(0.0f));
                std::copy(m_ik_h.begin(), m_ik_h.end(), ik_shift.begin() + 1);

                DevBuf<float> dm_iq_al{m_iq.size()}, dm_iq_un{iq_shift.size()}, dm_iw{m_iw.size()};
                DevBuf<float> dm_sc_al{size_t(m_n) * m_seq}, dm_sc_un{size_t(m_n) * m_seq};
                DevBuf<__nv_bfloat16> dm_ik_al{m_ik_h.size()}, dm_ik_un{ik_shift.size()};
                DevBuf<int> dm_tk_al{size_t(m_n) * top_k}, dm_tk_un{size_t(m_n) * top_k};
                dm_iq_al.upload(m_iq); dm_iq_un.upload(iq_shift); dm_iw.upload(m_iw);
                dm_ik_al.upload(m_ik_h); dm_ik_un.upload(ik_shift);

                poison_f32(dm_sc_al.p, size_t(m_n) * m_seq);
                dsa_indexer_topk(dm_iq_al.p, dm_iw.p, dm_ik_al.p, dm_sc_al.p, dm_tk_al.p, idx_h, idx_d, m_pos, m_n, top_k, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto al_sc = dm_sc_al.download(size_t(m_n) * m_seq);
                const auto al_tk = dm_tk_al.download(size_t(m_n) * top_k);

                for (int mode = 0; mode < 2; ++mode) {
                    const float * iq_p = (mode == 0) ? (dm_iq_un.p + 1) : dm_iq_al.p;
                    const __nv_bfloat16 * ik_p = (mode == 1) ? (dm_ik_un.p + 1) : dm_ik_al.p;
                    poison_f32(dm_sc_un.p, size_t(m_n) * m_seq);
                    dsa_indexer_topk(iq_p, dm_iw.p, ik_p, dm_sc_un.p, dm_tk_un.p, idx_h, idx_d, m_pos, m_n, top_k, nullptr);
                    CHECK(cudaDeviceSynchronize() == cudaSuccess);
                    const auto un_sc = dm_sc_un.download(size_t(m_n) * m_seq);
                    const auto un_tk = dm_tk_un.download(size_t(m_n) * top_k);
                    CHECK(std::memcmp(al_sc.data(), un_sc.data(), al_sc.size() * sizeof(float)) == 0);
                    CHECK(std::memcmp(al_tk.data(), un_tk.data(), al_tk.size() * sizeof(int)) == 0);
                    for (int t = 0; t < m_n; ++t) {
                        check_solo_bit_exact(iq_p, dm_iw.p, ik_p, un_sc, un_tk, idx_h, m_pos, t, m_seq, true);
                        check_indexer_row(un_sc.data() + size_t(t) * m_seq,
                                          m_iq.data() + size_t(t) * size_t(idx_h) * idx_d,
                                          m_iw.data() + size_t(t) * size_t(idx_h),
                                          m_ik_bf.data(), idx_h, m_pos + t + 1, m_seq, w_scale);
                    }
                }
            }
        }
    }

    // 2. dsa_mqa_16x256_k 8-key tile online softmax: Split-K multi-tile (top_k=384 -> 24 keys = 3 tiles/split
    //    with all-masked middle 8-key tile, partial-masked tiles, all-masked row), paired-head NaN isolation,
    //    finite-tile-0 -> NaN/+Inf tile-1 transition, and all-(-INFINITY) score guard (Split-K & non-Split-K).
    {
        constexpr int hd = 256, seq = 416, top_k = 384, n_tok = 3;
        const float scale = 1.0f / std::sqrt(float(hd));
        std::vector<float> k_bf, v_bf;
        const auto k_h = to_bf16_vec(rng.vec(size_t(seq) * hd, 0.35f), &k_bf);
        const auto v_h = to_bf16_vec(rng.vec(size_t(seq) * hd, 0.35f), &v_bf);
        DevBuf<__nv_bfloat16> d_kc{k_h.size()}, d_vc{v_h.size()};
        d_kc.upload(k_h); d_vc.upload(v_h);

        // Token 0: in every 24-key split, middle 8-key tile [8..15] is ALL -1; partial -1 in [0..7] and [16..23].
        // Token 1: ALL 384 slots masked -1 -> exact 0.0f output.
        // Token 2: 4 valid slots in tile 0, 1 valid slot in tile 1, all -1 in tile 2 of every 24-key split.
        std::vector<int> ids(size_t(n_tok) * top_k, -1);
        for (int i = 0; i < top_k; ++i) {
            const int loc = i % 24;
            if ((loc < 8 && loc != 2 && loc != 5) || (loc >= 16 && loc != 19)) ids[size_t(i)] = i;
            if (loc < 4 || loc == 11) ids[size_t(2 * top_k + i)] = (i + 3) % seq;
        }
        DevBuf<int> d_ids{ids.size()};
        d_ids.upload(ids);

        std::vector<__nv_bfloat16> k_ninf(size_t(16) * hd, __float2bfloat16_rn(0.0f));
        for (int j = 0; j < 16; ++j) k_ninf[size_t(j * hd)] = __float2bfloat16_rn(-std::numeric_limits<float>::infinity());
        DevBuf<__nv_bfloat16> d_kn{k_ninf.size()};
        d_kn.upload(k_ninf);

        // Finite tile 0 ([0..7]) followed by NaN key at j=9 and +Inf key at j=17 (tests tile>=1 non-finite transitions).
        auto k_t1_nan = k_h, k_t1_pinf = k_h;
        k_t1_nan[size_t(9) * hd] = __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN());
        k_t1_pinf[size_t(17) * hd] = __float2bfloat16_rn(std::numeric_limits<float>::infinity());
        DevBuf<__nv_bfloat16> d_knan{k_t1_nan.size()}, d_kpinf{k_t1_pinf.size()};
        d_knan.upload(k_t1_nan); d_kpinf.upload(k_t1_pinf);

        for (int n_head : {16, 32}) {
            const auto q = rng.vec(size_t(n_tok) * size_t(n_head) * hd, 0.35f);
            const auto ref = eval_mqa_ref(q, k_bf, v_bf, ids.data(), n_tok, n_head, hd, seq - n_tok, top_k, scale);
            DevBuf<float> d_q{q.size()}, d_out{q.size()};
            DevBuf<float> d_split{size_t(n_tok) * kDsaMqaMaxSplits * size_t(n_head) * kDsaMqaSplitStride};
            d_q.upload(q);
            for (float * scr : {static_cast<float *>(nullptr), d_split.p}) {
                poison_f32(d_out.p, q.size());
                dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_ids.p, d_out.p, n_head, hd, seq - n_tok, n_tok, top_k, scale,
                               nullptr, scr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto got = d_out.download(q.size());
                CHECK(max_diff(ref, got) < 1e-4);
                for (size_t i = 0; i < size_t(n_head) * hd; ++i) CHECK(got[size_t(n_head) * hd + i] == 0.0f);
            }

            // Paired-head NaN isolation: h0=2 NaN vs sibling h1=3 finite; h1=5 NaN vs sibling h0=4 finite.
            auto q_nan = q;
            q_nan[size_t(2 * hd + 11)] = std::numeric_limits<float>::quiet_NaN();
            q_nan[size_t(5 * hd + 17)] = std::numeric_limits<float>::quiet_NaN();
            d_q.upload(q_nan);
            for (float * scr : {static_cast<float *>(nullptr), d_split.p}) {
                dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_out.p, n_head, hd, seq - 1, 1, scale, nullptr, scr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto gn = d_out.download(size_t(n_head) * hd);
                for (int d = 0; d < hd; ++d) {
                    CHECK(std::isnan(gn[size_t(2 * hd + d)]) && std::isfinite(gn[size_t(3 * hd + d)]));
                    CHECK(std::isfinite(gn[size_t(4 * hd + d)]) && std::isnan(gn[size_t(5 * hd + d)]));
                }
            }

            // Finite tile 0 -> NaN (j=9) or +Inf (j=17) in tile >= 1 must produce NaN (non-Split-K & Split-K).
            std::vector<float> q_one(size_t(n_head) * hd, 0.0f);
            for (int h = 0; h < n_head; ++h) q_one[size_t(h * hd)] = 1.0f;
            d_q.upload(q_one);
            for (const __nv_bfloat16 * k_bad : {d_knan.p, d_kpinf.p}) {
                for (float * scr : {static_cast<float *>(nullptr), d_split.p}) {
                    dsa_dense_mqa(d_q.p, k_bad, d_vc.p, d_out.p, n_head, hd, 383, 1, scale, nullptr, scr);
                    CHECK(cudaDeviceSynchronize() == cudaSuccess);
                    for (float v : d_out.download(size_t(n_head) * hd)) CHECK(std::isnan(v));
                }
            }

            // All-(-INFINITY) scores must output exact 0.0f (no NaN from expf(-Inf - -Inf)).
            for (float * scr : {static_cast<float *>(nullptr), d_split.p}) {
                poison_f32(d_out.p, size_t(n_head) * hd);
                dsa_dense_mqa(d_q.p, d_kn.p, d_vc.p, d_out.p, n_head, hd, 15, 1, scale, nullptr, scr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                for (float v : d_out.download(size_t(n_head) * hd)) CHECK(v == 0.0f);
            }
        }
    }

    // 3. #377: MQA verify (n=2..8) must equal n=1 decode bit-for-bit across split/top_k boundaries (3,780 rows).
    {
        Rng r377{0x377ull};
        constexpr int hd = 256, top_k = 2048, max_n = kDsaMqaMaxSplitTokens, max_seq = 4096 + 2 * max_n;
        const float scale = 1.0f / std::sqrt(float(hd));
        const auto kv_k = to_bf16_vec(r377.vec(size_t(max_seq) * hd, 0.35f));
        const auto kv_v = to_bf16_vec(r377.vec(size_t(max_seq) * hd, 0.35f));
        DevBuf<__nv_bfloat16> d_kc{kv_k.size()}, d_vc{kv_v.size()};
        d_kc.upload(kv_k); d_vc.upload(kv_v);

        int bad_rows = 0, rows = 0;
        for (int n_head : {16, 32}) {
            const size_t row = size_t(n_head) * hd;
            const auto q = r377.vec(size_t(max_n) * row, 0.35f);
            DevBuf<float> d_q{q.size()}, d_out{q.size()}, d_one{q.size()};
            DevBuf<float> d_split{size_t(max_n) * kDsaMqaMaxSplits * size_t(n_head) * kDsaMqaSplitStride};
            DevBuf<int> d_topk{size_t(max_n) * top_k};
            d_q.upload(q);
            for (int len : {2, 17, 120, 512, 576, 768, 1024, 2048, 4096}) {
                for (int pos : {std::max(0, len - max_n), std::max(0, len - 3), len}) {
                    std::vector<int> ids(size_t(max_n) * top_k, -1);
                    for (int t = 0; t < max_n; ++t) {
                        const int valid = pos + t + 1;
                        if (valid <= top_k) continue;
                        for (int i = 0; i < top_k; ++i) ids[size_t(t) * top_k + size_t(i)] = int(int64_t(i) * valid / top_k);
                    }
                    d_topk.upload(ids);
                    for (bool sparse : {false, true}) {
                        auto step = [&](int t0, int n, bool pick, float * out) {
                            const float * qt = d_q.p + size_t(t0) * row;
                            if (pick)
                                dsa_sparse_mqa(qt, d_kc.p, d_vc.p, d_topk.p + size_t(t0) * top_k, out, n_head, hd,
                                               pos + t0, n, top_k, scale, nullptr, d_split.p);
                            else
                                dsa_dense_mqa(qt, d_kc.p, d_vc.p, out, n_head, hd, pos + t0, n, scale, nullptr, d_split.p);
                        };
                        for (int t = 0; t < max_n; ++t) step(t, 1, sparse && pos + t + 1 > top_k, d_one.p + size_t(t) * row);
                        CHECK(cudaDeviceSynchronize() == cudaSuccess);
                        const auto one = d_one.download(q.size());
                        CHECK(std::all_of(one.begin(), one.end(), [](float x) { return std::isfinite(x); }));
                        for (int n = 2; n <= max_n; ++n) {
                            step(0, n, sparse, d_out.p);
                            CHECK(cudaDeviceSynchronize() == cudaSuccess);
                            const auto got = d_out.download(size_t(n) * row);
                            for (int t = 0; t < n; ++t)
                                bad_rows += std::memcmp(got.data() + size_t(t) * row, one.data() + size_t(t) * row,
                                                        row * sizeof(float)) != 0;
                            rows += n;
                        }
                    }
                }
            }
        }
        std::fprintf(stderr, "%s: DSA MQA verify (n=2..8) vs n=1 decode: %d of %d rows differ\n", tag, bad_rows, rows);
        CHECK(bad_rows == 0);
    }

    // 4. Unrolled zero-spill dsa_mqa_k across head_dim in {17, 64, 96, 128, 300, 512} (dense + sparse with -1).
    for (int hd : {17, 64, 96, 128, 300, 512}) {
        constexpr int n_head = 4, seq = 29, n_tok = 2, top_k = 13;
        const float scale = 1.0f / std::sqrt(float(hd));
        std::vector<float> k_bf, v_bf;
        const auto k_h = to_bf16_vec(rng.vec(size_t(seq) * size_t(hd), 0.3f), &k_bf);
        const auto v_h = to_bf16_vec(rng.vec(size_t(seq) * size_t(hd), 0.3f), &v_bf);
        const auto q = rng.vec(size_t(n_tok) * n_head * size_t(hd), 0.3f);
        std::vector<int> ids(size_t(n_tok) * top_k);
        for (int t = 0; t < n_tok; ++t) {
            for (int i = 0; i < top_k; ++i) ids[size_t(t * top_k + i)] = (i == 4) ? -1 : ((i * 2 + t) % (seq - n_tok + t + 1));
        }

        DevBuf<__nv_bfloat16> d_kc{k_h.size()}, d_vc{v_h.size()};
        DevBuf<float> d_q{q.size()}, d_od{q.size()}, d_os{q.size()};
        DevBuf<int> d_ids{ids.size()};
        d_kc.upload(k_h); d_vc.upload(v_h); d_q.upload(q); d_ids.upload(ids);
        poison_f32(d_od.p, q.size());
        poison_f32(d_os.p, q.size());
        dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_od.p, n_head, hd, seq - n_tok, n_tok, scale, nullptr);
        dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_ids.p, d_os.p, n_head, hd, seq - n_tok, n_tok, top_k, scale, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(max_diff(eval_mqa_ref(q, k_bf, v_bf, nullptr, n_tok, n_head, hd, seq - n_tok, top_k, scale),
                       d_od.download(q.size())) < 1e-4);
        CHECK(max_diff(eval_mqa_ref(q, k_bf, v_bf, ids.data(), n_tok, n_head, hd, seq - n_tok, top_k, scale),
                       d_os.download(q.size())) < 1e-4);
    }

    std::fprintf(stderr, "%s: DSA zero-shuffle indexer + 8-key MQA + generic MQA (hd=17..512) OK\n", tag);
}

}  // namespace nemochonk_cuda_test
