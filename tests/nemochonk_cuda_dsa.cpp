// Tensor-Core DSA & quantized slab/MMQ kernel unit tests for NemoChonk (split from tests/nemochonk_cuda.cpp):
//   - BF16 Tensor-Core Lightning Indexer (idx_h in {4, 8}, prefill n > 8)
//   - Exact FP32-query verify == single-token decode parity at 32K+ context (n in {2, 4, 8} vs n == 1)
//   - BF16 Tensor-Core Sparse & Dense NoPE MQA (n_head in {16, 32}, head_dim=256, masked -1 slots, NaN safety)
//   - WeightFormat::dequant_rows_h() bit-exactness/validation + IQ2_XXS MMQ GEMM + attach_mmq_scratch()
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_super_work.hpp"
#include "nemochonk_test_util.hpp"

#include "gguf.hpp"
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
#include <limits>
#include <utility>
#include <vector>

using namespace tqllm;
using namespace tqllm::nemochonk_cuda;
using nemochonk_cuda_test::DevBuf;
using nemochonk_cuda_test::max_diff;
using nemochonk_cuda_test::Rng;
using nemochonk_cuda_test::round_bf16;

namespace {

void test_dsa_indexer_tensor_core() {
    Rng rng{0x9e3779b97f4a7c15ull};
    constexpr int idx_d = 128;

    for (int idx_h : {4, 8}) {
        const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
        for (int n_tok : {9, 17, 32}) {
            const int seq = 197;  // odd, crosses 3x64 key tiles and straddles causal diagonal
            const int pos = seq - n_tok;
            const int top_k = 32;
            auto ik_all = rng.vec(size_t(seq * idx_d), 0.35f);
            for (int j = 60; j < 72; ++j) std::fill_n(ik_all.data() + size_t(j * idx_d), idx_d, 0.0f);
            const auto iq = rng.vec(size_t(n_tok * idx_h * idx_d), 0.35f);
            const auto iw = rng.vec(size_t(n_tok * idx_h), 0.6f);

            std::vector<float> ik_bf(ik_all.size()), iq_bf(iq.size());
            for (size_t i = 0; i < ik_all.size(); ++i) ik_bf[i] = round_bf16(ik_all[i]);
            for (size_t i = 0; i < iq.size(); ++i) iq_bf[i] = round_bf16(iq[i]);

            std::vector<float> ref_sc(size_t(n_tok * seq));
            std::vector<int> ref_topk(size_t(n_tok * top_k));
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                std::vector<std::pair<float, int>> scored(static_cast<size_t>(vlen));
                for (int j = 0; j < seq; ++j) {
                    if (j >= vlen) {
                        ref_sc[size_t(t * seq + j)] = -3.402823466e+38f;
                        continue;
                    }
                    float tot = 0.0f;
                    for (int h = 0; h < idx_h; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < idx_d; ++d)
                            dot += iq_bf[size_t((t * idx_h + h) * idx_d + d)] * ik_bf[size_t(j * idx_d + d)];
                        if (dot > 0.0f) tot += dot * (iw[size_t(t * idx_h + h)] * w_scale);
                    }
                    ref_sc[size_t(t * seq + j)] = tot;
                    scored[size_t(j)] = {tot, j};
                }
                std::stable_sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                int * rk = ref_topk.data() + size_t(t * top_k);
                for (int i = 0; i < top_k; ++i) rk[i] = scored[size_t(i)].second;
                std::sort(rk, rk + top_k);
            }

            DevBuf<float> d_ik(ik_all.size()), d_iq(iq.size()), d_iw(iw.size()), d_sc(ref_sc.size());
            DevBuf<__nv_bfloat16> d_ikc(ik_all.size());
            DevBuf<int> d_topk(ref_topk.size());
            d_ik.upload(ik_all); d_iq.upload(iq); d_iw.upload(iw);
            dsa_kv_write(d_ik.p, d_ik.p, d_ik.p, d_ikc.p, d_ikc.p, d_ikc.p, idx_d, idx_d, 0, seq, nullptr);
            dsa_indexer_topk(d_iq.p, d_iw.p, d_ikc.p, d_sc.p, d_topk.p, idx_h, idx_d, pos, n_tok, top_k, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const auto got_sc = d_sc.download(ref_sc.size());
            double max_valid_diff = 0.0;
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                for (int j = 0; j < seq; ++j) {
                    const float a = got_sc[size_t(t * seq + j)];
                    const float b = ref_sc[size_t(t * seq + j)];
                    if (j >= vlen) {
                        CHECK(a == b);
                    } else {
                        max_valid_diff = std::max(max_valid_diff, std::fabs(double(a) - double(b)));
                    }
                }
            }
            CHECK(max_valid_diff < 1e-5);
            CHECK(d_topk.download(ref_topk.size()) == ref_topk);
        }
        std::fprintf(stderr, "nemochonk-cuda: DSA TC128x%d (n=9,17,32, odd seq=197) EXACT\n", idx_h);
    }

    // Long-context 20003-token multi-block top-K with n=32 on Flash TC128x8
    const int long_seq = 20003, ln = 32, lk = 2048;
    std::vector<float> l_ik(size_t(long_seq * idx_d));
    for (int j = 0; j < long_seq; ++j) {
        const bool z = (j >= 2000 && j < 4500);
        for (int d = 0; d < idx_d; ++d) l_ik[size_t(j * idx_d + d)] = z ? 0.0f : (0.3f * std::sin(float(j * 5 + d * 11) * 0.01f));
    }
    const auto l_iq = rng.vec(size_t(ln * 8 * idx_d), 0.3f);
    const auto l_iw = rng.vec(size_t(ln * 8), 0.5f);
    DevBuf<float> dl_ik(l_ik.size()), dl_iq(l_iq.size()), dl_iw(l_iw.size()), dl_sc(size_t(ln * long_seq));
    DevBuf<__nv_bfloat16> dl_ikc(l_ik.size());
    DevBuf<int> dl_1b(size_t(ln * lk)), dl_mb(size_t(ln * lk));
    DevBuf<uint32_t> dl_scr(size_t(ln * kDsaTopkScratchStride));
    dl_ik.upload(l_ik); dl_iq.upload(l_iq); dl_iw.upload(l_iw);
    dsa_kv_write(dl_ik.p, dl_ik.p, dl_ik.p, dl_ikc.p, dl_ikc.p, dl_ikc.p, idx_d, idx_d, 0, long_seq, nullptr);
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_sc.p, dl_1b.p, 8, idx_d, long_seq - ln, ln, lk, nullptr, nullptr);
    dsa_indexer_topk(dl_iq.p, dl_iw.p, dl_ikc.p, dl_sc.p, dl_mb.p, 8, idx_d, long_seq - ln, ln, lk, nullptr, dl_scr.p);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(dl_1b.download(size_t(ln * lk)) == dl_mb.download(size_t(ln * lk)));
    std::fprintf(stderr, "nemochonk-cuda: DSA TC128x8 20K (n=32) multi-block topk=EXACT\n");

    // Persistent multi-step TC128 indexer check exceeding 2 * sm_count * 64 tokens, including trailing full and
    // partial kNegInf tiles, verified against CPU BF16-rounded score reference for both idx_h in {4, 8}.
    {
        int dev = 0;
        cudaDeviceProp prop{};
        CHECK(cudaGetDevice(&dev) == cudaSuccess);
        CHECK(cudaGetDeviceProperties(&prop, dev) == cudaSuccess);
        const int p_sm = std::max(1, prop.multiProcessorCount);
        const int p_seq = 2 * p_sm * 64 + 195;  // > 2 * sm_count full tiles plus 3 full + 1 partial trailing tile
        const int p_n = 33;                     // > 2 y-blocks for idx_h=4 (pass_t=32) and 3 y-blocks for idx_h=8
        const int p_pos = p_seq - p_n - 128;    // leaves >= 1 full + partial trailing tile purely masked to kNegInf
        const int p_k = 32;
        const auto p_ik = rng.vec(size_t(p_seq) * idx_d, 0.35f);
        std::vector<float> p_ik_bf(p_ik.size());
        for (size_t i = 0; i < p_ik.size(); ++i) p_ik_bf[i] = round_bf16(p_ik[i]);
        DevBuf<float> dp_ik(p_ik.size());
        DevBuf<__nv_bfloat16> dp_ikc(p_ik.size());
        dp_ik.upload(p_ik);
        dsa_kv_write(dp_ik.p, dp_ik.p, dp_ik.p, dp_ikc.p, dp_ikc.p, dp_ikc.p, idx_d, idx_d, 0, p_seq, nullptr);
        for (int idx_h : {4, 8}) {
            const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
            const auto p_iq = rng.vec(size_t(p_n) * size_t(idx_h) * idx_d, 0.35f);
            const auto p_iw = rng.vec(size_t(p_n) * size_t(idx_h), 0.6f);
            std::vector<float> p_iq_bf(p_iq.size());
            for (size_t i = 0; i < p_iq.size(); ++i) p_iq_bf[i] = round_bf16(p_iq[i]);
            DevBuf<float> dp_iq(p_iq.size()), dp_iw(p_iw.size()), dp_sc(size_t(p_n) * size_t(p_seq));
            DevBuf<int> dp_tk(size_t(p_n) * p_k);
            dp_iq.upload(p_iq);
            dp_iw.upload(p_iw);
            CHECK(cudaMemset(dp_sc.p, 0x7F, size_t(p_n) * size_t(p_seq) * sizeof(float)) == cudaSuccess);
            dsa_indexer_topk(dp_iq.p, dp_iw.p, dp_ikc.p, dp_sc.p, dp_tk.p, idx_h, idx_d, p_pos, p_n, p_k, nullptr,
                             nullptr, nullptr, p_seq);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto got_sc = dp_sc.download(size_t(p_n) * size_t(p_seq));
            double max_valid_diff = 0.0;
            constexpr float kNegInf = -3.402823466e+38f;
            for (int t = 0; t < p_n; ++t) {
                const int vlen = p_pos + t + 1;
                const float * got_row = got_sc.data() + size_t(t) * size_t(p_seq);
                for (int j = 0; j < p_seq; ++j) {
                    if (j >= vlen) {
                        CHECK(got_row[j] == kNegInf);
                        continue;
                    }
                    // Spot-check dense coverage across early tiles, boundary tiles, and persistent step >= 1 tiles.
                    const bool check_key = (j < 192) || (j >= 2 * p_sm * 64 - 128) || ((j & 63) == 0) ||
                                           ((j & 63) == 63);
                    if (!check_key) {
                        CHECK(std::isfinite(got_row[j]));
                        continue;
                    }
                    float tot = 0.0f;
                    for (int h = 0; h < idx_h; ++h) {
                        const float * qh = p_iq_bf.data() + (size_t(t) * size_t(idx_h) + size_t(h)) * idx_d;
                        const float * kh = p_ik_bf.data() + size_t(j) * idx_d;
                        float dot = 0.0f;
                        for (int d = 0; d < idx_d; ++d) dot += qh[d] * kh[d];
                        if (dot > 0.0f) tot += dot * (p_iw[size_t(t) * size_t(idx_h) + size_t(h)] * w_scale);
                    }
                    max_valid_diff = std::max(max_valid_diff, std::fabs(double(got_row[j]) - double(tot)));
                }
            }
            CHECK(max_valid_diff < 1e-5);
            std::fprintf(stderr, "nemochonk-cuda: DSA TC128x%d persistent (seq=%d, n=%d) max_diff=%.2e OK\n",
                         idx_h, p_seq, p_n, max_valid_diff);
        }
    }

    // Long-context verify path (seq_len >= 32768, n in {2, 4, 8}): batched verify MUST match independent n=1
    // single-token decode BIT-IDENTICALLY (including a BF16-sensitive near-tie pair right at the top-K cutoff).
    const int v_seq = 32773, v_k = 2048;
    std::vector<float> v_ik(size_t(v_seq * idx_d), 0.0f);
    for (int j = 0; j < v_seq; ++j) {
        if (j < v_k - 1) {
            v_ik[size_t(j * idx_d)] = 2.0f;  // guaranteed top-(k-1) keys
        } else if (j == v_k - 1) {
            v_ik[size_t(j * idx_d + 0)] = 1.0f;  // k1 = (1, 0): FP32 > k2, BF16-q < k2
        } else if (j == v_k) {
            v_ik[size_t(j * idx_d + 0)] = 1.0f / 512.0f;  // k2 = (1/512, 1)
            v_ik[size_t(j * idx_d + 1)] = 1.0f;
        } else if (j >= 10000 && j < 13000) {
            // zero block
        } else {
            for (int d = 0; d < idx_d; ++d) v_ik[size_t(j * idx_d + d)] = 0.01f * std::sin(float(j * 3 + d * 7) * 0.01f);
        }
    }
    DevBuf<float> dv_ik(v_ik.size());
    DevBuf<__nv_bfloat16> dv_ikc(v_ik.size());
    dv_ik.upload(v_ik);
    dsa_kv_write(dv_ik.p, dv_ik.p, dv_ik.p, dv_ikc.p, dv_ikc.p, dv_ikc.p, idx_d, idx_d, 0, v_seq, nullptr);
    for (int vn : {2, 4, 8}) {
        const int v_pos = v_seq - vn;
        std::vector<float> v_iq(size_t(vn * 8 * idx_d), 0.0f);
        std::vector<float> v_iw(size_t(vn * 8), 0.0f);
        for (int t = 0; t < vn; ++t) {
            // Token 0 uses exact BF16-reversal probe q=(1 + 3/1024, 1); others use randomized FP32 queries.
            if (t == 0) {
                v_iq[size_t((t * 8 + 0) * idx_d + 0)] = 1.0f + 3.0f / 1024.0f;
                v_iq[size_t((t * 8 + 0) * idx_d + 1)] = 1.0f;
                v_iw[size_t(t * 8 + 0)] = 1.0f;
            } else {
                const auto qt = rng.vec(8 * idx_d, 0.3f);
                const auto wt = rng.vec(8, 0.5f);
                std::copy(qt.begin(), qt.end(), v_iq.begin() + ptrdiff_t(t * 8 * idx_d));
                std::copy(wt.begin(), wt.end(), v_iw.begin() + ptrdiff_t(t * 8));
            }
        }
        DevBuf<float> dv_iq(v_iq.size()), dv_iw(v_iw.size()), dv_sc(size_t(vn * v_seq));
        DevBuf<int> dv_1b(size_t(vn * v_k)), dv_mb(size_t(vn * v_k));
        DevBuf<uint32_t> dv_scr(size_t(vn * kDsaTopkScratchStride));
        dv_iq.upload(v_iq); dv_iw.upload(v_iw);
        dsa_indexer_topk(dv_iq.p, dv_iw.p, dv_ikc.p, dv_sc.p, dv_1b.p, 8, idx_d, v_pos, vn, v_k, nullptr, nullptr);
        dsa_indexer_topk(dv_iq.p, dv_iw.p, dv_ikc.p, dv_sc.p, dv_mb.p, 8, idx_d, v_pos, vn, v_k, nullptr, dv_scr.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_mb = dv_mb.download(size_t(vn * v_k));
        CHECK(dv_1b.download(size_t(vn * v_k)) == got_mb);
        const auto got_sc = dv_sc.download(size_t(vn * v_seq));
        // Compare every token t of the batched verify call bit-identically against independent n=1 decode!
        DevBuf<float> ds_sc{size_t(v_seq)};
        DevBuf<int> ds_tk{size_t(v_k)};
        DevBuf<uint32_t> ds_scr{size_t(kDsaTopkScratchStride)};
        for (int t = 0; t < vn; ++t) {
            const int single_len = v_pos + t + 1;
            dsa_indexer_topk(dv_iq.p + size_t(t * 8 * idx_d), dv_iw.p + size_t(t * 8),
                             dv_ikc.p, ds_sc.p, ds_tk.p, 8, idx_d, v_pos + t, 1, v_k, nullptr, ds_scr.p);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto solo_tk = ds_tk.download(size_t(v_k));
            const auto solo_sc = ds_sc.download(size_t(single_len));
            for (int i = 0; i < v_k; ++i) CHECK(got_mb[size_t(t * v_k + i)] == solo_tk[size_t(i)]);
            for (int j = 0; j < single_len; ++j) CHECK(got_sc[size_t(t * v_seq + j)] == solo_sc[size_t(j)]);
            if (t == 0) {
                // Cutoff-sensitive check: FP32 query must select k1 (v_k - 1), NOT k2 (v_k)!
                CHECK(std::binary_search(solo_tk.begin(), solo_tk.end(), v_k - 1));
                CHECK(!std::binary_search(solo_tk.begin(), solo_tk.end(), v_k));
            }
        }
    }
    std::fprintf(stderr, "nemochonk-cuda: DSA 32K+ verify (n=2,4,8) == n=1 decode BIT-EXACT\n");
}

void test_dsa_mqa_tensor_core() {
    Rng rng{0x9e3779b97f4a7c15ull};
    constexpr int head_dim = 256;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const int seq = 97, n_tok = 11, top_k = 73;
    const int pos_cross = 68;

    for (int n_head : {16, 32}) {
        for (int pos : {pos_cross, seq - n_tok}) {
            const int cur_seq = pos + n_tok;
            const auto k_all = rng.vec(size_t(cur_seq * head_dim), 0.35f);
            const auto v_all = rng.vec(size_t(cur_seq * head_dim), 0.35f);
            const auto q = rng.vec(size_t(n_tok * n_head * head_dim), 0.35f);

            std::vector<float> k_bf(k_all.size()), v_bf(v_all.size()), q_bf(q.size());
            for (size_t i = 0; i < k_all.size(); ++i) { k_bf[i] = round_bf16(k_all[i]); v_bf[i] = round_bf16(v_all[i]); }
            for (size_t i = 0; i < q.size(); ++i) q_bf[i] = round_bf16(q[i] * scale);

            std::vector<int> topk_ids(size_t(n_tok * top_k), -1);
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                if (vlen > top_k) {
                    for (int i = 0; i < top_k; ++i) {
                        const bool mask_out = ((t & 1) && (i == 5 || i == top_k - 1));
                        topk_ids[size_t(t * top_k + i)] = mask_out ? -1 : ((i * 3 + t) % vlen);
                    }
                }
            }

            std::vector<float> ref_sparse(size_t(n_tok * n_head * head_dim), 0.0f);
            std::vector<float> ref_dense(size_t(n_tok * n_head * head_dim), 0.0f);
            for (int t = 0; t < n_tok; ++t) {
                const int vlen = pos + t + 1;
                const bool use_sp = (vlen > top_k);
                const int n_sel = use_sp ? top_k : vlen;
                for (int h = 0; h < n_head; ++h) {
                    const float * qh = q_bf.data() + size_t((t * n_head + h) * head_dim);
                    auto eval_ref = [&](bool sparse_mode, float * dst) {
                        const int cnt = sparse_mode ? n_sel : vlen;
                        std::vector<float> sc(static_cast<size_t>(cnt), -INFINITY);
                        float mx = -INFINITY;
                        for (int i = 0; i < cnt; ++i) {
                            const int j = (sparse_mode && use_sp) ? topk_ids[size_t(t * top_k + i)] : i;
                            if (j < 0) continue;
                            float dot = 0.0f;
                            for (int d = 0; d < head_dim; ++d) dot += qh[d] * k_bf[size_t(j * head_dim + d)];
                            sc[size_t(i)] = dot;
                            mx = std::max(mx, dot);
                        }
                        float sum = 0.0f;
                        std::vector<float> pw(static_cast<size_t>(cnt), 0.0f);
                        for (int i = 0; i < cnt; ++i) {
                            if (sc[size_t(i)] > -INFINITY) {
                                pw[size_t(i)] = std::exp(sc[size_t(i)] - mx);
                                sum += pw[size_t(i)];
                            }
                        }
                        for (int i = 0; i < cnt; ++i) {
                            const int j = (sparse_mode && use_sp) ? topk_ids[size_t(t * top_k + i)] : i;
                            if (j < 0 || pw[size_t(i)] == 0.0f) continue;
                            const float p_bf = round_bf16(pw[size_t(i)]);
                            for (int d = 0; d < head_dim; ++d) dst[d] += p_bf * v_bf[size_t(j * head_dim + d)];
                        }
                        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        for (int d = 0; d < head_dim; ++d) dst[d] *= inv;
                    };
                    eval_ref(true, ref_sparse.data() + size_t((t * n_head + h) * head_dim));
                    eval_ref(false, ref_dense.data() + size_t((t * n_head + h) * head_dim));
                }
            }

            DevBuf<float> d_k(k_all.size()), d_v(v_all.size()), d_q(q.size());
            DevBuf<__nv_bfloat16> d_kc(k_all.size()), d_vc(v_all.size()), d_ikc(size_t(cur_seq * 128));
            DevBuf<int> d_topk(topk_ids.size());
            DevBuf<float> d_out_s(ref_sparse.size()), d_out_d(ref_dense.size());
            d_k.upload(k_all); d_v.upload(v_all); d_q.upload(q); d_topk.upload(topk_ids);

            dsa_kv_write(d_k.p, d_v.p, d_k.p, d_kc.p, d_vc.p, d_ikc.p, head_dim, 128, 0, cur_seq, nullptr);
            dsa_sparse_mqa(d_q.p, d_kc.p, d_vc.p, d_topk.p, d_out_s.p, n_head, head_dim, pos, n_tok, top_k, scale, nullptr);
            dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_out_d.p, n_head, head_dim, pos, n_tok, scale, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);

            const double ds = max_diff(ref_sparse, d_out_s.download(ref_sparse.size()));
            const double dd = max_diff(ref_dense, d_out_d.download(ref_dense.size()));
            CHECK(ds < 1e-3 && dd < 1e-3);
        }

        // NaN propagation check on one head of token 0 (other heads stay finite).
        auto q_nan = rng.vec(size_t(n_tok * n_head * head_dim), 0.25f);
        q_nan[size_t(3 * head_dim + 7)] = std::numeric_limits<float>::quiet_NaN();
        const auto k_s = rng.vec(size_t(40 * head_dim), 0.25f);
        const auto v_s = rng.vec(size_t(40 * head_dim), 0.25f);
        DevBuf<float> d_k(k_s.size()), d_v(v_s.size()), d_q(q_nan.size()), d_out(q_nan.size());
        DevBuf<__nv_bfloat16> d_kc(k_s.size()), d_vc(v_s.size()), d_ikc(size_t(40 * 128));
        d_k.upload(k_s); d_v.upload(v_s); d_q.upload(q_nan);
        dsa_kv_write(d_k.p, d_v.p, d_k.p, d_kc.p, d_vc.p, d_ikc.p, head_dim, 128, 0, 40, nullptr);
        dsa_dense_mqa(d_q.p, d_kc.p, d_vc.p, d_out.p, n_head, head_dim, 40 - n_tok, n_tok, scale, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_nan = d_out.download(q_nan.size());
        for (int d = 0; d < head_dim; ++d) {
            CHECK(std::isnan(got_nan[size_t(3 * head_dim + d)]));
            CHECK(std::isfinite(got_nan[size_t(4 * head_dim + d)]));
        }
        std::fprintf(stderr, "nemochonk-cuda: DSA MQA TC (%dx256, n=%d, sparse+dense+masked+NaN) OK\n", n_head, n_tok);
    }
}

// #377: each row of a verify block (n = 2..8) must equal, bit for bit, the single-token step at its position, or greedy
// text depends on whether a drafter is used. The blocks start at, end at and cross the lengths where the split count
// used to change, and top_k.
void test_dsa_mqa_verify_equals_decode() {
    Rng rng{0x377ull};
    constexpr int hd = 256, top_k = 2048, max_n = kDsaMqaMaxSplitTokens, max_seq = 4096 + 2 * max_n;
    const float scale = 1.0f / std::sqrt(float(hd));
    const auto kv_k = rng.vec(size_t(max_seq) * hd, 0.35f), kv_v = rng.vec(size_t(max_seq) * hd, 0.35f);
    DevBuf<float> d_k(kv_k.size()), d_v(kv_v.size());
    DevBuf<__nv_bfloat16> d_kc(kv_k.size()), d_vc(kv_v.size()), d_ikc(kv_k.size());
    d_k.upload(kv_k); d_v.upload(kv_v);
    dsa_kv_write(d_k.p, d_v.p, d_k.p, d_kc.p, d_vc.p, d_ikc.p, hd, hd, 0, max_seq, nullptr);

    int bad_rows = 0, rows = 0;
    for (int n_head : {16, 32}) {
        const size_t row = size_t(n_head) * hd;
        const auto q = rng.vec(size_t(max_n) * row, 0.35f);
        DevBuf<float> d_q(q.size()), d_out(q.size()), d_one(q.size());
        DevBuf<float> d_split(size_t(max_n) * kDsaMqaMaxSplits * size_t(n_head) * kDsaMqaSplitStride);
        DevBuf<int> d_topk(size_t(max_n) * top_k);
        d_q.upload(q);
        for (int len : {2, 17, 120, 512, 576, 768, 1024, 2048, 4096}) {
            for (int pos : {std::max(0, len - max_n), std::max(0, len - 3), len}) {
                // Ascending picks of each row past top_k: every key but an evenly spaced few.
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
                            dsa_sparse_mqa(qt, d_kc.p, d_vc.p, d_topk.p + size_t(t0) * top_k, out, n_head, hd, pos + t0, n,
                                           top_k, scale, nullptr, d_split.p);
                        else
                            dsa_dense_mqa(qt, d_kc.p, d_vc.p, out, n_head, hd, pos + t0, n, scale, nullptr, d_split.p);
                    };
                    // As in the engine, a single step takes the dense path until its own row passes top_k.
                    for (int t = 0; t < max_n; ++t) step(t, 1, sparse && pos + t + 1 > top_k, d_one.p + size_t(t) * row);
                    CHECK(cudaDeviceSynchronize() == cudaSuccess);
                    const auto one = d_one.download(q.size());
                    CHECK(std::all_of(one.begin(), one.end(), [](float x) { return std::isfinite(x); }));
                    for (int n = 2; n <= max_n; ++n) {
                        step(0, n, sparse, d_out.p);
                        CHECK(cudaDeviceSynchronize() == cudaSuccess);
                        const auto got = d_out.download(size_t(n) * row);
                        int bad = 0;
                        for (int t = 0; t < n; ++t)
                            bad += std::memcmp(got.data() + size_t(t) * row, one.data() + size_t(t) * row, row * sizeof(float)) != 0;
                        if (bad)
                            std::fprintf(stderr, "nemochonk-cuda: DSA MQA heads=%d pos=%d n=%d %s: %d of %d rows differ from n=1\n",
                                         n_head, pos, n, sparse ? "sparse" : "dense", bad, n);
                        bad_rows += bad;
                        rows += n;
                    }
                }
            }
        }
    }
    std::fprintf(stderr, "nemochonk-cuda: DSA MQA verify (n=2..8) vs n=1 decode: %d of %d rows differ\n", bad_rows, rows);
    CHECK(bad_rows == 0);
}

void test_dequant_rows_h_and_iq2xxs_mmq() {
    Rng rng{0xDEADBEEF42421234ull};
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    std::vector<void *> dev_ptrs;
    struct FreeAll {
        std::vector<void *> & ptrs;
        cudaStream_t s;
        ~FreeAll() {
            for (void * p : ptrs) cudaFree(p);
            if (s) cudaStreamDestroy(s);
        }
    } guard{dev_ptrs, st};
    auto upload = [&](const void * src, size_t bytes) -> const void * {
        void * p = nullptr;
        CHECK(cudaMalloc(&p, bytes) == cudaSuccess);
        dev_ptrs.push_back(p);
        CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        return p;
    };

    // 1. dequant_rows_h bit-exactness vs dequant_h on IQ4L, K6/K6T, K5/K5T, Q8E/Q8ET, NVF4/NVF4T.
    constexpr int R = 64, C = 256;
    auto check_dq_rows = [&](Mat m, int expect_align) {
        CHECK(m.fmt && m.fmt->dequant_rows_h_align() == expect_align);
        DevBuf<__half> full(size_t(R) * size_t(C));
        m.fmt->dequant_h(m, full.p, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        std::vector<uint16_t> h_full(size_t(R) * size_t(C));
        CHECK(cudaMemcpy(h_full.data(), full.p, h_full.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);

        const int slab = std::max(16, expect_align);
        DevBuf<__half> part(size_t(slab) * size_t(C));
        std::vector<uint16_t> h_part(size_t(slab) * size_t(C));
        for (int r0 = 0; r0 < R; r0 += slab) {
            CHECK(m.fmt->dequant_rows_h(m, part.p, r0, slab, st));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(cudaMemcpy(h_part.data(), part.p, h_part.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(h_part.data(), h_full.data() + size_t(r0) * size_t(C), h_part.size() * 2u) == 0);
        }
        if (expect_align == 1) {
            constexpr int u_r0 = 3, u_nr = 7;
            CHECK(m.fmt->dequant_rows_h(m, part.p, u_r0, u_nr, st));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(cudaMemcpy(h_part.data(), part.p, size_t(u_nr) * size_t(C) * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(h_part.data(), h_full.data() + size_t(u_r0) * size_t(C), size_t(u_nr) * size_t(C) * 2u) == 0);
        }
        // Reject invalid ranges, signed overflow, null pointers, missing aux, and unaligned tiled ranges.
        CHECK(!m.fmt->dequant_rows_h(m, part.p, -1, slab, st));
        CHECK(!m.fmt->dequant_rows_h(m, part.p, R, slab, st));
        CHECK(!m.fmt->dequant_rows_h(m, part.p, R - slab + 1, slab, st));
        CHECK(!m.fmt->dequant_rows_h(m, part.p, std::numeric_limits<int>::max() - 15, 16, st));
        CHECK(!m.fmt->dequant_rows_h(m, nullptr, 0, slab, st));
        Mat no_aux = m;
        no_aux.aux = nullptr;
        if (m.aux) CHECK(!m.fmt->dequant_rows_h(no_aux, part.p, 0, slab, st));
        if (expect_align == 16) {
            CHECK(!m.fmt->dequant_rows_h(m, part.p, 8, 16, st));
            CHECK(!m.fmt->dequant_rows_h(m, part.p, 0, 8, st));
        }
    };

    const uint16_t dh = __half_as_ushort(__float2half(0.015f));
    {  // IQ4_NL -> IQ4L
        const size_t nb = size_t(R) * size_t(C / 32);
        std::vector<char> raw(nb * 18u);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 18u, &dh, 2);
            for (size_t j = 2; j < 18u; ++j) raw[b * 18u + j] = char(rng.next() & 0xffu);
        }
        Mat m = weight_format(GGML_IQ4_NL)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
    }
    {  // Q6_K -> K6 & K6T (DenseTiled)
        const size_t nb = size_t(R) * size_t(C / 256);
        std::vector<char> raw(nb * 210u);
        for (size_t b = 0; b < nb; ++b) {
            for (size_t j = 0; j < 208u; ++j) raw[b * 210u + j] = char(rng.next() & 0xffu);
            std::memcpy(raw.data() + b * 210u + 208u, &dh, 2);
        }
        Mat m = weight_format(GGML_Q6_K)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        // Malformed narrow width (cols=128 on 256-col K6) with null aux must be rejected cleanly.
        {
            Mat bad_w = m;
            bad_w.cols = 128;
            bad_w.aux = nullptr;
            DevBuf<__half> tmp(size_t(16) * 128u);
            CHECK(!m.fmt->dequant_rows_h(bad_w, tmp.p, 0, 16, st));
        }
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
        CHECK(m.fmt->has_dequant_i8());
        {
            DevBuf<__half> dq_h(size_t(R) * size_t(C));
            DevBuf<int8_t> ref_w8(size_t(R) * size_t(C)), got_w8(size_t(R) * size_t(C));
            DevBuf<float> ref_sc(R), got_sc(R);
            m.fmt->dequant_h(m, dq_h.p, st);
            tqllm_cuda::int8_quant_rows(dq_h.p, R, C, C, ref_w8.p, ref_sc.p, st);
            CHECK(m.fmt->dequant_i8(m, got_w8.p, got_sc.p, st));
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            CHECK(got_w8.download(size_t(R) * size_t(C)) == ref_w8.download(size_t(R) * size_t(C)));
            CHECK(got_sc.download(R) == ref_sc.download(R));
        }
    }
    {  // Q6_K wide K6T (C = 4352 > 4096) dequant_i8 == dequant_h + int8_quant_rows
        const int WR = 16, WC = 4352;
        const size_t nb = size_t(WR) * size_t(WC / 256);
        std::vector<char> raw(nb * 210u);
        for (size_t b = 0; b < nb; ++b) {
            for (size_t j = 0; j < 208u; ++j) raw[b * 210u + j] = char(rng.next() & 0xffu);
            std::memcpy(raw.data() + b * 210u + 208u, &dh, 2);
        }
        Mat wm = weight_format(GGML_Q6_K)->load(raw, WR, WC, upload, st);
        CHECK(tile_dense(wm, st));
        DevBuf<__half> dq_h(size_t(WR) * size_t(WC));
        DevBuf<int8_t> ref_w8(size_t(WR) * size_t(WC)), got_w8(size_t(WR) * size_t(WC));
        DevBuf<float> ref_sc(WR), got_sc(WR);
        wm.fmt->dequant_h(wm, dq_h.p, st);
        tqllm_cuda::int8_quant_rows(dq_h.p, WR, WC, WC, ref_w8.p, ref_sc.p, st);
        CHECK(wm.fmt->dequant_i8(wm, got_w8.p, got_sc.p, st));
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        CHECK(got_w8.download(size_t(WR) * size_t(WC)) == ref_w8.download(size_t(WR) * size_t(WC)));
        CHECK(got_sc.download(WR) == ref_sc.download(WR));
    }
    {  // Q5_K -> K5 & K5T (DenseTiled)
        const size_t nb = size_t(R) * size_t(C / 256);
        std::vector<char> raw(nb * 176u);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 176u, &dh, 2);
            std::memcpy(raw.data() + b * 176u + 2u, &dh, 2);
            for (size_t j = 4; j < 176u; ++j) raw[b * 176u + j] = char(rng.next() & 0xffu);
        }
        Mat m = weight_format(GGML_Q5_K)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
    }
    {  // Q8_0 -> Q8E & Q8ET (DenseTiled)
        const size_t nb = size_t(R) * size_t(C / 32);
        std::vector<char> raw(nb * 34u);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 34u, &dh, 2);
            for (size_t j = 2; j < 34u; ++j) raw[b * 34u + j] = char(int(rng.next() % 127u) - 63);
        }
        Mat m = weight_format(GGML_Q8_0)->expert_format()->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
    }
    {  // NVFP4G -> NVF4 & NVF4T (DenseTiled id=16)
        const size_t nb = size_t(R) * size_t(C / 128);
        std::vector<char> raw(nb * 76u);
        const float gs = 0.25f;
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(raw.data() + b * 76u, &gs, 4);
            for (size_t j = 4; j < 12u; ++j) raw[b * 76u + j] = char(0x38);  // E4M3 1.0
            for (size_t j = 12; j < 76u; ++j) raw[b * 76u + j] = char(rng.next() & 0xffu);
        }
        Mat m = weight_format(GGML_NVFP4G)->load(raw, R, C, upload, st);
        check_dq_rows(m, 1);
        CHECK(tile_dense(m, st));
        check_dq_rows(m, 16);
    }

    // 2. MMQ INT8 expert GEMM on IQ2_XXS (up + ClampedReluSqr + down) vs FP16 k_expert_gemm + attach_mmq_scratch.
    constexpr int E = 6, L = 256, F = 512, A_TOT = 48;
    const WeightFormat * wf_iq2 = expert_weight_format(GGML_IQ2_XXS);
    CHECK(wf_iq2 && wf_iq2->has_load_into());
    const WeightFormat * rf_iq2 = wf_iq2->runtime_expert_format();
    CHECK(rf_iq2 && tqllm_cuda::mmq_supports(rf_iq2->expert_kernel_id(), L) &&
          tqllm_cuda::mmq_supports(rf_iq2->expert_kernel_id(), F));
    tqllm_cuda::mmq_warm();

    auto pack_iq2_bank = [&](int rows, int cols) {
        const size_t raw_exp = size_t(rows) * size_t(cols / 256) * 66u;
        const size_t st_b = wf_iq2->row_bytes(cols) * size_t(rows);
        const size_t ax_b = wf_iq2->aux_row_bytes(cols) * size_t(rows);
        std::vector<char> raw(raw_exp), w_all(size_t(E) * st_b), a_all(size_t(E) * ax_b);
        for (int e = 0; e < E; ++e) {
            for (size_t b = 0; b < size_t(rows) * size_t(cols / 256); ++b) {
                std::memcpy(raw.data() + b * 66u, &dh, 2);
                for (size_t j = 2; j < 66u; ++j) raw[b * 66u + j] = char(rng.next() & 0xffu);
            }
            Mat tmp{};
            CHECK(wf_iq2->load_into(raw.data(), raw.size(), rows, cols,
                                    w_all.data() + size_t(e) * st_b, st_b,
                                    a_all.data() + size_t(e) * ax_b, ax_b, tmp));
        }
        return Mat{upload(w_all.data(), w_all.size()), GGML_IQ2_XXS, E * rows, cols,
                   upload(a_all.data(), a_all.size()), rf_iq2};
    };
    const Mat mu = pack_iq2_bank(F, L), md = pack_iq2_bank(L, F);

    std::vector<int> h_counts(E, 0);
    constexpr int kCap = 16;
    std::vector<int> h_groups(size_t(E) * size_t(kCap), 0);
    for (int a = 0; a < A_TOT; ++a) {
        const int e = (a * 5) % E;
        h_groups[size_t(e) * size_t(kCap) + size_t(h_counts[size_t(e)]++)] = a;
    }
    const auto h_xf = rng.vec(size_t(A_TOT) * size_t(L), 0.8f);
    std::vector<__half> h_x(h_xf.size());
    for (size_t i = 0; i < h_xf.size(); ++i) h_x[i] = __float2half(h_xf[i]);

    DevBuf<int> d_counts(E), d_groups(h_groups.size());
    DevBuf<__half> d_x(h_x.size()), d_act_ref(size_t(A_TOT) * size_t(F)), d_act_mmq(size_t(A_TOT) * size_t(F));
    DevBuf<__nv_bfloat16> d_up_ref(size_t(A_TOT) * size_t(F)), d_up_mmq(size_t(A_TOT) * size_t(F));
    DevBuf<__nv_bfloat16> d_dn_ref(size_t(A_TOT) * size_t(L)), d_dn_mmq(size_t(A_TOT) * size_t(L));
    d_counts.upload(h_counts); d_groups.upload(h_groups); d_x.upload(h_x);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);  // order default-stream pageable uploads before non-blocking `st`

    CHECK(mu.fmt->expert_gemm_with_host_counts(mu, d_x.p, d_up_ref.p, F, d_counts.p, h_counts.data(),
                                               d_groups.p, kCap, E, 1, true, st));
    clamped_relu_sqr_bf16_to_half(d_up_ref.p, d_act_ref.p, A_TOT * F, 16.0f, st);
    CHECK(md.fmt->expert_gemm_with_host_counts(md, d_act_ref.p, d_dn_ref.p, L, d_counts.p, h_counts.data(),
                                               d_groups.p, kCap, E, 1, true, st));

    const size_t need_mq = std::max(tqllm_cuda::mmq_act_bytes(A_TOT, L), tqllm_cuda::mmq_act_bytes(A_TOT, F));
    const int need_tiles = std::max(E, tqllm_cuda::mmq_device_tiles_bound(A_TOT, E, 8));
    nemochonk_detail::NemoChonkSuperWork sp;
    sp.attach_mmq_scratch(need_mq, need_tiles, nullptr, 0, need_mq + (size_t(16) << 20), size_t(1) << 20);
    CHECK(sp.mq_act != nullptr && sp.d_tiles != nullptr && sp.mq_act_bytes == need_mq && sp.tiles_cap == need_tiles);

    const int fid = rf_iq2->expert_kernel_id();
    const int mode = tqllm_cuda::mmq_act_layout(fid);
    tqllm_cuda::mmq_quantize_act(d_x.p, A_TOT, L, sp.mq_act, st, mode);
    CHECK(tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(mu.p), mu.aux, false, F, L,
                                      d_counts.p, h_counts.data(), d_groups.p, kCap, E, 1,
                                      sp.mq_act, A_TOT, d_up_mmq.p, sp.d_tiles, sp.tiles_cap, st));
    clamped_relu_sqr_bf16_to_half(d_up_mmq.p, d_act_mmq.p, A_TOT * F, 16.0f, st);
    tqllm_cuda::mmq_quantize_act(d_act_mmq.p, A_TOT, F, sp.mq_act, st, mode);
    CHECK(tqllm_cuda::mmq_expert_gemm(fid, static_cast<const uint8_t *>(md.p), md.aux, false, L, F,
                                      d_counts.p, h_counts.data(), d_groups.p, kCap, E, 1,
                                      sp.mq_act, A_TOT, d_dn_mmq.p, sp.d_tiles, sp.tiles_cap, st));
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);

    auto dn_ref = d_dn_ref.download(size_t(A_TOT) * size_t(L));
    auto dn_mmq = d_dn_mmq.download(size_t(A_TOT) * size_t(L));
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < dn_ref.size(); ++i) {
        const double a = __bfloat162float(dn_ref[i]), b = __bfloat162float(dn_mmq[i]);
        CHECK(std::isfinite(a) && std::isfinite(b));
        dot += a * b; na += a * a; nb += b * b;
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
    CHECK(na > 0.0 && nb > 0.0 && cos > 0.998);
    // Aliasing & headroom checks:
    //  a) Full sub-alias (alias fits aligned_mq + tiles_b): 0 allocations even when free_v == 0.
    {
        const size_t big_alias = ((need_mq + 255u) & ~size_t(255u)) + size_t(need_tiles) * sizeof(int2);
        DevBuf<char> alias_buf(big_alias);
        nemochonk_detail::NemoChonkSuperWork sp_sub;
        sp_sub.attach_mmq_scratch(need_mq, need_tiles, alias_buf.p, big_alias, 0, size_t(64) << 20);
        CHECK(sp_sub.mq_act == alias_buf.p && !sp_sub.mq_act_mem && !sp_sub.d_tiles_mem && sp_sub.d_tiles != nullptr);
    }
    //  b) mq-only alias with insufficient headroom for d_tiles: rejected cleanly.
    {
        nemochonk_detail::NemoChonkSuperWork sp_tight;
        sp_tight.attach_mmq_scratch(need_mq, need_tiles, sp.mq_act, need_mq, 0, size_t(64) << 20);
        CHECK(sp_tight.mq_act == nullptr && sp_tight.d_tiles == nullptr);
    }
    //  c) mq-only alias with headroom for d_tiles: aliases mq_act and allocates d_tiles.
    {
        nemochonk_detail::NemoChonkSuperWork sp_alias;
        const size_t pad = size_t(64) << 20;
        sp_alias.attach_mmq_scratch(need_mq, need_tiles, sp.mq_act, need_mq,
                                    pad + size_t(need_tiles) * sizeof(int2), pad);
        CHECK(sp_alias.mq_act == sp.mq_act && !sp_alias.mq_act_mem && sp_alias.d_tiles_mem && sp_alias.d_tiles != nullptr);
    }
    //  d) Non-alias with tight headroom: rejected cleanly.
    {
        nemochonk_detail::NemoChonkSuperWork sp_no_room;
        sp_no_room.attach_mmq_scratch(need_mq, need_tiles, nullptr, 0, need_mq, size_t(1) << 20);
        CHECK(sp_no_room.mq_act == nullptr && sp_no_room.d_tiles == nullptr);
    }
    std::fprintf(stderr, "nemochonk-cuda: dequant_rows_h (IQ4L/K6/K6T/K5/K5T/Q8E/Q8ET/NVF4/NVF4T) & IQ2_XXS MMQ GEMM cos=%.6f OK\n", cos);
}

void test_super_window_kernels() {
    Rng rng(9911);
    const int W = 37, L = 192, K = 4, count = 29;
    std::vector<float> src_f = rng.vec(size_t(W * L), 0.7f);
    std::vector<__half> src_h(src_f.size());
    for (size_t i = 0; i < src_f.size(); ++i) src_h[i] = __float2half(src_f[i]);
    std::vector<int> gather_idx(count);
    for (int r = 0; r < count; ++r) gather_idx[size_t(r)] = (r == 3) ? -1 : ((r * 7) % W);

    DevBuf<__half> d_src(src_h.size()), d_gout(size_t(count * L));
    DevBuf<int> d_gidx(count);
    d_src.upload(src_h);
    d_gidx.upload(gather_idx);
    gather_rows_h(d_src.p, d_gidx.p, d_gout.p, count, L, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const auto gout = d_gout.download(size_t(count * L));
    for (int r = 0; r < count; ++r) {
        const int src_r = gather_idx[size_t(r)];
        for (int d = 0; d < L; ++d) {
            const float want = (src_r < 0) ? 0.0f : __half2float(src_h[size_t(src_r * L + d)]);
            CHECK(__half2float(gout[size_t(r * L + d)]) == want);
        }
    }

    const std::vector<float> weights = rng.vec(size_t(W * K), 0.6f);
    const std::vector<float> rows_f = rng.vec(size_t(count * L), 0.5f);
    std::vector<__nv_bfloat16> rows_b(rows_f.size());
    for (size_t i = 0; i < rows_f.size(); ++i) rows_b[i] = __float2bfloat16(rows_f[i]);
    std::vector<int> asg_idx(count);
    for (int r = 0; r < count; ++r) asg_idx[size_t(r)] = (r == 5) ? -1 : ((r * 3) % (W * K));

    std::vector<float> ref_acc(size_t(W * L), 0.0f);
    for (int r = 0; r < count; ++r) {
        const int a = asg_idx[size_t(r)];
        if (a < 0) continue;
        const int tok = a / K;
        const float w = weights[size_t(a)];
        for (int d = 0; d < L; ++d) {
            ref_acc[size_t(tok * L + d)] += w * __bfloat162float(rows_b[size_t(r * L + d)]);
        }
    }

    DevBuf<__nv_bfloat16> d_rows(rows_b.size());
    DevBuf<int> d_aidx(count);
    DevBuf<float> d_w(weights.size()), d_acc(ref_acc.size());
    d_rows.upload(rows_b);
    d_aidx.upload(asg_idx);
    d_w.upload(weights);
    CHECK(cudaMemset(d_acc.p, 0, ref_acc.size() * sizeof(float)) == cudaSuccess);
    weighted_scatter_add_bf16_f32(d_rows.p, d_aidx.p, d_w.p, d_acc.p, count, L, K, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const double diff = max_diff(ref_acc, d_acc.download(ref_acc.size()));
    std::fprintf(stderr, "nemochonk-cuda: gather_rows_h + weighted_scatter_add_bf16_f32 max_diff=%.7f\n", diff);
    CHECK(diff < 1e-5);

    // Deterministic sorted merge: verify exact bitwise match on both sparse (count < 2*tokens) and dense
    // (count >= 2*tokens) paths against exact sequential FP32 accumulation in ascending assignment order.
    auto check_sorted_merge = [&](int n_tok, int cnt, const char * label) {
        std::vector<int> asg(static_cast<size_t>(cnt));
        for (int r = 0; r < cnt; ++r) asg[size_t(r)] = (r * 7 + 3) % (n_tok * K);
        std::vector<float> init_acc = rng.vec(static_cast<size_t>(n_tok * L), 0.3f);
        std::vector<float> w_m = rng.vec(static_cast<size_t>(n_tok * K), 0.6f);
        std::vector<float> src_m_f = rng.vec(static_cast<size_t>(cnt * L), 0.5f);
        std::vector<__nv_bfloat16> src_m(src_m_f.size());
        for (size_t i = 0; i < src_m_f.size(); ++i) src_m[i] = __float2bfloat16(src_m_f[i]);

        std::vector<int> map(static_cast<size_t>(2 * cnt));
        nemochonk_fill_sorted_scatter_map(asg.data(), cnt, cnt, map.data());

        std::vector<float> ref_m = init_acc;
        for (int i = 0; i < cnt; ++i) {
            const int a = map[size_t(i)];
            const int sr = map[size_t(cnt + i)];
            const int tok = a / K;
            for (int d = 0; d < L; ++d) {
                volatile float prod = w_m[size_t(a)] * __bfloat162float(src_m[size_t(sr * L + d)]);
                ref_m[size_t(tok * L + d)] = ref_m[size_t(tok * L + d)] + prod;
            }
        }

        DevBuf<__nv_bfloat16> dm_src(src_m.size());
        DevBuf<int> dm_asg(static_cast<size_t>(cnt)), dm_row(static_cast<size_t>(cnt));
        DevBuf<float> dm_w(w_m.size()), dm_acc(ref_m.size());
        dm_src.upload(src_m);
        dm_asg.upload(std::vector<int>(map.begin(), map.begin() + cnt));
        dm_row.upload(std::vector<int>(map.begin() + cnt, map.end()));
        dm_w.upload(w_m);
        dm_acc.upload(init_acc);
        weighted_sorted_add_bf16_f32(dm_src.p, dm_asg.p, dm_row.p, dm_w.p, dm_acc.p, n_tok, cnt, L, K, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto got_m = dm_acc.download(ref_m.size());
        CHECK(std::memcmp(ref_m.data(), got_m.data(), ref_m.size() * sizeof(float)) == 0);
        std::fprintf(stderr, "nemochonk-cuda: weighted_sorted_add_bf16_f32 (%s) bit-exact OK\n", label);
    };
    check_sorted_merge(37, 29, "sparse");
    check_sorted_merge(19, 97, "dense");

    // Clamped ReLU^2 output-only FP16/BF16 vec4 + scalar + tail boundary (count4 == 256 -> total_work > 256).
    auto check_relu_sqr_typed = [&](int cnt, int off, float clamp_s) {
        const auto in_f = rng.vec(size_t(cnt + off), 2.5f);
        DevBuf<float> d_in(in_f.size()), d_ref_f(static_cast<size_t>(cnt));
        DevBuf<__half> d_ref_h(static_cast<size_t>(cnt)), d_got_h(static_cast<size_t>(cnt + off));
        DevBuf<__nv_bfloat16> d_got_b(static_cast<size_t>(cnt + off));
        d_in.upload(in_f);
        clamped_relu_sqr_f32(d_in.p + off, d_ref_f.p, d_ref_h.p, cnt, clamp_s, nullptr);
        clamped_relu_sqr_f32(d_in.p + off, nullptr, d_got_h.p + off, cnt, clamp_s, nullptr);
        clamped_relu_sqr_f32_to_bf16(d_in.p + off, d_got_b.p + off, cnt, clamp_s, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto ref_f = d_ref_f.download(size_t(cnt));
        const auto ref_h = d_ref_h.download(size_t(cnt));
        const auto got_h_all = d_got_h.download(size_t(cnt + off));
        const auto got_b_all = d_got_b.download(size_t(cnt + off));
        for (int i = 0; i < cnt; ++i) {
            CHECK(__half_as_ushort(got_h_all[size_t(off + i)]) == __half_as_ushort(ref_h[size_t(i)]));
            const __nv_bfloat16 want_b = __float2bfloat16_rn(ref_f[size_t(i)]);
            CHECK(__bfloat16_as_ushort(got_b_all[size_t(off + i)]) == __bfloat16_as_ushort(want_b));
        }
    };
    for (float cs : {0.0f, 5.0f}) {
        check_relu_sqr_typed(1024, 0, cs);
        check_relu_sqr_typed(1027, 0, cs);
        check_relu_sqr_typed(19, 1, cs);
        check_relu_sqr_typed(3, 0, cs);
    }
    std::fprintf(stderr, "nemochonk-cuda: clamped_relu_sqr_f32 output-only FP16/BF16 vec4 + tails bit-exact OK\n");
}

void test_clamped_relu_sqr_grouped() {
    const int n_asg = 12, F = 512, n_slots = 4, group_cap = 3;
    Rng rng;
    const auto vals = rng.vec(size_t(n_asg * F), 6.0f);
    std::vector<__nv_bfloat16> h_in(size_t(n_asg * F));
    for (size_t i = 0; i < vals.size(); ++i) h_in[i] = __float2bfloat16(vals[i]);

    const std::vector<int> counts = {2, 0, 3, 1};
    const std::vector<int> groups = {
        2, 9, -1,
        -1, -1, -1,
        0, 5, 11,
        7, -1, -1,
    };
    const std::vector<uint8_t> active_row = {1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1};

    DevBuf<__nv_bfloat16> d_in(h_in.size());
    DevBuf<__half> d_ref(h_in.size()), d_grp(h_in.size());
    DevBuf<int> d_cnt(counts.size()), d_grps(groups.size());
    d_in.upload(h_in);
    d_cnt.upload(counts);
    d_grps.upload(groups);

    const __half sentinel = __float2half(-123.0f);
    std::vector<__half> init_h(h_in.size(), sentinel);
    d_grp.upload(init_h);

    clamped_relu_sqr_bf16_to_half(d_in.p, d_ref.p, int(h_in.size()), 16.0f, nullptr);
    clamped_relu_sqr_bf16_to_half_grouped(d_in.p, d_grp.p, d_cnt.p, d_grps.p,
                                          n_slots, group_cap, F, 16.0f, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    const auto got_ref = d_ref.download(h_in.size());
    const auto got_grp = d_grp.download(h_in.size());
    for (int a = 0; a < n_asg; ++a) {
        for (int d = 0; d < F; ++d) {
            const size_t idx = size_t(a * F + d);
            const uint16_t exp_bits = active_row[size_t(a)]
                ? *reinterpret_cast<const uint16_t *>(&got_ref[idx])
                : *reinterpret_cast<const uint16_t *>(&sentinel);
            const uint16_t got_bits = *reinterpret_cast<const uint16_t *>(&got_grp[idx]);
            CHECK(got_bits == exp_bits);
        }
    }
    std::fprintf(stderr, "nemochonk-cuda: clamped_relu_sqr_bf16_to_half_grouped OK\n");
}

void test_double_buffered_pinned_upload() {
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    tqllm::NemoChonkPinnedDoubleBuffer stager;
    // Use 2 x 256 KiB pinned slots to exercise coalescing, slot rollover, event fencing, and multi-slot slicing.
    CHECK(stager.init(st, 256 * 1024, 256));
    CHECK(stager.active());

    const std::vector<size_t> sizes = {
        17, 256, 4096, 65535, 131072, 99999, 262144, 777777, 33, 524288, 1048579, 8192
    };
    std::vector<DevBuf<uint8_t>> dev_bufs;
    std::vector<std::vector<uint8_t>> expected;
    dev_bufs.reserve(sizes.size());
    expected.reserve(sizes.size());

    uint64_t seed = 0x9e3779b97f4a7c15ull;
    for (size_t sz : sizes) {
        std::vector<uint8_t> ref(sz);
        for (size_t i = 0; i < sz; ++i) {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            ref[i] = uint8_t((seed * 2685821657736338717ull) >> 56);
        }
        dev_bufs.emplace_back(sz);
        // Copy into a short-lived temporary vector and immediately poison + free it right after stage_copy()
        // to prove event-fenced pinned double-buffering never reads dangling caller buffers.
        {
            std::vector<uint8_t> transient = ref;
            stager.stage_copy(dev_bufs.back().p, transient.data(), sz);
            std::memset(transient.data(), 0xDE, transient.size());
        }
        expected.push_back(std::move(ref));
    }
    CHECK(stager.flush_count > 0 && stager.wait_count > 0);
    stager.flush();
    stager.release();
    CHECK(!stager.active());

    for (size_t k = 0; k < sizes.size(); ++k) {
        const auto got = dev_bufs[k].download(sizes[k]);
        CHECK(got == expected[k]);
    }
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::fprintf(stderr, "nemochonk-cuda: double_buffered_pinned_upload OK\n");
}


// GDP prefill conv (n >= 16, several 16-token tiles): the tile-0 blocks read the incoming conv state while the
// last-tile blocks produced the new one. Old code wrote conv_state from the last tile inside the same kernel, so a
// tile-0 block that ran late read the NEW state and greedy output changed between runs (rc36 determinism bug).
// Check, many times over, that the first tokens always see the incoming state and the stored state is the last
// `hist` raw inputs.
void test_gdp_prefill_conv_state_order() {
    using namespace tqllm::nemochonk_cuda;
    const int H = 24, dk = 128, dv = 64, R = 3, ck = 4, hist = ck - 1;
    const int qd = H * dk, kd = R * H * dk, vd = R * H * dv, ch = qd + kd + vd;
    Rng rng(0x5eed1221ull);
    for (const int n : {17, 34}) {
        const auto qr = rng.vec(size_t(n) * qd, 0.5f), kr = rng.vec(size_t(n) * kd, 0.5f);
        const auto vr = rng.vec(size_t(n) * vd, 0.5f), cw = rng.vec(size_t(ch) * ck, 0.5f);
        const auto st0 = rng.vec(size_t(ch) * hist, 2.0f);
        // CPU reference for the first `hist` tokens (the only ones that read the incoming state).
        std::vector<float> ref(size_t(hist) * ch);
        for (int c = 0; c < ch; ++c) {
            const float * in = c < qd ? qr.data() + c : (c < qd + kd ? kr.data() + (c - qd) : vr.data() + (c - qd - kd));
            const int stride = c < qd ? qd : (c < qd + kd ? kd : vd);
            float st[8];
            for (int j = 0; j < hist; ++j) st[j] = st0[size_t(c) * hist + size_t(j)];
            for (int t = 0; t < hist; ++t) {
                const float x = in[size_t(t) * stride];
                float acc = x * cw[size_t(c) * ck + size_t(hist)];
                for (int j = 0; j < hist; ++j) acc += st[j] * cw[size_t(c) * ck + size_t(j)];
                for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
                st[hist - 1] = x;
                ref[size_t(t) * ch + size_t(c)] = acc / (1.0f + std::exp(-acc));
            }
        }
        DevBuf<float> d_qr(qr.size()), d_kr(kr.size()), d_vr(vr.size()), d_cw(cw.size()), d_cs(st0.size());
        DevBuf<float> d_qa(qr.size()), d_ka(kr.size()), d_va(vr.size());
        d_qr.upload(qr); d_kr.upload(kr); d_vr.upload(vr); d_cw.upload(cw);
        // Busy neighbour: long prefill convs on a higher-priority stream steal SMs while the checked launch runs,
        // as the MoE copy/compute streams do in tqserve, so late tile-0 blocks are likely on the old kernel.
        const int hn = 1024;
        DevBuf<float> h_qr(size_t(hn) * qd), h_kr(size_t(hn) * kd), h_vr(size_t(hn) * vd), h_cs(st0.size());
        DevBuf<float> h_qa(size_t(hn) * qd), h_ka(size_t(hn) * kd), h_va(size_t(hn) * vd);
        int lo = 0, hi = 0;
        CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess);
        cudaStream_t s_chk = nullptr, s_hog = nullptr;
        CHECK(cudaStreamCreateWithPriority(&s_chk, cudaStreamNonBlocking, lo) == cudaSuccess);
        CHECK(cudaStreamCreateWithPriority(&s_hog, cudaStreamNonBlocking, hi) == cudaSuccess);
        int bad = 0;
        const int iters = 400;
        for (int it = 0; it < iters && bad == 0; ++it) {
            d_cs.upload(st0);
            // cudaMemcpy from pageable memory may return before the DMA lands, and s_chk / s_hog do not wait for it.
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            gdp_conv1d_silu(h_qr.p, h_kr.p, h_vr.p, d_cw.p, h_cs.p, h_qa.p, h_ka.p, h_va.p, H, dk, dv, R, ck, hn, s_hog);
            gdp_conv1d_silu(d_qr.p, d_kr.p, d_vr.p, d_cw.p, d_cs.p, d_qa.p, d_ka.p, d_va.p, H, dk, dv, R, ck, n, s_chk);
            for (int k = 0; k < 3; ++k)
                gdp_conv1d_silu(h_qr.p, h_kr.p, h_vr.p, d_cw.p, h_cs.p, h_qa.p, h_ka.p, h_va.p, H, dk, dv, R, ck, hn, s_hog);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto qa = d_qa.download(size_t(hist) * qd), ka = d_ka.download(size_t(hist) * kd);
            const auto va = d_va.download(size_t(hist) * vd);
            for (int t = 0; t < hist; ++t) {
                for (int c = 0; c < ch; ++c) {
                    const float g = c < qd ? qa[size_t(t) * qd + c]
                                           : (c < qd + kd ? ka[size_t(t) * kd + (c - qd)] : va[size_t(t) * vd + (c - qd - kd)]);
                    if (std::fabs(g - ref[size_t(t) * ch + size_t(c)]) > 1e-4f) ++bad;
                }
            }
        }
        CHECK(cudaStreamDestroy(s_chk) == cudaSuccess);
        CHECK(cudaStreamDestroy(s_hog) == cudaSuccess);
        const auto cs = d_cs.download(st0.size());
        for (int c = 0; c < ch; ++c) {
            const float * in = c < qd ? qr.data() + c : (c < qd + kd ? kr.data() + (c - qd) : vr.data() + (c - qd - kd));
            const int stride = c < qd ? qd : (c < qd + kd ? kd : vd);
            for (int j = 0; j < hist; ++j) {
                if (cs[size_t(c) * hist + size_t(j)] != in[size_t(n - hist + j) * stride]) ++bad;
            }
        }
        std::fprintf(stderr, "nemochonk-cuda: GDP prefill conv state order n=%d: %d mismatches\n", n, bad);
        CHECK(bad == 0);
    }
}
void test_dsa_dpos_graph_parity() {
    using namespace tqllm::nemochonk_cuda;
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    Rng rng(0x311D059ull);

    auto run_case = [&](int seq_before, int stride, int n_tok, int n_head, int head_dim, int idx_h, int idx_d,
                        int top_k) {
        const float scale = 1.0f / std::sqrt(float(head_dim));
        const auto kv_k = rng.vec(size_t(stride) * size_t(head_dim), 0.25f);
        const auto kv_v = rng.vec(size_t(stride) * size_t(head_dim), 0.25f);
        const auto kv_ik = rng.vec(size_t(stride) * size_t(idx_d), 0.25f);
        const auto k_new0 = rng.vec(size_t(n_tok) * size_t(head_dim), 0.25f);
        const auto v_new0 = rng.vec(size_t(n_tok) * size_t(head_dim), 0.25f);
        const auto ik_new0 = rng.vec(size_t(n_tok) * size_t(idx_d), 0.25f);
        const auto k_new1 = rng.vec(size_t(n_tok) * size_t(head_dim), 0.25f);
        const auto v_new1 = rng.vec(size_t(n_tok) * size_t(head_dim), 0.25f);
        const auto ik_new1 = rng.vec(size_t(n_tok) * size_t(idx_d), 0.25f);
        const auto q = rng.vec(size_t(n_tok) * size_t(n_head) * size_t(head_dim), 0.25f);
        const auto iq = rng.vec(size_t(n_tok) * size_t(idx_h) * size_t(idx_d), 0.25f);
        const auto iw = rng.vec(size_t(n_tok) * size_t(idx_h), 0.25f);
        std::vector<float> k_sc(size_t(stride), 1.0f);

        std::vector<__nv_bfloat16> h_kc(kv_k.size()), h_vc(kv_v.size()), h_ikc(kv_ik.size());
        for (size_t i = 0; i < kv_k.size(); ++i) {
            h_kc[i] = __float2bfloat16(kv_k[i]);
            h_vc[i] = __float2bfloat16(kv_v[i]);
        }
        for (size_t i = 0; i < kv_ik.size(); ++i) h_ikc[i] = __float2bfloat16(kv_ik[i]);

        // Reference run with explicit host pos at seq_before + n_tok (second replay step).
        const int pos0 = seq_before;
        const int pos1 = seq_before + n_tok;
        DevBuf<__nv_bfloat16> ref_kc(h_kc.size()), ref_vc(h_vc.size()), ref_ikc(h_ikc.size());
        DevBuf<float> ref_kn(k_new0.size()), ref_vn(v_new0.size()), ref_ikn(ik_new0.size());
        DevBuf<float> ref_q(q.size()), ref_iq(iq.size()), ref_iw(iw.size());
        DevBuf<float> ref_scores(size_t(n_tok) * size_t(stride));
        DevBuf<uint32_t> ref_scr(size_t(n_tok) * size_t(kDsaTopkScratchStride));
        DevBuf<int> ref_topk(size_t(n_tok) * size_t(top_k));
        DevBuf<float> ref_out_d(q.size()), ref_out_s(q.size());
        const size_t split_n = size_t(n_tok) * size_t(kDsaMqaMaxSplits) * size_t(n_head) * size_t(kDsaMqaSplitStride);
        DevBuf<float> ref_split(split_n), g_split(split_n);
        ref_kc.upload(h_kc); ref_vc.upload(h_vc); ref_ikc.upload(h_ikc);
        ref_q.upload(q); ref_iq.upload(iq); ref_iw.upload(iw);

        ref_kn.upload(k_new0); ref_vn.upload(v_new0); ref_ikn.upload(ik_new0);
        dsa_kv_write(ref_kn.p, ref_vn.p, ref_ikn.p, ref_kc.p, ref_vc.p, ref_ikc.p,
                     head_dim, idx_d, pos0, n_tok, st);
        // st is non-blocking: upload()'s cudaMemcpy does not wait for the pos0 write still reading ref_kn
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        ref_kn.upload(k_new1); ref_vn.upload(v_new1); ref_ikn.upload(ik_new1);
        dsa_kv_write(ref_kn.p, ref_vn.p, ref_ikn.p, ref_kc.p, ref_vc.p, ref_ikc.p,
                     head_dim, idx_d, pos1, n_tok, st);
        dsa_indexer_topk(ref_iq.p, ref_iw.p, ref_ikc.p, ref_scores.p, ref_topk.p,
                         idx_h, idx_d, pos1, n_tok, top_k, st, ref_scr.p);
        dsa_dense_mqa(ref_q.p, ref_kc.p, ref_vc.p, ref_out_d.p, n_head, head_dim, pos1, n_tok, scale, st, ref_split.p);
        dsa_sparse_mqa(ref_q.p, ref_kc.p, ref_vc.p, ref_topk.p, ref_out_s.p,
                       n_head, head_dim, pos1, n_tok, top_k, scale, st, ref_split.p);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        // Captured CUDA Graph using d_pos replayed twice (pos0 then pos1) with updated *d_pos.
        DevBuf<__nv_bfloat16> g_kc(h_kc.size()), g_vc(h_vc.size()), g_ikc(h_ikc.size());
        DevBuf<float> g_kn(k_new0.size()), g_vn(v_new0.size()), g_ikn(ik_new0.size());
        DevBuf<float> g_q(q.size()), g_iq(iq.size()), g_iw(iw.size());
        DevBuf<float> g_scores(size_t(n_tok) * size_t(stride));
        DevBuf<uint32_t> g_scr(size_t(n_tok) * size_t(kDsaTopkScratchStride));
        DevBuf<int> g_topk(size_t(n_tok) * size_t(top_k)), d_pos(1);
        DevBuf<float> g_out_d(q.size()), g_out_s(q.size());
        g_kc.upload(h_kc); g_vc.upload(h_vc); g_ikc.upload(h_ikc);
        g_q.upload(q); g_iq.upload(iq); g_iw.upload(iw);

        const int force_mb = stride > 4096 ? 1 : 0;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        dsa_kv_write(g_kn.p, g_vn.p, g_ikn.p, g_kc.p, g_vc.p, g_ikc.p,
                     head_dim, idx_d, 0, n_tok, st, d_pos.p);
        dsa_indexer_topk(g_iq.p, g_iw.p, g_ikc.p, g_scores.p, g_topk.p,
                         idx_h, idx_d, 0, n_tok, top_k, st, g_scr.p, d_pos.p, stride, force_mb);
        dsa_dense_mqa(g_q.p, g_kc.p, g_vc.p, g_out_d.p, n_head, head_dim, 0, n_tok, scale, st, g_split.p,
                      d_pos.p);
        dsa_sparse_mqa(g_q.p, g_kc.p, g_vc.p, g_topk.p, g_out_s.p, n_head, head_dim, 0, n_tok, top_k, scale, st,
                       g_split.p, d_pos.p);
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess);
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);

        d_pos.upload({pos0});
        g_kn.upload(k_new0); g_vn.upload(v_new0); g_ikn.upload(ik_new0);
        CHECK(cudaGraphLaunch(exec, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        d_pos.upload({pos1});
        g_kn.upload(k_new1); g_vn.upload(v_new1); g_ikn.upload(ik_new1);
        CHECK(cudaGraphLaunch(exec, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
        CHECK(cudaGraphDestroy(graph) == cudaSuccess);

        CHECK(ref_topk.download(size_t(n_tok) * size_t(top_k)) == g_topk.download(size_t(n_tok) * size_t(top_k)));
        CHECK(max_diff(ref_out_d.download(q.size()), g_out_d.download(q.size())) == 0.0);
        CHECK(max_diff(ref_out_s.download(q.size()), g_out_s.download(q.size())) == 0.0);
    };

    run_case(/*seq_before=*/20, /*stride=*/64, /*n_tok=*/1, /*n_head=*/16, /*head_dim=*/256, /*idx_h=*/8, /*idx_d=*/128,
             /*top_k=*/8);
    run_case(/*seq_before=*/5000, /*stride=*/8192, /*n_tok=*/4, /*n_head=*/16, /*head_dim=*/256, /*idx_h=*/8,
             /*idx_d=*/128, /*top_k=*/32);
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::fprintf(stderr, "nemochonk-cuda: DSA d_pos graph capture+replay parity (1b + mb) OK\n");
}

void test_nvfp4g_load_parity_with_dense_requant() {
    constexpr int rows = 128;
    constexpr int cols = 256;
    Rng rng{0x517cc1b727220a95ull};
    std::vector<float> w_f32 = rng.vec(size_t(rows) * size_t(cols), 1.5f);
    // Exercise varying row scales and sub-threshold negative values (-0.0 sign preservation).
    for (int r = 0; r < rows; ++r) {
        const float row_scale = (r == 0) ? 0.0f : (r % 7 == 0 ? 1e-4f : float((r % 5) + 1) * 0.5f);
        for (int c = 0; c < cols; ++c) w_f32[size_t(r) * size_t(cols) + size_t(c)] *= row_scale;
        if (r > 0) w_f32[size_t(r) * size_t(cols)] = -1e-6f;
    }
    const auto bf16_raw = nemochonk_test::to_bf16_bytes(w_f32);

    struct DevPool {
        std::vector<void *> ptrs;
        ~DevPool() {
            for (void * p : ptrs) cudaFree(p);
        }
        void * alloc(size_t n) {
            void * p = nullptr;
            CHECK(cudaMalloc(&p, std::max<size_t>(n, 16u)) == cudaSuccess);
            ptrs.push_back(p);
            return p;
        }
    } pool;

    auto alloc_fn = [&](size_t bytes) -> void * { return pool.alloc(bytes); };
    auto upload_fn = [&](const void * host, size_t bytes) -> const void * {
        void * p = pool.alloc(bytes);
        if (bytes > 0) CHECK(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        return p;
    };

    Mat m_req = load_dense_requant(bf16_raw.data(), GGML_BF16, rows, cols, /*dst_fmt=*/2, alloc_fn, nullptr);
    const WeightFormat * fmt_4g = weight_format(GGML_NVFP4G);
    CHECK(fmt_4g != nullptr);
    const size_t w_bytes = size_t(rows) * size_t(cols) / 2u;
    const size_t aux_bytes = size_t(rows) * (size_t(cols) / 16u + 4u);
    std::vector<uint8_t> w_req(w_bytes), w_ld(w_bytes), a_req(aux_bytes), a_ld(aux_bytes);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaMemcpy(w_req.data(), m_req.p, w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(a_req.data(), m_req.aux, aux_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    Mat m_ld = fmt_4g->load(nemochonk_test::nvfp4g_blocks(w_req, a_req, rows, cols), rows, cols, upload_fn, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    CHECK(m_req.type == 1018u && m_ld.type == 1018u);
    CHECK(m_req.fmt == m_ld.fmt);
    CHECK(m_req.rows == rows && m_req.cols == cols && m_ld.rows == rows && m_ld.cols == cols);

    CHECK(cudaMemcpy(w_ld.data(), m_ld.p, w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(a_ld.data(), m_ld.aux, aux_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(w_req == w_ld);
    CHECK(a_req == a_ld);

    // The same products: a few columns, then a prompt-sized batch on the tiled layout.
    constexpr int n_tok = 160;
    const auto x_f = rng.vec(size_t(n_tok) * size_t(cols), 0.5f);
    std::vector<__half> x_h(x_f.size());
    for (size_t i = 0; i < x_f.size(); ++i) x_h[i] = __float2half(x_f[i]);
    DevBuf<__half> d_x(x_h.size());
    d_x.upload(x_h);
    const size_t y_n = size_t(n_tok) * size_t(rows);
    DevBuf<float> d_y_req(y_n), d_y_ld(y_n);
    m_req.fmt->matvec_f32(m_req, d_x.p, d_y_req.p, 4, nullptr);
    m_ld.fmt->matvec_f32(m_ld, d_x.p, d_y_ld.p, 4, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(d_y_req.download(4u * size_t(rows)) == d_y_ld.download(4u * size_t(rows)));
    if (tqllm::has_mma_m16n8()) {
        CHECK(tile_dense(m_req) && tile_dense(m_ld));
        CHECK(m_req.fmt->gemm_f32(m_req, d_x.p, d_y_req.p, n_tok, nullptr));
        CHECK(m_ld.fmt->gemm_f32(m_ld, d_x.p, d_y_ld.p, n_tok, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto y_req = d_y_req.download(y_n);
        CHECK(y_req == d_y_ld.download(y_n));
        // and the products are right: every row uses its own global scale
        double err = 0.0, ref = 0.0;
        for (int t = 0; t < n_tok; ++t) {
            for (int r = 0; r < rows; ++r) {
                double y = 0.0;
                for (int c = 0; c < cols; ++c) y += double(w_f32[size_t(r) * cols + c]) * double(x_f[size_t(t) * cols + c]);
                const double d = double(y_req[size_t(t) * rows + r]) - y;
                err += d * d; ref += y * y;
            }
        }
        CHECK(std::sqrt(err / ref) < 0.15);
    }

    std::fprintf(stderr, "nemochonk-cuda: stored GGML_NVFP4G w+aux byte parity with load_dense_requant(dst_fmt=2) OK\n");
}

void test_gdp_smem_prefill_parity() {
    Rng rng{0x6d9371235a4b1f09ull};
    constexpr int dk = 128, dv = 64;

    auto run_case = [&](int H, int R, int n, float decay_min, bool v_hr, bool b_hr,
                        bool null_out, int align_q, int align_k, bool pos_head0 = false) {
        const size_t q_n = size_t(n) * size_t(H) * dk;
        const size_t k_n = size_t(n) * size_t(R) * size_t(H) * dk;
        const size_t v_n = size_t(n) * size_t(R) * size_t(H) * dv;
        const size_t g_n = size_t(n) * size_t(H) * dv;
        const size_t a_n = size_t(n) * size_t(H);
        const size_t b_n = size_t(n) * size_t(R) * size_t(H);
        const size_t s_n = size_t(H) * dk * dv;

        const auto q = rng.vec(q_n, 0.35f);
        const auto k = rng.vec(k_n, 0.35f);
        const auto v = rng.vec(v_n, 0.35f);
        const auto gate = rng.vec(g_n, 0.4f);
        auto alpha = rng.vec(a_n, 1.5f);
        if (decay_min < 0.0f) {
            for (size_t i = 0; i < alpha.size(); ++i) alpha[i] += (i % 5 == 0) ? 14.0f : 0.2f;
        }
        const auto beta = rng.vec(b_n, 0.6f);
        auto ssm_a = rng.vec(size_t(H), 0.4f);
        for (float & x : ssm_a) x = -std::exp(x);
        if (pos_head0 && H > 0) ssm_a[0] = 0.8f;  // exercises 0.0f upper clamp when decay_min < 0
        const auto dt_bias = rng.vec(size_t(H), 0.25f);
        auto ssm_norm = rng.vec(size_t(H) * dv, 0.1f);
        for (float & x : ssm_norm) x += 1.0f;
        const auto s_init = rng.vec(s_n, 0.2f);

        DevBuf<float> d_q(q_n + size_t(align_q)), d_k(k_n + size_t(align_k)), d_v(v_n), d_g(g_n);
        DevBuf<float> d_al(a_n), d_be(b_n), d_a{size_t(H)}, d_dt{size_t(H)}, d_sn{size_t(H) * dv};
        DevBuf<float> d_s_got(s_n), d_s_ref(s_n), d_o_got(g_n), d_o_ref(g_n);
        if (align_q > 0) {
            std::vector<float> qp_buf(q_n + size_t(align_q), 0.0f);
            std::memcpy(qp_buf.data() + align_q, q.data(), q_n * sizeof(float));
            d_q.upload(qp_buf);
        } else {
            d_q.upload(q);
        }
        if (align_k > 0) {
            std::vector<float> kp_buf(k_n + size_t(align_k), 0.0f);
            std::memcpy(kp_buf.data() + align_k, k.data(), k_n * sizeof(float));
            d_k.upload(kp_buf);
        } else {
            d_k.upload(k);
        }
        d_v.upload(v); d_g.upload(gate); d_al.upload(alpha); d_be.upload(beta);
        d_a.upload(ssm_a); d_dt.upload(dt_bias); d_sn.upload(ssm_norm);
        d_s_got.upload(s_init);
        d_s_ref.upload(s_init);

        // When null_out && align_q > 0, pass a misaligned non-null q_act to verify q_act/gate/ssm_norm are never touched.
        const float * qp = (null_out && align_q == 0) ? nullptr : (d_q.p + align_q);
        const float * kp = d_k.p + align_k;
        const float * snp = null_out ? nullptr : d_sn.p;
        float * out_got = null_out ? nullptr : d_o_got.p;

        gdp_recurrence_mamba2(qp, kp, d_v.p, null_out ? nullptr : d_g.p, d_al.p, d_be.p,
                              d_a.p, d_dt.p, snp, d_s_got.p, out_got,
                              H, dk, dv, R, decay_min, 1e-5f, n, nullptr, v_hr, b_hr);

        for (int t = 0; t < n; ++t) {
            gdp_recurrence_mamba2(null_out ? nullptr : (d_q.p + align_q + size_t(t) * size_t(H) * dk),
                                  kp + size_t(t) * size_t(R) * size_t(H) * dk,
                                  d_v.p + size_t(t) * size_t(R) * size_t(H) * dv,
                                  null_out ? nullptr : (d_g.p + size_t(t) * size_t(H) * dv),
                                  d_al.p + size_t(t) * size_t(H),
                                  d_be.p + size_t(t) * size_t(R) * size_t(H),
                                  d_a.p, d_dt.p, snp, d_s_ref.p,
                                  null_out ? nullptr : (d_o_ref.p + size_t(t) * size_t(H) * dv),
                                  H, dk, dv, R, decay_min, 1e-5f, 1, nullptr, v_hr, b_hr);
        }
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        const auto s_got = d_s_got.download(s_n);
        const auto s_ref = d_s_ref.download(s_n);
        for (float x : s_got) CHECK(std::isfinite(x));
        const bool s_eq = (std::memcmp(s_ref.data(), s_got.data(), s_n * sizeof(float)) == 0);
        bool o_eq = true;
        double do_d = 0.0;
        if (!null_out) {
            const auto o_got = d_o_got.download(g_n);
            const auto o_ref = d_o_ref.download(g_n);
            for (float x : o_got) CHECK(std::isfinite(x));
            o_eq = (std::memcmp(o_ref.data(), o_got.data(), g_n * sizeof(float)) == 0);
            if (!o_eq) do_d = max_diff(o_ref, o_got);
        }
        if (!s_eq || !o_eq) {
            std::fprintf(stderr, "GDP prefill FAIL H=%d R=%d n=%d dmin=%.1f v_hr=%d b_hr=%d null=%d aq=%d ak=%d ds=%.7f do=%.7f\n",
                         H, R, n, decay_min, int(v_hr), int(b_hr), int(null_out), align_q, align_k, max_diff(s_ref, s_got), do_d);
        }
        CHECK(s_eq && o_eq);
    };

    run_case(/*H=*/24, /*R=*/3, /*n=*/3,  /*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);
    run_case(/*H=*/24, /*R=*/3, /*n=*/4,  /*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);
    run_case(/*H=*/40, /*R=*/3, /*n=*/5,  /*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);
    run_case(/*H=*/24, /*R=*/3, /*n=*/5,  /*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/false, /*null=*/true,  /*aq=*/1, /*ak=*/0);
    run_case(/*H=*/40, /*R=*/3, /*n=*/8,  /*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);
    run_case(/*H=*/8,  /*R=*/3, /*n=*/16, /*decay_min=*/-1.0f,  /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0, /*pos_h0=*/true);
    run_case(/*H=*/40, /*R=*/3, /*n=*/17, /*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);
    run_case(/*H=*/8,  /*R=*/3, /*n=*/31, /*decay_min=*/-20.0f, /*v_hr=*/false, /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);
    run_case(/*H=*/40, /*R=*/3, /*n=*/512,/*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);
    run_case(/*H=*/16, /*R=*/3, /*n=*/19, /*decay_min=*/-20.0f, /*v_hr=*/true,  /*b_hr=*/false, /*null=*/true,  /*aq=*/1, /*ak=*/0);
    run_case(/*H=*/8,  /*R=*/3, /*n=*/17, /*decay_min=*/0.0f,   /*v_hr=*/false, /*b_hr=*/false, /*null=*/false, /*aq=*/1, /*ak=*/0);
    run_case(/*H=*/8,  /*R=*/3, /*n=*/17, /*decay_min=*/0.0f,   /*v_hr=*/false, /*b_hr=*/false, /*null=*/false, /*aq=*/0, /*ak=*/1);
    run_case(/*H=*/4,  /*R=*/2, /*n=*/17, /*decay_min=*/-1.0f,  /*v_hr=*/true,  /*b_hr=*/true,  /*null=*/false, /*aq=*/0, /*ak=*/0);

    // Verify NaN in alpha_raw is preserved (not silently clamped by fmaxf) while other heads stay finite.
    {
        constexpr int H = 4, R = 3, n = 16;
        auto alpha = rng.vec(size_t(n) * H, 0.5f);
        alpha[size_t(5) * H + 1] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> ssm_a(H, -1.0f), dt_b(H, 0.0f), sn(size_t(H) * dv, 1.0f);
        DevBuf<float> d_q(size_t(n) * H * dk), d_k(size_t(n) * R * H * dk), d_v(size_t(n) * R * H * dv);
        DevBuf<float> d_g(size_t(n) * H * dv), d_al(alpha.size()), d_be(size_t(n) * R * H);
        DevBuf<float> d_a{size_t(H)}, d_dt{size_t(H)}, d_sn{size_t(H) * dv}, d_s(size_t(H) * dk * dv), d_o(size_t(n) * H * dv);
        d_q.upload(rng.vec(size_t(n) * H * dk, 0.2f));
        d_k.upload(rng.vec(size_t(n) * R * H * dk, 0.2f));
        d_v.upload(rng.vec(size_t(n) * R * H * dv, 0.2f));
        d_g.upload(rng.vec(size_t(n) * H * dv, 0.2f));
        d_al.upload(alpha);
        d_be.upload(rng.vec(size_t(n) * R * H, 0.2f));
        d_a.upload(ssm_a); d_dt.upload(dt_b); d_sn.upload(sn);
        d_s.upload(rng.vec(size_t(H) * dk * dv, 0.2f));
        gdp_recurrence_mamba2(d_q.p, d_k.p, d_v.p, d_g.p, d_al.p, d_be.p, d_a.p, d_dt.p, d_sn.p,
                              d_s.p, d_o.p, H, dk, dv, R, -20.0f, 1e-5f, n, nullptr, true, true);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto s_nan = d_s.download(size_t(H) * dk * dv);
        for (int h = 0; h < H; ++h) {
            const float sample = s_nan[size_t(h) * dk * dv];
            if (h == 1) CHECK(std::isnan(sample));
            else CHECK(std::isfinite(sample));
        }
    }

    // Verify strided zero-copy fused [q, k, v, g] input (qkv_in_stride > 0, gate_row_stride > 0) matches split_4_f32 bitwise
    // across register-resident (n=2), verify-sized SMEM (n=5), and multi-chunk prefill SMEM (n=19) paths.
    for (int n : {2, 5, 19}) {
        constexpr int H = 4, R = 3, conv_k = 4;
        const int qd = H * dk, kd = R * H * dk, vd = R * H * dv, gd = H * dv;
        const int stride = qd + kd + vd + gd;
        const int conv_c = qd + kd + vd;
        const auto fused = rng.vec(size_t(n) * size_t(stride), 0.35f);
        const auto cw = rng.vec(size_t(conv_c) * conv_k, 0.3f);
        const auto cs0 = rng.vec(size_t(conv_c) * (conv_k - 1), 0.25f);
        const auto al = rng.vec(size_t(n) * H, 0.4f);
        const auto be = rng.vec(size_t(n) * R * H, 0.4f);
        std::vector<float> sa(H, -0.8f), dt(H, 0.1f), sn(size_t(H) * dv, 1.05f);
        const auto s0 = rng.vec(size_t(H) * dk * dv, 0.2f);

        DevBuf<float> d_fus(fused.size()), d_cw(cw.size());
        DevBuf<float> d_qr(size_t(n) * qd), d_kr(size_t(n) * kd), d_vr(size_t(n) * vd), d_gr(size_t(n) * gd);
        DevBuf<float> d_cs_ref(cs0.size()), d_cs_str(cs0.size());
        DevBuf<float> d_qa_r(size_t(n) * qd), d_ka_r(size_t(n) * kd), d_va_r(size_t(n) * vd);
        DevBuf<float> d_qa_s(size_t(n) * qd), d_ka_s(size_t(n) * kd), d_va_s(size_t(n) * vd);
        DevBuf<float> d_al(al.size()), d_be(be.size()), d_sa(H), d_dt(H), d_sn(sn.size());
        DevBuf<float> d_s_ref(s0.size()), d_s_str(s0.size()), d_o_ref(size_t(n) * gd), d_o_str(size_t(n) * gd);
        d_fus.upload(fused); d_cw.upload(cw); d_cs_ref.upload(cs0); d_cs_str.upload(cs0);
        d_al.upload(al); d_be.upload(be); d_sa.upload(sa); d_dt.upload(dt); d_sn.upload(sn);
        d_s_ref.upload(s0); d_s_str.upload(s0);

        split_4_f32(d_fus.p, d_qr.p, qd, d_kr.p, kd, d_vr.p, vd, d_gr.p, gd, n, nullptr);
        gdp_conv1d_silu(d_qr.p, d_kr.p, d_vr.p, d_cw.p, d_cs_ref.p, d_qa_r.p, d_ka_r.p, d_va_r.p, H, dk, dv, R, conv_k, n, nullptr);
        gdp_recurrence_mamba2(d_qa_r.p, d_ka_r.p, d_va_r.p, d_gr.p, d_al.p, d_be.p, d_sa.p, d_dt.p, d_sn.p,
                              d_s_ref.p, d_o_ref.p, H, dk, dv, R, -20.0f, 1e-5f, n, nullptr, true, true);

        gdp_conv1d_silu(d_fus.p, d_fus.p + qd, d_fus.p + qd + kd, d_cw.p, d_cs_str.p, d_qa_s.p, d_ka_s.p, d_va_s.p,
                        H, dk, dv, R, conv_k, n, nullptr, stride);
        gdp_recurrence_mamba2(d_qa_s.p, d_ka_s.p, d_va_s.p, d_fus.p + qd + kd + vd, d_al.p, d_be.p, d_sa.p, d_dt.p, d_sn.p,
                              d_s_str.p, d_o_str.p, H, dk, dv, R, -20.0f, 1e-5f, n, nullptr, true, true, stride);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        CHECK(d_cs_ref.download(cs0.size()) == d_cs_str.download(cs0.size()));
        CHECK(d_qa_r.download(size_t(n) * qd) == d_qa_s.download(size_t(n) * qd));
        CHECK(d_ka_r.download(size_t(n) * kd) == d_ka_s.download(size_t(n) * kd));
        CHECK(d_va_r.download(size_t(n) * vd) == d_va_s.download(size_t(n) * vd));
        CHECK(d_s_ref.download(s0.size()) == d_s_str.download(s0.size()));
        CHECK(d_o_ref.download(size_t(n) * gd) == d_o_str.download(size_t(n) * gd));

        // Also verify gdp_out == nullptr with gate_row_stride > 0 leaves state bitwise identical.
        d_s_ref.upload(s0); d_s_str.upload(s0);
        gdp_recurrence_mamba2(d_qa_r.p, d_ka_r.p, d_va_r.p, nullptr, d_al.p, d_be.p, d_sa.p, d_dt.p, d_sn.p,
                              d_s_ref.p, nullptr, H, dk, dv, R, -20.0f, 1e-5f, n, nullptr, true, true, 0);
        gdp_recurrence_mamba2(d_qa_s.p, d_ka_s.p, d_va_s.p, nullptr, d_al.p, d_be.p, d_sa.p, d_dt.p, d_sn.p,
                              d_s_str.p, nullptr, H, dk, dv, R, -20.0f, 1e-5f, n, nullptr, true, true, stride);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_s_ref.download(s0.size()) == d_s_str.download(s0.size()));
    }
    // Generic (dk != 128 || dv != 64) strided zero-copy parity + conv_k != 4 fallback check.
    {
        constexpr int H = 2, gdk = 32, gdv = 16, R = 2, conv_k = 3, n = 19;
        const int qd = H * gdk, kd = R * H * gdk, vd = R * H * gdv, gd = H * gdv;
        const int stride = qd + kd + vd + gd;
        const int conv_c = qd + kd + vd;
        const auto fused = rng.vec(size_t(n) * size_t(stride), 0.35f);
        const auto cw = rng.vec(size_t(conv_c) * conv_k, 0.3f);
        const auto cs0 = rng.vec(size_t(conv_c) * (conv_k - 1), 0.25f);
        const auto al = rng.vec(size_t(n) * H, 0.4f);
        const auto be = rng.vec(size_t(n) * R * H, 0.4f);
        std::vector<float> sa(H, -0.8f), dt(H, 0.1f), sn(size_t(H) * gdv, 1.05f);
        const auto s0 = rng.vec(size_t(H) * gdk * gdv, 0.2f);
        DevBuf<float> d_fus(fused.size()), d_cw(cw.size());
        DevBuf<float> d_qr(size_t(n) * qd), d_kr(size_t(n) * kd), d_vr(size_t(n) * vd), d_gr(size_t(n) * gd);
        DevBuf<float> d_cs_ref(cs0.size()), d_cs_str(cs0.size());
        DevBuf<float> d_qa_r(size_t(n) * qd), d_ka_r(size_t(n) * kd), d_va_r(size_t(n) * vd);
        DevBuf<float> d_qa_s(size_t(n) * qd), d_ka_s(size_t(n) * kd), d_va_s(size_t(n) * vd);
        DevBuf<float> d_al(al.size()), d_be(be.size()), d_sa(H), d_dt(H), d_sn(sn.size());
        DevBuf<float> d_s_ref(s0.size()), d_s_str(s0.size()), d_o_ref(size_t(n) * gd), d_o_str(size_t(n) * gd);
        d_fus.upload(fused); d_cw.upload(cw); d_cs_ref.upload(cs0); d_cs_str.upload(cs0);
        d_al.upload(al); d_be.upload(be); d_sa.upload(sa); d_dt.upload(dt); d_sn.upload(sn);
        d_s_ref.upload(s0); d_s_str.upload(s0);
        split_4_f32(d_fus.p, d_qr.p, qd, d_kr.p, kd, d_vr.p, vd, d_gr.p, gd, n, nullptr);
        gdp_conv1d_silu(d_qr.p, d_kr.p, d_vr.p, d_cw.p, d_cs_ref.p, d_qa_r.p, d_ka_r.p, d_va_r.p, H, gdk, gdv, R, conv_k, n, nullptr);
        gdp_recurrence_mamba2(d_qa_r.p, d_ka_r.p, d_va_r.p, d_gr.p, d_al.p, d_be.p, d_sa.p, d_dt.p, d_sn.p,
                              d_s_ref.p, d_o_ref.p, H, gdk, gdv, R, -20.0f, 1e-5f, n, nullptr, true, true);
        gdp_conv1d_silu(d_fus.p, d_fus.p + qd, d_fus.p + qd + kd, d_cw.p, d_cs_str.p, d_qa_s.p, d_ka_s.p, d_va_s.p,
                        H, gdk, gdv, R, conv_k, n, nullptr, stride);
        gdp_recurrence_mamba2(d_qa_s.p, d_ka_s.p, d_va_s.p, d_fus.p + qd + kd + vd, d_al.p, d_be.p, d_sa.p, d_dt.p, d_sn.p,
                              d_s_str.p, d_o_str.p, H, gdk, gdv, R, -20.0f, 1e-5f, n, nullptr, true, true, stride);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_cs_ref.download(cs0.size()) == d_cs_str.download(cs0.size()));
        CHECK(d_s_ref.download(s0.size()) == d_s_str.download(s0.size()));
        CHECK(d_o_ref.download(size_t(n) * gd) == d_o_str.download(size_t(n) * gd));
    }
    std::fprintf(stderr, "nemochonk-cuda: GDP half-warp B=16 prefill parity (3/4/5/8/16/17/31/512/bit-exact/clamp/NaN/null_out/unaligned/R=2/strided/generic) OK\n");
}

void test_super_work_arena_a8_and_d2h_stream() {
    cudaStream_t st = nullptr, cp_st = nullptr, d2h_st = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&cp_st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&d2h_st, cudaStreamNonBlocking) == cudaSuccess);
    NemoChonkCuda::SuperStageCache sw_cache;

    const WeightFormat * fq2 = weight_format(GGML_FITQ2_EXPS);
    CHECK(fq2 != nullptr && fq2->a8_act_bytes(256, 64) > 0);

    // 1) Arena whole_a8 + want_cpu_stage=true + n_subs=2: skips whole_lat_h/d_batch_xh, allocates both stage slots,
    //    and ~NemoChonkSuperWork() drains an un-fenced async D2H copy on d2h_st even with in_vram_streams=true.
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        sp.allocate(/*tokens=*/64, /*chunk=*/32, /*H=*/512, /*S=*/3, /*L=*/256, /*E=*/16, /*K=*/2,
                    st, cp_st, d2h_st, sw_cache, /*scr_half=*/0, /*max_expert_slot_bytes=*/0,
                    /*in_vram_streams=*/true, /*want_cpu_stage=*/true, nullptr, /*n_subs=*/2,
                    /*allow_streams_alt=*/false, /*local_ranks=*/1, fq2);
        CHECK(sp.whole_a8.q != nullptr && sp.whole_a8.amax != nullptr);
        CHECK(sp.whole_lat_h == nullptr && sp.d_batch_xh == nullptr);
        CHECK(sp.async_mpre_d2h);
        CHECK(sp.d_ids_stage[0] != nullptr && sp.d_ids_stage[1] != nullptr);
        CHECK(sp.d_lat_h_stage[0] != nullptr && sp.d_lat_h_stage[1] != nullptr);
        CHECK(sp.d_ids_stage[0] != sp.d_ids_stage[1] && sp.d_lat_h_stage[0] != sp.d_lat_h_stage[1]);

        std::fill_n(sp.pinned_ids, 64, 0x55555555);
        CHECK(cudaMemsetAsync(sp.d_ids_stage[1], 0x2A, size_t(32) * 2u * sizeof(int), st) == cudaSuccess);
        sp.mpre_ready[1].record(st, "test mpre ready");
        sp.mpre_ready[1].before(d2h_st, "test mpre ready");
        // Intentionally omit mpre_d2h[1].record so ~NemoChonkSuperWork()'s d2h_stream sync must drain this copy.
        CHECK(cudaMemcpyAsync(sp.pinned_ids, sp.d_ids_stage[1], size_t(32) * 2u * sizeof(int),
                              cudaMemcpyDeviceToHost, d2h_st) == cudaSuccess);
    }
    CHECK(cudaStreamQuery(d2h_st) == cudaSuccess);
    for (int i = 0; i < 64; ++i) CHECK(sw_cache.pinned_ids.data()[i] == 0x2A2A2A2A);

    // 2) Arena whole_a8 + want_cpu_stage=false: skips d_lat_h_stage.
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        sp.allocate(64, 32, 512, 3, 256, 16, 2, st, cp_st, d2h_st, sw_cache, 0, 0, true, false, nullptr, 2, false, 1, fq2);
        CHECK(sp.whole_a8.q != nullptr && sp.whole_lat_h == nullptr);
        CHECK(sp.d_ids_stage[0] != nullptr && sp.d_ids_stage[1] != nullptr);
        CHECK(sp.d_lat_h_stage[0] == nullptr && sp.d_lat_h_stage[1] == nullptr);
    }

    // 3) Non-A8 + want_cpu_stage=true: allocates whole_lat_h/d_batch_xh and skips d_lat_h_stage.
    {
        nemochonk_detail::NemoChonkSuperWork sp;
        sp.allocate(64, 32, 512, 3, 256, 16, 2, st, cp_st, d2h_st, sw_cache, 0, 0, true, true, nullptr, 2, false, 1, nullptr);
        CHECK(sp.whole_a8.q == nullptr && sp.whole_lat_h != nullptr && sp.d_batch_xh != nullptr);
        CHECK(sp.async_mpre_d2h && sp.d_ids_stage[0] != nullptr && sp.d_ids_stage[1] != nullptr);
        CHECK(sp.d_lat_h_stage[0] == nullptr && sp.d_lat_h_stage[1] == nullptr);
    }

    // 4) n_subs=1 (single stage slot) and d2h_st==st fallback (async_mpre_d2h=false, 1 lat stage slot on s()).
    {
        nemochonk_detail::NemoChonkSuperWork sp1, sp_sync;
        sp1.allocate(32, 32, 512, 3, 256, 16, 2, st, cp_st, d2h_st, sw_cache, 0, 0, true, true, nullptr, 1, false, 1, fq2);
        CHECK(sp1.async_mpre_d2h && sp1.d_ids_stage[0] != nullptr && sp1.d_ids_stage[1] == nullptr);
        CHECK(sp1.d_lat_h_stage[0] != nullptr && sp1.d_lat_h_stage[1] == nullptr);

        sp_sync.allocate(64, 32, 512, 3, 256, 16, 2, st, st, st, sw_cache, 0, 0, true, true, nullptr, 2, false, 1, fq2);
        CHECK(!sp_sync.async_mpre_d2h && sp_sync.d_ids_stage[0] == nullptr && sp_sync.d_ids_stage[1] == nullptr);
        CHECK(sp_sync.d_lat_h_stage[0] != nullptr && sp_sync.d_lat_h_stage[1] == nullptr);
    }

    sw_cache.release();
    CHECK(cudaStreamDestroy(d2h_st) == cudaSuccess);
    CHECK(cudaStreamDestroy(cp_st) == cudaSuccess);
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::fprintf(stderr, "nemochonk-cuda: SuperWork arena whole_a8 & d2h_stream lifecycle OK\n");
}

void test_mxfp4_expert_gemm_dynamic_and_fused_clamped_relu() {
    Rng rng{0x51a7c0de12345678ull};
    cudaStream_t st = nullptr;
    CHECK(cudaStreamCreate(&st) == cudaSuccess);

    // 1) Dynamic warp layout boundaries (<=32 narrow 8x1w vs >32 wide 4x2w, odd nb, non-128 rows, -1 sentinels),
    //    unaligned y scalar epilogue fallback, validation contracts, and bit-exact parity of fused clamped_relu_sqr_h.
    struct GemmCase { int rows, k, topk; bool per_expert; float clamp; };
    const GemmCase cases[] = {
        {256, 768, 1, true,  16.0f},  // Nano UP latent dim, vectorized uint2 epilogue, clamped
        {195,  96, 2, false,  0.0f},  // odd nb=3, non-128 rows scalar epilogue, unclamped
        {128,  32, 1, true,  16.0f},  // nb=1 single stage, exact 128 rows
    };
    const int count_pat[] = {0, 1, 7, 8, 9, 16, 17, 31, 32, 33, 40, 63, 64, 65, 129};
    constexpr int E = int(sizeof(count_pat) / sizeof(count_pat[0]));
    const WeightFormat * wf = weight_format(GGML_MXFP4);
    CHECK(wf != nullptr);

    for (const auto & tc : cases) {
        const int nb = tc.k / 32;
        int total_asg = 0, cap = 0;
        std::vector<int> counts(E);
        for (int e = 0; e < E; ++e) {
            counts[size_t(e)] = count_pat[e];
            total_asg += count_pat[e];
            cap = std::max(cap, count_pat[e]);
        }
        const int n_xrows = tc.per_expert ? total_asg : ((total_asg + tc.topk - 1) / tc.topk + 1);
        std::vector<uint8_t> h_w(size_t(E) * size_t(tc.rows) * size_t(tc.k / 2));
        std::vector<uint8_t> h_aux(size_t(E) * size_t(tc.rows) * size_t(nb));
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = uint8_t(rng.next() & 0xFFu);
        for (size_t i = 0; i < h_aux.size(); ++i) h_aux[i] = uint8_t(122 + (rng.next() % 11));
        std::vector<__half> h_x(size_t(n_xrows) * size_t(tc.k));
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = __float2half_rn((float(int(rng.next() % 2001) - 1000) / 1000.0f) * 0.75f);
        }
        std::vector<int> groups(size_t(E) * size_t(cap), -1);
        int next_a = 0;
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < counts[size_t(e)]; ++j) groups[size_t(e) * size_t(cap) + size_t(j)] = next_a++;
        }
        // Inject -1 sentinels inside both a narrow tile (e=6, cnt=17) and a wide tile (e=10, cnt=40).
        const int skip_narrow = groups[size_t(6) * size_t(cap) + 5u];
        const int skip_wide = groups[size_t(10) * size_t(cap) + 35u];
        groups[size_t(6) * size_t(cap) + 5u] = -1;
        groups[size_t(10) * size_t(cap) + 35u] = -1;

        DevBuf<uint8_t> d_w(h_w.size()), d_aux(h_aux.size());
        DevBuf<__half> d_x(h_x.size());
        DevBuf<int> d_counts(counts.size()), d_groups(groups.size());
        const size_t y_el = size_t(total_asg) * size_t(tc.rows);
        DevBuf<__nv_bfloat16> d_y_std(y_el), d_y_cmp(y_el);
        DevBuf<__half> d_act_ref(y_el), d_act_std(y_el), d_act_cmp(y_el), d_act_wf(y_el), d_act_wf_dev(y_el);
        DevBuf<__half> d_act_unaligned(y_el + 2u);
        d_w.upload(h_w); d_aux.upload(h_aux); d_x.upload(h_x);
        d_counts.upload(counts); d_groups.upload(groups);

        constexpr uint16_t kCanary = 0x5A5Au;
        std::vector<uint16_t> canary_init(y_el + 2u, kCanary);
        auto reset_canary = [&](void * p, size_t n = 0) {
            const size_t cnt = n ? n : y_el;
            CHECK(cudaMemcpyAsync(p, canary_init.data(), cnt * sizeof(uint16_t), cudaMemcpyHostToDevice, st) == cudaSuccess);
        };
        reset_canary(d_y_std.p); reset_canary(d_y_cmp.p);
        reset_canary(d_act_ref.p); reset_canary(d_act_std.p);
        reset_canary(d_act_cmp.p); reset_canary(d_act_wf.p);
        reset_canary(d_act_wf_dev.p); reset_canary(d_act_unaligned.p, y_el + 2u);

        tqllm_cuda::mxfp4_expert_gemm(d_w.p, d_aux.p, d_x.p, d_y_std.p, tc.rows, tc.k,
                                      d_counts.p, d_groups.p, cap, E, tc.topk, tc.per_expert, st);
        tqllm_cuda::mxfp4_expert_gemm_with_host_counts(d_w.p, d_aux.p, d_x.p, d_y_cmp.p, tc.rows, tc.k,
                                                       nullptr, counts.data(), d_groups.p, cap, E,
                                                       tc.topk, tc.per_expert, st);
        clamped_relu_sqr_bf16_to_half(d_y_std.p, d_act_ref.p, int(y_el), tc.clamp, st);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_w.p, d_aux.p, d_x.p, d_act_std.p, tc.rows, tc.k,
                                                         tc.clamp, d_counts.p, nullptr, d_groups.p, cap, E,
                                                         tc.topk, tc.per_expert, st);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_w.p, d_aux.p, d_x.p, d_act_cmp.p, tc.rows, tc.k,
                                                         tc.clamp, nullptr, counts.data(), d_groups.p, cap, E,
                                                         tc.topk, tc.per_expert, st);
        const Mat m{d_w.p, GGML_MXFP4, E * tc.rows, tc.k, d_aux.p, wf};
        CHECK(wf->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_act_wf.p, tc.rows, tc.clamp, nullptr, counts.data(),
                                                 d_groups.p, cap, E, tc.topk, tc.per_expert, st));
        CHECK(wf->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_act_wf_dev.p, tc.rows, tc.clamp, d_counts.p, nullptr,
                                                 d_groups.p, cap, E, tc.topk, tc.per_expert, st));
        if (tc.rows == 256) {
            // Exercise scalar epilogue fallback when y is not 8-byte aligned despite rows % 4 == 0.
            tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_w.p, d_aux.p, d_x.p, d_act_unaligned.p + 1, tc.rows, tc.k,
                                                             tc.clamp, nullptr, counts.data(), d_groups.p, cap, E,
                                                             tc.topk, tc.per_expert, st);
        }
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        const auto y_std = d_y_std.download(y_el);
        const auto y_cmp = d_y_cmp.download(y_el);
        const auto a_ref = d_act_ref.download(y_el);
        const auto a_std = d_act_std.download(y_el);
        const auto a_cmp = d_act_cmp.download(y_el);
        const auto a_wf = d_act_wf.download(y_el);
        const auto a_wf_dev = d_act_wf_dev.download(y_el);
        CHECK(std::memcmp(y_std.data(), y_cmp.data(), y_el * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(a_std.data(), a_cmp.data(), y_el * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(a_std.data(), a_wf.data(), y_el * sizeof(uint16_t)) == 0);
        CHECK(std::memcmp(a_std.data(), a_wf_dev.data(), y_el * sizeof(uint16_t)) == 0);
        if (tc.rows == 256) {
            const auto a_ua = d_act_unaligned.download(y_el + 2u);
            uint16_t lead = 0, trail = 0;
            std::memcpy(&lead, &a_ua[0], 2);
            std::memcpy(&trail, &a_ua[y_el + 1u], 2);
            CHECK(lead == kCanary && trail == kCanary);
            CHECK(std::memcmp(a_ua.data() + 1, a_std.data(), y_el * sizeof(uint16_t)) == 0);

            // Validation & non-MXFP4 dispatch contract checks.
            auto expect_invalid = [](auto && fn) {
                bool threw = false;
                try { fn(); } catch (const std::invalid_argument &) { threw = true; }
                CHECK(threw);
            };
            expect_invalid([&]() {
                (void)wf->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_act_wf.p, tc.rows, tc.clamp, nullptr,
                                                         counts.data(), d_groups.p, cap, E + 1, tc.topk,
                                                         tc.per_expert, st);
            });
            expect_invalid([&]() {
                (void)wf->expert_gemm_clamped_relu_sqr_h(m, d_x.p, d_act_wf.p, 0, tc.clamp, nullptr,
                                                         counts.data(), d_groups.p, cap, E, tc.topk,
                                                         tc.per_expert, st);
            });
            expect_invalid([&]() {
                tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(d_w.p, d_aux.p, d_x.p, d_act_std.p, tc.rows, tc.k,
                                                                 tc.clamp, nullptr, nullptr, d_groups.p, cap, E,
                                                                 tc.topk, tc.per_expert, st);
            });
            if (const WeightFormat * q4k = weight_format(GGML_Q4_K)) {
                const Mat mq{d_w.p, GGML_Q4_K, E * tc.rows, tc.k, nullptr, q4k};
                CHECK(!q4k->expert_gemm_clamped_relu_sqr_h(mq, d_x.p, d_act_wf.p, tc.rows, tc.clamp, nullptr,
                                                           counts.data(), d_groups.p, cap, E, tc.topk,
                                                           tc.per_expert, st));
            }
        }
        for (int a = 0; a < total_asg; ++a) {
            const bool skipped = (a == skip_narrow || a == skip_wide);
            for (int r = 0; r < tc.rows; ++r) {
                const size_t idx = size_t(a) * size_t(tc.rows) + size_t(r);
                uint16_t u_y = 0, u_as = 0, u_ar = 0;
                std::memcpy(&u_y, &y_std[idx], 2);
                std::memcpy(&u_as, &a_std[idx], 2);
                std::memcpy(&u_ar, &a_ref[idx], 2);
                if (skipped) {
                    CHECK(u_y == kCanary);
                    CHECK(u_as == kCanary);
                } else {
                    CHECK(u_as == u_ar);
                }
            }
        }
    }

    // 2) Packed multi-batch flush (> 768 active tiles: E=800 with distinct per-(e, r) weights),
    //    CUDA graph capture, and unpacked Mxfp4TileBatch fallbacks (j0 >= 262144 and experts > 16384).
    {
        static constexpr float kE2m1Pos[7] = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        auto exact_act_h = [](float acc, float clamp) -> __half {
            float v = 0.0f;
            if (acc > 0.0f) {
                const float c = (clamp > 0.0f) ? (clamp * std::tanh(acc / clamp)) : acc;
                v = c * c;
            }
            return __float2half(v);
        };
        constexpr int E800 = 800, rows = 32, k = 32, cap = 1;
        std::vector<uint8_t> h_w(size_t(E800) * rows * (k / 2));
        std::vector<uint8_t> h_aux(size_t(E800) * rows);
        std::vector<__half> h_x(size_t(E800) * k);
        for (int e = 0; e < E800; ++e) {
            const uint8_t nib = uint8_t((e % 7) + 1);
            const uint8_t byte_v = uint8_t(nib | (nib << 4));
            std::fill_n(h_w.data() + size_t(e) * rows * (k / 2), size_t(rows) * (k / 2), byte_v);
            for (int r = 0; r < rows; ++r) {
                h_aux[size_t(e) * rows + size_t(r)] = uint8_t(125 + ((e + r) % 4));  // scales 0.25, 0.5, 1.0, 2.0
            }
            const __half xv = __float2half_rn(0.125f * float((e % 4) + 1));
            std::fill_n(h_x.data() + size_t(e) * k, size_t(k), xv);
        }
        std::vector<int> counts(E800, 1), groups(E800);
        for (int e = 0; e < E800; ++e) groups[size_t(e)] = e;
        DevBuf<uint8_t> d_w(h_w.size()), d_aux(h_aux.size());
        DevBuf<__half> d_x(h_x.size()), d_act(size_t(E800) * rows), d_act_g(size_t(E800) * rows);
        DevBuf<int> d_groups(groups.size());
        d_w.upload(h_w); d_aux.upload(h_aux); d_x.upload(h_x); d_groups.upload(groups);

        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(
            d_w.p, d_aux.p, d_x.p, d_act.p, rows, k, 16.0f, nullptr, counts.data(),
            d_groups.p, cap, E800, 1, true, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        // CUDA graph capture & replay parity over multi-batch packed flush.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(
            d_w.p, d_aux.p, d_x.p, d_act_g.p, rows, k, 16.0f, nullptr, counts.data(),
            d_groups.p, cap, E800, 1, true, st);
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess);
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_act_g.p, 0, size_t(E800) * rows * sizeof(__half), st) == cudaSuccess);
        CHECK(cudaGraphLaunch(exec, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        const auto h_act = d_act.download(size_t(E800) * rows);
        const auto h_act_g = d_act_g.download(size_t(E800) * rows);
        CHECK(std::memcmp(h_act.data(), h_act_g.data(), h_act.size() * sizeof(__half)) == 0);
        for (int e = 0; e < E800; ++e) {
            const float w_base = kE2m1Pos[e % 7];
            const float xv = 0.125f * float((e % 4) + 1);
            for (int r = 0; r < rows; ++r) {
                // e2m1 = 2 * kE2m1Pos, e8m0(s) = 2^(s - 128), so w * e8m0(s) = kE2m1Pos * 2^(s - 127).
                const float sc = std::ldexp(1.0f, int(h_aux[size_t(e) * rows + size_t(r)]) - 127);
                const float exact_acc = float(k) * w_base * sc * xv;
                const float exp_v = __half2float(exact_act_h(exact_acc, 16.0f));
                const float got_v = __half2float(h_act[size_t(e) * rows + size_t(r)]);
                CHECK(std::fabs(got_v - exp_v) <= std::max(1e-2f, 2e-3f * std::fabs(exp_v)));
            }
        }

        // Unpacked Mxfp4TileBatch fallback: capacity > 262144 with active assignment at j0 = 262144.
        constexpr int kBigCap = 262145;
        std::vector<int> big_grp(kBigCap, -1);
        big_grp[kBigCap - 1] = 0;
        const int big_cnt[1] = {kBigCap};
        DevBuf<int> d_big_grp(kBigCap), d_big_cnt(1);
        d_big_grp.upload(big_grp);
        CHECK(cudaMemcpy(d_big_cnt.p, big_cnt, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
        DevBuf<__half> d_fb_host(rows), d_fb_dev(rows);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(
            d_w.p, d_aux.p, d_x.p, d_fb_host.p, rows, k, 16.0f, nullptr, big_cnt,
            d_big_grp.p, kBigCap, 1, 1, true, st);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(
            d_w.p, d_aux.p, d_x.p, d_fb_dev.p, rows, k, 16.0f, d_big_cnt.p, nullptr,
            d_big_grp.p, kBigCap, 1, 1, true, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        const auto h_fb_host = d_fb_host.download(rows);
        const auto h_fb_dev = d_fb_dev.download(rows);
        CHECK(std::memcmp(h_fb_host.data(), h_fb_dev.data(), size_t(rows) * sizeof(__half)) == 0);
        CHECK(std::memcmp(h_fb_host.data(), h_act.data(), size_t(rows) * sizeof(__half)) == 0);

        // Unpacked Mxfp4TileBatch fallback: experts > kMaxExperts (16384), verifying distinct e=0 vs e=16384.
        constexpr int kBigE = 16385;
        std::vector<uint8_t> h_bw(size_t(kBigE) * (k / 2), 0x11u);
        std::vector<uint8_t> h_baux(size_t(kBigE), 127u);
        std::fill_n(h_bw.data() + size_t(kBigE - 1) * (k / 2), size_t(k / 2), 0x44u);  // e=16384: 2.0f vs e=0: 0.5f
        std::vector<__half> h_bx(size_t(2 * k), __float2half_rn(0.25f));
        std::vector<int> h_bcnt(size_t(kBigE), 0), h_bgrp(size_t(kBigE), -1);
        h_bcnt[0] = 1; h_bgrp[0] = 0;
        h_bcnt[kBigE - 1] = 1; h_bgrp[kBigE - 1] = 1;
        DevBuf<uint8_t> d_bw(h_bw.size()), d_baux(h_baux.size());
        DevBuf<__half> d_bx(h_bx.size()), d_by_host(2), d_by_dev(2);
        DevBuf<int> d_bcnt(h_bcnt.size()), d_bgrp(h_bgrp.size());
        d_bw.upload(h_bw); d_baux.upload(h_baux); d_bx.upload(h_bx);
        d_bcnt.upload(h_bcnt); d_bgrp.upload(h_bgrp);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(
            d_bw.p, d_baux.p, d_bx.p, d_by_host.p, 1, k, 16.0f, nullptr, h_bcnt.data(),
            d_bgrp.p, 1, kBigE, 1, true, st);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(
            d_bw.p, d_baux.p, d_bx.p, d_by_dev.p, 1, k, 16.0f, d_bcnt.p, nullptr,
            d_bgrp.p, 1, kBigE, 1, true, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        const auto h_by_host = d_by_host.download(2);
        const auto h_by_dev = d_by_dev.download(2);
        CHECK(std::memcmp(h_by_host.data(), h_by_dev.data(), 2u * sizeof(__half)) == 0);
        const float exp0 = __half2float(exact_act_h(float(k) * 0.5f * 1.0f * 0.25f, 16.0f));
        const float exp1 = __half2float(exact_act_h(float(k) * 2.0f * 1.0f * 0.25f, 16.0f));
        CHECK(std::fabs(__half2float(h_by_host[0]) - exp0) <= 0.05f);
        CHECK(std::fabs(__half2float(h_by_host[1]) - exp1) <= 0.25f);
    }

    // 3) Vectorized clamped_relu_sqr_bf16_to_half parity: bit-exact vec8 == scalar across all alignment combinations
    //    and in-place aliasing (`in == out`), guard canaries, special values in body & tail, clamp=0/16.
    {
        constexpr uint16_t kGuard = 0xA5A5u;
        for (float clamp : {0.0f, 16.0f}) {
            for (int n_el : {1, 7, 8, 9, 15, 16, 17, 257, 4099}) {
                std::vector<__nv_bfloat16> vals(static_cast<size_t>(n_el));
                for (int i = 0; i < n_el; ++i) {
                    const float v = (float(int(rng.next() % 4001) - 2000) / 100.0f);
                    vals[size_t(i)] = __float2bfloat16(v);
                }
                if (n_el >= 4) {
                    vals[0] = __float2bfloat16(-0.0f);
                    vals[1] = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
                    vals[2] = __float2bfloat16(0.0f);
                    vals[3] = __float2bfloat16(25.0f);
                }
                if (n_el >= 9) {
                    vals[size_t(n_el - 4)] = __float2bfloat16(-0.0f);
                    vals[size_t(n_el - 3)] = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
                    vals[size_t(n_el - 2)] = __float2bfloat16(0.0f);
                    vals[size_t(n_el - 1)] = __float2bfloat16(25.0f);
                }

                // Allocate 16-byte aligned base + leading 8-element guard + trailing guard so off=0 is 16B aligned
                // (exercises vec8) and off=1 is misaligned (exercises scalar).
                const size_t pad_lead = 8u;
                const size_t buf_n = pad_lead + size_t(n_el) + 2u;
                DevBuf<__nv_bfloat16> d_in(buf_n);
                DevBuf<__half> d_out(buf_n);
                std::vector<uint16_t> baseline_bits(size_t(n_el), 0u);
                bool have_base = false;

                auto check_run = [&](int off_in, int off_out, bool in_place) {
                    std::vector<__nv_bfloat16> h_in_buf(buf_n);
                    std::vector<__half> h_out_buf(buf_n);
                    for (size_t i = 0; i < buf_n; ++i) {
                        std::memcpy(&h_in_buf[i], &kGuard, 2);
                        std::memcpy(&h_out_buf[i], &kGuard, 2);
                    }
                    std::memcpy(h_in_buf.data() + pad_lead + size_t(off_in), vals.data(), size_t(n_el) * 2u);
                    d_in.upload(h_in_buf);
                    if (!in_place) d_out.upload(h_out_buf);
                    const __nv_bfloat16 * in_ptr = d_in.p + pad_lead + size_t(off_in);
                    __half * out_ptr = in_place ? reinterpret_cast<__half *>(d_in.p + pad_lead + size_t(off_in))
                                                : (d_out.p + pad_lead + size_t(off_out));
                    clamped_relu_sqr_bf16_to_half(in_ptr, out_ptr, n_el, clamp, st);
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                    std::vector<uint16_t> got_buf(buf_n);
                    CHECK(cudaMemcpy(got_buf.data(), in_place ? static_cast<void *>(d_in.p) : static_cast<void *>(d_out.p),
                                     buf_n * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
                    const size_t start = pad_lead + size_t(in_place ? off_in : off_out);
                    CHECK(got_buf[start - 1u] == kGuard);
                    CHECK(got_buf[start + size_t(n_el)] == kGuard);
                    if (!have_base) {
                        baseline_bits.assign(got_buf.begin() + ptrdiff_t(start),
                                             got_buf.begin() + ptrdiff_t(start + size_t(n_el)));
                        have_base = true;
                        for (int i = 0; i < n_el; ++i) {
                            const float x = __bfloat162float(vals[size_t(i)]);
                            float ref = 0.0f;
                            if (x > 0.0f) {
                                const float c = (clamp > 0.0f) ? (clamp * std::tanh(x / clamp)) : x;
                                ref = c * c;
                            }
                            __half gh{};
                            std::memcpy(&gh, &baseline_bits[size_t(i)], 2);
                            const __half hr = __float2half(ref);
                            const float diff = std::fabs(__half2float(gh) - __half2float(hr));
                            CHECK(diff <= std::max(1e-3f, 2e-3f * std::fabs(__half2float(hr))));
                            if (!(x > 0.0f)) CHECK(baseline_bits[size_t(i)] == 0x0000u);
                        }
                    } else {
                        CHECK(std::memcmp(got_buf.data() + start, baseline_bits.data(), size_t(n_el) * 2u) == 0);
                    }
                };

                check_run(0, 0, false);  // aligned vec8 out-of-place
                check_run(1, 1, false);  // misaligned scalar out-of-place
                check_run(0, 1, false);  // mixed alignment scalar
                check_run(1, 0, false);  // mixed alignment scalar
                check_run(0, 0, true);   // aligned vec8 IN-PLACE (production NemoChonk expert_up_b == expert_act_h)
                check_run(1, 1, true);   // misaligned scalar IN-PLACE
            }
        }
    }

    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::fprintf(stderr, "nemochonk-cuda: mxfp4_expert_gemm dynamic + fused clamped_relu_sqr + vec8 OK\n");
}

void test_layer_dq_cache_unit() {
    using Cache = NemoChonkCuda::LayerDqCache;
    alignas(256) uint8_t buf[16384]{};

    // Alignment padding, overflow guard, and reset of counters on re-init.
    CHECK(Cache::aligned_usable_bytes(nullptr, 1024) == 0u);
    CHECK(Cache::aligned_usable_bytes(buf + 1, 255) == 0u);
    CHECK(Cache::aligned_usable_bytes(buf + 1, 256) == 1u);
    CHECK(Cache::aligned_usable_bytes(reinterpret_cast<void *>(std::numeric_limits<uintptr_t>::max() - 10u), 1024) == 0u);

    Cache c;
    c.hits = 99; c.misses = 77;
    c.init(buf + 13, sizeof(buf) - 13u, /*aliases=*/true);
    CHECK(c.active() && c.aliases_bank_scratch && c.hits == 0 && c.misses == 0);
    CHECK((reinterpret_cast<uintptr_t>(c.base) & 255u) == 0u);
    CHECK(c.cap == sizeof(buf) - 256u);

    const int dummy_a = 1, dummy_b = 2, dummy_m = 3;
    const WeightFormat * fmt_a = reinterpret_cast<const WeightFormat *>(uintptr_t(0x1000));
    const WeightFormat * fmt_b = reinterpret_cast<const WeightFormat *>(uintptr_t(0x2000));
    Mat m0{&dummy_a, GGML_TQ3_4S, 16, 16, &dummy_b, fmt_a, &dummy_m, 7u};

    // Pending RAII auto-rollback on scope exit without commit, then explicit commit.
    {
        auto p = c.reserve(m0, /*is_i8=*/true);
        CHECK(bool(p) && (reinterpret_cast<uintptr_t>(p.data) & 255u) == 0u);
        CHECK(p.sw != nullptr && (reinterpret_cast<uintptr_t>(p.sw) & 255u) == 0u);
        CHECK(c.off == 512u);
    }
    CHECK(c.off == 0u && c.count == 0);

    {
        auto p = c.reserve(m0, /*is_i8=*/true);
        CHECK(bool(p));
        p.commit(m0);
    }
    CHECK(c.off == 512u && c.count == 1);
    CHECK(c.lookup(m0, true) != nullptr && c.hits == 1u);

    // Full key differentiation: is_i8, aux, fmt, meta, layout, type, rows, cols.
    CHECK(c.lookup(m0, false) == nullptr);
    Mat m_diff = m0; m_diff.aux = nullptr; CHECK(c.lookup(m_diff, true) == nullptr);
    m_diff = m0; m_diff.fmt = fmt_b; CHECK(c.lookup(m_diff, true) == nullptr);
    m_diff = m0; m_diff.meta = nullptr; CHECK(c.lookup(m_diff, true) == nullptr);
    m_diff = m0; m_diff.layout = 8u; CHECK(c.lookup(m_diff, true) == nullptr);
    m_diff = m0; m_diff.type = GGML_Q4_K; CHECK(c.lookup(m_diff, true) == nullptr);
    m_diff = m0; m_diff.rows = 32; CHECK(c.lookup(m_diff, true) == nullptr);
    CHECK(c.hits == 1u);

    // read_only blocks reserve while preserving lookup; skip_i8_as_f16 resets on reset().
    c.read_only = true;
    c.skip_i8_as_f16 = true;
    CHECK(!bool(c.reserve(m0, false)));
    CHECK(c.lookup(m0, true) != nullptr && c.hits == 2u);
    c.reset();
    CHECK(c.off == 0u && c.count == 0 && !c.read_only && !c.skip_i8_as_f16 && c.hits == 2u);

    // kMaxEntries saturation + capacity exhaustion clean rollback.
    for (int i = 0; i < Cache::kMaxEntries; ++i) {
        Mat mi = m0;
        mi.layout = uint32_t(i + 1);
        auto p = c.reserve(mi, false);
        CHECK(bool(p));
        p.commit(mi);
    }
    CHECK(c.count == Cache::kMaxEntries);
    Mat m_over = m0; m_over.layout = 999u;
    CHECK(!bool(c.reserve(m_over, false)));

    c.reset();
    Mat m_huge = m0; m_huge.rows = 1024; m_huge.cols = 1024;
    CHECK(!bool(c.reserve(m_huge, false)) && c.off == 0u);
    std::fprintf(stderr, "nemochonk-cuda: LayerDqCache unit tests OK\n");
}
}  // namespace

void run_nemochonk_dsa_tc_tests() {
    test_layer_dq_cache_unit();
    test_clamped_relu_sqr_grouped();
    test_mxfp4_expert_gemm_dynamic_and_fused_clamped_relu();
    test_dsa_indexer_tensor_core();
    test_dsa_mqa_tensor_core();
    test_dsa_mqa_verify_equals_decode();
    test_dequant_rows_h_and_iq2xxs_mmq();
    test_super_window_kernels();
    test_double_buffered_pinned_upload();
    test_gdp_prefill_conv_state_order();
    test_gdp_smem_prefill_parity();
    test_super_work_arena_a8_and_d2h_stream();
    test_dsa_dpos_graph_parity();
    test_nvfp4g_load_parity_with_dense_requant();
}
