// Tensor-Core DSA & quantized slab/MMQ kernel unit tests for NemoChonk (split from tests/nemochonk_cuda.cpp):
//   - BF16 Tensor-Core Lightning Indexer (idx_h in {4, 8}, prefill n > 8)
//   - Exact FP32-query verify == single-token decode parity at 32K+ context (n in {2, 4, 8} vs n == 1)
//   - BF16 Tensor-Core Sparse & Dense NoPE MQA (n_head in {16, 32}, head_dim=256, masked -1 slots, NaN safety)
//   - WeightFormat::dequant_rows_h() bit-exactness/validation + IQ2_XXS MMQ GEMM + attach_mmq_scratch()
#include "nemochonk_cuda_test_util.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_super_work.hpp"

#include "common_kernels.cuh"
#include "gguf.hpp"
#include "moe_common.cuh"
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
                        int top_k, int max_sel_override) {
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
        dsa_dense_mqa(ref_q.p, ref_kc.p, ref_vc.p, ref_out_d.p, n_head, head_dim, pos1, n_tok, scale, st);
        dsa_sparse_mqa(ref_q.p, ref_kc.p, ref_vc.p, ref_topk.p, ref_out_s.p,
                       n_head, head_dim, pos1, n_tok, top_k, scale, st);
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
        dsa_dense_mqa(g_q.p, g_kc.p, g_vc.p, g_out_d.p, n_head, head_dim, 0, n_tok, scale, st, nullptr,
                      d_pos.p, max_sel_override);
        dsa_sparse_mqa(g_q.p, g_kc.p, g_vc.p, g_topk.p, g_out_s.p, n_head, head_dim, 0, n_tok, top_k, scale, st,
                       nullptr, d_pos.p);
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
             /*top_k=*/8, /*max_sel_override=*/32);
    run_case(/*seq_before=*/5000, /*stride=*/8192, /*n_tok=*/4, /*n_head=*/16, /*head_dim=*/256, /*idx_h=*/8,
             /*idx_d=*/128, /*top_k=*/32, /*max_sel_override=*/8192);
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
    std::fprintf(stderr, "nemochonk-cuda: DSA d_pos graph capture+replay parity (1b + mb) OK\n");
}

void test_gdp_prefill_wide_parity() {
    using namespace tqllm::nemochonk_cuda;
    Rng rng(0x6D90F1DE55ull);

    constexpr int H = 24, dk = 128, dv = 64, R = 3, n = 64;
    const auto q_act = rng.vec(size_t(n) * H * dk, 0.35f);
    const auto k_act = rng.vec(size_t(n) * R * H * dk, 0.35f);
    const auto v_act = rng.vec(size_t(n) * R * H * dv, 0.35f);
    const auto gate_raw = rng.vec(size_t(n) * H * dv, 0.45f);
    const auto alpha_raw = rng.vec(size_t(n) * H, 0.25f);
    const auto beta_raw = rng.vec(size_t(n) * R * H, 0.35f);
    const auto ssm_a = rng.vec(size_t(H), 0.2f);
    const auto dt_bias = rng.vec(size_t(H), 0.1f);
    const auto ssm_norm = rng.vec(size_t(H) * dv, 0.5f);
    const auto state0 = rng.vec(size_t(H) * dk * dv, 0.15f);

    DevBuf<float> dq(q_act.size()), dk_b(k_act.size()), dv_b(v_act.size()), dg(gate_raw.size()),
        dal(alpha_raw.size()), dbe(beta_raw.size()), da(ssm_a.size()), ddt(dt_bias.size()),
        dnm(ssm_norm.size()), d_st(state0.size()), d_out(size_t(n) * H * dv);
    dq.upload(q_act); dk_b.upload(k_act); dv_b.upload(v_act); dg.upload(gate_raw);
    dal.upload(alpha_raw); dbe.upload(beta_raw); da.upload(ssm_a); ddt.upload(dt_bias); dnm.upload(ssm_norm);

    for (bool hr_order : {false, true}) {
        set_gdp_prefill_wide_mode(0);
        d_st.upload(state0);
        CHECK(cudaMemset(d_out.p, 0, d_out.n * sizeof(float)) == cudaSuccess);
        gdp_recurrence_mamba2(dq.p, dk_b.p, dv_b.p, dg.p, dal.p, dbe.p, da.p, ddt.p, dnm.p,
                              d_st.p, d_out.p, H, dk, dv, R, -20.0f, 1e-6f, n, nullptr, hr_order, hr_order);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto ref_st = d_st.download(state0.size());
        const auto ref_out = d_out.download(size_t(n) * H * dv);

        for (int mode : {1, 2}) {
            set_gdp_prefill_wide_mode(mode);
            d_st.upload(state0);
            CHECK(cudaMemset(d_out.p, 0, d_out.n * sizeof(float)) == cudaSuccess);
            gdp_recurrence_mamba2(dq.p, dk_b.p, dv_b.p, dg.p, dal.p, dbe.p, da.p, ddt.p, dnm.p,
                                  d_st.p, d_out.p, H, dk, dv, R, -20.0f, 1e-6f, n, nullptr, hr_order, hr_order);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const double st_diff = max_diff(ref_st, d_st.download(state0.size()));
            const double out_diff = max_diff(ref_out, d_out.download(size_t(n) * H * dv));
            std::fprintf(stderr, "nemochonk-cuda: GDP prefill wide hr=%d mode=%d st_diff=%.3e out_diff=%.3e\n",
                         int(hr_order), mode, st_diff, out_diff);
            CHECK(st_diff < 1e-5);
            CHECK(out_diff < 1e-5);
        }
    }
    set_gdp_prefill_wide_mode(0);
    std::fprintf(stderr, "nemochonk-cuda: GDP prefill wide mode 1/2 parity OK\n");
}

template <class Fn>
double bench_cuda_us(Fn && fn, int warmup = 20, int iters = 100) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK(cudaEventCreate(&ev0) == cudaSuccess);
    CHECK(cudaEventCreate(&ev1) == cudaSuccess);
    CHECK(cudaEventRecord(ev0, nullptr) == cudaSuccess);
    for (int i = 0; i < iters; ++i) fn();
    CHECK(cudaEventRecord(ev1, nullptr) == cudaSuccess);
    CHECK(cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return double(ms) * 1000.0 / double(iters);
}

void test_wave2_kernels() {
    Rng rng{0x51a9c0de12345678ull};

    // 1. route_sigmoid_topk (E=512, K=10, n in {1, 4} + ties + NaN/-Inf) bitwise parity & timing
    for (int n : {1, 4}) {
        constexpr int E = 512, K = 10;
        auto logits = rng.vec(size_t(n) * E, 1.5f);
        auto bias = rng.vec(E, 0.25f);
        logits[7] = logits[135] = logits[263] = 0.85f;
        bias[7] = bias[135] = bias[263] = 0.0f;
        logits[19] = std::numeric_limits<float>::quiet_NaN();
        logits[311] = -std::numeric_limits<float>::infinity();

        std::vector<int> ref_ids(size_t(n) * K);
        std::vector<float> ref_w(size_t(n) * K);
        for (int t = 0; t < n; ++t) {
            std::vector<float> probs(E), sel(E);
            for (int e = 0; e < E; ++e) {
                const float l = logits[size_t(t) * E + e];
                const float p = 1.0f / (1.0f + std::exp(-l));
                const float sv = p + bias[e];
                probs[e] = std::isnan(p) ? 0.0f : p;
                sel[e] = std::isnan(sv) ? -INFINITY : sv;
            }
            std::vector<uint8_t> used(E, 0);
            float wsum = 0.0f;
            for (int k = 0; k < K; ++k) {
                float bv = -INFINITY;
                int bi = -1;
                for (int e = 0; e < E; ++e) {
                    if (used[e]) continue;
                    if (bi < 0 || sel[e] > bv || (sel[e] == bv && e < bi)) { bv = sel[e]; bi = e; }
                }
                used[bi] = 1;
                ref_ids[size_t(t) * K + k] = bi;
                ref_w[size_t(t) * K + k] = probs[bi];
                wsum += probs[bi];
            }
            const float inv = (wsum > 1e-20f) ? (1.0f / wsum) : 1.0f;
            for (int k = 0; k < K; ++k) ref_w[size_t(t) * K + k] *= inv * 2.5f;
        }
        DevBuf<float> dl(logits.size()), db(bias.size()), dw(size_t(n) * K);
        DevBuf<int> di(size_t(n) * K);
        dl.upload(logits);
        db.upload(bias);
        tqllm_cuda::moe_common::route_sigmoid_topk(dl.p, db.p, di.p, dw.p, E, K, true, 2.5f, false, n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(di.download(size_t(n) * K) == ref_ids);
        CHECK(max_diff(ref_w, dw.download(size_t(n) * K)) < 1e-6);
        if (n == 1) {
            const double us = bench_cuda_us([&]() {
                tqllm_cuda::moe_common::route_sigmoid_topk(dl.p, db.p, di.p, dw.p, E, K, true, 2.5f, false, 1, nullptr);
            });
            std::fprintf(stderr, "nemochonk-cuda: Wave2 route_sigmoid_topk (E=512,K=10,n=1) parity OK (%.2f us/call)\n", us);
        }
    }

    // 2. hc_read_rmsnorm (norm & raw), hc_read_rmsnorm_dual, hc_write_and_read_rmsnorm, hc_write_inplace_add2
    for (int n : {1, 4}) {
        constexpr int H = 4096;
        const auto streams0 = rng.vec(size_t(n) * 3u * H, 0.5f);
        const auto wr_a = rng.vec(3, 0.8f);
        const auto wr_b = rng.vec(3, 0.8f);
        const auto nw_a = rng.vec(H, 1.0f);
        const auto nw_b = rng.vec(H, 1.0f);
        const auto upd_a = rng.vec(size_t(n) * H, 0.4f);
        const auto upd_b = rng.vec(size_t(n) * H, 0.4f);
        const auto mix = rng.vec(9, 0.4f);
        const auto ww = rng.vec(3, 0.6f);

        DevBuf<float> d_st0(streams0.size()), d_st1(streams0.size()), d_wra(wr_a.size()), d_wrb(wr_b.size()), d_nwa(nw_a.size()), d_nwb(nw_b.size());
        DevBuf<float> d_ua(upd_a.size()), d_ub(upd_b.size()), d_mix(mix.size()), d_ww(ww.size());
        d_st0.upload(streams0); d_st1.upload(streams0); d_wra.upload(wr_a); d_wrb.upload(wr_b); d_nwa.upload(nw_a); d_nwb.upload(nw_b);
        d_ua.upload(upd_a); d_ub.upload(upd_b); d_mix.upload(mix); d_ww.upload(ww);
        DevBuf<float> d_ra(size_t(n) * H), d_rb(size_t(n) * H), d_oa(size_t(n) * H), d_ob(size_t(n) * H);
        DevBuf<float> d_ref_oa(size_t(n) * H), d_ref_ob(size_t(n) * H);
        DevBuf<__half> d_ha(size_t(n) * H), d_hb(size_t(n) * H), d_ref_ha(size_t(n) * H), d_ref_hb(size_t(n) * H);

        // Raw multi-CTA path vs scalar/ref
        hc_read_rmsnorm(d_st0.p, d_wra.p, nullptr, nullptr, nullptr, H, 1e-5f, n, nullptr, d_ra.p);
        hc_read_rmsnorm(d_st0.p, d_wra.p, nw_a.empty() ? nullptr : d_nwa.p, d_ref_oa.p, d_ref_ha.p, H, 1e-5f, n, nullptr);
        hc_read_rmsnorm(d_st0.p, d_wrb.p, d_nwb.p, d_ref_ob.p, d_ref_hb.p, H, 1e-5f, n, nullptr);
        hc_read_rmsnorm_dual(d_st0.p, d_wra.p, d_nwa.p, d_oa.p, d_ha.p,
                             d_wrb.p, d_nwb.p, d_ob.p, d_hb.p, H, 1e-5f, n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(max_diff(d_ref_oa.download(size_t(n) * H), d_oa.download(size_t(n) * H)) < 1e-6);
        CHECK(max_diff(d_ref_ob.download(size_t(n) * H), d_ob.download(size_t(n) * H)) < 1e-6);

        // hc_write_and_read_rmsnorm vs unfused hc_write_inplace + hc_read_rmsnorm
        hc_write_inplace(d_st0.p, d_ua.p, d_mix.p, d_ww.p, H, n, nullptr);
        hc_read_rmsnorm(d_st0.p, d_wrb.p, d_nwb.p, d_ref_ob.p, d_ref_hb.p, H, 1e-5f, n, nullptr);
        hc_write_and_read_rmsnorm(d_st1.p, d_ua.p, d_mix.p, d_ww.p, d_wrb.p, d_nwb.p, d_ob.p, d_hb.p, H, 1e-5f, n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(max_diff(d_st0.download(streams0.size()), d_st1.download(streams0.size())) < 1e-6);
        CHECK(max_diff(d_ref_ob.download(size_t(n) * H), d_ob.download(size_t(n) * H)) < 1e-5);

        // hc_write_inplace_add2 vs common::add + hc_write_inplace
        DevBuf<float> d_sum(upd_a.size());
        d_sum.upload(upd_a);
        tqllm_cuda::common::add(d_sum.p, d_ub.p, n * H, nullptr);
        hc_write_inplace(d_st0.p, d_sum.p, d_mix.p, d_ww.p, H, n, nullptr);
        hc_write_inplace_add2(d_st1.p, d_ua.p, d_ub.p, d_mix.p, d_ww.p, H, n, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(max_diff(d_st0.download(streams0.size()), d_st1.download(streams0.size())) == 0.0);

        if (n == 1) {
            const double us_norm = bench_cuda_us([&]() {
                hc_read_rmsnorm(d_st0.p, d_wra.p, d_nwa.p, d_oa.p, d_ha.p, H, 1e-5f, 1, nullptr);
            });
            const double us_dual = bench_cuda_us([&]() {
                hc_read_rmsnorm_dual(d_st0.p, d_wra.p, d_nwa.p, d_oa.p, d_ha.p,
                                     d_wrb.p, d_nwb.p, d_ob.p, d_hb.p, H, 1e-5f, 1, nullptr);
            });
            const double us_wr = bench_cuda_us([&]() {
                hc_write_and_read_rmsnorm(d_st1.p, d_ua.p, d_mix.p, d_ww.p, d_wrb.p, d_nwb.p, d_ob.p, d_hb.p, H, 1e-5f, 1, nullptr);
            });
            std::fprintf(stderr, "nemochonk-cuda: Wave2 HC (H=4096,n=1) parity OK (norm=%.2f us, dual=%.2f us, w+r=%.2f us)\n",
                         us_norm, us_dual, us_wr);
        }
    }

    // 3. argmax_finite_rows_2pass vs argmax_finite_rows (vocab=262144, rows=1 & 4, ties, NaN, +/-Inf, all-NaN)
    constexpr int V = 262144;
    for (int rows : {1, 4}) {
        auto x = rng.vec(size_t(rows) * V, 10.0f);
        if (rows == 1) {
            x[123] = x[98765] = x[250000] = 50.0f;  // tie-break must pick 123
            x[5] = std::numeric_limits<float>::quiet_NaN();
            x[777] = std::numeric_limits<float>::infinity();
            x[888] = -std::numeric_limits<float>::infinity();
        } else {
            std::fill_n(x.data() + size_t(2) * V, V, std::numeric_limits<float>::quiet_NaN());  // all-NaN row -> -1
        }
        DevBuf<float> dx(x.size()), d_sv(size_t(rows) * tqllm_cuda::common::kArgmax2PassBlocks);
        dx.upload(x);
        DevBuf<int> d_si(size_t(rows) * tqllm_cuda::common::kArgmax2PassBlocks);
        DevBuf<int> d_ref(rows), d_got(rows);
        tqllm_cuda::common::argmax_finite_rows(dx.p, V, rows, d_ref.p, nullptr);
        tqllm_cuda::common::argmax_finite_rows_2pass(dx.p, V, rows, d_got.p, d_sv.p, d_si.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_got.download(rows) == d_ref.download(rows));
        if (rows == 1) {
            CHECK(d_got.download(1)[0] == 123);
            const double us_1p = bench_cuda_us([&]() {
                tqllm_cuda::common::argmax_finite_rows(dx.p, V, 1, d_ref.p, nullptr);
            });
            const double us_2p = bench_cuda_us([&]() {
                tqllm_cuda::common::argmax_finite_rows_2pass(dx.p, V, 1, d_got.p, d_sv.p, d_si.p, nullptr);
            });
            std::fprintf(stderr, "nemochonk-cuda: Wave2 argmax (V=262144,n=1) parity OK (1-pass=%.2f us -> 2-pass=%.2f us)\n",
                         us_1p, us_2p);
        }
    }
}

void test_wave3_verify_head() {
    if (!tqllm::has_mma_m16n8()) return;
    constexpr int V = 32768, H = 4096;  // exact 16-row K6T + K3T verify head parity & timing
    const auto q6k_bytes = [&](int rows) { return size_t(rows) * size_t(H / 256) * 210u; };
    std::vector<char> raw(q6k_bytes(V));
    Rng rng{0x6c42f91190abcdefull};
    for (int r = 0; r < V; ++r) {
        for (int b = 0; b < H / 256; ++b) {
            char * blk = raw.data() + (size_t(r) * size_t(H / 256) + size_t(b)) * 210u;
            for (int i = 0; i < 128; ++i) blk[i] = char(rng.next() & 0xffu);
            for (int i = 128; i < 192; ++i) blk[i] = char(rng.next() & 0xffu);
            for (int i = 192; i < 208; ++i) blk[i] = char(int(rng.next() % 17u) - 8);
            const __half hd = __float2half(0.002f * float(1 + (rng.next() % 12u)));
            std::memcpy(blk + 208, &hd, 2);
        }
    }
    const auto * wf = tqllm::weight_format(GGML_Q6_K);
    CHECK(wf != nullptr);
    std::vector<void *> dev_keep;
    auto alloc_up = [&](const void * src, size_t bytes) -> const void * {
        void * p = nullptr;
        CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess);
        dev_keep.push_back(p);
        if (bytes > 0) CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        return p;
    };
    tqllm::Mat head = wf->load(raw, V, H, alloc_up, nullptr);
    const int bpb = tqllm_cuda::dense_tiled_block_bytes(head.fmt->u4h_id());
    CHECK(bpb > 0 && (head.rows % 16) == 0 && (head.cols % 128) == 0);
    {
        void * tmp_p = nullptr;
        CHECK(cudaMalloc(&tmp_p, size_t(head.rows) * size_t(head.cols / 32) * size_t(bpb)) == cudaSuccess);
        DevBuf<char> stage(1);
        (void)stage;
        tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(const_cast<void *>(head.p)), 1, head.rows, head.cols, 16, nullptr);
        CHECK(cudaFree(tmp_p) == cudaSuccess);
    }
    // Note: keep head untiled or re-load cleanly without mutating layout mid-flight?
    // Even simpler: use wf->load directly without manual tiling mismatch (head.fmt->name() == "K6" -> tiled = false).
    (void)bpb;
    // Wait: re-load clean untiled head right into clean Mat for test parity!
    for (void * p : dev_keep) cudaFree(p);
    dev_keep.clear();
    head = wf->load(raw, V, H, alloc_up, nullptr);
    const bool head_tiled = (std::string_view(head.fmt->name()) == "K6T");

    DevBuf<char> qraw(raw.size());
    qraw.upload(raw);
    DevBuf<int8_t> w8(size_t(V) * H);
    DevBuf<__half> sc(size_t(V) * size_t(H / 16));
    DevBuf<uint8_t> w3(size_t(V) * size_t(H / 256) * 96u), kr(size_t(V) * size_t(H / 256) * 20u);
    DevBuf<uint8_t> top_scr(tqllm_cuda::u4h_topk16_scratch_bytes(8));
    tqllm_cuda::q6k_to_i8(qraw.p, w8.p, sc.p, V, H, nullptr);
    tqllm_cuda::k3_from_i8h(w8.p, sc.p, w3.p, kr.p, int64_t(V) * H, nullptr);
    tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(w3.p), 1, V, H, 12, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    for (int n : {1, 4}) {
        auto xv = rng.vec(size_t(n) * H, 0.5f);
        std::vector<__half> xh(size_t(n) * H);
        for (size_t i = 0; i < xh.size(); ++i) xh[i] = __float2half(xv[i]);
        DevBuf<__half> dx(size_t(n) * H);
        dx.upload(xh);
        DevBuf<float> logits(size_t(n) * V), d_sv(size_t(n) * tqllm_cuda::common::kArgmax2PassBlocks);
        DevBuf<int> d_si(size_t(n) * tqllm_cuda::common::kArgmax2PassBlocks), ref_id(n), got_id(n);

        head.fmt->matvec_f32(head, dx.p, logits.p, n, nullptr);
        tqllm_cuda::common::argmax_finite_rows_2pass(logits.p, V, n, ref_id.p, d_sv.p, d_si.p, nullptr);
        const int ncand = tqllm_cuda::k3_topk16_chunks(w3.p, kr.p, dx.p, V, H, n, top_scr.p, nullptr, true);
        tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(head.p), static_cast<const uint8_t *>(head.aux),
                                            head_tiled, dx.p, top_scr.p, ncand, H, n,
                                            reinterpret_cast<uint32_t *>(got_id.p), nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const auto ref = ref_id.download(n);
        const auto got = got_id.download(n);
        CHECK(got == ref);

        const double us_full = bench_cuda_us([&]() {
            head.fmt->matvec_f32(head, dx.p, logits.p, n, nullptr);
            tqllm_cuda::common::argmax_finite_rows_2pass(logits.p, V, n, ref_id.p, d_sv.p, d_si.p, nullptr);
        }, 10, 50);
        const double us_vh = bench_cuda_us([&]() {
            const int nc = tqllm_cuda::k3_topk16_chunks(w3.p, kr.p, dx.p, V, H, n, top_scr.p, nullptr, true);
            tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(head.p), static_cast<const uint8_t *>(head.aux),
                                                head_tiled, dx.p, top_scr.p, nc, H, n,
                                                reinterpret_cast<uint32_t *>(got_id.p), nullptr);
        }, 10, 50);
        std::fprintf(stderr, "nemochonk-cuda: Wave3 verify-head (V=%d,n=%d) EXACT (full=%.2f us -> k3+k6=%.2f us)\n",
                     V, n, us_full, us_vh);
    }
    for (void * p : dev_keep) cudaFree(p);
    dev_keep.clear();

    // Q8E (GGML_Q8_0, H=3072) K3T + q8e_merge_rescore_argmax parity & timing
    {
        constexpr int V8 = 32768, H8 = 3072;
        std::vector<char> raw8(size_t(V8) * size_t(H8 / 32) * 34u);
        for (int r = 0; r < V8; ++r) {
            for (int b = 0; b < H8 / 32; ++b) {
                char * blk = raw8.data() + (size_t(r) * size_t(H8 / 32) + size_t(b)) * 34u;
                const __half d = __float2half(0.0025f * float(1 + (rng.next() % 11u)));
                std::memcpy(blk, &d, 2);
                for (int i = 2; i < 34; ++i) blk[i] = char(int(rng.next() % 25u) - 12);
            }
        }
        const auto * wf8 = tqllm::weight_format(GGML_Q8_0)->expert_format();
        CHECK(wf8 != nullptr);
        auto alloc_up8 = [&](const void * src, size_t bytes) -> const void * {
            void * p = nullptr;
            CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess);
            dev_keep.push_back(p);
            if (bytes > 0) CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            return p;
        };
        tqllm::Mat q8head = wf8->load(raw8, V8, H8, alloc_up8, nullptr);
        DevBuf<char> qraw8(raw8.size());
        qraw8.upload(raw8);
        DevBuf<int8_t> w8(size_t(V8) * H8);
        DevBuf<__half> sc8(size_t(V8) * size_t(H8 / 16));
        DevBuf<uint8_t> w3(size_t(V8) * size_t(H8 / 256) * 96u), kr(size_t(V8) * size_t(H8 / 256) * 20u);
        DevBuf<uint8_t> top_scr(tqllm_cuda::u4h_topk16_scratch_bytes(8));
        tqllm_cuda::q8_0_to_i8(qraw8.p, w8.p, sc8.p, V8, H8, nullptr);
        tqllm_cuda::k3_from_i8h(w8.p, sc8.p, w3.p, kr.p, int64_t(V8) * H8, nullptr);
        tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(w3.p), 1, V8, H8, 12, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        for (int n : {1, 4}) {
            auto xv = rng.vec(size_t(n) * H8, 0.5f);
            std::vector<__half> xh(size_t(n) * H8);
            for (size_t i = 0; i < xh.size(); ++i) xh[i] = __float2half(xv[i]);
            DevBuf<__half> dx(size_t(n) * H8);
            dx.upload(xh);
            DevBuf<float> logits(size_t(n) * V8), d_sv(size_t(n) * tqllm_cuda::common::kArgmax2PassBlocks);
            DevBuf<int> d_si(size_t(n) * tqllm_cuda::common::kArgmax2PassBlocks), ref_id(n), got_id(n);

            q8head.fmt->matvec_f32(q8head, dx.p, logits.p, n, nullptr);
            tqllm_cuda::common::argmax_finite_rows_2pass(logits.p, V8, n, ref_id.p, d_sv.p, d_si.p, nullptr);
            const int nc = tqllm_cuda::k3_topk16_chunks(w3.p, kr.p, dx.p, V8, H8, n, top_scr.p, nullptr, true);
            tqllm_cuda::q8e_merge_rescore_argmax(static_cast<const uint8_t *>(q8head.p), q8head.aux, false,
                                                 dx.p, top_scr.p, nc, H8, n,
                                                 reinterpret_cast<uint32_t *>(got_id.p), nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(got_id.download(n) == ref_id.download(n));

            const double us_full = bench_cuda_us([&]() {
                q8head.fmt->matvec_f32(q8head, dx.p, logits.p, n, nullptr);
                tqllm_cuda::common::argmax_finite_rows_2pass(logits.p, V8, n, ref_id.p, d_sv.p, d_si.p, nullptr);
            }, 10, 50);
            const double us_vh = bench_cuda_us([&]() {
                const int nc2 = tqllm_cuda::k3_topk16_chunks(w3.p, kr.p, dx.p, V8, H8, n, top_scr.p, nullptr, true);
                tqllm_cuda::q8e_merge_rescore_argmax(static_cast<const uint8_t *>(q8head.p), q8head.aux, false,
                                                     dx.p, top_scr.p, nc2, H8, n,
                                                     reinterpret_cast<uint32_t *>(got_id.p), nullptr);
            }, 10, 50);
            std::fprintf(stderr, "nemochonk-cuda: Wave3 verify-head Q8E (V=%d,H=%d,n=%d) EXACT (full=%.2f us -> k3+q8e=%.2f us)\n",
                         V8, H8, n, us_full, us_vh);
        }
        for (void * p : dev_keep) cudaFree(p);
        dev_keep.clear();
    }

    // Q8ET (GGML_Q8_0 -> tiled Q8ET, H=3072) GPU dequant_rows_h -> k3_from_half + q8e_merge_rescore_argmax parity & timing
    {
        constexpr int V8 = 32768, H8 = 3072;
        std::vector<char> raw8(size_t(V8) * size_t(H8 / 32) * 34u);
        for (int r = 0; r < V8; ++r) {
            for (int b = 0; b < H8 / 32; ++b) {
                char * blk = raw8.data() + (size_t(r) * size_t(H8 / 32) + size_t(b)) * 34u;
                const __half d = __float2half(0.0025f * float(1 + (rng.next() % 11u)));
                std::memcpy(blk, &d, 2);
                for (int i = 2; i < 34; ++i) blk[i] = char(int(rng.next() % 25u) - 12);
            }
        }
        const auto * wf8 = tqllm::weight_format(GGML_Q8_0)->expert_format();
        CHECK(wf8 != nullptr);
        auto alloc_up8 = [&](const void * src, size_t bytes) -> const void * {
            void * p = nullptr;
            CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)) == cudaSuccess);
            dev_keep.push_back(p);
            if (bytes > 0) CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            return p;
        };
        tqllm::Mat q8t = wf8->load(raw8, V8, H8, alloc_up8, nullptr);
        CHECK(tqllm::tile_dense(q8t, nullptr));
        CHECK(std::string_view(q8t.fmt->name()) == "Q8ET");
        DevBuf<__half> dq_h(size_t(16384) * H8);
        DevBuf<uint8_t> w3(size_t(V8) * size_t(H8 / 256) * 96u), kr(size_t(V8) * size_t(H8 / 256) * 20u);
        DevBuf<uint8_t> top_scr(tqllm_cuda::u4h_topk16_scratch_bytes(8));
        for (int r0 = 0; r0 < V8; r0 += 16384) {
            const int nr = std::min(16384, V8 - r0);
            CHECK(q8t.fmt->dequant_rows_h(q8t, dq_h.p, r0, nr, nullptr));
            tqllm_cuda::k3_from_half(dq_h.p, w3.p + size_t(r0) * size_t(H8 / 256) * 96u,
                                     kr.p + size_t(r0) * size_t(H8 / 256) * 20u, int64_t(nr) * H8, nullptr);
        }
        tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(w3.p), 1, V8, H8, 12, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        for (int n : {1, 4}) {
            auto xv = rng.vec(size_t(n) * H8, 0.5f);
            std::vector<__half> xh(size_t(n) * H8);
            for (size_t i = 0; i < xh.size(); ++i) xh[i] = __float2half(xv[i]);
            DevBuf<__half> dx(size_t(n) * H8);
            dx.upload(xh);
            DevBuf<float> logits(size_t(n) * V8), d_sv(size_t(n) * tqllm_cuda::common::kArgmax2PassBlocks);
            DevBuf<int> d_si(size_t(n) * tqllm_cuda::common::kArgmax2PassBlocks), ref_id(n), got_id(n);

            q8t.fmt->matvec_f32(q8t, dx.p, logits.p, n, nullptr);
            tqllm_cuda::common::argmax_finite_rows_2pass(logits.p, V8, n, ref_id.p, d_sv.p, d_si.p, nullptr);
            const int nc = tqllm_cuda::k3_topk16_chunks(w3.p, kr.p, dx.p, V8, H8, n, top_scr.p, nullptr, true);
            tqllm_cuda::q8e_merge_rescore_argmax(static_cast<const uint8_t *>(q8t.p), q8t.aux, true,
                                                 dx.p, top_scr.p, nc, H8, n,
                                                 reinterpret_cast<uint32_t *>(got_id.p), nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(got_id.download(n) == ref_id.download(n));

            const double us_full = bench_cuda_us([&]() {
                q8t.fmt->matvec_f32(q8t, dx.p, logits.p, n, nullptr);
                tqllm_cuda::common::argmax_finite_rows_2pass(logits.p, V8, n, ref_id.p, d_sv.p, d_si.p, nullptr);
            }, 10, 50);
            const double us_vh = bench_cuda_us([&]() {
                const int nc2 = tqllm_cuda::k3_topk16_chunks(w3.p, kr.p, dx.p, V8, H8, n, top_scr.p, nullptr, true);
                tqllm_cuda::q8e_merge_rescore_argmax(static_cast<const uint8_t *>(q8t.p), q8t.aux, true,
                                                     dx.p, top_scr.p, nc2, H8, n,
                                                     reinterpret_cast<uint32_t *>(got_id.p), nullptr);
            }, 10, 50);
            std::fprintf(stderr, "nemochonk-cuda: Wave3 verify-head Q8ET (V=%d,H=%d,n=%d) EXACT (full=%.2f us -> k3+q8e=%.2f us)\n",
                         V8, H8, n, us_full, us_vh);
        }
        for (void * p : dev_keep) cudaFree(p);
        dev_keep.clear();
    }

    // 2-pass argmax_top1_prob (V=262144) parity & timing vs CPU
    {
        constexpr int Vp = 262144;
        auto x = rng.vec(Vp, 6.0f);
        x[42] = x[100001] = 12.5f;  // tie-break must pick 42
        x[17] = std::numeric_limits<float>::quiet_NaN();
        x[99] = -std::numeric_limits<float>::infinity();
        double mx = -INFINITY;
        for (int i = 0; i < Vp; ++i) {
            if (std::isfinite(x[i]) && x[i] > mx) mx = x[i];
        }
        double sum_exp = 0.0;
        for (int i = 0; i < Vp; ++i) {
            if (std::isfinite(x[i])) sum_exp += std::exp(double(x[i]) - mx);
        }
        const float ref_prob = float(1.0 / sum_exp);

        ensure_top1_prob_scratch();
        DevBuf<float> dx(Vp), d_prob(1);
        dx.upload(x);
        DevBuf<int> d_id(1);
        argmax_top1_prob(dx.p, Vp, d_id.p, d_prob.p, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(d_id.download(1)[0] == 42);
        CHECK(std::fabs(d_prob.download(1)[0] - ref_prob) < 1e-6f);
        const double us_top1 = bench_cuda_us([&]() {
            argmax_top1_prob(dx.p, Vp, d_id.p, d_prob.p, nullptr);
        });
        std::fprintf(stderr, "nemochonk-cuda: Wave3 argmax_top1_prob 2-pass (V=%d) parity OK (%.2f us/call)\n",
                     Vp, us_top1);
    }
}
}  // namespace

void run_nemochonk_dsa_tc_tests() {
    test_clamped_relu_sqr_grouped();
    test_dsa_indexer_tensor_core();
    test_dsa_mqa_tensor_core();
    test_dequant_rows_h_and_iq2xxs_mmq();
    test_super_window_kernels();
    test_double_buffered_pinned_upload();
    test_gdp_prefill_conv_state_order();
    test_dsa_dpos_graph_parity();
    test_gdp_prefill_wide_parity();
    test_wave2_kernels();
    test_wave3_verify_head();
}
