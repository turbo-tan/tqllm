// Tensor-Core DSA kernel unit tests for NemoChonk (split from tests/nemochonk_cuda.cpp):
//   - BF16 Tensor-Core Lightning Indexer (idx_h in {4, 8}, prefill n>=8 & 32K+ verify n in {2, 4})
//   - BF16 Tensor-Core Sparse & Dense NoPE MQA (n_head in {16, 32}, head_dim=256, masked -1 slots, NaN safety)
#include "nemochonk_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

using namespace tqllm::nemochonk_cuda;

namespace {

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return uint32_t((s * 2685821657736338717ull) >> 32);
    }
    float u(float scale = 1.0f) { return (float(next()) / float(0xffffffffu) * 2.0f - 1.0f) * scale; }
    std::vector<float> vec(size_t n, float scale = 0.5f) {
        std::vector<float> v(n);
        for (float & x : v) x = u(scale);
        return v;
    }
};

template <typename T>
struct DevBuf {
    T * p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        CHECK(cudaMalloc(&p, count * sizeof(T)) == cudaSuccess);
    }
    ~DevBuf() { if (p) cudaFree(p); }
    void upload(const std::vector<T> & v) {
        CHECK(v.size() <= n);
        CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    std::vector<T> download(size_t count) const {
        std::vector<T> out(count);
        CHECK(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
        return out;
    }
};

double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

void test_dsa_indexer_tensor_core() {
    Rng rng;
    auto round_bf16 = [](float x) -> float { return __bfloat162float(__float2bfloat16_rn(x)); };
    constexpr int idx_d = 128;

    for (int idx_h : {4, 8}) {
        const float w_scale = 1.0f / std::sqrt(float(idx_h * idx_d));
        for (int n_tok : {8, 17, 32}) {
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
        std::fprintf(stderr, "nemochonk-cuda: DSA TC128x%d (n=8,17,32, odd seq=197) EXACT\n", idx_h);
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

    // Long-context verify path (seq_len >= 32768, n in {2, 4}): verifies TC128x8 exact parity.
    const int v_seq = 32773, v_k = 2048;
    std::vector<float> v_ik(size_t(v_seq * idx_d));
    for (int j = 0; j < v_seq; ++j) {
        const bool z = (j >= 10000 && j < 13000);
        for (int d = 0; d < idx_d; ++d) v_ik[size_t(j * idx_d + d)] = z ? 0.0f : (0.3f * std::sin(float(j * 3 + d * 7) * 0.01f));
    }
    DevBuf<float> dv_ik(v_ik.size());
    DevBuf<__nv_bfloat16> dv_ikc(v_ik.size());
    dv_ik.upload(v_ik);
    dsa_kv_write(dv_ik.p, dv_ik.p, dv_ik.p, dv_ikc.p, dv_ikc.p, dv_ikc.p, idx_d, idx_d, 0, v_seq, nullptr);
    const float w_sc8 = 1.0f / std::sqrt(float(8 * idx_d));
    for (int vn : {2, 4}) {
        const int v_pos = v_seq - vn;
        const auto v_iq = rng.vec(size_t(vn * 8 * idx_d), 0.3f);
        const auto v_iw = rng.vec(size_t(vn * 8), 0.5f);
        DevBuf<float> dv_iq(v_iq.size()), dv_iw(v_iw.size()), dv_sc(size_t(vn * v_seq));
        DevBuf<int> dv_1b(size_t(vn * v_k)), dv_mb(size_t(vn * v_k));
        DevBuf<uint32_t> dv_scr(size_t(vn * kDsaTopkScratchStride));
        dv_iq.upload(v_iq); dv_iw.upload(v_iw);
        dsa_indexer_topk(dv_iq.p, dv_iw.p, dv_ikc.p, dv_sc.p, dv_1b.p, 8, idx_d, v_pos, vn, v_k, nullptr, nullptr);
        dsa_indexer_topk(dv_iq.p, dv_iw.p, dv_ikc.p, dv_sc.p, dv_mb.p, 8, idx_d, v_pos, vn, v_k, nullptr, dv_scr.p);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(dv_1b.download(size_t(vn * v_k)) == dv_mb.download(size_t(vn * v_k)));
        const auto got_sc = dv_sc.download(size_t(vn * v_seq));
        for (int t = 0; t < vn; ++t) {
            const int vlen = v_pos + t + 1;
            for (int j : {0, 63, 10050, 32767, vlen - 1, v_seq - 1}) {
                const float g_val = got_sc[size_t(t * v_seq + j)];
                if (j >= vlen) {
                    CHECK(g_val == -3.402823466e+38f);
                } else {
                    float ref = 0.0f;
                    for (int h = 0; h < 8; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < idx_d; ++d)
                            dot += round_bf16(v_iq[size_t((t * 8 + h) * idx_d + d)]) * round_bf16(v_ik[size_t(j * idx_d + d)]);
                        if (dot > 0.0f) ref += dot * (v_iw[size_t(t * 8 + h)] * w_sc8);
                    }
                    CHECK(std::fabs(double(g_val) - double(ref)) < 1e-5);
                }
            }
        }
    }
    std::fprintf(stderr, "nemochonk-cuda: DSA TC128x8 32K+ verify (n=2,4) EXACT\n");
}

void test_dsa_mqa_tensor_core() {
    Rng rng;
    auto round_bf16 = [](float x) -> float { return __bfloat162float(__float2bfloat16_rn(x)); };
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

}  // namespace

void run_nemochonk_dsa_tc_tests() {
    test_dsa_indexer_tensor_core();
    test_dsa_mqa_tensor_core();
}
