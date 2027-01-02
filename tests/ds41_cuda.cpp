#include "common_kernels.cuh"
#include "device_caps.hpp"
#include "ds41_cuda.hpp"
#include "ds41_fp4_kv.cuh"
#include "ds41_kernels.cuh"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "moe_common.cuh"
#include "quant_kernels.cuh"
#include "token_sampling.hpp"
#include "u4h_grouped_f32.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<int hc, int T>
void test_hc_mixes(int iters) {
    constexpr int H = 131, dim = hc * H, n = (2 + hc) * hc;
    // Make both epsilons visible, especially the first row pass's additive epsilon.
    constexpr float rms_eps = 0.0625f, eps = 0.01f;
    struct Mixes {
        float h[T * dim], raw[T * n], scale[3], base[n];
        float pre[T * hc], post[T * hc], comb[T * hc * hc];
    };
    Mixes *x = nullptr;
    check(cudaMallocManaged(&x, sizeof(Mixes)));
    try {
        x->scale[0] = -0.75f;
        x->scale[1] = 1.25f;
        x->scale[2] = 0.875f;
        for (int i = 0; i < n; ++i) x->base[i] = 0.25f * std::cos(float(i));
        for (int i = 0; i < T * n; ++i) x->raw[i] = std::sin(float(i * 3 + 1));
        for (int i = 0; i < T * dim; ++i) x->h[i] = (1 + i / dim) * float(i % 31 - 15) / 32;
        std::fill_n(x->pre, T * hc, NAN);
        std::fill_n(x->post, T * hc, NAN);
        std::fill_n(x->comb, T * hc * hc, NAN);
        tqllm_cuda::ds41_hc_mixes(x->h, x->raw, x->scale, x->base, x->pre, x->post, x->comb,
                                 hc, H, iters, rms_eps, eps, T, nullptr);
        check(cudaDeviceSynchronize());

        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int i = 0; i < dim; ++i) {
                const double v = x->h[t * dim + i];
                ss += v * v;
            }
            const double rms = std::sqrt(ss / dim + rms_eps);
            auto logit = [&](int i, int s) { return x->raw[t * n + i] / rms * x->scale[s] + x->base[i]; };
            auto expect = [&](const char *name, int i, float got, double want) {
                if (!(std::abs(got - want) < 1e-6))
                    throw std::runtime_error("hc=" + std::to_string(hc) + " iters=" + std::to_string(iters) +
                                             " token=" + std::to_string(t) + " wrong " + name + "[" + std::to_string(i) + "]");
            };
            for (int i = 0; i < hc; ++i) {
                expect("pre", i, x->pre[t * hc + i], 1 / (1 + std::exp(-logit(i, 0))) + eps);
                expect("post", i, x->post[t * hc + i], 2 / (1 + std::exp(-logit(hc + i, 1))));
            }

            // Bounded logits: exponentiate directly in double, then alternate rows and columns.
            double comb[hc][hc];
            for (int r = 0; r < hc; ++r)
                for (int c = 0; c < hc; ++c) comb[r][c] = std::exp(logit(2 * hc + r * hc + c, 2));
            for (int pass = 0; pass < 2 * iters; ++pass) {
                for (int i = 0; i < hc; ++i) {
                    auto at = [&](int j) -> double & { return pass % 2 ? comb[j][i] : comb[i][j]; };
                    double sum = pass == 0 ? 0 : eps;
                    for (int j = 0; j < hc; ++j) sum += at(j);
                    for (int j = 0; j < hc; ++j) at(j) = at(j) / sum + (pass == 0 ? eps : 0);
                }
            }
            for (int i = 0; i < hc * hc; ++i)
                expect("comb", i, x->comb[t * hc * hc + i], comb[i / hc][i % hc]);
        }
    } catch (...) {
        cudaFree(x);
        throw;
    }
    check(cudaFree(x));
}

void test_attention_across_ring_wrap() {
    constexpr int width = 64, window = 3, count = 4, capacity = window + count - 1;
    float *storage = nullptr;
    check(cudaMallocManaged(&storage, sizeof(float) * (capacity + 3 * count + 1) * width));
    try {
        float *ring = storage;
        float *rows = ring + capacity * width;
        float *queries = rows + count * width;
        float *output = queries + count * width;
        float *sink = output + count * width;
        constexpr int start = 7;
        for (int p = start - window + 1; p < start; ++p)
            for (int d = 0; d < width; ++d) ring[p % capacity * width + d] = float(p + d) / 32;
        for (int t = 0; t < count; ++t)
            for (int d = 0; d < width; ++d) {
                rows[t * width + d] = float(start + t + d) / 32;
                queries[t * width + d] = float(t - d) / 32;
            }
        *sink = -0.5f;
        tqllm_cuda::ds41_swa_write_ring(rows, ring, width, capacity, start, count, nullptr);
        tqllm_cuda::ds41_sparse_attn(queries, sink, ring, nullptr, nullptr, nullptr, output,
                                    1, width, window, capacity, start, 0, 0.125f, false, count, nullptr);
        check(cudaDeviceSynchronize());
        for (int t = 0; t < count; ++t) {
            std::vector<double> weights(window);
            double denom = std::exp(*sink);
            for (int j = 0; j < window; ++j) {
                const int p = start + t - window + 1 + j;
                double dot = 0;
                for (int d = 0; d < width; ++d) dot += queries[t * width + d] * (double(p + d) / 32);
                denom += weights[j] = std::exp(dot * 0.125);
            }
            for (int d = 0; d < width; ++d) {
                double expected = 0;
                for (int j = 0; j < window; ++j)
                    expected += weights[j] * double(start + t - window + 1 + j + d) / 32;
                if (!(std::abs(output[t * width + d] - expected / denom) < 1e-6))
                    throw std::runtime_error("sliding attention differs across a wrapped prefill chunk");
            }
        }
    } catch (...) {
        cudaFree(storage);
        throw;
    }
    check(cudaFree(storage));
}

void test_partial_warp_fp4() {
    constexpr int width = 16;
    float *data = nullptr;
    check(cudaMallocManaged(&data, width * sizeof(float)));
    data[0] = 1.40625f;
    for (int i = 1; i < width; ++i) data[i] = 0.29296875f;
    tqllm_cuda::ds41_fp4_round(data, 1, width, width, true, nullptr);
    check(cudaDeviceSynchronize());
    bool exact = data[0] == 1.40625f && data[15] == 0.234375f;
    check(cudaFree(data));
    if (!exact) throw std::runtime_error("partial warp FP4 does not round midpoint to even");
}

void test_sqrt_softplus_epsilon() {
    struct Route {
        float logits[2], weights[2];
        int ids[2];
    };
    Route *route = nullptr;
    check(cudaMallocManaged(&route, sizeof(Route)));
    route->logits[0] = route->logits[1] = -86.f;
    tqllm_cuda::moe_common::route_sqrt_softplus(route->logits, nullptr, route->ids, route->weights,
                                               2, 2, true, 1.f, nullptr, 1);
    check(cudaDeviceSynchronize());
    const double p = std::sqrt(std::log1p(std::exp(-86.0)));
    const double expected = p / (2 * p + 1e-20);
    const bool correct = route->ids[0] == 0 && route->ids[1] == 1 &&
                         std::abs(route->weights[0] - expected) < 1e-6 && route->weights[0] == route->weights[1];
    check(cudaFree(route));
    if (!correct) throw std::runtime_error("sqrt-softplus router lost its sum-plus-epsilon normalization");
}

enum class IndexCase { Plain, All, Sparse, Source, Ties, NegativeInfinityTies };

template<int T, int pos0, int ratio, int stride, int blocks, int K = 512>
void test_indexer(IndexCase mode) {
    constexpr int H = 32, D = 128, B = 8, guard = 16, rows = (pos0 + T) / ratio;
    constexpr int max_blocks = (stride + B - 1) / B;
    constexpr float canary = -0x1p100f;
    const bool neg_inf_ties = mode == IndexCase::NegativeInfinityTies;
    const bool masked = mode == IndexCase::All || mode == IndexCase::Sparse || neg_inf_ties;
    const bool ties = mode == IndexCase::Ties;
    struct Result {
        float scores[size_t(T) * stride + 2 * guard], maxima[size_t(T) * max_blocks];
        uint8_t mask[size_t(T) * blocks];
        int ids[size_t(T) * K], counts[T];
    };
    struct Fixture {
        float q[size_t(T) * H * D], w[size_t(T) * H], keys[size_t(rows) * D];
        float padded_q[size_t(T) * (H + 1) * D], padded_w[size_t(T) * (H + 1)];
        Result got, ref;
    };
    Fixture *x = nullptr;
    check(cudaMallocManaged(&x, sizeof(Fixture)));
    try {
        for (size_t i = 0; i < size_t(T) * H * D; ++i) x->q[i] = ties ? 0.f : std::cos(float(i));
        for (size_t i = 0; i < size_t(T) * H; ++i) x->w[i] = ties ? 0.f : std::sin(float(i + 1)) / 64;
        for (size_t i = 0; i < size_t(rows) * D; ++i) x->keys[i] = ties ? 0.f : std::sin(float(i + 7));
        if (neg_inf_ties) {
            std::fill_n(x->q, size_t(T) * H * D, 1.f);
            std::fill_n(x->keys, size_t(rows) * D, 1.f);
            std::fill_n(x->w, size_t(T) * H, -INFINITY);
        } else if (ties) {
            // A +0, a +inf, a tie spanning rank 512, then one ULP above it in lane 31's last term.
            x->q[H * D - 1] = x->w[H - 1] = 1.f;
            for (int k = 1; k < rows; ++k) x->keys[size_t(k) * D + D - 1] = 1.f;
            x->keys[2 * D - 1] = INFINITY;
            x->keys[size_t(rows) * D - 1] = 1.f + 0x1p-23f;
        } else if (mode == IndexCase::All) {
            // First score: (1 + 2^-24) - 1 rounds to +0; reversing the heads gives 2^-24.
            std::fill_n(x->keys, D, 0.f);
            x->keys[0] = 1.f;
            for (int h = 0; h < H; ++h) x->q[size_t(h) * D] = float(h < 3);
            x->w[0] = 1.f; x->w[1] = 0x1p-24f; x->w[2] = -1.f;
        }
        // An extra zero query head forces the general path without changing any contributing FMA.
        for (int t = 0; t < T; ++t) {
            const size_t i = size_t(t) * H, p = size_t(t) * (H + 1);
            std::copy_n(x->q + i * D, H * D, x->padded_q + p * D);
            std::copy_n(x->w + i, H, x->padded_w + p);
            std::fill_n(x->padded_q + (p + H) * D, D, 0.f);
            x->padded_w[p + H] = 0.f;
        }
        auto keep = [&](int t, int b) {
            if (b >= blocks || b * B >= (pos0 + t + 1) / ratio) return false;
            if (neg_inf_ties) return b >= blocks / 2;
            return mode == IndexCase::All || (mode == IndexCase::Sparse && t && (b + t) % 3);
        };
        auto run = [&](Result &r, float *q, float *w, int heads) {
            std::fill_n(r.scores, size_t(T) * stride + 2 * guard, canary);
            std::fill_n(r.maxima, size_t(T) * max_blocks, canary);
            std::fill_n(r.ids, size_t(T) * K, -1);
            std::fill_n(r.counts, T, -1);
            for (int t = 0; t < T; ++t)
                for (int b = 0; b < blocks; ++b) r.mask[size_t(t) * blocks + b] = keep(t, b);
            tqllm_cuda::ds41_indexer_select(q, w, x->keys, r.mask, r.mask, r.ids, r.counts, r.scores + guard,
                                            r.maxima, heads, D, K, B, 2048, mode == IndexCase::Source, masked,
                                            ratio, pos0, stride, blocks, T, nullptr);
            check(cudaDeviceSynchronize());
        };
        Result &a = x->got, &b = x->ref;
        run(b, x->padded_q, x->padded_w, H + 1);
        run(a, x->q, x->w, H);
        if (std::memcmp(a.scores, b.scores, sizeof(a.scores)))
            throw std::runtime_error("index score bits differ at pos0=" + std::to_string(pos0));
        if (std::memcmp(a.ids, b.ids, sizeof(a.ids)) || std::memcmp(a.counts, b.counts, sizeof(a.counts)) ||
            std::memcmp(a.mask, b.mask, sizeof(a.mask)) || std::memcmp(a.maxima, b.maxima, sizeof(a.maxima)))
            throw std::runtime_error("index selection differs at pos0=" + std::to_string(pos0));
        for (int t = 0; t < T; ++t) {
            const int n = (pos0 + t + 1) / ratio;
            if (a.counts[t] != std::min(n, K)) throw std::runtime_error("wrong index count");
            if (mode == IndexCase::Source && n && a.mask[size_t(t) * blocks + (n - 1) / B] != 1)
                throw std::runtime_error("missing newest candidate block");
            const float *row = a.scores + guard + size_t(t) * stride;
            for (int k = 0; k < stride; ++k) {
                if (k >= n) {
                    if (row[k] != canary) throw std::runtime_error("index row padding overwritten");
                } else if (masked && !keep(t, k / B)) {
                    if (row[k] != -INFINITY) throw std::runtime_error("wrong masked index score");
                } else if (neg_inf_ties) {
                    if (row[k] != -INFINITY) throw std::runtime_error("wrong negative infinity index score");
                } else if (ties) {
                    const float want = k == 0 ? 0.f : k == 1 ? INFINITY : k == n - 1 ? 1.f + 0x1p-23f : 1.f;
                    if (std::memcmp(row + k, &want, sizeof(float))) throw std::runtime_error("wrong tied index score");
                } else if (row[k] == canary || !std::isfinite(row[k])) {
                    throw std::runtime_error("missing or non-finite index score");
                }
            }
            if (ties) for (int i = 0; i < K; ++i)
                if (a.ids[size_t(t) * K + i] != (i == K - 1 ? n - 1 : i + 1))
                    throw std::runtime_error("wrong index tie order");
            if (neg_inf_ties) for (int i = 0; i < K; ++i)
                if (a.ids[size_t(t) * K + i] != i)
                    throw std::runtime_error("negative infinity ties must retry the full index");
        }
        for (int i = 0; i < guard; ++i)
            if (a.scores[i] != canary || a.scores[guard + size_t(T) * stride + i] != canary)
                throw std::runtime_error("index score guard overwritten");
    } catch (...) {
        cudaFree(x);
        throw;
    }
    check(cudaFree(x));
}

void test_mqa_sparse_attn_512() {
    auto run_case = [](int nh, int D, int win, int pos0, int ckv_rows, int max_topk, bool has_ckv, bool neg_inf_sink,
                       const std::vector<int> &counts) {
        const int T = int(counts.size());
        const int ring_cap = win + T - 1;
        const size_t n = size_t(T) * nh * D;
        float *q = nullptr, *sinks = nullptr, *ring = nullptr, *ckv = nullptr, *out = nullptr;
        int *tk_ids = nullptr, *tk_cnt = nullptr;
        check(cudaMallocManaged(&q, size_t(T) * nh * D * sizeof(float)));
        check(cudaMallocManaged(&sinks, nh * sizeof(float)));
        check(cudaMallocManaged(&ring, size_t(ring_cap) * D * sizeof(float)));
        check(cudaMallocManaged(&ckv, size_t(ckv_rows) * D * sizeof(float)));
        check(cudaMallocManaged(&out, 2 * n * sizeof(float)));
        check(cudaMallocManaged(&tk_ids, size_t(T) * max_topk * sizeof(int)));
        check(cudaMallocManaged(&tk_cnt, size_t(T) * sizeof(int)));
        try {
            std::fill_n(out, 2 * n, std::nanf(""));
            for (int h = 0; h < nh; ++h) sinks[h] = neg_inf_sink && (h == 0) ? -INFINITY : (-0.3f + 0.07f * float(h));
            for (int r = 0; r < ring_cap; ++r)
                for (int d = 0; d < D; ++d) ring[size_t(r) * D + d] = std::sin(float(r * 17 + d * 3)) * 0.25f;
            for (int r = 0; r < ckv_rows; ++r)
                for (int d = 0; d < D; ++d) ckv[size_t(r) * D + d] = std::cos(float(r * 13 + d * 5)) * 0.25f;
            for (int t = 0; t < T; ++t) {
                tk_cnt[t] = counts[t];
                for (int i = 0; i < max_topk; ++i) tk_ids[size_t(t) * max_topk + i] = (i * 5 + t * 3) % ckv_rows;
                for (int h = 0; h < nh; ++h)
                    for (int d = 0; d < D; ++d)
                        q[(size_t(t) * nh + h) * D + d] = std::sin(float(t * 29 + h * 11 + d)) * 0.2f;
            }
            const float scale = 1.f / std::sqrt(float(D));
            tqllm_cuda::ds41_sparse_attn(q, sinks, ring, has_ckv ? ckv : nullptr, tk_ids, tk_cnt, out,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, T, nullptr);
            // Unsplit single-token calls preserve the original FP32 row order, including across ring wrap.
            float *single = out + n;
            for (int t = 0; t < T; ++t) {
                const size_t off = size_t(t) * nh * D;
                tqllm_cuda::ds41_sparse_attn(q + off, sinks, ring, has_ckv ? ckv : nullptr,
                                             tk_ids + size_t(t) * max_topk, tk_cnt + t, single + off,
                                             nh, D, win, ring_cap, pos0 + t, max_topk, scale, has_ckv, 1, nullptr);
            }
            check(cudaDeviceSynchronize());

            double max_err = 0.0;
            for (int t = 0; t < T; ++t) {
                const int pos = pos0 + t;
                const int n_swa = std::min(pos + 1, win);
                const int p_start = pos + 1 - n_swa;
                const int n_comp = has_ckv ? std::clamp(tk_cnt[t], 0, max_topk) : 0;
                for (int h = 0; h < nh; ++h) {
                    const float *qh = q + (size_t(t) * nh + h) * D;
                    double m = std::max(double(sinks[h]), -1e30);
                    std::vector<double> scores;
                    scores.reserve(size_t(n_swa + n_comp));
                    for (int i = 0; i < n_swa; ++i) {
                        const float *kv = ring + size_t((p_start + i) % ring_cap) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                        const double s = dot * scale;
                        scores.push_back(s);
                        if (s > m) m = s;
                    }
                    for (int i = 0; i < n_comp; ++i) {
                        const float *kv = ckv + size_t(tk_ids[size_t(t) * max_topk + i]) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(qh[d]) * kv[d];
                        const double s = dot * scale;
                        scores.push_back(s);
                        if (s > m) m = s;
                    }
                    double den = std::exp(double(sinks[h]) - m);
                    std::vector<double> w(scores.size());
                    for (size_t i = 0; i < scores.size(); ++i) den += (w[i] = std::exp(scores[i] - m));
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int i = 0; i < n_swa; ++i) acc += w[size_t(i)] * ring[size_t((p_start + i) % ring_cap) * D + d];
                        for (int i = 0; i < n_comp; ++i)
                            acc += w[size_t(n_swa + i)] * ckv[size_t(tk_ids[size_t(t) * max_topk + i]) * D + d];
                        const double got = out[(size_t(t) * nh + h) * D + d];
                        if (!std::isfinite(got))
                            throw std::runtime_error("MQA sparse attention produced non-finite output");
                        max_err = std::max(max_err, std::abs(got - acc / den));
                    }
                }
            }
            if (!(max_err < 1e-5)) throw std::runtime_error("MQA sparse attention error: " + std::to_string(max_err));
            if (std::memcmp(out, single, n * sizeof(float)) != 0)
                throw std::runtime_error("MQA prefill differs bitwise from unsplit decode at pos0=" + std::to_string(pos0));
        } catch (...) {
            cudaFree(q); cudaFree(sinks); cudaFree(ring); cudaFree(ckv); cudaFree(out); cudaFree(tk_ids); cudaFree(tk_cnt);
            throw;
        }
        check(cudaFree(q)); check(cudaFree(sinks)); check(cudaFree(ring)); check(cudaFree(ckv));
        check(cudaFree(out)); check(cudaFree(tk_ids)); check(cudaFree(tk_cnt));
    };
    run_case(13, 512, 11, 23, 19, 13, true, true, {0, 9, 11, 13, 8});  // wrapped ring, compressed KV, -inf sink
    run_case(9, 512, 5, 1076, 521, 512, true, true, {-1, 0, 1, 2, 3, 4, 511, 512, 513});  // all tails, count clamps
    run_case(4, 512, 5, 0, 8, 8, false, true, {0, 0, 0, 0, 0, 0});  // SWA only, growing window
    run_case(11, 96, 11, 2, 8, 8, false, false, {0, 0, 0, 0});     // smaller head dimension

    // Split-K FlashDecoding (T=1, D=512 and D=96, S=16, n_total >= 128, including -inf sink and wrapped ring).
    auto run_split = [&](int nh, int D, int win, int ring_cap, int pos0, int max_topk, int n_comp, bool has_ckv, int splits,
                         float special_sink) {
        const float scale = 1.0f / std::sqrt(float(D));
        const int ckv_rows = std::max(1, max_topk + 17);
        float *q = nullptr, *sinks = nullptr, *ring = nullptr, *ckv = nullptr, *out_ref = nullptr, *out_sp = nullptr, *scratch = nullptr;
        int *tk_ids = nullptr, *tk_cnt = nullptr;
        try {
            check(cudaMallocManaged(&q, size_t(nh) * D * sizeof(float)));
            check(cudaMallocManaged(&sinks, size_t(nh) * sizeof(float)));
            check(cudaMallocManaged(&ring, size_t(ring_cap) * D * sizeof(float)));
            check(cudaMallocManaged(&ckv, size_t(ckv_rows) * D * sizeof(float)));
            check(cudaMallocManaged(&out_ref, size_t(nh) * D * sizeof(float)));
            check(cudaMallocManaged(&out_sp, size_t(nh) * D * sizeof(float)));
            check(cudaMallocManaged(&scratch, size_t(splits) * size_t(nh) * (size_t(D) + 2) * sizeof(float)));
            check(cudaMallocManaged(&tk_ids, size_t(max_topk) * sizeof(int)));
            check(cudaMallocManaged(&tk_cnt, sizeof(int)));
            for (int i = 0; i < nh * D; ++i) q[i] = 0.08f * std::sin(0.11f * i + 0.5f);
            for (int h = 0; h < nh; ++h) sinks[h] = (h == nh - 1) ? special_sink : (-0.3f + 0.05f * h);
            scratch[0] = NAN;
            for (int i = 0; i < ring_cap * D; ++i) ring[i] = 0.08f * std::cos(0.07f * i - 0.3f);
            for (int i = 0; i < ckv_rows * D; ++i) ckv[i] = 0.08f * std::sin(0.13f * i + 1.1f);
            tk_cnt[0] = n_comp;
            for (int i = 0; i < max_topk; ++i) tk_ids[i] = (i * 5 + 3) % ckv_rows;

            tqllm_cuda::ds41_sparse_attn(q, sinks, ring, has_ckv ? ckv : nullptr, tk_ids, tk_cnt, out_ref,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 1, nullptr);
            tqllm_cuda::ds41_sparse_attn(q, sinks, ring, has_ckv ? ckv : nullptr, tk_ids, tk_cnt, out_sp,
                                         nh, D, win, ring_cap, pos0, max_topk, scale, has_ckv, 1, nullptr, scratch, splits);
            check(cudaDeviceSynchronize());
            if (!std::isfinite(scratch[0])) throw std::runtime_error("Split-K MQA did not write partial output");
            double max_err = 0.0;
            for (int i = 0; i < nh * D; ++i) {
                if (i / D == nh - 1 && std::isnan(special_sink)) {
                    if (!std::isnan(out_ref[i]) || !std::isnan(out_sp[i]))
                        throw std::runtime_error("Split-K and single-block MQA must both propagate a NaN sink");
                    continue;
                }
                if (!std::isfinite(out_ref[i]) || !std::isfinite(out_sp[i]))
                    throw std::runtime_error("Split-K or single-block MQA produced non-finite output for a valid sink");
                max_err = std::max(max_err, std::abs(double(out_sp[i]) - double(out_ref[i])));
            }
            if (!(max_err < 1e-5)) throw std::runtime_error("Split-K MQA error: " + std::to_string(max_err));
        } catch (...) {
            cudaFree(q); cudaFree(sinks); cudaFree(ring); cudaFree(ckv);
            cudaFree(out_ref); cudaFree(out_sp); cudaFree(scratch); cudaFree(tk_ids); cudaFree(tk_cnt);
            throw;
        }
        check(cudaFree(q)); check(cudaFree(sinks)); check(cudaFree(ring)); check(cudaFree(ckv));
        check(cudaFree(out_ref)); check(cudaFree(out_sp)); check(cudaFree(scratch));
        check(cudaFree(tk_ids)); check(cudaFree(tk_cnt));
    };
    run_split(64, 512, 256, 300, 417, 192, 160, true, 16, -INFINITY);
    run_split(13, 96, 160, 200, 220, 64, 0, false, 16, -INFINITY);
    run_split(13, 96, 160, 200, 220, 64, 0, false, 16, NAN);
}

void test_oa_grouped_f32() {
    if (!tqllm::has_mma_m16n8()) return;

    struct DevBuf {
        void *p = nullptr;
        explicit DevBuf(size_t bytes) { check(cudaMalloc(&p, bytes)); }
        DevBuf(const DevBuf &) = delete;
        DevBuf &operator=(const DevBuf &) = delete;
        ~DevBuf() { if (p) cudaFree(p); }
    };
    struct TiledGuard {
        bool prev;
        TiledGuard() : prev(tqllm_cuda::is_tiled_experts()) {}
        ~TiledGuard() { tqllm_cuda::set_tiled_experts(prev); }
    };

    auto make_raw = [](uint32_t ggml_type, int rows, int cols, uint32_t seed) {
        const size_t blk_bytes = ggml_type == tqllm::GGML_Q6_K ? 210u :
                                 ggml_type == tqllm::GGML_Q5_K ? 176u : 144u;
        const size_t nb = size_t(rows) * size_t(cols / 256);
        std::vector<char> raw(nb * blk_bytes);
        std::mt19937 rng(seed);
        for (size_t b = 0; b < nb; ++b) {
            auto *p = reinterpret_cast<uint8_t *>(raw.data() + b * blk_bytes);
            for (size_t i = 0; i < blk_bytes; ++i) p[i] = uint8_t(rng());
            if (ggml_type == tqllm::GGML_Q6_K) {
                p[209] = uint8_t((p[209] & 0x83u) | 0x04u);  // bounded finite signed FP16 d
            } else {
                p[1] = 0x06u;  // bounded finite FP16 d
                p[3] = 0x16u;  // bounded finite FP16 dmin
            }
        }
        return raw;
    };

    auto verify_case = [&](uint32_t ggml_type, int groups, int rank, int width, bool toggle_tiled, uint32_t seed) {
        const int total_rows = groups * rank;
        const int total_in = groups * width;
        const auto *loader = tqllm::weight_format(ggml_type);
        if (!loader) throw std::runtime_error("missing production weight format loader");
        const auto raw = make_raw(ggml_type, total_rows, width, seed);
        std::vector<std::unique_ptr<DevBuf>> owned;
        auto up = [&](const void *src, size_t bytes) -> const void * {
            owned.push_back(std::make_unique<DevBuf>(bytes));
            check(cudaMemcpy(owned.back()->p, src, bytes, cudaMemcpyHostToDevice));
            return owned.back()->p;
        };
        const tqllm::Mat mat = loader->load(raw, total_rows, width, up, nullptr);
        const size_t rb = mat.fmt->row_bytes(width), ab = mat.fmt->aux_row_bytes(width);
        if (!rb || !ab) throw std::runtime_error("loaded OA test matrix is not row-sliceable");

        std::vector<float> hx(static_cast<size_t>(total_in));
        std::mt19937 rng(seed + 99u);
        for (int i = 0; i < total_in; ++i)
            hx[size_t(i)] = float(int(rng() >> 8) - 8388608) / 4194304.f;
        for (int g = 0; g < groups; ++g) {
            float *p = hx.data() + size_t(g) * width;
            p[0] = float(g + 1);
            p[1] = 1.f + 1.f / 2048.f;
            p[width - 2] = 1.f / 16777216.f;
            p[width - 1] = float(g + 1) * -0.75f;
        }
        std::vector<int> hids(static_cast<size_t>(groups));
        std::iota(hids.begin(), hids.end(), 0);

        DevBuf d_att(size_t(total_in) * sizeof(float));
        DevBuf d_gin(size_t(width) * sizeof(float));
        DevBuf d_gout(size_t(rank) * sizeof(float));
        DevBuf d_xh(size_t(total_in) * sizeof(__half));
        DevBuf d_ids(size_t(groups) * sizeof(int));
        DevBuf d_ref(3 * size_t(total_rows) * sizeof(float));
        DevBuf d_got(3 * size_t(total_rows) * sizeof(float));
        check(cudaMemcpy(d_att.p, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids.p, hids.data(), hids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemset(d_ref.p, 0xff, 3 * size_t(total_rows) * sizeof(float)));
        check(cudaMemset(d_got.p, 0xff, 3 * size_t(total_rows) * sizeof(float)));

        auto *att = static_cast<const float *>(d_att.p);
        auto *gin = static_cast<float *>(d_gin.p);
        auto *gout = static_cast<float *>(d_gout.p);
        auto *xh = static_cast<__half *>(d_xh.p);
        auto *ids = static_cast<const int *>(d_ids.p);
        auto *ref_mid = static_cast<float *>(d_ref.p) + total_rows;
        auto *got_mid = static_cast<float *>(d_got.p) + total_rows;

        // Reference: production per-group gather -> f32_to_half -> sliced matvec_f32 -> scatter.
        for (int g = 0; g < groups; ++g) {
            tqllm::Mat slice = mat;
            slice.rows = rank;
            slice.p = static_cast<const char *>(mat.p) + size_t(g) * size_t(rank) * rb;
            slice.aux = static_cast<const char *>(mat.aux) + size_t(g) * size_t(rank) * ab;
            tqllm_cuda::common::gather_cols(att, total_in, g * width, width, 1, gin, nullptr);
            tqllm_cuda::common::f32_to_half(gin, xh, width, nullptr);
            slice.fmt->matvec_f32(slice, xh, gout, 1, nullptr);
            tqllm_cuda::ds41_scatter_cols(gout, rank, total_rows, g * rank, 1, ref_mid, nullptr);
        }

        // Candidate: one f32_to_half + one grouped FP32 launch (also with set_tiled_experts toggled on).
        TiledGuard tiled_guard;
        if (toggle_tiled) tqllm_cuda::set_tiled_experts(true);
        check(cudaMemset(d_xh.p, 0xff, size_t(total_in) * sizeof(__half)));
        tqllm_cuda::common::f32_to_half(att, xh, total_in, nullptr);
        if (!mat.fmt->grouped_matvec_f32_supported(mat, groups, rank, xh, got_mid, ids))
            throw std::runtime_error("WeightFormat::grouped_matvec_f32_supported unexpectedly rejected valid Q5_K/Q6_K OA");
        if (!mat.fmt->grouped_matvec_f32(mat, xh, got_mid, groups, rank, ids, nullptr))
            throw std::runtime_error("WeightFormat::grouped_matvec_f32 unexpectedly failed on valid Q5_K/Q6_K OA");
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> ref_bits(3 * size_t(total_rows)), got_bits(3 * size_t(total_rows));
        check(cudaMemcpy(ref_bits.data(), d_ref.p, ref_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_bits.data(), d_got.p, got_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ref_bits.size(); ++i) {
            const bool is_guard = i < size_t(total_rows) || i >= 2 * size_t(total_rows);
            const uint32_t want = is_guard ? 0xffffffffu : ref_bits[i];
            if (got_bits[i] != want || (!is_guard && (got_bits[i] & 0x7f800000u) == 0x7f800000u)) {
                throw std::runtime_error("OA grouped FP32 mismatch type=" + std::to_string(ggml_type) +
                                         " tiled=" + std::to_string(int(toggle_tiled)) +
                                         " idx=" + std::to_string(i));
            }
        }
    };

    // Cover NW=2 (256), NW=4 (512), NW=8 (768 and production 4096), tail ranks, and set_tiled_experts(true).
    for (uint32_t type : {uint32_t(tqllm::GGML_Q6_K), uint32_t(tqllm::GGML_Q5_K)}) {
        verify_case(type, 8, 1024, 4096, false, 4101u + type);
        verify_case(type, 8, 1024, 4096, true,  4101u + type);
        verify_case(type, 8, 19,   256,  true,  4201u + type);
        verify_case(type, 3, 33,   512,  true,  4301u + type);
        verify_case(type, 2, 16,   768,  false, 4401u + type);
    }

    // Guards and fallback checks: unsupported formats, tiled dense, max_matvec_cols, geometry, alignments, capabilities.
    {
        constexpr int G = 4, R = 16, K = 256;
        std::vector<std::unique_ptr<DevBuf>> owned;
        auto up = [&](const void *src, size_t bytes) -> const void * {
            owned.push_back(std::make_unique<DevBuf>(bytes));
            check(cudaMemcpy(owned.back()->p, src, bytes, cudaMemcpyHostToDevice));
            return owned.back()->p;
        };
        const tqllm::Mat k6 = tqllm::weight_format(tqllm::GGML_Q6_K)->load(make_raw(tqllm::GGML_Q6_K, G * R, K, 5001u), G * R, K, up, nullptr);
        const tqllm::Mat k5 = tqllm::weight_format(tqllm::GGML_Q5_K)->load(make_raw(tqllm::GGML_Q5_K, G * R, K, 5002u), G * R, K, up, nullptr);
        const tqllm::Mat k4 = tqllm::weight_format(tqllm::GGML_Q4_K)->load(make_raw(tqllm::GGML_Q4_K, G * R, K, 5003u), G * R, K, up, nullptr);
        tqllm::Mat k6_tiled = tqllm::weight_format(tqllm::GGML_Q6_K)->load(make_raw(tqllm::GGML_Q6_K, G * R, K, 5004u), G * R, K, up, nullptr);
        if (!tqllm::tile_dense(k6_tiled)) throw std::runtime_error("tile_dense unexpectedly failed on K6");
        const std::vector<char> bf16_raw(size_t(G * R) * K * sizeof(uint16_t), 0);
        const tqllm::Mat bf16 = tqllm::weight_format(tqllm::GGML_BF16)->load(bf16_raw, G * R, K, up, nullptr);

        DevBuf d_xh(size_t(G * K + 8) * sizeof(__half));
        DevBuf d_y(size_t(G * R + 4) * sizeof(float));
        DevBuf d_ids(size_t(G + 4) * sizeof(int));
        auto *xh = static_cast<const __half *>(d_xh.p);
        auto *y = static_cast<float *>(d_y.p);
        auto *ids = static_cast<const int *>(d_ids.p);

        auto expect_reject = [&](const tqllm::Mat &m, int g, int r, const __half *xp, float *yp, const int *ip,
                                 const char *why) {
            check(cudaMemset(d_y.p, 0xff, size_t(G * R) * sizeof(float)));
            const bool ran = m.fmt ? m.fmt->grouped_matvec_f32(m, xp, yp, g, r, ip, nullptr)
                                   : tqllm::u4h_grouped_matvec_f32(m, xp, yp, g, r, ip, nullptr);
            if (ran)
                throw std::runtime_error(std::string("grouped_matvec_f32 should reject: ") + why);
            check(cudaDeviceSynchronize());
            std::vector<uint32_t> bits(size_t(G * R));
            check(cudaMemcpy(bits.data(), d_y.p, bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (uint32_t v : bits)
                if (v != 0xffffffffu)
                    throw std::runtime_error(std::string("rejected call modified output: ") + why);
        };

        // Unsupported formats & untiled-only contract.
        expect_reject(k4, G, R, xh, y, ids, "Q4_K (u4h_id=1)");
        expect_reject(bf16, G, R, xh, y, ids, "BF16 (u4h_id=-1)");
        expect_reject(k6_tiled, G, R, xh, y, ids, "DenseTiled K6T");
        tqllm::Mat f32 = k6;
        f32.fmt = nullptr;
        expect_reject(f32, G, R, xh, y, ids, "null WeightFormat (F32)");

        // Wrapper honoring max_matvec_cols() and basis().
        struct WrapFormat final : tqllm::WeightFormat {
            const tqllm::WeightFormat *base;
            int max_cols;
            tqllm::Basis b;
            WrapFormat(const tqllm::WeightFormat *f, int mc, tqllm::Basis bs) : base(f), max_cols(mc), b(bs) {}
            const char *name() const override { return base->name(); }
            tqllm::Basis basis() const override { return b; }
            int u4h_id() const override { return base->u4h_id(); }
            int max_matvec_cols() const override { return max_cols; }
            size_t row_bytes(int cols) const override { return base->row_bytes(cols); }
            size_t aux_row_bytes(int cols) const override { return base->aux_row_bytes(cols); }
            tqllm::Mat load(const std::vector<char> &, int, int, const tqllm::Upload &, cudaStream_t) const override { return {}; }
            void matvec(const tqllm::Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {}
            void dequant_h(const tqllm::Mat &, __half *, cudaStream_t) const override {}
        };
        WrapFormat zero_cols(k6.fmt, 0, tqllm::Basis::Plain);
        WrapFormat rot_basis(k6.fmt, 8, tqllm::Basis::Tq4Rot128);
        tqllm::Mat k6_zero_cols = k6; k6_zero_cols.fmt = &zero_cols;
        tqllm::Mat k6_rot = k6; k6_rot.fmt = &rot_basis;
        expect_reject(k6_zero_cols, G, R, xh, y, ids, "max_matvec_cols() == 0");
        expect_reject(k6_rot, G, R, xh, y, ids, "non-Plain basis");

        // Geometry guards.
        expect_reject(k6, 0, R, xh, y, ids, "groups == 0");
        expect_reject(k6, 65536, 1, xh, y, ids, "groups > 65535");
        expect_reject(k6, G, 0, xh, y, ids, "rows_per_group == 0");
        expect_reject(k6, G, R - 1, xh, y, ids, "groups * rows_per_group != w.rows");
        tqllm::Mat bad_cols = k6; bad_cols.cols = 128;
        expect_reject(bad_cols, G, R, xh, y, ids, "cols % 256 != 0");

        // Alignment & null pointer guards.
        expect_reject(k6, G, R, xh + 1, y, ids, "misaligned xh (2B)");
        expect_reject(k6, G, R, nullptr, y, ids, "null xh");
        expect_reject(k6, G, R, xh, nullptr, ids, "null y");
        expect_reject(k6, G, R, xh, y, nullptr, "null group_ids");
        tqllm::Mat k6_bad_p = k6; k6_bad_p.p = static_cast<const char *>(k6.p) + 4;
        expect_reject(k6_bad_p, G, R, xh, y, ids, "misaligned K6 w.p (4B)");
        tqllm::Mat k6_bad_a = k6; k6_bad_a.aux = static_cast<const char *>(k6.aux) + 2;
        expect_reject(k6_bad_a, G, R, xh, y, ids, "misaligned K6 w.aux (2B)");
        tqllm::Mat k5_bad_p = k5; k5_bad_p.p = static_cast<const char *>(k5.p) + 2;
        expect_reject(k5_bad_p, G, R, xh, y, ids, "misaligned K5 w.p (2B)");
        tqllm::Mat k5_bad_a = k5; k5_bad_a.aux = static_cast<const char *>(k5.aux) + 8;
        expect_reject(k5_bad_a, G, R, xh, y, ids, "misaligned K5 w.aux (8B)");

        // Native device capability guard (sm_70 / sm_75 rejected; sm_80 / sm_86 accepted).
        if (tqllm::u4h_grouped_matvec_f32_can_run(k6, G, R, tqllm::device_caps_of(70), xh, y, ids) ||
            tqllm::u4h_grouped_matvec_f32_can_run(k6, G, R, tqllm::device_caps_of(75), xh, y, ids) ||
            tqllm::u4h_grouped_matvec_f32_can_run(k5, G, R, tqllm::device_caps_of(70), xh, y, ids))
            throw std::runtime_error("capability guard failed to reject sm_70/sm_75");
        if (!tqllm::u4h_grouped_matvec_f32_can_run(k6, G, R, tqllm::device_caps_of(80), xh, y, ids) ||
            !tqllm::u4h_grouped_matvec_f32_can_run(k5, G, R, tqllm::device_caps_of(86), xh, y, ids))
            throw std::runtime_error("capability guard failed to accept sm_80/sm_86");
    }
}

void test_fp4_compact_kv() {
    auto bits_of = [](float x) -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return u;
    };
    auto decode_e2m1_host = [](uint32_t c) -> float {
        const uint32_t m = c & 7u;
        const uint32_t mag = m <= 1u ? (m ? 0x3f000000u : 0u) : (0x3f000000u + (m << 22));
        const uint32_t u = ((c & 8u) << 28) | mag;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto decode_e4m3_host = [](uint32_t u) -> float {
        if (u == 127u) return INFINITY;
        const uint32_t e = u >> 3;
        const uint32_t m = u & 7u;
        if (e == 0u) return float(m) * (1.0f / 512.0f);
        const uint32_t bits = ((e + 120u) << 23) | (m << 20);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    auto decode_e8m0_host = [](uint32_t u) -> float {
        const uint32_t bits = (u & 0xffu) << 23;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };

    // 1. Exhaustive E4M3FN scales (1..126 + Inf sentinel), E2M1 grid + ties + -0.0f + NaN + Inf,
    //    and E8M0 scales across 2^-126..2^126 + Inf.
    {
        const int D = 512, idx_d = 128, n_rows = 8, dst_row0 = 3, total_rows = dst_row0 + n_rows;
        std::vector<float> h_ckv(size_t(n_rows) * D, 0.0f);
        std::vector<float> h_ik(size_t(n_rows) * idx_d, 0.0f);
        const float grid[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        // Cover all 126 positive E4M3 scales in blocks 0..125, plus special cases in remaining blocks.
        for (int blk = 0; blk < 126; ++blk) {
            const float sc = decode_e4m3_host(uint32_t(blk + 1));
            for (int j = 0; j < 16; ++j) h_ckv[size_t(blk) * 16 + j] = grid[j] * sc;
        }
        // Tie-to-even midpoints (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0) and -0.0f in block 126.
        const float ties[16] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f,
                                -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f, -0.0f};
        for (int j = 0; j < 16; ++j) h_ckv[126 * 16 + j] = ties[j];
        // Nonfinite block 127: +Inf scale with finite + -0.0 + Inf elements; block 128: NaN mixed with finite.
        h_ckv[127 * 16 + 0] = INFINITY;
        h_ckv[127 * 16 + 1] = -INFINITY;
        h_ckv[127 * 16 + 2] = 1.0f;
        h_ckv[127 * 16 + 3] = -0.0f;
        h_ckv[128 * 16 + 0] = NAN;
        h_ckv[128 * 16 + 1] = 2.0f;
        // Fill remaining CKV blocks and IK blocks with wide dynamic range + E8M0 extremes.
        std::mt19937 rng(0x4f4b56u);
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (size_t i = 129 * 16; i < h_ckv.size(); ++i) h_ckv[i] = dist(rng);
        for (int b = 0; b < n_rows * (idx_d / 32); ++b) {
            const float sc = (b == 0) ? std::ldexp(1.0f, -126) :
                             (b == 1) ? std::ldexp(1.0f, 126) :
                             (b == 2) ? INFINITY :
                             std::ldexp(1.0f, (b * 9) % 40 - 20);
            for (int j = 0; j < 32; ++j) {
                h_ik[size_t(b) * 32 + j] = (b == 2 && j == 0) ? INFINITY :
                                           (b == 2 && j == 1) ? 1.0f :
                                           (b == 3 && j == 0) ? NAN :
                                           (b == 2 ? -0.0f : grid[j & 15] * sc);
            }
        }

        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        if (ckv_rb != 288u || ik_rb != 80u) throw std::runtime_error("unexpected packed FP4 row bytes");

        float *d_ckv_in = nullptr, *d_ik_in = nullptr, *d_ckv_ref = nullptr, *d_ik_ref = nullptr;
        uint8_t *d_ckv_fp4 = nullptr, *d_ik_fp4 = nullptr;
        check(cudaMalloc(&d_ckv_in, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_ik_in, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ckv_ref, size_t(total_rows) * D * sizeof(float)));
        check(cudaMalloc(&d_ik_ref, size_t(total_rows) * idx_d * sizeof(float)));
        check(cudaMalloc(&d_ckv_fp4, size_t(total_rows) * ckv_rb));
        check(cudaMalloc(&d_ik_fp4, size_t(total_rows) * ik_rb));
        check(cudaMemset(d_ckv_fp4, 0xa5, size_t(total_rows) * ckv_rb));
        check(cudaMemset(d_ik_fp4, 0xa5, size_t(total_rows) * ik_rb));
        check(cudaMemcpy(d_ckv_in, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik_in, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_ckv_write_fp4(d_ckv_in, d_ik_in, d_ckv_fp4, d_ik_fp4, D, idx_d, dst_row0, n_rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ckv_in, n_rows, D, 16, true, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik_in, n_rows, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_ckv_write(d_ckv_in, d_ik_in, d_ckv_ref, d_ik_ref, D, idx_d, dst_row0, n_rows, nullptr);
        check(cudaDeviceSynchronize());

        std::vector<float> ref_ckv(size_t(total_rows) * D), ref_ik(size_t(total_rows) * idx_d);
        std::vector<uint8_t> got_ckv(size_t(total_rows) * ckv_rb), got_ik(size_t(total_rows) * ik_rb);
        check(cudaMemcpy(ref_ckv.data(), d_ckv_ref, ref_ckv.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ref_ik.data(), d_ik_ref, ref_ik.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ckv.data(), d_ckv_fp4, got_ckv.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ik.data(), d_ik_fp4, got_ik.size(), cudaMemcpyDeviceToHost));

        // Guard untouched prefix rows [0, dst_row0).
        for (size_t i = 0; i < size_t(dst_row0) * ckv_rb; ++i)
            if (got_ckv[i] != 0xa5) throw std::runtime_error("ckv_fp4 overwrote rows before dst_row0");
        for (size_t i = 0; i < size_t(dst_row0) * ik_rb; ++i)
            if (got_ik[i] != 0xa5) throw std::runtime_error("ik_fp4 overwrote rows before dst_row0");

        for (int r = dst_row0; r < total_rows; ++r) {
            const uint8_t *rc = got_ckv.data() + size_t(r) * ckv_rb;
            for (int d = 0; d < D; ++d) {
                const uint32_t nib = (uint32_t(rc[d >> 1]) >> ((d & 1) << 2)) & 0xfu;
                const float dec = decode_e2m1_host(nib) * decode_e4m3_host(rc[(D >> 1) + (d >> 4)]);
                const float exp = ref_ckv[size_t(r) * D + d];
                if (std::isnan(exp) ? !std::isnan(dec) : bits_of(dec) != bits_of(exp))
                    throw std::runtime_error("ckv_fp4 bit mismatch at row=" + std::to_string(r) + " d=" + std::to_string(d));
            }
            const uint8_t *ri = got_ik.data() + size_t(r) * ik_rb;
            for (int d = 0; d < idx_d; ++d) {
                const uint32_t nib = (uint32_t(ri[d >> 1]) >> ((d & 1) << 2)) & 0xfu;
                const float dec = decode_e2m1_host(nib) * decode_e8m0_host(ri[(idx_d >> 1) + (d >> 5)]);
                const float exp = ref_ik[size_t(r) * idx_d + d];
                if (std::isnan(exp) ? !std::isnan(dec) : bits_of(dec) != bits_of(exp))
                    throw std::runtime_error("ik_fp4 bit mismatch at row=" + std::to_string(r) + " d=" + std::to_string(d));
            }
            for (size_t p = size_t(idx_d / 32); p < tqllm_cuda::ds41_fp4_scales_padded(idx_d, 32); ++p)
                if (ri[(idx_d >> 1) + p] != 0) throw std::runtime_error("ik_fp4 trailing scale padding not zeroed");
        }
        check(cudaFree(d_ckv_in)); check(cudaFree(d_ik_in));
        check(cudaFree(d_ckv_ref)); check(cudaFree(d_ik_ref));
        check(cudaFree(d_ckv_fp4)); check(cudaFree(d_ik_fp4));
    }

    // 2. Indexer bit-identity: W4 k_idx_score_4 (idx_h=32, idx_d=128, blk=8) and generic k_idx_score (idx_h=4, idx_d=64).
    auto run_idx_case = [&](int idx_h, int idx_d, int cand_blk, int T, int pos0, int ratio, bool src, bool mask) {
        const int max_valid = (pos0 + T) / ratio;
        const int top_k = std::min(16, max_valid);
        const int stride_blk = (max_valid + cand_blk - 1) / cand_blk;
        const size_t ik_rb = tqllm_cuda::ds41_fp4_row_bytes(idx_d, 32);
        std::mt19937 rng(uint32_t(idx_h * 1009 + idx_d * 17 + pos0 + int(src) * 3 + int(mask) * 7));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_iq(size_t(T) * idx_h * idx_d), h_iw(size_t(T) * idx_h), h_ik(size_t(max_valid) * idx_d);
        for (float &v : h_iq) v = dist(rng);
        for (float &v : h_iw) v = 0.25f + std::fabs(dist(rng));
        for (float &v : h_ik) v = dist(rng);
        std::vector<uint8_t> h_mask(size_t(T) * stride_blk, 0);
        for (size_t i = 0; i < h_mask.size(); ++i) h_mask[i] = uint8_t((i * 5 + 1) % 3 != 0);

        float *d_iq = nullptr, *d_iw = nullptr, *d_ik = nullptr, *d_sc0 = nullptr, *d_sc1 = nullptr;
        float *d_bm0 = nullptr, *d_bm1 = nullptr;
        uint8_t *d_ik4 = nullptr, *d_m0 = nullptr, *d_m1 = nullptr;
        int *d_id0 = nullptr, *d_id1 = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        check(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        check(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        check(cudaMalloc(&d_ik, h_ik.size() * sizeof(float)));
        check(cudaMalloc(&d_ik4, size_t(max_valid) * ik_rb));
        check(cudaMalloc(&d_sc0, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_sc1, size_t(T) * max_valid * sizeof(float)));
        check(cudaMalloc(&d_bm0, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_bm1, size_t(T) * stride_blk * sizeof(float)));
        check(cudaMalloc(&d_m0, h_mask.size())); check(cudaMalloc(&d_m1, h_mask.size()));
        check(cudaMalloc(&d_id0, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_id1, size_t(T) * top_k * sizeof(int)));
        check(cudaMalloc(&d_c0, size_t(T) * sizeof(int)));
        check(cudaMalloc(&d_c1, size_t(T) * sizeof(int)));
        check(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m0, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_m1, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

        tqllm_cuda::ds41_ckv_write_fp4(nullptr, d_ik, nullptr, d_ik4, 0, idx_d, 0, max_valid, nullptr);
        tqllm_cuda::ds41_fp4_round(d_ik, max_valid, idx_d, 32, false, nullptr);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik, d_m0, d_m0, d_id0, d_c0, d_sc0, d_bm0,
                                        idx_h, idx_d, top_k, cand_blk, std::max(1, stride_blk / 2),
                                        src, mask, ratio, pos0, max_valid, stride_blk, T, nullptr, stride_blk, false);
        tqllm_cuda::ds41_indexer_select(d_iq, d_iw, d_ik4, d_m1, d_m1, d_id1, d_c1, d_sc1, d_bm1,
                                        idx_h, idx_d, top_k, cand_blk, std::max(1, stride_blk / 2),
                                        src, mask, ratio, pos0, max_valid, stride_blk, T, nullptr, stride_blk, true);
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> sc0(size_t(T) * max_valid), sc1(size_t(T) * max_valid);
        std::vector<int> id0(size_t(T) * top_k), id1(size_t(T) * top_k), c0(T), c1(T);
        std::vector<uint8_t> m0(h_mask.size()), m1(h_mask.size());
        check(cudaMemcpy(sc0.data(), d_sc0, sc0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sc1.data(), d_sc1, sc1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id0.data(), d_id0, id0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(id1.data(), d_id1, id1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c0.data(), d_c0, c0.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(c1.data(), d_c1, c1.size() * sizeof(int), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m0.data(), d_m0, m0.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(m1.data(), d_m1, m1.size(), cudaMemcpyDeviceToHost));
        if (sc0 != sc1 || id0 != id1 || c0 != c1 || m0 != m1)
            throw std::runtime_error("indexer ik_fp4 differs from rounded FP32");

        check(cudaFree(d_iq)); check(cudaFree(d_iw)); check(cudaFree(d_ik)); check(cudaFree(d_ik4));
        check(cudaFree(d_sc0)); check(cudaFree(d_sc1)); check(cudaFree(d_bm0)); check(cudaFree(d_bm1));
        check(cudaFree(d_m0)); check(cudaFree(d_m1)); check(cudaFree(d_id0)); check(cudaFree(d_id1));
        check(cudaFree(d_c0)); check(cudaFree(d_c1));
    };
    run_idx_case(32, 128, 8, 5, 53, 1, true, false);   // W4 pack4 source with non-multiple-of-4 tail
    run_idx_case(32, 128, 8, 5, 111, 2, false, true);  // W4 pack4 masked consumer
    run_idx_case(4, 64, 4, 4, 37, 1, true, false);     // generic k_idx_score<true>

    // 3. Sparse attention bit-identity across all paths:
    //    pack4 D=512, non-pack4 D=512, Split-K D=512, Split-K D=64, MQA D=64, scalar nh=2 D=512.
    auto run_attn_case = [&](int nh, int D, int T, int win, int ring_cap, int pos0, int max_topk, int n_comp,
                             int split_k, bool misalign_fp4) {
        const int n_ckv_rows = std::max(max_topk + 13, 64);
        const size_t ckv_rb = tqllm_cuda::ds41_fp4_row_bytes(D, 16);
        std::mt19937 rng(uint32_t(nh * 313 + D * 19 + T * 7 + split_k * 5 + int(misalign_fp4)));
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> h_q(size_t(T) * nh * D), h_sinks(nh), h_ring(size_t(ring_cap) * D);
        std::vector<float> h_ckv(size_t(n_ckv_rows) * D);
        for (float &v : h_q) v = dist(rng);
        for (float &v : h_sinks) v = dist(rng);
        h_sinks[0] = -INFINITY;
        for (float &v : h_ring) v = dist(rng);
        for (float &v : h_ckv) v = dist(rng);
        std::vector<int> h_ids(size_t(T) * max_topk), h_cnt(T, n_comp);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < max_topk; ++i) h_ids[size_t(t) * max_topk + i] = (t * 7 + i * 3) % n_ckv_rows;

        float *d_q = nullptr, *d_s = nullptr, *d_r = nullptr, *d_c = nullptr;
        float *d_o0 = nullptr, *d_o1 = nullptr, *d_sp = nullptr;
        uint8_t *d_c4_base = nullptr;
        int *d_ids = nullptr, *d_cnt = nullptr;
        check(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_s, h_sinks.size() * sizeof(float)));
        check(cudaMalloc(&d_r, h_ring.size() * sizeof(float)));
        check(cudaMalloc(&d_c, h_ckv.size() * sizeof(float)));
        check(cudaMalloc(&d_c4_base, size_t(n_ckv_rows) * ckv_rb + 16));
        check(cudaMalloc(&d_o0, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_o1, h_q.size() * sizeof(float)));
        check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
        check(cudaMalloc(&d_cnt, h_cnt.size() * sizeof(int)));
        if (split_k > 0) check(cudaMalloc(&d_sp, size_t(T) * size_t(split_k) * nh * (D + 2) * sizeof(float)));
        check(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_r, h_ring.data(), h_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_c, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));

        const bool tc_path = !misalign_fp4 && D == 512 && nh >= 16 && (T > 1 || split_k >= 2) && tqllm::has_mma_m16n8();
        uint8_t *d_c4 = d_c4_base + (misalign_fp4 ? 4 : 0);
        if (tc_path) tqllm_cuda::ds41_fp8_round(d_r, ring_cap, D, nullptr);
        tqllm_cuda::ds41_ckv_write_fp4(d_c, nullptr, d_c4, nullptr, D, 0, 0, n_ckv_rows, nullptr);
        tqllm_cuda::ds41_fp4_round(d_c, n_ckv_rows, D, 16, true, nullptr);
        const float scale = 1.0f / std::sqrt(float(D));
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r, d_c, d_ids, d_cnt, d_o0,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, false);
        tqllm_cuda::ds41_sparse_attn(d_q, d_s, d_r, d_c4, d_ids, d_cnt, d_o1,
                                     nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, d_sp, split_k, true);
        check(cudaDeviceSynchronize());

        std::vector<uint32_t> o0(h_q.size()), o1(h_q.size());
        check(cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (misalign_fp4 || tc_path) {
            // Misaligned FP4 falls back to scalar block_sum; TC prefill uses dual-FP16 MMA on FP8/FP4-rounded KV.
            std::vector<float> f0(h_q.size()), f1(h_q.size());
            std::memcpy(f0.data(), o0.data(), o0.size() * sizeof(uint32_t));
            std::memcpy(f1.data(), o1.data(), o1.size() * sizeof(uint32_t));
            const float tol = tc_path ? 5e-6f : 1e-5f;
            for (size_t i = 0; i < f0.size(); ++i)
                if (!std::isfinite(f1[i]) || std::fabs(f0[i] - f1[i]) > tol)
                    throw std::runtime_error("ckv_fp4 dispatch mismatch");
        } else if (o0 != o1) {
            throw std::runtime_error("sparse_attn ckv_fp4 bit mismatch (nh=" + std::to_string(nh) +
                                     " D=" + std::to_string(D) + " T=" + std::to_string(T) +
                                     " split=" + std::to_string(split_k) + ")");
        }
        check(cudaFree(d_q)); check(cudaFree(d_s)); check(cudaFree(d_r)); check(cudaFree(d_c));
        check(cudaFree(d_c4_base)); check(cudaFree(d_o0)); check(cudaFree(d_o1));
        check(cudaFree(d_ids)); check(cudaFree(d_cnt));
        if (d_sp) check(cudaFree(d_sp));
    };
    run_attn_case(64, 512, 7, 11, 23, 19, 13, 11, 0, false);       // TC D=512 wrapped SWA + CKV seam
    run_attn_case(13, 512, 7, 11, 23, 19, 13, 11, 0, false);       // pack4 D=512 (4 <= nh < 16) bitwise FP4
    run_attn_case(13, 512, 1, 11, 23, 19, 13, 11, 0, false);       // non-pack4 MQA D=512 (T=1 unsplit)
    run_attn_case(13, 512, 2, 11, 23, 19, 520, 17, 0, false);      // non-pack4 MQA D=512 (max_topk > 512)
    run_attn_case(64, 512, 1, 128, 256, 300, 192, 160, 16, false); // Split-K D=512 (T=1)
    run_attn_case(64, 512, 5, 128, 256, 300, 192, 160, 6, false);  // Split-K D=512 (T=5 verify)
    run_attn_case(13, 64, 1, 128, 256, 300, 192, 160, 8, false);   // Split-K D=64
    run_attn_case(13, 64, 5, 11, 23, 19, 13, 11, 0, false);        // generic MQA D=64
    run_attn_case(2, 512, 3, 11, 23, 19, 13, 11, 0, false);        // scalar k_sparse_attn<true> (nh=2)
    run_attn_case(8, 512, 3, 11, 23, 19, 13, 11, 0, true);         // misaligned ckv_fp4 -> scalar fallback
}

void test_dspark_gpu_experts_supported() {
    auto check_case = [](std::vector<uint32_t> types, bool expected, const char *label) {
        tqllm::Ds41DsparkSplitInfo info;
        info.routed_expert_types = std::move(types);
        if (tqllm::ds41_dspark_gpu_experts_supported(info) != expected)
            throw std::runtime_error(std::string("ds41_dspark_gpu_experts_supported mismatch: ") + label);
    };
    check_case({tqllm::GGML_MXFP4}, true, "MXFP4");
    check_case({tqllm::GGML_X3}, tqllm::has_mma_m16n8(), "X3");
    check_case({tqllm::GGML_Q4_K}, true, "Q4_K loader -> K4 runtime");
    check_case({tqllm::GGML_Q5_K}, true, "Q5_K loader -> K5 runtime");
    check_case({tqllm::GGML_Q6_K}, true, "Q6_K loader -> K6 runtime");
    check_case({tqllm::GGML_Q8_0}, true, "Q8_0 -> Q8e expert");
    check_case({tqllm::GGML_Q4_K, tqllm::GGML_Q6_K}, true, "mixed Q4_K+Q6_K");
    check_case({}, false, "empty");
    check_case({tqllm::GGML_NVFP4}, false, "GGML NVFP4 (type 40, CPU-only)");
    check_case({tqllm::GGML_BF16}, true, "BF16 (fp_expert_matvec)");
    check_case({tqllm::GGML_F16}, true, "F16 (fp_expert_matvec)");
    check_case({tqllm::GGML_F32}, false, "F32 (no expert format)");
    check_case({tqllm::GGML_Q4_K, tqllm::GGML_NVFP4}, false, "mixed Q4_K + NVFP4");
}

void test_fp_expert_matvec() {
    constexpr int E = 4, R = 160, C = 256, N = 3, K = 2;
    auto run_one = [](uint32_t ggml_type, bool bf16, bool per_asg) {
        const auto *wf = tqllm::expert_weight_format(ggml_type);
        if (!wf || !wf->has_expert_matvec())
            throw std::runtime_error("test_fp_expert_matvec: missing expert_matvec support");
        std::mt19937 rng(bf16 ? (per_asg ? 11 : 13) : (per_asg ? 17 : 19));
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> h_w(size_t(E) * R * C);
        std::vector<float> h_wf(h_w.size());
        for (size_t i = 0; i < h_w.size(); ++i) {
            const float v = dist(rng);
            if (bf16) {
                const __nv_bfloat16 b = __float2bfloat16(v);
                std::memcpy(&h_w[i], &b, 2);
                h_wf[i] = __bfloat162float(b);
            } else {
                const __half h = __float2half(v);
                std::memcpy(&h_w[i], &h, 2);
                h_wf[i] = __half2float(h);
            }
        }
        const int x_rows = per_asg ? (N * K) : N;
        std::vector<__half> h_x(size_t(x_rows) * C);
        std::vector<float> h_xf(h_x.size());
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = __float2half(dist(rng));
            h_xf[i] = __half2float(h_x[i]);
        }
        std::vector<int> h_slots = {2, 0, -1, 3, 1, 2};
        std::vector<__nv_bfloat16> h_y(size_t(N * K) * R, __float2bfloat16(7.5f));
        void *d_w = nullptr;
        __half *d_x = nullptr;
        int *d_slots = nullptr;
        __nv_bfloat16 *d_y = nullptr;
        check(cudaMalloc(&d_w, h_w.size() * 2));
        check(cudaMalloc(&d_x, h_x.size() * sizeof(__half)));
        check(cudaMalloc(&d_slots, h_slots.size() * sizeof(int)));
        check(cudaMalloc(&d_y, h_y.size() * sizeof(__nv_bfloat16)));
        check(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        const tqllm::Mat m{d_w, ggml_type, R * E, C, nullptr, wf};
        wf->expert_matvec(m, d_x, d_y, R, d_slots, N, K, per_asg, nullptr);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int a = 0; a < N * K; ++a) {
            const int slot = h_slots[size_t(a)];
            const int xr = per_asg ? a : (a / K);
            for (int r = 0; r < R; ++r) {
                const float got = __bfloat162float(h_y[size_t(a) * R + r]);
                if (slot < 0) {
                    if (got != 7.5f) throw std::runtime_error("test_fp_expert_matvec: touched skipped slot=-1 row");
                    continue;
                }
                float ref = 0.f;
                for (int c = 0; c < C; ++c)
                    ref += h_wf[(size_t(slot) * R + r) * C + c] * h_xf[size_t(xr) * C + c];
                const float ref_bf16 = __bfloat162float(__float2bfloat16(ref));
                if (std::fabs(got - ref_bf16) > 2e-2f * std::max(1.f, std::fabs(ref_bf16)))
                    throw std::runtime_error("test_fp_expert_matvec: numeric mismatch");
            }
        }
        check(cudaFree(d_w)); check(cudaFree(d_x)); check(cudaFree(d_slots)); check(cudaFree(d_y));
    };
    run_one(tqllm::GGML_BF16, true, false);
    run_one(tqllm::GGML_BF16, true, true);
    run_one(tqllm::GGML_F16, false, false);
    run_one(tqllm::GGML_F16, false, true);
}

void test_mqa_tc_h32_ckv_f16_and_fused_fp8() {
    if (!tqllm::has_mma_m16n8()) return;
    constexpr int nh = 64, D = 512, rd = 64, T = 4, win = 11, ring_cap = 23, pos0 = 19, max_topk = 29, n_ckv = 41;
    const float scale = 1.0f / std::sqrt(float(D));
    std::mt19937 rng(20261218);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::vector<float> h_q(size_t(T) * nh * D), h_sinks(nh), h_swa(size_t(ring_cap) * D), h_ckv(size_t(n_ckv) * D);
    std::vector<float> h_freqs(rd / 2);
    for (float &v : h_q) v = dist(rng);
    for (float &v : h_sinks) v = dist(rng) * 0.25f;
    for (float &v : h_swa) v = dist(rng);
    for (float &v : h_ckv) v = dist(rng);
    for (int i = 0; i < rd / 2; ++i) h_freqs[i] = std::pow(10000.0f, -2.0f * float(i) / float(rd));
    std::vector<int> h_ids(size_t(T) * max_topk), h_cnt(T);
    for (int t = 0; t < T; ++t) {
        h_cnt[t] = 17 + (t * 3);
        for (int j = 0; j < max_topk; ++j) h_ids[size_t(t) * max_topk + j] = (t * 7 + j * 3) % n_ckv;
    }

    float *d_q = nullptr, *d_s = nullptr, *d_swa_f = nullptr, *d_ckv_f = nullptr, *d_freqs = nullptr, *d_ref_f = nullptr;
    __half *d_swa_h = nullptr, *d_ckv_h = nullptr, *d_out_h0 = nullptr, *d_out_h1 = nullptr, *d_ref_h = nullptr;
    uint8_t *d_ckv4 = nullptr;
    int *d_ids = nullptr, *d_cnt = nullptr;
    check(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    check(cudaMalloc(&d_s, h_sinks.size() * sizeof(float)));
    check(cudaMalloc(&d_swa_f, h_swa.size() * sizeof(float)));
    check(cudaMalloc(&d_ckv_f, h_ckv.size() * sizeof(float)));
    check(cudaMalloc(&d_freqs, h_freqs.size() * sizeof(float)));
    check(cudaMalloc(&d_ref_f, h_q.size() * sizeof(float)));
    check(cudaMalloc(&d_swa_h, h_swa.size() * sizeof(__half)));
    check(cudaMalloc(&d_ckv_h, h_ckv.size() * sizeof(__half)));
    check(cudaMalloc(&d_out_h0, h_q.size() * sizeof(__half)));
    check(cudaMalloc(&d_out_h1, h_q.size() * sizeof(__half)));
    check(cudaMalloc(&d_ref_h, h_q.size() * sizeof(__half)));
    check(cudaMalloc(&d_ckv4, size_t(n_ckv) * tqllm_cuda::ds41_fp4_row_bytes(D, 16)));
    check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
    check(cudaMalloc(&d_cnt, h_cnt.size() * sizeof(int)));

    check(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_swa_f, h_swa.data(), h_swa.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ckv_f, h_ckv.data(), h_ckv.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_freqs, h_freqs.data(), h_freqs.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(int), cudaMemcpyHostToDevice));

    tqllm_cuda::ds41_fp8_round(d_swa_f, ring_cap, D, nullptr);
    tqllm_cuda::ds41_swa_write_ring(d_swa_f, d_swa_h, D, ring_cap, 0, ring_cap, nullptr, true);
    tqllm_cuda::ds41_ckv_write_fp4(d_ckv_f, nullptr, d_ckv4, nullptr, D, 0, 0, n_ckv, nullptr);
    if (!tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_ckv4, d_ckv_h, 0, 17, D, nullptr) ||
        !tqllm_cuda::ds41_dequant_ckv_fp4_to_f16(d_ckv4, d_ckv_h, 17, n_ckv - 17, D, nullptr))
        throw std::runtime_error("ds41_dequant_ckv_fp4_to_f16 returned false");

    if (!tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_swa_h, d_ckv4, d_ids, d_cnt, d_ref_f,
                                             nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true,
                                             true, true, d_ckv_h))
        throw std::runtime_error("ds41_sparse_attn_mqa_tc (ckv_f16) returned false");
    tqllm_cuda::ds41_rope_tail(d_ref_f, nh, D, rd, d_freqs, pos0, 1, true, T, nullptr, nullptr, 0);
    tqllm_cuda::ds41_fp8_round_to_half(d_ref_f, d_ref_h, T * nh, D, nullptr);

    if (!tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(d_q, d_s, d_swa_h, d_ckv4, nullptr, d_ids, d_cnt, d_out_h0,
                                                     d_freqs, nh, D, rd, win, ring_cap, pos0, max_topk, scale, true, T,
                                                     nullptr, true, true) ||
        !tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(d_q, d_s, d_swa_h, d_ckv4, d_ckv_h, d_ids, d_cnt, d_out_h1,
                                                     d_freqs, nh, D, rd, win, ring_cap, pos0, max_topk, scale, true, T,
                                                     nullptr, true, true))
        throw std::runtime_error("ds41_sparse_attn_mqa_tc_f16_fp8 returned false");
    if (tqllm_cuda::ds41_sparse_attn_mqa_tc_f16_fp8(d_q, d_s, d_swa_f, d_ckv4, d_ckv_h, d_ids, d_cnt, d_out_h0,
                                                    d_freqs, nh, D, rd, win, ring_cap, pos0, max_topk, scale, true, T,
                                                    nullptr, true, false))
        throw std::runtime_error("ds41_sparse_attn_mqa_tc_f16_fp8 must refuse swa_fp16=false");
    check(cudaDeviceSynchronize());

    std::vector<uint16_t> b0(h_q.size()), b1(h_q.size()), bref(h_q.size());
    check(cudaMemcpy(b0.data(), d_out_h0, b0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b1.data(), d_out_h1, b1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(bref.data(), d_ref_h, bref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    if (b0 != b1) throw std::runtime_error("h32 fused fp8 ckv_f16 != inline fp4");
    for (size_t i = 0; i < b1.size(); ++i) {
        if (b1[i] != bref[i]) {
            __half h1, hr;
            std::memcpy(&h1, &b1[i], 2);
            std::memcpy(&hr, &bref[i], 2);
            if (std::fabs(__half2float(h1) - __half2float(hr)) > 1e-4f)
                throw std::runtime_error("h32 fused fp8 mismatch vs reference");
        }
    }
    // fast_fp16=true with swa_fp16=false falls through cleanly to Dual-FP16 k_mqa_tc_512<false> (ignores ckv_f16).
    if (tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_swa_f, nullptr, d_ids, d_cnt, d_ref_f,
                                            nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true,
                                            false, true, d_ckv_h))
        throw std::runtime_error("ds41_sparse_attn_mqa_tc must refuse null raw ckv_cache on Dual-FP16 fallback");
    if (tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_swa_f, static_cast<const uint8_t *>(d_ckv4) + 4, d_ids, d_cnt,
                                            d_ref_f, nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr,
                                            true, false, true, d_ckv_h))
        throw std::runtime_error("ds41_sparse_attn_mqa_tc must check alignment on active ckv_cache");
    check(cudaMemset(d_ref_f, 0, h_q.size() * sizeof(float)));
    if (!tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_swa_f, d_ckv4, d_ids, d_cnt, d_ref_f,
                                             nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true,
                                             false, true, d_ckv_h))
        throw std::runtime_error("ds41_sparse_attn_mqa_tc (fast_fp16=true, swa_fp16=false) returned false");
    check(cudaDeviceSynchronize());
    std::vector<float> f_fast(h_q.size()), f_dual(h_q.size());
    check(cudaMemcpy(f_fast.data(), d_ref_f, f_fast.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemset(d_ref_f, 0, h_q.size() * sizeof(float)));
    if (!tqllm_cuda::ds41_sparse_attn_mqa_tc(d_q, d_s, d_swa_f, d_ckv4, d_ids, d_cnt, d_ref_f,
                                             nh, D, win, ring_cap, pos0, max_topk, scale, true, T, nullptr, true,
                                             false, false, nullptr))
        throw std::runtime_error("ds41_sparse_attn_mqa_tc (dual, swa_fp16=false) returned false");
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(f_dual.data(), d_ref_f, f_dual.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (f_fast != f_dual) throw std::runtime_error("fast_fp16=true + swa_fp16=false did not match Dual-FP16 bitwise");
    check(cudaFree(d_q)); check(cudaFree(d_s)); check(cudaFree(d_swa_f)); check(cudaFree(d_ckv_f));
    check(cudaFree(d_freqs)); check(cudaFree(d_ref_f)); check(cudaFree(d_swa_h)); check(cudaFree(d_ckv_h));
    check(cudaFree(d_out_h0)); check(cudaFree(d_out_h1)); check(cudaFree(d_ref_h)); check(cudaFree(d_ckv4));
    check(cudaFree(d_ids)); check(cudaFree(d_cnt));
}

void test_pack_unpack_cand_bits() {
    auto run_case = [](int rows, int stride) {
        const int bstride = (stride + 7) / 8;
        std::mt19937 rng(rows * 97 + stride);
        std::vector<uint8_t> h_in(size_t(rows) * size_t(stride)), h_out(size_t(rows) * size_t(stride), 0xff);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = uint8_t((rng() & 3u) == 0u ? 1u : 0u);
        uint8_t *d_in = nullptr, *d_bits = nullptr, *d_out = nullptr;
        check(cudaMalloc(&d_in, h_in.size()));
        check(cudaMalloc(&d_bits, size_t(rows) * size_t(bstride)));
        check(cudaMalloc(&d_out, h_out.size()));
        check(cudaMemcpy(d_in, h_in.data(), h_in.size(), cudaMemcpyHostToDevice));
        tqllm_cuda::ds41_pack_cand_bits(d_in, d_bits, rows, stride, bstride, nullptr);
        tqllm_cuda::ds41_unpack_cand_bits(d_bits, d_out, rows, bstride, stride, nullptr);
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(h_out.data(), d_out, h_out.size(), cudaMemcpyDeviceToHost));
        if (h_in != h_out) throw std::runtime_error("cand bitpack/unpack roundtrip mismatch");
        check(cudaFree(d_in)); check(cudaFree(d_bits)); check(cudaFree(d_out));
    };
    run_case(17, 16384);
    run_case(13, 29);
}

void test_hc_pre_rmsnorm_ss_and_mixes() {
    constexpr int hc = 4, H = 5120, T = 19, iters = 20;
    constexpr float rms_eps = 1e-6f, hc_eps = 1e-4f;
    std::mt19937 rng(123456);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_in(size_t(T) * hc * H), h_pre(size_t(T) * hc), h_w(H), h_mix(size_t(T) * (2 + hc) * hc);
    std::vector<float> h_sc(3), h_base((2 + hc) * hc);
    for (float &v : h_in) v = dist(rng);
    for (float &v : h_pre) v = 0.25f + 0.1f * dist(rng);
    for (float &v : h_w) v = 0.5f + 0.5f * dist(rng);
    for (float &v : h_mix) v = dist(rng);
    for (float &v : h_sc) v = 0.1f + 0.05f * std::fabs(dist(rng));
    for (float &v : h_base) v = 0.1f * dist(rng);

    float *d_h = nullptr, *d_pre0 = nullptr, *d_pre1 = nullptr, *d_post0 = nullptr, *d_post1 = nullptr;
    float *d_comb0 = nullptr, *d_comb1 = nullptr, *d_x0 = nullptr, *d_x1 = nullptr, *d_w = nullptr;
    float *d_mix = nullptr, *d_sc = nullptr, *d_base = nullptr;
    __half *d_xh0 = nullptr, *d_xh1 = nullptr;
    double *d_ss = nullptr;
    check(cudaMalloc(&d_h, h_in.size() * sizeof(float)));
    check(cudaMalloc(&d_pre0, h_pre.size() * sizeof(float)));
    check(cudaMalloc(&d_pre1, h_pre.size() * sizeof(float)));
    check(cudaMalloc(&d_post0, h_pre.size() * sizeof(float)));
    check(cudaMalloc(&d_post1, h_pre.size() * sizeof(float)));
    check(cudaMalloc(&d_comb0, size_t(T) * hc * hc * sizeof(float)));
    check(cudaMalloc(&d_comb1, size_t(T) * hc * hc * sizeof(float)));
    check(cudaMalloc(&d_x0, size_t(T) * H * sizeof(float)));
    check(cudaMalloc(&d_x1, size_t(T) * H * sizeof(float)));
    check(cudaMalloc(&d_w, H * sizeof(float)));
    check(cudaMalloc(&d_mix, h_mix.size() * sizeof(float)));
    check(cudaMalloc(&d_sc, 3 * sizeof(float)));
    check(cudaMalloc(&d_base, h_base.size() * sizeof(float)));
    check(cudaMalloc(&d_xh0, size_t(T) * H * sizeof(__half)));
    check(cudaMalloc(&d_xh1, size_t(T) * H * sizeof(__half)));
    check(cudaMalloc(&d_ss, size_t(T) * sizeof(double)));

    check(cudaMemcpy(d_h, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_pre0, h_pre.data(), h_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_pre1, h_pre.data(), h_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_w, h_w.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_mix, h_mix.data(), h_mix.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_sc, h_sc.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice));

    tqllm_cuda::ds41_hc_pre(d_h, d_pre0, d_x0, hc, H, T, nullptr);
    tqllm_cuda::common::rmsnorm(d_x0, d_w, d_x0, d_xh0, H, rms_eps, nullptr, T);
    tqllm_cuda::ds41_hc_mixes(d_h, d_mix, d_sc, d_base, d_pre0, d_post0, d_comb0, hc, H, iters, rms_eps, hc_eps, T, nullptr);

    if (!tqllm_cuda::ds41_hc_pre_rmsnorm_ss(d_h, d_pre1, d_w, d_x1, d_xh1, d_ss, hc, H, rms_eps, T, nullptr))
        throw std::runtime_error("ds41_hc_pre_rmsnorm_ss returned false");
    tqllm_cuda::ds41_hc_mixes(d_h, d_mix, d_sc, d_base, d_pre1, d_post1, d_comb1, hc, H, iters, rms_eps, hc_eps, T, nullptr, d_ss);
    check(cudaDeviceSynchronize());

    auto cmp_f32 = [&](const float *a, const float *b, size_t n, float tol, const char *tag) {
        std::vector<float> va(n), vb(n);
        check(cudaMemcpy(va.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(vb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i)
            if (std::fabs(va[i] - vb[i]) > tol) throw std::runtime_error(std::string("hc_pre_rmsnorm_ss mismatch: ") + tag);
    };
    cmp_f32(d_x0, d_x1, size_t(T) * H, 1e-5f, "x_out");
    cmp_f32(d_pre0, d_pre1, size_t(T) * hc, 1e-5f, "pre");
    cmp_f32(d_post0, d_post1, size_t(T) * hc, 1e-5f, "post");
    cmp_f32(d_comb0, d_comb1, size_t(T) * hc * hc, 1e-5f, "comb");
    std::vector<uint16_t> h0(size_t(T) * H), h1(size_t(T) * H);
    check(cudaMemcpy(h0.data(), d_xh0, h0.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(h1.data(), d_xh1, h1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h0.size(); ++i) {
        if (h0[i] != h1[i]) {
            __half a, b;
            std::memcpy(&a, &h0[i], 2);
            std::memcpy(&b, &h1[i], 2);
            if (std::fabs(__half2float(a) - __half2float(b)) > 1e-3f)
                throw std::runtime_error("hc_pre_rmsnorm_ss x_h_out mismatch");
        }
    }

    check(cudaFree(d_h)); check(cudaFree(d_pre0)); check(cudaFree(d_pre1)); check(cudaFree(d_post0));
    check(cudaFree(d_post1)); check(cudaFree(d_comb0)); check(cudaFree(d_comb1)); check(cudaFree(d_x0));
    check(cudaFree(d_x1)); check(cudaFree(d_w)); check(cudaFree(d_mix)); check(cudaFree(d_sc));
    check(cudaFree(d_base)); check(cudaFree(d_xh0)); check(cudaFree(d_xh1)); check(cudaFree(d_ss));
}

struct SwigluDevBuf {
    void *p = nullptr;
    ~SwigluDevBuf() { if (p) cudaFree(p); }
    template <class T> T *alloc(size_t n) {
        check(cudaMalloc(&p, n * sizeof(T)));
        return static_cast<T *>(p);
    }
    template <class T> T *up(const std::vector<T> &v) {
        T *d = alloc<T>(v.size());
        check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }
    template <class T> void dn(std::vector<T> &v) const {
        check(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

void test_swiglu_clamp_i32_scaled() {
    auto swiglu_ref = [](float g, float u, float limit) {
        if (limit > 1e-6f) {
            g = std::fmin(g, limit);
            u = std::fmin(std::fmax(u, -limit), limit);
        }
        return (g / (1.0f + std::exp(-g))) * u;
    };
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int32_t> idist(-25000, 25000);
    std::uniform_real_distribution<float> sdist(0.0002f, 0.0012f);

    // Covers vec4 register-cached (2304), generic >4096 (4224), and unaligned tail (515),
    // including zero row (r=3) and subnormal-scale negative-gate row (r=4, g=-87, u=0.05 -> silu*u ~ -7e-38).
    for (int width : {2304, 4224, 515}) {
        for (float limit : {10.0f, 0.0f}) {
            const int rows = 7;
            std::vector<int32_t> hg(size_t(rows) * width), hu(size_t(rows) * width);
            std::vector<float> hsg(width), hsu(width), hsx(rows);
            for (int c = 0; c < width; ++c) { hsg[c] = sdist(rng); hsu[c] = sdist(rng); }
            for (int r = 0; r < rows; ++r) {
                hsx[r] = (r == 3) ? 0.0f : (r == 4 ? 1.0f : (0.5f + 0.3f * r));
                for (int c = 0; c < width; ++c) {
                    if (r == 3) {
                        hg[size_t(r) * width + c] = 0;
                        hu[size_t(r) * width + c] = 0;
                    } else if (r == 4) {
                        hg[size_t(r) * width + c] = (c == 0) ? int32_t(-87.0f / hsg[c]) : 0;
                        hu[size_t(r) * width + c] = (c == 0) ? int32_t(0.05f / hsu[c]) : 0;
                    } else {
                        hg[size_t(r) * width + c] = idist(rng);
                        hu[size_t(r) * width + c] = idist(rng);
                    }
                }
            }
            SwigluDevBuf dg, du, dsg, dsu, dsx, doh;
            auto *pg = dg.up(hg), *pu = du.up(hu);
            auto *psg = dsg.up(hsg), *psu = dsu.up(hsu), *psx = dsx.up(hsx);
            auto *poh = doh.alloc<__half>(size_t(rows) * width);

            tqllm_cuda::ds41_swiglu_clamp_i32_to_half(pg, pu, psg, psu, psx, poh, rows, width, limit, nullptr);
            check(cudaDeviceSynchronize());

            std::vector<__half> goh(size_t(rows) * width);
            doh.dn(goh);

            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < width; ++c) {
                    const size_t idx = size_t(r) * width + c;
                    const float ref = swiglu_ref(float(hg[idx]) * hsg[c] * hsx[r], float(hu[idx]) * hsu[c] * hsx[r], limit);
                    const float fh = __half2float(goh[idx]);
                    if (!std::isfinite(fh) || std::fabs(fh - ref) > std::fmax(2e-2f, 2e-3f * std::fabs(ref)))
                        throw std::runtime_error("ds41_swiglu_clamp_i32_to_half mismatch");
                }
            }
        }
    }
}

void test_dspark_coupled_gumbel() {
    auto ref_pick = [](const std::vector<float> & lg, const std::vector<float> & add,
                       const tqllm_cuda::DsparkDraftNoise & p, int pos_step, bool use_log_cut) -> int {
        const int n = int(lg.size());
        float bv = -std::numeric_limits<float>::infinity();
        int bi = -1;
        float mx = -std::numeric_limits<float>::infinity();
        if (use_log_cut) {
            for (int i = 0; i < n; ++i) {
                const float v = lg[size_t(i)] + add[size_t(i)];
                if (std::isfinite(v) && v > mx) mx = v;
            }
            if (!std::isfinite(mx)) return 0;
        }
        const uint64_t key = tqllm::gumbel_key(p.seed, p.pos_base + uint32_t(pos_step));
        const bool scale_logit = (p.temp > 1.0f);
        const bool subnormal_t = use_log_cut && !std::isfinite(p.inv_temp);
        const float mx_scaled = (use_log_cut && scale_logit) ? (mx * p.inv_temp) : 0.0f;
        for (int i = 0; i < n; ++i) {
            const float v_raw = lg[size_t(i)] + add[size_t(i)];
            if (!std::isfinite(v_raw)) continue;
            const float u = (float(tqllm::gumbel_bits(key, uint32_t(i))) + 0.5f) * tqllm::kGumbelUnit;
            const float g = -std::log(-std::log(u));
            float v;
            if (use_log_cut) {
                float d;
                if (subnormal_t) {
                    const double dd = (v_raw == mx) ? 0.0 : ((double(v_raw) - double(mx)) / double(p.temp));
                    if (!(dd >= double(p.log_cut))) continue;
                    d = float(dd);
                } else if (scale_logit) {
                    d = std::fma(v_raw, p.inv_temp, -mx_scaled);
                    if (!std::isfinite(d) || d < p.log_cut) continue;
                } else {
                    d = (v_raw - mx) * p.inv_temp;
                    if (!std::isfinite(d) || d < p.log_cut) continue;
                }
                v = d + g;
            } else {
                v = scale_logit ? std::fma(v_raw, p.inv_temp, g) : std::fma(p.temp, g, v_raw);
            }
            if (std::isfinite(v) && (bi < 0 || v > bv || (v == bv && i < bi))) bv = v, bi = i;
        }
        return bi >= 0 ? bi : 0;
    };

    std::mt19937 rng(0xD5A41u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float cut_val = std::log(tqllm_cuda::kDsparkCoupledDraftShare);

    SwigluDevBuf dtv_b, dti_b, dtok_b, dnoise_b;
    auto * dtv = dtv_b.alloc<float>(tqllm_cuda::kDsparkArgmaxBlocks + 1);
    auto * dti = dti_b.alloc<int>(tqllm_cuda::kDsparkArgmaxBlocks);
    auto * dtok = dtok_b.alloc<int>(1);
    auto * dnoise = dnoise_b.alloc<tqllm_cuda::DsparkDraftNoise>(1);

    auto run_dev = [&](const float * dl, const float * dad, int nv, const tqllm_cuda::DsparkDraftNoise & p,
                       int pos_step, bool use_log_cut) -> int {
        check(cudaMemcpy(dnoise, &p, sizeof(p), cudaMemcpyHostToDevice));
        float * rmax = use_log_cut ? (dtv + tqllm_cuda::kDsparkArgmaxBlocks) : nullptr;
        tqllm_cuda::ds41_dspark_add_argmax_coupled(dl, dad, nv, dnoise, pos_step, use_log_cut, rmax, dtv, dti, dtok,
                                                   nullptr);
        check(cudaDeviceSynchronize());
        int tok = -1;
        check(cudaMemcpy(&tok, dtok, sizeof(int), cudaMemcpyDeviceToHost));
        return tok;
    };

    // 1) Cross-CTA (131077), multi-block (513), and single-element (1) parity across full-vocab & log-cut,
    //    extreme temperatures (1e-42 subnormal, 0.7, 1.0, 2.5, 1e35, FLT_MAX), NaN/+-Inf skipping, and read-only logits.
    for (int nv : {131077, 513, 1}) {
        std::vector<float> lg(static_cast<size_t>(nv)), add(static_cast<size_t>(nv));
        for (int i = 0; i < nv; ++i) {
            lg[size_t(i)] = dist(rng);
            add[size_t(i)] = dist(rng);
        }
        if (nv > 10) {
            lg[0] = nan;
            lg[1] = inf;
            add[2] = -inf;
            lg[size_t(nv - 1)] = 6.0f;
            add[size_t(nv - 1)] = 2.0f;
        }
        SwigluDevBuf dl_b, dad_b;
        const float * dl = dl_b.up(lg);
        const float * dad = dad_b.up(add);
        for (float temp : {0.7f, 1.0f, 2.5f, 1e35f, std::numeric_limits<float>::max(), 1e-42f}) {
            const float inv_t = 1.0f / temp;
            for (bool use_cut : {false, true}) {
                const tqllm_cuda::DsparkDraftNoise p{0x123456789abcdef0ull + uint64_t(nv), 42u, temp, inv_t,
                                                     use_cut ? cut_val : -inf};
                for (int step : {0, 3}) {
                    const int got = run_dev(dl, dad, nv, p, step, use_cut);
                    const int want = ref_pick(lg, add, p, step, use_cut);
                    if (got != want)
                        throw std::runtime_error("ds41_dspark_add_argmax_coupled mismatch (nv=" + std::to_string(nv) +
                                                 " temp=" + std::to_string(temp) + " cut=" + std::to_string(use_cut) + ")");
                }
            }
        }
        if (nv == 513) {
            std::vector<float> got_lg(static_cast<size_t>(nv));
            dl_b.dn(got_lg);
            if (std::memcmp(got_lg.data(), lg.data(), size_t(nv) * sizeof(float)) != 0)
                throw std::runtime_error("ds41_dspark_add_argmax_coupled modified logits");
        }
    }

    // 2) Exact sample_reference parity (T=1.0 and T=2.5 with non-zero pos_step), log-cut exclusion,
    //    subnormal-T tied logits + Inf masking, huge-spread overflow safety, all-filtered/all-nonfinite -> 0,
    //    and invalid-argument refusals (null noise, null row_max_buf, aliasing row_max_buf).
    {
        constexpr int nv = 2048;
        std::vector<float> lg(nv), add(nv), sum(nv);
        for (int i = 0; i < nv; ++i) {
            lg[size_t(i)] = dist(rng) * 1.5f;
            add[size_t(i)] = dist(rng) * 0.5f;
            sum[size_t(i)] = lg[size_t(i)] + add[size_t(i)];
        }
        SwigluDevBuf dl_b, dad_b;
        const float * dl = dl_b.up(lg);
        const float * dad = dad_b.up(add);
        const uint64_t seed = 0xfeedfacecafebeefull;
        for (float temp : {1.0f, 2.5f}) {
            for (int step : {0, 3}) {
                for (uint32_t pos = 10; pos < 14; ++pos) {
                    const tqllm_cuda::DsparkDraftNoise p{seed, pos, temp, 1.0f / temp, -inf};
                    const int got = run_dev(dl, dad, nv, p, step, false);
                    tqllm::SamplingParams sp{};
                    sp.temperature = temp;
                    sp.top_p = 1.0f;
                    sp.top_k = 0;
                    sp.seed = seed;
                    const int ref = int(tqllm::sample_reference(sum.data(), nv, sp, {},
                                                                tqllm::gumbel_key(seed, pos + uint32_t(step))));
                    if (got != ref) throw std::runtime_error("ds41_dspark_add_argmax_coupled sample_reference mismatch");
                }
            }
        }
        // Cut exclusion: only index 77 is near peak (0.0); others are -10.0 (< ln(0.02) = -3.91 at T=1.0).
        std::vector<float> clg(nv, -10.0f), cadd(nv, 0.0f);
        clg[77] = 0.0f;
        SwigluDevBuf dclg_b, dcadd_b;
        const float * dclg = dclg_b.up(clg);
        const float * dcadd = dcadd_b.up(cadd);
        for (uint32_t pos = 0; pos < 32; ++pos) {
            const tqllm_cuda::DsparkDraftNoise p{seed, pos, 1.0f, 1.0f, cut_val};
            if (run_dev(dclg, dcadd, nv, p, 0, true) != 77)
                throw std::runtime_error("ds41_dspark_add_argmax_coupled log_cut failed to exclude below-cut tokens");
        }
        // log_cut > 0 filters every finite row -> returns 0 cleanly without OOB.
        {
            const tqllm_cuda::DsparkDraftNoise p{seed, 7u, 1.0f, 1.0f, 1.0f};
            if (run_dev(dclg, dcadd, nv, p, 0, true) != 0)
                throw std::runtime_error("ds41_dspark_add_argmax_coupled positive log_cut must return 0");
        }
        // Subnormal T=1e-42f with log-cut on tied {0, 0, +Inf}: masks +Inf and breaks tie via Gumbel key.
        {
            const std::vector<float> tlg = {0.0f, 0.0f, inf}, tadd = {0.0f, 0.0f, 0.0f};
            SwigluDevBuf dtlg_b, dtadd_b;
            const float * dtlg = dtlg_b.up(tlg);
            const float * dtadd = dtadd_b.up(tadd);
            int seen0 = 0, seen1 = 0;
            for (uint32_t pos = 0; pos < 16; ++pos) {
                const tqllm_cuda::DsparkDraftNoise p{seed, pos, 1e-42f, 1.0f / 1e-42f, cut_val};
                const int got = run_dev(dtlg, dtadd, 3, p, 0, true);
                const uint64_t key = tqllm::gumbel_key(seed, pos);
                const int want = (tqllm::gumbel(key, 1u) > tqllm::gumbel(key, 0u)) ? 1 : 0;
                if (got != want) throw std::runtime_error("ds41_dspark_add_argmax_coupled subnormal-T Inf/tie mismatch");
                seen0 += (got == 0);
                seen1 += (got == 1);
            }
            if (seen0 == 0 || seen1 == 0)
                throw std::runtime_error("ds41_dspark_add_argmax_coupled subnormal-T did not vary across positions");
        }
        // Huge finite spread {-2e38f, +2e38f} at T=2e38f with log-cut: (v_raw - mx) / T == -2.0 >= -3.912 (no overflow).
        {
            const std::vector<float> hlg = {-2e38f, 2e38f}, hadd = {0.0f, 0.0f};
            SwigluDevBuf dhlg_b, dhadd_b;
            const float * dhlg = dhlg_b.up(hlg);
            const float * dhadd = dhadd_b.up(hadd);
            int saw_lo = 0;
            for (uint32_t pos = 0; pos < 32; ++pos) {
                const tqllm_cuda::DsparkDraftNoise qp{seed, pos, 2e38f, 1.0f / 2e38f, cut_val};
                const int got = run_dev(dhlg, dhadd, 2, qp, 0, true);
                if (got != ref_pick(hlg, hadd, qp, 0, true))
                    throw std::runtime_error("ds41_dspark_add_argmax_coupled huge-spread cut mismatch");
                saw_lo += (got == 0);
            }
            if (saw_lo == 0)
                throw std::runtime_error("ds41_dspark_add_argmax_coupled huge-spread falsely overflowed cut");
        }
        // All non-finite logits -> returns 0 cleanly in both full-vocab and log-cut modes.
        {
            std::vector<float> bad_lg(nv, nan), bad_add(nv, 0.0f);
            bad_lg[3] = inf; bad_lg[5] = -inf;
            SwigluDevBuf dbl_b, dba_b;
            const float * dbl = dbl_b.up(bad_lg);
            const float * dba = dba_b.up(bad_add);
            for (bool use_cut : {false, true}) {
                const tqllm_cuda::DsparkDraftNoise p{seed, 5u, 1.0f, 1.0f, use_cut ? cut_val : -inf};
                if (run_dev(dbl, dba, nv, p, 0, use_cut) != 0)
                    throw std::runtime_error("ds41_dspark_add_argmax_coupled all-nonfinite must return 0");
            }
        }
        // Null noise, null row_max_buf, and aliasing row_max_buf must throw std::invalid_argument before launch.
        auto expect_invalid = [](auto fn, const char * msg) {
            bool refused = false;
            try { fn(); } catch (const std::invalid_argument &) { refused = true; }
            if (!refused) throw std::runtime_error(msg);
        };
        expect_invalid([&] {
            tqllm_cuda::ds41_dspark_add_argmax_coupled(dl, dad, 16, nullptr, 0, false, nullptr, dtv, dti, dtok, nullptr);
        }, "ds41_dspark_add_argmax_coupled must refuse null noise");
        expect_invalid([&] {
            tqllm_cuda::ds41_dspark_add_argmax_coupled(dl, dad, 16, dnoise, 0, true, nullptr, dtv, dti, dtok, nullptr);
        }, "ds41_dspark_add_argmax_coupled must refuse null row_max_buf with use_log_cut");
        expect_invalid([&] {
            tqllm_cuda::ds41_dspark_add_argmax_coupled(dl, dad, 16, dnoise, 0, true, dtv, dtv, dti, dtok, nullptr);
        }, "ds41_dspark_add_argmax_coupled must refuse aliasing row_max_buf inside tmp_vals");
    }
}

}  // namespace

void test_mqa_tc_512();
void test_hc_post_inplace_and_swiglu_half();
void test_fp8_round_to_half();
void test_swa_fp16_parity();
void test_idx_score_tc_fp4();
void test_dpos_graph_replay();
void test_iq_vec_matvec();
void test_iq_dedup_matvec();
void test_fp16_swa_and_f32_math_parity();
void test_dspark_kernels();
void test_indexer_select();

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        test_hc_mixes<4, 1>(20);
        test_hc_mixes<4, 5>(1);
        test_hc_mixes<4, 5>(3);
        test_hc_mixes<3, 2>(5);
        test_hc_mixes<16, 2>(2);
        test_attention_across_ring_wrap();
        test_indexer<16, 7885, 1, 409600, 51200>(IndexCase::All);
        test_indexer<16, 7902, 1, 409600, 990>(IndexCase::Source);
        test_indexer<16, 7902, 1, 409600, 990>(IndexCase::Sparse);
        test_indexer<1, 7900, 1, 409600, 51200>(IndexCase::All);
        test_indexer<1, 7900, 2, 3950, 494>(IndexCase::Plain);
        test_indexer<16, 1529, 3, 519, 64>(IndexCase::Sparse);  // all dropped, short mask, crosses K
        test_indexer<33, 0, 2, 19, 3>(IndexCase::Source);  // empty first row, scores even below K
        test_indexer<1, 518, 1, 519, 65>(IndexCase::Ties);
        test_indexer<1, 31, 1, 32, 4, 16>(IndexCase::NegativeInfinityTies);
        test_mqa_sparse_attn_512();
        test_partial_warp_fp4();
        test_sqrt_softplus_epsilon();
        test_oa_grouped_f32();
        test_fp4_compact_kv();
        test_mqa_tc_512();
        test_hc_post_inplace_and_swiglu_half();
        test_fp8_round_to_half();
        test_swa_fp16_parity();
        test_idx_score_tc_fp4();
        test_dpos_graph_replay();
        test_iq_vec_matvec();
        test_iq_dedup_matvec();
        test_fp16_swa_and_f32_math_parity();
        test_indexer_select();
        test_dspark_kernels();
        test_dspark_coupled_gumbel();
        test_dspark_gpu_experts_supported();
        test_fp_expert_matvec();
        test_mqa_tc_h32_ckv_f16_and_fused_fp8();
        test_pack_unpack_cand_bits();
        test_hc_pre_rmsnorm_ss_and_mixes();
        test_swiglu_clamp_i32_scaled();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
