#pragma once
// Shared CUDA/HIP test helpers for NemoChonk kernel tests.
#include "moe_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace nemochonk_cuda_test {

struct Rng {
    uint64_t s = 0x123456789abcdef0ull;
    explicit Rng(uint64_t seed = 0x123456789abcdef0ull) : s(seed) {}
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
        CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);  // some kernels run on another stream
    }
    std::vector<T> download(size_t count) const {
        std::vector<T> out(count);
        CHECK(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
        return out;
    }
};

inline double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

inline float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

inline void run_router_sigmoid_topk_tests(const char * tag) {
    Rng rng(0x7051a5eedULL);
    struct Case { int T, E, K; bool use_bias, norm; };
    const Case cases[] = {
        {3, 13, 4, true, true},   {3, 64, 32, true, true},
        {9, 100, 8, false, true}, {9, 100, 8, true, true},  {3, 256, 8, true, false},
        {9, 500, 10, false, true}, {3, 512, 10, true, true}, {3, 1000, 8, true, true}, {3, 1024, 8, true, true},
    };
    for (const auto & c : cases) {
        const auto logits = rng.vec(size_t(c.T * c.E), 2.0f);
        const auto bias = rng.vec(size_t(c.E), 0.2f);
        DevBuf<float> d_l{logits.size()}, d_b{size_t(c.E)}, d_w{size_t(c.T * c.K)};
        DevBuf<int> d_id{size_t(c.T * c.K)};
        d_l.upload(logits);
        d_b.upload(bias);
        for (bool bias_on_logits : {false, true}) {
            tqllm_cuda::moe_common::route_sigmoid_topk(
                d_l.p, c.use_bias ? d_b.p : nullptr, d_id.p, d_w.p, c.E, c.K, c.norm, 3.16f, bias_on_logits, c.T, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto ids = d_id.download(size_t(c.T * c.K));
            const auto wts = d_w.download(size_t(c.T * c.K));
            for (int t = 0; t < c.T; ++t) {
                std::vector<float> probs(size_t(c.E)), sel(size_t(c.E));
                std::vector<int> ord(size_t(c.E));
                for (int e = 0; e < c.E; ++e) {
                    const float l = logits[size_t(t * c.E + e)];
                    probs[size_t(e)] = 1.0f / (1.0f + std::exp(-l));
                    sel[size_t(e)] = (bias_on_logits ? l : probs[size_t(e)]) + (c.use_bias ? bias[size_t(e)] : 0.0f);
                    ord[size_t(e)] = e;
                }
                std::partial_sort(ord.begin(), ord.begin() + c.K, ord.end(), [&](int a, int b) {
                    return sel[size_t(a)] != sel[size_t(b)] ? sel[size_t(a)] > sel[size_t(b)] : a < b;
                });
                double ws = 0.0;
                for (int k = 0; k < c.K; ++k) ws += double(probs[size_t(ord[size_t(k)])]);
                const double inv = (c.norm && ws > 1e-20) ? (1.0 / ws) : 1.0;
                for (int k = 0; k < c.K; ++k) {
                    CHECK(ids[size_t(t * c.K + k)] == ord[size_t(k)]);
                    const float exp_w = float(double(probs[size_t(ord[size_t(k)])]) * inv * 3.16);
                    CHECK(std::fabs(wts[size_t(t * c.K + k)] - exp_w) < 1e-5f);
                }
            }
        }
    }
    std::fprintf(stderr, "%s: router_topk (SLOTS=4/8/16/32) OK\n", tag);
}

inline void run_router_sigmoid_topk_edge_tests(const char * tag) {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const float kLow = std::numeric_limits<float>::lowest();
    for (int E : {100, 128, 512, 1023}) {
        const int T = 4, K = 10, hi = E - 28;
        std::vector<float> logits(size_t(T * E)), bias(size_t(E), 0.0f);
        // Token 0: all NaN; Token 1: all -Inf; Token 2: 3 finite + rest lowest; Token 3: +Inf/-Inf cancel, -0/+0 ties
        std::fill_n(logits.data(), size_t(E), kNan);
        std::fill_n(logits.data() + size_t(E), size_t(E), -kInf);
        std::fill_n(logits.data() + size_t(2 * E), size_t(E), kLow);
        for (int e : {7, 19, hi}) logits[size_t(2 * E + e)] = float(e) * 0.01f;
        std::fill_n(logits.data() + size_t(3 * E), size_t(E), -2.0f);
        logits[size_t(3 * E + 2)] = kInf;
        logits[size_t(3 * E + 5)] = -0.0f;
        logits[size_t(3 * E + 37)] = -0.0f;
        logits[size_t(3 * E + 69)] = +0.0f;
        bias[2] = -kInf;
        const std::vector<int> poison_id(size_t(T * K), -7);
        const std::vector<float> poison_w(size_t(T * K), kNan);
        DevBuf<float> d_l{logits.size()}, d_b{size_t(E)}, d_w{size_t(T * K)};
        DevBuf<int> d_id{size_t(T * K)};
        d_l.upload(logits);
        d_b.upload(bias);
        for (bool use_bias : {true, false}) {
            for (bool bias_on_logits : {false, true}) {
                d_id.upload(poison_id);
                d_w.upload(poison_w);
                tqllm_cuda::moe_common::route_sigmoid_topk(
                    d_l.p, use_bias ? d_b.p : nullptr, d_id.p, d_w.p, E, K, true, 3.16f, bias_on_logits, T, nullptr);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                const auto ids = d_id.download(size_t(T * K));
                const auto wts = d_w.download(size_t(T * K));
                for (int t = 0; t < T; ++t) {
                    std::vector<uint8_t> seen(size_t(E), 0);
                    for (int k = 0; k < K; ++k) {
                        const int id = ids[size_t(t * K + k)];
                        CHECK(id >= 0 && id < E && !seen[size_t(id)] && std::isfinite(wts[size_t(t * K + k)]));
                        seen[size_t(id)] = 1;
                    }
                }
                for (int k = 0; k < K; ++k) {
                    CHECK(ids[size_t(k)] == k && wts[size_t(k)] == 0.0f);
                    // bias[2]=-Inf demotes expert 2 below sigm(-Inf)=0
                    const int exp1 = (use_bias && !bias_on_logits && k >= 2) ? (k + 1) : k;
                    CHECK(ids[size_t(K + k)] == exp1 && wts[size_t(K + k)] == 0.0f);
                }
                CHECK(ids[size_t(2 * K + 0)] == hi && ids[size_t(2 * K + 1)] == 19 && ids[size_t(2 * K + 2)] == 7);
                if (use_bias) {
                    CHECK(ids[size_t(3 * K + 0)] == 5 && ids[size_t(3 * K + 1)] == 37 && ids[size_t(3 * K + 2)] == 69);
                } else {
                    CHECK(ids[size_t(3 * K + 0)] == 2 && ids[size_t(3 * K + 1)] == 5 && ids[size_t(3 * K + 2)] == 37 &&
                          ids[size_t(3 * K + 3)] == 69);
                }
            }
        }
    }
    // E=K=32: positive sub-threshold wsum (<= 1e-20f) stays unnormalized; NaN and +Inf bias behave deterministically.
    {
        const int E = 32, K = 32;
        std::vector<float> logits(size_t(E), -kInf), bias(size_t(E), 0.0f);
        logits[7] = -50.0f;
        bias[7] = kNan;
        bias[13] = kInf;
        DevBuf<float> d_l{size_t(E)}, d_b{size_t(E)}, d_w{size_t(K)};
        DevBuf<int> d_id{size_t(K)};
        d_l.upload(logits);
        d_b.upload(bias);
        const float exp_w7 = float((1.0 / (1.0 + std::exp(50.0))) * 3.16);
        for (bool bias_on_logits : {false, true}) {
            tqllm_cuda::moe_common::route_sigmoid_topk(d_l.p, d_b.p, d_id.p, d_w.p, E, K, true, 3.16f, bias_on_logits, 1, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            const auto ids = d_id.download(size_t(K));
            const auto wts = d_w.download(size_t(K));
            if (bias_on_logits) {
                for (int k = 0; k < K; ++k) CHECK(ids[size_t(k)] == k);
            } else {
                CHECK(ids[0] == 13 && ids[size_t(K - 1)] == 7);
            }
            for (int k = 0; k < K; ++k) {
                if (ids[size_t(k)] == 7) {
                    CHECK(wts[size_t(k)] > 0.0f && std::fabs(wts[size_t(k)] - exp_w7) <= 1e-5f * exp_w7);
                } else {
                    CHECK(wts[size_t(k)] == 0.0f);
                }
            }
        }
    }
    std::fprintf(stderr, "%s: router_topk NaN/-Inf/tie safety OK\n", tag);
}

}  // namespace nemochonk_cuda_test
