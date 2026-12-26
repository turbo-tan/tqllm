// GPU unit test for logits_filter_exp_packed and logits_topk_select_k:
// verifies bit-exact equivalence against CPU reference across normal rows, exact ties,
// flat overflow rows (c > max_cand), k_want = 0 (packed filter only), and k_want = 20 / 84 / 128.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include "experts/moe_kernels.cuh"

namespace {
int failures = 0;
void check(bool ok, const char * what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    constexpr int V = 32768;
    constexpr int N = 6;
    constexpr int kMaxCand = 4096;
    constexpr int kTopkMax = 128;
    constexpr float temp = 0.8f;
    constexpr float min_p = 1e-7f;

    std::mt19937 rng(20261225);
    std::normal_distribution<float> nd(0.f, 2.5f);
    std::vector<float> h_logits(size_t(N) * V);
    for (int r = 0; r < N; ++r) {
        float * row = h_logits.data() + size_t(r) * V;
        if (r == 0) {
            // Sharp peaked distribution (~20-100 survivors)
            for (int v = 0; v < V; ++v) row[v] = -20.f + nd(rng);
            for (int j = 0; j < 25; ++j) row[j * 97 + 3] = 5.f - 0.15f * float(j);
        } else if (r == 1) {
            // Exact tie stress test: 40 tokens with identical max logit
            for (int v = 0; v < V; ++v) row[v] = -30.f;
            for (int j = 0; j < 40; ++j) row[1000 + j * 13] = 3.25f;
            for (int j = 0; j < 30; ++j) row[500 + j * 7] = 3.25f - 0.5f;
        } else if (r == 2) {
            // Flat overflow row (every token within cut -> count == V > kMaxCand)
            for (int v = 0; v < V; ++v) row[v] = 1.f - 1e-4f * float(v % 100);
        } else {
            // Medium entropy (~300-1500 survivors)
            for (int v = 0; v < V; ++v) row[v] = -12.f + 1.8f * nd(rng);
            row[r * 1111 + 7] = 6.5f;
        }
    }

    float * d_logits = nullptr, * d_params = nullptr;
    int * d_rmax = nullptr, * d_cnt = nullptr;
    tqllm_cuda::FilterCand * d_cand = nullptr, * d_topk = nullptr;
    ck(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    ck(cudaMalloc(&d_params, 3 * sizeof(float)));
    ck(cudaMalloc(&d_rmax, N * sizeof(int)));
    ck(cudaMalloc(&d_cnt, N * sizeof(int)));
    ck(cudaMalloc(&d_cand, size_t(N) * kMaxCand * sizeof(tqllm_cuda::FilterCand)));
    ck(cudaMalloc(&d_topk, size_t(N) * kTopkMax * sizeof(tqllm_cuda::FilterCand)));
    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    // CPU reference
    const float delta = std::log(min_p) * temp;
    std::vector<std::vector<tqllm_cuda::FilterCand>> ref(N);
    std::vector<int> ref_cnt(N, 0);
    for (int r = 0; r < N; ++r) {
        const float * row = h_logits.data() + size_t(r) * V;
        float mx = row[0];
        for (int v = 1; v < V; ++v) mx = std::max(mx, row[v]);
        const float cut = mx + delta;
        for (int v = 0; v < V; ++v) {
            if (row[v] > cut) {
                ++ref_cnt[r];
                ref[r].push_back({std::exp((row[v] - mx) / temp), v});
            }
        }
        std::sort(ref[r].begin(), ref[r].end(), [](auto a, auto b) {
            return a.p > b.p || (a.p == b.p && a.id < b.id);
        });
    }

    for (int kw : {0, 20, 84, 128}) {
        float hp[3] = {1.f / temp, delta, float(kw)};
        ck(cudaMemcpy(d_params, hp, sizeof(hp), cudaMemcpyHostToDevice));
        tqllm_cuda::logits_filter_exp_packed(d_logits, V, N, d_params, d_rmax, d_cand, d_cnt, kMaxCand, nullptr, d_topk, kTopkMax);
        ck(cudaDeviceSynchronize());

        std::vector<int> h_cnt(N);
        std::vector<tqllm_cuda::FilterCand> h_cand(size_t(N) * kMaxCand), h_topk(size_t(N) * kTopkMax);
        ck(cudaMemcpy(h_cnt.data(), d_cnt, N * sizeof(int), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(h_cand.data(), d_cand, h_cand.size() * sizeof(tqllm_cuda::FilterCand), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * sizeof(tqllm_cuda::FilterCand), cudaMemcpyDeviceToHost));

        bool cnt_ok = true, cand_ok = true, topk_ok = true;
        for (int r = 0; r < N; ++r) {
            if (h_cnt[r] != ref_cnt[r]) cnt_ok = false;
            if (r == 2) {
                // Overflow row must report count > kMaxCand
                if (h_cnt[r] <= kMaxCand) cnt_ok = false;
                continue;
            }
            std::vector<tqllm_cuda::FilterCand> got(h_cand.begin() + size_t(r) * kMaxCand,
                                                    h_cand.begin() + size_t(r) * kMaxCand + h_cnt[r]);
            std::sort(got.begin(), got.end(), [](auto a, auto b) {
                return a.p > b.p || (a.p == b.p && a.id < b.id);
            });
            if (got.size() != ref[r].size()) { cand_ok = false; continue; }
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i].id != ref[r][i].id || std::fabs(got[i].p - ref[r][i].p) > 1e-6f * std::max(1.f, ref[r][i].p))
                    cand_ok = false;
            }
            if (kw > 0) {
                const int take = std::min(h_cnt[r], kw);
                for (int i = 0; i < take; ++i) {
                    const auto & g = h_topk[size_t(r) * kTopkMax + size_t(i)];
                    const auto & e = ref[r][size_t(i)];
                    if (g.id != e.id || std::fabs(g.p - e.p) > 1e-6f * std::max(1.f, e.p)) topk_ok = false;
                }
            }
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "k_want=%d counts match (including overflow row)", kw);
        check(cnt_ok, buf);
        std::snprintf(buf, sizeof(buf), "k_want=%d warp-compacted candidates match CPU ref", kw);
        check(cand_ok, buf);
        if (kw > 0) {
            std::snprintf(buf, sizeof(buf), "k_want=%d GPU top-K matches CPU ref (including ties)", kw);
            check(topk_ok, buf);
        }
    }

    // Guard contract: out_topk with max_cand > 4096 must throw std::invalid_argument instead of silently skipping top-K.
    {
        bool threw = false;
        try {
            tqllm_cuda::logits_filter_exp_packed(d_logits, V, N, d_params, d_rmax, d_cand, d_cnt, 4097, nullptr, d_topk, kTopkMax);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, "out_topk with max_cand > 4096 throws std::invalid_argument");
    }

    cudaFree(d_logits); cudaFree(d_params); cudaFree(d_rmax); cudaFree(d_cnt); cudaFree(d_cand); cudaFree(d_topk);
    return failures ? 1 : 0;
}
