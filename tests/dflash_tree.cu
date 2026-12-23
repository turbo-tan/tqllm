// dflash_tree on a GPU: its first launch must not take GPU memory (a big kernel stack is reserved for every thread the
// card can hold, and a full card then refuses the launch: #425), and its tree must equal a host best-first walk.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "spec/dflash_kernels.cuh"

namespace {
int failures = 0;
void check(bool ok, const char * what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Node { double lp; int dep, cand, par; };

void host_tree(const std::vector<uint32_t> & idx, const std::vector<float> & score, uint32_t anchor, int B, int budget,
               float inv_temp, float min_prob, std::vector<uint32_t> & tok, std::vector<int> & par, std::vector<int> & dep,
               std::vector<float> & prob, std::vector<uint32_t> & ctok, std::vector<float> & cprob) {
    std::vector<Node> pool, tree{{0.0, 0, 0, -1}};
    auto push = [&](int node) {
        const Node p = tree[size_t(node)];
        const int d = p.dep + 1;
        if (d >= B) return;
        const float * row = score.data() + (size_t(d) * 16 + size_t(p.cand)) * 16;
        const float mx = *std::max_element(row, row + 16);
        double z = 0.0;
        for (int k = 0; k < 16; ++k) z += std::exp(double(row[k] - mx) * inv_temp);
        for (int k = 0; k < 16; ++k) pool.push_back({p.lp + double(row[k] - mx) * inv_temp - std::log(z), d, k, node});
    };
    push(0);
    while (int(tree.size()) < budget + 1 && !pool.empty()) {
        const auto b = std::max_element(pool.begin(), pool.end(), [](const Node & x, const Node & y) { return x.lp < y.lp; });
        if (tree.size() >= 2 && min_prob > 0.f && b->lp < std::log(double(min_prob))) break;
        tree.push_back(*b);
        pool.erase(b);
        push(int(tree.size()) - 1);
    }
    tok = {anchor}, par = {-1}, dep = {0}, prob = {1.0f};
    for (size_t i = 1; i < tree.size(); ++i) {
        tok.push_back(idx[size_t(tree[i].dep) * 16 + size_t(tree[i].cand)]);
        par.push_back(tree[i].par);
        dep.push_back(tree[i].dep);
        prob.push_back(float(std::exp(tree[i].lp)));
    }
    ctok = {anchor}, cprob = {1.0f};
    int pred = 0;
    double clp = 0.0;
    for (int d = 1; d <= std::min(budget, B - 1); ++d) {
        const float * row = score.data() + (size_t(d) * 16 + size_t(pred)) * 16;
        int best = 0;
        for (int k = 1; k < 16; ++k) if (row[k] > row[best]) best = k;
        double z = 0.0;
        for (int k = 0; k < 16; ++k) z += std::exp(double(row[k] - row[best]) * inv_temp);
        clp += -std::log(z);
        ctok.push_back(idx[size_t(d) * 16 + size_t(best)]);
        cprob.push_back(float(std::exp(clp)));
        pred = best;
    }
}
}  // namespace

int main() try {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    constexpr int B = 16;
    std::mt19937 rng(425);
    std::normal_distribution<float> nd(0.f, 3.f);
    std::vector<uint32_t> idx(size_t(B) * 16);
    std::vector<float> score(size_t(B) * 16 * 16);
    for (auto & v : idx) v = rng() % 200000u;
    const uint32_t anchor = 4242u;
    uint32_t * d_idx = nullptr, * d_anchor = nullptr, * d_tok = nullptr, * d_ctok = nullptr;
    float * d_score = nullptr, * d_prob = nullptr, * d_cprob = nullptr;
    int * d_par = nullptr, * d_dep = nullptr;
    ck(cudaMalloc(&d_idx, idx.size() * 4)), ck(cudaMalloc(&d_score, score.size() * 4)), ck(cudaMalloc(&d_anchor, 4));
    ck(cudaMalloc(&d_tok, 64)), ck(cudaMalloc(&d_par, 64)), ck(cudaMalloc(&d_dep, 64));
    ck(cudaMalloc(&d_prob, 64)), ck(cudaMalloc(&d_ctok, 64)), ck(cudaMalloc(&d_cprob, 64));
    ck(cudaMemcpy(d_idx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_anchor, &anchor, 4, cudaMemcpyHostToDevice));
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s));
    tqllm_cuda::dflash_set_int(d_par, 0, s);  // a small kernel first: the module is loaded before the measurement
    ck(cudaStreamSynchronize(s));

    bool first = true, same = true, prob_ok = true, chain_ok = true;
    for (int trial = 0; trial < 24; ++trial) {
        for (auto & v : score) v = nd(rng);
        ck(cudaMemcpy(d_score, score.data(), score.size() * 4, cudaMemcpyHostToDevice));
        const int budget = trial % 3 == 0 ? 15 : 1 + trial % 15;
        const float inv_temp = (trial % 3 == 0) ? 1.f : (trial % 3 == 1 ? 0.7f : 0.65f);
        const float min_prob = trial % 4 == 3 ? 0.02f : 0.f;
        size_t before = 0, after = 0, total = 0;
        ck(cudaMemGetInfo(&before, &total));
        tqllm_cuda::dflash_tree(d_idx, d_score, d_anchor, B, budget, d_tok, d_par, d_dep, s, inv_temp, min_prob,
                                d_prob, d_ctok, d_cprob);
        ck(cudaStreamSynchronize(s));
        ck(cudaMemGetInfo(&after, &total));
        if (first) {
            const size_t took = before > after ? before - after : 0;
            std::printf("first launch took %zu MiB of GPU memory\n", took >> 20);
            check(took < (size_t(32) << 20), "the first launch reserves less than 32 MiB");
            first = false;
        }
        std::vector<uint32_t> tok(16), ctok(16), want_tok, want_ctok;
        std::vector<int> par(16), dep(16), want_par, want_dep;
        std::vector<float> prob(16), cprob(16), want_prob, want_cprob;
        ck(cudaMemcpy(tok.data(), d_tok, size_t(budget + 1) * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(par.data(), d_par, size_t(budget + 1) * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(dep.data(), d_dep, size_t(budget + 1) * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(prob.data(), d_prob, size_t(budget + 1) * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(ctok.data(), d_ctok, size_t(budget + 1) * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(cprob.data(), d_cprob, size_t(budget + 1) * 4, cudaMemcpyDeviceToHost));
        host_tree(idx, score, anchor, B, budget, inv_temp, min_prob, want_tok, want_par, want_dep,
                  want_prob, want_ctok, want_cprob);
        for (size_t i = 0; i < want_tok.size(); ++i) {
            same = same && tok[i] == want_tok[i] && par[i] == want_par[i] && dep[i] == want_dep[i];
            prob_ok = prob_ok && std::fabs(prob[i] - want_prob[i]) < 1e-4f;
        }
        if (want_tok.size() < size_t(budget + 1)) same = same && dep[want_tok.size()] == -1;
        for (size_t i = 0; i < want_ctok.size(); ++i) {
            chain_ok = chain_ok && ctok[i] == want_ctok[i] && std::fabs(cprob[i] - want_cprob[i]) < 1e-4f;
        }
    }
    check(same, "24 trees equal the host best-first walk");
    check(prob_ok, "24 tree path_prob arrays match host exp(lp)");
    check(chain_ok, "24 greedy chain tokens and path probs match host walk");

    // Null optional outputs, B=8 with budget=15 (branching tree > B), and canary bounds for budget in {0, 1, 3}.
    {
        bool extra_ok = true;
        // 1) Null optional outputs match host tree.
        tqllm_cuda::dflash_tree(d_idx, d_score, d_anchor, B, 10, d_tok, d_par, d_dep, s, 0.7f, 0.02f);
        ck(cudaStreamSynchronize(s));
        std::vector<uint32_t> tok(16), want_tok, want_ctok;
        std::vector<int> par(16), dep(16), want_par, want_dep;
        std::vector<float> want_prob, want_cprob;
        ck(cudaMemcpy(tok.data(), d_tok, 11 * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(par.data(), d_par, 11 * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(dep.data(), d_dep, 11 * 4, cudaMemcpyDeviceToHost));
        host_tree(idx, score, anchor, B, 10, 0.7f, 0.02f, want_tok, want_par, want_dep, want_prob, want_ctok, want_cprob);
        for (size_t i = 0; i < want_tok.size(); ++i) {
            extra_ok = extra_ok && tok[i] == want_tok[i] && par[i] == want_par[i] && dep[i] == want_dep[i];
        }
        check(extra_ok, "null optional outputs match host tree");

        // 2) B=8, budget=15: branching tree grows to 16 nodes while chain stays at B=8 without writing past index 7.
        constexpr uint32_t kCanaryU = 0xDEADBEEFu;
        constexpr float kCanaryF = -777.0f;
        std::vector<uint32_t> ctok(16, kCanaryU);
        std::vector<float> cprob(16, kCanaryF);
        ck(cudaMemcpy(d_ctok, ctok.data(), 64, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_cprob, cprob.data(), 64, cudaMemcpyHostToDevice));
        tqllm_cuda::dflash_tree(d_idx, d_score, d_anchor, 8, 15, d_tok, d_par, d_dep, s, 0.65f, 0.f,
                                d_prob, d_ctok, d_cprob);
        ck(cudaStreamSynchronize(s));
        std::vector<float> prob(16);
        ck(cudaMemcpy(tok.data(), d_tok, 64, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(par.data(), d_par, 64, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(dep.data(), d_dep, 64, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(prob.data(), d_prob, 64, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(ctok.data(), d_ctok, 64, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(cprob.data(), d_cprob, 64, cudaMemcpyDeviceToHost));
        host_tree(idx, score, anchor, 8, 15, 0.65f, 0.f, want_tok, want_par, want_dep, want_prob, want_ctok, want_cprob);
        bool b8_ok = (want_tok.size() == 16u && want_ctok.size() == 8u);
        for (size_t i = 0; i < want_tok.size(); ++i) {
            b8_ok = b8_ok && tok[i] == want_tok[i] && par[i] == want_par[i] && dep[i] == want_dep[i] &&
                    std::fabs(prob[i] - want_prob[i]) < 1e-4f;
        }
        for (size_t i = 0; i < 8; ++i) {
            b8_ok = b8_ok && ctok[i] == want_ctok[i] && std::fabs(cprob[i] - want_cprob[i]) < 1e-4f;
        }
        for (size_t i = 8; i < 16; ++i) b8_ok = b8_ok && ctok[i] == kCanaryU && cprob[i] == kCanaryF;
        check(b8_ok, "B=8 budget=15 grows 16-node tree and respects 8-node chain bounds");

        // 3) Canary bounds for small budgets {0, 1, 3}.
        bool canary_ok = true;
        for (int b : {0, 1, 3}) {
            std::fill(ctok.begin(), ctok.end(), kCanaryU);
            std::fill(cprob.begin(), cprob.end(), kCanaryF);
            ck(cudaMemcpy(d_ctok, ctok.data(), 64, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(d_cprob, cprob.data(), 64, cudaMemcpyHostToDevice));
            tqllm_cuda::dflash_tree(d_idx, d_score, d_anchor, B, b, d_tok, d_par, d_dep, s, 0.65f, 0.f,
                                    d_prob, d_ctok, d_cprob);
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(ctok.data(), d_ctok, 64, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(cprob.data(), d_cprob, 64, cudaMemcpyDeviceToHost));
            canary_ok = canary_ok && ctok[0] == anchor && std::fabs(cprob[0] - 1.f) < 1e-5f;
            for (int i = b + 1; i < 16; ++i) {
                canary_ok = canary_ok && ctok[size_t(i)] == kCanaryU && cprob[size_t(i)] == kCanaryF;
            }
        }
        check(canary_ok, "chain outputs never write past min(budget, B-1)+1 for budgets 0, 1, 3");
    }
    return failures ? 1 : 0;
} catch (const std::exception & e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
}
