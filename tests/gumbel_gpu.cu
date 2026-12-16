// Unit test for exact whole-vocabulary GPU Gumbel-max sampling against CPU sample_reference().
#include "gumbel_gpu.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

void check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gumbel_gpu test: ") + what + ": " + cudaGetErrorString(e));
}

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("gumbel_gpu test FAIL: " + msg);
}

void run_parity(int vocab, int rows, const SamplingParams & sp, const std::vector<uint32_t> & recent,
                const std::vector<uint32_t> & verify_ids, const std::vector<float> & h_logits,
                GumbelGpuSampler & sampler, const std::string & label) {
    float * d_logits = nullptr;
    int * d_out = nullptr;
    check(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "alloc logits");
    check(cudaMalloc(&d_out, size_t(rows) * sizeof(int)), "alloc out");
    check(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "upload logits");

    std::vector<uint32_t> pos(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) pos[size_t(r)] = uint32_t(100 + r);

    sampler.sample_rows(d_logits, vocab, rows, sp, pos.data(), recent,
                        verify_ids.empty() ? nullptr : verify_ids.data(), d_out, nullptr);
    std::vector<int> gpu_out(static_cast<size_t>(rows), -99);
    check(cudaMemcpy(gpu_out.data(), d_out, size_t(rows) * sizeof(int), cudaMemcpyDeviceToHost), "download out");
    cudaFree(d_logits);
    cudaFree(d_out);

    std::vector<uint32_t> cur_recent = recent;
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && !verify_ids.empty()) cur_recent.push_back(verify_ids[size_t(r)]);
        std::vector<float> row(h_logits.begin() + ptrdiff_t(size_t(r) * size_t(vocab)),
                               h_logits.begin() + ptrdiff_t(size_t(r + 1) * size_t(vocab)));
        const bool has_fin = mask_nonfinite_logits(row.data(), vocab);
        if (!has_fin) {
            require(gpu_out[size_t(r)] == -1, label + " row " + std::to_string(r) + " expected -1 for all-nonfinite");
        } else {
            const uint32_t ref = sample_reference(row.data(), vocab, sp, cur_recent, gumbel_key(sp.seed, pos[size_t(r)]));
            require(gpu_out[size_t(r)] == int(ref),
                    label + " row " + std::to_string(r) + ": gpu=" + std::to_string(gpu_out[size_t(r)]) +
                    " != ref=" + std::to_string(ref));
        }
    }
}

}  // namespace

int main() try {
    GumbelGpuSampler sampler;
    std::mt19937 rng(20261215u);
    std::normal_distribution<float> nd(0.f, 2.5f);

    // 1. Realistic DS41 vocab size (129280), n=1 and n=6, unpenalized (default temp=1.0, top_p=1.0, top_k=0).
    constexpr int V = 129280;
    {
        std::vector<float> lg(size_t(6) * size_t(V));
        for (float & x : lg) x = nd(rng);
        // Inject sharp peaks and non-finite entries in some rows.
        lg[12345] = 14.2f;
        lg[size_t(V) + 99999] = std::numeric_limits<float>::quiet_NaN();
        lg[size_t(V) + 7] = std::numeric_limits<float>::infinity();
        lg[size_t(2) * size_t(V) + 42] = -std::numeric_limits<float>::infinity();
        SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 0xdeadbeef12345678ull;
        run_parity(V, 1, sp, {}, {}, std::vector<float>(lg.begin(), lg.begin() + V), sampler, "V129k n=1");
        run_parity(V, 6, sp, {}, {}, lg, sampler, "V129k n=6");
    }

    // 2. Penalized sampling (repeat + frequency + presence) with sliding recent window across verify_ids.
    {
        constexpr int V2 = 32000;
        constexpr int N2 = 18;  // > kMaxRows (16) to test chunking
        std::vector<float> lg(size_t(N2) * size_t(V2));
        for (float & x : lg) x = nd(rng);
        // Boost tokens in recent so penalties decisively alter the winner.
        std::vector<uint32_t> recent(80);
        for (size_t i = 0; i < recent.size(); ++i) recent[i] = uint32_t((i * 17) % 100);
        std::vector<uint32_t> vids(static_cast<size_t>(N2));
        for (int r = 0; r < N2; ++r) {
            vids[size_t(r)] = uint32_t(50 + r);
            lg[size_t(r) * size_t(V2) + vids[size_t(r)]] = 9.0f;
            lg[size_t(r) * size_t(V2) + 17] = 8.5f;
        }
        SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.repeat = 1.25f;
        sp.frequency = 0.4f;
        sp.presence = 0.6f;
        sp.seed = 42ull;
        run_parity(V2, N2, sp, recent, vids, lg, sampler, "penalized chunked N=18");
    }

    // 3. All-nonfinite row returns -1 sentinel while sibling finite row still samples cleanly.
    {
        constexpr int V3 = 4096;
        std::vector<float> lg(size_t(2) * size_t(V3), std::numeric_limits<float>::quiet_NaN());
        for (int i = 0; i < V3; ++i) lg[size_t(V3) + size_t(i)] = float(i % 7) - 3.0f;
        SamplingParams sp{};
        sp.temperature = 0.8f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 999ull;
        run_parity(V3, 2, sp, {}, {}, lg, sampler, "all-nonfinite row 0");
    }

    std::puts("gumbel_gpu: ok");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
