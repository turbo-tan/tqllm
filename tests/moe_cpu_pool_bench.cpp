// Timing of one CPU decode-expert job (src/experts/moe_cpu_pool.hpp) at the 35B-A3B shapes (H 2048, F 512, Q4_K gate /
// up, Q5_K down: 1.9 MB per expert), experts cold in DRAM: post -> done as the GPU sees it, minus the PCIe hops.
// Not a ctest. Usage: moe-cpu-pool-bench [threads]
#include "../src/experts/moe_cpu_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static std::vector<uint8_t> rows(uint32_t type, int nrows, int cols, std::mt19937 & rng) {
    const int64_t rb = tqllm::cpu::kq_row_bytes(type, cols);
    std::vector<uint8_t> w(size_t(rb * nrows));
    for (auto & b : w) b = uint8_t(rng());
    const int bb = int(rb / (cols / 256));
    for (int64_t k = 0; k < int64_t(w.size()) / bb; ++k) {
        uint8_t * p = w.data() + k * bb;
        const uint16_t d = uint16_t(0x1400 + rng() % 0x0400), m = uint16_t(0x1000 + rng() % 0x0400);
        std::memcpy(p, &d, 2), std::memcpy(p + 2, &m, 2);
    }
    return w;
}

int main(int argc, char ** argv) {
    const int H = 2048, F = 512, L = 40, E = 40;  // 40 layers x 40 CPU experts: 3.0 GB, far past the L3
    const int threads = argc > 1 ? std::atoi(argv[1]) : int(std::max(2u, std::thread::hardware_concurrency()) / 2 - 1);
    std::mt19937 rng(5);
    tqllm::MoeCpuPool pool(H, F, L);
    for (int l = 0; l < L; ++l)
        pool.set_layer(l, 12, 12, 13, rows(12, E * F, H, rng), rows(12, E * F, H, rng), rows(13, E * H, F, rng), E);
    const double eb = double(2 * tqllm::cpu::kq_row_bytes(12, H) * F + tqllm::cpu::kq_row_bytes(13, F) * H);
    pool.start(threads);
    auto * req = pool.req_host();
    auto * x = static_cast<uint16_t *>(pool.x_host());
    for (int i = 0; i < tqllm::MoeCpuReq::kMaxTokens * H; ++i) x[i] = uint16_t(0x3000 + rng() % 0x800);
    uint32_t seq = 0;
    int next_e = 0;
    // n tokens, a CPU assignments per token, `share` of them on experts another token of the job also routes to
    auto run = [&](int n, int a, bool shared, int jobs) {
        double t = 0;
        int distinct = 0;
        for (int j = 0; j < jobs; ++j) {
            const int l = j % L;
            int c = 0;
            for (int tok = 0; tok < n; ++tok)
                for (int k = 0; k < a; ++k) {
                    const int e = shared ? (next_e + k) % E : (next_e + tok * a + k) % E;
                    req->asg[c] = tok * 9 + k, req->expert[c] = e, req->token[c] = tok, ++c;
                }
            distinct += shared ? a : n * a;
            next_e = (next_e + (shared ? a : n * a)) % E;
            req->n = n, req->count = c, req->layer = l;
            const auto t0 = std::chrono::steady_clock::now();
            std::atomic_thread_fence(std::memory_order_release);
            req->seq = ++seq;
            while (pool.done_seq() != seq) {}
            t += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
        std::printf("%d token(s) x %d CPU assignments%s: %6.1f us per job, %5.1f GB/s of distinct expert bytes\n", n, a,
                    shared ? " (same experts)" : "", t / jobs, distinct * eb / (t * 1e3));
    };
    std::printf("threads %d, expert %.2f MB\n", threads, eb / 1e6);
    run(1, 2, false, 40);  // warm-up
    for (int a : {1, 2, 4, 8}) run(1, a, false, 400);
    run(5, 2, false, 400);
    run(5, 4, false, 200);
    run(5, 2, true, 400);
    return 0;
}
