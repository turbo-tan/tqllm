// CPU routed experts (src/experts/cpu_moe.hpp) against the FP32 reference moe_expert_ffn on dequantised weights, for the
// Qwen3.6 MoE formats (gate / up Q4_K, down Q5_K and Q6_K), on 1 and 6 pool threads (same result: rows are split, not
// summed in another order); the batched prompt stages equal token-by-token calls bit for bit.
#include "../src/experts/cpu_moe.hpp"
#include "../src/experts/moe.hpp"
#include "dequant.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <chrono>
#include <random>
#include <vector>
using namespace tqllm;
// --bench: Qwen3.6-35B-A3B expert shapes (hidden 2048, ff 512, 8 of 256 experts; gate / up Q4_K, down Q5_K), the
// experts of every call drawn at random from a 6 GB bank (no cache reuse), 1 and 6 pinned threads
static int bench() {
    const int H = 2048, F = 512, K = 8, E = 1024;
    cpu::ExpertBank b;
    b.hidden = H; b.ff = F; b.gate_type = b.up_type = 12; b.down_type = 13;
    b.gate_bytes = b.up_bytes = cpu::kq_row_bytes(12, H) * F;
    b.down_bytes = cpu::kq_row_bytes(13, F) * H;
    std::vector<uint8_t> g(size_t(b.gate_bytes) * E, 0x11), u(g.size(), 0x22), d(size_t(b.down_bytes) * E, 0x33);
    b.gate = g.data(); b.up = u.data(); b.down = d.data();
    std::vector<float> x(H, 0.1f), out(H);
    std::mt19937 rng(3);
    for (int threads : {1, 6}) {
        std::vector<int> cores;
        for (int c = 0; c < threads; ++c) cores.push_back(c);
        cpu::SpinPool pool(threads, cores);
        cpu::MoeScratch s;
        const int calls = 200;
        double bytes = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int c = 0; c < calls; ++c) {
            int ids[K];
            const int kk = c % 2 ? 3 : K;  // a decode with hot experts on the card leaves 2-3 misses a layer
            const float w[K] = {.2f, .2f, .1f, .1f, .1f, .1f, .1f, .1f};
            for (int i = 0; i < K; ++i) ids[i] = int(rng() % E);
            cpu::moe_experts(b, x.data(), ids, w, kk, out.data(), pool, s);
            bytes += double(kk) * double(b.gate_bytes + b.up_bytes + b.down_bytes);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%d threads: %.3f ms per layer call, %.1f GB/s\n", threads, 1e3 * sec / calls, bytes / sec / 1e9);
    }
    return 0;
}
int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench();
    std::mt19937 rng(11);
    const int H = 512, F = 256, E = 6, K = 3;
    int failures = 0;
    for (uint32_t down_type : {13u, 14u}) {
        cpu::ExpertBank b;
        b.hidden = H; b.ff = F; b.gate_type = b.up_type = 12; b.down_type = down_type;
        b.gate_bytes = b.up_bytes = cpu::kq_row_bytes(12, H) * F;
        b.down_bytes = cpu::kq_row_bytes(down_type, F) * H;
        auto fill = [&](std::vector<uint8_t> & v, uint32_t type) {
            for (auto & c : v) c = uint8_t(rng());
            const size_t bb = type == 12 ? 144 : type == 13 ? 176 : 210;
            for (size_t k = 0; k < v.size(); k += bb) {
                const uint16_t d = uint16_t(0x1400 + rng() % 0x0400), m = uint16_t(0x1000 + rng() % 0x0400);
                const size_t off = type == 14 ? 208 : 0;
                std::memcpy(&v[k + off], &d, 2);
                if (type != 14) std::memcpy(&v[k + 2], &m, 2);
            }
        };
        std::vector<uint8_t> g(size_t(b.gate_bytes) * E), u(g.size()), d(size_t(b.down_bytes) * E);
        fill(g, 12); fill(u, 12); fill(d, down_type);
        b.gate = g.data(); b.up = u.data(); b.down = d.data();
        std::vector<float> x(H);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto & v : x) v = nd(rng) * 0.3f;
        const int ids[K] = {4, 0, 2};
        const float w[K] = {0.5f, 0.3f, 0.2f};
        // reference: FP32 experts on dequantised weights
        std::vector<float> ref(H, 0.f), wg(size_t(F) * H), wu(wg.size()), wd(size_t(H) * F), one(H);
        for (int i = 0; i < K; ++i) {
            dequantize_host(12, g.data() + ids[i] * b.gate_bytes, wg.data(), int64_t(wg.size()));
            dequantize_host(12, u.data() + ids[i] * b.up_bytes, wu.data(), int64_t(wu.size()));
            dequantize_host(down_type, d.data() + ids[i] * b.down_bytes, wd.data(), int64_t(wd.size()));
            moe_expert_ffn(x.data(), H, wg.data(), wu.data(), wd.data(), F, 0.f, false, one.data());
            for (int r = 0; r < H; ++r) ref[r] += w[i] * one[r];
        }
        std::vector<float> outs[2];
        int at = 0;
        for (int threads : {1, 6}) {
            cpu::SpinPool pool(threads);
            cpu::MoeScratch s;
            outs[at].assign(H, 0.f);
            cpu::moe_experts(b, x.data(), ids, w, K, outs[at].data(), pool, s);
            double worst = 0, scale = 0;
            for (int r = 0; r < H; ++r) { worst = std::max(worst, double(std::fabs(outs[at][r] - ref[r]))); scale = std::max(scale, double(std::fabs(ref[r]))); }
            std::printf("down type %u, %d threads: max |cpu - fp32| %.3g of %.3g\n", down_type, threads, worst, scale);
            if (!(worst <= 0.03 * scale)) { std::fprintf(stderr, "FAIL: int8 experts off the FP32 reference\n"); ++failures; }
            ++at;
        }
        if (std::memcmp(outs[0].data(), outs[1].data(), H * 4)) { std::fprintf(stderr, "FAIL: 1 and 6 threads differ\n"); ++failures; }
        {   // a prompt chunk through the batched stages == each token through moe_experts, bit for bit
            const int T = 9;
            std::vector<float> xs(size_t(T) * H);
            for (auto & v : xs) v = nd(rng) * 0.3f;
            // expert 4 is taken by 7 tokens, 0 by 6 (the 4-, 2- and 1-token passes of kq_matmul)
            const int tids[T * K] = {4, 0, 2, 1, 4, 5, 0, 2, 4, 3, 5, 1, 2, 1, 0, 4, 0, 3, 0, 4, 1, 4, 5, 0, 4, 0, 2};
            const float tw[T * K] = {.5f, .3f, .2f, .4f, .4f, .2f, .6f, .3f, .1f, .5f, .25f, .25f, .7f, .2f, .1f,
                                     .4f, .3f, .3f, .5f, .4f, .1f, .6f, .2f, .2f, .3f, .3f, .4f};
            cpu::SpinPool pool(6);
            std::vector<cpu::Xq> xq(T), hq(size_t(T) * K);
            for (int t = 0; t < T; ++t) cpu::quantize_x(xs.data() + size_t(t) * H, H, xq[size_t(t)]);
            std::vector<float> gu(size_t(T) * K * 2 * F), y(size_t(T) * K * H), batch(size_t(T) * H), single(size_t(T) * H);
            cpu::expert_gate_up_batch(b, xq.data(), tids, T, K, gu.data(), pool);
            cpu::expert_activation_batch(gu.data(), F, T * K, hq.data(), pool);
            cpu::expert_down_batch(b, hq.data(), tids, T, K, y.data(), pool);
            cpu::expert_combine_batch(y.data(), tw, T, K, H, batch.data(), pool);
            cpu::MoeScratch s;
            for (int t = 0; t < T; ++t) cpu::moe_experts(b, xs.data() + size_t(t) * H, tids + t * K, tw + t * K, K, single.data() + size_t(t) * H, pool, s);
            const bool same = !std::memcmp(batch.data(), single.data(), batch.size() * 4);
            std::printf("down type %u: batched prompt experts %s token by token\n", down_type, same ? "==" : "!=");
            if (!same) { std::fprintf(stderr, "FAIL: batched experts differ from one token at a time\n"); ++failures; }
        }
    }
    if (failures) return 1;
    std::puts("cpu_moe: ok");
    return 0;
}
