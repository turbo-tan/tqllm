// Qwen4 routed-expert verify stage on synthetic MXFP4 NAX banks (no model): for n rows x top-8 drawn from a pool of
// `distinct` experts, the time of qwen4_moe_nax_grouped (2..16 rows) and of the 1-row kernels run once per row, the
// bytes of the distinct experts read per second, and the rows of the grouped result that differ bitwise from the
// 1-row result (DFlash2 verify must equal plain decode, #163).
// Usage: bench-q4-moe-rows [reps] [n list, e.g. 2,4,8,16] [distinct list, 0 = 8 * n capped at 256]
#include "qwen4_moe_kernels.hpp"
#include <mlx/random.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>
namespace mx = mlx::core;
using namespace tqllm::mlx_backend;
namespace {
std::vector<int> parse(const char* s) {
    std::vector<int> v;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoi(t));
    return v;
}
Qwen4ExpertBank make_bank(int e, int rows, int cols, uint64_t seed) {
    mx::random::seed(seed);
    auto w = mx::astype(mx::random::normal({e, rows, cols}, mx::float32, 0.0f, 0.05f), mx::bfloat16);
    auto q = mx::quantize(w, 32, 4, "mxfp4");
    mx::eval(q);
    Qwen4ExpertBank b{q[0], q[1], std::nullopt, 32, 4, "mxfp4", 0, 0, 0, rows, cols};
    if (!qwen4_pack_nax_experts(b, true)) throw std::runtime_error("pack failed");
    return b;
}
template <class F> double best_us(int reps, F&& f) {
    double best = 1e30;
    for (int t = 0; t < 3; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<mx::array> keep;
        for (int r = 0; r < reps; ++r) keep.push_back(f());
        mx::eval(keep);
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
    return best;
}
}  // namespace
int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::stoi(argv[1]) : 20;
    const auto ns = parse(argc > 2 ? argv[2] : "2,4,8,16");
    const auto ds = parse(argc > 3 ? argv[3] : "0");
    mx::set_default_device(mx::Device::gpu);
    const int E = 256, K = 2048, F = 512, topk = 8;
    auto gate = make_bank(E, F, K, 11), up = make_bank(E, F, K, 12), down = make_bank(E, K, F, 13);
    const double bytes_per_expert = 3.0 * F * K / 2 + 3.0 * F * K / 32;  // nibbles + e8m0 scales
    std::mt19937 rng(7);
    int bad_total = 0;
    for (int n : ns) {
        for (int d0 : ds) {
            const int d = d0 > 0 ? std::min(d0, E) : std::min(8 * n, E);
            std::vector<int> pool(E);
            std::iota(pool.begin(), pool.end(), 0);
            std::shuffle(pool.begin(), pool.end(), rng);
            pool.resize(size_t(d));
            std::vector<uint32_t> idv;
            for (int r = 0; r < n; ++r) {
                std::vector<int> p = pool;
                std::shuffle(p.begin(), p.end(), rng);
                // the first rows cover the pool so that `d` experts really are used
                for (int k = 0; k < topk; ++k) idv.push_back(uint32_t(r * topk + k < d ? pool[size_t(r * topk + k)] : p[size_t(k)]));
                std::sort(idv.end() - topk, idv.end());
                if (std::adjacent_find(idv.end() - topk, idv.end()) != idv.end()) {  // duplicate: redraw from the pool
                    idv.resize(idv.size() - topk);
                    for (int k = 0; k < topk; ++k) idv.push_back(uint32_t(p[size_t(k)]));
                }
            }
            auto ids = mx::array(idv.data(), {n, topk}, mx::uint32);
            mx::random::seed(uint64_t(n) * 131 + uint64_t(d));
            auto wts = mx::softmax(mx::random::normal({n, topk}), -1);
            auto x = mx::astype(mx::random::normal({n, K}, mx::float32, 0.0f, 0.7f), mx::float16);
            auto sh = mx::random::normal({n, K}, mx::float32, 0.0f, 0.1f);
            auto sw = mx::random::uniform(0.0f, 1.0f, {n, 1});
            mx::eval({ids, wts, x, sh, sw});
            auto row = [&](int r) {
                auto xr = mx::slice(x, {r, 0}, {r + 1, K});
                auto ir = mx::slice(ids, {r, 0}, {r + 1, topk});
                auto act = qwen4_moe_nax_gu(xr, ir, gate, up);
                return qwen4_moe_nax_down_combine(act, ir, mx::slice(wts, {r, 0}, {r + 1, topk}), down,
                                                  mx::slice(sh, {r, 0}, {r + 1, K}), mx::slice(sw, {r, 0}, {r + 1, 1}));
            };
            auto grouped = [&] { return qwen4_moe_nax_grouped(x, ids, wts, gate, up, down, sh, sw); };
            auto yg = grouped();
            std::vector<mx::array> y1;
            for (int r = 0; r < n; ++r) y1.push_back(row(r));
            mx::eval(yg);
            mx::eval(y1);
            int bad = 0;
            for (int r = 0; r < n; ++r)
                if (!mx::array_equal(mx::slice(yg, {r, 0}, {r + 1, K}), y1[size_t(r)]).item<bool>()) ++bad;
            bad_total += bad;
            int used = 0;
            {
                std::vector<char> seen(E, 0);
                for (uint32_t e : idv) used += !seen[e]++;
            }
            const double tg = best_us(reps, grouped);
            const double t1 = best_us(reps, [&] {
                std::vector<mx::array> v;
                for (int r = 0; r < n; ++r) v.push_back(row(r));
                return mx::concatenate(v, 0);
            });
            std::printf("n%-2d experts %3d  grouped %7.1fus (%5.0f GB/s)  1-row x n %7.1fus  rows differing %d\n", n, used,
                        tg, used * bytes_per_expert / tg / 1e3, t1, bad);
        }
    }
    const double t11 = best_us(reps, [&] {
        auto ids = mx::array(std::vector<uint32_t>{3, 17, 40, 77, 101, 150, 201, 250}.data(), {1, topk}, mx::uint32);
        auto act = qwen4_moe_nax_gu(mx::slice(mx::astype(mx::ones({1, K}), mx::float16), {0, 0}, {1, K}), ids, gate, up);
        return qwen4_moe_nax_down_combine(act, ids, mx::full({1, topk}, 0.125f), down, mx::zeros({1, K}), mx::ones({1, 1}));
    });
    std::printf("n1  experts   8  1-row %7.1fus (%5.0f GB/s)\nrows differing from 1-row: %d\n", t11,
                8 * bytes_per_expert / t11 / 1e3, bad_total);
    return bad_total ? 1 : 0;
}
