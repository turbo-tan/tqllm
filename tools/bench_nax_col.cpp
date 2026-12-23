// nax_affine_col verify-row cost and row invariance on synthetic MXFP4 weights (no model): for each Qwen4 shape and
// m rows, the time of one product (chains of `reps` launches) and the rows that differ bitwise from m = 1.
// Usage: bench-nax-col [reps] [m list, e.g. 1,2,4,8,16] [om] [col|mm] [x dtype f16|f32|bf16]   (om: 0 f32, 1 f16, 2 bf16 out)
#include "nax_affine.hpp"
#include <mlx/random.h>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>
namespace mx = mlx::core;
using namespace tqllm::mlx_backend;
int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::stoi(argv[1]) : 20;
    std::vector<int> ms;
    {
        std::stringstream ss(argc > 2 ? argv[2] : "1,2,4,8,16");
        for (std::string t; std::getline(ss, t, ',');) ms.push_back(std::stoi(t));
    }
    const int om = argc > 3 ? std::stoi(argv[3]) : 0;
    const std::string mode_arg = argc > 4 ? argv[4] : "col";
    const bool vs_col = mode_arg == "vs_col";  // compare mm(m) against col(1) as well as mm(1)
    const bool mm = mode_arg == "mm" || vs_col;
    const std::string xdt = argc > 5 ? argv[5] : "f16";
    const mx::Dtype x_dtype = xdt == "f32" ? mx::float32 : (xdt == "bf16" ? mx::bfloat16 : mx::float16);
    auto run = [&](const NaxAffine& w, const mx::array& x) {
        return mm ? nax_affine_matmul(w, x, om == 2, false, om) : nax_affine_col(w, x, om == 2, om);
    };
    mx::set_default_device(mx::Device::gpu);
    struct Shape { const char* name; int rows, k; };
    const Shape shapes[] = {{"lm_head", 248320, 2048}, {"gdn_qkvz", 12288, 2048}, {"attn_o", 2048, 4096},
                            {"shared_gu", 1024, 2048}, {"shared_dn", 2048, 512}, {"hc", 8192, 2048}};
    int bad_total = 0;
    for (const Shape& s : shapes) {
        mx::random::seed(uint64_t(s.rows) * 7 + s.k);
        auto codes = mx::astype(mx::random::randint(0, 1 << 30, {s.rows, s.k / 8}), mx::uint32);
        codes = mx::bitwise_xor(codes, mx::left_shift(codes, mx::array(3u, mx::uint32)));
        auto scales = mx::astype(mx::random::randint(118, 126, {s.rows, s.k / 32}), mx::uint8);
        mx::eval({codes, scales});
        auto w = nax_mxfp4_from_quantized(codes, scales);
        auto X = mx::astype(mx::random::uniform(-1.5f, 1.5f, {16, s.k}), x_dtype);
        if (std::getenv("NAXC_DUP")) X = mx::concatenate({mx::slice(X, {0, 0}, {3, s.k}), mx::broadcast_to(mx::slice(X, {2, 0}, {3, s.k}), {13, s.k})}, 0);
        mx::eval(X);
        std::vector<mx::array> y1, y1_col;
        for (int r = 0; r < 16; ++r) {
            auto xr = mx::slice(X, {r, 0}, {r + 1, s.k});
            y1.push_back(run(w, xr));
            if (vs_col) y1_col.push_back(nax_affine_col(w, xr, om == 2, om));
        }
        mx::eval(y1);
        if (vs_col) mx::eval(y1_col);
        std::printf("%-10s %6dx%-5d", s.name, s.rows, s.k);
        for (int m : ms) {
            auto xm = mx::contiguous(mx::slice(X, {0, 0}, {m, s.k}));
            mx::eval(xm);
            auto ym = run(w, xm);
            mx::eval(ym);
            int bad = 0, bad_vs_col = 0;
            float max_vs_col = 0.0f;
            for (int r = 0; r < m; ++r) {
                auto yr = mx::slice(ym, {r, 0}, {r + 1, s.rows});
                if (!mx::array_equal(yr, y1[size_t(r)]).item<bool>()) ++bad;
                if (vs_col && !mx::array_equal(yr, y1_col[size_t(r)]).item<bool>()) {
                    ++bad_vs_col;
                    auto d = mx::max(mx::abs(mx::subtract(mx::astype(yr, mx::float32), mx::astype(y1_col[size_t(r)], mx::float32))));
                    mx::eval(d);
                    max_vs_col = std::max(max_vs_col, d.item<float>());
                }
            }
            bad_total += bad;
            double best = 1e30;
            for (int t = 0; t < 3; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<mx::array> keep;
                for (int r = 0; r < reps; ++r) keep.push_back(run(w, xm));
                mx::eval(keep);
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps);
            }
            std::printf("  m%-2d %7.1fus%s", m, best, bad ? " BAD" : "");
            if (bad) std::printf("(%d)", bad);
            if (vs_col) std::printf("[vs_col:%d/%.4g]", bad_vs_col, max_vs_col);
        }
        std::printf("\n");
    }
    std::printf("rows differing from m=1: %d\n", bad_total);
    return bad_total ? 1 : 0;
}
