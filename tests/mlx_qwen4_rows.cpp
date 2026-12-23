// Qwen4 row invariance on the paths without the matrix unit (M1-M4, #163): a verify block of m rows must give every row
// the same bits as the one-row decode step of that row. Checks qwen4_linear (MLX quantized_matmul: mxfp4 / affine, the
// three batch-limit size classes) for m = 1..32, and the router / fused expert kernels decode and verify take.
#include "qwen4_moe_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

static constexpr int kRows = 32;  // verify blocks: at most 32 rows (exact attention)
static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {std::printf("FAIL %s\n", what.c_str()); ++failures;}
}

// F32 values; bf16: rounded to BF16 (what MLX's quantized_matmul reads). Unrounded inputs make the F32 kernels' sums
// order-sensitive, as the model's activations are (BF16 inputs times 4-bit weights sum almost exactly).
static mx::array input(int rows, int k, float seed, bool bf16 = true) {
    std::vector<float> v(size_t(rows) * k);
    for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(seed * float((i % 4093) + 1)) * 0.5f + 1e-4f * std::cos(float(i));
    auto a = mx::array(v.data(), {rows, k}, mx::float32);
    return bf16 ? mx::astype(mx::astype(a, mx::bfloat16), mx::float32) : a;
}

// row r of f(x[0:m]) == f(x[r:r+1]) for every r < m
template <class F>
static int rows_differing(F f, const mx::array& x, int m) {
    auto block = f(mx::slice(x, {0, 0}, {m, x.shape(1)}));
    mx::eval(block);
    int bad = 0;
    for (int r = 0; r < m; ++r) {
        auto one = f(mx::slice(x, {r, 0}, {r + 1, x.shape(1)}));
        auto row = mx::slice(block, {r, 0}, {r + 1, block.shape(1)});
        if (!mx::array_equal(mx::reshape(row, {-1}), mx::reshape(one, {-1})).template item<bool>()) ++bad;
    }
    return bad;
}

int main() {
#if __has_include("qmv_rows.hpp")
    // the policy itself (no GPU)
    check(mlx_qmv_row_limit(17, 's', 2048, 2048) == 33 && mlx_qmv_row_limit(17, 's', 2048, 8192) == 13, "limit g17");
    check(mlx_qmv_row_limit(15, 'd', 2048, 4096) == 18 && mlx_qmv_row_limit(13, 'g', 2048, 8192) == 6, "limit g13-15");
    for (int limit : {6, 10, 13, 33})
        for (int m = 1; m <= kQmvExactRows; ++m) {
            const auto b = qmv_row_blocks(m, limit);
            int at = 0;
            for (const auto& [s, n] : b) {
                check(s == at && n >= (m == 1 ? 1 : 2) && n < std::max(limit, 3), "blocks m=" + std::to_string(m));
                at += n;
            }
            check(at == m, "blocks cover m=" + std::to_string(m));
        }
#endif

    // qwen4_linear, the MLX quantized formats the Qwen4 MLX checkpoints use
    const int K = 2048;
    auto x = input(kRows, K, 0.031f);
    for (const auto& [mode, group] : std::vector<std::pair<std::string, int>>{{"mxfp4", 32}, {"affine", 64}}) {
        for (int n : {512, 4096, 8192}) {
            auto w = mx::astype(input(n, K, 0.007f + 0.001f * float(n % 7)), mx::bfloat16);
            auto q = mx::quantize(w, group, 4, mode);
            mx::eval(q);
            Qwen4Matrix mat{q[0], q[1], mode == "affine" ? std::optional<mx::array>(q[2]) : std::nullopt, group, 4, mode,
                            std::nullopt, std::nullopt};
            int bad_total = 0;
            for (int m : {2, 4, 7, 8, 12, 13, 15, 16, 24, 32}) {
                const int bad = rows_differing([&](const mx::array& in) {return qwen4_linear(mat, in);}, x, m);
                const int bad16 = rows_differing([&](const mx::array& in) {return qwen4_linear_bf16(mat, in);}, x, m);
                if (bad || bad16)
                    std::printf("  linear %s N=%d m=%d: %d / %d rows differ from their one-row call (bf16 out: %d)\n",
                                mode.c_str(), n, m, bad, m, bad16);
                bad_total += bad + bad16;
            }
            check(bad_total == 0, "linear " + mode + " N=" + std::to_string(n));
            Qwen4Matrix nax_mat = mat;
            if (qwen4_maybe_nax(nax_mat, true)) {
                int bad_nax = 0;
                for (int m : {2, 4, 7, 8, 12, 13, 15, 16, 24, 32}) {
                    bad_nax += rows_differing([&](const mx::array& in) {return qwen4_linear(nax_mat, in);}, x, m);
                    bad_nax += rows_differing([&](const mx::array& in) {return qwen4_linear_f16(nax_mat, in);}, x, m);
                    bad_nax += rows_differing([&](const mx::array& in) {return qwen4_linear_bf16(nax_mat, in);}, x, m);
                }
                check(bad_nax == 0, "linear_nax " + mode + " N=" + std::to_string(n));
            }
        }
    }

    // the router kernels, the HC down+inject / up+mix kernels and the fused expert kernels: f(r0, m) runs rows r0..r0+m
    const std::vector<int> widths{2, 3, 4, 7, 8, 9, 12, 15, 16, 17, 24, 32};
    auto ranged = [&](auto f, const std::string& what) {
        int bad_total = 0;
        for (int m : widths) {
            mx::array block = f(0, m);
            mx::eval(block);
            int bad = 0;
            for (int r = 0; r < m; ++r) {
                mx::array one = mx::reshape(f(r, 1), {-1});
                mx::array row = mx::reshape(mx::slice(block, {r, 0}, {r + 1, block.shape(1)}), {-1});
                if (!mx::array_equal(row, one).item<bool>()) ++bad;
            }
            if (bad) std::printf("  %s m=%d: %d / %d rows differ from their one-row call\n", what.c_str(), m, bad, m);
            bad_total += bad;
        }
        check(bad_total == 0, what);
    };
    auto rows_of = [](const mx::array& a, int r0, int m) {
        auto start = a.shape(), stop = a.shape();
        std::fill(start.begin(), start.end(), 0);
        start[0] = r0; stop[0] = r0 + m;
        return mx::slice(a, start, stop);
    };
    const int E = 32, topk = 8, O = 512;
    auto xf = input(kRows, K, 0.031f, false);
    for (const auto& fmt : std::vector<std::tuple<std::string, int, int>>{{"mxfp4", 32, 4}, {"affine", 64, 4}, {"affine", 64, 8}}) {
        const std::string mode = std::get<0>(fmt);
        const int group = std::get<1>(fmt), bits = std::get<2>(fmt);
        const std::string tag = mode + std::to_string(bits);
        auto qr = mx::quantize(mx::astype(input(E + 1, K, 0.017f), mx::bfloat16), group, bits, mode);
        mx::eval(qr);
        Qwen4Matrix rsh{qr[0], qr[1], mode == "affine" ? std::optional<mx::array>(qr[2]) : std::nullopt, group, bits, mode,
                        std::nullopt, std::nullopt};
        ranged([&](int r0, int m) {
            auto r = qwen4_router_topk_sh(rows_of(xf, r0, m), rsh, E, topk);
            return mx::concatenate({mx::astype(r[0], mx::float32), r[1], r[2]}, 1);
        }, "router_topk_sh " + tag);
        if (bits != 4) continue;

        // HC (hc 4 streams, hc_low 256) on [n, 4 * H] rows, H = 2048
        const int hc = 4, hcl = 256, H = 2048;
        auto xs = input(kRows, hc * H, 0.011f, false);
        auto qd = mx::quantize(mx::astype(input(hcl + hc, hc * H, 0.003f), mx::bfloat16), group, 4, mode);
        auto qu = mx::quantize(mx::astype(input(hc * H, hcl, 0.009f), mx::bfloat16), group, 4, mode);
        mx::eval(qd);
        mx::eval(qu);
        auto opt = [&](const std::vector<mx::array>& q) {return mode == "affine" ? std::optional<mx::array>(q[2]) : std::nullopt;};
        Qwen4Matrix di{qd[0], qd[1], opt(qd), group, 4, mode, std::nullopt, std::nullopt};
        Qwen4Matrix up{qu[0], qu[1], opt(qu), group, 4, mode, std::nullopt, std::nullopt};
        ranged([&](int r0, int m) {
            auto [low, inj] = qwen4_hc_down_inject(rows_of(xs, r0, m), di, hc, hcl, false);
            return mx::concatenate({low, inj}, 1);
        }, "hc_down_inject " + tag);
        auto lows = mx::abs(input(kRows, hcl, 0.019f, false));
        ranged([&](int r0, int m) {
            return qwen4_hc_up_mix(mx::reshape(rows_of(xs, r0, m), {m, hc, H}), rows_of(lows, r0, m), up);
        }, "hc_up_mix " + tag);

        auto bank = [&](int rows, int cols, float seed) {
            auto q = mx::quantize(mx::astype(mx::reshape(input(E * rows, cols, seed), {E, rows, cols}), mx::bfloat16), group, 4, mode);
            mx::eval(q);
            return Qwen4ExpertBank{q[0], q[1], opt(q), group, 4, mode, 0, 0, 0, rows, cols};
        };
        auto gb = bank(O, K, 0.013f), ub = bank(O, K, 0.029f), db = bank(K, O, 0.041f);
        std::vector<uint32_t> idv(size_t(kRows) * topk);
        std::vector<float> wv(idv.size());
        for (size_t i = 0; i < idv.size(); ++i) {idv[i] = uint32_t((i * 7 + i / topk * 3) % E); wv[i] = 0.05f + 0.01f * float(i % topk);}
        auto ids = mx::array(idv.data(), {kRows, topk}, mx::uint32);
        auto wts = mx::array(wv.data(), {kRows, topk}, mx::float32);
        auto sh = input(kRows, K, 0.023f, false);
        ranged([&](int r0, int m) {
            auto i = rows_of(ids, r0, m);
            return qwen4_moe_down_combine(qwen4_moe_gu(rows_of(xf, r0, m), i, gb, ub), i, rows_of(wts, r0, m), db, rows_of(sh, r0, m));
        }, "fused experts " + tag);
    }

    std::printf("QWEN4_ROWS %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
