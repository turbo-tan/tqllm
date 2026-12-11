// Qwen4 prefill sub-op micro timing (run by hand under the GPU lock): synthetic MXFP4 weights at the qwen4-35b shapes,
// one 4096-row chunk (TQLLM_TEST_M), prints the median ms of each GDN-layer and HC-sublayer op over TQLLM_TEST_REPS.
#include "gdn.hpp"
#include "nax_affine.hpp"
#include "qwen4_ops.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

static NaxAffine make_w(int rows, int cols, int align = 32) {
    auto w = mx::astype(mx::multiply(mx::random::normal({rows, cols}), mx::array(0.05f)), mx::bfloat16);
    auto q = mx::quantize(w, 32, 4, "mxfp4");
    mx::eval(q);
    auto nw = nax_mxfp4_from_quantized_padded(q[0], q[1], align);
    mx::eval(nw.words, nw.scales);
    return nw;
}

static double time_op(const char* name, int reps, const std::function<std::vector<mx::array>()>& f) {
    std::vector<double> ms;
    for (int r = 0; r < reps + 1; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        auto outs = f();
        mx::eval(outs);
        auto t1 = std::chrono::steady_clock::now();
        if (r) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("PFMICRO %-22s %8.3f ms (min %.3f max %.3f)\n", name, ms[ms.size() / 2], ms.front(), ms.back());
    return ms[ms.size() / 2];
}

int main() {
    const int m = std::getenv("TQLLM_TEST_M") ? std::atoi(std::getenv("TQLLM_TEST_M")) : 4096;
    const int reps = std::getenv("TQLLM_TEST_REPS") ? std::atoi(std::getenv("TQLLM_TEST_REPS")) : 9;
    const std::string only = std::getenv("TQLLM_TEST_ONLY") ? std::getenv("TQLLM_TEST_ONLY") : "gdn,hc";
    const int H = 2048, kh = 16, vh = 32, dk = 128, width = (2 * kh + vh) * dk, hc = 4, low = 256;
    mx::random::seed(7);
    auto x = mx::astype(mx::random::normal({m, H}), mx::float16);
    mx::eval(x);
    if (only.find("gdn") != std::string::npos) {
        auto qkvz = make_w(width + vh * dk, H), ab = make_w(2 * vh, H, 64), out_w = make_w(H, vh * dk);
        auto conv_w = mx::multiply(mx::random::normal({width, 4}), mx::array(0.3f));
        auto hist = mx::zeros({3, width}, mx::float32);
        auto dt_bias = mx::random::normal({vh}), a_neg = mx::negative(mx::abs(mx::random::normal({vh})));
        auto nw = mx::ones({128}, mx::float32);
        mx::eval(conv_w, hist, dt_bias, a_neg, nw);
        auto full16 = nax_affine_prefill(qkvz, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1);
        auto ab_raw = nax_affine_prefill(ab, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1);
        mx::eval(full16, ab_raw);
        auto a = mx::slice(ab_raw, {0, 0}, {m, vh}), b = mx::slice(ab_raw, {0, vh}, {m, 2 * vh});
        auto pk = gdn_pre_pack_with_history(hist, full16, width, conv_w, kh, 1.0f / std::sqrt(float(dk)), true, true);
        auto gates = gdn_gates_native(a, b, dt_bias, a_neg);
        mx::eval(pk.q, pk.k, pk.v, gates.first, gates.second);
        auto q = mx::reshape(pk.q, {1, m, kh, dk}), k = mx::reshape(pk.k, {1, m, kh, dk}), v = mx::reshape(pk.v, {1, m, vh, dk});
        auto decay = mx::reshape(gates.first, {1, m, vh}), beta = mx::reshape(gates.second, {1, m, vh});
        auto sc = gdn_scan8_staged_bf16(q, k, v, decay, beta, std::nullopt, 32, false);
        mx::eval(sc.output, sc.state);
        if (const char* d = std::getenv("TQLLM_TEST_DUMP")) {  // bitwise A/B of the scan: compare the two .npy files
            mx::save(std::string(d) + "_scan_out.npy", sc.output);
            mx::save(std::string(d) + "_scan_state.npy", sc.state);
        }
        auto post = gdn_post_pack(sc.output, full16, width, nw, 1e-6f, true, 2);
        mx::eval(post);
        double t = 0;
        t += time_op("gdn_qkvz_proj", reps, [&] { return std::vector<mx::array>{nax_affine_prefill(qkvz, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1)}; });
        t += time_op("gdn_ab_proj", reps, [&] { return std::vector<mx::array>{nax_affine_prefill(ab, x, 0, std::nullopt, 32, 64, 4, 1, 1, 1)}; });
        t += time_op("gdn_pre_pack", reps, [&] {
            auto p = gdn_pre_pack_with_history(hist, full16, width, conv_w, kh, 1.0f / std::sqrt(float(dk)), true, true);
            return std::vector<mx::array>{p.q, p.k, p.v, p.history};
        });
        t += time_op("gdn_gates", reps, [&] { auto g = gdn_gates_native(a, b, dt_bias, a_neg); return std::vector<mx::array>{g.first, g.second}; });
        t += time_op("gdn_scan_bf16", reps, [&] {
            auto s = gdn_scan8_staged_bf16(q, k, v, decay, beta, std::nullopt, 32, false);
            return std::vector<mx::array>{s.output, s.state};
        });
        t += time_op("gdn_post_pack", reps, [&] { return std::vector<mx::array>{gdn_post_pack(sc.output, full16, width, nw, 1e-6f, true, 2)}; });
        t += time_op("gdn_out_proj", reps, [&] {
            return std::vector<mx::array>{nax_affine_prefill(out_w, mx::reshape(post, {m, vh * dk}), 0, std::nullopt, 32, 64, 4, 1, 1, 1)};
        });
        std::printf("PFMICRO gdn_layer_sum %.3f ms\n", t);
    }
    if (only.find("hc") != std::string::npos) {
        auto di = make_w(low + hc, hc * H, 32), up = make_w(hc * H, low, 32);
        auto res = mx::astype(mx::random::normal({m, hc, H}), mx::bfloat16);
        auto bo = mx::astype(mx::random::normal({m, H}), mx::float16);
        auto inj = mx::random::normal({m, hc});
        auto g = mx::add(mx::array(1.0f), mx::multiply(mx::random::normal({hc, H}), mx::array(0.2f)));
        mx::eval(res, bo, inj, g);
        auto cn = qwen4_hc_combine_norm(res, bo, inj, g, 1e-6f, 1, true);
        mx::eval(cn.first, cn.second);
        auto flat = mx::reshape(cn.second, {m, hc * H});
        auto both = nax_affine_prefill(di, flat, 0, std::nullopt, 32, di.rows % 64 ? 32 : 64, 4, 1, 1, 1);
        mx::eval(both);
        auto li = qwen4_hc_down_silu_inject(both, hc, low, true);
        mx::eval(li.first, li.second);
        time_op("bw_astype_128MB", reps, [&] { return std::vector<mx::array>{mx::astype(res, mx::float16)}; });
        time_op("bw_add_192MB", reps, [&] { return std::vector<mx::array>{mx::add(res, res)}; });
        double t = 0;
        t += time_op("hc_combine_norm", reps, [&] { auto r = qwen4_hc_combine_norm(res, bo, inj, g, 1e-6f, 1, true); return std::vector<mx::array>{r.first, r.second}; });
        t += time_op("hc_down_proj", reps, [&] {
            return std::vector<mx::array>{nax_affine_prefill(di, flat, 0, std::nullopt, 32, di.rows % 64 ? 32 : 64, 4, 1, 1, 1)};
        });
        t += time_op("hc_silu_inject", reps, [&] { auto r = qwen4_hc_down_silu_inject(both, hc, low, true); return std::vector<mx::array>{r.first, r.second}; });
        t += time_op("hc_up_mix", reps, [&] { return std::vector<mx::array>{nax_affine_hc_up_mix_prefill(up, cn.second, li.first, hc, 1)}; });
        std::printf("PFMICRO hc_sublayer_sum %.3f ms (di rows %d)\n", t, di.rows);
        // lazy norm: combine writes residual + inverse RMS only; down / up_mix normalise on the fly
        auto cl = qwen4_hc_combine_norm(res, bo, inj, g, 1e-6f, 3, true);
        mx::eval(cl.first, cl.second);
        auto rflat = mx::reshape(cl.first, {m, hc * H});
        auto both_l = nax_affine_prefill(di, rflat, 0, std::nullopt, 32, di.rows % 64 ? 32 : 64, 4, 1, 1, 1, false, &cl.second, &g);
        auto li_l = qwen4_hc_down_silu_inject(both_l, hc, low, true);
        auto up_ref = nax_affine_hc_up_mix_prefill(up, cn.second, li.first, hc, 1);
        auto up_l = nax_affine_hc_up_mix_prefill(up, cl.first, li.first, hc, 1, false, &cl.second, &g);
        auto rel = [](const mx::array& a, const mx::array& b) {
            auto d = mx::max(mx::abs(mx::subtract(mx::astype(a, mx::float32), mx::astype(b, mx::float32))));
            auto r = mx::max(mx::abs(mx::astype(b, mx::float32)));
            mx::eval(d, r);
            return std::pair<float, float>{d.item<float>(), r.item<float>()};
        };
        auto [d1, r1] = rel(both_l, both);
        auto [d2, r2] = rel(up_l, up_ref);
        auto [d3, r3] = rel(cl.first, cn.first);
        std::printf("PFMICRO lazy check: resid maxdiff %.3g; down maxdiff %.4g of max %.4g; up_mix maxdiff %.4g of max %.4g\n", d3, d1, r1, d2, r2);
        double tl = 0;
        tl += time_op("lazy_combine", reps, [&] { auto r = qwen4_hc_combine_norm(res, bo, inj, g, 1e-6f, 3, true); return std::vector<mx::array>{r.first, r.second}; });
        tl += time_op("lazy_down_proj", reps, [&] {
            return std::vector<mx::array>{nax_affine_prefill(di, rflat, 0, std::nullopt, 32, di.rows % 64 ? 32 : 64, 4, 1, 1, 1, false, &cl.second, &g)};
        });
        tl += time_op("hc_silu_inject", reps, [&] { auto r = qwen4_hc_down_silu_inject(both, hc, low, true); return std::vector<mx::array>{r.first, r.second}; });
        tl += time_op("lazy_up_mix", reps, [&] { return std::vector<mx::array>{nax_affine_hc_up_mix_prefill(up, cl.first, li.first, hc, 1, false, &cl.second, &g)}; });
        std::printf("PFMICRO lazy_sublayer_sum %.3f ms\n", tl);
        // ep 3: silu split in the down epilogue, up-mix reads the low columns in place (bitwise equal to the 2-launch path)
        auto both3 = nax_affine_prefill(di, flat, 3, std::nullopt, 32, di.rows % 64 ? 32 : 64, 4, 1, 1, 1, false, nullptr, nullptr, {low, hc});
        auto up3 = nax_affine_hc_up_mix_prefill(up, cn.second, both3, hc, 1);
        auto inj3 = mx::astype(mx::slice(both3, {0, low}, {m, low + hc}), mx::float32);
        auto eq = [](const mx::array& a, const mx::array& b) { auto e = mx::array_equal(a, b); mx::eval(e); return e.item<bool>(); };
        std::printf("PFMICRO ep3 check: up_mix bitwise %d, inject bitwise %d\n", int(eq(up3, up_ref)), int(eq(inj3, li.second)));
        double t3 = 0;
        t3 += time_op("ep3_down_proj", reps, [&] {
            auto b = nax_affine_prefill(di, flat, 3, std::nullopt, 32, di.rows % 64 ? 32 : 64, 4, 1, 1, 1, false, nullptr, nullptr, {low, hc});
            return std::vector<mx::array>{b, mx::astype(mx::slice(b, {0, low}, {m, low + hc}), mx::float32)};
        });
        t3 += time_op("ep3_up_mix", reps, [&] { return std::vector<mx::array>{nax_affine_hc_up_mix_prefill(up, cn.second, both3, hc, 1)}; });
        std::printf("PFMICRO ep3 down+up %.3f ms (vs down+silu+up of the first block)\n", t3);
    }
    return 0;
}
