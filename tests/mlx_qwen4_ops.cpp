// Unit test for Qwen4 Metal/MLX primitives: hyper-connections, PLE gate + dilated conv, MoE top-k routing,
// and GDN head-order permutation against scalar references.
#include "dflash_mlx.hpp"
#include "qwen4_draft_plan.hpp"
#include "qwen4_ops.hpp"
#include "mlx_qwen4_helpers.hpp"
#include "qwen4_io_helpers.hpp"
#include "qwen4_metal_decode.hpp"
#include "qwen4_moe_kernels.hpp"
#include "qwen4_moe_prefill2.hpp"
#include "attention_exact.hpp"
#include "gdn.hpp"
#include "dequant.hpp"
#include "gguf.hpp"
#include "mlx_floatx.hpp"
#include <mlx/mlx.h>
#include <fcntl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <thread>
#include <tuple>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

namespace {

int failures = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

float max_diff(const mx::array& a, const std::vector<float>& ref) {
    auto f = mx::contiguous(mx::astype(a, mx::float32));
    mx::eval(f);
    const float* p = f.data<float>();
    float m = 0.f;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::abs(p[i] - ref[i]));
    return m;
}

void test_hc() {
    const int n = 3, c = 4, h = 64;
    std::vector<float> xv(n * c * h), gv(c * h), lv(n * c * h), bv(n * h), iv(n * c);
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.13f * float(i)) * 0.7f;
    for (size_t i = 0; i < gv.size(); ++i) gv[i] = 0.8f + 0.1f * std::cos(0.2f * float(i));
    for (size_t i = 0; i < lv.size(); ++i) lv[i] = std::cos(0.07f * float(i));
    for (size_t i = 0; i < bv.size(); ++i) bv[i] = std::sin(0.23f * float(i));
    for (size_t i = 0; i < iv.size(); ++i) iv[i] = 0.5f * float(i) - 2.0f;

    auto x = mx::array(xv.data(), {n, c, h}, mx::float32);
    auto g = mx::array(gv.data(), {c, h}, mx::float32);
    auto l = mx::array(lv.data(), {n, c, h}, mx::float32);
    auto b = mx::array(bv.data(), {n, h}, mx::float32);
    auto inj = mx::array(iv.data(), {n, c}, mx::float32);

    const float eps = 1e-6f;
    std::vector<float> ref_norm(xv.size());
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < c; ++s) {
            double ss = 0.0;
            for (int j = 0; j < h; ++j) {
                float v = xv[(t * c + s) * h + j];
                ss += double(v) * v;
            }
            float inv = 1.0f / std::sqrt(float(ss / h) + eps);
            for (int j = 0; j < h; ++j)
                ref_norm[(t * c + s) * h + j] = xv[(t * c + s) * h + j] * inv * gv[s * h + j];
        }
    }
    check(max_diff(qwen4_hc_norm(x, g, eps), ref_norm) < 1e-5f, "hc_norm");

    std::vector<float> ref_mix(n * h, 0.f);
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < h; ++j) {
            float sum = 0.f;
            for (int s = 0; s < c; ++s) {
                size_t at = size_t((t * c + s) * h + j);
                float sig = 1.f / (1.f + std::exp(-lv[at]));
                sum += xv[at] * sig;
            }
            ref_mix[t * h + j] = sum / c;
        }
    }
    check(max_diff(qwen4_hc_mix(x, l), ref_mix) < 1e-5f, "hc_mix");

    std::vector<float> ref_comb(xv.size());
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < c; ++s) {
            float sc = 2.f / (1.f + std::exp(-iv[t * c + s] / c));
            for (int j = 0; j < h; ++j)
                ref_comb[(t * c + s) * h + j] = xv[(t * c + s) * h + j] + bv[t * h + j] * sc;
        }
    }
    check(max_diff(qwen4_hc_combine(x, b, inj), ref_comb) < 1e-5f, "hc_combine");
}

void test_ple() {
    const int n = 2, c = 4, h = 64, taps = 4, dil = 3, hist = (taps - 1) * dil, w = c * h;
    std::vector<float> kv(n * c * h), qv(n * c * h), vv(n * h);
    for (size_t i = 0; i < kv.size(); ++i) {
        kv[i] = std::sin(0.11f * float(i));
        qv[i] = std::cos(0.17f * float(i));
    }
    for (size_t i = 0; i < vv.size(); ++i) vv[i] = 0.3f * float(i) - 1.f;

    std::vector<float> ref_g(n * c * h);
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < c; ++s) {
            float dot = 0.f;
            for (int j = 0; j < h; ++j) dot += kv[(t * c + s) * h + j] * qv[(t * c + s) * h + j];
            float score = dot / std::sqrt(float(h));
            float mag = std::sqrt(std::max(std::abs(score), 1e-6f));
            float sr = score > 0.f ? mag : (score < 0.f ? -mag : 0.f);
            float g = 1.f / (1.f + std::exp(-sr));
            for (int j = 0; j < h; ++j) ref_g[(t * c + s) * h + j] = vv[t * h + j] * g;
        }
    }
    auto out_g = qwen4_ple_gate_broadcast(mx::array(kv.data(), {n, c, h}, mx::float32),
                                          mx::array(qv.data(), {n, c, h}, mx::float32),
                                          mx::array(vv.data(), {n, h}, mx::float32));
    check(max_diff(out_g, ref_g) < 1e-5f, "ple_gate_broadcast");

    std::vector<float> pnv(n * w), hv(hist * w), cw(w * taps);
    for (size_t i = 0; i < pnv.size(); ++i) pnv[i] = std::sin(0.09f * float(i));
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = std::cos(0.05f * float(i));
    for (size_t i = 0; i < cw.size(); ++i) cw[i] = 0.25f * std::sin(0.03f * float(i));
    auto [cout, nh] = qwen4_ple_conv(mx::array(pnv.data(), {n, w}, mx::float32),
                                     mx::array(hv.data(), {hist, w}, mx::float32),
                                     mx::array(cw.data(), {w, taps}, mx::float32), taps, dil);
    std::vector<float> ref_conv(n * w);
    for (int t = 0; t < n; ++t) {
        for (int col = 0; col < w; ++col) {
            float sum = 0.f;
            for (int tap = 0; tap < taps; ++tap) {
                int pos = t + tap * dil;
                float val = pos < hist ? hv[pos * w + col] : pnv[(pos - hist) * w + col];
                sum += val * cw[col * taps + tap];
            }
            ref_conv[t * w + col] = sum / (1.f + std::exp(-sum));
        }
    }
    check(max_diff(cout, ref_conv) < 1e-5f, "ple_conv");
    check(nh.shape() == mx::Shape{hist, w}, "ple_conv next_hist shape");
}

void test_moe_topk() {
    const int n = 4, e = 256, k = 8;
    std::vector<float> lv(n * e);
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < e; ++j) lv[t * e + j] = std::sin(0.31f * float(t * 17 + j));
        // Force an exact tie on token 0 to verify lowest-index tie break.
        if (t == 0) { lv[5] = 3.0f; lv[19] = 3.0f; }
    }
    auto [ids, wts] = qwen4_moe_topk(mx::array(lv.data(), {n, e}, mx::float32), k);
    mx::eval(ids, wts);
    const uint32_t* ip = ids.data<uint32_t>();
    const float* wp = wts.data<float>();
    for (int t = 0; t < n; ++t) {
        float m = -1e30f;
        for (int j = 0; j < e; ++j) m = std::max(m, lv[t * e + j]);
        std::vector<float> p(e);
        float sum = 0.f;
        for (int j = 0; j < e; ++j) { p[j] = std::exp(lv[t * e + j] - m); sum += p[j]; }
        for (int j = 0; j < e; ++j) p[j] /= sum;
        std::vector<int> order(e);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return p[a] != p[b] ? p[a] > p[b] : a < b;
        });
        float sel = 0.f;
        for (int i = 0; i < k; ++i) sel += p[order[i]];
        float denom = std::max(sel, 6.103515625e-5f);
        for (int i = 0; i < k; ++i) {
            check(ip[t * k + i] == uint32_t(order[i]), "moe_topk id");
            check(std::abs(wp[t * k + i] - p[order[i]] / denom) < 1e-5f, "moe_topk weight");
        }
    }
}

void test_gdn_perm() {
    const int kh = 16, vh = 32;
    auto ord = qwen4_gdn_tiled_order(kh, vh);
    mx::eval(ord);
    const uint32_t* p = ord.data<uint32_t>();
    for (int j = 0; j < vh; ++j) {
        int key_head = j % kh;
        int rep = j / kh;
        check(p[j] == uint32_t(key_head * 2 + rep), "gdn_tiled_order");
    }
}

void test_fused_moe() {
    const int n = 2, E = 16, topk = 4, K = 2048, O = 512;
    std::vector<float> xv(n * K), shv(n * K), wtv(n * topk);
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.05f * float(i)) * 0.5f;
    for (size_t i = 0; i < shv.size(); ++i) shv[i] = std::cos(0.03f * float(i)) * 0.2f;
    for (int t = 0; t < n; ++t)
        for (int k = 0; k < topk; ++k) wtv[t * topk + k] = 1.0f / float(topk);
    uint32_t idv[n * topk] = {1, 4, 7, 11, 0, 5, 9, 15};

    auto x = mx::array(xv.data(), {n, K}, mx::float32);
    auto sh = mx::array(shv.data(), {n, K}, mx::float32);
    auto ids = mx::array(idv, {n, topk}, mx::uint32);
    auto wts = mx::array(wtv.data(), {n, topk}, mx::float32);

    auto make_bank = [&](int e, int rows, int cols, int group, const std::string& mode, float seed) -> Qwen4ExpertBank {
        std::vector<float> raw(size_t(e) * rows * cols);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = std::sin(seed * float((i % 997) + 1)) * 0.4f;
        auto bf = mx::astype(mx::array(raw.data(), {e, rows, cols}, mx::float32), mx::bfloat16);
        auto q = mx::quantize(bf, group, 4, mode);
        mx::eval(q);
        if (mode == "mxfp4")
            return Qwen4ExpertBank{q[0], q[1], std::nullopt, group, 4, mode, 0, 0, 0, rows, cols};
        return Qwen4ExpertBank{q[0], q[1], q[2], group, 4, mode, 0, 0, 0, rows, cols};
    };

    for (const auto& [mode, gs] : std::vector<std::pair<std::string, int>>{{"mxfp4", 32}, {"affine", 64}}) {
        auto gb = make_bank(E, O, K, gs, mode, 0.13f);
        auto ub = make_bank(E, O, K, gs, mode, 0.29f);
        auto db = make_bank(E, K, O, gs, mode, 0.41f);

        auto act = qwen4_moe_gu(x, ids, gb, ub);
        auto out = qwen4_moe_down_combine(act, ids, wts, db, sh);
        auto sw = mx::array(std::vector<float>{0.75f, 0.25f}.data(), {n, 1}, mx::float32);
        auto out_sw = qwen4_moe_down_combine(act, ids, wts, db, sh, sw);
        mx::eval(act, out, out_sw);

        auto xr = mx::reshape(mx::astype(x, mx::bfloat16), {n, 1, 1, K});
        auto ref_g = mx::squeeze(mx::gather_qmm(xr, gb.weight, *gb.scales, gb.biases, std::nullopt, ids, true, gs, 4, mode), 2);
        auto ref_u = mx::squeeze(mx::gather_qmm(xr, ub.weight, *ub.scales, ub.biases, std::nullopt, ids, true, gs, 4, mode), 2);
        auto ref_act = mx::multiply(mx::multiply(ref_g, mx::sigmoid(mx::astype(ref_g, mx::float32))), ref_u);
        auto ref_d = mx::squeeze(mx::gather_qmm(mx::expand_dims(mx::astype(ref_act, mx::bfloat16), 2), db.weight, *db.scales, db.biases, std::nullopt, ids, true, gs, 4, mode), 2);
        auto ref_routed = mx::sum(mx::multiply(mx::astype(ref_d, mx::float32), mx::reshape(wts, {n, topk, 1})), 1);
        auto ref_out = mx::add(ref_routed, sh);
        auto ref_sw = mx::add(ref_routed, mx::multiply(sh, sw));
        auto diff = mx::max(mx::abs(mx::subtract(out, mx::astype(ref_out, mx::float32))));
        auto diff_sw = mx::max(mx::abs(mx::subtract(out_sw, mx::astype(ref_sw, mx::float32))));
        mx::eval(diff, diff_sw);
        check(diff.item<float>() < 0.08f, mode == "mxfp4" ? "fused_moe_mxfp4" : "fused_moe_affine");
        check(diff_sw.item<float>() < 0.08f, mode == "mxfp4" ? "fused_moe_mxfp4_sw" : "fused_moe_affine_sw");
    }

    // Synthetic Q8_0 3D expert bank test against dequantize_host
    const int kq_e = 4, kq_o = 64, kq_k = 512, be = 32, bb = 34;
    auto make_q8 = [&](int rows, int cols, uint8_t d0, int bias) -> Qwen4ExpertBank {
        std::vector<uint8_t> raw(size_t(kq_e) * rows * (cols / be) * bb, 0);
        for (int e = 0; e < kq_e; ++e) {
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < cols / be; ++b) {
                    uint8_t* p = raw.data() + ((size_t(e) * rows + r) * (cols / be) + b) * bb;
                    p[0] = d0; p[1] = 0x38;  // FP16 ~0.5
                    for (int j = 0; j < be; ++j) p[2 + j] = uint8_t(int8_t(((e + r + b + j + bias) % 15) - 7));
                }
            }
        }
        auto arr = mx::array(raw.data(), {kq_e, rows, cols / be, bb}, mx::uint8);
        mx::eval(arr);
        return Qwen4ExpertBank{arr, std::nullopt, std::nullopt, 0, 0, "", tqllm::GGML_Q8_0, be, bb, rows, cols};
    };
    auto kqg = make_q8(kq_o, kq_k, 0x00, 1);
    auto kqu = make_q8(kq_o, kq_k, 0x00, 3);
    auto kqd = make_q8(kq_k, kq_o, 0x00, 5);
    uint32_t kq_idv[4] = {0, 2, 1, 3};
    float kq_wtv[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    auto kx = mx::slice(x, {0, 0}, {1, kq_k});
    auto ksh = mx::slice(sh, {0, 0}, {1, kq_k});
    auto kids = mx::array(kq_idv, {1, 4}, mx::uint32);
    auto kwts = mx::array(kq_wtv, {1, 4}, mx::float32);
    auto kact = qwen4_moe_gu_kq(kx, kids, kqg, kqu);
    auto kout = qwen4_moe_down_combine_kq(kact, kids, kwts, kqd, ksh);
    mx::eval(kout);

    auto deq_exp = [&](const Qwen4ExpertBank& bank, int e) {
        auto sl = mx::slice(bank.weight, {e, 0, 0, 0}, {e + 1, bank.rows, bank.cols / be, bb});
        mx::eval(sl);
        std::vector<float> f(size_t(bank.rows) * bank.cols);
        tqllm::dequantize_host(tqllm::GGML_Q8_0, sl.data<uint8_t>(), f.data(), int64_t(f.size()));
        return f;
    };
    std::vector<float> ref_kq(kq_k);
    for (int j = 0; j < kq_k; ++j) ref_kq[j] = shv[j];
    for (int slot = 0; slot < 4; ++slot) {
        int e = int(kq_idv[slot]);
        auto fg = deq_exp(kqg, e), fu = deq_exp(kqu, e), fd = deq_exp(kqd, e);
        std::vector<float> a(kq_o);
        for (int r = 0; r < kq_o; ++r) {
            float gv = 0.f, uv = 0.f;
            for (int c = 0; c < kq_k; ++c) { gv += fg[r * kq_k + c] * xv[c]; uv += fu[r * kq_k + c] * xv[c]; }
            a[r] = (gv / (1.f + std::exp(-gv))) * uv;
        }
        for (int r = 0; r < kq_k; ++r) {
            float dv = 0.f;
            for (int c = 0; c < kq_o; ++c) dv += fd[r * kq_o + c] * a[c];
            ref_kq[r] += kq_wtv[slot] * dv;
        }
    }
    check(max_diff(kout, ref_kq) < 1e-3f, "fused_moe_q8_0_kq");
}

void test_nax_mxfp4() {
    if (!m5_matrix_unit()) return;
    const int n = 128, k = 256;
    std::vector<float> wv(size_t(n) * k), uv(size_t(n) * k);
    for (size_t i = 0; i < wv.size(); ++i) {
        wv[i] = std::sin(0.07f * float(i)) * 0.5f;
        uv[i] = std::cos(0.05f * float(i)) * 0.5f;
    }
    auto qg = mx::quantize(mx::array(wv.data(), {n, k}, mx::float16), 32, 4, "mxfp4");
    auto qu = mx::quantize(mx::array(uv.data(), {n, k}, mx::float16), 32, 4, "mxfp4");
    auto wg = qg[0], sg = qg[1];
    auto wu = qu[0], su = qu[1];
    auto nw = nax_mxfp4_from_quantized(wg, sg);
    auto nwu = nax_mxfp4_from_quantized(wu, su);

    auto deq_ref = mx::astype(mx::dequantize(wg, sg, std::nullopt, 32, 4, "mxfp4"), mx::float16);
    auto deq_nax = nax_affine_dequant(nw);
    auto deq_err = mx::max(mx::abs(mx::subtract(mx::astype(deq_nax, mx::float32), mx::astype(deq_ref, mx::float32))));
    mx::eval(deq_err);
    check(deq_err.item<float>() < 1e-4f, "nax_mxfp4_dequant");

    for (int m : {1, 20, 96}) {
        std::vector<float> xv(size_t(m) * k);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.11f * float(i)) * 0.3f;
        auto x = mx::array(xv.data(), {m, k}, mx::float16);
        auto ref = mx::astype(mx::quantized_matmul(x, wg, sg, std::nullopt, true, 32, 4, "mxfp4"), mx::float32);
        mx::array got = m <= 32 ? nax_affine_matmul(nw, x, false, m > 16)
                                : mx::astype(nax_affine_prefill(nw, x, 0, std::nullopt, 32, 64, 4, 0, 1, 1), mx::float32);
        auto err = mx::max(mx::abs(mx::subtract(got, ref)));
        mx::eval(err);
        check(err.item<float>() < 0.05f, m == 1 ? "nax_mxfp4_m1" : (m == 20 ? "nax_mxfp4_m20" : "nax_mxfp4_m96"));
    }

    std::vector<float> x4v(4 * k);
    for (size_t i = 0; i < x4v.size(); ++i) x4v[i] = std::sin(0.09f * float(i)) * 0.3f;
    auto x4 = mx::array(x4v.data(), {4, k}, mx::float16);
    auto to_bf = [](const mx::array& a) { return mx::astype(mx::astype(a, mx::bfloat16), mx::float32); };
    auto rg = to_bf(mx::quantized_matmul(x4, wg, sg, std::nullopt, true, 32, 4, "mxfp4"));
    auto ru = to_bf(mx::quantized_matmul(x4, wu, su, std::nullopt, true, 32, 4, "mxfp4"));
    auto rsw = to_bf(mx::multiply(to_bf(mx::divide(rg, mx::add(mx::array(1.0f), mx::exp(mx::negative(rg))))), ru));
    auto gsw = mx::astype(nax_affine_swiglu(nw, nwu, x4), mx::float32);
    auto sw_err = mx::max(mx::abs(mx::subtract(gsw, rsw)));
    auto sw_max = mx::max(mx::abs(rsw));
    mx::eval(sw_err, sw_max);
    const float serr = sw_err.item<float>(), smax = sw_max.item<float>();
    if (serr > 0.02f * smax + 0.05f)
        std::fprintf(stderr, "nax_mxfp4_swiglu max_err=%.6f ref_max=%.6f\n", serr, smax);
    check(serr <= 0.02f * smax + 0.05f, "nax_mxfp4_swiglu");

    mx::eval(x4);
    mx::synchronize();
    std::string thread_err;
    std::thread worker([&] {
        try {
            auto y1 = nax_affine_matmul(nw, x4, false, false);
            auto y2 = nax_affine_swiglu(nw, nwu, x4);
            mx::eval(y1, y2);
        } catch (const std::exception& e) {
            thread_err = e.what();
        }
    });
    worker.join();
    if (!thread_err.empty()) std::fprintf(stderr, "nax_mxfp4_cross_thread error: %s\n", thread_err.c_str());
    check(thread_err.empty(), "nax_mxfp4_cross_thread");
}

void test_gdn_sigmoid_gate() {
    auto bf = [](const mx::array& a) { return mx::astype(mx::astype(a, mx::bfloat16), mx::float32); };
    const int m = 2, kh = 1, vh = 32, d = 128, w = 2 * kh * d + vh * d;
    std::vector<float> yv(size_t(m) * vh * d), zv(size_t(m) * vh * d), nw(d);
    for (size_t i = 0; i < yv.size(); ++i) {
        yv[i] = std::sin(0.13f * float(i)) * 0.4f;
        zv[i] = -1.5f + 0.01f * float(i % 256);
    }
    for (int i = 0; i < d; ++i) nw[size_t(i)] = 0.8f + 0.3f * std::cos(0.07f * float(i));
    auto y = mx::array(yv.data(), {1, m, vh, d}, mx::float32);
    auto z = mx::array(zv.data(), {1, m, vh, d}, mx::float32);
    auto nw_arr = mx::array(nw.data(), {d}, mx::float32);

    auto post_sig = gdn_post_fused(y, z, nw_arr, 1e-6f, true);
    auto ref_sig = bf(mx::multiply(mx::fast::rms_norm(bf(y), nw_arr, 1e-6f), mx::sigmoid(z)));
    auto post_silu = gdn_post_fused(y, z, nw_arr, 1e-6f, false);
    auto err_sig = mx::max(mx::abs(mx::subtract(post_sig, ref_sig)));
    auto diff_silu = mx::max(mx::abs(mx::subtract(post_sig, post_silu)));
    mx::eval(err_sig, diff_silu);
    check(err_sig.item<float>() < 1e-2f, "gdn_post_fused_sigmoid_gate");
    check(diff_silu.item<float>() > 0.1f, "gdn_post_fused_differs_from_silu");

    std::vector<float> qkv(size_t(m + 3) * w), wt(size_t(w) * 4), abv(size_t(m) * vh);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = std::sin(0.05f * float(i)) * 0.3f;
    for (size_t i = 0; i < wt.size(); ++i) wt[i] = std::cos(0.03f * float(i)) * 0.25f;
    for (size_t i = 0; i < abv.size(); ++i) abv[i] = 0.2f * std::sin(float(i));
    auto joined = mx::array(qkv.data(), {m + 3, w}, mx::float32);
    auto weights = mx::array(wt.data(), {w, 4}, mx::float32);
    auto alpha = mx::array(abv.data(), {m, vh}, mx::float32);
    auto beta = mx::array(abv.data(), {m, vh}, mx::float32);
    auto bias = mx::zeros({vh}, mx::float32);
    auto rate = mx::full({vh}, -0.2f, mx::float32);
    auto z2 = mx::reshape(z, {m, vh * d});
    auto step_sig = gdn_step_fused(joined, weights, alpha, beta, bias, rate, z2, nw_arr, 1e-6f, 1.0f / std::sqrt(float(d)),
                                   std::nullopt, kh, vh, true);
    auto step_silu = gdn_step_fused(joined, weights, alpha, beta, bias, rate, z2, nw_arr, 1e-6f, 1.0f / std::sqrt(float(d)),
                                    std::nullopt, kh, vh, false);
    auto z_ratio = mx::abs(mx::max(mx::abs(mx::subtract(mx::astype(step_sig.out, mx::float32),
                                                        mx::astype(step_silu.out, mx::float32)))));
    auto sdiff = mx::max(mx::abs(mx::subtract(step_sig.state, step_silu.state)));
    mx::eval(z_ratio, sdiff);
    check(sdiff.item<float>() < 1e-6f, "gdn_step_fused_sigmoid_same_state");
    check(z_ratio.item<float>() > 0.01f, "gdn_step_fused_sigmoid_differs_from_silu");
}

void test_exact_attn_gqa8() {
    if (!matrix_unit_available()) return;
    const int heads = 16, kvh = 2, n = 4, cap = 256, len = 200, dim = 256;
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<float> qv(size_t(heads) * n * dim), kv(size_t(kvh) * cap * dim), vv(size_t(kvh) * cap * dim);
    for (size_t i = 0; i < qv.size(); ++i) qv[i] = std::sin(0.03f * float(i)) * 0.4f;
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = std::cos(0.05f * float(i)) * 0.4f;
    for (size_t i = 0; i < vv.size(); ++i) vv[i] = std::sin(0.07f * float(i)) * 0.4f;
    auto to_bf = [](const mx::array& a) { return mx::astype(mx::astype(a, mx::bfloat16), mx::float32); };
    auto q = to_bf(mx::reshape(mx::array(qv.data(), {1, heads, n, dim}, mx::float32), {1, heads, n, dim}));
    auto k = mx::astype(mx::array(kv.data(), {1, kvh, cap, dim}, mx::float32), mx::bfloat16);
    auto v = mx::astype(mx::array(vv.data(), {1, kvh, cap, dim}, mx::float32), mx::bfloat16);
    auto got = decode_attention_exact(q, k, v, scale, len);

    auto k_used = mx::astype(mx::slice(k, {0, 0, 0, 0}, {1, kvh, len, dim}), mx::float32);
    auto v_used = mx::astype(mx::slice(v, {0, 0, 0, 0}, {1, kvh, len, dim}), mx::float32);
    auto q_gqa = mx::reshape(q, {kvh, heads / kvh, n, dim});
    auto k_exp = mx::expand_dims(mx::squeeze(k_used, 0), 1);  // [kvh, 1, len, dim]
    auto v_exp = mx::expand_dims(mx::squeeze(v_used, 0), 1);  // [kvh, 1, len, dim]
    auto kt = mx::transpose(k_exp, {0, 1, 3, 2});
    auto scores = mx::multiply(mx::matmul(q_gqa, kt), mx::array(scale));
    const int p0 = len - n;
    auto causal = mx::less_equal(mx::reshape(mx::arange(len, mx::int32), {1, 1, 1, len}),
                                 mx::reshape(mx::add(mx::arange(n, mx::int32), mx::array(p0, mx::int32)), {1, 1, n, 1}));
    scores = mx::where(causal, scores, mx::array(-1e9f));
    auto probs = mx::softmax(scores, -1);
    auto ref = mx::reshape(mx::matmul(probs, v_exp), {1, heads, n, dim});
    auto err = mx::max(mx::abs(mx::subtract(got, ref)));
    mx::eval(err);
    check(err.item<float>() < 2e-2f, "exact_attn_gqa8");
}

void test_fused_hc() {
    for (int hc_low : {32, 256}) {
        const int n = 2, hc = 4, H = 2048, K = hc * H;
        std::vector<float> xv(size_t(n) * K), dv(size_t(hc_low + hc) * K), uv(size_t(K) * hc_low);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.03f * float(i)) * 0.4f;
        for (size_t i = 0; i < dv.size(); ++i) dv[i] = std::cos(0.05f * float(i)) * 0.3f;
        for (size_t i = 0; i < uv.size(); ++i) uv[i] = std::sin(0.07f * float(i)) * 0.3f;
        auto x3 = mx::array(xv.data(), {n, hc, H}, mx::float32);
        auto xf = mx::reshape(x3, {n, K});

        for (const char* mode : {"mxfp4", "affine"}) {
            const int g = 32;
            auto qd = mx::quantize(mx::array(dv.data(), {hc_low + hc, K}, mx::bfloat16), g, 4, mode);
            auto qu = mx::quantize(mx::array(uv.data(), {K, hc_low}, mx::bfloat16), g, 4, mode);
            Qwen4Matrix di{qd[0], qd[1], qd.size() > 2 ? std::optional<mx::array>(qd[2]) : std::nullopt, g, 4, mode, std::nullopt};
            Qwen4Matrix up{qu[0], qu[1], qu.size() > 2 ? std::optional<mx::array>(qu[2]) : std::nullopt, g, 4, mode, std::nullopt};

            auto [low, inj] = qwen4_hc_down_inject(xf, di, hc, hc_low);
            auto got = qwen4_hc_up_mix(x3, low, up);

            auto both_ref = qwen4_linear(di, xf);
            auto low_raw = mx::divide(mx::slice(both_ref, {0, 0}, {n, hc_low}), mx::array(float(hc)));
            auto low_ref = mx::multiply(low_raw, mx::sigmoid(low_raw));
            auto inj_ref = mx::slice(both_ref, {0, hc_low}, {n, hc_low + hc});
            auto logits_ref = mx::reshape(qwen4_linear(up, low_ref), {n, hc, H});
            auto ref = qwen4_hc_mix(x3, logits_ref);

            auto e1 = mx::max(mx::abs(mx::subtract(inj, inj_ref)));
            auto e2 = mx::max(mx::abs(mx::subtract(got, ref)));
            mx::eval(e1, e2);
            check(e1.item<float>() < 2e-2f, mode);
            check(e2.item<float>() < 2e-2f, mode);
            if (m5_matrix_unit()) {
                Qwen4Matrix up_nax = up;
                if (qwen4_maybe_nax(up_nax, false)) {
                    auto ngot = nax_affine_hc_up_mix(*up_nax.nax, x3, low);
                    auto e3 = mx::max(mx::abs(mx::subtract(ngot, ref)));
                    auto [nd32, nd16] = nax_affine_hc_up_mix_dual(*up_nax.nax, x3, low);
                    auto ed32 = mx::max(mx::abs(mx::subtract(nd32, ref)));
                    auto ed16 = mx::max(mx::abs(mx::subtract(mx::astype(nd16, mx::float32), ref)));
                    mx::eval(e3, ed32, ed16);
                    check(e3.item<float>() < 5e-2f, "hc_up_mix_nax");
                    check(ed32.item<float>() < 5e-2f, "hc_up_mix_dual32");
                    check(ed16.item<float>() < 5e-2f, "hc_up_mix_dual16");
                }
            }
        }
    }
}

void test_combine_norm_and_router() {
    const int n = 2, hc = 4, H = 2048, E = 256, topk = 8;
    std::vector<float> rv(size_t(n) * hc * H), bv(size_t(n) * H), iv(size_t(n) * hc), gv(size_t(hc) * H);
    for (size_t i = 0; i < rv.size(); ++i) rv[i] = std::sin(0.02f * float(i)) * 0.5f;
    for (size_t i = 0; i < bv.size(); ++i) bv[i] = std::cos(0.03f * float(i)) * 0.3f;
    for (size_t i = 0; i < iv.size(); ++i) iv[i] = std::sin(0.11f * float(i));
    for (size_t i = 0; i < gv.size(); ++i) gv[i] = 1.0f + 0.1f * std::cos(0.07f * float(i));
    auto r = mx::array(rv.data(), {n, hc, H}, mx::float32);
    auto b = mx::array(bv.data(), {n, H}, mx::float32);
    auto inj = mx::array(iv.data(), {n, hc}, mx::float32);
    auto g = mx::array(gv.data(), {hc, H}, mx::float32);
    auto [yr, yn] = qwen4_hc_combine_norm(r, b, inj, g, 1e-6f);
    auto ref_r = qwen4_hc_combine(r, b, inj);
    auto ref_n = qwen4_hc_norm(ref_r, g, 1e-6f);
    auto er = mx::max(mx::abs(mx::subtract(yr, ref_r)));
    auto en = mx::max(mx::abs(mx::subtract(yn, ref_n)));
    mx::eval(er, en);
    check(er.item<float>() < 1e-5f, "hc_combine_norm_r");
    check(en.item<float>() < 1e-5f, "hc_combine_norm_n");

    std::vector<float> xv(size_t(n) * H), wv(size_t(E + 1) * H);
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.05f * float(i)) * 0.4f;
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::cos(0.017f * float(i)) * 0.2f;
    auto x = mx::astype(mx::astype(mx::array(xv.data(), {n, H}, mx::float32), mx::bfloat16), mx::float32);
    auto w_bf = mx::astype(mx::array(wv.data(), {E + 1, H}, mx::float32), mx::bfloat16);
    auto qr = mx::quantize(w_bf, 32, 4, "mxfp4");
    mx::eval(x);
    mx::eval(qr);
    Qwen4Matrix rsh{qr[0], qr[1], std::nullopt, 32, 4, "mxfp4", std::nullopt};
    auto [ids, wts, sw] = qwen4_router_topk_sh(x, rsh, E, topk);
    auto rsh_qmm = qwen4_linear(rsh, x);
    auto [ids2, wts2, sw2] = qwen4_moe_topk_sh(rsh_qmm, E, topk);
    auto [ref_ids2, ref_wts2] = qwen4_moe_topk(mx::slice(rsh_qmm, {0, 0}, {n, E}), topk);
    auto ref_sw2 = mx::sigmoid(mx::slice(rsh_qmm, {0, E}, {n, E + 1}));
    auto w_f32 = mx::astype(mx::dequantize(qr[0], qr[1], std::nullopt, 32, 4, "mxfp4"), mx::float32);
    auto both = mx::matmul(x, mx::transpose(w_f32));
    auto [ref_ids, ref_wts] = qwen4_moe_topk(mx::slice(both, {0, 0}, {n, E}), topk);
    auto ref_sw = mx::sigmoid(mx::slice(both, {0, E}, {n, E + 1}));
    auto id_err = mx::sum(mx::not_equal(ids, ref_ids));
    auto w_err = mx::max(mx::abs(mx::subtract(wts, ref_wts)));
    auto sw_err = mx::max(mx::abs(mx::subtract(sw, ref_sw)));
    auto id2_err = mx::sum(mx::not_equal(ids2, ref_ids2));
    auto w2_err = mx::max(mx::abs(mx::subtract(wts2, ref_wts2)));
    auto sw2_err = mx::max(mx::abs(mx::subtract(sw2, ref_sw2)));
    mx::eval(id_err, w_err, sw_err, id2_err, w2_err, sw2_err);
    check(id_err.item<uint32_t>() == 0, "router_topk_sh_ids");
    check(w_err.item<float>() < 1e-3f, "router_topk_sh_wts");
    check(sw_err.item<float>() < 1e-3f, "router_topk_sh_sw");
    check(id2_err.item<uint32_t>() == 0, "moe_topk_sh_ids");

    {  // 8-bit affine router (MLX "mlp.gate"): top-k weights vs dequantized reference (ids skipped: near ties),
       // n == 1 bit-identical to row 0 of n == 2
        auto q8 = mx::quantize(w_bf, 64, 8, "affine");
        mx::eval(q8);
        Qwen4Matrix r8{q8[0], q8[1], q8[2], 64, 8, "affine", std::nullopt};
        auto w8 = mx::astype(mx::dequantize(q8[0], q8[1], q8[2], 64, 8, "affine"), mx::float32);
        auto both8 = mx::matmul(x, mx::transpose(w8));
        auto [rid8_unused, rwt8] = qwen4_moe_topk(mx::slice(both8, {0, 0}, {n, E}), topk);
        auto rsw8 = mx::sigmoid(mx::slice(both8, {0, E}, {n, E + 1}));
        auto [i2, w2, s2] = qwen4_router_topk_sh(x, r8, E, topk);
        auto [i1, w1, s1] = qwen4_router_topk_sh(mx::slice(x, {0, 0}, {1, H}), r8, E, topk);
        auto e_w = mx::max(mx::abs(mx::subtract(w2, rwt8)));
        auto e_sw = mx::max(mx::abs(mx::subtract(s2, rsw8)));
        auto e1_ids = mx::sum(mx::not_equal(i1, mx::slice(i2, {0, 0}, {1, topk})));
        auto e1_w = mx::max(mx::abs(mx::subtract(w1, mx::slice(w2, {0, 0}, {1, topk}))));
        auto e1_sw = mx::max(mx::abs(mx::subtract(s1, mx::slice(s2, {0, 0}, {1, 1}))));
        mx::eval(e_w, e_sw, e1_ids, e1_w, e1_sw);
        check(e_w.item<float>() < 1e-3f, "router_topk_sh_q8_wts");
        check(e_sw.item<float>() < 1e-3f, "router_topk_sh_q8_sw");
        check(e1_ids.item<uint32_t>() == 0 && e1_w.item<float>() == 0.0f && e1_sw.item<float>() == 0.0f,
              "router_topk_sh_q8_n1_eq_n2");
    }

    // Test fused qwen4_attn_prep + qwen4_attn_gate vs MLX reference & m=1 == m=9 parity
    for (unsigned seed : {0u, 58u, 668u}) {
        mx::random::seed(seed);
        const int m = 9, ah = 16, akvh = 4, ahd = 256, arot = 64, qdim = ah * 2 * ahd, kdim = akvh * ahd;
        auto bf = [](const mx::array& a) { return mx::astype(mx::astype(a, mx::bfloat16), mx::float32); };
        auto all = mx::random::normal({m, qdim + 2 * kdim}, mx::float32);
        auto qnw = mx::add(mx::ones({ahd}, mx::float32), mx::multiply(mx::random::normal({ahd}, mx::float32), mx::array(0.1f)));
        auto knw = mx::add(mx::ones({ahd}, mx::float32), mx::multiply(mx::random::normal({ahd}, mx::float32), mx::array(0.1f)));
        auto depth = mx::array({0, 1, 1, 2, 2, 2, 3, 3, 4}, {m}, mx::int32);
        mx::eval({all, qnw, knw, depth});
        const int off = 42;
        auto pos_arr = mx::add(depth, mx::array(off, mx::int32));
        auto [q_f, k_f, v_f] = qwen4_attn_prep(all, qnw, knw, pos_arr, true, ah, akvh, ahd, arot, 10000000.0f, 1e-6f);

        auto qg = mx::reshape(mx::slice(all, {0, 0}, {m, qdim}), {m, ah, 2 * ahd});
        auto qr_ref = mx::transpose(mx::reshape(bf(mx::fast::rms_norm(mx::slice(qg, {0,0,0}, {m,ah,ahd}), qnw, 1e-6f)), {1, m, ah, ahd}), {0, 2, 1, 3});
        auto kr_ref = mx::transpose(mx::reshape(bf(mx::fast::rms_norm(mx::reshape(mx::slice(all, {0, qdim}, {m, qdim + kdim}), {1, m, akvh, ahd}), knw, 1e-6f)), {1, m, akvh, ahd}), {0, 2, 1, 3});
        qr_ref = bf(mx::transpose(mx::fast::rope(mx::transpose(qr_ref, {2,1,0,3}), arot, false, 10000000.0f, 1.0f, pos_arr), {2,1,0,3}));
        // RMS reduction order can round a key differently before RoPE mixes the pair.
        // Check both stages with identical inputs, including the cancellation case at seed 668.
        auto zero = mx::zeros({m}, mx::int32);
        auto k_norm = qwen4_attn_prep(all, qnw, knw, zero, true, ah, akvh, ahd, arot, 10000000.0f, 1e-6f)[1];
        auto norm_ref = kr_ref;
        kr_ref = mx::astype(k_norm, mx::float32);
        kr_ref = mx::astype(bf(mx::transpose(mx::fast::rope(mx::transpose(kr_ref, {2,1,0,3}), arot, false, 10000000.0f, 1.0f, pos_arr), {2,1,0,3})), mx::bfloat16);
        auto vr_ref = mx::astype(bf(mx::transpose(mx::reshape(mx::slice(all, {0, qdim + kdim}, {m, qdim + 2 * kdim}), {1, m, akvh, ahd}), {0, 2, 1, 3})), mx::bfloat16);
        auto eq = mx::max(mx::abs(mx::subtract(q_f, qr_ref)));
        auto ek = mx::max(mx::abs(mx::subtract(mx::astype(k_f, mx::float32), mx::astype(kr_ref, mx::float32))));
        auto ev = mx::max(mx::abs(mx::subtract(mx::astype(v_f, mx::float32), mx::astype(vr_ref, mx::float32))));
        auto aout = mx::random::normal({1, ah, m, ahd}, mx::float32);
        auto g_f = qwen4_attn_gate(aout, all, ah, ahd, false);
        auto g_ref = mx::reshape(bf(mx::multiply(mx::reshape(mx::transpose(aout, {0, 2, 1, 3}), {m, ah, ahd}), mx::sigmoid(mx::slice(qg, {0,0,ahd}, {m,ah,2*ahd})))), {m, ah * ahd});
        auto eg = mx::max(mx::abs(mx::subtract(g_f, g_ref)));
        // m=1 vs m=9 exact parity
        auto [q1, k1, v1] = qwen4_attn_prep(mx::slice(all, {0,0}, {1, qdim + 2 * kdim}), qnw, knw, mx::array(&off, {1}, mx::int32), false, ah, akvh, ahd, arot, 10000000.0f, 1e-6f);
        auto ep1 = mx::max(mx::abs(mx::subtract(q1, mx::slice(q_f, {0,0,0,0}, {1,ah,1,ahd}))));
        mx::eval({eq, ek, ev, eg, ep1});
        auto bf_steps = [](const mx::array& got, const mx::array& reference) {
            auto ref = mx::astype(reference, mx::float32);
            auto exp = mx::floor(mx::log2(mx::maximum(mx::abs(ref), mx::array(1.0f))));
            auto step = mx::power(mx::array(2.0f), mx::subtract(exp, mx::array(7.0f)));
            return mx::max(mx::divide(mx::abs(mx::subtract(mx::astype(got, mx::float32), ref)), step)).item<float>();
        };
        const float qsteps = bf_steps(q_f, qr_ref), ksteps = bf_steps(k_norm, norm_ref);
        std::fprintf(stderr, "ATTN seed=%u Q=%g (%g steps) K rope=%g K norm=%g steps gate=%g\n",
                     seed, eq.item<float>(), qsteps, ek.item<float>(), ksteps, eg.item<float>());
        check(qsteps <= 1.0f, "attn_prep_q");
        check(ksteps <= 1.0f, "attn_prep_k_norm");
        check(ek.item<float>() < 1e-2f, "attn_prep_k");
        for (int t = 0; t < m; ++t) {
            auto single = t == 0 ? k1 : qwen4_attn_prep(mx::slice(all, {t, 0}, {t + 1, qdim + 2 * kdim}),
                qnw, knw, mx::slice(pos_arr, {t}, {t + 1}), false, ah, akvh, ahd, arot, 10000000.0f, 1e-6f)[1];
            check(mx::array_equal(single, mx::slice(k_f, {0, 0, t, 0}, {1, akvh, t + 1, ahd})).item<bool>(),
                  "attn_prep_k_m1_m9_exact");
        }
        check(ev.item<float>() == 0.0f, "attn_prep_v");
        check(eg.item<float>() < 2e-2f, "attn_gate");
        check(ep1.item<float>() == 0.0f, "attn_prep_m1_m9_exact");
    }
    check(w2_err.item<float>() < 1e-3f, "moe_topk_sh_wts");
    check(sw2_err.item<float>() < 1e-3f, "moe_topk_sh_sw");

    // Verify M5 NAX expert banks (decode n<=8 + grouped prefill n>8) for mxfp4 and affine
    if (m5_matrix_unit()) {
        const int En = 16, On = 512, Kn = 2048, topk_n = 8;
        auto make_bank = [&](int e, int rows, int cols, int group, const std::string& mode, float seed) -> Qwen4ExpertBank {
            std::vector<float> raw(size_t(e) * rows * cols);
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = std::sin(seed * float((i % 997) + 1)) * 0.35f;
            auto bf = mx::astype(mx::array(raw.data(), {e, rows, cols}, mx::float32), mx::bfloat16);
            auto q = mx::quantize(bf, group, 4, mode);
            mx::eval(q);
            if (mode == "mxfp4")
                return Qwen4ExpertBank{q[0], q[1], std::nullopt, group, 4, mode, 0, 0, 0, rows, cols};
            return Qwen4ExpertBank{q[0], q[1], q[2], group, 4, mode, 0, 0, 0, rows, cols};
        };
        for (const auto& [mode, gs] : std::vector<std::pair<std::string, int>>{{"mxfp4", 32}, {"affine", 64}}) {
            auto gb = make_bank(En, On, Kn, gs, mode, 0.13f);
            auto ub = make_bank(En, On, Kn, gs, mode, 0.29f);
            auto db = make_bank(En, Kn, On, gs, mode, 0.41f);
            auto ref_gb = gb, ref_ub = ub, ref_db = db;
            check(qwen4_pack_nax_experts(gb, true), "pack_nax_g");
            check(qwen4_pack_nax_experts(ub, true), "pack_nax_u");
            check(qwen4_pack_nax_experts(db, true), "pack_nax_d");

            // Decode n=2
            std::vector<float> dxv(size_t(2) * Kn), dshv(size_t(2) * Kn), dwtv(size_t(2) * topk_n, 1.0f / float(topk_n));
            for (size_t i = 0; i < dxv.size(); ++i) dxv[i] = std::sin(0.04f * float(i)) * 0.5f;
            for (size_t i = 0; i < dshv.size(); ++i) dshv[i] = std::cos(0.03f * float(i)) * 0.2f;
            uint32_t didv[16] = {1, 2, 4, 5, 7, 9, 11, 13, 0, 2, 3, 6, 8, 10, 12, 15};
            auto dx = mx::array(dxv.data(), {2, Kn}, mx::float32);
            auto dsh = mx::array(dshv.data(), {2, Kn}, mx::float32);
            auto dids = mx::array(didv, {2, topk_n}, mx::uint32);
            auto dwts = mx::array(dwtv.data(), {2, topk_n}, mx::float32);
            auto dsw = mx::array(std::vector<float>{0.75f, 0.25f}.data(), {2, 1}, mx::float32);
            auto dact = qwen4_moe_nax_gu(dx, dids, gb, ub);
            auto dout = qwen4_moe_nax_down_combine(dact, dids, dwts, db, dsh, dsw);
            auto gout = qwen4_moe_nax_grouped(dx, dids, dwts, gb, ub, db, dsh, dsw);
            // Rotate the route order per token so slot indices and token indices differ.
            // At nine rows the first expert takes the staged fallback in the same dispatch.
            for (int nr : {2, 3, 7, 8, 9, 16}) {
                std::vector<uint32_t> routes(size_t(nr) * topk_n);
                std::vector<float> vals(size_t(nr) * Kn);
                for (int t = 0; t < nr; ++t) {
                    for (int k = 0; k < topk_n; ++k) {
                        int id = (k + t) % topk_n;
                        if (id && t < id) id += topk_n;
                        routes[t * topk_n + k] = uint32_t(id);
                    }
                    for (int c = 0; c < Kn; ++c) vals[t * Kn + c] = std::sin(0.013f * float(c + 103 * t));
                }
                auto vx = mx::array(vals.data(), {nr, Kn}, mx::float32);
                auto vi = mx::array(routes.data(), {nr, topk_n}, mx::uint32);
                auto vw = mx::full({nr, topk_n}, 0.125f, mx::float32);
                auto vs = mx::zeros({nr, Kn}, mx::float32);
                auto ref = qwen4_moe_nax_grouped(vx, vi, vw, gb, ub, db, vs, std::nullopt, false);
                auto direct = qwen4_moe_nax_grouped(vx, vi, vw, gb, ub, db, vs, std::nullopt, true);
                check(mx::array_equal(ref, direct).item<bool>(), "grouped_direct8_exact");
            }
            auto xr = mx::reshape(mx::astype(dx, mx::bfloat16), {2, 1, 1, Kn});
            auto ref_g = mx::squeeze(mx::gather_qmm(xr, ref_gb.weight, *ref_gb.scales, ref_gb.biases, std::nullopt, dids, true, gs, 4, mode), 2);
            auto ref_u = mx::squeeze(mx::gather_qmm(xr, ref_ub.weight, *ref_ub.scales, ref_ub.biases, std::nullopt, dids, true, gs, 4, mode), 2);
            auto ref_act = mx::multiply(mx::multiply(ref_g, mx::sigmoid(mx::astype(ref_g, mx::float32))), ref_u);
            auto ref_d = mx::squeeze(mx::gather_qmm(mx::expand_dims(mx::astype(ref_act, mx::bfloat16), 2), ref_db.weight, *ref_db.scales, ref_db.biases, std::nullopt, dids, true, gs, 4, mode), 2);
            auto ref_out = mx::add(mx::sum(mx::multiply(mx::astype(ref_d, mx::float32), mx::reshape(dwts, {2, topk_n, 1})), 1), mx::multiply(dsh, dsw));
            auto derr = mx::max(mx::abs(mx::subtract(dout, ref_out)));
            auto gerr = mx::max(mx::abs(mx::subtract(gout, ref_out)));
            mx::eval(derr, gerr);
            check(derr.item<float>() < 0.1f, mode == "mxfp4" ? "moe_nax_dec_mxfp4" : "moe_nax_dec_affine");
            check(gerr.item<float>() < 0.1f, mode == "mxfp4" ? "moe_nax_grouped_mxfp4" : "moe_nax_grouped_affine");

            // Grouped prefill n=48 (hits 0, 1, >16, >32 tokens per expert) and n=100 (expert 0 gets 100 rows: 3 full tiles
            // and a partial one; the others ~50)
            for (const int pn : {48, 100}) {
            std::vector<float> pxv(size_t(pn) * Kn), pshv(size_t(pn) * Kn), pwtv(size_t(pn) * topk_n, 1.0f / float(topk_n));
            std::vector<uint32_t> pidv(size_t(pn) * topk_n);
            for (size_t i = 0; i < pxv.size(); ++i) pxv[i] = std::sin(0.02f * float(i % 4096)) * 0.4f;
            for (size_t i = 0; i < pshv.size(); ++i) pshv[i] = std::cos(0.05f * float(i % 4096)) * 0.2f;
            for (int t = 0; t < pn; ++t)
                for (int k = 0; k < topk_n; ++k) pidv[size_t(t) * topk_n + k] = uint32_t((k == 0) ? 0 : ((t * 3 + k * 2) % 14 + 1));
            auto px = mx::array(pxv.data(), {pn, Kn}, mx::float32);
            auto psh = mx::array(pshv.data(), {pn, Kn}, mx::float32);
            auto pids = mx::array(pidv.data(), {pn, topk_n}, mx::uint32);
            auto pwts = mx::array(pwtv.data(), {pn, topk_n}, mx::float32);
            auto psw = mx::array(std::vector<float>(pn, 0.6f).data(), {pn, 1}, mx::float32);
            auto pout = qwen4_moe_nax_prefill(px, pids, pwts, gb, ub, db, psh, psw);
            auto pmout = qwen4_moe_mlx_prefill(px, pids, pwts, ref_gb, ref_ub, ref_db, psh, psw);
            ExpertGroups grp(pids);
            auto gx = grp.gather(mx::astype(px, mx::bfloat16), topk_n);
            auto pg = mx::gather_qmm(gx, ref_gb.weight, *ref_gb.scales, ref_gb.biases, std::nullopt, grp.ids, true, gs, 4, mode, std::nullopt, true);
            auto pu = mx::gather_qmm(gx, ref_ub.weight, *ref_ub.scales, ref_ub.biases, std::nullopt, grp.ids, true, gs, 4, mode, std::nullopt, true);
            auto pact = mx::astype(mx::multiply(mx::multiply(pg, mx::sigmoid(mx::astype(pg, mx::float32))), pu), mx::bfloat16);
            auto pd = grp.scatter(mx::astype(mx::gather_qmm(pact, ref_db.weight, *ref_db.scales, ref_db.biases, std::nullopt, grp.ids, true, gs, 4, mode, std::nullopt, true), mx::float32), pn, topk_n);
            auto pref_out = mx::add(mx::sum(mx::multiply(pd, mx::reshape(pwts, {pn, topk_n, 1})), 1), mx::multiply(psh, psw));
            auto perr = mx::max(mx::abs(mx::subtract(pout, pref_out)));
            auto pmerr = mx::max(mx::abs(mx::subtract(pmout, pref_out)));
            mx::eval(perr, pmerr);
            check(perr.item<float>() < 0.15f, mode == "mxfp4" ? "moe_nax_prefill_mxfp4" : "moe_nax_prefill_affine");
            check(pmerr.item<float>() < 0.15f, mode == "mxfp4" ? "moe_mlx_prefill_mxfp4" : "moe_mlx_prefill_affine");
            // the two prefill kernels dequantize the same weights and differ only in accumulation order, including the
            // 16-row products of tail tiles (expert 0: 16 rows at n=48, 4 rows at n=100)
            const float pxd = mx::max(mx::abs(mx::subtract(pout, pmout))).item<float>();
            std::printf("moe prefill n=%d %s: max |nax - mlx| %.2e\n", pn, mode.c_str(), pxd);
            check(pxd < 5e-3f, mode == "mxfp4" ? "moe_prefill_kernels_agree_mxfp4" : "moe_prefill_kernels_agree_affine");
            auto pv1 = qwen4_moe_nax_prefill(px, pids, pwts, gb, ub, db, psh, psw, false, 0);
            auto pv2 = qwen4_moe_nax_prefill(px, pids, pwts, gb, ub, db, psh, psw, false, 1);
            const float vd = mx::max(mx::abs(mx::subtract(pv1, pv2))).item<float>();
            check(vd < 5e-3f, mode == "mxfp4" ? "moe_prefill_v2_agree_mxfp4" : "moe_prefill_v2_agree_affine");
            }
        }
    }
    if (std::getenv("QWEN4_OPS_BENCH") && m5_matrix_unit()) {
        // Cold-DRAM benchmark (>150 MB distinct layers, zero SLC reuse!)
        const int L_hc = 40;
        std::vector<Qwen4Matrix> hcdi, hcd, hcu, hci;
        for (int i = 0; i < L_hc; ++i) {
            auto qd = mx::quantize(mx::zeros({260, 8192}, mx::bfloat16), 32, 4, "mxfp4");
            auto qu = mx::quantize(mx::zeros({8192, 256}, mx::bfloat16), 32, 4, "mxfp4");
            hcdi.push_back(Qwen4Matrix{qd[0], qd[1], std::nullopt, 32, 4, "mxfp4", std::nullopt});
            hcu.push_back(Qwen4Matrix{qu[0], qu[1], std::nullopt, 32, 4, "mxfp4", std::nullopt});
            auto qd0 = mx::quantize(mx::zeros({256, 8192}, mx::bfloat16), 32, 4, "mxfp4");
            auto qi0 = mx::quantize(mx::zeros({4, 8192}, mx::bfloat16), 32, 4, "mxfp4");
            hcd.push_back(Qwen4Matrix{qd0[0], qd0[1], std::nullopt, 32, 4, "mxfp4", std::nullopt});
            hci.push_back(Qwen4Matrix{qi0[0], qi0[1], std::nullopt, 32, 4, "mxfp4", std::nullopt});
            qwen4_maybe_nax(hcd.back(), true);
            qwen4_maybe_nax(hcu.back(), false);
            mx::eval(hcdi.back().weight, *hcdi.back().scales, hcu.back().weight, *hcu.back().scales,
                     hcd.back().nax->words, hcd.back().nax->scales, hcu.back().nax->words, hcu.back().nax->scales,
                     hci.back().weight, *hci.back().scales);
        }
        auto r1 = mx::zeros({1, 4, 2048}, mx::float32), g1 = mx::ones({4, 2048}, mx::float32);
        mx::eval(r1, g1);
        auto bench = [](const char* name, auto&& fn, int reps) {
            mx::eval(fn());
            auto t0 = std::chrono::steady_clock::now();
            mx::array out(0.0f);
            for (int i = 0; i < reps; ++i) out = fn();
            mx::eval(out);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("COLD_BENCH %s %.3f ms\n", name, ms);
        };
        bench("dec_40x_hc_q4dot16", [&]() {
            auto r = r1, n = qwen4_hc_norm(r, g1, 1e-6f);
            for (int i = 0; i < L_hc; ++i) {
                auto [l, ij] = qwen4_hc_down_inject(mx::reshape(n, {1, 8192}), hcdi[i], 4, 256);
                auto h = qwen4_hc_up_mix(n, l, hcu[i]);
                auto [rn, nn] = qwen4_hc_combine_norm(r, h, ij, g1, 1e-6f);
                r = rn; n = nn;
            }
            return n;
        }, 5);
        bench("dec_40x_hc_nax", [&]() {
            auto r = r1, n = qwen4_hc_norm(r, g1, 1e-6f);
            for (int i = 0; i < L_hc; ++i) {
                auto f = mx::reshape(n, {1, 8192});
                auto lr = nax_affine_matmul(*hcd[i].nax, f, false, false);
                auto ij = qwen4_linear(hci[i], f);
                auto lw = mx::divide(lr, mx::array(4.0f));
                auto lw_s = mx::multiply(lw, mx::sigmoid(lw));
                auto lg = mx::reshape(nax_affine_matmul(*hcu[i].nax, lw_s, false, false), {1, 4, 2048});
                auto h = qwen4_hc_mix(n, lg);
                auto [rn, nn] = qwen4_hc_combine_norm(r, h, ij, g1, 1e-6f);
                r = rn; n = nn;
            }
            return n;
        }, 5);
        // Prefill m=1024 gdn_scan8_staged (1 layer x 30) & hc prefill (1 layer x 80)
        auto q_g = mx::zeros({1, 1024, 16, 128}, mx::float32), v_g = mx::zeros({1, 1024, 32, 128}, mx::float32);
        auto d_g = mx::ones({1, 1024, 32}, mx::float32), b_g = mx::zeros({1, 1024, 32}, mx::float32), st_g = mx::zeros({1, 32, 128, 128}, mx::float32);
        auto r1k = mx::zeros({1024, 4, 2048}, mx::float32), n1k = mx::zeros({1024, 4, 2048}, mx::float32), f1k = mx::zeros({1024, 2048}, mx::float32);
        auto n1k_f16 = mx::zeros({1024, 4, 2048}, mx::float16), f1k_8k = mx::zeros({1024, 8192}, mx::float16);
        auto lw_s1k = mx::zeros({1024, 256}, mx::float16), inj1k = mx::zeros({1024, 4}, mx::float32);
        auto hcdi0_p = nax_mxfp4_from_quantized_padded(hcdi[0].weight, *hcdi[0].scales, 128);
        mx::eval(q_g, v_g, d_g, b_g, st_g, r1k, n1k, f1k, n1k_f16, f1k_8k, lw_s1k, inj1k,
                 hcdi0_p.words, hcdi0_p.scales, hcdi0_p.biases);
        bench("pp1k_1x_gdn_scan8_staged", [&]() { return gdn_scan(q_g, q_g, v_g, d_g, b_g, st_g, false, false).output; }, 5);
        bench("pp1k_1x_hc_cur", [&]() {
            auto f = mx::reshape(n1k, {1024, 8192});
            auto lr = nax_affine_prefill(*hcd[0].nax, f, 0, std::nullopt, 32, 64, 4, 0, 1, 1);
            auto ij = qwen4_linear(hci[0], f);
            auto lw = mx::divide(mx::astype(lr, mx::float32), mx::array(4.0f));
            auto lws = mx::multiply(lw, mx::sigmoid(lw));
            auto lg = mx::reshape(nax_affine_prefill(*hcu[0].nax, lws, 0, std::nullopt, 32, 64, 4, 0, 1, 1), {1024, 4, 2048});
            auto h = qwen4_hc_mix(n1k, lg);
            return qwen4_hc_combine_norm(r1k, h, ij, g1, 1e-6f).second;
        }, 5);
        bench("pp1k_1x_hc_di", [&]() {
            return nax_affine_prefill(hcdi0_p, f1k_8k, 0, std::nullopt, 32, 64, 4, 1, 1, 1);
        }, 5);
        bench("pp1k_1x_hc_up_mix", [&]() {
            return nax_affine_hc_up_mix_prefill(*hcu[0].nax, n1k_f16, lw_s1k, 4, 1);
        }, 5);
        bench("pp1k_1x_hc_comb_norm", [&]() {
            return qwen4_hc_combine_norm(r1k, f1k, inj1k, g1, 1e-6f, 1, true).second;
        }, 5);

        // Cold 30x dense projection decode [12288, 2048] (378 MB, real random weights, chained via eval vector):
        std::vector<Qwen4Matrix> gdn_qkvz_mlx, gdn_qkvz_nax;
        for (int i = 0; i < 30; ++i) {
            auto w = mx::random::uniform(-0.2f, 0.2f, {12288, 2048}, mx::bfloat16);
            auto q = mx::quantize(w, 32, 4, "mxfp4");
            mx::eval(q);
            gdn_qkvz_mlx.push_back(Qwen4Matrix{q[0], q[1], std::nullopt, 32, 4, "mxfp4", std::nullopt});
            Qwen4Matrix nm = gdn_qkvz_mlx.back();
            qwen4_maybe_nax(nm, true);
            gdn_qkvz_nax.push_back(std::move(nm));
        }
        auto x1_bf = mx::ones({1, 2048}, mx::bfloat16), x1_f16 = mx::ones({1, 2048}, mx::float16);
        auto x1k_f16 = mx::ones({1024, 2048}, mx::float16), x1k_bf16 = mx::ones({1024, 2048}, mx::bfloat16);
        mx::eval(x1_bf, x1_f16, x1k_f16, x1k_bf16);
        auto bench_vec = [](const char* name, auto&& fn, int reps) {
            mx::eval(fn());
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) mx::eval(fn());
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("COLD_BENCH %s %.3f ms\n", name, ms);
        };
        bench_vec("dec_30x_12288x2048_nax", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 30; ++i) ys.push_back(nax_affine_matmul(*gdn_qkvz_nax[i].nax, x1_f16, false, false));
            return ys;
        }, 5);
        bench_vec("dec_30x_12288x2048_qmv", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 30; ++i) ys.push_back(mx::quantized_matmul(x1_bf, gdn_qkvz_mlx[i].weight, *gdn_qkvz_mlx[i].scales, std::nullopt, true, 32, 4, "mxfp4"));
            return ys;
        }, 5);
        bench_vec("pp1k_10x_12288x2048_nax", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 10; ++i) ys.push_back(nax_affine_prefill(*gdn_qkvz_nax[i].nax, x1k_f16, 0, std::nullopt, 32, 64, 4, 0, 1, 1));
            return ys;
        }, 3);
        bench_vec("pp1k_10x_12288x2048_qmm", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 10; ++i) ys.push_back(mx::quantized_matmul(x1k_bf16, gdn_qkvz_mlx[i].weight, *gdn_qkvz_mlx[i].scales, std::nullopt, true, 32, 4, "mxfp4"));
            return ys;
        }, 3);
        // Cold 8x E=256 MoE layer decode + prefill (real random weights!) + lm_head (270 MB)
        auto w_lm = mx::random::uniform(-0.2f, 0.2f, {248320, 2048}, mx::bfloat16);
        auto q_lm = mx::quantize(w_lm, 32, 4, "mxfp4");
        mx::eval(q_lm);
        auto lm_nax = nax_mxfp4_from_quantized(q_lm[0], q_lm[1]);
        bench("dec_lm_head_nax", [&]() { return nax_affine_matmul(lm_nax, x1_f16, false, false); }, 5);
        bench("dec_lm_head_qmv", [&]() { return mx::quantized_matmul(x1_bf, q_lm[0], q_lm[1], std::nullopt, true, 32, 4, "mxfp4"); }, 5);

        auto prev_g = mx::zeros({3, 10240}, mx::float32), qkvz_g = mx::zeros({1, 16384}, mx::float32);
        auto conv_w_g = mx::zeros({10240, 4}, mx::float32), ab_w_g = mx::zeros({96, 2048}, mx::float32);
        auto dt_bias_g = mx::zeros({48}, mx::float32), a_neg_g = mx::ones({48}, mx::float32), norm_w_g = mx::ones({128}, mx::float32);
        std::vector<mx::array> st_gdn;
        for (int i = 0; i < 30; ++i) st_gdn.push_back(mx::zeros({1, 48, 128, 128}, mx::float32));
        mx::eval(prev_g, qkvz_g, conv_w_g, ab_w_g, dt_bias_g, a_neg_g, norm_w_g);
        mx::eval(st_gdn);
        bench_vec("dec_30x_gdn_step", [&]() {
            std::vector<mx::array> ys;
            ys.reserve(30);
            for (int i = 0; i < 30; ++i) {
                auto st = gdn_step_fused(prev_g, qkvz_g, conv_w_g, x1_f16, ab_w_g, dt_bias_g, a_neg_g, qkvz_g,
                                         norm_w_g, 1e-6f, 1.0f / std::sqrt(128.0f), st_gdn[size_t(i)], 16, 48,
                                         16384, 16384, 10240, nullptr, 0, true, false);
                ys.push_back(std::move(st.out));
            }
            return ys;
        }, 5);

        std::vector<mx::array> k_qsa, v_qsa;
        for (int i = 0; i < 10; ++i) {
            k_qsa.push_back(mx::zeros({1, 2, 8192, 256}, mx::bfloat16));
            v_qsa.push_back(mx::zeros({1, 2, 8192, 256}, mx::bfloat16));
        }
        auto q_qsa = mx::zeros({1, 16, 1, 256}, mx::float32);
        QsaRows qrd_qsa{mx::zeros({1, kQsaHeads, kQsaDim}, mx::float32),
                        mx::zeros({8192 / kQsaBlock, kQsaDim}, mx::float16), 2048};
        mx::eval(k_qsa);
        mx::eval(v_qsa);
        mx::eval(q_qsa, qrd_qsa.q, qrd_qsa.blocks);
        bench_vec("dec_10x_qsa_8k", [&]() {
            std::vector<mx::array> ys;
            ys.reserve(10);
            for (int i = 0; i < 10; ++i) {
                ys.push_back(decode_attention_exact(q_qsa, k_qsa[size_t(i)], v_qsa[size_t(i)],
                                                    1.0f / std::sqrt(256.0f), 8192, nullptr, &qrd_qsa));
            }
            return ys;
        }, 5);

        std::vector<Qwen4ExpertBank> eg, eu, ed, ng, nu, nd;
        for (int i = 0; i < 8; ++i) {
            auto qg = mx::quantize(mx::random::uniform(-0.2f, 0.2f, {256, 512, 2048}, mx::bfloat16), 32, 4, "mxfp4");
            auto qu = mx::quantize(mx::random::uniform(-0.2f, 0.2f, {256, 512, 2048}, mx::bfloat16), 32, 4, "mxfp4");
            auto qd = mx::quantize(mx::random::uniform(-0.2f, 0.2f, {256, 2048, 512}, mx::bfloat16), 32, 4, "mxfp4");
            mx::eval(qg); mx::eval(qu); mx::eval(qd);
            eg.push_back(Qwen4ExpertBank{qg[0], qg[1], std::nullopt, 32, 4, "mxfp4", 0, 0, 0, 512, 2048});
            eu.push_back(Qwen4ExpertBank{qu[0], qu[1], std::nullopt, 32, 4, "mxfp4", 0, 0, 0, 512, 2048});
            ed.push_back(Qwen4ExpertBank{qd[0], qd[1], std::nullopt, 32, 4, "mxfp4", 0, 0, 0, 2048, 512});
            auto pg = eg.back(), pu = eu.back(), pd = ed.back();
            qwen4_pack_nax_experts(pg, true); qwen4_pack_nax_experts(pu, true); qwen4_pack_nax_experts(pd, true);
            ng.push_back(std::move(pg)); nu.push_back(std::move(pu)); nd.push_back(std::move(pd));
        }
        std::vector<uint32_t> i_e256(1024 * 8);
        for (size_t i = 0; i < i_e256.size(); ++i) i_e256[i] = uint32_t(i % 256);
        auto ids8 = mx::array(i_e256.data(), {1, 8}, mx::uint32);
        auto wts8 = mx::ones({1, 8}, mx::float32);
        auto sh1 = mx::ones({1, 2048}, mx::float32);
        auto ids1k2 = mx::array(i_e256.data(), {1024, 8}, mx::uint32);
        auto wts1k2 = mx::ones({1024, 8}, mx::float32);
        auto sh1k2 = mx::ones({1024, 2048}, mx::float32);
        auto x1_32 = mx::ones({1, 2048}, mx::float32);
        auto x1k_32 = mx::ones({1024, 2048}, mx::float32);
        auto x1k_bf = mx::ones({1024, 2048}, mx::bfloat16);
        mx::eval(ids8, wts8, sh1, ids1k2, wts1k2, sh1k2, x1_32, x1k_32, x1k_bf);
        bench_vec("dec_8x_moe_q4dot16", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 8; ++i) { auto a = qwen4_moe_gu(x1_32, ids8, eg[i], eu[i]); ys.push_back(qwen4_moe_down_combine(a, ids8, wts8, ed[i], sh1)); }
            return ys;
        }, 5);
        bench_vec("dec_8x_moe_nax", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 8; ++i) { auto a = qwen4_moe_nax_gu(x1_32, ids8, ng[i], nu[i]); ys.push_back(qwen4_moe_nax_down_combine(a, ids8, wts8, nd[i], sh1)); }
            return ys;
        }, 5);
        bench_vec("dec_8x_moe_qmv", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 8; ++i) {
                auto xr = mx::reshape(x1_bf, {1, 1, 1, 2048});
                auto g = mx::squeeze(mx::gather_qmm(xr, eg[i].weight, *eg[i].scales, std::nullopt, std::nullopt, ids8, true, 32, 4, "mxfp4"), 2);
                auto u = mx::squeeze(mx::gather_qmm(xr, eu[i].weight, *eu[i].scales, std::nullopt, std::nullopt, ids8, true, 32, 4, "mxfp4"), 2);
                auto a = mx::astype(mx::multiply(mx::multiply(g, mx::sigmoid(g)), u), mx::bfloat16);
                auto d = mx::squeeze(mx::gather_qmm(mx::expand_dims(a, 2), ed[i].weight, *ed[i].scales, std::nullopt, std::nullopt, ids8, true, 32, 4, "mxfp4"), 2);
                ys.push_back(mx::sum(d, 1));
            }
            return ys;
        }, 5);
        bench_vec("pp1k_8x_moe_nax_prefill", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_nax_prefill(x1k_32, ids1k2, wts1k2, ng[i], nu[i], nd[i], sh1k2));
            return ys;
        }, 3);
        bench_vec("pp1k_8x_moe_mlx_prefill", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_mlx_prefill(x1k_32, ids1k2, wts1k2, eg[i], eu[i], ed[i], sh1k2));
            return ys;
        }, 3);
        {   // a 2048-row chunk with skewed routing (expert e drawn with density ~ 1 - e / 256): 64 rows per expert on average
            std::vector<uint32_t> sk(2048 * 8);
            uint32_t h = 2463534242u;
            for (auto& e : sk) {
                h ^= h << 13; h ^= h >> 17; h ^= h << 5;
                const float u = float(h & 0xffffff) / 16777216.0f;
                e = std::min(255u, uint32_t(256.0f * (1.0f - std::sqrt(1.0f - u))));
            }
            auto ids2k = mx::array(sk.data(), {2048, 8}, mx::uint32);
            auto wts2k = mx::ones({2048, 8}, mx::float32);
            auto sh2k = mx::ones({2048, 2048}, mx::float32);
            auto x2k = mx::ones({2048, 2048}, mx::float32);
            mx::eval(ids2k, wts2k, sh2k, x2k);
            bench_vec("pp2k_8x_moe_mlx_prefill_skew", [&]() {
                std::vector<mx::array> ys;
                for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_mlx_prefill(x2k, ids2k, wts2k, eg[i], eu[i], ed[i], sh2k));
                return ys;
            }, 3);
            bench_vec("pp2k_8x_moe_nax_skew", [&]() {
                std::vector<mx::array> ys;
                for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_nax_prefill(x2k, ids2k, wts2k, ng[i], nu[i], nd[i], sh2k, std::nullopt, false, 0));
                return ys;
            }, 3);
            bench_vec("pp2k_8x_moe_nax_skew_v2", [&]() {
                std::vector<mx::array> ys;
                for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_nax_prefill(x2k, ids2k, wts2k, ng[i], nu[i], nd[i], sh2k, std::nullopt, false, 1));
                return ys;
            }, 3);
            {
                auto y1 = qwen4_moe_nax_prefill(x2k, ids2k, wts2k, ng[0], nu[0], nd[0], sh2k, std::nullopt, false, 0);
                auto y2 = qwen4_moe_nax_prefill(x2k, ids2k, wts2k, ng[0], nu[0], nd[0], sh2k, std::nullopt, false, 1);
                const float md = mx::max(mx::abs(mx::subtract(y1, y2))).item<float>();
                std::printf("MOE_NAX_V2_MAXDIFF %.6g\n", double(md));
                check(md < 5e-2f, "moe_nax_v2_skew_agree");
            }
            {
                std::vector<uint32_t> sk4(4096 * 8);
                uint32_t h4 = 1357924680u;
                for (auto& e : sk4) {
                    h4 ^= h4 << 13; h4 ^= h4 >> 17; h4 ^= h4 << 5;
                    const float u = float(h4 & 0xffffff) / 16777216.0f;
                    e = std::min(255u, uint32_t(256.0f * (1.0f - std::sqrt(1.0f - u))));
                }
                auto ids4k = mx::array(sk4.data(), {4096, 8}, mx::uint32);
                auto wts4k = mx::ones({4096, 8}, mx::float32);
                auto sh4k = mx::ones({4096, 2048}, mx::float32);
                auto x4k = mx::ones({4096, 2048}, mx::float32);
                mx::eval(ids4k, wts4k, sh4k, x4k);
                bench_vec("pp4k_8x_moe_nax_skew", [&]() {
                    std::vector<mx::array> ys;
                    for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_nax_prefill(x4k, ids4k, wts4k, ng[i], nu[i], nd[i], sh4k));
                    return ys;
                }, 3);
            }
            // the same chunk stage by stage (inputs of each stage precomputed): plan (sort + tiles), gate/up, down, combine
            std::vector<Qwen4MoePrefillPlan> pls;
            std::vector<mx::array> acts, dns;
            for (int i = 0; i < 8; ++i) {
                pls.push_back(qwen4_moe_mlx_prefill_plan(ids2k, 256));
                acts.push_back(qwen4_moe_mlx_prefill_gu(x2k, pls[i], eg[i], eu[i]));
                dns.push_back(qwen4_moe_mlx_prefill_dn(acts[i], pls[i], ed[i]));
                mx::eval(pls[i].tiles, pls[i].ntiles, pls[i].grp.order, pls[i].grp.restore, acts[i], dns[i]);
            }
            auto x2k16 = mx::astype(x2k, mx::float16);
            mx::eval(x2k16);
            bench_vec("pp2k_8x_moe_stage_plan", [&]() {
                std::vector<mx::array> ys;
                for (int i = 0; i < 8; ++i) {
                    auto pl = qwen4_moe_mlx_prefill_plan(ids2k, 256);
                    ys.push_back(pl.tiles); ys.push_back(pl.ntiles); ys.push_back(pl.grp.order); ys.push_back(pl.grp.restore);
                }
                return ys;
            }, 3);
            bench_vec("pp2k_8x_moe_stage_gu", [&]() {
                std::vector<mx::array> ys;
                for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_mlx_prefill_gu(x2k16, pls[i], eg[i], eu[i]));
                return ys;
            }, 3);
            bench_vec("pp2k_8x_moe_stage_dn", [&]() {
                std::vector<mx::array> ys;
                for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_mlx_prefill_dn(acts[i], pls[i], ed[i]));
                return ys;
            }, 3);
            {
                const auto nt = mx::astype(pls[0].ntiles, mx::int32).item<int32_t>();
                std::printf("MOE_TILES tiles %d rows %d padded/real %.3f\n", nt, 2048 * 8, nt * 32.0 / (2048 * 8));
            }
            for (int pr = 1; pr <= 3; ++pr) {   // probe 1: no matmul, 2: no dequant, 3: dequant at the first K step only
                bench_vec(pr == 1 ? "pp2k_8x_moe_stage_gu_nomma" : pr == 2 ? "pp2k_8x_moe_stage_gu_nodeq" : "pp2k_8x_moe_stage_gu_deq0", [&]() {
                    std::vector<mx::array> ys;
                    for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_mlx_prefill_gu(x2k16, pls[i], eg[i], eu[i], pr));
                    return ys;
                }, 3);
                bench_vec(pr == 1 ? "pp2k_8x_moe_stage_dn_nomma" : pr == 2 ? "pp2k_8x_moe_stage_dn_nodeq" : "pp2k_8x_moe_stage_dn_deq0", [&]() {
                    std::vector<mx::array> ys;
                    for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_mlx_prefill_dn(acts[i], pls[i], ed[i], pr));
                    return ys;
                }, 3);
            }
            {   // candidates with 32x64 simdgroup tiles: bitwise check against v1, then v1 / candidate interleaved (ABAB)
                std::vector<mx::array> xgs;
                for (int i = 0; i < 8; ++i) xgs.push_back(qwen4_moe_mlx_prefill_gather(x2k16, pls[i]));
                mx::eval(xgs);
                auto biteq = [&](const char* name, auto&& fn, const std::vector<mx::array>& want) {
                    bool ok = true;
                    for (int i = 0; i < 8; ++i) ok = ok && mx::array_equal(fn(i), want[i]).template item<bool>();
                    std::printf("BITEQ %s %d\n", name, int(ok));
                };
                auto gu_v1 = [&](int i) { return qwen4_moe_mlx_prefill_gu(x2k16, pls[i], eg[i], eu[i]); };
                auto gu_c = [&](int i) { return qwen4_moe_mlx_prefill_gu2(xgs[i], pls[i], eg[i], eu[i], 64, true, 64); };
                auto dn_v1 = [&](int i) { return qwen4_moe_mlx_prefill_dn(acts[i], pls[i], ed[i]); };
                auto dn_c128 = [&](int i) { return qwen4_moe_mlx_prefill_dn2(acts[i], pls[i], ed[i], 128, 64); };
                auto dn_c64 = [&](int i) { return qwen4_moe_mlx_prefill_dn2(acts[i], pls[i], ed[i], 64, 64); };
                biteq("gu_g64_sg64", gu_c, acts);
                biteq("dn_128_sg64", dn_c128, dns);
                biteq("dn_64_sg64", dn_c64, dns);
                auto run8 = [&](auto&& f) { return [&, f]() { std::vector<mx::array> ys; for (int i = 0; i < 8; ++i) ys.push_back(f(i)); return ys; }; };
                for (int rep = 0; rep < 2; ++rep) {
                    bench_vec("ab_gu_v1", run8(gu_v1), 3);
                    bench_vec("ab_gu_g64_sg64", run8(gu_c), 3);
                    bench_vec("ab_dn_v1", run8(dn_v1), 3);
                    bench_vec("ab_dn_128_sg64", run8(dn_c128), 3);
                    bench_vec("ab_dn_64_sg64", run8(dn_c64), 3);
                }
                bench_vec("pp2k_8x_moe_stage_gather", run8([&](int i) { return qwen4_moe_mlx_prefill_gather(x2k16, pls[i]); }), 3);
            }
            bench_vec("pp2k_8x_moe_stage_combine", [&]() {
                std::vector<mx::array> ys;
                for (int i = 0; i < 8; ++i) ys.push_back(qwen4_moe_mlx_prefill_combine(dns[i], pls[i], wts2k, sh2k));
                return ys;
            }, 3);
        }
        bench_vec("pp1k_8x_moe_gather_qmm", [&]() {
            std::vector<mx::array> ys;
            for (int i = 0; i < 8; ++i) {
                ExpertGroups grp(ids1k2);
                auto gx = grp.gather(x1k_bf, 8);
                auto g = mx::gather_qmm(gx, eg[i].weight, *eg[i].scales, std::nullopt, std::nullopt, grp.ids, true, 32, 4, "mxfp4", std::nullopt, true);
                auto u = mx::gather_qmm(gx, eu[i].weight, *eu[i].scales, std::nullopt, std::nullopt, grp.ids, true, 32, 4, "mxfp4", std::nullopt, true);
                auto a = mx::astype(mx::multiply(mx::multiply(g, mx::sigmoid(g)), u), mx::bfloat16);
                auto d = grp.scatter(mx::astype(mx::gather_qmm(a, ed[i].weight, *ed[i].scales, std::nullopt, std::nullopt, grp.ids, true, 32, 4, "mxfp4", std::nullopt, true), mx::float32), 1024, 8);
                ys.push_back(mx::sum(d, 1));
            }
            return ys;
        }, 3);
    }
}

void test_wave4_bf16_kernels() {
    // 1. qwen4_swiglu_bf16
    {
        const int n = 35, ff = 2048;
        std::vector<float> v(size_t(n) * 2 * ff);
        for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(0.013f * float(i % 1021)) * 0.7f;
        auto gu = mx::astype(mx::array(v.data(), {n, 2 * ff}, mx::float32), mx::bfloat16);
        auto out = qwen4_swiglu_bf16(gu);
        auto g = mx::astype(mx::slice(gu, {0, 0}, {n, ff}), mx::float32);
        auto u = mx::astype(mx::slice(gu, {0, ff}, {n, 2 * ff}), mx::float32);
        auto ref = mx::astype(mx::multiply(mx::multiply(g, mx::sigmoid(g)), u), mx::bfloat16);
        auto err = mx::max(mx::abs(mx::subtract(mx::astype(out, mx::float32), mx::astype(ref, mx::float32))));
        mx::eval(err);
        check(err.item<float>() < 2e-2f, "swiglu_bf16");
    }
    // 2. qwen4_hc_down_silu_inject + qwen4_hc_mix (LMODE=2 BF16, OBF16=1)
    {
        const int n = 36, hc = 4, hc_low = 256, H = 2048;
        std::vector<float> bv(size_t(n) * (hc_low + hc)), nv(size_t(n) * hc * H), lv(size_t(n) * hc * H);
        for (size_t i = 0; i < bv.size(); ++i) bv[i] = std::cos(0.021f * float(i % 733)) * 1.1f;
        for (size_t i = 0; i < nv.size(); ++i) nv[i] = std::sin(0.017f * float(i % 997)) * 0.5f;
        for (size_t i = 0; i < lv.size(); ++i) lv[i] = std::cos(0.011f * float(i % 881)) * 0.8f;
        auto both = mx::astype(mx::array(bv.data(), {n, hc_low + hc}, mx::float32), mx::bfloat16);
        auto [low, inj] = qwen4_hc_down_silu_inject(both, hc, hc_low);
        auto b_f32 = mx::astype(both, mx::float32);
        auto ref_l_arg = mx::divide(mx::slice(b_f32, {0, 0}, {n, hc_low}), mx::array(float(hc)));
        auto ref_low = mx::astype(mx::multiply(ref_l_arg, mx::sigmoid(ref_l_arg)), mx::bfloat16);
        auto ref_inj = mx::slice(b_f32, {0, hc_low}, {n, hc_low + hc});
        auto el = mx::max(mx::abs(mx::subtract(mx::astype(low, mx::float32), mx::astype(ref_low, mx::float32))));
        auto ei = mx::max(mx::abs(mx::subtract(inj, ref_inj)));
        auto normed = mx::array(nv.data(), {n, hc, H}, mx::float32);
        auto logits = mx::astype(mx::array(lv.data(), {n, hc, H}, mx::float32), mx::bfloat16);
        auto mixed = qwen4_hc_mix(normed, logits, true);
        auto ref_mix = mx::astype(qwen4_hc_mix(normed, mx::astype(logits, mx::float32), false), mx::bfloat16);
        auto em = mx::max(mx::abs(mx::subtract(mx::astype(mixed, mx::float32), mx::astype(ref_mix, mx::float32))));
        mx::eval(el, ei, em);
        check(el.item<float>() < 2e-2f, "hc_down_silu_low");
        check(ei.item<float>() < 1e-4f, "hc_down_silu_inj");
        check(em.item<float>() < 2e-2f, "hc_mix_bf16");
    }
    // 3. gdn_pre_pack(bf16) & gdn_post_pack(bf16, out_bf16=true) vs float16
    {
        const int m = 34, kh = 16, vh = 32, dk = 128, width = (2 * kh + vh) * dk, zwidth = vh * dk;
        std::vector<float> hv(3 * width), pv(size_t(m) * (width + zwidth)), wv(size_t(width) * 4), yv(size_t(m) * vh * dk), nwv(dk, 1.0f);
        for (size_t i = 0; i < hv.size(); ++i) hv[i] = std::sin(0.01f * float(i % 509)) * 0.2f;
        for (size_t i = 0; i < pv.size(); ++i) pv[i] = std::cos(0.019f * float(i % 991)) * 0.4f;
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(0.031f * float(i % 401)) * 0.3f;
        for (size_t i = 0; i < yv.size(); ++i) yv[i] = std::cos(0.023f * float(i % 613)) * 0.5f;
        auto hist = mx::array(hv.data(), {3, width}, mx::float32);
        auto prod_bf = mx::astype(mx::array(pv.data(), {m, width + zwidth}, mx::float32), mx::bfloat16);
        auto prod_f16 = mx::astype(mx::astype(prod_bf, mx::float32), mx::float16);
        auto w = mx::array(wv.data(), {width, 4}, mx::float32);
        auto [qb, kb, vb] = gdn_pre_pack(hist, prod_bf, width, w, kh, 0.088f);
        auto [qf, kf, vf] = gdn_pre_pack(hist, prod_f16, width, w, kh, 0.088f);
        auto eq = mx::max(mx::abs(mx::subtract(qb, qf)));
        auto ek = mx::max(mx::abs(mx::subtract(kb, kf)));
        auto ev = mx::max(mx::abs(mx::subtract(vb, vf)));
        auto y = mx::array(yv.data(), {1, m, vh, dk}, mx::float32);
        auto nw = mx::array(nwv.data(), {dk}, mx::float32);
        auto ob = gdn_post_pack(y, prod_bf, width, nw, 1e-6f, true, true);
        auto of = gdn_post_pack(y, prod_f16, width, nw, 1e-6f, true, false);
        auto eo = mx::max(mx::abs(mx::subtract(mx::astype(ob, mx::float32), of)));
        mx::eval(eq, ek, ev, eo);
        check(eq.item<float>() < 1e-5f, "gdn_pre_pack_bf16_q");
        check(ek.item<float>() < 1e-5f, "gdn_pre_pack_bf16_k");
        check(ev.item<float>() < 1e-5f, "gdn_pre_pack_bf16_v");
        check(eo.item<float>() < 1e-5f, "gdn_post_pack_bf16");
    }
}

void test_mtp_helpers() {
    // 1. qwen4_concat_cols parity for both BF16 and mxfp4
    const int out_d = 32, in_d = 64;
    std::vector<float> av(out_d * in_d), bv(out_d * in_d), xv(2 * in_d);
    for (size_t i = 0; i < av.size(); ++i) av[i] = std::sin(0.03f * float(i)) * 0.25f;
    for (size_t i = 0; i < bv.size(); ++i) bv[i] = std::cos(0.05f * float(i)) * 0.25f;
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.07f * float(i));
    auto af = mx::array(av.data(), {out_d, in_d}, mx::float32);
    auto bf = mx::array(bv.data(), {out_d, in_d}, mx::float32);
    auto aw = mx::astype(af, mx::bfloat16);
    auto bw = mx::astype(bf, mx::bfloat16);
    auto x = mx::array(xv.data(), {1, 2 * in_d}, mx::float32);
    auto x1 = mx::slice(x, {0, 0}, {1, in_d});
    auto x2 = mx::slice(x, {0, in_d}, {1, 2 * in_d});

    Qwen4Matrix ma{af, std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt};
    Qwen4Matrix mb{bf, std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt};
    auto mc = qwen4_concat_cols(ma, mb);
    auto yc = qwen4_linear(mc, x);
    auto yref = mx::add(qwen4_linear(ma, x1), qwen4_linear(mb, x2));
    auto ec_bf = mx::max(mx::abs(mx::subtract(yc, yref)));

    auto qa = mx::quantize(aw, 32, 4, "mxfp4");
    auto qb = mx::quantize(bw, 32, 4, "mxfp4");
    Qwen4Matrix qma{qa[0], qa[1], std::nullopt, 32, 4, "mxfp4", std::nullopt, std::nullopt};
    Qwen4Matrix qmb{qb[0], qb[1], std::nullopt, 32, 4, "mxfp4", std::nullopt, std::nullopt};
    auto qmc = qwen4_concat_cols(qma, qmb);
    auto qyc = qwen4_linear(qmc, x);
    auto qyref = mx::add(qwen4_linear(qma, x1), qwen4_linear(qmb, x2));
    auto ec_q4 = mx::max(mx::abs(mx::subtract(qyc, qyref)));

    // 2. qwen4_slice_rows parity on mxfp4
    const std::vector<uint32_t> keep_ids{2, 9, 17, 29};
    auto ids = mx::array(keep_ids.data(), {int(keep_ids.size())}, mx::uint32);
    auto sliced = qwen4_slice_rows(qma, ids);
    check(sliced.has_value(), "slice_rows_present");
    auto ys = qwen4_linear(*sliced, x1);
    auto yfull = mx::take(qwen4_linear(qma, x1), ids, 1);
    auto es = mx::max(mx::abs(mx::subtract(ys, yfull)));

    // 3. qwen4_swiglu_bf16 with MTP shared_ff=512
    std::vector<float> guv(1024);
    for (size_t i = 0; i < guv.size(); ++i) guv[i] = std::sin(0.017f * float(i)) * 0.5f;
    auto gu_f32 = mx::array(guv.data(), {1, 1024}, mx::float32);
    auto sw_bf = qwen4_swiglu_bf16(mx::astype(gu_f32, mx::bfloat16));
    auto g = mx::slice(gu_f32, {0, 0}, {1, 512});
    auto u = mx::slice(gu_f32, {0, 512}, {1, 1024});
    auto sw_ref = mx::multiply(mx::multiply(g, mx::sigmoid(g)), u);
    auto esw = mx::max(mx::abs(mx::subtract(mx::astype(sw_bf, mx::float32), sw_ref)));

    mx::eval(ec_bf, ec_q4, es, esw);
    if (ec_bf.item<float>() >= 1e-4f) std::fprintf(stderr, "ec_bf=%g\n", ec_bf.item<float>());
    if (ec_q4.item<float>() >= 1e-1f) std::fprintf(stderr, "ec_q4=%g\n", ec_q4.item<float>());
    check(ec_bf.item<float>() < 1e-4f, "concat_cols_f32");
    check(ec_q4.item<float>() < 1e-1f, "concat_cols_mxfp4");
    check(es.item<float>() < 1e-4f, "slice_rows_mxfp4");
    check(esw.item<float>() < 2e-2f, "swiglu_bf16_512");

    // 4. qwen4_read_draft_vocab round-trip
    const auto dv_path = std::filesystem::temp_directory_path() / "tqllm_test_draft_vocab.txt";
    {
        std::ofstream out(dv_path);
        out << "llama-mtp-vocab-v1 248320 4\n2 9 17 29\n";
    }
    const auto loaded_ids = qwen4_read_draft_vocab(dv_path.string(), 248320);
    std::filesystem::remove(dv_path);
    check(loaded_ids == keep_ids, "read_draft_vocab");

    // 5. dflash_kv_heads / dflash_qkv_heads device-pos vs host-pos parity
    auto kn = mx::ones({128}, mx::float32);
    auto qn = mx::ones({128}, mx::float32);
    auto kv_in = mx::astype(mx::random::normal({4, 2 * 2 * 128}), mx::bfloat16);
    auto qkv_in = mx::astype(mx::random::normal({8, (16 + 2 * 2) * 128}), mx::bfloat16);
    auto pos_dev = mx::array(37, mx::int32);
    auto [kh, vh] = dflash_kv_heads(kv_in, kn, 2, 37, 1e-6f, 1e7f);
    auto [kd, vd] = dflash_kv_heads(kv_in, kn, 2, pos_dev, 1e-6f, 1e7f);
    auto [qh, kh2, vh2] = dflash_qkv_heads(qkv_in, qn, kn, 16, 2, 37, 1e-6f, 1e7f);
    auto [qd, kd2, vd2] = dflash_qkv_heads(qkv_in, qn, kn, 16, 2, pos_dev, 1e-6f, 1e7f);
    mx::eval({kh, vh, kd, vd, qh, kh2, vh2, qd, kd2, vd2});
    check(mx::array_equal(kh, kd).item<bool>() && mx::array_equal(vh, vd).item<bool>(), "dflash_kv_heads_dev_pos");
    check(mx::array_equal(qh, qd).item<bool>() && mx::array_equal(kh2, kd2).item<bool>() &&
              mx::array_equal(vh2, vd2).item<bool>(), "dflash_qkv_heads_dev_pos");

    // 6. qwen4_moe_grouped_u8 parity vs qwen4_moe_gu + qwen4_moe_down_combine
    const int E = 32, K = 512, O_mid = 512, topk = 8, n_tok = 8;
    auto mk_bank = [&](int rows, int cols, const std::string& mode, int group) {
        auto w = mx::astype(mx::multiply(mx::random::normal({E, rows, cols}), mx::array(0.05f)), mx::bfloat16);
        auto q = mx::quantize(w, group, 4, mode);
        mx::eval(q);
        std::optional<mx::array> bi = mode == "affine" ? std::optional<mx::array>(q[2]) : std::nullopt;
        return Qwen4ExpertBank{q[0], q[1], bi, group, 4, mode, 0, 0, 0, rows, cols};
    };
    auto x8 = mx::random::normal({n_tok, K}), sh8 = mx::random::normal({n_tok, K}), sw8 = mx::ones({n_tok, 1});
    std::vector<uint32_t> idv(size_t(n_tok * topk));
    for (int t = 0; t < n_tok; ++t)
        for (int s = 0; s < topk; ++s) idv[size_t(t * topk + s)] = uint32_t((t * 3 + s) % E);
    auto ids8 = mx::array(idv.data(), {n_tok, topk}, mx::uint32);
    auto wts8 = mx::full({n_tok, topk}, 0.125f, mx::float32);
    for (const auto& [md, grp] : std::vector<std::pair<std::string, int>>{{"mxfp4", 32}, {"affine", 64}}) {
        auto gb = mk_bank(O_mid, K, md, grp), ub = mk_bank(O_mid, K, md, grp), db = mk_bank(K, O_mid, md, grp);
        auto ref = qwen4_moe_down_combine(qwen4_moe_gu(x8, ids8, gb, ub), ids8, wts8, db, sh8, sw8);
        auto got = qwen4_moe_grouped_u8(x8, ids8, wts8, gb, ub, db, sh8, sw8);
        auto diff = mx::max(mx::abs(mx::subtract(ref, got)));
        mx::eval(diff);
        check(diff.item<float>() < 1e-5f, ("moe_grouped_u8_" + md).c_str());
        if (m5_matrix_unit() && md == "mxfp4") {
            qwen4_pack_nax_experts(gb, true);
            qwen4_pack_nax_experts(ub, true);
            qwen4_pack_nax_experts(db, true);
            auto gn = qwen4_moe_nax_prefill(x8, ids8, wts8, gb, ub, db, sh8, sw8);
            auto d2 = mx::max(mx::abs(mx::subtract(ref, gn)));
            mx::eval(d2);
            check(d2.item<float>() < 5e-2f, "moe_nax_prefill_n8");
        }
    }
}

}  // namespace

// PLE host table: rows read ahead by prefetch() are served from the row cache, bit for bit equal to a cold gather.
// After the prefetch the files are closed, so a gather of the prefetched ids that still read the disk would throw.
void test_ple_prefetch() {
    namespace fs = std::filesystem;
    const int cols = 128, rows = 4096;
    const size_t wb = cols / 2, sb = cols / 32;
    const auto path = fs::temp_directory_path() / "tqllm_ple_prefetch_test.bin";
    {
        std::ofstream f(path, std::ios::binary);
        uint32_t h = 2463534242u;
        std::vector<uint8_t> buf(size_t(rows) * (wb + sb));
        for (size_t i = 0; i < size_t(rows) * wb; ++i) { h ^= h << 13; h ^= h >> 17; h ^= h << 5; buf[i] = uint8_t(h); }
        for (size_t i = 0; i < size_t(rows) * sb; ++i) buf[size_t(rows) * wb + i] = uint8_t(120 + i % 12);
        f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    }
    auto make = [&](HostMlxRowTable& t) {
        auto fd = std::make_shared<HostMlxRowTable::SharedFd>();
        fd->fd = ::open(path.c_str(), O_RDONLY);
        t.fds = {fd};
        HostMlxRowTable::Shard sh;
        sh.row_end = rows; sh.w_fd = fd->fd; sh.s_fd = fd->fd; sh.w_off = 0; sh.s_off = uint64_t(rows) * wb;
        t.shards = {sh};
        t.total_rows = rows; t.cols = cols; t.group = 32; t.mxfp4 = true; t.w_row_bytes = wb; t.s_row_bytes = sb;
    };
    std::vector<uint32_t> ids;
    std::vector<int32_t> ids_i;
    for (int i = 0; i < 256; ++i) { ids.push_back(uint32_t((i * 7919) % rows)); ids_i.push_back(int32_t(ids.back())); }
    HostMlxRowTable cold, warm;
    make(cold); make(warm);
    auto a = cold.gather(ids);
    warm.ensure_cache();
    std::thread th([&] { warm.prefetch(ids_i); });
    th.join();
    for (auto& sh : warm.shards) sh.w_fd = sh.s_fd = -1;   // no disk reads past this point
    bool ok = true;
    try {
        auto b = warm.gather(ids);
        ok = mx::array_equal(a, b).item<bool>();
    } catch (const std::exception&) { ok = false; }
    std::printf("ple prefetch: 256 rows served from the row cache, equal to a cold gather %d\n", int(ok));
    check(ok, "ple_prefetch_cache_equal");
    fs::remove(path);
}

void test_m3_attn_and_hc_ops() {
    auto bf = [](const mx::array& a) { return mx::astype(mx::astype(a, mx::bfloat16), mx::float32); };
    // 1. qwen4_attn_prep (q_mode = 0 and 1, FP16/BF16 all) + qwen4_attn_gate (5D out, FP16/BF16 all, out_fp16)
    {
        const int m = 19, heads = 16, kvh = 2, gqa = 8, hd = 256, rot = 64;
        const int mp = ((m + 7) / 8) * 8;
        const int qdim = heads * 2 * hd, kdim = kvh * hd, all_cols = qdim + 2 * kdim;
        std::vector<float> all_v(size_t(m) * all_cols), qn_v(hd), kn_v(hd), out_v(size_t(heads) * m * hd);
        for (size_t i = 0; i < all_v.size(); ++i) all_v[i] = std::sin(0.017f * float(i % 997)) * 0.8f;
        for (int i = 0; i < hd; ++i) {
            qn_v[i] = 1.0f + 0.1f * std::cos(0.05f * float(i));
            kn_v[i] = 1.0f + 0.1f * std::sin(0.07f * float(i));
        }
        for (size_t i = 0; i < out_v.size(); ++i) out_v[i] = std::cos(0.013f * float(i % 883)) * 0.7f;
        auto all_f32 = mx::array(all_v.data(), {m, all_cols}, mx::float32);
        auto qnw = mx::array(qn_v.data(), {hd}, mx::float32);
        auto knw = mx::array(kn_v.data(), {hd}, mx::float32);
        auto out4_f32 = mx::array(out_v.data(), {1, heads, m, hd}, mx::float32);
        auto out5_f32 = mx::contiguous(mx::transpose(mx::reshape(out4_f32, {1, kvh, gqa, m, hd}), {0, 1, 3, 2, 4}));
        const int off = 128;
        auto pos_scalar = mx::array(&off, {1}, mx::int32);
        std::vector<int32_t> pos_vec(m);
        for (int i = 0; i < m; ++i) pos_vec[i] = off + (i / 2);
        auto pos_per_row_arr = mx::array(pos_vec.data(), {m}, mx::int32);

        for (mx::Dtype all_dt : {mx::float16, mx::bfloat16}) {
            auto all_in = mx::astype(all_f32, all_dt);
            auto all_in_f32 = mx::astype(all_in, mx::float32);
            for (bool per_row : {false, true}) {
                const auto& pos = per_row ? pos_per_row_arr : pos_scalar;
                auto [q0, k0, v0] = qwen4_attn_prep(all_in, qnw, knw, pos, per_row, heads, kvh, hd, rot, 10000000.0f, 1e-6f, 0);
                auto [q1, k1, v1] = qwen4_attn_prep(all_in, qnw, knw, pos, per_row, heads, kvh, hd, rot, 10000000.0f, 1e-6f, 1);
                check(q0.dtype() == mx::float32 && q0.shape() == mx::Shape{1, heads, m, hd}, "m3_prep_q0_shape");
                check(q1.dtype() == mx::bfloat16 && q1.shape() == mx::Shape{1, kvh, mp, gqa, hd}, "m3_prep_q1_shape");
                auto q0_as_q1 = mx::astype(mx::transpose(mx::reshape(q0, {1, kvh, gqa, m, hd}), {0, 1, 3, 2, 4}), mx::bfloat16);
                auto q1_active = mx::slice(q1, {0, 0, 0, 0, 0}, {1, kvh, m, gqa, hd});
                auto q1_pad = mx::slice(q1, {0, 0, m, 0, 0}, {1, kvh, mp, gqa, hd});
                auto pad_max = mx::max(mx::abs(mx::astype(q1_pad, mx::float32)));
                mx::eval(q0_as_q1, q1_active, pad_max);
                check(mx::array_equal(q1_active, q0_as_q1).item<bool>(), "m3_prep_q1_active_eq");
                check(pad_max.item<float>() == 0.0f, "m3_prep_q1_pad_zero");
                check(mx::array_equal(k1, k0).item<bool>() && mx::array_equal(v1, v0).item<bool>(), "m3_prep_kv_eq");

                // Also verify q0 against MLX reference on the same FP16/BF16-cast input
                auto pos_ref = per_row ? pos_per_row_arr : mx::add(mx::arange(m, mx::int32), mx::array(off, mx::int32));
                auto qg = mx::reshape(mx::slice(all_in_f32, {0, 0}, {m, qdim}), {m, heads, 2 * hd});
                auto qr_ref = mx::transpose(mx::reshape(bf(mx::fast::rms_norm(mx::slice(qg, {0, 0, 0}, {m, heads, hd}), qnw, 1e-6f)), {1, m, heads, hd}), {0, 2, 1, 3});
                qr_ref = bf(mx::transpose(mx::fast::rope(mx::transpose(qr_ref, {2, 1, 0, 3}), rot, false, 10000000.0f, 1.0f, pos_ref), {2, 1, 0, 3}));
                auto step = mx::power(mx::array(2.0f), mx::subtract(mx::floor(mx::log2(mx::maximum(mx::abs(qr_ref), mx::array(1.0f)))), mx::array(7.0f)));
                const float qsteps = mx::max(mx::divide(mx::abs(mx::subtract(q0, qr_ref)), step)).item<float>();
                check(qsteps <= 1.0f, "m3_prep_q0_vs_ref");
            }
            auto qg_all = mx::reshape(mx::slice(all_in_f32, {0, 0}, {m, qdim}), {m, heads, 2 * hd});
            auto gate_sig = mx::sigmoid(mx::slice(qg_all, {0, 0, hd}, {m, heads, 2 * hd}));
            for (mx::Dtype out_dt : {mx::float32, mx::float16, mx::bfloat16}) {
                auto out4 = mx::astype(out4_f32, out_dt);
                auto out5 = mx::astype(out5_f32, out_dt);
                auto g_ref = mx::reshape(bf(mx::multiply(mx::reshape(mx::transpose(mx::astype(out4, mx::float32), {0, 2, 1, 3}), {m, heads, hd}), gate_sig)),
                                         {m, heads * hd});
                for (bool out_fp16 : {false, true}) {
                    auto got5 = qwen4_attn_gate(out5, all_in, heads, hd, out_fp16);
                    auto got4 = qwen4_attn_gate(out4, all_in, heads, hd, out_fp16);
                    check(got5.dtype() == (out_fp16 ? mx::float16 : mx::float32) && got5.shape() == mx::Shape{m, heads * hd},
                          "m3_attn_gate_5d_shape");
                    check(mx::array_equal(got5, got4).item<bool>(), "m3_attn_gate_5d_eq_4d");
                    auto eg = mx::max(mx::abs(mx::subtract(mx::astype(got5, mx::float32), g_ref)));
                    mx::eval(eg);
                    check(eg.item<float>() < 2e-2f, "m3_attn_gate_5d_ref");
                }
            }
        }
    }

    // 2. qwen4_hc_combine_norm at n < 16 and n >= 16, H = 64 and H = 2048 vs scalar FP32 reference
    for (int h : {64, 2048}) {
        for (int n : {3, 19, 32}) {
            const int c = 4;
            const float eps = 1e-6f;
            std::vector<float> rv(size_t(n) * c * h), bv(size_t(n) * h), iv(size_t(n) * c), gv(size_t(c) * h);
            for (size_t i = 0; i < rv.size(); ++i) rv[i] = std::sin(0.019f * float(i % 1021)) * 0.6f;
            for (size_t i = 0; i < bv.size(); ++i) bv[i] = std::cos(0.023f * float(i % 991)) * 0.4f;
            for (size_t i = 0; i < iv.size(); ++i) iv[i] = 0.3f * std::sin(0.11f * float(i)) - 0.5f;
            for (size_t i = 0; i < gv.size(); ++i) gv[i] = 0.9f + 0.15f * std::cos(0.07f * float(i));

            std::vector<float> ref_r(rv.size()), ref_n(rv.size());
            for (int t = 0; t < n; ++t) {
                for (int s = 0; s < c; ++s) {
                    const float sc = 2.0f / (1.0f + std::exp(-iv[size_t(t) * c + s] / float(c)));
                    double ss = 0.0;
                    for (int j = 0; j < h; ++j) {
                        const float rn = rv[(size_t(t) * c + s) * h + j] + bv[size_t(t) * h + j] * sc;
                        ref_r[(size_t(t) * c + s) * h + j] = rn;
                        ss += double(rn) * rn;
                    }
                    const float inv = 1.0f / std::sqrt(float(ss / double(h)) + eps);
                    for (int j = 0; j < h; ++j) {
                        ref_n[(size_t(t) * c + s) * h + j] =
                            ref_r[(size_t(t) * c + s) * h + j] * inv * gv[size_t(s) * h + j];
                    }
                }
            }

            auto r = mx::array(rv.data(), {n, c, h}, mx::float32);
            auto b = mx::array(bv.data(), {n, h}, mx::float32);
            auto inj = mx::array(iv.data(), {n, c}, mx::float32);
            auto g = mx::array(gv.data(), {c, h}, mx::float32);
            auto [yr32, yn32] = qwen4_hc_combine_norm(r, b, inj, g, eps, 0, false);
            check(yr32.dtype() == mx::float32 && yn32.dtype() == mx::float32, "m3_hc_comb_norm_f32_dt");
            check(max_diff(yr32, ref_r) < 1e-5f, "m3_hc_comb_norm_r_f32");
            check(max_diff(yn32, ref_n) < 1e-5f, "m3_hc_comb_norm_n_f32");

            auto ulp_err = [](const mx::array& got, const mx::array& ref_f32, mx::Dtype dt) -> std::pair<float, float> {
                const float mant_bits = dt == mx::bfloat16 ? 7.0f : 10.0f;
                auto gf = mx::astype(got, mx::float32);
                auto diff = mx::abs(mx::subtract(gf, ref_f32));
                auto step = mx::power(mx::array(2.0f),
                    mx::subtract(mx::floor(mx::log2(mx::maximum(mx::abs(ref_f32), mx::array(1e-4f)))),
                                 mx::array(mant_bits)));
                auto md = mx::max(diff);
                auto mu = mx::max(mx::divide(diff, step));
                mx::eval(md, mu);
                return {md.item<float>(), mu.item<float>()};
            };

            for (mx::Dtype in_dt : {mx::float16, mx::bfloat16}) {
                auto r_in = mx::astype(r, in_dt);
                auto b_in = mx::astype(b, in_dt);
                auto r_in_f32 = mx::astype(r_in, mx::float32);
                auto b_in_f32 = mx::astype(b_in, mx::float32);
                auto [ref_r_in, ref_n_in] = qwen4_hc_combine_norm(r_in_f32, b_in_f32, inj, g, eps, 0, false);
                mx::eval(ref_r_in, ref_n_in);
                for (int yn_mode : {1, 2}) {
                    const mx::Dtype yn_dt = yn_mode == 1 ? mx::float16 : mx::bfloat16;
                    for (bool yr_bf16 : {false, true}) {
                        auto [yr, yn] = qwen4_hc_combine_norm(r_in, b_in, inj, g, eps, yn_mode, yr_bf16);
                        check(yr.dtype() == (yr_bf16 ? mx::bfloat16 : mx::float32), "m3_hc_comb_norm_yr_dt");
                        check(yn.dtype() == yn_dt, "m3_hc_comb_norm_yn_dt");
                        if (yr_bf16) {
                            auto [md, mu] = ulp_err(yr, ref_r_in, mx::bfloat16);
                            if (mu > 1.01f) {
                                std::fprintf(stderr, "m3_hc_comb_norm_r_lp h=%d n=%d in=%s yr_bf16=1 max_diff=%g max_ulps=%.3f\n",
                                             h, n, in_dt == mx::float16 ? "f16" : "bf16", md, mu);
                            }
                            check(mu <= 1.01f, "m3_hc_comb_norm_r_lp");
                        } else {
                            auto md = mx::max(mx::abs(mx::subtract(yr, ref_r_in)));
                            mx::eval(md);
                            const float d = md.item<float>();
                            if (d >= 1e-5f) {
                                std::fprintf(stderr, "m3_hc_comb_norm_r_lp h=%d n=%d in=%s yr_bf16=0 max_diff=%g\n",
                                             h, n, in_dt == mx::float16 ? "f16" : "bf16", d);
                            }
                            check(d < 1e-5f, "m3_hc_comb_norm_r_lp");
                        }
                        auto [md_n, mu_n] = ulp_err(yn, ref_n_in, yn_dt);
                        if (mu_n > 1.01f) {
                            std::fprintf(stderr, "m3_hc_comb_norm_n_lp h=%d n=%d in=%s yn=%s max_diff=%g max_ulps=%.3f\n",
                                         h, n, in_dt == mx::float16 ? "f16" : "bf16",
                                         yn_mode == 1 ? "f16" : "bf16", md_n, mu_n);
                        }
                        check(mu_n <= 1.01f, "m3_hc_comb_norm_n_lp");
                    }
                }
            }
        }
    }
}

void test_m2_moe_nax_int8_and_invariance() {
    if (!m5_matrix_unit()) return;
    const int En = 16, On = 512, Kn = 2048, topk = 8;
    auto make_bank = [&](int e, int rows, int cols, int group, const std::string& mode, float seed) -> Qwen4ExpertBank {
        std::vector<float> raw(size_t(e) * rows * cols);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = std::sin(seed * float((i % 997) + 1)) * 0.35f;
        auto bf = mx::astype(mx::array(raw.data(), {e, rows, cols}, mx::float32), mx::bfloat16);
        auto q = mx::quantize(bf, group, 4, mode);
        mx::eval(q);
        std::optional<mx::array> bi = mode == "affine" ? std::optional<mx::array>(q[2]) : std::nullopt;
        Qwen4ExpertBank bank{q[0], q[1], bi, group, 4, mode, 0, 0, 0, rows, cols};
        qwen4_pack_nax_experts(bank, true);
        return bank;
    };

    for (const auto& [mode, gs] : std::vector<std::pair<std::string, int>>{{"mxfp4", 32}, {"affine", 64}}) {
        auto gb = make_bank(En, On, Kn, gs, mode, 0.13f);
        auto ub = make_bank(En, On, Kn, gs, mode, 0.29f);
        auto db = make_bank(En, Kn, On, gs, mode, 0.41f);

        // 1. #163 row-invariance: qwen4_moe_nax_gu, qwen4_moe_nax_down_combine (n=1 == row t of n=8, 16)
        //    and qwen4_moe_nax_grouped accuracy vs n=1 + repeatability
        for (int n : {8, 16}) {
            std::vector<float> xv(size_t(n) * Kn), shv(size_t(n) * Kn), wtv(size_t(n) * topk, 1.0f / float(topk)), swv(n);
            std::vector<uint32_t> idv(size_t(n) * topk);
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.03f * float(i % 2048)) * 0.5f;
            for (size_t i = 0; i < shv.size(); ++i) shv[i] = std::cos(0.02f * float(i % 2048)) * 0.2f;
            for (int t = 0; t < n; ++t) {
                swv[t] = 0.25f + 0.05f * float(t % 5);
                for (int k = 0; k < topk; ++k) idv[size_t(t) * topk + k] = uint32_t((t * 3 + k * 2) % En);
            }
            auto x = mx::array(xv.data(), {n, Kn}, mx::float32);
            auto sh = mx::array(shv.data(), {n, Kn}, mx::float32);
            auto ids = mx::array(idv.data(), {n, topk}, mx::uint32);
            auto wts = mx::array(wtv.data(), {n, topk}, mx::float32);
            auto sw = mx::array(swv.data(), {n, 1}, mx::float32);

            auto gu_n = qwen4_moe_nax_gu(x, ids, gb, ub);
            auto dn_n = qwen4_moe_nax_down_combine(gu_n, ids, wts, db, sh, sw);
            auto gr_a = qwen4_moe_nax_grouped(x, ids, wts, gb, ub, db, sh, sw);
            auto gr_b = qwen4_moe_nax_grouped(x, ids, wts, gb, ub, db, sh, sw);
            mx::eval(gu_n, dn_n, gr_a, gr_b);
            check(mx::array_equal(gr_a, gr_b).item<bool>(), "moe_nax_grouped_repeat");

            bool gu_inv = true, dn_inv = true;
            for (int t = 0; t < n; ++t) {
                auto gu_1 = qwen4_moe_nax_gu(mx::slice(x, {t, 0}, {t + 1, Kn}),
                                             mx::slice(ids, {t, 0}, {t + 1, topk}), gb, ub);
                auto dn_1 = qwen4_moe_nax_down_combine(gu_1, mx::slice(ids, {t, 0}, {t + 1, topk}),
                                                       mx::slice(wts, {t, 0}, {t + 1, topk}), db,
                                                       mx::slice(sh, {t, 0}, {t + 1, Kn}),
                                                       mx::slice(sw, {t, 0}, {t + 1, 1}));
                gu_inv = gu_inv && mx::array_equal(gu_1, mx::slice(gu_n, {t, 0, 0}, {t + 1, topk, On})).item<bool>();
                dn_inv = dn_inv && mx::array_equal(dn_1, mx::slice(dn_n, {t, 0}, {t + 1, Kn})).item<bool>();
            }
            check(gu_inv, "moe_nax_gu_row_invariance");
            check(dn_inv, "moe_nax_down_combine_row_invariance");

            auto g_diff = mx::max(mx::abs(mx::subtract(gr_a, dn_n)));
            auto g_peak = mx::max(mx::abs(dn_n));
            mx::eval(g_diff, g_peak);
            const float g_rel = g_diff.item<float>() / std::max(g_peak.item<float>(), 1e-6f);
            check(g_rel < 5e-3f, "moe_nax_grouped_vs_n1");
        }

        // Disjoint-expert #163 bit-exact row-invariance for qwen4_moe_nax_grouped (cnt==1, n=2 vs n=8, 16)
        {
            const int Ed = 128, kd = 4;
            auto dgb = make_bank(Ed, On, Kn, gs, mode, 0.17f);
            auto dub = make_bank(Ed, On, Kn, gs, mode, 0.23f);
            auto ddb = make_bank(Ed, Kn, On, gs, mode, 0.37f);
            std::vector<float> xv(16 * Kn), shv(16 * Kn), wtv(16 * kd, 0.25f), swv(16, 0.5f);
            std::vector<uint32_t> idv(16 * kd);
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.05f * float(i % 1024)) * 0.4f;
            for (size_t i = 0; i < shv.size(); ++i) shv[i] = std::cos(0.03f * float(i % 1024)) * 0.2f;
            for (int i = 0; i < 16 * kd; ++i) idv[size_t(i)] = uint32_t(i);
            auto x = mx::array(xv.data(), {16, Kn}, mx::float32);
            auto sh = mx::array(shv.data(), {16, Kn}, mx::float32);
            auto ids = mx::array(idv.data(), {16, kd}, mx::uint32);
            auto wts = mx::array(wtv.data(), {16, kd}, mx::float32);
            auto sw = mx::array(swv.data(), {16, 1}, mx::float32);
            auto g2 = qwen4_moe_nax_grouped(mx::slice(x, {0, 0}, {2, Kn}), mx::slice(ids, {0, 0}, {2, kd}),
                                            mx::slice(wts, {0, 0}, {2, kd}), dgb, dub, ddb,
                                            mx::slice(sh, {0, 0}, {2, Kn}), mx::slice(sw, {0, 0}, {2, 1}));
            auto g8 = qwen4_moe_nax_grouped(mx::slice(x, {0, 0}, {8, Kn}), mx::slice(ids, {0, 0}, {8, kd}),
                                            mx::slice(wts, {0, 0}, {8, kd}), dgb, dub, ddb,
                                            mx::slice(sh, {0, 0}, {8, Kn}), mx::slice(sw, {0, 0}, {8, 1}));
            auto g16 = qwen4_moe_nax_grouped(x, ids, wts, dgb, dub, ddb, sh, sw);
            mx::eval(g2, g8, g16);
            check(mx::array_equal(g2, mx::slice(g8, {0, 0}, {2, Kn})).item<bool>() &&
                  mx::array_equal(g2, mx::slice(g16, {0, 0}, {2, Kn})).item<bool>(),
                  "moe_nax_grouped_cnt1_row_invariance");
        }
    }

    // 2. #163 n=1 vs n=8 row-invariance for nax_affine_col and nax_affine_hc_up_mix (mxfp4 & affine)
    {
        const int hc = 4, H = 2048, K_up = 256, n = 8;
        std::vector<float> xv(size_t(n) * hc * H), lv(size_t(n) * K_up), uv(size_t(hc) * H * K_up);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.03f * float(i % 2048)) * 0.4f;
        for (size_t i = 0; i < lv.size(); ++i) lv[i] = std::cos(0.07f * float(i % 512)) * 0.5f;
        for (size_t i = 0; i < uv.size(); ++i) uv[i] = std::sin(0.05f * float(i % 1024)) * 0.3f;
        auto x3 = mx::array(xv.data(), {n, hc, H}, mx::float32);
        auto low_f32 = mx::array(lv.data(), {n, K_up}, mx::float32);
        for (const auto& [mode, gs] : std::vector<std::pair<std::string, int>>{{"mxfp4", 32}, {"affine", 64}}) {
            auto qu = mx::quantize(mx::array(uv.data(), {hc * H, K_up}, mx::bfloat16), gs, 4, mode);
            mx::eval(qu);
            Qwen4Matrix up{qu[0], qu[1], qu.size() > 2 ? std::optional<mx::array>(qu[2]) : std::nullopt, gs, 4, mode, std::nullopt};
            if (!qwen4_maybe_nax(up, false)) continue;
            for (mx::Dtype ldt : {mx::float32, mx::float16, mx::bfloat16}) {
                auto low = mx::astype(low_f32, ldt);
                auto col8 = nax_affine_col(*up.nax, low, false, 0);
                auto mix8 = nax_affine_hc_up_mix(*up.nax, x3, low);
                auto [d32_8, d16_8] = nax_affine_hc_up_mix_dual(*up.nax, x3, low);
                mx::eval(col8, mix8, d32_8, d16_8);
                bool col_inv = true, mix_inv = true, dual_inv = true;
                for (int t = 0; t < n; ++t) {
                    auto lt = mx::slice(low, {t, 0}, {t + 1, K_up});
                    auto xt = mx::slice(x3, {t, 0, 0}, {t + 1, hc, H});
                    auto col1 = nax_affine_col(*up.nax, lt, false, 0);
                    auto mix1 = nax_affine_hc_up_mix(*up.nax, xt, lt);
                    auto [d32_1, d16_1] = nax_affine_hc_up_mix_dual(*up.nax, xt, lt);
                    col_inv = col_inv && mx::array_equal(col1, mx::slice(col8, {t, 0}, {t + 1, hc * H})).item<bool>();
                    mix_inv = mix_inv && mx::array_equal(mix1, mx::slice(mix8, {t, 0}, {t + 1, H})).item<bool>();
                    dual_inv = dual_inv && mx::array_equal(d32_1, mx::slice(d32_8, {t, 0}, {t + 1, H})).item<bool>() &&
                               mx::array_equal(d16_1, mx::slice(d16_8, {t, 0}, {t + 1, H})).item<bool>();
                }
                check(col_inv, "m2_nax_col_n1_n8_inv");
                check(mix_inv, "m2_nax_hc_up_mix_n1_n8_inv");
                check(dual_inv, "m2_nax_hc_up_mix_dual_n1_n8_inv");

                for (int om : {0, 1, 2}) {
                    auto mm8 = nax_affine_matmul(*up.nax, low, om == 2, false, om);
                    auto ref8 = nax_affine_matmul(*up.nax, mx::astype(low, mx::float16), om == 2, false, om);
                    mx::eval(mm8, ref8);
                    bool mm_inv = mx::array_equal(mm8, ref8).item<bool>();
                    for (int t = 0; t < n; ++t) {
                        auto mm1 = nax_affine_matmul(*up.nax, mx::slice(low, {t, 0}, {t + 1, K_up}), om == 2, false, om);
                        mx::eval(mm1);
                        mm_inv = mm_inv && mx::array_equal(mm1, mx::slice(mm8, {t, 0}, {t + 1, hc * H})).item<bool>();
                    }
                    check(mm_inv, "m2a_nax_mm_xmode_omode_n1_n8_inv");
                }
            }
            // M2a: nax_affine_hc_down_inject accuracy vs qwen4_hc_down_inject + n=1 vs n=8/20 bit-equality
            const int n20 = 20, K_di = hc * H, hc_low = K_up;
            std::vector<float> fv(size_t(n20) * K_di), dv(size_t(hc_low + hc) * K_di);
            for (size_t i = 0; i < fv.size(); ++i) fv[i] = std::sin(0.017f * float(i % 4093)) * 0.35f;
            for (size_t i = 0; i < dv.size(); ++i) dv[i] = std::cos(0.023f * float(i % 2039)) * 0.25f;
            auto flat20 = mx::array(fv.data(), {n20, K_di}, mx::float32);
            auto qd = mx::quantize(mx::array(dv.data(), {hc_low + hc, K_di}, mx::bfloat16), gs, 4, mode);
            mx::eval(qd);
            Qwen4Matrix di_mat{qd[0], qd[1], qd.size() > 2 ? std::optional<mx::array>(qd[2]) : std::nullopt, gs, 4, mode, std::nullopt};
            std::optional<NaxAffine> di_nax;
            if (m5_matrix_unit()) {
                di_nax = (mode == "mxfp4") ? nax_mxfp4_from_quantized_padded(qd[0], qd[1], 64)
                                           : nax_affine_from_quantized_padded(qd[0], qd[1], qd[2], gs, 64);
            }
            if (di_nax) {
                auto flat8 = mx::slice(flat20, {0, 0}, {8, K_di});
                auto [ref_l, ref_i] = qwen4_hc_down_inject(flat8, di_mat, hc, hc_low, false);
                auto [got_l, got_i] = nax_affine_hc_down_inject(*di_nax, flat8, hc, hc_low, false, true);
                auto err_l = mx::max(mx::abs(mx::subtract(got_l, ref_l)));
                auto err_i = mx::max(mx::abs(mx::subtract(got_i, ref_i)));
                mx::eval(err_l, err_i);
                check(err_l.item<float>() < 0.08f && err_i.item<float>() < 0.15f, ("m2a_nax_hc_di_acc_" + mode).c_str());
                for (mx::Dtype fdt : {mx::float32, mx::float16, mx::bfloat16}) {
                    auto f_in = mx::astype(flat20, fdt);
                    for (int m_test : {8, 20}) {
                        auto fm = mx::slice(f_in, {0, 0}, {m_test, K_di});
                        auto [l_m, i_m] = nax_affine_hc_down_inject(*di_nax, fm, hc, hc_low, true, true);
                        mx::eval(l_m, i_m);
                        bool di_inv = true;
                        for (int t = 0; t < m_test; ++t) {
                            auto [l_1, i_1] = nax_affine_hc_down_inject(*di_nax, mx::slice(f_in, {t, 0}, {t + 1, K_di}), hc, hc_low, true, true);
                            mx::eval(l_1, i_1);
                            di_inv = di_inv && mx::array_equal(l_1, mx::slice(l_m, {t, 0}, {t + 1, hc_low})).item<bool>() &&
                                     mx::array_equal(i_1, mx::slice(i_m, {t, 0}, {t + 1, hc})).item<bool>();
                        }
                        check(di_inv, ("m2a_nax_hc_di_inv_" + mode + "_m" + std::to_string(m_test)).c_str());
                    }
                }
            }
        }
    }
}

static void test_route_groups() {
    for (int n : {1, 8, 16, 17, 31, 32, 33, 56, 63, 64, 65, 128}) {
        for (int spread : {1, 3, 11, 256}) {
            std::vector<uint32_t> ids(n);
            std::vector<std::vector<int>> slots;
            std::vector<int> group(256, -1);
            for (int i = 0; i < n; ++i) {
                const int e = 255 - (i * 37 % spread);
                ids[i] = e;
                if (group[e] < 0 || slots[group[e]].size() == 16) {
                    group[e] = int(slots.size());
                    slots.emplace_back();
                }
                slots[group[e]].push_back(i);
            }
            auto gr = qwen4_moe_route_groups(mx::array(ids.data(), {n}, mx::uint32), n, true);
            mx::eval(gr);
            check(gr[3].item<uint32_t>() == slots.size(), "route group count");
            for (size_t u = 0; u < slots.size(); ++u) {
                check(gr[0].data<uint32_t>()[u] == ids[slots[u][0]], "route expert order");
                check(gr[1].data<uint32_t>()[u] == slots[u].size(), "route group length");
                for (size_t j = 0; j < slots[u].size(); ++j)
                    check(gr[2].data<uint32_t>()[16 * u + j] == uint32_t(slots[u][j]), "route slot order");
            }
        }
    }
}

static void test_q4d_accept_step() {
    if (!m5_matrix_unit()) return;
    const mx::array z(0.0f);
    auto dummy_mat = [&]() { return Qwen4Matrix{z, std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt}; };
    auto dummy_bank = [&]() {
        return Qwen4ExpertBank{z, std::nullopt, std::nullopt, 0, 0, "", 0, 0, 0, 0, 0, std::nullopt, std::nullopt, std::nullopt};
    };
    auto make_lw = [&](bool full_attn) {
        return LayerWeights{
            .full_attn = full_attn,
            .hc_attn_norm = z, .hc_ffn_norm = z,
            .hc_attn_down = dummy_mat(), .hc_attn_up = dummy_mat(), .hc_attn_inject = dummy_mat(),
            .hc_ffn_down = dummy_mat(), .hc_ffn_up = dummy_mat(), .hc_ffn_inject = dummy_mat(),
            .router = dummy_mat(),
            .shared_gate_inp = dummy_mat(), .shared_gate = dummy_mat(), .shared_up = dummy_mat(), .shared_down = dummy_mat(),
            .exps_gate = dummy_bank(), .exps_up = dummy_bank(), .exps_down = dummy_bank(),
        };
    };

    std::vector<LayerWeights> lw;
    lw.push_back(make_lw(false));
    lw.push_back(make_lw(false));
    lw.push_back(make_lw(true));

    const int kh = 4, vh = 8, dk = 128, dv = 128, n_rows = 8;
    const int conv_hist = 3, conv_w = 32, ple_hist = 9, ple_w = 64;
    const int start = 12, cap = 64;

    auto make_f32 = [](mx::Shape sh, float seed, float scale = 0.3f) {
        size_t tot = 1;
        for (int d : sh) tot *= size_t(d);
        std::vector<float> v(tot);
        for (size_t i = 0; i < tot; ++i) v[i] = std::sin(seed + 0.037f * float(i)) * scale;
        auto a = mx::array(v.data(), sh, mx::float32);
        mx::eval(a);
        return std::pair<mx::array, std::vector<float>>{a, std::move(v)};
    };

    std::vector<Cache> before(3);
    std::vector<PrefixTape> tapes(3);
    std::vector<std::vector<float>> prev_conv(2), cur_conv(2), prev_st(2), t_keys(2), t_decay(2), t_deltas(2);
    for (int l = 0; l < 2; ++l) {
        auto [pc, pcv] = make_f32({conv_hist, conv_w}, 0.7f * float(l + 1));
        auto [cc, ccv] = make_f32({n_rows, conv_w}, 1.9f * float(l + 1));
        auto [st, stv] = make_f32({1, vh, dv, dk}, 2.3f * float(l + 1), 0.1f);
        auto [ky, kyv] = make_f32({1, n_rows, kh, dk}, 3.1f * float(l + 1), 0.15f);
        auto [dl, dlv] = make_f32({n_rows, vh, dv}, 4.3f * float(l + 1), 0.15f);
        std::vector<float> dcv(size_t(n_rows) * vh);
        for (size_t i = 0; i < dcv.size(); ++i) dcv[i] = 0.7f + 0.25f * std::cos(0.11f * float(i + l * 17));
        auto dc = mx::array(dcv.data(), {1, n_rows, vh}, mx::float32);
        mx::eval(dc);
        before[size_t(l)].state = st;
        tapes[size_t(l)].conv_prev = pc;
        tapes[size_t(l)].conv_rows = cc;
        tapes[size_t(l)].keys = ky;
        tapes[size_t(l)].decay = dc;
        tapes[size_t(l)].deltas = dl;
        prev_conv[size_t(l)] = std::move(pcv);
        cur_conv[size_t(l)] = std::move(ccv);
        prev_st[size_t(l)] = std::move(stv);
        t_keys[size_t(l)] = std::move(kyv);
        t_decay[size_t(l)] = std::move(dcv);
        t_deltas[size_t(l)] = std::move(dlv);
    }
    auto [pp, ppv] = make_f32({ple_hist, ple_w}, 5.5f);
    auto [pr, prv] = make_f32({n_rows, ple_w}, 6.7f);
    tapes[1].ple_prev = pp;
    tapes[1].ple_rows = pr;

    auto run_case = [&](const std::vector<int32_t>& rows, bool compact_kv, const char* tag) {
        std::vector<Cache> caches = before;
        std::vector<std::optional<mx::array>> kv_k(3), kv_v(3), kv_idx(3);
        auto [k_f, _kf] = make_f32({1, 2, cap, 256}, 7.1f);
        auto [v_f, _vf] = make_f32({1, 2, cap, 256}, 8.3f);
        auto [i_f, _if] = make_f32({1, 1, cap, 128}, 9.7f);
        kv_k[2] = mx::astype(k_f, mx::bfloat16);
        kv_v[2] = mx::astype(v_f, mx::bfloat16);
        kv_idx[2] = mx::astype(i_f, mx::float16);
        mx::eval(*kv_k[2], *kv_v[2], *kv_idx[2]);
        auto snap_u16 = [](const mx::array& a) {
            auto v = mx::contiguous(mx::view(a, mx::uint16));
            mx::eval(v);
            const uint16_t* p = v.data<uint16_t>();
            return std::vector<uint16_t>(p, p + v.size());
        };
        auto orig_k = snap_u16(*kv_k[2]);
        auto orig_v = snap_u16(*kv_v[2]);
        auto orig_idx = snap_u16(*kv_idx[2]);

        bool ok = q4d_accept_step(lw, before, tapes, caches, kv_k, kv_v, kv_idx, rows, start, conv_hist, kh, vh, 1, ple_hist, compact_kv);
        check(ok, (std::string("q4d_accept_step_") + tag).c_str());
        if (!ok) return;
        mx::eval(*caches[0].conv, *caches[0].state, *caches[1].conv, *caches[1].state, *caches[1].ple_conv);
        if (compact_kv) mx::eval(*kv_k[2], *kv_v[2], *kv_idx[2]);

        const int cnt = int(rows.size());
        check(caches[2].kv_len == start + cnt, (std::string("q4d_accept_kv_len_") + tag).c_str());

        auto check_conv = [&](const mx::array& got, const std::vector<float>& prev, const std::vector<float>& cur,
                              int hist, int width, const char* what) {
            std::vector<float> ref(size_t(hist) * width);
            for (int r = 0; r < hist; ++r) {
                const int pos = cnt + r;
                const float* src = (pos < hist) ? (prev.data() + size_t(pos) * width)
                                                : (cur.data() + size_t(rows[size_t(pos - hist)]) * width);
                std::copy(src, src + width, ref.data() + size_t(r) * width);
            }
            check(max_diff(got, ref) < 1e-6f, (std::string(what) + "_" + tag).c_str());
        };
        for (int l = 0; l < 2; ++l) {
            check_conv(*caches[size_t(l)].conv, prev_conv[size_t(l)], cur_conv[size_t(l)], conv_hist, conv_w, "q4d_accept_conv");
            std::vector<float> ref_st = prev_st[size_t(l)];
            for (int ri = 0; ri < cnt; ++ri) {
                const int r = rows[size_t(ri)];
                for (int h = 0; h < vh; ++h) {
                    const int k_h = h % kh;
                    const float g = t_decay[size_t(l)][size_t(r) * vh + h];
                    const float* kp = t_keys[size_t(l)].data() + (size_t(r) * kh + k_h) * dk;
                    const float* dp = t_deltas[size_t(l)].data() + (size_t(r) * vh + h) * dv;
                    float* sp = ref_st.data() + size_t(h) * dv * dk;
                    for (int row = 0; row < dv; ++row) {
                        const float d = dp[row];
                        float* sr = sp + size_t(row) * dk;
                        for (int col = 0; col < dk; ++col) sr[col] = sr[col] * g + d * kp[col];
                    }
                }
            }
            check(max_diff(*caches[size_t(l)].state, ref_st) < 1e-5f, (std::string("q4d_accept_state_") + tag).c_str());
        }
        check_conv(*caches[1].ple_conv, ppv, prv, ple_hist, ple_w, "q4d_accept_ple");

        if (compact_kv) {
            auto check_u16 = [&](const mx::array& got, const std::vector<uint16_t>& orig, int heads, int dim, const char* what) {
                auto g16 = mx::contiguous(mx::view(got, mx::uint16));
                mx::eval(g16);
                const uint16_t* gp = g16.data<uint16_t>();
                const uint16_t* op = orig.data();
                bool exact = true;
                for (int h = 0; h < heads && exact; ++h) {
                    for (int s = 0; s < start && exact; ++s) {
                        const size_t off = (size_t(h) * cap + s) * dim;
                        for (int d = 0; d < dim; ++d)
                            if (gp[off + d] != op[off + d]) { exact = false; break; }
                    }
                    for (int i = 0; i < cnt && exact; ++i) {
                        const size_t dst = (size_t(h) * cap + start + i) * dim;
                        const size_t src = (size_t(h) * cap + start + rows[size_t(i)]) * dim;
                        for (int d = 0; d < dim; ++d)
                            if (gp[dst + d] != op[src + d]) { exact = false; break; }
                    }
                }
                check(exact, (std::string(what) + "_" + tag).c_str());
            };
            check_u16(*kv_k[2], orig_k, 2, 256, "q4d_accept_kv_k");
            check_u16(*kv_v[2], orig_v, 2, 256, "q4d_accept_kv_v");
            check_u16(*kv_idx[2], orig_idx, 1, 128, "q4d_accept_kv_idx");
        }
    };

    run_case({0, 1}, false, "prefix_short");
    run_case({0, 1, 2, 3, 4}, false, "prefix_long");
    run_case({0, 2, 5, 6}, true, "branch_compact");
}

static void test_qwen4_slice_prefix() {
    if (!m5_matrix_unit()) return;
    const int V = 256, K = 128, P = 128, M = 4;
    std::vector<float> wv(size_t(V) * K), xv(size_t(M) * K);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(0.051f * float(i)) * 0.4f;
    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(0.073f * float(i)) * 0.5f;
    auto q = mx::quantize(mx::astype(mx::array(wv.data(), {V, K}, mx::float32), mx::bfloat16), 64, 4, "affine");
    auto nax = nax_affine_from_quantized(q[0], q[1], q[2], 64);
    mx::eval(nax.words, nax.scales, nax.biases);
    Qwen4Matrix full{q[0], q[1], q[2], 64, 4, "affine", std::nullopt, nax};
    auto pref = qwen4_slice_prefix(full, P);
    check(pref.has_value() && pref->nax.has_value() && pref->nax->rows == P, "slice_prefix_nax");
    if (!pref || !pref->nax) return;
    qwen4_eval_matrix(*pref);
    check(pref->nax->words.data<uint32_t>() == nax.words.data<uint32_t>(), "slice_prefix_zero_copy");
    auto x = mx::astype(mx::array(xv.data(), {M, K}, mx::float32), mx::bfloat16);
    auto y_full = mx::slice(qwen4_linear_bf16(full, x), {0, 0}, {M, P});
    auto y_pref = qwen4_linear_bf16(*pref, x);
    auto diff = mx::max(mx::abs(mx::subtract(mx::astype(y_full, mx::float32), mx::astype(y_pref, mx::float32))));
    mx::eval(diff);
    check(diff.item<float>() == 0.0f, "slice_prefix_exact_match");
}

static void test_copy_odds_reset() {
    CopyOdds odds;
    const double prior = odds.chance(12);
    for (int i = 0; i < 40; ++i) odds.record(12, 5, false);
    check(odds.chance(12) > prior + 0.1, "copy_odds_adapts");
    odds.reset();
    check(odds.chance(12) == prior, "copy_odds_resets_prior");
}

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_copy_odds_reset();
    test_hc();
    test_ple();
    test_route_groups();
    test_moe_topk();
    test_gdn_perm();
    test_fused_moe();
    test_nax_mxfp4();
    test_gdn_sigmoid_gate();
    test_exact_attn_gqa8();
    test_fused_hc();
    test_combine_norm_and_router();
    test_wave4_bf16_kernels();
    test_mtp_helpers();
    test_ple_prefetch();
    test_m3_attn_and_hc_ops();
    test_m2_moe_nax_int8_and_invariance();
    test_q4d_accept_step();
    test_qwen4_slice_prefix();
    if (failures) {
        std::fprintf(stderr, "mlx_qwen4_ops: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("MLX_QWEN4_OPS_PASS\n");
    return 0;
}
