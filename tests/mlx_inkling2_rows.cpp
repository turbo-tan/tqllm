// Row invariance of the Inkling-2 decode / verify products (inkling2_rows.hpp): row j of an 8-row call must equal the
// 1-row call on that row bit for bit (the spec == plain contract), and each product must match MLX's within rounding.
// MLX's own products fail the first check (gemv vs gemm, qmv vs sorted gather_qmm): printed as the reason for the kernels.
#include "inkling2_rows.hpp"
#include "inkling2_nax.hpp"
#include "inkling2_mlx_ops.hpp"
#include "mlx_floatx.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
namespace mx = mlx::core;
using namespace tqllm::mlx_backend;
namespace {
int failures = 0;
bool same_bits(const mx::array& a, const mx::array& b) {
    auto x = mx::contiguous(a), y = mx::contiguous(b);
    mx::eval({x, y});
    return x.nbytes() == y.nbytes() && std::memcmp(x.data<void>(), y.data<void>(), x.nbytes()) == 0;
}
double rel(const mx::array& a, const mx::array& b) {
    auto d = mx::astype(mx::subtract(mx::astype(a, mx::float32), mx::astype(b, mx::float32)), mx::float32);
    auto e = mx::sqrt(mx::divide(mx::sum(mx::square(d)), mx::add(mx::sum(mx::square(mx::astype(b, mx::float32))), mx::array(1e-30f))));
    return e.item<float>();
}
mx::array row(const mx::array& x, int r) { return mx::slice(x, {r, 0}, {r + 1, x.shape(1)}); }
void check(const char* what, bool ok, double err, double tol) {
    const bool pass = ok && err <= tol;
    std::printf("%s %s row_invariant %d rel_vs_mlx %.3g (tol %.3g)\n", pass ? "PASS" : "FAIL", what, int(ok), err, tol);
    failures += !pass;
}
}  // namespace
int main() {
    mx::set_default_device(mx::Device::gpu);
    mx::random::seed(3);
    const int n = 8, K = 2304, O = 1152;
    auto x = mx::astype(mx::random::normal({n, K}), mx::bfloat16);
    {   // dense BF16
        auto w = mx::astype(mx::multiply(mx::random::normal({O, K}), mx::array(0.02f)), mx::bfloat16);
        auto all = inkling2_rows_linear(x, w);
        bool inv = true;
        for (int r = 0; r < n; ++r) inv = inv && same_bits(row(all, r), inkling2_rows_linear(row(x, r), w));
        check("linear_bf16", inv, rel(all, mx::matmul(x, mx::transpose(w))), 1e-2);
        bool mlx_inv = true;
        auto ref = mx::matmul(x, mx::transpose(w));
        for (int r = 0; r < n; ++r) mlx_inv = mlx_inv && same_bits(row(ref, r), mx::matmul(row(x, r), mx::transpose(w)));
        std::printf("INFO mlx matmul row_invariant %d\n", int(mlx_inv));
    }
    {   // a narrow product (a controller's down product, 64 x 4608): K split over simdgroups
        auto xn = mx::astype(mx::random::normal({n, 4608}), mx::bfloat16);
        auto w = mx::astype(mx::multiply(mx::random::normal({64, 4608}), mx::array(0.02f)), mx::bfloat16);
        auto all = inkling2_rows_linear(xn, w);
        bool inv = true;
        for (int r = 0; r < n; ++r) inv = inv && same_bits(row(all, r), inkling2_rows_linear(row(xn, r), w));
        check("linear_narrow_split", inv, rel(all, mx::matmul(xn, mx::transpose(w))), 1e-2);
    }
    {   // dense F32 (the router)
        auto w = mx::multiply(mx::random::normal({128, K}), mx::array(0.02f));
        auto xf = mx::astype(x, mx::float32);
        auto all = inkling2_rows_linear(xf, w);
        bool inv = true;
        for (int r = 0; r < n; ++r) inv = inv && same_bits(row(all, r), inkling2_rows_linear(row(xf, r), w));
        check("linear_f32", inv, rel(all, mx::matmul(xf, mx::transpose(w))), 1e-5);
    }
    for (int bits : {8, 4}) {  // dense affine (--exact off)
        auto w = mx::astype(mx::multiply(mx::random::normal({O, K}), mx::array(0.02f)), mx::bfloat16);
        auto q = mx::quantize(w, 64, bits);
        auto all = inkling2_rows_affine(x, q[0], q[1], q[2], 64, bits);
        bool inv = true;
        for (int r = 0; r < n; ++r) inv = inv && same_bits(row(all, r), inkling2_rows_affine(row(x, r), q[0], q[1], q[2], 64, bits));
        check(bits == 8 ? "affine8" : "affine4", inv, rel(all, mx::quantized_matmul(x, q[0], q[1], q[2], true, 64, bits)), 1e-2);
    }
    for (int bits : {4, 8}) {  // routed experts, 8 tokens x 8 experts out of 32, sorted by expert
        const int E = 32, topk = 8, I = 576, D = 1152;
        auto codes = mx::astype(mx::random::randint(0, 256, {E, 2 * I, D * bits / 8}), mx::uint8);
        if (bits == 8) codes = mx::bitwise_and(codes, mx::array(uint8_t(0xf7)));  // no E4M3 NaN codes (0x7f, 0xff)
        auto scales = mx::astype(mx::random::randint(bits == 4 ? 0x30 : 120, bits == 4 ? 0x40 : 128, {E, 2 * I, D / (bits == 4 ? 16 : 32)}), mx::uint8);
        std::optional<mx::array> outer;
        if (bits == 4) outer = mx::full({E}, 0.5f, mx::float32);
        FloatxExperts gu(codes, scales, outer, bits);
        auto xe = mx::astype(mx::random::normal({n, D}), mx::bfloat16);
        std::vector<uint32_t> ids;
        for (int t = 0; t < n; ++t) for (int k = 0; k < topk; ++k) ids.push_back(uint32_t((t * 3 + k * 5) % E));
        auto idarr = mx::array(ids.data(), {n, topk}, mx::uint32);
        {
        const int impl = 0;
        auto block = [&](const mx::array& xs, const mx::array& route) {
            const int P = route.size();
            auto sorting = inkling2_pair_sort(route);
            auto sorted = mx::reshape(mx::slice(sorting, {0, 0}, {1, P}), {P});
            auto token = mx::reshape(mx::slice(sorting, {1, 0}, {2, P}), {P});
            auto restore = mx::reshape(mx::slice(sorting, {2, 0}, {3, P}), {P});
            auto y = inkling2_rows_experts(xs, token, sorted, gu.codes, gu.scales, gu.global, bits);
            return mx::take(y, restore, 0);  // route order [P, 2I]
        };
        auto all = block(xe, idarr);
        bool inv = true;
        for (int t = 0; t < n; ++t) {
            auto one = block(row(xe, t), mx::slice(idarr, {t, 0}, {t + 1, topk}));
            inv = inv && same_bits(mx::slice(all, {t * topk, 0}, {(t + 1) * topk, 2 * I}), one);
        }
        auto ref = mx::reshape(mx::squeeze(gu(mx::reshape(xe, {n, 1, 1, D}), idarr), 2), {n * topk, 2 * I});
        if (impl == 0) {  // gather_qmm unsorted (each token-expert pair a matrix-vector product): the decode path at n rows
            bool ginv = true;
            for (int t = 0; t < n; ++t) {
                auto one = mx::reshape(mx::squeeze(gu(mx::reshape(row(xe, t), {1, 1, 1, D}), mx::slice(idarr, {t, 0}, {t + 1, topk})), 2), {topk, 2 * I});
                ginv = ginv && same_bits(mx::slice(ref, {t * topk, 0}, {(t + 1) * topk, 2 * I}), one);
            }
            check(bits == 4 ? "gather_qmm_unsorted_nvfp4" : "gather_qmm_unsorted_mxfp8", ginv, 0.0, 1.0);
        }
        check(bits == 4 ? "experts_nvfp4" : "experts_mxfp8", inv, rel(all, ref), 1e-2);
        }
        // the fused capped SwiGLU against the same math on the unfused rows
        auto sorting = inkling2_pair_sort(idarr);
        const int P = n * topk;
        auto sorted = mx::reshape(mx::slice(sorting, {0, 0}, {1, P}), {P});
        auto token = mx::reshape(mx::slice(sorting, {1, 0}, {2, P}), {P});
        auto raw = mx::astype(inkling2_rows_experts(xe, token, sorted, gu.codes, gu.scales, gu.global, bits), mx::float32);
        auto g = mx::slice(raw, {0, 0}, {P, 2 * I}, {1, 2}), u = mx::slice(raw, {0, 1}, {P, 2 * I}, {1, 2});
        const float gc = 4.f, uc = 25.f;
        auto act = mx::multiply(mx::multiply(mx::multiply(mx::tanh(mx::divide(g, mx::array(gc))), mx::array(gc)), mx::sigmoid(g)),
                                mx::multiply(mx::tanh(mx::divide(u, mx::array(uc))), mx::array(uc)));
        auto fused = inkling2_rows_experts(xe, token, sorted, gu.codes, gu.scales, gu.global, bits, true, gc, uc);
        check(bits == 4 ? "swiglu_nvfp4" : "swiglu_mxfp8", true, rel(fused, act), 1e-2);
        if (inkling2_m5_nax()) {
            // M5 matrix-unit experts: accuracy vs MLX and bit-for-bit row invariance (1 vs 8 rows)
            auto run_nax = [&](const mx::array& xs, const mx::array& route, bool sw) {
                const int Pr = int(route.size());
                auto grp = inkling2_expert_groups(route);
                mx::array y = bits == 4
                    ? inkling2_nax_experts_nvfp4(xs, pack_nvfp4_nax(gu.codes, gu.scales, *gu.global), grp[0], grp[1], grp[2], grp[3], Pr, sw, gc, uc, true)
                    : inkling2_nax_experts_mxfp8(xs, pack_mxfp8_nax(gu.codes, gu.scales), grp[0], grp[1], grp[2], grp[3], Pr, sw, gc, uc, true);
                return mx::take(y, grp[4], 0);
            };
            auto all_nax = run_nax(xe, idarr, false);
            bool inv_nax = true;
            for (int t = 0; t < n; ++t) {
                auto one = run_nax(row(xe, t), mx::slice(idarr, {t, 0}, {t + 1, topk}), false);
                inv_nax = inv_nax && same_bits(mx::slice(all_nax, {t * topk, 0}, {(t + 1) * topk, 2 * I}), one);
            }
            auto ref_nax = mx::reshape(mx::squeeze(gu(mx::reshape(xe, {n, 1, 1, D}), idarr), 2), {n * topk, 2 * I});
            check(bits == 4 ? "nax_experts_nvfp4" : "nax_experts_mxfp8", inv_nax, rel(all_nax, ref_nax), 1.5e-2);
            auto all_sw = run_nax(xe, idarr, true);
            auto ref_sw = mx::take(act, mx::reshape(mx::slice(sorting, {2, 0}, {3, P}), {P}), 0);
            check(bits == 4 ? "nax_swiglu_nvfp4" : "nax_swiglu_mxfp8", true, rel(all_sw, ref_sw), 2e-2);
        }
    }
    if (inkling2_m5_nax()) {
        auto w4 = mx::astype(mx::multiply(mx::random::normal({O, K}), mx::array(0.02f)), mx::bfloat16);
        auto q4 = mx::quantize(w4, 64, 4);
        auto n4 = pack_affine4_nax(q4[0], q4[1], q4[2]);
        auto all4 = inkling2_nax_affine4(x, n4);
        bool inv4 = true;
        for (int r = 0; r < n; ++r) inv4 = inv4 && same_bits(row(all4, r), inkling2_nax_affine4(row(x, r), n4));
        check("nax_affine4", inv4, rel(all4, mx::quantized_matmul(x, q4[0], q4[1], q4[2], true, 64, 4)), 1e-2);
        auto am_got = inkling2_nax_affine4_argmax(x, n4, O - 7);
        auto am_ref = mx::astype(mx::argmax(mx::slice(all4, {0, 0}, {n, O - 7}), -1), mx::uint32);
        check("nax_affine4_argmax", same_bits(am_got, am_ref), 0.0, 1.0);
        auto [t16_ids, t16_vals] = inkling2_nax_affine4_top16(x, n4, O - 7);
        auto all4_f = mx::contiguous(mx::astype(all4, mx::float32));
        auto t16_ic = mx::contiguous(t16_ids);
        auto t16_vc = mx::contiguous(t16_vals);
        mx::eval({all4_f, t16_ic, t16_vc});
        bool t16_ok = true;
        const float* af = all4_f.data<float>();
        const uint32_t* gi = t16_ic.data<uint32_t>();
        const float* gv = t16_vc.data<float>();
        const int Vtest = O - 7;
        for (int r = 0; r < n; ++r) {
            std::vector<int> ord(static_cast<size_t>(Vtest));
            for (int c = 0; c < Vtest; ++c) ord[size_t(c)] = c;
            std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(), [&](int a, int b) {
                const float va = af[size_t(r) * O + a], vb = af[size_t(r) * O + b];
                return va != vb ? va > vb : a < b;
            });
            for (int k = 0; k < 16; ++k) {
                if (gi[size_t(r) * 16 + k] != uint32_t(ord[size_t(k)]) || gv[size_t(r) * 16 + k] != af[size_t(r) * O + ord[size_t(k)]])
                    t16_ok = false;
            }
        }
        check("nax_affine4_top16", t16_ok, 0.0, 1.0);
        auto nb = pack_bf16_nax(w4);
        auto allb = inkling2_nax_bf16(x, nb);
        bool invb = true;
        for (int r = 0; r < n; ++r) invb = invb && same_bits(row(allb, r), inkling2_nax_bf16(row(x, r), nb));
        auto nb_slice = nb.slice_rows(64, O - 64);
        invb = invb && same_bits(mx::slice(allb, {0, 64}, {n, O}), inkling2_nax_bf16(x, nb_slice));
        check("nax_bf16", invb, rel(allb, mx::matmul(x, mx::transpose(w4))), 1e-2);
        {   // nax_head6_argmax: exact match to full BF16 head (including tie-breaking and row-invariance)
            const int Vh = 505, Dh = 256;
            auto xh = mx::astype(mx::random::normal({n, Dh}), mx::bfloat16);
            auto wh = mx::astype(mx::multiply(mx::random::normal({512, Dh}), mx::array(0.05f)), mx::bfloat16);
            // force a tie between row 7 and row 100
            wh = mx::slice_update(wh, mx::slice(wh, {7, 0}, {8, Dh}), {100, 0}, {101, Dh});
            auto wf = mx::astype(wh, mx::float32);
            auto q6 = mx::quantize(wf, 64, 6);
            auto s16 = mx::astype(q6[1], mx::float16), b16 = mx::astype(q6[2], mx::float16);
            auto w_hat = mx::astype(mx::astype(mx::dequantize(q6[0], s16, b16, 64, 6), mx::float16), mx::float32);
            auto err = mx::subtract(wf, w_hat);
            auto bnd = mx::add(mx::multiply(mx::sqrt(mx::sum(mx::square(err), -1)), mx::array(1.0f + 2e-4f)),
                               mx::multiply(mx::sqrt(mx::sum(mx::square(wf), -1)), mx::array(1.5e-3f)));
            auto nh6 = pack_affine6_nax(q6[0], s16, b16);
            auto got_h6 = inkling2_nax_head6_argmax(xh, wh, nh6, bnd, Vh, 30.0f);
            bool inv_h6 = true;
            for (int r = 0; r < n; ++r)
                inv_h6 = inv_h6 && same_bits(mx::slice(got_h6, {r}, {r + 1}),
                                             inkling2_nax_head6_argmax(row(xh, r), wh, nh6, bnd, Vh, 30.0f));
            // exact BF16 reference with tanh softcap
            auto ref_dots = mx::astype(mx::matmul(mx::astype(xh, mx::float32), mx::transpose(mx::slice(wf, {0, 0}, {Vh, Dh}))), mx::bfloat16);
            auto ref_cap = mx::multiply(mx::array(30.0f), mx::tanh(mx::divide(mx::astype(ref_dots, mx::float32), mx::array(30.0f))));
            auto ref_h6 = mx::astype(mx::argmax(ref_cap, -1), mx::uint32);
            check("nax_head6_argmax", inv_h6 && same_bits(got_h6, ref_h6), 0.0, 1.0);
        }
        auto q8 = mx::quantize(w4, 64, 8);
        auto n8 = pack_affine8_nax(q8[0], q8[1], q8[2]);
        auto all8 = inkling2_nax_affine8(x, n8);
        bool inv8 = true;
        for (int r = 0; r < n; ++r) inv8 = inv8 && same_bits(row(all8, r), inkling2_nax_affine8(row(x, r), n8));
        check("nax_affine8", inv8, rel(all8, mx::quantized_matmul(x, q8[0], q8[1], q8[2], true, 64, 8)), 1e-2);
    }
    {   // fused controller down + fg and fused attn_gate (row-invariant)
        auto h = mx::random::normal({n, K});
        auto msg = mx::random::normal({n, K});
        auto dw = mx::astype(mx::multiply(mx::random::normal({64, 2 * K}), mx::array(0.02f)), mx::bfloat16);
        auto low = inkling2_ctrl_down(h, msg, dw);
        bool inv_d = true;
        for (int r = 0; r < n; ++r) inv_d = inv_d && same_bits(row(low, r), inkling2_ctrl_down(row(h, r), row(msg, r), dw));
        auto ref_both = mx::concatenate({inkling2_norm(h, std::nullopt, mx::float32), inkling2_norm(msg, std::nullopt, mx::float32)}, -1);
        auto ref_low = mx::astype(inkling2_rows_linear(ref_both, dw), mx::float32);
        check("ctrl_down", inv_d, rel(low, ref_low), 1e-3);

        auto fgw = mx::astype(mx::multiply(mx::random::normal({2 * K, 64}), mx::array(0.02f)), mx::bfloat16);
        auto fg = inkling2_ctrl_fg(low, fgw);
        bool inv_fg = true;
        for (int r = 0; r < n; ++r) inv_fg = inv_fg && same_bits(row(fg, r), inkling2_ctrl_fg(row(low, r), fgw));
        auto ref_fg = mx::matmul(low, mx::transpose(mx::astype(fgw, mx::float32)));
        check("ctrl_fg", inv_fg, rel(fg, ref_fg), 1e-5);

        auto att = mx::astype(mx::random::normal({1, 24, n, 128}), mx::bfloat16);
        auto g = mx::astype(mx::random::normal({n, 24 * 128}), mx::bfloat16);
        auto ag = inkling2_attn_gate(att, g);
        auto ref_ag = mx::astype(mx::multiply(mx::astype(mx::reshape(mx::transpose(mx::reshape(att, {24, n, 128}), {1, 0, 2}), {n, 24 * 128}), mx::float32),
                                              mx::sigmoid(mx::astype(g, mx::float32))), mx::bfloat16);
        check("attn_gate", true, rel(ag, ref_ag), 1e-3);
    }
    {   // attention: a verify block of 8 rows vs each row as a decode step over its own cache view (window trimmed)
        const int H = 24, G = 8, HD = 128, DR = 16, E = 1024, window = 1024;
        // full = 2: 509 keys before the block, so a decode step's span is 2 chunks (one fused kernel) and the block's 3
        // (chunk kernel + merge kernel): both must give the same bits
        for (int full : {0, 1, 2}) {
            const int before = full == 2 ? 509 : 1500, start0 = 0;  // keys already cached at positions 0 .. before - 1
            const int S = before + n;
            auto zero = mx::zeros({1, G, 1, HD}, mx::bfloat16);  // the cache's zero sink row after the last key
            auto keys = mx::concatenate({mx::astype(mx::random::normal({1, G, S, HD}), mx::bfloat16), zero}, 2);
            auto vals = mx::concatenate({mx::astype(mx::random::normal({1, G, S, HD}), mx::bfloat16), zero}, 2);
            auto q = mx::astype(mx::multiply(mx::random::normal({1, H, n, HD}), mx::array(0.3f)), mx::bfloat16);
            auto relv = mx::astype(mx::random::normal({n, H, DR}), mx::float32);
            auto proj = mx::astype(mx::multiply(mx::random::normal({DR, E}), mx::array(0.2f)), mx::bfloat16);
            auto sinks = mx::astype(mx::random::normal({n, H}), mx::bfloat16);
            const int win = full ? 0 : window;
            auto all = inkling2_rows_attention(q, keys, vals, relv, proj, sinks, before, start0, S, win, 1.f / std::sqrt(float(HD)));
            bool inv = true;
            for (int r = 0; r < n; ++r) {
                // decode step r: the cache holds positions up to before + r, trimmed to the window (MlxKvCache)
                const int end = before + r + 1, start = win ? std::max(0, end - win) : 0;
                auto kv = mx::slice(keys, {0, 0, start, 0}, {1, G, end + 1, HD}), vv = mx::slice(vals, {0, 0, start, 0}, {1, G, end + 1, HD});
                auto one = inkling2_rows_attention(mx::slice(q, {0, 0, r, 0}, {1, H, r + 1, HD}), kv, vv,
                                                   mx::slice(relv, {r, 0, 0}, {r + 1, H, DR}), proj, mx::slice(sinks, {r, 0}, {r + 1, H}),
                                                   before + r, start, end - start, win, 1.f / std::sqrt(float(HD)));
                inv = inv && same_bits(mx::slice(all, {0, 0, r, 0}, {1, H, r + 1, HD}), one);
            }
            // reference: the bias by distance, the mask kernel and MLX's attention
            auto bias = mx::matmul(mx::astype(relv, mx::bfloat16), proj);  // [n, H, E]
            auto mask = inkling2_mask(bias, sinks, before, start0, S, win);
            auto ref = inkling2_sink_attention(q, keys, vals, mask, 1.f / std::sqrt(float(HD)));
            check(full == 2 ? "attention_full_two_kernels" : full ? "attention_full" : "attention_window", inv, rel(all, ref), 2e-2);
        }
        // Tree attention & tree conv exactness: a 12-node branching tree must match sequential path execution bit for bit
        {
            const int M = 12, before = 300;
            const int par[M] = {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7};
            int dep[M]; int32_t anc[M * 8]; int32_t cp[M * 3];
            for (int r = 0; r < M; ++r) {
                dep[r] = par[r] < 0 ? 0 : dep[par[r]] + 1;
                for (int d = 0; d < 8; ++d) anc[r * 8 + d] = par[r] < 0 ? (d == 0 ? 0 : -1) : (d < dep[r] ? anc[par[r] * 8 + d] : (d == dep[r] ? r : -1));
                if (par[r] < 0) { cp[r * 3] = -3; cp[r * 3 + 1] = -2; cp[r * 3 + 2] = -1; }
                else { cp[r * 3] = cp[par[r] * 3 + 1]; cp[r * 3 + 1] = cp[par[r] * 3 + 2]; cp[r * 3 + 2] = par[r]; }
            }
            auto td = mx::array(dep, {M}, mx::int32), ta = mx::array(anc, {M, 8}, mx::int32), tcp = mx::array(cp, {M, 3}, mx::int32);
            auto zero = mx::zeros({1, G, 1, HD}, mx::bfloat16);
            auto kv_past = mx::astype(mx::random::normal({1, G, before, HD}), mx::bfloat16);
            auto vv_past = mx::astype(mx::random::normal({1, G, before, HD}), mx::bfloat16);
            auto kv_tree = mx::astype(mx::random::normal({1, G, M, HD}), mx::bfloat16);
            auto vv_tree = mx::astype(mx::random::normal({1, G, M, HD}), mx::bfloat16);
            auto keys = mx::concatenate({kv_past, kv_tree, zero}, 2);
            auto vals = mx::concatenate({vv_past, vv_tree, zero}, 2);
            auto q = mx::astype(mx::multiply(mx::random::normal({1, H, M, HD}), mx::array(0.3f)), mx::bfloat16);
            auto relv = mx::astype(mx::random::normal({M, H, DR}), mx::float32);
            auto proj = mx::astype(mx::multiply(mx::random::normal({DR, E}), mx::array(0.2f)), mx::bfloat16);
            auto proj_t = mx::contiguous(mx::transpose(proj));
            auto sinks = mx::astype(mx::random::normal({M, H}), mx::bfloat16);
            auto all = inkling2_rows_attention(q, keys, vals, relv, proj_t, sinks, before, 0, before + M, window,
                                               1.f / std::sqrt(float(HD)), td, ta, true);
            bool tree_attn_ok = true;
            for (int leaf : {8, 9, 10, 11}) {
                std::vector<int> path;
                for (int u = leaf; u >= 0; u = par[u]) path.push_back(u);
                std::reverse(path.begin(), path.end());
                std::vector<int32_t> p32(path.begin(), path.end());
                auto pidx = mx::array(p32.data(), {int(path.size())}, mx::int32);
                auto kp = mx::concatenate({kv_past, mx::take(kv_tree, pidx, 2), zero}, 2);
                auto vp = mx::concatenate({vv_past, mx::take(vv_tree, pidx, 2), zero}, 2);
                auto seq = inkling2_rows_attention(mx::take(q, pidx, 2), kp, vp, mx::take(relv, pidx, 0), proj,
                                                   mx::take(sinks, pidx, 0), before, 0, before + int(path.size()), window,
                                                   1.f / std::sqrt(float(HD)));
                for (size_t j = 0; j < path.size(); ++j)
                    tree_attn_ok = tree_attn_ok && same_bits(mx::slice(all, {0, 0, path[j], 0}, {1, H, path[j] + 1, HD}),
                                                             mx::slice(seq, {0, 0, int(j), 0}, {1, H, int(j) + 1, HD}));
            }
            check("tree_attention_12", tree_attn_ok, 0.0, 1.0);

            auto x_in = mx::astype(mx::random::normal({M, 1024}), mx::bfloat16);
            auto hist = mx::random::normal({3, 1024});
            auto taps = mx::random::normal({1024, 4});
            auto [kt, _n] = inkling2_kv_prep(x_in, hist, taps, std::nullopt, true, 10.f, tcp);
            auto ct = inkling2_conv(x_in, std::nullopt, std::nullopt, hist, taps, std::nullopt, std::nullopt, std::nullopt, tcp)[0];
            bool tree_conv_ok = true;
            for (int leaf : {8, 9, 10, 11}) {
                std::vector<int> path;
                for (int u = leaf; u >= 0; u = par[u]) path.push_back(u);
                std::reverse(path.begin(), path.end());
                std::vector<int32_t> p32(path.begin(), path.end());
                auto xp = mx::take(x_in, mx::array(p32.data(), {int(path.size())}, mx::int32), 0);
                auto [ks, _ns] = inkling2_kv_prep(xp, hist, taps, std::nullopt, true, 10.f);
                auto cs = inkling2_conv(xp, std::nullopt, std::nullopt, hist, taps)[0];
                for (size_t j = 0; j < path.size(); ++j) {
                    tree_conv_ok = tree_conv_ok && same_bits(row(kt, path[j]), row(ks, int(j)));
                    tree_conv_ok = tree_conv_ok && same_bits(row(ct, path[j]), row(cs, int(j)));
                }
            }
            check("tree_conv_12", tree_conv_ok, 0.0, 1.0);
        }
    }
    std::printf("%s\n", failures ? "INKLING2_ROWS FAIL" : "INKLING2_ROWS PASS");
    return failures ? 1 : 0;
}
