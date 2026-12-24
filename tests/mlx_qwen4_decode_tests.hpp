#pragma once

// Decode-specific unit tests included from tests/mlx_qwen4_ops.cpp.
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>
#include "attention_qsa_pf.hpp"
#include "dflash_block_mask.hpp"
#include "qwen4.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_dflash2_metal.hpp"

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

static Qwen4Matrix q4t_mk_q4(int rows, int cols, int g, float seed, bool pad32 = false) {
    std::vector<float> wv(size_t(rows) * cols);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(seed + 0.017f * float(i)) * 0.25f;
    auto q = mx::quantize(mx::astype(mx::array(wv.data(), {rows, cols}, mx::float32), mx::bfloat16), g, 4, "affine");
    mx::eval(q);
    Qwen4Matrix m{q[0], q[1], q[2], g, 4, "affine", std::nullopt};
    if (pad32) m.nax = nax_affine_from_quantized_padded(q[0], q[1], q[2], g, 32);
    else if (rows % 32 == 0) m.nax = nax_affine_from_quantized(q[0], q[1], q[2], g);
    if (m.nax) mx::eval(m.nax->words, m.nax->scales, m.nax->biases);
    return m;
}

static Q4DecodeExpertRef q4t_mk_exp(int E, int rows, int cols, int g, float seed) {
    std::vector<float> wv(size_t(E) * rows * cols);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::cos(seed + 0.013f * float(i)) * 0.15f;
    auto q = mx::quantize(mx::astype(mx::array(wv.data(), {E, rows, cols}, mx::float32), mx::bfloat16), g, 4, "affine");
    mx::eval(q);
    Qwen4ExpertBank bank{q[0], q[1], q[2], g, 4, "affine", 0, 0, 0, rows, cols};
    const bool ok_pack = qwen4_pack_nax_experts(bank, true);
    check(ok_pack, "q4t_pack_exp");
    Q4DecodeExpertRef r;
    r.E = E; r.rows = rows; r.cols = cols; r.group = g; r.mxfp4 = false; r.split = 1;
    if (ok_pack) { r.words = *bank.nax_words; r.scales = *bank.nax_scales; r.biases = *bank.nax_biases; }
    return r;
}

static void test_q4d_hc_low_320() {
    if (!m5_matrix_unit()) return;
    const int H = 512, hc = 4, hc_low = 320, K = hc * H, g = 64;
    const int heads = 4, kvheads = 2, hd = 256, E = 16, topk = 2, ff = 64, V = 64;
    auto di_m = q4t_mk_q4(hc_low + hc, K, g, 0.3f, true);
    auto up_m = q4t_mk_q4(K, hc_low, g, 0.7f, false);
    auto qkv_m = q4t_mk_q4((2 * heads + 2 * kvheads) * hd, H, g, 1.1f);
    auto o_m = q4t_mk_q4(H, heads * hd, g, 1.5f);
    auto rsh_m = q4t_mk_q4(E + 1, H, g, 1.9f, true);
    auto sh_gu = q4t_mk_q4(2 * ff, H, g, 2.3f);
    auto sh_dn = q4t_mk_q4(H, ff, g, 2.7f);
    auto lm_m = q4t_mk_q4(V, H, g, 3.1f);
    auto ones_hc = mx::ones({hc, H}, mx::float32), ones_hd = mx::ones({hd}, mx::float32);
    mx::eval(ones_hc, ones_hd);

    Q4DecodeModelSpec sp{};
    sp.layers = 1; sp.hidden = H; sp.hc = hc; sp.hc_low = hc_low;
    sp.heads = heads; sp.kvheads = kvheads; sp.hd = hd; sp.rot = 64;
    sp.theta = 10000000.0f; sp.eps = 1e-6f;
    sp.kh = 2; sp.vh = 4; sp.dk = 128; sp.dv = 128; sp.conv = 4;
    sp.experts = E; sp.topk = topk; sp.ff_exp = ff; sp.ff_sh = ff; sp.vocab = V;
    sp.dflash_layers = {0}; sp.out_hc_norm = ones_hc;
    sp.out_hc_down = q4d_mat_from(di_m, false); sp.out_hc_up = q4d_mat_from(up_m, false);
    sp.lm_head = q4d_mat_from(lm_m, true);

    Q4DecodeLayerSpec ls{};
    ls.full_attn = true; ls.hc_attn_norm = ones_hc; ls.hc_ffn_norm = ones_hc;
    ls.hc_attn_di = q4d_mat_from(di_m, false); ls.hc_attn_up = q4d_mat_from(up_m, false);
    ls.hc_ffn_di = ls.hc_attn_di; ls.hc_ffn_up = ls.hc_attn_up;
    ls.hc_attn_di_nax = q4d_mat_from(di_m, true); ls.hc_attn_up_nax = q4d_mat_from(up_m, true);
    ls.hc_ffn_di_nax = ls.hc_attn_di_nax; ls.hc_ffn_up_nax = ls.hc_attn_up_nax;
    ls.attn_qkv = q4d_mat_from(qkv_m, true); ls.attn_o = q4d_mat_from(o_m, true);
    ls.attn_q_norm = ones_hd; ls.attn_k_norm = ones_hd;
    ls.router_sh = q4d_mat_from(rsh_m, false);
    ls.shared_gu = q4d_mat_from(sh_gu, true); ls.shared_down = q4d_mat_from(sh_dn, true);
    ls.exps_gate = q4t_mk_exp(E, ff, H, g, 3.5f); ls.exps_up = q4t_mk_exp(E, ff, H, g, 3.9f);
    ls.exps_down = q4t_mk_exp(E, H, ff, g, 4.3f);
    sp.layer_specs.push_back(std::move(ls));

    Qwen4MetalDecodeRunner runner(std::move(sp));
    auto kc = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16), vc = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16);
    mx::eval(kc, vc);
    Q4DecodeStateSlot slot{};
    slot.k_cache = {&kc}; slot.v_cache = {&vc};
    slot.qsa_index = {nullptr}; slot.qsa_blocks = {nullptr};
    slot.qsa_made = {0}; slot.qsa_want = {0}; slot.qsa_sparse = {0};
    slot.gdn_conv = {nullptr}; slot.gdn_state = {nullptr}; slot.gdn_pending = {nullptr};
    slot.head_outside = true;
    runner.prepare_state_buffers(slot, 16);

    for (int m : {12, 13, 16}) {
        std::vector<float> rv(size_t(m) * K);
        for (size_t i = 0; i < rv.size(); ++i) rv[i] = std::sin(0.029f * float(i)) * 0.45f;
        auto res = mx::array(rv.data(), {m, hc, H}, mx::float32);
        auto out = runner.forward(res, slot, 0, nullptr, nullptr, nullptr, true, true, false);
        check(out.dflash_feats.has_value(), "hc_low_320_has_df");
        if (!out.dflash_feats) continue;
        auto got = mx::astype(*out.dflash_feats, mx::float32);
        auto hn = qwen4_hc_norm(res, ones_hc, 1e-6f);
        auto [low, inj] = qwen4_hc_down_inject(mx::reshape(hn, {m, K}), di_m, hc, hc_low);
        auto ref = mx::astype(mx::astype(qwen4_hc_up_mix(hn, low, up_m), mx::bfloat16), mx::float32);
        auto err = mx::max(mx::abs(mx::subtract(got, ref)));
        mx::eval(err);
        const float e = err.item<float>();
        std::printf("hc_low_320 m=%d max_abs=%.6f\n", m, e);
        const std::string tag = "hc_low_320_m" + std::to_string(m);
        check(e < 4e-3f, tag.c_str());
    }
}

static void test_q4d_gdn_inline_replay() {
    if (!m5_matrix_unit()) return;
    const int H = 512, hc = 4, hc_low = 128, K = hc * H, g = 64;
    const int kh = 2, vh = 4, dk = 128, dv = 128, conv = 4, width = (2 * kh + vh) * dk, zwidth = vh * dv;
    const int E = 16, topk = 2, ff = 64, V = 64;
    auto mk_f32 = [](mx::Shape sh, float seed, float scale) {
        size_t n = 1; for (int d : sh) n *= size_t(d);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = std::sin(seed + 0.031f * float(i)) * scale;
        auto a = mx::array(v.data(), sh, mx::float32);
        mx::eval(a);
        return a;
    };
    auto di_m = q4t_mk_q4(hc_low + hc, K, g, 0.2f, true);
    auto up_m = q4t_mk_q4(K, hc_low, g, 0.5f, false);
    auto qkvz_m = q4t_mk_q4(width + zwidth, H, g, 0.9f);
    auto gout_m = q4t_mk_q4(H, zwidth, g, 1.3f);
    auto rsh_m = q4t_mk_q4(E + 1, H, g, 1.7f, true);
    auto sh_gu = q4t_mk_q4(2 * ff, H, g, 2.1f);
    auto sh_dn = q4t_mk_q4(H, ff, g, 2.5f);
    auto lm_m = q4t_mk_q4(V, H, g, 2.9f);
    auto ones_hc = mx::ones({hc, H}, mx::float32);
    auto ab_w = mk_f32({2 * vh, H}, 3.3f, 0.2f);
    auto c1d_w = mk_f32({width, conv}, 3.7f, 0.25f);
    auto a_neg = mx::full({vh}, -0.35f, mx::float32);
    auto dt_b = mk_f32({vh}, 4.1f, 0.3f);
    auto gn_w = mx::ones({dv}, mx::float32);
    mx::eval({ones_hc, a_neg, gn_w});

    Q4DecodeModelSpec sp{};
    sp.layers = 1; sp.hidden = H; sp.hc = hc; sp.hc_low = hc_low;
    sp.heads = 4; sp.kvheads = 2; sp.hd = 256; sp.rot = 64;
    sp.theta = 10000000.0f; sp.eps = 1e-6f;
    sp.kh = kh; sp.vh = vh; sp.dk = dk; sp.dv = dv; sp.conv = conv;
    sp.experts = E; sp.topk = topk; sp.ff_exp = ff; sp.ff_sh = ff; sp.vocab = V;
    sp.out_hc_norm = ones_hc;
    sp.out_hc_down = q4d_mat_from(di_m, false); sp.out_hc_up = q4d_mat_from(up_m, false);
    sp.lm_head = q4d_mat_from(lm_m, true);

    Q4DecodeLayerSpec ls{};
    ls.full_attn = false; ls.hc_attn_norm = ones_hc; ls.hc_ffn_norm = ones_hc;
    ls.hc_attn_di = q4d_mat_from(di_m, false); ls.hc_attn_up = q4d_mat_from(up_m, false);
    ls.hc_ffn_di = ls.hc_attn_di; ls.hc_ffn_up = ls.hc_attn_up;
    ls.hc_attn_di_nax = q4d_mat_from(di_m, true); ls.hc_attn_up_nax = q4d_mat_from(up_m, true);
    ls.hc_ffn_di_nax = ls.hc_attn_di_nax; ls.hc_ffn_up_nax = ls.hc_attn_up_nax;
    ls.gdn_qkvz = q4d_mat_from(qkvz_m, true); ls.gdn_out = q4d_mat_from(gout_m, true);
    ls.gdn_ab_fp32 = ab_w; ls.gdn_conv1d = c1d_w; ls.gdn_a_neg = a_neg;
    ls.gdn_dt_bias = dt_b; ls.gdn_norm = gn_w;
    ls.router_sh = q4d_mat_from(rsh_m, false);
    ls.shared_gu = q4d_mat_from(sh_gu, true); ls.shared_down = q4d_mat_from(sh_dn, true);
    ls.exps_gate = q4t_mk_exp(E, ff, H, g, 4.5f); ls.exps_up = q4t_mk_exp(E, ff, H, g, 4.9f);
    ls.exps_down = q4t_mk_exp(E, H, ff, g, 5.3f);
    sp.layer_specs.push_back(std::move(ls));

    Qwen4MetalDecodeRunner runner(std::move(sp));
    const mx::array z0(0.0f);
    auto dmat = [&]() { return Qwen4Matrix{z0, std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt}; };
    auto dbnk = [&]() { return Qwen4ExpertBank{z0, std::nullopt, std::nullopt, 0, 0, "", 0, 0, 0, 0, 0, std::nullopt, std::nullopt, std::nullopt}; };
    std::vector<LayerWeights> lw;
    lw.push_back(LayerWeights{.full_attn = false, .hc_attn_norm = z0, .hc_ffn_norm = z0,
                              .hc_attn_down = dmat(), .hc_attn_up = dmat(), .hc_attn_inject = dmat(),
                              .hc_ffn_down = dmat(), .hc_ffn_up = dmat(), .hc_ffn_inject = dmat(),
                              .router = dmat(), .shared_gate_inp = dmat(), .shared_gate = dmat(),
                              .shared_up = dmat(), .shared_down = dmat(),
                              .exps_gate = dbnk(), .exps_up = dbnk(), .exps_down = dbnk()});
    lw.push_back(LayerWeights{.full_attn = true, .hc_attn_norm = z0, .hc_ffn_norm = z0,
                              .hc_attn_down = dmat(), .hc_attn_up = dmat(), .hc_attn_inject = dmat(),
                              .hc_ffn_down = dmat(), .hc_ffn_up = dmat(), .hc_ffn_inject = dmat(),
                              .router = dmat(), .shared_gate_inp = dmat(), .shared_gate = dmat(),
                              .shared_up = dmat(), .shared_down = dmat(),
                              .exps_gate = dbnk(), .exps_up = dbnk(), .exps_down = dbnk()});
    auto c0 = mk_f32({conv - 1, width}, 6.1f, 0.3f);
    auto s0 = mk_f32({1, vh, dv, dk}, 6.5f, 0.1f);
    auto res1 = mk_f32({6, hc, H}, 7.1f, 0.4f);
    auto res2 = mk_f32({4, hc, H}, 7.9f, 0.4f);
    auto exact_eq = [](const mx::array& a, const mx::array& b) {
        auto d = mx::max(mx::abs(mx::subtract(a, b)));
        mx::eval(d);
        return d.item<float>() == 0.0f;
    };

    struct Case { bool tree; std::vector<int32_t> parents; std::vector<int32_t> depth; std::vector<std::vector<int32_t>> paths; const char* tag; };
    const std::vector<Case> cases{
        {false, {}, {}, {{0}, {0, 1}, {0, 1, 2}, {0, 1, 2, 3, 4}}, "chain"},
        {true, {-1, 0, 0, 1, 2, 4}, {0, 1, 1, 2, 2, 3}, {{0}, {0, 2}, {0, 2, 4}, {0, 2, 4, 5}}, "tree"},
    };
    const std::vector<int32_t> p2{-1, 0, 0, 2}, d2{0, 1, 1, 2};
    auto p2_a = mx::array(p2.data(), {4}, mx::int32), d2_a = mx::array(d2.data(), {4}, mx::int32);
    auto v2_a = mx::ones({4, 4}, mx::bool_);

    for (const auto& cs : cases) {
        std::optional<mx::array> p1_a, d1_a, v1_a;
        if (cs.tree) {
            p1_a = mx::array(cs.parents.data(), {6}, mx::int32);
            d1_a = mx::array(cs.depth.data(), {6}, mx::int32);
            v1_a = mx::ones({6, 6}, mx::bool_);
        }
        Q4DecodeStateSlot sl1{};
        sl1.k_cache = {nullptr}; sl1.v_cache = {nullptr};
        sl1.qsa_index = {nullptr}; sl1.qsa_blocks = {nullptr};
        sl1.qsa_made = {0}; sl1.qsa_want = {0}; sl1.qsa_sparse = {0};
        sl1.gdn_conv = {&c0}; sl1.gdn_state = {&s0}; sl1.gdn_pending = {nullptr};
        sl1.head_outside = true;
        runner.prepare_state_buffers(sl1, 16);
        auto fo1 = runner.forward(res1, sl1, 0, cs.tree ? &*p1_a : nullptr, cs.tree ? &*d1_a : nullptr,
                                  cs.tree ? &*v1_a : nullptr, true, false, true);
        mx::eval({fo1.logits, fo1.gdn_convs[0], fo1.tape_conv_rows[0], fo1.tape_keys[0], fo1.tape_decay[0], fo1.tape_deltas[0]});

        const int kv_start = 10;
        std::vector<Cache> before(2); before[0].conv = c0; before[0].state = s0; before[1].kv_len = kv_start;
        std::vector<PrefixTape> tapes(2);
        tapes[0].conv_prev = c0; tapes[0].conv_rows = fo1.tape_conv_rows[0];
        tapes[0].keys = fo1.tape_keys[0]; tapes[0].decay = fo1.tape_decay[0]; tapes[0].deltas = fo1.tape_deltas[0];

        for (const auto& rows : cs.paths) {
            const int expect_kv = kv_start + int(rows.size());
            std::vector<Cache> ref_c = before, def_c = before;
            auto kv_buf = mx::zeros({1, 2, 32, 256}, mx::bfloat16);
            mx::eval(kv_buf);
            std::vector<std::optional<mx::array>> kv_k(2), kv_v(2), kv_i(2);
            kv_k[1] = kv_buf; kv_v[1] = kv_buf;
            check(q4d_accept_step(lw, before, tapes, ref_c, kv_k, kv_v, kv_i, rows, kv_start, conv - 1, kh, vh, -1, 0, cs.tree), "gdn_rep_accept_ref");
            mx::eval({*ref_c[0].conv, *ref_c[0].state});
            check(ref_c[1].kv_len == expect_kv, "gdn_rep_ref_kv_len");

            check(q4d_try_defer_gdn_accept(lw, before, tapes, def_c, kv_k, kv_v, kv_i, rows, kv_start, conv - 1, kh, vh, -1, 0, cs.tree), "gdn_rep_defer");
            check(def_c[0].pending.has_value(), "gdn_rep_has_pending");
            check(def_c[1].kv_len == expect_kv, "gdn_rep_def_kv_len");

            // checkpoint() materialization path while replay is pending: must NOT double-advance full-attn kv_len
            std::vector<Cache> ck_c = def_c;
            q4d_materialize_pending_gdn(lw, ck_c, kv_k, kv_v, kv_i, conv - 1, kh, vh);
            check(!ck_c[0].pending.has_value(), "gdn_rep_ckpt_cleared");
            check(ck_c[1].kv_len == expect_kv, "gdn_rep_ckpt_kv_len");
            check(exact_eq(*ck_c[0].conv, *ref_c[0].conv), "gdn_rep_ckpt_conv_exact");
            check(exact_eq(*ck_c[0].state, *ref_c[0].state), "gdn_rep_ckpt_state_exact");

            for (bool cap2 : {false, true}) {
                Q4DecodeStateSlot sl_r = sl1, sl_d = sl1;
                sl_r.gdn_conv = {&*ref_c[0].conv}; sl_r.gdn_state = {&*ref_c[0].state}; sl_r.gdn_pending = {nullptr};
                sl_d.gdn_conv = {nullptr}; sl_d.gdn_state = {nullptr}; sl_d.gdn_pending = {&*def_c[0].pending};
                auto out_r = runner.forward(res2, sl_r, int(rows.size()), cs.tree ? &p2_a : nullptr,
                                            cs.tree ? &d2_a : nullptr, cs.tree ? &v2_a : nullptr, true, false, cap2);
                auto out_d = runner.forward(res2, sl_d, int(rows.size()), cs.tree ? &p2_a : nullptr,
                                            cs.tree ? &d2_a : nullptr, cs.tree ? &v2_a : nullptr, true, false, cap2);
                const std::string pfx = std::string("gdn_rep_") + cs.tag + "_n" + std::to_string(rows.size()) + (cap2 ? "_cap" : "_nocap");
                check(exact_eq(out_d.logits, out_r.logits), (pfx + "_out").c_str());
                if (!cap2) {
                    check(exact_eq(out_d.gdn_convs[0], out_r.gdn_convs[0]), (pfx + "_conv").c_str());
                    check(exact_eq(out_d.gdn_states[0], out_r.gdn_states[0]), (pfx + "_state").c_str());
                } else {
                    check(exact_eq(out_d.gdn_convs[0], *ref_c[0].conv), (pfx + "_cprev").c_str());
                    check(exact_eq(out_d.gdn_states[0], *ref_c[0].state), (pfx + "_sbefore").c_str());
                    check(exact_eq(out_d.tape_conv_rows[0], out_r.tape_conv_rows[0]), (pfx + "_tc").c_str());
                    check(exact_eq(out_d.tape_keys[0], out_r.tape_keys[0]), (pfx + "_tk").c_str());
                    check(exact_eq(out_d.tape_decay[0], out_r.tape_decay[0]), (pfx + "_td").c_str());
                    check(exact_eq(out_d.tape_deltas[0], out_r.tape_deltas[0]), (pfx + "_tdel").c_str());
                }
            }
        }
    }
}

static void test_q4df_metal_parity_and_keep() {
    if (!m5_matrix_unit()) return;
    const int D = 2048, H = 8, G = 4, HD = 128, I = 256, L = 2, block = 8, window = 48, cap = block + window + 1;
    const int group = 16, V = 256, d_max = 7, feat_w = L * D;
    const float eps = 1e-6f, theta = 1e7f, scale = 1.0f / std::sqrt(float(HD));
    auto mk_bf16 = [](mx::Shape sh, uint32_t seed, float sc) {
        size_t n = 1; for (int d : sh) n *= size_t(d);
        std::vector<float> v(n);
        uint32_t s = seed * 2654435761u + 17u;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * sc;
        }
        auto a = mx::astype(mx::array(v.data(), sh, mx::float32), mx::bfloat16);
        mx::eval(a);
        return a;
    };
    auto mk_f32 = [](mx::Shape sh, uint32_t seed, float sc) {
        size_t n = 1; for (int d : sh) n *= size_t(d);
        std::vector<float> v(n);
        uint32_t s = seed * 2654435761u + 31u;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = 1.0f + (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * sc;
        }
        auto a = mx::array(v.data(), sh, mx::float32);
        mx::eval(a);
        return a;
    };
    auto mk_nax = [&](int rows, int cols, uint32_t seed, bool mxfp4 = false, float gain = 1.5f) {
        const float sc = gain / std::sqrt(float(cols));
        auto w = mk_bf16({rows, cols}, seed, sc);
        if (mxfp4) {
            auto q = mx::quantize(w, 32, 4, "mxfp4");
            auto nx = nax_mxfp4_from_quantized(q[0], q[1]);
            mx::eval({nx.words, nx.scales, nx.biases});
            return nx;
        }
        auto q = mx::quantize(w, 64, 4, "affine");
        auto nx = nax_affine_from_quantized(q[0], q[1], q[2], 64);
        mx::eval({nx.words, nx.scales, nx.biases});
        return nx;
    };
    auto mk_head_nax = [&](uint32_t seed, bool mxfp4) {
        // Scatter 20 high-margin vocabulary classes across all 256 rows so every top-16 block and merge stage
        // is exercised while top-16 logit margins exceed 1-ULP BF16 attention rounding (~0.06).
        std::vector<float> wv(size_t(V) * D);
        uint32_t s = seed * 2654435761u + 97u;
        const float sc = 1.2f / std::sqrt(float(D));
        for (int r = 0; r < V; ++r) {
            const int rank = (r * 37 + 11) % V;
            for (int c = 0; c < D; ++c) {
                s = s * 1664525u + 1013904223u;
                float v = (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * sc;
                if (rank < 20 && c < (20 - rank) * 6) v += 0.25f;
                wv[size_t(r) * D + c] = v;
            }
        }
        auto w = mx::astype(mx::array(wv.data(), {V, D}, mx::float32), mx::bfloat16);
        if (mxfp4) {
            auto q = mx::quantize(w, 32, 4, "mxfp4");
            auto nx = nax_mxfp4_from_quantized(q[0], q[1]);
            mx::eval({nx.words, nx.scales, nx.biases});
            return nx;
        }
        auto q = mx::quantize(w, 64, 4, "affine");
        auto nx = nax_affine_from_quantized(q[0], q[1], q[2], 64);
        mx::eval({nx.words, nx.scales, nx.biases});
        return nx;
    };
    auto mk_f32_0 = [](mx::Shape sh, uint32_t seed, float sc) {
        size_t n = 1; for (int d : sh) n *= size_t(d);
        std::vector<float> v(n);
        uint32_t s = seed * 2654435761u + 53u;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * sc;
        }
        auto a = mx::array(v.data(), sh, mx::float32);
        mx::eval(a);
        return a;
    };

    auto mk_xrow = [&](uint32_t seed) {
        std::vector<float> v(static_cast<size_t>(D));
        uint32_t s = seed * 2654435761u + 17u;
        for (int c = 0; c < D; ++c) {
            s = s * 1664525u + 1013904223u;
            v[size_t(c)] = (c < 128 ? 0.8f : 0.0f) + (float(int32_t(s >> 8) - (1 << 23)) / float(1 << 23)) * 0.35f;
        }
        auto a = mx::astype(mx::array(v.data(), {1, D}, mx::float32), mx::bfloat16);
        mx::eval(a);
        return a;
    };
    auto fc = mk_nax(D, feat_w, 1u);
    auto fc_norm = mk_f32({D}, 2u, 0.1f);
    auto out_norm = mk_f32({D}, 3u, 0.1f);
    auto mask_row = mk_xrow(4u);
    auto head_aff = mk_head_nax(5u, false);
    auto head_mx = mk_head_nax(6u, true);
    struct Ly { NaxAffine kv, qkv, o, gu, dn; mx::array in_n, post_n, q_n, k_n, ab, mb, ak, mk; };
    std::vector<Ly> lys;
    for (int l = 0; l < L; ++l) {
        uint32_t s = 100u + 20u * uint32_t(l);
        lys.push_back(Ly{mk_nax(2 * G * HD, D, s), mk_nax((H + 2 * G) * HD, D, s + 1u),
                         mk_nax(D, H * HD, s + 2u), mk_nax(2 * I, D, s + 3u), mk_nax(D, I, s + 4u),
                         mk_f32({D}, s + 5u, 0.1f), mk_f32({D}, s + 6u, 0.1f),
                         mk_f32({HD}, s + 7u, 0.1f), mk_f32({HD}, s + 8u, 0.1f),
                         mk_f32_0({4 * D}, s + 9u, 0.15f), mk_f32_0({4 * D}, s + 10u, 0.15f),
                         mk_bf16({4 * D / group, D}, s + 11u, 1.0f / std::sqrt(float(D))),
                         mk_bf16({4 * D / group, D}, s + 12u, 1.0f / std::sqrt(float(D)))});
    }
    std::vector<Q4DfLayerRefs> lrefs;
    for (auto& Y : lys) {
        lrefs.push_back(Q4DfLayerRefs{&Y.kv, &Y.qkv, &Y.o, &Y.gu, &Y.dn,
                                      &Y.in_n, &Y.post_n, &Y.q_n, &Y.k_n, &Y.ab, &Y.mb, &Y.ak, &Y.mk});
    }
    auto st = std::make_shared<Q4DfMetalState>();
    st->init(D, H, G, I, block, group);
    st->ensure_head_scratch((((V + 31) / 32) + 3) / 4);
    auto mk_args = [&](int m, int bound) {
        Q4DfArgs a{}; a.M = m; a.D = D; a.H = H; a.G = G; a.HD = HD; a.I = I;
        a.BLOCK = block; a.WINDOW = window; a.CAP = cap; a.GROUP = group;
        a.CAUSAL = 0; a.BOUND = bound; a.eps = eps; a.theta = theta; a.attn_scale = scale;
        return a;
    };

    std::vector<mx::array> km, vm, kr, vr;
    for (int l = 0; l < L; ++l) {
        km.push_back(mx::zeros({1, G, cap, HD}, mx::bfloat16)); vm.push_back(mx::zeros({1, G, cap, HD}, mx::bfloat16));
        kr.push_back(mx::zeros({1, G, cap, HD}, mx::bfloat16)); vr.push_back(mx::zeros({1, G, cap, HD}, mx::bfloat16));
    }
    mx::eval(km); mx::eval(vm); mx::eval(kr); mx::eval(vr);
    mx::array hd_m(0, mx::int32), fl_m(0, mx::int32), hd_r(0, mx::int32), fl_r(0, mx::int32);
    int pos = 0;

    auto do_inject = [&](const mx::array& feats, int cnt_i, bool run_ref) {
        const int rows = feats.shape(0);
        auto cnt_a = mx::array(cnt_i, mx::int32), pos_a = mx::array(pos, mx::int32);
        std::vector<mx::array> in{feats, mx::reshape(cnt_a, {1}), mx::reshape(pos_a, {1}), mx::reshape(hd_m, {1}), mx::reshape(fl_m, {1})};
        for (int l = 0; l < L; ++l) { in.push_back(km[size_t(l)]); in.push_back(vm[size_t(l)]); }
        auto prim = std::make_shared<Q4DfInjectPrimitive>(mx::default_stream(mx::Device::gpu), st, mk_args(rows, std::min(window, pos + rows)), &fc, &fc_norm, lrefs);
        auto outs = mx::array::make_arrays({{}, {}}, {mx::int32, mx::int32}, std::move(prim), std::move(in));
        hd_m = outs[0]; fl_m = outs[1];
        mx::eval({hd_m, fl_m});
        if (run_ref) {
            auto enc = mx::astype(mx::fast::rms_norm(mx::astype(nax_affine_matmul(fc, feats, true, false), mx::float32), fc_norm, eps), mx::bfloat16);
            auto live = mx::minimum(mx::maximum(cnt_a, mx::array(0, mx::int32)), mx::array(rows, mx::int32));
            auto j = mx::arange(rows, mx::int32);
            auto sl = mx::where(mx::less(j, live), mx::add(mx::array(block, mx::int32), mx::remainder(mx::add(hd_r, j), mx::array(window, mx::int32))), mx::array(block + window, mx::int32));
            auto idx = mx::broadcast_to(mx::reshape(sl, {1, 1, rows, 1}), {1, G, rows, HD});
            for (int l = 0; l < L; ++l) {
                auto kv = nax_affine_matmul(lys[size_t(l)].kv, enc, true, false);
                auto [k, v] = dflash_kv_heads(kv, lys[size_t(l)].k_n, G, pos_a, eps, theta);
                kr[size_t(l)] = mx::put_along_axis(kr[size_t(l)], idx, k, 2);
                vr[size_t(l)] = mx::put_along_axis(vr[size_t(l)], idx, v, 2);
            }
            hd_r = mx::remainder(mx::add(hd_r, live), mx::array(window, mx::int32));
            fl_r = mx::minimum(mx::add(fl_r, live), mx::array(window, mx::int32));
            mx::eval({hd_r, fl_r}); mx::eval(kr); mx::eval(vr);
        }
        pos += cnt_i;
    };

    auto run_metal_bb = [&](const mx::array& x0, int p_now, int bound, const mx::array& fl_a,
                            const std::vector<mx::array>& kk, const std::vector<mx::array>& vv, const NaxAffine& hn) {
        std::vector<mx::array> in{x0, mx::reshape(mx::array(p_now, mx::int32), {1}), mx::reshape(fl_a, {1})};
        for (int l = 0; l < L; ++l) { in.push_back(kk[size_t(l)]); in.push_back(vv[size_t(l)]); }
        auto prim = std::make_shared<Q4DfBackbonePrimitive>(mx::default_stream(mx::Device::gpu), st, mk_args(block, bound), &mask_row, &out_norm, lrefs, &hn, V, d_max);
        auto outs = mx::array::make_arrays({{block, D}, {d_max, 16}, {d_max, 16}}, {mx::bfloat16, mx::uint32, mx::float32}, std::move(prim), std::move(in));
        mx::eval(outs);
        return outs;
    };

    auto run_mlx_bb = [&](const mx::array& x0, int p_now, int bound, const mx::array& fl_a, const NaxAffine& hn) {
        auto mask = dflash_block_mask(block, bound, false, fl_a);
        auto x = mx::astype(mx::concatenate({x0, mx::broadcast_to(mask_row, {block - 1, D})}, 0), mx::bfloat16);
        const int span = block + bound;
        auto pos_a = mx::array(p_now, mx::int32);
        for (int l = 0; l < L; ++l) {
            const auto& Y = lys[size_t(l)];
            auto nrm = mx::astype(mx::fast::rms_norm(mx::astype(x, mx::float32), Y.in_n, eps), mx::bfloat16);
            auto krn = mx::matmul(nrm, mx::swapaxes(Y.ak, -1, -2));
            auto inp = dflash_conv(nrm, krn, Y.ab, group, 0);
            auto qkv = nax_affine_matmul(Y.qkv, inp, true, false);
            auto [q, k, v] = dflash_qkv_heads(qkv, Y.q_n, Y.k_n, H, G, pos_a, eps, theta);
            auto ks = bound > 0 ? mx::slice(mx::slice_update(kr[size_t(l)], k, {0, 0, 0, 0}, {1, G, block, HD}), {0, 0, 0, 0}, {1, G, span, HD}) : k;
            auto vs = bound > 0 ? mx::slice(mx::slice_update(vr[size_t(l)], v, {0, 0, 0, 0}, {1, G, block, HD}), {0, 0, 0, 0}, {1, G, span, HD}) : v;
            auto att = mask ? mx::fast::scaled_dot_product_attention(q, ks, vs, scale, "array", *mask)
                            : mx::fast::scaled_dot_product_attention(q, ks, vs, scale);
            att = mx::reshape(mx::transpose(mx::squeeze(att, 0), {1, 0, 2}), {block, H * HD});
            x = dflash_conv(nax_affine_matmul(Y.o, att, true, false), krn, Y.ab, group, 1, x);
            nrm = mx::astype(mx::fast::rms_norm(mx::astype(x, mx::float32), Y.post_n, eps), mx::bfloat16);
            krn = mx::matmul(nrm, mx::swapaxes(Y.mk, -1, -2));
            inp = dflash_conv(nrm, krn, Y.mb, group, 0);
            auto act = dflash_swiglu(nax_affine_matmul(Y.gu, inp, true, false), I);
            x = dflash_conv(nax_affine_matmul(Y.dn, act, true, false), krn, Y.mb, group, 1, x);
        }
        auto hid = mx::astype(mx::fast::rms_norm(mx::astype(x, mx::float32), out_norm, eps), mx::bfloat16);
        auto logits = nax_affine_matmul(hn, mx::slice(hid, {1, 0}, {1 + d_max, D}), true, false);
        auto top = dflash_top16(logits, V);
        mx::eval({hid, top.first, top.second});
        return std::vector<mx::array>{hid, top.first, top.second};
    };

    // Partly filled (12 < 48, nch=1), full (48 == 48, nch=4), and wrapped (72 > 48, nch=4) rings; affine & mxfp4 heads.
    const std::vector<std::tuple<int, int, const char*>> stages{
        {12, 12, "part"}, {12, 12, "fill1"}, {12, 12, "fill2"}, {12, 12, "full"}, {12, 12, "wrap1"}, {12, 12, "wrap"}};
    int st_i = 0;
    for (auto [rows, live, tag] : stages) {
        do_inject(mk_bf16({rows, feat_w}, 200u + uint32_t(st_i++), 0.5f), live, true);
        if (std::string(tag) != "part" && std::string(tag) != "full" && std::string(tag) != "wrap") continue;
        const int bnd = std::min(window, pos);
        for (int l = 0; l < L; ++l) {
            auto k_ring_err = mx::max(mx::abs(mx::subtract(
                mx::astype(mx::slice(km[size_t(l)], {0, 0, block, 0}, {1, G, block + bnd, HD}), mx::float32),
                mx::astype(mx::slice(kr[size_t(l)], {0, 0, block, 0}, {1, G, block + bnd, HD}), mx::float32))));
            auto v_ring_err = mx::max(mx::abs(mx::subtract(
                mx::astype(mx::slice(vm[size_t(l)], {0, 0, block, 0}, {1, G, block + bnd, HD}), mx::float32),
                mx::astype(mx::slice(vr[size_t(l)], {0, 0, block, 0}, {1, G, block + bnd, HD}), mx::float32))));
            mx::eval({k_ring_err, v_ring_err});
            check(k_ring_err.item<float>() == 0.0f, (std::string("q4df_") + tag + "_ring_k_exact").c_str());
            check(v_ring_err.item<float>() == 0.0f, (std::string("q4df_") + tag + "_ring_v_exact").c_str());
        }
        auto x0 = mk_xrow(300u + uint32_t(st_i));
        for (int mh = 0; mh < 2; ++mh) {
            const NaxAffine& hn = mh ? head_mx : head_aff;
            auto mo = run_metal_bb(x0, pos, bnd, fl_m, km, vm, hn);
            auto ro = run_mlx_bb(x0, pos, bnd, fl_r, hn);
            auto herr = mx::max(mx::abs(mx::subtract(mx::astype(mo[0], mx::float32), mx::astype(ro[0], mx::float32))));
            auto hpk = mx::max(mx::abs(mx::astype(ro[0], mx::float32)));
            auto uerr = mx::max(mx::abs(mx::subtract(mo[2], ro[2])));
            auto ieq = mx::array_equal(mo[1], ro[1]);
            // Also verify fused k_q4df_head_top16 matches dflash_top16(nax_affine_matmul) bit-for-bit on mo[0]
            auto ref_top_on_mo = dflash_top16(nax_affine_matmul(hn, mx::slice(mo[0], {1, 0}, {1 + d_max, D}), true, false), V);
            auto h_id_eq = mx::array_equal(mo[1], ref_top_on_mo.first);
            auto h_u_err = mx::max(mx::abs(mx::subtract(mo[2], ref_top_on_mo.second)));
            mx::eval({herr, hpk, uerr, ieq, h_id_eq, h_u_err});
            const std::string nm = std::string("q4df_") + tag + (mh ? "_mxfp4" : "_aff");
            std::printf("%s hid_err=%.6f peak=%.3f unary_err=%.6f head_u=%.6f ids_eq=%d head_ids_eq=%d\n",
                        nm.c_str(), herr.item<float>(), hpk.item<float>(), uerr.item<float>(),
                        h_u_err.item<float>(), int(ieq.item<bool>()), int(h_id_eq.item<bool>()));
            check(herr.item<float>() <= hpk.item<float>() * 3e-2f, (nm + "_hid").c_str());
            check(ieq.item<bool>(), (nm + "_top16_ids").c_str());
            check(h_id_eq.item<bool>(), (nm + "_head_exact_ids").c_str());
            check(h_u_err.item<float>() == 0.0f, (nm + "_head_exact_unary").c_str());
        }
    }

    // Ring keep/restore buffer isolation: confirm mx::copy aliases while q4df_deep_copy_ring isolates past-window writes.
    auto snap_u16 = [](const mx::array& a) {
        auto v = mx::contiguous(mx::view(a, mx::uint16)); mx::eval(v);
        return std::vector<uint16_t>(v.data<uint16_t>(), v.data<uint16_t>() + v.size());
    };
    auto alias_chk = mx::copy(km[0]); mx::eval(alias_chk);
    check(alias_chk.buffer().ptr() == km[0].buffer().ptr(), "mlx_copy_shares_buffer_confirmed");
    const auto host_alias_before = snap_u16(alias_chk);

    const int kept_pos = pos;
    const mx::array kept_fl = mx::array(fl_m.item<int32_t>(), mx::int32);
    auto x_probe = mk_bf16({1, D}, 400u, 0.5f);
    auto before_out = run_metal_bb(x_probe, kept_pos, window, kept_fl, km, vm, head_mx);
    std::vector<mx::array> kept_k, kept_v;
    std::vector<std::vector<uint16_t>> host_k, host_v;
    for (int l = 0; l < L; ++l) {
        kept_k.push_back(q4df_deep_copy_ring(km[size_t(l)]));
        kept_v.push_back(q4df_deep_copy_ring(vm[size_t(l)]));
    }
    mx::eval(kept_k); mx::eval(kept_v);
    for (int l = 0; l < L; ++l) {
        check(kept_k[size_t(l)].buffer().ptr() != km[size_t(l)].buffer().ptr(), "q4df_keep_new_buf_k");
        check(kept_v[size_t(l)].buffer().ptr() != vm[size_t(l)].buffer().ptr(), "q4df_keep_new_buf_v");
        host_k.push_back(snap_u16(kept_k[size_t(l)]));
        host_v.push_back(snap_u16(kept_v[size_t(l)]));
    }
    // Overwrite live ring completely (> window = 48 rows) + run backbone scratch writes
    for (int step = 0; step < 5; ++step) {
        do_inject(mk_bf16({12, feat_w}, 500u + uint32_t(step), 0.5f), 12, false);
        run_metal_bb(mk_bf16({1, D}, 600u + uint32_t(step), 0.5f), pos, window, fl_m, km, vm, head_mx);
    }
    check(snap_u16(alias_chk) != host_alias_before, "mlx_copy_corrupted_on_overwrite");
    for (int l = 0; l < L; ++l) {
        check(snap_u16(kept_k[size_t(l)]) == host_k[size_t(l)], "q4df_keep_bytes_intact_k");
        check(snap_u16(kept_v[size_t(l)]) == host_v[size_t(l)], "q4df_keep_bytes_intact_v");
    }
    // Restore via deep copy and verify draft matches pre-overwrite snapshot identically, and subsequent writes leave kept intact
    std::vector<mx::array> rest_k, rest_v;
    for (int l = 0; l < L; ++l) {
        rest_k.push_back(q4df_deep_copy_ring(kept_k[size_t(l)]));
        rest_v.push_back(q4df_deep_copy_ring(kept_v[size_t(l)]));
    }
    mx::eval(rest_k); mx::eval(rest_v);
    auto rest_out = run_metal_bb(x_probe, kept_pos, window, kept_fl, rest_k, rest_v, head_mx);
    auto eq_hid = mx::array_equal(rest_out[0], before_out[0]);
    auto eq_ids = mx::array_equal(rest_out[1], before_out[1]);
    mx::eval({eq_hid, eq_ids});
    check(eq_hid.item<bool>(), "q4df_restore_hid_exact");
    check(eq_ids.item<bool>(), "q4df_restore_ids_exact");
    for (int l = 0; l < L; ++l) {
        check(snap_u16(kept_k[size_t(l)]) == host_k[size_t(l)], "q4df_restore_leaves_kept_intact_k");
        check(snap_u16(kept_v[size_t(l)]) == host_v[size_t(l)], "q4df_restore_leaves_kept_intact_v");
    }
}

// End-to-end Qwen4 regression (#469): deferred GDN accept -> MLX fallback verify (n=17 > 16) -> partial accept
// (prefix and tree), plus stage_tap disabling deferral and full-attention kv_len staying exact against plain decoding.
static void test_q4d_deferred_mlx_fallback() {
    if (!m5_matrix_unit()) return;
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("q4_test_469_" + std::to_string(int(::getpid())));
    struct DirGuard {
        fs::path p;
        ~DirGuard() { std::error_code ec; fs::remove_all(p, ec); }
    } guard{dir};
    fs::create_directories(dir);

    const int H = 512, hc = 4, hc_low = 128, heads = 4, kvheads = 2, hd = 256;
    const int kh = 2, vh = 4, dk = 128, dv = 128, conv = 4, E = 4, topk = 2, ff = 64, V = 64, g = 64;
    const int gdn_w = (2 * kh + vh) * dk;
    {
        std::ofstream cf(dir / "config.json");
        cf << "{"
           << "\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],"
           << "\"num_hidden_layers\":2,\"hidden_size\":" << H << ",\"num_attention_heads\":" << heads
           << ",\"num_key_value_heads\":" << kvheads << ",\"head_dim\":" << hd
           << ",\"num_experts\":" << E << ",\"num_experts_per_tok\":" << topk
           << ",\"moe_intermediate_size\":" << ff << ",\"shared_expert_intermediate_size\":" << ff
           << ",\"hc_count\":" << hc << ",\"hc_lowrank\":" << hc_low
           << ",\"linear_num_key_heads\":" << kh << ",\"linear_num_value_heads\":" << vh
           << ",\"linear_key_head_dim\":" << dk << ",\"linear_value_head_dim\":" << dv
           << ",\"linear_conv_kernel_dim\":" << conv << ",\"eos_token_id\":1,\"rms_norm_eps\":1e-6"
           << ",\"rope_parameters\":{\"rope_theta\":10000000.0,\"partial_rotary_factor\":0.25}"
           << ",\"vocab_size\":" << V << ",\"full_attention_interval\":2"
           << ",\"layer_types\":[\"linear_attention\",\"full_attention\"]"
           << ",\"quantization\":{\"group_size\":" << g << ",\"bits\":4,\"mode\":\"affine\"}"
           << "}\n";
    }

    std::unordered_map<std::string, mx::array> tensors;
    uint32_t rng = 0x469u;
    auto mk_bf16 = [&](mx::Shape sh, float scale) {
        size_t n = 1; for (int d : sh) n *= size_t(d);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            v[i] = (float(int32_t(rng >> 8)) / float(1 << 23)) * scale;
        }
        auto a = mx::astype(mx::array(v.data(), sh, mx::float32), mx::bfloat16);
        mx::eval(a);
        return a;
    };
    auto add_q4 = [&](const std::string& pfx, mx::Shape sh, float scale = 0.15f) {
        auto q = mx::quantize(mk_bf16(sh, scale), g, 4, "affine");
        mx::eval(q);
        tensors.emplace(pfx + ".weight", q[0]);
        tensors.emplace(pfx + ".scales", q[1]);
        tensors.emplace(pfx + ".biases", q[2]);
    };
    add_q4("model.embed_tokens", {V, H}, 0.25f);
    add_q4("lm_head", {V, H}, 0.25f);
    add_q4("model.hyper_connection_mixer.input_mix_weight_down", {hc_low, hc * H});
    add_q4("model.hyper_connection_mixer.input_mix_weight_up", {hc * H, hc_low});
    tensors.emplace("model.hyper_connection_mixer.hc_norm.weight", mx::ones({hc * H}, mx::bfloat16));
    for (int l = 0; l < 2; ++l) {
        const std::string s = "model.layers." + std::to_string(l) + ".";
        tensors.emplace(s + "attn_hyper_connection.hc_norm.weight", mx::ones({hc * H}, mx::bfloat16));
        tensors.emplace(s + "mlp_hyper_connection.hc_norm.weight", mx::ones({hc * H}, mx::bfloat16));
        add_q4(s + "attn_hyper_connection.input_mix_weight_down", {hc_low, hc * H});
        add_q4(s + "attn_hyper_connection.input_mix_weight_up", {hc * H, hc_low});
        add_q4(s + "attn_hyper_connection.block_inject_weight", {hc, hc * H});
        add_q4(s + "mlp_hyper_connection.input_mix_weight_down", {hc_low, hc * H});
        add_q4(s + "mlp_hyper_connection.input_mix_weight_up", {hc * H, hc_low});
        add_q4(s + "mlp_hyper_connection.block_inject_weight", {hc, hc * H});
        add_q4(s + "mlp.gate", {E, H});
        add_q4(s + "mlp.shared_expert_gate", {1, H});
        add_q4(s + "mlp.shared_expert.gate_proj", {ff, H});
        add_q4(s + "mlp.shared_expert.up_proj", {ff, H});
        add_q4(s + "mlp.shared_expert.down_proj", {H, ff});
        add_q4(s + "mlp.switch_mlp.gate_proj", {E, ff, H});
        add_q4(s + "mlp.switch_mlp.up_proj", {E, ff, H});
        add_q4(s + "mlp.switch_mlp.down_proj", {E, H, ff});
        if (l == 0) {
            const std::string la = s + "linear_attn.";
            add_q4(la + "in_proj_qkv", {gdn_w, H});
            add_q4(la + "in_proj_z", {vh * dv, H});
            add_q4(la + "in_proj_a", {vh, H});
            add_q4(la + "in_proj_b", {vh, H});
            add_q4(la + "out_proj", {H, vh * dv});
            tensors.emplace(la + "conv1d.weight", mk_bf16({gdn_w, 1, conv}, 0.2f));
            tensors.emplace(la + "A_log", mx::full({vh}, -1.0f, mx::bfloat16));
            tensors.emplace(la + "dt_bias", mx::zeros({vh}, mx::bfloat16));
            tensors.emplace(la + "norm.weight", mx::ones({dv}, mx::bfloat16));
        } else {
            const std::string sa = s + "self_attn.";
            add_q4(sa + "q_proj", {heads * 2 * hd, H});
            add_q4(sa + "k_proj", {kvheads * hd, H});
            add_q4(sa + "v_proj", {kvheads * hd, H});
            add_q4(sa + "o_proj", {H, heads * hd});
            tensors.emplace(sa + "q_norm.weight", mx::ones({hd}, mx::bfloat16));
            tensors.emplace(sa + "k_norm.weight", mx::ones({hd}, mx::bfloat16));
        }
    }
    mx::save_safetensors((dir / "model.safetensors").string(), tensors, {});

    Qwen4 m(dir.string(), 256);
    Qwen4 ref(dir.string(), 256);
    m.qsa_from(64);
    ref.qsa_from(64);
    // Reference: plain 1-token-at-a-time decode over the accepted token sequence.
    // With qsa_from(64): pos=73, n=6 stays below ex_bound=64 (Metal decode); after accepting 3 -> pos=76,
    // n=6 crosses ex_low=0 < 64 <= ex_bound=64, triggering the exact production MLX fallback boundary.
    std::vector<uint32_t> pfx(73);
    for (size_t i = 0; i < pfx.size(); ++i) pfx[i] = uint32_t((i * 7 + 3) % V);
    const std::vector<uint32_t> b1{3, 7, 11, 15, 19, 23};  // Metal verify at pos=73; accept 3 -> pos=76
    const std::vector<uint32_t> b2{4, 8, 12, 16, 20, 24};  // MLX fallback verify crossing qsa_from=64; accept 3 -> pos=79
    const uint32_t probe_tok = 31;

    std::vector<uint32_t> accepted_seq = pfx;
    accepted_seq.insert(accepted_seq.end(), b1.begin(), b1.begin() + 3);
    accepted_seq.insert(accepted_seq.end(), b2.begin(), b2.begin() + 3);
    accepted_seq.push_back(probe_tok);
    mx::array ref_lg(0.0f);
    for (uint32_t t : accepted_seq) ref_lg = ref.forward(std::span<const uint32_t>(&t, 1));
    mx::eval(ref_lg);

    // 1) Deferred accept -> MLX fallback verify (crossing qsa_from) -> partial accept -> logits must match plain decode
    try {
        m.forward(pfx);
        Qwen4::Verification v1, v2;
        mx::eval(m.verify(b1, v1));
        m.accept_prefix(v1, 3);  // defers GDN replay on layer 0, sets kv_len=76 on layer 1
        mx::eval(m.verify(b2, v2));  // crosses qsa_from=64 -> MLX fallback -> materializes pending GDN + keeps kv_len=76 + records state_before
        m.accept_prefix(v2, 3);  // partial accept: threw "invalid compact GDN initial state" before #469 fix
        auto got_lg = m.forward(std::span<const uint32_t>(&probe_tok, 1));
        mx::eval(got_lg);
        auto err = mx::max(mx::abs(mx::subtract(mx::reshape(got_lg, {V}), mx::reshape(ref_lg, {V}))));
        mx::eval(err);
        const float e = err.item<float>();
        std::printf("deferred_mlx_fallback prefix max_abs=%.6f pos=%d\n", e, m.position());
        check(m.position() == int(accepted_seq.size()), "def_mlx_fb_pos");
        check(e < 2e-2f, "def_mlx_fb_logits_match");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "deferred_mlx_fallback threw: %s\n", ex.what());
        check(false, "def_mlx_fb_no_throw");
    }

    // 2) Same sequence with stage_tap active (must not defer GDN while tapping, then partial accept must succeed)
    m.reset();
    int tap_hits = 0;
    m.set_stage_tap([&](int, const char*, const mx::array&) { ++tap_hits; });
    try {
        m.forward(std::span<const uint32_t>(pfx.data(), 8));
        Qwen4::Verification v1, v2;
        mx::eval(m.verify(b1, v1));
        m.accept_prefix(v1, 3);
        mx::eval(m.verify(b2, v2));
        m.accept_prefix(v2, 4);
        check(tap_hits > 0 && m.position() == 15, "def_mlx_fb_stage_tap");
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "deferred_mlx_fallback stage_tap threw: %s\n", ex.what());
        check(false, "def_mlx_fb_stage_tap_no_throw");
    }
    m.set_stage_tap(nullptr);
}

static void test_q4_tree_walk_gather() {
    const int feat_w = 256;
    auto run_case = [&](const char* name, const std::vector<uint32_t>& ids, const std::vector<int32_t>& parents,
                        const std::vector<uint32_t>& choices, int32_t pos0, int out_rows) {
        const int nodes = int(ids.size());
        std::vector<float> fv(size_t(nodes) * feat_w);
        for (int r = 0; r < nodes; ++r)
            for (int c = 0; c < feat_w; ++c) fv[size_t(r) * feat_w + c] = float((r + 1) * 0.25f) + float(c) * 0.001f;
        auto feats = mx::astype(mx::array(fv.data(), {nodes, feat_w}, mx::float32), mx::bfloat16);
        auto ch = mx::array(choices.data(), {nodes}, mx::uint32);
        auto pos = mx::array(pos0, mx::int32);
        mx::eval(feats, ch, pos);

        auto tw = q4_tree_walk_gather_impl(ch, feats, pos, ids, parents, out_rows);
        mx::eval({tw.acc, tw.rows, tw.next_anchor, tw.next_position, tw.features});

        Qwen4StepPlan plan;
        plan.ids = ids;
        plan.parents = parents;
        const auto kept = qwen4_walk(plan, choices.data());
        const int exp_acc = int(kept.size()) - 1;
        check(tw.acc.item<int32_t>() == exp_acc, (std::string("tw_acc_") + name).c_str());
        check(tw.rows.item<int32_t>() == exp_acc + 1, (std::string("tw_rows_") + name).c_str());
        check(tw.next_anchor.item<uint32_t>() == choices[size_t(kept.back())], (std::string("tw_anchor_") + name).c_str());
        check(tw.next_position.item<int32_t>() == pos0 + exp_acc + 1, (std::string("tw_pos_") + name).c_str());

        std::vector<int32_t> exp_kept(size_t(out_rows), 0);
        for (size_t i = 0; i < kept.size() && i < exp_kept.size(); ++i) exp_kept[i] = kept[i];
        auto ref_feats = mx::take(feats, mx::array(exp_kept.data(), {out_rows}, mx::int32), 0);
        auto eq = mx::all(mx::equal(tw.features, ref_feats));
        mx::eval(eq);
        check(eq.item<bool>(), (std::string("tw_feats_exact_") + name).c_str());
    };

    // Branched 10-node tree: root=0, branch A: 0->1->2->3, branch B: 0->4->5, branch C: 0->1->6->7, 4->8->9
    const std::vector<uint32_t> tids{10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    const std::vector<int32_t> tpar{-1,  0,  1,  2,  0,  4,  1,  6,  4,   8};
    run_case("zero_acc", tids, tpar, {999, 30, 40, 5, 60, 6, 80, 7, 100, 8}, 100, 8);
    run_case("branch_a_full", tids, tpar, {20, 30, 40, 777, 60, 6, 80, 7, 100, 8}, 100, 8);
    run_case("branch_c", tids, tpar, {20, 70, 40, 5, 60, 6, 80, 888, 100, 8}, 250, 8);
    run_case("branch_b_deep", tids, tpar, {50, 30, 40, 5, 90, 6, 80, 7, 100, 555}, 500, 8);

    // 16-node chain, full accept (acc = 15, rows = 16)
    std::vector<uint32_t> cids(16), cch(16);
    std::vector<int32_t> cpar(16);
    for (int i = 0; i < 16; ++i) {
        cids[size_t(i)] = uint32_t(1000 + i);
        cpar[size_t(i)] = i - 1;
        cch[size_t(i)] = uint32_t(1000 + i + 1);
    }
    run_case("chain16_full", cids, cpar, cch, 4096, 16);
    cch[5] = 4242;
    run_case("chain16_mid", cids, cpar, cch, 4096, 16);
}

static void test_q4d_hc_comb_di_parity() {
    if (!m5_matrix_unit()) return;
    // Verify fused k_q4d_hc_comb_di_part + tiled k_q4d_hc_up_mix_nax matches unfused k_q4d_hc_combine_norm + k_q4d_hc_di_part bit-for-bit.
    const int H = 1024, hc = 4, hc_low = 256, K = hc * H, g = 64;
    const int heads = 4, kvheads = 2, hd = 256, E = 16, topk = 2, ff = 64, V = 64;
    auto di_m = q4t_mk_q4(hc_low + hc, K, g, 0.31f, true);
    auto up_m = q4t_mk_q4(K, hc_low, g, 0.71f, false);
    auto qkv_m = q4t_mk_q4((2 * heads + 2 * kvheads) * hd, H, g, 1.11f);
    auto o_m = q4t_mk_q4(H, heads * hd, g, 1.51f);
    auto rsh_m = q4t_mk_q4(E + 1, H, g, 1.91f, true);
    auto sh_gu = q4t_mk_q4(2 * ff, H, g, 2.31f);
    auto sh_dn = q4t_mk_q4(H, ff, g, 2.71f);
    auto lm_m = q4t_mk_q4(V, H, g, 3.11f);
    auto ones_hc = mx::ones({hc, H}, mx::float32), ones_hd = mx::ones({hd}, mx::float32);
    mx::eval(ones_hc, ones_hd);

    Q4DecodeModelSpec sp{};
    sp.layers = 2; sp.hidden = H; sp.hc = hc; sp.hc_low = hc_low;
    sp.heads = heads; sp.kvheads = kvheads; sp.hd = hd; sp.rot = 64;
    sp.theta = 10000000.0f; sp.eps = 1e-6f;
    sp.kh = 2; sp.vh = 4; sp.dk = 128; sp.dv = 128; sp.conv = 4;
    sp.experts = E; sp.topk = topk; sp.ff_exp = ff; sp.ff_sh = ff; sp.vocab = V;
    sp.dflash_layers = {0, 1}; sp.out_hc_norm = ones_hc;
    sp.out_hc_down = q4d_mat_from(di_m, false); sp.out_hc_up = q4d_mat_from(up_m, false);
    sp.lm_head = q4d_mat_from(lm_m, true);

    for (int l = 0; l < 2; ++l) {
        Q4DecodeLayerSpec ls{};
        ls.full_attn = true; ls.hc_attn_norm = ones_hc; ls.hc_ffn_norm = ones_hc;
        ls.hc_attn_di = q4d_mat_from(di_m, false); ls.hc_attn_up = q4d_mat_from(up_m, false);
        ls.hc_ffn_di = ls.hc_attn_di; ls.hc_ffn_up = ls.hc_attn_up;
        ls.hc_attn_di_nax = q4d_mat_from(di_m, true); ls.hc_attn_up_nax = q4d_mat_from(up_m, true);
        ls.hc_ffn_di_nax = ls.hc_attn_di_nax; ls.hc_ffn_up_nax = ls.hc_attn_up_nax;
        ls.attn_qkv = q4d_mat_from(qkv_m, true); ls.attn_o = q4d_mat_from(o_m, true);
        ls.attn_q_norm = ones_hd; ls.attn_k_norm = ones_hd;
        ls.router_sh = q4d_mat_from(rsh_m, false);
        ls.shared_gu = q4d_mat_from(sh_gu, true); ls.shared_down = q4d_mat_from(sh_dn, true);
        ls.exps_gate = q4t_mk_exp(E, ff, H, g, 3.51f + l * 0.1f); ls.exps_up = q4t_mk_exp(E, ff, H, g, 3.91f + l * 0.1f);
        ls.exps_down = q4t_mk_exp(E, H, ff, g, 4.31f + l * 0.1f);
        sp.layer_specs.push_back(std::move(ls));
    }

    Qwen4MetalDecodeRunner runner(std::move(sp));
    for (int m : {2, 7, 8, 9, 16}) {
        std::vector<float> xv(size_t(m) * hc * H);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.031f * float(i) + 0.1f * float(m)) * 0.4f;
        auto x = mx::array(xv.data(), {m, hc, H}, mx::float32);
        mx::eval(x);
        auto kc0 = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16), vc0 = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16);
        auto kc1 = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16), vc1 = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16);
        mx::eval(kc0, vc0, kc1, vc1);
        Q4DecodeStateSlot slot{};
        slot.k_cache = {&kc0, &kc1}; slot.v_cache = {&vc0, &vc1};
        slot.qsa_index = {nullptr, nullptr}; slot.qsa_blocks = {nullptr, nullptr};
        slot.qsa_made = {0, 0}; slot.qsa_want = {0, 0}; slot.qsa_sparse = {0, 0};
        slot.gdn_conv = {nullptr, nullptr}; slot.gdn_state = {nullptr, nullptr}; slot.gdn_pending = {nullptr, nullptr};
        slot.head_outside = true;
        runner.prepare_state_buffers(slot, 16);
        auto fo = runner.forward(x, slot, 0, nullptr, nullptr, nullptr, true, true, false, 0, 2, nullptr);
        mx::eval(fo.logits, *fo.dflash_feats);
        // Compare against running each layer as its own slice (unfused across layer 0 -> 1 boundary)
        auto kc0b = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16), vc0b = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16);
        auto kc1b = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16), vc1b = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16);
        mx::eval(kc0b, vc0b, kc1b, vc1b);
        slot.k_cache = {&kc0b, &kc1b}; slot.v_cache = {&vc0b, &vc1b};
        auto f0 = runner.forward(x, slot, 0, nullptr, nullptr, nullptr, true, true, false, 0, 1, nullptr);
        slot.reuse_norm = true;
        auto f1 = runner.forward(f0.logits, slot, 0, nullptr, nullptr, nullptr, true, true, false, 1, 2, &*f0.dflash_feats);
        slot.reuse_norm = false;
        mx::eval(f1.logits, *f1.dflash_feats);
        auto diff = mx::max(mx::abs(mx::subtract(fo.logits, f1.logits)));
        auto df_diff = mx::max(mx::abs(mx::subtract(mx::astype(*fo.dflash_feats, mx::float32), mx::astype(*f1.dflash_feats, mx::float32))));
        mx::eval(diff, df_diff);
        std::printf("hc_comb_di_parity m=%d logits_diff=%.6f df_diff=%.6f\n", m, diff.item<float>(), df_diff.item<float>());
        check(diff.item<float>() == 0.0f, "hc_comb_di_logits_exact");
        check(df_diff.item<float>() == 0.0f, "hc_comb_di_df_exact");
    }
}

void test_ple_coalesced_and_peek_tree() {
    namespace fs = std::filesystem;
    // 1. ple_peek_tree matches PleTokenHistory::append_tree on empty, non-empty, EOS, chain, and branching trees
    {
        tqllm::PleHashConfig cfg;
        cfg.ngram = 4; cfg.heads_per_ngram = 2; cfg.eos = 2; cfg.image = 3;
        cfg.multipliers = {1315423911ULL, 2654435761ULL, 97531ULL, 54321ULL};
        cfg.offsets = {0, 1000, 2000, 3000, 4000, 5000};
        cfg.vocab_sizes = {997, 991, 983, 977, 971, 967};
        cfg.validate();
        const std::vector<std::vector<int32_t>> hists{{}, {10, 20}, {10, 2, 30, 40, 50}};
        const std::vector<uint32_t> toks{101, 102, 103, 104, 105, 106, 2, 108};
        const std::vector<int32_t> pars{-1, 0, 1, 0, 3, 1, 4, 6};
        const std::vector<int32_t> toks_i(toks.begin(), toks.end());
        for (size_t hi = 0; hi < hists.size(); ++hi) {
            tqllm::PleTokenHistory h(cfg, 64);
            h.assign(hists[hi]);
            auto peeked = ple_peek_tree(cfg, h.tokens(), toks, pars);
            auto appended = h.append_tree(toks_i, pars);
            check(peeked == appended, "ple_peek_tree_exact");
        }
    }
    // 2. HostMlxRowTable coalesced pread (multi-shard, neighboring + far + duplicates + >2048 batch, MXFP4 & affine)
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_mx = (mode == 0);
        const int cols = 128, sh0_rows = 1500, sh1_rows = 1500, total = sh0_rows + sh1_rows;
        const size_t wb = cols / 2, sb = size_t(cols / 32) * (is_mx ? 1u : 2u);
        const size_t rb = wb + sb * (is_mx ? 1u : 2u);
        const auto p0 = fs::temp_directory_path() / (is_mx ? "tqllm_ple_coal_mx0.bin" : "tqllm_ple_coal_af0.bin");
        const auto p1 = fs::temp_directory_path() / (is_mx ? "tqllm_ple_coal_mx1.bin" : "tqllm_ple_coal_af1.bin");
        auto write_shard = [&](const fs::path& p, int rows, uint32_t seed) {
            std::ofstream f(p, std::ios::binary);
            uint32_t h = seed;
            std::vector<uint8_t> buf(size_t(rows) * rb);
            for (size_t i = 0; i < size_t(rows) * wb; ++i) { h ^= h << 13; h ^= h >> 17; h ^= h << 5; buf[i] = uint8_t(h); }
            for (size_t i = 0; i < size_t(rows) * sb; ++i) buf[size_t(rows) * wb + i] = uint8_t(is_mx ? (120 + i % 12) : (0x3c + (i & 3)));
            if (!is_mx) for (size_t i = 0; i < size_t(rows) * sb; ++i) buf[size_t(rows) * (wb + sb) + i] = uint8_t(0x38 + (i & 3));
            f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
        };
        write_shard(p0, sh0_rows, 0x12345678u);
        write_shard(p1, sh1_rows, 0x87654321u);
        auto build_tbl = [&](HostMlxRowTable& t) {
            auto f0 = std::make_shared<HostMlxRowTable::SharedFd>(); f0->fd = ::open(p0.c_str(), O_RDONLY);
            auto f1 = std::make_shared<HostMlxRowTable::SharedFd>(); f1->fd = ::open(p1.c_str(), O_RDONLY);
            t.fds = {f0, f1};
            HostMlxRowTable::Shard s0, s1;
            s0.row_end = sh0_rows; s0.w_fd = s0.s_fd = s0.b_fd = f0->fd;
            s0.w_off = 0; s0.s_off = uint64_t(sh0_rows) * wb; s0.b_off = uint64_t(sh0_rows) * (wb + sb);
            s1.row_end = total; s1.w_fd = s1.s_fd = s1.b_fd = f1->fd;
            s1.w_off = 0; s1.s_off = uint64_t(sh1_rows) * wb; s1.b_off = uint64_t(sh1_rows) * (wb + sb);
            t.shards = {s0, s1};
            t.total_rows = total; t.cols = cols; t.group = 32; t.mxfp4 = is_mx; t.s_bf16 = !is_mx;
            t.w_row_bytes = wb; t.s_row_bytes = sb;
        };
        HostMlxRowTable t_cold, t_pref;
        build_tbl(t_cold); build_tbl(t_pref);
        // Mix neighboring rows (triggering coalescing), cross-shard rows, duplicates, and >2048 batching
        std::vector<uint32_t> ids;
        std::vector<int32_t> ids_i;
        for (int i = 0; i < 2300; ++i) {
            uint32_t r = (i % 5 == 0) ? uint32_t(100 + (i / 5) % 8) : uint32_t((i * 1009 + 7) % total);
            ids.push_back(r); ids_i.push_back(int32_t(r));
        }
        auto got = t_cold.gather(ids);
        std::vector<float> ref(ids.size() * size_t(cols));
        std::vector<uint8_t> raw(rb);
        for (size_t i = 0; i < ids.size(); ++i) {
            t_cold.read_raw(ids[i], raw.data());
            t_cold.decode_raw(raw.data(), ref.data() + i * size_t(cols));
        }
        auto ref_arr = mx::array(ref.data(), {int(ids.size()), cols}, mx::float32);
        mx::eval(got, ref_arr);
        check(mx::array_equal(got, ref_arr).item<bool>(), is_mx ? "ple_coal_mxfp4_exact" : "ple_coal_affine_exact");
        // Verify prefetch populates RowCache with zero disk reads on subsequent gather (small set -> zero direct-map collision)
        std::vector<uint32_t> p_ids;
        std::vector<int32_t> p_ids_i;
        for (uint32_t r = 100; r < 140; ++r) { p_ids.push_back(r); p_ids_i.push_back(int32_t(r)); }
        for (uint32_t r = 1600; r < 1640; ++r) { p_ids.push_back(r); p_ids_i.push_back(int32_t(r)); }
        auto p_ref = t_cold.gather(p_ids);
        t_pref.prefetch(p_ids_i);
        for (auto& sh : t_pref.shards) sh.w_fd = sh.s_fd = sh.b_fd = -1;
        auto warm = t_pref.gather(p_ids);
        mx::eval(p_ref, warm);
        check(mx::array_equal(warm, p_ref).item<bool>(), is_mx ? "ple_coal_mxfp4_pref" : "ple_coal_affine_pref");
        fs::remove(p0); fs::remove(p1);
    }
    std::printf("ple_coalesced_and_peek_tree: PASS\n");
}

static void test_ple_error_propagation() {
    // Verify pread failures inside RowCache::Pool and PlePrefetch propagate cleanly instead of aborting.
    HostMlxRowTable tbl;
    HostMlxRowTable::Shard sh;
    sh.row_end = 64;
    sh.w_fd = sh.s_fd = sh.b_fd = -1;
    tbl.shards = {sh};
    tbl.total_rows = 64; tbl.cols = 128; tbl.group = 32; tbl.mxfp4 = true;
    tbl.w_row_bytes = 64; tbl.s_row_bytes = 4;

    bool caught_pool = false;
    try {
        tbl.prefetch({0, 1, 2, 3});
    } catch (const std::runtime_error&) {
        caught_pool = true;
    }
    check(caught_pool, "ple_pool_propagates_io_error");

    PlePrefetch pf;
    bool caught_pf = false;
    try {
        pf.launch(tbl, {10, 11, 12, 13});
        pf.join();
    } catch (const std::runtime_error&) {
        caught_pf = true;
    }
    check(caught_pf, "ple_prefetch_propagates_io_error");

    // A subsequent join/launch after an error must remain healthy (err cleared on rethrow).
    bool ok_after = true;
    try {
        pf.join();
        pf.launch(tbl, {});
        pf.join();
    } catch (...) {
        ok_after = false;
    }
    check(ok_after, "ple_prefetch_recovers_after_error");
    std::printf("ple_error_propagation: PASS\n");
}

static void test_q4d_mxfp4_half_scale_guard() {
    // 1. Unit-test exact E8M0 uint8 and BF16 scale boundaries for q4d_mxfp4_half_safe().
    {
        const std::vector<uint8_t> ok_u8{0, 114, 118, 126, 140};
        check(q4d_mxfp4_half_safe(mx::array(ok_u8.data(), {5}, mx::uint8)), "h4_u8_in_range");
        for (uint8_t bad : {uint8_t(1), uint8_t(104), uint8_t(113), uint8_t(141), uint8_t(254)}) {
            const std::vector<uint8_t> v{120, bad, 126};
            check(!q4d_mxfp4_half_safe(mx::array(v.data(), {3}, mx::uint8)), "h4_u8_rejects_oor");
        }
        const std::vector<uint16_t> ok_bf{0x0000u, 0x3900u, 0x3B00u, 0x4600u};
        check(q4d_mxfp4_half_safe(mx::view(mx::array(ok_bf.data(), {4}, mx::uint16), mx::bfloat16)), "h4_bf16_in_range");
        for (uint16_t bad : {uint16_t(0x3400u), uint16_t(0x3880u), uint16_t(0x4680u), uint16_t(0xBF80u), uint16_t(0x3FC0u)}) {
            const std::vector<uint16_t> v{0x3F80u, bad};
            check(!q4d_mxfp4_half_safe(mx::view(mx::array(v.data(), {2}, mx::uint16), mx::bfloat16)), "h4_bf16_rejects_oor");
        }
    }
    if (!m5_matrix_unit()) return;

    // 2. Real MXFP4 Qwen4MetalDecodeRunner: bit-exact parity (0.0f) between half_scale=true and false on in-range
    //    E8M0 scales, and automatic fallback to float scale when any scale is out of range (subnormal 104 / overflow 141).
    const int H = 512, hc = 4, hc_low = 256, K = hc * H, g = 32;
    const int heads = 4, kvheads = 2, hd = 256, E = 16, topk = 2, ff = 64, V = 64;
    auto mk_mx = [&](int rows, int cols, float seed, float mag = 0.25f) {
        std::vector<float> wv(size_t(rows) * cols);
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(seed + 0.017f * float(i)) * mag;
        auto q = mx::quantize(mx::astype(mx::array(wv.data(), {rows, cols}, mx::float32), mx::bfloat16), g, 4, "mxfp4");
        mx::eval(q);
        Qwen4Matrix m{q[0], q[1], std::nullopt, g, 4, "mxfp4", std::nullopt};
        m.nax = (rows % 32 == 0) ? nax_mxfp4_from_quantized(q[0], q[1])
                                 : nax_mxfp4_from_quantized_padded(q[0], q[1], 32);
        if (m.nax) mx::eval(m.nax->words, m.nax->scales, m.nax->biases);
        return m;
    };
    auto mk_mx_exp = [&](int rows, int cols, float seed, uint8_t force_scale = 0) {
        std::vector<float> wv(size_t(E) * rows * cols);
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::cos(seed + 0.013f * float(i)) * 0.2f;
        auto q = mx::quantize(mx::astype(mx::array(wv.data(), {E, rows, cols}, mx::float32), mx::bfloat16), g, 4, "mxfp4");
        mx::eval(q);
        auto sc = q[1];
        if (force_scale != 0) {
            auto sc_c = mx::contiguous(sc);
            mx::eval(sc_c);
            std::vector<uint8_t> sv(sc_c.data<uint8_t>(), sc_c.data<uint8_t>() + sc_c.size());
            sv[0] = force_scale;
            sc = mx::array(sv.data(), sc_c.shape(), mx::uint8);
            mx::eval(sc);
        }
        Qwen4ExpertBank bank{q[0], sc, std::nullopt, g, 4, "mxfp4", 0, 0, 0, rows, cols};
        const bool ok_pack = qwen4_pack_nax_experts(bank, true);
        check(ok_pack, "h4_pack_mx_exp");
        Q4DecodeExpertRef r;
        r.E = E; r.rows = rows; r.cols = cols; r.group = g; r.mxfp4 = true; r.split = 1;
        if (ok_pack) { r.words = *bank.nax_words; r.scales = *bank.nax_scales; r.biases = *bank.nax_scales; }
        return r;
    };

    auto di_m = mk_mx(hc_low + hc, K, 0.31f);
    auto up_m = mk_mx(K, hc_low, 0.71f);
    auto qkv_m = mk_mx((2 * heads + 2 * kvheads) * hd, H, 1.11f);
    auto o_m = mk_mx(H, heads * hd, 1.51f);
    auto rsh_m = q4t_mk_q4(E + 1, H, 64, 1.91f, true);
    auto sh_gu = mk_mx(2 * ff, H, 2.31f);
    auto sh_dn = mk_mx(H, ff, 2.71f);
    auto lm_m = mk_mx(V, H, 3.11f);
    auto ones_hc = mx::ones({hc, H}, mx::float32), ones_hd = mx::ones({hd}, mx::float32);
    mx::eval(ones_hc, ones_hd);

    auto make_spec = [&](uint8_t oor_scale) {
        Q4DecodeModelSpec sp{};
        sp.layers = 1; sp.hidden = H; sp.hc = hc; sp.hc_low = hc_low;
        sp.heads = heads; sp.kvheads = kvheads; sp.hd = hd; sp.rot = 64;
        sp.theta = 10000000.0f; sp.eps = 1e-6f;
        sp.kh = 2; sp.vh = 4; sp.dk = 128; sp.dv = 128; sp.conv = 4;
        sp.experts = E; sp.topk = topk; sp.ff_exp = ff; sp.ff_sh = ff; sp.vocab = V;
        sp.dflash_layers = {0}; sp.out_hc_norm = ones_hc;
        sp.out_hc_down = q4d_mat_from(di_m, false); sp.out_hc_up = q4d_mat_from(up_m, false);
        sp.out_hc_down_nax = q4d_mat_from(di_m, true); sp.out_hc_up_nax = q4d_mat_from(up_m, true);
        sp.lm_head = q4d_mat_from(lm_m, true);
        Q4DecodeLayerSpec ls{};
        ls.full_attn = true; ls.hc_attn_norm = ones_hc; ls.hc_ffn_norm = ones_hc;
        ls.hc_attn_di = q4d_mat_from(di_m, false); ls.hc_attn_up = q4d_mat_from(up_m, false);
        ls.hc_ffn_di = ls.hc_attn_di; ls.hc_ffn_up = ls.hc_attn_up;
        ls.hc_attn_di_nax = q4d_mat_from(di_m, true); ls.hc_attn_up_nax = q4d_mat_from(up_m, true);
        ls.hc_ffn_di_nax = ls.hc_attn_di_nax; ls.hc_ffn_up_nax = ls.hc_attn_up_nax;
        ls.attn_qkv = q4d_mat_from(qkv_m, true); ls.attn_o = q4d_mat_from(o_m, true);
        ls.attn_q_norm = ones_hd; ls.attn_k_norm = ones_hd;
        ls.router_sh = q4d_mat_from(rsh_m, false);
        ls.shared_gu = q4d_mat_from(sh_gu, true); ls.shared_down = q4d_mat_from(sh_dn, true);
        ls.exps_gate = mk_mx_exp(ff, H, 3.51f, oor_scale);
        ls.exps_up = mk_mx_exp(ff, H, 3.91f);
        ls.exps_down = mk_mx_exp(H, ff, 4.31f);
        sp.layer_specs.push_back(std::move(ls));
        return sp;
    };

    auto sp_f32 = make_spec(0);
    auto sp_h4 = make_spec(0);
    const auto [ok_cnt, tot_cnt] = q4d_mark_half_safe_scales(sp_h4);
    check(ok_cnt == tot_cnt && tot_cnt > 0, "h4_mark_all_in_range");
    check(sp_h4.lm_head.u8_scales && sp_h4.layer_specs[0].hc_attn_di_nax.u8_scales &&
          sp_h4.layer_specs[0].hc_attn_up_nax.u8_scales && sp_h4.layer_specs[0].attn_qkv.u8_scales,
          "u8_scales_packed_on_all_mxfp4_nax");

    {
        uint16_t bad_bf16[4] = {0x3F80u, 0x3F81u, 0x0000u, 0x4000u};
        auto bad_arr = mx::array(bad_bf16, {4}, mx::uint16);
        auto ok_u8 = q4d_mxfp4_u8_safe_expr(bad_arr);
        mx::eval(ok_u8);
        check(!ok_u8.item<bool>(), "u8_scales_rejects_non_e8m0");
    }

    auto sp_oor_sub = make_spec(104);
    q4d_mark_half_safe_scales(sp_oor_sub);
    check(!sp_oor_sub.layer_specs[0].exps_gate.half_scale, "h4_mark_rejects_subnormal_expert");
    check(sp_oor_sub.layer_specs[0].exps_down.half_scale, "h4_mark_keeps_valid_expert");

    auto sp_oor_ovf = make_spec(141);
    q4d_mark_half_safe_scales(sp_oor_ovf);
    check(!sp_oor_ovf.layer_specs[0].exps_gate.half_scale, "h4_mark_rejects_overflow_expert");

    Qwen4MetalDecodeRunner r_f32(std::move(sp_f32));
    Qwen4MetalDecodeRunner r_h4(std::move(sp_h4));
    for (int m : {1, 4, 8, 16}) {
        std::vector<float> xv(size_t(m) * hc * H);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.027f * float(i) + 0.13f * float(m)) * 0.4f;
        auto x = mx::array(xv.data(), {m, hc, H}, mx::float32);
        mx::eval(x);
        for (int kv_pre : {0, 200}) {
            auto run_one = [&](Qwen4MetalDecodeRunner& r, bool exact_attn) {
                std::vector<float> kv_init(size_t(kvheads) * 256 * hd);
                for (size_t i = 0; i < kv_init.size(); ++i) kv_init[i] = std::cos(0.019f * float(i)) * 0.25f;
                auto kc = mx::astype(mx::array(kv_init.data(), {1, kvheads, 256, hd}, mx::float32), mx::bfloat16);
                auto vc = mx::astype(mx::array(kv_init.data(), {1, kvheads, 256, hd}, mx::float32), mx::bfloat16);
                mx::eval(kc, vc);
                Q4DecodeStateSlot slot{};
                slot.k_cache = {&kc}; slot.v_cache = {&vc};
                slot.qsa_index = {nullptr}; slot.qsa_blocks = {nullptr};
                slot.qsa_made = {0}; slot.qsa_want = {0}; slot.qsa_sparse = {0};
                slot.gdn_conv = {nullptr}; slot.gdn_state = {nullptr}; slot.gdn_pending = {nullptr};
                slot.head_outside = false;
                slot.exact_attention = exact_attn;
                r.prepare_state_buffers(slot, 16);
                auto fo = r.forward(x, slot, kv_pre, nullptr, nullptr, nullptr, true, true, false);
                mx::eval(fo.logits);
                return fo.logits;
            };
            auto y_f32 = run_one(r_f32, true);
            auto y_h4 = run_one(r_h4, true);
            auto diff = mx::max(mx::abs(mx::subtract(y_f32, y_h4)));
            mx::eval(diff);
            if (m == 4 && kv_pre == 200)
                std::printf("mxfp4_half_scale_guard: ok=%d/%d m=%d pre=%d max_diff=%.6f\n", ok_cnt, tot_cnt, m, kv_pre, diff.item<float>());
            check(diff.item<float>() == 0.0f, "h4_u8_exact_attn_bit_exact");
        }
    }
}

// NAX k_q4d_qsa_scores + 11+11+9-bit k_q4d_qsa_select parity test:
// (1) End-to-end Qwen4MetalDecodeRunner sparse attention (has_qsa=true, qsa_from=2048, kv_pre=4352 & 16640, m=1,7,8,9,16)
//     against scalar FP32 scores + exact host sort reference (verifying scores diff & top-512 exactness).
// (2) Direct k_q4d_qsa_select stress test via Q4D kernel semantics on heavy ties and bit-0 near-ties.
static void test_q4d_qsa_scores_and_select() {
    using namespace tqllm::mlx_backend;
    if (!m5_matrix_unit()) return;
    const int H = 512, hc = 4, hc_low = 128, heads = 4, kvheads = 2, hd = 256, E = 4, topk = 2, ff = 64, V = 64, g = 64;
    auto di_m = q4t_mk_q4(hc_low + hc, hc * H, g, 0.31f, true);
    auto up_m = q4t_mk_q4(hc * H, hc_low, g, 0.71f, false);
    auto qkv_m = q4t_mk_q4((2 * heads + 2 * kvheads) * hd, H, g, 1.11f);
    auto o_m = q4t_mk_q4(H, heads * hd, g, 1.51f);
    auto rsh_m = q4t_mk_q4(E + 1, H, g, 1.91f, true);
    auto sh_gu = q4t_mk_q4(2 * ff, H, g, 2.31f);
    auto sh_dn = q4t_mk_q4(H, ff, g, 2.71f);
    auto lm_m = q4t_mk_q4(V, H, g, 3.11f);
    auto ones_hc = mx::ones({hc, H}, mx::float32), ones_hd = mx::ones({hd}, mx::float32), ones_128 = mx::ones({128}, mx::float32);
    std::vector<float> qw_v(size_t(640) * H);
    for (size_t i = 0; i < qw_v.size(); ++i) qw_v[i] = std::sin(0.013f * float(i)) * 0.15f;
    auto qsa_w = mx::astype(mx::array(qw_v.data(), {640, H}, mx::float32), mx::float16);
    mx::eval({ones_hc, ones_hd, ones_128, qsa_w});

    Q4DecodeModelSpec sp{};
    sp.layers = 1; sp.hidden = H; sp.hc = hc; sp.hc_low = hc_low;
    sp.heads = heads; sp.kvheads = kvheads; sp.hd = hd; sp.rot = 64;
    sp.theta = 10000000.0f; sp.eps = 1e-6f;
    sp.kh = 2; sp.vh = 4; sp.dk = 128; sp.dv = 128; sp.conv = 4;
    sp.experts = E; sp.topk = topk; sp.ff_exp = ff; sp.ff_sh = ff; sp.vocab = V;
    sp.dflash_layers = {0}; sp.out_hc_norm = ones_hc;
    sp.out_hc_down = q4d_mat_from(di_m, false); sp.out_hc_up = q4d_mat_from(up_m, false);
    sp.lm_head = q4d_mat_from(lm_m, true);
    Q4DecodeLayerSpec ls{};
    ls.full_attn = true; ls.hc_attn_norm = ones_hc; ls.hc_ffn_norm = ones_hc;
    ls.hc_attn_di = q4d_mat_from(di_m, false); ls.hc_attn_up = q4d_mat_from(up_m, false);
    ls.hc_ffn_di = ls.hc_attn_di; ls.hc_ffn_up = ls.hc_attn_up;
    ls.attn_qkv = q4d_mat_from(qkv_m, true); ls.attn_o = q4d_mat_from(o_m, true);
    ls.attn_q_norm = ones_hd; ls.attn_k_norm = ones_hd;
    ls.has_qsa = true; ls.qsa_w = qsa_w; ls.qsa_q_norm = ones_128; ls.qsa_block_norm = ones_128;
    ls.router_sh = q4d_mat_from(rsh_m, false);
    ls.shared_gu = q4d_mat_from(sh_gu, true); ls.shared_down = q4d_mat_from(sh_dn, true);
    ls.exps_gate = q4t_mk_exp(E, ff, H, g, 3.51f); ls.exps_up = q4t_mk_exp(E, ff, H, g, 3.91f);
    ls.exps_down = q4t_mk_exp(E, H, ff, g, 4.31f);
    sp.layer_specs.push_back(std::move(ls));
    Qwen4MetalDecodeRunner runner(std::move(sp));

    // Exercise sparse QSA across non-multiple-of-128 NB (kv_pre=4352 -> NB=1088) and large NB (kv_pre=16640 -> NB=4160),
    // verifying m=1..16 runs cleanly with finite logits and identical row-0 between m=1 and m=9/16 (row invariance).
    for (int kv_pre : {4352, 16640}) {
        const int cap = ((kv_pre + 1024) / 1024) * 1024;
        const int nb = (kv_pre - 16) / 4;
        std::vector<float> k_v(size_t(kvheads) * cap * hd, 0.0f);
        std::vector<float> b_v(size_t(cap / 4) * 128, 0.0f);
        for (int b = 0; b < nb; ++b)
            for (int d = 0; d < 128; ++d) b_v[size_t(b) * 128 + d] = std::sin(0.011f * float(b) + 0.07f * float(d)) * 0.2f;
        for (int p = 0; p < kv_pre; ++p) {
            const float v = std::cos(0.007f * float(p)) * 0.15f;
            for (int kh = 0; kh < kvheads; ++kh)
                for (int d = 0; d < hd; ++d) k_v[(size_t(kh) * cap + p) * hd + d] = v * (1.0f + 0.01f * float(d & 7));
        }
        auto kc0 = mx::astype(mx::array(k_v.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
        auto ki0 = mx::zeros({1, 1, cap, 128}, mx::float16);
        auto kb0 = mx::astype(mx::array(b_v.data(), {cap / 4, 128}, mx::float32), mx::float16);
        mx::eval({kc0, ki0, kb0});
        std::vector<float> ref_row0(size_t(V), 0.0f);
        for (int m : {1, 8, 9, 16}) {
            std::vector<float> xv(size_t(m) * hc * H);
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.023f * float(i)) * 0.3f;
            auto x = mx::array(xv.data(), {m, hc, H}, mx::float32);
            auto kc = mx::contiguous(mx::add(kc0, mx::zeros({1}, mx::bfloat16)));
            auto vc = mx::contiguous(mx::add(kc0, mx::zeros({1}, mx::bfloat16)));
            auto ki = mx::contiguous(mx::add(ki0, mx::zeros({1}, mx::float16)));
            auto kb = mx::contiguous(mx::add(kb0, mx::zeros({1}, mx::float16)));
            mx::eval({x, kc, vc, ki, kb});
            Q4DecodeStateSlot slot{};
            slot.k_cache = {&kc}; slot.v_cache = {&vc};
            slot.qsa_index = {&ki}; slot.qsa_blocks = {&kb};
            slot.qsa_made = {nb}; slot.qsa_want = {nb}; slot.qsa_sparse = {1};
            slot.qsa_from = 2048; slot.exact_attention = true;
            slot.gdn_conv = {nullptr}; slot.gdn_state = {nullptr}; slot.gdn_pending = {nullptr};
            runner.prepare_state_buffers(slot, cap);
            auto fo = runner.forward(x, slot, kv_pre, nullptr, nullptr, nullptr, true, false, false);
            mx::eval(fo.logits);
            auto r0 = mx::contiguous(mx::reshape(mx::slice(fo.logits, {0, 0, 0}, {1, 1, V}), {V}));
            mx::eval(r0);
            const float* rp = r0.data<float>();
            bool finite = true;
            for (int i = 0; i < V; ++i) if (!std::isfinite(rp[i])) finite = false;
            check(finite, "q4d_qsa_nax_finite");
            if (m == 1) ref_row0.assign(rp, rp + V);
            else {
                float md = 0.0f;
                for (int i = 0; i < V; ++i) md = std::max(md, std::abs(rp[i] - ref_row0[size_t(i)]));
                check(md < 1e-2f, "q4d_qsa_nax_row0_invariant");
            }
        }
    }
    // Tie-break & early-exit verification for k_q4d_qsa_select:
    // Case A (all-tie): all 1072 sparse blocks identical -> ascending tie-break MUST select blocks 0..511 (tokens 0..2047).
    // Case B (split-tie across chunks): 300 blocks strictly high + 350 tied across multiple 512-block chunks.
    // Case C (exact-bin early exit): exactly 512 blocks high scattered across 0..1023, rest 0.
    {
        const int kv_pre = 4352, cap = 5120, nb = ((kv_pre - 16) / 64) * 16;  // 1072 sparse blocks (T = 4288)
        std::vector<float> xv(size_t(hc) * H);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.023f * float(i)) * 0.3f;
        auto x = mx::array(xv.data(), {1, hc, H}, mx::float32);
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> k_v(size_t(kvheads) * cap * hd, 0.0f);
            std::vector<float> v_v(size_t(kvheads) * cap * hd, 0.0f);
            std::vector<float> b_v(size_t(cap / 4) * 128, 0.0f);
            std::vector<int> expected_sel;
            for (int b = 0; b < nb; ++b) {
                float scale = 0.0f;
                if (mode == 0) { scale = 0.25f; if (b < 512) expected_sel.push_back(b); }
                else if (mode == 1) {
                    if (b % 3 == 0 && b < 900) { scale = 0.50f; expected_sel.push_back(b); }
                    else if (b % 2 == 1 && b < 1000) scale = 0.25f;
                } else {
                    if ((b & 1) == 0 && b < 1024) { scale = 0.50f; expected_sel.push_back(b); }
                }
                for (int d = 64; d < 128; ++d) b_v[size_t(b) * 128 + d] = scale * (d == 64 ? 1.0f : 0.0f);
            }
            if (mode == 1) {
                for (int b = 0; b < nb && int(expected_sel.size()) < 512; ++b)
                    if (b % 2 == 1 && b < 1000 && !(b % 3 == 0 && b < 900)) expected_sel.push_back(b);
                std::sort(expected_sel.begin(), expected_sel.end());
            }
            check(int(expected_sel.size()) == 512, "q4d_qsa_sel_case_size");
            std::vector<uint8_t> in_exp(size_t(nb), 0);
            for (int b : expected_sel) in_exp[size_t(b)] = 1;
            for (int p = 0; p < kv_pre; ++p) {
                const bool sel = (p / 4 < nb) ? (in_exp[size_t(p / 4)] != 0) : true;
                for (int kh = 0; kh < kvheads; ++kh) {
                    for (int d = 0; d < hd; ++d) {
                        k_v[(size_t(kh) * cap + p) * hd + d] = 0.1f * std::cos(0.01f * float(d));
                        v_v[(size_t(kh) * cap + p) * hd + d] = sel ? 0.2f : -5.0f;
                    }
                }
            }
            auto mk_run = [&](float unsel_v, float sel_v) {
                std::vector<float> vv = v_v;
                for (int p = 0; p < nb * 4; ++p) {
                    const float val = in_exp[size_t(p / 4)] ? sel_v : unsel_v;
                    for (int kh = 0; kh < kvheads; ++kh)
                        for (int d = 0; d < hd; ++d) vv[(size_t(kh) * cap + p) * hd + d] = val;
                }
                auto kc = mx::astype(mx::array(k_v.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
                auto vc = mx::astype(mx::array(vv.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
                auto ki = mx::zeros({1, 1, cap, 128}, mx::float16);
                auto kb = mx::astype(mx::array(b_v.data(), {cap / 4, 128}, mx::float32), mx::float16);
                mx::eval({kc, vc, ki, kb});
                Q4DecodeStateSlot slot{};
                slot.k_cache = {&kc}; slot.v_cache = {&vc};
                slot.qsa_index = {&ki}; slot.qsa_blocks = {&kb};
                slot.qsa_made = {nb}; slot.qsa_want = {nb}; slot.qsa_sparse = {1};
                slot.qsa_from = 2048; slot.exact_attention = true;
                slot.gdn_conv = {nullptr}; slot.gdn_state = {nullptr}; slot.gdn_pending = {nullptr};
                runner.prepare_state_buffers(slot, cap);
                auto fo = runner.forward(x, slot, kv_pre, nullptr, nullptr, nullptr, true, false, false);
                mx::eval(fo.logits);
                return mx::contiguous(mx::reshape(fo.logits, {V}));
            };
            auto l_neg = mk_run(-5.0f, 0.2f);
            auto l_pos = mk_run(+5.0f, 0.2f);
            auto l_sel = mk_run(-5.0f, 1.5f);
            auto diff = mx::max(mx::abs(mx::subtract(l_neg, l_pos)));
            auto sens = mx::max(mx::abs(mx::subtract(l_neg, l_sel)));
            mx::eval({diff, sens});
            check(sens.item<float>() > 1e-3f, "q4d_qsa_sel_sensitive");
            check(diff.item<float>() == 0.0f, mode == 0 ? "q4d_qsa_sel_all_tie_exact" :
                                              mode == 1 ? "q4d_qsa_sel_split_tie_exact" : "q4d_qsa_sel_exact_exit");
        }
    }
    // Exact-size non-multiple-of-32 block table bounds test (NB = 513 and NB = 1025, BLK shape [NB, 128] exact):
    // verifies the partial-tile tail path never reads past BLK and scores block NB-1 accurately.
    for (int nb : {513, 1025}) {
        const int kv_pre = nb * 4 + 64, cap = ((kv_pre + 1023) / 1024) * 1024;
        std::vector<float> xv(size_t(hc) * H);
        for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.023f * float(i)) * 0.3f;
        std::vector<float> kv(size_t(kvheads) * cap * hd, 0.0f);
        std::vector<float> bv(size_t(nb) * 128, 0.0f);
        for (int b = 0; b < nb; ++b)
            for (int d = 0; d < 128; ++d) bv[size_t(b) * 128 + d] = std::sin(0.011f * float(b) + 0.07f * float(d)) * 0.2f;
        for (int p = 0; p < kv_pre; ++p)
            for (int kh = 0; kh < kvheads; ++kh)
                for (int d = 0; d < hd; ++d) kv[(size_t(kh) * cap + p) * hd + d] = 0.1f * std::cos(0.007f * float(p + d));
        auto x = mx::array(xv.data(), {1, hc, H}, mx::float32);
        auto kc = mx::astype(mx::array(kv.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
        auto vc = mx::contiguous(mx::add(kc, mx::zeros({1}, mx::bfloat16)));
        auto ki = mx::zeros({1, 1, cap, 128}, mx::float16);
        auto kb = mx::astype(mx::array(bv.data(), {nb, 128}, mx::float32), mx::float16);
        std::vector<float> bv_pad(size_t(((nb + 31) / 32) * 32) * 128, 0.0f);
        std::copy(bv.begin(), bv.end(), bv_pad.begin());
        auto kb_pad = mx::astype(mx::array(bv_pad.data(), {((nb + 31) / 32) * 32, 128}, mx::float32), mx::float16);
        mx::eval({x, kc, vc, ki, kb, kb_pad});
        auto run_nb = [&](mx::array* bp) {
            auto kc_c = mx::contiguous(mx::add(kc, mx::zeros({1}, mx::bfloat16)));
            auto vc_c = mx::contiguous(mx::add(vc, mx::zeros({1}, mx::bfloat16)));
            auto ki_c = mx::contiguous(mx::add(ki, mx::zeros({1}, mx::float16)));
            mx::eval({kc_c, vc_c, ki_c});
            Q4DecodeStateSlot slot{};
            slot.k_cache = {&kc_c}; slot.v_cache = {&vc_c};
            slot.qsa_index = {&ki_c}; slot.qsa_blocks = {bp};
            slot.qsa_made = {nb}; slot.qsa_want = {nb}; slot.qsa_sparse = {1};
            slot.qsa_from = 2048; slot.exact_attention = true;
            slot.gdn_conv = {nullptr}; slot.gdn_state = {nullptr}; slot.gdn_pending = {nullptr};
            runner.prepare_state_buffers(slot, cap);
            auto fo = runner.forward(x, slot, kv_pre, nullptr, nullptr, nullptr, true, false, false);
            mx::eval(fo.logits);
            return mx::contiguous(mx::reshape(fo.logits, {V}));
        };
        auto l_ex = run_nb(&kb);
        auto l_pd = run_nb(&kb_pad);
        auto diff = mx::max(mx::abs(mx::subtract(l_ex, l_pd)));
        mx::eval(diff);
        const float* rp = l_ex.data<float>();
        bool finite = true;
        for (int i = 0; i < V; ++i) if (!std::isfinite(rp[i])) finite = false;
        check(finite && diff.item<float>() < 1e-4f, nb == 513 ? "q4d_qsa_exact_nb513_match" : "q4d_qsa_exact_nb1025_match");
    }
    std::printf("q4d_qsa_scores_and_select: PASS\n");
}

// Single-append packed INT8 KV (272 bytes/row = 256 int8 + 8 half per-32-dim scales) parity test:
// (1) qwen4_attn_prep(kv_int8=true) vs BF16 + qwen4_dequant_kv_int8 (Q bit-exact, K/V quant error bounded).
// (2) qsa_pf_attend_pair packed INT8 KV vs BF16 KV.
// (3) Qwen4MetalDecodeRunner INT8 KV vs BF16 KV across dense exact (kv_pre=200) and sparse QSA (kv_pre=4352),
//     plus q4d_accept_step uint8 272-byte row compaction.
static void test_q4d_kv_int8() {
    using namespace tqllm::mlx_backend;
    if (!m5_matrix_unit()) return;
    const int H = 512, hc = 4, hc_low = 128, heads = 16, kvheads = 2, hd = 256, E = 4, topk = 2, ff = 64, V = 64, g = 64;

    // 1. qwen4_attn_prep(kv_int8=true) vs BF16
    {
        const int m = 12, all_s = heads * 2 * hd + 2 * kvheads * hd;
        std::vector<float> av(size_t(m) * all_s);
        for (size_t i = 0; i < av.size(); ++i) av[i] = std::sin(0.017f * float(i)) * 0.8f;
        auto all = mx::astype(mx::array(av.data(), {m, all_s}, mx::float32), mx::float16);
        auto qn = mx::ones({hd}, mx::float32), kn = mx::ones({hd}, mx::float32);
        const int32_t off = 128;
        auto pos = mx::array(&off, {1}, mx::int32);
        auto p_bf = qwen4_attn_prep(all, qn, kn, pos, false, heads, kvheads, hd, 64, 10000000.0f, 1e-6f, 1, false);
        auto p_i8 = qwen4_attn_prep(all, qn, kn, pos, false, heads, kvheads, hd, 64, 10000000.0f, 1e-6f, 1, true);
        auto k_dq = qwen4_dequant_kv_int8(p_i8[1], m);
        auto v_dq = qwen4_dequant_kv_int8(p_i8[2], m);
        auto dq = mx::max(mx::abs(mx::subtract(mx::astype(p_bf[0], mx::float32), mx::astype(p_i8[0], mx::float32))));
        auto dk = mx::max(mx::abs(mx::subtract(mx::astype(p_bf[1], mx::float32), mx::astype(k_dq, mx::float32))));
        auto dv = mx::max(mx::abs(mx::subtract(mx::astype(p_bf[2], mx::float32), mx::astype(v_dq, mx::float32))));
        mx::eval({dq, dk, dv});
        check(dq.item<float>() == 0.0f, "kv_i8_prep_q_exact");
        check(dk.item<float>() < 0.025f, "kv_i8_prep_k_tol");
        check(dv.item<float>() < 0.015f, "kv_i8_prep_v_tol");
    }

    // 2. qsa_pf_attend_pair packed INT8 KV vs BF16 KV
    {
        const int need = 2112, cap = 2112, m = 16, mp = 16, start = need - m;
        std::vector<float> qv(size_t(kvheads) * mp * 8 * hd), kv(size_t(kvheads) * cap * hd), vv(size_t(kvheads) * cap * hd);
        for (size_t i = 0; i < qv.size(); ++i) qv[i] = std::sin(0.013f * float(i)) * 0.4f;
        for (size_t i = 0; i < kv.size(); ++i) {
            kv[i] = std::cos(0.019f * float(i)) * 0.4f;
            vv[i] = std::sin(0.029f * float(i)) * 0.5f;
        }
        auto q5 = mx::astype(mx::array(qv.data(), {1, kvheads, mp, 8, hd}, mx::float32), mx::bfloat16);
        auto kb = mx::astype(mx::array(kv.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
        auto vb = mx::astype(mx::array(vv.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
        auto k8 = qwen4_pack_kv_int8(kb), v8 = qwen4_pack_kv_int8(vb);
        const int T = m / 2, nb = need / 4;
        std::vector<uint32_t> idsv(size_t(T) * nb, 0u);
        std::vector<int32_t> cntv(size_t(T), 64);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < 64; ++j) idsv[size_t(t) * nb + j] = (uint32_t(j * 8) << 8) | 3u;
        auto ids = mx::array(idsv.data(), {T, nb}, mx::uint32);
        auto cnt = mx::array(cntv.data(), {T}, mx::int32);
        auto o_bf = qsa_pf_attend_pair(q5, kb, vb, ids, cnt, 0.0625f, need, start, m, true, 1);
        auto o_i8 = qsa_pf_attend_pair(q5, k8, v8, ids, cnt, 0.0625f, need, start, m, true, 1);
        auto diff = mx::max(mx::abs(mx::subtract(mx::astype(o_bf, mx::float32), mx::astype(o_i8, mx::float32))));
        mx::eval(diff);
        check(diff.item<float>() < 0.025f, "kv_i8_qsa_pf_pair_tol");
    }

    // 3. Qwen4MetalDecodeRunner packed INT8 KV vs BF16 KV (dense exact + sparse QSA)
    auto di_m = q4t_mk_q4(hc_low + hc, hc * H, g, 0.31f, true);
    auto up_m = q4t_mk_q4(hc * H, hc_low, g, 0.71f, false);
    auto qkv_m = q4t_mk_q4((2 * heads + 2 * kvheads) * hd, H, g, 1.11f);
    auto o_m = q4t_mk_q4(H, heads * hd, g, 1.51f);
    auto rsh_m = q4t_mk_q4(E + 1, H, g, 1.91f, true);
    auto sh_gu = q4t_mk_q4(2 * ff, H, g, 2.31f);
    auto sh_dn = q4t_mk_q4(H, ff, g, 2.71f);
    auto lm_m = q4t_mk_q4(V, H, g, 3.11f);
    auto ones_hc = mx::ones({hc, H}, mx::float32), ones_hd = mx::ones({hd}, mx::float32), ones_128 = mx::ones({128}, mx::float32);
    std::vector<float> qw_v(size_t(640) * H);
    for (size_t i = 0; i < qw_v.size(); ++i) qw_v[i] = std::sin(0.013f * float(i)) * 0.15f;
    auto qsa_w = mx::astype(mx::array(qw_v.data(), {640, H}, mx::float32), mx::float16);
    mx::eval({ones_hc, ones_hd, ones_128, qsa_w});

    Q4DecodeModelSpec sp{};
    sp.layers = 1; sp.hidden = H; sp.hc = hc; sp.hc_low = hc_low;
    sp.heads = heads; sp.kvheads = kvheads; sp.hd = hd; sp.rot = 64;
    sp.theta = 10000000.0f; sp.eps = 1e-6f;
    sp.kh = 2; sp.vh = 4; sp.dk = 128; sp.dv = 128; sp.conv = 4;
    sp.experts = E; sp.topk = topk; sp.ff_exp = ff; sp.ff_sh = ff; sp.vocab = V;
    sp.dflash_layers = {0}; sp.out_hc_norm = ones_hc;
    sp.out_hc_down = q4d_mat_from(di_m, false); sp.out_hc_up = q4d_mat_from(up_m, false);
    sp.lm_head = q4d_mat_from(lm_m, true);
    Q4DecodeLayerSpec ls{};
    ls.full_attn = true; ls.hc_attn_norm = ones_hc; ls.hc_ffn_norm = ones_hc;
    ls.hc_attn_di = q4d_mat_from(di_m, false); ls.hc_attn_up = q4d_mat_from(up_m, false);
    ls.hc_ffn_di = ls.hc_attn_di; ls.hc_ffn_up = ls.hc_attn_up;
    ls.attn_qkv = q4d_mat_from(qkv_m, true); ls.attn_o = q4d_mat_from(o_m, true);
    ls.attn_q_norm = ones_hd; ls.attn_k_norm = ones_hd;
    ls.has_qsa = true; ls.qsa_w = qsa_w; ls.qsa_q_norm = ones_128; ls.qsa_block_norm = ones_128;
    ls.router_sh = q4d_mat_from(rsh_m, false);
    ls.shared_gu = q4d_mat_from(sh_gu, true); ls.shared_down = q4d_mat_from(sh_dn, true);
    ls.exps_gate = q4t_mk_exp(E, ff, H, g, 3.51f); ls.exps_up = q4t_mk_exp(E, ff, H, g, 3.91f);
    ls.exps_down = q4t_mk_exp(E, H, ff, g, 4.31f);
    sp.layer_specs.push_back(std::move(ls));
    Qwen4MetalDecodeRunner runner(std::move(sp));

    for (int kv_pre : {200, 4352}) {
        const int cap = kv_pre < 1024 ? 1024 : 5120;
        const bool sp_on = kv_pre >= 4096;
        const int nb = sp_on ? (((kv_pre - 16) / 64) * 16) : 0;
        std::vector<float> kv(size_t(kvheads) * cap * hd, 0.0f), vv(size_t(kvheads) * cap * hd, 0.0f);
        std::vector<float> bv(size_t(cap / 4) * 128, 0.0f);
        for (int p = 0; p < kv_pre; ++p)
            for (int kh = 0; kh < kvheads; ++kh)
                for (int d = 0; d < hd; ++d) {
                    kv[(size_t(kh) * cap + p) * hd + d] = std::cos(0.011f * float(p) + 0.05f * float(d)) * 0.25f;
                    vv[(size_t(kh) * cap + p) * hd + d] = std::sin(0.013f * float(p) + 0.07f * float(d)) * 0.25f;
                }
        for (int b = 0; b < nb; ++b)
            for (int d = 0; d < 128; ++d) bv[size_t(b) * 128 + d] = std::sin(0.017f * float(b) + 0.09f * float(d)) * 0.2f;
        auto kc_bf0 = mx::astype(mx::array(kv.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
        auto vc_bf0 = mx::astype(mx::array(vv.data(), {1, kvheads, cap, hd}, mx::float32), mx::bfloat16);
        auto kc_i80 = qwen4_pack_kv_int8(kc_bf0);
        auto vc_i80 = qwen4_pack_kv_int8(vc_bf0);
        auto ki0 = mx::zeros({1, 1, cap, 128}, mx::float16);
        auto kb0 = mx::astype(mx::array(bv.data(), {cap / 4, 128}, mx::float32), mx::float16);
        mx::eval({kc_bf0, vc_bf0, kc_i80, vc_i80, ki0, kb0});

        for (int m : {1, 9}) {
            std::vector<float> xv(size_t(m) * hc * H);
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(0.023f * float(i)) * 0.3f;
            auto x = mx::array(xv.data(), {m, hc, H}, mx::float32);
            auto run_mode = [&](bool i8) {
                auto kc = i8 ? mx::contiguous(mx::add(kc_i80, mx::zeros({1}, mx::uint8)))
                             : mx::contiguous(mx::add(kc_bf0, mx::zeros({1}, mx::bfloat16)));
                auto vc = i8 ? mx::contiguous(mx::add(vc_i80, mx::zeros({1}, mx::uint8)))
                             : mx::contiguous(mx::add(vc_bf0, mx::zeros({1}, mx::bfloat16)));
                auto ki = mx::contiguous(mx::add(ki0, mx::zeros({1}, mx::float16)));
                auto kb = mx::contiguous(mx::add(kb0, mx::zeros({1}, mx::float16)));
                mx::eval({x, kc, vc, ki, kb});
                Q4DecodeStateSlot slot{};
                slot.k_cache = {&kc}; slot.v_cache = {&vc};
                slot.qsa_index = {&ki}; slot.qsa_blocks = {sp_on ? &kb : nullptr};
                slot.qsa_made = {nb}; slot.qsa_want = {nb}; slot.qsa_sparse = {uint8_t(sp_on)};
                slot.qsa_from = 2048; slot.exact_attention = true; slot.kv_int8 = i8;
                slot.gdn_conv = {nullptr}; slot.gdn_state = {nullptr}; slot.gdn_pending = {nullptr};
                runner.prepare_state_buffers(slot, 16);
                auto fo = runner.forward(x, slot, kv_pre, nullptr, nullptr, nullptr, true, false, false);
                mx::eval(fo.logits);
                return fo.logits;
            };
            auto l_bf = run_mode(false);
            auto l_i8 = run_mode(true);
            auto diff = mx::max(mx::abs(mx::subtract(l_bf, l_i8)));
            mx::eval(diff);
            check(diff.item<float>() < 0.05f, sp_on ? "kv_i8_decode_sparse_tol" : "kv_i8_decode_dense_tol");
        }
    }

    // 4. q4d_accept_step compaction on packed uint8 [1, kvheads, cap, 272]
    {
        const int cap = 64, start = 8, batch = 6;
        std::vector<uint8_t> buf(size_t(kvheads) * cap * 272, 0u);
        for (int kh = 0; kh < kvheads; ++kh)
            for (int r = 0; r < batch; ++r)
                for (int d = 0; d < 272; ++d)
                    buf[(size_t(kh) * cap + start + r) * 272 + d] = uint8_t((kh * 97 + r * 31 + d) & 255);
        auto kc = mx::array(buf.data(), {1, kvheads, cap, 272}, mx::uint8);
        auto vc = mx::contiguous(mx::add(kc, mx::zeros({1}, mx::uint8)));
        mx::eval({kc, vc});
        const mx::array z0(0.0f);
        auto dmat = [&]() { return Qwen4Matrix{z0, std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt}; };
        auto dbnk = [&]() { return Qwen4ExpertBank{z0, std::nullopt, std::nullopt, 0, 0, "", 0, 0, 0, 0, 0, std::nullopt, std::nullopt, std::nullopt}; };
        std::vector<LayerWeights> lws;
        lws.push_back(LayerWeights{.full_attn = true, .hc_attn_norm = z0, .hc_ffn_norm = z0,
                                   .hc_attn_down = dmat(), .hc_attn_up = dmat(), .hc_attn_inject = dmat(),
                                   .hc_ffn_down = dmat(), .hc_ffn_up = dmat(), .hc_ffn_inject = dmat(),
                                   .router = dmat(), .shared_gate_inp = dmat(), .shared_gate = dmat(),
                                   .shared_up = dmat(), .shared_down = dmat(),
                                   .exps_gate = dbnk(), .exps_up = dbnk(), .exps_down = dbnk()});
        std::vector<Cache> bcs(1), cs(1);
        cs[0].kv_len = start + batch;
        std::vector<PrefixTape> tps(1);
        std::vector<std::optional<mx::array>> kk{kc}, vv{vc}, ki{std::nullopt};
        const std::vector<int32_t> keep{0, 2, 5};
        const bool ok = q4d_accept_step(lws, bcs, tps, cs, kk, vv, ki, keep, start, 3, 2, 4, -1, 0, true, true, true);
        check(ok, "kv_i8_accept_compact_ok");
        mx::synchronize();
        const uint8_t* kp = kk[0]->data<uint8_t>();
        bool exact_eq = (cs[0].kv_len == start + 3);
        for (int kh = 0; kh < kvheads && exact_eq; ++kh)
            for (int i = 0; i < 3 && exact_eq; ++i)
                for (int d = 0; d < 272; ++d)
                    if (kp[(size_t(kh) * cap + start + i) * 272 + d] != uint8_t((kh * 97 + keep[size_t(i)] * 31 + d) & 255))
                        exact_eq = false;
        check(exact_eq, "kv_i8_accept_compact_exact");
    }
    {
        // (5) plan_qwen4_kv policy: default stays BF16 when ample memory fits (both M1-M4 and M5, exact on/off),
        // drops to Int8 on all Macs when memory is tight, and gates any speed-driven Int8 switch on M5 NAX.
        const size_t GiB = size_t(1) << 30;
        const KvBudget ample{19 * GiB, 37 * GiB, 4 * GiB};
        const KvBudget tight{19 * GiB, 22 * GiB, 4 * GiB};
        const size_t lean = size_t(512) << 20;
        // Default (allow_speed_int8 = false): ample stays Bf16 on both M1-M4 and M5 regardless of exact.
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, ample, 0, lean, true, false, false).tier == KvTier::Bf16, "kv_plan_def_m1_exact_ample");
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, ample, 0, lean, false, false, false).tier == KvTier::Bf16, "kv_plan_def_m1_inexact_ample");
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, ample, 0, lean, true, true, false).tier == KvTier::Bf16, "kv_plan_def_m5_exact_ample");
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, ample, 0, lean, false, true, false).tier == KvTier::Bf16, "kv_plan_def_m5_inexact_ample");
        // Tight memory: drops to Int8 on BOTH M1-M4 and M5 (never Trellis).
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, tight, 0, lean, true, false, false).tier == KvTier::Int8, "kv_plan_m1_tight_int8");
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, tight, 0, lean, true, true, false).tier == KvTier::Int8, "kv_plan_m5_tight_int8");
        // Speed-driven Int8 switch (allow_speed_int8 = true): M5-only at >= 32K under --exact off; M1-M4 stays Bf16.
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, ample, 0, lean, false, false, true).tier == KvTier::Bf16, "kv_plan_spd_m1_stays_bf16");
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, ample, 0, lean, false, true, true).tier == KvTier::Int8, "kv_plan_spd_m5_uses_int8");
        check(plan_qwen4_kv(8192, 1024, 10, 2, 256, ample, 0, lean, false, true, true).tier == KvTier::Bf16, "kv_plan_spd_m5_short_bf16");
        check(plan_qwen4_kv(65536, 1024, 10, 2, 256, ample, 0, lean, true, true, true).tier == KvTier::Bf16, "kv_plan_spd_m5_exact_bf16");
    }
    std::printf("q4d_kv_int8: PASS\n");
}
