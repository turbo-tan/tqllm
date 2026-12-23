#pragma once

// Decode-specific unit tests included from tests/mlx_qwen4_ops.cpp.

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

static void test_q4d_hc_low_320() {
    if (!m5_matrix_unit()) return;
    const int H = 256, hc = 4, hc_low = 320, K = hc * H, g = 64;
    const int heads = 4, kvheads = 2, hd = 256, E = 16, topk = 2, ff = 64, V = 64;
    auto mk_q4 = [&](int rows, int cols, float seed, bool pad32 = false) {
        std::vector<float> wv(size_t(rows) * cols);
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::sin(seed + 0.017f * float(i)) * 0.25f;
        auto q = mx::quantize(mx::astype(mx::array(wv.data(), {rows, cols}, mx::float32), mx::bfloat16), g, 4, "affine");
        mx::eval(q);
        Qwen4Matrix m{q[0], q[1], q[2], g, 4, "affine", std::nullopt};
        if (pad32) {
            m.nax = nax_affine_from_quantized_padded(q[0], q[1], q[2], g, 32);
        } else if (rows % 32 == 0) {
            m.nax = nax_affine_from_quantized(q[0], q[1], q[2], g);
        }
        if (m.nax) mx::eval(m.nax->words, m.nax->scales, m.nax->biases);
        return m;
    };
    auto mk_exp = [&](int rows, int cols, float seed) {
        std::vector<float> wv(size_t(E) * rows * cols);
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = std::cos(seed + 0.013f * float(i)) * 0.15f;
        auto q = mx::quantize(mx::astype(mx::array(wv.data(), {E, rows, cols}, mx::float32), mx::bfloat16), g, 4, "affine");
        mx::eval(q);
        Qwen4ExpertBank bank{q[0], q[1], q[2], g, 4, "affine", 0, 0, 0, rows, cols};
        const bool ok_pack = qwen4_pack_nax_experts(bank, true);
        check(ok_pack, "hc_low_320_pack_exp");
        Q4DecodeExpertRef r;
        r.E = E; r.rows = rows; r.cols = cols; r.group = g; r.mxfp4 = false; r.split = 1;
        if (ok_pack) { r.words = *bank.nax_words; r.scales = *bank.nax_scales; r.biases = *bank.nax_biases; }
        return r;
    };

    auto di_m = mk_q4(hc_low + hc, K, 0.3f, true);
    auto up_m = mk_q4(K, hc_low, 0.7f, false);
    auto qkv_m = mk_q4((2 * heads + 2 * kvheads) * hd, H, 1.1f);
    auto o_m = mk_q4(H, heads * hd, 1.5f);
    auto rsh_m = mk_q4(E + 1, H, 1.9f, true);
    auto sh_gu = mk_q4(2 * ff, H, 2.3f);
    auto sh_dn = mk_q4(H, ff, 2.7f);
    auto lm_m = mk_q4(V, H, 3.1f);
    auto ones_hc = mx::ones({hc, H}, mx::float32);
    auto ones_hd = mx::ones({hd}, mx::float32);
    mx::eval(ones_hc, ones_hd);

    Q4DecodeModelSpec sp{};
    sp.layers = 1; sp.hidden = H; sp.hc = hc; sp.hc_low = hc_low;
    sp.heads = heads; sp.kvheads = kvheads; sp.hd = hd; sp.rot = 64;
    sp.theta = 10000000.0f; sp.eps = 1e-6f;
    sp.kh = 2; sp.vh = 4; sp.dk = 128; sp.dv = 128; sp.conv = 4;
    sp.experts = E; sp.topk = topk; sp.ff_exp = ff; sp.ff_sh = ff; sp.vocab = V;
    sp.dflash_layers = {0};
    sp.out_hc_norm = ones_hc;
    sp.out_hc_down = q4d_mat_from(di_m, false);
    sp.out_hc_up = q4d_mat_from(up_m, false);
    sp.lm_head = q4d_mat_from(lm_m, true);

    Q4DecodeLayerSpec ls{};
    ls.full_attn = true;
    ls.hc_attn_norm = ones_hc; ls.hc_ffn_norm = ones_hc;
    ls.hc_attn_di = q4d_mat_from(di_m, false); ls.hc_attn_up = q4d_mat_from(up_m, false);
    ls.hc_ffn_di = ls.hc_attn_di; ls.hc_ffn_up = ls.hc_attn_up;
    ls.hc_attn_di_nax = q4d_mat_from(di_m, true); ls.hc_attn_up_nax = q4d_mat_from(up_m, true);
    ls.hc_ffn_di_nax = ls.hc_attn_di_nax; ls.hc_ffn_up_nax = ls.hc_attn_up_nax;
    ls.attn_qkv = q4d_mat_from(qkv_m, true); ls.attn_o = q4d_mat_from(o_m, true);
    ls.attn_q_norm = ones_hd; ls.attn_k_norm = ones_hd;
    ls.router_sh = q4d_mat_from(rsh_m, false);
    ls.shared_gu = q4d_mat_from(sh_gu, true); ls.shared_down = q4d_mat_from(sh_dn, true);
    ls.exps_gate = mk_exp(ff, H, 3.5f); ls.exps_up = mk_exp(ff, H, 3.9f); ls.exps_down = mk_exp(H, ff, 4.3f);
    sp.layer_specs.push_back(std::move(ls));

    Qwen4MetalDecodeRunner runner(std::move(sp));
    auto kc = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16);
    auto vc = mx::zeros({1, kvheads, 64, hd}, mx::bfloat16);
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
        auto ref = qwen4_hc_up_mix(hn, low, up_m);
        auto err = mx::max(mx::abs(mx::subtract(got, ref)));
        mx::eval(err);
        const std::string tag = "hc_low_320_m" + std::to_string(m);
        check(err.item<float>() < 5e-2f, tag.c_str());
    }
}
