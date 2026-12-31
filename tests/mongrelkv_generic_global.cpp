// Self-contained unit & parity tests for MKKV scope_id = 8 (MK_SCOPE_GENERIC_GLOBAL),
// Gemma 4 30L (gemma-4-26B-A4B), Gemma 4 60L (gemma-4-31B), Gemma 4 E2B, and pure-GQA models.
// Strictly ASCII; linked into test-mongrelkv.

#include "mongrelkv_test.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_fast.hpp"

#include <mongrelkv.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace tqllm;

int g_local_failures = 0;

#define CHECK_GG(cond, msg)                                                           \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
            ++g_local_failures;                                                       \
        }                                                                             \
    } while (0)

MkkvTargetContract make_gemma4_contract(
    uint32_t n_layers,
    uint32_t n_kv_from_start,
    const std::set<uint16_t> & global_ids,
    uint32_t global_kv_heads,
    uint32_t swa_kv_heads,
    uint32_t global_hd = 512u,
    uint32_t swa_hd = 256u,
    uint32_t context_len = 4096u) {
    MkkvTargetContract c;
    c.context_length = context_len;
    c.is_recurrent_model = false;
    c.layers.reserve(n_layers);
    for (uint32_t il = 0; il < n_layers; ++il) {
        const bool is_glob = global_ids.count(static_cast<uint16_t>(il)) != 0u;
        MkkvTargetLayerContract tc;
        tc.layer_id = static_cast<uint16_t>(il);
        tc.is_global = is_glob;
        tc.has_kv = (il < n_kv_from_start);
        tc.n_kv_heads = is_glob ? global_kv_heads : swa_kv_heads;
        tc.head_dim = is_glob ? global_hd : swa_hd;
        tc.rope_style = is_glob ? MongrelKvRopeStyle::Gemma4Proportional : MongrelKvRopeStyle::NeoX;
        tc.rope_dim = is_glob ? (global_hd / 4u) : swa_hd;
        tc.rope_base = is_glob ? 1000000.0 : 10000.0;
        tc.freq_scale = 1.0;
        tc.has_k_norm_after_rope = false;
        tc.ext_factor = 0.0;
        c.layers.push_back(std::move(tc));
    }
    return c;
}

MkkvTargetContract make_pure_gqa_contract(
    uint32_t n_layers,
    uint32_t n_kv_heads,
    uint32_t head_dim = 128u,
    uint32_t context_len = 4096u) {
    MkkvTargetContract c;
    c.context_length = context_len;
    c.is_recurrent_model = false;
    c.layers.reserve(n_layers);
    for (uint32_t il = 0; il < n_layers; ++il) {
        MkkvTargetLayerContract tc;
        tc.layer_id = static_cast<uint16_t>(il);
        tc.is_global = true;
        tc.has_kv = true;
        tc.n_kv_heads = n_kv_heads;
        tc.head_dim = head_dim;
        tc.rope_style = MongrelKvRopeStyle::NeoX;
        tc.rope_dim = head_dim;
        tc.rope_base = 1000000.0;
        tc.freq_scale = 1.0;
        tc.has_k_norm_after_rope = false;
        tc.ext_factor = 0.0;
        c.layers.push_back(std::move(tc));
    }
    return c;
}

std::vector<MkkvExportLayer> build_global_export_layers(
    const std::vector<uint16_t> & layer_ids,
    uint32_t n_tokens,
    uint16_t n_kv_heads,
    uint16_t head_dim,
    bool mixed_v2,
    MongrelKvQuant v1_quant) {
    std::vector<MkkvExportLayer> out;
    out.reserve(layer_ids.size());
    const size_t elems = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;
    for (size_t i = 0; i < layer_ids.size(); ++i) {
        MkkvExportLayer el;
        el.layer_id = layer_ids[i];
        el.is_global = true;
        el.head_dim = head_dim;
        if (mixed_v2) {
            const size_t r = i % 3u;
            el.quant = (r == 0u) ? MongrelKvQuant::Bf16
                                 : (r == 1u ? MongrelKvQuant::Int8Group32 : MongrelKvQuant::Int4Group32);
        } else {
            el.quant = v1_quant;
        }
        el.k_f32.resize(elems);
        el.v_f32.resize(elems);
        for (size_t j = 0; j < elems; ++j) {
            const float x = static_cast<float>(static_cast<int>(((j * 37u + i * 19u) % 257u)) - 128) * 0.01f;
            el.k_f32[j] = x;
            el.v_f32[j] = -0.5f * x;
        }
        out.push_back(std::move(el));
    }
    return out;
}

void check_parse_parity_gg(const uint8_t * data, size_t len, int strict_bolt, const char * tag) {
    mk_mkkv_page_t c_page{};
    const mk_status_t c_st = mk_mkkv_parse(data, len, strict_bolt, &c_page);
    mk_fast::MkkvParsedPage f_page;
    const mk_status_t f_st = mk_fast::mkkv_parse_and_validate(data, len, strict_bolt, f_page);
    if (c_st != f_st) {
        std::fprintf(stderr, "FAIL %s: mk_mkkv_parse=%s vs mkkv_parse_and_validate=%s\n",
                     tag, mk_status_str(c_st), mk_status_str(f_st));
        ++g_local_failures;
    }
    if (c_st == MK_OK && f_st == MK_OK) {
        CHECK_GG(c_page.version == f_page.version &&
                 c_page.scope == f_page.scope &&
                 c_page.n_kv_heads == f_page.n_kv_heads &&
                 c_page.n_tokens == f_page.n_tokens &&
                 c_page.n_layers == f_page.n_layers &&
                 c_page.layers != nullptr &&
                 f_page.layers.size() == c_page.n_layers,
                 tag);
        for (uint16_t i = 0; i < c_page.n_layers; ++i) {
            CHECK_GG(c_page.layers[i].layer_id == f_page.layers[i].layer_id &&
                     c_page.layers[i].head_dim == f_page.layers[i].head_dim &&
                     c_page.layers[i].is_global == f_page.layers[i].is_global &&
                     c_page.layers[i].quant == f_page.layers[i].quant,
                     tag);
        }
    }
    if (c_st == MK_OK) mk_mkkv_page_free(&c_page);
}

void verify_roundtrip_and_hydration(
    const char * label,
    const std::vector<uint16_t> & global_layers,
    const MkkvTargetContract & target,
    uint32_t n_tokens,
    uint16_t global_kv_heads,
    uint16_t global_hd,
    size_t expected_skipped_swa,
    bool mixed_v2,
    MongrelKvQuant v1_quant,
    uint32_t pos_offset,
    uint32_t captured_origin) {
    const std::vector<uint8_t> gflags(global_layers.size(), 1u);
    const auto scope_opt = select_mkkv_export_scope(global_layers, gflags);
    CHECK_GG(scope_opt.has_value() && *scope_opt == static_cast<uint8_t>(MK_SCOPE_GENERIC_GLOBAL), label);
    if (!scope_opt.has_value()) return;

    const auto ex_layers = build_global_export_layers(
        global_layers, n_tokens, global_kv_heads, global_hd, mixed_v2, v1_quant);
    std::vector<uint8_t> wire;
    const auto enc_err = encode_mkkv_page(
        *scope_opt, mixed_v2, v1_quant, n_tokens, global_kv_heads, ex_layers,
        /*strict_bolt_geometry=*/false, wire);
    CHECK_GG(enc_err.ok() && wire.size() >= MK_MKKV_HEADER_BYTES && wire[6] == 8u, label);
    if (!enc_err.ok()) return;

    // Parity between canonical C11 parser and fast-load parser (both strict=0 and strict=1).
    check_parse_parity_gg(wire.data(), wire.size(), 0, label);
    check_parse_parity_gg(wire.data(), wire.size(), 1, label);

    mk_mkkv_page_t c_strict{};
    CHECK_GG(mk_mkkv_parse(wire.data(), wire.size(), 1, &c_strict) == MK_ERR_BAD_HEADER,
             "strict_bolt_geometry=1 must reject scope_id=8");

    MongrelKvConfig cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    MongrelKvLoadRequest lr;
    lr.has_inline_page = true;
    lr.inline_page_bytes = wire;
    lr.pos_offset = pos_offset;
    lr.captured_token_origin = captured_origin;
    lr.tenant_id = label;

    MongrelKvVerifiedPage vp;
    const auto lerr = load_and_verify_mongrel_kv(cfg, lr, vp);
    CHECK_GG(lerr.ok() && vp.format == MongrelKvFormat::Mkkv && vp.n_tokens == n_tokens, label);
    if (!lerr.ok()) return;

    MkkvHydrationPlan plan_full, plan_direct;
    const auto e_full = plan_mkkv_hydration(vp, target, plan_full, MongrelKvStageMode::FullHostF32AndBf16);
    const auto e_dir = plan_mkkv_hydration(vp, target, plan_direct, MongrelKvStageMode::Bf16Direct);
    CHECK_GG(e_full.ok() && e_dir.ok(), label);
    if (!e_full.ok() || !e_dir.ok()) return;

    CHECK_GG(plan_full.layers.size() == global_layers.size(), label);
    CHECK_GG(plan_direct.layers.size() == global_layers.size(), label);
    CHECK_GG(plan_full.skipped_swa_layers.size() == expected_skipped_swa, label);
    CHECK_GG(plan_direct.skipped_swa_layers.size() == expected_skipped_swa, label);
    CHECK_GG(plan_full.new_position == pos_offset + n_tokens, label);
    CHECK_GG(plan_full.sparse_global_only == (expected_skipped_swa > 0u), label);

    for (size_t i = 0; i < global_layers.size(); ++i) {
        const auto & sf = plan_full.layers[i];
        const auto & sd = plan_direct.layers[i];
        CHECK_GG(sf.layer_id == global_layers[i] && sd.layer_id == global_layers[i], label);
        CHECK_GG(sf.is_global && sd.is_global, label);
        CHECK_GG(sf.n_kv_heads == global_kv_heads && sf.head_dim == global_hd, label);
        CHECK_GG(sf.k_bf16_bytes() == sd.k_bf16_bytes() && sf.v_bf16_bytes() == sd.v_bf16_bytes(), label);
        CHECK_GG(std::memcmp(sf.k_bf16_raw(), sd.k_bf16_raw(), sf.k_bf16_bytes()) == 0, label);
        CHECK_GG(std::memcmp(sf.v_bf16_raw(), sd.v_bf16_raw(), sf.v_bf16_bytes()) == 0, label);
    }
}

void test_gemma4_30l_60l_e2b_and_pure_gqa() {
    // 1. Gemma 4 30L (gemma-4-26B-A4B): global [5,11,17,23,29], 2 global KV heads / 8 SWA KV heads.
    const std::vector<uint16_t> g30 = {5, 11, 17, 23, 29};
    const MkkvTargetContract c30 = make_gemma4_contract(
        30u, 30u, std::set<uint16_t>(g30.begin(), g30.end()), 2u, 8u);
    verify_roundtrip_and_hydration("gemma4_30l_v1_bf16", g30, c30, 4u, 2u, 512u, 25u, false, MongrelKvQuant::Bf16, 0u, 0u);
    verify_roundtrip_and_hydration("gemma4_30l_v1_int8", g30, c30, 4u, 2u, 512u, 25u, false, MongrelKvQuant::Int8Group32, 0u, 0u);
    verify_roundtrip_and_hydration("gemma4_30l_v1_int4_rope", g30, c30, 4u, 2u, 512u, 25u, false, MongrelKvQuant::Int4Group32, 32u, 8u);
    verify_roundtrip_and_hydration("gemma4_30l_v2_mixed_rope", g30, c30, 4u, 2u, 512u, 25u, true, MongrelKvQuant::Bf16, 16u, 0u);

    // 2. Gemma 4 60L (gemma-4-31B): global [5,11,17,23,29,35,41,47,53,59], 4 global KV heads / 16 SWA KV heads.
    const std::vector<uint16_t> g60 = {5, 11, 17, 23, 29, 35, 41, 47, 53, 59};
    const MkkvTargetContract c60 = make_gemma4_contract(
        60u, 60u, std::set<uint16_t>(g60.begin(), g60.end()), 4u, 16u);
    verify_roundtrip_and_hydration("gemma4_60l_v1_int4", g60, c60, 4u, 4u, 512u, 50u, false, MongrelKvQuant::Int4Group32, 0u, 0u);
    verify_roundtrip_and_hydration("gemma4_60l_v2_mixed_rope", g60, c60, 4u, 4u, 512u, 50u, true, MongrelKvQuant::Bf16, 24u, 4u);

    // 3. Gemma 4 E2B (35L, 20 shared KV layers => KV-owning 0..14, global [4,9,14], 1 KV head).
    const std::vector<uint16_t> ge2b = {4, 9, 14};
    const std::set<uint16_t> e2b_all_globals = {4, 9, 14, 19, 24, 29, 34};
    const MkkvTargetContract ce2b = make_gemma4_contract(35u, 15u, e2b_all_globals, 1u, 1u);
    verify_roundtrip_and_hydration("gemma4_e2b_v1_int4", ge2b, ce2b, 4u, 1u, 512u, 12u, false, MongrelKvQuant::Int4Group32, 0u, 0u);
    verify_roundtrip_and_hydration("gemma4_e2b_v2_mixed_rope", ge2b, ce2b, 4u, 1u, 512u, 12u, true, MongrelKvQuant::Bf16, 12u, 0u);

    // Verify E2B shared SWA consumer (e.g. layer 15 sharing donor 13) applies empty-SWA compaction.
    std::vector<uint8_t> e2b_skip(35u, 0u);
    for (uint32_t il = 0; il < 15u; ++il) {
        if (il != 4u && il != 9u && il != 14u) e2b_skip[il] = 1u;
    }
    CHECK_GG(gemma4_effective_swa_min_pos(true, 13u, e2b_skip, 0u, 4u, 4u) == 4, "E2B shared SWA min_pos");
    CHECK_GG(gemma4_effective_swa_window(true, 512u, 13u, e2b_skip, 0u, 4u, 4u) == 1, "E2B shared SWA window");

    // 4. Pure-GQA models: 1-layer min, 32-layer, and 64-layer max boundary.
    {
        const std::vector<uint16_t> g1 = {0};
        verify_roundtrip_and_hydration("pure_gqa_1l", g1, make_pure_gqa_contract(1u, 2u, 64u),
                                       2u, 2u, 64u, 0u, false, MongrelKvQuant::Bf16, 0u, 0u);
        std::vector<uint16_t> g32(32u);
        for (uint16_t i = 0; i < 32u; ++i) g32[i] = i;
        verify_roundtrip_and_hydration("pure_gqa_32l_v2_rope", g32, make_pure_gqa_contract(32u, 8u, 128u),
                                       2u, 8u, 128u, 0u, true, MongrelKvQuant::Bf16, 16u, 0u);
        std::vector<uint16_t> g64(64u);
        for (uint16_t i = 0; i < 64u; ++i) g64[i] = i;
        verify_roundtrip_and_hydration("pure_gqa_64l_max", g64, make_pure_gqa_contract(64u, 2u, 64u),
                                       2u, 2u, 64u, 0u, false, MongrelKvQuant::Int4Group32, 0u, 0u);
    }

    // 5. Auto-scope selection rules (Bolt legacy preservation + generic_global + fail-closed invalid sets).
    {
        CHECK_GG(select_mkkv_export_scope({5, 11, 17, 23}, {1, 1, 1, 1}) == std::optional<uint8_t>(4u),
                 "Bolt E4B global set must select legacy scope 4");
        std::vector<uint16_t> b24(24u);
        std::vector<uint8_t> b24g(24u, 0u);
        for (uint16_t i = 0; i < 24u; ++i) {
            b24[i] = i;
            b24g[i] = (i == 5u || i == 11u || i == 17u || i == 23u) ? 1u : 0u;
        }
        CHECK_GG(select_mkkv_export_scope(b24, b24g) == std::optional<uint8_t>(0u),
                 "Bolt E4B full 0..23 must select legacy scope 0");
        CHECK_GG(!select_mkkv_export_scope({}, {}).has_value(), "empty scope must fail closed");
        CHECK_GG(!select_mkkv_export_scope({5, 5}, {1, 1}).has_value(), "duplicate layer_id must fail closed");
        CHECK_GG(!select_mkkv_export_scope({11, 5}, {1, 1}).has_value(), "unsorted layer_id must fail closed");
        std::vector<uint16_t> g65(65u);
        for (uint16_t i = 0; i < 65u; ++i) g65[i] = i;
        CHECK_GG(!select_mkkv_export_scope(g65, std::vector<uint8_t>(65u, 1u)).has_value(),
                 "65 layers must fail closed (> 64 cap)");
        // Non-Bolt mixed SWA+global (e.g. 30L full 0..29) fails closed.
        std::vector<uint16_t> m30(30u);
        std::vector<uint8_t> m30g(30u, 0u);
        for (uint16_t i = 0; i < 30u; ++i) { m30[i] = i; m30g[i] = ((i % 6u) == 5u) ? 1u : 0u; }
        CHECK_GG(!select_mkkv_export_scope(m30, m30g).has_value(), "mixed 30L non-Bolt scope must fail closed");
    }

    // 6. Fail-closed global coverage & cross-model mismatch checks!
    {
        // Legacy 24L fa_5_11_17_23 fed to Gemma 4 30L or 60L MUST fail closed (uncovered global layers)!
        const std::vector<uint16_t> g24 = {5, 11, 17, 23};
        const auto ex24 = build_global_export_layers(g24, 2u, 2u, 512u, false, MongrelKvQuant::Int4Group32);
        std::vector<uint8_t> wire24;
        CHECK_GG(encode_mkkv_page(4u, false, MongrelKvQuant::Int4Group32, 2u, 2u, ex24, true, wire24).ok(),
                 "encode legacy fa_5_11_17_23");
        MongrelKvConfig cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;
        MongrelKvLoadRequest lr;
        lr.has_inline_page = true;
        lr.inline_page_bytes = wire24;
        MongrelKvVerifiedPage vp24;
        CHECK_GG(load_and_verify_mongrel_kv(cfg, lr, vp24).ok(), "verify legacy fa_5_11_17_23");

        MkkvHydrationPlan plan;
        CHECK_GG(!plan_mkkv_hydration(vp24, c30, plan).ok(), "24L page must fail closed on 30L Gemma 4");
        CHECK_GG(!plan_mkkv_hydration(vp24, c60, plan).ok(), "24L page must fail closed on 60L Gemma 4");
        CHECK_GG(!plan_mkkv_hydration(vp24, ce2b, plan).ok(), "24L page must fail closed on E2B Gemma 4");

        // 30L scope_id=8 page (5 global layers, 2 KV heads) fed to 60L (10 global layers, 4 KV heads) MUST fail closed!
        const auto ex30 = build_global_export_layers(g30, 2u, 2u, 512u, true, MongrelKvQuant::Bf16);
        std::vector<uint8_t> wire30;
        CHECK_GG(encode_mkkv_page(8u, true, MongrelKvQuant::Bf16, 2u, 2u, ex30, false, wire30).ok(),
                 "encode 30L scope_id=8");
        lr.inline_page_bytes = wire30;
        MongrelKvVerifiedPage vp30;
        CHECK_GG(load_and_verify_mongrel_kv(cfg, lr, vp30).ok(), "verify 30L scope_id=8");
        CHECK_GG(!plan_mkkv_hydration(vp30, c60, plan).ok(), "30L page must fail closed on 60L Gemma 4");

        // scope_id=8 v2 page including an SWA layer (layer 0) fed to hybrid target MUST fail closed!
        const auto ex_swa_spoof = build_global_export_layers({0, 5, 11, 17, 23, 29}, 2u, 2u, 512u, true, MongrelKvQuant::Bf16);
        std::vector<uint8_t> wire_spoof;
        CHECK_GG(encode_mkkv_page(8u, true, MongrelKvQuant::Bf16, 2u, 2u, ex_swa_spoof, false, wire_spoof).ok(),
                 "encode spoof page");
        // Build hybrid target whose SWA layer 0 shares 2 KV heads & head_dim 512 so only is_global differs.
        const MkkvTargetContract c30_same_geom = make_gemma4_contract(
            30u, 30u, std::set<uint16_t>(g30.begin(), g30.end()), 2u, 2u, 512u, 512u);
        lr.inline_page_bytes = wire_spoof;
        MongrelKvVerifiedPage vp_spoof;
        CHECK_GG(load_and_verify_mongrel_kv(cfg, lr, vp_spoof).ok(), "verify spoof wire");
        CHECK_GG(!plan_mkkv_hydration(vp_spoof, c30_same_geom, plan).ok(),
                 "scope_id=8 v2 targeting SWA layer must fail closed on is_global mismatch");
    }
}

void test_generic_global_wire_negative_parity() {
    // mk_mkkv_scope_layers(MK_SCOPE_GENERIC_GLOBAL) returns MK_OK with dynamic (NULL, 0) output.
    const uint16_t * ptr = reinterpret_cast<const uint16_t *>(0x1);
    size_t cnt = 99u;
    CHECK_GG(mk_mkkv_scope_layers(MK_SCOPE_GENERIC_GLOBAL, &ptr, &cnt) == MK_OK &&
             ptr == nullptr && cnt == 0u,
             "mk_mkkv_scope_layers(MK_SCOPE_GENERIC_GLOBAL) must return MK_OK with (nullptr, 0)");

    // Encode-side rejections for scope_id = 8.
    const auto ex_ok = build_global_export_layers({5, 11, 29}, 2u, 2u, 64u, false, MongrelKvQuant::Bf16);
    std::vector<uint8_t> tmp_out;
    CHECK_GG(!encode_mkkv_page(8u, false, MongrelKvQuant::Bf16, 2u, 2u, ex_ok, /*strict_bolt=*/true, tmp_out).ok(),
             "encode_mkkv_page must reject strict_bolt_geometry=true on scope_id=8");
    CHECK_GG(!encode_mkkv_page(9u, false, MongrelKvQuant::Bf16, 2u, 2u, ex_ok, false, tmp_out).ok(),
             "encode_mkkv_page must reject scope_id=9");

    // Duplicate and unsorted layer_ids on encode fail closed.
    auto ex_dup = ex_ok;
    ex_dup[1].layer_id = 5u;
    CHECK_GG(!encode_mkkv_page(8u, false, MongrelKvQuant::Bf16, 2u, 2u, ex_dup, false, tmp_out).ok(),
             "encode must reject duplicate layer_id");
    auto ex_unsorted = ex_ok;
    ex_unsorted[0].layer_id = 11u;
    ex_unsorted[1].layer_id = 5u;
    CHECK_GG(!encode_mkkv_page(8u, false, MongrelKvQuant::Bf16, 2u, 2u, ex_unsorted, false, tmp_out).ok(),
             "encode must reject unsorted layer_id");
    auto ex_not_global = ex_ok;
    ex_not_global[0].is_global = false;
    CHECK_GG(!encode_mkkv_page(8u, false, MongrelKvQuant::Bf16, 2u, 2u, ex_not_global, false, tmp_out).ok(),
             "encode must reject is_global=false in scope_id=8");

    // 65 layers (> 64 cap) on encode fails closed.
    std::vector<uint16_t> g65(65u);
    for (uint16_t i = 0; i < 65u; ++i) g65[i] = i;
    const auto ex65 = build_global_export_layers(g65, 1u, 1u, 32u, false, MongrelKvQuant::Bf16);
    CHECK_GG(!encode_mkkv_page(8u, false, MongrelKvQuant::Bf16, 1u, 1u, ex65, false, tmp_out).ok(),
             "encode must reject 65 layers in scope_id=8");

    // Build clean v1 and v2 scope_id=8 pages and mutate wire fields to verify exact C11 vs fast-load parity!
    std::vector<uint8_t> v1_wire, v2_wire;
    CHECK_GG(encode_mkkv_page(8u, false, MongrelKvQuant::Bf16, 2u, 2u, ex_ok, false, v1_wire).ok(), "encode base v1");
    CHECK_GG(encode_mkkv_page(8u, true, MongrelKvQuant::Bf16, 2u, 2u, ex_ok, false, v2_wire).ok(), "encode base v2");

    auto mutate_and_expect_reject = [&](const std::vector<uint8_t> & base, auto mutator,
                                        mk_status_t want_st, const char * tag) {
        std::vector<uint8_t> m = base;
        mutator(m);
        mk_mkkv_page_t cp{};
        const mk_status_t cs = mk_mkkv_parse(m.data(), m.size(), 0, &cp);
        if (cs == MK_OK) mk_mkkv_page_free(&cp);
        CHECK_GG(cs == want_st, tag);
        check_parse_parity_gg(m.data(), m.size(), 0, tag);
    };

    // scope_id = 9
    mutate_and_expect_reject(v1_wire, [](auto & b) { b[6] = 9u; }, MK_ERR_BAD_HEADER, "scope_id=9");
    // n_layers = 0
    mutate_and_expect_reject(v1_wire, [](auto & b) { b[16] = 0u; b[17] = 0u; }, MK_ERR_BAD_HEADER, "n_layers=0");
    // n_layers = 65
    mutate_and_expect_reject(v1_wire, [](auto & b) { b[16] = 65u; b[17] = 0u; }, MK_ERR_BAD_HEADER, "n_layers=65");
    // v1 descriptor byte 4 (is_global) == 0 or 2
    mutate_and_expect_reject(v1_wire, [](auto & b) { b[20 + 4] = 0u; }, MK_ERR_BAD_HEADER, "v1_is_global=0");
    mutate_and_expect_reject(v1_wire, [](auto & b) { b[20 + 4] = 2u; }, MK_ERR_BAD_HEADER, "v1_is_global=2");
    // v1 duplicate layer_id (layer 1 = layer 0 = 5)
    const size_t v1_layer_stride = MK_MKKV_V1_LAYER_DESC_BYTES + 2u * (2u * 2u * 64u * 2u);
    mutate_and_expect_reject(v1_wire, [&](auto & b) {
        b[20 + v1_layer_stride + 0] = 5u;
        b[20 + v1_layer_stride + 1] = 0u;
    }, MK_ERR_BAD_HEADER, "v1_dup_layer_id");
    // v1 unsorted layer_id (layer 1 = 3 < layer 0 = 5)
    mutate_and_expect_reject(v1_wire, [&](auto & b) {
        b[20 + v1_layer_stride + 0] = 3u;
        b[20 + v1_layer_stride + 1] = 0u;
    }, MK_ERR_BAD_HEADER, "v1_unsorted_layer_id");

    // v2 descriptor layer_quant_id = 0, 4, reserved0 != 0, reserved1 != 0, duplicate/unsorted layer_id
    mutate_and_expect_reject(v2_wire, [](auto & b) { b[20 + 4] = 0u; }, MK_ERR_BAD_QUANT, "v2_quant_id=0");
    mutate_and_expect_reject(v2_wire, [](auto & b) { b[20 + 4] = 4u; }, MK_ERR_BAD_QUANT, "v2_quant_id=4");
    mutate_and_expect_reject(v2_wire, [](auto & b) { b[20 + 6] = 1u; }, MK_ERR_BAD_FLAGS, "v2_reserved0=1");
    mutate_and_expect_reject(v2_wire, [](auto & b) { b[20 + 7] = 1u; }, MK_ERR_BAD_FLAGS, "v2_reserved1=1");
    const size_t v2_layer_stride = MK_MKKV_V2_LAYER_DESC_BYTES + 2u * (2u * 2u * 64u * 2u);
    mutate_and_expect_reject(v2_wire, [&](auto & b) {
        b[20 + v2_layer_stride + 0] = 5u;
        b[20 + v2_layer_stride + 1] = 0u;
    }, MK_ERR_BAD_HEADER, "v2_dup_layer_id");
    mutate_and_expect_reject(v2_wire, [&](auto & b) {
        b[20 + v2_layer_stride + 0] = 2u;
        b[20 + v2_layer_stride + 1] = 0u;
    }, MK_ERR_BAD_HEADER, "v2_unsorted_layer_id");
}

}  // namespace

int test_mongrelkv_generic_global_gemma4() {
    g_local_failures = 0;
    test_gemma4_30l_60l_e2b_and_pure_gqa();
    test_generic_global_wire_negative_parity();
    return g_local_failures;
}
