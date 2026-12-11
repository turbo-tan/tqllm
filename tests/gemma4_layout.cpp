#include "gemma4_layout.hpp"

#include <cassert>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

GgufValue num_val(double v) {
    GgufValue gv;
    gv.num = v;
    return gv;
}

GgufValue str_val(const std::string & s) {
    GgufValue gv;
    gv.str = s;
    return gv;
}

GgufValue arr_val(const std::vector<double> & a) {
    GgufValue gv;
    gv.arr = a;
    return gv;
}

struct SyntheticConfig {
    uint32_t n_layer = 35;
    uint32_t vocab_size = 262144;
    uint32_t n_embd = 1536;
    uint32_t n_head = 8;
    uint32_t n_head_kv_swa = 1;
    uint32_t n_head_kv_global = 1;
    uint32_t head_dim_swa = 256;
    uint32_t head_dim_global = 512;
    uint32_t n_swa = 512;
    uint32_t swa_period = 5;
    uint32_t n_kv_shared = 20;
    uint32_t n_ff = 6144;
    bool double_wide_mlp = false;
    uint32_t n_embd_per_layer = 256;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp = 0;
    bool fused_moe_gate_up = true;
    bool include_attn_v_swa = true;
    bool include_attn_v_global = false;
    bool include_output_weight = false;
    bool include_layer_out_scale = false;
    bool include_expert_down_scale = false;
    uint32_t ple_table_type = GGML_BF16;
};

void add_tensor(GgufFile & f, const std::string & name, const std::vector<uint64_t> & ne, uint32_t type = GGML_BF16) {
    GgufTensor t;
    t.type = type;
    t.ne = ne;
    t.bytes = gguf_tensor_bytes(type, ne, name);
    f.tensors[name] = std::move(t);
}

GgufFile make_valid_gemma4(const SyntheticConfig & cfg) {
    GgufFile f;
    f.kv["general.architecture"] = str_val("gemma4");
    f.kv["gemma4.block_count"] = num_val(cfg.n_layer);
    f.kv["gemma4.vocab_size"] = num_val(cfg.vocab_size);
    f.kv["gemma4.embedding_length"] = num_val(cfg.n_embd);
    f.kv["gemma4.attention.head_count"] = num_val(cfg.n_head);

    std::vector<double> pat(cfg.n_layer, 0.0);
    for (uint32_t i = 0; i < cfg.n_layer; ++i) {
        pat[i] = ((i + 1) % cfg.swa_period != 0) ? 1.0 : 0.0;
    }
    f.kv["gemma4.attention.sliding_window_pattern"] = arr_val(pat);

    if (cfg.n_head_kv_swa != cfg.n_head_kv_global) {
        std::vector<double> kv_h(cfg.n_layer, 0.0);
        for (uint32_t i = 0; i < cfg.n_layer; ++i) {
            kv_h[i] = (pat[i] != 0.0) ? static_cast<double>(cfg.n_head_kv_swa) : static_cast<double>(cfg.n_head_kv_global);
        }
        f.kv["gemma4.attention.head_count_kv"] = arr_val(kv_h);
    } else {
        f.kv["gemma4.attention.head_count_kv"] = num_val(cfg.n_head_kv_swa);
    }

    if (cfg.double_wide_mlp) {
        const uint32_t kv_from_start = cfg.n_layer - cfg.n_kv_shared;
        std::vector<double> ff_arr(cfg.n_layer, 0.0);
        for (uint32_t i = 0; i < cfg.n_layer; ++i) {
            ff_arr[i] = static_cast<double>(i < kv_from_start ? cfg.n_ff : cfg.n_ff * 2);
        }
        f.kv["gemma4.feed_forward_length"] = arr_val(ff_arr);
    } else {
        f.kv["gemma4.feed_forward_length"] = num_val(cfg.n_ff);
    }

    f.kv["gemma4.attention.key_length"] = num_val(cfg.head_dim_global);
    f.kv["gemma4.attention.value_length"] = num_val(cfg.head_dim_global);
    f.kv["gemma4.attention.key_length_swa"] = num_val(cfg.head_dim_swa);
    f.kv["gemma4.attention.value_length_swa"] = num_val(cfg.head_dim_swa);
    f.kv["gemma4.attention.sliding_window"] = num_val(cfg.n_swa);
    f.kv["gemma4.attention.shared_kv_layers"] = num_val(cfg.n_kv_shared);
    f.kv["gemma4.attention.layer_norm_rms_epsilon"] = num_val(1e-6);
    f.kv["gemma4.embedding_length_per_layer_input"] = num_val(cfg.n_embd_per_layer);
    f.kv["gemma4.expert_count"] = num_val(cfg.n_expert);
    f.kv["gemma4.expert_used_count"] = num_val(cfg.n_expert_used);
    f.kv["gemma4.expert_feed_forward_length"] = num_val(cfg.n_ff_exp);
    f.kv["gemma4.rope.freq_base"] = num_val(1000000.0);
    f.kv["gemma4.rope.freq_base_swa"] = num_val(10000.0);
    f.kv["gemma4.final_logit_softcapping"] = num_val(30.0);

    const Gemma4Hparams hp = gemma4_parse_hparams(f);
    for (const auto & spec : gemma4_expected_tensor_specs(hp, cfg.fused_moe_gate_up, false)) {
        uint32_t dtype = GGML_BF16;
        if (spec.name == "rope_freqs.weight" || spec.name.find("norm") != std::string::npos || spec.name.find(".scale") != std::string::npos) {
            dtype = GGML_F32;
        } else if (spec.name == "per_layer_token_embd.weight") {
            dtype = cfg.ple_table_type;
        }
        add_tensor(f, spec.name, spec.ne, dtype);
    }

    if (cfg.include_output_weight) {
        add_tensor(f, "output.weight", {hp.n_embd, hp.vocab_size}, GGML_BF16);
    }
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (hp.has_kv(i)) {
            const bool want_v = hp.is_swa(i) ? cfg.include_attn_v_swa : cfg.include_attn_v_global;
            if (want_v) {
                const uint64_t n_kv = static_cast<uint64_t>(hp.head_dim_v(i)) * hp.head_count_kv(i);
                add_tensor(f, "blk." + std::to_string(i) + ".attn_v.weight", {hp.n_embd, n_kv}, GGML_BF16);
            }
        }
        if (cfg.include_layer_out_scale) {
            add_tensor(f, "blk." + std::to_string(i) + ".layer_output_scale.weight", {1}, GGML_F32);
        }
        if (hp.has_moe() && cfg.include_expert_down_scale) {
            add_tensor(f, "blk." + std::to_string(i) + ".ffn_down_exps.scale", {hp.n_expert}, GGML_F32);
        }
    }

    return f;
}

template <typename Fn>
void expect_throws(Fn && fn, const char * label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::runtime_error &) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
    }
    assert(threw);
}

void test_e2b() {
    SyntheticConfig cfg;
    cfg.n_layer = 35;
    cfg.n_embd = 1536;
    cfg.n_head = 8;
    cfg.n_head_kv_swa = 1;
    cfg.n_head_kv_global = 1;
    cfg.head_dim_swa = 256;
    cfg.head_dim_global = 512;
    cfg.n_swa = 512;
    cfg.swa_period = 5;
    cfg.n_kv_shared = 20;
    cfg.n_ff = 6144;
    cfg.double_wide_mlp = true;
    cfg.n_embd_per_layer = 256;
    cfg.include_attn_v_swa = true;
    cfg.include_attn_v_global = false;  // k_eq_v on global layers
    cfg.ple_table_type = GGML_Q8_0;

    GgufFile f = make_valid_gemma4(cfg);
    Gemma4TensorInventory inv = gemma4_validate_layout(f);

    assert(inv.hparams.variant == Gemma4Variant::E2B);
    assert(inv.tied_output);
    assert(inv.layers.size() == 35);
    assert(inv.moe_expert_bytes == 0);
    assert(inv.ple_table_bytes == gguf_tensor_bytes(GGML_Q8_0, {256ULL * 35ULL, 262144ULL}, "per_layer_token_embd.weight"));
    assert(inv.ple_proj_weight_bytes > 0);
    assert(inv.dense_weight_bytes + inv.ple_table_bytes + inv.ple_proj_weight_bytes + inv.moe_expert_bytes == inv.total_weight_bytes);

    // Verify expected specs omit attn_k/attn_v/attn_k_norm on shared-KV layers [15..34]
    const auto specs = gemma4_expected_tensor_specs(inv.hparams, true, true);
    std::set<std::string> spec_names;
    for (const auto & s : specs) {
        spec_names.insert(s.name);
    }
    assert(spec_names.count("blk.14.attn_k.weight") == 1);
    assert(spec_names.count("blk.14.attn_v.weight") == 1);
    assert(spec_names.count("blk.15.attn_k.weight") == 0);
    assert(spec_names.count("blk.15.attn_v.weight") == 0);
    assert(spec_names.count("blk.15.attn_k_norm.weight") == 0);
    assert(spec_names.count("per_layer_token_embd.weight") == 1);

    // Verify per-layer flags: layer 0 SWA with V, layer 4 global k_eq_v, layer 15 shared SWA, layer 34 shared global
    assert(inv.layers[0].has_kv && inv.layers[0].is_swa && !inv.layers[0].uses_k_as_v && inv.layers[0].n_ff == 6144);
    assert(inv.layers[4].has_kv && !inv.layers[4].is_swa && inv.layers[4].uses_k_as_v && inv.layers[4].head_dim == 512);
    assert(!inv.layers[15].has_kv && inv.layers[15].is_swa && inv.layers[15].kv_source == 13 && inv.layers[15].n_ff == 12288);
    assert(!inv.layers[34].has_kv && !inv.layers[34].is_swa && inv.layers[34].kv_source == 14 && inv.layers[34].n_ff == 12288);

    // Budget verification: 12 KV SWA layers (capped at 512 tokens, K+V), 3 KV global layers (n_ctx=4096, K only due to k_eq_v), 20 shared (0 bytes)
    Gemma4BudgetOptions opts;
    opts.n_ctx = 4096;
    opts.n_slots = 2;
    opts.n_batch = 256;
    opts.kv_k_bytes_per_elem = 2;
    opts.kv_v_bytes_per_elem = 2;
    opts.ple_act_bytes_per_elem = 2;
    opts.ple_table_on_host = true;

    const Gemma4MemoryBudget b_inv = gemma4_estimate_memory_budget(inv, opts);
    assert(b_inv.kv_swa_layers == 12);
    assert(b_inv.kv_global_layers == 3);
    assert(b_inv.kv_shared_layers == 20);
    // SWA: 12 layers * 2 slots * 512 tokens * 1 kv_head * (256*2 + 256*2) = 12 * 1024 * 1024 = 12,582,912
    assert(b_inv.kv_swa_bytes == 12ULL * 2ULL * 512ULL * 1ULL * (256ULL * 2ULL + 256ULL * 2ULL));
    // Global (k_eq_v): 3 layers * 2 slots * 4096 tokens * 1 kv_head * (512*2 + 0) = 3 * 8192 * 1024 = 25,165,824
    assert(b_inv.kv_global_bytes == 3ULL * 2ULL * 4096ULL * 1ULL * (512ULL * 2ULL));
    assert(b_inv.kv_bytes_per_global_token == 3ULL * 1ULL * 512ULL * 2ULL);
    assert(b_inv.kv_total_bytes == b_inv.kv_swa_bytes + b_inv.kv_global_bytes);
    // PLE table exact Q8_0 bytes, kept on host -> ple_vram_bytes == ple_scratch_bytes only
    assert(b_inv.ple_table_bytes == inv.ple_table_bytes);
    assert(b_inv.ple_scratch_bytes == 256ULL * 35ULL * 256ULL * 2ULL);
    assert(b_inv.ple_vram_bytes == b_inv.ple_scratch_bytes);
    assert(b_inv.total_kv_and_ple_vram_bytes == b_inv.kv_total_bytes + b_inv.ple_vram_bytes);

    // Toggle ple_table_on_host = false -> table bytes included in VRAM budget
    opts.ple_table_on_host = false;
    const Gemma4MemoryBudget b_vram = gemma4_estimate_memory_budget(inv, opts);
    assert(b_vram.ple_vram_bytes == b_inv.ple_scratch_bytes + inv.ple_table_bytes);

    // SWA bytes saturate once n_ctx >= n_swa; global bytes grow linearly by kv_bytes_per_global_token * n_slots
    opts.ple_table_on_host = true;
    opts.n_ctx = 8192;
    const Gemma4MemoryBudget b_8k = gemma4_estimate_memory_budget(inv, opts);
    assert(b_8k.kv_swa_bytes == b_inv.kv_swa_bytes);
    assert(b_8k.kv_global_bytes - b_inv.kv_global_bytes == b_inv.kv_bytes_per_global_token * opts.n_slots * 4096ULL);
}

void test_e4b() {
    SyntheticConfig cfg;
    cfg.n_layer = 42;
    cfg.n_embd = 2560;
    cfg.n_head = 8;
    cfg.n_head_kv_swa = 2;
    cfg.n_head_kv_global = 2;
    cfg.head_dim_swa = 256;
    cfg.head_dim_global = 512;
    cfg.n_swa = 512;
    cfg.swa_period = 6;
    cfg.n_kv_shared = 18;
    cfg.n_ff = 10240;
    cfg.double_wide_mlp = false;
    cfg.n_embd_per_layer = 256;
    cfg.include_attn_v_swa = true;
    cfg.include_attn_v_global = true;
    cfg.include_output_weight = true;
    cfg.include_layer_out_scale = true;

    GgufFile f = make_valid_gemma4(cfg);
    Gemma4TensorInventory inv = gemma4_validate_layout(f);

    assert(inv.hparams.variant == Gemma4Variant::E4B);
    assert(!inv.tied_output);
    assert(inv.layers.size() == 42);
    assert(inv.layers[0].has_layer_out_scale);
    assert(inv.layers[5].has_kv && !inv.layers[5].uses_k_as_v);
    assert(!inv.layers[24].has_kv && inv.layers[24].kv_source == 22);
    assert(!inv.layers[41].has_kv && inv.layers[41].kv_source == 23);

    // Analytical budget from hparams alone (with n_ctx < n_swa -> SWA capped by n_ctx)
    Gemma4BudgetOptions opts;
    opts.n_ctx = 256;
    opts.n_slots = 1;
    opts.n_batch = 128;
    const Gemma4MemoryBudget b = gemma4_estimate_memory_budget(inv.hparams, opts);
    assert(b.kv_swa_layers == 20);
    assert(b.kv_global_layers == 4);
    assert(b.kv_shared_layers == 18);
    assert(b.kv_swa_bytes == 20ULL * 256ULL * 2ULL * (256ULL * 4ULL));
    assert(b.kv_global_bytes == 4ULL * 256ULL * 2ULL * (512ULL * 4ULL));
    assert(b.ple_table_bytes == 256ULL * 42ULL * 262144ULL * 2ULL);
}

void test_26b_a4b_moe() {
    // 1. Standard 26B-A4B MoE with fused gate_up experts, asymmetric SWA/global KV heads, per-expert down scale
    SyntheticConfig cfg;
    cfg.n_layer = 30;
    cfg.n_embd = 2816;
    cfg.n_head = 16;
    cfg.n_head_kv_swa = 8;
    cfg.n_head_kv_global = 2;
    cfg.head_dim_swa = 256;
    cfg.head_dim_global = 512;
    cfg.n_swa = 1024;
    cfg.swa_period = 6;
    cfg.n_kv_shared = 0;
    cfg.n_ff = 2112;
    cfg.n_embd_per_layer = 0;
    cfg.n_expert = 128;
    cfg.n_expert_used = 8;
    cfg.n_ff_exp = 704;
    cfg.fused_moe_gate_up = true;
    cfg.include_attn_v_swa = true;
    cfg.include_attn_v_global = true;
    cfg.include_expert_down_scale = true;

    GgufFile fused = make_valid_gemma4(cfg);
    Gemma4TensorInventory inv_fused = gemma4_validate_layout(fused);
    assert(inv_fused.hparams.variant == Gemma4Variant::MoE26B_A4B);
    assert(inv_fused.hparams.has_moe());
    assert(!inv_fused.hparams.has_ple());
    assert(inv_fused.ple_table_bytes == 0);
    assert(inv_fused.ple_proj_weight_bytes == 0);
    assert(inv_fused.moe_expert_bytes > 0);
    for (uint32_t i = 0; i < 30; ++i) {
        assert(inv_fused.layers[i].has_moe);
        assert(inv_fused.layers[i].moe_pack == Gemma4MoePackKind::FusedGateUp);
        assert(inv_fused.layers[i].n_head_kv == (inv_fused.layers[i].is_swa ? 8u : 2u));
    }

    // 2. Split gate/up experts + KV-sharing enabled on 26B-A4B (e.g. 6 shared KV layers)
    SyntheticConfig split_cfg = cfg;
    split_cfg.fused_moe_gate_up = false;
    split_cfg.n_kv_shared = 6;
    GgufFile split = make_valid_gemma4(split_cfg);
    Gemma4TensorInventory inv_split = gemma4_validate_layout(split);
    assert(inv_split.hparams.variant == Gemma4Variant::MoE26B_A4B);
    assert(inv_split.layers[0].moe_pack == Gemma4MoePackKind::SplitGateUp);
    assert(inv_split.layers[23].has_kv);
    assert(!inv_split.layers[24].has_kv && inv_split.layers[24].kv_source == 22);
    assert(!inv_split.layers[29].has_kv && inv_split.layers[29].kv_source == 23);
    assert(inv_split.moe_expert_bytes == inv_fused.moe_expert_bytes);

    Gemma4BudgetOptions opts;
    opts.n_ctx = 4096;
    opts.n_slots = 1;
    const Gemma4MemoryBudget b = gemma4_estimate_memory_budget(inv_split, opts);
    assert(b.kv_swa_layers == 20);
    assert(b.kv_global_layers == 4);
    assert(b.kv_shared_layers == 6);
    assert(b.ple_vram_bytes == 0);
    assert(b.kv_swa_bytes == 20ULL * 1024ULL * 8ULL * (256ULL * 4ULL));
    assert(b.kv_global_bytes == 4ULL * 4096ULL * 2ULL * (512ULL * 4ULL));
}

void test_31b_dense() {
    SyntheticConfig cfg;
    cfg.n_layer = 60;
    cfg.n_embd = 5376;
    cfg.n_head = 32;
    cfg.n_head_kv_swa = 16;
    cfg.n_head_kv_global = 4;
    cfg.head_dim_swa = 256;
    cfg.head_dim_global = 512;
    cfg.n_swa = 1024;
    cfg.swa_period = 6;
    cfg.n_kv_shared = 0;
    cfg.n_ff = 21504;
    cfg.n_embd_per_layer = 0;
    cfg.n_expert = 0;
    cfg.include_attn_v_swa = true;
    cfg.include_attn_v_global = true;
    cfg.include_layer_out_scale = true;

    GgufFile f = make_valid_gemma4(cfg);
    Gemma4TensorInventory inv = gemma4_validate_layout(f);

    assert(inv.hparams.variant == Gemma4Variant::Dense31B);
    assert(!inv.hparams.has_ple());
    assert(!inv.hparams.has_moe());
    assert(inv.layers.size() == 60);
    assert(inv.moe_expert_bytes == 0);
    assert(inv.ple_table_bytes == 0);
    assert(inv.dense_weight_bytes == inv.total_weight_bytes);

    Gemma4BudgetOptions opts;
    opts.n_ctx = 8192;
    opts.n_slots = 1;
    opts.kv_k_bytes_per_elem = 1;  // FP8 K
    opts.kv_v_bytes_per_elem = 1;  // FP8 V
    const Gemma4MemoryBudget b = gemma4_estimate_memory_budget(inv, opts);
    assert(b.kv_swa_layers == 50);
    assert(b.kv_global_layers == 10);
    assert(b.kv_shared_layers == 0);
    assert(b.kv_swa_bytes == 50ULL * 1024ULL * 16ULL * (256ULL * 2ULL));
    assert(b.kv_global_bytes == 10ULL * 8192ULL * 4ULL * (512ULL * 2ULL));
    assert(b.ple_vram_bytes == 0);
}

void test_negative_cases() {
    SyntheticConfig e2b_cfg;
    e2b_cfg.n_layer = 35;
    e2b_cfg.n_embd = 1536;
    e2b_cfg.n_head = 8;
    e2b_cfg.n_head_kv_swa = 1;
    e2b_cfg.n_head_kv_global = 1;
    e2b_cfg.head_dim_swa = 256;
    e2b_cfg.head_dim_global = 512;
    e2b_cfg.n_swa = 512;
    e2b_cfg.swa_period = 5;
    e2b_cfg.n_kv_shared = 20;
    e2b_cfg.n_ff = 6144;
    e2b_cfg.double_wide_mlp = true;
    e2b_cfg.n_embd_per_layer = 256;

    // 1. Wrong architecture
    {
        GgufFile bad = make_valid_gemma4(e2b_cfg);
        bad.kv["general.architecture"] = str_val("gemma3");
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "wrong architecture");
    }

    // 2. Wrong shape on attn_q.weight
    {
        GgufFile bad = make_valid_gemma4(e2b_cfg);
        bad.tensors["blk.0.attn_q.weight"].ne = {1536, 4096};  // expected [1536, 2048]
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "wrong attn_q shape");
    }

    // 3. Wrong shape on PLE table
    {
        GgufFile bad = make_valid_gemma4(e2b_cfg);
        bad.tensors["per_layer_token_embd.weight"].ne = {256 * 34, 262144};
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "wrong PLE table shape");
    }

    // 4. Unexpected attn_k / attn_v on a shared-KV layer
    {
        GgufFile bad_k = make_valid_gemma4(e2b_cfg);
        add_tensor(bad_k, "blk.15.attn_k.weight", {1536, 256}, GGML_BF16);
        expect_throws([&]() { (void) gemma4_validate_layout(bad_k); }, "unexpected attn_k on shared-KV layer");

        GgufFile bad_v = make_valid_gemma4(e2b_cfg);
        add_tensor(bad_v, "blk.15.attn_v.weight", {1536, 256}, GGML_BF16);
        expect_throws([&]() { (void) gemma4_validate_layout(bad_v); }, "unexpected attn_v on shared-KV layer");
    }

    // 5. Missing attn_k on a KV-producing layer
    {
        GgufFile bad = make_valid_gemma4(e2b_cfg);
        bad.tensors.erase("blk.14.attn_k.weight");
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "missing attn_k on KV layer");
    }

    // 6. Missing rope_freqs.weight when global layers exist
    {
        GgufFile bad = make_valid_gemma4(e2b_cfg);
        bad.tensors.erase("rope_freqs.weight");
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "missing rope_freqs.weight");
    }

    // 7. Wrong optional tensor shape (attn_v.weight, output.weight, layer_output_scale.weight)
    {
        GgufFile bad_v = make_valid_gemma4(e2b_cfg);
        bad_v.tensors["blk.0.attn_v.weight"].ne = {1536, 512};
        expect_throws([&]() { (void) gemma4_validate_layout(bad_v); }, "wrong optional attn_v shape");

        GgufFile bad_out = make_valid_gemma4(e2b_cfg);
        add_tensor(bad_out, "output.weight", {1536, 1000}, GGML_BF16);
        expect_throws([&]() { (void) gemma4_validate_layout(bad_out); }, "wrong optional output.weight shape");

        GgufFile bad_scale = make_valid_gemma4(e2b_cfg);
        add_tensor(bad_scale, "blk.0.layer_output_scale.weight", {2}, GGML_F32);
        expect_throws([&]() { (void) gemma4_validate_layout(bad_scale); }, "wrong layer_output_scale shape");
    }

    // 8. Unexpected MoE tensors on dense model
    {
        GgufFile bad = make_valid_gemma4(e2b_cfg);
        add_tensor(bad, "blk.0.ffn_gate_inp.weight", {1536, 16}, GGML_BF16);
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "unexpected MoE router on dense model");
    }

    // 9. MoE negative cases: missing router, missing scale, wrong expert 3D shape, partial split, ambiguous fused+split, unexpected PLE
    SyntheticConfig moe_cfg;
    moe_cfg.n_layer = 30;
    moe_cfg.n_embd = 2816;
    moe_cfg.n_head = 16;
    moe_cfg.n_head_kv_swa = 8;
    moe_cfg.n_head_kv_global = 2;
    moe_cfg.head_dim_swa = 256;
    moe_cfg.head_dim_global = 512;
    moe_cfg.n_swa = 1024;
    moe_cfg.swa_period = 6;
    moe_cfg.n_kv_shared = 0;
    moe_cfg.n_ff = 2112;
    moe_cfg.n_embd_per_layer = 0;
    moe_cfg.n_expert = 128;
    moe_cfg.n_expert_used = 8;
    moe_cfg.n_ff_exp = 704;

    {
        GgufFile bad = make_valid_gemma4(moe_cfg);
        bad.tensors.erase("blk.0.ffn_gate_inp.weight");
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "missing MoE router");
    }
    {
        GgufFile bad = make_valid_gemma4(moe_cfg);
        bad.tensors.erase("blk.0.ffn_gate_inp.scale");
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "missing MoE router scale");
    }
    {
        GgufFile bad = make_valid_gemma4(moe_cfg);
        bad.tensors["blk.0.ffn_down_exps.weight"].ne = {704, 2816, 64};  // expected 128 experts
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "wrong MoE expert count in shape");
    }
    {
        SyntheticConfig split_cfg = moe_cfg;
        split_cfg.fused_moe_gate_up = false;
        GgufFile bad = make_valid_gemma4(split_cfg);
        bad.tensors.erase("blk.0.ffn_up_exps.weight");
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "partial split MoE experts");
    }
    {
        GgufFile bad = make_valid_gemma4(moe_cfg);
        add_tensor(bad, "blk.0.ffn_gate_exps.weight", {2816, 704, 128}, GGML_BF16);
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "ambiguous fused and split MoE experts");
    }
    {
        GgufFile bad = make_valid_gemma4(moe_cfg);
        add_tensor(bad, "per_layer_token_embd.weight", {256, 262144}, GGML_BF16);
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "unexpected PLE tensor on non-PLE model");
    }
    {
        GgufFile bad = make_valid_gemma4(moe_cfg);
        add_tensor(bad, "blk.0.ffn_down_exps.scale", {64}, GGML_F32);
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "wrong ffn_down_exps.scale shape");
    }

    // 10. Invalid shared-KV donor geometry (donor global KV heads != shared global KV heads)
    {
        GgufFile bad = make_valid_gemma4(e2b_cfg);
        std::vector<double> kv_h(35, 1.0);
        kv_h[34] = 2.0;  // layer 34 (shared global) disagrees with donor layer 14 (1 kv head)
        bad.kv["gemma4.attention.head_count_kv"] = arr_val(kv_h);
        expect_throws([&]() { (void) gemma4_validate_layout(bad); }, "donor KV head mismatch");
    }

    // 11. Invalid budget options
    {
        GgufFile f = make_valid_gemma4(e2b_cfg);
        Gemma4Hparams hp = gemma4_parse_hparams(f);
        Gemma4BudgetOptions bad_ctx;
        bad_ctx.n_ctx = 0;
        expect_throws([&]() { (void) gemma4_estimate_memory_budget(hp, bad_ctx); }, "n_ctx == 0");

        Gemma4BudgetOptions bad_slots;
        bad_slots.n_slots = 0;
        expect_throws([&]() { (void) gemma4_estimate_memory_budget(hp, bad_slots); }, "n_slots == 0");

        Gemma4BudgetOptions bad_kv;
        bad_kv.kv_k_bytes_per_elem = 0;
        expect_throws([&]() { (void) gemma4_estimate_memory_budget(hp, bad_kv); }, "kv_k_bytes_per_elem == 0");
    }
}

}  // namespace

int main() {
    test_e2b();
    test_e4b();
    test_26b_a4b_moe();
    test_31b_dense();
    test_negative_cases();
    std::printf("test-gemma4-layout: ALL PASS\n");
    return 0;
}
