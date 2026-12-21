#include "nemotron_h_arch.hpp"
#include "nemotron_h_engine.hpp"

#include <cassert>
#include <cstdio>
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

void add_tensor(GgufFile & f, const std::string & name, std::vector<uint64_t> ne, uint32_t type = GGML_BF16) {
    GgufTensor t;
    t.type = type;
    t.ne = std::move(ne);
    t.bytes = gguf_tensor_bytes(t.type, t.ne, name);
    f.tensors[name] = std::move(t);
}

void populate_expected_tensors(GgufFile & f, const NemotronHHparams & hp, bool include_mtp, uint32_t weight_type = GGML_BF16) {
    for (const auto & spec : nemotron_h_tensor_inventory(hp, include_mtp)) {
        add_tensor(f, spec.name, spec.ne, weight_type);
    }
}

// Build a synthetic Nemotron-3-Nano-30B-A3B GGUF (52 trunk layers: 23 M, 23 E, 6 A).
GgufFile make_nano_30b_a3b() {
    const std::string pat =
        "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*E";  // 52 chars: 23 M, 23 E, 6 *
    assert(pat.size() == 52);

    GgufFile f;
    f.kv["general.architecture"] = str_val("nemotron_h_moe");
    f.kv["nemotron_h_moe.block_count"] = num_val(52);
    f.kv["nemotron_h_moe.vocab_size"] = num_val(131072);
    f.kv["nemotron_h_moe.context_length"] = num_val(1048576);
    f.kv["nemotron_h_moe.embedding_length"] = num_val(2688);
    f.kv["nemotron_h_moe.attention.key_length"] = num_val(128);
    f.kv["nemotron_h_moe.attention.value_length"] = num_val(128);
    f.kv["nemotron_h_moe.attention.layer_norm_rms_epsilon"] = num_val(1e-5);

    std::vector<double> head_q(52, 32.0);
    std::vector<double> head_kv(52, 0.0);
    std::vector<double> ff(52, 0.0);
    for (size_t i = 0; i < 52; ++i) {
        if (pat[i] == '*') {
            head_kv[i] = 2.0;
        } else if (pat[i] == 'E') {
            ff[i] = 1856.0;
        }
    }
    f.kv["nemotron_h_moe.attention.head_count"] = arr_val(head_q);
    f.kv["nemotron_h_moe.attention.head_count_kv"] = arr_val(head_kv);
    f.kv["nemotron_h_moe.feed_forward_length"] = arr_val(ff);

    f.kv["nemotron_h_moe.ssm.conv_kernel"] = num_val(4);
    f.kv["nemotron_h_moe.ssm.inner_size"] = num_val(4096);
    f.kv["nemotron_h_moe.ssm.state_size"] = num_val(128);
    f.kv["nemotron_h_moe.ssm.time_step_rank"] = num_val(64);
    f.kv["nemotron_h_moe.ssm.group_count"] = num_val(8);

    f.kv["nemotron_h_moe.expert_count"] = num_val(128);
    f.kv["nemotron_h_moe.expert_used_count"] = num_val(6);
    f.kv["nemotron_h_moe.expert_feed_forward_length"] = num_val(1856);
    f.kv["nemotron_h_moe.expert_shared_feed_forward_length"] = num_val(3712);
    f.kv["nemotron_h_moe.expert_shared_count"] = num_val(1);
    f.kv["nemotron_h_moe.expert_weights_norm"] = num_val(1);
    f.kv["nemotron_h_moe.expert_weights_scale"] = num_val(2.5);

    const NemotronHHparams hp = nemotron_h_parse_hparams(f);
    populate_expected_tensors(f, hp, /*include_mtp=*/false, GGML_Q4_0);
    return f;
}

// Build a synthetic Nemotron-3.5-Super-120B-A12B GGUF (88 trunk layers: 40 M, 40 E, 8 A + 1 MTP block).
GgufFile make_super_120b_a12b(bool with_mtp) {
    // 88 trunk layers: 40 M, 40 E, 8 *
    std::string pat;
    for (int grp = 0; grp < 8; ++grp) {
        pat += "MEMEMEMEM*";  // 5 M, 4 E, 1 * = 10 layers -> x8 = 40 M, 32 E, 8 * (80 layers)
    }
    pat += "EEEEEEEE";  // +8 E = 40 M, 40 E, 8 * = 88 layers
    assert(pat.size() == 88);

    const uint32_t n_all = with_mtp ? 89u : 88u;

    GgufFile f;
    f.kv["general.architecture"] = str_val("nemotron_h_moe");
    f.kv["nemotron_h_moe.block_count"] = num_val(n_all);
    if (with_mtp) {
        f.kv["nemotron_h_moe.nextn_predict_layers"] = num_val(1);
    }
    f.kv["nemotron_h_moe.vocab_size"] = num_val(131072);
    f.kv["nemotron_h_moe.context_length"] = num_val(1048576);
    f.kv["nemotron_h_moe.embedding_length"] = num_val(4096);
    f.kv["nemotron_h_moe.attention.head_count"] = num_val(32);  // scalar head_count
    f.kv["nemotron_h_moe.attention.key_length"] = num_val(128);
    f.kv["nemotron_h_moe.attention.value_length"] = num_val(128);
    f.kv["nemotron_h_moe.attention.layer_norm_rms_epsilon"] = num_val(1e-5);
    f.kv["nemotron_h_moe.attention.layer_norm_epsilon"] = num_val(1e-5);

    std::vector<double> head_kv(n_all, 0.0);
    std::vector<double> ff(n_all, 0.0);
    for (size_t i = 0; i < 88; ++i) {
        if (pat[i] == '*') {
            head_kv[i] = 2.0;
        } else if (pat[i] == 'E') {
            ff[i] = 2688.0;
        }
    }
    if (with_mtp) {
        head_kv[88] = 2.0;
        ff[88] = 2688.0;
    }
    f.kv["nemotron_h_moe.attention.head_count_kv"] = arr_val(head_kv);
    f.kv["nemotron_h_moe.feed_forward_length"] = arr_val(ff);

    f.kv["nemotron_h_moe.ssm.conv_kernel"] = num_val(4);
    f.kv["nemotron_h_moe.ssm.inner_size"] = num_val(8192);
    f.kv["nemotron_h_moe.ssm.state_size"] = num_val(128);
    f.kv["nemotron_h_moe.ssm.time_step_rank"] = num_val(128);
    f.kv["nemotron_h_moe.ssm.group_count"] = num_val(8);

    f.kv["nemotron_h_moe.expert_count"] = num_val(512);
    f.kv["nemotron_h_moe.expert_used_count"] = num_val(22);
    f.kv["nemotron_h_moe.expert_feed_forward_length"] = num_val(2688);
    f.kv["nemotron_h_moe.expert_shared_feed_forward_length"] = num_val(5376);
    f.kv["nemotron_h_moe.expert_shared_count"] = num_val(1);
    f.kv["nemotron_h_moe.moe_latent_size"] = num_val(1024);
    f.kv["nemotron_h_moe.expert_weights_norm"] = num_val(1);
    f.kv["nemotron_h_moe.expert_weights_scale"] = num_val(5.0);

    const NemotronHHparams hp = nemotron_h_parse_hparams(f);
    populate_expected_tensors(f, hp, /*include_mtp=*/with_mtp, GGML_NVFP4);
    return f;
}

// Build a synthetic dense Nemotron-H 9B GGUF (56 trunk layers: 24 M, 28 -, 4 A).
GgufFile make_dense_9b() {
    std::string pat;
    for (int i = 0; i < 4; ++i) {
        pat += "M-M-M-M-M-M-*-";  // 6 M, 7 -, 1 * = 14 layers -> x4 = 24 M, 28 -, 4 * = 56 layers
    }
    assert(pat.size() == 56);

    GgufFile f;
    f.kv["general.architecture"] = str_val("nemotron_h");
    f.kv["nemotron_h.block_count"] = num_val(56);
    f.kv["nemotron_h.vocab_size"] = num_val(131072);
    f.kv["nemotron_h.embedding_length"] = num_val(4480);
    f.kv["nemotron_h.attention.head_count"] = num_val(40);
    f.kv["nemotron_h.attention.key_length"] = num_val(128);
    f.kv["nemotron_h.attention.value_length"] = num_val(128);
    f.kv["nemotron_h.attention.layer_norm_rms_epsilon"] = num_val(1e-5);

    std::vector<double> head_kv(56, 0.0);
    std::vector<double> ff(56, 0.0);
    for (size_t i = 0; i < 56; ++i) {
        if (pat[i] == '*') {
            head_kv[i] = 8.0;
        } else if (pat[i] == '-') {
            ff[i] = 15680.0;
        }
    }
    f.kv["nemotron_h.attention.head_count_kv"] = arr_val(head_kv);
    f.kv["nemotron_h.feed_forward_length"] = arr_val(ff);

    f.kv["nemotron_h.ssm.conv_kernel"] = num_val(4);
    f.kv["nemotron_h.ssm.inner_size"] = num_val(8192);
    f.kv["nemotron_h.ssm.state_size"] = num_val(128);
    f.kv["nemotron_h.ssm.time_step_rank"] = num_val(128);
    f.kv["nemotron_h.ssm.group_count"] = num_val(8);

    const NemotronHHparams hp = nemotron_h_parse_hparams(f);
    populate_expected_tensors(f, hp, /*include_mtp=*/false, GGML_BF16);
    return f;
}

template <typename Fn>
void expect_throws(Fn && fn, const char * label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL: expected exception for %s\n", label);
        assert(false);
    }
}

}  // namespace

int main() {
    // 1. Nemotron-3-Nano-30B-A3B
    {
        GgufFile nano = make_nano_30b_a3b();
        nemotron_h_validate_gguf(nano);
        const NemotronHHparams hp = nemotron_h_parse_hparams(nano);
        assert(hp.variant == NemotronHVariant::Nano30B_A3B);
        assert(std::string(nemotron_h_variant_name(hp.variant)) == "nemotron-3-nano-30b-a3b");
        assert(hp.is_moe());
        assert(!hp.has_latent_moe());
        assert(!hp.has_mtp());
        assert(hp.n_layer_trunk == 52);
        assert(hp.n_mamba_layers == 23);
        assert(hp.n_moe_layers == 23);
        assert(hp.n_attn_layers == 6);
        assert(hp.n_mlp_layers == 0);
        assert(hp.ssm_head_dim == 64);
        assert(hp.ssm_conv_channels() == 4096u + 2u * 8u * 128u);  // 6144
        assert(hp.ssm_in_proj_dim() == 2u * 4096u + 2u * 8u * 128u + 64u);  // 10304
        assert(hp.layer_type(0) == NemotronHLayerType::Mamba2);
        assert(hp.layer_type(1) == NemotronHLayerType::MoE);
        assert(hp.layer_type(7) == NemotronHLayerType::Attention);
        assert(hp.pattern_string().size() == 52);
        assert(hp.pattern_string()[0] == 'M');
        assert(hp.pattern_string()[1] == 'E');
        assert(hp.pattern_string()[7] == 'A');

        const NemotronHLayerTable tbl = nemotron_h_build_layer_table(hp);
        assert(tbl.total_mamba_slots == 23);
        assert(tbl.total_attn_slots == 6);
        assert(tbl.total_moe_slots == 23);
        assert(tbl.mamba_slot[0] == 0);
        assert(tbl.attn_slot[0] == -1);
        assert(tbl.attn_slot[7] == 0);

        // Memory budget check: Mamba state is O(1) wrt context length, KV scales linearly over 6 attn layers only.
        const auto b4k = nemotron_h_memory_budget(hp, 4096, 1, 4.5, 2, 4, 4);
        const auto b32k = nemotron_h_memory_budget(hp, 32768, 1, 4.5, 2, 4, 4);
        const uint64_t expected_conv = 23ull * 3ull * 6144ull * 4ull;
        const uint64_t expected_ssm = 23ull * 4096ull * 128ull * 4ull;
        assert(b4k.conv_state_bytes_per_slot == expected_conv);
        assert(b4k.ssm_state_bytes_per_slot == expected_ssm);
        assert(b4k.mamba_state_bytes_per_slot == b32k.mamba_state_bytes_per_slot);
        const uint64_t expected_kv_4k = 6ull * 4096ull * 2ull * 2ull * 128ull * 2ull;  // 6 layers * ctx * 2(K+V) * 2 kv_heads * 128 * 2B
        assert(b4k.attn_kv_bytes_per_slot == expected_kv_4k);
        assert(b32k.attn_kv_bytes_per_slot == 8ull * expected_kv_4k);

        // Tier plans for Nano 30B-A3B Q4 (~18 GB total): fits full on 24 GB / GB10 / Mac, uses expert bank on 16 GB.
        const auto tiers = nemotron_h_default_tier_plans(hp, b4k);
        assert(tiers.size() == 5);
        assert(tiers[0].tier_name == "16GB");
        assert(!tiers[0].fits_full_vram);
        assert(tiers[0].fits_with_expert_bank);
        assert(tiers[0].resident_experts_per_moe_layer >= hp.n_expert_used);
        assert(tiers[1].tier_name == "24GB");
        assert(tiers[1].fits_full_vram);
        assert(tiers[3].tier_name == "GB10-128GB");
        assert(tiers[3].fits_full_vram);
    }

    // 2. Nemotron-3.5-Super-120B-A12B with latent MoE + folded MTP block
    {
        GgufFile super = make_super_120b_a12b(/*with_mtp=*/true);
        nemotron_h_validate_gguf(super, /*validate_shapes=*/true, /*include_mtp=*/true);
        const NemotronHHparams hp = nemotron_h_parse_hparams(super);
        assert(hp.variant == NemotronHVariant::Super120B_A12B);
        assert(std::string(nemotron_h_variant_name(hp.variant)) == "nemotron-3.5-super-120b-a12b");
        assert(hp.is_moe());
        assert(hp.has_latent_moe());
        assert(hp.moe_input_dim() == 1024);
        assert(hp.has_mtp());
        assert(hp.n_layer_trunk == 88);
        assert(hp.n_layer_nextn == 1);
        assert(hp.n_layer_all == 89);
        assert(hp.n_mamba_layers == 40);
        assert(hp.n_moe_layers == 40);
        assert(hp.n_attn_layers == 8);
        assert(hp.n_mlp_layers == 0);
        assert(hp.layer_type(88) == NemotronHLayerType::MtpFolded);
        assert(hp.pattern_string()[88] == 'P');
        assert(hp.ssm_head_dim == 64);
        assert(hp.ssm_conv_channels() == 8192u + 2u * 8u * 128u);  // 10240
        assert(hp.ssm_in_proj_dim() == 2u * 8192u + 2u * 8u * 128u + 128u);  // 18560

        const NemotronHLayerTable tbl_mtp = nemotron_h_build_layer_table(hp, /*include_mtp=*/true);
        assert(tbl_mtp.total_mamba_slots == 40);
        assert(tbl_mtp.total_attn_slots == 9);
        assert(tbl_mtp.total_moe_slots == 41);
        assert(tbl_mtp.attn_slot[88] == 8);
        assert(tbl_mtp.moe_slot[88] == 40);

        // Alternate 1D tensor shapes for ssm_a, ssm_d, ssm_norm.weight must also validate.
        super.tensors["blk.0.ssm_a"].ne = {128};
        super.tensors["blk.0.ssm_d"].ne = {128};
        super.tensors["blk.0.ssm_norm.weight"].ne = {8192};
        nemotron_h_validate_gguf(super, /*validate_shapes=*/true, /*include_mtp=*/true);

        // Memory budget from GGUF (NVFP4 ~4.5 bpw -> ~75 GB total -> fits full VRAM on GB10-128GB & Mac-128GB).
        const auto bg = nemotron_h_memory_budget_from_gguf(super, 32768, 1);
        assert(bg.total_weight_bytes > 50ull * 1024ull * 1024ull * 1024ull);
        assert(bg.routed_expert_bytes > bg.resident_non_expert_bytes);
        assert(bg.active_weights_per_token_bytes < bg.total_weight_bytes / 4ull);
        const auto tiers = nemotron_h_default_tier_plans(hp, bg);
        assert(tiers[3].tier_name == "GB10-128GB");
        assert(tiers[3].fits_full_vram);
        assert(tiers[4].tier_name == "Mac-128GB");
        assert(tiers[4].fits_full_vram);
    }

    // 3. Dense Nemotron-H 9B
    {
        GgufFile dense = make_dense_9b();
        nemotron_h_validate_gguf(dense);
        const NemotronHHparams hp = nemotron_h_parse_hparams(dense);
        assert(hp.variant == NemotronHVariant::Dense9B);
        assert(!hp.is_moe());
        assert(hp.n_layer_trunk == 56);
        assert(hp.n_mamba_layers == 24);
        assert(hp.n_mlp_layers == 28);
        assert(hp.n_attn_layers == 4);
        assert(hp.n_moe_layers == 0);
        assert(hp.layer_type(0) == NemotronHLayerType::Mamba2);
        assert(hp.layer_type(1) == NemotronHLayerType::DenseMlp);
        assert(hp.layer_type(12) == NemotronHLayerType::Attention);
        assert(hp.pattern_string()[1] == '-');
    }

    // 4. Negative error cases
    {
        // Wrong architecture
        GgufFile bad_arch = make_nano_30b_a3b();
        bad_arch.kv["general.architecture"] = str_val("qwen35");
        expect_throws([&]() { (void)nemotron_h_parse_hparams(bad_arch); }, "wrong architecture");

        // Trunk layer with both attention and FFN
        GgufFile bad_dual = make_nano_30b_a3b();
        bad_dual.kv["nemotron_h_moe.feed_forward_length"].arr[7] = 1856.0;
        expect_throws([&]() { (void)nemotron_h_parse_hparams(bad_dual); }, "trunk dual attn+ffn");

        // nemotron_h_moe with expert_count == 0
        GgufFile bad_exp = make_nano_30b_a3b();
        bad_exp.kv["nemotron_h_moe.expert_count"] = num_val(0);
        expect_throws([&]() { (void)nemotron_h_parse_hparams(bad_exp); }, "moe expert_count == 0");

        // expert_used_count > expert_count
        GgufFile bad_topk = make_nano_30b_a3b();
        bad_topk.kv["nemotron_h_moe.expert_used_count"] = num_val(256);
        expect_throws([&]() { (void)nemotron_h_parse_hparams(bad_topk); }, "expert_used_count > expert_count");

        // Per-layer array length mismatch
        GgufFile bad_arr = make_nano_30b_a3b();
        bad_arr.kv["nemotron_h_moe.attention.head_count_kv"].arr.pop_back();
        expect_throws([&]() { (void)nemotron_h_parse_hparams(bad_arr); }, "head_count_kv array length mismatch");

        // Non-divisible SSM inner_size / time_step_rank
        GgufFile bad_ssm = make_nano_30b_a3b();
        bad_ssm.kv["nemotron_h_moe.ssm.inner_size"] = num_val(4097);
        expect_throws([&]() { (void)nemotron_h_parse_hparams(bad_ssm); }, "ssm inner_size not divisible by n_head");

        // Missing required tensor
        GgufFile missing_t = make_super_120b_a12b(/*with_mtp=*/false);
        missing_t.tensors.erase("blk.1.ffn_latent_down.weight");
        expect_throws([&]() { nemotron_h_validate_gguf(missing_t); }, "missing ffn_latent_down.weight");

        // Wrong tensor shape
        GgufFile bad_shape = make_nano_30b_a3b();
        bad_shape.tensors["blk.1.ffn_up_exps.weight"].ne = {1024, 1856, 128};
        expect_throws([&]() { nemotron_h_validate_gguf(bad_shape); }, "wrong ffn_up_exps shape");
    }

    // 5. Nemotron-Cascade-3-30B-A3B mixed-format TQT/TQT3/TQT2 + TQ3_4S/Q5_0 Best-3-Quants validation & tier fit
    {
        auto make_cascade3_mixed = [](uint32_t up_edge_ty, uint32_t up_mid_ty, uint32_t dn_edge_ty, uint32_t dn_mid_ty,
                                      uint32_t mamba_in_ty, uint32_t mamba_out_ty, uint32_t head_ty) {
            const std::string pat = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
            assert(pat.size() == 52);

            GgufFile f;
            f.kv["general.architecture"] = str_val("nemotron_h_moe");
            f.kv["nemotron_h_moe.block_count"] = num_val(52);
            f.kv["nemotron_h_moe.vocab_size"] = num_val(131072);
            f.kv["nemotron_h_moe.context_length"] = num_val(1048576);
            f.kv["nemotron_h_moe.embedding_length"] = num_val(2688);
            f.kv["nemotron_h_moe.attention.key_length"] = num_val(128);
            f.kv["nemotron_h_moe.attention.value_length"] = num_val(128);
            f.kv["nemotron_h_moe.attention.layer_norm_rms_epsilon"] = num_val(1e-5);

            std::vector<double> head_q(52, 0.0), head_kv(52, 0.0), ff(52, 0.0);
            for (size_t i = 0; i < 52; ++i) {
                if (pat[i] == '*') {
                    head_q[i] = 32.0;
                    head_kv[i] = 2.0;
                } else if (pat[i] == 'E') {
                    ff[i] = 1856.0;
                }
            }
            f.kv["nemotron_h_moe.attention.head_count"] = arr_val(head_q);
            f.kv["nemotron_h_moe.attention.head_count_kv"] = arr_val(head_kv);
            f.kv["nemotron_h_moe.feed_forward_length"] = arr_val(ff);

            f.kv["nemotron_h_moe.ssm.conv_kernel"] = num_val(4);
            f.kv["nemotron_h_moe.ssm.inner_size"] = num_val(4096);
            f.kv["nemotron_h_moe.ssm.state_size"] = num_val(128);
            f.kv["nemotron_h_moe.ssm.time_step_rank"] = num_val(64);
            f.kv["nemotron_h_moe.ssm.group_count"] = num_val(8);

            f.kv["nemotron_h_moe.expert_count"] = num_val(128);
            f.kv["nemotron_h_moe.expert_used_count"] = num_val(6);
            f.kv["nemotron_h_moe.expert_feed_forward_length"] = num_val(1856);
            f.kv["nemotron_h_moe.expert_shared_feed_forward_length"] = num_val(3712);
            f.kv["nemotron_h_moe.expert_shared_count"] = num_val(1);
            f.kv["nemotron_h_moe.expert_weights_norm"] = num_val(1);
            f.kv["nemotron_h_moe.expert_weights_scale"] = num_val(2.5);

            const NemotronHHparams hp = nemotron_h_parse_hparams(f);
            uint32_t moe_ord = 0;
            for (const auto & spec : nemotron_h_tensor_inventory(hp, /*include_mtp=*/false)) {
                if (!spec.required && spec.name != "output.weight" && spec.name.find("ssm_conv1d.bias") == std::string::npos) {
                    continue;
                }
                uint32_t ty = GGML_F32;
                if (spec.name == "token_embd.weight") ty = GGML_Q8_0;
                else if (spec.name == "output.weight") ty = head_ty;
                else if (spec.name.find(".ssm_in.weight") != std::string::npos) ty = mamba_in_ty;
                else if (spec.name.find(".ssm_out.weight") != std::string::npos) ty = mamba_out_ty;
                else if (spec.name.find(".attn_q.weight") != std::string::npos ||
                         spec.name.find(".attn_k.weight") != std::string::npos ||
                         spec.name.find(".attn_v.weight") != std::string::npos ||
                         spec.name.find(".attn_output.weight") != std::string::npos) ty = GGML_Q8_0;
                else if (spec.name.find(".ffn_gate_inp.weight") != std::string::npos) ty = GGML_BF16;
                else if (spec.name.find(".ffn_up_shexp.weight") != std::string::npos ||
                         spec.name.find(".ffn_down_shexp.weight") != std::string::npos) ty = GGML_TQT;
                else if (spec.name.find(".ffn_up_exps.weight") != std::string::npos) {
                    const bool is_edge = (moe_ord < 3 || moe_ord >= 20);
                    ty = is_edge ? up_edge_ty : up_mid_ty;
                } else if (spec.name.find(".ffn_down_exps.weight") != std::string::npos) {
                    const bool is_edge = (moe_ord < 4 || moe_ord >= 20);
                    ty = is_edge ? dn_edge_ty : dn_mid_ty;
                    ++moe_ord;
                }
                add_tensor(f, spec.name, spec.ne, ty);
            }
            return f;
        };

        constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
        // TQ_S (~12.2 GiB): fits 16 GB GPU full VRAM at 64K ctx and 24 GB GPU full VRAM at 1M ctx
        GgufFile tq_s = make_cascade3_mixed(GGML_TQT3, GGML_TQT2, GGML_TQ3_4S, GGML_TQ3_4S, GGML_TQT3, GGML_TQT, GGML_TQT);
        nemotron_h_validate_gguf(tq_s, /*validate_shapes=*/true, /*include_mtp=*/false);
        const auto hp_s = nemotron_h_parse_hparams(tq_s);
        const auto bg_s_64k = nemotron_h_memory_budget_from_gguf(tq_s, 65536, 1);
        const auto bg_s_1m = nemotron_h_memory_budget_from_gguf(tq_s, 1048576, 1);
        assert(bg_s_64k.total_weight_bytes > 11ull * GiB && bg_s_64k.total_weight_bytes < 13ull * GiB);
        assert(nemotron_h_plan_tier(hp_s, bg_s_64k, "16GB", 16 * GiB, 1536ull * 1024ull * 1024ull).fits_full_vram);
        assert(nemotron_h_plan_tier(hp_s, bg_s_1m, "24GB", 24 * GiB, 2 * GiB).fits_full_vram);

        // TQ_M (~13.7 GiB): fits 16 GB GPU full VRAM at 4K ctx and 24 GB GPU full VRAM at 1M ctx
        GgufFile tq_m = make_cascade3_mixed(GGML_TQT3, GGML_TQT3, GGML_TQ3_4S, GGML_TQ3_4S, GGML_TQT, GGML_TQT, GGML_Q8_0);
        nemotron_h_validate_gguf(tq_m, /*validate_shapes=*/true, /*include_mtp=*/false);
        const auto bg_m_4k = nemotron_h_memory_budget_from_gguf(tq_m, 4096, 1);
        const auto bg_m_1m = nemotron_h_memory_budget_from_gguf(tq_m, 1048576, 1);
        assert(bg_m_4k.total_weight_bytes > 13ull * GiB && bg_m_4k.total_weight_bytes < 14ull * GiB + 512ull * 1024ull * 1024ull);
        assert(nemotron_h_plan_tier(hp_s, bg_m_4k, "16GB", 16 * GiB, 1536ull * 1024ull * 1024ull).fits_full_vram);
        assert(nemotron_h_plan_tier(hp_s, bg_m_1m, "24GB", 24 * GiB, 2 * GiB).fits_full_vram);

        // TQ_L (~16.3 GiB): fits 24 GB GPU full VRAM at 800K+ ctx (and 24 GB w/ 1.5 GiB margin at full 1M ctx)
        GgufFile tq_l = make_cascade3_mixed(GGML_TQT, GGML_TQT, GGML_Q5_0, GGML_TQ3_4S, GGML_TQT, GGML_Q8_0, GGML_Q8_0);
        nemotron_h_validate_gguf(tq_l, /*validate_shapes=*/true, /*include_mtp=*/false);
        const auto bg_l_1m = nemotron_h_memory_budget_from_gguf(tq_l, 1048576, 1);
        assert(bg_l_1m.total_weight_bytes > 15ull * GiB && bg_l_1m.total_weight_bytes < 17ull * GiB);
        assert(nemotron_h_plan_tier(hp_s, bg_l_1m, "24GB-1M", 24 * GiB, 1280ull * 1024ull * 1024ull).fits_full_vram);
    }

    std::printf("test-nemotron-h-arch: ALL PASS\n");
    return 0;
}
