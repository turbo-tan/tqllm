#include "ds41_dspark_config.hpp"

#include <climits>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

void check(bool cond, const char * msg) {
    if (!cond) throw std::runtime_error(std::string("ds41_dspark_schema FAIL: ") + msg);
}

Ds41Config make_target_cfg() {
    Ds41Config t;
    t.n_layer = 40;
    t.vocab = 128;
    t.hidden = 64;
    t.ff_exp = 32;
    t.n_heads = 4;
    t.head_dim = 32;
    t.rope_dim = 8;
    t.q_lora_rank = 16;
    t.o_groups = 2;
    t.o_lora_rank = 16;
    t.hc_mult = 4;
    return t;
}

GgufFile make_mock_dspark(const Ds41Config & t, bool sliced_oa, bool with_conf) {
    GgufFile g;
    g.kv["general.architecture"].str = "dflash";
    g.kv["dflash.block_count"].num = 2;
    g.kv["dflash.embedding_length"].num = t.hidden;
    g.kv["dflash.expert_feed_forward_length"].num = t.ff_exp;
    g.kv["dflash.attention.head_count"].num = t.n_heads;
    g.kv["dflash.attention.key_length"].num = t.head_dim;
    g.kv["dflash.rope.dimension_count"].num = t.rope_dim;
    g.kv["dflash.attention.q_lora_rank"].num = t.q_lora_rank;
    g.kv["dflash.attention.output_group_count"].num = t.o_groups;
    g.kv["dflash.attention.output_lora_rank"].num = t.o_lora_rank;
    g.kv["dflash.attention.sliding_window"].num = 32;
    g.kv["dflash.rope.freq_base"].num = 10000.0;
    g.kv["dflash.attention.layer_norm_rms_epsilon"].num = 1e-6;
    g.kv["dflash.hyper_connection.count"].num = t.hc_mult;
    g.kv["dflash.hyper_connection.sinkhorn_iterations"].num = 20;
    g.kv["dflash.hyper_connection.epsilon"].num = 1e-6;
    g.kv["dflash.hyper_connection.single_pass"].num = 1.0;
    g.kv["dflash.expert_count"].num = 8;
    g.kv["dflash.expert_used_count"].num = 2;
    g.kv["dflash.expert_shared_count"].num = 1;
    g.kv["dflash.block_size"].num = 5;
    g.kv["tokenizer.ggml.mask_token_id"].num = 127;
    g.kv["dflash.sample_from_anchor"].num = 1.0;
    g.kv["dflash.has_confidence_head"].num = with_conf ? 1.0 : 0.0;
    g.kv["dflash.target_layers"].arr = {37.0, 38.0, 39.0};

    auto add = [&](const std::string & name, uint32_t type, std::vector<uint64_t> ne) {
        GgufTensor ten;
        ten.type = type;
        ten.ne = std::move(ne);
        uint64_t elems = 1;
        for (uint64_t d : ten.ne) elems *= d;
        ten.bytes = elems * 2;
        g.tensors.emplace(name, std::move(ten));
    };

    const uint64_t H = uint64_t(t.hidden), F = uint64_t(t.ff_exp), D = uint64_t(t.head_dim);
    const uint64_t nh = uint64_t(t.n_heads), qr = uint64_t(t.q_lora_rank);
    const uint64_t og = uint64_t(t.o_groups), orank = uint64_t(t.o_lora_rank);
    const uint64_t hc = uint64_t(t.hc_mult), hc_dim = hc * H, hc_mix = (2 + hc) * hc;
    const uint64_t E = 8, R = 16, V = uint64_t(t.vocab);

    add("fc.weight", GGML_Q8_0, {3 * H, H});
    add("enc.output_norm.weight", GGML_F32, {H});
    add("output_norm.weight", GGML_F32, {H});
    add("markov_w1.weight", GGML_BF16, {R, V});
    add("markov_w2.weight", GGML_BF16, {R, V});
    if (with_conf) add("conf_proj.weight", GGML_F32, {H + R, 1});

    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", GGML_F32, {H});
        add(p + "ffn_norm.weight", GGML_F32, {H});
        add(p + "attn_q_a.weight", GGML_Q8_0, {H, qr});
        add(p + "attn_q_a_norm.weight", GGML_F32, {qr});
        add(p + "attn_q_b.weight", GGML_Q8_0, {qr, nh * D});
        add(p + "attn_kv.weight", GGML_Q8_0, {H, D});
        add(p + "attn_kv_a_norm.weight", GGML_F32, {D});
        add(p + "attn_sinks.weight", GGML_F32, {nh});
        if (sliced_oa) {
            for (uint64_t gr = 0; gr < og; ++gr)
                add(p + "attn_output_a.slice." + std::to_string(gr) + ".weight", GGML_X3, {(nh * D) / og, orank});
        } else {
            add(p + "attn_output_a.weight", GGML_Q8_0, {(nh * D) / og, og * orank});
        }
        add(p + "attn_output_b.weight", GGML_Q8_0, {og * orank, H});
        add(p + "hc_attn_fn.weight", GGML_F32, {hc_dim, hc_mix});
        add(p + "hc_attn_base.weight", GGML_F32, {hc_mix});
        add(p + "hc_attn_scale.weight", GGML_F32, {3});
        add(p + "hc_ffn_fn.weight", GGML_F32, {hc_dim, hc_mix});
        add(p + "hc_ffn_base.weight", GGML_F32, {hc_mix});
        add(p + "hc_ffn_scale.weight", GGML_F32, {3});
        add(p + "ffn_gate_inp.weight", GGML_F32, {H, E});
        add(p + "exp_probs_b.bias", GGML_F32, {E});
        add(p + "ffn_gate_shexp.weight", GGML_Q8_0, {H, F});
        add(p + "ffn_up_shexp.weight", GGML_Q8_0, {H, F});
        add(p + "ffn_down_shexp.weight", GGML_Q8_0, {F, H});
        add(p + "ffn_gate_exps.weight", GGML_MXFP4, {H, F, E});
        add(p + "ffn_up_exps.weight", GGML_MXFP4, {H, F, E});
        add(p + "ffn_down_exps.weight", GGML_MXFP4, {F, H, E});
    }
    return g;
}

template <class Fn>
void expect_throw(Fn && fn, const char * msg) {
    bool threw = false;
    try { fn(); } catch (const std::exception &) { threw = true; }
    check(threw, msg);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 4 && std::string(argv[1]) == "--real") {
        const GgufFile tg = gguf_open(argv[2]);
        const Ds41Config tc = ds41_parse_config(tg);
        const GgufFile dg = ds41_open_dspark(argv[3]);
        const Ds41DsparkConfig dc = ds41_parse_dspark_config(dg, tc);
        ds41_validate_dspark_schema(dg, dc);
        const Ds41DsparkSplitInfo sinfo = ds41_dspark_split_info(argv[3]);
        check(sinfo.vram_bytes > (size_t(512) << 20), "estimated DSpark VRAM footprint is plausible");
        check(sinfo.routed_expert_bytes > (size_t(512) << 20) && sinfo.routed_expert_bytes < sinfo.vram_bytes,
              "estimated DSpark routed_expert_bytes is plausible");
        std::printf("ds41_dspark_schema --real OK: layers=%d B=%d E=%d K=%d rank=%d conf=%d est=%.2f GiB routed=%.2f GiB cpu_offload=%d (%s)\n",
                    dc.n_layer, dc.block_size, dc.n_experts, dc.n_experts_used, dc.markov_rank,
                    int(dc.has_confidence_head), double(sinfo.vram_bytes) / double(size_t(1) << 30),
                    double(sinfo.routed_expert_bytes) / double(size_t(1) << 30),
                    int(sinfo.cpu_offload_supported), argv[3]);
        return 0;
    }
    const Ds41Config target = make_target_cfg();

    // 1. Valid unified GGUF schema (with confidence head) and sliced EXL3 schema (without confidence head).
    {
        const GgufFile g = make_mock_dspark(target, /*sliced_oa=*/false, /*with_conf=*/true);
        const Ds41DsparkConfig c = ds41_parse_dspark_config(g, target);
        check(c.n_layer == 2 && c.block_size == 5 && c.max_slots() == 5 && c.markov_rank == 16 && c.has_confidence_head &&
              c.hc_single_pass && c.target_layers == std::vector<int>({37, 38, 39}),
              "parsed unified DSpark config matches metadata");
        ds41_validate_dspark_schema(g, c);
    }
    {
        GgufFile g = make_mock_dspark(target, /*sliced_oa=*/true, /*with_conf=*/false);
        g.kv["dflash.sample_from_anchor"].num = 0.0;
        const Ds41DsparkConfig c = ds41_parse_dspark_config(g, target);
        check(!c.has_confidence_head && c.max_slots() == 4, "disabled confidence head and sample_from_anchor=false parsed cleanly");
        ds41_validate_dspark_schema(g, c);
    }

    // 2. Rejection checks: bad arch, mismatched geometry, invalid block_size, out-of-range tap, missing/bad tensor.
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["general.architecture"].str = "deepseek41";
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects non-dflash architecture");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.embedding_length"].num = 128;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects hidden mismatch vs target");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.block_size"].num = 1;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects block_size < 2");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.target_layers"].arr = {37.0, 40.0};
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects target_layer >= target.n_layer");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.target_layers"].arr = {37.0, 37.0, 39.0};
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects duplicate target_layers");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["tokenizer.ggml.mask_token_id"].num = 128;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects mask_token_id >= vocab");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["tokenizer.ggml.mask_token_id"].num = -1.0;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects negative mask_token_id");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["tokenizer.ggml.mask_token_id"].num = 12.5;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects non-integer mask_token_id");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.block_count"].num = -1.0;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects negative block_count before clamp_vec");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.block_count"].num = std::numeric_limits<double>::quiet_NaN();
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects NaN block_count");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.block_count"].num = 2.5;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects fractional block_count");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.rope.freq_base"].num = std::numeric_limits<double>::infinity();
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects non-finite rope.freq_base");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.swiglu_clamp_exp"].arr = {10.0, std::numeric_limits<double>::quiet_NaN()};
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects NaN swiglu_clamp_exp");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.expert_count"].num = 2048.0;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects expert_count > 1024");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.expert_count"].num = 128.0;
        bad.kv["dflash.expert_used_count"].num = 65.0;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects expert_used_count > 64");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.attention.sliding_window"].num = double(INT_MAX);
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects sliding_window ring_cap overflow");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.attention.q_lora_rank"].num = 0.0;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects zero q_lora_rank");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.kv["dflash.expert_feed_forward_length"].num = 0.0;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects zero ff_exp");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        bad.tensors["markov_w1.weight"].ne[0] = 0;
        expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects zero markov_rank");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        const Ds41DsparkConfig c = ds41_parse_dspark_config(bad, target);
        bad.tensors.erase("blk.1.attn_sinks.weight");
        expect_throw([&] { ds41_validate_dspark_schema(bad, c); }, "rejects missing layer tensor");
    }
    {
        GgufFile bad = make_mock_dspark(target, true, true);
        const Ds41DsparkConfig c = ds41_parse_dspark_config(bad, target);
        bad.tensors["blk.0.attn_output_a.slice.1.weight"].ne[1] = 999;
        expect_throw([&] { ds41_validate_dspark_schema(bad, c); }, "rejects wrong sliced oa shape");
    }
    {
        GgufFile bad = make_mock_dspark(target, false, true);
        const Ds41DsparkConfig c = ds41_parse_dspark_config(bad, target);
        bad.tensors["conf_proj.weight"].ne[0] = 64;  // missing markov_rank
        expect_throw([&] { ds41_validate_dspark_schema(bad, c); }, "rejects wrong conf_proj shape");
    }

    // 3. Unified CPU-offload eligibility predicate (ds41_dspark_cpu_offload_supported / ds41_dspark_split_info).
    {
        auto set_exact_exp_bytes = [](GgufFile & g, uint32_t tg, uint32_t tu, uint32_t td) {
            const uint64_t H = uint64_t(g.num("dflash.embedding_length"));
            const uint64_t F = uint64_t(g.num("dflash.expert_feed_forward_length"));
            const uint64_t E = uint64_t(g.num("dflash.expert_count"));
            auto rb = [](uint32_t t, uint64_t cols) -> uint64_t {
                if (t == GGML_MXFP4) return (cols / 32) * 17;
                if (t == GGML_NVFP4) return (cols / 64) * 36;
                if (t == GGML_Q8_0) return (cols / 32) * 34;
                if (t == GGML_Q4_K) return (cols / 256) * 144;
                return cols * 2;
            };
            for (int l = 0; l < 2; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                g.tensors[p + "ffn_gate_exps.weight"].type = tg;
                g.tensors[p + "ffn_gate_exps.weight"].bytes = rb(tg, H) * F * E;
                g.tensors[p + "ffn_up_exps.weight"].type = tu;
                g.tensors[p + "ffn_up_exps.weight"].bytes = rb(tu, H) * F * E;
                g.tensors[p + "ffn_down_exps.weight"].type = td;
                g.tensors[p + "ffn_down_exps.weight"].bytes = rb(td, F) * H * E;
            }
        };
        GgufFile ok = make_mock_dspark(target, false, true);
        set_exact_exp_bytes(ok, GGML_MXFP4, GGML_MXFP4, GGML_MXFP4);
        const auto ok_info = ds41_dspark_split_info(ok);
        check(ds41_dspark_cpu_offload_supported(ok) && ok_info.cpu_offload_supported &&
              ok_info.routed_expert_types == std::vector<uint32_t>{GGML_MXFP4},
              "accepts valid MXFP4 DSpark checkpoint for CPU offload and records routed expert types");

        // GGML NVFP4 (type 40): CPU-offloadable via cpu_kquant, records GGML_NVFP4 so CUDA planner checks GPU support.
        Ds41Config tnv = target;
        tnv.hidden = 128;
        tnv.ff_exp = 64;
        GgufFile ok_nv = make_mock_dspark(tnv, false, true);
        set_exact_exp_bytes(ok_nv, GGML_NVFP4, GGML_NVFP4, GGML_NVFP4);
        const auto nv_info = ds41_dspark_split_info(ok_nv);
        check(ds41_dspark_cpu_offload_supported(ok_nv) && nv_info.cpu_offload_supported &&
              nv_info.routed_expert_types == std::vector<uint32_t>{GGML_NVFP4},
              "accepts valid GGML NVFP4 DSpark checkpoint and records GGML_NVFP4 in routed_expert_types");

        // Rejects K-quant with F=32 (not a multiple of 256).
        GgufFile bad_align = make_mock_dspark(target, false, true);
        set_exact_exp_bytes(bad_align, GGML_Q4_K, GGML_Q4_K, GGML_Q4_K);
        check(!ds41_dspark_cpu_offload_supported(bad_align), "rejects Q4_K offload when H/F not multiple of 256");

        // Rejects mismatched gate/up row byte widths (Q8_0 vs MXFP4).
        GgufFile bad_mismatch = make_mock_dspark(target, false, true);
        set_exact_exp_bytes(bad_mismatch, GGML_Q8_0, GGML_MXFP4, GGML_MXFP4);
        check(!ds41_dspark_cpu_offload_supported(bad_mismatch), "rejects mismatched gate/up row widths for CPU offload");

        // Rejects non-uniform / unbacked X3 (missing uniform_slices / read_slice_body).
        GgufFile bad_x3 = make_mock_dspark(target, true, true);
        set_exact_exp_bytes(bad_x3, GGML_X3, GGML_X3, GGML_X3);
        check(!ds41_dspark_cpu_offload_supported(bad_x3), "rejects unbacked X3 DSpark checkpoint for CPU offload");

        // Accepts uniform GGML_X3 mul1 stack with valid 128-aligned shapes and read_slice_body.
        Ds41Config tx3 = target;
        tx3.hidden = 256;
        tx3.ff_exp = 128;
        GgufFile ok_x3 = make_mock_dspark(tx3, true, true);
        const uint64_t kh = 4, E = 8;
        const uint64_t gu_body = (128u / 16u) * (256u / 16u) * (8u * kh) * 2u + (128u + 256u) * 2u;
        const uint64_t dn_body = (256u / 16u) * (128u / 16u) * (8u * kh) * 2u + (256u + 128u) * 2u;
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const auto & [suf, body] : std::vector<std::pair<std::string, uint64_t>>{
                     {"ffn_gate_exps.weight", gu_body},
                     {"ffn_up_exps.weight", gu_body},
                     {"ffn_down_exps.weight", dn_body}}) {
                auto & ten = ok_x3.tensors[p + suf];
                ten.type = GGML_X3;
                ten.bytes = (body + 20u) * E;  // sizeof(X3Record) == 20
                ten.uniform_slices = true;
                ten.read_slice_body = [](uint64_t, char *, size_t, bool) {};
            }
        }
        check(ds41_dspark_cpu_x3_supported(ok_x3) && ds41_dspark_cpu_offload_supported(ok_x3) &&
                  ds41_dspark_split_info(ok_x3).cpu_offload_supported,
              "accepts uniform GGML_X3 mul1 DSpark checkpoint for CPU offload");
        // Rejects B * K > HostTierCpuExec::kMaxAssign (128).
        GgufFile bad_x3_asg = ok_x3;
        bad_x3_asg.kv["dflash.expert_count"].num = 64.0;
        bad_x3_asg.kv["dflash.expert_used_count"].num = 32.0;  // 5 * 32 = 160 > 128
        check(!ds41_dspark_cpu_x3_supported(bad_x3_asg),
              "rejects GGML_X3 DSpark checkpoint with block_size * n_used > 128");
        ok_x3.tensors["blk.1.ffn_down_exps.weight"].uniform_slices = false;
        check(!ds41_dspark_cpu_x3_supported(ok_x3) && !ds41_dspark_cpu_offload_supported(ok_x3),
              "rejects non-uniform GGML_X3 DSpark checkpoint for CPU offload");

        // Rejects oversized hidden (> 8192).
        GgufFile bad_dim = ok;
        bad_dim.kv["dflash.embedding_length"].num = 8224.0;
        check(!ds41_dspark_cpu_offload_supported(bad_dim), "rejects hidden > 8192 for CPU offload");
    }

    std::puts("ds41_dspark_schema: ok");
    return 0;
}
