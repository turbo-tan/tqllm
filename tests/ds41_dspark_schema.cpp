#include "ds41_dspark_config.hpp"

#include <climits>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <cerrno>
#include <unistd.h>
#endif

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

        // GGML Q2_K (type 10): CPU-offloadable via cpu_kquant when H and F are 256-aligned (e.g. Lucebox Q2K-Q4K).
        Ds41Config tq2 = target;
        tq2.hidden = 256;
        tq2.ff_exp = 256;
        GgufFile ok_q2 = make_mock_dspark(tq2, false, true);
        for (int l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char * suf : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                auto & ten = ok_q2.tensors[p + suf];
                ten.type = GGML_Q2_K;
                ten.bytes = 84u * 256u * 8u;  // 1 block/row (84 B) * 256 rows * 8 experts
            }
        }
        const auto q2_info = ds41_dspark_split_info(ok_q2);
        check(ds41_dspark_cpu_offload_supported(ok_q2) && q2_info.cpu_offload_supported &&
                  q2_info.routed_expert_types == std::vector<uint32_t>{GGML_Q2_K},
              "accepts 256-aligned GGML_Q2_K DSpark checkpoint for CPU offload");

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

    // 4. Community DSpark GGUF layouts:
    //    (a) "dflash" omitting dflash.has_confidence_head
    //    (b) "deepseek41-dspark" (dspark.source_config JSON + dspark.* + mtp.* + F32 markov_w1/w2)
    //    (c) "deepseek41-dflash-draft" (deepseek41-dflash-draft.* + dflash.dspark.* + scalar clamp + 1D/2D conf + bias)
    {
        auto calc_bytes = [](uint32_t type, const std::vector<uint64_t> & ne) -> uint64_t {
            uint64_t elems = 1;
            for (uint64_t d : ne) elems *= d;
            uint64_t qk = 0, qb = 0;
            check(gguf_block_layout(type, qk, qb) && (elems % qk) == 0, "valid mock block layout");
            return (elems / qk) * qb;
        };
        auto rename_tensor = [](GgufFile & g, const std::string & from, const std::string & to) {
            GgufTensor t = std::move(g.tensors.at(from));
            g.tensors.erase(from);
            g.tensors.emplace(to, std::move(t));
        };

        // (a) dflash omitting dflash.has_confidence_head defaults to enabled iff conf_proj.weight exists.
        GgufFile g_omit = make_mock_dspark(target, false, true);
        g_omit.kv.erase("dflash.has_confidence_head");
        g_omit.tensors["conf_proj.weight"].type = GGML_BF16;
        ds41_normalize_dspark_gguf(g_omit);  // no-op on canonical dflash
        const Ds41DsparkConfig c_omit = ds41_parse_dspark_config(g_omit, target);
        check(c_omit.has_confidence_head, "dflash omitting has_confidence_head enables head when conf_proj.weight exists");
        ds41_validate_dspark_schema(g_omit, c_omit);

        // Omitted has_confidence_head without conf_proj.weight stays cleanly disabled.
        {
            GgufFile g_none = make_mock_dspark(target, false, false);
            g_none.kv.erase("dflash.has_confidence_head");
            check(!ds41_parse_dspark_config(g_none, target).has_confidence_head,
                  "omitted has_confidence_head disables confidence head when conf_proj.weight is absent");
        }
        // Explicit has_confidence_head=1 without conf_proj.weight must throw.
        {
            GgufFile bad = make_mock_dspark(target, false, false);
            bad.kv["dflash.has_confidence_head"].num = 1.0;
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); },
                         "rejects explicit has_confidence_head=1 when conf_proj.weight is missing");
        }
        // Explicit has_confidence_head=0 disables head even when tensor exists.
        g_omit.kv["dflash.has_confidence_head"].num = 0.0;
        check(!ds41_parse_dspark_config(g_omit, target).has_confidence_head,
              "explicit has_confidence_head=0 disables confidence head even when tensor exists");

        // Malformed scalar/bool/clamp KV representations must throw instead of silently defaulting to 0 or 10.
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["tokenizer.ggml.mask_token_id"] = {};
            bad.kv["tokenizer.ggml.mask_token_id"].str = "127";
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects string mask_token_id");
        }
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["dflash.has_confidence_head"] = {};
            bad.kv["dflash.has_confidence_head"].str = "true";
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects string has_confidence_head");
        }
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["dflash.has_confidence_head"].num = std::numeric_limits<double>::quiet_NaN();
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects NaN has_confidence_head");
        }
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["dflash.swiglu_clamp_exp"].arr = {10.0};  // wrong length (1 != 2)
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects short swiglu_clamp_exp array");
        }
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["dflash.swiglu_clamp_exp"].arr = {10.0, 10.0, 10.0};  // wrong length (3 != 2)
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects long swiglu_clamp_exp array");
        }
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["dflash.swiglu_clamp_exp"].arr = {-1.0, 10.0};
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects negative swiglu_clamp_exp element");
        }
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["dflash.swiglu_clamp_exp"] = {};
            bad.kv["dflash.swiglu_clamp_exp"].str = "10.0";
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects string swiglu_clamp_exp");
        }
        {
            GgufFile bad = make_mock_dspark(target, false, true);
            bad.kv["dflash.swiglu_clamp_exp"].num = std::numeric_limits<double>::quiet_NaN();
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); }, "rejects NaN scalar swiglu_clamp_exp");
        }

        // (b) deepseek41-dspark layout: transformed from make_mock_dspark with source_config JSON, dspark.*, mtp.*.
        const uint64_t H = uint64_t(target.hidden), E = 8, R = 16;
        auto make_dspark_arch_mock = [&]() {
            GgufFile g = make_mock_dspark(target, false, true);
            g.kv.clear();
            g.kv["general.architecture"].str = "deepseek41-dspark";
            g.kv["dspark.target_architecture"].str = "deepseek41";
            g.kv["dspark.block_size"].num = 5;
            g.kv["dspark.markov_rank"].num = double(R);
            g.kv["dspark.n_routed_experts"].num = double(E);
            g.kv["dspark.num_experts_per_tok"].num = 2;
            g.kv["dspark.noise_token_id"].num = 127;
            g.kv["dspark.target_layer_ids"].arr = {37.0, 38.0, 39.0};
            g.kv["dspark.source_config"].str =
                "{\"architectures\":[\"DeepseekV41ForCausalLM\"],\"text_config\":{"
                "\"num_nextn_predict_layers\":2,\"hidden_size\":64,\"moe_intermediate_size\":32,"
                "\"num_attention_heads\":4,\"head_dim\":32,\"qk_rope_head_dim\":8,\"q_lora_rank\":16,"
                "\"o_groups\":2,\"o_lora_rank\":16,\"sliding_window\":32,\"rope_theta\":10000,"
                "\"rms_norm_eps\":1e-6,\"hc_mult\":4,\"hc_sinkhorn_iters\":20,\"hc_eps\":1e-6,"
                "\"n_shared_experts\":1,\"routed_scaling_factor\":1.5,\"norm_topk_prob\":true,"
                "\"n_routed_experts\":384,\"num_experts_per_tok\":6,\"swiglu_limit\":8.5,"
                "\"dspark_n_routed_experts\":128,\"dspark_num_experts_per_tok\":3,"
                "\"dspark_block_size\":4,\"dspark_noise_token_id\":100,\"dspark_target_layer_ids\":[35,36,37]"
                "}}";
            std::map<std::string, GgufTensor> mtp_tensors;
            for (auto & [name, ten] : g.tensors) {
                if (ten.type == GGML_Q8_0) ten.type = GGML_F16;
                if (name == "markov_w1.weight" || name == "markov_w2.weight") ten.type = GGML_F32;
                ten.bytes = calc_bytes(ten.type, ten.ne);
                std::string dst = name;
                if (name == "fc.weight") dst = "mtp.0.main_proj.weight";
                else if (name == "enc.output_norm.weight") dst = "mtp.0.main_norm.weight";
                else if (name == "output_norm.weight") dst = "mtp.1.norm.weight";
                else if (name == "markov_w1.weight") dst = "mtp.1.markov_head.markov_w1.weight";
                else if (name == "markov_w2.weight") dst = "mtp.1.markov_head.markov_w2.weight";
                else if (name == "conf_proj.weight") dst = "mtp.1.confidence_head.proj.weight";
                else if (name.compare(0, 4, "blk.") == 0) dst = "mtp." + name.substr(4);
                mtp_tensors.emplace(std::move(dst), std::move(ten));
            }
            for (int l = 0; l < 2; ++l) {
                GgufTensor vl;
                vl.type = GGML_F32;
                vl.ne = {E};
                vl.bytes = calc_bytes(GGML_F32, vl.ne);
                mtp_tensors.emplace("mtp." + std::to_string(l) + ".exp_probs_b_vl.bias", std::move(vl));
            }
            g.tensors = std::move(mtp_tensors);
            return g;
        };
        {
            const GgufFile raw = make_dspark_arch_mock();
            expect_throw([&] { (void) ds41_dspark_split_info(raw); },
                         "ds41_dspark_split_info rejects unnormalized deepseek41-dspark GGUF");
        }
        GgufFile gd = make_dspark_arch_mock();
        ds41_normalize_dspark_gguf(gd);
        ds41_normalize_dspark_gguf(gd);  // idempotent
        check(gd.str("general.architecture") == "dflash", "deepseek41-dspark normalizes architecture to dflash");
        check(gd.tensors.count("blk.0.exp_probs_b_vl.bias") == 0 && gd.tensors.count("mtp.0.exp_probs_b_vl.bias") == 0,
              "deepseek41-dspark drops unused exp_probs_b_vl.bias");
        const Ds41DsparkConfig cd = ds41_parse_dspark_config(gd, target);
        // Explicit dspark.* GGUF KVs must override differing values in dspark.source_config.
        check(cd.n_layer == 2 && cd.block_size == 5 && cd.n_experts == 8 && cd.n_experts_used == 2 &&
                  cd.noise_token_id == 127 && cd.has_confidence_head &&
                  cd.target_layers == std::vector<int>({37, 38, 39}) &&
                  cd.swiglu_clamp_exp == std::vector<float>({8.5f, 8.5f}) &&
                  cd.swiglu_clamp_shexp == std::vector<float>({8.5f, 8.5f}),
              "deepseek41-dspark explicit KVs override source_config and parse scalar swiglu_limit");
        ds41_validate_dspark_schema(gd, cd);
        const Ds41DsparkSplitInfo sd = ds41_dspark_split_info(gd);
        check(sd.min_target_layer == 37 && sd.cpu_offload_supported &&
                  sd.routed_expert_types == std::vector<uint32_t>{GGML_MXFP4},
              "deepseek41-dspark split_info reports target layer and MXFP4 CPU offload support");

        // Inferred 1-layer deepseek41-dspark (no num_nextn_predict_layers: l == 0 is both first and last layer).
        {
            GgufFile g1 = make_dspark_arch_mock();
            g1.kv["dspark.source_config"].str =
                "{\"text_config\":{\"hidden_size\":64,\"moe_intermediate_size\":32,"
                "\"num_attention_heads\":4,\"head_dim\":32,\"qk_rope_head_dim\":8,\"q_lora_rank\":16,"
                "\"o_groups\":2,\"o_lora_rank\":16,\"sliding_window\":32,\"rope_theta\":10000,"
                "\"rms_norm_eps\":1e-6,\"hc_mult\":4,\"hc_sinkhorn_iters\":20,\"hc_eps\":1e-6,"
                "\"n_shared_experts\":1,\"routed_scaling_factor\":1.5,\"norm_topk_prob\":true}}";
            rename_tensor(g1, "mtp.1.norm.weight", "mtp.0.norm.weight");
            rename_tensor(g1, "mtp.1.markov_head.markov_w1.weight", "mtp.0.markov_head.markov_w1.weight");
            rename_tensor(g1, "mtp.1.markov_head.markov_w2.weight", "mtp.0.markov_head.markov_w2.weight");
            rename_tensor(g1, "mtp.1.confidence_head.proj.weight", "mtp.0.confidence_head.proj.weight");
            for (auto it = g1.tensors.begin(); it != g1.tensors.end();) {
                if (it->first.compare(0, 6, "mtp.1.") == 0) it = g1.tensors.erase(it);
                else ++it;
            }
            ds41_normalize_dspark_gguf(g1);
            const Ds41DsparkConfig c1 = ds41_parse_dspark_config(g1, target);
            check(c1.n_layer == 1 && c1.has_confidence_head, "deepseek41-dspark infers n_layer=1 cleanly");
            ds41_validate_dspark_schema(g1, c1);
        }

        // Strict JSON, mtp.* index, alias conflict, and strong-exception-safety rejections.
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.target_architecture"].str = "qwen35";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects non-deepseek41 dspark.target_architecture");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str = "{not valid json";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects malformed dspark.source_config JSON");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str = "[1,2,3]";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects non-object dspark.source_config root");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str = "{\"text_config\":123}";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects non-object text_config");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str = "{\"text_config\":{\"routed_scaling_factor\":true}}";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects JSON bool on numeric field");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str = "{\"text_config\":{\"num_nextn_predict_layers\":\"2\"}}";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects JSON string on numeric field");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str = "{\"text_config\":{\"swiglu_limit\":\"10\"}}";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects string swiglu_limit in JSON");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str = "{\"text_config\":{\"dspark_target_layer_ids\":[\"37\"]}}";
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects non-numeric dspark_target_layer_ids element");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.source_config"].str =
                "{\"text_config\":{\"num_nextn_predict_layers\":2,\"hidden_size\":64,\"moe_intermediate_size\":32,"
                "\"num_attention_heads\":4,\"head_dim\":32,\"qk_rope_head_dim\":8,\"q_lora_rank\":16,"
                "\"o_groups\":2,\"o_lora_rank\":16,\"sliding_window\":32,\"rope_theta\":10000,"
                "\"rms_norm_eps\":1e-6,\"swiglu_limit\":[-1]}}";
            ds41_normalize_dspark_gguf(bad);
            expect_throw([&] { (void) ds41_parse_dspark_config(bad, target); },
                         "rejects wrong-length negative swiglu_limit JSON array");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.tensors["mtp.00.attn_norm.weight"] = bad.tensors.at("mtp.0.attn_norm.weight");
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects leading-zero mtp.00.* tensor");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.tensors["mtp.2.attn_norm.weight"] = bad.tensors.at("mtp.0.attn_norm.weight");
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects mtp.<l>.* with l >= block_count");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            bad.kv["dspark.mask_token_id"].num = 126;
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects conflicting dspark noise/mask_token_id aliases");
        }
        {
            GgufFile bad = make_dspark_arch_mock();
            const size_t kv_before = bad.kv.size();
            bad.tensors["fc.weight"] = bad.tensors.at("mtp.0.main_proj.weight");
            expect_throw([&] { ds41_normalize_dspark_gguf(bad); }, "rejects duplicate tensor collision on normalization");
            check(bad.str("general.architecture") == "deepseek41-dspark" && bad.kv.size() == kv_before &&
                      !bad.has("dflash.block_count"),
                  "failed deepseek41-dspark normalization leaves GgufFile unmutated");
        }

        // (c) deepseek41-dflash-draft layout: prefix-rewritten from make_mock_dspark + 1D/2D F16 conf + bias + scalar clamp.
        auto make_dflash_draft_mock = [&](bool conf_1d) {
            GgufFile g = make_mock_dspark(target, false, true);
            std::map<std::string, GgufValue> kv;
            kv["general.architecture"].str = "deepseek41-dflash-draft";
            for (const auto & [k, v] : g.kv) {
                if (k == "general.architecture" || k == "dflash.block_size" || k == "tokenizer.ggml.mask_token_id" ||
                    k == "dflash.target_layers" || k == "dflash.has_confidence_head" || k == "dflash.sample_from_anchor" ||
                    k == "dflash.hyper_connection.single_pass")
                    continue;
                if (k.compare(0, 7, "dflash.") == 0) kv["deepseek41-dflash-draft." + k.substr(7)] = v;
            }
            kv["deepseek41-dflash-draft.swiglu_clamp_exp"].num = 7.5;  // scalar clamp (shexp omitted -> inherits 7.5)
            kv["deepseek41-dflash-draft.dflash.block_size"].num = 5;
            kv["deepseek41-dflash-draft.dflash.mask_token_id"].num = 127;
            kv["deepseek41-dflash-draft.dflash.target_layer_ids"].arr = {37.0, 38.0, 39.0};
            kv["deepseek41-dflash-draft.dflash.capture_layer_ids"].arr = {36.0, 37.0, 38.0};
            kv["deepseek41-dflash-draft.dflash.dspark.confidence.enabled"].num = 1;
            g.kv = std::move(kv);

            rename_tensor(g, "fc.weight", "dflash.fc.weight");
            rename_tensor(g, "enc.output_norm.weight", "dflash.hidden_norm.weight");
            rename_tensor(g, "markov_w1.weight", "dflash.dspark.markov.w1");
            rename_tensor(g, "markov_w2.weight", "dflash.dspark.markov.w2");
            rename_tensor(g, "conf_proj.weight", "dflash.dspark.confidence.weight");
            g.tensors["dflash.dspark.confidence.weight"].type = GGML_F16;
            g.tensors["dflash.dspark.confidence.weight"].ne =
                conf_1d ? std::vector<uint64_t>{H + R} : std::vector<uint64_t>{H + R, 1u};
            GgufTensor cb;
            cb.type = GGML_F32;
            cb.ne = {1u};
            cb.bytes = 4u;
            g.tensors.emplace("dflash.dspark.confidence.bias", std::move(cb));
            return g;
        };
        for (bool conf_1d : {true, false}) {
            GgufFile gl = make_dflash_draft_mock(conf_1d);
            ds41_normalize_dspark_gguf(gl);
            ds41_normalize_dspark_gguf(gl);  // idempotent
            const Ds41DsparkConfig cl = ds41_parse_dspark_config(gl, target);
            check(cl.n_layer == 2 && cl.block_size == 5 && cl.has_confidence_head &&
                      cl.target_layers == std::vector<int>({37, 38, 39}) &&
                      cl.swiglu_clamp_exp == std::vector<float>({7.5f, 7.5f}) &&
                      cl.swiglu_clamp_shexp == std::vector<float>({7.5f, 7.5f}),
                  "deepseek41-dflash-draft parses scalar clamp (+ shexp inherit), nested KVs, and 1D/2D confidence head");
            ds41_validate_dspark_schema(gl, cl);
        }
        {
            GgufFile g_off = make_dflash_draft_mock(true);
            g_off.kv["deepseek41-dflash-draft.dflash.dspark.confidence.enabled"].num = 0;
            ds41_normalize_dspark_gguf(g_off);
            check(!ds41_parse_dspark_config(g_off, target).has_confidence_head,
                  "deepseek41-dflash-draft confidence.enabled=0 disables head even with tensor present");
        }
        {
            GgufFile bad_alias = make_dflash_draft_mock(true);
            bad_alias.kv["deepseek41-dflash-draft.target_layers"].arr = {36.0, 37.0, 38.0};
            expect_throw([&] { ds41_normalize_dspark_gguf(bad_alias); },
                         "rejects conflicting target_layers aliases in deepseek41-dflash-draft");
        }
        {
            GgufFile bad_col = make_dflash_draft_mock(true);
            const size_t kv_before = bad_col.kv.size();
            bad_col.tensors["fc.weight"] = bad_col.tensors.at("dflash.fc.weight");
            expect_throw([&] { ds41_normalize_dspark_gguf(bad_col); },
                         "rejects duplicate tensor collision in deepseek41-dflash-draft");
            check(bad_col.str("general.architecture") == "deepseek41-dflash-draft" && bad_col.kv.size() == kv_before,
                  "failed deepseek41-dflash-draft normalization leaves GgufFile unmutated");
        }
        {
            GgufFile bad_bias = make_dflash_draft_mock(true);
            bad_bias.tensors["dflash.dspark.confidence.bias"].ne = {2u};
            ds41_normalize_dspark_gguf(bad_bias);
            const Ds41DsparkConfig cl = ds41_parse_dspark_config(bad_bias, target);
            expect_throw([&] { ds41_validate_dspark_schema(bad_bias, cl); },
                         "rejects conf_proj.bias with shape != {1}");
        }
        {
            GgufFile bad_clamp = make_dflash_draft_mock(true);
            bad_clamp.kv["deepseek41-dflash-draft.swiglu_clamp_exp"].num = 0.0;
            ds41_normalize_dspark_gguf(bad_clamp);
            expect_throw([&] { (void) ds41_parse_dspark_config(bad_clamp, target); },
                         "rejects non-positive scalar swiglu_clamp_exp");
        }
        {
            // Known informational dflash.* keys skip silently; unknown future dflash.* keys warn (sanitized) after commit.
            GgufFile g_known = make_dflash_draft_mock(true);
            g_known.kv["deepseek41-dflash-draft.dflash.n_target_layers"].num = 3;
            g_known.kv["deepseek41-dflash-draft.dflash.head_hc_enabled"].num = 1;
            g_known.kv["deepseek41-dflash-draft.dflash.dspark.enabled"].num = 1;
            g_known.kv["deepseek41-dflash-draft.dflash.dspark.markov_rank"].num = double(R);
            g_known.kv["deepseek41-dflash-draft.dflash.dspark.vocab_size"].num = double(target.vocab);
            g_known.kv["deepseek41-dflash-draft.dflash.dspark.confidence_dim"].num = double(H + R);

            GgufFile g_unk = make_dflash_draft_mock(true);
            g_unk.kv["deepseek41-dflash-draft.dflash.future\x1bopt"].num = 42;

            GgufFile g_fail = make_dflash_draft_mock(true);
            g_fail.kv["deepseek41-dflash-draft.dflash.future_option"].num = 7;
            g_fail.tensors["fc.weight"] = g_fail.tensors.at("dflash.fc.weight");
#if !defined(_WIN32)
            struct ScopedFd {
                int fd = -1;
                ~ScopedFd() {
                    if (fd >= 0) close(fd);
                }
            };
            auto retry_dup2 = [](int from, int to) {
                int rc = -1;
                do { rc = dup2(from, to); } while (rc < 0 && errno == EINTR);
                return rc;
            };
            auto capture_stderr = [&](const auto & fn) -> std::string {
                std::fflush(stderr);
                int fds[2];
                if (pipe(fds) != 0) throw std::runtime_error("pipe failed");
                ScopedFd rd{fds[0]}, wr{fds[1]};
                ScopedFd saved{dup(STDERR_FILENO)};
                if (saved.fd < 0) throw std::runtime_error("dup failed");
                if (retry_dup2(wr.fd, STDERR_FILENO) < 0) throw std::runtime_error("dup2 redirect failed");
                close(wr.fd);
                wr.fd = -1;
                std::exception_ptr ep;
                try {
                    fn();
                } catch (...) {
                    ep = std::current_exception();
                }
                std::fflush(stderr);
                const int restored = retry_dup2(saved.fd, STDERR_FILENO);
                close(saved.fd);
                saved.fd = -1;
                if (restored < 0) {
                    if (ep) std::rethrow_exception(ep);
                    throw std::runtime_error("dup2 restore failed");
                }
                std::string out;
                char buf[256];
                for (;;) {
                    const ssize_t r = read(rd.fd, buf, sizeof(buf));
                    if (r > 0) out.append(buf, size_t(r));
                    else if (r == 0) break;
                    else if (errno != EINTR) throw std::runtime_error("read stderr pipe failed");
                }
                if (ep) std::rethrow_exception(ep);
                return out;
            };
            const std::string known_err = capture_stderr([&] { ds41_normalize_dspark_gguf(g_known); });
            check(known_err.empty(), "known informational deepseek41-dflash-draft.dflash.* keys emit no warning");
            const std::string unk_err = capture_stderr([&] { ds41_normalize_dspark_gguf(g_unk); });
            check(unk_err.find("deepseek41-dflash-draft.dflash.future?opt") != std::string::npos &&
                      unk_err.find('\x1b') == std::string::npos,
                  "unknown deepseek41-dflash-draft.dflash.* key warns with control chars sanitized");
            const std::string fail_err = capture_stderr([&] {
                expect_throw([&] { ds41_normalize_dspark_gguf(g_fail); },
                             "unknown key + tensor collision throws during normalization");
            });
            check(fail_err.empty(), "failed normalization emits no spurious unknown-key warning");
#else
            ds41_normalize_dspark_gguf(g_known);
            ds41_normalize_dspark_gguf(g_unk);
            expect_throw([&] { ds41_normalize_dspark_gguf(g_fail); },
                         "unknown key + tensor collision throws during normalization");
#endif
            check(g_known.str("general.architecture") == "dflash" && g_unk.str("general.architecture") == "dflash",
                  "deepseek41-dflash-draft with known/unknown dflash.* keys completes normalization");
        }
        {
            // Verify mtp.<last>.markov_head.{embed,head}.weight aliases (official DS41 FITQ 2.0 MTP naming) and BF16 CPU offload flag.
            GgufFile g_mk = make_mock_dspark(target, /*sliced_oa=*/false, /*with_conf=*/true);
            g_mk.kv["general.architecture"].str = "deepseek41-dspark";
            auto mv = [&](const std::string & from, const std::string & to) {
                auto node = g_mk.tensors.extract(from);
                node.key() = to;
                g_mk.tensors.insert(std::move(node));
            };
            mv("fc.weight", "mtp.0.main_proj.weight");
            mv("enc.output_norm.weight", "mtp.0.main_norm.weight");
            mv("output_norm.weight", "mtp.1.norm.weight");
            mv("markov_w1.weight", "mtp.1.markov_head.embed.weight");
            mv("markov_w2.weight", "mtp.1.markov_head.head.weight");
            mv("conf_proj.weight", "mtp.1.confidence_head.proj.weight");
            for (int l = 0; l < 2; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                g_mk.tensors[p + "ffn_gate_exps.weight"].type = GGML_BF16;
                g_mk.tensors[p + "ffn_up_exps.weight"].type = GGML_BF16;
                g_mk.tensors[p + "ffn_down_exps.weight"].type = GGML_BF16;
            }
            ds41_normalize_dspark_gguf(g_mk);
            const Ds41DsparkConfig cmk = ds41_parse_dspark_config(g_mk, target);
            ds41_validate_dspark_schema(g_mk, cmk);
            const Ds41DsparkSplitInfo sinfo = ds41_dspark_split_info(g_mk);
            check(sinfo.cpu_offload_supported, "BF16 DSpark experts report cpu_offload_supported=true");
            check(sinfo.routed_expert_types == std::vector<uint32_t>{GGML_BF16},
                  "BF16 DSpark experts report GGML_BF16 routed_expert_types");

            // Unaligned hidden/ff_exp (not multiple of 32) must be rejected for BF16/F16 CPU offload.
            for (uint32_t fp_ty : {uint32_t(GGML_BF16), uint32_t(GGML_F16)}) {
                Ds41Config bad_h_cfg = target;
                bad_h_cfg.hidden = 48;  // not % 32
                GgufFile g_bad_h = make_mock_dspark(bad_h_cfg, false, true);
                for (int l = 0; l < 2; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    g_bad_h.tensors[p + "ffn_gate_exps.weight"].type = fp_ty;
                    g_bad_h.tensors[p + "ffn_up_exps.weight"].type = fp_ty;
                    g_bad_h.tensors[p + "ffn_down_exps.weight"].type = fp_ty;
                }
                check(!ds41_dspark_cpu_offload_supported(g_bad_h),
                      "rejects BF16/F16 DSpark CPU offload when hidden % 32 != 0");

                Ds41Config bad_f_cfg = target;
                bad_f_cfg.ff_exp = 48;  // not % 32
                GgufFile g_bad_f = make_mock_dspark(bad_f_cfg, false, true);
                for (int l = 0; l < 2; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    g_bad_f.tensors[p + "ffn_gate_exps.weight"].type = fp_ty;
                    g_bad_f.tensors[p + "ffn_up_exps.weight"].type = fp_ty;
                    g_bad_f.tensors[p + "ffn_down_exps.weight"].type = fp_ty;
                }
                check(!ds41_dspark_cpu_offload_supported(g_bad_f),
                      "rejects BF16/F16 DSpark CPU offload when ff_exp % 32 != 0");
            }
        }
    }

    std::puts("ds41_dspark_schema: ok");
    return 0;
}
