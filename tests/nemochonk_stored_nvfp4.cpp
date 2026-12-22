// NemoChonk with dense weights stored as GGML_NVFP4G against BF16 weights converted by --dense-quant nvfp4: same tokens and logits.
// Part of test-nemochonk-cuda-parity (CUDA only).
#include "nemochonk_test_util.hpp"

#include "gguf.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cpu_ref.hpp"
#include "nemochonk_plan.hpp"

#include "device_caps.hpp"
#include "device_free_cuda.hpp"
#include "engine.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_cuda_impl.hpp"
#include "tp_comm.hpp"
#include "tqllm/model.hpp"
#include <cuda_runtime.h>

#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace nemochonk_test {

void run_nemochonk_nvfp4g_parity_test(const std::filesystem::path & dir) {
    using namespace tqllm;
    // Compare end-to-end NemoChonkCuda greedy tokens + logits between:
    //   1. BF16 dense weights loaded with --dense-quant nvfp4
    //   2. Pre-stored GGML_NVFP4G (323) dense weights loaded with --dense-quant off
    constexpr int V = 64, D = 128, S = 3, nh = 4, nkv = 1, hd = 32;
    constexpr int ih = 2, id = 16, itk = 4;
    constexpr int gh = 4, gdk = 32, gdv = 32, ginner = gh * gdv, gr = 3, gck = 4;
    constexpr int ff_dense = 128, n_exp = 6, k_used = 2, latent = 128, ff_exp = 128;

    GgufWriter g_bf, g_nv;
    auto init_meta = [&](GgufWriter & g) {
        g.kv_str("general.architecture", "nemochonk");
        g.kv_u32("nemochonk.block_count", 4);
        g.kv_u32("nemochonk.context_length", 128);
        g.kv_u32("nemochonk.embedding_length", D);
        g.kv_u32("nemochonk.vocab_size", V);
        g.kv_u32("nemochonk.attention.head_count", nh);
        g.kv_u32_arr("nemochonk.attention.head_count_kv", {0, 0, nkv, 0});
        g.kv_u32("nemochonk.attention.key_length", hd);
        g.kv_u32("nemochonk.attention.value_length", hd);
        g.kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        g.kv_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
        g.kv_u32("nemochonk.attention.indexer.head_count", ih);
        g.kv_u32("nemochonk.attention.indexer.key_length", id);
        g.kv_u32("nemochonk.attention.indexer.top_k", itk);
        g.kv_u32("nemochonk.ssm.conv_kernel", gck);
        g.kv_u32("nemochonk.ssm.group_count", gh);
        g.kv_u32("nemochonk.ssm.state_size", gdk);
        g.kv_u32("nemochonk.ssm.time_step_rank", gh);
        g.kv_u32("nemochonk.ssm.inner_size", ginner);
        g.kv_u32("nemochonk.hyper_connection.count", S);
        g.kv_u32_arr("nemochonk.feed_forward_length", {ff_dense, 0, 0, 0});
        g.kv_u32_arr("nemochonk.expert_feed_forward_length", {0, 0, ff_exp, 0});
        g.kv_u32("nemochonk.expert_count", n_exp);
        g.kv_u32("nemochonk.expert_used_count", k_used);
        g.kv_u32("nemochonk.expert_shared_count", 1);
        g.kv_u32("nemochonk.moe_latent_size", latent);
        g.kv_f32("nemochonk.expert_weights_scale", 3.16f);
        g.kv_bool("nemochonk.expert_weights_norm", true);
        g.kv_str("nemochonk.router_bias_space", "score");
        g.kv_f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
        g.kv_u32("tokenizer.ggml.eos_token_id", 2);
    };
    init_meta(g_bf);
    init_meta(g_nv);

    Rng rng{0x123456789abcdef0ull};
    auto bf16_grid = [](std::vector<float> v) {
        for (float & x : v) x = bf16_to_f32(f32_to_bf16(x));
        return v;
    };
    auto add_mat = [&](const std::string & name, int rows, int cols, bool store_nvfp4, float scale = 0.15f) {
        const auto raw_bf = to_bf16_bytes(bf16_grid(rng.vec(size_t(rows) * size_t(cols), scale)));
        g_bf.add_tensor(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, raw_bf);
        if (store_nvfp4 && !nemochonk_name_is_dense_quant_sensitive(name) &&
            nemochonk_should_quantize_dense_mat(GGML_BF16, rows, cols, NemoChonkDenseQuant::NvFp4, false) &&
            (cols % 128) == 0) {
            g_nv.add_tensor(name, GGML_NVFP4G, {uint64_t(cols), uint64_t(rows)},
                            to_nvfp4g_bytes_from_bf16(raw_bf, rows, cols));
        } else {
            g_nv.add_tensor(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)}, raw_bf);
        }
    };
    auto add_vec = [&](const std::string & name, int n, float bias = 1.0f, float scale = 0.1f) {
        auto v = rng.vec(size_t(n), scale);
        for (float & x : v) x += bias;
        const auto raw = to_f32_bytes(v);
        g_bf.add_tensor(name, GGML_F32, {uint64_t(n)}, raw);
        g_nv.add_tensor(name, GGML_F32, {uint64_t(n)}, raw);
    };
    auto add_hc = [&](const std::string & pl, const std::string & kind) {
        add_vec(pl + "hc_" + kind + "_read.weight", S, 0.5f, 0.1f);
        if (kind != "moe") {
            add_vec(pl + "hc_" + kind + "_write.weight", S, 1.0f, 0.1f);
            std::vector<float> mat(S * S, 0.0f);
            for (int s = 0; s < S; ++s) mat[size_t(s * S + s)] = 0.95f;
            const auto raw = to_f32_bytes(mat);
            g_bf.add_tensor(pl + "hc_" + kind + "_mix.weight", GGML_F32, {S, S}, raw);
            g_nv.add_tensor(pl + "hc_" + kind + "_mix.weight", GGML_F32, {S, S}, raw);
        }
    };

    add_mat("token_embd.weight", V, D, false, 0.3f);
    add_mat("output.weight", V, D, true, 0.2f);
    add_vec("output_norm.weight", D, 1.0f, 0.05f);
    add_vec("hc_head_read.weight", S, 0.5f, 0.1f);

    const bool is_gdp_blk[4] = {true, true, false, true};
    for (int b = 0; b < 4; ++b) {
        const std::string pl = "blk." + std::to_string(b) + ".";
        add_vec(pl + "attn_norm.weight", D, 1.0f, 0.05f);
        add_hc(pl, "attn");
        if (is_gdp_blk[b]) {
            add_mat(pl + "attn_q.weight", gh * gdk, D, true);
            add_mat(pl + "attn_k.weight", gh * gr * gdk, D, true);
            add_mat(pl + "attn_v.weight", gh * gr * gdv, D, true);
            add_mat(pl + "attn_output.weight", D, ginner, true);
            add_mat(pl + "attn_gate.weight", ginner, D, true);
            add_mat(pl + "ssm_alpha.weight", gh, D, false);
            add_mat(pl + "ssm_beta.weight", gh * gr, D, false);
            auto ssm_a = rng.vec(gh, 0.3f);
            for (float & x : ssm_a) x = -std::exp(x);
            g_bf.add_tensor(pl + "ssm_a.weight", GGML_F32, {gh}, to_f32_bytes(ssm_a));
            g_nv.add_tensor(pl + "ssm_a.weight", GGML_F32, {gh}, to_f32_bytes(ssm_a));
            add_vec(pl + "ssm_dt.bias", gh, 0.0f, 0.2f);
            add_vec(pl + "ssm_norm.weight", ginner, 1.0f, 0.05f);
            const int ch = gh * (gdk + gr * (gdk + gdv));
            const auto conv_raw = to_f32_bytes(rng.vec(size_t(ch * gck), 0.2f));
            g_bf.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(gck), uint64_t(ch)}, conv_raw);
            g_nv.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(gck), uint64_t(ch)}, conv_raw);
        } else {
            add_mat(pl + "attn_q.weight", nh * hd, D, true);
            add_mat(pl + "attn_k.weight", hd, D, true);
            add_mat(pl + "attn_v.weight", hd, D, true);
            add_mat(pl + "attn_output.weight", D, nh * hd, true);
            add_vec(pl + "indexer.q_norm.weight", D, 1.0f, 0.05f);
            add_vec(pl + "indexer.q_norm.bias", D, 0.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.weight", id, 1.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.bias", id, 0.0f, 0.05f);
            add_mat(pl + "indexer.attn_q_b.weight", ih * id, D, true);
            add_mat(pl + "indexer.attn_k.weight", id, D, false);
            add_mat(pl + "indexer.proj.weight", ih, D, false);
        }
        if (b == 0) {
            add_vec(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl, "ffn");
            add_mat(pl + "ffn_up.weight", ff_dense, D, true);
            add_mat(pl + "ffn_down.weight", D, ff_dense, true);
        } else if (b == 2) {
            add_vec(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl, "ffn");
            add_hc(pl, "moe");
            add_vec(pl + "ffn_pre_exp_norm.weight", D, 1.0f, 0.05f);
            add_mat(pl + "ffn_gate_inp.weight", n_exp, D, false);
            add_vec(pl + "exp_probs_b.bias", n_exp, 0.0f, 0.05f);
            add_mat(pl + "ffn_latent_down.weight", latent, D, true);
            add_mat(pl + "ffn_latent_up.weight", D, latent, true);
            add_vec(pl + "ffn_routed_norm.weight", latent, 1.0f, 0.05f);
            add_mat(pl + "ffn_up_shexp.weight", ff_exp, D, true);
            add_mat(pl + "ffn_down_shexp.weight", D, ff_exp, true);
            std::vector<char> up_all, dn_all;
            for (int e = 0; e < n_exp; ++e) {
                const auto q1 = quantize_mxfp4_both(rng.vec(size_t(ff_exp * latent), 0.2f), ff_exp, latent);
                const auto q2 = quantize_mxfp4_both(rng.vec(size_t(latent * ff_exp), 0.2f), latent, ff_exp);
                up_all.insert(up_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
                dn_all.insert(dn_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());
            }
            g_bf.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {latent, ff_exp, n_exp}, up_all);
            g_bf.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {ff_exp, latent, n_exp}, dn_all);
            g_nv.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {latent, ff_exp, n_exp}, up_all);
            g_nv.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {ff_exp, latent, n_exp}, dn_all);
        }
    }

    const auto p_bf = dir / "nemochonk_bf16_nvfp4_ref.gguf";
    const auto p_nv = dir / "nemochonk_stored_nvfp4g.gguf";
    g_bf.write(p_bf);
    g_nv.write(p_nv);

    EngineOptions opt_bf;
    opt_bf.fit = false;
    opt_bf.fit_target_mb = 64;
    opt_bf.dense_quant = "nvfp4";
    EngineOptions opt_nv = opt_bf;
    opt_nv.dense_quant = "off";

    const std::vector<uint32_t> prompt = {1, 5, 11, 23, 7, 19, 3, 29, 13, 31};
    auto run_model = [&](const std::filesystem::path & path, const EngineOptions & opt,
                         std::vector<float> & out_logits) -> std::vector<uint32_t> {
        Model m(path.string(), "", 64, 1, opt);
        m.set_ignore_eos(true);
        const auto toks = m.generate_spec(prompt, 12, -1, nullptr);
        out_logits.resize(V);
        const GgufFile gf = gguf_open(path.string());
        const NemoChonkConfig cf = nemochonk_parse_config(gf);
        const NemoChonkDenseQuant dq = opt.dense_quant == "nvfp4" ? NemoChonkDenseQuant::NvFp4 : NemoChonkDenseQuant::Off;
        auto eng = make_nemochonk_engine(gf, cf, 64, {0, uint32_t(cf.n_layer)}, {}, size_t(8) << 20,
                                         size_t(64) << 20, nullptr, 0, false, true, -1, 0, dq);
        CHECK(eng->prefill_state(prompt, 0));
        (void)eng->step(toks[0], uint32_t(prompt.size()), true, nullptr);
        CHECK(cudaMemcpy(out_logits.data(), eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        return toks;
    };

    std::vector<float> logits_bf, logits_nv;
    const auto toks_bf = run_model(p_bf, opt_bf, logits_bf);
    const auto toks_nv = run_model(p_nv, opt_nv, logits_nv);
    const double ldiff = max_abs_diff(logits_bf, logits_nv);
    std::fprintf(stderr, "nemochonk-stored-nvfp4g-parity: greedy=%s logits_max_abs=%.7f\n",
                 toks_bf == toks_nv ? "EXACT" : "DIFF", ldiff);
    CHECK(toks_bf == toks_nv);
    CHECK(ldiff == 0.0);
}

}  // namespace nemochonk_test
