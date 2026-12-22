// NemoChonk with dense weights stored as GGML_NVFP4G against BF16 weights converted by --dense-quant nvfp4: same tokens and logits.
// Part of test-nemochonk-cuda-parity (CUDA only).
#include "nemochonk_test_util.hpp"

#include "nemochonk_cuda_impl.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace nemochonk_test {

namespace {
// The BF16 matrices of g that --dense-quant nvfp4 converts at load, stored as GGML_NVFP4G instead; returns how many.
int store_dense_as_nvfp4g(GgufWriter & g) {
    using namespace tqllm;
    std::vector<void *> device;
    int stored = 0;
    for (auto & t : g.tensors) {
        if (t.type != GGML_BF16 || t.name == "token_embd.weight" || nemochonk_name_is_dense_quant_sensitive(t.name)) continue;
        const int cols = int(t.ne[0]), rows = int(t.ne[1]);
        if (cols % 128 || !nemochonk_should_quantize_dense_mat(GGML_BF16, rows, cols, NemoChonkDenseQuant::NvFp4, false)) continue;
        const Mat m = load_dense_requant(t.bytes.data(), GGML_BF16, rows, cols, /*dst_fmt=*/2, [&](size_t bytes) {
            void * p = nullptr;
            CHECK(cudaMalloc(&p, bytes) == cudaSuccess);
            device.push_back(p);
            return p;
        }, nullptr);
        std::vector<uint8_t> w(size_t(rows) * size_t(cols) / 2), aux(size_t(rows) * (size_t(cols) / 16 + 4));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaMemcpy(w.data(), m.p, w.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(aux.data(), m.aux, aux.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        t.bytes = nvfp4g_blocks(w, aux, rows, cols);
        t.type = GGML_NVFP4G;
        ++stored;
    }
    for (void * p : device) cudaFree(p);
    return stored;
}
}  // namespace

void run_nemochonk_nvfp4g_parity_test(const std::filesystem::path & dir) {
    using namespace tqllm;
    // Wide enough that the joined projections (q+k, v+gate, q+k+v) stay within the largest single one: they are joined.
    constexpr int V = 64, D = 128, S = 3, nh = 4, nkv = 1, hd = 64;
    constexpr int ih = 2, id = 16, itk = 4;
    constexpr int gh = 4, gdk = 32, gdv = 32, ginner = gh * gdv, gr = 3, gck = 4;
    constexpr int ff_dense = 512, n_exp = 6, k_used = 2, latent = 128, ff_exp = 128;

    GgufWriter g;
    g.kv_str("general.architecture", "nemochonk");
    g.kv_u32("nemochonk.block_count", 4);
    g.kv_u32("nemochonk.context_length", 256);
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

    Rng rng{0x123456789abcdef0ull};
    auto bf16_grid = [](std::vector<float> v) {
        for (float & x : v) x = bf16_to_f32(f32_to_bf16(x));
        return v;
    };
    auto add_mat = [&](const std::string & name, int rows, int cols, float scale = 0.15f) {
        g.add_tensor(name, GGML_BF16, {uint64_t(cols), uint64_t(rows)},
                     to_bf16_bytes(rng.vec(size_t(rows) * size_t(cols), scale)));
    };
    auto add_vec = [&](const std::string & name, int n, float bias = 1.0f, float scale = 0.1f) {
        auto v = rng.vec(size_t(n), scale);
        for (float & x : v) x += bias;
        g.add_tensor(name, GGML_F32, {uint64_t(n)}, to_f32_bytes(v));
    };
    auto add_hc = [&](const std::string & pl, const std::string & kind) {
        add_vec(pl + "hc_" + kind + "_read.weight", S, 0.5f, 0.1f);
        if (kind != "moe") {
            add_vec(pl + "hc_" + kind + "_write.weight", S, 1.0f, 0.1f);
            std::vector<float> mat(S * S, 0.0f);
            for (int s = 0; s < S; ++s) mat[size_t(s * S + s)] = 0.95f;
            g.add_tensor(pl + "hc_" + kind + "_mix.weight", GGML_F32, {S, S}, to_f32_bytes(mat));
        }
    };

    add_mat("token_embd.weight", V, D, 0.3f);
    add_mat("output.weight", V, D, 0.2f);
    add_vec("output_norm.weight", D, 1.0f, 0.05f);
    add_vec("hc_head_read.weight", S, 0.5f, 0.1f);

    const bool is_gdp_blk[4] = {true, true, false, true};
    for (int b = 0; b < 4; ++b) {
        const std::string pl = "blk." + std::to_string(b) + ".";
        add_vec(pl + "attn_norm.weight", D, 1.0f, 0.05f);
        add_hc(pl, "attn");
        if (is_gdp_blk[b]) {
            add_mat(pl + "attn_q.weight", gh * gdk, D);
            add_mat(pl + "attn_k.weight", gh * gr * gdk, D);
            add_mat(pl + "attn_v.weight", gh * gr * gdv, D);
            add_mat(pl + "attn_output.weight", D, ginner);
            add_mat(pl + "attn_gate.weight", ginner, D);
            add_mat(pl + "ssm_alpha.weight", gh, D);
            add_mat(pl + "ssm_beta.weight", gh * gr, D);
            auto ssm_a = rng.vec(gh, 0.3f);
            for (float & x : ssm_a) x = -std::exp(x);
            g.add_tensor(pl + "ssm_a.weight", GGML_F32, {gh}, to_f32_bytes(ssm_a));
            add_vec(pl + "ssm_dt.bias", gh, 0.0f, 0.2f);
            add_vec(pl + "ssm_norm.weight", ginner, 1.0f, 0.05f);
            const int ch = gh * (gdk + gr * (gdk + gdv));
            const auto conv_raw = to_f32_bytes(rng.vec(size_t(ch * gck), 0.2f));
            g.add_tensor(pl + "ssm_conv1d.weight", GGML_F32, {uint64_t(gck), uint64_t(ch)}, conv_raw);
        } else {
            add_mat(pl + "attn_q.weight", nh * hd, D);
            add_mat(pl + "attn_k.weight", hd, D);
            add_mat(pl + "attn_v.weight", hd, D);
            add_mat(pl + "attn_output.weight", D, nh * hd);
            add_vec(pl + "indexer.q_norm.weight", D, 1.0f, 0.05f);
            add_vec(pl + "indexer.q_norm.bias", D, 0.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.weight", id, 1.0f, 0.05f);
            add_vec(pl + "indexer.k_norm.bias", id, 0.0f, 0.05f);
            add_mat(pl + "indexer.attn_q_b.weight", ih * id, D);
            add_mat(pl + "indexer.attn_k.weight", id, D);
            add_mat(pl + "indexer.proj.weight", ih, D);
        }
        if (b == 0) {
            add_vec(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl, "ffn");
            add_mat(pl + "ffn_up.weight", ff_dense, D);
            add_mat(pl + "ffn_down.weight", D, ff_dense);
        } else if (b == 2) {
            add_vec(pl + "ffn_norm.weight", D, 1.0f, 0.05f);
            add_hc(pl, "ffn");
            add_hc(pl, "moe");
            add_vec(pl + "ffn_pre_exp_norm.weight", D, 1.0f, 0.05f);
            add_mat(pl + "ffn_gate_inp.weight", n_exp, D);
            add_vec(pl + "exp_probs_b.bias", n_exp, 0.0f, 0.05f);
            add_mat(pl + "ffn_latent_down.weight", latent, D);
            add_mat(pl + "ffn_latent_up.weight", D, latent);
            add_vec(pl + "ffn_routed_norm.weight", latent, 1.0f, 0.05f);
            add_mat(pl + "ffn_up_shexp.weight", ff_exp, D);
            add_mat(pl + "ffn_down_shexp.weight", D, ff_exp);
            std::vector<char> up_all, dn_all;
            for (int e = 0; e < n_exp; ++e) {
                const auto q1 = quantize_mxfp4_both(rng.vec(size_t(ff_exp * latent), 0.2f), ff_exp, latent);
                const auto q2 = quantize_mxfp4_both(rng.vec(size_t(latent * ff_exp), 0.2f), latent, ff_exp);
                up_all.insert(up_all.end(), q1.ggml_bytes.begin(), q1.ggml_bytes.end());
                dn_all.insert(dn_all.end(), q2.ggml_bytes.begin(), q2.ggml_bytes.end());
            }
            g.add_tensor(pl + "ffn_up_exps.weight", GGML_MXFP4, {latent, ff_exp, n_exp}, up_all);
            g.add_tensor(pl + "ffn_down_exps.weight", GGML_MXFP4, {ff_exp, latent, n_exp}, dn_all);
        }
    }

    const auto p_bf = dir / "nemochonk_bf16_nvfp4_ref.gguf", p_nv = dir / "nemochonk_stored_nvfp4g.gguf";
    g.write(p_bf);
    const int stored = store_dense_as_nvfp4g(g);
    CHECK(stored >= 20);
    g.write(p_nv);

    // a prompt long enough for the matrix-matrix kernels, then greedy steps; the logits of every step
    std::vector<uint32_t> prompt(150);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(3 + (i * 7 + i / 9) % size_t(V - 3));
    auto run = [&](const std::filesystem::path & path, NemoChonkDenseQuant dq) {
        const GgufFile gf = gguf_open(path.string());
        const NemoChonkConfig cf = nemochonk_parse_config(gf);
        auto eng = make_nemochonk_engine(gf, cf, 256, {0, uint32_t(cf.n_layer)}, {}, size_t(8) << 20, size_t(64) << 20,
                                         nullptr, 0, false, true, -1, 0, dq);
        for (const auto & w : static_cast<NemoChonkCuda &>(*eng).local) {
            if (w.is_gdp) { CHECK(w.gdp_qk_fused.type == 1018u && w.gdp_vg_fused.type == 1018u); }
            else { CHECK(w.dsa_qkv_fused.type == 1018u); }
        }
        std::vector<float> logits;
        CHECK(eng->prefill_state({prompt.begin(), prompt.end() - 1}, 0));
        uint32_t tok = prompt.back(), pos = uint32_t(prompt.size()) - 1;
        for (int i = 0; i < 12; ++i) {
            tok = eng->step(tok, pos++, true, nullptr);
            eng->synchronize();
            logits.resize(logits.size() + V);
            CHECK(cudaMemcpy(logits.data() + logits.size() - V, eng->logits(), V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        return logits;
    };
    const auto at_load = run(p_bf, NemoChonkDenseQuant::NvFp4), from_file = run(p_nv, NemoChonkDenseQuant::Off);
    std::fprintf(stderr, "nemochonk: %d matrices stored as NVFP4: logits of 12 steps %s\n", stored, at_load == from_file ? "EQUAL" : "DIFFER");
    CHECK(at_load == from_file);
}

}  // namespace nemochonk_test
