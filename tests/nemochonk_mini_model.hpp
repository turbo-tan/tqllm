#pragma once
// A four-block NemoChonk model (GDP, GDP, attention with experts, GDP) with random BF16 weights; the test adds the experts.
#include "nemochonk_test_util.hpp"

#include <functional>

namespace nemochonk_test {

struct MiniDims {
    // Wide enough that the joined projections (q+k, v+gate, q+k+v) stay within the largest single one: they are joined.
    static constexpr int V = 64, D = 128, S = 3, nh = 4, nkv = 1, hd = 64;
    static constexpr int ih = 2, id = 16, itk = 4;
    static constexpr int gh = 4, gdk = 32, gdv = 32, ginner = gh * gdv, gr = 3, gck = 4;
    static constexpr int ff_dense = 512, n_exp = 6, k_used = 2, moe_block = 2;
};

// add_experts writes <prefix>ffn_up_exps.weight [latent, ff_exp, n_exp] and <prefix>ffn_down_exps.weight [ff_exp, latent, n_exp].
inline GgufWriter mini_nemochonk(int latent, int ff_exp, int context,
                                 const std::function<void(GgufWriter &, Rng &, const std::string & prefix)> & add_experts,
                                 int n_exp = MiniDims::n_exp, int moe_block = MiniDims::moe_block) {
    using namespace tqllm;
    constexpr int V = MiniDims::V, D = MiniDims::D, S = MiniDims::S, nh = MiniDims::nh, nkv = MiniDims::nkv, hd = MiniDims::hd;
    constexpr int ih = MiniDims::ih, id = MiniDims::id, itk = MiniDims::itk;
    constexpr int gh = MiniDims::gh, gdk = MiniDims::gdk, gdv = MiniDims::gdv, ginner = MiniDims::ginner, gr = MiniDims::gr, gck = MiniDims::gck;
    constexpr int ff_dense = MiniDims::ff_dense, k_used = MiniDims::k_used;

    GgufWriter g;
    g.kv_str("general.architecture", "nemochonk");
    g.kv_u32("nemochonk.block_count", 4);
    g.kv_u32("nemochonk.context_length", uint32_t(context));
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
    std::vector<uint32_t> ffe(4, 0);
    ffe.at(size_t(moe_block)) = uint32_t(ff_exp);
    g.kv_u32_arr("nemochonk.expert_feed_forward_length", ffe);
    g.kv_u32("nemochonk.expert_count", uint32_t(n_exp));
    g.kv_u32("nemochonk.expert_used_count", k_used);
    g.kv_u32("nemochonk.expert_shared_count", 1);
    g.kv_u32("nemochonk.moe_latent_size", uint32_t(latent));
    g.kv_f32("nemochonk.expert_weights_scale", 3.16f);
    g.kv_bool("nemochonk.expert_weights_norm", true);
    g.kv_str("nemochonk.router_bias_space", "score");
    g.kv_f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
    g.kv_u32("tokenizer.ggml.eos_token_id", 2);

    Rng rng{0x123456789abcdef0ull};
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
        } else if (b == moe_block) {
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
            add_experts(g, rng, pl);
        }
    }
    return g;
}

// Stack `name` with rate groups: experts[e] is stored as types[group[e]] (types: widest first).
inline void add_rate_groups(GgufWriter & g, const std::string & name, uint64_t cols, uint64_t rows, const std::vector<uint32_t> & types,
                            const std::vector<char> & group, const std::vector<std::vector<char>> & experts) {
    for (size_t p = 0; p < types.size(); ++p) {
        std::vector<char> bytes;
        uint64_t n = 0;
        for (size_t e = 0; e < group.size(); ++e)
            if (size_t(group[e]) == p) { bytes.insert(bytes.end(), experts[e].begin(), experts[e].end()); ++n; }
        g.add_tensor(p ? name + "." + std::to_string(p) : name, types[p], {cols, rows, n}, std::move(bytes));
    }
    g.add_tensor(name + ".group", tqllm::GGML_I8, {uint64_t(group.size())}, group);
}

// Writes synthetic GGML_MXFP4 routed expert stacks for mini_nemochonk().
inline void add_mxfp4_experts(GgufWriter & g, Rng & rng, const std::string & pl,
                              int latent, int ff_exp, int n_exp = MiniDims::n_exp) {
    auto make_raw = [&](int rows, int cols) {
        const int nb = cols / 32;
        std::vector<char> raw(size_t(n_exp) * size_t(rows) * size_t(nb) * 17u);
        for (int e = 0; e < n_exp; ++e) {
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    char * dst = raw.data() + ((size_t(e) * size_t(rows) + size_t(r)) * size_t(nb) + size_t(b)) * 17u;
                    dst[0] = char(uint8_t(123));  // E8M0 scale = 2^-4 = 0.0625
                    for (int j = 0; j < 16; ++j) dst[1 + j] = char(uint8_t(rng.next_u32() & 0xffu));
                }
            }
        }
        return raw;
    };
    g.add_tensor(pl + "ffn_up_exps.weight", tqllm::GGML_MXFP4, {uint64_t(latent), uint64_t(ff_exp), uint64_t(n_exp)},
                 make_raw(ff_exp, latent));
    g.add_tensor(pl + "ffn_down_exps.weight", tqllm::GGML_MXFP4, {uint64_t(ff_exp), uint64_t(latent), uint64_t(n_exp)},
                 make_raw(latent, ff_exp));
}

}  // namespace nemochonk_test
