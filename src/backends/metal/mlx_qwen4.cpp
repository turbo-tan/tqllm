#include "qwen4.hpp"
#include "qwen4_ops.hpp"
#include "qwen4_moe_kernels.hpp"
#include "qwen4exp.hpp"
#include "attention_decode.hpp"
#include "attention_exact.hpp"
#include "attention_qsa.hpp"
#include "attention_rows.hpp"
#include "debug.hpp"
#include "dequant.hpp"
#include "gdn.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "kquant.hpp"
#include "kv_capacity.hpp"
#include "mlx_floatx.hpp"
#include "nax_affine.hpp"
#include "safetensors.hpp"
#include "shape_constants.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace tqllm::mlx_backend {
namespace mx = mlx::core;

namespace {

mx::array bf(const mx::array& x) {
    return mx::astype(mx::astype(x, mx::bfloat16), mx::float32);
}

mx::array silu(const mx::array& x) {
    return mx::multiply(x, mx::sigmoid(x));
}

mx::array tail_slice(const mx::array& x, int axis, int begin, int end) {
    mx::Shape start(x.ndim(), 0), stop = x.shape();
    start[axis] = begin;
    stop[axis] = end;
    return mx::slice(x, start, stop);
}

struct LayerWeights {
    bool full_attn = false;
    mx::array hc_attn_norm, hc_ffn_norm;
    Qwen4Matrix hc_attn_down, hc_attn_up, hc_attn_inject;
    Qwen4Matrix hc_ffn_down, hc_ffn_up, hc_ffn_inject;
    std::optional<Qwen4Matrix> hc_attn_di, hc_ffn_di;

    // QSA full attention
    std::optional<Qwen4Matrix> attn_q, attn_k, attn_v, attn_o, attn_qkv_packed;
    std::optional<mx::array> attn_q_norm, attn_k_norm;
    std::optional<QsaLayer> qsa;

    // GDN linear attention
    std::optional<Qwen4Matrix> gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out, gdn_qkvz_packed, gdn_ab_packed;
    std::optional<mx::array> gdn_conv1d, gdn_a_neg, gdn_dt_bias, gdn_norm, gdn_ab_fp32;

    // MoE + shared expert
    Qwen4Matrix router;
    Qwen4Matrix shared_gate_inp, shared_gate, shared_up, shared_down;
    std::optional<Qwen4Matrix> router_sh_packed, shared_gu_packed;
    Qwen4ExpertBank exps_gate, exps_up, exps_down;
};

struct PleWeights {
    int layer = -1;
    int kernel = 4;
    int dim = 2048;
    PleHashConfig hash;
    std::optional<Qwen4Matrix> table_mlx;
    std::optional<HostRowTable> table_gguf;
    std::optional<HostMlxRowTable> table_host;
    Qwen4Matrix key_proj, value_proj;
    mx::array norm_key, norm_query, norm_conv, conv1d;
    PleWeights(Qwen4Matrix kp, Qwen4Matrix vp, mx::array nk, mx::array nq, mx::array nc, mx::array cv)
        : key_proj(std::move(kp)), value_proj(std::move(vp)),
          norm_key(std::move(nk)), norm_query(std::move(nq)), norm_conv(std::move(nc)), conv1d(std::move(cv)) {}
};

struct Cache {
    std::optional<mx::array> conv, state, ple_conv;
    int kv_len = 0;
    int qsa_blocks = 0;
};

struct PrefixTape {
    std::optional<mx::array> conv_inputs, conv_prev, conv_rows, states, keys, decay, deltas;
    std::optional<mx::array> ple_prev, ple_rows;
};

mx::array dequant_q4matrix_f16(const Qwen4Matrix& m) {
    if (m.gguf) {
        if (const auto* a = std::get_if<mx::array>(&*m.gguf)) return mx::astype(*a, mx::float16);
        if (const auto* kq = std::get_if<KQuantWeights>(&*m.gguf)) return mx::astype(kquant_dequant(*kq), mx::float16);
        if (const auto* q8 = std::get_if<Q8Weights>(&*m.gguf)) {
            const int cols = q8->blocks.shape(1) * 32;
            return mx::astype(mx::transpose(q8_matmul(*q8, mx::eye(cols, mx::float16))), mx::float16);
        }
        if (const auto* q6 = std::get_if<Q6Weights>(&*m.gguf)) {
            const int cols = q6->blocks.shape(1) * 256;
            return mx::astype(mx::transpose(q6_matmul(*q6, mx::eye(cols, mx::float16))), mx::float16);
        }
        throw std::runtime_error("qwen4 MLX: unsupported GGUF QSA indexer projection type");
    }
    if (m.bits == 0) return mx::astype(m.weight, mx::float16);
    return mx::astype(mx::dequantize(m.weight, *m.scales, m.biases, m.group, m.bits, m.mode), mx::float16);
}

void pack_layer_matrices(LayerWeights& l) {
    auto gguf_nax = [](Qwen4Matrix& m) {
        if (m.gguf) qwen4_maybe_nax(m);
    };
    l.hc_attn_di = qwen4_pack_matrices({&l.hc_attn_down, &l.hc_attn_inject});
    l.hc_ffn_di = qwen4_pack_matrices({&l.hc_ffn_down, &l.hc_ffn_inject});
    gguf_nax(l.hc_attn_down);
    gguf_nax(l.hc_ffn_down);
    gguf_nax(l.hc_attn_up);
    gguf_nax(l.hc_ffn_up);
    l.router_sh_packed = qwen4_pack_matrices({&l.router, &l.shared_gate_inp});
    if (!l.router_sh_packed) gguf_nax(l.router);
    l.shared_gu_packed = qwen4_pack_matrices({&l.shared_gate, &l.shared_up});
    if (l.shared_gu_packed) gguf_nax(*l.shared_gu_packed);
    gguf_nax(l.shared_gate);
    gguf_nax(l.shared_up);
    gguf_nax(l.shared_down);
    if (l.full_attn) {
        l.attn_qkv_packed = qwen4_pack_matrices({&*l.attn_q, &*l.attn_k, &*l.attn_v});
        if (l.attn_qkv_packed && l.attn_qkv_packed->gguf && qwen4_maybe_nax(*l.attn_qkv_packed)) {
            l.attn_q.reset();
            l.attn_k.reset();
            l.attn_v.reset();
        } else if (!l.attn_qkv_packed) {
            if (l.attn_q) gguf_nax(*l.attn_q);
            if (l.attn_k) gguf_nax(*l.attn_k);
            if (l.attn_v) gguf_nax(*l.attn_v);
        }
        if (l.attn_o) gguf_nax(*l.attn_o);
    } else {
        l.gdn_qkvz_packed = qwen4_pack_matrices({&*l.gdn_qkv, &*l.gdn_z});
        if (l.gdn_qkvz_packed && l.gdn_qkvz_packed->gguf && qwen4_maybe_nax(*l.gdn_qkvz_packed)) {
            l.gdn_qkv.reset();
            l.gdn_z.reset();
        } else if (!l.gdn_qkvz_packed) {
            if (l.gdn_qkv) gguf_nax(*l.gdn_qkv);
            if (l.gdn_z) gguf_nax(*l.gdn_z);
        }
        l.gdn_ab_packed = qwen4_pack_matrices({&*l.gdn_a, &*l.gdn_b});
        if (l.gdn_a && l.gdn_b) {
            auto fa = mx::astype(dequant_q4matrix_f16(*l.gdn_a), mx::float32);
            auto fb = mx::astype(dequant_q4matrix_f16(*l.gdn_b), mx::float32);
            if (fa.shape(1) % 128 == 0) l.gdn_ab_fp32 = mx::contiguous(mx::concatenate({fa, fb}, 0));
        }
        if (l.gdn_out) gguf_nax(*l.gdn_out);
    }
}

}  // namespace

struct Qwen4::Impl {
    int context = 0, pos = 0, layers = 0, hidden = 0, heads = 0, kvheads = 0, hd = 0, rot = 0;
    int kh = 0, vh = 0, dk = 0, dv = 0, conv = 0, vocab = 0;
    int experts = 0, topk = 0, expert_ff = 0, shared_ff = 0, hc = 0, hc_low = 0;
    uint32_t eos_id = 248044;
    float eps = 1e-6f, theta = 1e7f;
    int qsa_min = kQsaFrom;
    int kv_reserve = 0;
    bool exact = false;
    KvTier kv_tier = KvTier::Bf16;
    uint64_t epoch = 0, revision = 0;
    bool profiling = false, stage_profiling = false, capture_prefix = false;
    std::map<std::string, double> stages;
    std::pair<double, double> times = {0.0, 0.0};

    std::optional<Qwen4Matrix> embed_mlx;
    std::optional<HostRowTable> embed_gguf;
    Qwen4Matrix lm_head, out_hc_down, out_hc_up;
    mx::array out_hc_norm;
    struct MtpWeights {
        Qwen4Matrix eh_proj, hc_head_down, hc_head_up;
        mx::array enorm, hnorm, hc_head_norm;
    };
    std::optional<MtpWeights> mtp;
    std::optional<Qwen4Matrix> draft_lm_head;
    std::optional<mx::array> draft_vocab_ids;
    std::optional<mx::array> last_hidden, mtp_h;
    std::vector<LayerWeights> lw;
    std::optional<PleWeights> ple;
    std::unique_ptr<PleTokenHistory> ple_hist;

    std::vector<Cache> caches;
    std::vector<PrefixTape> tapes;
    std::vector<std::optional<mx::array>> kv_keys, kv_values, kv_kscale, kv_vscale, kv_index, kv_blocks;
    std::vector<int> qsa_keyed;

    struct TreeRows {
        mx::array parents, depth, visible;
        std::vector<int32_t> host_parents;
    };
    std::optional<TreeRows> tree;
    std::optional<mx::array> device_ids;

    explicit Impl(const std::string& path, int ctx)
        : context(ctx),
          lm_head{mx::array(0.0f)}, out_hc_down{mx::array(0.0f)}, out_hc_up{mx::array(0.0f)},
          out_hc_norm(mx::array(0.0f)) {
        if (ctx <= 0) throw std::invalid_argument("qwen4 MLX: context must be positive");
        const std::filesystem::path p(path);
        if (!std::filesystem::is_directory(p) && p.extension() == ".gguf") {
            load_gguf(path);
        } else {
            load_hf(path);
        }
        resize_layer_state();
        auto gguf_nax = [](Qwen4Matrix& m) {
            if (m.gguf) qwen4_maybe_nax(m);
        };
        gguf_nax(lm_head);
        gguf_nax(out_hc_down);
        gguf_nax(out_hc_up);
        if (ple) {
            gguf_nax(ple->key_proj);
            gguf_nax(ple->value_proj);
        }
        if (mtp) {
            gguf_nax(mtp->eh_proj);
            gguf_nax(mtp->hc_head_down);
            gguf_nax(mtp->hc_head_up);
        }
        for (size_t i = 0; i < lw.size(); ++i) {
            pack_layer_matrices(lw[i]);
            if ((i & 3) == 3) mx::clear_cache();
        }
        eval_model_arrays();
        if (hd == 256) warm_exact_attention_kernels(heads, kvheads);
        if (!lw.empty()) warm_qwen4_moe_prefill(lw[0].exps_gate, lw[0].exps_up, lw[0].exps_down, hidden, topk, experts);
        std::fprintf(stderr, "qwen4 MLX: loaded %d layers (hidden %d, %d experts top-%d, PLE=%s, NAX=%s, MTP=%s)\n",
                     layers, hidden, experts, topk, ple ? "on" : "off", m5_matrix_unit() ? "on" : "off",
                     mtp ? "on" : "off");
    }

    void resize_layer_state() {
        caches.resize(lw.size());
        tapes.resize(lw.size());
        kv_keys.resize(lw.size());
        kv_values.resize(lw.size());
        kv_kscale.resize(lw.size());
        kv_vscale.resize(lw.size());
        kv_index.resize(lw.size());
        kv_blocks.resize(lw.size());
        qsa_keyed.resize(lw.size(), 0);
    }

    static Qwen4ExpertBank st_bank(const std::map<std::string, SafeTensor>& index, const Json* qroot, const std::string& module) {
        auto m = st_mat(index, qroot, module);
        const int o = m.weight.shape(1);
        const int k = m.weight.shape(2) * 32 / std::max(1, m.bits);
        return Qwen4ExpertBank{std::move(m.weight), std::move(m.scales), std::move(m.biases),
                               m.group, m.bits, std::move(m.mode), 0, 0, 0, o, k};
    }

    static Qwen4ExpertBank quantize_mxfp4_bank(const mx::array& w) {
        auto q = mx::quantize(w.dtype() == mx::bfloat16 ? w : mx::astype(w, mx::bfloat16), 32, 4, "mxfp4");
        mx::eval(q);
        return Qwen4ExpertBank{std::move(q[0]), std::move(q[1]), std::nullopt, 32, 4, "mxfp4",
                               0, 0, 0, w.shape(1), w.shape(2)};
    }

    LayerWeights load_st_layer(const std::map<std::string, SafeTensor>& index, const Json* qroot, const std::string& s,
                               bool is_full, const mx::array& tiled_order, int gdn_w) const {
        const bool switch_exps = index.count(s + "mlp.switch_mlp.gate_proj.weight") != 0;
        std::optional<Qwen4ExpertBank> eg, eu, ed;
        if (switch_exps) {
            eg = st_bank(index, qroot, s + "mlp.switch_mlp.gate_proj");
            eu = st_bank(index, qroot, s + "mlp.switch_mlp.up_proj");
            ed = st_bank(index, qroot, s + "mlp.switch_mlp.down_proj");
        } else {
            const std::string guk = index.count(s + "mlp.experts.gate_up_proj") ? (s + "mlp.experts.gate_up_proj")
                                                                                 : (s + "mlp.experts.gate_up_proj.weight");
            const std::string dnk = index.count(s + "mlp.experts.down_proj") ? (s + "mlp.experts.down_proj")
                                                                              : (s + "mlp.experts.down_proj.weight");
            auto gu = st_read(index, guk);
            const int e = gu.shape(0), ff = gu.shape(1) / 2, k = gu.shape(2);
            eg = quantize_mxfp4_bank(mx::slice(gu, {0, 0, 0}, {e, ff, k}));
            eu = quantize_mxfp4_bank(mx::slice(gu, {0, ff, 0}, {e, 2 * ff, k}));
            ed = quantize_mxfp4_bank(st_read(index, dnk));
        }
        LayerWeights layer{
            is_full,
            mx::reshape(st_norm(index, s + "attn_hyper_connection.hc_norm.weight"), {hc, hidden}),
            mx::reshape(st_norm(index, s + "mlp_hyper_connection.hc_norm.weight"), {hc, hidden}),
            st_mat(index, qroot, s + "attn_hyper_connection.input_mix_weight_down"),
            st_mat(index, qroot, s + "attn_hyper_connection.input_mix_weight_up"),
            st_mat(index, qroot, s + "attn_hyper_connection.block_inject_weight"),
            st_mat(index, qroot, s + "mlp_hyper_connection.input_mix_weight_down"),
            st_mat(index, qroot, s + "mlp_hyper_connection.input_mix_weight_up"),
            st_mat(index, qroot, s + "mlp_hyper_connection.block_inject_weight"),
            std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            st_mat(index, qroot, s + "mlp.gate"),
            st_mat(index, qroot, s + "mlp.shared_expert_gate"),
            st_mat(index, qroot, s + "mlp.shared_expert.gate_proj"),
            st_mat(index, qroot, s + "mlp.shared_expert.up_proj"),
            st_mat(index, qroot, s + "mlp.shared_expert.down_proj"),
            std::nullopt, std::nullopt,
            std::move(*eg), std::move(*eu), std::move(*ed),
        };
        if (is_full) {
            layer.attn_q = st_mat(index, qroot, s + "self_attn.q_proj");
            layer.attn_k = st_mat(index, qroot, s + "self_attn.k_proj");
            layer.attn_v = st_mat(index, qroot, s + "self_attn.v_proj");
            layer.attn_o = st_mat(index, qroot, s + "self_attn.o_proj");
            layer.attn_q_norm = st_norm(index, s + "self_attn.q_norm.weight");
            layer.attn_k_norm = st_norm(index, s + "self_attn.k_norm.weight");
            if (index.count(s + "self_attn.indexer.index_qk_proj.weight")) {
                auto w16 = dequant_q4matrix_f16(st_mat(index, qroot, s + "self_attn.indexer.index_qk_proj"));
                auto qn = st_norm(index, s + "self_attn.indexer.q_layernorm.weight");
                auto kn = st_norm(index, s + "self_attn.indexer.k_layernorm.weight");
                mx::eval(w16, qn, kn);
                layer.qsa = QsaLayer{std::move(w16), std::move(qn), kn, kn};
            }
        } else {
            const std::string la = s + "linear_attn.";
            layer.gdn_qkv = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_qkv"), kh, vh, dk, 2 * kh * dk);
            layer.gdn_z = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_z"), kh, vh, dv, 0);
            layer.gdn_a = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_a"), kh, vh, 1, 0);
            layer.gdn_b = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_b"), kh, vh, 1, 0);
            layer.gdn_out = qwen4_permute_matrix_cols(st_mat(index, qroot, la + "out_proj"), kh, vh, dv);
            layer.gdn_conv1d = qwen4_permute_rows(st_conv(index, la + "conv1d.weight", gdn_w, conv), kh, vh, dk, 2 * kh * dk);
            layer.gdn_a_neg = mx::negative(mx::exp(mx::take(st_vec(index, la + "A_log"), tiled_order, 0)));
            layer.gdn_dt_bias = mx::take(st_vec(index, la + "dt_bias"), tiled_order, 0);
            layer.gdn_norm = st_vec(index, la + "norm.weight");
            mx::eval(layer.gdn_qkv->weight, layer.gdn_z->weight, layer.gdn_out->weight,
                   *layer.gdn_conv1d, *layer.gdn_a_neg, *layer.gdn_dt_bias, *layer.gdn_norm);
        }
        return layer;
    }

    void load_mtp_from_index(const std::map<std::string, SafeTensor>& index, const Json* qroot) {
        const std::string M = (index.count("language_model.mtp.fc_hidden.weight") ||
                               index.count("language_model.mtp.eh_proj.weight"))
                                  ? "language_model.mtp."
                                  : "mtp.";
        auto eh = index.count(M + "eh_proj.weight")
                      ? st_mat(index, qroot, M + "eh_proj")
                      : qwen4_concat_cols(st_mat(index, qroot, M + "fc_embedding"), st_mat(index, qroot, M + "fc_hidden"));
        mtp = MtpWeights{
            std::move(eh),
            st_mat(index, qroot, M + "hyper_connection_mixer.input_mix_weight_down"),
            st_mat(index, qroot, M + "hyper_connection_mixer.input_mix_weight_up"),
            st_norm(index, M + "pre_fc_norm_embedding.weight"),
            mx::reshape(st_norm(index, M + "pre_fc_norm_hidden.weight"), {hc, hidden}),
            mx::reshape(st_norm(index, M + "hyper_connection_mixer.hc_norm.weight"), {hc, hidden}),
        };
        auto layer = load_st_layer(index, qroot, M + "layers.0.", true, mx::zeros({1}, mx::uint32), 0);
        if (lw.size() > size_t(layers)) lw[size_t(layers)] = std::move(layer);
        else lw.push_back(std::move(layer));
    }

    void load_hf(const std::string& path) {
        HfFolder folder(path);
        const std::string arch = folder.architecture();
        if (arch != "Qwen4MoeForConditionalGeneration" && arch != "Qwen4ExpForConditionalGeneration")
            throw std::runtime_error("qwen4 MLX: unsupported architecture " + arch);

        auto n = [&](const char* k) { return int(folder.num(k)); };
        layers = n("num_hidden_layers");
        hidden = n("hidden_size");
        heads = n("num_attention_heads");
        kvheads = n("num_key_value_heads");
        hd = n("head_dim");
        experts = n("num_experts");
        topk = n("num_experts_per_tok");
        expert_ff = n("moe_intermediate_size");
        shared_ff = n("shared_expert_intermediate_size");
        hc = n("hc_count");
        hc_low = n("hc_lowrank");
        kh = n("linear_num_key_heads");
        vh = n("linear_num_value_heads");
        dk = n("linear_key_head_dim");
        dv = n("linear_value_head_dim");
        conv = n("linear_conv_kernel_dim");
        eos_id = uint32_t(folder.num("eos_token_id"));
        eps = float(folder.num("rms_norm_eps"));
        const Json* rope = folder.section("rope_parameters");
        if (!rope) throw std::runtime_error("qwen4 MLX: missing rope_parameters");
        theta = float(rope->get("rope_theta") ? rope->get("rope_theta")->num : (folder.config().get("rope_theta") ? folder.num("rope_theta") : 1e7));
        rot = int(std::floor(hd * (rope->get("partial_rotary_factor") ? rope->get("partial_rotary_factor")->num : 0.25)));
        vocab = int(folder.num("vocab_size"));
        if (conv != 4 || dk != 128 || dv != 128 || vh % kh != 0 || heads % kvheads != 0)
            throw std::runtime_error("qwen4 MLX: unsupported GDN/attention dimensions");

        const Json* qroot = folder.root().get("quantization");
        const auto index = safetensors_index(path);
        auto has = [&](const std::string& name) { return index.count(name) != 0; };

        const std::string P = has("language_model.model.embed_tokens.weight") ? "language_model.model."
                            : has("model.language_model.embed_tokens.weight") ? "model.language_model."
                                                                                : "model.";
        const std::string LM = has("language_model.lm_head.weight") ? "language_model.lm_head"
                             : has("lm_head.weight")                ? "lm_head"
                                                                      : "model.lm_head";

        embed_mlx = st_mat(index, qroot, P + "embed_tokens");
        lm_head = st_mat(index, qroot, LM);
        out_hc_down = st_mat(index, qroot, P + "hyper_connection_mixer.input_mix_weight_down");
        out_hc_up = st_mat(index, qroot, P + "hyper_connection_mixer.input_mix_weight_up");
        out_hc_norm = mx::reshape(st_norm(index, P + "hyper_connection_mixer.hc_norm.weight"), {hc, hidden});
        mx::eval(out_hc_norm);

        const Json* types = folder.config().get("layer_types");
        const int interval = int(folder.num("full_attention_interval"));
        const int gdn_w = (2 * kh + vh) * dk;
        const auto tiled_order = qwen4_gdn_tiled_order(kh, vh);

        lw.reserve(size_t(layers));
        for (int l = 0; l < layers; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            const bool is_full = types ? (types->arr[size_t(l)].str == "full_attention") : ((l + 1) % interval == 0);
            LayerWeights layer = load_st_layer(index, qroot, s, is_full, tiled_order, gdn_w);
            if (has(s + "ple.key_proj.weight")) {
                const std::string pe = s + "ple.ple_embedding.";
                if (!has(pe + "layer_multipliers") || !has(pe + "ngram_heads_offsets") || !has(pe + "ngram_heads_vocab_sizes"))
                    throw std::runtime_error("qwen4 MLX: PLE checkpoint missing ngram_heads metadata");
                PleHashConfig hcfg;
                hcfg.ngram = n("ngram_size");
                hcfg.heads_per_ngram = n("heads_per_ngram");
                hcfg.eos = int(eos_id);
                hcfg.image = folder.root().get("image_token_id") ? int(folder.root().get("image_token_id")->num) : 0;
                hcfg.multipliers = read_i64_vec(index.at(pe + "layer_multipliers"));
                hcfg.offsets = read_i64_vec(index.at(pe + "ngram_heads_offsets"));
                hcfg.vocab_sizes = read_i64_vec(index.at(pe + "ngram_heads_vocab_sizes"));
                hcfg.validate();

                HostMlxRowTable htbl;
                std::map<std::string, std::shared_ptr<HostMlxRowTable::MappedFile>> open_maps;
                auto map_for = [&](const std::string& path_s) -> const uint8_t* {
                    auto it = open_maps.find(path_s);
                    if (it != open_maps.end()) return static_cast<const uint8_t*>(it->second->base);
                    const int fd = ::open(path_s.c_str(), O_RDONLY);
                    if (fd < 0) throw std::runtime_error("qwen4 MLX: failed to open PLE shard " + path_s);
                    struct stat st_buf {};
                    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size <= 0) {
                        ::close(fd);
                        throw std::runtime_error("qwen4 MLX: failed to stat PLE shard " + path_s);
                    }
                    void* ptr = ::mmap(nullptr, size_t(st_buf.st_size), PROT_READ, MAP_SHARED, fd, 0);
                    ::close(fd);
                    if (ptr == MAP_FAILED) throw std::runtime_error("qwen4 MLX: failed to mmap PLE shard " + path_s);
                    ::madvise(ptr, size_t(st_buf.st_size), MADV_RANDOM);
                    auto sp = std::make_shared<HostMlxRowTable::MappedFile>();
                    sp->base = ptr;
                    sp->len = size_t(st_buf.st_size);
                    open_maps[path_s] = sp;
                    htbl.maps.push_back(sp);
                    return static_cast<const uint8_t*>(ptr);
                };
                int tbl_bits = 0, tbl_group = 0;
                std::string tbl_mode;
                bool host_ok = true;
                std::vector<std::string> shard_mods;
                for (int sh = 0;; ++sh) {
                    std::string mod;
                    if (has(pe + "ngram_embedding.shards." + std::to_string(sh) + ".weight"))
                        mod = pe + "ngram_embedding.shards." + std::to_string(sh);
                    else if (has(pe + "ngram_embedding.shard_" + std::to_string(sh) + ".weight"))
                        mod = pe + "ngram_embedding.shard_" + std::to_string(sh);
                    else if (has(pe + "ngram_embedding." + std::to_string(sh) + ".weight"))
                        mod = pe + "ngram_embedding." + std::to_string(sh);
                    else break;
                    shard_mods.push_back(std::move(mod));
                }
                if (shard_mods.empty()) throw std::runtime_error("qwen4 MLX: no PLE ngram_embedding shards found");
                {
                    const auto& wt0 = index.at(shard_mods[0] + ".weight");
                    const QuantSpec qs0 = quant_spec_for(qroot, shard_mods[0], wt0);
                    tbl_bits = qs0.bits;
                    tbl_group = qs0.group;
                    tbl_mode = qs0.mode;
                    host_ok = tbl_bits == 4 && (tbl_mode == "mxfp4" || tbl_mode == "affine") &&
                              wt0.dtype == "U32" && wt0.shape.size() == 2;
                }
                std::optional<Qwen4Matrix> gpu_tbl;
                if (host_ok) {
                    htbl.group = tbl_group;
                    htbl.bits = tbl_bits;
                    htbl.mxfp4 = tbl_mode == "mxfp4";
                    for (size_t sh = 0; sh < shard_mods.size(); ++sh) {
                        const std::string& mod = shard_mods[sh];
                        const auto& wt = index.at(mod + ".weight");
                        const auto& st = index.at(mod + ".scales");
                        if (wt.shape.size() != 2 || wt.shape[0] == 0) { host_ok = false; break; }
                        const int scols = int(wt.shape[1]) * 8;
                        if (sh == 0) {
                            htbl.cols = scols;
                            htbl.w_row_bytes = size_t(wt.shape[1]) * 4;
                            htbl.s_bf16 = st.dtype == "BF16";
                            htbl.s_row_bytes = size_t(scols / tbl_group) * (htbl.mxfp4 ? 1u : 2u);
                        }
                        HostMlxRowTable::Shard rec;
                        htbl.total_rows += wt.shape[0];
                        rec.row_end = htbl.total_rows;
                        rec.w = map_for(wt.file) + wt.begin;
                        rec.s = map_for(st.file) + st.begin;
                        if (!htbl.mxfp4) {
                            const auto& bt = index.at(mod + ".biases");
                            rec.b = map_for(bt.file) + bt.begin;
                        }
                        htbl.shards.push_back(rec);
                    }
                }
                if (!host_ok) {
                    std::vector<mx::array> ws, ss, bs;
                    for (const auto& mod : shard_mods) {
                        auto m = st_mat(index, qroot, mod);
                        ws.push_back(std::move(m.weight));
                        if (m.scales) ss.push_back(std::move(*m.scales));
                        if (m.biases) bs.push_back(std::move(*m.biases));
                    }
                    auto tbl_w = ws.size() == 1 ? ws[0] : mx::concatenate(ws, 0);
                    std::optional<mx::array> tbl_s = ss.empty() ? std::nullopt : std::optional<mx::array>(ss.size() == 1 ? ss[0] : mx::concatenate(ss, 0));
                    std::optional<mx::array> tbl_b = bs.empty() ? std::nullopt : std::optional<mx::array>(bs.size() == 1 ? bs[0] : mx::concatenate(bs, 0));
                    mx::eval(tbl_w);
                    if (tbl_s) mx::eval(*tbl_s);
                    if (tbl_b) mx::eval(*tbl_b);
                    gpu_tbl = Qwen4Matrix{std::move(tbl_w), std::move(tbl_s), std::move(tbl_b), tbl_group, tbl_bits, tbl_mode, std::nullopt};
                }

                const int ple_dim = int(folder.num("ple_embed_dim"));
                const int ple_k = int(folder.num("ple_conv_kernel_size"));
                ple.emplace(
                    st_mat(index, qroot, s + "ple.key_proj"), st_mat(index, qroot, s + "ple.value_proj"),
                    mx::reshape(st_norm(index, s + "ple.norm_key.weight"), {hc, hidden}),
                    mx::reshape(st_norm(index, s + "ple.norm_query.weight"), {hc, hidden}),
                    mx::reshape(st_norm(index, s + "ple.norm_conv.weight"), {hc, hidden}),
                    st_conv(index, s + "ple.conv1d.weight", hc * hidden, ple_k));
                if (host_ok) ple->table_host = std::move(htbl);
                else ple->table_mlx = std::move(gpu_tbl);
                ple->layer = l;
                ple->kernel = ple_k;
                ple->dim = ple_dim;
                ple->hash = std::move(hcfg);
                ple_hist = std::make_unique<PleTokenHistory>(ple->hash, size_t(context));
            }
            lw.push_back(std::move(layer));
        }
        if (has("mtp.fc_hidden.weight") || has("language_model.mtp.fc_hidden.weight") || has("mtp.eh_proj.weight")) {
            load_mtp_from_index(index, qroot);
        } else {
            const std::filesystem::path dir(path);
            for (const char* name : {"mtp.safetensors", "qwen4-mtp-mxfp4.safetensors", "qwen4-mtp-bf16.safetensors"}) {
                if (std::filesystem::exists(dir / name)) {
                    load_mtp((dir / name).string(), false);
                    break;
                }
            }
        }
    }

    void load_mtp(const std::string& path, bool finalize = true) {
        const std::filesystem::path p(path);
        const std::map<std::string, SafeTensor> index =
            std::filesystem::is_directory(p) ? safetensors_index(p) : safetensors_index_file(p);
        load_mtp_from_index(index, nullptr);
        if (!finalize) return;
        resize_layer_state();
        pack_layer_matrices(lw.back());
        eval_model_arrays();
        std::fprintf(stderr, "qwen4 MLX: external MTP loaded from %s\n", path.c_str());
    }

    void load_draft_vocab(const std::string& path) {
        const auto ids = qwen4_read_draft_vocab(path, vocab);
        mx::array arr(ids.data(), {int(ids.size())}, mx::uint32);
        auto sliced = qwen4_slice_rows(lm_head, arr);
        if (!sliced) {
            std::fprintf(stderr, "qwen4 MLX: draft vocab skipped for non-row-sliceable lm_head\n");
            return;
        }
        draft_vocab_ids = std::move(arr);
        draft_lm_head = std::move(*sliced);
        mx::eval(*draft_vocab_ids, draft_lm_head->weight);
        if (draft_lm_head->scales) mx::eval(*draft_lm_head->scales);
        if (draft_lm_head->biases) mx::eval(*draft_lm_head->biases);
        if (draft_lm_head->gguf) {
            std::visit([](const auto& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, mx::array>) mx::eval(v);
                else if constexpr (std::is_same_v<T, Tq4Weights>) mx::eval(v.codes, v.scales);
                else if constexpr (std::is_same_v<T, AffineWeights>) mx::eval(v.blocks, v.scales, v.biases);
                else if constexpr (std::is_same_v<T, KQuantWeights> || std::is_same_v<T, Q8Weights> || std::is_same_v<T, Q6Weights>)
                    mx::eval(v.blocks);
            }, *draft_lm_head->gguf);
        }
        std::fprintf(stderr, "qwen4 MLX: draft vocab %zu/%d rows from %s\n", ids.size(), vocab, path.c_str());
    }

    void load_gguf(const std::string& path) {
        const GgufFile f = gguf_open(path);
        if (f.str("general.architecture") != "qwen4exp")
            throw std::runtime_error("qwen4 MLX: expected qwen4exp GGUF architecture");
        const std::string a = "qwen4exp.";
        auto integer = [&](const std::string& k) { return int(f.num(a + k)); };
        layers = integer("block_count") - int(f.num(a + "nextn_predict_layers", 0));
        hidden = integer("embedding_length");
        heads = integer("attention.head_count");
        kvheads = integer("attention.head_count_kv");
        hd = integer("attention.key_length");
        rot = integer("rope.dimension_count");
        experts = integer("expert_count");
        topk = integer("expert_used_count");
        expert_ff = integer("expert_feed_forward_length");
        shared_ff = integer("expert_shared_feed_forward_length");
        hc = integer("hyper_connection.count");
        hc_low = integer("hyper_connection.low_rank");
        kh = integer("ssm.group_count");
        vh = integer("ssm.time_step_rank");
        dk = integer("ssm.state_size");
        dv = integer("ssm.inner_size") / vh;
        conv = integer("ssm.conv_kernel");
        eps = float(f.num(a + "attention.layer_norm_rms_epsilon"));
        theta = float(f.num(a + "rope.freq_base"));
        eos_id = uint32_t(f.num("tokenizer.ggml.eos_token_id", f.num(a + "ple.eos_token_id", 248044)));

        auto read_row_slice = [&](const std::string& merged_name, uint64_t row0, uint64_t nrows) -> std::pair<GgufTensor, std::vector<char>> {
            const auto& t = f.tensors.at(merged_name);
            uint64_t elems = 0, bpb = 0;
            if (!gguf_block_layout(t.type, elems, bpb))
                throw std::runtime_error("qwen4 MLX: unsupported GGUF merged tensor type " + std::to_string(t.type));
            const uint64_t row_bytes = (t.ne[0] / elems) * bpb;
            GgufTensor sub = t;
            sub.ne = {t.ne[0], nrows};
            sub.offset = t.offset + row0 * row_bytes;
            sub.bytes = nrows * row_bytes;
            return {sub, f.read(sub)};
        };
        auto to_q4m = [&](const GgufTensor& t, std::span<const uint8_t> raw) -> Qwen4Matrix {
            auto mat = load_matrix(t, raw);
            std::visit([](const auto& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, mx::array>) mx::eval(v);
                else if constexpr (std::is_same_v<T, Tq3Weights>) mx::eval(v.planes, v.scales);
                else if constexpr (std::is_same_v<T, Tq4Weights>) mx::eval(v.codes, v.scales);
                else if constexpr (std::is_same_v<T, AffineWeights>) mx::eval(v.blocks, v.scales, v.biases);
                else mx::eval(v.blocks);
            }, mat);
            return Qwen4Matrix{mx::array(0.0f), std::nullopt, std::nullopt, 0, 0, "", std::move(mat)};
        };
        auto load_mat = [&](const std::string& name) -> Qwen4Matrix {
            const auto& t = f.tensors.at(name);
            auto raw = f.read(t);
            return to_q4m(t, {reinterpret_cast<const uint8_t*>(raw.data()), raw.size()});
        };
        auto load_split_or = [&](const std::string& split_name, const std::string& merged_name, uint64_t row0, uint64_t nrows) -> Qwen4Matrix {
            if (f.tensors.count(split_name)) return load_mat(split_name);
            auto [sub, raw] = read_row_slice(merged_name, row0, nrows);
            return to_q4m(sub, {reinterpret_cast<const uint8_t*>(raw.data()), raw.size()});
        };
        auto load_vec = [&](const std::string& name) {
            const auto& t = f.tensors.at(name);
            auto raw = f.read(t);
            auto a = mx::astype(load_plain_tensor(t, {reinterpret_cast<const uint8_t*>(raw.data()), raw.size()}), mx::float32);
            mx::eval(a);
            return a;
        };
        auto load_host_table = [&](const std::string& name) -> HostRowTable {
            const auto& t = f.tensors.at(name);
            uint64_t elems = 0, bpb = 0;
            if (!gguf_block_layout(t.type, elems, bpb))
                throw std::runtime_error("qwen4 MLX: unsupported GGUF row table type " + std::to_string(t.type));
            auto raw = f.read(t);
            HostRowTable tbl;
            tbl.type = t.type;
            tbl.cols = t.ne[0];
            tbl.rows = t.ne[1];
            tbl.row_bytes = (tbl.cols / elems) * bpb;
            tbl.raw.assign(reinterpret_cast<const uint8_t*>(raw.data()), reinterpret_cast<const uint8_t*>(raw.data()) + raw.size());
            return tbl;
        };
        auto load_bank = [&](const std::string& name) -> Qwen4ExpertBank {
            const auto& t = f.tensors.at(name);
            if (t.ne.size() != 3) throw std::runtime_error("qwen4 MLX: expected 3D expert tensor " + name);
            const int cols = int(t.ne[0]), rows = int(t.ne[1]), nexp = int(t.ne[2]);
            auto raw = f.read(t);
            if (t.type == GGML_Q8_0) {
                auto arr = mx::array(reinterpret_cast<const uint8_t*>(raw.data()), {nexp, rows, cols / 32, 34}, mx::uint8);
                mx::eval(arr);
                return Qwen4ExpertBank{std::move(arr), std::nullopt, std::nullopt, 0, 0, "", t.type, 32, 34, rows, cols};
            }
            const auto [be, bb] = kquant_block_layout(t.type);
            if (!be) throw std::runtime_error("qwen4 MLX: unsupported GGUF expert bank type " + std::to_string(t.type));
            auto arr = mx::array(reinterpret_cast<const uint8_t*>(raw.data()), {nexp, rows, cols / be, bb}, mx::uint8);
            mx::eval(arr);
            return Qwen4ExpertBank{std::move(arr), std::nullopt, std::nullopt, 0, 0, "", t.type, be, bb, rows, cols};
        };

        embed_gguf = load_host_table("token_embd.weight");
        vocab = int(embed_gguf->rows);
        lm_head = load_mat("output.weight");
        out_hc_down = load_mat("output_hc_down.weight");
        out_hc_up = load_mat("output_hc_up.weight");
        out_hc_norm = mx::reshape(load_vec("output_hc_norm.weight"), {hc, hidden});

        const auto ratios = f.has(a + "attention.compress_ratios") ? gguf_u64_arr(f, a + "attention.compress_ratios")
                                                                   : std::vector<uint64_t>(size_t(layers), 0);
        const int interval = int(f.num(a + "full_attention_interval", 4));
        const int ple_layer = f.has(a + "ple.layers") && !f.kv.at(a + "ple.layers").arr.empty()
                                  ? int(f.kv.at(a + "ple.layers").arr[0])
                                  : -1;
        const uint64_t qkv_rows = uint64_t(2 * kh * dk + vh * dv);

        auto load_gguf_layer = [&](int l, bool is_full) -> LayerWeights {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto sh_gate_inp = load_mat(p + "ffn_gate_inp_shexp.weight");
            if (auto* v = std::get_if<mx::array>(&*sh_gate_inp.gguf); v && v->ndim() == 1)
                *v = mx::reshape(*v, {1, hidden});

            LayerWeights layer{
                is_full,
                mx::reshape(load_vec(p + "hc_attn_norm.weight"), {hc, hidden}),
                mx::reshape(load_vec(p + "hc_ffn_norm.weight"), {hc, hidden}),
                load_split_or(p + "hc_attn_down.weight", p + "hc_attn_down_inject.weight", 0, uint64_t(hc_low)),
                load_mat(p + "hc_attn_up.weight"),
                load_split_or(p + "hc_attn_inject.weight", p + "hc_attn_down_inject.weight", uint64_t(hc_low), uint64_t(hc)),
                load_split_or(p + "hc_ffn_down.weight", p + "hc_ffn_down_inject.weight", 0, uint64_t(hc_low)),
                load_mat(p + "hc_ffn_up.weight"),
                load_split_or(p + "hc_ffn_inject.weight", p + "hc_ffn_down_inject.weight", uint64_t(hc_low), uint64_t(hc)),
                std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                load_mat(p + "ffn_gate_inp.weight"),
                std::move(sh_gate_inp),
                load_mat(p + "ffn_gate_shexp.weight"),
                load_mat(p + "ffn_up_shexp.weight"),
                load_mat(p + "ffn_down_shexp.weight"),
                std::nullopt, std::nullopt,
                load_bank(p + "ffn_gate_exps.weight"),
                load_bank(p + "ffn_up_exps.weight"),
                load_bank(p + "ffn_down_exps.weight"),
            };
            if (is_full) {
                layer.attn_q = load_mat(p + "attn_q.weight");
                layer.attn_k = load_mat(p + "attn_k.weight");
                layer.attn_v = load_mat(p + "attn_v.weight");
                layer.attn_o = load_mat(p + "attn_output.weight");
                layer.attn_q_norm = load_vec(p + "attn_q_norm.weight");
                layer.attn_k_norm = load_vec(p + "attn_k_norm.weight");
                if (f.tensors.count(p + "indexer.q_proj.weight")) {
                    auto iq = dequant_q4matrix_f16(load_mat(p + "indexer.q_proj.weight"));
                    auto ik = dequant_q4matrix_f16(load_mat(p + "indexer.k_proj.weight"));
                    auto w16 = mx::contiguous(mx::concatenate({iq, ik}, 0));
                    auto qn = load_vec(p + "indexer.q_norm.weight");
                    auto kn = load_vec(p + "indexer.k_norm.weight");
                    mx::eval(w16, qn, kn);
                    layer.qsa = QsaLayer{std::move(w16), std::move(qn), kn, kn};
                }
            } else {
                layer.gdn_qkv = load_split_or(p + "attn_qkv.weight", p + "attn_qkv_gate.weight", 0, qkv_rows);
                layer.gdn_z = load_split_or(p + "attn_gate.weight", p + "attn_qkv_gate.weight", qkv_rows, uint64_t(vh * dv));
                layer.gdn_b = load_split_or(p + "ssm_beta.weight", p + "ssm_beta_alpha.weight", 0, uint64_t(vh));
                layer.gdn_a = load_split_or(p + "ssm_alpha.weight", p + "ssm_beta_alpha.weight", uint64_t(vh), uint64_t(vh));
                layer.gdn_out = load_mat(p + "ssm_out.weight");
                auto cw = load_vec(p + "ssm_conv1d.weight");
                if (cw.shape(0) == conv) cw = mx::transpose(cw);
                layer.gdn_conv1d = std::move(cw);
                layer.gdn_a_neg = load_vec(p + "ssm_a");
                layer.gdn_dt_bias = load_vec(p + "ssm_dt.bias");
                layer.gdn_norm = load_vec(p + "ssm_norm.weight");
            }
            return layer;
        };

        const int nextn = int(f.num(a + "nextn_predict_layers", 0));
        const std::string nx = "blk." + std::to_string(layers) + ".nextn.";
        const bool has_mtp_gguf = nextn >= 1 && f.tensors.count(nx + "eh_proj.weight");
        lw.reserve(size_t(layers) + size_t(has_mtp_gguf));
        for (int l = 0; l < layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool is_full = ratios[size_t(l)] > 0 || (l + 1) % interval == 0;
            auto layer = load_gguf_layer(l, is_full);
            if (l == ple_layer) {
                PleHashConfig hcfg;
                hcfg.ngram = integer("ple.ngram_size");
                hcfg.heads_per_ngram = integer("ple.heads_per_ngram");
                hcfg.eos = int(eos_id);
                hcfg.image = int(f.num(a + "ple.image_token_id", 0));
                hcfg.multipliers = gguf_u64_arr(f, a + "ple.layer_multipliers");
                hcfg.offsets = gguf_u64_arr(f, a + "ple.head_offsets");
                hcfg.vocab_sizes = gguf_u64_arr(f, a + "ple.head_vocab_sizes");
                hcfg.validate();

                const int ple_dim = integer("embedding_length_per_layer_input");
                const int ple_k = integer("ple.conv_kernel");
                auto cv = load_vec(p + "ple_conv1d.weight");
                if (cv.shape(0) == ple_k) cv = mx::transpose(cv);
                ple.emplace(
                    load_mat(p + "ple_key.weight"), load_mat(p + "ple_value.weight"),
                    mx::reshape(load_vec(p + "ple_norm_key.weight"), {hc, hidden}),
                    mx::reshape(load_vec(p + "ple_norm_query.weight"), {hc, hidden}),
                    mx::reshape(load_vec(p + "ple_norm_conv.weight"), {hc, hidden}),
                    std::move(cv));
                ple->table_gguf = load_host_table("per_layer_token_embd.weight");
                ple->layer = l;
                ple->kernel = ple_k;
                ple->dim = ple_dim;
                ple->hash = std::move(hcfg);
                ple_hist = std::make_unique<PleTokenHistory>(ple->hash, size_t(context));
            }
            lw.push_back(std::move(layer));
        }
        if (has_mtp_gguf) {
            mtp = MtpWeights{
                load_mat(nx + "eh_proj.weight"),
                load_mat(nx + "hc_head_down.weight"),
                load_mat(nx + "hc_head_up.weight"),
                load_vec(nx + "enorm.weight"),
                mx::reshape(load_vec(nx + "hnorm.weight"), {hc, hidden}),
                mx::reshape(load_vec(nx + "hc_head_norm.weight"), {hc, hidden}),
            };
            lw.push_back(load_gguf_layer(layers, true));
        }
    }

    mx::array gather_matrix_rows(const Qwen4Matrix& m, const mx::array& ids) const {
        auto w = mx::take(m.weight, ids, 0);
        if (m.bits == 0) return mx::astype(w, mx::float32);
        auto s = mx::take(*m.scales, ids, 0);
        std::optional<mx::array> b;
        if (m.biases) b = mx::take(*m.biases, ids, 0);
        return mx::astype(mx::dequantize(w, s, b, m.group, m.bits, m.mode), mx::float32);
    }

    mx::array embed_ids(const mx::array& ids, const std::vector<uint32_t>& host_tokens) const {
        if (embed_gguf) return embed_gguf->gather(host_tokens);
        return gather_matrix_rows(*embed_mlx, ids);
    }

    mx::array hc_mix_step(const mx::array& normed, const Qwen4Matrix& down, const Qwen4Matrix& up,
                          const Qwen4Matrix* inject, const std::optional<Qwen4Matrix>& packed_di,
                          mx::array* inject_out, bool out_bf16 = false) const {
        const int n = normed.shape(0);
        auto flat = mx::reshape(normed, {n, hc * hidden});
        if (n <= 16 && packed_di && inject_out && packed_di->bits == 4 && !packed_di->nax && !packed_di->gguf &&
            up.bits == 4 && !up.gguf && up.scales && hc_low > 0 && hc_low <= 512 && hc_low % 8 == 0 &&
            (hc * hidden) % 512 == 0) {
            auto [low, inj] = qwen4_hc_down_inject(flat, *packed_di, hc, hc_low);
            *inject_out = std::move(inj);
            return qwen4_hc_up_mix(normed, low, up);
        }
        if (n > 16 && packed_di && inject_out && packed_di->bits == 4 && !packed_di->gguf &&
            up.bits == 4 && !up.gguf && up.scales) {
            auto both = qwen4_linear_bf16(*packed_di, flat);
            auto [low, inj] = qwen4_hc_down_silu_inject(both, hc, hc_low);
            *inject_out = std::move(inj);
            auto logits = mx::reshape(qwen4_linear_bf16(up, low), {n, hc, hidden});
            return qwen4_hc_mix(normed, logits, out_bf16);
        }
        if (n > 16 && down.nax && up.nax && !down.nax->q6 && !up.nax->q6 &&
            down.nax->group % 32 == 0 && up.nax->group % 32 == 0 &&
            down.nax->columns % 64 == 0 && up.nax->columns % 64 == 0) {
            auto low_raw = nax_affine_prefill(*down.nax, flat, 0, std::nullopt, 32, 64, 4, 0, 1, 1);
            if (inject && inject_out) *inject_out = qwen4_linear(*inject, flat);
            auto low = silu(mx::divide(mx::astype(low_raw, mx::float32), mx::array(float(hc))));
            auto logits = mx::reshape(nax_affine_prefill(*up.nax, low, 0, std::nullopt, 32, 64, 4, 0, 1, 1), {n, hc, hidden});
            return qwen4_hc_mix(normed, logits, out_bf16);
        }
        mx::array low_raw(0.0f);
        if (packed_di && inject_out) {
            auto both = qwen4_linear(*packed_di, flat);
            low_raw = tail_slice(both, 1, 0, hc_low);
            *inject_out = tail_slice(both, 1, hc_low, hc_low + hc);
        } else {
            low_raw = qwen4_linear(down, flat);
            if (inject && inject_out) *inject_out = qwen4_linear(*inject, flat);
        }
        auto low = silu(mx::divide(low_raw, mx::array(float(hc))));
        auto logits = mx::reshape(qwen4_linear(up, low), {n, hc, hidden});
        return qwen4_hc_mix(normed, logits, out_bf16);
    }

    mx::array run_ple(int l, const mx::array& residual, const std::vector<uint32_t>& tokens, Cache& c) {
        if (!ple || ple->layer != l) return residual;
        const int n = int(tokens.size());
        std::vector<int32_t> tok_i32(tokens.begin(), tokens.end());
        const auto row_ids = ple_hist->append_batch(tok_i32);
        mx::array gathered(0.0f);
        if (ple->table_host) {
            std::vector<uint32_t> u32(row_ids.begin(), row_ids.end());
            gathered = ple->table_host->gather(u32);
        } else if (ple->table_gguf) {
            std::vector<uint32_t> u32(row_ids.begin(), row_ids.end());
            gathered = ple->table_gguf->gather(u32);
        } else {
            auto ids_arr = mx::array(row_ids.data(), {int(row_ids.size())}, mx::int32);
            gathered = gather_matrix_rows(*ple->table_mlx, ids_arr);
        }
        auto x_ple = mx::reshape(gathered, {n, ple->dim});

        auto key = mx::reshape(qwen4_linear(ple->key_proj, x_ple), {n, hc, hidden});
        auto val = qwen4_linear(ple->value_proj, x_ple);
        auto kn = qwen4_hc_norm(key, ple->norm_key, eps);
        auto qn = qwen4_hc_norm(residual, ple->norm_query, eps);
        auto gated = qwen4_ple_gate_broadcast(kn, qn, val);

        auto pn = mx::reshape(qwen4_hc_norm(gated, ple->norm_conv, eps), {n, hc * hidden});
        const int hist = (ple->kernel - 1) * ple->hash.ngram;
        auto h = c.ple_conv ? *c.ple_conv : mx::zeros({hist, hc * hidden}, mx::float32);
        if (capture_prefix) {
            tapes[size_t(l)].ple_prev = h;
            tapes[size_t(l)].ple_rows = pn;
        }
        auto [conv_out, next_h] = qwen4_ple_conv(pn, h, ple->conv1d, ple->kernel, ple->hash.ngram);
        c.ple_conv = next_h;
        return mx::add(residual, mx::add(gated, mx::reshape(conv_out, {n, hc, hidden})));
    }

    std::optional<QsaRows> qsa_rows(int layer, const mx::array* xin, Cache& c, int need, int m, int cap) {
        const auto& l = lw[size_t(layer)];
        if (layer < 0 || !xin || !l.qsa || qsa_min == 0) return std::nullopt;
        const int start = need - m;
        if (kv_reserve > 0 && kv_reserve < qsa_min) {
            qsa_keyed[size_t(layer)] = std::min(qsa_keyed[size_t(layer)], start);
            return std::nullopt;
        }
        const auto& w = *l.qsa;
        auto& ki = kv_index[size_t(layer)];
        if (!ki || ki->shape(2) < cap) {
            auto grown = mx::zeros({1, 1, cap, kQsaDim}, mx::float16);
            if (ki && start > 0)
                grown = mx::slice_update(grown, mx::slice(*ki, {0, 0, 0, 0}, {1, 1, start, kQsaDim}),
                                         {0, 0, 0, 0}, {1, 1, start, kQsaDim});
            ki = grown;
        }
        if (start <= qsa_keyed[size_t(layer)]) qsa_keyed[size_t(layer)] = need;
        const int deepest = need - 1 - 15;
        const int bound = deepest > 0 ? deepest / 64 * 64 : 0;
        const bool sparse = m <= 16 && bound >= qsa_min && qsa_keyed[size_t(layer)] >= bound;
        const int dq = kQsaHeads * kQsaDim;
        auto proj = sparse ? qsa_project(*xin, w.w, 0, dq + kQsaDim) : qsa_project(*xin, w.w, dq, kQsaDim);
        const auto none = shape_constant("qsa_no_pos", {1}, [] { return mx::zeros({1}, mx::int32); });
        auto kp = sparse ? mx::slice(proj, {0, 0, dq}, {kQsaSplit, m, dq + kQsaDim}) : proj;
        auto keys = mx::astype(qsa_norm_rope(kp, w.k_norm, none, theta, eps, false, false), mx::float16);
        ki = mx::slice_update(*ki, mx::reshape(keys, {1, 1, m, kQsaDim}), {0, 0, start, 0}, {1, 1, need, kQsaDim});
        if (!sparse) return std::nullopt;

        auto& bl = kv_blocks[size_t(layer)];
        const int made = std::min(c.qsa_blocks, bound / kQsaBlock);
        const int want = bound / kQsaBlock;
        if (!bl || bl->shape(0) < want) {
            auto grown = mx::zeros({cap / kQsaBlock, kQsaDim}, mx::float32);
            if (bl && made > 0)
                grown = mx::slice_update(grown, mx::slice(*bl, {0, 0}, {made, kQsaDim}), {0, 0}, {made, kQsaDim});
            bl = grown;
        }
        if (made < want) {
            auto tokens = mx::reshape(mx::slice(*ki, {0, 0, made * kQsaBlock, 0}, {1, 1, want * kQsaBlock, kQsaDim}),
                                      {(want - made) * kQsaBlock, kQsaDim});
            auto at = mx::multiply(mx::arange(made, want, mx::int32), mx::array(kQsaBlock, mx::int32));
            bl = mx::slice_update(*bl, qsa_norm_rope(tokens, w.block_norm, at, theta, eps, true, true),
                                  {made, 0}, {want, kQsaDim});
        }
        c.qsa_blocks = want;
        auto at = tree ? mx::add(tree->depth, mx::array(start, mx::int32))
                       : mx::add(mx::arange(m, mx::int32), mx::array(start, mx::int32));
        auto q = qsa_norm_rope(mx::reshape(mx::slice(proj, {0, 0, 0}, {kQsaSplit, m, dq}),
                                           {kQsaSplit, m * kQsaHeads, kQsaDim}),
                               w.q_norm, at, theta, eps, true, false);
        return QsaRows{mx::reshape(q, {m, kQsaHeads, kQsaDim}), *bl, qsa_min};
    }

    mx::array run_attention(int layer, const mx::array& x, Cache& c, int offset) {
        const auto& l = lw[size_t(layer)];
        const int m = x.shape(0), qdim = heads * 2 * hd, kdim = kvheads * hd;
        mx::array q_raw(0.0f), k_raw(0.0f), v_raw(0.0f);
        if (l.attn_qkv_packed) {
            auto all = qwen4_linear(*l.attn_qkv_packed, x);
            q_raw = tail_slice(all, 1, 0, qdim);
            k_raw = tail_slice(all, 1, qdim, qdim + kdim);
            v_raw = tail_slice(all, 1, qdim + kdim, qdim + 2 * kdim);
        } else {
            q_raw = qwen4_linear(*l.attn_q, x);
            k_raw = qwen4_linear(*l.attn_k, x);
            v_raw = qwen4_linear(*l.attn_v, x);
        }
        auto qg = mx::reshape(q_raw, {m, heads, 2 * hd});
        auto q = tail_slice(qg, 2, 0, hd);
        auto gate = tail_slice(qg, 2, hd, 2 * hd);
        q = mx::transpose(mx::reshape(bf(mx::fast::rms_norm(q, *l.attn_q_norm, eps)), {1, m, heads, hd}), {0, 2, 1, 3});
        auto k = mx::transpose(bf(mx::fast::rms_norm(mx::reshape(k_raw, {1, m, kvheads, hd}), *l.attn_k_norm, eps)), {0, 2, 1, 3});
        auto v = mx::transpose(mx::reshape(v_raw, {1, m, kvheads, hd}), {0, 2, 1, 3});
        auto rope_rows = [&](const mx::array& t) {
            if (!tree) return mx::fast::rope(t, rot, false, theta, 1.0f, offset);
            auto rows = mx::transpose(t, {2, 1, 0, 3});
            return mx::transpose(mx::fast::rope(rows, rot, false, theta, 1.0f,
                                                mx::add(tree->depth, mx::array(offset, mx::int32))),
                                 {2, 1, 0, 3});
        };
        q = bf(rope_rows(q));
        k = bf(rope_rows(k));
        v = bf(v);

        const int need = c.kv_len + m;
        auto& kb = kv_keys[size_t(layer)];
        auto& vb = kv_values[size_t(layer)];
        auto k16 = mx::astype(k, mx::bfloat16);
        auto v16 = mx::astype(v, mx::bfloat16);
        if (!kb || kb->shape(2) < need || kb->dtype() != mx::bfloat16) {
            const int cap = kv_capacity(kb && kb->dtype() == mx::bfloat16 ? kb->shape(2) : 0, need, kv_reserve, context, kAttentionSegment);
            auto nk = mx::zeros({1, kvheads, cap, hd}, mx::bfloat16);
            auto nv = mx::zeros({1, kvheads, cap, hd}, mx::bfloat16);
            if (kb && c.kv_len > 0) {
                nk = mx::slice_update(nk, mx::slice(*kb, {0, 0, 0, 0}, {1, kvheads, c.kv_len, hd}), {0, 0, 0, 0}, {1, kvheads, c.kv_len, hd});
                nv = mx::slice_update(nv, mx::slice(*vb, {0, 0, 0, 0}, {1, kvheads, c.kv_len, hd}), {0, 0, 0, 0}, {1, kvheads, c.kv_len, hd});
            }
            kb = nk;
            vb = nv;
        }
        kb = mx::slice_update(*kb, k16, {0, 0, c.kv_len, 0}, {1, kvheads, need, hd});
        vb = mx::slice_update(*vb, v16, {0, 0, c.kv_len, 0}, {1, kvheads, need, hd});
        c.kv_len = need;

        const auto qrows = qsa_rows(layer, &x, c, need, m, kb->shape(2));
        const bool dense_fast = m <= 16 && !exact && !tree && (!qrows || (need - 16) < qrows->from);
        auto out = (m == 1 && dense_fast)
                 ? mx::astype(mx::fast::scaled_dot_product_attention(
                       mx::astype(q, mx::bfloat16),
                       mx::slice(*kb, {0, 0, 0, 0}, {1, kvheads, need, hd}),
                       mx::slice(*vb, {0, 0, 0, 0}, {1, kvheads, need, hd}),
                       1.0f / std::sqrt(float(hd)), ""), mx::float32)
                 : dense_fast
                 ? decode_attention_bf16(q, *kb, *vb, 1.0f / std::sqrt(float(hd)), need)
                 : causal_attention_rows(q, *kb, *vb, 1.0f / std::sqrt(float(hd)), need,
                                         tree ? &tree->visible : nullptr,
                                         tree ? &tree->host_parents : nullptr,
                                         capture_prefix, qrows ? &*qrows : nullptr);
        out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {m, heads, hd});
        out = bf(mx::multiply(out, mx::sigmoid(gate)));
        return qwen4_linear(*l.attn_o, mx::reshape(out, {m, heads * hd}));
    }

    mx::array run_gdn(int layer, const mx::array& x, Cache& c, PrefixTape& tape) {
        const auto& l = lw[size_t(layer)];
        const int m = x.shape(0), width = (2 * kh + vh) * dk, zwidth = vh * dv;
        auto history = c.conv ? *c.conv : mx::zeros({conv - 1, width}, mx::float32);
        if (m > 16 && !capture_prefix && l.gdn_qkvz_packed && conv == 4 && dk == 128 && dv == 128 &&
            ((l.gdn_qkvz_packed->nax && !l.gdn_qkvz_packed->nax->q6 && l.gdn_qkvz_packed->nax->group % 32 == 0 &&
              l.gdn_qkvz_packed->nax->columns % 64 == 0) ||
             (!l.gdn_qkvz_packed->gguf && l.gdn_qkvz_packed->bits == 4 && l.gdn_qkvz_packed->scales))) {
            auto full16 = l.gdn_qkvz_packed->nax && l.gdn_qkvz_packed->gguf
                            ? nax_affine_prefill(*l.gdn_qkvz_packed->nax, x, 0, std::nullopt, 32, 64, 4, 0, 1, 1)
                            : qwen4_linear_bf16(*l.gdn_qkvz_packed, x);
            auto [q2, k2, v2] = gdn_pre_pack(history, full16, width, *l.gdn_conv1d, kh, 1.0f / std::sqrt(float(dk)));
            c.conv = mx::contiguous(mx::astype(mx::slice(full16, {m - (conv - 1), 0}, {m, width}), mx::float32));
            auto q = mx::reshape(q2, {1, m, kh, dk});
            auto k = mx::reshape(k2, {1, m, kh, dk});
            auto v = mx::reshape(v2, {1, m, vh, dv});
            mx::array a(0.0f), b(0.0f);
            if (l.gdn_ab_packed) {
                auto ab = qwen4_linear(*l.gdn_ab_packed, x);
                a = tail_slice(ab, 1, 0, vh);
                b = tail_slice(ab, 1, vh, 2 * vh);
            } else {
                a = qwen4_linear(*l.gdn_a, x);
                b = qwen4_linear(*l.gdn_b, x);
            }
            auto gates = gdn_gates_native(a, b, *l.gdn_dt_bias, *l.gdn_a_neg);
            auto decay = mx::reshape(gates.first, {1, m, vh});
            auto beta = mx::reshape(gates.second, {1, m, vh});
            auto scanned = gdn_scan(q, k, v, decay, beta, c.state, false, false);
            c.state = scanned.state;
            const bool bf_out = l.gdn_out && !l.gdn_out->gguf && l.gdn_out->bits == 4;
            auto out = gdn_post_pack(scanned.output, full16, width, *l.gdn_norm, eps, true, bf_out);
            return qwen4_linear(*l.gdn_out, mx::reshape(out, {m, vh * dv}));
        }

        const bool use_ab_fused = (m <= 16 || (capture_prefix && m <= 32)) && l.gdn_ab_fp32.has_value();
        mx::array a(0.0f), b(0.0f);
        if (!use_ab_fused) {
            if (l.gdn_ab_packed) {
                auto ab = qwen4_linear(*l.gdn_ab_packed, x);
                a = tail_slice(ab, 1, 0, vh);
                b = tail_slice(ab, 1, vh, 2 * vh);
            } else {
                a = qwen4_linear(*l.gdn_a, x);
                b = qwen4_linear(*l.gdn_b, x);
            }
        }

        if (m <= 16 || (capture_prefix && m <= 32)) {
            if (l.gdn_qkvz_packed) {
                auto qkvz = qwen4_linear(*l.gdn_qkvz_packed, x);
                if (capture_prefix) { tape.conv_prev = history; tape.conv_rows = tail_slice(qkvz, 1, 0, width); }
                auto step = gdn_step_fused(history, qkvz, *l.gdn_conv1d,
                                           use_ab_fused ? x : a, use_ab_fused ? *l.gdn_ab_fp32 : b,
                                           *l.gdn_dt_bias, *l.gdn_a_neg, qkvz,
                                           *l.gdn_norm, eps, 1.0f / std::sqrt(float(dk)), c.state, kh, vh,
                                           width + zwidth, width + zwidth, width, tree ? &tree->parents : nullptr, 0, true);
                c.conv = step.history;
                c.state = step.state;
                if (capture_prefix) { tape.states.reset(); tape.keys = step.keys; tape.decay = step.decay; tape.deltas = step.deltas; }
                return qwen4_linear(*l.gdn_out, step.out);
            }
            auto qkv = qwen4_linear(*l.gdn_qkv, x);
            auto z = qwen4_linear(*l.gdn_z, x);
            if (capture_prefix) { tape.conv_prev = history; tape.conv_rows = qkv; }
            auto step = gdn_step_fused(history, qkv, *l.gdn_conv1d,
                                       use_ab_fused ? x : a, use_ab_fused ? *l.gdn_ab_fp32 : b,
                                       *l.gdn_dt_bias, *l.gdn_a_neg, z,
                                       *l.gdn_norm, eps, 1.0f / std::sqrt(float(dk)), c.state, kh, vh,
                                       0, 0, 0, tree ? &tree->parents : nullptr, 0, true);
            c.conv = step.history;
            c.state = step.state;
            if (capture_prefix) { tape.states.reset(); tape.keys = step.keys; tape.decay = step.decay; tape.deltas = step.deltas; }
            return qwen4_linear(*l.gdn_out, step.out);
        }
        mx::array qkv(0.0f), z(0.0f);
        if (l.gdn_qkvz_packed) {
            auto qkvz = qwen4_linear(*l.gdn_qkvz_packed, x);
            qkv = tail_slice(qkvz, 1, 0, width);
            z = tail_slice(qkvz, 1, width, width + zwidth);
        } else {
            qkv = qwen4_linear(*l.gdn_qkv, x);
            z = qwen4_linear(*l.gdn_z, x);
        }
        if (tree) throw std::invalid_argument("qwen4 MLX: tree verify needs <= 32 rows");

        auto joined = mx::concatenate({history, qkv}, 0);
        if (capture_prefix) tape.conv_inputs = joined;
        const bool fused = m > 16 && !capture_prefix;
        auto conv_res = fused ? gdn_pre_fused(joined, *l.gdn_conv1d, kh, 1.0f / std::sqrt(float(dk)))
                              : gdn_convolve_native(joined, *l.gdn_conv1d);
        c.conv = mx::contiguous(tail_slice(joined, 0, m, m + conv - 1));
        auto q = mx::reshape(tail_slice(conv_res, 1, 0, kh * dk), {1, m, kh, dk});
        auto k = mx::reshape(tail_slice(conv_res, 1, kh * dk, 2 * kh * dk), {1, m, kh, dk});
        auto v = mx::reshape(tail_slice(conv_res, 1, 2 * kh * dk, width), {1, m, vh, dv});
        if (!fused) {
            q = gdn_normalize(q, 1.0f / std::sqrt(float(dk)), true);
            k = gdn_normalize(k, 1.0f, true);
        }
        auto gates = gdn_gates_native(a, b, *l.gdn_dt_bias, *l.gdn_a_neg);
        auto decay = mx::reshape(gates.first, {1, m, vh});
        auto beta = mx::reshape(gates.second, {1, m, vh});
        auto scanned = gdn_scan(q, k, v, decay, beta, c.state, capture_prefix, capture_prefix);
        if (capture_prefix) { tape.states = scanned.snapshots; tape.keys = k; tape.decay = decay; tape.deltas = scanned.deltas; }
        c.state = scanned.state;
        auto z4 = mx::reshape(z, {1, m, vh, dv});
        auto out = fused ? gdn_post_fused(scanned.output, z4, *l.gdn_norm, eps, true)
                         : bf(mx::multiply(mx::fast::rms_norm(bf(scanned.output), *l.gdn_norm, eps), mx::sigmoid(z4)));
        return qwen4_linear(*l.gdn_out, mx::reshape(out, {m, vh * dv}));
    }

    mx::array run_moe(int layer, const mx::array& x) {
        const auto& l = lw[size_t(layer)];
        const int n = x.shape(0);
        mx::array router_logits(0.0f), sh_w(0.0f), ids(0.0f), wts(0.0f);
        if (l.router_sh_packed) {
            auto rsh = qwen4_linear(*l.router_sh_packed, x);
            auto [r_ids, r_wts, r_sw] = qwen4_moe_topk_sh(rsh, experts, topk);
            ids = std::move(r_ids);
            wts = std::move(r_wts);
            sh_w = std::move(r_sw);
        } else {
            router_logits = qwen4_linear(l.router, x);
            sh_w = mx::sigmoid(qwen4_linear(l.shared_gate_inp, x));
            auto [r_ids, r_wts] = qwen4_moe_topk(router_logits, topk);
            ids = std::move(r_ids);
            wts = std::move(r_wts);
        }

        mx::array sh_act(0.0f);
        if (n <= 16 && l.shared_gate.nax && l.shared_up.nax && !l.shared_gate.nax->q6 && !l.shared_up.nax->q6) {
            sh_act = nax_affine_swiglu(*l.shared_gate.nax, *l.shared_up.nax, x);
        } else if (l.shared_gu_packed && !l.shared_gu_packed->gguf && l.shared_gu_packed->bits == 4) {
            sh_act = qwen4_swiglu_bf16(qwen4_linear_bf16(*l.shared_gu_packed, x));
        } else if (l.shared_gu_packed) {
            auto gu = qwen4_linear(*l.shared_gu_packed, x);
            const int sff = gu.shape(1) / 2;
            sh_act = silu(tail_slice(gu, 1, 0, sff)) * tail_slice(gu, 1, sff, 2 * sff);
        } else {
            sh_act = silu(qwen4_linear(l.shared_gate, x)) * qwen4_linear(l.shared_up, x);
        }
        auto sh_down = qwen4_linear(l.shared_down, sh_act);

        // GGUF K-quant / IQ / Q8_0 routed experts: fused gate+up+silu and down+combine Metal kernels.
        if (l.exps_gate.gguf_type) {
            auto act = qwen4_moe_gu_kq(x, ids, l.exps_gate, l.exps_up);
            return qwen4_moe_down_combine_kq(act, ids, wts, l.exps_down, mx::multiply(sh_down, sh_w));
        }

        // MLX mxfp4 / affine 4-bit repacked to M5 NAX: zero-overhead coalesced MoE for both decode and prefill.
        if (l.exps_gate.nax_words && l.exps_up.nax_words && l.exps_down.nax_words) {
            if (n > 8 && n * topk >= 64) {
                return qwen4_moe_nax_prefill(x, ids, wts, l.exps_gate, l.exps_up, l.exps_down, sh_down, sh_w);
            }
            auto act = qwen4_moe_nax_gu(x, ids, l.exps_gate, l.exps_up);
            return qwen4_moe_nax_down_combine(act, ids, wts, l.exps_down, sh_down, sh_w);
        }

        // MLX mxfp4 / affine 4-bit: fused q4dot16 decode (n <= 8), MT=32 direct NAX prefill (n > 8), fallback gather_qmm.
        if (n <= 8 && l.exps_gate.bits == 4 && l.exps_up.bits == 4 && l.exps_down.bits == 4 &&
            expert_ff == 512 && hidden % 512 == 0) {
            auto act = qwen4_moe_gu(x, ids, l.exps_gate, l.exps_up);
            return qwen4_moe_down_combine(act, ids, wts, l.exps_down, sh_down, sh_w);
        }
        if (n > 8 && n * topk >= 64 && l.exps_gate.bits == 4 && l.exps_up.bits == 4 && l.exps_down.bits == 4 &&
            !l.exps_gate.gguf_type && expert_ff % 64 == 0 && hidden % 128 == 0 && experts <= 256 && m5_matrix_unit()) {
            return qwen4_moe_mlx_prefill(x, ids, wts, l.exps_gate, l.exps_up, l.exps_down, sh_down, sh_w);
        }
        auto sh_out = mx::multiply(sh_down, sh_w);

        auto x_qmm = mx::astype(x, mx::bfloat16);
        auto qmm = [&](const Qwen4ExpertBank& m, const mx::array& in, const mx::array& idx, bool sorted) {
            std::optional<mx::array> lhs;
            if (!sorted && n == 1) lhs = FloatxExperts::zero_rows(topk);
            return mx::gather_qmm(in, m.weight, *m.scales, m.biases, lhs, idx,
                                  true, m.group, m.bits, m.mode, std::nullopt, sorted);
        };
        mx::array routed_out = mx::array(0.0f);
        if (n * topk >= 64) {
            ExpertGroups grp(ids);
            auto gx = grp.gather(x_qmm, topk);
            auto act = mx::astype(silu(qmm(l.exps_gate, gx, grp.ids, true)) * qmm(l.exps_up, gx, grp.ids, true), mx::bfloat16);
            auto dn = grp.scatter(mx::astype(qmm(l.exps_down, act, grp.ids, true), mx::float32), n, topk);
            routed_out = mx::sum(mx::multiply(dn, mx::reshape(wts, {n, topk, 1})), 1);
        } else {
            auto xr = mx::reshape(x_qmm, {n, 1, 1, hidden});
            auto g = mx::squeeze(qmm(l.exps_gate, xr, ids, false), 2);
            auto u = mx::squeeze(qmm(l.exps_up, xr, ids, false), 2);
            auto act = mx::astype(silu(g) * u, mx::bfloat16);
            auto dn = mx::astype(mx::squeeze(qmm(l.exps_down, mx::expand_dims(act, 2), ids, false), 2), mx::float32);
            routed_out = mx::sum(mx::multiply(dn, mx::reshape(wts, {n, topk, 1})), 1);
        }
        return mx::add(routed_out, sh_out);
    }

    mx::array forward(std::span<const uint32_t> tokens, bool all_logits) {
        const auto t0 = std::chrono::steady_clock::now();
        if (tokens.empty() || tokens.size() > size_t(context - pos))
            throw std::invalid_argument("qwen4 MLX: token batch exceeds remaining context");
        const int n = int(tokens.size());
        auto tok_arr = device_ids ? *device_ids : mx::array(tokens.data(), {n}, mx::uint32);
        std::vector<uint32_t> host_tokens;
        if (device_ids) {
            mx::eval(tok_arr);
            host_tokens.resize(size_t(n));
            for (int i = 0; i < n; ++i) host_tokens[size_t(i)] = tok_arr.data<uint32_t>()[i];
        } else {
            host_tokens.assign(tokens.begin(), tokens.end());
        }

        static const bool env_stages = tqllm::debug_on("stageprof");
        const bool st_prof = stage_profiling || env_stages;
        auto add_stage = [&](const char* k, const auto& arr, std::chrono::steady_clock::time_point& ts) {
            if (!st_prof) return;
            mx::eval(arr);
            const auto now = std::chrono::steady_clock::now();
            stages[k] += std::chrono::duration<double, std::milli>(now - ts).count();
            ts = now;
        };
        if (st_prof) stages.clear();
        auto ts = t0;
        auto emb = embed_ids(tok_arr, host_tokens);
        auto residual = mx::contiguous(mx::broadcast_to(mx::reshape(emb, {n, 1, hidden}), {n, hc, hidden}));
        add_stage("embed", residual, ts);

        std::optional<mx::array> an;
        for (int l = 0; l < layers; ++l) {
            if (ple && ple->layer == l) {
                residual = run_ple(l, residual, host_tokens, caches[size_t(l)]);
                add_stage("ple", residual, ts);
                an.reset();
            }
            auto& c = caches[size_t(l)];
            const auto& w = lw[size_t(l)];

            if (!an) an = qwen4_hc_norm(residual, w.hc_attn_norm, eps);
            mx::array attn_inj(0.0f);
            auto attn_in = hc_mix_step(*an, w.hc_attn_down, w.hc_attn_up, &w.hc_attn_inject, w.hc_attn_di, &attn_inj,
                                       n > 16 && !w.full_attn);
            add_stage("hc_attn", attn_in, ts);
            auto attn_out = w.full_attn ? run_attention(l, attn_in, c, pos)
                                        : run_gdn(l, attn_in, c, tapes[size_t(l)]);
            add_stage(w.full_attn ? "attn" : "gdn", attn_out, ts);
            auto [res_mid, fn] = qwen4_hc_combine_norm(residual, attn_out, attn_inj, w.hc_ffn_norm, eps);
            residual = std::move(res_mid);
            add_stage("hc_attn_comb", residual, ts);

            mx::array ffn_inj(0.0f);
            auto ffn_in = hc_mix_step(fn, w.hc_ffn_down, w.hc_ffn_up, &w.hc_ffn_inject, w.hc_ffn_di, &ffn_inj, n > 16);
            add_stage("hc_ffn", ffn_in, ts);
            auto ffn_out = run_moe(l, ffn_in);
            add_stage("moe", ffn_out, ts);
            if (l + 1 < layers && (!ple || ple->layer != l + 1)) {
                auto [res_next, next_an] = qwen4_hc_combine_norm(
                    residual, ffn_out, ffn_inj, lw[size_t(l + 1)].hc_attn_norm, eps);
                residual = std::move(res_next);
                an = std::move(next_an);
            } else {
                residual = qwen4_hc_combine(residual, ffn_out, ffn_inj);
                an.reset();
            }
            add_stage("hc_ffn_comb", residual, ts);

            if (!st_prof && ((l & 3) == 3 || l == layers - 1)) mx::async_eval(residual);
        }

        pos += n;
        if (mtp) last_hidden = residual;
        const auto t1 = std::chrono::steady_clock::now();
        auto res_rows = all_logits ? residual : tail_slice(residual, 0, n - 1, n);
        auto on = qwen4_hc_norm(res_rows, out_hc_norm, eps);
        auto h_out = hc_mix_step(on, out_hc_down, out_hc_up, nullptr, std::nullopt, nullptr);
        add_stage("hc_out", h_out, ts);
        auto logits = qwen4_linear(lm_head, h_out);
        if (n > 16) {
            std::vector<mx::array> evals;
            evals.reserve(1 + size_t(layers) * 5);
            evals.push_back(logits);
            for (int l = 0; l < layers; ++l) {
                if (kv_index[size_t(l)]) evals.push_back(*kv_index[size_t(l)]);
                if (kv_blocks[size_t(l)]) evals.push_back(*kv_blocks[size_t(l)]);
                const auto& c = caches[size_t(l)];
                if (c.conv) evals.push_back(*c.conv);
                if (c.state) evals.push_back(*c.state);
                if (c.ple_conv) evals.push_back(*c.ple_conv);
            }
            mx::eval(evals);
        } else {
            mx::eval(logits);
        }
        add_stage("lm_head", logits, ts);
        if (env_stages) {
            std::fprintf(stderr, "QWEN4_STAGES n=%d pos=%d", n, pos);
            for (const auto& [k, v] : stages) std::fprintf(stderr, " %s=%.2f", k.c_str(), v);
            std::fprintf(stderr, " total=%.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const auto t2 = std::chrono::steady_clock::now();
        times = {std::chrono::duration<double, std::milli>(t1 - t0).count(),
                 std::chrono::duration<double, std::milli>(t2 - t1).count()};
        return logits;
    }

    mx::array mtp_step_hidden(const mx::array& emb, const mx::array& h_rows) {
        const int n = emb.shape(0);
        auto en = qwen4_hc_norm(mx::reshape(emb, {n, 1, hidden}), mx::reshape(mtp->enorm, {1, hidden}), eps);
        auto en_b = mx::broadcast_to(en, {n, hc, hidden});
        auto hn = qwen4_hc_norm(h_rows, mtp->hnorm, eps);
        auto cat = mx::reshape(mx::concatenate({en_b, hn}, -1), {n * hc, 2 * hidden});
        auto residual = mx::reshape(qwen4_linear(mtp->eh_proj, cat), {n, hc, hidden});

        const int ml = layers;
        auto& mc = caches[size_t(ml)];
        const auto& mw = lw[size_t(ml)];
        auto an = qwen4_hc_norm(residual, mw.hc_attn_norm, eps);
        mx::array attn_inj(0.0f);
        auto attn_in = hc_mix_step(an, mw.hc_attn_down, mw.hc_attn_up, &mw.hc_attn_inject, mw.hc_attn_di, &attn_inj);
        auto attn_out = run_attention(ml, attn_in, mc, mc.kv_len);
        residual = qwen4_hc_combine(residual, attn_out, attn_inj);

        auto fn = qwen4_hc_norm(residual, mw.hc_ffn_norm, eps);
        mx::array ffn_inj(0.0f);
        auto ffn_in = hc_mix_step(fn, mw.hc_ffn_down, mw.hc_ffn_up, &mw.hc_ffn_inject, mw.hc_ffn_di, &ffn_inj, n > 16);
        auto ffn_out = run_moe(ml, ffn_in);
        return qwen4_hc_combine(residual, ffn_out, ffn_inj);
    }

    std::pair<mx::array, mx::array> mtp_head_arg(const mx::array& h_last, bool need_prob = false) const {
        auto hn_out = qwen4_hc_norm(h_last, mtp->hc_head_norm, eps);
        auto h_out = hc_mix_step(hn_out, mtp->hc_head_down, mtp->hc_head_up, nullptr, std::nullopt, nullptr);
        auto logits = qwen4_linear(draft_lm_head ? *draft_lm_head : lm_head, h_out);
        auto best = mx::astype(mx::argmax(logits, -1), mx::uint32);
        auto tok = draft_vocab_ids ? mx::take(*draft_vocab_ids, best, 0) : best;
        if (!need_prob) return {std::move(tok), mx::zeros({1}, mx::float32)};
        auto f = mx::astype(logits, mx::float32);
        auto mxv = mx::squeeze(mx::max(f, -1, true), -1);
        auto prob = mx::exp(mx::subtract(mxv, mx::logsumexp(f, -1)));
        return {std::move(tok), std::move(prob)};
    }

    void mtp_prefill(std::span<const uint32_t> tokens, const mx::array& h_rows) {
        if (!mtp || tokens.empty() || h_rows.ndim() != 3 || h_rows.shape(0) != int(tokens.size()) ||
            h_rows.shape(1) != hc || h_rows.shape(2) != hidden)
            throw std::invalid_argument("qwen4 MLX: invalid MTP inputs");
        const int n = int(tokens.size());
        std::vector<uint32_t> host_tokens(tokens.begin(), tokens.end());
        auto emb = embed_ids(mx::array(host_tokens.data(), {n}, mx::uint32), host_tokens);
        auto residual = mtp_step_hidden(emb, h_rows);
        mtp_h = tail_slice(residual, 0, n - 1, n);
        mx::async_eval(*mtp_h);
    }

    uint32_t mtp_advance(std::span<const uint32_t> tokens, const mx::array& h_rows) {
        return mtp_advance_drafts(tokens, h_rows, 1)[0];
    }

    std::vector<uint32_t> mtp_advance_drafts(std::span<const uint32_t> tokens, const mx::array& h_rows,
                                               int count, std::vector<float>* probs = nullptr) {
        if (!mtp || tokens.empty() || h_rows.ndim() != 3 || h_rows.shape(0) != int(tokens.size()) ||
            h_rows.shape(1) != hc || h_rows.shape(2) != hidden)
            throw std::invalid_argument("qwen4 MLX: invalid MTP inputs");
        if (count <= 0) { mtp_prefill(tokens, h_rows); if (probs) probs->clear(); return {}; }
        const bool wp = probs != nullptr;
        const int n = int(tokens.size());
        std::vector<uint32_t> host_tokens(tokens.begin(), tokens.end());
        auto emb = embed_ids(mx::array(host_tokens.data(), {n}, mx::uint32), host_tokens);
        auto cur_h = tail_slice(mtp_step_hidden(emb, h_rows), 0, n - 1, n);
        auto [cur_tok, cur_p] = mtp_head_arg(cur_h, wp);
        if (count == 1) {
            mtp_h = cur_h;
            if (wp) {
                mx::eval(cur_tok, cur_p, *mtp_h);
                probs->assign(1, cur_p.item<float>());
            } else {
                mx::eval(cur_tok, *mtp_h);
            }
            return {cur_tok.item<uint32_t>()};
        }
        return mtp_chain_from_device(cur_tok, cur_p, cur_h, count, probs);
    }

    std::vector<uint32_t> mtp_chain_from_device(mx::array cur_tok, mx::array cur_p, mx::array cur_h,
                                                int count, std::vector<float>* probs) {
        const bool wp = probs != nullptr;
        const int ml = layers;
        const int saved_kv = caches[size_t(ml)].kv_len;
        const int saved_qb = caches[size_t(ml)].qsa_blocks;
        const int saved_qk = qsa_keyed[size_t(ml)];
        if (embed_gguf) {
            if (wp) mx::eval(cur_tok, cur_p, cur_h);
            else mx::eval(cur_tok, cur_h);
            std::vector<uint32_t> out{cur_tok.item<uint32_t>()};
            if (wp) probs->assign(1, cur_p.item<float>());
            for (int i = 1; i < count; ++i) {
                std::vector<uint32_t> one{out.back()};
                cur_h = mtp_step_hidden(embed_gguf->gather(one), cur_h);
                auto [nt, np] = mtp_head_arg(cur_h, wp);
                if (wp) mx::eval(nt, np, cur_h);
                else mx::eval(nt, cur_h);
                out.push_back(nt.item<uint32_t>());
                if (wp) probs->push_back(np.item<float>());
            }
            caches[size_t(ml)].kv_len = saved_kv;
            caches[size_t(ml)].qsa_blocks = saved_qb;
            qsa_keyed[size_t(ml)] = saved_qk;
            mtp_h = cur_h;
            return out;
        }
        std::vector<mx::array> tok_nodes, prob_nodes;
        tok_nodes.reserve(size_t(count));
        tok_nodes.push_back(cur_tok);
        if (wp) { prob_nodes.reserve(size_t(count)); prob_nodes.push_back(cur_p); }
        for (int i = 1; i < count; ++i) {
            cur_h = mtp_step_hidden(gather_matrix_rows(*embed_mlx, cur_tok), cur_h);
            auto [nt, np] = mtp_head_arg(cur_h, wp);
            cur_tok = std::move(nt);
            tok_nodes.push_back(cur_tok);
            if (wp) prob_nodes.push_back(std::move(np));
        }
        caches[size_t(ml)].kv_len = saved_kv;
        caches[size_t(ml)].qsa_blocks = saved_qb;
        qsa_keyed[size_t(ml)] = saved_qk;
        mtp_h = cur_h;
        auto all_toks = tok_nodes.size() == 1 ? tok_nodes[0] : mx::concatenate(tok_nodes, 0);
        if (wp) {
            auto all_probs = prob_nodes.size() == 1 ? prob_nodes[0] : mx::concatenate(prob_nodes, 0);
            mx::eval(all_toks, all_probs);
            const float* pp = all_probs.data<float>();
            probs->assign(pp, pp + count);
        } else {
            mx::eval(all_toks);
        }
        const uint32_t* p = all_toks.data<uint32_t>();
        return std::vector<uint32_t>(p, p + count);
    }

    std::vector<uint32_t> mtp_drafts(uint32_t d1, int count) {
        if (count <= 0) return {};
        if (count == 1 || !mtp || !mtp_h) return {d1};
        if (embed_gguf) {
            const int ml = layers;
            const int saved_kv = caches[size_t(ml)].kv_len;
            const int saved_qb = caches[size_t(ml)].qsa_blocks;
            const int saved_qk = qsa_keyed[size_t(ml)];
            std::vector<uint32_t> out{d1};
            mx::array cur_h = *mtp_h;
            for (int i = 1; i < count; ++i) {
                std::vector<uint32_t> one{out.back()};
                cur_h = mtp_step_hidden(embed_gguf->gather(one), cur_h);
                auto [nt, _] = mtp_head_arg(cur_h, false);
                mx::eval(nt, cur_h);
                out.push_back(nt.item<uint32_t>());
            }
            caches[size_t(ml)].kv_len = saved_kv;
            caches[size_t(ml)].qsa_blocks = saved_qb;
            qsa_keyed[size_t(ml)] = saved_qk;
            mtp_h = cur_h;
            return out;
        }
        const int ml = layers;
        const int saved_kv = caches[size_t(ml)].kv_len;
        const int saved_qb = caches[size_t(ml)].qsa_blocks;
        const int saved_qk = qsa_keyed[size_t(ml)];
        mx::array cur_h = *mtp_h;
        mx::array cur_tok = mx::array(&d1, {1}, mx::uint32);
        std::vector<mx::array> tok_nodes;
        tok_nodes.reserve(size_t(count - 1));
        for (int i = 1; i < count; ++i) {
            cur_h = mtp_step_hidden(gather_matrix_rows(*embed_mlx, cur_tok), cur_h);
            auto [nt, _] = mtp_head_arg(cur_h, false);
            cur_tok = std::move(nt);
            tok_nodes.push_back(cur_tok);
        }
        caches[size_t(ml)].kv_len = saved_kv;
        caches[size_t(ml)].qsa_blocks = saved_qb;
        qsa_keyed[size_t(ml)] = saved_qk;
        mtp_h = cur_h;
        auto all_toks = tok_nodes.size() == 1 ? tok_nodes[0] : mx::concatenate(tok_nodes, 0);
        mx::eval(all_toks);
        std::vector<uint32_t> out;
        out.reserve(size_t(count));
        out.push_back(d1);
        const uint32_t* p = all_toks.data<uint32_t>();
        out.insert(out.end(), p, p + (count - 1));
        return out;
    }

    void eval_model_arrays() const {
        std::vector<mx::array> all;
        auto push_mat = [&](const Qwen4Matrix& m) {
            all.push_back(m.weight);
            if (m.scales) all.push_back(*m.scales);
            if (m.biases) all.push_back(*m.biases);
            if (m.nax) {
                all.push_back(m.nax->words);
                all.push_back(m.nax->high);
                all.push_back(m.nax->scales);
                all.push_back(m.nax->biases);
            }
            if (m.gguf) {
                std::visit([&](const auto& v) {
                    using T = std::decay_t<decltype(v)>;
                    if constexpr (std::is_same_v<T, mx::array>) all.push_back(v);
                    else if constexpr (std::is_same_v<T, Tq3Weights>) { all.push_back(v.planes); all.push_back(v.scales); }
                    else if constexpr (std::is_same_v<T, Tq4Weights>) { all.push_back(v.codes); all.push_back(v.scales); }
                    else if constexpr (std::is_same_v<T, AffineWeights>) {
                        all.push_back(v.blocks); all.push_back(v.scales); all.push_back(v.biases);
                    } else all.push_back(v.blocks);
                }, *m.gguf);
            }
        };
        auto push_opt_mat = [&](const std::optional<Qwen4Matrix>& m) { if (m) push_mat(*m); };
        auto push_bank = [&](const Qwen4ExpertBank& b) {
            all.push_back(b.weight);
            if (b.scales) all.push_back(*b.scales);
            if (b.biases) all.push_back(*b.biases);
        };
        push_opt_mat(embed_mlx);
        push_mat(lm_head);
        push_mat(out_hc_down);
        push_mat(out_hc_up);
        all.push_back(out_hc_norm);
        if (mtp) {
            push_mat(mtp->eh_proj);
            push_mat(mtp->hc_head_down);
            push_mat(mtp->hc_head_up);
            all.push_back(mtp->enorm);
            all.push_back(mtp->hnorm);
            all.push_back(mtp->hc_head_norm);
        }
        if (ple) {
            push_opt_mat(ple->table_mlx);
            push_mat(ple->key_proj);
            push_mat(ple->value_proj);
            all.push_back(ple->norm_key);
            all.push_back(ple->norm_query);
            all.push_back(ple->norm_conv);
            all.push_back(ple->conv1d);
        }
        for (const auto& l : lw) {
            all.push_back(l.hc_attn_norm);
            all.push_back(l.hc_ffn_norm);
            push_mat(l.hc_attn_down); push_mat(l.hc_attn_up); push_mat(l.hc_attn_inject);
            push_mat(l.hc_ffn_down); push_mat(l.hc_ffn_up); push_mat(l.hc_ffn_inject);
            push_opt_mat(l.hc_attn_di); push_opt_mat(l.hc_ffn_di);
            push_opt_mat(l.attn_q); push_opt_mat(l.attn_k); push_opt_mat(l.attn_v);
            push_opt_mat(l.attn_o); push_opt_mat(l.attn_qkv_packed);
            if (l.attn_q_norm) all.push_back(*l.attn_q_norm);
            if (l.attn_k_norm) all.push_back(*l.attn_k_norm);
            if (l.qsa) {
                all.push_back(l.qsa->w); all.push_back(l.qsa->q_norm);
                all.push_back(l.qsa->k_norm); all.push_back(l.qsa->block_norm);
            }
            push_opt_mat(l.gdn_qkv); push_opt_mat(l.gdn_z); push_opt_mat(l.gdn_a); push_opt_mat(l.gdn_b);
            push_opt_mat(l.gdn_out); push_opt_mat(l.gdn_qkvz_packed); push_opt_mat(l.gdn_ab_packed);
            if (l.gdn_conv1d) all.push_back(*l.gdn_conv1d);
            if (l.gdn_a_neg) all.push_back(*l.gdn_a_neg);
            if (l.gdn_dt_bias) all.push_back(*l.gdn_dt_bias);
            if (l.gdn_norm) all.push_back(*l.gdn_norm);
            if (l.gdn_ab_fp32) all.push_back(*l.gdn_ab_fp32);
            push_mat(l.router);
            push_mat(l.shared_gate_inp); push_mat(l.shared_gate); push_mat(l.shared_up); push_mat(l.shared_down);
            push_opt_mat(l.router_sh_packed); push_opt_mat(l.shared_gu_packed);
            push_bank(l.exps_gate); push_bank(l.exps_up); push_bank(l.exps_down);
        }
        if (!all.empty()) mx::eval(all);
        mx::synchronize();
    }

    size_t qsa_row_bytes() const {
        size_t cnt = 0;
        for (const auto& l : lw) if (l.qsa) ++cnt;
        return cnt * kQsaDim * (2 + 4 / kQsaBlock);
    }
};

struct Qwen4::Snapshot::State {
    const void* owner = nullptr;
    uint64_t epoch = 0, revision = 0;
    int pos = 0;
    std::vector<Cache> caches;
    std::vector<int32_t> ple_tokens;
    std::optional<mx::array> last_hidden, mtp_h;
};

struct Qwen4::Verification::State {
    const void* owner = nullptr;
    uint64_t epoch = 0, revision = 0;
    int start = 0, count = 0;
    std::vector<Cache> before, after;
    std::vector<PrefixTape> tapes;
    std::vector<int32_t> ple_before, ple_after;
    std::vector<int32_t> parents;
    std::optional<mx::array> hidden;
};

Qwen4::Qwen4(const std::string& path, int context) : impl_(std::make_unique<Impl>(path, context)) {}
Qwen4::~Qwen4() = default;

mlx::core::array Qwen4::forward(std::span<const uint32_t> tokens, bool all_logits) {
    return impl_->forward(tokens, all_logits);
}

void Qwen4::reset() {
    ++impl_->epoch;
    ++impl_->revision;
    impl_->pos = 0;
    impl_->last_hidden.reset();
    impl_->mtp_h.reset();
    for (auto& c : impl_->caches) c = Cache{};
    for (auto& t : impl_->tapes) t = PrefixTape{};
    std::fill(impl_->qsa_keyed.begin(), impl_->qsa_keyed.end(), 0);
    if (impl_->ple_hist) impl_->ple_hist->reset();
}

void Qwen4::release_kv() {
    if (impl_->pos != 0) throw std::invalid_argument("qwen4 MLX: release_kv requires reset");
    for (auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_kscale, &impl_->kv_vscale, &impl_->kv_index, &impl_->kv_blocks})
        for (auto& a : *kv) a.reset();
}

void Qwen4::reserve_kv(int rows) { impl_->kv_reserve = std::max(0, rows); }

void Qwen4::kv_format(KvTier tier) {
    if (tier != KvTier::Bf16) throw std::invalid_argument("qwen4 MLX: currently supports BF16 KV");
    impl_->kv_tier = tier;
}
KvTier Qwen4::kv_format() const { return impl_->kv_tier; }

static size_t q4_system_available_memory() {
#ifdef __APPLE__
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &n) != KERN_SUCCESS) return 0;
    return available_memory(vm.free_count, vm.inactive_count, vm.speculative_count, vm.purgeable_count, vm.external_page_count) * size_t(vm_kernel_page_size);
#else
    return 0;
#endif
}

KvBudget Qwen4::kv_budget(int prefill_chunk) const {
    KvBudget b;
    size_t held = 0;
    for (const auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_kscale, &impl_->kv_vscale, &impl_->kv_index, &impl_->kv_blocks})
        for (const auto& a : *kv) if (a) held += a->nbytes();
    const size_t active = mx::get_active_memory();
    b.in_use = active > held ? active - held : 0;
    b.working_set = usable_working_set(std::get<size_t>(mx::device_info(mx::Device::gpu).at("max_recommended_working_set_size")),
                                       active, q4_system_available_memory());
    b.transient = (size_t(4096) << 20) + size_t(prefill_chunk) * size_t(impl_->hidden) * 40;
    return b;
}

KvTier Qwen4::choose_kv_format(int rows, int prefill_chunk, size_t other_row_bytes) const {
    KvBudget b = kv_budget(prefill_chunk);
    b.in_use += size_t(rows) * (other_row_bytes + impl_->qsa_row_bytes());
    return choose_kv_tier(rows, attention_layers(), impl_->kvheads, impl_->hd, b);
}

KvPlan Qwen4::plan_kv_format(int prompt_rows, int answer_rows, int prefill_chunk, size_t far_row_bytes) const {
    const int rows = prompt_rows + answer_rows + 16;
    const size_t lean = (size_t(512) << 20) + size_t(prefill_chunk) * size_t(impl_->hidden) * 40;
    return plan_kv(rows, attention_layers(), impl_->kvheads, impl_->hd, kv_budget(prefill_chunk),
                   far_row_bytes + impl_->qsa_row_bytes(), lean, request_kv_first(prompt_rows, answer_rows, impl_->exact));
}

bool Qwen4::exact() const { return impl_->exact; }
void Qwen4::set_exact(bool on) { impl_->exact = on; }
void Qwen4::qsa_from(int keys) { impl_->qsa_min = keys >= 0 ? keys : kQsaFrom; }
bool Qwen4::qsa_prefix_ready(int position, int rows) const {
    if (impl_->qsa_min == 0 || rows < impl_->qsa_min) return true;
    for (size_t l = 0; l < impl_->lw.size(); ++l)
        if (impl_->lw[l].qsa && impl_->qsa_keyed[l] < position) return false;
    return true;
}

Qwen4::Snapshot Qwen4::checkpoint() const {
    std::vector<int32_t> pt = impl_->ple_hist ? impl_->ple_hist->tokens() : std::vector<int32_t>{};
    Snapshot s;
    s.state_ = std::make_shared<Snapshot::State>(Snapshot::State{
        impl_.get(), impl_->epoch, impl_->revision, impl_->pos, impl_->caches, std::move(pt),
        impl_->last_hidden, impl_->mtp_h});
    return s;
}

Qwen4::Snapshot Qwen4::checkpoint_state() const {
    settle();
    return checkpoint();
}

void Qwen4::settle() const {
    std::vector<mx::array> all;
    for (const auto& c : impl_->caches) {
        if (c.conv) all.push_back(*c.conv);
        if (c.state) all.push_back(*c.state);
        if (c.ple_conv) all.push_back(*c.ple_conv);
    }
    for (const auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_index, &impl_->kv_blocks})
        for (const auto& a : *kv) if (a) all.push_back(*a);
    if (!all.empty()) mx::eval(all);
    mx::synchronize();
}

void Qwen4::restore(const Snapshot& snapshot) {
    if (!snapshot.state_ || snapshot.state_->owner != impl_.get() || snapshot.state_->epoch != impl_->epoch)
        throw std::invalid_argument("qwen4 MLX: invalid snapshot");
    impl_->pos = snapshot.state_->pos;
    impl_->caches = snapshot.state_->caches;
    impl_->last_hidden = snapshot.state_->last_hidden;
    impl_->mtp_h = snapshot.state_->mtp_h;
    if (impl_->ple_hist) impl_->ple_hist->assign(snapshot.state_->ple_tokens);
    ++impl_->revision;
}

mx::array Qwen4::verify(std::span<const uint32_t> tokens, Verification& batch) {
    if (tokens.empty() || tokens.size() > 32) throw std::invalid_argument("qwen4 MLX: verify takes 1..32 tokens");
    batch.state_.reset();
    const auto before = checkpoint();
    impl_->capture_prefix = true;
    for (auto& t : impl_->tapes) t = PrefixTape{};
    try {
        auto logits = impl_->forward(tokens, true);
        std::vector<int32_t> pa = impl_->ple_hist ? impl_->ple_hist->tokens() : std::vector<int32_t>{};
        batch.state_ = std::make_shared<Verification::State>(Verification::State{
            impl_.get(), impl_->epoch, impl_->revision, before.state_->pos, int(tokens.size()),
            before.state_->caches, impl_->caches, impl_->tapes, before.state_->ple_tokens, std::move(pa),
            impl_->tree ? impl_->tree->host_parents : std::vector<int32_t>{}, impl_->last_hidden});
        impl_->capture_prefix = false;
        for (auto& t : impl_->tapes) t = PrefixTape{};
        return logits;
    } catch (...) {
        impl_->capture_prefix = false;
        for (auto& t : impl_->tapes) t = PrefixTape{};
        restore(before);
        throw;
    }
}

mx::array Qwen4::verify_device(const mx::array& ids, Verification& batch) {
    if (ids.ndim() != 1 || ids.dtype() != mx::uint32 || ids.shape(0)<1 || ids.shape(0)>32)
        throw std::invalid_argument("qwen4 MLX: device verify needs uint32 ids [1..32]");
    const std::vector<uint32_t> placeholder(size_t(ids.shape(0)), 0u);
    impl_->device_ids = ids;
    try {
        auto out = verify(placeholder, batch);
        impl_->device_ids.reset();
        return out;
    } catch (...) { impl_->device_ids.reset(); throw; }
}

mx::array Qwen4::verify_tree_device(const mx::array& ids, const std::vector<int32_t>& parents, Verification& batch) {
    const int n = ids.ndim() == 1 ? ids.shape(0) : 0;
    if (n < 1 || n > 32 || int(parents.size()) != n || parents[0] != -1)
        throw std::invalid_argument("qwen4 MLX: tree verify needs 1..32 rows with root -1");
    std::vector<int32_t> depth(size_t(n), 0);
    std::vector<uint8_t> visible(size_t(n) * size_t(n), 0);
    for (int t = 0; t < n; ++t) {
        if (t > 0 && (parents[size_t(t)] < 0 || parents[size_t(t)] >= t))
            throw std::invalid_argument("qwen4 MLX: tree parent must precede row");
        depth[size_t(t)] = t ? depth[size_t(parents[size_t(t)])] + 1 : 0;
        for (int a = t; a >= 0; a = a ? parents[size_t(a)] : -1) visible[size_t(t) * n + a] = 1;
    }
    impl_->tree = Impl::TreeRows{mx::array(parents.data(), {n}, mx::int32),
                                 mx::array(depth.data(), {n}, mx::int32),
                                 mx::astype(mx::array(visible.data(), {n, n}, mx::uint8), mx::bool_),
                                 parents};
    try { auto out = verify_device(ids, batch); impl_->tree.reset(); return out; }
    catch (...) { impl_->tree.reset(); throw; }
}

mx::array Qwen4::verify_tree_device(const mx::array& ids, const mx::array& parents, const mx::array& depth,
                                    const mx::array& visible, Verification& batch) {
    const int n = ids.ndim() == 1 ? ids.shape(0) : 0;
    if (n < 1 || n > 32 || parents.shape() != mx::Shape{n} || depth.shape() != mx::Shape{n} ||
        visible.shape() != mx::Shape{n, n})
        throw std::invalid_argument("qwen4 MLX: invalid device tree tensor shapes");
    impl_->tree = Impl::TreeRows{mx::contiguous(parents), depth, visible, {}};
    try { auto out = verify_device(ids, batch); impl_->tree.reset(); return out; }
    catch (...) { impl_->tree.reset(); throw; }
}

void Qwen4::accept_prefix(const Verification& batch, size_t count) {
    const auto* s = batch.state_.get();
    if (!s || s->owner != impl_.get() || s->epoch != impl_->epoch || s->revision != impl_->revision ||
        count > size_t(s->count) || impl_->pos != s->start + s->count)
        throw std::invalid_argument("qwen4 MLX: stale verification or invalid accept count");
    auto caches = count ? s->after : s->before;
    if (count && count < size_t(s->count)) {
        for (int l = 0; l < impl_->layers; ++l) {
            auto& c = caches[size_t(l)];
            const auto& tape = s->tapes[size_t(l)];
            if (impl_->ple && impl_->ple->layer == l && tape.ple_prev && tape.ple_rows) {
                const int hist = (impl_->ple->kernel - 1) * impl_->ple->hash.ngram;
                auto joined = mx::concatenate({*tape.ple_prev, mx::slice(*tape.ple_rows, {0, 0}, {int(count), tape.ple_rows->shape(1)})}, 0);
                c.ple_conv = mx::contiguous(tail_slice(joined, 0, int(count), int(count) + hist));
            }
            if (impl_->lw[size_t(l)].full_attn) {
                c.kv_len = s->start + int(count);
            } else if (tape.conv_rows && tape.deltas) {
                auto joined = mx::concatenate({*tape.conv_prev, mx::slice(*tape.conv_rows, {0, 0}, {int(count), tape.conv_rows->shape(1)})}, 0);
                c.conv = mx::contiguous(tail_slice(joined, 0, int(count), int(count) + impl_->conv - 1));
                c.state = gdn_replay_prefix(mx::slice(*tape.keys, {0, 0, 0, 0}, {1, int(count), impl_->kh, impl_->dk}),
                                            mx::slice(*tape.decay, {0, 0, 0}, {1, int(count), impl_->vh}),
                                            mx::slice(*tape.deltas, {0, 0, 0}, {int(count), impl_->vh, impl_->dv}),
                                            s->before[size_t(l)].state, int(count));
            }
        }
    }
    if (impl_->mtp && size_t(impl_->layers) < caches.size()) caches[size_t(impl_->layers)] = impl_->caches[size_t(impl_->layers)];
    impl_->caches = std::move(caches);
    impl_->pos = s->start + int(count);
    if (impl_->ple_hist) {
        std::vector<int32_t> kept = s->ple_before;
        for (size_t i = 0; i < count; ++i) kept.push_back(s->ple_after[s->ple_before.size() + i]);
        impl_->ple_hist->assign(std::move(kept));
    }
    ++impl_->revision;
}

void Qwen4::accept_path(const Verification& batch, const std::vector<int32_t>& rows, const std::vector<int32_t>* tree_parents) {
    const auto* s = batch.state_.get();
    const int count = int(rows.size());
    if (!s || s->owner != impl_.get() || s->epoch != impl_->epoch || s->revision != impl_->revision ||
        count < 1 || count > s->count || impl_->pos != s->start + s->count || rows[0] != 0)
        throw std::invalid_argument("qwen4 MLX: stale verification or invalid path");
    const auto& parents = s->parents.empty() && tree_parents ? *tree_parents : s->parents;
    bool chain = true;
    for (int i = 1; i < count; ++i) {
        const int parent = parents.empty() ? rows[i] - 1 : parents[size_t(rows[i])];
        if (rows[i] <= 0 || rows[i] >= s->count || parent != rows[i - 1])
            throw std::invalid_argument("qwen4 MLX: invalid tree path");
        chain = chain && rows[i] == i;
    }
    if (chain) { accept_prefix(batch, size_t(count)); return; }
    const auto index = mx::array(rows.data(), {count}, mx::int32);
    auto caches = s->after;
    for (int l = 0; l < impl_->layers; ++l) {
        auto& c = caches[size_t(l)];
        const auto& tape = s->tapes[size_t(l)];
        if (impl_->ple && impl_->ple->layer == l && tape.ple_prev && tape.ple_rows) {
            const int hist = (impl_->ple->kernel - 1) * impl_->ple->hash.ngram;
            auto joined = mx::concatenate({*tape.ple_prev, mx::take(*tape.ple_rows, index, 0)}, 0);
            c.ple_conv = mx::contiguous(tail_slice(joined, 0, count, count + hist));
        }
        if (impl_->lw[size_t(l)].full_attn) {
            for (auto* kv : {&impl_->kv_keys[size_t(l)], &impl_->kv_values[size_t(l)], &impl_->kv_index[size_t(l)]}) {
                if (!*kv) continue;
                auto& a = **kv;
                auto moved = mx::take(mx::slice(a, {0, 0, s->start, 0}, {1, a.shape(1), s->start + s->count, a.shape(3)}), index, 2);
                a = mx::slice_update(a, moved, {0, 0, s->start, 0}, {1, a.shape(1), s->start + count, a.shape(3)});
            }
            c.kv_len = s->start + count;
        } else {
            auto joined = mx::concatenate({*tape.conv_prev, mx::take(*tape.conv_rows, index, 0)}, 0);
            c.conv = mx::contiguous(tail_slice(joined, 0, count, count + impl_->conv - 1));
            c.state = gdn_replay_prefix(mx::take(*tape.keys, index, 1), mx::take(*tape.decay, index, 1),
                                        mx::take(*tape.deltas, index, 0), s->before[size_t(l)].state, count);
        }
    }
    if (impl_->mtp && size_t(impl_->layers) < caches.size()) caches[size_t(impl_->layers)] = impl_->caches[size_t(impl_->layers)];
    impl_->caches = std::move(caches);
    impl_->pos = s->start + count;
    if (impl_->ple_hist) {
        std::vector<int32_t> kept = s->ple_before;
        for (int r : rows) kept.push_back(s->ple_after[s->ple_before.size() + size_t(r)]);
        impl_->ple_hist->assign(std::move(kept));
    }
    ++impl_->revision;
}

mx::array Qwen4::embed_tokens(std::span<const uint32_t> tokens) const {
    std::vector<uint32_t> ht(tokens.begin(), tokens.end());
    return impl_->embed_ids(mx::array(tokens.data(), {int(tokens.size())}, mx::uint32), ht);
}

mx::array Qwen4::embed_device(const mx::array& ids) const {
    if (impl_->embed_gguf) {
        mx::eval(ids);
        std::vector<uint32_t> ht(size_t(ids.size()));
        for (size_t i = 0; i < ht.size(); ++i) ht[i] = ids.data<uint32_t>()[i];
        return impl_->embed_gguf->gather(ht);
    }
    return impl_->gather_matrix_rows(*impl_->embed_mlx, ids);
}

int Qwen4::attention_layers() const {
    int cnt = 0;
    for (const auto& l : impl_->lw) if (l.full_attn) ++cnt;
    return cnt;
}
int Qwen4::kv_heads() const { return impl_->kvheads; }
int Qwen4::q_heads() const { return impl_->heads; }
int Qwen4::head_dim() const { return impl_->hd; }
int Qwen4::context() const { return impl_->context; }
int Qwen4::hidden_size() const { return impl_->hidden; }
int Qwen4::layer_count() const { return impl_->layers; }
int Qwen4::position() const { return impl_->pos; }
int Qwen4::vocabulary() const { return impl_->vocab; }
uint32_t Qwen4::eos_token_id() const { return impl_->eos_id; }
std::string Qwen4::architecture() const { return "qwen4exp"; }

bool Qwen4::has_mtp() const { return impl_->mtp.has_value(); }
void Qwen4::load_mtp(const std::string& path) { impl_->load_mtp(path); }
void Qwen4::load_draft_vocab(const std::string& path) { impl_->load_draft_vocab(path); }
bool Qwen4::has_draft_vocab() const { return impl_->draft_lm_head.has_value(); }
mx::array Qwen4::last_hidden() const {
    if (!impl_->last_hidden) throw std::runtime_error("qwen4 MLX: no saved hidden states");
    return *impl_->last_hidden;
}
mx::array Qwen4::verify_hidden(const Verification& batch, size_t count) const {
    const auto* s = batch.state_.get();
    if (!s || !s->hidden || count == 0 || count > size_t(s->count))
        throw std::invalid_argument("qwen4 MLX: invalid verify_hidden count");
    return tail_slice(*s->hidden, 0, 0, int(count));
}
void Qwen4::mtp_prefill(std::span<const uint32_t> tokens, const mx::array& h_rows) {
    impl_->mtp_prefill(tokens, h_rows);
}
uint32_t Qwen4::mtp_advance(std::span<const uint32_t> tokens, const mx::array& h_rows) {
    return impl_->mtp_advance(tokens, h_rows);
}
std::vector<uint32_t> Qwen4::mtp_drafts(uint32_t d1, int count) {
    return impl_->mtp_drafts(d1, count);
}
std::vector<uint32_t> Qwen4::mtp_advance_drafts(std::span<const uint32_t> tokens, const mx::array& h_rows,
                                                   int count, std::vector<float>* probs) {
    return impl_->mtp_advance_drafts(tokens, h_rows, count, probs);
}
void Qwen4::profile(bool enabled) { impl_->profiling = enabled; }
void Qwen4::profile_stages(bool enabled) { impl_->stage_profiling = enabled; }
const std::map<std::string, double>& Qwen4::stage_timings() const { return impl_->stages; }
std::pair<double, double> Qwen4::timings() const { return impl_->times; }

}  // namespace tqllm::mlx_backend
