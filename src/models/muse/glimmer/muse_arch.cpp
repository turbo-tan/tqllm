#include "muse_arch.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tqllm {

namespace {

std::string blk_name(uint32_t layer, const char * suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

uint32_t req_u32(const GgufFile & gguf, const std::string & key) {
    const double v = gguf.num(key);
    if (!std::isfinite(v) || v < 0.0) {
        throw std::runtime_error("muse: invalid uint32 value for " + key);
    }
    return static_cast<uint32_t>(v);
}

uint32_t opt_u32(const GgufFile & gguf, const std::string & key, uint32_t fallback) {
    return gguf.has(key) ? req_u32(gguf, key) : fallback;
}

float req_f32(const GgufFile & gguf, const std::string & key) {
    const double v = gguf.num(key);
    if (!std::isfinite(v)) {
        throw std::runtime_error("muse: non-finite float value for " + key);
    }
    return static_cast<float>(v);
}

float opt_f32(const GgufFile & gguf, const std::string & key, float fallback) {
    return gguf.has(key) ? req_f32(gguf, key) : fallback;
}

// Mirrors llama_hparams::set_swa_pattern(period, dense_first=false):
// layers 0..period-2 are sliding window, layer period-1 is global full attention.
std::vector<bool> parse_swa_pattern(const GgufFile & gguf, const std::string & prefix, uint32_t n_layer, bool required) {
    const std::string key = prefix + "attention.sliding_window_pattern";
    auto it = gguf.kv.find(key);
    if (it == gguf.kv.end()) {
        if (required) {
            throw std::runtime_error("muse: missing " + key);
        }
        // llama.cpp muse-glimmer defaults swa_period = 4 (3 SWA + 1 global).
        std::vector<bool> pat(n_layer, false);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pat[i] = (i % 4u) < 3u;
        }
        return pat;
    }
    std::vector<bool> pat(n_layer, false);
    if (!it->second.arr.empty()) {
        if (it->second.arr.size() != n_layer) {
            throw std::runtime_error("muse: sliding_window_pattern length mismatch");
        }
        for (uint32_t i = 0; i < n_layer; ++i) {
            pat[i] = it->second.arr[i] != 0.0;
        }
        return pat;
    }
    const double raw = it->second.num;
    if (!std::isfinite(raw) || raw < 1.0) {
        throw std::runtime_error("muse: sliding_window_pattern period must be >= 1");
    }
    const uint32_t period = static_cast<uint32_t>(raw);
    for (uint32_t i = 0; i < n_layer; ++i) {
        pat[i] = (i % period) < (period - 1u);
    }
    return pat;
}

uint32_t parse_vocab_size(const GgufFile & gguf, const std::string & prefix) {
    const std::string key = prefix + "vocab_size";
    if (gguf.has(key)) {
        return req_u32(gguf, key);
    }
    auto tok_it = gguf.kv.find("tokenizer.ggml.tokens");
    if (tok_it != gguf.kv.end() && !tok_it->second.strs.empty()) {
        return static_cast<uint32_t>(tok_it->second.strs.size());
    }
    auto emb_it = gguf.tensors.find("token_embd.weight");
    if (emb_it != gguf.tensors.end() && emb_it->second.ne.size() >= 2) {
        return static_cast<uint32_t>(emb_it->second.ne[1]);
    }
    throw std::runtime_error("muse: cannot determine vocab_size from metadata or token_embd.weight");
}

MuseVisionMeta parse_vision_meta(const GgufFile & gguf) {
    MuseVisionMeta vm;
    auto proj_it = gguf.kv.find("clip.projector_type");
    if (proj_it != gguf.kv.end() && !proj_it->second.str.empty()) {
        vm.projector_type = proj_it->second.str;
        vm.has_vision = true;
    }
    if (gguf.has("clip.has_vision_encoder")) {
        vm.has_vision = vm.has_vision || (gguf.num("clip.has_vision_encoder") != 0.0);
    }
    if (vm.has_vision) {
        vm.layer_norm_eps = opt_f32(gguf, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
        vm.spatial_merge_size = opt_u32(gguf, "clip.vision.spatial_merge_size", 0);
        vm.patch_size = opt_u32(gguf, "clip.vision.patch_size", 0);
        vm.patch_temporal = opt_u32(gguf, "clip.vision.patch_temporal", 2);
        vm.sparse_factor = opt_u32(gguf, "clip.vision.sparse_factor", 4);
    }
    return vm;
}

uint32_t align_up_64(uint32_t v) {
    return (v + 63u) & ~63u;
}

}  // namespace

bool is_muse_gguf_arch(const std::string & arch) {
    return arch == "muse-glimmer" || arch == "muse-spark";
}

bool is_muse_gguf(const std::string & path) {
    return is_muse_gguf_arch(gguf_architecture(path));
}

bool MuseHparams::is_swa(uint32_t layer) const {
    if (layer >= n_layer || layer >= is_swa_layer.size()) {
        throw std::out_of_range("muse: layer index out of range");
    }
    return is_swa_layer[layer];
}

uint32_t MuseHparams::swa_layer_count() const {
    uint32_t count = 0;
    for (bool swa : is_swa_layer) {
        if (swa) {
            ++count;
        }
    }
    return count;
}

uint32_t MuseHparams::global_layer_count() const {
    return n_layer - swa_layer_count();
}

float MuseHparams::attn_scale() const {
    return 1.0f / std::sqrt(static_cast<float>(n_embd_head_k));
}

MuseVariant muse_detect_variant(MuseArchKind kind, uint32_t n_layer) {
    if (kind == MuseArchKind::Glimmer && n_layer == 52) {
        return MuseVariant::Glimmer30B;
    }
    if (kind == MuseArchKind::Spark && n_layer == 62) {
        return MuseVariant::Spark816B_A42B;
    }
    return MuseVariant::Unknown;
}

const char * muse_variant_name(MuseVariant v) {
    switch (v) {
        case MuseVariant::Glimmer30B: return "muse-glimmer-30b";
        case MuseVariant::Spark816B_A42B: return "muse-spark-816b-a42b";
        case MuseVariant::Unknown:
        default: return "muse-unknown";
    }
}

MuseHparams muse_parse_hparams(const GgufFile & gguf) {
    const std::string arch = gguf.str("general.architecture");
    if (!is_muse_gguf_arch(arch)) {
        throw std::runtime_error("muse: unexpected architecture '" + arch + "'");
    }

    MuseHparams hp;
    hp.arch_name = arch;
    hp.arch_kind = (arch == "muse-spark") ? MuseArchKind::Spark : MuseArchKind::Glimmer;
    const std::string prefix = arch + ".";

    hp.n_layer = req_u32(gguf, prefix + "block_count");
    if (hp.n_layer == 0) {
        throw std::runtime_error("muse: block_count must be > 0");
    }

    hp.vocab_size = parse_vocab_size(gguf, prefix);
    if (hp.vocab_size == 0) {
        throw std::runtime_error("muse: vocab_size must be > 0");
    }

    hp.n_ctx = opt_u32(gguf, prefix + "context_length", 131072);
    if (hp.n_ctx == 0) {
        throw std::runtime_error("muse: context_length must be > 0");
    }

    hp.n_embd = req_u32(gguf, prefix + "embedding_length");
    hp.n_head = req_u32(gguf, prefix + "attention.head_count");
    hp.n_head_kv = req_u32(gguf, prefix + "attention.head_count_kv");

    if (hp.n_embd == 0 || hp.n_head == 0 || hp.n_head_kv == 0) {
        throw std::runtime_error("muse: embedding_length, head_count, and head_count_kv must be > 0");
    }
    if (hp.n_head % hp.n_head_kv != 0) {
        throw std::runtime_error("muse: head_count must be a multiple of head_count_kv");
    }

    const uint32_t default_head_dim = hp.n_embd / hp.n_head;
    hp.n_embd_head_k = opt_u32(gguf, prefix + "attention.key_length", default_head_dim);
    hp.n_embd_head_v = opt_u32(gguf, prefix + "attention.value_length", hp.n_embd_head_k);
    if (hp.n_embd_head_k == 0 || hp.n_embd_head_k != hp.n_embd_head_v) {
        throw std::runtime_error("muse: requires positive key_length == value_length");
    }
    if ((hp.n_embd_head_k % 2u) != 0u) {
        throw std::runtime_error("muse: head_dim must be even for RoPE");
    }

    hp.n_rot = opt_u32(gguf, prefix + "rope.dimension_count", hp.n_embd_head_k);
    if (hp.n_rot == 0 || hp.n_rot > hp.n_embd_head_k || (hp.n_rot % 2u) != 0u) {
        throw std::runtime_error("muse: rope.dimension_count must be even and in [2, head_dim]");
    }

    hp.f_norm_rms_eps = req_f32(gguf, prefix + "attention.layer_norm_rms_epsilon");
    if (!(hp.f_norm_rms_eps > 0.0f)) {
        throw std::runtime_error("muse: layer_norm_rms_epsilon must be > 0");
    }

    if (hp.arch_kind == MuseArchKind::Spark) {
        hp.f_post_norm_eps = req_f32(gguf, prefix + "post_norm_eps");
    } else {
        hp.f_post_norm_eps = opt_f32(gguf, prefix + "post_norm_eps", 1e-8f);
    }
    if (!(hp.f_post_norm_eps > 0.0f)) {
        throw std::runtime_error("muse: post_norm_eps must be > 0");
    }

    hp.n_swa = req_u32(gguf, prefix + "attention.sliding_window");
    hp.is_swa_layer = parse_swa_pattern(gguf, prefix, hp.n_layer, hp.arch_kind == MuseArchKind::Spark);
    if (hp.swa_layer_count() > 0 && hp.n_swa == 0) {
        throw std::runtime_error("muse: sliding_window must be > 0 when SWA layers are present");
    }

    hp.f_logit_scale = req_f32(gguf, prefix + "logit_scale");
    if (!(hp.f_logit_scale > 0.0f)) {
        throw std::runtime_error("muse: logit_scale must be > 0");
    }
    hp.f_final_logit_softcapping = opt_f32(gguf, prefix + "final_logit_softcapping", 0.0f);
    if (hp.f_final_logit_softcapping < 0.0f) {
        throw std::runtime_error("muse: final_logit_softcapping must be >= 0");
    }

    hp.rope_freq_base = opt_f32(gguf, prefix + "rope.freq_base", 10000.0f);
    hp.rope_freq_base_swa = opt_f32(gguf, prefix + "rope.freq_base_swa", hp.rope_freq_base);
    if (hp.swa_layer_count() > 0 && !(hp.rope_freq_base_swa > 1.0f)) {
        throw std::runtime_error("muse: rope.freq_base_swa must be > 1 for SWA layers");
    }
    hp.interleaved_rope = opt_u32(gguf, prefix + "rope.interleaved", 1u) != 0u;

    if (hp.arch_kind == MuseArchKind::Glimmer) {
        hp.n_ff = req_u32(gguf, prefix + "feed_forward_length");
        if (hp.n_ff == 0) {
            throw std::runtime_error("muse: feed_forward_length must be > 0 for muse-glimmer");
        }
    } else {
        hp.n_ff = opt_u32(gguf, prefix + "feed_forward_length", 0);
        hp.moe_latent_size = req_u32(gguf, prefix + "moe_latent_size");
        hp.n_expert = req_u32(gguf, prefix + "expert_count");
        hp.n_expert_used = req_u32(gguf, prefix + "expert_used_count");
        hp.n_ff_exp = req_u32(gguf, prefix + "expert_feed_forward_length");
        hp.expert_weights_scale = opt_f32(gguf, prefix + "expert_weights_scale", 1.0f);
        hp.expert_gating_func = opt_u32(gguf, prefix + "expert_gating_func", 2);
        hp.expert_weights_norm = opt_u32(gguf, prefix + "expert_weights_norm", 1) != 0;
        if (hp.moe_latent_size == 0 || hp.n_expert == 0 || hp.n_expert_used == 0 ||
            hp.n_expert_used > hp.n_expert || hp.n_ff_exp == 0) {
            throw std::runtime_error("muse: invalid MoE hyperparameters for muse-spark");
        }
    }

    hp.vision = parse_vision_meta(gguf);
    hp.variant = muse_detect_variant(hp.arch_kind, hp.n_layer);
    return hp;
}

bool muse_uses_fused_qkv(const GgufFile & gguf, const MuseHparams & hp) {
    if (hp.n_layer == 0) {
        return false;
    }
    return gguf.tensors.find(blk_name(0, "attn_qkv.weight")) != gguf.tensors.end();
}

std::vector<MuseTensorSpec> muse_expected_tensors(const MuseHparams & hp, bool fused_qkv) {
    const uint64_t H = hp.n_embd;
    const uint64_t V = hp.vocab_size;
    const uint64_t HD = hp.n_embd_head_k;
    const uint64_t QD = hp.q_dim();
    const uint64_t KD = hp.kv_dim();

    std::vector<MuseTensorSpec> specs;
    const size_t per_layer = (hp.arch_kind == MuseArchKind::Glimmer ? 14u : 23u) - (fused_qkv ? 2u : 0u);
    specs.reserve(3u + size_t(hp.n_layer) * per_layer);

    specs.push_back({"token_embd.weight", {H, V}});
    specs.push_back({"output_norm.weight", {H}});
    specs.push_back({"output.weight", {H, V}});

    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        specs.push_back({blk_name(i, "attn_norm.weight"), {H}});
        if (fused_qkv) {
            specs.push_back({blk_name(i, "attn_qkv.weight"), {H, QD + 2u * KD}});
        } else {
            specs.push_back({blk_name(i, "attn_q.weight"), {H, QD}});
            specs.push_back({blk_name(i, "attn_k.weight"), {H, KD}});
            specs.push_back({blk_name(i, "attn_v.weight"), {H, KD}});
        }
        specs.push_back({blk_name(i, "attn_output.weight"), {QD, H}});
        specs.push_back({blk_name(i, "attn_q_norm.weight"), {HD}});
        specs.push_back({blk_name(i, "attn_k_norm.weight"), {HD}});
        specs.push_back({blk_name(i, "attn_gate.weight"), {H, QD}});

        if (hp.arch_kind == MuseArchKind::Glimmer) {
            specs.push_back({blk_name(i, "attn_post_norm.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_norm.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_post_norm.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_gate.weight"), {H, hp.n_ff}});
            specs.push_back({blk_name(i, "ffn_up.weight"), {H, hp.n_ff}});
            specs.push_back({blk_name(i, "ffn_down.weight"), {hp.n_ff, H}});
        } else {
            const uint64_t M = hp.moe_latent_size;
            const uint64_t FE = hp.n_ff_exp;
            const uint64_t NE = hp.n_expert;
            specs.push_back({blk_name(i, "attn_resid_alpha.weight"), {H}});
            specs.push_back({blk_name(i, "attn_resid_beta.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_norm.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_post_norm.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_resid_alpha.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_resid_beta.weight"), {H}});
            specs.push_back({blk_name(i, "ffn_gate_inp.weight"), {H, NE}});
            specs.push_back({blk_name(i, "ffn_exp_probs_b.bias"), {NE}});
            specs.push_back({blk_name(i, "ffn_latent_down.weight"), {H, M}});
            specs.push_back({blk_name(i, "ffn_latent_up.weight"), {M, H}});
            specs.push_back({blk_name(i, "ffn_pre_exp_norm.weight"), {M}});
            specs.push_back({blk_name(i, "ffn_post_exp_norm.weight"), {M}});
            specs.push_back({blk_name(i, "ffn_gate_exps.weight"), {M, FE, NE}});
            specs.push_back({blk_name(i, "ffn_up_exps.weight"), {M, FE, NE}});
            specs.push_back({blk_name(i, "ffn_down_exps.weight"), {FE, M, NE}});
        }
    }
    return specs;
}

std::vector<std::string> muse_required_tensors(const MuseHparams & hp, bool fused_qkv) {
    const auto specs = muse_expected_tensors(hp, fused_qkv);
    std::vector<std::string> names;
    names.reserve(specs.size());
    for (const auto & s : specs) {
        names.push_back(s.name);
    }
    return names;
}

void muse_validate_gguf(const GgufFile & gguf) {
    const MuseHparams hp = muse_parse_hparams(gguf);
    const bool fused_qkv = muse_uses_fused_qkv(gguf, hp);
    const auto specs = muse_expected_tensors(hp, fused_qkv);
    auto find_tensor = [&](const std::string & name) {
        auto it = gguf.tensors.find(name);
        if (it != gguf.tensors.end()) return it;
        const auto p1 = name.find("attn_post_norm.weight");
        if (p1 != std::string::npos) {
            std::string alt = name;
            alt.replace(p1, 21, "post_attention_norm.weight");
            it = gguf.tensors.find(alt);
            if (it != gguf.tensors.end()) return it;
        }
        const auto p2 = name.find("ffn_post_norm.weight");
        if (p2 != std::string::npos) {
            std::string alt = name;
            alt.replace(p2, 20, "post_ffw_norm.weight");
            it = gguf.tensors.find(alt);
            if (it != gguf.tensors.end()) return it;
        }
        return gguf.tensors.end();
    };
    for (const auto & spec : specs) {
        auto it = find_tensor(spec.name);
        if (it == gguf.tensors.end()) {
            throw std::runtime_error("muse: missing required tensor " + spec.name);
        }
        if (it->second.ne != spec.ne) {
            throw std::runtime_error("muse: tensor " + spec.name + " has unexpected shape " +
                                     gguf_shape_string(it->second));
        }
    }
    // Reject mixed fused + unfused QKV checkpoints that would silently alias weights.
    if (fused_qkv) {
        for (uint32_t i = 0; i < hp.n_layer; ++i) {
            if (gguf.tensors.count(blk_name(i, "attn_q.weight")) ||
                gguf.tensors.count(blk_name(i, "attn_k.weight")) ||
                gguf.tensors.count(blk_name(i, "attn_v.weight"))) {
                throw std::runtime_error("muse: layer " + std::to_string(i) + " mixes fused attn_qkv with separate Q/K/V");
            }
        }
    }
}

uint64_t muse_text_param_count(const MuseHparams & hp) {
    const uint64_t H = hp.n_embd;
    const uint64_t V = hp.vocab_size;
    const uint64_t HD = hp.n_embd_head_k;
    const uint64_t QD = hp.q_dim();
    const uint64_t KD = hp.kv_dim();

    const uint64_t global_params = 2u * H * V + H;
    const uint64_t attn_per_layer = H * QD + 2u * H * KD + QD * H + H * QD + 2u * HD;
    uint64_t ffn_per_layer = 0;
    uint64_t norm_per_layer = 0;
    if (hp.arch_kind == MuseArchKind::Glimmer) {
        ffn_per_layer = 3u * H * hp.n_ff;
        norm_per_layer = 4u * H;
    } else {
        const uint64_t M = hp.moe_latent_size;
        const uint64_t FE = hp.n_ff_exp;
        const uint64_t NE = hp.n_expert;
        ffn_per_layer = H * NE + NE + 2u * H * M + 3u * M * FE * NE;
        norm_per_layer = 7u * H + 2u * M;
    }
    return global_params + uint64_t(hp.n_layer) * (attn_per_layer + ffn_per_layer + norm_per_layer);
}

uint64_t muse_estimate_weights_bytes(const MuseHparams & hp, double main_bpw, double embd_head_bpw) {
    if (!(main_bpw > 0.0) || !(embd_head_bpw > 0.0)) {
        throw std::invalid_argument("muse: bits-per-weight must be positive");
    }
    const uint64_t H = hp.n_embd;
    const uint64_t V = hp.vocab_size;
    const uint64_t embd_head_params = 2u * H * V;
    const uint64_t total_params = muse_text_param_count(hp);
    const uint64_t main_params = total_params > embd_head_params ? (total_params - embd_head_params) : 0u;
    const double bytes = (double(embd_head_params) * embd_head_bpw + double(main_params) * main_bpw) / 8.0;
    return static_cast<uint64_t>(std::ceil(bytes));
}

uint64_t muse_gguf_weights_bytes(const GgufFile & gguf) {
    uint64_t total = 0;
    for (const auto & kv : gguf.tensors) {
        total += kv.second.bytes;
    }
    return total;
}

uint32_t muse_swa_ring_size(uint32_t n_swa, uint32_t context, uint32_t max_batch) {
    if (n_swa == 0 || context == 0) {
        return context;
    }
    const uint32_t needed = align_up_64(n_swa + max_batch + 64u);
    return std::min(context, needed);
}

MuseMemoryPlan muse_plan_memory(
    const MuseHparams & hp,
    uint64_t weight_bytes,
    uint32_t context,
    uint32_t slots,
    uint32_t kv_bytes_per_elem,
    bool swa_ring_buffer,
    uint64_t mmproj_bytes) {
    if (context == 0 || slots == 0 || kv_bytes_per_elem == 0) {
        throw std::invalid_argument("muse: context, slots, and kv_bytes_per_elem must be positive");
    }

    MuseMemoryPlan plan;
    plan.weight_bytes = weight_bytes;
    plan.mmproj_bytes = mmproj_bytes;

    const uint32_t n_swa_layers = hp.swa_layer_count();
    const uint32_t n_global_layers = hp.global_layer_count();
    const uint32_t swa_pos = swa_ring_buffer ? muse_swa_ring_size(hp.n_swa, context) : context;
    plan.swa_ring_positions = swa_pos;

    // 2 tensors (K and V) per position per layer per slot.
    const uint64_t kv_pos_bytes = 2u * uint64_t(hp.kv_dim()) * uint64_t(kv_bytes_per_elem);
    plan.kv_bytes_swa = uint64_t(slots) * uint64_t(n_swa_layers) * uint64_t(swa_pos) * kv_pos_bytes;
    plan.kv_bytes_global = uint64_t(slots) * uint64_t(n_global_layers) * uint64_t(context) * kv_pos_bytes;
    plan.kv_bytes_total = plan.kv_bytes_swa + plan.kv_bytes_global;

    // Conservative activation + prefill chunk scratch (64-token chunk in BF16 + FP32 logits + partial buffers).
    constexpr uint64_t kPrefillRows = 64u;
    const uint64_t H = hp.n_embd;
    const uint64_t QD = hp.q_dim();
    const uint64_t KD = hp.kv_dim();
    const uint64_t FF = hp.arch_kind == MuseArchKind::Glimmer ? uint64_t(hp.n_ff) : uint64_t(hp.n_ff_exp);
    const uint64_t act_bf16 = kPrefillRows * (3u * H + 3u * QD + 2u * KD + 3u * FF) * 2u;
    const uint64_t logits_f32 = uint64_t(hp.vocab_size) * 4u;
    const uint64_t overhead = 256u * 1024u * 1024u;  // cuBLAS workspace + runtime overhead
    plan.activation_scratch_bytes = act_bf16 + logits_f32 + overhead;

    plan.total_bytes = plan.weight_bytes + plan.kv_bytes_total + plan.activation_scratch_bytes + plan.mmproj_bytes;

    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
    struct TierDef {
        const char * name;
        uint64_t total;
        uint64_t usable;
    };
    const TierDef defs[] = {
        {"16gb_5060ti", 16u * GiB, (15155ull * 1024ull * 1024ull)},  // ~14.8 GiB usable VRAM
        {"24gb_3090",   24u * GiB, (23040ull * 1024ull * 1024ull)},  // ~22.5 GiB usable VRAM
        {"gb10_128gb", 128u * GiB, 112u * GiB},                      // unified memory w/ OS reserve
        {"mac_48gb",    48u * GiB,  36u * GiB},                      // Metal wired-memory ceiling
        {"mac_128gb",  128u * GiB,  96u * GiB},                      // Metal wired-memory ceiling
    };
    plan.tiers.reserve(5);
    for (const auto & d : defs) {
        MuseTierFit fit;
        fit.name = d.name;
        fit.total_bytes = d.total;
        fit.usable_bytes = d.usable;
        fit.fits = plan.total_bytes <= d.usable;
        fit.headroom_bytes = static_cast<int64_t>(d.usable) - static_cast<int64_t>(plan.total_bytes);
        plan.tiers.push_back(fit);
    }
    return plan;
}

int muse_dominant_exact_cols(const std::vector<MuseExactColEntry> & entries) {
    constexpr int kMaxCap = 64;
    std::vector<std::pair<int, uint64_t>> buckets;
    buckets.reserve(entries.size());
    uint64_t total_bytes = 0;
    for (const auto & e : entries) {
        if (e.weight_bytes == 0 || e.exact_cols <= 0) {
            continue;
        }
        const int clamped = std::clamp(e.exact_cols, 1, kMaxCap);
        buckets.emplace_back(clamped, e.weight_bytes);
        total_bytes += e.weight_bytes;
    }
    if (total_bytes == 0) {
        return kMaxCap;
    }
    std::sort(buckets.begin(), buckets.end(), [](const auto & a, const auto & b) {
        return a.first < b.first;
    });
    const uint64_t threshold = (total_bytes + 1u) / 2u;
    uint64_t cum = 0;
    for (size_t i = 0; i < buckets.size();) {
        const int ec = buckets[i].first;
        while (i < buckets.size() && buckets[i].first == ec) {
            cum += buckets[i].second;
            ++i;
        }
        if (cum >= threshold) {
            return ec;
        }
    }
    return buckets.back().first;
}

int muse_batch_want_cap(int live_slots, int drafting_slots, int exact_col_cap, int max_drafts_per_slot) {
    const int eff_max = std::max(0, max_drafts_per_slot);
    if (live_slots <= 1 || drafting_slots <= 0) {
        return eff_max;
    }
    const int cap = std::clamp(exact_col_cap, 1, 64);
    if (live_slots >= cap) {
        return 0;
    }
    return std::min(eff_max, std::max(0, (cap - live_slots) / drafting_slots));
}

bool muse_has_native_embed_type(uint32_t t) {
    switch (t) {
        case GGML_TQ3_4S:
        case GGML_Q6_K:
        case GGML_Q8_0:
        case GGML_Q4_K:
        case GGML_Q3_K:
        case GGML_Q5_K:
        case GGML_IQ3_S:
        case GGML_IQ4_XS:
        case GGML_FQ4:
        case GGML_NVFP4G:
        case GGML_BF16:
            return true;
        default:
            return false;
    }
}

const char * muse_embed_type_name(uint32_t t) {
    switch (t) {
        case GGML_TQ3_4S: return "TQ3_4S";
        case GGML_Q6_K: return "Q6_K";
        case GGML_Q8_0: return "Q8_0";
        case GGML_Q4_K: return "Q4_K";
        case GGML_Q3_K: return "Q3_K";
        case GGML_Q5_K: return "Q5_K";
        case GGML_IQ3_S: return "IQ3_S";
        case GGML_IQ4_XS: return "IQ4_XS";
        case GGML_FQ4: return "FQ4";
        case GGML_NVFP4G: return "NVFP4G";
        case GGML_BF16: return "BF16";
        default: return "other";
    }
}

bool muse_should_embed_on_host(int mode, bool integrated, bool can_map_host,
                               uint64_t embd_bytes, uint64_t need_with_embd, uint64_t avail_vram) {
    if (embd_bytes == 0u) {
        return false;
    }
    if (mode > 0) {
        return true;
    }
    if (mode == 0) {
        return false;
    }
    if (integrated || !can_map_host) {
        return false;
    }
    return need_with_embd > avail_vram;
}

bool muse_fits_vram_with_embed_host(int mode, bool integrated, bool can_map_host,
                                    uint64_t embd_bytes, uint64_t need_init_with_embd,
                                    uint64_t need_full_with_embd, uint64_t avail_vram,
                                    uint64_t * est_need_out) {
    if (need_init_with_embd <= avail_vram) {
        if (est_need_out) *est_need_out = need_init_with_embd;
        return true;
    }
    const uint64_t need_full = std::max(need_init_with_embd, need_full_with_embd);
    const bool host_ok = can_map_host && muse_should_embed_on_host(
        mode, integrated, can_map_host, embd_bytes, need_full, avail_vram);
    if (!host_ok) {
        if (est_need_out) *est_need_out = need_init_with_embd;
        return false;
    }
    const uint64_t full_no_embd = (need_full > embd_bytes) ? (need_full - embd_bytes) : 0ULL;
    if (est_need_out) *est_need_out = full_no_embd;
    return full_no_embd <= avail_vram;
}

MuseImagePlan muse_plan_images(int mode, bool integrated, bool can_map_host, bool embed_on_host, uint64_t embd_bytes,
                               uint64_t need, uint64_t draft_bytes, uint64_t image_bytes, uint64_t avail_vram) {
    if (!image_bytes || !draft_bytes) return {embed_on_host, draft_bytes != 0};
    const uint64_t with_both = need + draft_bytes + image_bytes + (embed_on_host ? 0 : embd_bytes);
    if (!embed_on_host && muse_should_embed_on_host(mode, integrated, can_map_host, embd_bytes, with_both, avail_vram))
        return {true, with_both - embd_bytes <= avail_vram};
    return {embed_on_host, with_both <= avail_vram};
}

uint64_t muse_per_gpu_global_kv_bytes(uint64_t global_kv_bf16_bytes, int world,
                                      const std::vector<uint32_t> & rank_global_layers,
                                      uint32_t n_global_layers) {
    if (world <= 1) {
        return global_kv_bf16_bytes;
    }
    if (!rank_global_layers.empty() && n_global_layers > 0u) {
        uint32_t max_gl = 0u;
        for (uint32_t gl : rank_global_layers) {
            max_gl = std::max(max_gl, gl);
        }
        return uint64_t(max_gl) * (global_kv_bf16_bytes / uint64_t(n_global_layers));
    }
    return (global_kv_bf16_bytes + uint64_t(world) - 1u) / uint64_t(world);
}

MuseExactPolicy muse_resolve_exact_policy(bool exact, bool exact_strict,
                                          int prefill_int8, int prefill_fp8,
                                          bool kv_auto_empty, bool vmm_bf16_fits,
                                          bool head_dim_128, uint64_t per_gpu_global_kv_bf16_bytes,
                                          int cc_major) {
    if (exact_strict && !exact) {
        throw std::invalid_argument("muse: exact_strict requires exact=true");
    }
    MuseExactPolicy p{};
    const bool force_q4 = kv_auto_empty && !vmm_bf16_fits && head_dim_128 &&
                          per_gpu_global_kv_bf16_bytes > (4ULL << 30) && cc_major >= 8;
    if (exact && exact_strict && force_q4) {
        throw std::invalid_argument(
            "--exact strict refused automatic global KV downgrade to Q4-g32 (VRAM/VMM insufficient for BF16 KV). "
            "Use a smaller --context, pass -ctk bf16 -ctv bf16, or use --exact on / --exact off");
    }
    p.auto_kv_q4 = force_q4;
    p.warn_auto_kv_q4 = exact && !exact_strict && force_q4;
    p.allow_i8_prefill = (prefill_int8 == 1) || (prefill_int8 < 0 && !exact);
    p.allow_fp8_prefill = (prefill_fp8 == 1) || (prefill_fp8 < 0 && !exact);
    if (!exact) {
        p.allow_nvf4_dyn_a4 = true;
        p.allow_f16acc_gemm = true;
        p.allow_lossy_tp_transport = true;
    }
    return p;
}

}  // namespace tqllm
