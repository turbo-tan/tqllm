#include "gemma4_layout.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tqllm {

namespace {

std::string blk_name(uint32_t layer, const char * suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

std::string expected_shape_string(const std::vector<uint64_t> & ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i) {
        if (i) {
            s += ",";
        }
        s += std::to_string(ne[i]);
    }
    return s + "]";
}

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char * what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::overflow_error(std::string("gemma4: uint64 overflow in ") + what);
    }
    return a * b;
}

uint64_t checked_add_u64(uint64_t a, uint64_t b, const char * what) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        throw std::overflow_error(std::string("gemma4: uint64 overflow in ") + what);
    }
    return a + b;
}

uint64_t tensor_byte_size(const GgufTensor & t, const std::string & name) {
    if (t.bytes > 0) {
        return t.bytes;
    }
    return gguf_tensor_bytes(t.type, t.ne, name);
}

void validate_budget_options(const Gemma4BudgetOptions & opts) {
    if (opts.n_ctx == 0) {
        throw std::runtime_error("gemma4: budget n_ctx must be > 0");
    }
    if (opts.n_slots == 0) {
        throw std::runtime_error("gemma4: budget n_slots must be > 0");
    }
    if (opts.kv_k_bytes_per_elem == 0 || opts.kv_v_bytes_per_elem == 0) {
        throw std::runtime_error("gemma4: budget KV bytes per element must be > 0");
    }
    if (opts.ple_act_bytes_per_elem == 0 || opts.ple_table_bytes_per_elem == 0 || opts.ple_proj_bytes_per_elem == 0) {
        throw std::runtime_error("gemma4: budget PLE bytes per element must be > 0");
    }
}

void add_spec(
    std::vector<Gemma4TensorSpec> & out,
    std::string name,
    std::vector<uint64_t> ne,
    int32_t layer,
    Gemma4TensorRole role,
    bool required
) {
    out.push_back(Gemma4TensorSpec{std::move(name), std::move(ne), layer, role, required});
}

void check_shape(const GgufTensor & t, const Gemma4TensorSpec & spec) {
    if (t.ne != spec.ne) {
        throw std::runtime_error(
            "gemma4: tensor " + spec.name + " shape mismatch: expected " +
            expected_shape_string(spec.ne) + ", got " + gguf_shape_string(t)
        );
    }
}

void forbid_present(const GgufFile & gguf, const std::string & name, const char * reason) {
    if (gguf.tensors.find(name) != gguf.tensors.end()) {
        throw std::runtime_error("gemma4: unexpected tensor " + name + " (" + reason + ")");
    }
}

void account_bytes(Gemma4TensorInventory & inv, const Gemma4TensorSpec & spec, uint64_t bytes) {
    inv.total_weight_bytes = checked_add_u64(inv.total_weight_bytes, bytes, "total_weight_bytes");
    if (spec.name == "per_layer_token_embd.weight") {
        inv.ple_table_bytes = checked_add_u64(inv.ple_table_bytes, bytes, "ple_table_bytes");
    } else if (spec.role == Gemma4TensorRole::PleGlobal || spec.role == Gemma4TensorRole::PleLayer) {
        inv.ple_proj_weight_bytes = checked_add_u64(inv.ple_proj_weight_bytes, bytes, "ple_proj_weight_bytes");
    } else if (spec.role == Gemma4TensorRole::MoeExperts) {
        inv.moe_expert_bytes = checked_add_u64(inv.moe_expert_bytes, bytes, "moe_expert_bytes");
    } else {
        inv.dense_weight_bytes = checked_add_u64(inv.dense_weight_bytes, bytes, "dense_weight_bytes");
    }
}

Gemma4MemoryBudget estimate_budget_impl(
    const Gemma4Hparams & hp,
    const Gemma4BudgetOptions & opts,
    const std::vector<bool> * per_layer_k_eq_v,
    const uint64_t * exact_ple_table_bytes,
    const uint64_t * exact_ple_proj_bytes
) {
    validate_budget_options(opts);

    Gemma4MemoryBudget b;
    const uint64_t swa_tokens = std::min<uint64_t>(opts.n_ctx, hp.n_swa);

    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        if (!hp.has_kv(i)) {
            ++b.kv_shared_layers;
            continue;
        }
        const bool swa = hp.is_swa(i);
        const bool k_eq_v = per_layer_k_eq_v ? (*per_layer_k_eq_v)[i] : (!swa && opts.k_eq_v_global);

        const uint64_t n_kv_h = hp.head_count_kv(i);
        const uint64_t k_bytes = checked_mul_u64(hp.head_dim_k(i), opts.kv_k_bytes_per_elem, "kv_k_bytes");
        const uint64_t v_bytes = k_eq_v ? 0 : checked_mul_u64(hp.head_dim_v(i), opts.kv_v_bytes_per_elem, "kv_v_bytes");
        const uint64_t per_tok_1slot = checked_mul_u64(n_kv_h, checked_add_u64(k_bytes, v_bytes, "kv_head_bytes"), "kv_tok_bytes");

        if (swa) {
            ++b.kv_swa_layers;
            const uint64_t layer_bytes = checked_mul_u64(
                checked_mul_u64(opts.n_slots, swa_tokens, "swa_slot_tokens"),
                per_tok_1slot,
                "kv_swa_layer_bytes"
            );
            b.kv_swa_bytes = checked_add_u64(b.kv_swa_bytes, layer_bytes, "kv_swa_bytes");
        } else {
            ++b.kv_global_layers;
            b.kv_bytes_per_global_token = checked_add_u64(b.kv_bytes_per_global_token, per_tok_1slot, "kv_bytes_per_global_token");
            const uint64_t layer_bytes = checked_mul_u64(
                checked_mul_u64(opts.n_slots, opts.n_ctx, "global_slot_tokens"),
                per_tok_1slot,
                "kv_global_layer_bytes"
            );
            b.kv_global_bytes = checked_add_u64(b.kv_global_bytes, layer_bytes, "kv_global_bytes");
        }
    }

    b.kv_total_bytes = checked_add_u64(b.kv_swa_bytes, b.kv_global_bytes, "kv_total_bytes");

    if (hp.has_ple()) {
        const uint64_t ple_total_dim = checked_mul_u64(hp.n_embd_per_layer, hp.n_layer, "ple_total_dim");
        if (exact_ple_table_bytes) {
            b.ple_table_bytes = *exact_ple_table_bytes;
        } else {
            b.ple_table_bytes = checked_mul_u64(
                checked_mul_u64(ple_total_dim, hp.vocab_size, "ple_table_elems"),
                opts.ple_table_bytes_per_elem,
                "ple_table_bytes"
            );
        }

        if (exact_ple_proj_bytes) {
            b.ple_proj_weight_bytes = *exact_ple_proj_bytes;
        } else {
            // per_layer_model_proj [n_embd, ple_total_dim] + per_layer_proj_norm [n_embd_per_layer]
            // + per-layer inp_gate [n_embd, n_embd_per_layer] + proj [n_embd_per_layer, n_embd] + post_norm [n_embd]
            const uint64_t model_proj = checked_mul_u64(hp.n_embd, ple_total_dim, "ple_model_proj");
            const uint64_t proj_norm = hp.n_embd_per_layer;
            const uint64_t per_layer_gate_proj = checked_mul_u64(
                2,
                checked_mul_u64(hp.n_embd, hp.n_embd_per_layer, "ple_gate_proj"),
                "ple_layer_proj_elems"
            );
            const uint64_t per_layer_elems = checked_add_u64(per_layer_gate_proj, hp.n_embd, "ple_layer_elems");
            const uint64_t all_layer_elems = checked_mul_u64(per_layer_elems, hp.n_layer, "ple_all_layer_elems");
            const uint64_t total_proj_elems = checked_add_u64(
                checked_add_u64(model_proj, proj_norm, "ple_global_proj_elems"),
                all_layer_elems,
                "ple_total_proj_elems"
            );
            b.ple_proj_weight_bytes = checked_mul_u64(total_proj_elems, opts.ple_proj_bytes_per_elem, "ple_proj_weight_bytes");
        }

        // Projected per-layer input scratch: [n_embd_per_layer, n_batch, n_layer]
        b.ple_scratch_bytes = checked_mul_u64(
            checked_mul_u64(ple_total_dim, opts.n_batch, "ple_scratch_elems"),
            opts.ple_act_bytes_per_elem,
            "ple_scratch_bytes"
        );
        b.ple_vram_bytes = opts.ple_table_on_host
            ? b.ple_scratch_bytes
            : checked_add_u64(b.ple_scratch_bytes, b.ple_table_bytes, "ple_vram_bytes");
    }

    b.total_kv_and_ple_vram_bytes = checked_add_u64(b.kv_total_bytes, b.ple_vram_bytes, "total_kv_and_ple_vram_bytes");
    return b;
}

}  // namespace

std::vector<Gemma4TensorSpec> gemma4_expected_tensor_specs(
    const Gemma4Hparams & hp,
    bool fused_moe_gate_up,
    bool include_optional
) {
    std::vector<Gemma4TensorSpec> specs;

    add_spec(specs, "token_embd.weight", {hp.n_embd, hp.vocab_size}, -1, Gemma4TensorRole::Global, true);
    if (include_optional) {
        add_spec(specs, "output.weight", {hp.n_embd, hp.vocab_size}, -1, Gemma4TensorRole::Global, false);
    }
    add_spec(specs, "output_norm.weight", {hp.n_embd}, -1, Gemma4TensorRole::Global, true);
    if (hp.has_global_layers()) {
        add_spec(specs, "rope_freqs.weight", {hp.n_embd_head_k / 2}, -1, Gemma4TensorRole::Global, true);
    }

    if (hp.has_ple()) {
        const uint64_t ple_total = checked_mul_u64(hp.n_embd_per_layer, hp.n_layer, "ple_total_dim");
        add_spec(specs, "per_layer_token_embd.weight", {ple_total, hp.vocab_size}, -1, Gemma4TensorRole::PleGlobal, true);
        add_spec(specs, "per_layer_model_proj.weight", {hp.n_embd, ple_total}, -1, Gemma4TensorRole::PleGlobal, true);
        add_spec(specs, "per_layer_proj_norm.weight", {hp.n_embd_per_layer}, -1, Gemma4TensorRole::PleGlobal, true);
    }

    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        const int32_t lid = static_cast<int32_t>(i);
        const uint64_t d_head = hp.head_dim_k(i);
        const uint64_t n_q = checked_mul_u64(d_head, hp.n_head, "n_q");
        const uint64_t n_kv = checked_mul_u64(d_head, hp.head_count_kv(i), "n_kv");
        const uint64_t n_ff_cur = hp.ff_dim(i);

        add_spec(specs, blk_name(i, "attn_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::Attention, true);
        add_spec(specs, blk_name(i, "attn_q.weight"), {hp.n_embd, n_q}, lid, Gemma4TensorRole::Attention, true);
        add_spec(specs, blk_name(i, "attn_output.weight"), {n_q, hp.n_embd}, lid, Gemma4TensorRole::Attention, true);
        add_spec(specs, blk_name(i, "attn_q_norm.weight"), {d_head}, lid, Gemma4TensorRole::Attention, true);
        add_spec(specs, blk_name(i, "post_attention_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::Attention, true);

        if (hp.has_kv(i)) {
            add_spec(specs, blk_name(i, "attn_k.weight"), {hp.n_embd, n_kv}, lid, Gemma4TensorRole::Attention, true);
            add_spec(specs, blk_name(i, "attn_k_norm.weight"), {d_head}, lid, Gemma4TensorRole::Attention, true);
            if (include_optional) {
                add_spec(specs, blk_name(i, "attn_v.weight"), {hp.n_embd, n_kv}, lid, Gemma4TensorRole::Attention, false);
            }
        }
        if (include_optional) {
            add_spec(specs, blk_name(i, "layer_output_scale.weight"), {1}, lid, Gemma4TensorRole::Attention, false);
        }

        add_spec(specs, blk_name(i, "ffn_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::DenseFfn, true);
        add_spec(specs, blk_name(i, "ffn_gate.weight"), {hp.n_embd, n_ff_cur}, lid, Gemma4TensorRole::DenseFfn, true);
        add_spec(specs, blk_name(i, "ffn_up.weight"), {hp.n_embd, n_ff_cur}, lid, Gemma4TensorRole::DenseFfn, true);
        add_spec(specs, blk_name(i, "ffn_down.weight"), {n_ff_cur, hp.n_embd}, lid, Gemma4TensorRole::DenseFfn, true);
        add_spec(specs, blk_name(i, "post_ffw_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::DenseFfn, true);

        if (hp.has_moe()) {
            add_spec(specs, blk_name(i, "ffn_gate_inp.weight"), {hp.n_embd, hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, true);
            add_spec(specs, blk_name(i, "ffn_gate_inp.scale"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true);
            add_spec(specs, blk_name(i, "pre_ffw_norm_2.weight"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true);
            add_spec(specs, blk_name(i, "post_ffw_norm_1.weight"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true);
            add_spec(specs, blk_name(i, "post_ffw_norm_2.weight"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true);
            if (fused_moe_gate_up) {
                add_spec(
                    specs,
                    blk_name(i, "ffn_gate_up_exps.weight"),
                    {hp.n_embd, checked_mul_u64(hp.n_ff_exp, 2, "n_ff_exp*2"), hp.n_expert},
                    lid,
                    Gemma4TensorRole::MoeExperts,
                    true
                );
            } else {
                add_spec(specs, blk_name(i, "ffn_gate_exps.weight"), {hp.n_embd, hp.n_ff_exp, hp.n_expert}, lid, Gemma4TensorRole::MoeExperts, true);
                add_spec(specs, blk_name(i, "ffn_up_exps.weight"), {hp.n_embd, hp.n_ff_exp, hp.n_expert}, lid, Gemma4TensorRole::MoeExperts, true);
            }
            add_spec(specs, blk_name(i, "ffn_down_exps.weight"), {hp.n_ff_exp, hp.n_embd, hp.n_expert}, lid, Gemma4TensorRole::MoeExperts, true);
            if (include_optional) {
                add_spec(specs, blk_name(i, "ffn_down_exps.scale"), {hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, false);
                if (!fused_moe_gate_up) {
                    add_spec(specs, blk_name(i, "ffn_gate_exps.scale"), {hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, false);
                    add_spec(specs, blk_name(i, "ffn_up_exps.scale"), {hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, false);
                }
            }
        }

        if (hp.has_ple()) {
            add_spec(specs, blk_name(i, "inp_gate.weight"), {hp.n_embd, hp.n_embd_per_layer}, lid, Gemma4TensorRole::PleLayer, true);
            add_spec(specs, blk_name(i, "proj.weight"), {hp.n_embd_per_layer, hp.n_embd}, lid, Gemma4TensorRole::PleLayer, true);
            add_spec(specs, blk_name(i, "post_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::PleLayer, true);
        }
    }

    return specs;
}

Gemma4TensorInventory gemma4_validate_layout(const GgufFile & gguf) {
    Gemma4TensorInventory inv;
    inv.hparams = gemma4_parse_hparams(gguf);
    const Gemma4Hparams & hp = inv.hparams;

    auto require_tensor = [&](const Gemma4TensorSpec & spec) {
        auto it = gguf.tensors.find(spec.name);
        if (it == gguf.tensors.end()) {
            throw std::runtime_error("gemma4: missing required tensor " + spec.name);
        }
        check_shape(it->second, spec);
        account_bytes(inv, spec, tensor_byte_size(it->second, spec.name));
        inv.matched.push_back(spec);
    };

    auto optional_tensor = [&](const Gemma4TensorSpec & spec) -> bool {
        auto it = gguf.tensors.find(spec.name);
        if (it == gguf.tensors.end()) {
            return false;
        }
        check_shape(it->second, spec);
        account_bytes(inv, spec, tensor_byte_size(it->second, spec.name));
        inv.matched.push_back(spec);
        return true;
    };

    require_tensor({"token_embd.weight", {hp.n_embd, hp.vocab_size}, -1, Gemma4TensorRole::Global, true});
    inv.tied_output = !optional_tensor({"output.weight", {hp.n_embd, hp.vocab_size}, -1, Gemma4TensorRole::Global, false});
    require_tensor({"output_norm.weight", {hp.n_embd}, -1, Gemma4TensorRole::Global, true});
    if (hp.has_global_layers()) {
        require_tensor({"rope_freqs.weight", {hp.n_embd_head_k / 2}, -1, Gemma4TensorRole::Global, true});
    }

    if (hp.has_ple()) {
        const uint64_t ple_total = checked_mul_u64(hp.n_embd_per_layer, hp.n_layer, "ple_total_dim");
        require_tensor({"per_layer_token_embd.weight", {ple_total, hp.vocab_size}, -1, Gemma4TensorRole::PleGlobal, true});
        require_tensor({"per_layer_model_proj.weight", {hp.n_embd, ple_total}, -1, Gemma4TensorRole::PleGlobal, true});
        require_tensor({"per_layer_proj_norm.weight", {hp.n_embd_per_layer}, -1, Gemma4TensorRole::PleGlobal, true});
    } else {
        forbid_present(gguf, "per_layer_token_embd.weight", "PLE disabled");
        forbid_present(gguf, "per_layer_model_proj.weight", "PLE disabled");
        forbid_present(gguf, "per_layer_proj_norm.weight", "PLE disabled");
    }

    inv.layers.reserve(hp.n_layer);
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        const int32_t lid = static_cast<int32_t>(i);
        const uint64_t d_head = hp.head_dim_k(i);
        const uint64_t n_q = checked_mul_u64(d_head, hp.n_head, "n_q");
        const uint64_t n_kv = checked_mul_u64(d_head, hp.head_count_kv(i), "n_kv");
        const uint64_t n_ff_cur = hp.ff_dim(i);

        Gemma4LayerLayout lay;
        lay.layer = i;
        lay.is_swa = hp.is_swa(i);
        lay.has_kv = hp.has_kv(i);
        lay.kv_source = hp.kv_source_layer(i);
        lay.has_moe = hp.has_moe();
        lay.has_ple = hp.has_ple();
        lay.head_dim = static_cast<uint32_t>(d_head);
        lay.n_head_kv = hp.head_count_kv(i);
        lay.n_ff = static_cast<uint32_t>(n_ff_cur);

        require_tensor({blk_name(i, "attn_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::Attention, true});
        require_tensor({blk_name(i, "attn_q.weight"), {hp.n_embd, n_q}, lid, Gemma4TensorRole::Attention, true});
        require_tensor({blk_name(i, "attn_output.weight"), {n_q, hp.n_embd}, lid, Gemma4TensorRole::Attention, true});
        require_tensor({blk_name(i, "attn_q_norm.weight"), {d_head}, lid, Gemma4TensorRole::Attention, true});
        require_tensor({blk_name(i, "post_attention_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::Attention, true});

        if (lay.has_kv) {
            require_tensor({blk_name(i, "attn_k.weight"), {hp.n_embd, n_kv}, lid, Gemma4TensorRole::Attention, true});
            require_tensor({blk_name(i, "attn_k_norm.weight"), {d_head}, lid, Gemma4TensorRole::Attention, true});
            const bool has_v = optional_tensor({blk_name(i, "attn_v.weight"), {hp.n_embd, n_kv}, lid, Gemma4TensorRole::Attention, false});
            lay.uses_k_as_v = !has_v;
        } else {
            forbid_present(gguf, blk_name(i, "attn_k.weight"), "shared-KV layer omits attn_k");
            forbid_present(gguf, blk_name(i, "attn_v.weight"), "shared-KV layer omits attn_v");
            forbid_present(gguf, blk_name(i, "attn_k_norm.weight"), "shared-KV layer omits attn_k_norm");
            lay.uses_k_as_v = false;
        }

        lay.has_layer_out_scale = optional_tensor({blk_name(i, "layer_output_scale.weight"), {1}, lid, Gemma4TensorRole::Attention, false});

        require_tensor({blk_name(i, "ffn_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::DenseFfn, true});
        require_tensor({blk_name(i, "ffn_gate.weight"), {hp.n_embd, n_ff_cur}, lid, Gemma4TensorRole::DenseFfn, true});
        require_tensor({blk_name(i, "ffn_up.weight"), {hp.n_embd, n_ff_cur}, lid, Gemma4TensorRole::DenseFfn, true});
        require_tensor({blk_name(i, "ffn_down.weight"), {n_ff_cur, hp.n_embd}, lid, Gemma4TensorRole::DenseFfn, true});
        require_tensor({blk_name(i, "post_ffw_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::DenseFfn, true});

        if (hp.has_moe()) {
            require_tensor({blk_name(i, "ffn_gate_inp.weight"), {hp.n_embd, hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, true});
            require_tensor({blk_name(i, "ffn_gate_inp.scale"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true});
            require_tensor({blk_name(i, "pre_ffw_norm_2.weight"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true});
            require_tensor({blk_name(i, "post_ffw_norm_1.weight"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true});
            require_tensor({blk_name(i, "post_ffw_norm_2.weight"), {hp.n_embd}, lid, Gemma4TensorRole::MoeRouter, true});

            const std::string fused_name = blk_name(i, "ffn_gate_up_exps.weight");
            const std::string gate_name = blk_name(i, "ffn_gate_exps.weight");
            const std::string up_name = blk_name(i, "ffn_up_exps.weight");
            const bool has_fused = gguf.tensors.find(fused_name) != gguf.tensors.end();
            const bool has_gate = gguf.tensors.find(gate_name) != gguf.tensors.end();
            const bool has_up = gguf.tensors.find(up_name) != gguf.tensors.end();

            if (has_fused && (has_gate || has_up)) {
                throw std::runtime_error("gemma4: layer " + std::to_string(i) +
                                         " has both fused ffn_gate_up_exps and split ffn_gate_exps/ffn_up_exps");
            }
            if (has_fused) {
                lay.moe_pack = Gemma4MoePackKind::FusedGateUp;
                require_tensor({
                    fused_name,
                    {hp.n_embd, checked_mul_u64(hp.n_ff_exp, 2, "n_ff_exp*2"), hp.n_expert},
                    lid,
                    Gemma4TensorRole::MoeExperts,
                    true,
                });
            } else if (has_gate || has_up) {
                lay.moe_pack = Gemma4MoePackKind::SplitGateUp;
                require_tensor({gate_name, {hp.n_embd, hp.n_ff_exp, hp.n_expert}, lid, Gemma4TensorRole::MoeExperts, true});
                require_tensor({up_name, {hp.n_embd, hp.n_ff_exp, hp.n_expert}, lid, Gemma4TensorRole::MoeExperts, true});
                optional_tensor({blk_name(i, "ffn_gate_exps.scale"), {hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, false});
                optional_tensor({blk_name(i, "ffn_up_exps.scale"), {hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, false});
            } else {
                throw std::runtime_error("gemma4: layer " + std::to_string(i) +
                                         " missing MoE gate/up experts (expected ffn_gate_up_exps.weight or ffn_gate_exps.weight + ffn_up_exps.weight)");
            }

            require_tensor({blk_name(i, "ffn_down_exps.weight"), {hp.n_ff_exp, hp.n_embd, hp.n_expert}, lid, Gemma4TensorRole::MoeExperts, true});
            optional_tensor({blk_name(i, "ffn_down_exps.scale"), {hp.n_expert}, lid, Gemma4TensorRole::MoeRouter, false});
        } else {
            forbid_present(gguf, blk_name(i, "ffn_gate_inp.weight"), "dense model has no MoE router");
            forbid_present(gguf, blk_name(i, "ffn_gate_inp.scale"), "dense model has no MoE router");
            forbid_present(gguf, blk_name(i, "ffn_gate_up_exps.weight"), "dense model has no MoE experts");
            forbid_present(gguf, blk_name(i, "ffn_gate_exps.weight"), "dense model has no MoE experts");
            forbid_present(gguf, blk_name(i, "ffn_up_exps.weight"), "dense model has no MoE experts");
            forbid_present(gguf, blk_name(i, "ffn_down_exps.weight"), "dense model has no MoE experts");
        }

        if (hp.has_ple()) {
            require_tensor({blk_name(i, "inp_gate.weight"), {hp.n_embd, hp.n_embd_per_layer}, lid, Gemma4TensorRole::PleLayer, true});
            require_tensor({blk_name(i, "proj.weight"), {hp.n_embd_per_layer, hp.n_embd}, lid, Gemma4TensorRole::PleLayer, true});
            require_tensor({blk_name(i, "post_norm.weight"), {hp.n_embd}, lid, Gemma4TensorRole::PleLayer, true});
        } else {
            forbid_present(gguf, blk_name(i, "inp_gate.weight"), "PLE disabled");
            forbid_present(gguf, blk_name(i, "proj.weight"), "PLE disabled");
            forbid_present(gguf, blk_name(i, "post_norm.weight"), "PLE disabled");
        }

        inv.layers.push_back(lay);
    }

    return inv;
}

Gemma4MemoryBudget gemma4_estimate_memory_budget(
    const Gemma4Hparams & hp,
    const Gemma4BudgetOptions & opts
) {
    return estimate_budget_impl(hp, opts, nullptr, nullptr, nullptr);
}

Gemma4MemoryBudget gemma4_estimate_memory_budget(
    const Gemma4TensorInventory & inv,
    const Gemma4BudgetOptions & opts
) {
    if (inv.layers.size() != inv.hparams.n_layer) {
        throw std::runtime_error("gemma4: inventory layer count mismatch");
    }
    std::vector<bool> k_eq_v(inv.layers.size(), false);
    for (size_t i = 0; i < inv.layers.size(); ++i) {
        k_eq_v[i] = inv.layers[i].uses_k_as_v;
    }
    return estimate_budget_impl(inv.hparams, opts, &k_eq_v, &inv.ple_table_bytes, &inv.ple_proj_weight_bytes);
}

}  // namespace tqllm
