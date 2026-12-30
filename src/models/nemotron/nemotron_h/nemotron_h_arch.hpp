#pragma once
// Nemotron-H / Nemotron-H MoE (Mamba-2 + MoE + NoPE GQA + Dense MLP) GGUF metadata parser,
// per-layer layout decoder, tensor shape contract validator, and memory/tier budget planner.
#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

enum class NemotronHVariant {
    Unknown,
    Nano30B_A3B,     // 52 trunk layers, 128 experts top-6, hidden 2688
    Super120B_A12B,  // 88 trunk layers (+ optional MTP), 512 experts top-22, latent 1024, hidden 4096
    Dense8B,         // 52 trunk layers, dense
    Dense9B,         // 56 trunk layers, dense
    Dense47B,        // 98 trunk layers, dense
    Dense56B,        // 118 trunk layers, dense
    MoEGeneric,
    DenseGeneric,
};

enum class NemotronHLayerType {
    Mamba2,     // 'M': Mamba-2 SSM layer (head_count_kv == 0, feed_forward_length == 0)
    MoE,        // 'E': Sparse MoE layer with shared expert and squared-ReLU (head_count_kv == 0, ff > 0, n_expert > 0)
    Attention,  // 'A': NoPE GQA attention layer (head_count_kv > 0, feed_forward_length == 0)
    DenseMlp,   // '-': Dense squared-ReLU MLP layer (head_count_kv == 0, ff > 0, n_expert == 0)
    MtpFolded,  // 'P': Trailing NextN/MTP block carrying both NoPE attention and MoE sub-layers
};

struct NemotronHTensorSpec {
    std::string name;
    std::vector<uint64_t> ne;      // canonical GGUF shape (ne[0] contiguous)
    std::vector<uint64_t> alt_ne;  // optional alternate valid shape (empty if none)
    bool required = true;
};

struct NemotronHHparams {
    std::string arch;  // "nemotron_h" or "nemotron_h_moe"
    NemotronHVariant variant = NemotronHVariant::Unknown;

    uint32_t vocab_size = 131072;
    uint32_t context_length = 1048576;
    uint32_t n_layer_all = 0;    // n_layer_trunk + n_layer_nextn
    uint32_t n_layer_trunk = 0;  // main decoder blocks
    uint32_t n_layer_nextn = 0;  // trailing folded MTP blocks
    uint32_t n_embd = 0;

    // Attention params (NoPE GQA; head counts are per-layer, 0 on non-attention layers)
    uint32_t n_embd_head_k = 0;
    uint32_t n_embd_head_v = 0;
    float f_norm_rms_eps = 1e-5f;
    float f_norm_eps = 1e-5f;
    float f_attention_scale = 0.0f;  // 0 => 1 / sqrt(n_embd_head_k)

    std::vector<uint32_t> n_head;
    std::vector<uint32_t> n_head_kv;
    std::vector<uint32_t> n_ff;
    std::vector<NemotronHLayerType> layer_types;

    // Mamba-2 SSM params (ssm.time_step_rank carries mamba_num_heads in GGUF)
    uint32_t ssm_d_conv = 0;
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;
    uint32_t ssm_n_head = 0;
    uint32_t ssm_n_group = 0;
    uint32_t ssm_head_dim = 0;  // ssm_d_inner / ssm_n_head

    // MoE params (populated for nemotron_h_moe)
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_expert_shared = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_ff_shexp = 0;
    uint32_t moe_latent_size = 0;
    uint32_t expert_group_count = 1;
    bool expert_weights_norm = true;
    float expert_weights_scale = 1.0f;

    // Trunk layer counts by type
    uint32_t n_mamba_layers = 0;
    uint32_t n_attn_layers = 0;
    uint32_t n_moe_layers = 0;
    uint32_t n_mlp_layers = 0;

    bool is_moe() const { return n_expert > 0; }
    bool has_latent_moe() const { return moe_latent_size > 0; }
    bool has_mtp() const { return n_layer_nextn > 0; }
    uint32_t moe_input_dim() const { return moe_latent_size > 0 ? moe_latent_size : n_embd; }
    uint32_t ssm_conv_channels() const { return ssm_d_inner + 2u * ssm_n_group * ssm_d_state; }
    uint32_t ssm_in_proj_dim() const { return 2u * ssm_d_inner + 2u * ssm_n_group * ssm_d_state + ssm_n_head; }

    NemotronHLayerType layer_type(uint32_t layer) const;
    std::string pattern_string() const;
};

struct NemotronHMemoryBudget {
    uint64_t conv_state_bytes_per_slot = 0;
    uint64_t ssm_state_bytes_per_slot = 0;
    uint64_t mamba_state_bytes_per_slot = 0;  // O(1) w.r.t. context length
    uint64_t attn_kv_bytes_per_slot = 0;      // sparse GQA KV across attention layers only
    uint64_t total_state_bytes = 0;           // slots * (mamba_state + attn_kv)

    uint64_t resident_non_expert_bytes = 0;
    uint64_t routed_expert_bytes = 0;
    uint64_t total_weight_bytes = 0;
    uint64_t active_weights_per_token_bytes = 0;
};

struct NemotronHTierPlan {
    std::string tier_name;
    uint64_t vram_budget_bytes = 0;
    uint64_t margin_bytes = 0;
    uint64_t required_resident_bytes = 0;
    bool fits_full_vram = false;
    bool fits_with_expert_bank = false;
    uint64_t expert_bank_vram_bytes = 0;
    uint32_t resident_experts_per_moe_layer = 0;
};

bool nemotron_h_is_arch(const std::string & arch);
bool is_nemotron_h_gguf(const std::string & path);
NemotronHVariant nemotron_h_detect_variant(const NemotronHHparams & hp);
const char * nemotron_h_variant_name(NemotronHVariant v);
char nemotron_h_layer_char(NemotronHLayerType t);

// Parses nemotron_h.* or nemotron_h_moe.* GGUF metadata into validated NemotronHHparams.
NemotronHHparams nemotron_h_parse_hparams(const GgufFile & gguf);

// Returns expected GGUF tensor inventory (name, canonical shape, optional alternate shape, required flag).
std::vector<NemotronHTensorSpec> nemotron_h_tensor_inventory(const NemotronHHparams & hp, bool include_mtp = true);

// Validates metadata hparams, required tensor presence, and (when validate_shapes is true) tensor shapes.
void nemotron_h_validate_gguf(const GgufFile & gguf, bool validate_shapes = true, bool include_mtp = true);

// Analytical memory & state-size budget from parsed hparams and average weight bit-width.
NemotronHMemoryBudget nemotron_h_memory_budget(
    const NemotronHHparams & hp,
    uint32_t context_len,
    uint32_t slots = 1,
    double bits_per_weight = 4.5,
    uint32_t kv_elem_bytes = 2,
    uint32_t conv_elem_bytes = 4,
    uint32_t ssm_elem_bytes = 4,
    bool include_mtp_kv = false);

// Exact weight byte accounting from an opened GgufFile plus analytical recurrent/KV state sizing.
NemotronHMemoryBudget nemotron_h_memory_budget_from_gguf(
    const GgufFile & gguf,
    uint32_t context_len,
    uint32_t slots = 1,
    uint32_t kv_elem_bytes = 2,
    uint32_t conv_elem_bytes = 4,
    uint32_t ssm_elem_bytes = 4,
    bool include_mtp_kv = false);

// Evaluates residency / expert-bank fit for a given device memory tier.
NemotronHTierPlan nemotron_h_plan_tier(
    const NemotronHHparams & hp,
    const NemotronHMemoryBudget & budget,
    const std::string & tier_name,
    uint64_t vram_budget_bytes,
    uint64_t margin_bytes);

struct ChspTargetContract;

// Build the canonical CHSP hydration contract for a loaded Nemotron-H checkpoint.
ChspTargetContract nemotron_h_build_chsp_contract(const NemotronHHparams & hp, uint32_t context_len);

// Standard tier matrix: 16 GB, 24 GB, GB10 128 GB, Mac 64 GB, Mac 128 GB.
std::vector<NemotronHTierPlan> nemotron_h_default_tier_plans(
    const NemotronHHparams & hp,
    const NemotronHMemoryBudget & budget);

}  // namespace tqllm
