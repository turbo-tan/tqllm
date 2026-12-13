#pragma once
// Gemma 4 GGUF tensor inventory, contract validator, and KV-cache / PLE byte-budget planner (pure CPU).
#include "gemma4_arch.hpp"
#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

enum class Gemma4TensorRole {
    Global,
    Attention,
    DenseFfn,
    MoeRouter,
    MoeExperts,
    PleGlobal,
    PleLayer,
};

struct Gemma4TensorSpec {
    std::string name;
    std::vector<uint64_t> ne;  // expected GGUF dims (ne[0] is contiguous)
    int32_t layer = -1;        // -1 for global tensors, 0..n_layer-1 for per-layer tensors
    Gemma4TensorRole role = Gemma4TensorRole::Global;
    bool required = true;
};

enum class Gemma4MoePackKind {
    None,
    FusedGateUp,
    SplitGateUp,
};

struct Gemma4LayerLayout {
    uint32_t layer = 0;
    bool is_swa = false;
    bool has_kv = true;
    uint32_t kv_source = 0;
    bool uses_k_as_v = false;
    bool has_layer_out_scale = false;
    bool has_moe = false;
    Gemma4MoePackKind moe_pack = Gemma4MoePackKind::None;
    bool has_ple = false;
    uint32_t head_dim = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_ff = 0;
};

struct Gemma4TensorInventory {
    Gemma4Hparams hparams;
    bool tied_output = true;
    std::vector<Gemma4LayerLayout> layers;
    std::vector<Gemma4TensorSpec> matched;
    uint64_t total_weight_bytes = 0;
    uint64_t ple_table_bytes = 0;
    uint64_t ple_proj_weight_bytes = 0;
    uint64_t moe_expert_bytes = 0;
    uint64_t dense_weight_bytes = 0;
};

struct Gemma4BudgetOptions {
    uint32_t n_ctx = 4096;
    uint32_t n_slots = 1;
    uint32_t n_batch = 512;
    uint32_t kv_k_bytes_per_elem = 2;
    uint32_t kv_v_bytes_per_elem = 2;
    uint32_t ple_act_bytes_per_elem = 2;
    uint32_t ple_table_bytes_per_elem = 2;
    uint32_t ple_proj_bytes_per_elem = 2;
    bool k_eq_v_global = false;
    bool ple_table_on_host = true;
};

struct Gemma4MemoryBudget {
    uint32_t kv_swa_layers = 0;
    uint32_t kv_global_layers = 0;
    uint32_t kv_shared_layers = 0;

    uint64_t kv_swa_bytes = 0;
    uint64_t kv_global_bytes = 0;
    uint64_t kv_total_bytes = 0;
    uint64_t kv_bytes_per_global_token = 0;

    uint64_t ple_table_bytes = 0;
    uint64_t ple_proj_weight_bytes = 0;
    uint64_t ple_scratch_bytes = 0;
    uint64_t ple_vram_bytes = 0;

    uint64_t total_kv_and_ple_vram_bytes = 0;
};

// Returns expected GGUF tensor names and exact shapes for every global and per-layer tensor.
// Shared-KV layers (!hp.has_kv(i)) intentionally omit attn_k, attn_v, and attn_k_norm.
std::vector<Gemma4TensorSpec> gemma4_expected_tensor_specs(
    const Gemma4Hparams & hp,
    bool fused_moe_gate_up = true,
    bool include_optional = false
);

// Validates hparams, required/optional tensor presence and exact shapes, KV-sharing omissions,
// PLE tensor shapes, and MoE router + stacked expert layout (fused or split gate/up).
Gemma4TensorInventory gemma4_validate_layout(const GgufFile & gguf);

// Estimates KV-cache and PLE memory budgets from parsed hparams (pure CPU math).
Gemma4MemoryBudget gemma4_estimate_memory_budget(
    const Gemma4Hparams & hp,
    const Gemma4BudgetOptions & opts = {}
);

// Estimates KV-cache and PLE memory budgets using exact validated GGUF inventory
// (actual quantized PLE weight bytes and per-layer k_eq_v flags).
Gemma4MemoryBudget gemma4_estimate_memory_budget(
    const Gemma4TensorInventory & inv,
    const Gemma4BudgetOptions & opts = {}
);

}  // namespace tqllm
