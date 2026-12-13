#pragma once
// Phase-2 runtime state and engine skeleton for Nemotron-H / Nemotron-H MoE.
// Pure host header: safe to include from CPU, CUDA, and Metal engine translation units.
#include "nemotron_h_arch.hpp"

#include <cstdint>
#include <vector>

namespace tqllm {

struct NemotronHRuntimeConfig {
    NemotronHHparams hp;
    uint32_t max_context = 4096;
    uint32_t slots = 1;
    uint32_t kv_elem_bytes = 2;    // BF16/FP16 KV by default
    uint32_t conv_elem_bytes = 4;  // FP32 conv state
    uint32_t ssm_elem_bytes = 4;   // FP32 SSM recurrent state
    bool enable_mtp = false;
};

// Per-layer compact slot indices mapping trunk layers into sparse Mamba-2 and Attention tables.
struct NemotronHLayerTable {
    std::vector<int32_t> mamba_slot;  // [n_layer_all] -> 0..n_mamba_layers-1, or -1
    std::vector<int32_t> attn_slot;   // [n_layer_all] -> 0..n_attn_layers-1 (incl. MTP if enabled), or -1
    std::vector<int32_t> moe_slot;    // [n_layer_all] -> 0..n_moe_layers-1 (incl. MTP if enabled), or -1
    uint32_t total_mamba_slots = 0;
    uint32_t total_attn_slots = 0;
    uint32_t total_moe_slots = 0;
};

// Builds sparse layer index tables so recurrent and KV caches allocate only for layers that use them.
NemotronHLayerTable nemotron_h_build_layer_table(const NemotronHHparams & hp, bool include_mtp = false);

}  // namespace tqllm
