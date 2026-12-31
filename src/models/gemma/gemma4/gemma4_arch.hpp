#pragma once
// Gemma 4 GGUF metadata, hybrid SWA/global layout, KV-sharing, PLE, and MoE validator.
#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

enum class Gemma4Variant {
    Unknown,
    E2B,
    E4B,
    Dense12B,
    MoE26B_A4B,
    Dense31B,
};

struct Gemma4Hparams {
    Gemma4Variant variant = Gemma4Variant::Unknown;
    uint32_t vocab_size = 262144;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_embd_head_k = 0;
    uint32_t n_embd_head_v = 0;
    uint32_t n_embd_head_k_swa = 0;
    uint32_t n_embd_head_v_swa = 0;
    uint32_t n_ff = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_embd_per_layer = 0;

    uint32_t n_swa = 0;
    uint32_t n_kv_shared_layers = 0;
    uint32_t n_layer_kv_from_start = 0;

    float f_norm_rms_eps = 1e-6f;
    float f_attention_scale = 1.0f;
    float f_final_logit_softcapping = 0.0f;
    float rope_freq_base = 1000000.0f;
    float rope_freq_base_swa = 10000.0f;

    std::vector<bool> is_swa_layer;
    std::vector<uint32_t> n_head_kv_per_layer;
    std::vector<uint32_t> n_ff_per_layer;

    bool is_swa(uint32_t layer) const;
    bool has_kv(uint32_t layer) const;
    uint32_t kv_source_layer(uint32_t layer) const;
    bool has_ple() const { return n_embd_per_layer > 0; }
    bool has_moe() const { return n_expert > 0 && n_ff_exp > 0; }
    bool has_global_layers() const;
    uint32_t n_kv_swa_layers() const;
    uint32_t n_kv_global_layers() const;
    uint32_t head_count_kv(uint32_t layer) const;
    uint32_t ff_dim(uint32_t layer) const;
    uint32_t head_dim_k(uint32_t layer) const;
    uint32_t head_dim_v(uint32_t layer) const;
    float layer_rope_base(uint32_t layer) const;
    bool uses_proportional_rope(uint32_t layer) const { return !is_swa(layer); }
};

Gemma4Variant gemma4_detect_variant(uint32_t n_layer, uint32_t n_expert, uint32_t n_embd_per_layer);
const char * gemma4_variant_name(Gemma4Variant v);

// Parses gemma4.* GGUF metadata keys into validated Gemma4Hparams.
Gemma4Hparams gemma4_parse_hparams(const GgufFile & gguf);

// Returns canonical required tensor names for a Gemma 4 GGUF checkpoint.
std::vector<std::string> gemma4_required_tensors(const Gemma4Hparams & hp);

// Validates both metadata hparams and presence of required tensors in gguf.
void gemma4_validate_gguf(const GgufFile & gguf);

// Build donor-indexed per-layer SWA k_min_pos table uploaded once to GPU `d_swa_min_pos_`
// so Gemma 4 decode CUDA graphs stay active across sparse global-only KV hydration.
inline std::vector<int32_t> gemma4_build_swa_min_pos_table(
    uint32_t n_layers,
    const std::vector<uint16_t> & skipped_swa_layers,
    uint32_t swa_skip_lo,
    uint32_t swa_skip_hi) {
    std::vector<int32_t> table(n_layers, 0);
    if (swa_skip_hi <= swa_skip_lo) return table;
    const int32_t bound = static_cast<int32_t>(swa_skip_hi);
    for (uint16_t lid : skipped_swa_layers) {
        if (static_cast<uint32_t>(lid) < n_layers) {
            table[lid] = bound;
        }
    }
    return table;
}

}  // namespace tqllm
