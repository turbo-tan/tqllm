#pragma once
// DeepSeek-V4.1 (GGUF arch "deepseek41") geometry and schema validation.
#include "gguf.hpp"

#include <cstdint>
#include <vector>

namespace tqllm {

struct Ds41Config {
    int n_layer = 0;
    int vocab = 0;
    int hidden = 0;
    int n_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int q_lora_rank = 0;
    int o_groups = 0;
    int o_lora_rank = 0;
    int sliding_window = 0;

    // Hyper-Connections (mHC)
    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float rms_eps = 1e-20f;

    // RoPE (window vs compressed YaRN)
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_factor = 1.0f;
    int rope_orig_ctx = 0;
    float rope_beta_fast = 32.0f;
    float rope_beta_slow = 1.0f;

    // Compressed KV & 2-stage sparse indexer
    int indexer_heads = 0;
    int indexer_head_dim = 0;
    int indexer_top_k = 0;
    int candidate_source_layer = -1;
    int candidate_top_k_blocks = 0;
    int candidate_block_size = 0;
    std::vector<int> compress_ratios;     // length == n_layer, values in {0, 1, 2}
    std::vector<int> kv_src_of;           // per layer: latest kv_source <= l, or -1 (ratio == 0)
    std::vector<int> topk_src_of;         // per layer: latest index_source <= l, or -1 (ratio == 0)

    // MoE
    int n_experts = 0;
    int n_experts_used = 0;
    int n_expert_shared = 0;
    int ff_exp = 0;
    float expert_weights_scale = 1.0f;
    bool expert_weights_norm = true;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    // Engram (PLE n-gram lookup tables)
    std::vector<int> engram_layers;        // sorted, e.g. [1, 14]
    int engram_ngram_size = 0;
    int engram_heads_per_ngram = 0;
    int engram_head_dim = 0;
    int engram_pad_token_id = 0;
    int engram_cols = 0;                   // (ngram_size - 1) * heads_per_ngram
    std::vector<int32_t> engram_token_map;
    std::vector<uint64_t> engram_multipliers;   // [n_engram_layers * ngram_size]
    std::vector<uint64_t> engram_head_offsets;  // [n_engram_layers * engram_cols]
    std::vector<uint64_t> engram_head_primes;   // [n_engram_layers * engram_cols]

    int engram_index(int layer) const;
    bool is_kv_source(int layer) const { return layer >= 0 && layer < n_layer && kv_src_of[static_cast<size_t>(layer)] == layer; }
    bool is_topk_source(int layer) const { return layer >= 0 && layer < n_layer && topk_src_of[static_cast<size_t>(layer)] == layer; }
    uint64_t engram_min_rows() const;
};

// Parse and validate deepseek41.* metadata from a GGUF. Throws std::runtime_error on any missing / invalid key.
Ds41Config ds41_parse_config(const GgufFile & g);

// Verify every required tensor name and shape in `g` matches `cfg` before allocating anything.
void ds41_validate_schema(const GgufFile & g, const Ds41Config & cfg);

std::vector<float> ds41_rope_freqs(const Ds41Config &cfg, bool compressed);

}  // namespace tqllm
