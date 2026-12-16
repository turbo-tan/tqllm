#pragma once
// DeepSeek-V4.1-Flash-1214 (GGUF architecture `deepseek41`) metadata parser and schema validator.
#include "gguf.hpp"
#include "layer_split.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

struct DeepSeek41Config {
    uint32_t block_count = 0;
    uint32_t embedding_length = 0;
    uint32_t vocab_size = 0;
    uint32_t context_length = 0;
    uint32_t ple_dim = 0;

    // Hyper-Connections (delayed pre_mix across attention and FFN sublayers)
    uint32_t hc_streams = 4;
    float hc_eps = 1e-6f;
    uint32_t hc_sinkhorn_iters = 20;

    // Sparse Latent Attention + Compressor + Indexer
    uint32_t head_count = 0;
    uint32_t head_count_kv = 1;
    uint32_t key_length = 0;
    uint32_t value_length = 0;
    uint32_t q_lora_rank = 0;
    uint32_t o_lora_rank = 0;
    uint32_t o_group_count = 0;
    uint32_t sliding_window = 0;
    float norm_eps = 1e-20f;
    float compress_rope_theta = 160000.0f;

    uint32_t indexer_head_count = 0;
    uint32_t indexer_key_length = 0;
    uint32_t indexer_top_k = 0;
    int32_t candidate_source_layer = -1;
    uint32_t candidate_block_size = 0;
    uint32_t candidate_top_k_blocks = 0;

    // Interleaved partial RoPE + YaRN (enabled when compress_ratio > 0)
    uint32_t rope_dim = 0;
    float rope_theta = 10000.0f;
    float rope_yarn_factor = 16.0f;
    uint32_t rope_orig_ctx = 65536;
    float rope_yarn_beta_fast = 32.0f;
    float rope_yarn_beta_slow = 1.0f;

    // Engram / Per-Layer Embeddings
    std::vector<uint32_t> ple_layers;
    uint32_t engram_pad_token_id = 0;
    std::vector<int32_t> engram_token_map;
    uint32_t ple_ngram_size = 0;
    uint32_t ple_heads_per_ngram = 0;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_vocab_sizes;
    std::vector<uint64_t> ple_head_offsets;

    // MoE
    uint32_t expert_count = 0;
    uint32_t expert_used_count = 0;
    uint32_t expert_shared_count = 1;
    uint32_t expert_ff = 0;
    uint32_t shared_ff = 0;
    uint32_t expert_gating_func = 4;  // 4 = sqrtsoftplus
    bool expert_weights_norm = true;
    float expert_weights_scale = 1.0f;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    // Per-layer routing maps (length = block_count)
    std::vector<uint32_t> compress_ratios;
    std::vector<uint32_t> kv_source_layers;
    std::vector<uint32_t> index_source_layers;
    std::vector<int32_t> layer_kv_source;      // -1 when compress_ratio == 0
    std::vector<int32_t> layer_index_source;   // -1 when compress_ratio == 0
    std::vector<int32_t> layer_engram_index;   // index into ple_layers, or -1
    std::vector<bool> is_kv_source;
    std::vector<bool> is_index_source;

    bool has_engram() const { return !ple_layers.empty(); }
};

struct DeepSeek41TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
};

// Returns true when `path` is a GGUF file (or first split shard) with general.architecture == "deepseek41".
bool is_deepseek41_gguf(const std::string & path);

// Parses all deepseek41.* GGUF metadata keys into a validated DeepSeek41Config.
DeepSeek41Config deepseek41_parse_config(const GgufFile & gguf);

// Returns all required tensors and their expected extents [ne0, ...] for `cfg`.
std::vector<DeepSeek41TensorSpec> deepseek41_required_tensors(const DeepSeek41Config & cfg);

// Validates both metadata config and all required tensors + shapes in `gguf`.
DeepSeek41Config deepseek41_validate_gguf(const GgufFile & gguf);

// Returns all dependency-clean layer split boundaries b in [1, block_count - 1]
// (no layer l >= b references a kv_source, index_source, or candidate_source_layer < b).
std::vector<uint32_t> deepseek41_valid_split_points(const DeepSeek41Config & cfg);

// Throws std::invalid_argument if any split boundary crosses a cross-layer SLA dependency.
void deepseek41_validate_split(const DeepSeek41Config & cfg, const std::vector<LayerRange> & ranges);

// Picks world - 1 strictly increasing dependency-clean split boundaries closest to each rank's budget share.
std::vector<uint32_t> deepseek41_choose_split_at(const DeepSeek41Config & cfg,
                                                 const std::vector<uint64_t> & cost,
                                                 const std::vector<uint64_t> & budget);

}  // namespace tqllm
