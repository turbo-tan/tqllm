#pragma once
// DeepSeek-V4.1-Flash-1214 Engram n-gram XOR hash and NVMe per-layer embedding gather.
#include "deepseek41_arch.hpp"
#include "gguf_mapped.hpp"

#include <cstdint>
#include <vector>

namespace tqllm {

// Computes the `(ple_ngram_size - 1) * ple_heads_per_ngram` global row indices into
// `per_layer_token_embd.weight` for token at `pos` given full history `history` (at least `pos + 1` tokens).
std::vector<uint64_t> deepseek41_engram_rows(const DeepSeek41Config & cfg, uint32_t engram_idx,
                                             const uint32_t * history, uint32_t pos);

// Gathers and flattens the PLE vector `[n_hash_cols * ple_dim]` for `rows` from mapped `per_layer_token_embd.weight`.
std::vector<float> deepseek41_gather_ple(const MappedGguf & ple_map, const std::vector<uint64_t> & rows,
                                         uint32_t ple_dim);

}  // namespace tqllm
