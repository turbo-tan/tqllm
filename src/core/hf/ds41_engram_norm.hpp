#pragma once
// Pure-C++ DeepSeek-V4.1 Engram tokenizer compression and hash derivation (Unicode 16.0.0 NFKD + strip_M + lower).
// Reproduces the official DeepSeek-V4.1 Engram CompressedTokenizer, prime head vocabularies, and NumPy PCG64
// per-layer hash multipliers with zero external dependencies so HF checkpoint folders match GGUF hashes identically.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

// Builds the compressed token_map [0..tokens.size()-1] -> [0..unique_out-1].
// `is_added[i] != 0` marks added/special tokens (already UTF-8 rather than GPT-2 byte-level pieces).
std::vector<int32_t> ds41_build_engram_token_map(const std::vector<std::string> & tokens,
                                                 const std::vector<uint8_t> & is_added,
                                                 int32_t & unique_out);

// Finds the first `count` prime numbers strictly greater than `base_vocab`.
std::vector<uint64_t> ds41_engram_head_primes(uint64_t base_vocab, size_t count);

// Generates `max_ngram_size` odd hash multipliers for `layer_id` matching NumPy PCG64(10007 * layer_id).
std::vector<uint64_t> ds41_engram_layer_multipliers(int layer_id, int max_ngram_size, int64_t compressed_vocab_size);

}  // namespace tqllm
