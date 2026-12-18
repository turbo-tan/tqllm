#pragma once
// Structural parser for Mistral NemoChonk Megatron `hybrid_layer_pattern` strings:
//   'M' (Gated DeltaProduct) or '*' (DSA NoPE MQA), each optionally followed by '-' (Dense FFN) or 'E' (MoE).
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

struct NemoChonkPatternBlock {
    bool is_gdp = false;     // true: 'M', false: '*'
    bool has_dense = false;  // '-'
    bool has_moe = false;    // 'E'
    int mixer_megatron = 0;
    int ffn_megatron = -1;
};

inline std::vector<NemoChonkPatternBlock> parse_nemochonk_hybrid_pattern(const std::string & pattern,
                                                                         const char * err_prefix) {
    std::vector<NemoChonkPatternBlock> blocks;
    size_t i = 0;
    while (i < pattern.size()) {
        const char c = pattern[i];
        if (c != 'M' && c != '*') {
            throw std::runtime_error(std::string(err_prefix) + ": invalid hybrid_layer_pattern at " +
                                     std::to_string(i) + " ('" + std::string(1, c) + "')");
        }
        NemoChonkPatternBlock b;
        b.is_gdp = (c == 'M');
        b.mixer_megatron = int(i);
        ++i;
        if (i < pattern.size() && (pattern[i] == '-' || pattern[i] == 'E')) {
            b.ffn_megatron = int(i);
            if (pattern[i] == '-') b.has_dense = true;
            else b.has_moe = true;
            ++i;
        }
        blocks.push_back(b);
    }
    return blocks;
}

}  // namespace tqllm
