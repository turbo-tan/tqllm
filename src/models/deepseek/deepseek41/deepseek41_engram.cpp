#include "deepseek41_engram.hpp"

#include <stdexcept>

namespace tqllm {

std::vector<uint64_t> deepseek41_engram_rows(const DeepSeek41Config & cfg, uint32_t engram_idx,
                                             const uint32_t * history, uint32_t pos) {
    if (!cfg.has_engram() || engram_idx >= cfg.ple_layers.size()) {
        throw std::out_of_range("deepseek41: invalid engram layer index");
    }
    if (!history) {
        throw std::invalid_argument("deepseek41: null token history");
    }

    const uint32_t ngram = cfg.ple_ngram_size;
    const uint32_t heads = cfg.ple_heads_per_ngram;
    const uint32_t n_cols = (ngram - 1) * heads;
    const uint64_t pad_id = static_cast<uint64_t>(cfg.engram_token_map[cfg.engram_pad_token_id]);

    std::vector<uint64_t> prod(ngram, 0);
    for (uint32_t shift = 0; shift < ngram; ++shift) {
        uint64_t cid = pad_id;
        if (pos >= shift) {
            const uint32_t raw_id = history[pos - shift];
            if (raw_id < cfg.engram_token_map.size()) {
                cid = static_cast<uint64_t>(cfg.engram_token_map[raw_id]);
            }
        }
        prod[shift] = cid * cfg.ple_layer_multipliers[size_t(engram_idx) * ngram + shift];
    }

    std::vector<uint64_t> rows;
    rows.reserve(n_cols);
    uint64_t rolling = prod[0];
    for (uint32_t g = 1; g < ngram; ++g) {
        rolling ^= prod[g];
        const size_t base_head = (size_t(engram_idx) * (ngram - 1) + (g - 1)) * heads;
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t idx = base_head + h;
            rows.push_back((rolling % cfg.ple_head_vocab_sizes[idx]) + cfg.ple_head_offsets[idx]);
        }
    }
    return rows;
}

std::vector<float> deepseek41_gather_ple(const MappedGguf & ple_map, const std::vector<uint64_t> & rows,
                                         uint32_t ple_dim) {
    std::vector<float> out = ple_map.gather_rows("per_layer_token_embd.weight", rows);
    if (out.size() != rows.size() * size_t(ple_dim)) {
        throw std::runtime_error("deepseek41: per_layer_token_embd gather size mismatch");
    }
    return out;
}

}  // namespace tqllm
