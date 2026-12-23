#pragma once
// QSA rules without CUDA: which positions a query attends to (the reference the device selection in qsa_select.cu is tested
// against) and how large the ring of raw indexer keys is.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tqllm {

struct QsaSelection {
    std::vector<int32_t> positions;
    std::vector<uint8_t> valid;
};

// CPU oracle for one contiguous text sequence. Scores are for complete ratio-sized blocks.
inline QsaSelection qsa_select_visible(const std::vector<float> & block_scores, int cells, int query_position,
                                       int ratio, int top_k) {
    if (cells <= 0 || query_position < 0 || query_position >= cells || ratio <= 0 || ratio > 64 || top_k <= 0)
        throw std::runtime_error("invalid QSA selection dimensions");
    const int complete = (query_position + 1) / ratio;
    if (block_scores.size() < size_t(complete)) throw std::runtime_error("missing QSA block scores");
    std::vector<int32_t> blocks(complete);
    for (int b = 0; b < complete; ++b) {
        if (!std::isfinite(block_scores[b]) || block_scores[b] < 0.f)
            throw std::runtime_error("invalid QSA block score");
        blocks[b] = b;
    }
    std::sort(blocks.begin(), blocks.end(), [&](int32_t a, int32_t b) {
        return block_scores[a] > block_scores[b] ||
               (block_scores[a] == block_scores[b] && a < b);
    });
    const int width = int(std::min<int64_t>(cells, int64_t(top_k) + ratio - 1));
    QsaSelection selected;
    selected.positions.reserve(width); selected.valid.reserve(width);
    auto append = [&](int32_t position, bool valid) {
        if (int(selected.positions.size()) < width) {
            selected.positions.push_back(position);
            selected.valid.push_back(valid ? 1 : 0);
        }
    };
    for (int p = complete * ratio; p <= query_position; ++p) append(p, true);
    for (int32_t block : blocks) {
        for (int p = block * ratio; p < (block + 1) * ratio; ++p) append(p, true);
    }
    for (int p = query_position + 1; int(selected.positions.size()) < width && p < cells; ++p) append(p, false);
    if (int(selected.positions.size()) != width) throw std::logic_error("QSA selection width differs");
    return selected;
}

// QSA raw indexer keys: a ring of the newest cells plus a pinned host mirror on discrete GPUs (~0.9 GB of VRAM back at
// 128K); on unified memory (GB10) pinned host memory is the same memory, so the full array stays (no mirror, no D2H per
// append). Returns the ring's cells (0: the default ring).
inline int qsa_key_ring_cells(bool unified_memory, int max_cells) { return unified_memory ? max_cells : 0; }

}  // namespace tqllm
