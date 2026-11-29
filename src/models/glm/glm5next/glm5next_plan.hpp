#pragma once
// GLM-5.3-Flash prompt chunk from the memory left after the weights (pure: tests/glm5next_chunk.cpp). A prompt pass of
// p rows reads every routed expert it touches once; at 512 rows nearly all 288 experts of each MoE layer are hit, so a
// larger pass reads the ~100 GB of experts fewer times per token. The largest of 4096 / 2048 / 1024 / 512 rows whose
// activations (row_bytes each) fit beside `fixed` (slot state, drafter, FP16 GEMM image) and `reserve`; 512 when none
// does (the size every load used before).
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace tqllm {

inline int glm_prompt_chunk(size_t free_bytes, size_t fixed, size_t row_bytes, size_t reserve) {
    for (int p : {4096, 2048, 1024, 512})
        if (fixed + reserve + size_t(p) * row_bytes <= free_bytes) return p;
    return 512;
}

// Tensor parallel: every rank must hold the same slots and per-slot context (a batched step binds slots by number and
// the latent / indexer caches are sized by the context; a follower with fewer slots or a shorter context hung rank 0's
// first batched step). Per rank {context per slot, slots}; empty when they agree, else the message naming rank 0's values.
inline std::string glm_tp_mismatch(const std::vector<std::pair<uint32_t, int32_t>> & ranks) {
    for (size_t r = 1; r < ranks.size(); ++r)
        if (ranks[r] != ranks[0])
            return "glm5next: tensor-parallel rank " + std::to_string(r) + " has --np " + std::to_string(ranks[r].second) +
                   " with " + std::to_string(ranks[r].first) + " positions a slot, rank 0 --np " + std::to_string(ranks[0].second) +
                   " with " + std::to_string(ranks[0].first) + " (glm-gpu --tp-rank 1 takes rank 0's --np and --context / --np)";
    return {};
}

}  // namespace tqllm
