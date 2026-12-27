#pragma once
// GLM-5.3-Flash prompt chunk from the memory left after the weights (pure: tests/glm5next_chunk.cpp). A prompt pass of
// p rows reads every routed expert it touches once; at 512 rows nearly all 288 experts of each MoE layer are hit, so a
// larger pass reads the ~100 GB of experts fewer times per token. The largest of 4096 / 2048 / 1024 / 512 rows whose
// activations (row_bytes each) fit beside `fixed` (slot state, drafter, FP16 GEMM image) and `reserve`; 512 when none
// does (the size every load used before).
#include "env_flags.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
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

struct GlmExpertBankEnv {
    int slots = 0;
    long long budget_mb = 0;
    bool bank_mode = false;
};

// Parse TQLLM_GLM_EXPERT_SLOTS / TQLLM_GLM_EXPERT_BUDGET_MB overrides for MixedExpertCache bank mode.
inline GlmExpertBankEnv parse_glm_expert_bank_env(const char * slots_raw, const char * budget_raw,
                                                  int experts, int topk) {
    const long long slots_v = parse_env_int(slots_raw, 0);
    if (slots_v < 0 || slots_v > experts)
        throw std::runtime_error("glm5next: TQLLM_GLM_EXPERT_SLOTS out of range");
    const int slots = int(slots_v);
    if (slots > 0 && slots < topk)
        throw std::runtime_error("glm5next: TQLLM_GLM_EXPERT_SLOTS " + std::to_string(slots) +
                                 " is below expert_used_count " + std::to_string(topk) +
                                 ": one token's experts must fit");
    const long long budget_mb = parse_env_int(budget_raw, 0, 0, 1LL << 30);
    return {slots, budget_mb, slots > 0 || budget_mb > 0};
}

}  // namespace tqllm
