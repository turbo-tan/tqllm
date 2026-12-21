#pragma once
// Pure continuation KV-prefix reuse rule for MuseEngine Phase-2 thinking-budget continuation.
// Phase 1 records committed token IDs (`held_seq` = prompt ++ gen.out, `cont_committed` = gen.pos).
// Phase 2 may clip up to one speculative verify block (`max_verify_n`) at `ThinkingBudgetGuard::cut_at`
// and append forced channel-close tokens without re-prefilling the prompt or reasoning prefix.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tqllm {

inline uint32_t muse_continuation_prefix_reuse(const std::vector<uint32_t> & held_seq,
                                               uint32_t cont_committed,
                                               int swa_ring,
                                               int n_swa,
                                               int max_verify_n,
                                               const std::vector<uint32_t> & prompt) {
    if (held_seq.empty() || prompt.size() <= 1 || max_verify_n < 0) {
        return 0u;
    }
    const size_t max_keep = std::min(held_seq.size(), prompt.size() - 1u);
    size_t i = 0;
    while (i < max_keep && held_seq[i] == prompt[i]) {
        ++i;
    }
    if (i == 0 || i > size_t(cont_committed)) {
        return 0u;
    }
    const size_t rollback = size_t(cont_committed) - i;
    if (rollback > size_t(max_verify_n)) {
        return 0u;
    }
    if (swa_ring > 0 && size_t(cont_committed) + size_t(max_verify_n) > size_t(swa_ring)) {
        if (n_swa <= 0 || n_swa + int(rollback) + max_verify_n > swa_ring) {
            return 0u;
        }
    }
    return static_cast<uint32_t>(i);
}

}  // namespace tqllm
