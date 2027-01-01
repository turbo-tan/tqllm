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

// Without --prompt-cache: every slot keeps its chat on one card. A resumed prompt can round differently, so not with strict.
inline bool muse_keeps_chats(bool many_cards, bool exact_strict) { return !many_cards && !exact_strict; }

// A K/V ring holds the last `ring` of `written` positions. It can continue after position `keep` when the `window`
// positions before `keep` are still in it. ring <= 0: no ring, every position is kept. `floor`: the lowest position still in
// the ring from before the kept tokens were last shortened; their length alone does not show what was overwritten.
inline bool muse_window_serves(uint32_t keep, uint32_t written, int ring, int window, uint32_t floor = 0) {
    if (ring <= 0) return true;
    if ((keep > uint32_t(window) ? keep - uint32_t(window) : 0u) < floor) return false;
    return written <= uint32_t(ring) || (written >= keep && uint64_t(written - keep) + uint64_t(window) <= uint64_t(ring));
}

// The lowest position a ring still holds after `written` positions, never below an earlier `floor`.
inline uint32_t muse_ring_floor(uint32_t floor, uint32_t written, int ring) {
    if (ring <= 0) return 0u;
    return std::max(floor, written > uint32_t(ring) ? written - uint32_t(ring) : 0u);
}

// One K/V ring of a slot: its size, the window attention reads, how many positions its host copy had seen (0: no copy), and
// the lowest position the ring and the copy hold.
struct MuseRingState { int ring = 0, window = 0; uint32_t saved_at = 0, floor = 0, saved_floor = 0; };

// The ring's floor once the slot continues after `keep` of `kept` tokens. keep 0 writes the ring anew from position 0.
inline uint32_t muse_floor_after(const MuseRingState & r, bool restored, uint32_t keep, uint32_t kept, uint32_t spill) {
    if (keep == 0) return 0u;
    return restored ? muse_ring_floor(r.saved_floor, r.saved_at + spill, r.ring) : muse_ring_floor(r.floor, kept + spill, r.ring);
}

// A follow-up turn. The chat template usually drops the previous answer's reasoning, so the prompt leaves the kept tokens
// where that answer began: `turn_end`, the length of the previous prompt. A ring that a long answer has overwritten comes
// back from its host copy. `spill`: rows a rejected draft may have written past the kept tokens.
struct MuseTurnReuse { uint32_t keep = 0; bool restore_model = false, restore_drafter = false; };
inline MuseTurnReuse muse_turn_reuse(const std::vector<uint32_t> & kept, const std::vector<uint32_t> & prompt, uint32_t turn_end,
                                     const MuseRingState & model, const MuseRingState & drafter, uint32_t spill) {
    if (kept.empty() || prompt.size() <= 1) return {};
    const size_t most = std::min(kept.size(), prompt.size() - 1u);
    size_t same = 0;
    while (same < most && kept[same] == prompt[same]) ++same;
    const uint32_t written = uint32_t(kept.size()) + spill;
    auto live = [&](const MuseRingState & r, uint32_t keep) { return muse_window_serves(keep, written, r.ring, r.window, r.floor); };
    if (same == 0) return {};
    if (live(model, uint32_t(same)) && live(drafter, uint32_t(same))) return {uint32_t(same), false, false};
    if (turn_end == 0 || turn_end > kept.size()) return {};
    const uint32_t keep = std::min(uint32_t(same), turn_end);
    auto copy = [&](const MuseRingState & r) {
        return r.saved_at >= keep && r.saved_at > 0 && muse_window_serves(keep, r.saved_at + spill, r.ring, r.window, r.saved_floor);
    };
    MuseTurnReuse out{keep, !live(model, keep), !live(drafter, keep)};
    if ((out.restore_model && !copy(model)) || (out.restore_drafter && !copy(drafter))) return {};
    return out;
}

// A prompt may leave the kept tokens a little before the previous prompt's end (its last header is written differently).
inline constexpr uint32_t kMuseTurnSlack = 64;
// True when the next step (at most `spill` rows, plus as many rejected ones) could overwrite what a return to turn_end needs.
inline bool muse_ring_copy_due(uint32_t turn_end, uint32_t pos, const MuseRingState & r, uint32_t spill) {
    if (turn_end == 0 || r.saved_at > 0) return false;
    return !muse_window_serves(turn_end > kMuseTurnSlack ? turn_end - kMuseTurnSlack : 0u, pos + 2u * spill, r.ring, r.window);
}

// A thinking budget cuts the reasoning and sends prompt + reasoning + closing tokens as a second prompt (phase 2). It continues
// the same answer, so the turn still ends where the first prompt did: the next message leaves the kept tokens there.
inline bool muse_same_turn(int phase, uint32_t turn_end, uint32_t keep) { return phase == 2 && turn_end > 0 && keep >= turn_end; }

}  // namespace tqllm
