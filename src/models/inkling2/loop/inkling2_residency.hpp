#pragma once
#include <cstddef>
// prompt chunk (tokens) for a card of `total` bytes. Under 24 GB the chunk is 1024: its scratch and the local layers' KV
// ring (window + chunk) shrink by ~0.6 GB, which the grown residency turns into more resident experts (16 GB, 32K context:
// 117 -> 125 of 128, the five losing prompts vs Strata 0.88-1.19x -> 1.20-1.67x, same text). 512 is not used: the drafted
// decode fell to plain speed there. 64 GB and up: 8192 (GB10 +12-16 % prefill: fuller grouped-expert tiles).
// BF16 scratch a prompt chunk needs to decode a dense TQT or INT8 matrix for its GEMM: the largest such matrix, counted
// at load so the buffer exists before the experts fill the card (made on first use before: a long prompt on a 16 GB card
// failed there). The LM head never runs a prompt chunk and is not counted.
struct Inkling2PromptScratch {
    size_t bytes = 0;
    void dense(size_t rows, size_t cols, bool head = false) { if (!head && rows * cols * 2 > bytes) bytes = rows * cols * 2; }
};
constexpr int inkling2_prompt_chunk_for(size_t total) {
    return total >= (size_t(64) << 30) ? 8192 : total >= (size_t(24) << 30) - (size_t(1) << 30) ? 2048 : 1024;
}
// Partial residency (the routed experts do not all fit on the device, e.g. 24 GB at 128K context): the experts kept on
// the device are re-planned from recent routing. Plain tokens and drafted verify blocks both count as decode steps;
// prompt chunks restart the schedule. Before #106 only plain tokens counted, so a drafted reply kept the plan made from
// its prompt to the end (3.5x slower first request after a short prompt). Re-plans that move almost nothing double the
// interval (up to kMax): re-planning every 32 drafted steps kept moving experts and cost ~10 % once the plan had settled.
struct Inkling2ReplanClock {
    static constexpr int kEvery = 32, kMax = 1024;
    int steps = 0, interval = kEvery;
    // a forward of n tokens; true: re-plan now
    bool step(int n, bool verifying, bool partial) {
        if (!partial) return false;
        if (n > 1 && !verifying) { steps = 0; interval = kEvery; return false; }  // a prompt chunk: a new text
        if (++steps < interval) return false;
        steps = 0;
        return true;
    }
    // after a re-plan: `moved` expert matrices uploaded, `settled` = few enough that the plan is stable
    void planned(int moved, int settled) { interval = moved <= settled ? (interval * 2 > kMax ? kMax : interval * 2) : kEvery; }
};
