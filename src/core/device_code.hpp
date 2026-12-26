#pragma once
// Does this binary hold GPU code for the cards it is about to use? Asked before any weights are read: a card outside the
// build's CMAKE_CUDA_ARCHITECTURES (Tesla V100 with the pip wheel, built for 86;120) otherwise failed at the first kernel
// launch, after the whole model was loaded.
#include "layer_split.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

inline std::string missing_gpu_code_message(const std::string & card, int major, int minor) {
    if (major < 7)  // no engine runs there, from source either
        return card + " (compute capability " + std::to_string(major) + "." + std::to_string(minor) +
               ") is too old for tqLLM, which needs 7.0 or newer: pick another card with CUDA_VISIBLE_DEVICES";
    const std::string arch = std::to_string(major) + std::to_string(minor);
    return "this build of tqLLM has no GPU code for " + card + " (compute capability " + std::to_string(major) + "." +
           std::to_string(minor) + "): build it from source with -DCMAKE_CUDA_ARCHITECTURES=" + arch +
           " (https://github.com/turbo-tan/tqllm/blob/main/docs/guides/quickstart.md#native-build) or pick another card with CUDA_VISIBLE_DEVICES";
}

// The cards one process will use, as its visible device ids: the current one, both for --split tp, or the first ranks of an
// in-process --split layer. With --tp-rank / --tp-world every process checks its own card.
inline std::vector<int> cards_in_use(int current, int visible, bool split_layers, bool split_tp, bool one_card_per_process, int split_at_count) {
    int n = 1;
    if (!one_card_per_process && split_tp) n = std::min(visible, 2);
    if (!one_card_per_process && split_layers) n = std::min({visible, kMaxSplitRanks, split_at_count > 0 ? split_at_count + 1 : visible});
    if (n < 2) return {current};
    std::vector<int> v(static_cast<size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    return v;
}

// Throws missing_gpu_code_message for the first of `devices` the driver finds no code for (it also accepts code of a compatible
// lower architecture and PTX it can compile). Other CUDA errors are left to the engine. The current device is unchanged.
void require_gpu_code(const std::vector<int> & devices);

}  // namespace tqllm
