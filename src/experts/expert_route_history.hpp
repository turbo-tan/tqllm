#pragma once

#include <cstdint>

namespace tqllm {

struct ExpertRouteHistory {
    float heat = 0;
    uint8_t elapsed = 0;
    uint64_t frequency = 0;
};

}  // namespace tqllm
