// Pure CPU unit tests for DeviceCaps capability mapping (src/core/device_caps_rules.hpp).
#include "device_caps_rules.hpp"

#include <cstdio>

int main() {
    using tqllm::DeviceCaps;
    using tqllm::device_caps_of;

    constexpr DeviceCaps def{};
    static_assert(def.cc == 0 && def.sm_count == 0 && !def.mma_m16n8 && !def.ldmatrix && !def.dp4a && !def.bf16 &&
                  !def.graph_side_branches);
    static_assert(device_caps_of(0).cc == 0 && device_caps_of(0).sm_count == 0 &&
                  !device_caps_of(0).graph_side_branches);

    struct Case {
        int cc, sm;
        bool dp4a, ldmatrix, mma_m16n8, bf16, graph_side_branches;
    };
    constexpr Case cases[] = {
        {-10, 0, false, false, false, false, false},
        {0, 0, false, false, false, false, false},
        {60, 56, false, false, false, false, true},
        {61, 28, true, false, false, false, true},
        {70, 80, true, false, false, false, true},
        {74, 80, true, false, false, false, true},
        {75, 40, true, true, false, false, true},
        {79, 40, true, true, false, false, true},
        {80, 108, true, true, true, true, true},
        {86, 82, true, true, true, true, true},
        {120, 170, true, true, true, true, true},
    };
    for (const Case & e : cases) {
        const DeviceCaps c = device_caps_of(e.cc, e.sm);
        if (c.cc != e.cc || c.sm_count != e.sm || c.dp4a != e.dp4a || c.ldmatrix != e.ldmatrix ||
            c.mma_m16n8 != e.mma_m16n8 || c.bf16 != e.bf16 || c.graph_side_branches != e.graph_side_branches) {
            std::fprintf(stderr, "FAIL: device_caps_of(%d, %d)\n", e.cc, e.sm);
            return 1;
        }
    }
    std::puts("PASS: device_caps");
    return 0;
}
