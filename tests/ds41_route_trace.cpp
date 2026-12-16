#include "ds41_route_trace.hpp"

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    tqllm::Ds41RouteTrace trace;
    trace.open(nullptr, {2, 8, 2, 1, 2, 64, 32}, -1);
    if (trace.on) return 2;
    trace.open(argv[1], {2, 8, 2, 1, 2, 64, 32}, -1);
    if (!trace.on) return 3;
    const int prefill[]{5, 1, 4, 2};
    trace.routes(true, 1, 8, 2, 3, 4, 3, 48, prefill, 4);
    const int slots[]{3, 0, 1};
    const uint64_t ages[]{1, 2, 3};
    const tqllm::ExpertRouteHistory history[]{
        {4.f, 1, 4}, {3.f, 0, 3}, {}, {1.f, 2, 1}, {}, {}, {}, {},
    };
    trace.seed(1, 10, 3, 16, true, 4, slots, ages, history, 8);
    const int routes[][2]{{2, 0}, {3, 2}, {2, 0}, {4, 3}, {4, 0}, {5, 0}};
    const uint8_t misses[][2]{{1, 0}, {1, 0}, {0, 0}, {1, 0}, {0, 0}, {1, 0}};
    for (unsigned i = 0; i < 6; ++i)
        trace.routes(false, 1, 10 + i, 1, 3, 2, misses[i][0] + misses[i][1],
                     16 * (misses[i][0] + misses[i][1]), routes[i], 2, misses[i]);
    trace.flush();
    return trace.on ? 0 : 4;
}
