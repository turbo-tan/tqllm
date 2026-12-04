#pragma once
// The host-mapped records the GPU and the CPU expert threads share (src/experts/moe_cpu_pool.hpp, moe_cpu_post / wait).
#include <cstdint>

namespace tqllm {
struct MoeCpuReq {               // written by the GPU (moe_cpu_post)
    static constexpr int kMaxTokens = 64, kMaxAssign = 640;
    volatile uint32_t seq;       // last posted job
    int n, count, layer;         // tokens, CPU assignments, layer
    int asg[kMaxAssign];         // output row of each assignment (token * slots + k)
    int expert[kMaxAssign];      // the layer's CPU expert index
    int token[kMaxAssign];
};
struct MoeCpuDone { volatile uint32_t seq; uint32_t pad[31]; };  // written by the CPU threads
}  // namespace tqllm
