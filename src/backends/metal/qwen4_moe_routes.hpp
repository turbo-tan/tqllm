#pragma once
#include "kernel_rows.hpp"
#include <mlx/mlx.h>
#include <optional>
#include <vector>

namespace tqllm::mlx_backend {

// Keep the first-occurrence order, including a new group every 16 hits for one expert.
// The common 8 x 8 verify fits two simdgroups. Larger trees retain the serial planner.
inline std::vector<mlx::core::array> qwen4_moe_route_groups(const mlx::core::array& ids_u32, int P, bool parallel) {
    namespace mx = mlx::core;
    if (parallel && P <= 64) {
        static auto compact = mx::fast::metal_kernel(
            "tqllm_q4_route_groups64", {"TQ_ROWS", "IDS"}, {"UE", "UC", "UP", "NU"}, R"METAL(
    const uint p = thread_position_in_threadgroup.x;
    const uint count = uint(TQ_ROWS[0]);
    const uint e = p < count ? IDS[p] : 256u;
    threadgroup uint experts[64], groups[64], totals[2];
    experts[p] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0, first = 0, hits = 0;
    for (uint i = 0; i < count; ++i) {
        if (experts[i] != e) continue;
        if (i <= p && (hits & 15u) == 0u) first = i;
        rank += uint(i < p);
        ++hits;
    }
    const uint lead = uint(p < count && first == p);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint prefix = simd_prefix_exclusive_sum(lead);
    const uint n = simd_sum(lead);
    if (thread_index_in_simdgroup == 0u) totals[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint u = prefix + (sg ? totals[0] : 0u);
    if (lead) {
        groups[p] = u;
        UE[u] = e;
        UC[u] = min(hits - rank, 16u);
    }
    if (p == 0u) NU[0] = totals[0] + totals[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p < count) UP[groups[first] * 16u + (rank & 15u)] = p;
)METAL");
        return compact({kernel_rows(P), ids_u32}, {{P}, {P}, {P, 16}, {1}},
                       {mx::uint32, mx::uint32, mx::uint32, mx::uint32},
                       {64, 1, 1}, {64, 1, 1}, {}, std::nullopt, false, mx::Device(mx::Device::gpu));
    }
    static auto group_kernel = mx::fast::metal_kernel(
        "tqllm_q4_moe_nax_group16", {"TQ_ROWS", "IDS"}, {"UE", "UC", "UP", "NU"}, R"METAL(
    const int P = TQ_ROWS[0];
    const uint tid = thread_position_in_threadgroup.x;
    threadgroup short exp_to_u[256];
    exp_to_u[tid] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;
    uint nu = 0u;
    for (uint p = 0u; p < uint(P); ++p) {
        const uint e = IDS[p];
        short u = exp_to_u[e];
        if (u < 0 || UC[uint(u)] >= 16u) {
            u = short(nu++);
            exp_to_u[e] = u;
            UE[uint(u)] = e;
            UC[uint(u)] = 0u;
        }
        const uint c = UC[uint(u)];
        UP[uint(u) * 16u + c] = p;
        UC[uint(u)] = c + 1u;
    }
    NU[0] = nu;
)METAL");
    return group_kernel({kernel_rows(P), ids_u32}, {{P}, {P}, {P, 16}, {1}},
                           {mx::uint32, mx::uint32, mx::uint32, mx::uint32},
                           {256, 1, 1}, {256, 1, 1}, {},
                           std::nullopt, false, mx::Device(mx::Device::gpu));
}

}  // namespace tqllm::mlx_backend
