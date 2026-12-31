#pragma once
// Pure AMD ROCm/HIP device capability rules (no HIP headers): testable on CPU and reused by device_caps_hip.cpp.
#include "device_caps_rules.hpp"

#include <string_view>

namespace tqllm {

// True for supported wave32 RDNA3 / RDNA4 GCN architecture names (`gfx11xx` / `gfx12xx`, optional `:target-id` suffix).
// Rejects wave64 CDNA/GCN targets (`gfx9xx`, `gfx8xx`) and older RDNA1/2 targets.
constexpr bool hip_is_wave32_rdna_arch(std::string_view arch) noexcept {
    const std::string_view base = arch.substr(0, arch.find(':'));
    if (base.size() != 7 || (!base.starts_with("gfx11") && !base.starts_with("gfx12"))) return false;
    auto is_hex = [](char c) constexpr noexcept {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };
    return is_hex(base[5]) && is_hex(base[6]);
}

// True for RDNA4 GCN architecture names (`gfx12xx`, optional `:target-id` suffix) with native FP8 WMMA.
constexpr bool hip_is_gfx12_arch(std::string_view arch) noexcept {
    return hip_is_wave32_rdna_arch(arch) && arch.starts_with("gfx12");
}

// True when the device supports native wave32 RDNA4 FP8 WMMA (v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12).
constexpr bool hip_mxfp8_wmma_supported(std::string_view gcn_arch, int warp_size) noexcept {
    return warp_size == 32 && hip_is_gfx12_arch(gcn_arch);
}

// Capability model for an AMD ROCm/HIP device:
// - cc stays 0 (not an NVIDIA compute capability; CUDA-specific SM heuristics never fire).
// - mma_m16n8 / ldmatrix stay false (NVIDIA PTX MMA paths are refused, never emulated).
// - dp4a is true on wave32 RDNA3/RDNA4 (`v_dot4_i32_iu8` / `__builtin_amdgcn_sudot4`).
// - graph_side_branches stays false (ROCm 7.1 hipGraph fork/join adds ~140 us/branch + leaks HSA signals).
constexpr DeviceCaps hip_device_caps_of(std::string_view gcn_arch, int cu_count, int warp_size) noexcept {
    if (warp_size != 32 || !hip_is_wave32_rdna_arch(gcn_arch)) return {};
    DeviceCaps c{};
    c.sm_count = cu_count > 0 ? cu_count : 0;
    c.dp4a = true;
    c.bf16 = true;
    c.graph_side_branches = false;
    return c;
}

}  // namespace tqllm
