#pragma once
// CUDA-free wide prompt-MoE dispatch policy helpers for X3 (shared by window.hpp and CPU tests).
namespace tqllm {
namespace x3 {

// Max wide prompt-MoE parts per launch: big-SM cards (e.g. RTX PRO 6000: 188 SM / 128 MiB L2)
// allow 16 BN=64 parts (1024 tokens) per list; smaller GPUs (GB10, RTX 30/50) stay at 8.
constexpr int xw_pmoe_max_wide_parts(int dev_sms, int pass_n, int wide_n, int max_parts) noexcept {
    const int cap = (pass_n == wide_n && dev_sms >= 128) ? 16 : 8;
    return cap < max_parts ? cap : max_parts;
}

// Minimum tokens in a prompt-expert run to enter the BN=64 wide path directly (lower for wide-K down matrices).
constexpr int xw_pmoe_wide_min_tokens(int cols, int narrow_n) noexcept {
    const int two_n = 2 * narrow_n;
    return (cols >= 4096 && 24 < two_n) ? 24 : two_n;
}

}  // namespace x3
}  // namespace tqllm
