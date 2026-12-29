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

// Minimum tokens in a prompt-expert run to enter the BN=64 wide path directly.
// Keeps the original > 2 * narrow_n (33) threshold on < 128-SM GPUs; big-SM cards (>= 128 SMs)
// enter earlier (24 for cols >= 4096 down matrices, 2 * narrow_n otherwise).
constexpr int xw_pmoe_wide_min_tokens(int cols, int narrow_n, int dev_sms) noexcept {
    const int two_n = 2 * narrow_n;
    if (dev_sms < 128) return two_n + 1;
    return (cols >= 4096 && 24 < two_n) ? 24 : two_n;
}

}  // namespace x3
}  // namespace tqllm
