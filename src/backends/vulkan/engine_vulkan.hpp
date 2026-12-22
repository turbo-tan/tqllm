#pragma once
// The Vulkan engine (engine_vulkan.cpp): dense Qwen3.5 GGUF (Gated DeltaNet + gated attention) with GGUF Q4_K / Q5_K /
// Q6_K / Q8_0 weights read as stored, FP32 activations, FP16 K/V cache. One token per step; greedy head on the GPU.
#include "../../engine/engine.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
// Resolve -ub / --ubatch-size for Vulkan prefill buffers, clamped to the engine chunk capacity.
inline uint32_t vulkan_resolve_ubatch(int ubatch, uint32_t max_chunk = 512) {
    if (ubatch <= 0) return max_chunk;
    return std::min(max_chunk, uint32_t(ubatch));
}
// Bound each prefill submission chunk as attention context grows so individual GPU command buffers stay under OS watchdog limits.
inline uint32_t vulkan_prefill_chunk(uint32_t base_chunk, uint32_t pos, uint32_t remaining) {
    uint32_t cap = base_chunk;
    if (pos >= 32768) cap = std::min(cap, 128u);
    else if (pos >= 16384) cap = std::min(cap, 256u);
    return std::min(remaining, std::max(1u, cap));
}
// the GGUF is a model this engine serves (dense qwen35, no MTP layers); `why` names what it is not
bool vulkan_qwen35_supported(const std::filesystem::path & model, std::string * why = nullptr);
// the logits of the last sampling step of a Vulkan engine (host copy; tools and gates only)
std::vector<float> vulkan_last_logits(Engine & engine);
// GPU time per kernel of one decode step at position `pos` (the first 255 dispatches, serialised), as a table
std::string vulkan_profile(Engine & engine, uint32_t token, uint32_t pos);
// GPU time per kernel of one prefill pass over the first tokens (up to one chunk) from position 0, serialised
std::string vulkan_profile_prefill(Engine & engine, const std::vector<uint32_t> & tokens);
// MoE engine: seconds spent so far in GPU segments (submit to fence) and in the CPU experts (routing included)
std::pair<double, double> vulkan_moe_seconds(Engine & engine);
// share of routed expert selections so far that ran on the card (hot experts)
double vulkan_moe_hit_rate(Engine & engine);
std::unique_ptr<Engine> make_vulkan_qwen35_engine(const std::string & weights, const std::string & tokenizer, uint32_t context,
                                                  int slots, const EngineOptions & options);
std::vector<float> vulkan_inkling_last_logits(Engine & engine);
// qwen4exp (Flash-Next / Qwen4-35B-A3B): routed experts in per-layer slot pools on the card, dense attention up to the indexer width, QSA sparse attention beyond it
bool vulkan_qwen4_supported(const std::filesystem::path & model);
std::unique_ptr<Engine> make_vulkan_qwen4_engine(const std::string & weights, const std::string & tokenizer, uint32_t context,
                                                 int slots, const EngineOptions & options);
std::vector<float> vulkan_qwen4_last_logits(Engine & engine);
double vulkan_qwen4_hit_rate(Engine & engine);
std::string vulkan_qwen4_profile(Engine & engine, uint32_t token, uint32_t pos);
std::string vulkan_qwen4_profile_b8(Engine & engine, const std::vector<uint32_t> & tokens, uint32_t pos);
bool vulkan_inkling_supported(const std::filesystem::path & model);
std::unique_ptr<Engine> make_vulkan_inkling_engine(const std::string & weights, const std::string & tokenizer, uint32_t context,
                                                   int slots, const EngineOptions & options);
// Muse-Glimmer-1.5 dense (hybrid SWA RoPE + global NoPE, TQT / TQT3 / K-quant / Q8_0 / BF16 / F32, VRAM + GTT spill)
bool vulkan_muse_supported(const std::filesystem::path & model);
std::unique_ptr<Engine> make_vulkan_muse_engine(const std::string & weights, const std::string & tokenizer, uint32_t context,
                                                int slots, const EngineOptions & options);
std::unique_ptr<Engine> make_vulkan_muse_engine_with_vram_budget(const std::string & weights, uint32_t context, size_t vram_budget_bytes);
std::vector<float> vulkan_muse_last_logits(Engine & engine);
}  // namespace tqllm
