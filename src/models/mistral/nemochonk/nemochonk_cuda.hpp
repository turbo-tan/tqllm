#pragma once
// Public CUDA engine entrypoints for NemoChonk (single-GPU and multi-GPU --split layer).
#include "layer_split.hpp"
#include "nemochonk_config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace tqllm {

struct Engine;
class TpComm;

std::unique_ptr<Engine> make_nemochonk_engine(const GgufFile & g, NemoChonkConfig cfg, uint32_t context,
                                              LayerRange range, std::shared_ptr<TpComm> comm = {},
                                              size_t expert_budget = 0, size_t keep_free = 0,
                                              size_t * planned_experts = nullptr, size_t host_avail = 0,
                                              bool enable_mtp = false, bool prompt_cache = true,
                                              int prefill_int8 = -1, size_t vram_cap_bytes = 0);

// Calibrate CPU-lane / DDR / PCIe speeds once before any local rank pins HostTier RAM chunks.
void nemochonk_calibrate_cpu_lane(Engine & engine);

// Attach/fit elastic pinned host expert tier chunks after --fit settles (avoids pinning RAM during OOM retries).
void nemochonk_fit_host_tier(Engine & engine);

// Test helper: current VRAM slot capacity of a MoE layer's expert bank (0 if unbanked or non-MoE).
int nemochonk_bank_capacity(const Engine & engine, int layer);

}  // namespace tqllm
