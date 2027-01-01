#pragma once
// Public CUDA engine entrypoints for NemoChonk (single-GPU and multi-GPU --split layer).
#include "layer_split.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace tqllm {

struct Engine;
struct SplitFitHint;
class TpComm;

// Runtime capability checks for load-time --dense-quant (shared by builtin_nemochonk.cpp and NemoChonkCuda).
bool nemochonk_can_dense_requant();
bool nemochonk_can_fp8_requant();
bool nemochonk_can_nvfp4_requant();
void nemochonk_require_dense_quant_caps(NemoChonkDenseQuant dq);

std::unique_ptr<Engine> make_nemochonk_engine(const GgufFile & g, NemoChonkConfig cfg, uint32_t context,
                                              LayerRange range, std::shared_ptr<TpComm> comm = {},
                                              size_t expert_budget = 0, size_t keep_free = 0,
                                              size_t * planned_experts = nullptr, size_t host_avail = 0,
                                              bool enable_mtp = false, bool prompt_cache = true,
                                              int prefill_int8 = -1,
                                              NemoChonkDenseQuant dense_quant = NemoChonkDenseQuant::Off,
                                              SplitFitHint * fit_hint = nullptr,
                                              int chunk_override = 0, int super_max_override = 0,
                                              std::optional<size_t> host_tier_rank_budget = std::nullopt);

// Calibrate CPU-lane / DDR / PCIe speeds once before any local rank pins HostTier RAM chunks.
void nemochonk_calibrate_cpu_lane(Engine & engine);

// Attach/fit elastic pinned host expert tier chunks after --fit settles (avoids pinning RAM during OOM retries).
void nemochonk_fit_host_tier(Engine & engine);
// Initializes incremental background preloading for layers whose bank holds every expert so the server can accept
// requests immediately; call it on every rank after the last rank attached its host tier.
void nemochonk_init_background_preload(Engine & engine);
// Synchronously loads every expert of the layers whose bank holds all of them (used by tests that require full
// banks immediately). Safe to run on all ranks of a split at once.
void nemochonk_preload_banks(Engine & engine);

// Test helper: current VRAM slot capacity of a MoE layer's expert bank (0 if unbanked or non-MoE).
int nemochonk_bank_capacity(const Engine & engine, int layer);

// Test helper: whether every expert of a MoE layer is loaded in its VRAM bank.
bool nemochonk_bank_full(const Engine & engine, int layer);

// Test helper: counters and live captured graph count for decode/verify CUDA graphs.
struct NemoChonkGraphStats {
    uint64_t captures = 0;
    uint64_t replays = 0;
    uint64_t invalidations = 0;
    size_t live_execs = 0;
};
NemoChonkGraphStats nemochonk_decode_graph_stats(const Engine & engine);

}  // namespace tqllm
