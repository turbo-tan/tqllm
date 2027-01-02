#pragma once

#include "ds41_config.hpp"
#include "ds41_dspark_config.hpp"
#include "ds41_plan.hpp"
#include "layer_split.hpp"

#include <memory>

namespace tqllm {

struct Engine;
class TpComm;

struct Ds41TargetVram {
    uint64_t non_expert_bytes = 0;
    uint64_t head_bytes = 0;
    uint64_t routed_expert_bytes = 0;
    uint64_t max_expert_slot_bytes = 0;
    uint64_t total_tensor_bytes = 0;
    bool cpu_lane_supported = false;  // true when untiled target routed experts support HostTierCpuExec
    bool cpu_lane_tileable = false;   // true when tileable routed experts support CPU lane under partial-RAM
};

std::vector<uint64_t> ds41_split_costs(const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                                       uint64_t total_free_budget = 0, bool reference_quant = true);
// Breakdown of target DS41 VRAM needs (non-expert weights+KV, output.weight, 100% routed experts).
Ds41TargetVram ds41_target_vram_bytes(const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                                      bool reference_quant = true);
// True when every routed expert type in `info` has a registered CUDA WeightFormat supporting expert_matvec().
bool ds41_dspark_gpu_experts_supported(const Ds41DsparkSplitInfo &info);
std::unique_ptr<Engine> make_ds41_engine(const GgufFile &g, Ds41Config cfg, uint32_t context,
                                        LayerRange range, std::shared_ptr<TpComm> comm = {},
                                        size_t expert_budget = 0, bool reference_quant = true,
                                        size_t keep_free = 0, size_t *planned_experts = nullptr, bool prompt_reuse = true,
                                        size_t host_avail = 0, const std::string &draft_model = "",
                                        bool dspark_cpu_experts = false, int prefill_int8 = -1);
// Planned layer-major prefill window (0 = disabled). Multi-GPU layer splits negotiate min across ranks after fit keeps a load.
int ds41_prefill_window(const Engine &engine);
void ds41_set_prefill_window(Engine &engine, int window);
// True when any local banked MoE layer has fewer VRAM slots than n_experts; used to resolve DSpark auto conf across ranks.
bool ds41_has_partial_experts(const Engine &engine);
bool ds41_has_fast_host_tier(const Engine &engine);
void ds41_sync_dspark_conf(Engine &engine, bool cluster_any_partial, bool cluster_fast_host_tier = false);
// Calibrate CPU-lane / DDR / PCIe speeds once before any local rank pins HostTier RAM chunks.
void ds41_calibrate_cpu_lane(Engine &engine);
// Planned HostTier budget summary for coordinating fair startup chunk caps across local multi-GPU ranks.
Ds41HostTierBudget ds41_host_tier_budget(const Engine &engine);
// Attach/fit elastic pinned host expert tier chunks after --fit settles (avoids pinning host RAM during OOM retries).
void ds41_fit_host_tier(Engine &engine, int max_chunks = -1, int explicit_reserve_override = -1);
// Tests: every layer-major prefill lends all banks (built ones through the ledger) as if memory were short, computing
// borrowed layers on temporary banks of `temp_slots` (0: the default size); and the capacity of a layer's bank (0: none).
void ds41_force_prefill_borrow(Engine &engine, bool on, int temp_slots = 0);
int ds41_bank_capacity(const Engine &engine, int layer);

}  // namespace tqllm
