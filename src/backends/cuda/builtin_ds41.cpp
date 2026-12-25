#include "split_launch.hpp"
#include "builtin_models.hpp"
#include "device_caps.hpp"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "ds41_cuda.hpp"
#include "ds41_dspark_config.hpp"
#include "ds41_plan.hpp"
#include "ds41_split.hpp"
#include "hf_folder.hpp"
#include "host_expert_tier_plan.hpp"
#include "host_tier_cpu_exec.hpp"

#include <array>

// DeepSeek-V4.1-Flash: one card or --split layer, with the memory fit and the placement of a DSpark drafter's experts.
namespace tqllm {
namespace {
bool ds41_prompt_reuse(const EngineOptions &o) {
    return o.prompt_cache_set ? o.prompt_cache : tail_prefill_reuse(o);
}

void check_ds41_split(TpComm &comm, const GgufFile &g, const Ds41Config &cfg, uint32_t context,
                      const EngineOptions &o, uint64_t margin) {
    uint64_t layout = 14695981039346656037ull;
    auto add = [&](int v) { layout = (layout ^ uint32_t(v)) * 1099511628211ull; };
    for (int v : {cfg.n_layer, cfg.hidden, cfg.hc_mult, cfg.head_dim, cfg.indexer_head_dim, cfg.indexer_top_k,
                  cfg.candidate_source_layer, cfg.candidate_block_size, cfg.vocab, int(g.num("tokenizer.ggml.eos_token_id", 1))})
        add(v);
    for (const auto *values : {&cfg.compress_ratios, &cfg.kv_src_of, &cfg.topk_src_of})
        for (int v : *values) add(v);
    add(ds41_prompt_reuse(o));
    add(o.prefill_int8 + 2);
    add(o.draft_model.empty() ? 0 : 1);
    for (unsigned char ch : o.draft_model) add(int(ch));
    const std::array<uint64_t, 5> mine{context, o.fit, o.fit_min_ctx, margin, layout};
    std::vector<uint64_t> ranks(mine.size() * comm.world());
    comm.ctl_all_gather(mine.data(), ranks.data(), sizeof mine);
    for (int r = 0; r < comm.world(); ++r)
        if (!std::equal(mine.begin(), mine.end(), ranks.begin() + r * mine.size()))
            throw std::invalid_argument(
                "deepseek41: all layer-split ranks need the same context, fit settings, prompt cache, --prefill-int8, model layout, and drafter (-md)");
}

// --split layer: each rank loads its layers; the ranks first agree on the layer ranges (by each card's free memory, or
// --split-at). With the memory fit (-fit, default on) all ranks load at the same context, gather their memory readings
// and -fitl settings over the control sockets, then take the same step (src/engine/split_fit.hpp).
// -fit off: one load at the requested context, as before.
std::unique_ptr<LockstepEngine> split_ds41_rank(const GgufFile & ds, uint32_t c, int slots,
                                                const EngineOptions & o_in, std::shared_ptr<TpComm> comm) {
    try {
    EngineOptions o = o_in;
    const long reserve_mb = fit_slot_reserve_mb(o.slot_reserve_mb, !o.draft_model.empty() || o.native_mtp);
    const uint64_t margin = fit_margin(o.fit, o.fit_target_mb, false) + (slots > 1 ? uint64_t(slots) * (uint64_t(reserve_mb) << 20) : 0);
    Ds41Config ds_cfg;
    LayerRange ds_range{};
    size_t expert_bytes = 0;
    size_t shared_host_avail = 0;
    bool dspark_cpu_experts = false;
    {
        std::vector<uint64_t> cost; uint64_t fixed = 0;
        std::function<bool(uint32_t)> clean_cut;
        int max_last_cut = -1;
        const size_t fr = device_free_bytes();
        ds_cfg = ds41_parse_config(ds);
        ds41_validate_schema(ds, ds_cfg);
        check_ds41_split(*comm, ds, ds_cfg, c, o, margin);
        const uint64_t base_fixed = std::max(uint64_t(2) << 30, margin);
        const uint64_t head_bytes = ds.tensors.at("output.weight").bytes;
        const bool is_last = comm->rank() == comm->world() - 1;
        const Ds41DsparkSplitInfo my_dspark =
            (is_last && !o.draft_model.empty()) ? ds41_dspark_split_info(o.draft_model) : Ds41DsparkSplitInfo{};
        // output.weight and DSpark are allocated only on the last rank (hi == n_layer), not on every rank:
        // only the last rank opens the drafter header and broadcasts its footprint and lowest tap via SplitInit.
        fixed = base_fixed;
        const uint64_t my_fixed = base_fixed + (is_last ? (head_bytes + uint64_t(my_dspark.vram_bytes)) : 0);
        const uint64_t my_budget = fr > my_fixed ? uint64_t(fr) - my_fixed : 0;
        const uint64_t dspark_non_exp = my_dspark.vram_bytes > my_dspark.routed_expert_bytes
                                            ? uint64_t(my_dspark.vram_bytes - my_dspark.routed_expert_bytes)
                                            : 0;
        const uint64_t my_fixed_cpu = base_fixed + (is_last ? (head_bytes + dspark_non_exp) : 0);
        const uint64_t my_budget_cpu = fr > my_fixed_cpu ? uint64_t(fr) - my_fixed_cpu : 0;
        const uint64_t my_host_avail = uint64_t(host_available_ram_bytes());
        const Ds41TargetVram target_vram = ds41_target_vram_bytes(ds, ds_cfg, c, /*reference_quant=*/true);
        int my_coherent = 0;
        {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&my_coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess)
                my_coherent = 0;
        }
        const int local_r = std::max(1, comm->local_ranks());
        const int world_r = std::max(local_r, comm->world());
        const int approx_rank_layers = std::max(1, (ds_cfg.n_layer + world_r - 1) / world_r);
        const uint64_t approx_rank_exp =
            (target_vram.routed_expert_bytes + uint64_t(world_r) - 1u) / uint64_t(world_r);
        const uint64_t min_tier_bytes =
            uint64_t(std::max(ds_cfg.n_experts_used * approx_rank_layers, 256)) * target_vram.max_expert_slot_bytes;
        const uint64_t my_engram_b =
            (!ds_cfg.engram_layers.empty() && comm->rank() == 0)
                ? uint64_t(ds41_plan_engram_cache_bytes(host_ram_bytes(), std::getenv("TQLLM_DS41_ENGRAM_CACHE_MB")))
                : 0u;
        const bool my_model_exceeds_ram =
            host_ram_bytes() > 0 &&
            std::max(target_vram.routed_expert_bytes, target_vram.total_tensor_bytes) > uint64_t(host_ram_bytes());
        const uint64_t my_usable_tier_bytes = my_coherent ? 0u : ds41_effective_host_tier_bytes(
            my_host_avail, uint64_t(host_ram_bytes()), approx_rank_exp, target_vram.routed_expert_bytes,
            local_r, world_r, min_tier_bytes,
            ds41_parse_host_tier_env(std::getenv("TQLLM_HOST_TIER")), is_wsl(),
            HostTierCpuExec::default_threads() > 0, my_engram_b, ds41_os_direct_io_supported(),
            my_model_exceeds_ram);
        struct SplitInit {
            uint64_t vram_budget, vram_budget_cpu_dspark, host_avail, dspark_bytes, dspark_routed_bytes;
            int64_t min_tap;
            uint64_t dspark_cpu_flags;
            uint64_t usable_tier_bytes;
        };
        const bool my_dspark_gpu_ok = ds41_dspark_gpu_experts_supported(my_dspark);
        const uint64_t my_cpu_flags = (my_dspark.cpu_offload_supported ? 1ull : 0ull) |
                                      (my_dspark_gpu_ok ? 2ull : 0ull) |
                                      (target_vram.cpu_lane_supported ? 4ull : 0ull) |
                                      (target_vram.cpu_lane_tileable ? 8ull : 0ull) |
                                      (my_model_exceeds_ram ? 16ull : 0ull);
        const SplitInit mine{my_budget, my_budget_cpu, my_host_avail, uint64_t(my_dspark.vram_bytes),
                             uint64_t(my_dspark.routed_expert_bytes), int64_t(my_dspark.min_target_layer),
                             my_cpu_flags, my_usable_tier_bytes};
        std::vector<SplitInit> all_init(static_cast<size_t>(comm->world()));
        comm->ctl_all_gather(&mine, all_init.data(), sizeof mine);
        uint64_t dspark_bytes = all_init.back().dspark_bytes;
        const uint64_t dspark_routed = all_init.back().dspark_routed_bytes;
        const bool dspark_cpu_ok = (all_init.back().dspark_cpu_flags & 1ull) != 0;
        const bool dspark_gpu_ok = (all_init.back().dspark_cpu_flags & 2ull) != 0;
        const bool last_model_exceeds_ram = (all_init.back().dspark_cpu_flags & 16ull) != 0;
        const int min_tap = int(all_init.back().min_tap);
        max_last_cut = min_tap;
        uint64_t total_budget = 0;
        uint64_t min_host_avail = my_host_avail;
        uint64_t cluster_tier_bytes = 0;
        bool cluster_cpu_supported = true;
        bool cluster_cpu_tileable = true;
        for (const auto &r : all_init) {
            total_budget += r.vram_budget;
            if (r.host_avail && (!min_host_avail || r.host_avail < min_host_avail)) min_host_avail = r.host_avail;
            cluster_tier_bytes += r.usable_tier_bytes;
            cluster_cpu_supported = cluster_cpu_supported && ((r.dspark_cpu_flags & 4ull) != 0);
            cluster_cpu_tileable = cluster_cpu_tileable && ((r.dspark_cpu_flags & 8ull) != 0);
        }
        if (all_init.back().usable_tier_bytes == 0) cluster_tier_bytes = 0;
        shared_host_avail = (comm->local_ranks() == comm->world()) ? size_t(min_host_avail) : size_t(my_host_avail);
        // When the target DS41 model does not fit 100% of routed experts in cluster VRAM and the DSpark
        // drafter has CPU-kernel-backed experts (e.g. GGUF MXFP4/X3 when VRAM is tight or target lacks
        // CPU-lane, or CPU-only NVFP4), offload DSpark's routed experts to CPU RAM.
        // Derive all placement inputs purely from `all_init` so multi-host ranks agree identically.
        const uint64_t last_host_avail = all_init.back().host_avail;
        const uint64_t last_rank_vram = all_init.back().vram_budget;
        const uint64_t avail_vram_for_exp = total_budget > target_vram.non_expert_bytes
                                                ? (total_budget - target_vram.non_expert_bytes)
                                                : 0;
        const bool target_cpu_lane = ds41_target_cpu_lane_effective(
            cluster_cpu_supported, cluster_cpu_tileable,
            target_vram.routed_expert_bytes, avail_vram_for_exp, cluster_tier_bytes, last_model_exceeds_ram);
        // total_budget already deducted head_bytes and full dspark_bytes on the last rank.
        dspark_cpu_experts = ds41_should_offload_dspark_experts(
            dspark_cpu_ok, dspark_bytes, dspark_routed,
            target_vram.non_expert_bytes + target_vram.routed_expert_bytes, total_budget, last_host_avail,
            dspark_gpu_ok, target_cpu_lane, last_rank_vram);
        if (dspark_cpu_experts) {
            dspark_bytes -= dspark_routed;
            total_budget = total_budget - all_init.back().vram_budget + all_init.back().vram_budget_cpu_dspark;
        }
        cost = ds41_split_costs(ds, ds_cfg, c, total_budget, /*reference_quant=*/true);
        if (!cost.empty()) cost.back() += head_bytes + dspark_bytes;
        clean_cut = [&ds_cfg, min_tap](uint32_t cut) {
            return ds41_cut(ds_cfg, int(cut)).clean() && (min_tap < 0 || int(cut) <= min_tap);
        };
        const auto ranges = agree_split(*comm, cost, fixed, fr, o.split_at, {}, clean_cut, max_last_cut);
        o.split_at = range_bounds(ranges);
        ds_range = ranges[size_t(comm->rank())];
    }
    auto load = [&](uint32_t ctx) {
        return make_ds41_engine(ds, ds_cfg, ctx, ds_range, comm, 0, true, margin, &expert_bytes,
                                ds41_prompt_reuse(o), shared_host_avail, o.draft_model, dspark_cpu_experts,
                                o.prefill_int8);
    };
    auto sync_ds41_window = [&](Engine &e) {
        // Synchronize all ranks before serializing HostTier calibration + chunk attachment so a faster-loading
        // rank (e.g. without mmproj) never runs CPU/DDR calibration while peers are still loading weights.
        {
            int32_t ready = 1;
            std::vector<int32_t> all_ready(static_cast<size_t>(comm->world()), 0);
            comm->ctl_all_gather(&ready, all_ready.data(), sizeof ready);
        }
        // Pass 1: calibrate CPU/DDR/PCIe one rank at a time BEFORE any rank pins tens of GiB via cudaMallocHost,
        // eliminating both cross-rank contention and kernel page-compaction jitter during measurement.
        for (int turn = comm->world() - 1; turn >= 0; --turn) {
            if (comm->rank() == turn) ds41_calibrate_cpu_lane(e);
            int32_t bar = turn;
            std::vector<int32_t> bars(static_cast<size_t>(comm->world()), 0);
            comm->ctl_all_gather(&bar, bars.data(), sizeof bar);
        }
        // Pass 2: coordinate fair per-rank startup chunk caps from actual post-load host RAM on single-node
        // multi-GPU so the first rank to attach never starves later local ranks, then attach serially.
        int my_startup_cap = -1;
        if (comm->local_ranks() == comm->world() && comm->local_ranks() > 1) {
            const Ds41HostTierBudget mine = ds41_host_tier_budget(e);
            std::vector<Ds41HostTierBudget> all_tier(static_cast<size_t>(comm->world()));
            comm->ctl_all_gather(&mine, all_tier.data(), sizeof mine);
            my_startup_cap = ds41_host_tier_startup_caps(all_tier)[size_t(comm->rank())];
        }
        for (int turn = comm->world() - 1; turn >= 0; --turn) {
            if (comm->rank() == turn) ds41_fit_host_tier(e, my_startup_cap);
            int32_t bar = turn;
            std::vector<int32_t> bars(static_cast<size_t>(comm->world()), 0);
            comm->ctl_all_gather(&bar, bars.data(), sizeof bar);
        }
        struct WinSync { int32_t win; int32_t any_partial; int32_t fast_tier; };
        const WinSync mine{
            int32_t(ds41_prefill_window(e)),
            ds41_has_partial_experts(e) ? 1 : 0,
            ds41_has_fast_host_tier(e) ? 1 : 0,
        };
        std::vector<WinSync> all(static_cast<size_t>(comm->world()));
        comm->ctl_all_gather(&mine, all.data(), sizeof mine);
        int agreed = mine.win;
        bool cluster_partial = false;
        bool cluster_fast_tier = true;
        for (const auto &r : all) {
            agreed = std::min(agreed, int(r.win));
            if (r.any_partial) cluster_partial = true;
            if (!r.fast_tier) cluster_fast_tier = false;
        }
        ds41_set_prefill_window(e, agreed);
        ds41_sync_dspark_conf(e, cluster_partial, cluster_fast_tier);
    };
    auto wrap = [&](std::unique_ptr<Engine> e) {
        return std::make_unique<LockstepEngine>(std::move(e), std::make_shared<TpChannel>(comm), comm->rank());
    };
    return wrap(run_split_fit(*comm, c, margin, slots, o, load, expert_bytes, sync_ds41_window));
    } catch (...) {
        comm->shutdown();
        throw;
    }
}

std::unique_ptr<Engine> split_ds41_inproc(const GgufFile & ds, uint32_t c, int slots, const EngineOptions & o_in,
                                          const std::vector<int> & devices) {
    return run_inproc_split("deepseek41", devices, [&](int r, int world, std::shared_ptr<TpComm> comm_r) {
        EngineOptions ro = o_in;
        ro.tp_rank = r;
        ro.tp_world = world;
        return split_ds41_rank(ds, c, slots, ro, std::move(comm_r));
    });
}
}  // namespace

void register_ds41() {
    register_engine({"deepseek41", [](const std::filesystem::path &p) {
                         return (p.extension() == ".gguf" && gguf_architecture(p.string()) == "deepseek41") ||
                                hf_folder_arch(p.string()) == "deepseek41";
                     }, [](const std::string &m, const std::string &, uint32_t c, int slots, const EngineOptions &o) {
                         one_slot(slots, "DeepSeek-V4.1");
                         tqllm::require_mma("DeepSeek-V4.1 (CUDA engine)");
                         if (o.native_mtp || !o.lora.empty())
                             throw std::invalid_argument("DeepSeek-V4.1 does not support --mtp or LoRA (pass a DSpark drafter via -md)");
                         if (o.split_experts || (o.tp_world > 1 && !o.split_layers))
                             throw std::invalid_argument("DeepSeek-V4.1 uses --split layer for multiple GPUs");
                         const auto g = gguf_open(m);
                         if (o.split_layers) {
                             return launch_layer_split(
                                 o,
                                 [&]() -> std::unique_ptr<Engine> { return split_ds41_rank(g, c, slots, o, split_comm(o, "ds41-v7")); },
                                 [&](const std::vector<int> & devices) {
                                     return split_ds41_inproc(g, c, slots, o, devices);
                                 });
                         }
                         const auto cfg = ds41_parse_config(g);
                         const uint32_t layers = cfg.n_layer;
                         const uint64_t margin = fit_margin(o.fit, o.fit_target_mb, false);
                         const bool reuse = ds41_prompt_reuse(o);
                         return run_single_fit("DeepSeek-V4.1", c, margin, o,
                                               [&](uint32_t ctx, size_t * planned) {
                                                   return make_ds41_engine(g, cfg, ctx, {0, layers}, {}, 0, true, margin,
                                                                           planned, reuse, 0, o.draft_model, false,
                                                                           o.prefill_int8);
                                               },
                                               [](Engine & e) { ds41_fit_host_tier(e); });
                     }, false});  // routed experts run int8-activation MMQ: no exact path yet
}
}  // namespace tqllm
