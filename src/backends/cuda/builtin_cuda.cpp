// The engines a CUDA build serves, in match order (first match wins). Flash-Next (.tqfn) registers itself from
// src/models/qwen/qwen4exp/tqserve_flashnext.cpp, which only tqserve links.
#include "split_fit.hpp"
#include "fit_context.hpp"
#include "../../engine/lockstep.hpp"
#include "../../engine/registry.hpp"
#include "../../core/tp_comm.hpp"
#include "../../core/split_bounds.hpp"
#include "cuda_engines.hpp"
#include "gemma4_engine.hpp"
#include "ds41_cuda.hpp"
#include "ds41_dspark_config.hpp"
#include "ds41_plan.hpp"
#include "ds41_split.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_plan.hpp"
#include "host_expert_tier_plan.hpp"
#include "host_tier_cpu_exec.hpp"
#include "int8_gemm.cuh"
#include "fp8_gemm.cuh"
#include "formats/weight/nvfp4_mma_experts.cuh"
#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "hf_folder.hpp"
#include "fitq_file.hpp"
#include "device_caps.hpp"
#include "nlohmann/json.hpp"

#include <cuda_runtime.h>
#include <array>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace tqllm {
namespace {
// a GGUF file or a Hugging Face checkpoint folder (src/core/hf) is dispatched by its architecture
bool gguf_like(const std::filesystem::path & p) { return p.extension() == ".gguf" || hf_folder(p.string()); }
std::filesystem::path model_dir(const std::filesystem::path & p) { return std::filesystem::is_directory(p) ? p : p.parent_path(); }
std::string model_type(const std::filesystem::path & dir) {
    std::ifstream in(dir / "config.json");
    if (!in) throw std::runtime_error("cannot open model config: " + (dir / "config.json").string());
    std::stringstream ss;
    ss << in.rdbuf();
    const Json root = parse_json(ss.str());
    const Json * t = root.get("model_type");
    return t ? t->str : std::string();
}
bool is_qwen35_checkpoint(const std::filesystem::path & p) {
    try { return model_type(model_dir(p)) == "qwen3_5"; } catch (const std::exception &) { return false; }
}
struct TpChannel final : ByteChannel {
    explicit TpChannel(std::shared_ptr<TpComm> t) : tp(std::move(t)) {}
    void send(const void * p, size_t n) override { tp->ctl_send(p, n); }
    void recv(void * p, size_t n) override { tp->ctl_recv(p, n); }
    bool alive() const noexcept override { return tp->alive(); }
    void shutdown() noexcept override { tp->shutdown(); }
    std::shared_ptr<TpComm> tp;
};

bool ds41_prompt_reuse(const EngineOptions &o) {
    return o.prompt_cache_set ? o.prompt_cache : tail_prefill_reuse(o);
}

bool nemochonk_prompt_reuse(const EngineOptions & o) {
    return o.prompt_cache_set ? o.prompt_cache : true;
}

std::unique_ptr<Engine> run_split_fit(TpComm & comm, uint32_t req_ctx, uint64_t margin, int slots,
                                      const EngineOptions & opt, const std::function<std::unique_ptr<Engine>(uint32_t)> & load,
                                      const size_t & exp_bytes, const std::function<void(Engine &)> & after_keep) {
    if (!opt.fit) {
        auto e = load(req_ctx);
        after_keep(*e);
        return e;
    }
    SplitFit fit(req_ctx, opt.fit_min_ctx, margin);
    struct Wire { uint32_t ctx; uint32_t loaded; uint64_t free_b, total_b; uint32_t lossy, pad; };
    for (uint32_t ctx = req_ctx;;) {
        auto e = fit_try_load([&] { return load(ctx); }, [] { cudaGetLastError(); });
        size_t tot = 0;
        size_t free_now = device_free_bytes(&tot);
        free_now = free_now > exp_bytes ? free_now - exp_bytes : 0;
        const Wire mine{ctx, e ? 1u : 0u, e ? uint64_t(free_now) : 0u, uint64_t(tot), opt.fit_lossy ? 1u : 0u, 0u};
        std::vector<Wire> all(size_t(comm.world()));
        comm.ctl_all_gather(&mine, all.data(), sizeof mine);
        std::vector<SplitLoad> ranks;
        for (size_t r = 0; r < all.size(); ++r) {
            if (all[r].ctx != ctx)
                throw std::runtime_error("--split layer: the ranks lost step in the memory fit (context " + std::to_string(ctx) + " here, " +
                                         std::to_string(all[r].ctx) + " on rank " + std::to_string(r) + ")");
            ranks.push_back({all[r].loaded != 0, all[r].free_b, all[r].total_b, all[r].lossy != 0});
        }
        const SplitFitStep step = fit.next(ctx, ranks);
        if (step.kind != SplitFitStep::keep || ctx != req_ctx)
            for (size_t r = 0; r < ranks.size(); ++r) {
                char line[160];
                if (!ranks[r].loaded) std::snprintf(line, sizeof line, "out of memory while loading");
                else std::snprintf(line, sizeof line, "%.2f GB free (%s %.2f GB margin)", double(ranks[r].free_b) / 1e9,
                                   ranks[r].free_b < margin ? "<" : ">=", double(margin) / 1e9);
                std::fprintf(stderr, "tqllm: fit: --split layer rank %zu at context %u: %s\n", r, ctx, line);
            }
        if (step.kind == SplitFitStep::keep) {
            if (ctx != req_ctx) {
                e->note = "to fit " + std::to_string(slots) + " slot(s) x " + std::to_string(req_ctx) + " on all " +
                          std::to_string(comm.world()) + " GPUs (--split layer): context " + std::to_string(ctx);
                std::fprintf(stderr, "tqserve: fit: %s (choose yourself with a smaller --context or --split-at)\n", e->note.c_str());
            }
            after_keep(*e);
            return e;
        }
        e.reset();
        cudaGetLastError();
        if (step.kind == SplitFitStep::fail || step.ctx == ctx) throw std::runtime_error(fit.failure(ctx));
        std::fprintf(stderr, "tqllm: fit: --split layer: every rank loads again at context %u\n", step.ctx);
        ctx = step.ctx;
    }
}

std::unique_ptr<Engine> run_single_fit(const char * label, uint32_t req_ctx, uint64_t margin,
                                       const EngineOptions & opt,
                                       const std::function<std::unique_ptr<Engine>(uint32_t, size_t *)> & load,
                                       const std::function<void(Engine &)> & after_keep) {
    if (!opt.fit) {
        auto e = load(req_ctx, nullptr);
        after_keep(*e);
        return e;
    }
    SplitFit fit(req_ctx, opt.fit_min_ctx, margin);
    for (uint32_t ctx = req_ctx;;) {
        size_t planned_exp = 0;
        auto e = fit_try_load([&] { return load(ctx, &planned_exp); }, [] { cudaGetLastError(); });
        size_t tot = 0;
        size_t fr = device_free_bytes(&tot);
        if (opt.vram_budget_mb > 0) {
            const size_t cap_b = size_t(opt.vram_budget_mb) << 20;
            const size_t used_b = device_process_used_bytes();
            if (used_b > 0) fr = std::min(fr, cap_b > used_b ? (cap_b - used_b) : 0u);
            tot = tot > 0 ? std::min(tot, cap_b) : cap_b;
        }
        fr = fr > planned_exp ? fr - planned_exp : 0;
        const SplitFitStep step = fit.next(ctx, {{e != nullptr, uint64_t(fr), uint64_t(tot)}});
        if (step.kind == SplitFitStep::keep) {
            if (ctx != req_ctx) {
                e->note = "to fit " + std::string(label) + " context " + std::to_string(req_ctx) + ": context " + std::to_string(ctx);
                std::fprintf(stderr, "tqserve: fit: %s (choose yourself with a smaller --context)\n", e->note.c_str());
            }
            after_keep(*e);
            return e;
        }
        e.reset();
        cudaGetLastError();
        if (!opt.fit_lossy)
            throw std::runtime_error(std::string(label) + ": does not fit at the requested context " + std::to_string(req_ctx) +
                                     ", and -fitl off refuses a shorter one. Ask for a smaller --context, or drop -fitl off");
        if (step.kind == SplitFitStep::fail || step.ctx == ctx)
            throw std::runtime_error(std::string(label) + ": out of GPU memory at context " + std::to_string(ctx) +
                                     " (reduce --context or use --split layer)");
        ctx = step.ctx;
    }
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
    add(o.draft_model.empty() ? 0 : 1);
    for (unsigned char ch : o.draft_model) add(int(ch));
    const std::array<uint64_t, 5> mine{context, o.fit, o.fit_min_ctx, margin, layout};
    std::vector<uint64_t> ranks(mine.size() * comm.world());
    comm.ctl_all_gather(mine.data(), ranks.data(), sizeof mine);
    for (int r = 0; r < comm.world(); ++r)
        if (!std::equal(mine.begin(), mine.end(), ranks.begin() + r * mine.size()))
            throw std::invalid_argument(
                "deepseek41: all layer-split ranks need the same context, fit settings, prompt cache, model layout, and drafter (-md)");
}
// --split layer: each rank loads its layers; the ranks first agree on the layer ranges (by each card's free memory, or
// --split-at). With the memory fit (-fit, default on) all ranks load at the same context, gather their memory readings
// and -fitl settings over the control sockets, then take the same step (src/engine/split_fit.hpp).
// -fit off: one load at the requested context, as before.
std::unique_ptr<LockstepEngine> split_engine_rank(const std::string & m, const std::string & t, uint32_t c, int slots,
                                                  const EngineOptions & o_in, std::shared_ptr<TpComm> comm,
                                                  const GgufFile *ds = nullptr) {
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
        if (ds) {
            ds_cfg = ds41_parse_config(*ds);
            ds41_validate_schema(*ds, ds_cfg);
            check_ds41_split(*comm, *ds, ds_cfg, c, o, margin);
            const uint64_t base_fixed = std::max(uint64_t(2) << 30, margin);
            const uint64_t head_bytes = ds->tensors.at("output.weight").bytes;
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
            const Ds41TargetVram target_vram = ds41_target_vram_bytes(*ds, ds_cfg, c, /*reference_quant=*/true);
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
            cost = ds41_split_costs(*ds, ds_cfg, c, total_budget, /*reference_quant=*/true);
            if (!cost.empty()) cost.back() += head_bytes + dspark_bytes;
            clean_cut = [&ds_cfg, min_tap](uint32_t cut) {
                return ds41_cut(ds_cfg, int(cut)).clean() && (min_tap < 0 || int(cut) <= min_tap);
            };
        } else {
            qwen35_split_costs(m, c, slots, o, cost, fixed);
        }
        const auto ranges = agree_split(*comm, cost, fixed, fr, o.split_at, {}, clean_cut, max_last_cut);
        o.split_at = range_bounds(ranges);
        ds_range = ranges[size_t(comm->rank())];
    }
    auto load = [&](uint32_t ctx) {
        return ds ? make_ds41_engine(*ds, ds_cfg, ctx, ds_range, comm, 0, true, margin, &expert_bytes,
                                     ds41_prompt_reuse(o), shared_host_avail, o.draft_model, dspark_cpu_experts)
                  : make_qwen35_split_engine(m, t, ctx, slots, o, comm);
    };
    auto sync_ds41_window = [&](Engine &e) {
        if (!ds) return;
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

std::unique_ptr<Engine> split_engine(const std::string & m, const std::string & t, uint32_t c, int slots,
                                     const EngineOptions & o_in, const GgufFile *ds = nullptr) {
    if (o_in.tp_world < 2) throw std::invalid_argument("--split layer: two or more GPUs (--tp-rank R, --tp-world N)");
    if (o_in.tp_rank > 0 && o_in.tp_peer.empty())
        throw std::invalid_argument("--split layer: rank " + std::to_string(o_in.tp_rank) + " needs --tp-peer (rank 0's address)");
    auto comm = std::make_shared<TpComm>(o_in.tp_rank, o_in.tp_world, o_in.tp_peer.empty() ? "127.0.0.1" : o_in.tp_peer,
                                          o_in.tp_port, ds ? "ds41-v7" : "");
    return split_engine_rank(m, t, c, slots, o_in, std::move(comm), ds);
}

struct InProcSplitState {
    std::shared_ptr<TpComm> root_comm;
    std::vector<std::thread> followers;
    std::mutex mu;
    bool joined = false;

    void stop_and_join() noexcept {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (joined) return;
            joined = true;
            to_join.swap(followers);
        }
        for (auto & th : to_join) {
            if (th.joinable()) th.join();
        }
    }
    ~InProcSplitState() {
        if (root_comm) root_comm->shutdown();
        stop_and_join();
    }
};

template <class MakeRank>
std::unique_ptr<Engine> run_inproc_split(const char * label, const std::vector<int> & devices, MakeRank && make_rank) {
    const int world = int(devices.size());
    std::fprintf(stderr, "tqllm: --split layer: in-process across %d local GPUs (no NCCL)\n", world);
    auto comms = TpComm::make_inproc(devices);

    // Declared BEFORE `state` so if spawning follower r >= 2 throws, `~InProcSplitState` joins earlier followers
    // before these stack locals are destroyed.
    std::mutex init_mu;
    std::condition_variable init_cv;
    int init_done = 0;
    std::vector<std::exception_ptr> errs{static_cast<size_t>(world)};
    std::exception_ptr first_err;
    auto record_err = [&](int r, std::exception_ptr ep) {
        std::lock_guard<std::mutex> lk(init_mu);
        errs[size_t(r)] = ep;
        if (!first_err) first_err = ep;
    };

    auto state = std::make_shared<InProcSplitState>();
    state->root_comm = comms[0];

    for (int r = 1; r < world; ++r) {
        auto comm_r = comms[size_t(r)];
        const int dev_r = devices[size_t(r)];
        state->followers.emplace_back([&, r, dev_r, comm_r] {
            std::unique_ptr<LockstepEngine> rank_engine;
            try {
                if (cudaSetDevice(dev_r) != cudaSuccess) {
                    (void) cudaGetLastError();
                    throw std::runtime_error(std::string(label) + ": cudaSetDevice failed for GPU " + std::to_string(dev_r));
                }
                rank_engine = make_rank(r, world, comm_r);
            } catch (...) {
                record_err(r, std::current_exception());
                if (comm_r) comm_r->shutdown();
                {
                    std::lock_guard<std::mutex> lk(init_mu);
                    ++init_done;
                    init_cv.notify_all();
                }
                return;
            }
            {
                std::lock_guard<std::mutex> lk(init_mu);
                ++init_done;
                init_cv.notify_all();
            }
            try {
                rank_engine->follow();
            } catch (const std::exception & ex) {
                if (comm_r && comm_r->alive()) {
                    std::fprintf(stderr, "tqllm: --split layer rank %d stopped: %s\n", r, ex.what());
                    comm_r->shutdown();
                }
            } catch (...) {
                if (comm_r) comm_r->shutdown();
            }
            rank_engine.reset();
        });
    }

    int saved_dev = -1;
    const bool restore_dev = (cudaGetDevice(&saved_dev) == cudaSuccess && saved_dev != devices[0]);
    if (cudaSetDevice(devices[0]) != cudaSuccess) {
        (void) cudaGetLastError();
        comms[0]->shutdown();
        state->stop_and_join();
        throw std::runtime_error(std::string(label) + ": cudaSetDevice failed for GPU " + std::to_string(devices[0]));
    }
    std::unique_ptr<LockstepEngine> e0;
    try {
        e0 = make_rank(0, world, comms[0]);
    } catch (...) {
        record_err(0, std::current_exception());
        if (comms[0]) comms[0]->shutdown();
    }
    {
        std::unique_lock<std::mutex> lk(init_mu);
        init_cv.wait(lk, [&] { return init_done == world - 1; });
    }
    if (first_err) {
        comms[0]->shutdown();
        state->stop_and_join();
        e0.reset();
        if (restore_dev && saved_dev >= 0) (void) cudaSetDevice(saved_dev);
        auto is_peer_abort = [](const std::exception_ptr & ep) {
            if (!ep) return false;
            try { std::rethrow_exception(ep); }
            catch (const std::exception & ex) { return std::string_view(ex.what()).find("another rank went away") != std::string_view::npos; }
            catch (...) { return false; }
        };
        std::exception_ptr root_err;
        if (!is_peer_abort(first_err)) root_err = first_err;
        if (!root_err) {
            for (const auto & ep : errs) {
                if (ep && !is_peer_abort(ep)) { root_err = ep; break; }
            }
        }
        std::rethrow_exception(root_err ? root_err : first_err);
    }
    e0->attach_cleanup([state] { state->stop_and_join(); });
    return e0;
}

template <class RunMultiProc, class RunInProc>
std::unique_ptr<Engine> launch_layer_split(const EngineOptions & o, RunMultiProc && run_mp, RunInProc && run_ip) {
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess) {
        (void) cudaGetLastError();
        visible = 0;
    }
    const SplitLaunchMode mode = select_split_launch_mode(o.split_layers, o.tp_explicit, o.tp_world, visible);
    if (mode == SplitLaunchMode::MultiProcess) return run_mp();
    const int world = inproc_split_world(visible, o.split_at.size());
    std::vector<int> devices;
    devices.reserve(size_t(world));
    for (int r = 0; r < world; ++r) devices.push_back(r);
    return run_ip(devices);
}

std::unique_ptr<Engine> split_engine_inproc(const std::string & m, const std::string & t, uint32_t c, int slots,
                                            const EngineOptions & o_in, const GgufFile & ds,
                                            const std::vector<int> & devices) {
    return run_inproc_split("deepseek41", devices, [&](int r, int world, std::shared_ptr<TpComm> comm_r) {
        EngineOptions ro = o_in;
        ro.tp_rank = r;
        ro.tp_world = world;
        return split_engine_rank(m, t, c, slots, ro, std::move(comm_r), &ds);
    });
}
void one_slot(int slots, const char * what) {
    if (slots != 1) throw std::invalid_argument(std::string(what) + " runs one slot (--np 1)");
}

bool nemochonk_use_mtp(const NemoChonkConfig & cfg, const EngineOptions & o) {
    if (o.native_mtp && o.no_mtp)
        throw std::invalid_argument("--mtp and --no-mtp are exclusive");
    if (o.native_mtp && !cfg.has_mtp)
        throw std::invalid_argument("NemoChonk: --mtp requested but checkpoint has no MTP head");
    if (o.no_mtp) return false;
    return cfg.has_mtp;  // default ON whenever the checkpoint embeds an MTP head
}

void check_nemochonk_split(TpComm & comm, const GgufFile & g, const NemoChonkConfig & cfg, uint32_t context,
                           const EngineOptions & o, uint64_t margin) {
    uint64_t layout = 14695981039346656037ull;
    auto add_u32 = [&](uint32_t v) { layout = (layout ^ v) * 1099511628211ull; };
    auto add_f32 = [&](float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        add_u32(bits);
    };
    for (int v : {cfg.n_layer, cfg.hidden, cfg.hc_mult, cfg.n_head, cfg.n_kv_head, cfg.head_dim,
                  cfg.idx_n_head, cfg.idx_head_dim, cfg.idx_top_k, cfg.gdp_n_head, cfg.gdp_dk, cfg.gdp_dv,
                  cfg.gdp_conv_k, cfg.gdp_r, cfg.n_expert, cfg.n_expert_used, cfg.n_expert_shared,
                  cfg.moe_latent_dim, cfg.ff_dense_default, cfg.ff_exp_default, cfg.vocab,
                  cfg.expert_weights_norm ? 1 : 0, cfg.router_bias_on_logits ? 1 : 0,
                  cfg.gdp_v_hr_order ? 1 : 0, cfg.gdp_beta_hr_order ? 1 : 0,
                  cfg.mtp_blk_layout ? 1 : 0,
                  int(nemochonk_eos_id(g, cfg))}) {
        add_u32(uint32_t(v));
    }
    for (float f : {cfg.rms_eps, cfg.idx_norm_eps, cfg.gdp_decay_min, cfg.hc_max_forget,
                    cfg.routed_scale, cfg.relu_clamp}) {
        add_f32(f);
    }
    for (const auto & lc : cfg.layers) {
        add_u32(uint32_t((lc.is_gdp ? 1 : 0) | (lc.has_dense_ffn ? 2 : 0) | (lc.has_moe ? 4 : 0)));
        add_u32(uint32_t(lc.n_kv_heads));
        add_u32(uint32_t(lc.ff_dense));
        add_u32(uint32_t(lc.ff_exp));
    }
    add_u32(nemochonk_use_mtp(cfg, o) ? 1u : 0u);
    add_u32(nemochonk_prompt_reuse(o) ? 1u : 0u);
    add_u32(cfg.has_mtp ? 1u : 0u);
    add_u32(uint32_t(cfg.mtp_depth));
    if (cfg.has_mtp) {
        for (NemoChonkRole r : {NemoChonkRole::MtpEhProj, NemoChonkRole::AttnQ,
                                NemoChonkRole::FfnUpExps, NemoChonkRole::FfnDownExps}) {
            const auto it = g.tensors.find(nemochonk_mtp_tensor_name(cfg, r));
            if (it != g.tensors.end()) {
                add_u32(it->second.type);
                add_u32(uint32_t(it->second.bytes & 0xffffffffu));
                add_u32(uint32_t(it->second.bytes >> 32));
            }
        }
    }
    add_u32(uint32_t(o.prefill_int8 + 2));
    uint64_t dq_hash = 0xcbf29ce484222325ull;
    for (unsigned char ch : o.dense_quant) {
        dq_hash ^= uint64_t(ch);
        dq_hash *= 0x100000001b3ull;
    }
    add_u32(uint32_t(dq_hash & 0xffffffffu));
    add_u32(uint32_t(dq_hash >> 32));
    const std::array<uint64_t, 5> mine{context, o.fit, o.fit_min_ctx, margin, layout};
    std::vector<uint64_t> ranks(mine.size() * size_t(comm.world()));
    comm.ctl_all_gather(mine.data(), ranks.data(), sizeof mine);
    for (int r = 0; r < comm.world(); ++r) {
        if (!std::equal(mine.begin(), mine.end(), ranks.begin() + ptrdiff_t(size_t(r) * mine.size()))) {
            throw std::invalid_argument("nemochonk: all layer-split ranks need the same context, fit settings, and model");
        }
    }
}

std::unique_ptr<LockstepEngine> split_nemochonk_engine_rank(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t c,
                                                            int slots, const EngineOptions & o,
                                                            std::shared_ptr<TpComm> comm) {
    try {
        const uint64_t margin = fit_margin(o.fit, o.fit_target_mb, false);
        check_nemochonk_split(*comm, g, cfg, c, o, margin);

        const size_t fr = device_free_bytes();
        const bool use_mtp = nemochonk_use_mtp(cfg, o);
        const bool use_i8_pf = nemochonk_use_prefill_int8(
            o.prefill_int8, tqllm_cuda::Int8Gemm::supported(), tqllm_cuda::Int8Gemm::default_on());
        const bool mxfp8_native = tqllm_cuda::Fp8Gemm::mxfp8_supported();
        const bool nvfp4_native = tqllm_cuda::nvfp4_mma_available();
        const int pf_chunk_ov = nemochonk_debug_prefill_chunk(cfg.hidden);
        const NemoChonkVramPlan plan_off = nemochonk_plan_vram(g, cfg, c, use_mtp, use_i8_pf, 0, NemoChonkDenseQuant::Off, pf_chunk_ov);
        const uint64_t eff_margin_est = std::max<uint64_t>(margin, uint64_t(384) << 20);
        const uint64_t my_fixed_est = std::max(uint64_t(1) << 30, eff_margin_est + plan_off.scratch_per_rank_bytes);
        const uint64_t my_b_est = fr > my_fixed_est ? uint64_t(fr) - my_fixed_est : 0u;
        const bool unconstrained_off = (my_b_est * uint64_t(comm->world())) >= (plan_off.non_expert_bytes + plan_off.routed_expert_bytes + plan_off.head_bytes);
        const NemoChonkDenseQuant dense_quant = nemochonk_resolve_dense_quant(
            o.dense_quant, mxfp8_native, nvfp4_native, !unconstrained_off);
        const NemoChonkVramPlan plan = nemochonk_plan_vram(g, cfg, c, use_mtp, use_i8_pf, 0, dense_quant, pf_chunk_ov);
        const uint64_t eff_margin = std::max<uint64_t>(margin, uint64_t(384) << 20);
        const uint64_t fixed = std::max(uint64_t(1) << 30, eff_margin + plan.scratch_per_rank_bytes);
        const uint64_t my_b_after_fixed = fr > fixed ? uint64_t(fr) - fixed : 0u;
        const bool all_fit_split = (my_b_after_fixed * uint64_t(comm->world())) >=
                                   (plan.non_expert_bytes + plan.routed_expert_bytes + plan.head_bytes +
                                    plan.verify_head_bytes);
        const uint64_t split_head_bytes = plan.head_bytes + (all_fit_split ? plan.verify_head_bytes : 0u);
        const bool is_last = (comm->rank() == comm->world() - 1);
        const uint64_t my_fixed = fixed + (is_last ? split_head_bytes : 0u);
        const uint64_t my_budget = fr > my_fixed ? uint64_t(fr) - my_fixed : 0u;
        const uint64_t my_host_avail = uint64_t(host_available_ram_bytes());

        struct SplitInit { uint64_t vram_budget, host_avail; };
        const SplitInit mine{my_budget, my_host_avail};
        std::vector<SplitInit> all_init(size_t(comm->world()));
        comm->ctl_all_gather(&mine, all_init.data(), sizeof mine);

        uint64_t total_budget = 0;
        uint64_t min_host_avail = my_host_avail;
        for (const auto & r : all_init) {
            total_budget += r.vram_budget;
            if (r.host_avail && (!min_host_avail || r.host_avail < min_host_avail)) min_host_avail = r.host_avail;
        }
        const size_t shared_host_avail = (comm->local_ranks() == comm->world()) ? size_t(min_host_avail) : size_t(my_host_avail);

        const size_t est_vram_exp = total_budget > plan.non_expert_bytes ? size_t(total_budget - plan.non_expert_bytes) : 0u;
        const uint64_t est_model_total =
            plan.non_expert_bytes + plan.routed_expert_bytes + plan.head_bytes + plan.tok_embd_bytes;
        const bool high_cap =
            nemochonk_host_tier_high_cap(plan.routed_expert_bytes, est_model_total, uint64_t(host_ram_bytes()));
        const double ht_cap_frac = high_cap ? (host_tier_os_direct_io_supported() ? 0.88 : 0.75) : 0.60;
        const size_t est_host_tier = size_t(double(shared_host_avail) * ht_cap_frac);
        const bool expect_nvme_spill =
            plan.routed_expert_bytes > 0 && est_vram_exp < size_t(plan.routed_expert_bytes) &&
            (est_host_tier > 0
                 ? host_tier_partial_ram(est_host_tier, size_t(plan.routed_expert_bytes), est_vram_exp)
                 : (size_t(plan.routed_expert_bytes) > shared_host_avail));
        std::vector<uint64_t> cost =
            nemochonk_split_costs(plan, total_budget, nemochonk_mtp_vram_spread(expect_nvme_spill));
        if (!cost.empty()) cost.back() += split_head_bytes;
        const auto ranges = agree_split(*comm, cost, fixed, fr, o.split_at);
        const LayerRange range = ranges[size_t(comm->rank())];

        size_t expert_bytes = 0;
        const bool reuse = nemochonk_prompt_reuse(o);
        auto load = [&](uint32_t ctx) {
            expert_bytes = 0;
            return make_nemochonk_engine(g, cfg, ctx, range, comm, 0, margin, &expert_bytes, shared_host_avail,
                                         use_mtp, reuse, o.prefill_int8, 0, dense_quant);
        };
        auto finish_rank_tier = [&](Engine & e) {
            int32_t ready = 1;
            std::vector<int32_t> bar(size_t(comm->world()), 0);
            comm->ctl_all_gather(&ready, bar.data(), sizeof ready);
            // Pass 1: calibrate CPU/DDR/PCIe one rank at a time BEFORE any rank pins host RAM via
            // cudaMallocHost, eliminating cross-rank contention and kernel page-compaction jitter.
            for (int turn = comm->world() - 1; turn >= 0; --turn) {
                if (comm->rank() == turn) nemochonk_calibrate_cpu_lane(e);
                int32_t t_id = turn;
                comm->ctl_all_gather(&t_id, bar.data(), sizeof t_id);
            }
            // Pass 2: attach elastic host-tier chunks one rank at a time (rank 0 first so early higher-density
            // MoE layers get 100% 2 MiB THP without racing on cudaHostRegister/cudaMallocHost).
            for (int turn = 0; turn < comm->world(); ++turn) {
                if (comm->rank() == turn) nemochonk_fit_host_tier(e);
                int32_t t_id = turn;
                comm->ctl_all_gather(&t_id, bar.data(), sizeof t_id);
            }
            // Pass 3: fill the full banks on every rank at once; no host RAM is pinned here beyond the staging buffers.
            nemochonk_preload_banks(e);
            comm->ctl_all_gather(&ready, bar.data(), sizeof ready);
        };
        auto wrap = [&](std::unique_ptr<Engine> e) {
            return std::make_unique<LockstepEngine>(std::move(e), std::make_shared<TpChannel>(comm), comm->rank());
        };
        return wrap(run_split_fit(*comm, c, margin, slots, o, load, expert_bytes, finish_rank_tier));
    } catch (...) {
        comm->shutdown();
        throw;
    }
}

std::unique_ptr<Engine> split_nemochonk_engine(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t c,
                                               int slots, const EngineOptions & o_in) {
    if (o_in.tp_world < 2)
        throw std::invalid_argument("--split layer: two or more GPUs (--tp-rank R, --tp-world N)");
    if (o_in.tp_rank > 0 && o_in.tp_peer.empty())
        throw std::invalid_argument("--split layer: rank " + std::to_string(o_in.tp_rank) + " needs --tp-peer");
    auto comm = std::make_shared<TpComm>(o_in.tp_rank, o_in.tp_world, o_in.tp_peer.empty() ? "127.0.0.1" : o_in.tp_peer,
                                         o_in.tp_port, "nemochonk-v2");
    return split_nemochonk_engine_rank(g, cfg, c, slots, o_in, std::move(comm));
}

std::unique_ptr<Engine> split_nemochonk_engine_inproc(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t c,
                                                      int slots, const EngineOptions & o_in,
                                                      const std::vector<int> & devices) {
    return run_inproc_split("nemochonk", devices, [&](int r, int world, std::shared_ptr<TpComm> comm_r) {
        EngineOptions ro = o_in;
        ro.tp_rank = r;
        ro.tp_world = world;
        return split_nemochonk_engine_rank(g, cfg, c, slots, ro, std::move(comm_r));
    });
}
}  // namespace

void register_builtin_engines() {
    register_engine({"nemochonk", [](const std::filesystem::path & p) {
                         return (p.extension() == ".gguf" && is_nemochonk_gguf(p.string())) ||
                                hf_folder_arch(p.string()) == "nemochonk";
                     }, [](const std::string & m, const std::string &, uint32_t c, int slots, const EngineOptions & o) {
                         one_slot(slots, "NemoChonk");
                         tqllm::require_mma("NemoChonk (CUDA engine)");
                         if (o.split_experts || (o.tp_world > 1 && !o.split_layers))
                             throw std::invalid_argument("NemoChonk uses --split layer for multiple GPUs");
                         if (!o.lora.empty())
                             throw std::invalid_argument("NemoChonk does not support --lora yet");
                         if (!o.draft_model.empty() && o.no_mtp)
                             throw std::invalid_argument("NemoChonk: -md and --no-mtp are exclusive");
                         const auto t_load_all0 = std::chrono::steady_clock::now();
                         GgufFile g = gguf_open(m);
                         std::string sidecar = o.draft_model;
                         if (sidecar.empty() && !o.no_mtp) {
                             const NemoChonkConfig base_cfg = nemochonk_parse_config(g);
                             if (!base_cfg.has_mtp) sidecar = nemochonk_discover_mtp_sidecar(m);
                         }
                         if (!sidecar.empty()) {
                             nemochonk_overlay_mtp_gguf(g, sidecar);
                             std::fprintf(stderr, "nemochonk: loaded MTP sidecar %s\n", sidecar.c_str());
                         }
                         const NemoChonkConfig cfg = nemochonk_parse_config(g);
                         nemochonk_validate_schema(g, cfg);
                         const double gguf_open_ms =
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_all0).count();
                         const bool use_mtp = nemochonk_use_mtp(cfg, o);
                         if (o.split_layers) {
                             auto sp = launch_layer_split(
                                 o,
                                 [&] { return split_nemochonk_engine(g, cfg, c, slots, o); },
                                 [&](const std::vector<int> & devices) {
                                     return split_nemochonk_engine_inproc(g, cfg, c, slots, o, devices);
                                 });
                             if (sp) {
                                 sp->load_timings.gguf_open_ms = gguf_open_ms;
                                 sp->load_timings.total_load_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - t_load_all0).count();
                                 sp->load_timings.populated = true;
                             }
                             return sp;
                         }
                         const uint32_t layers = uint32_t(cfg.n_layer);
                         size_t phys_tot = 0;
                         (void)device_free_bytes(&phys_tot);
                         const size_t vram_cap_b = o.vram_budget_mb > 0 ? (size_t(o.vram_budget_mb) << 20) : 0u;
                         const uint64_t eff_cap_b = vram_cap_b > 0 ? uint64_t(vram_cap_b) : uint64_t(phys_tot);
                         const uint64_t margin = (eff_cap_b > 0 && eff_cap_b <= kNemoChonkHostEmbdVramThreshold)
                             ? nemochonk_keep_free_for_cap(eff_cap_b, o.fit_target_mb)
                             : fit_margin(o.fit, o.fit_target_mb, false);
                         const bool mxfp8_native = tqllm_cuda::Fp8Gemm::mxfp8_supported();
                         const bool nvfp4_native = tqllm_cuda::nvfp4_mma_available();
                         const bool use_i8_pf = nemochonk_use_prefill_int8(
                             o.prefill_int8, tqllm_cuda::Int8Gemm::supported(), tqllm_cuda::Int8Gemm::default_on());
                         const int pf_chunk_ov = nemochonk_debug_prefill_chunk(cfg.hidden);
                         const NemoChonkVramPlan plan_off = nemochonk_plan_vram(
                             g, cfg, c, use_mtp, use_i8_pf, eff_cap_b, NemoChonkDenseQuant::Off, pf_chunk_ov);
                         const uint64_t need_off = kNemoChonkCudaCtxFloorBytes + plan_off.non_expert_bytes +
                                                   plan_off.routed_expert_bytes + plan_off.head_bytes +
                                                   plan_off.scratch_per_rank_bytes;
                         const uint64_t avail_b = eff_cap_b > margin ? (eff_cap_b - margin) : 0u;
                         const bool vram_constrained = (avail_b > 0u) && (need_off > avail_b);
                         const NemoChonkDenseQuant dense_quant = nemochonk_resolve_dense_quant(
                             o.dense_quant, mxfp8_native, nvfp4_native, vram_constrained);
                         uint32_t start_c = c;
                         if (o.fit && o.fit_lossy && eff_cap_b > 0 && eff_cap_b <= kNemoChonkLowVramContextThreshold) {
                             const auto bplan = nemochonk_plan_budget(
                                 g, cfg, c, eff_cap_b, o.fit_target_mb, use_mtp, true, o.fit_min_ctx, dense_quant, pf_chunk_ov);
                             if (bplan.chosen_context > 0 && bplan.chosen_context < start_c) {
                                 start_c = bplan.chosen_context;
                             }
                         }
                         const bool reuse = nemochonk_prompt_reuse(o);
                         auto eng = run_single_fit("NemoChonk", start_c, margin, o,
                                                   [&](uint32_t ctx, size_t * planned) {
                                                       return make_nemochonk_engine(g, cfg, ctx, {0, layers}, {}, 0, margin,
                                                                                    planned, 0, use_mtp, reuse,
                                                                                    o.prefill_int8, vram_cap_b, dense_quant);
                                                   },
                                                   [](Engine & e) {
                                                       nemochonk_calibrate_cpu_lane(e);
                                                       nemochonk_fit_host_tier(e);
                                                       nemochonk_preload_banks(e);
                                                   });
                         if (eng) {
                             eng->load_timings.gguf_open_ms = gguf_open_ms;
                             eng->load_timings.total_load_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t_load_all0).count();
                             eng->load_timings.populated = true;
                             const auto & lt = eng->load_timings;
                             std::fprintf(stderr,
                                          "nemochonk: load timings: total=%.1f ms (gguf_open=%.1f, file_read=%.1f, repack=%.1f, h2d_upload=%.1f, graph_setup=%.1f, host_tier_init=%.1f)\n",
                                          lt.total_load_ms, lt.gguf_open_ms, lt.file_read_ms, lt.repack_ms,
                                          lt.h2d_upload_ms, lt.graph_setup_ms, lt.host_tier_init_ms);
                         }
                         if (eng && eng->context() != c && eng->note.empty()) {
                             eng->note = "to fit NemoChonk context " + std::to_string(c) + " within " +
                                         std::to_string(eff_cap_b >> 20) + " MiB VRAM: context " +
                                         std::to_string(eng->context());
                             std::fprintf(stderr, "tqserve: fit: %s (choose yourself with a smaller --context)\n",
                                          eng->note.c_str());
                         }
                         return eng;
                     }, false});
    register_engine({"deepseek41", [](const std::filesystem::path &p) {
                         return (p.extension() == ".gguf" && gguf_architecture(p.string()) == "deepseek41") ||
                                hf_folder_arch(p.string()) == "deepseek41";
                     }, [](const std::string &m, const std::string &t, uint32_t c, int slots, const EngineOptions &o) {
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
                                 [&] { return split_engine(m, t, c, slots, o, &g); },
                                 [&](const std::vector<int> & devices) {
                                     return split_engine_inproc(m, t, c, slots, o, g, devices);
                                 });
                         }
                         const auto cfg = ds41_parse_config(g);
                         const uint32_t layers = cfg.n_layer;
                         const uint64_t margin = fit_margin(o.fit, o.fit_target_mb, false);
                         const bool reuse = ds41_prompt_reuse(o);
                         return run_single_fit("DeepSeek-V4.1", c, margin, o,
                                               [&](uint32_t ctx, size_t * planned) {
                                                   return make_ds41_engine(g, cfg, ctx, {0, layers}, {}, 0, true, margin,
                                                                           planned, reuse, 0, o.draft_model);
                                               },
                                               [](Engine & e) { ds41_fit_host_tier(e); });
                     }, false});  // routed experts run int8-activation MMQ: no exact path yet
    register_engine({"inkling2", [](const std::filesystem::path & p) {  // the checkpoint folder, or llama.cpp's inkling2_loop GGUF
                         return hf_folder_arch(p.string()) == "inkling2-loop" || (p.extension() == ".gguf" && gguf_architecture(p.string()) == "inkling2_loop");
                     },
                     [](const std::string & m, const std::string &, uint32_t c, int slots, const EngineOptions & o) {
                         tqllm::require_mma("Inkling-2-Mini (CUDA engine)");
                         return make_inkling2_engine(m, c, o.native_mtp, o.exact, o.draft_model, o.expert_kernels, slots, o.turn_fast,
                                                     o.self_spec, o.self_draft_adapter);  // --mtp: the DSpark head in mtp.safetensors; -md: a DFlash2 folder
                     },
                     true});  // exact: spec == plain, verify blocks == single steps
    register_engine({"nanbeige", [](const std::filesystem::path & p) { return hf_folder_arch(p.string()) == "nanbeige"; },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions &) {
                         one_slot(slots, "Nanbeige4");
                         return make_nanbeige_engine(m, t, c);
                     },
                     false});  // exact: the gate against the CPU reference is pending
    register_engine({"muse", [](const std::filesystem::path & p) {
                         return (p.extension() == ".gguf" && is_muse_gguf(p.string())) ||
                                hf_folder_arch(p.string()) == "muse-glimmer";
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         if (slots < 1)
                             throw std::invalid_argument("Muse: --np must be >= 1");
                         if (o.split_layers && o.split_tp)
                             throw std::invalid_argument("Muse: --split layer and --split tp are mutually exclusive");
                         if (slots > 1 && o.split_tp)
                             throw std::invalid_argument("Muse: --split tp currently supports --np 1");
                         if (o.split_experts || (o.tp_world > 1 && !o.split_layers && !o.split_tp))
                             throw std::invalid_argument("Muse uses --split tp or --split layer for multiple GPUs");
                         if (o.tp_explicit && (o.split_layers || o.split_tp))
                             throw std::invalid_argument("Muse --split tp/layer runs in-process across local GPUs (omit --tp-rank/--tp-world)");
                         const std::string kv_fmt =
                             (!o.kv.empty() || !o.cache_k.empty() || !o.cache_v.empty()) ? o.kv_format() : std::string{};
                         auto eng = make_muse_engine(m, t, c, o.draft_model, kv_fmt, o.split_layers, o.split_at, o.split_tp, slots);
                         if (!o.tree) eng->set_tree(false);
                         return eng;
                     },
                     false});  // exact: GPU golden parity against CPU reference / llama.cpp pending
    register_engine({"minimax", [](const std::filesystem::path & p) { return gguf_like(p) && is_minimax_gguf(p.string()); },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         tqllm::require_mma("MiniMax-M3.1-Flash (CUDA engine)");
                         one_slot(slots, "MiniMax-M3.1-Flash");
                         TpConfig tp;
                         tp.rank = o.tp_rank; tp.world = o.tp_world; tp.peer = o.tp_peer; tp.port = o.tp_port;
                         if (tp.world > 1 && tp.rank != 0) throw std::invalid_argument("tqserve is rank 0; rank 1 runs glm-gpu --tp-rank 1");
                         return make_minimax_engine(m, c, o.draft_model, t, tp, o.hot_map, o.draft_vocab);  // -md: the DSpark draft GGUF
                     },
                     false});
    register_engine({"glm5next", [](const std::filesystem::path & p) { return gguf_like(p) && is_glm5next_gguf(p.string()); },
                     [](const std::string & m, const std::string &, uint32_t c, int slots, const EngineOptions & o) {
                         TpConfig tp;
                         tp.rank = o.tp_rank; tp.world = o.tp_world; tp.peer = o.tp_peer; tp.port = o.tp_port;
                         if (tp.world > 1 && tp.rank != 0) throw std::invalid_argument("tqserve is rank 0; rank 1 runs glm-gpu --tp-rank 1");
                         return make_glm5next_engine(m, c, o.draft_model, slots, tp);  // -md: a DFlash2 GGUF; --np: batched slots
                     },
                     false});
    register_engine({"nemotron-h", [](const std::filesystem::path & p) {
                         return p.extension() == ".gguf" && is_nemotron_h_gguf(p.string());
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         return make_nemotron_h_engine(m, t, c, slots, o);
                     },
                     false});
    register_engine({"gemma4", [](const std::filesystem::path & p) {
                         return p.extension() == ".gguf" && is_gemma4_gguf(p.string());
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         return make_gemma4_engine(m, t, c, slots, o);
                     },
                     true});
    register_engine({"qwen3-gguf", [](const std::filesystem::path& p) {
                         return p.extension() == ".gguf" && gguf_architecture(p.string()) == "qwen3";
                     }, [](const std::string& m, const std::string& t, uint32_t c, int slots, const EngineOptions& o) {
                         return make_qwen35_engine(m, t, c, slots, o);
                     }, false});  // exactness gate pending for the 128-wide Qwen3 target
    // llama.cpp-tq3 GGUF, or a Qwen3.8-27B folder hf_arch.cpp maps (exl3 / BF16 as published), before the old checkpoint path
    register_engine({"qwen35-gguf", [](const std::filesystem::path & p) { return p.extension() == ".gguf" || hf_folder_arch(p.string()) == "qwen35"; },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         if (o.split_layers) return split_engine(m, t, c, slots, o);
                         return load_fitted(m, t, c, slots, o);
                     }});
    register_engine({"qwen35-checkpoint", is_qwen35_checkpoint,
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         if (slots != 1) throw std::invalid_argument("multiple slots need a qwen35 GGUF model");
                         return make_qwen35_engine(model_dir(m).string(), t, c, 1, o);
                     }});
    register_engine({"qwen2", [](const std::filesystem::path & p) {
                         return p.extension() != ".tqfn" && p.extension() != ".gguf" && !fitq::is_fitq_source(p);
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions &) {
                         if (slots != 1) throw std::invalid_argument("multiple slots need a qwen35 GGUF model");
                         return make_qwen2_engine(m, t, c);  // DIR/weights.tqbin
                     }});
}
}  // namespace tqllm
