#include "split_launch.hpp"
#include "builtin_models.hpp"
#include "device_free.hpp"
#include "fp8_gemm.cuh"
#include "formats/weight/nvfp4_mma_experts.cuh"
#include "device_caps.hpp"
#include "hf_folder.hpp"
#include "host_expert_tier_plan.hpp"
#include "int8_gemm.cuh"
#include "nemochonk_config.hpp"
#include "nemochonk_cuda.hpp"
#include "nemochonk_plan.hpp"
#include "rate_group_slots.hpp"

#include <algorithm>
#include <array>
#include <chrono>

// NemoChonk: one card or --split layer, with the memory fit, the MTP sidecar and the choice of dense quantization.
namespace tqllm {
namespace {
bool nemochonk_prompt_reuse(const EngineOptions & o) {
    return o.prompt_cache_or(true);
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
                  cfg.moe_latent_dim, cfg.ff_dense_default, cfg.ff_exp_default, cfg.ff_shared, cfg.mtp_ff_exp, cfg.vocab,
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
    add_u32(uint32_t(nemochonk_resolve_chunk(o.nemo_chunk, nemochonk_default_chunk(cfg.hidden), cfg.n_expert_used)));
    add_u32(uint32_t(nemochonk_resolve_super_max(o.nemo_super_max, kNemoChonkSuperMaxPartialRam)));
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
        const auto plan_with = [&](NemoChonkDenseQuant q, bool mma) {
            return nemochonk_plan_vram(g, cfg, c, use_mtp, use_i8_pf, 0, q, o.nemo_chunk, mma, mxfp8_native);
        };
        const uint64_t eff_margin_est = std::max<uint64_t>(margin, uint64_t(384) << 20);
        const uint64_t my_fixed_est = std::max(uint64_t(1) << 30, eff_margin_est +
            plan_with(NemoChonkDenseQuant::Off, tqllm::has_mma_m16n8()).scratch_per_rank_bytes);
        const NemoChonkRankMemory my_mem{fr > my_fixed_est ? uint64_t(fr) - my_fixed_est : 0u,
                                         uint32_t(mxfp8_native), uint32_t(tqllm_cuda::nvfp4_mma_available()),
                                         uint32_t(nemochonk_can_dense_requant()),
                                         uint16_t(tqllm::has_mma_m16n8()),
                                         uint8_t(nemochonk_can_fp8_requant()),
                                         uint8_t(nemochonk_can_nvfp4_requant())};
        std::vector<NemoChonkRankMemory> rank_mem(size_t(comm->world()));
        comm->ctl_all_gather(&my_mem, rank_mem.data(), sizeof my_mem);
        // Every rank must plan the same layer costs, and a layer can land on any of the cards.
        const bool all_mma = nemochonk_split_mma(rank_mem);
        const NemoChonkVramPlan plan_off = plan_with(NemoChonkDenseQuant::Off, all_mma);
        const NemoChonkDenseQuant dense_quant = nemochonk_resolve_split_dense_quant(
            o.dense_quant, rank_mem, plan_off.non_expert_bytes + plan_off.routed_expert_bytes + plan_off.head_bytes);
        if (!nemochonk_split_dense_quant_supported(dense_quant, rank_mem)) {
            throw std::invalid_argument(
                dense_quant == NemoChonkDenseQuant::Q8_0
                    ? "NemoChonk: --dense-quant q8_0 requires Q8E dense requantization on every rank (use --dense-quant off)"
                    : dense_quant == NemoChonkDenseQuant::Fp8
                        ? "NemoChonk: --dense-quant fp8 requires MXFP8 dense requantization on every rank (use --dense-quant off or q8_0)"
                        : "NemoChonk: --dense-quant nvfp4 requires NVF4 dense requantization on every rank (use --dense-quant off or q8_0)");
        }
        nemochonk_require_dense_quant_caps(dense_quant);
        const NemoChonkVramPlan plan = plan_with(dense_quant, all_mma);
        // Rank-local scratch reflects this card's own MMA/workspace policy even in hybrid splits (e.g. Blackwell + RDNA4).
        const uint64_t my_scratch = plan_with(dense_quant, tqllm::has_mma_m16n8()).scratch_per_rank_bytes;
        const uint64_t eff_margin = std::max<uint64_t>(margin, uint64_t(384) << 20);
        const uint64_t fixed = std::max(uint64_t(1) << 30, eff_margin + my_scratch);
        const bool is_last = (comm->rank() == comm->world() - 1);
        const uint64_t my_fixed = fixed + (is_last ? plan.head_bytes : 0u);
        const uint64_t my_budget = fr > my_fixed ? uint64_t(fr) - my_fixed : 0u;
        const uint64_t my_host_avail = uint64_t(host_available_ram_bytes());

        struct SplitInit { uint64_t vram_budget, host_avail, fixed; };
        const SplitInit mine{my_budget, my_host_avail, fixed};
        std::vector<SplitInit> all_init(size_t(comm->world()));
        comm->ctl_all_gather(&mine, all_init.data(), sizeof mine);

        uint64_t total_budget = 0;
        uint64_t min_host_avail = my_host_avail;
        uint64_t split_fixed = fixed;
        for (const auto & r : all_init) {
            total_budget += r.vram_budget;
            if (r.host_avail && (!min_host_avail || r.host_avail < min_host_avail)) min_host_avail = r.host_avail;
            split_fixed = std::max(split_fixed, r.fixed);
        }
        const size_t shared_host_avail = (comm->local_ranks() == comm->world()) ? size_t(min_host_avail) : size_t(my_host_avail);

        const size_t est_vram_exp = total_budget > plan.non_expert_bytes ? size_t(total_budget - plan.non_expert_bytes) : 0u;
        const uint64_t est_model_total =
            plan.non_expert_bytes + plan.host_expert_bytes + plan.head_bytes + plan.tok_embd_bytes;
        const bool high_cap =
            nemochonk_host_tier_high_cap(plan.host_expert_bytes, est_model_total, uint64_t(host_ram_bytes()));
        const double ht_cap_frac = high_cap ? (host_tier_os_direct_io_supported() ? 0.88 : 0.75) : 0.60;
        const size_t est_host_tier = size_t(double(shared_host_avail) * ht_cap_frac);
        const bool expect_nvme_spill =
            plan.routed_expert_bytes > 0 && est_vram_exp < size_t(plan.routed_expert_bytes) &&
            (est_host_tier > 0
                 ? host_tier_partial_ram(est_host_tier, size_t(plan.host_expert_bytes),
                                         size_t(nemochonk_vram_in_host_bytes(est_vram_exp, plan.routed_expert_bytes, plan.host_expert_bytes)))
                 : (size_t(plan.host_expert_bytes) > shared_host_avail));
        const bool fitq2_experts = std::any_of(g.tensors.begin(), g.tensors.end(),
                                               [](const auto & kv) { return kv.second.type == GGML_FITQ2_EXPS; });
        std::vector<uint64_t> cost =
            nemochonk_split_costs(plan, total_budget, nemochonk_mtp_vram_spread(expect_nvme_spill, fitq2_experts));
        if (!cost.empty()) cost.back() += plan.head_bytes;
        const auto ranges = agree_split(*comm, cost, split_fixed, fr, o.split_at);
        const LayerRange range = ranges[size_t(comm->rank())];

        size_t expert_bytes = 0;
        SplitFitHint fit_hint{};
        const bool reuse = nemochonk_prompt_reuse(o);
        auto load = [&](uint32_t ctx) {
            expert_bytes = 0;
            fit_hint = {};
            return make_nemochonk_engine(g, cfg, ctx, range, comm, 0, margin, &expert_bytes, shared_host_avail,
                                         use_mtp, reuse, o.prefill_int8, dense_quant, &fit_hint,
                                         o.nemo_chunk, o.nemo_super_max);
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
            // Pass 3: initialize incremental background full-bank preloading across all ranks so the server accepts
            // requests immediately and fills full-VRAM banks in parallel while idle.
            nemochonk_init_background_preload(e);
            comm->ctl_all_gather(&ready, bar.data(), sizeof ready);
        };
        auto wrap = [&](std::unique_ptr<Engine> e) {
            return std::make_unique<LockstepEngine>(std::move(e), std::make_shared<TpChannel>(comm), comm->rank());
        };
        return wrap(run_split_fit(*comm, c, margin, slots, o, load, expert_bytes, finish_rank_tier, &fit_hint));
    } catch (...) {
        comm->shutdown();
        throw;
    }
}

std::unique_ptr<Engine> split_nemochonk_engine(const GgufFile & g, const NemoChonkConfig & cfg, uint32_t c,
                                               int slots, const EngineOptions & o_in) {
    return split_nemochonk_engine_rank(g, cfg, c, slots, o_in, split_comm(o_in, "nemochonk-v4"));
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

void register_nemochonk() {
    register_engine({"nemochonk", [](const std::filesystem::path & p) {
                         return (p.extension() == ".gguf" && is_nemochonk_gguf(p.string())) ||
                                hf_folder_arch(p.string()) == "nemochonk";
                     }, [](const std::string & m, const std::string &, uint32_t c, int slots, const EngineOptions & o) {
                         one_slot(slots, "NemoChonk");
                         tqllm::require_bf16("NemoChonk");
                         if (o.split_experts || (o.tp_world > 1 && !o.split_layers))
                             throw std::invalid_argument("NemoChonk uses --split layer for multiple GPUs");
                         if (!o.lora.empty())
                             throw std::invalid_argument("NemoChonk does not support --lora yet");
                         if (!o.draft_model.empty() && o.no_mtp)
                             throw std::invalid_argument("NemoChonk: -md and --no-mtp are exclusive");
                         const auto t_load_all0 = std::chrono::steady_clock::now();
                         GgufFile g = gguf_open(m);
                         rate_groups_as_slots(g);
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
                         size_t eff_cap_b = 0;  // the card's memory, or --vram-budget
                         (void)device_free_bytes(&eff_cap_b);
                         const uint64_t margin = (eff_cap_b > 0 && eff_cap_b <= kNemoChonkHostEmbdVramThreshold)
                             ? nemochonk_keep_free_for_cap(eff_cap_b, o.fit_target_mb)
                             : fit_margin(o.fit, o.fit_target_mb, false);
                         const bool mxfp8_native = tqllm_cuda::Fp8Gemm::mxfp8_supported();
                         const bool nvfp4_native = tqllm_cuda::nvfp4_mma_available();
                         const bool use_i8_pf = nemochonk_use_prefill_int8(
                             o.prefill_int8, tqllm_cuda::Int8Gemm::supported(), tqllm_cuda::Int8Gemm::default_on());
                         const NemoChonkVramPlan plan_off = nemochonk_plan_vram(
                             g, cfg, c, use_mtp, use_i8_pf, eff_cap_b, NemoChonkDenseQuant::Off, o.nemo_chunk,
                             tqllm::has_mma_m16n8(), mxfp8_native);
                         const uint64_t need_off = kNemoChonkCudaCtxFloorBytes + plan_off.non_expert_bytes +
                                                   plan_off.routed_expert_bytes + plan_off.head_bytes +
                                                   plan_off.scratch_per_rank_bytes;
                         const uint64_t avail_b = eff_cap_b > margin ? (eff_cap_b - margin) : 0u;
                         const bool vram_constrained = (avail_b > 0u) && (need_off > avail_b);
                         const NemoChonkDenseQuant dense_quant = nemochonk_resolve_dense_quant(
                             o.dense_quant, mxfp8_native && nemochonk_can_fp8_requant(),
                             nvfp4_native && nemochonk_can_nvfp4_requant(), vram_constrained,
                             nemochonk_can_dense_requant());
                         nemochonk_require_dense_quant_caps(dense_quant);
                         uint32_t start_c = c;
                         if (o.fit && o.fit_lossy && !o.exact_strict && eff_cap_b > 0 && eff_cap_b <= kNemoChonkLowVramContextThreshold) {
                             const auto bplan = nemochonk_plan_budget(
                                 g, cfg, c, eff_cap_b, o.fit_target_mb, use_mtp, true, o.fit_min_ctx, dense_quant, o.nemo_chunk,
                                 tqllm::has_mma_m16n8(), mxfp8_native);
                             if (bplan.chosen_context > 0 && bplan.chosen_context < start_c) {
                                 start_c = bplan.chosen_context;
                             }
                         }
                         const bool reuse = nemochonk_prompt_reuse(o);
                         SplitFitHint fit_hint{};
                         auto eng = run_single_fit("NemoChonk", start_c, margin, o,
                                                   [&](uint32_t ctx, size_t * planned) {
                                                       fit_hint = {};
                                                       return make_nemochonk_engine(g, cfg, ctx, {0, layers}, {}, 0, margin,
                                                                                    planned, 0, use_mtp, reuse,
                                                                                    o.prefill_int8, dense_quant, &fit_hint,
                                                                                    o.nemo_chunk, o.nemo_super_max);
                                                   },
                                                   [](Engine & e) {
                                                       nemochonk_calibrate_cpu_lane(e);
                                                       nemochonk_fit_host_tier(e);
                                                       nemochonk_init_background_preload(e);
                                                   },
                                                   &fit_hint);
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
}
}  // namespace tqllm
