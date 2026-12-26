// The memory fit for the qwen35 GGUF engine (see load_fitted in cuda_engines.hpp).
#include "dev_alloc.cuh"
#include "tqllm/model.hpp"
#include "debug.hpp"
#include "device_free_cuda.hpp"
#include "../../engine/fit_context.hpp"
#include "../../models/qwen/qwen35/qwen35_rules.hpp"
#include "dev_alloc.cuh"
#include "attn_route.hpp"
#include "cuda_engines.hpp"
#include "nlohmann/json.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tqllm {

namespace {
// Builds the engine leaving o.fit_target_mb (-fitt) of device memory free for run-time allocations (library workspaces,
// graphs; ~0.4 GB measured on a 3090 at 32K). A shortfall or an out-of-memory load applies the next step and reloads:
// embeddings, then the int8 LM head to host memory, smaller prefill buffers, the turbo3 V cache, prefill weight blocks,
// then half the context (not below -fitc). Options the user set are left alone; -fit off loads once.
// note: settings this load's memory fit chose instead of the defaults (empty: none), -> Engine::note
std::unique_ptr<Engine> load_fitted_impl(const std::string & path, const std::string & tok, uint32_t ctx, int slots,
                                    EngineOptions opt, std::string & note) {
    // WSL / Windows (WDDM): cudaMemGetInfo reads ~0 near the budget, and 0.30 GB free at 262K ran at full speed with
    // no spill on a 5060 Ti (results/20261008_kv_host_tail), so the default margin and the floor are 256 MB there
    const bool wsl = tqllm::is_wsl();
    // parallel slots: each needs --slot-reserve MiB free after loading (its batched-verify / draft graphs); the fit makes
    // that room first (host placement, KV to host, context), then refuses an --np the memory cannot carry
    const size_t base_margin = fit_margin(opt.fit, opt.fit_target_mb, wsl);
    const long reserve_mb = fit_slot_reserve_mb(opt.slot_reserve_mb, !opt.draft_model.empty() || opt.native_mtp);
    const size_t slot_b = slots > 1 ? size_t(reserve_mb) << 20 : 0;
    const size_t margin = base_margin ? base_margin + size_t(slots) * slot_b : 0;
    if (wsl) opt.graph_keep_mb = 0;  // the driver reads ~0 near the budget: the graph cache bounds itself by count only
    // in use before loading (CUDA context, desktop, other processes): read while far from the budget, so reliable on WSL too
    size_t free0 = 0, total0 = 0;
    if (cudaMemGetInfo(&free0, &total0) != cudaSuccess) free0 = total0 = 0;
    const size_t used_before = total0 - free0;
    if (wsl && opt.fit)
        std::fprintf(stderr, "tqllm: fit: WSL - judging free memory by the engine's own allocations (%.2f GB in use before load)\n",
                     double(used_before) / 1e9);
    static const bool integrated = [] { int dev = 0, v = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev); return v != 0; }();
    auto measure = [&](size_t & fr, size_t & tot) {
        size_t df = 0;
        if (cudaMemGetInfo(&df, &tot) != cudaSuccess) return false;
        fr = fit_free(wsl, df, tot, used_before, tqllm_cuda::dev_bytes());
        if (integrated) {  // unified memory: the page cache the OS reclaims on demand is free for the device too
            size_t avail = 0, mfree = 0;
            std::ifstream mi("/proc/meminfo");
            for (std::string k; mi >> k;) {
                size_t v = 0; std::string unit; mi >> v >> unit;
                if (k == "MemAvailable:") avail = v << 10; else if (k == "MemFree:") mfree = v << 10;
            }
            fr = tqllm::unified_free(fr, tot, avail, mfree);
        }
        // WSL reads the card as full near the limit: there the engine's own allocations count here too
        constexpr size_t kContext = size_t(416) << 20;
        fr = std::min(fr, wsl ? room_under(vram_ceiling(), tqllm_cuda::dev_bytes() + kContext) : vram_room_bytes());
        if (tqllm::debug_on("memlog"))
            std::fprintf(stderr, "tqllm: fit measure: engine %.2f GB, driver free %.2f GB, total %.2f GB, before %.2f GB -> free %.2f GB\n",
                         double(tqllm_cuda::dev_bytes()) / 1e9, double(df) / 1e9, double(tot) / 1e9, double(used_before) / 1e9,
                         double(fr) / 1e9);
        return true;
    };
    // MoE experts in host memory: --moe-host-mb auto takes what the file needs beyond the free device memory (2 GiB left for
    // KV, buffers and the runtime; the steps below settle the rest); a VRAM cache of recently used host experts (--moe-cache-mb
    // auto) moves the same MiB of experts to host, so the device holds what it would without it
    long pool_floor = 0;  // adaptive residency with an auto pool: the pool gives VRAM before slower steps (fit_pool_give)
    if (opt.moe_host_mb != 0 || opt.moe_cache_mb > 0) {
        bool moe = false;
        int stage_layers = 0;  // qwen35moe --exact off with moe_cpu_share 1: CPU threads serve every host expert in decode
        long expert_mb = 0;    // adaptive residency (one slot): the trunk's routed experts, the pool sized from them
        try {
            const auto g = gguf_open(path);
            const std::string arch = g.has("general.architecture") ? g.str("general.architecture") : std::string();
            moe = g.num(arch + ".expert_count", 0) > 0;
#if defined(__x86_64__)
            const bool cpu_isa = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
            const int trunk = int(g.num(arch + ".block_count", 0) - g.num(arch + ".nextn_predict_layers", 0));
            const bool cpu_experts = moe && arch == "qwen35moe" && tqllm::qwen35::moe_cpu_experts_allowed(opt.exact, 1, cpu_isa);
            const bool resident = tqllm::qwen35::moe_resident_on(cpu_experts, slots,
                                                                 tqllm::debug_on("moe_resident") && tqllm::debug_int("moe_resident") == 0);
            if (cpu_experts && (resident || tqllm::qwen35::moe_cpu_serves_all(tqllm::qwen35::moe_cpu_share(tqllm::debug_cstr("moe_cpu_share")))))
                stage_layers = trunk;
            if (resident) {
                uint64_t b = 0;
                for (int l = 0; l < trunk; ++l)
                    for (const char * w : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                        if (const auto it = g.tensors.find("blk." + std::to_string(l) + "." + w); it != g.tensors.end()) b += it->second.bytes;
                expert_mb = long(b >> 20);
            }
#endif
        } catch (const std::exception &) {}
        if (!moe) opt.moe_host_mb = 0, opt.moe_cache_mb = 0;
        std::error_code ec;
        const uint64_t file_b = std::filesystem::file_size(path, ec);
        const bool host_auto_mb = opt.moe_host_mb < 0, cache_auto = opt.moe_cache_mb < 0;
        const MoePlace mp = moe_auto_place(ec ? 0 : file_b, std::min(free0, vram_room_bytes()), opt.moe_host_mb, opt.moe_cache_mb, size_t(2) << 30, stage_layers, expert_mb);
        opt.moe_host_mb = mp.host_mb, opt.moe_cache_mb = mp.cache_mb;
        if (cache_auto) pool_floor = mp.floor_mb;
        if (moe && (host_auto_mb || (cache_auto && mp.cache_mb)))
            std::fprintf(stderr, "tqllm: fit: MoE experts in host memory %ld MiB%s, host-expert cache %ld MiB%s (%.2f GB free on the device)\n",
                         mp.host_mb, host_auto_mb ? " (--moe-host-mb auto)" : "", mp.cache_mb, cache_auto ? " (--moe-cache-mb auto)" : "",
                         double(std::min(free0, vram_room_bytes())) / 1e9);
    }
    const FitSetting asked{opt.kv_format(), ctx, long(opt.ubatch), long(opt.gemm_rows)};
    auto finish = [&](std::unique_ptr<Engine> en) {
        if (!en) return en;
        // the fit may move weights and KV between device and host (same results). Settings that change the arithmetic (KV
        // codec, context, prefill buffers, weight blocks) are applied automatically and announced (also in /health); an
        // explicit --kv / -ub / --gemm-rows / --context is never overridden. -fitl off refuses them instead.
        if (const std::string lossy = fit_result_changes(asked, {opt.kv_format(), en->context(), long(opt.ubatch), long(opt.gemm_rows)});
            !lossy.empty()) {
            if (!opt.fit_lossy || opt.exact_strict)
                throw std::runtime_error("does not fit as asked (" + std::to_string(slots) + " slot(s), context " + std::to_string(asked.ctx) +
                                         " per slot, KV " + asked.kv + "): it would need " + lossy +
                                         (opt.exact_strict
                                              ? " (refused by --exact strict). Use fewer slots (--np), a smaller --context, or --exact on / --exact off"
                                              : ". Ask for that explicitly (--kv, -ub, --gemm-rows), use fewer slots (--np) or a smaller --context, or drop -fitl off"));
            note = "to fit " + std::to_string(slots) + " slot(s) x " + std::to_string(asked.ctx) + " in GPU memory: " + lossy;
            if (opt.exact) {
                note = "exact on: " + note;
                std::fprintf(stderr, "tqserve: WARN --exact on: %s forced by memory\n", lossy.c_str());
            }
            std::fprintf(stderr, "tqserve: fit: %s (choose yourself with --kv, -ub, --gemm-rows or a smaller --context)\n",
                         note.c_str());
        }
        if (slots <= 1) return en;
        size_t fr = 0, tot = 0;
        if (!measure(fr, tot)) return en;
        const uint32_t ok = fit_slots(uint32_t(slots), en->context(), opt.fit_min_ctx, fr, base_margin, slot_b);
        if (ok >= uint32_t(slots)) return en;
        char msg[512];
        std::snprintf(msg, sizeof msg,
                      "--np %d does not fit: %.2f GB free after loading, context %u per slot; each slot needs %u positions "
                      "(-fitc) and %ld MiB (--slot-reserve) above the %.2f GB margin. Largest that fits: --np %u "
                      "(or a smaller --context)", slots, double(fr) / 1e9, en->context(), opt.fit_min_ctx, reserve_mb,
                      double(base_margin) / 1e9, ok);
        throw std::runtime_error(msg);
    };
    const bool user_pf = opt.ubatch != 0, user_kv = opt.kv_format() != "bf16";
    const bool user_head = opt.head_host, user_embed = opt.embed_host;  // asked for: never given back
    const size_t floor_b = size_t(256) << 20;
    const bool host_auto = opt.kv_host < 0;
    int host_tries = 0;         // KV-to-host steps applied so far
    size_t host_prev_free = 0;  // free memory measured before the last of them
    bool measuring = false;  // the last load put all KV in host memory to measure what the device can hold
    bool measured = false;   // that measuring load was made (once per fit)
    bool returned = false;   // spare memory after a host-tail fit was tried once
    uint32_t host_ok = 0;    // KV positions in host memory a load at this context met the margin with (0: none known)
    bool no_back = false;    // a give-back failed and so did the reload without it: keep the placement
    bool planned = false;    // the last load is fit_place's placement from the measuring load
    bool probe_head = true, probe_embed = true;  // the measuring load's head / embedding placement
    int loads = 0;
    uint32_t ctx_short = 0;  // the last context that loaded but left less than the margin free
    size_t free_short = 0;
    auto load = [&](uint32_t c) {
        ++loads;
        if (!margin) return make_qwen35_engine(path, tok, c, slots, opt);
        return fit_try_load([&] { return make_qwen35_engine(path, tok, c, slots, opt); }, [] { cudaGetLastError(); });
    };
    // The placement fit_place computes from a load with all KV, the int8 LM head and the embeddings in host memory (fr free
    // there; hb / eb the head's / embeddings' device bytes): KV, head and embeddings brought back while the margin holds,
    // the resident expert pool sized with them. Sets opt and returns true when the placement differs from that load's.
    auto place_from = [&](size_t fr, size_t round_b, size_t token_b, size_t hb, size_t eb) {
        FitPlace p = fit_place(ctx, fr, margin, round_b, token_b, hb, eb, user_head, user_embed);
        bool pool_moved = false;
        if (const FitPoolKv pk = fit_pool_plan(opt.moe_cache_mb, pool_floor, ctx, fr, margin, round_b, token_b, p.kv_host);
            pk.cache_mb != opt.moe_cache_mb) {
            std::fprintf(stderr, "tqllm: fit: resident expert pool %ld -> %ld MiB (%u KV positions on the GPU)\n",
                         opt.moe_cache_mb, pk.cache_mb, ctx - pk.kv_host);
            opt.moe_cache_mb = pk.cache_mb, p.kv_host = pk.kv_host, pool_moved = true;
        }
        if (pool_floor > 0) p.head_host = p.embed_host = true;  // their MiB serve experts (fit_pool_plan)
        const bool head = opt.head_host && p.head_host, emb = opt.embed_host && p.embed_host;  // only ever brought back
        if (!(p.kv_host < uint32_t(opt.kv_host) || head != opt.head_host || emb != opt.embed_host || pool_moved)) return false;
        opt.kv_host = p.kv_host, opt.head_host = head, opt.embed_host = emb;
        planned = returned = true;
        std::fprintf(stderr, "tqllm: fit: %.2f GB free with all KV in host memory: last %u positions stay there%s%s\n",
                     double(fr) / 1e9, p.kv_host, probe_head && !head ? ", int8 LM head back on the GPU" : "",
                     probe_embed && !emb ? ", token embeddings back on the GPU" : "");
        return true;
    };
    size_t short_kv = 0, short_head = 0, short_embed = 0, short_round = 0, short_token = 0;  // the last short load's sizes
    for (int step = 0;;) {
        std::unique_ptr<Engine> e = load(ctx);
        size_t fr = 0, tot = 0;
        if (e && (!margin || (measure(fr, tot) && fr >= margin))) {
            if (measuring) {  // one calculation from this load: what comes back to the device (fit_place)
                measuring = false;
                host_ok = uint32_t(opt.kv_host);
                probe_head = opt.head_host, probe_embed = opt.embed_host;
                const EngineMemory mem = e->memory_report();
                if (place_from(fr, mem.kv_round, mem.kv_token, mem.placed_head, mem.placed_embed)) {
                    e.reset();
                    continue;
                }
            }
            if (planned) {  // the computed placement kept the margin: no further reloads
                std::fprintf(stderr, "tqllm: fit: %.2f GB free after %d load(s)\n", double(fr) / 1e9, loads);
                return finish(std::move(e));
            }
            // KV tail in host memory with room left on the GPU: bring the spare back once, keep it if the margin holds
            if (host_auto && opt.kv_host > 0 && !returned) {
                returned = true;
                // measured device cost per position (pages round to granules), not the nominal row size
                const uint32_t dev_pos = ctx > uint32_t(opt.kv_host) ? ctx - uint32_t(opt.kv_host) : 0;
                const EngineMemory mem = e->memory_report();
                const size_t per = std::max(mem.kv_token, dev_pos ? mem.kv_device / dev_pos : size_t(0));
                const long prev = opt.kv_host;
                uint32_t h = fit_host_return(uint32_t(prev), fr, margin, per);
                for (int k = 0; k < 2 && h < uint32_t(prev); ++k) {  // a short return, then half of it
                    e.reset();
                    opt.kv_host = h;
                    std::unique_ptr<Engine> e2 = load(ctx);
                    size_t fr2 = 0;
                    if (e2 && measure(fr2, tot) && fr2 >= margin) {
                        std::fprintf(stderr, "tqllm: fit: %ld positions back on the GPU (%u in host memory), %.2f GB free\n",
                                     prev - long(h), h, double(fr2) / 1e9);
                        return finish(std::move(e2));
                    }
                    h = uint32_t(prev) - (uint32_t(prev) - h) / 2 / 1024 * 1024;
                }
                if (opt.kv_host != prev) {
                    opt.kv_host = prev;
                    e = load(ctx);
                    if (!e || !measure(fr, tot)) continue;  // the steps below take it from the failed reload
                }
            }
            // a halved context that fits with room to spare: take the largest context the two loads predict
            // a halved context that fits with room to spare: take the largest context the loads predict; an attempt that
            // falls short becomes the new upper point and the prediction is refined (up to 3 loads)
            uint32_t ok_ctx = ctx;
            size_t ok_free = fr;
            bool reloaded = false;
            for (int k = 0; ctx_short && k < 3; ++k) {
                const uint32_t best = fit_context(ctx_short, free_short, ok_ctx, ok_free, margin);
                if (best <= ok_ctx) break;
                e.reset();
                reloaded = true;
                std::unique_ptr<Engine> e2 = load(best);
                size_t fr2 = 0;
                if (e2) measure(fr2, tot);
                if (e2 && fr2 >= margin) {
                    std::fprintf(stderr, "tqllm: fit: context %u (interpolated), %.2f GB free after %d step(s)\n", best,
                                 double(fr2) / 1e9, step + 1 + k);
                    return finish(std::move(e2));
                }
                std::fprintf(stderr, "tqllm: fit: interpolated context %u left %.2f GB; refining\n", best, double(fr2) / 1e9);
                if (!e2) break;  // out of memory: no measurement to refine with
                ctx_short = best, free_short = fr2;
            }
            if (reloaded) {
                e = load(ok_ctx);
                if (!e || !measure(fr, tot)) { ctx_short = 0; continue; }  // no more interpolation: the steps take over
            }
            // give back placement steps that cost speed while the load leaves room for them (LM head first: every token)
            struct Back { bool * on; bool user; const char * what; };
            for (const Back & b : {Back{&opt.head_host, user_head, "int8 LM head back on the GPU"},
                                   Back{&opt.embed_host, user_embed, "token embeddings back on the GPU"}}) {
                if (!*b.on || b.user || no_back || !fit_try_return(fr, margin)) continue;
                e.reset();
                *b.on = false;
                std::unique_ptr<Engine> e2 = load(ok_ctx);
                size_t fr2 = 0;
                if (e2 && measure(fr2, tot) && fr2 >= margin) {
                    std::fprintf(stderr, "tqllm: fit: %s, %.2f GB free\n", b.what, double(fr2) / 1e9);
                    e = std::move(e2);
                    fr = fr2;
                    continue;
                }
                e2.reset();
                *b.on = true;
                e = load(ok_ctx);
                if (!e || !measure(fr, tot)) no_back = true;  // the outer loop reloads it, steps included
                break;
            }
            if (!e) continue;
            if (step) std::fprintf(stderr, "tqllm: fit: %.2f GB free after %d step(s)\n", double(fr) / 1e9, step);
            return finish(std::move(e));
        }
        // every memory step applied (or all KV already in host memory): keep the context if the floor is free
        if (e && fr >= floor_b && (step >= 8 || (host_auto && opt.kv_host >= long(ctx) && step > 5))) {
            std::fprintf(stderr, "tqllm: fit: WARNING %.2f GB free (< %.2f GB margin) after %d step(s); keeping context %u\n",
                         double(fr) / 1e9, double(margin) / 1e9, step, ctx);
            return finish(std::move(e));
        }
        const bool loaded = bool(e);
        const EngineMemory mem = e ? e->memory_report() : EngineMemory{};
        const size_t token_b = mem.kv_token;
        if (e) short_kv = mem.kv_device, short_head = mem.placeable_head, short_embed = mem.placeable_embed,
               short_round = mem.kv_round, short_token = token_b;
        e.reset();
        std::string what;
        if (planned) {  // the computed placement missed: the measured head / embedding placement, then the KV step refines
            planned = false;
            opt.head_host = probe_head, opt.embed_host = probe_embed;
            step = 6;
        }
        if (step == 0 && host_auto && !measured) {  // short as asked: one load with every exact placement on host, then compute
            if (!user_embed) opt.embed_host = true;
            opt.head_host = true;
            opt.kv_host = ctx;
            measuring = measured = true;
            step = 2;  // the embedding / head steps are applied; next come the result-changing ones (only if this is short too)
            // the measuring load's free memory follows from this one: + its device KV, int8 head and embeddings (the
            // engine reports them). Plan from that and load once more (V100 A3B: 3 loads -> 2); a planned miss falls back
            // to the KV steps as before
            const size_t eb = user_embed ? 0 : short_embed;
            const size_t fr_m = fr + short_kv + short_head + eb;
            if (loaded && short_kv && fr >= kFreeSaturated && fr_m >= margin) {  // a reading of ~0 hides how much is missing; no int8 head (two-stage 4-bit head only): short_head 0
                measuring = false;
                host_ok = ctx;
                probe_head = true, probe_embed = opt.embed_host;
                std::fprintf(stderr, "tqllm: fit: %.2f GB free (< %.2f GB margin); %.2f GB with all KV, the int8 LM head and token "
                                     "embeddings in host memory (computed, no measuring load)\n", double(fr) / 1e9, double(margin) / 1e9,
                             double(fr_m) / 1e9);
                if (!place_from(fr_m, short_round, short_token, short_head, eb)) planned = true;  // the all-host placement as is
                continue;
            }
            what = "all KV, the int8 LM head and token embeddings to host memory (measuring)";
        } else if (const long give = step >= 2 ? fit_pool_give(opt.moe_cache_mb, pool_floor, loaded, fr, margin) : 0; give > 0) {
            opt.moe_cache_mb -= give;  // before KV to host, smaller prefill buffers, compact KV, weight blocks, context
            what = "resident expert pool " + std::to_string(opt.moe_cache_mb) + " MiB (" + std::to_string(give) + " MiB back to the GPU)";
        } else for (bool applied = false; !applied; ++step) {
            switch (step) {
            case 0: if (!opt.embed_host) { opt.embed_host = true; what = "token embeddings to host memory"; applied = true; } break;
            case 1: if (!opt.head_host) { opt.head_host = true; what = "int8 LM head to host memory"; applied = true; } break;
            case 2: if (!user_pf) { opt.ubatch = 1024; what = "prefill buffers 1024"; applied = true; } break;
            case 3: if (!user_pf) { opt.ubatch = 512; what = "prefill buffers 512"; applied = true; } break;
            // q4 K + trellis 2-bit V: lowest KLD of the compact caches at 64K-200K (results/20261006_kv_longctx_kld)
            // below sm_80 only the BF16 cache has attention kernels
            case 4: if (!user_kv && !opt.exact_strict && !tqllm_dev::attn_volta()) { opt.kv = "q4/tcq2"; what = "KV cache q4/tcq2"; applied = true; } break;
            case 5: if (!opt.gemm_rows) { opt.gemm_rows = 2048; what = "prefill FP16 weight blocks of 2048 rows"; applied = true; } break;
            case 6:  // KV tail to host memory (exact; decode reads it over PCIe) before giving up context
            case 7:  // refine while each step frees memory (the per-token estimate undershoots: buffers grow with the tail)
                if (!host_auto) break;
                if (const uint32_t cur = uint32_t(std::max(0L, opt.kv_host)),
                    h = fit_host_next(ctx, cur, loaded, fr, margin, token_b, measured, host_ok, host_tries, host_prev_free);
                    h > cur) {
                    opt.kv_host = h;
                    measuring = h == ctx && !measured;  // a known-good tail (host_ok) is not measured again
                    measured |= measuring;
                    what = measuring ? "all KV to host memory (measuring)" : "KV of the last " + std::to_string(h) + " positions to host memory";
                    applied = true;
                    ++host_tries;
                    if (step == 7) step = 6;  // stay on the refine step (the loop increments to 7)
                    host_prev_free = fr;
                }
                break;
            default:
                if (ctx / 2 < opt.fit_min_ctx) {  // smallest setting: start with a warning if 256 MB are free, else give up
                    if (fr < (size_t(256) << 20))
                        throw std::runtime_error("model does not fit in device memory (even at context " + std::to_string(ctx) + ")");
                    std::fprintf(stderr, "tqllm: fit: WARNING only %.2f GB free at the smallest setting; long prompts may "
                                         "fail (-fitt lowers the margin)\n", double(fr) / 1e9);
                    if (auto last = load(ctx)) return finish(std::move(last));
                    throw std::runtime_error("model does not fit in device memory (even at context " + std::to_string(ctx) + ")");
                }
                if (loaded) ctx_short = ctx, free_short = fr;
                if (host_auto) opt.kv_host = -1, measuring = false, host_tries = 0, host_ok = 0;  // host memory did not make room: weights and buffers are too big
                ctx /= 2;
                what = "context " + std::to_string(ctx);
                applied = true;
            }
        }
        std::fprintf(stderr, "tqllm: fit: %.2f GB free (< %.2f GB margin): %s\n", fr ? double(fr) / 1e9 : 0.0,
                     double(margin) / 1e9, what.c_str());
    }
}
}  // namespace

std::unique_ptr<Engine> load_fitted(const std::string & path, const std::string & tok, uint32_t ctx, int slots, EngineOptions opt) {
    std::string note;
    auto e = load_fitted_impl(path, tok, ctx, slots, std::move(opt), note);
    if (e) e->note = note;
    return e;
}

}  // namespace tqllm
