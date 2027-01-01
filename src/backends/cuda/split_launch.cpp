#include "split_launch.hpp"

#include <algorithm>

namespace tqllm {
namespace {
// one line when the load that is kept gave up its experts in host RAM
void warn_dropped_tier(const Engine & e, uint32_t ctx, bool shortest) {
    if (const size_t b = e.memory_report().dropped_tier)
        std::fprintf(stderr, "tqserve: %s\n", dropped_tier_warning(b, ctx, shortest).c_str());
}
}  // namespace

std::shared_ptr<TpComm> split_comm(const EngineOptions & o, const char * protocol) {
    if (o.tp_world < 2) throw std::invalid_argument("--split layer: two or more GPUs (--tp-rank R, --tp-world N)");
    if (o.tp_rank > 0 && o.tp_peer.empty())
        throw std::invalid_argument("--split layer: rank " + std::to_string(o.tp_rank) + " needs --tp-peer (rank 0's address)");
    return std::make_shared<TpComm>(o.tp_rank, o.tp_world, o.tp_peer.empty() ? "127.0.0.1" : o.tp_peer, o.tp_port, protocol);
}

std::unique_ptr<Engine> run_split_fit(TpComm & comm, uint32_t req_ctx, uint64_t margin, int slots,
                                      const EngineOptions & opt, const std::function<std::unique_ptr<Engine>(uint32_t)> & load,
                                      const size_t & exp_bytes, const std::function<void(Engine &)> & after_keep,
                                      const SplitFitHint * fit_hint) {
    try {
    if (!opt.fit) {
        auto e = load(req_ctx);
        warn_dropped_tier(*e, req_ctx, false);
        after_keep(*e);
        return e;
    }
    SplitFit fit(req_ctx, opt.fit_min_ctx, margin);
    struct Wire {
        uint32_t ctx; uint32_t loaded; uint64_t free_b, total_b; uint32_t lossy, exact_strict; uint64_t dropped_tier;
        uint32_t tier_fit_ctx, no_tier_fit_ctx;
    };
    for (uint32_t ctx = req_ctx;;) {
        auto e = fit_try_load([&] { return load(ctx); }, [] { cudaGetLastError(); });
        size_t tot = 0;
        size_t free_now = device_free_bytes(&tot);
        free_now = free_now > exp_bytes ? free_now - exp_bytes : 0;
        const Wire mine{ctx, e ? 1u : 0u, uint64_t(free_now), uint64_t(tot), (opt.fit_lossy && !opt.exact_strict) ? 1u : 0u,
                        opt.exact_strict ? 1u : 0u,
                        e ? uint64_t(e->memory_report().dropped_tier) : 0u,
                        fit_hint ? fit_hint->tier_fit_ctx : 0u,
                        fit_hint ? fit_hint->no_tier_fit_ctx : 0u};
        std::vector<Wire> all(size_t(comm.world()));
        comm.ctl_all_gather(&mine, all.data(), sizeof mine);
        std::vector<SplitLoad> ranks;
        for (size_t r = 0; r < all.size(); ++r) {
            if (all[r].ctx != ctx)
                throw std::runtime_error("--split layer: the ranks lost step in the memory fit (context " + std::to_string(ctx) + " here, " +
                                         std::to_string(all[r].ctx) + " on rank " + std::to_string(r) + ")");
            ranks.push_back({all[r].loaded != 0, all[r].free_b, all[r].total_b, all[r].lossy != 0, all[r].dropped_tier,
                             all[r].tier_fit_ctx, all[r].no_tier_fit_ctx});
        }
        const SplitFitStep step = fit.next(ctx, ranks);
        if (step.kind != SplitFitStep::keep || ctx != req_ctx)
            for (size_t r = 0; r < ranks.size(); ++r) {
                char line[160];
                if (!ranks[r].loaded) std::snprintf(line, sizeof line, "out of memory while loading");
                else if (ranks[r].dropped_tier) std::snprintf(line, sizeof line, "loads only without its experts in RAM");
                else std::snprintf(line, sizeof line, "%.2f GB free (%s %.2f GB margin)", double(ranks[r].free_b) / 1e9,
                                   ranks[r].free_b < margin ? "<" : ">=", double(margin) / 1e9);
                std::fprintf(stderr, "tqllm: fit: --split layer rank %zu at context %u: %s\n", r, ctx, line);
            }
        if (step.kind == SplitFitStep::keep) {
            if (ctx != req_ctx) {
                e->note = "to fit " + std::to_string(slots) + " slot(s) x " + std::to_string(req_ctx) + " on all " +
                          std::to_string(comm.world()) + " GPUs (--split layer): context " + std::to_string(ctx) +
                          kept_tier_note(req_ctx, fit.passed_over());
                std::fprintf(stderr, "tqserve: fit: %s%s\n", e->note.c_str(),
                             fit.passed_over() ? "" : " (choose yourself with a smaller --context or --split-at)");
            }
            const bool allow_lossy = std::all_of(ranks.begin(), ranks.end(), [](const SplitLoad & r) { return r.fit_lossy; });
            warn_dropped_tier(*e, ctx, allow_lossy);
            after_keep(*e);
            return e;
        }
        e.reset();
        cudaGetLastError();
        if (step.kind == SplitFitStep::fail || step.ctx == ctx) {
            const bool any_strict = std::any_of(all.begin(), all.end(), [](const Wire & w) { return w.exact_strict != 0; });
            throw std::runtime_error(fit.failure(ctx, any_strict));
        }
        std::fprintf(stderr, "tqllm: fit: --split layer: every rank loads again at context %u\n", step.ctx);
        ctx = step.ctx;
    }
    } catch (...) {
        comm.shutdown();
        throw;
    }
}

std::unique_ptr<Engine> run_single_fit(const char * label, uint32_t req_ctx, uint64_t margin,
                                       const EngineOptions & opt,
                                       const std::function<std::unique_ptr<Engine>(uint32_t, size_t *)> & load,
                                       const std::function<void(Engine &)> & after_keep,
                                       const SplitFitHint * fit_hint) {
    if (!opt.fit) {
        auto e = load(req_ctx, nullptr);
        warn_dropped_tier(*e, req_ctx, false);
        after_keep(*e);
        return e;
    }
    SplitFit fit(req_ctx, opt.fit_min_ctx, margin);
    const bool allow_lossy = opt.fit_lossy && !opt.exact_strict;
    for (uint32_t ctx = req_ctx;;) {
        size_t planned_exp = 0;
        auto e = fit_try_load([&] { return load(ctx, &planned_exp); }, [] { cudaGetLastError(); });
        size_t tot = 0;
        size_t fr = device_free_bytes(&tot);
        fr = fr > planned_exp ? fr - planned_exp : 0;
        const uint64_t dropped = e ? uint64_t(e->memory_report().dropped_tier) : 0u;
        const SplitFitStep step = fit.next(ctx, {{e != nullptr, uint64_t(fr), uint64_t(tot), allow_lossy, dropped,
                                                  fit_hint ? fit_hint->tier_fit_ctx : 0u,
                                                  fit_hint ? fit_hint->no_tier_fit_ctx : 0u}});
        if (dropped && step.kind == SplitFitStep::load)
            std::fprintf(stderr, "tqllm: fit: %s loads at context %u only without its experts in RAM, next try: %u\n", label, ctx, step.ctx);
        if (step.kind == SplitFitStep::keep) {
            if (ctx != req_ctx) {
                e->note = "to fit " + std::string(label) + " context " + std::to_string(req_ctx) + ": context " + std::to_string(ctx) +
                          kept_tier_note(req_ctx, fit.passed_over());
                std::fprintf(stderr, "tqserve: fit: %s%s\n", e->note.c_str(),
                             fit.passed_over() ? "" : " (choose yourself with a smaller --context)");
            }
            warn_dropped_tier(*e, ctx, allow_lossy);
            after_keep(*e);
            return e;
        }
        e.reset();
        cudaGetLastError();
        if (!allow_lossy)
            throw std::runtime_error(std::string(label) + ": does not fit at the requested context " + std::to_string(req_ctx) +
                                     (opt.exact_strict
                                          ? ", and --exact strict refuses a shorter one. Ask for a smaller --context, or use --exact on / --exact off"
                                          : ", and -fitl off refuses a shorter one. Ask for a smaller --context, or drop -fitl off"));
        if (step.kind == SplitFitStep::fail || step.ctx == ctx)
            throw std::runtime_error(std::string(label) + ": out of GPU memory at context " + std::to_string(ctx) +
                                     " (reduce --context or use --split layer)");
        ctx = step.ctx;
    }
}
}  // namespace tqllm
