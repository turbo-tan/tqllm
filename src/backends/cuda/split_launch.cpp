#include "split_launch.hpp"

namespace tqllm {
std::shared_ptr<TpComm> split_comm(const EngineOptions & o, const char * protocol) {
    if (o.tp_world < 2) throw std::invalid_argument("--split layer: two or more GPUs (--tp-rank R, --tp-world N)");
    if (o.tp_rank > 0 && o.tp_peer.empty())
        throw std::invalid_argument("--split layer: rank " + std::to_string(o.tp_rank) + " needs --tp-peer (rank 0's address)");
    return std::make_shared<TpComm>(o.tp_rank, o.tp_world, o.tp_peer.empty() ? "127.0.0.1" : o.tp_peer, o.tp_port, protocol);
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
}  // namespace tqllm
