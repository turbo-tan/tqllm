#pragma once
// Pure C++ table-driven automatic KV selection for Flash-Next (no CUDA headers).
// Orders eligible candidates by (loss_rank, need_bytes, name) so adding a new
// measured format never requires editing the loader.
#include "fn_kv_rules.hpp"
#include "kv_info.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace tqllm::flashnext {

struct FnAutoKvCandidate {
    const KvFormatInfo * info = nullptr;
    size_t need_bytes = 0;
    bool kernel_supported = false;
};

struct FnAutoKvRequest {
    size_t headroom = 0;
    size_t host_cut = ~size_t(0);
    bool small_card = false;
    int context = 0;
    bool all_experts_fit = false;
    bool banks_fit_working = false;
    bool exact = false;
    bool exact_strict = false;
    KvModelFamily family = KvModelFamily::Qwen4;
};

struct FnAutoKvChoice {
    const KvFormatInfo * info = nullptr;
    bool borrow_banks = false;
    bool disable_host_kv = false;
};

inline FnAutoKvChoice fn_select_auto_kv(const std::vector<FnAutoKvCandidate> & candidates,
                                        const FnAutoKvRequest & req) {
    struct Entry {
        const FnAutoKvCandidate * cand;
        int loss_rank;
    };
    std::vector<Entry> eligible;
    eligible.reserve(candidates.size());
    for (const auto & c : candidates) {
        if (!c.info || !c.kernel_supported || !c.info->caps.selected) continue;
        const KvQualityRow * q = c.info->quality_for(req.family);
        if (!q || !q->auto_eligible) continue;
        if (req.exact_strict && c.info->loss != KvLossKind::Lossless) continue;
        eligible.push_back({&c, q->loss_rank});
    }
    if (eligible.empty()) return {};

    std::sort(eligible.begin(), eligible.end(), [](const Entry & a, const Entry & b) {
        if (a.loss_rank != b.loss_rank) return a.loss_rank < b.loss_rank;
        if (a.cand->need_bytes != b.cand->need_bytes) return a.cand->need_bytes < b.cand->need_bytes;
        return a.cand->info->name < b.cand->info->name;
    });

    const FnAutoKvCandidate * lossless = nullptr;
    const FnAutoKvCandidate * first_lossy = nullptr;
    const FnAutoKvCandidate * smallest_lossy = nullptr;
    const FnAutoKvCandidate * fit = nullptr;

    for (const auto & e : eligible) {
        const bool is_lossless = (e.cand->info->loss == KvLossKind::Lossless);
        if (is_lossless && !lossless) lossless = e.cand;
        if (!is_lossless) {
            if (!first_lossy) first_lossy = e.cand;
            if (!smallest_lossy || e.cand->need_bytes < smallest_lossy->need_bytes) {
                smallest_lossy = e.cand;
            }
        }
        if (!fit && e.cand->need_bytes <= req.headroom) fit = e.cand;
    }

    if (fit) {
        const bool fit_lossy = (fit->info->loss != KvLossKind::Lossless);
        const bool host_side = fit_lossy && fit->need_bytes > req.host_cut;
        if (host_side && !req.exact && !req.small_card && req.banks_fit_working &&
            req.context <= 262144 && first_lossy) {
            return {first_lossy->info, /*borrow_banks=*/true, /*disable_host_kv=*/true};
        }
        const bool disable_host = fit_lossy && !req.small_card && fit->need_bytes <= req.host_cut;
        return {fit->info, /*borrow_banks=*/false, disable_host};
    }

    if (req.small_card && req.all_experts_fit && req.context >= 262144 && smallest_lossy) {
        return {smallest_lossy->info, false, false};
    }
    if (req.exact && lossless) {
        return {lossless->info, false, false};
    }
    if (!req.small_card && req.banks_fit_working && req.context <= 262144 && first_lossy) {
        return {first_lossy->info, /*borrow_banks=*/true, /*disable_host_kv=*/true};
    }
    if (first_lossy) {
        return {first_lossy->info, false, false};
    }
    return {lossless ? lossless->info : nullptr, false, false};
}

}  // namespace tqllm::flashnext
