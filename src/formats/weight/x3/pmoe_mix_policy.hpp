#pragma once
// Pure host policy helpers for mixed-codec prompt-chunk MoE batching (no CUDA types or headers).
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tqllm {
namespace x3 {

struct XwPmoeTierSpec {
    int n = 0;
    int col_blk = 0;
    int lim = 0;
    void* a = nullptr;
    void* p = nullptr;
};

// Mul1 mixed-codec kernel handles KH = 2..8 (16..64 uint16/tile, 1.0..4.0 bpw). Higher widths keep
// per-codec lists so their larger register/load footprint never penalizes the mixed kernel.
inline bool xw_pmoe_is_mixable_mul1(uint16_t codec_id, int words) {
    return codec_id == 1 && words >= 16 && words <= 64 && (words % 8) == 0;
}

// Coalesce under-filled (0 < count < tier.lim) mixable Mul1 lists within each pass tier into packed
// mixed-codec lists of up to tier.lim parts, only when doing so strictly reduces the tier's launch
// count. Saturated lists (count == tier.lim) keep their fast dedicated per-codec kernels; any packed
// bin whose parts share one codec also stays specialized.
template <class ListT, class AptrT, class PptrT>
inline void xw_pmoe_coalesce_mixed_lists(std::vector<ListT>& lists, std::vector<int>& list_codec,
                                         const std::vector<uint8_t>& codec_mixable, int mix_bucket,
                                         const XwPmoeTierSpec (&tiers)[3], int rows, int cols, int kp,
                                         AptrT (*cast_a)(void*), PptrT (*cast_p)(void*)) {
    if (lists.size() < 2) return;
    const auto tier_of = [&](int n) -> int {
        for (int t = 0; t < 3; ++t) {
            if (tiers[t].lim > 0 && tiers[t].n == n) return t;
        }
        return -1;
    };

    int cand_cnt[3] = {0, 0, 0};
    int cand_parts[3] = {0, 0, 0};
    for (size_t i = 0; i < lists.size(); ++i) {
        const int ci = list_codec[i];
        const int t = tier_of(lists[i].n);
        if (t >= 0 && ci >= 0 && size_t(ci) < codec_mixable.size() && codec_mixable[size_t(ci)] &&
            lists[i].count > 0 && lists[i].count < tiers[t].lim) {
            ++cand_cnt[t];
            cand_parts[t] += lists[i].count;
        }
    }
    bool tier_merge[3] = {false, false, false};
    bool any_merge = false;
    for (int t = 0; t < 3; ++t) {
        if (cand_cnt[t] >= 2 && tiers[t].lim > 0 &&
            (cand_parts[t] + tiers[t].lim - 1) / tiers[t].lim < cand_cnt[t]) {
            tier_merge[t] = true;
            any_merge = true;
        }
    }
    if (!any_merge) return;

    std::vector<ListT> out;
    std::vector<int> out_codec;
    out.reserve(lists.size());
    out_codec.reserve(list_codec.size());
    int open_idx[3] = {-1, -1, -1};

    for (size_t i = 0; i < lists.size(); ++i) {
        const ListT& src = lists[i];
        const int ci = list_codec[i];
        const int t = tier_of(src.n);
        const bool merge = (t >= 0 && tier_merge[t] && ci >= 0 && size_t(ci) < codec_mixable.size() &&
                            codec_mixable[size_t(ci)] && src.count > 0 && src.count < tiers[t].lim);
        if (!merge) {
            out.push_back(src);
            out_codec.push_back(ci);
            continue;
        }
        const XwPmoeTierSpec& tier = tiers[t];
        const int item_step = ((rows + tier.col_blk - 1) / tier.col_blk) * kp;
        for (int j = 0; j < src.count; ++j) {
            if (open_idx[t] < 0 || out[size_t(open_idx[t])].count == tier.lim) {
                open_idx[t] = int(out.size());
                out.emplace_back();
                ListT& L = out.back();
                L.count = 0;
                L.cols = cols;
                L.n = tier.n;
                L.items = 0;
                out_codec.push_back(ci);
            }
            const int di = open_idx[t];
            if (out_codec[size_t(di)] != ci) out_codec[size_t(di)] = mix_bucket;
            ListT& dst = out[size_t(di)];
            const int u = dst.count++;
            auto q = src.p[j];
            q.item0 = dst.items;
            q.A = cast_a(tier.a) + size_t(u) * size_t(tier.n) * size_t(cols);
            q.P = tier.p ? (cast_p(tier.p) + size_t(u) * size_t(kp) * size_t(tier.n) * size_t(rows))
                         : PptrT(nullptr);
            dst.p[u] = q;
            dst.items += item_step;
        }
    }
    lists.swap(out);
    list_codec.swap(out_codec);
}

}  // namespace x3
}  // namespace tqllm
