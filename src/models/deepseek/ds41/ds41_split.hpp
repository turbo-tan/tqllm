#pragma once
#include "ds41_config.hpp"

#include <algorithm>
#include <vector>

namespace tqllm {

struct Ds41Cut {
    std::vector<int> kv, index_keys;
    bool topk = false, candidates = false;
    bool clean() const { return kv.empty() && index_keys.empty() && !topk && !candidates; }
};

inline Ds41Cut ds41_cut(const Ds41Config &cfg, int cut) {
    Ds41Cut deps;
    auto add = [](std::vector<int> &sources, int source) {
        if (sources.empty() || sources.back() != source) sources.push_back(source);
    };
    for (int l = cut; l < cfg.n_layer; ++l) {
        const int source = cfg.kv_src_of[l];
        if (source < 0) continue;
        if (source < cut) add(deps.kv, source);
        if (cfg.topk_src_of[l] < cut) deps.topk = true;
        if (cfg.is_topk_source(l)) {
            if (source < cut) add(deps.index_keys, source);
            if (cfg.candidate_source_layer >= 0 && cfg.candidate_source_layer < cut)
                deps.candidates = true;
        }
    }
    return deps;
}

}  // namespace tqllm
