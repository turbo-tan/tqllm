#pragma once
// Routed experts of a model that stores each projection as one expert stack (GLM-5.3-Flash, MiniMax-M3), on the shared
// expert cache (src/experts): a layer's 288-expert stack is replaced by a bank
// of `slots` experts in the cache's row layout, and the grouped expert kernels run on the bank's slot ids instead of the
// expert ids (same rows, same bytes, same arithmetic: the output is identical to the whole-stack path). A chunk that
// routes to more experts than the layer holds runs in waves; each expert is loaded once per wave.
// tests/glm_expert_bank.cu checks the waves and the bank against the whole-stack path and a CPU reference.
#include "gguf_mapped.hpp"
#include "tq3_expert_cache.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

// the three routed-expert projections of a GLM layer, in cache order (gate, up, down)
inline constexpr const char * kGlmExpertProjection[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};

// One expert's raw GGUF slices (the MixedExpertCache source of a GLM model). `map_of` resolves a tensor name to the
// mapping that holds its bytes (a split GGUF keeps each tensor in its own shard).
inline std::array<ExpertPayload, 3> stacked_expert_payload(
    const std::string & prefix, const std::function<const MappedGguf &(const std::string &)> & map_of, int expert) {
    std::array<ExpertPayload, 3> out;
    for (int p = 0; p < 3; ++p) {
        const std::string n = prefix + kGlmExpertProjection[p];
        const auto & map = map_of(n);
        const auto it = map.file().tensors.find(n);
        if (it == map.file().tensors.end()) throw std::runtime_error("glm5next: missing expert tensor " + n);
        out[p].type = it->second.type;
        out[p].bytes = map.expert(n, uint64_t(expert));
    }
    return out;
}

// Assignments [first, first + tokens) of a [tokens][topk] routed id list, with the distinct experts they need.
struct StackedExpertWave {
    int first = 0, tokens = 0;
    std::vector<int> ids;  // distinct expert ids, ascending: prepare(layer, ids) puts them in the bank's slots
};

// Greedy: extend a wave while its distinct experts fit `slots`; one token per wave even when its own top-k does not fit
// (prepare() then reports the layer's slots are below the model's top-k).
// `fits` (optional): whether a set of at most `slots` experts can be in the bank together (MixedExpertCache::fit_prefix).
inline std::vector<StackedExpertWave> stacked_expert_waves(const std::vector<int> & routed, int topk, int slots,
                                                           const std::function<bool(const std::vector<int> &)> & fits = {}) {
    std::vector<StackedExpertWave> waves;
    if (topk <= 0) return waves;
    const int tokens = int(routed.size()) / topk;
    for (int t = 0; t < tokens;) {
        StackedExpertWave w;
        w.first = t;
        for (int u = t; u < tokens; ++u) {
            std::vector<int> cand = w.ids;
            cand.insert(cand.end(), routed.begin() + size_t(u) * topk, routed.begin() + size_t(u + 1) * topk);
            std::sort(cand.begin(), cand.end());
            cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
            if (int(cand.size()) > slots && u > t) break;
            if (fits && u > t && cand.size() != w.ids.size() && !fits(cand)) break;
            w.ids = std::move(cand);
            w.tokens = u - t + 1;
        }
        t += w.tokens;
        waves.push_back(std::move(w));
    }
    return waves;
}

// Resolve expert bank layout (stride + aux_stride) for one projection tensor; false when unsupported.
// Uses WeightFormat capabilities directly so any plain-basis quantized format with grouped expert kernels
// (K-quants, IQ1..IQ4, Q8_0, MXFP4, NVFP4G, X3) banks without hardcoded type lists.
inline bool expert_proj_layout(const GgufTensor & t, const WeightFormat *& wf, size_t & stride, size_t & aux_stride) {
    wf = nullptr;
    stride = 0;
    aux_stride = 0;
    wf = expert_weight_format(t.type);
    const uint64_t n_exp = gguf_expert_count(t);
    if (!wf || wf->basis() != Basis::Plain || !n_exp) return false;
    const WeightFormat * rf = wf->runtime_expert_format();
    if (!rf || !rf->has_expert_matvec()) return false;
    if (t.ne[0] == 0 || t.ne[1] == 0 ||
        t.ne[0] > uint64_t(std::numeric_limits<int>::max()) ||
        t.ne[1] > uint64_t(std::numeric_limits<int>::max())) return false;
    const int cols = int(t.ne[0]), rows = int(t.ne[1]);
    const uint64_t slice_b = t.slot_bytes ? t.slot_bytes : (t.bytes % n_exp) == 0 ? t.bytes / n_exp : 0;
    if (slice_b && wf->expert_slot_layout(t.type, rows, cols, size_t(slice_b), stride))
        return stride != 0;
    if (!wf->has_load_into()) return false;
    const int kid = rf->expert_kernel_id();
    if (kid >= 0) {
        const int align = (kid == 14 || kid == 15 || kid == 16 || kid == 18) ? 128 : 256;
        if ((cols % align) != 0) return false;
    }
    const size_t row = wf->row_bytes(cols);
    if (!row) return false;
    stride = row * size_t(rows);
    aux_stride = wf->aux_row_bytes(cols) * size_t(rows);
    return stride != 0;
}

}  // namespace tqllm
