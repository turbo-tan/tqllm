#pragma once
// Pure host (CUDA-free) helper to build per-layer SizedSlots tables from GGUF/HF routed expert
// tensors that store per-expert layouts (GGML_X3 mixed bpw, GGML_FITQ2_EXPS mixed codes, FNT slots).
// Shared across MoE engines (DeepSeek-V4.1, NemoChonk) so VRAM planners, MixedExpertCache,
// HostExpertTier, and HostTierCpuExec walk one single source of truth.
#include "fitq_mat.hpp"
#include "fnt_slots.hpp"
#include "gguf.hpp"
#include "sized_slots.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace tqllm {

inline uint32_t gguf_expert_layout_bytes(uint32_t type, int rows, int cols, uint8_t layout) noexcept {
    if (type == GGML_FITQ2_EXPS) return uint32_t(fitq2_layout_slot_bytes(rows, cols, layout));
    if (type == GGML_X3 || type == 0u) return uint32_t(x3_padded_slot_bytes(rows, cols, uint32_t(layout) * 8u));
    if (type == GGML_FNT_SLOTS || type == GGML_FNT_SLOTS768) return uint32_t(fnt_slot_bytes(rows, cols, layout, type == GGML_FNT_SLOTS ? 512 : 768));
    return 0u;
}

// Build a SizedSlots table for a 2-projection (projs[0] == nullptr) or 3-projection MoE layer.
// Returns nullptr when every active projection is uniform (no slice_layouts / slot_bytes).
inline std::shared_ptr<const SizedSlots> build_gguf_sized_slots(
    const std::array<const GgufTensor *, 3> & projs,
    const std::array<uint64_t, 3> & uniform_slot_bytes,
    int n_expert, int n_expert_used, int block = 0) {
    if (n_expert <= 0) return nullptr;
    bool any_mixed = false;
    bool mixed[3] = {false, false, false};
    for (int p = 0; p < 3; ++p) {
        if (!projs[size_t(p)]) continue;
        const GgufTensor & t = *projs[size_t(p)];
        if (t.slot_bytes && t.slice_layouts) {
            if (int(t.slice_layouts->size()) != n_expert)
                throw std::invalid_argument("sized slots: expert slice_layouts size differs from n_expert");
            mixed[p] = true;
            any_mixed = true;
        }
    }
    if (!any_mixed) return nullptr;
    std::vector<SizedSlots::Size> sizes;
    sizes.reserve(size_t(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        SizedSlots::Size s{0u, 0u, 0u};
        for (int p = 0; p < 3; ++p) {
            if (!projs[size_t(p)]) continue;
            if (!mixed[p]) {
                s[size_t(p)] = uint32_t(uniform_slot_bytes[size_t(p)]);
            } else {
                const GgufTensor & t = *projs[size_t(p)];
                if (t.ne.size() < 2) throw std::invalid_argument("sized slots: invalid expert tensor rank");
                const uint32_t b = gguf_expert_layout_bytes(
                    t.type, int(t.ne[1]), int(t.ne[0]), (*t.slice_layouts)[size_t(e)]);
                if (!b) throw std::invalid_argument("sized slots: unsupported padded layout in expert tensor");
                s[size_t(p)] = b;
            }
        }
        sizes.push_back(s);
    }
    return std::make_shared<const SizedSlots>(std::move(sizes), std::clamp(n_expert_used, 1, n_expert), block);
}

}  // namespace tqllm
