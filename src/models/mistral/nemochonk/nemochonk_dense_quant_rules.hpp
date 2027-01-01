#pragma once
// Pure CUDA-free load-time dense quantization rules and multi-GPU split capability resolution for NemoChonk.
#include "nemochonk_config.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

enum class NemoChonkDenseQuant : uint8_t { Off = 0, Q8_0 = 1, Fp8 = 2, NvFp4 = 3 };

inline NemoChonkDenseQuant nemochonk_resolve_dense_quant(const std::string & mode, bool mxfp8_native,
                                                         bool nvfp4_native = false,
                                                         bool vram_constrained = false,
                                                         bool can_requant = true) noexcept {
    if (mode == "q8_0") return NemoChonkDenseQuant::Q8_0;
    if (mode == "fp8") return NemoChonkDenseQuant::Fp8;
    if (mode == "nvfp4") return NemoChonkDenseQuant::NvFp4;
    if (mode == "auto") {
        if (!can_requant) return NemoChonkDenseQuant::Off;
        if (nvfp4_native && vram_constrained) return NemoChonkDenseQuant::NvFp4;
        return mxfp8_native ? NemoChonkDenseQuant::Fp8 : NemoChonkDenseQuant::Q8_0;
    }
    return NemoChonkDenseQuant::Off;
}

inline bool nemochonk_dense_quant_supported(NemoChonkDenseQuant dq, bool has_q8e, bool has_fp8,
                                            bool has_nvfp4) noexcept {
    switch (dq) {
        case NemoChonkDenseQuant::Off:   return true;
        case NemoChonkDenseQuant::Q8_0:  return has_q8e;
        case NemoChonkDenseQuant::Fp8:   return has_fp8;
        case NemoChonkDenseQuant::NvFp4: return has_nvfp4;
    }
    return false;
}

// What one rank of a layer split brings to the choice: memory left for weights, and the formats its GPU has kernels for.
struct NemoChonkRankMemory {
    uint64_t room = 0;
    uint32_t mxfp8_native = 0, nvfp4_native = 0;
    uint32_t can_requant = 1;
    uint16_t has_mma = 1;
    uint8_t can_fp8 = 1;
    uint8_t can_nvfp4 = 1;
};

// The `mma` of a split's shared plan: one card without the tensor-core kernels stores its 64-column IQ4_NL rows at twice the size
// and lacks fused native dense GEMMs, so the plan counts the larger size and scratch unless every card has them.
inline bool nemochonk_split_mma(const std::vector<NemoChonkRankMemory> & ranks) noexcept {
    return !ranks.empty() && std::all_of(ranks.begin(), ranks.end(),
                                         [](const auto & r) { return r.has_mma != 0; });
}

inline bool nemochonk_split_dense_quant_supported(NemoChonkDenseQuant dq,
                                                  const std::vector<NemoChonkRankMemory> & ranks) noexcept {
    if (dq == NemoChonkDenseQuant::Off) return true;
    if (ranks.empty()) return false;
    return std::all_of(ranks.begin(), ranks.end(), [&](const auto & r) {
        return nemochonk_dense_quant_supported(dq, r.can_requant != 0, r.can_fp8 != 0, r.can_nvfp4 != 0);
    });
}

// One format for all ranks of a split, from the same facts on every rank: "auto" on each GPU's own free memory could
// give the layers of one model two formats. A format is native only when every GPU has it. `need`: the weights unquantized.
inline NemoChonkDenseQuant nemochonk_resolve_split_dense_quant(const std::string & mode,
                                                               const std::vector<NemoChonkRankMemory> & ranks,
                                                               uint64_t need) noexcept {
    uint64_t room = 0;
    bool mxfp8 = !ranks.empty(), nvfp4 = !ranks.empty(), can_requant = !ranks.empty();
    for (const auto & r : ranks) {
        room += r.room;
        mxfp8 = mxfp8 && r.mxfp8_native && r.can_fp8;
        nvfp4 = nvfp4 && r.nvfp4_native && r.can_nvfp4;
        can_requant = can_requant && r.can_requant;
    }
    return nemochonk_resolve_dense_quant(mode, mxfp8, nvfp4, room < need, can_requant);
}

inline bool nemochonk_role_is_dense_quant_sensitive(NemoChonkRole role) noexcept {
    return role == NemoChonkRole::FfnGateInp || role == NemoChonkRole::SsmAlpha ||
           role == NemoChonkRole::SsmBeta || role == NemoChonkRole::IdxAttnK ||
           role == NemoChonkRole::IdxProj;
}

inline bool nemochonk_name_is_dense_quant_sensitive(const std::string & name) noexcept {
    return name.find("gate_inp") != std::string::npos || name.find(".gate.weight") != std::string::npos ||
           name.find("ssm_alpha") != std::string::npos || name.find("w_decay") != std::string::npos ||
           name.find("ssm_beta") != std::string::npos || name.find("w_beta") != std::string::npos ||
           name.find("indexer.attn_k") != std::string::npos || name.find("indexer.wk") != std::string::npos ||
           name.find("indexer.proj") != std::string::npos || name.find("indexer.weights_proj") != std::string::npos;
}

inline bool nemochonk_should_quantize_dense_mat(uint32_t src_type, int rows, int cols,
                                                NemoChonkDenseQuant mode, bool is_sensitive = false) noexcept {
    if (mode == NemoChonkDenseQuant::Off || is_sensitive) return false;
    if (src_type != GGML_BF16 && src_type != GGML_F16) return false;
    if (mode == NemoChonkDenseQuant::NvFp4) return rows >= 64 && (rows % 16) == 0 && cols >= 64 && (cols % 64) == 0;
    const int align = (mode == NemoChonkDenseQuant::Q8_0) ? 64 : 32;
    return rows >= 64 && cols >= align && (cols % align) == 0;
}

inline bool nemochonk_dense_has_fused_gemm(uint32_t eff_type, uint64_t cols, bool mma) noexcept {
    return mma && (cols % 64u) == 0u &&
           (eff_type == GGML_Q8_0 || eff_type == GGML_IQ4_NL || eff_type == GGML_Q6_K ||
            eff_type == GGML_NVFP4G || eff_type == 1018u);
}

inline uint64_t nemochonk_dense_quant_bytes(int rows, int cols, NemoChonkDenseQuant mode) noexcept {
    if (rows <= 0 || cols <= 0) return 0u;
    if (mode == NemoChonkDenseQuant::Q8_0) return uint64_t(rows) * uint64_t(cols / 32) * 34u;
    if (mode == NemoChonkDenseQuant::Fp8) return uint64_t(rows) * uint64_t(cols + cols / 32);
    if (mode == NemoChonkDenseQuant::NvFp4) return uint64_t(rows) * (uint64_t(cols / 2) + uint64_t(cols / 16) + 4u);
    return uint64_t(rows) * uint64_t(cols) * 2u;
}

}  // namespace tqllm
