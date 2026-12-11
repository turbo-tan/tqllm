#include "nemotron_h_arch.hpp"
#include "nemotron_h_engine.hpp"
#include "engine.hpp"

#include <cstdio>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tqllm {

std::unique_ptr<Engine> make_nemotron_h_engine(
    const std::string & path,
    const std::string & tokenizer,
    uint32_t context,
    int slots,
    const EngineOptions & options
) {
    (void)tokenizer;
    (void)options;
    const GgufFile gguf = gguf_open(path);
    const NemotronHHparams hp = nemotron_h_parse_hparams(gguf);
    nemotron_h_validate_gguf(gguf, /*validate_shapes=*/true, /*include_mtp=*/false);

    const uint32_t eff_slots = slots > 0 ? static_cast<uint32_t>(slots) : 1u;
    const NemotronHMemoryBudget budget = nemotron_h_memory_budget_from_gguf(gguf, context, eff_slots);

    std::ostringstream oss;
    oss << "nemotron_h: validated GGUF '" << path << "' ("
        << nemotron_h_variant_name(hp.variant) << ", arch=" << hp.arch
        << ", layers=" << hp.n_layer_trunk
        << " [M=" << hp.n_mamba_layers
        << " E=" << hp.n_moe_layers
        << " A=" << hp.n_attn_layers
        << " -=" << hp.n_mlp_layers << "]";
    if (hp.has_mtp()) {
        oss << " +" << hp.n_layer_nextn << " MTP";
    }
    oss << ", mamba_state=" << (budget.mamba_state_bytes_per_slot / (1024ull * 1024ull)) << " MiB/slot"
        << ", attn_kv=" << (budget.attn_kv_bytes_per_slot / (1024ull * 1024ull)) << " MiB/slot"
        << " at ctx=" << context
        << "): Phase 2 forward engine (Mamba-2 + ReLU2 MoE + NoPE GQA) is pending GPU bring-up";
    throw std::runtime_error(oss.str());
}

}  // namespace tqllm
