#pragma once
// Pure-CPU config, schema validation, multi-layout opener (GGUF "dflash" / "deepseek41-dspark" /
// "deepseek41-dflash-draft" or EXL3 HF folder `mtp.0..2`), and VRAM footprint estimation for
// DeepSeek-V4.1 native DSpark neural drafters. No CUDA headers.
#include "ds41_config.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

struct Ds41DsparkConfig {
    int n_layer = 0;
    int vocab = 0;
    int hidden = 0;
    int ff_exp = 0;
    int n_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int q_lora_rank = 0;
    int o_groups = 0;
    int o_lora_rank = 0;
    int sliding_window = 0;

    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float rms_eps = 1e-20f;
    bool hc_single_pass = true;
    float rope_theta = 10000.0f;

    int n_experts = 0;
    int n_experts_used = 0;
    int n_expert_shared = 0;
    float expert_weights_scale = 1.5f;
    bool expert_weights_norm = true;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    int block_size = 5;
    int markov_rank = 256;
    uint32_t noise_token_id = 128799;
    std::vector<int> target_layers;
    bool sample_from_anchor = true;
    bool has_confidence_head = false;

    int max_slots() const { return sample_from_anchor ? block_size : (block_size - 1); }
};

struct Ds41DsparkSplitInfo {
    size_t vram_bytes = 0;
    size_t routed_expert_bytes = 0;
    int min_target_layer = -1;
    bool cpu_offload_supported = false;
    std::vector<uint32_t> routed_expert_types;  // unique GGML types of routed *_exps.weight tensors
};

// Normalize community DSpark GGUF layouts ("deepseek41-dspark" with mtp.*/dspark.*, and
// "deepseek41-dflash-draft" with deepseek41-dflash-draft.*/dflash.*) in place to canonical "dflash".
// No-op for already-canonical "dflash" checkpoints; unrecognized architectures are left untouched.
void ds41_normalize_dspark_gguf(GgufFile & g);

// Open a DSpark drafter from either a standalone GGUF ("dflash", "deepseek41-dspark",
// "deepseek41-dflash-draft") or an EXL3 HF folder (`mtp.0..2`).
GgufFile ds41_open_dspark(const std::string & path);

// Parse and validate DSpark metadata & tensor schema against the target DS41 config.
Ds41DsparkConfig ds41_parse_dspark_config(const GgufFile & g, const Ds41Config & target);
void ds41_validate_dspark_schema(const GgufFile & g, const Ds41DsparkConfig & cfg);

// Single source of truth for whether a DSpark checkpoint's routed experts can run on CPU (MoeCpuPool or HostTierCpuExec).
bool ds41_dspark_cpu_offload_supported(const GgufFile & g);
// True when routed experts are uniform GGML_X3 mul1 stacks eligible for exact HostTierCpuExec offload.
bool ds41_dspark_cpu_x3_supported(const GgufFile & g);

// Cheap header-only VRAM footprint estimate and lowest tapped layer for agree_split() before loading weights.
Ds41DsparkSplitInfo ds41_dspark_split_info(const GgufFile & g);
Ds41DsparkSplitInfo ds41_dspark_split_info(const std::string & path);

}  // namespace tqllm
