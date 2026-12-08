#pragma once
// Host-side looped execution configuration, adapter loader, think-gating tracker, and exact FP32 CPU reference math
// for Looped Qwen4 / Flash-Next (qwen4exp). Used both by the CUDA engine and by CPU unit tests.
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm::flashnext {

struct LoopConfig {
    std::string mode = "gated_workspace";  // "gated_workspace" | "anchor_reset" | "residual_refine"
    int core_start = 12;
    int core_end = 28;
    int num_passes = 1;
    int max_passes = 8;
    int t_max = 3;
    int hc_count = 4;
    int hidden_size = 2048;
    int entry_rank = 128;
    int mixer_rank = 128;
    int lora_rank = 16;
    float lora_alpha = 32.0f;
    int coda_lora_layers = 8;
    bool per_pass_conditioning = true;
    bool delta_rms_match = true;
    float loop_cd_omega = 0.0f;
    std::string loop_cd_ref = "first";      // "first" | "prev"
    bool loop_cd_rms_match = true;
    bool loop_cd_per_stream = true;         // true: "per_stream", false: "whole"
    bool loop_cd_thinking = true;
    float eps = 1e-6f;

    int width() const { return hc_count * hidden_size; }
    int core_layers() const { return core_end - core_start; }
    int max_trained_slot() const { return t_max >= 2 ? (t_max - 2) : -1; }
    bool active() const { return num_passes >= 2; }
};

struct WorkspaceEntryHost {
    bool present = false;
    int hc_count = 4, hidden_size = 2048, rank = 128, max_extra_passes = 0;
    bool has_pass_gates = false;
    std::vector<float> norm_s_w, norm_a_w;
    std::vector<float> entry_a;       // [rank, 2 * width] row-major
    std::vector<float> entry_b;       // [width, rank] row-major
    std::vector<float> g_state_base;  // [width]
    std::vector<float> g_mix_base;    // [width]
    std::vector<float> g_state_pass;  // [max_extra_passes, width]
    std::vector<float> g_state_rem;   // [max_extra_passes, width]
    std::vector<float> g_mix_pass;    // [max_extra_passes, width]
    std::vector<float> g_mix_rem;     // [max_extra_passes, width]
};

struct CrossPassMixerHost {
    bool present = false;
    bool identity = true;
    int hc_count = 4, hidden_size = 2048, rank = 128, max_extra_passes = 0;
    bool has_pass_gates = false;
    std::vector<float> norm_w;        // [width]
    std::vector<float> mix_a;         // [rank, width] row-major
    std::vector<float> mix_b;         // [width, rank] row-major
    std::vector<float> gamma;         // [width]
    std::vector<float> delta_kappa;   // [width]
    std::vector<float> gamma_pass;    // [max_extra_passes, width]
    std::vector<float> gamma_rem;     // [max_extra_passes, width]
    std::vector<float> dkappa_pass;   // [max_extra_passes, width]
    std::vector<float> dkappa_rem;    // [max_extra_passes, width]
};

struct LoraPairHost {
    int layer = -1;            // physical layer index [0, total_layers)
    std::string proj;          // canonical projection tensor suffix (e.g. "attn_qkv.weight")
    int rank = 0, in_dim = 0, out_dim = 0, max_extra_passes = 0;
    float scale = 1.0f;
    bool has_pass_gates = false;
    bool is_coda = false;
    std::vector<float> lora_a; // [rank, in_dim]
    std::vector<float> lora_b; // [out_dim, rank]
    std::vector<float> pass_delta; // [max_extra_passes, rank]
    std::vector<float> rem_delta;  // [max_extra_passes, rank]
};

struct LoopAdapterHost {
    LoopConfig cfg;
    WorkspaceEntryHost entry;
    std::vector<CrossPassMixerHost> mixers;  // [cfg.core_layers()]
    std::vector<LoraPairHost> loras;         // nonzero LoRA pairs only
    std::vector<std::vector<float>> residual_gates;

    bool active() const { return cfg.active(); }
    int num_passes() const { return cfg.num_passes; }

    int state_slots(int total_layers) const {
        return active() ? total_layers + (cfg.num_passes - 1) * cfg.core_layers() : total_layers;
    }

    int state_slot(int layer, int pass, int total_layers) const {
        if (!active() || pass <= 0 || layer < cfg.core_start || layer >= cfg.core_end) return layer;
        return total_layers + (pass - 1) * cfg.core_layers() + (layer - cfg.core_start);
    }

    int phys_layer(int slot, int total_layers) const {
        if (!active() || slot < total_layers) return slot;
        return cfg.core_start + (slot - total_layers) % cfg.core_layers();
    }
};

// Loads loop adapter JSON + safetensors, validates geometry against the model, and filters zero LoRAs.
LoopAdapterHost load_loop_adapter_host(const std::string & path, int model_layers, int hidden, int hc,
                                       const std::vector<int> & ple_layers, int pass_override = 0,
                                       float cd_omega_override = -1.0f);

// Tracks per-token <think>...</think> state over committed + current tokens (include_end_token = false).
struct ThinkTracker {
    int start_id = -1;
    int end_id = -1;
    std::vector<uint8_t> stack_state;  // active thinking state *after* position i (size = committed len)

    void configure(int think_start_id, int think_end_id) {
        start_id = think_start_id;
        end_id = think_end_id;
        reset();
    }
    void reset() { stack_state.clear(); }
    void rollback(size_t len) {
        if (len < stack_state.size()) stack_state.resize(len);
    }
    // Computes per-token thinking mask [n] for `tokens` following committed state, without mutating committed state
    // unless `commit` is true. When start_id < 0 or end_id < 0, returns all 1s if fallback_true else 0s.
    void eval(const int * tokens, int n, uint8_t * out_mask, bool commit = false, bool fallback_true = true);
    void eval_tree(const int * tokens, const int * parents, int n, uint8_t * out_mask, bool fallback_true = true) const;
};

// Exact FP32 CPU reference functions (matching looped_qwen38_flash.py).
void grouped_rms_norm_cpu(const float * x, const float * weight, float * out, int n, int hc, int d, float eps);
void rms_per_stream_cpu(const float * x, float * out_rms, int n, int hc, int d, float eps);
void rms_match_per_stream_cpu(const float * src, const float * ref, float * out, int n, int hc, int d, float eps);
void rms_match_whole_cpu(const float * src, const float * ref, float * out, int n, int w, float eps);

void workspace_entry_cpu(const LoopConfig & cfg, const WorkspaceEntryHost & we,
                         const float * anchor, const float * s_prev, float * out,
                         int n, int p_idx, int rem_idx);

void cross_pass_mixer_cpu(const LoopConfig & cfg, const CrossPassMixerHost & mx,
                          const float * x, const float * m_prev, float * out,
                          int n, int p_idx, int rem_idx);

void loop_cd_hidden_cpu(const LoopConfig & cfg, const float * m_final, const float * m_ref,
                        const uint8_t * think_mask, float * out, int n);

void lora_delta_cpu(const LoraPairHost & lr, const float * x, float * y_accum,
                    int n, int p_idx, int rem_idx, int max_slot);

}  // namespace tqllm::flashnext
