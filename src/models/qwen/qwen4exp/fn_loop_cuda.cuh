#pragma once
// CUDA runtime state and kernels for Looped Qwen4 / Flash-Next (workspace_entry, cross_pass_mixer, LoopCD-Hidden, LoRA).
#include "fn_loop.hpp"
#include "fn_runtime.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <memory>
#include <vector>

namespace tqllm::flashnext {

struct WorkspaceEntryDev {
    bool present = false;
    int hc = 4, d = 2048, rank = 128;
    std::unique_ptr<Device<float>> norm_s_w, norm_a_w, entry_a, entry_b;
    // Pre-evaluated gates per extra pass index [0, num_passes - 1): gs_eff = tanh(g_state), gm_eff = tanh(g_mix) or g_mix
    std::vector<std::unique_ptr<Device<float>>> gs_eff, gm_eff;
};

struct CrossPassMixerDev {
    bool present = false, identity = true;
    int hc = 4, d = 2048, rank = 128;
    std::unique_ptr<Device<float>> norm_w, mix_a, mix_b;
    std::vector<std::unique_ptr<Device<float>>> dk_eff, g_eff;
};

struct LoraPairDev {
    int layer = -1;
    std::string proj;
    int rank = 0, in_dim = 0, out_dim = 0;
    float scale = 1.0f;
    bool is_coda = false;
    std::unique_ptr<Device<float>> lora_a, lora_b;
    std::vector<std::unique_ptr<Device<float>>> gates;  // [pass_slot][rank]
};

struct LoopScratch {
    int cap_n = 0;
    std::unique_ptr<Device<float>> ns, na, rms_a, h_low, delta;
    std::unique_ptr<Device<float>> anchor, mfirst, mprev;
    std::unique_ptr<Device<uint8_t>> think_mask;

    void ensure(int n, int width, int hc, int max_rank);
};

class LoopAdapter {
public:
    LoopConfig cfg;
    LoopAdapterHost host;
    WorkspaceEntryDev entry;
    std::vector<CrossPassMixerDev> mixers;
    std::vector<LoraPairDev> loras;

    bool active() const { return cfg.active(); }
    int num_passes() const { return cfg.num_passes; }
    int state_slots(int total_layers) const { return host.state_slots(total_layers); }
    int state_slot(int layer, int pass, int total_layers) const { return host.state_slot(layer, pass, total_layers); }
    int phys_layer(int slot, int total_layers) const { return host.phys_layer(slot, total_layers); }
    int max_rank() const;

    static std::shared_ptr<LoopAdapter> load(const std::string & path, int model_layers, int hidden, int hc,
                                             const std::vector<int> & ple_layers, int pass_override = 0,
                                             float cd_omega_override = -1.0f);

    void run_workspace_entry(cublasHandle_t blas, const float * anchor, const float * s_prev, float * out,
                             int n, int pass, LoopScratch & sc, cudaStream_t stream) const;

    void run_cross_pass_mixer(cublasHandle_t blas, int core_step, const float * x, const float * m_prev, float * out,
                              int n, int pass, LoopScratch & sc, cudaStream_t stream) const;

    void run_loop_cd(const float * m_final, const float * m_ref, const uint8_t * d_think_mask, float * out,
                     int n, int run_passes, cudaStream_t stream) const;

    bool has_loras(int layer, int pass) const;
    void apply_loras(cublasHandle_t blas, int layer, int pass, const std::string & proj,
                     const float * x, float * y, int n, LoopScratch & sc, cudaStream_t stream) const;
};

}  // namespace tqllm::flashnext
