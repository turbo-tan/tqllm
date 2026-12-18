#pragma once
// FP32 CPU reference forward for NemoChonk (Nano 95B-A7B & Flash 422B-A24B).
// Supports both canonical llama.cpp / native HF safetensors and Maya-L GGUF dialects.
// Reads embeddings, routed experts, and output head lazily so it runs both tiny unit fixtures
// and full 95B checkpoints without blowing up host RAM.
#include "nemochonk_config.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tqllm {

class NemoChonkCpuRef {
public:
    using TraceFn = std::function<void(int blk, const char * tag, const float * data, size_t count)>;

    NemoChonkCpuRef(const GgufFile & g, NemoChonkConfig cfg);
    explicit NemoChonkCpuRef(const GgufFile & g);

    const NemoChonkConfig & config() const { return cfg_; }
    int pos() const { return pos_; }

    // Optional debug trace hook called with intermediate FP32 tensors (e.g. "attn_out", "l_out").
    void set_trace(TraceFn fn) { trace_ = std::move(fn); }

    // Reset incremental GDP recurrent state, conv1d history, and DSA KV/indexer caches (pos -> 0).
    void reset();

    // Incremental single-token forward at current position; advances pos_ by 1 and returns [vocab] FP32 logits.
    std::vector<float> step(int32_t token);

    // Whole-sequence forward from position 0 (independent of incremental state): returns [T * vocab] FP32 logits.
    std::vector<float> forward_sequence(const std::vector<int32_t> & tokens);

private:
    struct GdpState {
        std::vector<float> conv;  // [channels * (conv_k - 1)]
        std::vector<float> s;     // [gdp_n_head * gdp_dk * gdp_dv]
    };
    struct AttnState {
        std::vector<float> k;   // [T * head_dim] (n_kv_head == 1)
        std::vector<float> v;   // [T * head_dim]
        std::vector<float> ik;  // [T * idx_head_dim]
    };

    std::vector<float> read_matrix_f32(int blk, NemoChonkRole role, bool reorder_hh = false, int hh_block = 0) const;
    std::vector<float> read_expert_f32(int blk, NemoChonkRole role, int expert) const;
    std::vector<float> load_embed_rows(const std::vector<int32_t> & tokens) const;
    std::vector<float> apply_output_head(const float * x_norm, size_t T) const;

    void hc_read_rmsnorm(const float * streams, size_t T, const std::vector<float> & w_read,
                         const std::vector<float> & norm_w, float * out) const;
    void hc_write_inplace(float * streams, size_t T, const float * update,
                          const std::vector<float> & mix, const std::vector<float> & w_write) const;

    void run_gdp(int blk, const float * x, size_t T, GdpState & st, float * out) const;
    void run_dsa_mqa(int blk, const float * x, size_t T, AttnState & st, float * out) const;
    void run_dense_ffn(int blk, const float * x, size_t T, float * out) const;
    void run_moe(int blk, const float * shared_in, const float * shortcut_in, size_t T, float * out) const;

    const GgufFile & g_;
    NemoChonkConfig cfg_;
    TraceFn trace_;

    // Incremental state for step()
    int pos_ = 0;
    std::vector<GdpState> inc_gdp_;
    std::vector<AttnState> inc_attn_;
};

}  // namespace tqllm
