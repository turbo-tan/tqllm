#pragma once
// Muse-Glimmer-1.5-30B Metal/MLX engine (HF BF16 folder with on-the-fly affine Q4 g64 M5 NAX packing).
#include <mlx/mlx.h>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tqllm::mlx_backend {

struct Muse15Config {
    int n_layer = 52;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int max_ctx = 131072;
    int sliding_window = 2048;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta_swa = 500000.0f;
    float rope_theta_global = 0.0f;
    std::vector<bool> is_swa;  // true for sliding_attention (RoPE), false for full_attention (NoPE)
};

class MuseGlimmer15 {
public:
    MuseGlimmer15(const std::string& folder, int context, bool exact = false, int dense_bits = 4);
    ~MuseGlimmer15();

    static bool is_muse15_folder(const std::string& path);

    const Muse15Config& config() const;
    int layer_count() const;
    int hidden_size() const;
    int vocabulary() const;
    int context() const;
    int position() const;

    void reset();
    void truncate_kv(int new_len);

    // Runs `tokens` starting at current KV position `position()`, advancing KV by tokens.size().
    // Returns {logits [n_logits, vocab] FP32, optional concatenated hidden captures [n, K * H] BF16}.
    // When `all_logits == false`, only the last row's logits [1, vocab] are computed (fast prefill).
    // `capture_layers` holds 0-based layer indices whose *input* residual x (== output of layer-1) is captured.
    std::pair<mlx::core::array, std::optional<mlx::core::array>>
    forward(const std::vector<uint32_t>& tokens,
            bool all_logits = false,
            const std::vector<int>& capture_layers = {});

    // Embedding and LM head helpers shared with Muse15DFlash2.
    mlx::core::array embed_tokens(const uint32_t* ids, int n) const;
    mlx::core::array embed_device(const mlx::core::array& ids) const;
    mlx::core::array lm_head_matmul(const mlx::core::array& hidden) const;

    void warm_up();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tqllm::mlx_backend
