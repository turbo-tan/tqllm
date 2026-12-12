#pragma once
// Pure CPU FP32 reference forward for Muse Glimmer (one token at a time, rows dequantized on the fly).
// Mirrors llama.cpp src/models/muse-glimmer.cpp exactly: scaleless embed_norm, pre/post RMSNorms with
// post_norm_eps = 1e-8, QK-norm, interleaved/NeoX RoPE on SWA layers and NoPE on global layers,
// sigmoid attention output gate before o_proj, dense SwiGLU, logit_scale, and final tanh softcap.
#include "muse_arch.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

class MuseCpu {
public:
    explicit MuseCpu(const GgufFile & f);
    const MuseHparams & hparams() const { return hp_; }
    int position() const { return pos_; }
    void reset();
    std::vector<float> step(uint32_t token);

private:
    struct Mat {
        std::vector<char> data;
        uint32_t type = 0;
        int64_t rows = 0;
        int64_t cols = 0;
    };
    struct Layer {
        Mat q, k, v, qkv, o, attn_gate;
        Mat ffn_gate, ffn_up, ffn_down;
        std::vector<float> attn_norm, attn_post_norm;
        std::vector<float> q_norm, k_norm;
        std::vector<float> ffn_norm, ffn_post_norm;
    };

    Mat load(const std::string & name) const;
    std::vector<float> vec(const std::string & name) const;
    void matvec(const Mat & m, const float * x, float * y) const;

    const GgufFile & f_;
    MuseHparams hp_;
    bool fused_qkv_ = false;
    Mat embd_, out_;
    std::vector<float> out_norm_;
    std::vector<Layer> layers_;
    std::vector<std::vector<float>> kc_, vc_;
    std::vector<float> inv_freq_swa_;
    int pos_ = 0;
};

}  // namespace tqllm
