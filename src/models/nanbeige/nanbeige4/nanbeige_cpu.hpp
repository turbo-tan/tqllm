#pragma once
// CPU reference forward of Nanbeige4 for one token at a time (float, rows dequantised on the fly): the ground truth the
// GPU engine is tested against. Each pass over the layers keeps its own K/V, so a decode step equals a full recompute.
#include "nanbeige_config.hpp"

#include <cstdint>
#include <vector>

namespace tqllm {

class NanbeigeCpu {
public:
    explicit NanbeigeCpu(const GgufFile & f);
    const NanbeigeConfig & config() const { return cfg_; }
    int position() const { return pos_; }
    void reset();
    std::vector<float> step(uint32_t token);  // logits of the next token; appends the token's K/V to every pass

private:
    struct Mat { std::vector<char> data; uint32_t type = 0; int64_t rows = 0, cols = 0; };
    Mat load(const std::string & name) const;
    void matvec(const Mat & m, const float * x, float * y) const;
    std::vector<float> vec(const std::string & name) const;
    const GgufFile & f_;
    NanbeigeConfig cfg_;
    Mat embd_, out_;
    std::vector<float> out_norm_;
    struct Layer { Mat q, k, v, o, gate, up, down; std::vector<float> attn_norm, ffn_norm; };
    std::vector<Layer> layers_;
    std::vector<std::vector<float>> kc_, vc_;  // [pass * layers + layer], pos * kv_dim floats each
    std::vector<float> inv_freq_;
    int pos_ = 0;
};

}  // namespace tqllm
