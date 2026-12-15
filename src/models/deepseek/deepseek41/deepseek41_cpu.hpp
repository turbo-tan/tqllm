#pragma once
// Exact FP32 CPU reference implementation of DeepSeek-V4.1-Flash-1214 (matching official model.py / engram.py / kernel.py).
#include "deepseek41_arch.hpp"
#include "gguf_mapped.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

struct DeepSeek41StageSum {
    std::string tag;
    double sum = 0.0;
};

class DeepSeek41Cpu {
public:
    explicit DeepSeek41Cpu(const std::string & path);
    ~DeepSeek41Cpu();

    DeepSeek41Cpu(const DeepSeek41Cpu &) = delete;
    DeepSeek41Cpu & operator=(const DeepSeek41Cpu &) = delete;

    const DeepSeek41Config & config() const { return cfg_; }
    uint32_t position() const { return static_cast<uint32_t>(history_.size()); }
    void reset();

    // Advances state by one token and computes FP32 logits `[vocab_size]` (or hidden state only when `compute_logits` is false).
    std::vector<float> step(uint32_t token_id, bool compute_logits = true,
                            std::function<void(const std::string &, const float *, size_t)> trace = nullptr);

    uint32_t greedy_next(uint32_t token_id,
                         std::function<void(const std::string &, const float *, size_t)> trace = nullptr);

private:
    struct Impl;
    DeepSeek41Config cfg_;
    std::vector<std::unique_ptr<MappedGguf>> maps_;
    std::map<std::string, const MappedGguf *> map_of_;
    std::vector<uint32_t> history_;
    std::unique_ptr<Impl> impl_;
};

// Pure math helpers exposed for targeted kernel and unit verification.
void deepseek41_precompute_yarn_freqs(uint32_t rope_dim, uint32_t seq_len, uint32_t orig_seq_len, float theta,
                                      float factor, float beta_fast, float beta_slow, std::vector<float> & cos_out,
                                      std::vector<float> & sin_out);
void deepseek41_apply_interleaved_rope(float * vec, uint32_t full_dim, uint32_t rope_dim, const float * cos_row,
                                       const float * sin_row, bool inverse = false);
void deepseek41_hc_sinkhorn(const float * mixes, const float * scale, const float * base, uint32_t hc, uint32_t iters,
                            float eps, float * pre_out, float * post_out, float * comb_out);
void deepseek41_route_sqrtsoftplus(const float * logits, const float * bias, uint32_t n_exp, uint32_t k, bool norm,
                                   float scale, int32_t * ids_out, float * weights_out);

}  // namespace tqllm
