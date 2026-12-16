#pragma once
// Exact whole-vocabulary GPU Gumbel-max sampling (token_sampling.hpp: sample_reference when full_vocab_draw).
// Computes double(penalized_logit) + double(T) * (-log(-log(u))) directly on device logits with counter-based
// gumbel_bits(key, row), eliminating multi-MB D2H logit transfers and single-threaded CPU sampling loops.
#include "token_sampling.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace tqllm {

class GumbelGpuSampler {
public:
    static constexpr int kMaxRows = 16;
    static constexpr int kBlocksPerRow = 32;
    static constexpr int kMaxPenalties = 80;

    GumbelGpuSampler() = default;
    ~GumbelGpuSampler() noexcept;
    GumbelGpuSampler(const GumbelGpuSampler &) = delete;
    GumbelGpuSampler & operator=(const GumbelGpuSampler &) = delete;

    // Sample `rows` rows from `logits [rows][vocab]` directly into `out_dev [rows]` on `stream`.
    // Requires `s.temperature > 0` and `full_vocab_draw(s, vocab)`.
    // `positions[r]` is the 1-based output position for row `r` (Gumbel key = gumbel_key(s.seed, positions[r])).
    // When `s.penalized()` and `verify_ids != nullptr`, row `r > 0` sees `recent + verify_ids[1..r]` matching verify().
    // Writes `-1` into `out_dev[r]` if row `r` has no finite logit (matching mask_nonfinite_logits() == false).
    void sample_rows(const float * logits_dev, int vocab, int rows, const SamplingParams & s,
                     const uint32_t * positions, const std::vector<uint32_t> & recent,
                     const uint32_t * verify_ids, int * out_dev, cudaStream_t stream);

private:
    void ensure_buffers();
    void ensure_penalty_buffers();

    void * d_partials_ = nullptr;
    void * d_pen_ = nullptr;
    void * h_pen_ = nullptr;
    cudaEvent_t pen_done_ = nullptr;
    bool pen_pending_ = false;
};

}  // namespace tqllm
