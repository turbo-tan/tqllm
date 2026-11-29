#pragma once
// Routed experts on the CPU for a GPU engine that keeps only the dense part on the card (experts in RAM): one token's
// selected experts, out = sum_i w_i * down_i(silu(gate_i x) * up_i x), with the K-quant int8 kernels of cpu_kquant.hpp
// on a pool of spinning, core-pinned threads (two barriers per layer: gate / up rows, then down rows; 64-row chunks from
// a shared counter, so the result does not depend on which worker computes which rows).
#include "cpu_kquant.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace tqllm { namespace cpu {

// Workers spin between jobs (a decode step issues two per layer back to back) and sleep after `idle_us` without one.
// pin: worker i (the caller is worker 0) runs on logical CPU cores[i].
class SpinPool {
public:
    explicit SpinPool(int threads, const std::vector<int> & cores = {}, int idle_us = 2000);
    ~SpinPool();
    SpinPool(const SpinPool &) = delete;
    SpinPool & operator=(const SpinPool &) = delete;
    // fn(worker) on every worker, the caller included; returns when all are done
    void run(const std::function<void(int)> & fn);
    int size() const { return threads_; }
private:
    void loop(int id);
    int threads_, idle_us_;
    std::vector<std::thread> workers_;
    const std::function<void(int)> * fn_ = nullptr;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> pending_{0};
    std::atomic<bool> stop_{false};
};

// One layer's routed experts as stored in the GGUF: expert e's gate rows at gate + e * gate_bytes, etc.
struct ExpertBank {
    int hidden = 0, ff = 0;
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    const uint8_t * gate = nullptr, * up = nullptr, * down = nullptr;
    int64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;  // one expert
};
bool expert_bank_supported(const ExpertBank & b);

struct MoeScratch {
    Xq xq;
    std::vector<Xq> hq;
    std::vector<float> gu;  // [k][2][ff]
    std::vector<float> y;   // [k][hidden]
};
// The stages, so that a GPU can compute some experts' matrix rows with the same integer arithmetic (vulkan kq_rows.comp)
// and the activation, quantisation and combination stay on the host: placement then never changes a result. This file
// is built with -ffp-contract=off: every float operation rounds once, in the order written.
constexpr int kExpertChunk = 64;
// gu[i] = [gate rows; up rows] of expert ids[i] on xq ([k][2 ff])
void expert_gate_up(const ExpertBank & bank, const Xq & xq, const int * ids, int k, float * gu, SpinPool & pool);
// hq = int8 quantisation of silu(gate) * up
void expert_activation(const float * gu, int ff, Xq & hq);
// y[i] = down rows of expert ids[i] on hq[i] ([k][hidden])
void expert_down(const ExpertBank & bank, const Xq * hq, const int * ids, int k, float * y, SpinPool & pool);
// Prompt chunks: pair p = t * k + i is token t's i-th selected expert ids[p]. The batched stages group the pairs by
// expert so that each expert's rows are read from memory once per chunk, and give every pair exactly what the one-token
// stage gives it (the same kq_matvec per row): gu [pairs][2 ff], hq [pairs], y [pairs][hidden]; xq / out per token.
// A pair whose id is negative is skipped by gate_up / down (its rows come from elsewhere: the card's resident experts).
void expert_gate_up_batch(const ExpertBank & bank, const Xq * xq, const int * ids, int tokens, int k, float * gu, SpinPool & pool);
void expert_activation_batch(const float * gu, int ff, int pairs, Xq * hq, SpinPool & pool);
void expert_down_batch(const ExpertBank & bank, const Xq * hq, const int * ids, int tokens, int k, float * y, SpinPool & pool);
// out[t] = expert_combine of token t's k pairs with weights w[t * k ..]
void expert_combine_batch(const float * y, const float * w, int tokens, int k, int hidden, float * out, SpinPool & pool);
// out[r] = sum over i in order of w[i] * y[i][r]
void expert_combine(const float * const * y, const float * w, int k, int hidden, float * out);
// out[hidden] = sum_i w[i] * expert ids[i](x): the stages in a row, all on the CPU
void moe_experts(const ExpertBank & bank, const float * x, const int * ids, const float * w, int k, float * out, SpinPool & pool,
                 MoeScratch & scratch);

}}  // namespace tqllm::cpu
