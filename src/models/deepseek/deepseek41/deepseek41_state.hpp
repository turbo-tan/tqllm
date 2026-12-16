#pragma once
// Internal device buffer and per-layer weight/state structs for DeepSeek41Engine.
#include "deepseek41_arch.hpp"
#include "deepseek41_kernels.cuh"
#include "dev_alloc.cuh"
#include "layer_split.hpp"
#include "token_sampling.hpp"
#include "weight_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace ds41_detail {

inline void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("deepseek41: ") + cudaGetErrorString(e));
}

struct Buf {
    void * p = nullptr;
    size_t bytes = 0;
    Buf() = default;
    explicit Buf(size_t n) : bytes(n) {
        if (bytes) ck(tqllm_cuda::dev_malloc(&p, bytes));
    }
    ~Buf() {
        if (p) tqllm_cuda::dev_free(p);
    }
    Buf(Buf && o) noexcept : p(std::exchange(o.p, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
    Buf & operator=(Buf && o) noexcept {
        if (this != &o) {
            if (p) tqllm_cuda::dev_free(p);
            p = std::exchange(o.p, nullptr);
            bytes = std::exchange(o.bytes, 0);
        }
        return *this;
    }
    Buf(const Buf &) = delete;
    Buf & operator=(const Buf &) = delete;
    template <class T>
    T * as() const {
        return static_cast<T *>(p);
    }
};

struct M {
    Mat m;
    const float * f32 = nullptr;
    const __half * f16 = nullptr;
    int rows = 0, cols = 0;
    mutable int f32_out = -1;
    explicit operator bool() const { return rows != 0; }
};

struct DsLayer {
    const float * attn_norm = nullptr, * ffn_norm = nullptr;
    const float * q_a_norm = nullptr, * kv_a_norm = nullptr, * attn_sinks = nullptr;
    M hc_fn[2];
    const float * hc_base[2] = {}, * hc_scale[2] = {};

    M q_a, q_b, kv;
    std::vector<M> wo_a;  // o_group_count slices of [o_lora_rank, o_group_in]
    M wo_b;

    // Compressor & Indexer
    M comp_kv, comp_gate;
    const float * comp_norm = nullptr;
    M idx_k, idx_q, idx_w;
    const float * idx_k_norm = nullptr;

    // Engram
    M engram_kv;
    const float * engram_gate = nullptr;

    // MoE
    M router;
    const float * probs_bias = nullptr;
    M sh_gate, sh_up, sh_down;
    Mat e_gate, e_up, e_down;
    const float * e_gate_f32 = nullptr, * e_up_f32 = nullptr, * e_down_f32 = nullptr;
    int paired = -1;

    // State buffers on device
    Buf win_kv;        // [sliding_window, key_length] F32
    Buf win_kv_bak;    // [kVerifyCap, key_length] F32 (verify rollback)
    Buf comp_kv_state; // [ratio, key_length] F32
    Buf comp_sc_state; // [ratio, key_length] F32
    Buf comp_kv_bak, comp_sc_bak;
    Buf comp_ckv_hist, comp_cgate_hist;
    Buf compress_kv;   // [max_clen, key_length] F32 (kv_source layers)
    Buf idx_k_cache;   // [max_clen, indexer_key_length] F32 (kv_source layers)
    Buf cand_mask;     // [max_clen] u8 (candidate_source_layer)
    Buf cand_mask_bak;
    Buf topk_idxs;     // [indexer_top_k] i32 (index_source layers)
    uint32_t n_comp_sel = 0;
};

inline int split_count(int cols) {
    if (cols >= 4096) return 8;
    if (cols >= 1024) return 4;
    if (cols >= 256) return 2;
    return 1;
}

inline void alloc_layer_states(std::vector<DsLayer> & L, const DeepSeek41Config & cfg, LayerRange lr,
                               uint32_t context, uint32_t verify_cap) {
    for (uint32_t l = lr.lo; l < lr.hi; ++l) {
        auto & Y = L[l];
        Y.win_kv = Buf(size_t(cfg.sliding_window) * cfg.key_length * sizeof(float));
        Y.win_kv_bak = Buf(size_t(verify_cap) * cfg.key_length * sizeof(float));
        const uint32_t r = cfg.compress_ratios[l];
        if (r > 0) {
            const uint32_t cap = context / r + 1;
            if (cfg.is_kv_source[l]) {
                if (r > 1) {
                    Y.comp_kv_state = Buf(size_t(r) * cfg.key_length * sizeof(float));
                    Y.comp_sc_state = Buf(size_t(r) * cfg.key_length * sizeof(float));
                    Y.comp_kv_bak = Buf(size_t(r) * cfg.key_length * sizeof(float));
                    Y.comp_sc_bak = Buf(size_t(r) * cfg.key_length * sizeof(float));
                    Y.comp_ckv_hist = Buf(size_t(verify_cap) * cfg.key_length * sizeof(float));
                    Y.comp_cgate_hist = Buf(size_t(verify_cap) * cfg.key_length * sizeof(float));
                }
                Y.compress_kv = Buf(size_t(cap) * cfg.key_length * sizeof(float));
                Y.idx_k_cache = Buf(size_t(cap) * cfg.indexer_key_length * sizeof(float));
            }
            if (int32_t(l) == cfg.candidate_source_layer) {
                Y.cand_mask = Buf(cap * sizeof(uint8_t));
                Y.cand_mask_bak = Buf(cap * sizeof(uint8_t));
            }
            if (cfg.is_index_source[l]) {
                Y.topk_idxs = Buf(std::min(cfg.indexer_top_k, cap) * sizeof(int32_t));
            }
        }
    }
}

inline void snapshot_verify_state(std::vector<DsLayer> & L, const DeepSeek41Config & cfg, LayerRange lr,
                                  uint32_t pos0, uint32_t n, cudaStream_t stream) {
    const uint32_t kd = cfg.key_length;
    for (uint32_t l = lr.lo; l < lr.hi; ++l) {
        auto & Y = L[l];
        tqllm_cuda::ds41_snapshot_win_kv(Y.win_kv.as<float>(), Y.win_kv_bak.as<float>(), pos0, n,
                                         cfg.sliding_window, kd, stream);
        const uint32_t r = cfg.compress_ratios[l];
        if (r > 1 && cfg.is_kv_source[l]) {
            ck(cudaMemcpyAsync(Y.comp_kv_bak.p, Y.comp_kv_state.p, Y.comp_kv_state.bytes, cudaMemcpyDeviceToDevice,
                               stream));
            ck(cudaMemcpyAsync(Y.comp_sc_bak.p, Y.comp_sc_state.p, Y.comp_sc_state.bytes, cudaMemcpyDeviceToDevice,
                               stream));
        }
        if (int32_t(l) == cfg.candidate_source_layer && Y.cand_mask.p) {
            ck(cudaMemcpyAsync(Y.cand_mask_bak.p, Y.cand_mask.p, Y.cand_mask.bytes, cudaMemcpyDeviceToDevice, stream));
        }
    }
}

inline void restore_verify_state(std::vector<DsLayer> & L, const DeepSeek41Config & cfg, LayerRange lr,
                                 const float * d_cos_yarn, const float * d_sin_yarn, uint32_t pos0, uint32_t k,
                                 uint32_t n, cudaStream_t stream) {
    const uint32_t kd = cfg.key_length;
    for (uint32_t l = lr.lo; l < lr.hi; ++l) {
        auto & Y = L[l];
        tqllm_cuda::ds41_restore_win_kv(Y.win_kv_bak.as<float>(), Y.win_kv.as<float>(), pos0, k, n,
                                        cfg.sliding_window, kd, stream);
        const uint32_t r = cfg.compress_ratios[l];
        if (r > 0 && cfg.is_kv_source[l] && r > 1) {
            ck(cudaMemcpyAsync(Y.comp_kv_state.p, Y.comp_kv_bak.p, Y.comp_kv_state.bytes, cudaMemcpyDeviceToDevice,
                               stream));
            ck(cudaMemcpyAsync(Y.comp_sc_state.p, Y.comp_sc_bak.p, Y.comp_sc_state.bytes, cudaMemcpyDeviceToDevice,
                               stream));
            tqllm_cuda::ds41_compress_store_and_pool_batch(
                Y.comp_ckv_hist.as<float>(), Y.comp_cgate_hist.as<float>(), Y.comp_norm,
                Y.comp_kv_state.as<float>(), Y.comp_sc_state.as<float>(), pos0, k, r, kd, cfg.norm_eps,
                Y.compress_kv.as<float>(), nullptr, stream);
            const uint32_t g0_emit = pos0 / r;
            const uint32_t n_emit = (pos0 + k) / r - g0_emit;
            if (n_emit > 0) {
                tqllm_cuda::ds41_rope_interleaved_last_batch(
                    Y.compress_kv.as<float>() + size_t(g0_emit) * kd, n_emit, 1, kd, cfg.rope_dim,
                    d_cos_yarn, d_sin_yarn, g0_emit * r, r, false, stream);
            }
        }
        if (int32_t(l) == cfg.candidate_source_layer && Y.cand_mask.p) {
            ck(cudaMemcpyAsync(Y.cand_mask.p, Y.cand_mask_bak.p, Y.cand_mask.bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (r > 0 && cfg.is_index_source[l]) {
            Y.n_comp_sel = std::min(cfg.indexer_top_k, (pos0 + k) / r);
        }
    }
}

inline uint32_t sample_logits_host(const void * d_logits, uint32_t vocab_size, const SamplingParams & sp,
                                   const std::vector<uint32_t> & recent, std::mt19937_64 & rng, cudaStream_t stream) {
    std::vector<float> h(vocab_size);
    ck(cudaMemcpyAsync(h.data(), d_logits, h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    ck(cudaStreamSynchronize(stream));
    if (sp.temperature <= 0.0f) {
        const size_t r0 = recent.size() > static_cast<size_t>(kPresenceLastN) ? recent.size() - kPresenceLastN : 0;
        for (size_t i = r0; i < recent.size(); ++i) {
            const uint32_t tid = recent[i];
            if (tid >= vocab_size) continue;
            if (sp.repeat != 1.0f) h[tid] = h[tid] > 0.0f ? (h[tid] / sp.repeat) : (h[tid] * sp.repeat);
            h[tid] -= sp.frequency + sp.presence;
        }
        return static_cast<uint32_t>(std::max_element(h.begin(), h.end()) - h.begin());
    }
    std::vector<uint32_t> idx(vocab_size);
    std::iota(idx.begin(), idx.end(), 0u);
    const size_t topk = std::min<size_t>(16, vocab_size);
    std::partial_sort(idx.begin(), idx.begin() + long(topk), idx.end(),
                      [&](uint32_t a, uint32_t b) { return h[a] > h[b]; });
    float l16[16]{};
    uint32_t i16[16]{};
    for (size_t i = 0; i < topk; ++i) {
        i16[i] = idx[i];
        l16[i] = h[i16[i]];
    }
    return draw(top_dist(l16, i16, sp, recent), rng);
}

}  // namespace ds41_detail
}  // namespace tqllm
