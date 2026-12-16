#pragma once
// FP32 CPU reference forward for DeepSeek-V4.1 (ground truth for unit tests and Maya / GPU parity).
// Reads weights lazily from a GgufFile (per-expert slices and positioned row reads for token_embd & Engram),
// so it runs both tiny mock fixtures and the full 748B checkpoint in a few GB of RAM.
#include "ds41_config.hpp"
#include "ds41_engram.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

// Activation rounding mode for attention KV / indexer / output LoRA / embeddings:
// - Reference: DeepSeek / Maya FP8 (kv, o), FP4 (ckv, ik, iq), and BF16 embedding rounding (oracle parity with maya-ds4).
// - None:      unrounded FP32 throughout (llama.cpp style).
enum class Ds41ActQuant { Reference, None };

class Ds41CpuRef {
public:
    Ds41CpuRef(const GgufFile & g, Ds41Config cfg, Ds41ActQuant act_quant = Ds41ActQuant::Reference);
    explicit Ds41CpuRef(const GgufFile & g, Ds41ActQuant act_quant = Ds41ActQuant::Reference);

    // Reset incremental KV / indexer / token history state (position -> 0).
    void reset();

    // Incremental single-token forward: appends `token` at current position and returns [vocab] FP32 logits.
    std::vector<float> step(int32_t token);

    // Whole-sequence forward from position 0: returns [T * vocab] FP32 logits (row-major [t][v]).
    // Layer-major traversal loads each projection once per prompt; does not depend on incremental state.
    std::vector<float> forward_sequence(const std::vector<int32_t> & tokens);

private:
    std::vector<float> read_dequant_f32(const GgufTensor & t) const;
    std::vector<float> load_tensor_f32(const std::string & name) const;
    std::vector<float> load_expert_f32(const std::string & name, int expert) const;
    std::vector<float> load_embed_rows(const std::vector<int32_t> & tokens) const;

    void hc_mixes(const float * h, size_t T,
                  const std::vector<float> & fn,
                  const std::vector<float> & scale,
                  const std::vector<float> & base,
                  std::vector<float> & pre,
                  std::vector<float> & post,
                  std::vector<float> & comb) const;
    void hc_pre(const float * h, const float * mix, size_t T, float * out) const;
    void hc_post(const float * y, const float * res, const float * post, const float * comb, size_t T, float * out) const;

    // Consumes incoming `pre` -> weighted RMSNorm `x_norm`, then computes next `pre/post/comb` from unmodified `h`.
    void prep_mhc_sublayer(int layer, const char * kind, const float * h, size_t T,
                           std::vector<float> & pre, std::vector<float> & post, std::vector<float> & comb,
                           std::vector<float> & x_norm) const;
    void run_ffn_sublayer(int layer, size_t T, std::vector<float> & h, std::vector<float> & h_next,
                          std::vector<float> & pre, std::vector<float> & post, std::vector<float> & comb,
                          std::vector<float> & x_norm) const;

    void proj_q_kv(int layer, const float * x_norm, size_t T, int pos0, const std::vector<float> & freqs,
                   std::vector<float> & qr, std::vector<float> & q, std::vector<float> & kv) const;
    void finalize_compressed_kv(int layer, std::vector<float> & latent, size_t clen, int comp_pos0, int ratio,
                                const std::vector<float> & freqs, std::vector<float> & ik, std::vector<float> & ckv) const;
    void proj_indexer_q_w(int layer, const float * x_norm, const float * qr, size_t T, int pos0,
                          const std::vector<float> & freqs, std::vector<float> & iq, std::vector<float> & iw) const;
    std::vector<int> select_compressed_topk(int layer, const float * iq_t, const float * iw_t, const float * ik,
                                            size_t valid_len, std::vector<uint8_t> & cand_blk) const;
    void proj_output_lora(int layer, float * o, size_t T, std::vector<float> & attn_out) const;
    void apply_engram(int layer, const int64_t * hash_rows, size_t T, std::vector<float> & h) const;
    void apply_moe(int layer, const float * x, size_t T, std::vector<float> & y) const;
    std::vector<float> apply_final_head(const float * h, const float * pre, size_t T) const;

    struct IncLayerState {
        std::vector<float> swa_ring;     // [sliding_window * D] ring buffer (slot = pos_ % win)
        std::vector<float> ckv;          // [clen * D] on kv_source layers
        std::vector<float> ik;           // [clen * idx_d] on kv_source layers
        std::vector<float> pending_kvc;  // [D] on ratio == 2 kv_source layers (even pos)
        std::vector<float> pending_sc;   // [D] on ratio == 2 kv_source layers (even pos)
    };

    const GgufFile & g_;
    Ds41Config cfg_;
    Ds41ActQuant act_quant_ = Ds41ActQuant::Reference;
    Ds41RowReader embed_reader_;
    Ds41RowReader engram_reader_;
    std::vector<float> freqs_win_;
    std::vector<float> freqs_comp_;

    // Incremental state (ring count/slot and ratio-2 parity are derived from pos_)
    int pos_ = 0;
    bool corrupted_ = false;
    std::vector<int32_t> token_history_;  // suffix of at most (engram_ngram_size - 1) tokens
    std::vector<IncLayerState> inc_layers_;
};

}  // namespace tqllm
