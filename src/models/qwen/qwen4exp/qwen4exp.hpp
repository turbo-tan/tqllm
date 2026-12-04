#pragma once
#include <algorithm>
#include <stdexcept>
#include "gguf.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

struct PleHashConfig {
    int ngram = 0, heads_per_ngram = 0, eos = 0, image = 0;
    std::vector<uint64_t> multipliers, offsets, vocab_sizes;
    void validate() const;
    bool operator==(const PleHashConfig &) const = default;
};

struct Qwen4ExpConfig {
    int layers = 0, hidden = 0, experts = 0, topk = 0, expert_ff = 0, shared_ff = 0;
    int hc = 0, hc_low_rank = 0, ple_kernel = 0, ple_dim = 0;
    int index_heads = 0, index_dim = 0, index_topk = 0;
    std::vector<int> ple_layers, compress_ratios;
    PleHashConfig ple;
    bool operator==(const Qwen4ExpConfig &) const = default;
};
Qwen4ExpConfig qwen4exp_config(const GgufFile &);

// llama.cpp's converter (conversion/qwen4exp.py, _SHARED_INPUT_MERGES) writes four pairs of projections that share an input
// as one matrix, output rows [first | second] (its qwen4exp.cpp views the first at row 0 and the second after it):
//   hc_attn_down_inject -> hc_attn_down (hyper_connection.low_rank rows) + hc_attn_inject (hyper_connection.count rows)
//   hc_ffn_down_inject  -> hc_ffn_down + hc_ffn_inject (same rows)
//   attn_qkv_gate       -> attn_qkv (2 * group_count * state_size + inner_size rows) + attn_gate (inner_size rows)
//   ssm_beta_alpha      -> ssm_beta (time_step_rank rows) + ssm_alpha (time_step_rank rows)
// The engine reads the separate names. The splits for the fused tensors of `tensors` (dimensions from the model's
// `metadata`): whole rows, so each part is a view of the same bytes (gguf_split_rows). Empty for a file without fused
// tensors (the Flash-Next GGUFs). Throws when a fused tensor's rows differ from the model's dimensions, or when a fused
// tensor and one of its parts are both present.
struct Qwen4ExpRowSplit { std::string fused; std::vector<std::pair<std::string, uint64_t>> parts; };
std::vector<Qwen4ExpRowSplit> qwen4exp_fused_splits(const GgufFile & metadata, const GgufFile & tensors);

// The MTP GGUF llama.cpp writes beside the model (mtp-<model>.gguf) repeats the trunk's output.weight and token_embd.weight.
// True when `name` is one of them and the copy matches the trunk's in type and shape: the trunk's tensor is used.
bool qwen4exp_mtp_repeat(const std::string & name, const GgufTensor & trunk, const GgufTensor & mtp);

// A model given as one GGUF file instead of a .tqfn manifest: every shard of a split GGUF (<prefix>-NNNNN-of-NNNNN.gguf,
// from any of them, in order) or the file itself, and the MTP GGUF beside it under llama.cpp's name, mtp-<file name>
// (mtp-<prefix>.gguf for a split model); `mtp` is empty when there is none.
struct Qwen4ExpFiles { std::vector<std::string> ggufs; std::string mtp; };
Qwen4ExpFiles qwen4exp_model_files(const std::string & gguf);

// One instance per sequence. Rejected speculative tokens are removed before the next append.
class PleTokenHistory {
    PleHashConfig config_;
    std::vector<int32_t> tokens_;
    size_t capacity_;
public:
    explicit PleTokenHistory(PleHashConfig, size_t capacity);
    size_t size() const { return tokens_.size(); }
    void reset() { tokens_.clear(); }
    void rollback(size_t accepted_size);
    const std::vector<int32_t> & tokens() const { return tokens_; }  // a kept conversation's state (export / import)
    void reserve(size_t capacity) { capacity_ = std::max(capacity_, capacity); }  // a kept sequence grown to more positions
    void assign(std::vector<int32_t> tokens) { if (tokens.size() > capacity_) throw std::invalid_argument("PLE history: more tokens than its capacity"); tokens_ = std::move(tokens); }
    std::vector<int32_t> append(int32_t token);
    std::vector<int32_t> append_image();
    std::vector<int32_t> append_batch(const std::vector<int32_t> &);
};

struct QsaSelection {
    std::vector<int32_t> positions;
    std::vector<uint8_t> valid;
};

// CPU oracle for one contiguous text sequence. Scores are for complete ratio-sized blocks.
QsaSelection qsa_select_visible(const std::vector<float> & block_scores, int cells, int query_position,
                                int ratio, int top_k);

} // namespace tqllm
