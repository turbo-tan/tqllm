#pragma once
#include <algorithm>
#include <stdexcept>
#include "qsa_rules.hpp"  // QsaSelection, qsa_select_visible (src/formats/kv)
#include "gguf.hpp"
#include <cstddef>
#include <cstdint>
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
// llama.cpp's merged shared-input tensors (conversion/qwen4exp.py _SHARED_INPUT_MERGES: torch.cat([a, b], dim 0), a's rows
// then b's) and the split names this engine reads: blk.<l>.<merged> = rows of <a> then rows_b rows of <b>, for blocks
// 0 .. blocks - 1 (the trunk and the MTP block). rows_b: hc_*_inject = hc count, attn_gate = ssm inner size (value heads x
// value dim), ssm_alpha = value heads.
struct MergedSplit { std::string merged, a, b; uint64_t rows_b = 0; };
std::vector<MergedSplit> qwen4exp_merged_splits(int blocks, int hc, uint64_t ssm_inner, uint64_t ssm_heads);
// The other direction, for engines that read the merged matrix (Vulkan): where its rows come from in this file. Either the
// merged tensor itself (parts = {merged}) or, in a file that stores the split pair (tqLLM's own converts, e.g. the v2
// Qwen4-35B-A3B files), parts = {a, b}: a's rows then b's, concatenated byte for byte (row-major, so the stacked image is
// the merged tensor's). Both halves must have one type, the same columns and b must have rows_b rows; otherwise, or when
// neither form is in the file, throws naming both.
struct StackedSource { std::vector<std::string> parts; uint32_t type = 0; uint64_t cols = 0, rows = 0; };
StackedSource qwen4exp_stacked_source(const GgufFile &, const MergedSplit &);
// CUDA: a mixer's down + inject pair (hc_*_down_inject), the weight types whose rows it keeps as one matrix, and whether a file
// that stores the pair as two tensors gets the merged one (same type and columns, no merged tensor in the file).
bool qwen4exp_mixer_pair(const MergedSplit &);
bool qwen4exp_mixer_rows_type(uint32_t type);
bool qwen4exp_stacks_mixer(const GgufFile &, const MergedSplit &);
// Bytes of one row of a host-gathered row table (the PLE n-gram table) of `cols` weights, or 0 when the host does not
// decode that type row by row (dequantize_host): F32 / F16 / BF16 / Q8_0 (v1 files) and IQ4_NL (v2 files).
size_t qwen4exp_table_row_bytes(uint32_t type, uint64_t cols);
Qwen4ExpConfig qwen4exp_config(const GgufFile &);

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
    // the rows append_batch would return for these tokens, without appending them (read only: safe beside other readers)
    std::vector<int32_t> peek_batch(const std::vector<int32_t> &) const;
    std::vector<int32_t> append_tree(const std::vector<int32_t> & tokens, const std::vector<int> & parents);
};

} // namespace tqllm
