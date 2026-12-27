#pragma once
#include "weights.hpp"
#include "kv_tier.hpp"
#include <memory>
#include <map>

namespace tqllm::mlx_backend {
// Experimental dense text forward. One independent cache per instance.
class Qwen35 {
public:
    class Snapshot {
        struct State;
        std::shared_ptr<const State> state_;
        friend class Qwen35;
    };
    Snapshot checkpoint() const;
    void restore(const Snapshot& snapshot);
    // the recurrent state and KV length alone (no hidden / feature rows), evaluated: what a later request resumes a prompt
    // prefix from. The KV rows below its position stay in the buffers, so it holds until the next reset
    Snapshot checkpoint_state() const;
    // evaluate every array the state holds (caches, KV buffers, hidden / feature rows) and wait for the GPU: MLX streams
    // belong to the thread that made them, so a state another thread continues must hold no pending work (j2196)
    void settle() const;
    // QSA: a request of `rows` positions resumed at `position` attends as a cold one does (the prefix has its token keys,
    // or the request stays dense)
    bool qsa_prefix_ready(int position,int rows) const;
    class Verification {
        struct State;
        std::shared_ptr<const State> state_;
        friend class Qwen35;
    };
    mlx::core::array verify(std::span<const uint32_t> tokens, Verification& batch);
    // verify with the batch ids already on the GPU (e.g. the drafter's unevaluated output): no host readback between
    // draft and verify
    mlx::core::array verify_device(const mlx::core::array& ids, Verification& batch);
    void accept_prefix(const Verification& batch, size_t count);
    // token-tree verify (BF16 KV): ids [n <= 16], row 0 the anchor, parents[t] < t the row each token follows. Logits
    // are per row; accept_path keeps one root-to-node path (rows 0, r1, r2 ... each the previous row's child)
    mlx::core::array verify_tree_device(const mlx::core::array& ids, const std::vector<int32_t>& parents, Verification& batch);
    // the same verify for a tree built on the device (tree_device.hpp): parents int32 [n], depth int32 [n], visible bool
    // [n, n], none read back; accept_path then takes the parents the host read after the verify
    mlx::core::array verify_tree_device(const mlx::core::array& ids, const mlx::core::array& parents, const mlx::core::array& depth,
                                        const mlx::core::array& visible, Verification& batch);
    void accept_path(const Verification& batch, const std::vector<int32_t>& rows, const std::vector<int32_t>* parents = nullptr);
    mlx::core::array hidden_states() const;
    void enable_mtp();
    void draft_shortlist(const mlx::core::array& target_logits, int count);
    class DraftSnapshot {
        struct State;
        std::shared_ptr<const State> state_;
        friend class Qwen35;
    };
    DraftSnapshot draft_checkpoint() const;
    void draft_restore(const DraftSnapshot& snapshot);
    mlx::core::array draft_forward(std::span<const uint32_t> tokens,
                                  const mlx::core::array& previous_hidden, int position, bool logits=true);
    mlx::core::array draft_ids() const;
    mlx::core::array draft_hidden_states() const;
    void draft_inject(std::span<const uint32_t> tokens,
                      const mlx::core::array& previous_hidden, int position);
    void feature_layers(const std::vector<int>& layers);
    mlx::core::array feature_states() const;
    mlx::core::array embed_tokens(std::span<const uint32_t> tokens) const;
    // the same embedding of ids already on the GPU (uint32 [n]), no readback
    mlx::core::array embed_device(const mlx::core::array& ids) const;
    // forward / verify submit their graph and return without waiting (draft-ahead chains the next draft behind it)
    void defer_eval(bool enabled);
    // ms a deferred forward's submission (verify_tree_device) blocked on the GPU
    double defer_submit_ms() const;
    mlx::core::array shared_draft_head(const mlx::core::array& normalized) const;
    void enable_draft_head4();
    Qwen35(const std::string& path, int context);
    ~Qwen35();
    mlx::core::array forward(std::span<const uint32_t> tokens, bool all_logits = false);
    void reset();
    // frees the KV buffers a reset keeps for the next request's reuse (idle server: nothing held)
    void release_kv();
    // the next request's length (prompt + new tokens + a verify block): its KV cache is allocated once at that size
    void reserve_kv(int rows);
    // this request's KV format (kv_tier.hpp), chosen before its prefill from the memory budget
    void kv_format(KvTier tier);
    KvTier kv_format() const;
    // the densest-needed format for a request of `rows` positions on this device (memory in use + working set)
    KvTier choose_kv_format(int rows,int prefill_chunk,size_t other_row_bytes=0) const;
    // the format plus whether the drafter keeps its far-context caches (far_row_bytes per row), kv_tier.hpp plan_kv
    KvPlan plan_kv_format(int prompt_rows,int answer_rows,int prefill_chunk,size_t far_row_bytes) const;
    bool exact() const;
    bool has_qsa() const;
    int qsa_from() const;
    void qsa_from(int keys);  // --qsa-from: sparse attention past this many keys (-1: the file's value, 0: off)
    void set_exact(bool on);  // --exact on: BF16 KV first at every length (memory still decides)
    // memory for a new request's plan: in use now without this engine's KV buffers, the working set, the prefill transient
    KvBudget kv_budget(int prefill_chunk) const;
    int attention_layers() const;
    int kv_heads() const;
    int q_heads() const;
    int head_dim() const;
    int context() const;
    int hidden_size() const;
    int layer_count() const;
    std::string architecture() const;
    int position() const;
    int vocabulary() const;
    void profile(bool enabled);
    void profile_stages(bool enabled);
    const std::map<std::string,double>& stage_timings() const;
    std::pair<double, double> timings() const; // body, head milliseconds of the last forward
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
