#pragma once
#include "kv_tier.hpp"
#include <functional>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <mlx/mlx.h>

namespace tqllm::mlx_backend {

class Qwen4 {
public:
    class Snapshot {
        struct State;
        std::shared_ptr<const State> state_;
        friend class Qwen4;
    };
    class Verification {
        struct State;
        std::shared_ptr<const State> state_;
        friend class Qwen4;
    };

    Qwen4(const std::string& path, int context);
    ~Qwen4();

    mlx::core::array forward(std::span<const uint32_t> tokens, bool all_logits = false);
    void reset();
    void release_kv();
    void reserve_kv(int rows);
    // the tokens of the prefill chunk after the next forward(): their PLE rows are read on a host thread meanwhile
    void prefetch_next(std::span<const uint32_t> tokens);
    // start reading a draft tree's PLE rows on the host pool as soon as the plan is ready, before verify builds
    void prefetch_ple_tree(std::span<const uint32_t> tokens, std::span<const int32_t> parents);
    void kv_format(KvTier tier);
    KvTier kv_format() const;
    KvTier choose_kv_format(int rows, int prefill_chunk, size_t other_row_bytes = 0) const;
    KvPlan plan_kv_format(int prompt_rows, int answer_rows, int prefill_chunk, size_t far_row_bytes) const;
    KvBudget kv_budget(int prefill_chunk) const;

    bool exact() const;
    void set_exact(bool on);
    void qsa_from(int keys);

    Snapshot checkpoint() const;
    void restore(const Snapshot& snapshot);
    Snapshot checkpoint_state() const;
    void settle() const;
    // Turn reuse (qwen4_turn_store.hpp). turn_point: the state at this position, evaluated (another thread may restore it),
    // without the last forward's hidden rows. index_ready: every layer with a sparse index holds its keys below position.
    Snapshot turn_point() const;
    bool index_ready(int position) const;
    // A conversation's K/V rows and index outside the model. park() moves them out and leaves the model reset; unpark()
    // puts them back and makes the snapshots taken over them valid again.
    struct Parked {
        std::vector<std::vector<std::optional<mlx::core::array>>> buffers;
        std::vector<int> index_keys;
        uint64_t epoch = 0;
        KvTier tier = KvTier::Bf16;
    };
    Parked park();
    void unpark(Parked rows);

    mlx::core::array verify(std::span<const uint32_t> tokens, Verification& batch);
    mlx::core::array verify_device(const mlx::core::array& ids, Verification& batch);
    void accept_prefix(const Verification& batch, size_t count);
    mlx::core::array verify_tree_device(const mlx::core::array& ids, const std::vector<int32_t>& parents,
                                        Verification& batch, const std::vector<uint32_t>* host_ids = nullptr);
    mlx::core::array verify_tree_device(const mlx::core::array& ids, const mlx::core::array& parents,
                                        const mlx::core::array& depth, const mlx::core::array& visible,
                                        Verification& batch);
    void accept_path(const Verification& batch, const std::vector<int32_t>& rows,
                     const std::vector<int32_t>* parents = nullptr);

    mlx::core::array embed_tokens(std::span<const uint32_t> tokens) const;
    mlx::core::array embed_device(const mlx::core::array& ids) const;

    int attention_layers() const;
    int kv_heads() const;
    int q_heads() const;
    int head_dim() const;
    int context() const;
    int hidden_size() const;
    int layer_count() const;
    int position() const;
    int vocabulary() const;
    uint32_t eos_token_id() const;
    std::string architecture() const;

    bool has_mtp() const;
    void load_mtp(const std::string& path);
    void load_draft_vocab(const std::string& path);
    void load_draft_vocab_prefix(int count);
    bool has_draft_vocab() const;
    int draft_vocab_size() const;
    mlx::core::array last_hidden() const;
    mlx::core::array verify_hidden(const Verification& batch, size_t count) const;
    void set_dflash_layers(std::vector<int> layers);
    void set_dflash_capture(bool on);
    bool dflash_active() const;
    mlx::core::array dflash_features() const;
    mlx::core::array verify_features(const Verification& batch, size_t count) const;
    mlx::core::array verify_features(const Verification& batch, const std::vector<int32_t>& rows) const;
    void defer_eval(bool on);
    mlx::core::array lm_head_matmul(const mlx::core::array& x) const;
    mlx::core::array draft_lm_head_matmul(const mlx::core::array& x) const;
    const struct NaxAffine* draft_lm_head_nax() const;
    const mlx::core::array* draft_vocab_ids() const;
    // prefill_rows: the engine's chunk size, so its first long request does not pay that shape's compile and buffers
    void warm_up(int verify_rows = 8, int prefill_rows = 1024);
    void mtp_prefill(std::span<const uint32_t> tokens, const mlx::core::array& h_rows);
    uint32_t mtp_advance(std::span<const uint32_t> tokens, const mlx::core::array& h_rows);
    std::vector<uint32_t> mtp_drafts(uint32_t d1, int count);
    std::vector<uint32_t> mtp_advance_drafts(std::span<const uint32_t> tokens, const mlx::core::array& h_rows,
                                               int count, std::vector<float>* probs = nullptr);

    void profile(bool enabled);
    void profile_stages(bool enabled);
    // every forward() stage output (layer, stage name, array) goes to tap; layer == layer_count() after the trunk
    void set_stage_tap(std::function<void(int, const char*, const mlx::core::array&)> tap);
    const std::map<std::string, double>& stage_timings() const;
    std::pair<double, double> timings() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tqllm::mlx_backend
