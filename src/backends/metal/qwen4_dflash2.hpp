#pragma once
#include <mlx/mlx.h>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tqllm::mlx_backend {

class Qwen4;

class Qwen4DFlash2 {
public:
    Qwen4DFlash2(const std::string& folder, Qwen4& target);
    ~Qwen4DFlash2();

    static bool is_drafter_folder(const std::string& path);

    const std::vector<int>& feature_layers() const;
    int block_size() const;
    int window() const;
    uint32_t mask_token_id() const;

    void reset();
    void inject(const mlx::core::array& features, int position);
    void skip(int count, int position);
    // the state at a prompt position (host side only): restore() continues from it; the arrays are shared, not copied
    struct Kept {
        int end = 0, filled = 0;
        std::vector<mlx::core::array> rows;
    };
    Kept keep() const;
    void restore(const Kept& kept);
    mlx::core::array draft(uint32_t anchor, int position, int count);

    void inject_device(const mlx::core::array& features, const mlx::core::array& count,
                       const mlx::core::array& position);
    void settle_device_inject(int rows);  // the oldest unsettled inject kept `rows` rows
    void settle_to_host(int position);
    mlx::core::array draft_device_at(const mlx::core::array& anchor, const mlx::core::array& position, int count);
    // {ids, parents, log chance of each row's path} of the best-first draft tree, row 0 = anchor
    std::array<mlx::core::array, 3> draft_tree_device_at(const mlx::core::array& anchor,
                                                          const mlx::core::array& position,
                                                          int nodes, int children = 3, float tau = 1.55f);
    void warm_up();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct Q4TreeWalkOut {
    mlx::core::array acc;            // scalar int32: accepted draft count (0..nodes-1)
    mlx::core::array rows;           // scalar int32: acc + 1
    mlx::core::array next_anchor;    // scalar uint32: choices[kept[acc]]
    mlx::core::array next_position;  // scalar int32: position + acc + 1
    mlx::core::array features;       // [out_rows, feat_w] bfloat16 gathered along kept (0-padded past acc)
};

// Single-encoder Metal tree-walk + BF16 feature gather for speculative verify -> DFlash2 inject.
Q4TreeWalkOut q4_tree_walk_gather(const mlx::core::array& choices,
                                  const mlx::core::array& features,
                                  const mlx::core::array& position,
                                  const std::vector<uint32_t>& ids,
                                  const std::vector<int32_t>& parents,
                                  int out_rows);

}  // namespace tqllm::mlx_backend
