#pragma once
// DFlash2 speculative drafter for Muse-Glimmer-1.5-30B on Metal/MLX.
// Supports arbitrary block size (block == 8 or block == 16) and reuses src/spec/dflash_mlx.{hpp,cpp}.
// Applies the mac-beat-splash-35 optimizations: BF16 backbone, Q8_0 g64 selector, contiguous scratch-ring KV.
#include <mlx/mlx.h>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tqllm::mlx_backend {

class MuseGlimmer15;

class Muse15DFlash2 {
public:
    Muse15DFlash2(const std::string& folder, MuseGlimmer15& target);
    ~Muse15DFlash2();

    static bool is_drafter_folder(const std::string& path);

    const std::vector<int>& feature_layers() const;
    int block_size() const;
    int window() const;
    uint32_t mask_token_id() const;

    void reset();
    void inject(const mlx::core::array& features, int position);
    void skip(int count, int position);
    mlx::core::array draft(uint32_t anchor, int position, int count);
    void warm_up();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tqllm::mlx_backend
