#pragma once
// Internal factory declarations for vision projector backends in src/vision/.
#include "gguf.hpp"
#include "vision.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// Shared separable Pillow bicubic resampling (a = -0.5, 22-bit fixed-point weights, downscale antialiasing).
std::vector<uint8_t> vis_resize_pil_bicubic(const uint8_t * rgb, int in_w, int in_h, int out_w, int out_h);

std::unique_ptr<VisionEncoder> make_deepseek41_vision(const GgufFile & f, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_nemochonk_vision_hf(const std::string & dir, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_nemochonk_vision_gguf(const GgufFile & f, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_muse_vision_hf(const std::string & dir, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_muse_vision_gguf(const GgufFile & f, cudaStream_t stream);

}  // namespace tqllm
