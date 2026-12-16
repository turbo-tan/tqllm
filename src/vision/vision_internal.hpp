#pragma once
// Internal factory declarations for vision projector backends in src/vision/.
#include "gguf.hpp"
#include "vision.hpp"

#include <memory>

namespace tqllm {

std::unique_ptr<VisionEncoder> make_deepseek41_vision(const GgufFile & f, cudaStream_t stream);

}  // namespace tqllm
