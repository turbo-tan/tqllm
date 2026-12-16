// The grids and sign tables the IQ shaders read (shaders/iq.glsl: one storage buffer, IQT_* word offsets), and the
// IQ GGUF types those shaders take (FMT = ggml type + 100).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm::vk {
std::vector<uint32_t> iq_tables();               // 8592 words: iq2xxs / iq2xs / iq2s / iq1s grids (2 words an entry), iq3xxs /
                                                 // iq3s grids, ksigns_iq2xs, kvalues_iq4nl (int32 bits)
bool iq_type(uint32_t ggml_type);                // IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS
uint32_t iq_block_bytes(uint32_t ggml_type);     // bytes of one 256-weight block
std::string iq_suffix(uint32_t ggml_type);       // the shader-name suffix: iq2_xxs, ...
}  // namespace tqllm::vk
