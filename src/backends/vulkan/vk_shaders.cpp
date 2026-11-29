#include "vk_shaders.hpp"
#include "vk_shader_headers.inc"

namespace tqllm::vk {
namespace {
const ShaderInfo kShaders[] = {
#include "vk_shader_table.inc"
};
}
const ShaderInfo * find_shader(const std::string & name) {
    for (const auto & s : kShaders) if (name == s.name) return &s;
    return nullptr;
}
}  // namespace tqllm::vk
