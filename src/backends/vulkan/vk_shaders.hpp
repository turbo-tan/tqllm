#pragma once
// The compute shaders compiled into this build (cmake/vulkan.cmake compiles shaders/*.comp to SPIR-V at build time).
#include <cstddef>
#include <cstdint>
#include <string>

namespace tqllm::vk {
struct ShaderInfo {
    const char * name;
    const uint32_t * code;
    size_t words;
    int buffers;          // storage buffers, bindings 0 .. buffers-1
    uint32_t push_bytes;  // push constant block size
};
const ShaderInfo * find_shader(const std::string & name);
}  // namespace tqllm::vk
