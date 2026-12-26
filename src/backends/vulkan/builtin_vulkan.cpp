// The engines a Vulkan build serves, in match order (first match wins). Not built for Vulkan yet (each refuses at load
// with its own message instead of "no engine"): MoE GGUFs (Flash-Next), MTP / DFlash drafting,
// TQ3 / TQ4 / GSQ / X3 / EXL3 / TQT formats, multi-slot serving, sampling, image input.
#include "../../engine/registry.hpp"
#include "engine_vulkan.hpp"
#include "gguf.hpp"

namespace tqllm {
namespace {
bool any_gguf(const std::filesystem::path & p) { return p.extension() == ".gguf"; }
std::unique_ptr<Engine> refuse(const std::string & w, const std::string &, uint32_t, int, const EngineOptions &) {
    std::string why;
    vulkan_qwen35_supported(w, &why);
    throw std::invalid_argument("not built for Vulkan: " + w + " (" + why + ")");
}
}  // namespace
void register_builtin_engines() {
    register_engine({"qwen35-vulkan", [](const std::filesystem::path & p) { return vulkan_qwen35_supported(p); },
                     &make_vulkan_qwen35_engine, /*exact_path*/ false});
    register_engine({"qwen4exp-vulkan", &vulkan_qwen4_supported, &make_vulkan_qwen4_engine, /*exact_path*/ false});
    register_engine({"inkling2-vulkan", &vulkan_inkling_supported, &make_vulkan_inkling_engine, /*exact_path*/ false});
    register_engine({"muse15-vulkan", &vulkan_muse_supported, &make_vulkan_muse_engine, /*exact_path*/ false});
    register_engine({"gguf-not-vulkan", &any_gguf, &refuse});
}
}  // namespace tqllm
