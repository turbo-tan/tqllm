// AMD ROCm/HIP backend engine registration (src/backends/hip).
// Engines are added one by one as their native HIP kernels and parity gates land; every unported model refuses cleanly.
#include "device_free_cuda.hpp"
#include "registry.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>

namespace tqllm {
namespace {

bool any_model_path(const std::filesystem::path & p) {
    const auto ext = p.extension();
    if (ext == ".gguf" || ext == ".tqfn") return true;
    std::error_code ec;
    return std::filesystem::is_directory(p, ec);
}

std::unique_ptr<Engine> refuse_hip(const std::string & w, const std::string &, uint32_t, int, const EngineOptions &) {
    throw std::invalid_argument("not built for the tqLLM HIP backend yet: " + w);
}

}  // namespace

void register_ds41();
void register_nemochonk();

void register_builtin_engines() {
    on_vram_ceiling() = &detail::VramStart::before_first_allocation;
    register_ds41();
    register_nemochonk();
    register_engine({"unported-hip", &any_model_path, &refuse_hip});
}

}  // namespace tqllm
