// Native pure-CPU backend registration for tqLLM (src/backends/cpu).
#include "registry.hpp"
#include "engine_qwen35_cpu.hpp"
#include "gguf.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>

namespace tqllm {
namespace {

bool any_gguf_file(const std::filesystem::path & p) {
    return p.extension() == ".gguf";
}

std::unique_ptr<Engine> refuse_cpu(const std::string & w, const std::string &, uint32_t, int, const EngineOptions &) {
    std::string why;
    cpu_qwen35_supported(w, &why);
    throw std::invalid_argument("not built for the tqLLM CPU backend: " + w + " (qwen35: " + why + ")");
}

}  // namespace

void register_builtin_engines() {
    register_engine({"qwen35-cpu",
                     [](const std::filesystem::path & p) { return cpu_qwen35_supported(p); },
                     &make_cpu_qwen35_engine, false});  // Q8_0 / K-quant GEMMs on int8 activations: no exact path yet
    register_engine({"gguf-not-cpu", &any_gguf_file, &refuse_cpu});
}

}  // namespace tqllm
