// The engines a Metal (MLX) build serves, in match order (first match wins).
#include "../../engine/registry.hpp"
#include "engine_mlx.hpp"
#include "engine_inkling2_mlx.hpp"
#include "engine_muse15_mlx.hpp"
#include "engine_qwen4_mlx.hpp"
#include "hf_folder.hpp"
#include "gguf.hpp"

namespace tqllm {
void register_builtin_engines() {
    register_engine({"inkling2-mlx", [](const std::filesystem::path& p) {
                         return hf_folder_arch(p.string())=="inkling2-loop";
                     }, &make_mlx_inkling2_engine});
    register_engine({"muse15-mlx", [](const std::filesystem::path& p) {
                         return hf_folder_arch(p.string())=="muse-glimmer";
                     }, &make_mlx_muse15_engine, /*exact_path*/ false});
    register_engine({"qwen4-mlx", [](const std::filesystem::path& p) {
                         return hf_folder_arch(p.string())=="qwen4exp" ||
                                (p.extension()==".gguf" && gguf_architecture(p.string())=="qwen4exp");
                     }, &make_mlx_qwen4_engine, /*exact_path*/ true, /*shared_context*/ false, /*native_qsa*/ true});
    register_engine({"qwen3-mlx", [](const std::filesystem::path& p) {
                         return p.extension() == ".gguf" && gguf_architecture(p.string()) == "qwen3";
                     }, &make_mlx_qwen35_engine, false});
    register_engine({"qwen35-mlx", [](const std::filesystem::path & p) { return p.extension() == ".gguf"; }, &make_mlx_qwen35_engine});
}
}  // namespace tqllm
