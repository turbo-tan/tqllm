#include "split_launch.hpp"
#include "builtin_models.hpp"
#include "cuda_engines.hpp"
#include "device_free_cuda.hpp"
#include "fitq_file.hpp"
#include "hf_folder.hpp"
#include "nlohmann/json.hpp"

#include <fstream>
#include <sstream>

// Qwen: the 27B-class hybrid (GGUF, Hugging Face folder, converted checkpoint), Qwen3 GGUF and Qwen2.
namespace tqllm {
namespace {
std::filesystem::path model_dir(const std::filesystem::path & p) { return std::filesystem::is_directory(p) ? p : p.parent_path(); }
std::string model_type(const std::filesystem::path & dir) {
    std::ifstream in(dir / "config.json");
    if (!in) throw std::runtime_error("cannot open model config: " + (dir / "config.json").string());
    std::stringstream ss;
    ss << in.rdbuf();
    const Json root = parse_json(ss.str());
    const Json * t = root.get("model_type");
    return t ? t->str : std::string();
}
bool is_qwen35_checkpoint(const std::filesystem::path & p) {
    try { return model_type(model_dir(p)) == "qwen3_5"; } catch (const std::exception &) { return false; }
}

// --split layer: see split_ds41_rank; the layer ranges come from the file's sizes and each card's free memory
std::unique_ptr<LockstepEngine> split_qwen35_rank(const std::string & m, const std::string & t, uint32_t c, int slots,
                                                  const EngineOptions & o_in, std::shared_ptr<TpComm> comm) {
    try {
        EngineOptions o = o_in;
        const long reserve_mb = fit_slot_reserve_mb(o.slot_reserve_mb, !o.draft_model.empty() || o.native_mtp);
        const uint64_t margin = fit_margin(o.fit, o.fit_target_mb, false) + (slots > 1 ? uint64_t(slots) * (uint64_t(reserve_mb) << 20) : 0);
        std::vector<uint64_t> cost;
        uint64_t fixed = 0;
        const size_t fr = device_free_bytes();
        qwen35_split_costs(m, c, slots, o, cost, fixed);
        o.split_at = range_bounds(agree_split(*comm, cost, fixed, fr, o.split_at, {}, {}, -1));
        const size_t expert_bytes = 0;
        auto e = run_split_fit(*comm, c, margin, slots, o, [&](uint32_t ctx) { return make_qwen35_split_engine(m, t, ctx, slots, o, comm); },
                               expert_bytes, [](Engine &) {});
        return std::make_unique<LockstepEngine>(std::move(e), std::make_shared<TpChannel>(comm), comm->rank());
    } catch (...) {
        comm->shutdown();
        throw;
    }
}
}  // namespace

void register_qwen35() {
    register_engine({"qwen3-gguf", [](const std::filesystem::path& p) {
                         return p.extension() == ".gguf" && gguf_architecture(p.string()) == "qwen3";
                     }, [](const std::string& m, const std::string& t, uint32_t c, int slots, const EngineOptions& o) {
                         return make_qwen35_engine(m, t, c, slots, o);
                     }, false});  // exactness gate pending for the 128-wide Qwen3 target
    // llama.cpp-tq3 GGUF, or a Qwen3.8-27B folder hf_arch.cpp maps (exl3 / BF16 as published), before the old checkpoint path
    register_engine({"qwen35-gguf", [](const std::filesystem::path & p) { return p.extension() == ".gguf" || hf_folder_arch(p.string()) == "qwen35"; },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) -> std::unique_ptr<Engine> {
                         if (o.split_layers) return split_qwen35_rank(m, t, c, slots, o, split_comm(o, ""));
                         return load_fitted(m, t, c, slots, o);
                     }});
    register_engine({"qwen35-checkpoint", is_qwen35_checkpoint,
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions & o) {
                         if (slots != 1) throw std::invalid_argument("multiple slots need a qwen35 GGUF model");
                         return make_qwen35_engine(model_dir(m).string(), t, c, 1, o);
                     }});
    register_engine({"qwen2", [](const std::filesystem::path & p) {
                         return p.extension() != ".tqfn" && p.extension() != ".gguf" && !fitq::is_fitq_source(p);
                     },
                     [](const std::string & m, const std::string & t, uint32_t c, int slots, const EngineOptions &) {
                         if (slots != 1) throw std::invalid_argument("multiple slots need a qwen35 GGUF model");
                         return make_qwen2_engine(m, t, c);  // DIR/weights.tqbin
                     }});
}
}  // namespace tqllm
