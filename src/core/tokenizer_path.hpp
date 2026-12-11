#pragma once
#include "fitq_file.hpp"
#include "hf_folder.hpp"
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace tqllm {
namespace detail {
template<class Fn>
inline bool visit_tqfn_paths(const std::filesystem::path & mp, Fn && fn) {
    if (mp.extension() != ".tqfn") return false;
    std::ifstream in(mp);
    const auto dir = mp.parent_path();
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string_view k(line.data(), eq);
        const std::filesystem::path v(line.substr(eq + 1));
        if (fn(k, v.is_absolute() ? v : (dir / v))) return true;
    }
    return false;
}
}  // namespace detail

// True when `model` is a FITQ source directly or a .tqfn manifest referencing one in gguf=/mtp=/dflash=.
inline bool model_uses_fitq(const std::string & model) {
    if (model.empty()) return false;
    if (fitq::is_fitq_source(model)) return true;
    return detail::visit_tqfn_paths(model, [](std::string_view k, const std::filesystem::path & p) {
        return (k == "gguf" || k == "mtp" || k == "dflash") && fitq::is_fitq_source(p);
    });
}
// --tokenizer when given; otherwise a GGUF model carries its own tokenizer; "" = none found (the tool reports usage)
inline std::string tokenizer_for(const std::string & model, const std::string & tokenizer) {
    if (!tokenizer.empty()) return tokenizer;
    const std::string ext = ".gguf";
    if (model.size() > ext.size() && model.compare(model.size() - ext.size(), ext.size(), ext) == 0) return model;
    if (fitq::is_fitq_source(model)) return model;
    if (hf_folder(model)) return model;  // tokenizer.json of the folder
    std::string found;
    detail::visit_tqfn_paths(model, [&](std::string_view k, const std::filesystem::path & p) {
        if (k != "gguf") return false;
        found = p.string();
        return true;
    });
    return found;
}
}  // namespace tqllm
