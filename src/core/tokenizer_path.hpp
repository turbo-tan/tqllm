#pragma once
#include "fitq_file.hpp"
#include "hf_folder.hpp"
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace tqllm {
// True when `model` is a FITQ source directly or a .tqfn manifest referencing one in gguf=/mtp=/dflash=.
inline bool model_uses_fitq(const std::string & model) {
    if (model.empty()) return false;
    if (fitq::is_fitq_source(model)) return true;
    const std::filesystem::path mp(model);
    if (mp.extension() != ".tqfn") return false;
    std::ifstream in(mp);
    const auto dir = mp.parent_path();
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string_view k(line.data(), eq);
        if (k != "gguf" && k != "mtp" && k != "dflash") continue;
        const std::filesystem::path v(line.substr(eq + 1));
        const std::filesystem::path resolved = v.is_absolute() ? v : (dir / v);
        if (fitq::is_fitq_source(resolved)) return true;
    }
    return false;
}
// --tokenizer when given; otherwise a GGUF model carries its own tokenizer; "" = none found (the tool reports usage)
inline std::string tokenizer_for(const std::string & model, const std::string & tokenizer) {
    if (!tokenizer.empty()) return tokenizer;
    const std::string ext = ".gguf";
    if (model.size() > ext.size() && model.compare(model.size() - ext.size(), ext.size(), ext) == 0) return model;
    if (fitq::is_fitq_source(model)) return model;
    if (hf_folder(model)) return model;  // tokenizer.json of the folder
    const std::string tqfn = ".tqfn";
    if (model.size() > tqfn.size() && model.compare(model.size() - tqfn.size(), tqfn.size(), tqfn) == 0) {
        std::ifstream in(model);  // a Flash-Next manifest: its first gguf= shard carries the tokenizer
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("gguf=", 0) != 0) continue;
            const std::filesystem::path p = line.substr(5);
            return p.is_absolute() ? p.string() : (std::filesystem::path(model).parent_path() / p).string();
        }
    }
    return "";
}
}  // namespace tqllm
