#pragma once
// TQLLM_DEBUG=moe_dump:A-B:DIR (calibration capture for expert quantisers, off by default): for every trunk MoE layer
// in [A, B] and every forward call that runs without a captured graph, appends the routed experts' input rows and routing to
//   DIR/L<layer>.x16  FP16 [n][width]    (what the routed experts read; NemoChonk: the latent input)
//   DIR/L<layer>.rt   per call: int32 n, then int32 ids [n][topk], float weights [n][topk], float shared weight [n]
// Synchronous host copies: slow, for offline capture runs only.
#include "debug.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace tqllm {
struct MoeDumpSpec { int first = -1, last = -1; std::string dir; };

// "A-B:DIR" or "A:DIR"; empty: no capture
inline MoeDumpSpec parse_moe_dump(const std::string & text) {
    if (text.empty()) return {};
    const size_t colon = text.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("TQLLM_DEBUG=moe_dump:A-B:DIR, got \"" + text + "\"");
    const std::string layers = text.substr(0, colon);
    const size_t dash = layers.find('-');
    MoeDumpSpec s;
    s.dir = text.substr(colon + 1);
    s.first = std::atoi(layers.substr(0, dash).c_str());
    s.last = dash == std::string::npos ? s.first : std::atoi(layers.substr(dash + 1).c_str());
    if (s.dir.empty() || s.last < s.first) throw std::invalid_argument("TQLLM_DEBUG=moe_dump: bad spec \"" + text + "\"");
    return s;
}

class MoeDump {
  public:
    explicit MoeDump(MoeDumpSpec spec) : spec_(std::move(spec)) {}
    bool on() const { return spec_.first >= 0; }
    bool wants(int layer) const { return on() && layer >= spec_.first && layer <= spec_.last; }
    // x: FP16 [n][width]; ids and weights [n][topk]; shared [n], or null for 1 (a shared expert without a gate)
    void write(int layer, int n, int width, int topk, const void * x, const int32_t * ids, const float * weights, const float * shared) {
        auto it = files_.find(layer);
        if (it == files_.end()) {
            File rows = open(layer, ".x16");
            File routes = open(layer, ".rt");
            it = files_.emplace(layer, std::make_pair(std::move(rows), std::move(routes))).first;
        }
        auto & [rows, routes] = it->second;
        const size_t tokens = size_t(n), picks = tokens * size_t(topk);
        const int32_t count = n;
        put(rows.get(), x, 2, tokens * size_t(width));
        put(routes.get(), &count, 4, 1);
        put(routes.get(), ids, 4, picks);
        put(routes.get(), weights, 4, picks);
        const float one = 1.0f;
        if (shared) put(routes.get(), shared, 4, tokens);
        else for (size_t i = 0; i < tokens; ++i) put(routes.get(), &one, 4, 1);
        if (std::fflush(rows.get()) || std::fflush(routes.get())) throw std::runtime_error("moe_dump: write failed in " + spec_.dir);
    }

  private:
    struct Close { void operator()(std::FILE * f) const { if (f) std::fclose(f); } };
    using File = std::unique_ptr<std::FILE, Close>;
    File open(int layer, const char * suffix) const {
        const std::string path = spec_.dir + "/L" + std::to_string(layer) + suffix;
        File f(std::fopen(path.c_str(), "ab"));
        if (!f) throw std::runtime_error("moe_dump: cannot open " + path);
        return f;
    }
    void put(std::FILE * f, const void * p, size_t size, size_t count) const {
        if (std::fwrite(p, size, count, f) != count) throw std::runtime_error("moe_dump: write failed in " + spec_.dir);
    }
    MoeDumpSpec spec_;
    std::unordered_map<int, std::pair<File, File>> files_;
};

// Immutable capture spec parsed once from TQLLM_DEBUG=moe_dump; each engine/rank owns its own MoeDump writer.
inline const MoeDumpSpec & moe_dump_spec() {
    static const MoeDumpSpec spec = parse_moe_dump(debug_cstr("moe_dump") ? debug_cstr("moe_dump") : "");
    return spec;
}
}  // namespace tqllm
