#pragma once
// Pure C++ shared KV side and pair canonicalization (no CUDA headers).
// Holds only the rules that are identical across engines; each engine keeps
// its own format-mapping rules in its own file.
#include <string>
#include <string_view>

namespace tqllm {

inline std::string canonical_kv_side(std::string_view tok) {
    if (tok == "q8_0") return "q8";
    if (tok == "q4_0") return "q4";
    if (tok == "tq3_0") return "tq3";
    if (tok == "f16") return "bf16";
    return std::string(tok);
}

inline std::string canonical_kv_pair(std::string_view kv,
                                     std::string_view cache_k,
                                     std::string_view cache_v) {
    if (!kv.empty()) return kv == "q8" ? "q8/q8" : std::string(kv);
    if (cache_k.empty() && cache_v.empty()) return "bf16";
    const std::string k = cache_k.empty() ? "tq3" : canonical_kv_side(cache_k);
    const std::string v = cache_v.empty() ? k : canonical_kv_side(cache_v);
    return (k == "bf16" && v == "bf16") ? "bf16" : k + "/" + v;
}

inline bool canonical_kv_is_bf16(std::string_view raw) noexcept {
    if (raw.empty()) return true;
    const size_t slash = raw.find('/');
    if (slash == std::string_view::npos) {
        return raw == "bf16" || raw == "f16";
    }
    if (raw.find('/', slash + 1) != std::string_view::npos) return false;
    const std::string_view k = raw.substr(0, slash);
    const std::string_view v = raw.substr(slash + 1);
    return (k == "bf16" || k == "f16") && (v == "bf16" || v == "f16");
}

}  // namespace tqllm
