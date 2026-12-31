#pragma once
// Single pure C++ KV format name and alias translator (no CUDA headers).
// Each engine keeps its historical alias meaning explicitly via KvNameEngine so
// callers ask one helper instead of scattering string tables.
#include <cstdint>
#include <string>
#include <string_view>

namespace tqllm {

enum class KvNameEngine : uint8_t {
    Default = 0,
    FlashNext = 1,
    Muse = 2,
    MetalQwen4 = 3,
};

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

inline bool is_muse_side(std::string_view s) noexcept {
    return s == "bf16" || s == "q8" || s == "q4";
}

inline std::string canonical_kv_name(KvNameEngine engine, std::string_view raw) {
    if (raw.empty()) return "bf16";

    switch (engine) {
        case KvNameEngine::Default:
            if (raw == "q8") return "q8/q8";
            if (raw == "f16") return "bf16";
            return std::string(raw);

        case KvNameEngine::FlashNext: {
            const size_t slash = raw.find('/');
            std::string norm;
            if (slash == std::string_view::npos) {
                norm = canonical_kv_side(raw);
            } else if (raw.find('/', slash + 1) == std::string_view::npos) {
                norm = canonical_kv_side(raw.substr(0, slash)) + "/" +
                       canonical_kv_side(raw.substr(slash + 1));
            } else {
                return std::string(raw);
            }
            if (norm == "bf16" || norm == "bf16/bf16") return "bf16";
            if (norm == "q8" || norm == "q8/q8") return "qsa-q8";
            if (norm == "q8/q4") return "qsa-q8q4";
            return std::string(raw);
        }

        case KvNameEngine::Muse: {
            const size_t slash = raw.find('/');
            std::string k, v;
            if (slash == std::string_view::npos) {
                k = canonical_kv_side(raw);
                v = k;
            } else if (raw.find('/', slash + 1) == std::string_view::npos) {
                k = canonical_kv_side(raw.substr(0, slash));
                v = canonical_kv_side(raw.substr(slash + 1));
            } else {
                return std::string(raw);
            }
            if (is_muse_side(k) && is_muse_side(v)) {
                return (k == "bf16" && v == "bf16") ? "bf16" : k + "/" + v;
            }
            return std::string(raw);
        }

        case KvNameEngine::MetalQwen4:
            if (raw == "q8" || raw == "q8/q8" || raw == "q8_0" || raw == "q8_0/q8_0" ||
                raw == "int8" || raw == "qsa-q8") {
                return "qsa-q8";
            }
            if (raw == "f16" || raw == "bf16" || raw == "bf16/bf16") return "bf16";
            return std::string(raw);
    }

    return std::string(raw);
}

}  // namespace tqllm
