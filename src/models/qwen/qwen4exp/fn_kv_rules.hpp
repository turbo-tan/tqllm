#pragma once
// Pure C++ Flash-Next KV codec compatibility rules (no CUDA headers).
#include "kv_codecs.hpp"

#include <string>

namespace tqllm::flashnext {

inline constexpr KvCodecs kFnBf16Codecs{{KvCodecId::Bf16, KvBasis::Raw}, {KvCodecId::Bf16, KvBasis::Raw}};
inline constexpr KvCodecs kFnQ8Codecs{{KvCodecId::RawQ8, KvBasis::Raw}, {KvCodecId::RawQ8, KvBasis::Raw}};
inline constexpr KvCodecs kFnQ8Q4Codecs{{KvCodecId::RawQ8, KvBasis::Raw}, {KvCodecId::RawQ4, KvBasis::Raw}};

inline constexpr bool fn_kv_codecs_supported(KvCodecs c) noexcept {
    return c == kFnBf16Codecs || c == kFnQ8Codecs || c == kFnQ8Q4Codecs;
}

inline constexpr bool fn_kv_mongrel_ok(KvCodecs c) noexcept {
    return c.is_bf16();
}

inline constexpr bool fn_kv_state_io_ok(KvCodecs c) noexcept {
    return fn_kv_codecs_supported(c);
}

inline std::string fn_kv_codec_desc(KvCodecs c) {
    return std::string("K=") + kv_codec_name(c.k.id) + "/" + kv_basis_name(c.k.basis) +
           ", V=" + kv_codec_name(c.v.id) + "/" + kv_basis_name(c.v.basis);
}

inline std::string fn_kv_reject_reason(const char * name, bool selected_ok, KvCodecs c) {
    const std::string nm = (name && *name) ? name : "<unnamed>";
    if (!selected_ok) {
        return "Flash-Next: KV format " + nm + " has no selected-position attention";
    }
    if (!fn_kv_codecs_supported(c)) {
        return "Flash-Next: KV format " + nm + " (" + fn_kv_codec_desc(c) +
               ") is not supported by Flash-Next KV kernels";
    }
    return {};
}

inline std::string fn_kv_state_layout_tag(const char * name, KvCodecs c) {
    if (c.is_bf16()) return "bf16";
    const std::string nm = (name && *name) ? name : "<unnamed>";
    return nm + ":" + kv_codec_name(c.k.id) + "/" + kv_basis_name(c.k.basis) +
           "+" + kv_codec_name(c.v.id) + "/" + kv_basis_name(c.v.basis);
}

inline std::string fn_kv_option_name(const std::string & kv,
                                     const std::string & cache_k,
                                     const std::string & cache_v,
                                     const std::string & kv_format_str) {
    if (!kv.empty()) return kv;
    if (cache_k.empty() && cache_v.empty()) return {};
    return kv_format_str;
}

}  // namespace tqllm::flashnext
