#pragma once
// Flash-Next KV format resolution and strict codec validation. Unknown or unsupported codecs throw instead of falling
// back to BF16. Kept separate from fn_state.hpp so host tests can link only tqllm + cudart.
#include "decode_rules.hpp"
#include "fn_kv_rules.hpp"
#include "fn_kv_select.hpp"
#include "kv_format.hpp"
#include "kv_qsa.cuh"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm::flashnext {

struct FnKvKinds {
    tqllm_cuda::QsaKvKind k = tqllm_cuda::QsaKvKind::Bf16;
    tqllm_cuda::QsaKvKind v = tqllm_cuda::QsaKvKind::Bf16;
    bool quant = false;
};

inline const tqllm::KvFormat * fn_resolve_kv_format(const std::string & raw) {
    const std::string resolved = resolve_fn_kv_name(raw.c_str());
    const tqllm::KvFormat * kf = tqllm::kv_format(resolved);
    if (const std::string err = fn_kv_reject_reason(kf->name(), kf->selected_ok(), kf->codecs()); !err.empty()) {
        throw std::runtime_error(err);
    }
    return kf;
}

inline std::string fn_resolve_kv_option(const std::string & kv,
                                        const std::string & cache_k,
                                        const std::string & cache_v,
                                        const std::string & kv_format_str) {
    const std::string raw = fn_kv_option_name(kv, cache_k, cache_v, kv_format_str);
    if (raw.empty()) return {};
    return fn_resolve_kv_format(raw)->name();
}

inline FnKvKinds fn_require_kv_kinds(const tqllm::KvFormat & f) {
    const tqllm::KvCodecs c = f.codecs();
    if (const std::string err = fn_kv_reject_reason(f.name(), f.selected_ok(), c); !err.empty()) {
        throw std::runtime_error(err);
    }
    if (c == kFnBf16Codecs) return {tqllm_cuda::QsaKvKind::Bf16, tqllm_cuda::QsaKvKind::Bf16, false};
    if (c == kFnQ8Codecs) return {tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q8, true};
    if (c == kFnQ8Q4Codecs) return {tqllm_cuda::QsaKvKind::Q8, tqllm_cuda::QsaKvKind::Q4, true};
    throw std::runtime_error("Flash-Next: KV format " + std::string(f.name() ? f.name() : "<unnamed>") +
                             " (" + fn_kv_codec_desc(c) + ") is not supported by Flash-Next KV kernels");
}

inline std::string fn_state_io_kv_error(const tqllm::KvFormat & f) {
    return fn_kv_reject_reason(f.name(), f.selected_ok(), f.codecs());
}

inline std::string fn_mongrel_kv_error(const tqllm::KvFormat & f) {
    if (f.selected_ok() && fn_kv_mongrel_ok(f.codecs())) return {};
    return "mongrel_kv_unsupported_architecture: Qwen4 Flash-Next MHSP injection requires BF16 KV cache (got " +
           std::string(f.name() ? f.name() : "<unnamed>") + ")";
}

struct FnAutoKvResolved {
    const tqllm::KvFormat * format = nullptr;
    bool borrow_banks = false;
    bool disable_host_kv = false;
};

template <class NeedFn, class SupportFn>
inline FnAutoKvResolved fn_select_auto_kv_from_registry(const FnAutoKvRequest & req,
                                                        NeedFn && need_of,
                                                        SupportFn && is_supported) {
    const auto formats = tqllm::kv_formats();
    std::vector<const tqllm::KvFormat *> ptrs;
    std::vector<tqllm::KvFormatInfo> infos;
    std::vector<FnAutoKvCandidate> cands;
    ptrs.reserve(formats.size());
    infos.reserve(formats.size());
    cands.reserve(formats.size());
    for (const tqllm::KvFormat * kf : formats) {
        if (!kf) continue;
        ptrs.push_back(kf);
        infos.push_back(kf->info());
        const bool supported = is_supported(*kf);
        const size_t need = supported ? need_of(kf) : 0;
        cands.push_back({&infos.back(), need, supported});
    }
    const FnAutoKvChoice choice = fn_select_auto_kv(cands, req);
    if (!choice.info) return {};
    for (size_t i = 0; i < infos.size(); ++i) {
        if (&infos[i] == choice.info) return {ptrs[i], choice.borrow_banks, choice.disable_host_kv};
    }
    return {};
}

template <class NeedFn>
inline FnAutoKvResolved fn_select_auto_kv_from_registry(const FnAutoKvRequest & req, NeedFn && need_of) {
    return fn_select_auto_kv_from_registry(req, std::forward<NeedFn>(need_of), [](const tqllm::KvFormat & kf) {
        return kf.selected_ok() && fn_kv_codecs_supported(kf.codecs());
    });
}

}  // namespace tqllm::flashnext
