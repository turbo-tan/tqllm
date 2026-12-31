#pragma once
// Minimal pure C++ KV format descriptor (no CUDA headers).
// Carries only fields consumed by automatic KV selection and registry checks.
#include "kv_codecs.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

enum class KvLossKind : uint8_t {
    Lossless = 0,
    Measured = 1,
    Unmeasured = 2,
};

enum class KvModelFamily : uint8_t {
    Unknown = 0,
    Qwen4 = 1,
};

struct KvCaps {
    bool selected = false;
};

struct KvQualityRow {
    KvModelFamily family = KvModelFamily::Unknown;
    bool auto_eligible = false;
    int loss_rank = 100;  // lower is closer to BF16
};

struct KvFormatInfo {
    std::string name;
    KvCodecs codecs{};
    KvLossKind loss = KvLossKind::Unmeasured;
    KvCaps caps{};
    std::vector<KvQualityRow> quality;

    const KvQualityRow * quality_for(KvModelFamily family) const noexcept {
        for (const auto & q : quality) {
            if (q.family == family) return &q;
        }
        return nullptr;
    }
};

}  // namespace tqllm
