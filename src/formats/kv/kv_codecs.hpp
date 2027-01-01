#pragma once
// Pure C++ KV codec and basis identities (no CUDA headers). Raw and rotated codecs keep distinct ids and carry their
// transform basis explicitly so equal row byte sizes can never alias.
#include <cstdint>

namespace tqllm {

enum class KvBasis : uint8_t {
    Unknown = 0,
    Raw = 1,
    Wht32 = 2,
    Wht128 = 3,
    Turbo = 4,
};

enum class KvCodecId : uint8_t {
    Unknown = 0,
    Bf16,
    RawQ8,
    RawQ4,
    RotQ8,
    RotQ4,
    Tq3,
    Tq2s,
    Tcq3,
    Tcq2,
    Turbo4,   // Turbo4K256 K layout (cache_write_multi_turbo4_k_k<false>)
    Turbo4V,  // Turbo4K256 V layout (cache_write_multi_turbo4_k_k<true>, different nibble order)
    Turbo3,
    PlainQ8,
};

struct KvSideCodec {
    KvCodecId id = KvCodecId::Unknown;
    KvBasis basis = KvBasis::Unknown;

    constexpr bool operator==(const KvSideCodec & o) const noexcept {
        return id == o.id && basis == o.basis;
    }
    constexpr bool operator!=(const KvSideCodec & o) const noexcept {
        return !(*this == o);
    }
};

struct KvCodecs {
    KvSideCodec k{};
    KvSideCodec v{};

    constexpr bool known() const noexcept {
        return k.id != KvCodecId::Unknown && k.basis != KvBasis::Unknown &&
               v.id != KvCodecId::Unknown && v.basis != KvBasis::Unknown;
    }
    constexpr bool is_bf16() const noexcept {
        constexpr KvSideCodec bf16{KvCodecId::Bf16, KvBasis::Raw};
        return k == bf16 && v == bf16;
    }
    constexpr bool operator==(const KvCodecs & o) const noexcept {
        return k == o.k && v == o.v;
    }
    constexpr bool operator!=(const KvCodecs & o) const noexcept {
        return !(*this == o);
    }
};

constexpr const char * kv_basis_name(KvBasis b) noexcept {
    switch (b) {
        case KvBasis::Raw: return "raw";
        case KvBasis::Wht32: return "wht32";
        case KvBasis::Wht128: return "wht128";
        case KvBasis::Turbo: return "turbo";
        case KvBasis::Unknown: return "unknown";
    }
    return "unknown";
}

constexpr const char * kv_codec_name(KvCodecId id) noexcept {
    switch (id) {
        case KvCodecId::Bf16: return "bf16";
        case KvCodecId::RawQ8: return "raw-q8";
        case KvCodecId::RawQ4: return "raw-q4";
        case KvCodecId::RotQ8: return "rot-q8";
        case KvCodecId::RotQ4: return "rot-q4";
        case KvCodecId::Tq3: return "tq3";
        case KvCodecId::Tq2s: return "tq2s";
        case KvCodecId::Tcq3: return "tcq3";
        case KvCodecId::Tcq2: return "tcq2";
        case KvCodecId::Turbo4: return "turbo4";
        case KvCodecId::Turbo4V: return "turbo4-v";
        case KvCodecId::Turbo3: return "turbo3";
        case KvCodecId::PlainQ8: return "plain-q8";
        case KvCodecId::Unknown: return "unknown";
    }
    return "unknown";
}

}  // namespace tqllm
