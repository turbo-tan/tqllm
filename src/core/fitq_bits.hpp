#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tqllm::fitq::detail {

template<class UInt>
UInt load_le(const uint8_t * bytes) {
    UInt value = 0;
    for (unsigned i = 0; i < sizeof(UInt); ++i) value |= UInt(UInt(bytes[i]) << (8 * i));
    return value;
}

[[noreturn]] inline void refuse(std::string_view field, std::string_view reason) {
    throw std::runtime_error(std::string(field) + ": " + std::string(reason));
}

} // namespace tqllm::fitq::detail
