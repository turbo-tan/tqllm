#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace tqllm::fitq {

// Incremental SHA-256; hex() finalizes a copy so callers can keep updating.
class Sha256 {
public:
    void update(std::span<const uint8_t> bytes);
    void update(std::string_view text);
    std::string hex() const;
    std::array<uint8_t, 32> digest() const;  // finalizes a copy, like hex()

private:
    void compress(const uint8_t * block);
    std::array<uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    std::array<uint8_t, 64> pending_{};
    uint64_t bytes_ = 0;
};

} // namespace tqllm::fitq
