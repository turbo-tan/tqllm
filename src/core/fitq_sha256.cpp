#include "fitq_sha256.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace tqllm::fitq {

void Sha256::compress(const uint8_t * block) {
    // FIPS 180-4, sections 4.2.2 and 6.2.
    constexpr uint32_t constants[] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    uint32_t words[64];
    for (int i = 0; i < 16; ++i) {
        const auto * p = block + 4 * i;
        words[i] = uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | uint32_t(p[3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t x = words[i - 15], y = words[i - 2];
        const uint32_t s0 = std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3);
        const uint32_t s1 = std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }
    auto [a, b, c, d, e, f, g, h] = state_;
    for (int i = 0; i < 64; ++i) {
        const uint32_t sum_e = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const uint32_t sum_a = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const uint32_t choose = (e & f) ^ (~e & g);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t1 = h + sum_e + choose + constants[i] + words[i];
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + sum_a + majority;
    }
    const uint32_t result[] = {a, b, c, d, e, f, g, h};
    for (int i = 0; i < 8; ++i) state_[i] += result[i];
}

void Sha256::update(std::span<const uint8_t> bytes) {
    if (bytes.empty()) return;
    const size_t used = bytes_ % pending_.size();
    bytes_ += bytes.size();
    if (used) {
        const size_t n = std::min(pending_.size() - used, bytes.size());
        std::memcpy(pending_.data() + used, bytes.data(), n);
        if (used + n < pending_.size()) return;
        compress(pending_.data());
        bytes = bytes.subspan(n);
    }
    while (bytes.size() >= pending_.size()) {
        compress(bytes.data());
        bytes = bytes.subspan(pending_.size());
    }
    if (!bytes.empty()) std::memcpy(pending_.data(), bytes.data(), bytes.size());
}

void Sha256::update(std::string_view text) {
    update({reinterpret_cast<const uint8_t *>(text.data()), text.size()});
}

std::array<uint8_t, 32> Sha256::digest() const {
    Sha256 final = *this;
    uint8_t padding[128] = {0x80};
    const size_t used = bytes_ % 64;
    const size_t size = (used < 56 ? 64 : 128) - used;
    const uint64_t bits = bytes_ * 8;
    for (int i = 0; i < 8; ++i) padding[size - 1 - i] = uint8_t(bits >> (8 * i));
    final.update({padding, size});
    std::array<uint8_t, 32> out{};
    for (size_t w = 0; w < 8; ++w) {
        for (int b = 0; b < 4; ++b) out[w * 4 + size_t(b)] = uint8_t(final.state_[w] >> (24 - 8 * b));
    }
    return out;
}

std::string Sha256::hex() const {
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(64);
    for (const uint8_t byte : digest()) {
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 15]);
    }
    return hex;
}

} // namespace tqllm::fitq
