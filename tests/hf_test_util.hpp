#pragma once
// Shared pure-CPU synthetic safetensors / EXL3 trellis fixture helpers for tests/hf_folder.cpp and tests/ds41_cuda_serve.cpp.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm_test {

struct SafetensorEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<char> data;
};

inline void write_safetensors(const std::filesystem::path & p, const std::map<std::string, SafetensorEntry> & ts) {
    std::string h = "{";
    uint64_t off = 0;
    for (const auto & [n, t] : ts) {
        if (h.size() > 1) h += ",";
        h += "\"" + n + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) h += (i ? "," : "") + std::to_string(t.shape[i]);
        h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
        off += t.data.size();
    }
    h += "}";
    while (h.size() % 8) h += " ";
    std::ofstream o(p, std::ios::binary);
    if (!o) throw std::runtime_error("write_safetensors: cannot open " + p.string());
    const uint64_t n = h.size();
    o.write(reinterpret_cast<const char *>(&n), 8);
    o.write(h.data(), std::streamsize(h.size()));
    for (const auto & [name, t] : ts) {
        (void)name;
        o.write(t.data.data(), std::streamsize(t.data.size()));
    }
    if (!o) throw std::runtime_error("write_safetensors: write failed for " + p.string());
}

inline uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const int exp = int((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp > 15) return uint16_t(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return sign;
        const uint32_t m = (mant | 0x800000u) >> uint32_t(-14 - exp + 13);
        return uint16_t(sign | (m & 0x3FFu));
    }
    return uint16_t(sign | (uint16_t(exp + 15) << 10) | uint16_t(mant >> 13));
}

inline std::vector<char> pattern_bytes(size_t n, uint8_t seed) {
    std::vector<char> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = char(uint8_t(seed + i * 37));
    return v;
}

inline std::vector<char> bf16_bytes(const std::vector<float> & f) {
    std::vector<char> v(f.size() * 2);
    for (size_t i = 0; i < f.size(); ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &f[i], 4);
        const uint16_t b = uint16_t(u >> 16);
        std::memcpy(v.data() + 2 * i, &b, 2);
    }
    return v;
}

inline std::vector<char> f32_bytes(const std::vector<float> & f) {
    std::vector<char> v(f.size() * 4);
    std::memcpy(v.data(), f.data(), v.size());
    return v;
}

inline std::vector<char> f16_const_bytes(size_t n, uint16_t bits) {
    std::vector<char> v(n * 2);
    for (size_t i = 0; i < n; ++i) std::memcpy(v.data() + 2 * i, &bits, 2);
    return v;
}

inline std::vector<char> f32_rand_bytes(size_t n, uint32_t seed, float scale, float bias = 0.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<char> out(n * 4);
    for (size_t i = 0; i < n; ++i) {
        const float v = bias + d(rng);
        std::memcpy(out.data() + 4 * i, &v, 4);
    }
    return out;
}

inline std::vector<char> bf16_rand_bytes(size_t n, uint32_t seed, float scale, float bias = 0.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<char> out(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const float v = bias + d(rng);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        const uint16_t b = uint16_t(u >> 16);
        std::memcpy(out.data() + 2 * i, &b, 2);
    }
    return out;
}

inline std::vector<char> f16_rand_bytes(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<char> out(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t h = f32_to_f16_bits(d(rng));
        std::memcpy(out.data() + 2 * i, &h, 2);
    }
    return out;
}

inline void add_pattern_trellis(std::map<std::string, SafetensorEntry> & ts, const std::string & m,
                                uint64_t in, uint64_t out, uint8_t seed, uint64_t words = 32) {
    ts[m + ".trellis"] = {"I16", {in / 16, out / 16, words}, pattern_bytes((in / 16) * (out / 16) * words * 2, seed)};
    ts[m + ".suh"] = {"F16", {in}, pattern_bytes(in * 2, uint8_t(seed + 1))};
    ts[m + ".svh"] = {"F16", {out}, pattern_bytes(out * 2, uint8_t(seed + 2))};
    ts[m + ".mul1"] = {"I32", {}, {'\x2d', '\xd1', '\xdc', '\x83'}};
}

inline void add_rand_trellis(std::map<std::string, SafetensorEntry> & ts, const std::string & m,
                             uint64_t in, uint64_t out, uint32_t seed, uint64_t words = 32) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bd(0, 255);
    std::vector<char> tr((in / 16) * (out / 16) * words * 2);
    for (char & c : tr) c = char(uint8_t(bd(rng)));
    std::vector<char> suh(in * 2), svh(out * 2);
    const uint16_t hp = f32_to_f16_bits(0.25f), hn = f32_to_f16_bits(-0.25f);
    const uint16_t vp = f32_to_f16_bits(0.08f), vn = f32_to_f16_bits(-0.08f);
    for (uint64_t i = 0; i < in; ++i) {
        const uint16_t v = (rng() & 1u) ? hp : hn;
        std::memcpy(suh.data() + 2 * i, &v, 2);
    }
    for (uint64_t i = 0; i < out; ++i) {
        const uint16_t v = (rng() & 1u) ? vp : vn;
        std::memcpy(svh.data() + 2 * i, &v, 2);
    }
    ts[m + ".trellis"] = {"I16", {in / 16, out / 16, words}, std::move(tr)};
    ts[m + ".suh"] = {"F16", {in}, std::move(suh)};
    ts[m + ".svh"] = {"F16", {out}, std::move(svh)};
    ts[m + ".mul1"] = {"I32", {}, {'\x2d', '\xd1', '\xdc', '\x83'}};
}

}  // namespace tqllm_test
