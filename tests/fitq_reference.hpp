#pragma once

#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "gguf_mapped.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace fitq_reference {

namespace fs = std::filesystem;
using namespace tqllm;

inline void check(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error(what);
}

template<class T>
std::vector<T> read(const fs::path & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    check(bool(in), "cannot open " + path.string());
    const auto size = in.tellg();
    check(size >= 0 && size_t(size) % sizeof(T) == 0, "invalid length: " + path.string());
    std::vector<T> out(size_t(size) / sizeof(T));
    in.seekg(0);
    check(bool(in.read(reinterpret_cast<char *>(out.data()), size)), "cannot read " + path.string());
    return out;
}

inline fitq::Bytes as_bytes(std::span<const char> b) {
    return {reinterpret_cast<const uint8_t *>(b.data()), b.size()};
}

inline fitq::Bytes as_bytes(GgufBytes b) {
    return {reinterpret_cast<const uint8_t *>(b.data), b.size};
}

inline float bf16(uint16_t bits) { return std::bit_cast<float>(uint32_t(bits) << 16); }

inline uint16_t bf16_bits(float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline float bf16_round(float x) { return bf16(bf16_bits(x)); }

inline float f16(fitq::Bytes scale, size_t r) {
    const uint16_t bits = uint16_t(scale[2 * r] | (uint16_t(scale[2 * r + 1]) << 8));
    const int exponent = (bits >> 10) & 31, fraction = bits & 1023;
    const float v = std::ldexp(float(exponent ? 1024 + fraction : fraction), exponent ? exponent - 25 : -24);
    return bits & 0x8000 ? -v : v;
}

struct Payload {
    FitqMat hdr;
    fitq::Bytes signs, scales, outputs, streams;

    template<class T>
    requires std::is_same_v<std::remove_cvref_t<T>, GgufBytes>
    explicit Payload(const T & data) : Payload(std::span<const char>{data.data, data.size}) {}

    explicit Payload(std::span<const char> data) {
        check(data.size() >= sizeof hdr, "short FITQ header");
        std::memcpy(&hdr, data.data(), sizeof hdr);
        auto tail = as_bytes(data).subspan(sizeof hdr);
        auto take = [&](size_t n) {
            check(n <= tail.size(), "FITQ part exceeds payload");
            auto view = tail.first(n);
            tail = tail.subspan(n);
            return view;
        };
        signs = take(hdr.sign_bytes);
        scales = take(hdr.row_scale_bytes);
        outputs = take(hdr.out_sign_bytes);
        streams = take(hdr.stream_bytes);
        check(hdr.magic == FitqMat{}.magic && (hdr.slot_bytes ? hdr.slot_bytes == data.size() : tail.empty()),
              "invalid FITQ payload");
    }
};

inline std::vector<uint8_t> stored_rows(const fitq::Record & r, fitq::Bytes streams, size_t row0, size_t rows) {
    const size_t cols = r.shape.at(1);
    std::vector<uint8_t> q(rows * cols);
    if (r.kind == "plain8") {
        const auto src = streams.subspan(row0 * cols, rows * cols);
        std::copy(src.begin(), src.end(), q.begin());
        return q;
    }
    check(row0 % 16 == 0 && rows % 16 == 0, "reference rows split a FITQ tile");
    const size_t tile_bytes = fitq::ring_bytes(*fitq::find_code(r.code), 256);
    uint8_t tile[256];
    for (size_t rb = 0; rb < rows; rb += 16) {
        for (size_t cb = 0; cb < cols; cb += 16) {
            const size_t index = ((row0 + rb) / 16 * (cols / 16) + cb / 16) * tile_bytes;
            fitq::decode_ring(r.code, streams.subspan(index, tile_bytes), tile);
            for (size_t i = 0; i < 16; ++i) std::copy_n(tile + 16 * i, 16, q.data() + (rb + i) * cols + cb);
        }
    }
    return q;
}

struct Activation {
    std::vector<int8_t> q;
    std::vector<int> sums;
    float peak;
};

inline Activation activate_cpu(std::span<const float> input, int block, fitq::Bytes signs) {
    const float gain = float(1.0 / std::sqrt(double(block)));
    std::vector<float> x;
    for (size_t i = 0; i < input.size(); ++i) {
        const bool neg = block > 1 && ((signs[i / 8] >> (i % 8)) & 1);
        x.push_back(bf16_round(input[i]) * (neg ? -gain : gain));
    }
    for (size_t off = 0; off < x.size(); off += block) {
        for (int k = 1; k < block; k *= 2) {
            for (int i = 0; i < block; i += 2 * k) {
                for (int j = 0; j < k; ++j) {
                    float & a = x[off + i + j], & b = x[off + i + j + k];
                    const float old = a;
                    a = old + b;
                    b = old - b;
                }
            }
        }
    }
    Activation out{std::vector<int8_t>((x.size() + 31) / 32 * 32),
                   std::vector<int>((x.size() + 127) / 128), 1e-8f};
    for (float v : x) out.peak = std::max(out.peak, std::abs(v));
    const float scale = 127.f / out.peak;
    for (size_t i = 0; i < x.size(); ++i) {
        out.q[i] = int8_t(std::clamp(std::nearbyint(x[i] * scale), -127.f, 127.f));
        out.sums[i / 128] += out.q[i];
    }
    return out;
}

inline std::vector<float> reference(const Payload & p, std::span<const uint8_t> q, const Activation & x,
                                    int rows, int cols, std::span<const uint8_t> signs) {
    std::vector<double> y(rows);
    const int total = std::accumulate(x.sums.begin(), x.sums.end(), 0);
    for (int r = 0; r < rows; ++r) {
        int acc = 0;
        for (int c = 0; c < cols; ++c) acc += x.q[c] * q[size_t(r) * cols + c];
        y[r] = (double(acc) - double(p.hdr.centre) * total) * (double(x.peak) / 127) * p.hdr.unit * f16(p.scales, r);
    }
    fitq::rotate(y, size_t(1) << p.hdr.rot_out_log2, signs, fitq::Rotation::inverse);
    return {y.begin(), y.end()};
}

inline void require_relative(std::span<const float> got, std::span<const float> ref,
                             double limit, const std::string & name, double * relative = nullptr) {
    check(got.size() == ref.size(), name + ": output dimensions");
    double peak = 0, error = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        check(std::isfinite(got[i]) && std::isfinite(ref[i]), name + ": non-finite result");
        peak = std::max(peak, std::abs(double(ref[i])));
        error = std::max(error, std::abs(double(got[i]) - ref[i]));
    }
    if (relative) *relative = peak > 0 ? error / peak : error;
    if (error > limit * peak)
        throw std::runtime_error(name + ": max error " + std::to_string(error) + ", peak " + std::to_string(peak));
}

} // namespace fitq_reference
