#pragma once
// Shared RAII and host-reference helpers for AMD ROCm/HIP dense weight format tests (q8_hip, mxfp8_hip, etc.).
#include "nemochonk_cuda_test_util.hpp"
#include "os_file.hpp"
#include "weight_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace hip_dense_test {

struct OwnedPool {
    std::vector<void *> ptrs;
    OwnedPool() = default;
    OwnedPool(const OwnedPool &) = delete;
    OwnedPool & operator=(const OwnedPool &) = delete;
    ~OwnedPool() {
        for (void * p : ptrs) {
            if (p) (void) cudaFree(p);
        }
    }
    void * alloc(size_t bytes) {
        ptrs.reserve(ptrs.size() + 1u);
        void * p = nullptr;
        CHECK(cudaMalloc(&p, std::max<size_t>(1u, bytes)) == cudaSuccess);
        ptrs.push_back(p);
        return p;
    }
    tqllm::Upload uploader() {
        return [this](const void * data, size_t bytes) -> const void * {
            void * p = alloc(bytes);
            if (bytes && data) CHECK(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            return p;
        };
    }
};

struct ScopedStream {
    cudaStream_t s = nullptr;
    ScopedStream() { CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess); }
    ScopedStream(const ScopedStream &) = delete;
    ScopedStream & operator=(const ScopedStream &) = delete;
    ~ScopedStream() { if (s) (void) cudaStreamDestroy(s); }
};

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string & tag)
        : dir(std::filesystem::temp_directory_path() / (tag + std::to_string(tqllm::os::process_id()))) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    ScopedTempDir(const ScopedTempDir &) = delete;
    ScopedTempDir & operator=(const ScopedTempDir &) = delete;
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

inline uint16_t hbits(__half h) {
    uint16_t u = 0;
    std::memcpy(&u, &h, 2u);
    return u;
}

inline void check_f16_equal_zero_tolerant(uint16_t got, uint16_t exp) {
    const bool both_zero = ((got & 0x7FFFu) == 0u) && ((exp & 0x7FFFu) == 0u);
    CHECK(got == exp || both_zero);
}

inline float host_e4m3_to_f32(uint8_t b) {
    const uint32_t s = uint32_t(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0u) {
        const float v = float(m) * (1.0f / 512.0f);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4u);
        u |= s;
        float out = 0.0f;
        std::memcpy(&out, &u, 4u);
        return out;
    }
    const uint32_t u = s | ((e + 120u) << 23) | (m << 20);
    float out = 0.0f;
    std::memcpy(&out, &u, 4u);
    return out;
}

inline uint8_t host_f32_to_e4m3_sat(float x) {
    if (std::isnan(x)) return 0u;
    uint32_t xb = 0;
    std::memcpy(&xb, &x, 4u);
    const uint8_t sign = uint8_t((xb >> 24) & 0x80u);
    const float ax = std::fabs(x);
    if (ax >= 448.0f) return uint8_t(sign | 0x7Eu);
    if (ax < 0.015625f) {
        const int q = int(std::nearbyint(ax * 512.0f));
        return uint8_t(sign | uint8_t(q));
    }
    const uint32_t ab = xb & 0x7FFFFFFFu;
    const uint32_t f_exp = (ab >> 23) & 0xFFu;
    const uint32_t f_man = ab & 0x7FFFFFu;
    const uint32_t round_bias = 0x7FFFFu + ((f_man >> 20) & 1u);
    const uint32_t rounded = ((f_exp - 120u) << 3) + ((f_man + round_bias) >> 20);
    const uint32_t clamped = std::min<uint32_t>(rounded, 0x7Eu);
    return uint8_t(sign | uint8_t(clamped));
}

inline std::vector<float> ref_matvec(const std::vector<float> & w, const std::vector<__half> & xh,
                                     int rows, int cols, int n) {
    std::vector<float> out(size_t(n) * size_t(rows), 0.0f);
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < cols; ++k) {
                acc += double(w[size_t(r) * size_t(cols) + size_t(k)]) *
                       double(__half2float(xh[size_t(c) * size_t(cols) + size_t(k)]));
            }
            out[size_t(c) * size_t(rows) + size_t(r)] = float(acc);
        }
    }
    return out;
}

inline double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

template <class Ex, class Fn>
inline void expect_throw(Fn && fn) {
    bool threw = false;
    try {
        fn();
    } catch (const Ex &) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace hip_dense_test
