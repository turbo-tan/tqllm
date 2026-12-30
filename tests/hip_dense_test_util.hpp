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
