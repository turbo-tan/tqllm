#pragma once
// Shared CUDA test helpers for tests/nemochonk_cuda.cpp and tests/nemochonk_cuda_dsa.cpp.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace nemochonk_cuda_test {

struct Rng {
    uint64_t s = 0x123456789abcdef0ull;
    explicit Rng(uint64_t seed = 0x123456789abcdef0ull) : s(seed) {}
    uint32_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return uint32_t((s * 2685821657736338717ull) >> 32);
    }
    float u(float scale = 1.0f) { return (float(next()) / float(0xffffffffu) * 2.0f - 1.0f) * scale; }
    std::vector<float> vec(size_t n, float scale = 0.5f) {
        std::vector<float> v(n);
        for (float & x : v) x = u(scale);
        return v;
    }
};

template <typename T>
struct DevBuf {
    T * p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        CHECK(cudaMalloc(&p, count * sizeof(T)) == cudaSuccess);
    }
    ~DevBuf() { if (p) cudaFree(p); }
    void upload(const std::vector<T> & v) {
        CHECK(v.size() <= n);
        CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);  // some kernels run on another stream
    }
    std::vector<T> download(size_t count) const {
        std::vector<T> out(count);
        CHECK(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
        return out;
    }
};

inline double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

inline float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

}  // namespace nemochonk_cuda_test
