#pragma once

#include "device_caps.hpp"
#include "fitq2.hpp"
#include "fitq_mat.hpp"
#include "fitq_v2.hpp"
#include "gguf.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace fitq2_test {

using namespace tqllm;
using namespace tqllm::fitq;

inline void check(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("FITQ2 test failed: " + msg);
}

inline void ck(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(std::string("FITQ2 test CUDA error: ") + cudaGetErrorString(err));
}

template<class Fn>
inline void expect_throw(Fn && fn, const char * label) {
    bool threw = false;
    try { fn(); } catch (const std::exception &) { threw = true; }
    check(threw, std::string("expected throw: ") + label);
}

template<class T>
struct DevBuf {
    T * p = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) { ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); }
    ~DevBuf() { cudaFree(p); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void put(std::span<const T> x) {
        if (!x.empty()) ck(cudaMemcpy(p, x.data(), x.size_bytes(), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> out(n);
        if (n) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
    std::vector<T> get() const { return get(count); }
};

struct OwnedPool {
    std::vector<void *> ptrs;
    OwnedPool() = default;
    ~OwnedPool() { for (void * p : ptrs) cudaFree(p); }
    OwnedPool(const OwnedPool &) = delete;
    OwnedPool & operator=(const OwnedPool &) = delete;
    Upload uploader() {
        return [this](const void * host, size_t bytes) -> const void * {
            void * d = nullptr;
            ck(cudaMalloc(&d, std::max<size_t>(16, bytes)));
            ptrs.push_back(d);
            if (bytes) ck(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice));
            return d;
        };
    }
};

template<class T>
inline void check_bitwise_eq(std::span<const T> a, std::span<const T> b, const std::string & msg) {
    check(a.size() == b.size(), msg + " (size mismatch)");
    check(a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0, msg);
}

template<class Fn>
inline void run_in_cuda_graph(Fn && fn) {
    ck(cudaDeviceSynchronize());
    cudaStream_t gs = nullptr;
    ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t gx = nullptr;
    ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
    fn(gs);
    ck(cudaStreamEndCapture(gs, &gr));
    ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0));
    ck(cudaGraphLaunch(gx, gs));
    ck(cudaStreamSynchronize(gs));
    ck(cudaGraphExecDestroy(gx));
    ck(cudaGraphDestroy(gr));
    ck(cudaStreamDestroy(gs));
}

inline constexpr uint8_t kAllV2PackedCodes[] = {
    kFitqCodeFq0p5, kFitqCodeFq0p75, kFitqCodeFq1,   kFitqCodeFq1p25, kFitqCodeFq1p5,
    kFitqCodeFq1p75, kFitqCodeFq2,   kFitqCodeFq2p5, kFitqCodeFq3,    kFitqCodeFq3p5,
    kFitqCodeFq4,    kFitqCodeFq4p5, kFitqCodeFq5,   kFitqCodeFq5p5,  kFitqCodeFq6,
};

inline std::vector<char> pack_padded_v2_bank(const std::vector<std::vector<char>> & raws, size_t & slot_bytes_out) {
    size_t max_sb = 0;
    for (const auto & r : raws) max_sb = std::max(max_sb, r.size());
    slot_bytes_out = max_sb;
    std::vector<char> out(raws.size() * max_sb, 0);
    for (size_t i = 0; i < raws.size(); ++i) {
        char * dst = out.data() + i * max_sb;
        std::memcpy(dst, raws[i].data(), raws[i].size());
        FitqMat h{};
        std::memcpy(&h, dst, sizeof h);
        h.slot_bytes = uint32_t(max_sb);
        std::memcpy(dst, &h, sizeof h);
    }
    return out;
}

inline float v2_spec_unit(uint8_t code) {
    uint32_t bits = 0x3F800000u;  // 1.0f for plain8
    switch (code) {
        case kFitqCodeFq0p5:  bits = 0x3F40BFF2u; break;
        case kFitqCodeFq0p75: bits = 0x3FA43882u; break;
        case kFitqCodeFq1:    bits = 0x3E56958Au; break;
        case kFitqCodeFq1p25: bits = 0x3E18AD25u; break;
        case kFitqCodeFq1p5:  bits = 0x3E19EED5u; break;
        case kFitqCodeFq1p75: bits = 0x3E24ED9Bu; break;
        case kFitqCodeFq2:    bits = 0x3E004030u; break;
        case kFitqCodeFq2p5:  bits = 0x3E05617Au; break;
        case kFitqCodeFq3:    bits = 0x3E18A01Cu; break;
        case kFitqCodeFq3p5:  bits = 0x3E14F4B8u; break;
        case kFitqCodeFq4:    bits = 0x3DF62ACFu; break;
        case kFitqCodeFq4p5:  bits = 0x3DFCE181u; break;
        case kFitqCodeFq5:    bits = 0x3D073D59u; break;
        case kFitqCodeFq5p5:  bits = 0x3D1DDC2Bu; break;
        case kFitqCodeFq6:    bits = 0x3D116618u; break;
        case kFitqCodePlain8: bits = 0x3F800000u; break;
        default: check(false, "unknown FITQ2 code in v2_spec_unit"); break;
    }
    float out = 1.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline std::vector<char> make_v2_payload(uint8_t code, int rows, int cols, bool rot_out, bool expert_slot, uint32_t seed,
                                         const std::vector<uint8_t> * fixed_in_signs = nullptr, bool rot_in = true) {
    std::mt19937 rng(seed);
    const bool plain8 = (code == kFitqCodePlain8);
    check(!plain8 || !expert_slot, "plain8 does not use expert slots");
    check(plain8 || rot_in, "packed FITQ2 codes require rot_in == 128");
    FitqMat hdr{};
    hdr.code = code;
    hdr.rows = uint32_t(rows);
    hdr.cols = uint32_t(cols);
    hdr.rot_in_log2 = rot_in ? 7 : 0;
    hdr.rot_out_log2 = rot_out ? 7 : 0;
    const uint8_t base_flags = plain8 ? kFitqV2Plain8Flags : kFitqV2Flags;
    hdr.flags = uint8_t(base_flags | (rot_in ? kFitqFlagInSign : 0u) | (rot_out ? kFitqFlagOutSign : 0u));
    hdr.sign_bytes = rot_in ? uint32_t(cols / 8) : 0u;
    hdr.row_scale_bytes = uint32_t(rows) * 4u;
    hdr.out_sign_bytes = rot_out ? uint32_t(rows / 8) : 0u;
    hdr.unit = v2_spec_unit(code);
    hdr.centre = fitq_code_centre(code);
    hdr.stream_bytes = uint32_t(size_t(rows / 16) * size_t(cols / 16) * fitq_tile_bytes(code));
    const size_t stream_off = fitq_stream_offset(hdr, false);
    const size_t total = expert_slot ? size_t(fitq2_slot_bytes(hdr)) : (stream_off + hdr.stream_bytes);
    hdr.slot_bytes = expert_slot ? uint32_t(total) : 0u;

    std::vector<char> raw(total, 0);
    std::memcpy(raw.data(), &hdr, sizeof hdr);
    size_t off = sizeof hdr;
    if (hdr.sign_bytes) {
        if (fixed_in_signs) {
            check(fixed_in_signs->size() == hdr.sign_bytes, "fixed_in_signs size");
            std::memcpy(raw.data() + off, fixed_in_signs->data(), hdr.sign_bytes);
        } else {
            for (size_t i = 0; i < hdr.sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
        }
    }
    off += hdr.sign_bytes;
    std::uniform_real_distribution<float> sdist(plain8 ? 0.002f : 0.05f, plain8 ? 0.015f : 0.35f);
    for (int r = 0; r < rows; ++r) {
        const float sc = sdist(rng);
        std::memcpy(raw.data() + off + size_t(r) * 4u, &sc, 4u);
    }
    off += hdr.row_scale_bytes;
    for (size_t i = 0; i < hdr.out_sign_bytes; ++i) raw[off + i] = char(rng() & 255u);
    off += hdr.out_sign_bytes;
    for (size_t i = 0; i < hdr.stream_bytes; ++i) raw[off + i] = char(rng() & 255u);
    return raw;
}

inline std::vector<float> make_inputs(int cols, int tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x(size_t(cols) * size_t(tokens));
    for (float & v : x) v = dist(rng);
    return x;
}

inline float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    check(a.size() == b.size(), "size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

inline std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16> & v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

inline float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

void test_wide128_dense_and_grouped_parity();
void test_hybrid_grouped_and_smem_fallback();

} // namespace fitq2_test
