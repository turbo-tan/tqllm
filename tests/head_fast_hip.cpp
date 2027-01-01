// AMD ROCm/HIP parity and regression tests for native wave32 fast LM head kernels
// (q5k_to_i8, q6k_to_i8, k3_from_i8h, u4h_from_i8h, u4h/k3 matvec & WMMA topk16, exact K6/K5 rescore).
#include "dequant.hpp"
#include "device_caps.hpp"
#include "dflash_kernels.cuh"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"
#include "zero_copy_guard.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <class T>
struct DevBuf {
    T * p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (count) ck(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() {
        if (p) (void) cudaFree(p);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void upload(const std::vector<T> & v) {
        check(v.size() == n, "DevBuf::upload size mismatch");
        if (n) ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> download() const {
        std::vector<T> out(n);
        if (n) ck(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return out;
    }
};

struct DevPool {
    std::vector<void *> ptrs;
    ~DevPool() {
        for (void * p : ptrs) (void) cudaFree(p);
    }
    const void * upload(const void * src, size_t bytes) {
        void * p = nullptr;
        ck(cudaMalloc(&p, bytes), "DevPool alloc");
        ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), "DevPool copy");
        ptrs.push_back(p);
        return p;
    }
};

std::vector<float> rand_vec(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> out(n);
    for (float & v : out) v = dist(rng);
    return out;
}

void accum_err(float & err, float got, float ref, const char * msg) {
    if (!std::isfinite(got) || !std::isfinite(ref)) {
        std::fprintf(stderr, "FAIL %s: non-finite value (got=%g, ref=%g)\n", msg, got, ref);
        std::exit(1);
    }
    err = std::max(err, std::fabs(got - ref));
}

template <class Fn>
void expect_throw(Fn && fn, const char * msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw, msg);
}

std::vector<char> make_q6k_raw(int rows, int k, uint32_t seed) {
    std::mt19937 rng(seed);
    const int nblk = (rows * k) / 256;
    std::vector<char> raw(size_t(nblk) * 210u, 0);
    for (int b = 0; b < nblk; ++b) {
        auto * blk = reinterpret_cast<uint8_t *>(raw.data()) + size_t(b) * 210u;
        for (int i = 0; i < 192; ++i) blk[i] = uint8_t(rng() & 0xFFu);
        auto * sc = reinterpret_cast<int8_t *>(blk + 192);
        for (int i = 0; i < 16; ++i) sc[i] = int8_t(int(rng() % 31u) - 15);
        const __half hd = __float2half_rn(0.01f * (1.0f + float(rng() % 10u) * 0.25f));
        std::memcpy(blk + 208, &hd, 2u);
    }
    return raw;
}

std::vector<char> make_q5k_raw(int rows, int k, uint32_t seed) {
    std::mt19937 rng(seed);
    const int nblk = (rows * k) / 256;
    std::vector<char> raw(size_t(nblk) * 176u, 0);
    for (int b = 0; b < nblk; ++b) {
        auto * blk = reinterpret_cast<uint8_t *>(raw.data()) + size_t(b) * 176u;
        const __half hd = __float2half_rn(0.01f * (1.0f + float(rng() % 8u) * 0.3f));
        const __half hdm = __float2half_rn(0.008f * (1.0f + float(rng() % 8u) * 0.2f));
        std::memcpy(blk + 0, &hd, 2u);
        std::memcpy(blk + 2, &hdm, 2u);
        for (int i = 4; i < 176; ++i) blk[i] = uint8_t(rng() & 0xFFu);
    }
    return raw;
}

// Independent host converters directly from raw GGML blocks (for byte/value parity checks).
void host_q6k_to_i8(const std::vector<char> & raw, int rows, int k,
                    std::vector<int8_t> & w8, std::vector<__half> & sc) {
    const int64_t ng = (int64_t(rows) * k) / 16;
    w8.assign(size_t(rows) * size_t(k), 0);
    sc.assign(size_t(ng), __float2half_rn(0.0f));
    const auto * src = reinterpret_cast<const uint8_t *>(raw.data());
    for (int64_t gi = 0; gi < ng; ++gi) {
        const uint8_t * blk = src + (gi >> 4) * 210;
        const int el0 = int(gi & 15) * 16;
        const int h = el0 >> 7, q = (el0 & 127) >> 5, is = (el0 & 31) >> 4;
        const uint8_t * ql = blk + h * 64 + ((q & 1) ? 32 : 0);
        const uint8_t * qh = blk + 128 + h * 32;
        const auto * scl = reinterpret_cast<const int8_t *>(blk + 192) + h * 8;
        __half hd;
        std::memcpy(&hd, blk + 208, 2u);
        sc[size_t(gi)] = __float2half_rn(__half2float(hd) * float(scl[is + 2 * q]));
        const int l0 = is * 16, lo_sh = (q >= 2) ? 4 : 0, hi_sh = q * 2;
        for (int t = 0; t < 16; ++t) {
            const int l = l0 + t;
            const int v = ((ql[l] >> lo_sh) & 0xF) | (((qh[l] >> hi_sh) & 3) << 4);
            w8[size_t(gi * 16 + t)] = int8_t(v - 32);
        }
    }
}

void host_q5k_to_i8(const std::vector<char> & raw, int rows, int k,
                    std::vector<int8_t> & w8, std::vector<__half> & sc) {
    std::vector<float> fp32(size_t(rows) * size_t(k));
    tqllm::dequantize_host(tqllm::GGML_Q5_K, raw.data(), fp32.data(), size_t(rows) * size_t(k));
    const int64_t ng = (int64_t(rows) * k) / 16;
    w8.assign(size_t(rows) * size_t(k), 0);
    sc.assign(size_t(ng), __float2half_rn(0.0f));
    for (int64_t gi = 0; gi < ng; ++gi) {
        float amax = 0.0f;
        for (int t = 0; t < 16; ++t) amax = std::max(amax, std::fabs(fp32[size_t(gi * 16 + t)]));
        const __half sh = __float2half_rn(amax / 127.0f);
        const float st = __half2float(sh);
        const float inv = st > 0.0f ? (1.0f / st) : 0.0f;
        sc[size_t(gi)] = sh;
        for (int t = 0; t < 16; ++t) {
            const int q = int(std::nearbyintf(fp32[size_t(gi * 16 + t)] * inv));
            w8[size_t(gi * 16 + t)] = int8_t(std::clamp(q, -127, 127));
        }
    }
}

// Host FP16-rounded weight decode matching CUDA quant_u4h_topk.cu (hfma2u) and HIP __hfma2.
// Evaluates code * hs + hm exactly in double and rounds directly to IEEE-754 binary16 (round-to-nearest-even).
__half fma_to_half(int code, __half hs, __half hm) {
    const double val = double(code) * double(__half2float(hs)) + double(__half2float(hm));
    uint64_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint16_t sign = uint16_t((bits >> 48) & 0x8000u);
    const int exp = int((bits >> 52) & 0x7FFu) - 1023;
    const uint64_t frac = bits & ((1ull << 52) - 1ull);
    uint16_t out = sign;
    if (exp == 1024) {
        out |= uint16_t(0x7C00u | (frac ? 0x0200u : 0u));
    } else if (exp > 15) {
        out |= 0x7C00u;
    } else if (exp >= -14) {
        uint64_t m = frac >> 42;
        const uint64_t rem = frac & ((1ull << 42) - 1ull);
        const uint64_t half = 1ull << 41;
        if (rem > half || (rem == half && (m & 1ull))) ++m;
        int e16 = exp + 15;
        if (m == 1024ull) { m = 0; ++e16; }
        out |= (e16 >= 31) ? 0x7C00u : uint16_t((e16 << 10) | int(m));
    } else if (exp >= -25) {
        const int shift = 42 + (-14 - exp);
        const uint64_t sig = (1ull << 52) | frac;
        uint64_t m = sig >> shift;
        const uint64_t rem = sig & ((1ull << shift) - 1ull);
        const uint64_t half = 1ull << (shift - 1);
        if (rem > half || (rem == half && (m & 1ull))) ++m;
        out |= uint16_t(m);
    }
    __half h;
    std::memcpy(&h, &out, sizeof(h));
    return h;
}

std::vector<float> decode_u4h_host_fp16(const std::vector<uint8_t> & w4, const std::vector<__half2> & sm,
                                        int rows, int k) {
    std::vector<float> out(size_t(rows) * size_t(k));
    const int nb = k / 32;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t * bp = w4.data() + (size_t(r) * nb + size_t(b)) * 16u;
            const __half hs = __float2half_rn(__low2float(sm[size_t(r) * nb + size_t(b)]));
            const __half hm = __float2half_rn(__high2float(sm[size_t(r) * nb + size_t(b)]));
            for (int e = 0; e < 32; ++e) {
                const int grp = e / 16, ei = e % 16, u = ei / 4, j = ei % 4;
                const uint8_t byte = bp[grp * 8 + (u / 2) * 4 + j];
                const int q = (byte >> ((u % 2) * 4)) & 0xF;
                out[size_t(r) * k + b * 32 + e] = __half2float(fma_to_half(q, hs, hm));
            }
        }
    }
    return out;
}

std::vector<float> decode_k3_host_fp16(const std::vector<uint8_t> & w3, const std::vector<uint8_t> & kr,
                                       int rows, int k) {
    std::vector<float> out(size_t(rows) * size_t(k));
    const int nsb = k / 256;
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t * rec = kr.data() + (size_t(r) * nsb + size_t(sb)) * 20u;
            check(rec[18] == 0u && rec[19] == 0u, "k3 scale record padding zero");
            __half hd;
            std::memcpy(&hd, rec + 16, 2u);
            const float d = __half2float(hd);
            const uint8_t * wb = w3.data() + (size_t(r) * nsb + size_t(sb)) * 96u;
            for (int e = 0; e < 256; ++e) {
                const int j = e / 16;
                const float s = d * float(static_cast<int8_t>(rec[j]));
                const __half hs = __float2half_rn(s);
                const __half hm = __float2half_rn(-4.0f * s);
                const uint8_t * ob = wb + (e / 32) * 12;
                const int g = (e % 32) / 16, ei = e % 16, u = ei / 4, jj = ei % 4;
                const int lo = (ob[g * 4 + jj] >> (2 * u)) & 3;
                const int hi = (ob[8 + jj] >> (u + 4 * g)) & 1;
                const int code = lo | (hi << 2);
                out[size_t(r) * k + sb * 256 + e] = __half2float(fma_to_half(code, hs, hm));
            }
        }
    }
    return out;
}

uint32_t exact_cand_argmax(const std::vector<float> & exact_y, const std::vector<uint32_t> & ti, int V, int c) {
    float bv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (int j = 0; j < 16; ++j) {
        const uint32_t id = ti[size_t(c) * 16 + j];
        if (id == 0xffffffffu) continue;
        const float v = exact_y[size_t(c) * V + id];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    return bi;
}

void verify_topk16_col(const std::vector<float> & full_scores, const std::vector<float> & tv,
                       const std::vector<uint32_t> & ti, int V, int c) {
    std::vector<std::pair<float, uint32_t>> pairs(static_cast<size_t>(V));
    for (int r = 0; r < V; ++r) pairs[size_t(r)] = {full_scores[size_t(c) * V + r], uint32_t(r)};
    std::partial_sort(pairs.begin(), pairs.begin() + 17, pairs.end(), [](auto a, auto b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    for (int j = 0; j < 16; ++j) {
        const uint32_t id = ti[size_t(c) * 16 + j];
        const float val = tv[size_t(c) * 16 + j];
        check(id < uint32_t(V) && std::isfinite(val), "fast_head topk16 valid id/val");
        if (j > 0) {
            const float prev_v = tv[size_t(c) * 16 + j - 1];
            const uint32_t prev_i = ti[size_t(c) * 16 + j - 1];
            check(prev_v > val || (prev_v == val && prev_i < id), "fast_head topk16 descending order");
        }
        const float ref_v = full_scores[size_t(c) * V + id];
        const float tol = 5e-4f + 1e-5f * std::fabs(ref_v);
        check(std::fabs(val - ref_v) < tol, "fast_head topk16 WMMA score parity");
        check(std::fabs(val - pairs[size_t(j)].first) < tol, "fast_head topk16 WMMA rank value parity");
    }
    const float cutoff = pairs[16].first + 1e-3f + 2e-5f * std::fabs(pairs[16].first);
    for (int j = 0; j < 16; ++j) {
        if (pairs[size_t(j)].first > cutoff) {
            bool found = false;
            for (int k = 0; k < 16; ++k) found |= (ti[size_t(c) * 16 + k] == pairs[size_t(j)].second);
            check(found, "fast_head topk16 WMMA includes every unambiguous top-16 id");
        }
    }
}

// 1. CUDA quant_u4h_topk.cu FP16 weight-rounding parity (tie-breaking regression for U4H and K3).
// Row 0: exact 0.300048828125 (0x34CD). Row 1: 3 * 0.10003662109375 = 0.30010986328125 in FP32, which rounds to
// 0.300048828125 in FP16 -> exact tie -> lower row ID (row 0) MUST win across all widths.
void test_fp16_rounding_parity() {
    const int V = 32, H = 256, NC = 4;
    std::vector<__half> xh(size_t(NC) * H, __float2half_rn(0.0f));
    for (int c = 0; c < NC; ++c) xh[size_t(c) * H + 0] = __float2half_rn(1.0f);
    DevBuf<__half> d_x(xh.size());
    d_x.upload(xh);
    DevBuf<uint8_t> d_scr(tqllm_cuda::u4h_topk16_scratch_bytes(NC));
    DevBuf<float> d_tv(size_t(NC) * 16u);
    DevBuf<uint32_t> d_ti(size_t(NC) * 16u);

    {
        std::vector<uint8_t> w4(size_t(V) * (H / 2), 0u);
        std::vector<__half2> sm(size_t(V) * (H / 32), __floats2half2_rn(0.0f, 0.0f));
        w4[0] = 1u;
        sm[0] = __floats2half2_rn(0.300048828125f, 0.0f);
        w4[size_t(H / 2)] = 3u;
        sm[size_t(H / 32)] = __floats2half2_rn(0.10003662109375f, 0.0f);
        DevBuf<uint8_t> d_w4(w4.size());
        DevBuf<__half2> d_sm(sm.size());
        DevBuf<float> d_y(V);
        d_w4.upload(w4); d_sm.upload(sm);
        tqllm_cuda::u4h_matvec(d_w4.p, d_sm.p, d_x.p, d_y.p, V, H, 1, nullptr);
        for (int nc : {1, NC}) {
            tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
            ck(cudaDeviceSynchronize(), "u4h fp16 tie sync");
            const auto tv = d_tv.download();
            const auto ti = d_ti.download();
            for (int c = 0; c < nc; ++c) {
                check(ti[size_t(c) * 16 + 0] == 0u && ti[size_t(c) * 16 + 1] == 1u &&
                      tv[size_t(c) * 16 + 0] == 0.300048828125f && tv[size_t(c) * 16 + 1] == 0.300048828125f,
                      "u4h_topk16 FP16 rounding tie picks lower row 0");
            }
        }
        const auto y = d_y.download();
        check(y[0] == 0.300048828125f && y[1] == 0.300048828125f, "u4h_matvec FP16 rounding matches CUDA");
    }

    {
        std::vector<uint8_t> w3(size_t(V) * 96u, 0u);
        std::vector<uint8_t> kr(size_t(V) * 20u, 0u);
        auto set_k3_row = [&](int r, float d_val, int code0) {
            uint8_t * rec = kr.data() + size_t(r) * 20u;
            rec[0] = 1u;
            const __half hd = __float2half_rn(d_val);
            std::memcpy(rec + 16, &hd, 2u);
            uint32_t l0 = 0u, h_word = 0u;
            for (int i = 0; i < 16; ++i) {
                const uint32_t c = uint32_t(i == 0 ? code0 : 4);
                const int u = i >> 2, jj = i & 3;
                l0 |= (c & 3u) << (8 * jj + 2 * u);
                h_word |= (c >> 2) << (8 * jj + u);
            }
            uint8_t * ob = w3.data() + size_t(r) * 96u;
            std::memcpy(ob + 0, &l0, 4u);
            std::memcpy(ob + 8, &h_word, 4u);
        };
        set_k3_row(0, 0.300048828125f, 5);
        set_k3_row(1, 0.10003662109375f, 7);
        DevBuf<uint8_t> d_w3(w3.size()), d_kr(kr.size());
        DevBuf<float> d_y(V);
        d_w3.upload(w3); d_kr.upload(kr);
        tqllm_cuda::k3_matvec(d_w3.p, d_kr.p, d_x.p, d_y.p, V, H, 1, nullptr);
        for (int nc : {1, NC}) {
            tqllm_cuda::k3_topk16(d_w3.p, d_kr.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
            ck(cudaDeviceSynchronize(), "k3 fp16 tie sync");
            const auto tv = d_tv.download();
            const auto ti = d_ti.download();
            for (int c = 0; c < nc; ++c) {
                check(ti[size_t(c) * 16 + 0] == 0u && ti[size_t(c) * 16 + 1] == 1u &&
                      tv[size_t(c) * 16 + 0] == 0.300048828125f && tv[size_t(c) * 16 + 1] == 0.300048828125f,
                      "k3_topk16 FP16 rounding tie picks lower row 0");
            }
        }
        const auto y = d_y.download();
        check(y[0] == 0.300048828125f && y[1] == 0.300048828125f, "k3_matvec FP16 rounding matches CUDA");
    }
    std::printf("ok: fp16_rounding_parity (U4H + K3 CUDA tie-breaking exact)\n");
}

// 2. Cancellation batch-width invariance across nc = {1, 2, 8, 16, 17}:
// Row 16 has large cancelling terms across blocks (dim 0 = +93 * 1024, dim 64 = -93 * 1024 in K3, dim 288 tiny).
// Every batch width (including the singleton tail of nc=17) must produce bit-identical top-16 and final token.
void test_batch_width_invariance() {
    const int V = 32, H = 2048, MAX_C = 17;
    const int nblk_per_row = H / 256;
    std::vector<char> raw(size_t(V) * size_t(nblk_per_row) * 210u, 0);
    // Encode row 16 as a valid Q6_K row: dim 0 = 93 (q=31, sc=3, d=1), dim 64 = 90 (q=30, sc=3, d=1),
    // dim 65 = 93 (q=31, sc=3, d=1), dim 288 = ~0.01135 (block 1, el 32: q=31, sc=1, d=0.0003662109375).
    auto set_q6_el = [](uint8_t * blk, int el, int q_signed) {
        const int v = q_signed + 32;  // [0..63]
        const int h = el >> 7, q = (el & 127) >> 5, is = (el & 31) >> 4, l = is * 16 + (el & 15);
        uint8_t * ql = blk + h * 64 + ((q & 1) ? 32 : 0);
        uint8_t * qh = blk + 128 + h * 32;
        const int lo_sh = (q >= 2) ? 4 : 0, hi_sh = q * 2;
        ql[l] = uint8_t((ql[l] & ~(0xFu << lo_sh)) | ((v & 0xFu) << lo_sh));
        qh[l] = uint8_t((qh[l] & ~(3u << hi_sh)) | (((v >> 4) & 3u) << hi_sh));
    };
    auto zero_q6_block = [&](uint8_t * blk) {
        for (int e = 0; e < 256; ++e) set_q6_el(blk, e, 0);
    };
    for (int r = 0; r < V; ++r) {
        for (int sb = 0; sb < nblk_per_row; ++sb) {
            zero_q6_block(reinterpret_cast<uint8_t *>(raw.data()) + (size_t(r) * nblk_per_row + sb) * 210u);
        }
    }
    auto * r16_b0 = reinterpret_cast<uint8_t *>(raw.data()) + size_t(16) * nblk_per_row * 210u;
    const __half hd1 = __float2half_rn(1.0f);
    std::memcpy(r16_b0 + 208, &hd1, 2u);
    reinterpret_cast<int8_t *>(r16_b0 + 192)[0] = 3;
    reinterpret_cast<int8_t *>(r16_b0 + 192)[4] = 3;
    set_q6_el(r16_b0, 0, 31);
    set_q6_el(r16_b0, 64, 30);
    set_q6_el(r16_b0, 65, 31);
    auto * r16_b1 = r16_b0 + 210u;
    const __half hds = __float2half_rn(0.0003662109375f);
    std::memcpy(r16_b1 + 208, &hds, 2u);
    reinterpret_cast<int8_t *>(r16_b1 + 192)[2] = 1;
    set_q6_el(r16_b1, 32, 31);

    DevPool pool;
    const tqllm::WeightFormat * wf = tqllm::weight_format(tqllm::GGML_Q6_K);
    check(wf != nullptr, "Q6_K format");
    const tqllm::Mat mat = wf->load(raw, V, H, [&](const void * s, size_t b) { return pool.upload(s, b); }, nullptr);

    DevBuf<char> d_raw(raw.size());
    DevBuf<int8_t> d_w8(size_t(V) * H);
    DevBuf<__half> d_sc(size_t(V) * (H / 16));
    DevBuf<uint8_t> d_w3(size_t(V) * nblk_per_row * 96u), d_kr(size_t(V) * nblk_per_row * 20u);
    DevBuf<uint8_t> d_w4(size_t(V) * (H / 2));
    DevBuf<__half2> d_sm(size_t(V) * (H / 32));
    d_raw.upload(raw);
    tqllm_cuda::q6k_to_i8(d_raw.p, d_w8.p, d_sc.p, V, H, nullptr);
    tqllm_cuda::k3_from_i8h(d_w8.p, d_sc.p, d_w3.p, d_kr.p, int64_t(V) * H, nullptr);
    tqllm_cuda::u4h_from_i8h(d_w8.p, d_sc.p, d_w4.p, d_sm.p, int64_t(V) * H, nullptr);

    std::vector<__half> xh(size_t(MAX_C) * H, __float2half_rn(0.0f));
    for (int c = 0; c < MAX_C; ++c) {
        xh[size_t(c) * H + 0] = __float2half_rn(1024.0f);
        xh[size_t(c) * H + 64] = __float2half_rn(-1024.0f);
        xh[size_t(c) * H + 288] = __float2half_rn(0.125f);
    }
    DevBuf<__half> d_x(xh.size());
    d_x.upload(xh);
    DevBuf<uint8_t> d_scr(tqllm_cuda::u4h_topk16_scratch_bytes(MAX_C));
    DevBuf<float> d_tv(size_t(MAX_C) * 16u);
    DevBuf<uint32_t> d_ti(size_t(MAX_C) * 16u), d_out(MAX_C);

    for (bool use_k3 : {false, true}) {
        std::vector<float> ref_tv;
        std::vector<uint32_t> ref_ti;
        uint32_t ref_tok = 0xffffffffu;
        for (int nc : {1, 2, 8, 16, 17}) {
            d_out.upload(std::vector<uint32_t>(MAX_C, 0xdeadbeefu));
            if (use_k3) tqllm_cuda::k3_topk16(d_w3.p, d_kr.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
            else tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
            tqllm_cuda::k6_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                          false, d_x.p, d_ti.p, H, nc, d_out.p, nullptr, 7);
            ck(cudaDeviceSynchronize(), "batch invariance sync");
            const auto tv = d_tv.download();
            const auto ti = d_ti.download();
            const auto tok = d_out.download();
            if (nc == 1) {
                ref_tv.assign(tv.begin(), tv.begin() + 16);
                ref_ti.assign(ti.begin(), ti.begin() + 16);
                ref_tok = tok[0];
            } else {
                for (int c = 0; c < nc; ++c) {
                    check(std::memcmp(tv.data() + size_t(c) * 16, ref_tv.data(), 16 * sizeof(float)) == 0,
                          "batch-width invariance topk16 vals bit-exact");
                    check(std::memcmp(ti.data() + size_t(c) * 16, ref_ti.data(), 16 * sizeof(uint32_t)) == 0,
                          "batch-width invariance topk16 ids bit-exact");
                    check(tok[size_t(c)] == ref_tok, "batch-width invariance final token bit-exact");
                }
            }
            if (nc <= 16) {
                d_out.upload(std::vector<uint32_t>(MAX_C, 0xdeadbeefu));
                const int ncand = use_k3
                    ? tqllm_cuda::k3_topk16_chunks(d_w3.p, d_kr.p, d_x.p, V, H, nc, d_scr.p, nullptr, false)
                    : tqllm_cuda::u4h_topk16_chunks(d_w4.p, d_sm.p, d_x.p, V, H, nc, d_scr.p, nullptr, false);
                tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                                    false, d_x.p, d_scr.p, ncand, H, nc, d_out.p, nullptr, 7);
                ck(cudaDeviceSynchronize(), "batch invariance merge sync");
                const auto mtok = d_out.download();
                for (int c = 0; c < nc; ++c) check(mtok[size_t(c)] == ref_tok, "batch-width invariance merged token bit-exact");
            }
        }
    }
    std::printf("ok: batch_width_invariance (cancellation Q6_K/K3/U4H bit-exact across nc=1,2,8,16,17)\n");
}

// 3. Full conversion + matvec + topk16 + chunks + exact K6/K5 rescore + mixed-NaN drafter safety across Q6_K and Q5_K.
void test_q5k_q6k_pipeline() {
    for (bool is_q5 : {false, true}) {
        const int V = 1027, H = 512, MAX_C = 20;
        const int fmt = is_q5 ? 6 : 7;
        const uint32_t gguf_type = is_q5 ? tqllm::GGML_Q5_K : tqllm::GGML_Q6_K;
        const auto raw = is_q5 ? make_q5k_raw(V, H, 910) : make_q6k_raw(V, H, 900);

        std::vector<int8_t> ref_w8;
        std::vector<__half> ref_sc;
        if (is_q5) host_q5k_to_i8(raw, V, H, ref_w8, ref_sc);
        else host_q6k_to_i8(raw, V, H, ref_w8, ref_sc);

        std::vector<float> ggml_ref(size_t(V) * size_t(H));
        tqllm::dequantize_host(gguf_type, raw.data(), ggml_ref.data(), size_t(V) * size_t(H));

        DevPool pool;
        const tqllm::WeightFormat * wf = tqllm::weight_format(gguf_type);
        check(wf != nullptr, "weight_format for Q6_K/Q5_K");
        const tqllm::Mat mat = wf->load(raw, V, H, [&](const void * s, size_t b) { return pool.upload(s, b); }, nullptr);

        DevBuf<char> d_raw(raw.size());
        DevBuf<int8_t> d_w8(size_t(V) * H);
        DevBuf<__half> d_sc(size_t(V) * (H / 16));
        DevBuf<uint8_t> d_w3(size_t(V) * (H / 256) * 96u), d_kr(size_t(V) * (H / 256) * 20u);
        DevBuf<uint8_t> d_w4(size_t(V) * (H / 2));
        DevBuf<__half2> d_sm(size_t(V) * (H / 32));
        d_raw.upload(raw);

        if (is_q5) tqllm_cuda::q5k_to_i8(d_raw.p, d_w8.p, d_sc.p, V, H, nullptr);
        else tqllm_cuda::q6k_to_i8(d_raw.p, d_w8.p, d_sc.p, V, H, nullptr);
        tqllm_cuda::k3_from_i8h(d_w8.p, d_sc.p, d_w3.p, d_kr.p, int64_t(V) * H, nullptr);
        tqllm_cuda::u4h_from_i8h(d_w8.p, d_sc.p, d_w4.p, d_sm.p, int64_t(V) * H, nullptr);
        ck(cudaDeviceSynchronize(), "fast_head convert sync");

        const auto got_w8 = d_w8.download();
        const auto got_sc = d_sc.download();
        if (!is_q5) {
            check(got_w8 == ref_w8, "q6k_to_i8 w8 bit-exact vs independent host oracle");
            check(std::memcmp(got_sc.data(), ref_sc.data(), ref_sc.size() * sizeof(__half)) == 0,
                  "q6k_to_i8 sc bit-exact vs independent host oracle");
        } else {
            check(std::memcmp(got_sc.data(), ref_sc.data(), ref_sc.size() * sizeof(__half)) == 0,
                  "q5k_to_i8 sc bit-exact vs independent host oracle");
            int max_qdiff = 0;
            for (size_t i = 0; i < got_w8.size(); ++i) {
                max_qdiff = std::max(max_qdiff, std::abs(int(got_w8[i]) - int(ref_w8[i])));
                const float st = __half2float(got_sc[i / 16]);
                const float g = float(got_w8[i]) * st;
                check(std::fabs(g - ggml_ref[i]) <= 0.55f * st + 1e-4f, "q5k_to_i8 dequant within 0.55 LSB of dequantize_host");
            }
            check(max_qdiff <= 1, "q5k_to_i8 int8 diff <= 1 vs host oracle");
        }

        const auto h_w4 = d_w4.download();
        const auto h_sm = d_sm.download();
        const auto h_w3 = d_w3.download();
        const auto h_kr = d_kr.download();
        const auto u4_cpu = decode_u4h_host_fp16(h_w4, h_sm, V, H);
        const auto k3_cpu = decode_k3_host_fp16(h_w3, h_kr, V, H);
        double u4_dot = 0.0, k3_dot = 0.0, ref_n2 = 0.0, u4_n2 = 0.0, k3_n2 = 0.0;
        for (size_t i = 0; i < ggml_ref.size(); ++i) {
            const double rv = ggml_ref[i], uv = u4_cpu[i], kv = k3_cpu[i];
            u4_dot += rv * uv; k3_dot += rv * kv;
            ref_n2 += rv * rv; u4_n2 += uv * uv; k3_n2 += kv * kv;
        }
        check(u4_dot / std::sqrt(ref_n2 * u4_n2) > 0.995, "u4h_from_i8h cosine vs GGML dequantize_host");
        check(k3_dot / std::sqrt(ref_n2 * k3_n2) > 0.985, "k3_from_i8h cosine vs GGML dequantize_host");

        auto xf = rand_vec(size_t(MAX_C) * H, is_q5 ? 921 : 911, 0.25f);
        std::vector<__half> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half_rn(xf[i]);
        DevBuf<__half> d_x(xh.size());
        d_x.upload(xh);

        DevBuf<float> d_u4_y(size_t(MAX_C) * V), d_k3_y(size_t(MAX_C) * V), d_ref_y(size_t(MAX_C) * V);
        tqllm_cuda::u4h_matvec(d_w4.p, d_sm.p, d_x.p, d_u4_y.p, V, H, MAX_C, nullptr);
        tqllm_cuda::k3_matvec(d_w3.p, d_kr.p, d_x.p, d_k3_y.p, V, H, MAX_C, nullptr);
        mat.fmt->matvec_f32(mat, d_x.p, d_ref_y.p, MAX_C, nullptr);
        ck(cudaDeviceSynchronize(), "fast_head matvec sync");

        const auto got_u4 = d_u4_y.download();
        const auto got_k3 = d_k3_y.download();
        const auto exact_y = d_ref_y.download();
        float u4_err = 0.0f, k3_err = 0.0f;
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 64; ++r) {
                float ref_u4 = 0.0f, ref_k3 = 0.0f;
                for (int j = 0; j < H; ++j) {
                    const float xv = __half2float(xh[size_t(c) * H + j]);
                    ref_u4 += u4_cpu[size_t(r) * H + j] * xv;
                    ref_k3 += k3_cpu[size_t(r) * H + j] * xv;
                }
                accum_err(u4_err, got_u4[size_t(c) * V + r], ref_u4, "u4h_matvec");
                accum_err(k3_err, got_k3[size_t(c) * V + r], ref_k3, "k3_matvec");
            }
        }
        check(u4_err < 1e-4f, "u4h_matvec FP16-rounded parity");
        check(k3_err < 1e-4f, "k3_matvec FP16-rounded parity");

        const size_t scr_bytes = tqllm_cuda::u4h_topk16_scratch_bytes(MAX_C);
        check(scr_bytes >= size_t(16) * 256u * 16u * 8u, "u4h_topk16_scratch_bytes size");
        DevBuf<uint8_t> d_scr(scr_bytes);
        DevBuf<float> d_tv(size_t(MAX_C) * 16u);
        DevBuf<uint32_t> d_ti(size_t(MAX_C) * 16u), d_out(MAX_C);

        for (int nc : {1, 2, 4, 7, 8, 12, 16, 17, 20}) {
            for (bool use_k3 : {false, true}) {
                const auto & full_scores = use_k3 ? got_k3 : got_u4;
                d_out.upload(std::vector<uint32_t>(MAX_C, 0xdeadbeefu));
                if (use_k3) {
                    tqllm_cuda::k3_topk16(d_w3.p, d_kr.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
                } else {
                    tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
                }
                tqllm_cuda::k6_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                              false, d_x.p, d_ti.p, H, nc, d_out.p, nullptr, fmt);
                ck(cudaDeviceSynchronize(), "fast_head topk16 + rescore sync");
                const auto tv = d_tv.download();
                const auto ti = d_ti.download();
                const auto amax = d_out.download();

                for (int c = 0; c < nc; ++c) {
                    verify_topk16_col(full_scores, tv, ti, V, c);
                    check(amax[size_t(c)] == exact_cand_argmax(exact_y, ti, V, c),
                          "k6_rescore_argmax exact parity vs full matvec");
                }

                if (nc <= 16) {
                    // Poison d_out before merged launch so a no-op kernel cannot pass.
                    d_out.upload(std::vector<uint32_t>(MAX_C, 0xbadc0de0u));
                    const int ncand = use_k3
                        ? tqllm_cuda::k3_topk16_chunks(d_w3.p, d_kr.p, d_x.p, V, H, nc, d_scr.p, nullptr, false)
                        : tqllm_cuda::u4h_topk16_chunks(d_w4.p, d_sm.p, d_x.p, V, H, nc, d_scr.p, nullptr, false);
                    tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                                        false, d_x.p, d_scr.p, ncand, H, nc, d_out.p, nullptr, fmt);
                    ck(cudaDeviceSynchronize(), "fast_head merge_rescore sync");
                    const auto amax_m = d_out.download();
                    for (int c = 0; c < nc; ++c) {
                        check(amax_m[size_t(c)] == amax[size_t(c)], "k6_merge_rescore_argmax exact parity vs rescore");
                    }
                }
            }
        }

        if (!is_q5) {
            const int small_v = 5;
            d_out.upload(std::vector<uint32_t>(MAX_C, 0xbadc0de0u));
            const int ncand = tqllm_cuda::k3_topk16_chunks(d_w3.p, d_kr.p, d_x.p, small_v, H, 2, d_scr.p, nullptr, false);
            tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                                false, d_x.p, d_scr.p, ncand, H, 2, d_out.p, nullptr, fmt);
            tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_x.p, small_v, H, 2, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
            ck(cudaDeviceSynchronize(), "fast_head small_v sync");
            const auto ti_s = d_ti.download();
            const auto out_s = d_out.download();
            for (int c = 0; c < 2; ++c) {
                for (int j = small_v; j < 16; ++j) check(ti_s[size_t(c) * 16 + j] == 0xffffffffu, "small_v empty slots");
                float bv = -INFINITY;
                uint32_t bi = 0xffffffffu;
                for (int r = 0; r < small_v; ++r) {
                    const float v = exact_y[size_t(c) * V + r];
                    if (v > bv || (v == bv && uint32_t(r) < bi)) { bv = v; bi = uint32_t(r); }
                }
                check(out_s[size_t(c)] == bi, "small_v merge_rescore exact winner");
            }

            // End-to-end mixed-NaN-column drafter regression:
            // u4h_topk16 (col 0 valid, col 1 all-NaN -> 0xffffffffu, col 2 valid) -> map_ids -> dflash_lattice
            // -> dflash_chain / dflash_chain_coupled / dflash_tree must not fault and must never output 0xffffffffu.
            {
                const int B = 4, NHEAD = 3, RANK = 32;
                std::vector<__half> mix_x(size_t(NHEAD) * H);
                for (int j = 0; j < H; ++j) {
                    mix_x[0 * H + j] = xh[0 * H + j];
                    mix_x[1 * H + j] = __float2half_rn(std::numeric_limits<float>::quiet_NaN());
                    mix_x[2 * H + j] = xh[1 * H + j];
                }
                DevBuf<__half> d_mx(mix_x.size());
                d_mx.upload(mix_x);
                DevBuf<float> d_mvals(size_t(B) * 16u);
                DevBuf<uint32_t> d_midx(size_t(B) * 16u), d_smap(V);
                std::vector<uint32_t> smap(V);
                for (int r = 0; r < V; ++r) smap[size_t(r)] = uint32_t(r);
                d_smap.upload(smap);
                d_mvals.upload(std::vector<float>(size_t(B) * 16u, 0.0f));
                d_midx.upload(std::vector<uint32_t>(size_t(B) * 16u, 0u));

                tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_mx.p, V, H, NHEAD,
                                       d_mvals.p + 16, d_midx.p + 16, d_scr.p, nullptr, false);
                tqllm_cuda::k6_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                              false, d_mx.p, d_midx.p + 16, H, NHEAD, d_out.p, nullptr, fmt);
                ck(cudaDeviceSynchronize(), "mixed-NaN topk16+rescore sync");
                const auto pre_idx = d_midx.download();
                const auto pre_out = d_out.download();
                for (int j = 0; j < 16; ++j) {
                    check(pre_idx[16 + j] < uint32_t(V), "mixed-NaN valid col 0 ids");
                    check(pre_idx[32 + j] == 0xffffffffu, "mixed-NaN all-NaN col 1 produces 0xffffffffu");
                    check(pre_idx[48 + j] < uint32_t(V), "mixed-NaN valid col 2 ids");
                }
                check(pre_out[1] == 0xffffffffu, "k6_rescore_argmax all-NaN column returns 0xffffffffu");

                tqllm_cuda::map_ids(d_midx.p + 16, d_smap.p, NHEAD * 16, nullptr);
                std::vector<__nv_bfloat16> h_gate(size_t(B) * RANK, __float2bfloat16_rn(0.1f));
                std::vector<__nv_bfloat16> h_sel(size_t(V) * RANK, __float2bfloat16_rn(0.05f));
                DevBuf<__nv_bfloat16> d_gate(h_gate.size()), d_sel(h_sel.size());
                DevBuf<float> d_score(size_t(B) * 256u);
                DevBuf<uint32_t> d_anchor(1), d_tok(NHEAD), d_ttok(8), d_ctok(8);
                DevBuf<int> d_par(8), d_dep(8);
                d_gate.upload(h_gate); d_sel.upload(h_sel); d_anchor.upload({3u});
                tqllm_cuda::dflash_lattice(d_midx.p, d_mvals.p, d_gate.p, RANK,
                                           tqllm_cuda::SelTable{d_sel.p, false}, tqllm_cuda::SelTable{d_sel.p, false},
                                           3u, B, RANK, d_score.p, nullptr);
                d_tok.upload(std::vector<uint32_t>(NHEAD, 0xbadc0de0u));
                tqllm_cuda::dflash_chain(d_midx.p, d_score.p, NHEAD, d_tok.p, nullptr);
                ck(cudaDeviceSynchronize(), "mixed-NaN lattice+chain sync");
                const auto c_tok = d_tok.download();
                check(c_tok[0] < uint32_t(V) && c_tok[1] == 0u && c_tok[2] < uint32_t(V),
                      "mixed-NaN dflash_chain stays in-range (no 0xffffffffu)");

                d_tok.upload(std::vector<uint32_t>(NHEAD, 0xbadc0de0u));
                tqllm_cuda::dflash_chain_coupled(d_midx.p, d_score.p, NHEAD, d_tok.p, 42ull, 0u, 1.0f, -10.0f, nullptr);
                d_ttok.upload(std::vector<uint32_t>(8, 0xbadc0de0u));
                d_par.upload(std::vector<int>(8, 0x12345678));
                d_dep.upload(std::vector<int>(8, 0x12345678));
                d_ctok.upload(std::vector<uint32_t>(8, 0xbadc0de0u));
                tqllm_cuda::dflash_tree(d_midx.p, d_score.p, d_anchor.p, B, NHEAD, d_ttok.p, d_par.p, d_dep.p,
                                        nullptr, 1.0f, 0.0f, nullptr, d_ctok.p, nullptr);
                ck(cudaDeviceSynchronize(), "mixed-NaN coupled+tree sync");
                const auto cc_tok = d_tok.download();
                const auto t_tok = d_ttok.download();
                const auto t_par = d_par.download();
                const auto t_dep = d_dep.download();
                const auto tc_tok = d_ctok.download();
                check(cc_tok[0] < uint32_t(V) && cc_tok[1] == 0u && cc_tok[2] < uint32_t(V),
                      "mixed-NaN dflash_chain_coupled stays in-range");
                for (int i = 0; i <= NHEAD; ++i) {
                    check(t_tok[size_t(i)] < uint32_t(V), "mixed-NaN dflash_tree valid tok");
                    check(i == 0 ? t_par[0] == -1 : (t_par[size_t(i)] >= 0 && t_par[size_t(i)] < i),
                          "mixed-NaN dflash_tree valid parent");
                    check(tc_tok[size_t(i)] < uint32_t(V), "mixed-NaN dflash_tree chain_tok valid");
                }
                tqllm_cuda::TreeNoise tn{};
                tn.seed = 42ull; tn.base = 0u; tn.inv_temp = 1.0f; tn.log_cut = -10.0f; tn.on = true;
                d_ttok.upload(std::vector<uint32_t>(8, 0xbadc0de0u));
                d_par.upload(std::vector<int>(8, 0x12345678));
                d_dep.upload(std::vector<int>(8, 0x12345678));
                d_ctok.upload(std::vector<uint32_t>(8, 0xbadc0de0u));
                tqllm_cuda::dflash_tree(d_midx.p, d_score.p, d_anchor.p, B, NHEAD, d_ttok.p, d_par.p, d_dep.p,
                                        nullptr, 1.0f, 0.0f, nullptr, d_ctok.p, nullptr, tn);
                ck(cudaDeviceSynchronize(), "mixed-NaN noisy tree sync");
                const auto nt_tok = d_ttok.download();
                const auto nt_par = d_par.download();
                const auto ntc_tok = d_ctok.download();
                for (int i = 0; i <= NHEAD; ++i) {
                    check(nt_tok[size_t(i)] < uint32_t(V), "mixed-NaN noisy dflash_tree valid tok");
                    check(i == 0 ? nt_par[0] == -1 : (nt_par[size_t(i)] >= 0 && nt_par[size_t(i)] < i),
                          "mixed-NaN noisy dflash_tree valid parent");
                    check(ntc_tok[size_t(i)] < uint32_t(V), "mixed-NaN noisy dflash_tree chain_tok valid");
                }

                // Empty FIRST candidate row (depth 1 all-NaN) with poisoned tok/par/chain buffers:
                // tree must initialize padding nodes to (tok=0, par=0, dep=-1) and zero-fill chain_tok/chain_prob.
                auto x_first_nan = xh;
                x_first_nan.resize(size_t(NHEAD) * H);
                for (int j = 0; j < H; ++j) x_first_nan[size_t(j)] = __float2half_rn(std::numeric_limits<float>::quiet_NaN());
                d_mx.upload(x_first_nan);
                tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_mx.p, V, H, NHEAD, d_mvals.p + 16, d_midx.p + 16, d_scr.p, nullptr, false);
                tqllm_cuda::map_ids(d_midx.p + 16, d_smap.p, NHEAD * 16, nullptr);
                tqllm_cuda::dflash_lattice(d_midx.p, d_mvals.p, d_gate.p, RANK,
                                           tqllm_cuda::SelTable{d_sel.p, false}, tqllm_cuda::SelTable{d_sel.p, false},
                                           3u, B, RANK, d_score.p, nullptr);
                DevBuf<float> d_cprob(8);
                for (bool noisy : {false, true}) {
                    d_ttok.upload(std::vector<uint32_t>(8, 0xbadc0de0u));
                    d_par.upload(std::vector<int>(8, 0x12345678));
                    d_dep.upload(std::vector<int>(8, 0x12345678));
                    d_ctok.upload(std::vector<uint32_t>(8, 0xbadc0de0u));
                    d_cprob.upload(std::vector<float>(8, -555.0f));
                    tqllm_cuda::TreeNoise t0{};
                    if (noisy) { t0.seed = 42ull; t0.base = 0u; t0.inv_temp = 1.0f; t0.log_cut = -10.0f; t0.on = true; }
                    tqllm_cuda::dflash_tree(d_midx.p, d_score.p, d_anchor.p, B, NHEAD, d_ttok.p, d_par.p, d_dep.p,
                                            nullptr, 1.0f, 0.0f, nullptr, d_ctok.p, d_cprob.p, t0);
                    ck(cudaDeviceSynchronize(), "empty-first-row tree sync");
                    const auto et = d_ttok.download();
                    const auto ep = d_par.download();
                    const auto ed = d_dep.download();
                    const auto ect = d_ctok.download();
                    const auto ecp = d_cprob.download();
                    check(et[0] == 3u && ep[0] == -1 && ed[0] == 0 && ect[0] == 3u && ecp[0] == 1.0f,
                          "empty-first-row tree root intact");
                    for (int i = 1; i <= NHEAD; ++i) {
                        check(et[size_t(i)] == 0u && ep[size_t(i)] == 0 && ed[size_t(i)] == -1,
                              "empty-first-row tree pads unused nodes (tok=0, par=0, dep=-1)");
                        check(ect[size_t(i)] == 0u && ecp[size_t(i)] == 0.0f,
                              "empty-first-row tree zero-fills chain outputs");
                    }
                }

                // Valid candidates excluded by log_cut > 0 must retain chain canaries (matching tests/dflash_tree.cu).
                constexpr uint32_t kCanaryU = 0xCAFEBABEu;
                constexpr float kCanaryF = -555.0f;
                d_mx.upload(std::vector<__half>(xh.begin(), xh.begin() + size_t(NHEAD) * H));
                tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_mx.p, V, H, NHEAD, d_mvals.p + 16, d_midx.p + 16, d_scr.p, nullptr, false);
                tqllm_cuda::dflash_lattice(d_midx.p, d_mvals.p, d_gate.p, RANK,
                                           tqllm_cuda::SelTable{d_sel.p, false}, tqllm_cuda::SelTable{d_sel.p, false},
                                           3u, B, RANK, d_score.p, nullptr);
                d_ctok.upload(std::vector<uint32_t>(8, kCanaryU));
                d_cprob.upload(std::vector<float>(8, kCanaryF));
                const tqllm_cuda::TreeNoise all_cut{12345ull, 7u, 1.0f, +1.0f, true};
                tqllm_cuda::dflash_tree(d_midx.p, d_score.p, d_anchor.p, B, NHEAD, d_ttok.p, d_par.p, d_dep.p,
                                        nullptr, 0.75f, 0.0f, nullptr, d_ctok.p, d_cprob.p, all_cut);
                ck(cudaDeviceSynchronize(), "all-cut canary tree sync");
                const auto act = d_ctok.download();
                const auto acp = d_cprob.download();
                const auto acd = d_dep.download();
                check(acd[0] == 0 && acd[1] == -1 && act[0] == 3u && act[1] == kCanaryU && acp[1] == kCanaryF,
                      "log_cut > 0 retains chain canaries when valid candidates exist");

                // Valid IDs with all-NaN lattice scores on greedy path must still write first valid ID with prob 0.
                const auto valid_ids = d_midx.download();
                d_score.upload(std::vector<float>(size_t(B) * 256u, std::numeric_limits<float>::quiet_NaN()));
                d_ctok.upload(std::vector<uint32_t>(8, kCanaryU));
                d_cprob.upload(std::vector<float>(8, kCanaryF));
                tqllm_cuda::dflash_tree(d_midx.p, d_score.p, d_anchor.p, B, NHEAD, d_ttok.p, d_par.p, d_dep.p,
                                        nullptr, 1.0f, 0.0f, nullptr, d_ctok.p, d_cprob.p);
                ck(cudaDeviceSynchronize(), "greedy valid-ids all-NaN score sync");
                const auto nct = d_ctok.download();
                const auto ncp = d_cprob.download();
                check(nct[0] == 3u && ncp[0] == 1.0f, "greedy valid-ids all-NaN chain root intact");
                for (int d = 1; d <= NHEAD; ++d) {
                    check(nct[size_t(d)] == valid_ids[size_t(d) * 16u] && ncp[size_t(d)] == 0.0f,
                          "greedy valid-ids all-NaN writes first valid ID with prob 0");
                }
            }

            // Pinned host pointers must be rejected by require_device_memory on PCIe GPUs (non-coherent host memory).
            if (!tqllm_cuda::host_memory_coherent()) {
                void * pinned = nullptr;
                ck(cudaMallocHost(&pinned, 4096), "pinned host alloc");
                expect_throw([&] { tqllm_cuda::q5k_to_i8(pinned, d_w8.p, d_sc.p, 1, 256, nullptr); }, "q5k_to_i8 rejects pinned host");
                expect_throw([&] { tqllm_cuda::q6k_to_i8(pinned, d_w8.p, d_sc.p, 1, 256, nullptr); }, "q6k_to_i8 rejects pinned host");
                expect_throw([&] { tqllm_cuda::k3_from_i8h(static_cast<const int8_t *>(pinned), d_sc.p, d_w3.p, d_kr.p, 256, nullptr); }, "k3_from_i8h rejects pinned host");
                expect_throw([&] { tqllm_cuda::u4h_from_i8h(static_cast<const int8_t *>(pinned), d_sc.p, d_w4.p, d_sm.p, 256, nullptr); }, "u4h_from_i8h rejects pinned host");
                ck(cudaFreeHost(pinned), "pinned host free");
            }

            // Fail-closed on tiled == true.
            DevBuf<uint32_t> d_cand16(16), d_tmp_out(1);
            d_cand16.upload(std::vector<uint32_t>(16, 0u));
            expect_throw([&] { tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_x.p, V, H, 1, d_tv.p, d_ti.p, d_scr.p, nullptr, true); }, "u4h_topk16 tiled throws");
            expect_throw([&] { tqllm_cuda::k3_topk16(d_w3.p, d_kr.p, d_x.p, V, H, 1, d_tv.p, d_ti.p, d_scr.p, nullptr, true); }, "k3_topk16 tiled throws");
            expect_throw([&] { tqllm_cuda::u4h_topk16_chunks(d_w4.p, d_sm.p, d_x.p, V, H, 1, d_scr.p, nullptr, true); }, "u4h_topk16_chunks tiled throws");
            expect_throw([&] { tqllm_cuda::k3_topk16_chunks(d_w3.p, d_kr.p, d_x.p, V, H, 1, d_scr.p, nullptr, true); }, "k3_topk16_chunks tiled throws");
            expect_throw([&] { tqllm_cuda::k6_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux), true, d_x.p, d_cand16.p, H, 1, d_tmp_out.p, nullptr, 7); }, "k6_rescore_argmax tiled throws");
            expect_throw([&] { tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux), true, d_x.p, d_scr.p, 16, H, 1, d_tmp_out.p, nullptr, 7); }, "k6_merge_rescore_argmax tiled throws");

            // HIP graph capture & 2 replays with mutated inputs, checking outputs of BOTH replays.
            const int GN = 8;
            std::vector<__half> gx1(xh.begin(), xh.begin() + size_t(GN) * H);
            auto gx2f = rand_vec(size_t(GN) * H, 977, 0.25f);
            std::vector<__half> gx2(size_t(GN) * H);
            for (size_t i = 0; i < gx2.size(); ++i) gx2[i] = __float2half_rn(gx2f[i]);
            DevBuf<__half> d_gx(gx1.size());
            DevBuf<float> d_gy(size_t(GN) * V), d_gu4(size_t(GN) * V);
            d_gx.upload(gx1);

            cudaStream_t gs = nullptr;
            ck(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking), "fast_head graph stream");
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal), "fast_head begin capture");
            const int gnc = tqllm_cuda::k3_topk16_chunks(d_w3.p, d_kr.p, d_gx.p, V, H, GN, d_scr.p, gs, false);
            tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                                false, d_gx.p, d_scr.p, gnc, H, GN, d_out.p, gs, 7);
            tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_gx.p, V, H, GN, d_tv.p, d_ti.p, d_scr.p, gs, false);
            ck(cudaStreamEndCapture(gs, &gr), "fast_head end capture");
            ck(cudaGraphInstantiate(&gx, gr, 0), "fast_head instantiate");

            for (int rep = 0; rep < 2; ++rep) {
                if (rep == 1) d_gx.upload(gx2);
                d_out.upload(std::vector<uint32_t>(MAX_C, 0xbadc0de0u));
                ck(cudaGraphLaunch(gx, gs), "fast_head graph launch");
                ck(cudaStreamSynchronize(gs), "fast_head graph sync");
                const auto g_out = d_out.download();
                const auto g_tv = d_tv.download();
                const auto g_ti = d_ti.download();
                tqllm_cuda::u4h_matvec(d_w4.p, d_sm.p, d_gx.p, d_gu4.p, V, H, GN, nullptr);
                tqllm_cuda::k3_topk16(d_w3.p, d_kr.p, d_gx.p, V, H, GN, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
                mat.fmt->matvec_f32(mat, d_gx.p, d_gy.p, GN, nullptr);
                ck(cudaDeviceSynchronize(), "fast_head graph ref sync");
                const auto ref_u4 = d_gu4.download();
                const auto ref_k3i = d_ti.download();
                const auto ref_k6 = d_gy.download();
                for (int c = 0; c < GN; ++c) {
                    verify_topk16_col(ref_u4, g_tv, g_ti, V, c);
                    check(g_out[size_t(c)] == exact_cand_argmax(ref_k6, ref_k3i, V, c),
                          "fast_head graph k3+k6 merge_rescore exact winner");
                }
            }
            ck(cudaGraphExecDestroy(gx), "fast_head exec destroy");
            ck(cudaGraphDestroy(gr), "fast_head graph destroy");
            ck(cudaStreamDestroy(gs), "fast_head stream destroy");
        }
    }
    std::printf("ok: q5k_q6k_pipeline (independent oracle + U4H/K3 + exact K6/K5 rescore + mixed-NaN drafter + graph)\n");
}

// 4. Multi-tile per-CTA persistent WMMA top-16 retention & eviction (V = 16417 > 2 * 256 * 32 = 16384 -> every CTA
//    executes >= 2 outer tiles across 48/64/96-CU GPUs), planting deterministic early winners (must be retained) AND
//    late winners on later tiles of the same CTA (must evict intermediate rows), at both H = 2048 and H = 4096.
void test_multitile_wmma_eviction() {
    for (int H : {2048, 4096}) {
        const int V = 16417, NC = 16;
        const auto raw = make_q6k_raw(V, H, H == 2048 ? 950 : 960);

        DevPool pool;
        const tqllm::WeightFormat * wf = tqllm::weight_format(tqllm::GGML_Q6_K);
        check(wf != nullptr, "Q6_K format");
        const tqllm::Mat mat = wf->load(raw, V, H, [&](const void * s, size_t b) { return pool.upload(s, b); }, nullptr);

        DevBuf<char> d_raw(raw.size());
        DevBuf<int8_t> d_w8(size_t(V) * H);
        DevBuf<__half> d_sc(size_t(V) * (H / 16));
        DevBuf<uint8_t> d_w3(size_t(V) * (H / 256) * 96u), d_kr(size_t(V) * (H / 256) * 20u);
        DevBuf<uint8_t> d_w4(size_t(V) * (H / 2));
        DevBuf<__half2> d_sm(size_t(V) * (H / 32));
        d_raw.upload(raw);
        tqllm_cuda::q6k_to_i8(d_raw.p, d_w8.p, d_sc.p, V, H, nullptr);
        tqllm_cuda::k3_from_i8h(d_w8.p, d_sc.p, d_w3.p, d_kr.p, int64_t(V) * H, nullptr);
        tqllm_cuda::u4h_from_i8h(d_w8.p, d_sc.p, d_w4.p, d_sm.p, int64_t(V) * H, nullptr);
        ck(cudaDeviceSynchronize(), "multitile convert sync");

        // Plant deterministic positive early winners (rows 0..7, tile 0) and late winners (rows V-8..V-1, last tile)
        // with unit-positive codes in block 0 so x[0..15] > 0 forces both retention across tiles AND late eviction.
        auto h_w4 = d_w4.download();
        auto h_sm = d_sm.download();
        auto h_w3 = d_w3.download();
        auto h_kr = d_kr.download();
        const int nb32 = H / 32, nsb = H / 256;
        auto plant_row = [&](int r, float mag_u4, float mag_k3) {
            // Exact binary16 weights in block 0 so WMMA (FP16-rounded) and FP32 matvec agree to < 5e-4.
            std::memset(h_w4.data() + size_t(r) * (H / 2), 0xFF, 16u);  // code 15 in block 0
            h_sm[size_t(r) * nb32] = __floats2half2_rn(mag_u4, 0.0f);
            uint8_t * ob = h_w3.data() + size_t(r) * nsb * 96u;
            std::memset(ob, 0xFF, 12u);                                 // code 7 (q=+3) in first 32 elems
            uint8_t * rec = h_kr.data() + size_t(r) * nsb * 20u;
            std::memset(rec, 0, 16u);                                   // clear subblocks 2..15 of sb 0
            rec[0] = 16u;
            rec[1] = 16u;
            const __half hd = __float2half_rn(mag_k3);
            std::memcpy(rec + 16, &hd, 2u);
        };
        for (int i = 0; i < 8; ++i) {
            plant_row(i, 1.0f + 0.25f * float(i), 0.5f + 0.125f * float(i));        // early tile 0 winners (480..1320 / 768..2112)
            plant_row(V - 8 + i, 3.0f + 0.25f * float(i), 1.5f + 0.125f * float(i)); // late tile winners (1440..2280 / 2304..3648)
        }
        d_w4.upload(h_w4); d_sm.upload(h_sm); d_w3.upload(h_w3); d_kr.upload(h_kr);

        auto xf = rand_vec(size_t(NC) * H, H == 2048 ? 951 : 961, 0.05f);
        std::vector<__half> xh(xf.size());
        for (int c = 0; c < NC; ++c) {
            for (int j = 0; j < H; ++j) xh[size_t(c) * H + j] = __float2half_rn(j < 32 ? 1.0f : xf[size_t(c) * H + j]);
        }
        DevBuf<__half> d_x(xh.size());
        d_x.upload(xh);

        DevBuf<float> d_u4_y(size_t(NC) * V), d_k3_y(size_t(NC) * V), d_k6_y(size_t(NC) * V);
        DevBuf<uint8_t> d_scr(tqllm_cuda::u4h_topk16_scratch_bytes(NC));
        DevBuf<float> d_tv(size_t(NC) * 16u);
        DevBuf<uint32_t> d_ti(size_t(NC) * 16u), d_out(NC);

        tqllm_cuda::u4h_matvec(d_w4.p, d_sm.p, d_x.p, d_u4_y.p, V, H, NC, nullptr);
        tqllm_cuda::k3_matvec(d_w3.p, d_kr.p, d_x.p, d_k3_y.p, V, H, NC, nullptr);
        mat.fmt->matvec_f32(mat, d_x.p, d_k6_y.p, NC, nullptr);
        ck(cudaDeviceSynchronize(), "multitile matvec sync");
        const auto u4_y = d_u4_y.download();
        const auto k3_y = d_k3_y.download();
        const auto k6_y = d_k6_y.download();

        for (int nc : {1, NC}) {
            for (bool use_k3 : {false, true}) {
                const auto & scores = use_k3 ? k3_y : u4_y;
                d_out.upload(std::vector<uint32_t>(NC, 0xbadc0de0u));
                if (use_k3) {
                    tqllm_cuda::k3_topk16(d_w3.p, d_kr.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
                } else {
                    tqllm_cuda::u4h_topk16(d_w4.p, d_sm.p, d_x.p, V, H, nc, d_tv.p, d_ti.p, d_scr.p, nullptr, false);
                }
                const int ncand = use_k3
                    ? tqllm_cuda::k3_topk16_chunks(d_w3.p, d_kr.p, d_x.p, V, H, nc, d_scr.p, nullptr, false)
                    : tqllm_cuda::u4h_topk16_chunks(d_w4.p, d_sm.p, d_x.p, V, H, nc, d_scr.p, nullptr, false);
                tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(mat.p), static_cast<const uint8_t *>(mat.aux),
                                                    false, d_x.p, d_scr.p, ncand, H, nc, d_out.p, nullptr, 7);
                ck(cudaDeviceSynchronize(), "multitile topk16+rescore sync");
                const auto tv = d_tv.download();
                const auto ti = d_ti.download();
                const auto amax = d_out.download();

                for (int c = 0; c < nc; ++c) {
                    verify_topk16_col(scores, tv, ti, V, c);
                    // Both the 8 early winners [0..7] and the 8 late winners [V-8..V-1] must occupy the top-16.
                    for (int j = 0; j < 8; ++j) {
                        check(ti[size_t(c) * 16 + j] == uint32_t(V - 1 - j), "multitile late winner evicted into top-8");
                        check(ti[size_t(c) * 16 + 8 + j] == uint32_t(7 - j), "multitile early winner retained in ranks 8..15");
                    }
                    check(amax[size_t(c)] == exact_cand_argmax(k6_y, ti, V, c),
                          "multitile k6_merge_rescore_argmax exact parity vs 1-wave matvec");
                }
            }
        }
    }
    std::printf("ok: multitile_wmma_eviction (V=16417, H=2048 & H=4096 early retention + late eviction)\n");
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP: no HIP GPU available\n");
        return 77;
    }
    if (!tqllm::has_bf16()) {
        std::printf("SKIP: GPU lacks native BF16 support\n");
        return 77;
    }
    test_fp16_rounding_parity();
    test_batch_width_invariance();
    test_q5k_q6k_pipeline();
    test_multitile_wmma_eviction();
    std::printf("ALL head_fast_hip TESTS PASSED\n");
    return 0;
}
