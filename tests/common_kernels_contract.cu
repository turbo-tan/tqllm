// Contract tests for tqllm_cuda::common shared elementwise, gather, argmax, and radix top-K primitives.
#include "core/common_kernels.cuh"
#include "core/radix_topk.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T>
struct DevBuf {
    T * p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (count) ck(cudaMalloc(&p, count * sizeof(T)));
    }
    ~DevBuf() {
        if (p) (void) cudaFree(p);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    void put(const std::vector<T> & h) {
        if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> h(n);
        if (n) ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};
template <class T>
uint16_t raw16(T v) {
    uint16_t u = 0;
    std::memcpy(&u, &v, 2);
    return u;
}
__nv_bfloat16 bf16_from_bits(uint16_t u) {
    __nv_bfloat16 v;
    std::memcpy(&v, &u, 2);
    return v;
}
__half f16_from_bits(uint16_t u) {
    __half v;
    std::memcpy(&v, &u, 2);
    return v;
}
uint16_t f32_to_bf16_bits_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return tqllm_cuda::common::f32_to_bf16_rn_bits(u);
}
void require(bool ok, const std::string & msg) {
    if (!ok) throw std::runtime_error("contract failure: " + msg);
}

void test_conversions() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-32.f, 32.f);
    constexpr int N = 1040;
    std::vector<float> f_in(N);
    for (int i = 0; i < N; ++i) f_in[size_t(i)] = dist(rng);

    auto from_u32 = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    // Place special RNE tie, boundary, inf, and qNaN/sNaN values in both the scalar-only prefix [0..12]
    // and inside the aligned vec4 (+4) / vec8 (+8) window [16..28].
    const float specials[] = {
        0.0f,
        -0.0f,
        from_u32(0x3f808000u),  // tie to even -> 0x3f80
        from_u32(0x3f818000u),  // tie to even -> 0x3f82
        FLT_MAX,
        -FLT_MAX,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        from_u32(0x7f810000u),  // sNaN with low 16 bits zero (regression on cc662b81d sm_70)
        from_u32(0x7fa00000u),  // sNaN from FP16 0x7d00 -> FP32
        from_u32(0x7f800001u),  // smallest-payload sNaN
        from_u32(0xff810000u),  // negative sNaN with low 16 bits zero
    };
    constexpr int kNumSpecials = int(sizeof(specials) / sizeof(specials[0]));
    for (int k = 0; k < kNumSpecials; ++k) {
        f_in[size_t(k)] = specials[k];
        f_in[size_t(16 + k)] = specials[k];
    }

    // Direct check on shared sm_70 helper (fails on cc662b81d where 0x7f810000u returned signaling 0x7f81u).
    require(tqllm_cuda::common::f32_to_bf16_rn_bits(0x7f810000u) == 0x7FFFu, "sNaN 0x7f810000u must quiet to 0x7FFF");
    require(tqllm_cuda::common::f32_to_bf16_rn_bits(0x7fa00000u) == 0x7FFFu, "sNaN 0x7fa00000u must quiet to 0x7FFF");
    require(tqllm_cuda::common::f32_to_bf16_rn_bits(0x7f800001u) == 0x7FFFu, "sNaN 0x7f800001u must quiet to 0x7FFF");
    require(tqllm_cuda::common::f32_to_bf16_rn_bits(0xff810000u) == 0x7FFFu, "sNaN 0xff810000u must quiet to 0x7FFF");
    require(tqllm_cuda::common::f32_to_bf16_rn_bits(0x7f800000u) == 0x7F80u, "+inf bits");
    require(tqllm_cuda::common::f32_to_bf16_rn_bits(0xff800000u) == 0xFF80u, "-inf bits");

    // Separate buffers for unaligned scalar (+1, len 527 -> covers [1..527], including [8..519])
    // and aligned vec4 (+4, len 512 -> covers [4..515]) so neither overwrites the other before readback.
    constexpr int kCap = N + 16;
    constexpr int kScalarLen = 527;  // 1 + 527 = 528 > 8 + 512 = 520 (no uninitialized read in bf16_to_f16)
    constexpr int kVecLen = 512;
    const __nv_bfloat16 kBfSentinel = bf16_from_bits(0x55AAu);
    const __half kF16Sentinel = f16_from_bits(0x33CCu);
    constexpr float kF32Sentinel = -98765.f;

    std::vector<float> f_pad(kCap, -123.f);
    std::copy(f_in.begin(), f_in.end(), f_pad.begin() + 1);
    DevBuf<float> d_f32(kCap), d_back_sc(kCap), d_back_v4(kCap);
    DevBuf<__nv_bfloat16> d_bf_sc(kCap), d_bf_v4(kCap);
    d_f32.put(f_pad);
    d_bf_sc.put(std::vector<__nv_bfloat16>(kCap, kBfSentinel));
    d_bf_v4.put(std::vector<__nv_bfloat16>(kCap, kBfSentinel));
    d_back_sc.put(std::vector<float>(kCap, kF32Sentinel));
    d_back_v4.put(std::vector<float>(kCap, kF32Sentinel));

    tqllm_cuda::common::f32_to_bf16(d_f32.p + 1, d_bf_sc.p + 1, 0, nullptr);           // n=0 no-op
    tqllm_cuda::common::f32_to_bf16(d_f32.p + 1, d_bf_sc.p + 1, kScalarLen, nullptr);  // scalar path
    tqllm_cuda::common::f32_to_bf16(d_f32.p + 4, d_bf_v4.p + 4, kVecLen, nullptr);     // vec4 aligned path
    ck(cudaDeviceSynchronize());
    auto h_bf_sc = d_bf_sc.get();
    auto h_bf_v4 = d_bf_v4.get();
    require(raw16(h_bf_sc[0]) == 0x55AAu && raw16(h_bf_sc[size_t(1 + kScalarLen)]) == 0x55AAu, "f32_to_bf16 scalar bounds");
    require(raw16(h_bf_v4[3]) == 0x55AAu && raw16(h_bf_v4[size_t(4 + kVecLen)]) == 0x55AAu, "f32_to_bf16 vec4 bounds");
    for (int i = 0; i < kScalarLen; ++i) {
        const float src = f_pad[size_t(1 + i)];
        const uint16_t got = raw16(h_bf_sc[size_t(1 + i)]);
        const uint16_t exp = f32_to_bf16_bits_cpu(src);
        if (std::isnan(src)) require((got & 0x7FC0u) == 0x7FC0u, "f32_to_bf16 quiet NaN scalar");
        else require(got == exp, "f32_to_bf16 scalar bit mismatch at " + std::to_string(i));
    }
    for (int i = 0; i < kVecLen; ++i) {
        const float src = f_pad[size_t(4 + i)];
        const uint16_t got = raw16(h_bf_v4[size_t(4 + i)]);
        const uint16_t exp = f32_to_bf16_bits_cpu(src);
        if (std::isnan(src)) require((got & 0x7FC0u) == 0x7FC0u, "f32_to_bf16 quiet NaN vec4");
        else require(got == exp, "f32_to_bf16 vec4 bit mismatch at " + std::to_string(i));
        require(got == raw16(h_bf_sc[size_t(4 + i)]), "f32_to_bf16 vec4 != scalar");
    }

    tqllm_cuda::common::bf16_to_f32(d_bf_sc.p + 1, d_back_sc.p + 1, kScalarLen, nullptr);
    tqllm_cuda::common::bf16_to_f32(d_bf_v4.p + 4, d_back_v4.p + 4, kVecLen, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_back_sc = d_back_sc.get();
    auto h_back_v4 = d_back_v4.get();
    require(h_back_sc[0] == kF32Sentinel && h_back_sc[size_t(1 + kScalarLen)] == kF32Sentinel, "bf16_to_f32 scalar bounds");
    require(h_back_v4[3] == kF32Sentinel && h_back_v4[size_t(4 + kVecLen)] == kF32Sentinel, "bf16_to_f32 vec4 bounds");
    for (int i = 0; i < kScalarLen; ++i) {
        if (std::isnan(f_pad[size_t(1 + i)])) require(std::isnan(h_back_sc[size_t(1 + i)]), "bf16_to_f32 scalar NaN");
        else require(h_back_sc[size_t(1 + i)] == __bfloat162float(h_bf_sc[size_t(1 + i)]), "bf16_to_f32 scalar mismatch");
    }
    for (int i = 0; i < kVecLen; ++i) {
        if (std::isnan(f_pad[size_t(4 + i)])) require(std::isnan(h_back_v4[size_t(4 + i)]), "bf16_to_f32 vec4 NaN");
        else require(h_back_v4[size_t(4 + i)] == __bfloat162float(h_bf_v4[size_t(4 + i)]), "bf16_to_f32 vec4 mismatch");
    }

    // f32_to_half + half_to_f32 on a dedicated output buffer.
    DevBuf<__half> d_f16_half(kCap);
    DevBuf<float> d_f16_back(kCap);
    d_f16_half.put(std::vector<__half>(kCap, kF16Sentinel));
    d_f16_back.put(std::vector<float>(kCap, kF32Sentinel));
    tqllm_cuda::common::f32_to_half(d_f32.p + 1, d_f16_half.p + 1, kScalarLen, nullptr);
    tqllm_cuda::common::half_to_f32(d_f16_half.p + 1, d_f16_back.p + 1, kScalarLen, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_f16_half = d_f16_half.get();
    auto h_f16_f32 = d_f16_back.get();
    for (int i = 0; i < kScalarLen; ++i) {
        if (std::isnan(f_pad[size_t(1 + i)])) require(std::isnan(h_f16_f32[size_t(1 + i)]), "half_to_f32 NaN");
        else require(h_f16_f32[size_t(1 + i)] == __half2float(h_f16_half[size_t(1 + i)]), "half_to_f32 mismatch");
    }

    // Aligned vec8 at offset 8 (16-byte aligned for 2-byte elements, reading populated d_bf_sc[8..519])
    // vs scalar forced via dst offset 1, plus explicit FP16 signaling NaN (0x7d00u) -> quiet BF16 check.
    DevBuf<__half> d_f16_v8(kCap), d_f16_sc(kCap);
    DevBuf<__nv_bfloat16> d_bf_round_v8(kCap), d_bf_round_sc(kCap);
    d_f16_v8.put(std::vector<__half>(kCap, kF16Sentinel));
    d_f16_sc.put(std::vector<__half>(kCap, kF16Sentinel));
    d_bf_round_v8.put(std::vector<__nv_bfloat16>(kCap, kBfSentinel));
    d_bf_round_sc.put(std::vector<__nv_bfloat16>(kCap, kBfSentinel));

    tqllm_cuda::common::bf16_to_f16(d_bf_sc.p + 8, d_f16_v8.p + 8, kVecLen, nullptr);
    tqllm_cuda::common::bf16_to_f16(d_bf_sc.p + 8, d_f16_sc.p + 1, kVecLen, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_v8_h = d_f16_v8.get();
    auto h_sc_h = d_f16_sc.get();
    require(raw16(h_v8_h[7]) == 0x33CCu && raw16(h_v8_h[size_t(8 + kVecLen)]) == 0x33CCu, "bf16_to_f16 vec8 bounds");
    require(raw16(h_sc_h[0]) == 0x33CCu && raw16(h_sc_h[size_t(1 + kVecLen)]) == 0x33CCu, "bf16_to_f16 scalar bounds");
    for (int i = 0; i < kVecLen; ++i) {
        const float src_bf = __bfloat162float(h_bf_sc[size_t(8 + i)]);
        if (std::isnan(src_bf)) {
            require((raw16(h_v8_h[size_t(8 + i)]) & 0x7E00u) == 0x7E00u, "bf16_to_f16 vec8 quiet NaN");
            require((raw16(h_sc_h[size_t(1 + i)]) & 0x7E00u) == 0x7E00u, "bf16_to_f16 scalar quiet NaN");
        } else {
            require(raw16(h_v8_h[size_t(8 + i)]) == raw16(__float2half(src_bf)), "bf16_to_f16 value mismatch");
            require(raw16(h_v8_h[size_t(8 + i)]) == raw16(h_sc_h[size_t(1 + i)]), "bf16_to_f16 vec8 != scalar");
        }
    }

    // Inject FP16 signaling NaN 0x7d00u at index 33 of both vec8 and scalar inputs to test f16_to_bf16 sNaN quieting.
    h_v8_h[8 + 33] = f16_from_bits(0x7D00u);
    h_sc_h[1 + 33] = f16_from_bits(0x7D00u);
    d_f16_v8.put(h_v8_h);
    d_f16_sc.put(h_sc_h);
    tqllm_cuda::common::f16_to_bf16(d_f16_v8.p + 8, d_bf_round_v8.p + 8, kVecLen, nullptr);
    tqllm_cuda::common::f16_to_bf16(d_f16_sc.p + 1, d_bf_round_sc.p + 1, kVecLen, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_v8_b = d_bf_round_v8.get();
    auto h_sc_b = d_bf_round_sc.get();
    require(raw16(h_v8_b[7]) == 0x55AAu && raw16(h_v8_b[size_t(8 + kVecLen)]) == 0x55AAu, "f16_to_bf16 vec8 bounds");
    require(raw16(h_sc_b[0]) == 0x55AAu && raw16(h_sc_b[size_t(1 + kVecLen)]) == 0x55AAu, "f16_to_bf16 scalar bounds");
    require((raw16(h_v8_b[8 + 33]) & 0x7FC0u) == 0x7FC0u, "f16_to_bf16 vec8 must quiet FP16 sNaN");
    require((raw16(h_sc_b[1 + 33]) & 0x7FC0u) == 0x7FC0u, "f16_to_bf16 scalar must quiet FP16 sNaN");
    for (int i = 0; i < kVecLen; ++i) {
        if (std::isnan(__half2float(h_v8_h[size_t(8 + i)]))) {
            require((raw16(h_v8_b[size_t(8 + i)]) & 0x7FC0u) == 0x7FC0u, "f16_to_bf16 vec8 quiet NaN");
            require((raw16(h_sc_b[size_t(1 + i)]) & 0x7FC0u) == 0x7FC0u, "f16_to_bf16 scalar quiet NaN");
        } else {
            require(raw16(h_v8_b[size_t(8 + i)]) == raw16(h_sc_b[size_t(1 + i)]), "f16_to_bf16 vec8 != scalar");
        }
    }
}

void test_adds_and_gather() {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-16.f, 16.f);
    constexpr int N = 528;
    std::vector<float> a(N, 0.f), b(N, 0.f);
    std::vector<__nv_bfloat16> ba(N), bb(N);
    for (int i = 0; i < N; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
        ba[i] = __float2bfloat16(a[i]);
        bb[i] = __float2bfloat16(b[i]);
    }
    DevBuf<float> da(N), db(N);
    da.put(a); db.put(b);
    tqllm_cuda::common::add(da.p, db.p, 0, nullptr);
    tqllm_cuda::common::add(da.p, db.p, N - 3, nullptr);
    ck(cudaDeviceSynchronize());
    auto ha = da.get();
    for (int i = 0; i < N - 3; ++i) require(ha[size_t(i)] == a[size_t(i)] + b[size_t(i)], "add mismatch");
    for (int i = N - 3; i < N; ++i) require(ha[size_t(i)] == a[size_t(i)], "add OOB write");

    // residual_add_bf16: vec8 aligned (offset 8, len 512) must be bit-identical to scalar (offset 1, len 512).
    const __nv_bfloat16 kBfSentinel = bf16_from_bits(0x55AAu);
    ba[17] = bf16_from_bits(0x7F81u);  // BF16 signaling NaN input
    DevBuf<__nv_bfloat16> d_v8(N + 16), d_sc(N + 16), d_yv8(N + 16), d_ysc(N + 16);
    std::vector<__nv_bfloat16> xv8(N + 16, kBfSentinel), xsc(N + 16, kBfSentinel);
    std::vector<__nv_bfloat16> pyv8(N + 16, kBfSentinel), pysc(N + 16, kBfSentinel);
    for (int i = 0; i < 512; ++i) {
        xv8[size_t(8 + i)] = ba[size_t(i)];
        pyv8[size_t(8 + i)] = bb[size_t(i)];
        xsc[size_t(1 + i)] = ba[size_t(i)];
        pysc[size_t(1 + i)] = bb[size_t(i)];
    }
    d_v8.put(xv8); d_sc.put(xsc); d_yv8.put(pyv8); d_ysc.put(pysc);
    tqllm_cuda::common::residual_add_bf16(d_v8.p + 8, d_yv8.p + 8, 512, nullptr);
    tqllm_cuda::common::residual_add_bf16(d_sc.p + 1, d_ysc.p + 1, 512, nullptr);
    ck(cudaDeviceSynchronize());
    auto hv8 = d_v8.get(), hsc = d_sc.get();
    require(raw16(hv8[7]) == 0x55AAu && raw16(hv8[8 + 512]) == 0x55AAu, "residual_add_bf16 vec8 bounds");
    require(raw16(hsc[0]) == 0x55AAu && raw16(hsc[1 + 512]) == 0x55AAu, "residual_add_bf16 scalar bounds");
    require((raw16(hv8[8 + 17]) & 0x7FC0u) == 0x7FC0u, "residual_add_bf16 vec8 sNaN quiet");
    require((raw16(hsc[1 + 17]) & 0x7FC0u) == 0x7FC0u, "residual_add_bf16 scalar sNaN quiet");
    for (int i = 0; i < 512; ++i) {
        if (i == 17) continue;
        require(raw16(hv8[size_t(8 + i)]) == raw16(hsc[size_t(1 + i)]), "residual_add_bf16 vec8 != scalar");
    }

    // gather_bf16 and gather_bf16_row.
    constexpr int V = 19, H = 525, R = 4;
    std::vector<__nv_bfloat16> tbl(size_t(V) * H);
    for (size_t i = 0; i < tbl.size(); ++i) tbl[i] = __float2bfloat16(float(i % 97) * 0.25f);
    std::vector<uint32_t> ids{17u, 0u, 18u, 5u};
    DevBuf<__nv_bfloat16> d_tbl(tbl.size()), d_out(size_t(R) * H), d_row(H);
    DevBuf<uint32_t> d_ids(R);
    d_tbl.put(tbl); d_ids.put(ids);
    tqllm_cuda::common::gather_bf16(d_tbl.p, d_ids.p, d_out.p, R, H, nullptr);
    tqllm_cuda::common::gather_bf16_row(d_tbl.p, 11, d_row.p, H, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_out = d_out.get(), h_row = d_row.get();
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < H; ++c)
            require(raw16(h_out[size_t(r) * H + c]) == raw16(tbl[size_t(ids[size_t(r)]) * H + c]), "gather_bf16 mismatch");
    for (int c = 0; c < H; ++c)
        require(raw16(h_row[size_t(c)]) == raw16(tbl[size_t(11) * H + c]), "gather_bf16_row mismatch");
}

void test_cache_write_and_swiglu_bf16() {
    const __nv_bfloat16 kSentinel = bf16_from_bits(0x55AAu);

    // cache_write_bf16: writes exact [pos][kvheads][dim] slice without touching adjacent slots, and ignores invalid args.
    constexpr int kCtx = 10, kKvHeads = 3, kDim = 97, kWidth = kKvHeads * kDim;
    std::vector<__nv_bfloat16> hk0(kWidth), hv0(kWidth), hk7(kWidth), hv7(kWidth);
    for (int i = 0; i < kWidth; ++i) {
        hk0[size_t(i)] = bf16_from_bits(uint16_t(0x3800u + (i * 13) % 1024));
        hv0[size_t(i)] = bf16_from_bits(uint16_t(0xBC00u + (i * 17) % 1024));
        hk7[size_t(i)] = bf16_from_bits(uint16_t(0x3C00u + (i * 19) % 1024));
        hv7[size_t(i)] = bf16_from_bits(uint16_t(0xC000u + (i * 23) % 1024));
    }
    DevBuf<__nv_bfloat16> dk0(kWidth), dv0(kWidth), dk7(kWidth), dv7(kWidth);
    DevBuf<__nv_bfloat16> dkc(size_t(kCtx) * kWidth), dvc(size_t(kCtx) * kWidth);
    dk0.put(hk0);
    dv0.put(hv0);
    dk7.put(hk7);
    dv7.put(hv7);
    dkc.put(std::vector<__nv_bfloat16>(size_t(kCtx) * kWidth, kSentinel));
    dvc.put(std::vector<__nv_bfloat16>(size_t(kCtx) * kWidth, kSentinel));

    // No-op guards: offset base by 2 rows so erroneous writes to pos=-1 or pos=0 clobber checked sentinel rows 1 or 2.
    __nv_bfloat16 * const dkc_off = dkc.p + 2 * kWidth;
    __nv_bfloat16 * const dvc_off = dvc.p + 2 * kWidth;
    tqllm_cuda::common::cache_write_bf16(dk0.p, dv0.p, dkc_off, dvc_off, -1, kKvHeads, kDim, nullptr);
    tqllm_cuda::common::cache_write_bf16(dk0.p, dv0.p, dkc_off, dvc_off, 0, 0, kDim, nullptr);
    tqllm_cuda::common::cache_write_bf16(dk0.p, dv0.p, dkc_off, dvc_off, 0, -1, kDim, nullptr);
    tqllm_cuda::common::cache_write_bf16(dk0.p, dv0.p, dkc_off, dvc_off, 0, kKvHeads, 0, nullptr);
    tqllm_cuda::common::cache_write_bf16(dk0.p, dv0.p, dkc_off, dvc_off, 0, kKvHeads, -1, nullptr);
    // Valid writes with distinct payloads at pos = 0 and pos = 7
    tqllm_cuda::common::cache_write_bf16(dk0.p, dv0.p, dkc.p, dvc.p, 0, kKvHeads, kDim, nullptr);
    tqllm_cuda::common::cache_write_bf16(dk7.p, dv7.p, dkc.p, dvc.p, 7, kKvHeads, kDim, nullptr);
    ck(cudaDeviceSynchronize());
    auto hkc = dkc.get(), hvc = dvc.get();
    for (int p = 0; p < kCtx; ++p) {
        for (int i = 0; i < kWidth; ++i) {
            const size_t idx = size_t(p) * kWidth + size_t(i);
            if (p == 0) {
                require(raw16(hkc[idx]) == raw16(hk0[size_t(i)]), "cache_write_bf16 pos=0 key mismatch");
                require(raw16(hvc[idx]) == raw16(hv0[size_t(i)]), "cache_write_bf16 pos=0 value mismatch");
            } else if (p == 7) {
                require(raw16(hkc[idx]) == raw16(hk7[size_t(i)]), "cache_write_bf16 pos=7 key mismatch");
                require(raw16(hvc[idx]) == raw16(hv7[size_t(i)]), "cache_write_bf16 pos=7 value mismatch");
            } else {
                require(raw16(hkc[idx]) == 0x55AAu, "cache_write_bf16 key sentinel clobbered");
                require(raw16(hvc[idx]) == 0x55AAu, "cache_write_bf16 value sentinel clobbered");
            }
        }
    }

    // swiglu_bf16: edge sizes, unaligned offsets, exact special cases (0, -0, extremes, RNE, sNaN quieting), and in-place aliasing.
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-12.f, 12.f);
    for (int n : {0, 1, 7, 8, 9, 513}) {
        const int cap = n + 4;
        std::vector<__nv_bfloat16> hg(cap, kSentinel), hu(cap, kSentinel);
        for (int i = 0; i < n; ++i) {
            hg[size_t(1 + i)] = __float2bfloat16_rn(dist(rng));
            hu[size_t(1 + i)] = __float2bfloat16_rn(dist(rng));
        }
        if (n >= 8) {
            hg[1] = __float2bfloat16_rn(0.0f);    hu[1] = __float2bfloat16_rn(3.5f);   // +0.0f -> 0x0000
            hg[2] = __float2bfloat16_rn(-0.0f);   hu[2] = __float2bfloat16_rn(2.0f);   // -0.0f -> 0x8000
            hg[3] = __float2bfloat16_rn(0.0f);    hu[3] = __float2bfloat16_rn(-2.0f);  // -0.0f -> 0x8000
            hg[4] = __float2bfloat16_rn(20.0f);   hu[4] = __float2bfloat16_rn(1.25f);  // 25.0f -> 0x41C8
            hg[5] = __float2bfloat16_rn(-20.0f);  hu[5] = __float2bfloat16_rn(4.0f);   // ~-1.65e-7 -> exact non-zero BF16
            hg[6] = __float2bfloat16_rn(3.0f);    hu[6] = __float2bfloat16_rn(1.0f);   // RNE 0x4037 (truncation gives 0x4036)
            hg[7] = bf16_from_bits(0x7F81u);      hu[7] = __float2bfloat16_rn(1.0f);   // sNaN in g
            hg[8] = __float2bfloat16_rn(1.0f);    hu[8] = bf16_from_bits(0x7F81u);     // sNaN in u
        }
        DevBuf<__nv_bfloat16> dg(cap), du(cap), dy(cap), dg_ip(cap), du_ip(cap);
        dg.put(hg); du.put(hu); dy.put(std::vector<__nv_bfloat16>(cap, kSentinel));
        dg_ip.put(hg); du_ip.put(hu);
        if (n == 0) tqllm_cuda::common::swiglu_bf16(dg.p + 1, du.p + 1, dy.p + 1, -1, nullptr);  // negative n no-op guard
        tqllm_cuda::common::swiglu_bf16(dg.p + 1, du.p + 1, dy.p + 1, n, nullptr);
        tqllm_cuda::common::swiglu_bf16(dg_ip.p + 1, du.p + 1, dg_ip.p + 1, n, nullptr);  // in-place y == g
        tqllm_cuda::common::swiglu_bf16(dg.p + 1, du_ip.p + 1, du_ip.p + 1, n, nullptr);  // in-place y == u
        ck(cudaDeviceSynchronize());
        auto hy = dy.get(), hy_g = dg_ip.get(), hy_u = du_ip.get();
        require(raw16(hy[0]) == 0x55AAu && raw16(hy[size_t(1 + n)]) == 0x55AAu, "swiglu_bf16 out-of-place guard");
        require(raw16(hy_g[0]) == 0x55AAu && raw16(hy_g[size_t(1 + n)]) == 0x55AAu, "swiglu_bf16 in-place g guard");
        require(raw16(hy_u[0]) == 0x55AAu && raw16(hy_u[size_t(1 + n)]) == 0x55AAu, "swiglu_bf16 in-place u guard");
        if (n >= 8) {
            require(raw16(hy[1]) == 0x0000u, "swiglu_bf16 (+0, 3.5) exact bits");
            require(raw16(hy[2]) == 0x8000u, "swiglu_bf16 (-0, 2.0) exact -0 bits");
            require(raw16(hy[3]) == 0x8000u, "swiglu_bf16 (+0, -2.0) exact -0 bits");
            require(raw16(hy[4]) == 0x41C8u, "swiglu_bf16 (20, 1.25) exact bits");
            require(raw16(hy[6]) == 0x4037u, "swiglu_bf16 (3, 1) exact RNE bits");
        }
        for (int i = 0; i < n; ++i) {
            const float a = __bfloat162float(hg[size_t(1 + i)]);
            const float u = __bfloat162float(hu[size_t(1 + i)]);
            const float ref = a * (1.f / (1.f + std::exp(-a))) * u;
            const uint16_t got = raw16(hy[size_t(1 + i)]);
            require(got == raw16(hy_g[size_t(1 + i)]), "swiglu_bf16 in-place g != out-of-place");
            require(got == raw16(hy_u[size_t(1 + i)]), "swiglu_bf16 in-place u != out-of-place");
            if (std::isnan(ref)) {
                require((got & 0x7FC0u) == 0x7FC0u, "swiglu_bf16 NaN must be quiet");
            } else {
                const uint16_t exp_bits = f32_to_bf16_bits_cpu(ref);
                if (n >= 8 && i < 6) {
                    require(got == exp_bits, "swiglu_bf16 special case bit mismatch at " + std::to_string(i));
                } else {
                    require((got & 0x8000u) == (exp_bits & 0x8000u) &&
                                std::abs(int(got & 0x7FFFu) - int(exp_bits & 0x7FFFu)) <= 1,
                            "swiglu_bf16 >1 ULP mismatch at " + std::to_string(i));
                }
            }
        }
    }
}

void test_argmax() {
    constexpr int N = 4099;
    std::vector<float> x(N, -10.f);
    x[123] = 5.5f;
    x[3456] = 5.5f;  // lowest index 123 must win
    DevBuf<float> dx(N);
    DevBuf<int> di(1);
    DevBuf<uint32_t> du(1);
    dx.put(x);
    tqllm_cuda::common::argmax(dx.p, N, di.p, nullptr);
    tqllm_cuda::common::argmax_u32(dx.p, N, du.p, nullptr);
    ck(cudaDeviceSynchronize());
    require(di.get()[0] == 123, "argmax tie");
    require(du.get()[0] == 123u, "argmax_u32 tie");

    // gt -inf with -FLT_MAX and with all -inf / NaN markers.
    std::vector<float> neginf(128, -std::numeric_limits<float>::infinity());
    neginf[77] = std::numeric_limits<float>::quiet_NaN();
    DevBuf<float> dn(128);
    dn.put(neginf);
    tqllm_cuda::common::argmax_gt_neginf_u32(dn.p, 128, du.p, uint32_t(INT_MAX), nullptr);
    ck(cudaDeviceSynchronize());
    require(du.get()[0] == uint32_t(INT_MAX), "argmax_gt_neginf_u32 all -inf marker INT_MAX");
    tqllm_cuda::common::argmax_gt_neginf_u32(dn.p, 128, du.p, 0xffffffffu, nullptr);
    ck(cudaDeviceSynchronize());
    require(du.get()[0] == 0xffffffffu, "argmax_gt_neginf_u32 all -inf marker 0xffffffffu");
    neginf[99] = -FLT_MAX;
    dn.put(neginf);
    tqllm_cuda::common::argmax_gt_neginf_u32(dn.p, 128, du.p, 0xffffffffu, nullptr);
    ck(cudaDeviceSynchronize());
    require(du.get()[0] == 99u, "argmax_gt_neginf_u32 -FLT_MAX beats -inf");

    // ge -inf (Qwen2 rule): all -inf -> 0u; [NaN, -inf] -> 1u; all NaN -> empty_marker.
    std::vector<float> q2_neginf(128, -std::numeric_limits<float>::infinity());
    dn.put(q2_neginf);
    tqllm_cuda::common::argmax_ge_neginf_u32(dn.p, 128, du.p, 0xffffffffu, nullptr);
    ck(cudaDeviceSynchronize());
    require(du.get()[0] == 0u, "argmax_ge_neginf_u32 all -inf must return 0");
    q2_neginf[0] = std::numeric_limits<float>::quiet_NaN();
    dn.put(q2_neginf);
    tqllm_cuda::common::argmax_ge_neginf_u32(dn.p, 128, du.p, 0xffffffffu, nullptr);
    ck(cudaDeviceSynchronize());
    require(du.get()[0] == 1u, "argmax_ge_neginf_u32 [NaN, -inf] must return 1");
    std::vector<float> q2_nan(32, std::numeric_limits<float>::quiet_NaN());
    DevBuf<float> dnan(32);
    dnan.put(q2_nan);
    tqllm_cuda::common::argmax_ge_neginf_u32(dnan.p, 32, du.p, 0xffffffffu, nullptr);
    ck(cudaDeviceSynchronize());
    require(du.get()[0] == 0xffffffffu, "argmax_ge_neginf_u32 all NaN marker");

    // finite-only rows vs inf / NaN.
    std::vector<float> rows(3 * 256, -std::numeric_limits<float>::infinity());
    rows[0 * 256 + 10] = std::numeric_limits<float>::infinity();
    rows[0 * 256 + 20] = -1e20f;  // must beat +inf in finite-only
    rows[1 * 256 + 5] = std::numeric_limits<float>::quiet_NaN();  // no finite -> -1
    rows[2 * 256 + 3] = 2.0f; rows[2 * 256 + 100] = 2.0f;  // tie -> 3
    DevBuf<float> dr(rows.size()); DevBuf<int> do3(3);
    dr.put(rows);
    tqllm_cuda::common::argmax_finite_rows(dr.p, 256, 3, do3.p, nullptr);
    ck(cudaDeviceSynchronize());
    auto ho3 = do3.get();
    require(ho3[0] == 20 && ho3[1] == -1 && ho3[2] == 3, "argmax_finite_rows contract");

    // argmax_rows ties & n=1 / misaligned offsets + all-NaN/-FLT_MAX boundaries.
    std::vector<float> mr(3 * 65 + 4, -5.f);
    mr[1 + 0 * 65 + 64] = 9.0f;
    mr[1 + 1 * 65 + 1] = 3.0f; mr[1 + 1 * 65 + 60] = 3.0f;
    std::fill_n(mr.begin() + 1 + 2 * 65, 65, -std::numeric_limits<float>::infinity());
    DevBuf<float> dmr(mr.size()); DevBuf<int> dmr_o(3);
    dmr.put(mr);
    tqllm_cuda::common::argmax_rows(dmr.p + 1, 65, 3, dmr_o.p, nullptr);
    ck(cudaDeviceSynchronize());
    auto hmr_o = dmr_o.get();
    require(hmr_o[0] == 64 && hmr_o[1] == 1 && hmr_o[2] == 0, "argmax_rows contract");

    std::vector<float> edge_vals{std::numeric_limits<float>::quiet_NaN(), -FLT_MAX, -3.5f};
    DevBuf<float> d_edge(8); DevBuf<int> d_ei(1); DevBuf<uint32_t> d_eu(1);
    d_edge.put(std::vector<float>(8, edge_vals[0]));
    tqllm_cuda::common::argmax(d_edge.p + 1, 1, d_ei.p, nullptr);
    tqllm_cuda::common::argmax_u32(d_edge.p + 1, 4, d_eu.p, nullptr);
    tqllm_cuda::common::argmax(d_edge.p + 1, 0, d_ei.p, nullptr);  // n=0 no-op
    ck(cudaDeviceSynchronize());
    require(d_ei.get()[0] == 0 && d_eu.get()[0] == 0u, "argmax all-NaN fallback");
}

void test_edge_sizes() {
    const __nv_bfloat16 kBfSentinel = bf16_from_bits(0x55AAu);
    const __half kF16Sentinel = f16_from_bits(0x33CCu);
    constexpr float kF32Sentinel = -98765.f;

    for (int n : {0, 1, 7, 8, 9, 65}) {
        const int cap = n + 8;
        std::vector<float> h_f(cap, kF32Sentinel), h_b(cap, kF32Sentinel);
        std::vector<__nv_bfloat16> h_bf(cap, kBfSentinel);
        std::vector<__half> h_h(cap, kF16Sentinel);
        for (int i = 0; i < n; ++i) {
            h_f[size_t(1 + i)] = float(i - 3) * 0.5f;
            h_b[size_t(1 + i)] = 1.25f;
            h_bf[size_t(1 + i)] = __float2bfloat16(float(i - 2) * 0.5f);
            h_h[size_t(1 + i)] = __float2half(float(i - 1) * 0.5f);
        }
        DevBuf<float> d_f(cap), d_b(cap), d_f_from_bf(cap), d_f_from_h(cap);
        DevBuf<__nv_bfloat16> d_bf(cap), d_bf_from_f(cap), d_bf_from_h(cap);
        DevBuf<__half> d_h(cap), d_h_from_f(cap), d_h_from_bf(cap);
        d_f.put(h_f); d_b.put(h_b); d_bf.put(h_bf); d_h.put(h_h);
        d_f_from_bf.put(std::vector<float>(cap, kF32Sentinel));
        d_f_from_h.put(std::vector<float>(cap, kF32Sentinel));
        d_bf_from_f.put(std::vector<__nv_bfloat16>(cap, kBfSentinel));
        d_bf_from_h.put(std::vector<__nv_bfloat16>(cap, kBfSentinel));
        d_h_from_f.put(std::vector<__half>(cap, kF16Sentinel));
        d_h_from_bf.put(std::vector<__half>(cap, kF16Sentinel));

        tqllm_cuda::common::f32_to_bf16(d_f.p + 1, d_bf_from_f.p + 1, n, nullptr);
        tqllm_cuda::common::bf16_to_f32(d_bf_from_f.p + 1, d_f_from_bf.p + 1, n, nullptr);
        tqllm_cuda::common::f32_to_half(d_f.p + 1, d_h_from_f.p + 1, n, nullptr);
        tqllm_cuda::common::half_to_f32(d_h_from_f.p + 1, d_f_from_h.p + 1, n, nullptr);
        tqllm_cuda::common::bf16_to_f16(d_bf.p + 1, d_h_from_bf.p + 1, n, nullptr);
        tqllm_cuda::common::f16_to_bf16(d_h.p + 1, d_bf_from_h.p + 1, n, nullptr);
        tqllm_cuda::common::add(d_f.p + 1, d_b.p + 1, n, nullptr);
        ck(cudaDeviceSynchronize());

        auto got_f = d_f.get();
        auto got_bf_f = d_bf_from_f.get();
        auto got_f_bf = d_f_from_bf.get();
        auto got_h_f = d_h_from_f.get();
        auto got_f_h = d_f_from_h.get();
        auto got_h_bf = d_h_from_bf.get();
        auto got_bf_h = d_bf_from_h.get();

        // Guard elements before and after [1..n] must stay untouched (including n == 0 no-op).
        require(got_f[0] == kF32Sentinel && got_f[size_t(1 + n)] == kF32Sentinel, "add edge guard");
        require(raw16(got_bf_f[0]) == 0x55AAu && raw16(got_bf_f[size_t(1 + n)]) == 0x55AAu, "f32_to_bf16 edge guard");
        require(got_f_bf[0] == kF32Sentinel && got_f_bf[size_t(1 + n)] == kF32Sentinel, "bf16_to_f32 edge guard");
        require(raw16(got_h_f[0]) == 0x33CCu && raw16(got_h_f[size_t(1 + n)]) == 0x33CCu, "f32_to_half edge guard");
        require(got_f_h[0] == kF32Sentinel && got_f_h[size_t(1 + n)] == kF32Sentinel, "half_to_f32 edge guard");
        require(raw16(got_h_bf[0]) == 0x33CCu && raw16(got_h_bf[size_t(1 + n)]) == 0x33CCu, "bf16_to_f16 edge guard");
        require(raw16(got_bf_h[0]) == 0x55AAu && raw16(got_bf_h[size_t(1 + n)]) == 0x55AAu, "f16_to_bf16 edge guard");

        for (int i = 0; i < n; ++i) {
            const float x_f = float(i - 3) * 0.5f;
            const float x_bf = float(i - 2) * 0.5f;
            const float x_h = float(i - 1) * 0.5f;
            require(got_f[size_t(1 + i)] == x_f + 1.25f, "add edge size mismatch");
            require(raw16(got_bf_f[size_t(1 + i)]) == f32_to_bf16_bits_cpu(x_f), "f32_to_bf16 edge mismatch");
            require(got_f_bf[size_t(1 + i)] == x_f, "bf16_to_f32 edge mismatch");
            require(__half2float(got_h_f[size_t(1 + i)]) == x_f, "f32_to_half edge mismatch");
            require(got_f_h[size_t(1 + i)] == x_f, "half_to_f32 edge mismatch");
            require(__half2float(got_h_bf[size_t(1 + i)]) == x_bf, "bf16_to_f16 edge mismatch");
            require(__bfloat162float(got_bf_h[size_t(1 + i)]) == x_h, "f16_to_bf16 edge mismatch");
        }
    }
}

__global__ void __launch_bounds__(256) radix_prims_256_test_k(const float * vals, int n_vals,
                                                              uint32_t * keys_nan0, uint32_t * keys_nan_neginf,
                                                              const uint32_t * scan_in, const int * bit_in,
                                                              uint32_t * scan_u32_out, uint32_t * scan_bit_out,
                                                              uint32_t * totals_out) {
    __shared__ uint32_t warp_tot[8];
    const int tx = int(threadIdx.x);
    if (tx < n_vals) {
        keys_nan0[tx] = tqllm_cuda::common::float_to_sortable_u32<true>(vals[tx]);
        keys_nan_neginf[tx] = tqllm_cuda::common::float_to_sortable_u32<false>(vals[tx]);
    }
    uint32_t eu = 0u, eb = 0u;
    const uint32_t tu = tqllm_cuda::common::block_excl_scan_u32<256>(scan_in[tx], warp_tot, eu);
    const uint32_t tb = tqllm_cuda::common::block_excl_scan_256_bit(bit_in[tx], warp_tot, eb);
    scan_u32_out[tx] = eu;
    scan_bit_out[tx] = eb;
    if (tx == 0) {
        totals_out[0] = tu;
        totals_out[1] = tb;
    }
}

__global__ void __launch_bounds__(1024) radix_scan_1024_test_k(const uint32_t * scan_in, uint32_t * scan_out,
                                                               uint32_t * total_out) {
    __shared__ uint32_t warp_tot[32];
    const int tx = int(threadIdx.x);
    uint32_t excl = 0u;
    const uint32_t tot = tqllm_cuda::common::block_excl_scan_u32<1024>(scan_in[tx], warp_tot, excl);
    scan_out[tx] = excl;
    if (tx == 0) *total_out = tot;
}

template <int kNbins>
__global__ void __launch_bounds__(256) radix_find_bin_test_k(const uint32_t * hist, uint32_t cur_rem,
                                                             uint32_t * res_out) {
    __shared__ uint32_t warp_tot[8];
    int b = -1;
    uint32_t before = 0u, count = 0u;
    if (tqllm_cuda::common::radix_find_bin_256<kNbins>(hist, cur_rem, warp_tot, b, before, count)) {
        atomicAdd(&res_out[0], 1u);
        res_out[1] = uint32_t(b);
        res_out[2] = before;
        res_out[3] = count;
    }
}

__global__ void __launch_bounds__(256) radix_compact_test_k(const float * sc, const int * remap, int b_lo, int b_hi,
                                                            int valid_cap, uint32_t thresh, uint32_t eq_take,
                                                            int * out, int out_cap, uint32_t * key_calls) {
    __shared__ uint32_t warp_tot[8];
    tqllm_cuda::common::radix_compact_threshold_256(
        b_lo, b_hi, thresh, eq_take, warp_tot,
        [&](int idx, bool & valid_item, int & item_val) -> uint32_t {
            atomicAdd(&key_calls[idx], 1u);
            const int mapped = remap[idx];
            item_val = mapped;
            valid_item = (mapped >= 0 && mapped < valid_cap);
            return valid_item ? tqllm_cuda::common::float_to_sortable_u32<false>(sc[mapped]) : 0u;
        },
        [&](uint32_t local_off, int mapped) {
            if (int(local_off) < out_cap) out[local_off] = mapped;
        });
}

__global__ void __launch_bounds__(256) radix_threshold_4x8_test_k(const float * sc, int n, int k,
                                                                   int * out, int out_cap) {
    __shared__ uint32_t hist[256], warp_tot[8], s_prefix, s_mask;
    __shared__ int s_rem, s_gt, s_done;
    uint32_t thresh = 0u;
    int eq_take = 0;
    auto key_fn = [&](int idx) -> uint32_t {
        return tqllm_cuda::common::float_to_sortable_u32<false>(sc[idx]);
    };
    tqllm_cuda::common::radix_topk_threshold_4x8_256(
        n, k, hist, warp_tot, s_prefix, s_mask, s_rem, s_gt, s_done, thresh, eq_take, key_fn);
    tqllm_cuda::common::radix_compact_threshold_256(
        0, n, thresh, uint32_t(eq_take), warp_tot,
        [&](int idx, bool &, int &) -> uint32_t { return key_fn(idx); },
        [&](uint32_t local_off, int idx) {
            if (int(local_off) < out_cap) out[local_off] = idx;
        });
}

__global__ void __launch_bounds__(256) radix_threshold_11_11_10_test_k(const float * sc, int n, int k,
                                                                       int * out, int out_cap) {
    __shared__ uint32_t hist[2048], warp_tot[8], s_pref, s_rem;
    auto key_fn = [&](int idx) -> uint32_t {
        return tqllm_cuda::common::float_to_sortable_u32<true>(sc[idx]);
    };
    tqllm_cuda::common::radix_topk_threshold_11_11_10_256(n, k, hist, warp_tot, s_pref, s_rem, key_fn);
    tqllm_cuda::common::radix_compact_threshold_256(
        0, n, s_pref, s_rem, warp_tot,
        [&](int idx, bool &, int &) -> uint32_t { return key_fn(idx); },
        [&](uint32_t local_off, int idx) {
            if (int(local_off) < out_cap) out[local_off] = idx;
        });
}

__global__ void __launch_bounds__(256) radix_subpass_256_test_k(const uint32_t * keys, int n, int k,
                                                                uint32_t init_pref, uint32_t init_mask,
                                                                int * out, int out_cap) {
    __shared__ uint32_t hist[256], warp_tot[8], s_prefix, s_mask;
    __shared__ int s_rem, s_gt, s_done;
    if (threadIdx.x == 0) {
        s_prefix = init_pref;
        s_mask = init_mask;
        s_rem = k;
        s_gt = 0;
        s_done = 0;
    }
    __syncthreads();
    constexpr int kShifts[3] = {12, 4, 0};
    constexpr uint32_t kMasks[3] = {0xFFu, 0xFFu, 0x0Fu};
    for (int p = 0; p < 3; ++p) {
        if (tqllm_cuda::common::radix_topk_pass_256(
                n, kShifts[p], kMasks[p], hist, warp_tot, s_prefix, s_mask, s_rem, s_gt, s_done,
                [&](int idx) -> uint32_t { return keys[idx]; })) {
            break;
        }
    }
    const uint32_t thresh = s_prefix;
    const uint32_t eq_take = uint32_t(k - s_gt);
    tqllm_cuda::common::radix_compact_threshold_256(
        0, n, thresh, eq_take, warp_tot,
        [&](int idx, bool &, int &) -> uint32_t { return keys[idx]; },
        [&](uint32_t local_off, int idx) {
            if (int(local_off) < out_cap) out[local_off] = idx;
        });
}

template <int kNbins>
void check_radix_find_bin(uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> hist(kNbins, 0u);
    uint32_t total = 0u;
    for (int i = 0; i < kNbins; ++i) {
        hist[size_t(i)] = (rng() % 5 == 0) ? (1u + (rng() % 11u)) : 0u;
        total += hist[size_t(i)];
    }
    DevBuf<uint32_t> d_hist(kNbins), d_res(4);
    d_hist.put(hist);
    const std::vector<uint32_t> ranks{1u, 2u, total / 3u, total / 2u, total - 1u, total};
    for (uint32_t rank : ranks) {
        if (rank == 0u || rank > total) continue;
        d_res.put(std::vector<uint32_t>(4, 0u));
        radix_find_bin_test_k<kNbins><<<1, 256>>>(d_hist.p, rank, d_res.p);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        auto got = d_res.get();
        int exp_bin = -1;
        uint32_t acc = 0u, exp_before = 0u, exp_count = 0u;
        for (int b = kNbins - 1; b >= 0; --b) {
            const uint32_t c = hist[size_t(b)];
            if (acc + c >= rank) {
                exp_bin = b;
                exp_before = acc;
                exp_count = c;
                break;
            }
            acc += c;
        }
        require(got[0] == 1u, "radix_find_bin_256 must match exactly one thread");
        require(int(got[1]) == exp_bin && got[2] == exp_before && got[3] == exp_count,
                "radix_find_bin_256 bin/before/count mismatch");
    }
}

void test_radix_topk() {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> probe{
        qnan, -inf, -FLT_MAX, -100.5f, -1.0f, -1e-30f, -0.0f, +0.0f, +1e-30f, +1.0f, +100.5f, +FLT_MAX, +inf
    };
    std::vector<uint32_t> scan_in(256);
    std::vector<int> bit_in(256);
    for (int i = 0; i < 256; ++i) {
        scan_in[size_t(i)] = uint32_t((i * 17 + 3) % 29);
        bit_in[size_t(i)] = ((i % 3 == 0) || (i % 11 == 0)) ? (i + 1) : 0;
    }

    DevBuf<float> d_probe(probe.size());
    DevBuf<uint32_t> d_k0(probe.size()), d_kn(probe.size()), d_sin(256), d_su(256), d_sb(256), d_tot(2);
    DevBuf<int> d_bin(256);
    d_probe.put(probe);
    d_sin.put(scan_in);
    d_bin.put(bit_in);
    radix_prims_256_test_k<<<1, 256>>>(d_probe.p, int(probe.size()), d_k0.p, d_kn.p,
                                       d_sin.p, d_bin.p, d_su.p, d_sb.p, d_tot.p);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());

    auto k0 = d_k0.get(), kn = d_kn.get();
    require(k0[0] == 0u && k0[1] == 0x007fffffu, "float_to_sortable_u32<true> NaN < -inf");
    require(kn[0] == 0x007fffffu && kn[1] == 0x007fffffu, "float_to_sortable_u32<false> NaN == -inf");
    require(k0[6] == 0x80000000u && k0[7] == 0x80000000u, "float_to_sortable_u32<true> -0.0 == +0.0");
    require(kn[6] == 0x80000000u && kn[7] == 0x80000000u, "float_to_sortable_u32<false> -0.0 == +0.0");
    for (size_t i = 1; i + 1 < probe.size(); ++i) {
        if (i == 6) continue;  // -0.0 and +0.0 tie deliberately
        require(k0[i] < k0[i + 1] && kn[i] < kn[i + 1], "float_to_sortable_u32 strict monotonicity");
    }

    auto su = d_su.get(), sb = d_sb.get(), tot = d_tot.get();
    uint32_t acc_u = 0u, acc_b = 0u;
    for (int i = 0; i < 256; ++i) {
        require(su[size_t(i)] == acc_u, "block_excl_scan_u32<256> mismatch");
        require(sb[size_t(i)] == acc_b, "block_excl_scan_256_bit mismatch");
        acc_u += scan_in[size_t(i)];
        acc_b += (bit_in[size_t(i)] != 0) ? 1u : 0u;
    }
    require(tot[0] == acc_u && tot[1] == acc_b, "block_excl_scan_256 totals mismatch");

    // 1024-thread scan used by Qwen3.5 QSA.
    std::vector<uint32_t> scan_in_1024(1024);
    for (int i = 0; i < 1024; ++i) scan_in_1024[size_t(i)] = uint32_t((i * 13 + 7) % 19);
    DevBuf<uint32_t> d_sin1024(1024), d_sout1024(1024), d_tot1024(1);
    d_sin1024.put(scan_in_1024);
    radix_scan_1024_test_k<<<1, 1024>>>(d_sin1024.p, d_sout1024.p, d_tot1024.p);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    auto sout1024 = d_sout1024.get();
    uint32_t acc1024 = 0u;
    for (int i = 0; i < 1024; ++i) {
        require(sout1024[size_t(i)] == acc1024, "block_excl_scan_u32<1024> mismatch");
        acc1024 += scan_in_1024[size_t(i)];
    }
    require(d_tot1024.get()[0] == acc1024, "block_excl_scan_u32<1024> total mismatch");

    // radix_find_bin_256 across all bin sizes used by DS41 and NemoChonk.
    check_radix_find_bin<256>(101u);
    check_radix_find_bin<1024>(202u);
    check_radix_find_bin<2048>(303u);
    check_radix_find_bin<4096>(404u);

    // radix_compact_threshold_256: subrange [b_lo, b_hi), ties truncated by eq_take, valid_item masking,
    // and remapped item_val evaluated exactly once per in-range index.
    constexpr int kN = 700, kLo = 17, kHi = 640, kValidCap = 680;
    std::mt19937 rng(20261226);
    std::vector<float> palette{-inf, -3.5f, -0.0f, +0.0f, 1.5f, 1.5f, 4.0f, +inf, qnan};
    std::vector<float> sc(kValidCap);
    for (int i = 0; i < kValidCap; ++i) sc[size_t(i)] = palette[rng() % palette.size()];
    std::vector<int> remap(kN);
    for (int i = 0; i < kN; ++i) remap[size_t(i)] = (i % 13 == 0) ? (kValidCap + 5) : ((i * 37 + 11) % kValidCap);

    auto host_key = [](float v) -> uint32_t {
        if (std::isnan(v)) return 0x007fffffu;
        if (v == 0.0f) v = 0.0f;
        uint32_t u = 0u;
        std::memcpy(&u, &v, 4);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    const uint32_t thresh = host_key(1.5f);
    const uint32_t eq_take = 19u;
    std::vector<int> expected;
    uint32_t eq_used = 0u;
    for (int idx = kLo; idx < kHi; ++idx) {
        const int mapped = remap[size_t(idx)];
        if (mapped < 0 || mapped >= kValidCap) continue;
        const uint32_t key = host_key(sc[size_t(mapped)]);
        if (key > thresh) {
            expected.push_back(mapped);
        } else if (key == thresh && eq_used < eq_take) {
            expected.push_back(mapped);
            ++eq_used;
        }
    }
    const int out_cap = int(expected.size()) + 8;
    std::vector<int> out_init(size_t(out_cap), -99);
    DevBuf<float> d_sc(sc.size());
    DevBuf<int> d_remap(remap.size()), d_out(out_init.size());
    DevBuf<uint32_t> d_calls(kN);
    d_sc.put(sc);
    d_remap.put(remap);
    d_out.put(out_init);
    d_calls.put(std::vector<uint32_t>(kN, 0u));
    radix_compact_test_k<<<1, 256>>>(d_sc.p, d_remap.p, kLo, kHi, kValidCap, thresh, eq_take,
                                     d_out.p, out_cap, d_calls.p);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    auto got_out = d_out.get();
    for (size_t i = 0; i < expected.size(); ++i)
        require(got_out[i] == expected[i], "radix_compact_threshold_256 output mismatch");
    for (size_t i = expected.size(); i < got_out.size(); ++i)
        require(got_out[i] == -99, "radix_compact_threshold_256 trailing sentinel clobbered");
    auto calls = d_calls.get();
    for (int i = 0; i < kN; ++i) {
        const uint32_t exp_calls = (i >= kLo && i < kHi) ? 1u : 0u;
        require(calls[size_t(i)] == exp_calls, "radix_compact_threshold_256 key_fn call count mismatch");
    }

    // Parity for radix_topk_threshold_4x8_256 and radix_topk_threshold_11_11_10_256 against CPU stable_sort.
    auto check_threshold_parity = [&](const std::vector<float> & vals, int k) {
        const int n = int(vals.size());
        DevBuf<float> d_vals(static_cast<size_t>(n));
        DevBuf<int> d_out4(static_cast<size_t>(k)), d_out11(static_cast<size_t>(k));
        d_vals.put(vals);
        d_out4.put(std::vector<int>(size_t(k), -1));
        d_out11.put(std::vector<int>(size_t(k), -1));
        radix_threshold_4x8_test_k<<<1, 256>>>(d_vals.p, n, k, d_out4.p, k);
        radix_threshold_11_11_10_test_k<<<1, 256>>>(d_vals.p, n, k, d_out11.p, k);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());

        auto oracle = [&](bool nan_to_zero) {
            auto key_of = [&](float v) -> uint32_t {
                if (std::isnan(v)) return nan_to_zero ? 0u : 0x007fffffu;
                if (v == 0.0f) v = 0.0f;
                uint32_t u = 0u;
                std::memcpy(&u, &v, 4);
                return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
            };
            std::vector<int> idx(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) idx[size_t(i)] = i;
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
                return key_of(vals[size_t(a)]) > key_of(vals[size_t(b)]);
            });
            idx.resize(size_t(k));
            std::sort(idx.begin(), idx.end());
            return idx;
        };
        require(d_out4.get() == oracle(false), "radix_topk_threshold_4x8_256 parity mismatch");
        require(d_out11.get() == oracle(true), "radix_topk_threshold_11_11_10_256 parity mismatch");
    };

    // Case 1: Mixed ties, -0/+0, +-inf, NaN, and non-multiple-of-256 length.
    {
        std::mt19937 rng2(20261228);
        std::vector<float> vals(613);
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = palette[rng2() % palette.size()];
        for (int k : {1, 17, 193, 612, 613}) check_threshold_parity(vals, k);
    }
    // Case 2: Exact bin-boundary early exit (top 64 items sit in a distinct upper byte/11-bit bucket).
    {
        std::vector<float> vals(519, 1.0f);
        for (int i = 0; i < 64; ++i) vals[size_t((i * 7 + 3) % 519)] = 1024.0f + float(i % 5);
        check_threshold_parity(vals, 64);
    }
    // Case 2b: Boundary guards (k > n, k == 0, n == 0) do not hang or trigger invalid memory access.
    {
        std::vector<float> vals{3.0f, -1.0f, 2.0f};
        DevBuf<float> d_vals(vals.size());
        DevBuf<int> d_out(8);
        d_vals.put(vals);
        d_out.put(std::vector<int>(8, -7));
        radix_threshold_4x8_test_k<<<1, 256>>>(d_vals.p, 3, 5, d_out.p, 8);
        auto got4_over = d_out.get();
        require(got4_over[0] == 0 && got4_over[1] == 1 && got4_over[2] == 2 && got4_over[3] == -7,
                "radix_topk_threshold_4x8_256 k > n guard mismatch");
        d_out.put(std::vector<int>(8, -7));
        radix_threshold_11_11_10_test_k<<<1, 256>>>(d_vals.p, 3, 5, d_out.p, 8);
        auto got11_over = d_out.get();
        require(got11_over[0] == 0 && got11_over[1] == 1 && got11_over[2] == 2 && got11_over[3] == -7,
                "radix_topk_threshold_11_11_10_256 k > n guard mismatch");
        // {n, k}: nothing to select, so the output stays untouched
        const std::vector<int> untouched(8, -7);
        for (const auto & nk : std::vector<std::pair<int, int>>{{3, 0}, {3, -1}, {0, 1}, {0, 0}}) {
            d_out.put(untouched);
            radix_threshold_4x8_test_k<<<1, 256>>>(d_vals.p, nk.first, nk.second, d_out.p, 8);
            ck(cudaGetLastError());
            ck(cudaDeviceSynchronize());
            require(d_out.get() == untouched, "radix_topk_threshold_4x8_256 empty selection wrote output");
            radix_threshold_11_11_10_test_k<<<1, 256>>>(d_vals.p, nk.first, nk.second, d_out.p, 8);
            ck(cudaGetLastError());
            ck(cudaDeviceSynchronize());
            require(d_out.get() == untouched, "radix_topk_threshold_11_11_10_256 empty selection wrote output");
        }
    }
    // Case 3: Sub-pass radix_topk_pass_256 (pre-settled top-12 prefix, 12+4+0 bit passes like DS41 k_idx_topk).
    {
        constexpr uint32_t kUpperPref = 0x80500000u;
        constexpr uint32_t kUpperMask = 0xFFF00000u;
        std::vector<uint32_t> keys(300);
        for (int i = 0; i < 300; ++i) {
            keys[size_t(i)] = kUpperPref | uint32_t((i * 7) % 16);  // equal above bit 4: all three passes run, with ties at the cutoff
        }
        const int k_sub = 77;
        std::vector<int> expected_sub(keys.size());
        for (int i = 0; i < int(keys.size()); ++i) expected_sub[size_t(i)] = i;
        std::stable_sort(expected_sub.begin(), expected_sub.end(), [&](int a, int b) {
            return keys[size_t(a)] > keys[size_t(b)];
        });
        expected_sub.resize(size_t(k_sub));
        std::sort(expected_sub.begin(), expected_sub.end());

        DevBuf<uint32_t> d_keys(keys.size());
        DevBuf<int> d_out(static_cast<size_t>(k_sub));
        d_keys.put(keys);
        d_out.put(std::vector<int>(size_t(k_sub), -1));
        radix_subpass_256_test_k<<<1, 256>>>(d_keys.p, int(keys.size()), k_sub, kUpperPref, kUpperMask, d_out.p, k_sub);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        require(d_out.get() == expected_sub, "radix_topk_pass_256 subpass compaction mismatch");
    }
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("common_kernels_contract: SKIP (no CUDA device)\n");
        return 77;
    }
    test_conversions();
    test_adds_and_gather();
    test_cache_write_and_swiglu_bf16();
    test_argmax();
    test_edge_sizes();
    test_radix_topk();
    std::printf("common_kernels_contract: PASS\n");
    return 0;
}
