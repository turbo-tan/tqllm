// Contract tests for tqllm_cuda::common shared elementwise, gather, argmax, and radix top-K kernels.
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

void test_row_and_id_gathers() {
    // 1. gather_rows_f32: non-power-of-two cols, duplicate/out-of-order rows, OOB sentinels, rows=0 / cols=0 no-ops.
    constexpr int V = 13, C = 263, R = 5;
    std::vector<float> src(size_t(V) * C);
    for (size_t i = 0; i < src.size(); ++i) src[i] = float(int(i % 131) - 65) * 0.125f;
    std::vector<int> idx{12, 0, 7, 12, 3};
    std::vector<float> dst_init(size_t(R) * C + 8, -999.f);
    DevBuf<float> d_src(src.size()), d_dst(dst_init.size());
    DevBuf<int> d_idx(idx.size());
    d_src.put(src);
    d_idx.put(idx);
    d_dst.put(dst_init);
    tqllm_cuda::common::gather_rows_f32(d_src.p, d_idx.p, d_dst.p + 2, 0, C, nullptr);
    tqllm_cuda::common::gather_rows_f32(d_src.p, d_idx.p, d_dst.p + 2, R, 0, nullptr);
    ck(cudaDeviceSynchronize());
    require(d_dst.get() == dst_init, "gather_rows_f32 zero-dim should be no-op");

    tqllm_cuda::common::gather_rows_f32(d_src.p, d_idx.p, d_dst.p + 2, R, C, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_dst = d_dst.get();
    require(h_dst[0] == -999.f && h_dst[1] == -999.f, "gather_rows_f32 leading sentinel clobbered");
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c)
            require(h_dst[size_t(2) + size_t(r) * C + size_t(c)] == src[size_t(idx[size_t(r)]) * C + size_t(c)],
                    "gather_rows_f32 mismatch");
    for (size_t k = size_t(2) + size_t(R) * C; k < h_dst.size(); ++k)
        require(h_dst[k] == -999.f, "gather_rows_f32 trailing sentinel clobbered");

    // 2. gather_rows_bytes: aligned 16B, aligned base + odd row_bytes > 16 (16B head + byte tail), unaligned pointers,
    //    small odd row_bytes, and rows=0 / row_bytes=0 no-ops.
    auto check_bytes_case = [](int64_t row_bytes, size_t src_off, size_t dst_off) {
        constexpr int NB = 9, NR = 5;
        const size_t src_cap = src_off + size_t(NB) * size_t(row_bytes) + 32;
        const size_t dst_cap = dst_off + size_t(NR) * size_t(row_bytes) + 32;
        std::vector<uint8_t> h_src(src_cap, 0xA5u), h_out(dst_cap, 0x5Au);
        for (size_t i = 0; i < size_t(NB) * size_t(row_bytes); ++i)
            h_src[src_off + i] = uint8_t((i * 37u + 11u) & 0xFFu);
        std::vector<uint32_t> ids{0u, 8u, 3u, 0u, 5u};  // row 0 gathers id 0 so aligned+37B hits uint4 + 5B tail!
        DevBuf<uint8_t> d_bsrc(src_cap), d_bout(dst_cap);
        DevBuf<uint32_t> d_bids(ids.size());
        d_bsrc.put(h_src);
        d_bout.put(h_out);
        d_bids.put(ids);

        tqllm_cuda::common::gather_rows_bytes(d_bsrc.p + src_off, d_bout.p + dst_off, d_bids.p, 0, row_bytes, nullptr);
        tqllm_cuda::common::gather_rows_bytes(d_bsrc.p + src_off, d_bout.p + dst_off, d_bids.p, NR, 0, nullptr);
        ck(cudaDeviceSynchronize());
        require(d_bout.get() == h_out, "gather_rows_bytes rows=0/row_bytes=0 must be no-op");

        tqllm_cuda::common::gather_rows_bytes(d_bsrc.p + src_off, d_bout.p + dst_off, d_bids.p, NR, row_bytes, nullptr);
        ck(cudaDeviceSynchronize());
        auto got = d_bout.get();
        for (size_t i = 0; i < dst_off; ++i)
            require(got[i] == 0x5Au, "gather_rows_bytes leading OOB write");
        for (int r = 0; r < NR; ++r) {
            const size_t s0 = src_off + size_t(ids[size_t(r)]) * size_t(row_bytes);
            const size_t d0 = dst_off + size_t(r) * size_t(row_bytes);
            for (int64_t b = 0; b < row_bytes; ++b)
                require(got[d0 + size_t(b)] == h_src[s0 + size_t(b)], "gather_rows_bytes mismatch");
        }
        for (size_t i = dst_off + size_t(NR) * size_t(row_bytes); i < dst_cap; ++i)
            require(got[i] == 0x5Au, "gather_rows_bytes trailing OOB write");
    };
    check_bytes_case(64, 0, 0);    // 16B aligned uint4 fast path
    check_bytes_case(544, 16, 32); // multi-iteration 16B aligned uint4 fast path
    check_bytes_case(37, 0, 0);    // 16B aligned base + odd row_bytes (uint4 head + byte tail on row 0, byte path on row 1)
    check_bytes_case(64, 1, 3);    // unaligned src & dst with multiple-of-16 row_bytes
    check_bytes_case(19, 3, 5);    // unaligned src & dst with odd row_bytes
    check_bytes_case(1, 0, 0);     // 1-byte row
    check_bytes_case(7, 0, 0);     // 7-byte row

    // 3. gather_f32_ids & gather_f32_row_dev_id.
    constexpr int M = 600, K = 517;
    std::vector<float> pool(M);
    for (int i = 0; i < M; ++i) pool[size_t(i)] = float(i * 3 - 400) * 0.25f;
    std::vector<int> gids(K);
    for (int i = 0; i < K; ++i) gids[size_t(i)] = (i * 73 + 19) % M;
    std::vector<float> gout_init(K + 4, -777.f);
    DevBuf<float> d_pool(M), d_gout(gout_init.size());
    DevBuf<int> d_gids(K);
    d_pool.put(pool);
    d_gids.put(gids);
    d_gout.put(gout_init);
    tqllm_cuda::common::gather_f32_ids(d_pool.p, d_gids.p, d_gout.p + 1, 0, nullptr);
    tqllm_cuda::common::gather_f32_ids(d_pool.p, d_gids.p, d_gout.p + 1, K, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_gout = d_gout.get();
    require(h_gout[0] == -777.f && h_gout[size_t(1 + K)] == -777.f, "gather_f32_ids sentinel clobbered");
    for (int i = 0; i < K; ++i)
        require(h_gout[size_t(1 + i)] == pool[size_t(gids[size_t(i)])], "gather_f32_ids mismatch");

    constexpr int TR = 7, TW = 523;
    std::vector<float> tbl(size_t(TR) * TW);
    for (size_t i = 0; i < tbl.size(); ++i) tbl[i] = float(int(i % 97) - 40) * 0.5f;
    std::vector<int> dev_id{5};
    std::vector<float> row_init(TW + 4, -555.f);
    DevBuf<float> d_tbl(tbl.size()), d_row(row_init.size());
    DevBuf<int> d_id(1);
    d_tbl.put(tbl);
    d_id.put(dev_id);
    d_row.put(row_init);
    tqllm_cuda::common::gather_f32_row_dev_id(d_tbl.p, d_id.p, d_row.p + 1, 0, nullptr);
    tqllm_cuda::common::gather_f32_row_dev_id(d_tbl.p, d_id.p, d_row.p + 1, TW, nullptr);
    ck(cudaDeviceSynchronize());
    auto h_row = d_row.get();
    require(h_row[0] == -555.f && h_row[size_t(1 + TW)] == -555.f, "gather_f32_row_dev_id sentinel clobbered");
    for (int j = 0; j < TW; ++j)
        require(h_row[size_t(1 + j)] == tbl[size_t(5) * TW + size_t(j)], "gather_f32_row_dev_id mismatch");
}

__global__ void radix_prims_test_k(const float * vals, int n_vals, uint32_t * keys_nan0, uint32_t * keys_nan_neginf,
                                   const uint32_t * scan_in, int * bit_in,
                                   uint32_t * scan_u32_out, uint32_t * scan_bit_out, int * scan_ibit_out,
                                   uint32_t * totals_out,
                                   const int * sorted_arr, int n_sorted, const int * queries, int n_q, int * lb_out) {
    __shared__ uint32_t warp_tot[8];
    __shared__ int iwarp_tot[8];
    const int tx = int(threadIdx.x);
    if (tx < n_vals) {
        keys_nan0[tx] = tqllm_cuda::common::float_to_sortable_u32<true>(vals[tx]);
        keys_nan_neginf[tx] = tqllm_cuda::common::float_to_sortable_u32<false>(vals[tx]);
    }
    uint32_t eu = 0u, eb = 0u;
    int eib = 0;
    const uint32_t tu = tqllm_cuda::common::block_excl_scan_256_u32(scan_in[tx], warp_tot, eu);
    const uint32_t tb = tqllm_cuda::common::block_excl_scan_256_bit(bit_in[tx], warp_tot, eb);
    const int tib = tqllm_cuda::common::block_excl_scan_256_bit(bit_in[tx], iwarp_tot, eib);
    scan_u32_out[tx] = eu;
    scan_bit_out[tx] = eb;
    scan_ibit_out[tx] = eib;
    if (tx == 0) {
        totals_out[0] = tu;
        totals_out[1] = tb;
        totals_out[2] = uint32_t(tib);
    }
    if (tx < n_q) lb_out[tx] = tqllm_cuda::common::lower_bound_dev(sorted_arr, n_sorted, queries[tx]);
}

template <bool NanToZero>
__global__ void __launch_bounds__(256) radix_topk_1b_test_k(const float * sc, int valid, int top_k, int * out) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_tot[8];
    __shared__ uint32_t s_pref, s_rem;
    tqllm_cuda::common::radix_select_topk_1b_256<NanToZero, true>(
        sc, valid, top_k, out, hist, warp_tot, s_pref, s_rem, -1);
}

__global__ void __launch_bounds__(256) radix_topk_4x8_test_k(const float * sc, int valid, int top_k, int * out) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_tot[8];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_rem, s_gt, s_done;
    const int tx = int(threadIdx.x);
    if (valid <= top_k) {
        for (int i = tx; i < top_k; i += 256) out[i] = (i < valid) ? i : -1;
        return;
    }
    uint32_t thresh = 0u;
    int eq_take = 0;
    tqllm_cuda::common::radix_topk_threshold_4x8_256(
        valid, top_k, hist, warp_tot, s_prefix, s_mask, s_rem, s_gt, s_done, thresh, eq_take,
        [&](int i) -> uint32_t { return tqllm_cuda::common::float_to_sortable_u32<false>(sc[i]); });
    tqllm_cuda::common::radix_compact_threshold_256(
        0, valid, thresh, uint32_t(eq_take), warp_tot,
        [&](int i, bool &) -> uint32_t { return tqllm_cuda::common::float_to_sortable_u32<false>(sc[i]); },
        [&](uint32_t dst, int i) { if (int(dst) < top_k) out[dst] = i; });
}

__global__ void __launch_bounds__(1024) radix_topk_u32_1024_bits_k(const uint32_t * bits, int valid, int top_k, int32_t * out) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t warp_tot[32];
    __shared__ uint32_t prefix_s;
    __shared__ int remain_s;
    const int tid = int(threadIdx.x);
    const int need = valid < top_k ? valid : top_k;
    for (int i = tid; i < top_k; i += 1024)
        if (i >= need) out[i] = -1;
    if (need <= 0) return;
    tqllm_cuda::common::radix_select_topk_u32_1024(bits, valid, need, out, hist, warp_tot, prefix_s, remain_s);
}

std::vector<int> cpu_topk_asc_ref(const std::vector<float> & sc, int valid, int top_k, bool nan_below_neginf) {
    std::vector<int> out(static_cast<size_t>(top_k), -1);
    const int take = std::min(std::max(valid, 0), top_k);
    if (take <= 0) return out;
    std::vector<int> order(static_cast<size_t>(valid));
    for (int i = 0; i < valid; ++i) order[size_t(i)] = i;
    auto rank_val = [&](float v, int & tier, float & clean) {
        if (std::isnan(v)) {
            if (nan_below_neginf) {
                tier = 0;
                clean = 0.0f;
            } else {
                tier = 1;
                clean = -std::numeric_limits<float>::infinity();
            }
            return;
        }
        tier = 1;
        clean = (v == 0.0f) ? 0.0f : v;
    };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        int ta = 0, tb = 0;
        float fa = 0.0f, fb = 0.0f;
        rank_val(sc[size_t(a)], ta, fa);
        rank_val(sc[size_t(b)], tb, fb);
        if (ta != tb) return ta > tb;
        return fa > fb;
    });
    for (int i = 0; i < take; ++i) out[size_t(i)] = order[size_t(i)];
    std::sort(out.begin(), out.begin() + take);
    return out;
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
    std::vector<int> sorted_arr{1, 4, 4, 4, 9, 15, 22};
    std::vector<int> queries{-5, 1, 3, 4, 5, 22, 99};

    DevBuf<float> d_probe(probe.size());
    DevBuf<uint32_t> d_k0(probe.size()), d_kn(probe.size()), d_sin(256), d_su(256), d_sb(256), d_tot(3);
    DevBuf<int> d_bin(256), d_sib(256), d_sarr(sorted_arr.size()), d_q(queries.size()), d_lb(queries.size());
    d_probe.put(probe);
    d_sin.put(scan_in);
    d_bin.put(bit_in);
    d_sarr.put(sorted_arr);
    d_q.put(queries);
    radix_prims_test_k<<<1, 256>>>(d_probe.p, int(probe.size()), d_k0.p, d_kn.p,
                                   d_sin.p, d_bin.p, d_su.p, d_sb.p, d_sib.p, d_tot.p,
                                   d_sarr.p, int(sorted_arr.size()), d_q.p, int(queries.size()), d_lb.p);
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

    auto su = d_su.get(), sb = d_sb.get();
    auto sib = d_sib.get();
    auto tot = d_tot.get();
    uint32_t acc_u = 0u, acc_b = 0u;
    for (int i = 0; i < 256; ++i) {
        require(su[size_t(i)] == acc_u, "block_excl_scan_256_u32 mismatch");
        require(sb[size_t(i)] == acc_b && uint32_t(sib[size_t(i)]) == acc_b, "block_excl_scan_256_bit mismatch");
        acc_u += scan_in[size_t(i)];
        acc_b += (bit_in[size_t(i)] != 0) ? 1u : 0u;
    }
    require(tot[0] == acc_u && tot[1] == acc_b && tot[2] == acc_b, "block_excl_scan_256 totals mismatch");

    auto lb = d_lb.get();
    for (size_t i = 0; i < queries.size(); ++i) {
        const int exp = int(std::lower_bound(sorted_arr.begin(), sorted_arr.end(), queries[i]) - sorted_arr.begin());
        require(lb[i] == exp, "lower_bound_dev mismatch");
    }

    auto verify_topk_case = [&](const std::vector<float> & sc, int valid, int top_k, const std::string & label) {
        DevBuf<float> d_sc(sc.empty() ? 1 : sc.size());
        if (!sc.empty()) d_sc.put(sc);
        DevBuf<int> d_o1(static_cast<size_t>(top_k)), d_o2(static_cast<size_t>(top_k)), d_o4(static_cast<size_t>(top_k));
        radix_topk_1b_test_k<true><<<1, 256>>>(d_sc.p, valid, top_k, d_o1.p);
        radix_topk_1b_test_k<false><<<1, 256>>>(d_sc.p, valid, top_k, d_o2.p);
        radix_topk_4x8_test_k<<<1, 256>>>(d_sc.p, valid, top_k, d_o4.p);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        const auto ref_nan0 = cpu_topk_asc_ref(sc, valid, top_k, true);
        const auto ref_nan_inf = cpu_topk_asc_ref(sc, valid, top_k, false);
        require(d_o1.get() == ref_nan0, "radix_select_topk_1b_256<true> mismatch: " + label);
        require(d_o2.get() == ref_nan_inf, "radix_select_topk_1b_256<false> mismatch: " + label);
        require(d_o4.get() == ref_nan_inf, "radix_topk_threshold_4x8_256 mismatch: " + label);

        // Also test 1024-thread u32 kernel on sortable keys matching NanToZero=true.
        std::vector<uint32_t> h_bits(size_t(std::max(valid, 1)), 0u);
        for (int i = 0; i < valid; ++i) {
            float v = sc[size_t(i)];
            if (std::isnan(v)) {
                h_bits[size_t(i)] = 0u;
            } else {
                if (v == 0.0f) v = 0.0f;
                uint32_t u = 0u;
                std::memcpy(&u, &v, 4);
                h_bits[size_t(i)] = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
            }
        }
        DevBuf<uint32_t> d_bits(h_bits.size());
        DevBuf<int32_t> d_o1024(static_cast<size_t>(top_k));
        d_bits.put(h_bits);
        radix_topk_u32_1024_bits_k<<<1, 1024>>>(d_bits.p, valid, top_k, d_o1024.p);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        auto got1024 = d_o1024.get();
        for (int i = 0; i < top_k; ++i)
            require(int(got1024[size_t(i)]) == ref_nan0[size_t(i)], "radix_select_topk_u32_1024 mismatch: " + label);
    };

    // Case A: mixed positives, negatives, -0.0/+0.0, +/-inf, NaN, and heavy multi-way ties across 256-thread blocks.
    {
        constexpr int N = 1031;
        std::mt19937 rng(20261225);
        std::vector<float> palette{-inf, -42.5f, -3.75f, -0.25f, -0.0f, +0.0f, 0.25f, 1.5f, 1.5f, 7.0f, 99.0f, +inf, qnan};
        std::vector<float> sc(N);
        for (int i = 0; i < N; ++i) sc[size_t(i)] = palette[rng() % palette.size()];
        verify_topk_case(sc, N, 128, "mixed_ties_128");
        verify_topk_case(sc, N, 33, "mixed_ties_33");
        verify_topk_case(sc, N, 1, "mixed_ties_1");
    }

    // Case B: valid <= top_k (valid=0, valid < top_k, valid == top_k).
    {
        std::vector<float> sc(32, -2.0f);
        verify_topk_case(sc, 0, 16, "valid_0");
        verify_topk_case(sc, 7, 16, "valid_lt_topk");
        verify_topk_case(sc, 16, 16, "valid_eq_topk");
    }

    // Case C: all-equal values (must pick indices 0..top_k-1 in ascending order).
    {
        std::vector<float> sc(600, -3.25f);
        verify_topk_case(sc, 600, 73, "all_equal_neg");
    }

    // Case D: negatives + -inf + NaN boundary (differentiating NanToZero=true vs NanToZero=false when -inf/NaN tie!).
    {
        std::vector<float> sc(520, -inf);
        for (int i = 0; i < 520; i += 17) sc[size_t(i)] = qnan;
        for (int i = 5; i < 520; i += 29) sc[size_t(i)] = -float(1000 - i);
        verify_topk_case(sc, 520, 45, "negatives_and_neginf_45");
        verify_topk_case(sc, 520, 480, "neginf_and_nan_ties_480");
        std::vector<float> all_neginf(300, -inf);
        verify_topk_case(all_neginf, 300, 64, "all_neginf_64");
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
    test_argmax();
    test_edge_sizes();
    test_row_and_id_gathers();
    test_radix_topk();
    std::printf("common_kernels_contract: PASS\n");
    return 0;
}
