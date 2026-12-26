// Contract tests for tqllm_cuda::common shared elementwise, gather, and argmax kernels.
#include "core/common_kernels.cuh"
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
    std::printf("common_kernels_contract: PASS\n");
    return 0;
}
