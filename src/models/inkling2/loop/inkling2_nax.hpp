#pragma once
// M5 matrix-unit (MPP matmul2d 16x32x16) kernels for Inkling-2-Mini decode and verify (1..16 rows):
// - NVFP4 and MXFP8 routed experts with fused capped SwiGLU and L2-resident packed intermediates
// - 4-bit group-64 affine dense projections and LM head
// Every kernel preserves per-row accumulation order across 1..16 rows (row-invariant: spec == plain bit for bit).
#include "debug.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace tqllm::mlx_backend {
namespace nax_detail {
inline const std::string& header() {
    static const std::string h = [] {
        std::string out = R"METAL(
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
constant half E2M1H[16] = {0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
                           -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};
constant half E4M3H[256] = {)METAL";
        for (int b = 0; b < 256; ++b) {
            const int ex = (b >> 3) & 15, man = b & 7;
            double v = ex ? (1.0 + man / 8.0) * double(1 << ex) / 128.0 : man / 8.0 / 64.0;
            if ((b & 0x7f) == 0x7f) v = 0.0;
            out += std::string(b ? ", " : "") + (b & 128 ? "-" : "") + std::to_string(v) + "h";
        }
        out += R"METAL(};
inline float4 bf16x4_f(ushort4 v) {
    return float4(as_type<float>(uint(v.x) << 16), as_type<float>(uint(v.y) << 16),
                  as_type<float>(uint(v.z) << 16), as_type<float>(uint(v.w) << 16));
}
inline half4 load_half4(const device bfloat16_t* p) {
    return half4(bf16x4_f(*(const device ushort4*)p));
}
inline half4 load_half4(const device half* p) {
    return *(const device half4*)p;
}
)METAL";
        return out;
    }();
    return h;
}

inline int gpu_generation() {
    try {
        const auto info = mlx::core::device_info(mlx::core::Device::gpu);
        const auto it = info.find("architecture");
        if (it == info.end()) return 0;
        const auto* arch = std::get_if<std::string>(&it->second);
        if (!arch) return 0;
        const auto at = arch->find("_g");
        if (at == std::string::npos) return 0;
        int g = 0, digits = 0;
        for (size_t i = at + 2; i < arch->size() && (*arch)[i] >= '0' && (*arch)[i] <= '9' && digits < 4; ++i, ++digits)
            g = g * 10 + ((*arch)[i] - '0');
        return digits ? g : 0;
    } catch (const std::exception&) {
        return 0;
    }
}
}  // namespace nax_detail

struct NaxNvfp4Experts {
    mlx::core::array codes;   // [E, O/32, K/16, 32, 2] uint32
    mlx::core::array scales;  // [E, O/32, K/16, 32] uint8
    mlx::core::array global;  // [E] float32 (outer / 2688.0f)
    int E = 0, O = 0, K = 0;
};

struct NaxMxfp8Experts {
    mlx::core::array codes;   // [E, O/32, K/16, 32, 4] uint32
    mlx::core::array scales;  // [E, O/32, K/32, 32] uint8
    int E = 0, O = 0, K = 0;
};

struct NaxAffine4 {
    mlx::core::array codes;   // [OB, K/16, 32, 2] uint32
    mlx::core::array scales;  // [OB, K/64, 32] float16
    mlx::core::array biases;  // [OB, K/64, 32] float16
    int O = 0, K = 0;
};

struct NaxAffine8 {
    mlx::core::array codes;   // [OB, K/16, 32, 4] uint32
    mlx::core::array scales;  // [OB, K/64, 32] float16
    mlx::core::array biases;  // [OB, K/64, 32] float16
    int O = 0, K = 0;
};

struct NaxAffine6 {
    mlx::core::array lo;      // [OB, K/16, 32, 2] uint32 (low 4 bits)
    mlx::core::array hi;      // [OB, K/16, 32] uint32 (high 2 bits)
    mlx::core::array scales;  // [OB, K/64, 32] float16
    mlx::core::array biases;  // [OB, K/64, 32] float16
    int O = 0, K = 0;
};

struct NaxBf16 {
    mlx::core::array w;       // [OB, K/16, 32, 16] bfloat16
    int O = 0, K = 0, blk0 = 0;
    NaxBf16 slice_rows(int row_start, int row_count) const {
        if (row_start < 0 || row_start % 32 || row_count <= 0 || row_start + row_count > O)
            throw std::invalid_argument("NaxBf16::slice_rows range");
        return NaxBf16{w, row_count, K, blk0 + row_start / 32};
    }
};

// GPU packer for NVFP4 experts: codes_u32 [E, O, K/8] uint32, scales_u8 [E, O, K/16] uint8, outer [E] float32
inline NaxNvfp4Experts pack_nvfp4_nax(const mlx::core::array& codes_u32, const mlx::core::array& scales_u8,
                                      const mlx::core::array& outer) {
    namespace mx = mlx::core;
    const int E = codes_u32.shape(0), O = codes_u32.shape(1), K = codes_u32.shape(2) * 8;
    if (O % 32 || K % 16) throw std::invalid_argument("pack_nvfp4_nax shape");
    const int NB = O / 32, KS = K / 16;
    static const char* src = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint ks = threadgroup_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint e = threadgroup_position_in_grid.z;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint row0 = blk * 32u + fn;
    const uint k0 = ks * 16u + fm;
    const uint k1 = k0 + 8u;
    const device uchar* eb = bytes + size_t(e) * O * (K / 2);
    uint wx = 0u, wy = 0u;
    for (uint p = 0; p < 4u; ++p) {
        const device uchar* r0 = eb + size_t(row0 + p) * (K / 2);
        const device uchar* r1 = eb + size_t(row0 + 16u + p) * (K / 2);
        const uint n0 = (uint(r0[k0 >> 1]) >> ((k0 & 1u) * 4u)) & 15u;
        const uint n1 = (uint(r0[k1 >> 1]) >> ((k1 & 1u) * 4u)) & 15u;
        const uint m0 = (uint(r1[k0 >> 1]) >> ((k0 & 1u) * 4u)) & 15u;
        const uint m1 = (uint(r1[k1 >> 1]) >> ((k1 & 1u) * 4u)) & 15u;
        wx |= (n0 << (4u * p)) | (n1 << (4u * p + 16u));
        wy |= (m0 << (4u * p)) | (m1 << (4u * p + 16u));
    }
    const size_t dst = ((size_t(e) * NB + blk) * KS + ks) * 32u + lane;
    out_codes[dst * 2u] = wx;
    out_codes[dst * 2u + 1u] = wy;
    out_scales[dst] = scales[(size_t(e) * O + blk * 32u + lane) * KS + ks];
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_pack_nvfp4_nax", {"bytes", "scales"}, {"out_codes", "out_scales"}, src);
    auto r = kernel({mx::contiguous(mx::view(codes_u32, mx::uint8)), mx::contiguous(scales_u8)},
                    {{E, NB, KS, 32, 2}, {E, NB, KS, 32}}, {mx::uint32, mx::uint8},
                    {KS * 32, NB, E}, {32, 1, 1}, {{"O", O}, {"K", K}, {"NB", NB}, {"KS", KS}},
                    std::nullopt, false, mx::Device(mx::Device::gpu));
    auto g = mx::multiply(mx::astype(outer, mx::float32), mx::array(1.0f / 2688.0f));
    mx::eval({r[0], r[1], g});
    return NaxNvfp4Experts{r[0], r[1], g, E, O, K};
}

// GPU packer for MXFP8 experts: codes_u32 [E, O, K/4] uint32, scales_u8 [E, O, K/32] uint8
inline NaxMxfp8Experts pack_mxfp8_nax(const mlx::core::array& codes_u32, const mlx::core::array& scales_u8) {
    namespace mx = mlx::core;
    const int E = codes_u32.shape(0), O = codes_u32.shape(1), K = codes_u32.shape(2) * 4;
    if (O % 32 || K % 32) throw std::invalid_argument("pack_mxfp8_nax shape");
    const int NB = O / 32, KS = K / 16, KG = K / 32;
    static const char* src = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint ks = threadgroup_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint e = threadgroup_position_in_grid.z;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint row0 = blk * 32u + fn;
    const uint k0 = ks * 16u + fm;
    const uint k1 = k0 + 8u;
    const device uchar* eb = bytes + size_t(e) * O * K;
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    for (uint p = 0; p < 4u; ++p) {
        const device uchar* r0 = eb + size_t(row0 + p) * K;
        const device uchar* r1 = eb + size_t(row0 + 16u + p) * K;
        w0 |= uint(r0[k0]) << (8u * p);
        w1 |= uint(r0[k1]) << (8u * p);
        w2 |= uint(r1[k0]) << (8u * p);
        w3 |= uint(r1[k1]) << (8u * p);
    }
    const size_t dst = ((size_t(e) * NB + blk) * KS + ks) * 32u + lane;
    out_codes[dst * 4u] = w0;
    out_codes[dst * 4u + 1u] = w1;
    out_codes[dst * 4u + 2u] = w2;
    out_codes[dst * 4u + 3u] = w3;
    if ((ks & 1u) == 0u) {
        const uint kg = ks >> 1;
        out_scales[((size_t(e) * NB + blk) * KG + kg) * 32u + lane] =
            scales[(size_t(e) * O + blk * 32u + lane) * KG + kg];
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_pack_mxfp8_nax", {"bytes", "scales"}, {"out_codes", "out_scales"}, src);
    auto r = kernel({mx::contiguous(mx::view(codes_u32, mx::uint8)), mx::contiguous(scales_u8)},
                    {{E, NB, KS, 32, 4}, {E, NB, KG, 32}}, {mx::uint32, mx::uint8},
                    {KS * 32, NB, E}, {32, 1, 1}, {{"O", O}, {"K", K}, {"NB", NB}, {"KS", KS}, {"KG", KG}},
                    std::nullopt, false, mx::Device(mx::Device::gpu));
    mx::eval({r[0], r[1]});
    return NaxMxfp8Experts{r[0], r[1], E, O, K};
}

// GPU packer for 4-bit group-64 affine weights: codes [O, K/8] uint32, scales/biases [O, K/64] bfloat16
inline NaxAffine4 pack_affine4_nax(const mlx::core::array& codes_u32, const mlx::core::array& scales_bf16,
                                   const mlx::core::array& biases_bf16) {
    namespace mx = mlx::core;
    const int O = codes_u32.shape(0), K = codes_u32.shape(1) * 8;
    if (K % 64 || scales_bf16.dtype() != mx::bfloat16 || biases_bf16.dtype() != mx::bfloat16)
        throw std::invalid_argument("pack_affine4_nax shape/dtype");
    const int NB = (O + 31) / 32, KS = K / 16, KG = K / 64;
    static const char* src = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint ks = threadgroup_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint row0 = blk * 32u + fn;
    const uint k0 = ks * 16u + fm;
    const uint k1 = k0 + 8u;
    uint wx = 0u, wy = 0u;
    for (uint p = 0; p < 4u; ++p) {
        const uint ra = row0 + p, rb = row0 + 16u + p;
        if (ra < uint(O)) {
            const device uchar* r0 = bytes + size_t(ra) * (K / 2);
            const uint n0 = (uint(r0[k0 >> 1]) >> ((k0 & 1u) * 4u)) & 15u;
            const uint n1 = (uint(r0[k1 >> 1]) >> ((k1 & 1u) * 4u)) & 15u;
            wx |= (n0 << (4u * p)) | (n1 << (4u * p + 16u));
        }
        if (rb < uint(O)) {
            const device uchar* r1 = bytes + size_t(rb) * (K / 2);
            const uint m0 = (uint(r1[k0 >> 1]) >> ((k0 & 1u) * 4u)) & 15u;
            const uint m1 = (uint(r1[k1 >> 1]) >> ((k1 & 1u) * 4u)) & 15u;
            wy |= (m0 << (4u * p)) | (m1 << (4u * p + 16u));
        }
    }
    const size_t dst = (size_t(blk) * KS + ks) * 32u + lane;
    out_codes[dst * 2u] = wx;
    out_codes[dst * 2u + 1u] = wy;
    if ((ks & 3u) == 0u) {
        const uint kg = ks >> 2;
        const uint row = blk * 32u + lane;
        const size_t sd = (size_t(blk) * KG + kg) * 32u + lane;
        out_scales[sd] = row < uint(O) ? half(float(scales[size_t(row) * KG + kg])) : half(0.0h);
        out_biases[sd] = row < uint(O) ? half(float(biases[size_t(row) * KG + kg])) : half(0.0h);
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_pack_affine4_nax", {"bytes", "scales", "biases"},
                                                {"out_codes", "out_scales", "out_biases"}, src);
    auto r = kernel({mx::contiguous(mx::view(codes_u32, mx::uint8)),
                     mx::contiguous(scales_bf16),
                     mx::contiguous(biases_bf16)},
                    {{NB, KS, 32, 2}, {NB, KG, 32}, {NB, KG, 32}}, {mx::uint32, mx::float16, mx::float16},
                    {KS * 32, NB, 1}, {32, 1, 1}, {{"O", O}, {"K", K}, {"NB", NB}, {"KS", KS}, {"KG", KG}},
                    std::nullopt, false, mx::Device(mx::Device::gpu));
    mx::eval({r[0], r[1], r[2]});
    return NaxAffine4{r[0], r[1], r[2], O, K};
}

// GPU packer for 8-bit group-64 affine weights: codes [O, K/4] uint32, scales/biases [O, K/64] bfloat16
inline NaxAffine8 pack_affine8_nax(const mlx::core::array& codes_u32, const mlx::core::array& scales_bf16,
                                   const mlx::core::array& biases_bf16) {
    namespace mx = mlx::core;
    const int O = codes_u32.shape(0), K = codes_u32.shape(1) * 4;
    if (K % 64 || scales_bf16.dtype() != mx::bfloat16 || biases_bf16.dtype() != mx::bfloat16)
        throw std::invalid_argument("pack_affine8_nax shape/dtype");
    const int NB = (O + 31) / 32, KS = K / 16, KG = K / 64;
    static const char* src = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint ks = threadgroup_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint row0 = blk * 32u + fn;
    const uint k0 = ks * 16u + fm;
    const uint k1 = k0 + 8u;
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    for (uint p = 0; p < 4u; ++p) {
        const uint ra = row0 + p, rb = row0 + 16u + p;
        if (ra < uint(O)) {
            const device uchar* r0 = bytes + size_t(ra) * K;
            w0 |= uint(r0[k0]) << (8u * p);
            w1 |= uint(r0[k1]) << (8u * p);
        }
        if (rb < uint(O)) {
            const device uchar* r1 = bytes + size_t(rb) * K;
            w2 |= uint(r1[k0]) << (8u * p);
            w3 |= uint(r1[k1]) << (8u * p);
        }
    }
    const size_t dst = (size_t(blk) * KS + ks) * 32u + lane;
    out_codes[dst * 4u] = w0;
    out_codes[dst * 4u + 1u] = w1;
    out_codes[dst * 4u + 2u] = w2;
    out_codes[dst * 4u + 3u] = w3;
    if ((ks & 3u) == 0u) {
        const uint kg = ks >> 2;
        const uint row = blk * 32u + lane;
        const size_t sd = (size_t(blk) * KG + kg) * 32u + lane;
        out_scales[sd] = row < uint(O) ? half(float(scales[size_t(row) * KG + kg])) : half(0.0h);
        out_biases[sd] = row < uint(O) ? half(float(biases[size_t(row) * KG + kg])) : half(0.0h);
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_pack_affine8_nax", {"bytes", "scales", "biases"},
                                                {"out_codes", "out_scales", "out_biases"}, src);
    auto r = kernel({mx::contiguous(mx::view(codes_u32, mx::uint8)),
                     mx::contiguous(scales_bf16),
                     mx::contiguous(biases_bf16)},
                    {{NB, KS, 32, 4}, {NB, KG, 32}, {NB, KG, 32}}, {mx::uint32, mx::float16, mx::float16},
                    {KS * 32, NB, 1}, {32, 1, 1}, {{"O", O}, {"K", K}, {"NB", NB}, {"KS", KS}, {"KG", KG}},
                    std::nullopt, false, mx::Device(mx::Device::gpu));
    mx::eval({r[0], r[1], r[2]});
    return NaxAffine8{r[0], r[1], r[2], O, K};
}

// GPU packer for 6-bit group-64 affine weights: codes [O, K*6/32] uint32, scales/biases [O, K/64] float
inline NaxAffine6 pack_affine6_nax(const mlx::core::array& codes_u32, const mlx::core::array& scales_in,
                                   const mlx::core::array& biases_in) {
    namespace mx = mlx::core;
    const int O = codes_u32.shape(0), K = codes_u32.shape(1) * 32 / 6;
    if (K % 64 || codes_u32.shape(1) * 32 != K * 6 || scales_in.shape() != mx::Shape{O, K / 64} ||
        biases_in.shape() != scales_in.shape())
        throw std::invalid_argument("pack_affine6_nax shape");
    const int NB = (O + 31) / 32, KS = K / 16, KG = K / 64;
    static const char* src = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint ks = threadgroup_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint row0 = blk * 32u + fn;
    const uint k0 = ks * 16u + fm;
    const uint k1 = k0 + 8u;
    const size_t row_bytes = size_t(K) * 3u / 4u;
    auto read6 = [&](const device uchar* rb, uint k) -> uint {
        const uint bit = k * 6u;
        const uint bi = bit >> 3;
        const uint sh = bit & 7u;
        const uint v = uint(rb[bi]) | (sh > 2u ? (uint(rb[bi + 1u]) << 8) : 0u);
        return (v >> sh) & 63u;
    };
    uint wx = 0u, wy = 0u, wh = 0u;
    for (uint p = 0; p < 4u; ++p) {
        const uint ra = row0 + p, rb = row0 + 16u + p;
        uint n0 = 0u, n1 = 0u, m0 = 0u, m1 = 0u;
        if (ra < uint(O)) {
            const device uchar* r0 = bytes + size_t(ra) * row_bytes;
            n0 = read6(r0, k0); n1 = read6(r0, k1);
        }
        if (rb < uint(O)) {
            const device uchar* r1 = bytes + size_t(rb) * row_bytes;
            m0 = read6(r1, k0); m1 = read6(r1, k1);
        }
        wx |= ((n0 & 15u) << (4u * p)) | ((n1 & 15u) << (4u * p + 16u));
        wy |= ((m0 & 15u) << (4u * p)) | ((m1 & 15u) << (4u * p + 16u));
        wh |= ((n0 >> 4) << (2u * p)) | ((n1 >> 4) << (2u * p + 16u)) |
              ((m0 >> 4) << (8u + 2u * p)) | ((m1 >> 4) << (24u + 2u * p));
    }
    const size_t dst = (size_t(blk) * KS + ks) * 32u + lane;
    out_lo[dst * 2u] = wx;
    out_lo[dst * 2u + 1u] = wy;
    out_hi[dst] = wh;
    if ((ks & 3u) == 0u) {
        const uint kg = ks >> 2;
        const uint row = blk * 32u + lane;
        const size_t sd = (size_t(blk) * KG + kg) * 32u + lane;
        out_scales[sd] = row < uint(O) ? half(float(scales[size_t(row) * KG + kg])) : half(0.0h);
        out_biases[sd] = row < uint(O) ? half(float(biases[size_t(row) * KG + kg])) : half(0.0h);
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_pack_affine6_nax", {"bytes", "scales", "biases"},
                                                {"out_lo", "out_hi", "out_scales", "out_biases"}, src);
    auto sc = mx::contiguous(scales_in), bi = mx::contiguous(biases_in);
    auto r = kernel({mx::contiguous(mx::view(codes_u32, mx::uint8)), sc, bi},
                    {{NB, KS, 32, 2}, {NB, KS, 32}, {NB, KG, 32}, {NB, KG, 32}},
                    {mx::uint32, mx::uint32, mx::float16, mx::float16},
                    {KS * 32, NB, 1}, {32, 1, 1},
                    {{"O", O}, {"K", K}, {"NB", NB}, {"KS", KS}, {"KG", KG}},
                    std::nullopt, false, mx::Device(mx::Device::gpu));
    mx::eval({r[0], r[1], r[2], r[3]});
    return NaxAffine6{r[0], r[1], r[2], r[3], O, K};
}

// GPU packer for exact BF16 weights into M5 NAX lane order: w [O, K] bfloat16 -> [OB, K/16, 32, 16] bfloat16
inline NaxBf16 pack_bf16_nax(const mlx::core::array& w_bf16) {
    namespace mx = mlx::core;
    const int O = w_bf16.ndim() == 2 ? w_bf16.shape(0) : 0;
    const int K = w_bf16.ndim() == 2 ? w_bf16.shape(1) : 0;
    if (O < 1 || K < 16 || K % 16 || w_bf16.dtype() != mx::bfloat16)
        throw std::invalid_argument("pack_bf16_nax shape/dtype");
    const int NB = (O + 31) / 32, KS = K / 16;
    static const char* src = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint ks = threadgroup_position_in_grid.x;
    const uint blk = threadgroup_position_in_grid.y;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint row0 = blk * 32u + fn;
    const uint k0 = ks * 16u + fm;
    const uint k1 = k0 + 8u;
    const size_t dst = ((size_t)blk * KS + ks) * 32u + lane;
    device bfloat16_t* out = out_w + dst * 16u;
    for (uint p = 0; p < 4u; ++p) {
        const uint ra = row0 + p, rb = row0 + 16u + p;
        out[p]      = ra < uint(O) ? w[size_t(ra) * K + k0] : bfloat16_t(0.0f);
        out[p + 4]  = ra < uint(O) ? w[size_t(ra) * K + k1] : bfloat16_t(0.0f);
        out[8 + p]  = rb < uint(O) ? w[size_t(rb) * K + k0] : bfloat16_t(0.0f);
        out[12 + p] = rb < uint(O) ? w[size_t(rb) * K + k1] : bfloat16_t(0.0f);
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_pack_bf16_nax", {"w"}, {"out_w"}, src);
    auto r = kernel({mx::contiguous(w_bf16)}, {{NB, KS, 32, 16}}, {mx::bfloat16},
                    {KS * 32, NB, 1}, {32, 1, 1}, {{"O", O}, {"K", K}, {"KS", KS}},
                    std::nullopt, false, mx::Device(mx::Device::gpu))[0];
    mx::eval(r);
    return NaxBf16{r, O, K, 0};
}

// Compact unique-expert grouping for 1..16 tokens (P = n * topk <= 128) in one threadgroup:
// returns {eid [P], rn [P], base [P], rows [P * 16], restore [P]} all uint32.
inline std::array<mlx::core::array, 5> inkling2_expert_groups(const mlx::core::array& ids) {
    namespace mx = mlx::core;
    const int n = ids.shape(0), K = ids.shape(1), P = n * K;
    if (ids.ndim() != 2 || n < 1 || n > 16 || P > 128) throw std::invalid_argument("inkling2_expert_groups shape");
    static const char* src = R"METAL(
    const uint p = thread_position_in_threadgroup.x;
    threadgroup uint keys[128], s_key[128], s_tok[128], heads[128];
    if (p < uint(P)) {
        keys[p] = ids[p];
        rn[p] = 0u;
        eid[p] = 0u;
        base[p] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p < uint(P)) {
        const uint key = keys[p];
        uint rank = 0u;
        for (uint q = 0u; q < uint(P); ++q) rank += (keys[q] < key || (keys[q] == key && q < p)) ? 1u : 0u;
        s_key[rank] = key;
        s_tok[rank] = p / uint(K);
        restore[p] = rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p < uint(P)) heads[p] = (p == 0u || s_key[p] != s_key[p - 1u]) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p < uint(P) && heads[p] != 0u) {
        uint slot = 0u;
        for (uint j = 0u; j < p; ++j) slot += heads[j];
        uint cnt = 1u;
        while (p + cnt < uint(P) && s_key[p + cnt] == s_key[p]) ++cnt;
        eid[slot] = s_key[p];
        rn[slot] = cnt;
        base[slot] = p;
        for (uint j = 0u; j < cnt; ++j) rows[slot * 16u + j] = s_tok[p + j];
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_expert_groups", {"ids"},
                                                {"eid", "rn", "base", "rows", "restore"}, src);
    auto r = kernel({mx::astype(mx::reshape(ids, {P}), mx::uint32)},
                    {{P}, {P}, {P}, {P * 16}, {P}},
                    {mx::uint32, mx::uint32, mx::uint32, mx::uint32, mx::uint32},
                    {128, 1, 1}, {128, 1, 1}, {{"P", P}, {"K", K}},
                    std::nullopt, false, mx::Device(mx::Device::gpu));
    return {r[0], r[1], r[2], r[3], r[4]};
}

// Fused MoE router + unique-expert grouping for 1..16 tokens (E = 128, topk = 8, P = n * 8 <= 128) in ONE kernel:
// replaces inkling2_route + inkling2_expert_groups. Returns {routes [n, K] f32, eid [P], rn [P], base [P], rows [P*16], restore [P]}.
inline std::array<mlx::core::array, 6> inkling2_route_groups(const mlx::core::array& logits, const mlx::core::array& bias,
                                                             int k, float route_scale) {
    namespace mx = mlx::core;
    const int n = logits.shape(0), E = logits.shape(1), P = n * k;
    if (logits.ndim() != 2 || n < 1 || n > 16 || E != 128 || k != 8 || bias.size() != size_t(E))
        throw std::invalid_argument("inkling2_route_groups shape");
    static const char* src = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup uint keys[128], s_key[128], s_tok[128], heads[128];
    // 4 simdgroups route the n <= 16 rows in parallel (rows sg, sg + 4, ...)
    for (uint row = sg; row < uint(N); row += 4u) {
        float sc[4], key[4];
        for (int i = 0; i < 4; ++i) {
            const int e = int(lane) * 4 + i;
            sc[i] = 1.0f / (1.0f + exp(-float(logits[row * 128u + uint(e)])));
            key[i] = sc[i] + float(bias[e]);
        }
        float chosen[8];
        uint pick[8];
        float total = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float best = -INFINITY; uint bi = 0xffffffffu; float bs = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint e = lane * 4u + uint(i);
                if (key[i] > best || (key[i] == best && e < bi)) { best = key[i]; bi = e; bs = sc[i]; }
            }
            for (ushort o = 16; o > 0; o >>= 1) {
                const float ob = simd_shuffle_xor(best, o);
                const uint oi = simd_shuffle_xor(bi, o);
                const float os = simd_shuffle_xor(bs, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; bs = os; }
            }
            pick[r] = bi; chosen[r] = bs; total += bs;
            if ((bi >> 2) == lane) key[bi & 3u] = -INFINITY;
        }
        if (lane == 0u) {
            for (int r = 0; r < 8; ++r) {
                keys[row * 8u + uint(r)] = pick[r];
                routes[row * 8u + uint(r)] = chosen[r] / (total + 1e-20f) * float(rscale[0]);
            }
        }
    }
    if (tid < uint(P)) { rn[tid] = 0u; eid[tid] = 0u; base[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(P)) {
        const uint key = keys[tid];
        uint rank = 0u;
        for (uint q = 0u; q < uint(P); ++q) rank += (keys[q] < key || (keys[q] == key && q < tid)) ? 1u : 0u;
        s_key[rank] = key;
        s_tok[rank] = tid >> 3;
        restore[tid] = rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(P)) heads[tid] = (tid == 0u || s_key[tid] != s_key[tid - 1u]) ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(P) && heads[tid] != 0u) {
        uint slot = 0u;
        for (uint j = 0u; j < tid; ++j) slot += heads[j];
        uint cnt = 1u;
        while (tid + cnt < uint(P) && s_key[tid + cnt] == s_key[tid]) ++cnt;
        eid[slot] = s_key[tid];
        rn[slot] = cnt;
        base[slot] = tid;
        for (uint j = 0u; j < cnt; ++j) rows[slot * 16u + j] = s_tok[tid + j];
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_route_groups", {"logits", "bias", "rscale"},
                                                {"routes", "eid", "rn", "base", "rows", "restore"}, src);
    auto r = kernel({mx::contiguous(mx::astype(logits, mx::float32)), mx::astype(bias, mx::float32), mx::array(&route_scale, {1}, mx::float32)},
                    {{n, k}, {P}, {P}, {P}, {P * 16}, {P}},
                    {mx::float32, mx::uint32, mx::uint32, mx::uint32, mx::uint32, mx::uint32},
                    {128, 1, 1}, {128, 1, 1}, {{"N", n}, {"P", P}},
                    std::nullopt, false, mx::Device(mx::Device::gpu));
    return {r[0], r[1], r[2], r[3], r[4], r[5]};
}

// NAX NVFP4 routed experts (1..16 rows, packed [P, ...] intermediates):
// - swiglu = true: reads x [n, K] (bfloat16) via rows[slot*16 + r], writes half [P, O/2] (BF16-rounded SwiGLU)
// - swiglu = false: reads x [P, K] (float16) contiguously from base[slot] + r (or via rows if xrow_gather), writes bfloat16 [P, O]
inline mlx::core::array inkling2_nax_experts_nvfp4(const mlx::core::array& x, const NaxNvfp4Experts& w,
                                                   const mlx::core::array& eid, const mlx::core::array& rn,
                                                   const mlx::core::array& base, const mlx::core::array& rows,
                                                   int P, bool swiglu, float gate_cap = 0.f, float up_cap = 0.f,
                                                   bool gather = true) {
    namespace mx = mlx::core;
    const int O = w.O, K = w.K;
    const bool x_bf16 = x.dtype() == mx::bfloat16;
    if (P < 1 || P > 128 || x.ndim() != 2 || x.shape(1) != K || (!x_bf16 && x.dtype() != mx::float16))
        throw std::invalid_argument("inkling2_nax_experts_nvfp4 shape");
    static const char* src = R"METAL(
    const uint slot = threadgroup_position_in_grid.y;
    const uint nr = rn[slot];
    if (nr == 0u) return;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * SG + sg;
    if (blk * 32u >= uint(O)) return;
    const uint e = eid[slot];
    const uint b = base[slot];
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const size_t eb = size_t(e) * (O / 32) + blk;
    const device uint2* wp = (const device uint2*)codes + eb * (K / 16) * 32 + lane;
    const device uchar* sp = scales + eb * (K / 16) * 32;
    const bool has0 = uint(fm) < nr, has1 = !MAX8 && (uint(fm) + 8u < nr);
    const uint r0 = has0 ? (GATHER ? rows[slot * 16u + uint(fm)] : b + uint(fm)) : 0u;
    const uint r1 = has1 ? (GATHER ? rows[slot * 16u + uint(fm) + 8u] : b + uint(fm) + 8u) : 0u;
    const device XT* x0 = x + size_t(r0) * K + fn;
    const device XT* x1 = x + size_t(r1) * K + fn;
    if (MAX8) { for (short i = 0; i < 4; ++i) ca[4 + i] = 0.0h; }
    for (int ks = 0; ks < K / 16; ++ks) {
        const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
        for (short i = 0; i < 4; ++i) ca[i] = a0[i];
        if (!MAX8) {
            const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
            for (short i = 0; i < 4; ++i) ca[4 + i] = a1[i];
        }
        const uint2 w = wp[ks * 32];
        const uchar4 s0 = *(const device uchar4*)(sp + ks * 32 + fn);
        const uchar4 s1 = *(const device uchar4*)(sp + ks * 32 + 16 + fn);
        for (short p = 0; p < 4; ++p) {
            const half c0 = E4M3H[s0[p]], c1 = E4M3H[s1[p]];
            cb[p]      = E2M1H[(w.x >> (4 * p)) & 15u] * c0;
            cb[p + 4]  = E2M1H[(w.x >> (4 * p + 16)) & 15u] * c0;
            cb[8 + p]  = E2M1H[(w.y >> (4 * p)) & 15u] * c1;
            cb[12 + p] = E2M1H[(w.y >> (4 * p + 16)) & 15u] * c1;
        }
        op.run(ca, cb, cc);
    }
    const float g = global[e];
    const uint col0 = blk * 32u + uint(fn);
    if (SWIGLU) {
        const float gc = caps[0], uc = caps[1];
        for (short i = 0; i < 16; i += 2) {
            if (MAX8 && ((i & 4) != 0)) continue;
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            if (r < nr) {
                const float gv = float(bfloat16_t(float(cc[i]) * g));
                const float uv = float(bfloat16_t(float(cc[i + 1]) * g));
                const float sig = 1.0f / (1.0f + metal::precise::exp(-gv));
                const float a = metal::precise::tanh(gv / gc) * gc * sig * (metal::precise::tanh(uv / uc) * uc);
                y[size_t(b + r) * (O / 2) + (col0 + uint((i >> 3) * 16 + (i & 3))) / 2u] = YT(float(bfloat16_t(a)));
            }
        }
    } else {
        for (short i = 0; i < 16; ++i) {
            if (MAX8 && ((i & 4) != 0)) continue;
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            if (r < nr) y[size_t(b + r) * O + col0 + uint((i >> 3) * 16 + (i & 3))] = YT(float(cc[i]) * g);
        }
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_nvfp4",
                                                {"x", "codes", "scales", "global", "eid", "rn", "base", "rows", "caps"},
                                                {"y"}, src, nax_detail::header());
    constexpr int SG = 4;
    const int groups = (O / 32 + SG - 1) / SG;
    const float cap[2] = {swiglu ? gate_cap : 1.f, swiglu ? up_cap : 1.f};
    const auto out_dtype = swiglu ? mx::float16 : mx::bfloat16;
    return kernel({x, w.codes, w.scales, w.global, eid, rn, base, rows, mx::array(cap, {2}, mx::float32)},
                  {{P, swiglu ? O / 2 : O}}, {out_dtype},
                  {groups * 32 * SG, P, 1}, {32 * SG, 1, 1},
                  {{"XT", x.dtype()}, {"YT", out_dtype}, {"O", O}, {"K", K}, {"SG", SG},
                   {"SWIGLU", int(swiglu)}, {"GATHER", int(gather)}, {"MAX8", int(P <= 64)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// NAX MXFP8 routed experts (layers 20-23, 1..16 rows, packed [P, ...] intermediates)
inline mlx::core::array inkling2_nax_experts_mxfp8(const mlx::core::array& x, const NaxMxfp8Experts& w,
                                                   const mlx::core::array& eid, const mlx::core::array& rn,
                                                   const mlx::core::array& base, const mlx::core::array& rows,
                                                   int P, bool swiglu, float gate_cap = 0.f, float up_cap = 0.f,
                                                   bool gather = true) {
    namespace mx = mlx::core;
    const int O = w.O, K = w.K;
    const bool x_bf16 = x.dtype() == mx::bfloat16;
    if (P < 1 || P > 128 || x.ndim() != 2 || x.shape(1) != K || (!x_bf16 && x.dtype() != mx::float16))
        throw std::invalid_argument("inkling2_nax_experts_mxfp8 shape");
    static const char* src = R"METAL(
    const uint slot = threadgroup_position_in_grid.y;
    const uint nr = rn[slot];
    if (nr == 0u) return;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * SG + sg;
    if (blk * 32u >= uint(O)) return;
    const uint e = eid[slot];
    const uint b = base[slot];
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const size_t eb = size_t(e) * (O / 32) + blk;
    const device uint4* wp = (const device uint4*)codes + eb * (K / 16) * 32 + lane;
    const device uchar* sp = scales + eb * (K / 32) * 32;
    const bool has0 = uint(fm) < nr, has1 = uint(fm) + 8u < nr;
    const uint r0 = has0 ? (GATHER ? rows[slot * 16u + uint(fm)] : b + uint(fm)) : 0u;
    const uint r1 = has1 ? (GATHER ? rows[slot * 16u + uint(fm) + 8u] : b + uint(fm) + 8u) : 0u;
    const device XT* x0 = x + size_t(r0) * K + fn;
    const device XT* x1 = x + size_t(r1) * K + fn;
    for (int kg = 0; kg < K / 32; ++kg) {
        const uchar4 s0b = *(const device uchar4*)(sp + kg * 32 + fn);
        const uchar4 s1b = *(const device uchar4*)(sp + kg * 32 + 16 + fn);
        float s0[4], s1[4];
        for (short p = 0; p < 4; ++p) {
            s0[p] = as_type<float>(uint(s0b[p]) << 23);
            s1[p] = as_type<float>(uint(s1b[p]) << 23);
        }
        for (int sub = 0; sub < 2; ++sub) {
            const int ks = kg * 2 + sub;
            const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
            const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            const uint4 w = wp[ks * 32];
            for (short p = 0; p < 4; ++p) {
                const float c0 = s0[p], c1 = s1[p];
                cb[p]      = half(float(E4M3H[(w.x >> (8 * p)) & 255u]) * c0);
                cb[p + 4]  = half(float(E4M3H[(w.y >> (8 * p)) & 255u]) * c0);
                cb[8 + p]  = half(float(E4M3H[(w.z >> (8 * p)) & 255u]) * c1);
                cb[12 + p] = half(float(E4M3H[(w.w >> (8 * p)) & 255u]) * c1);
            }
            op.run(ca, cb, cc);
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    if (SWIGLU) {
        const float gc = caps[0], uc = caps[1];
        for (short i = 0; i < 16; i += 2) {
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            if (r < nr) {
                const float gv = float(bfloat16_t(float(cc[i])));
                const float uv = float(bfloat16_t(float(cc[i + 1])));
                const float sig = 1.0f / (1.0f + metal::precise::exp(-gv));
                const float a = metal::precise::tanh(gv / gc) * gc * sig * (metal::precise::tanh(uv / uc) * uc);
                y[size_t(b + r) * (O / 2) + (col0 + uint((i >> 3) * 16 + (i & 3))) / 2u] = YT(float(bfloat16_t(a)));
            }
        }
    } else {
        for (short i = 0; i < 16; ++i) {
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            if (r < nr) y[size_t(b + r) * O + col0 + uint((i >> 3) * 16 + (i & 3))] = YT(float(cc[i]));
        }
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_mxfp8",
                                                {"x", "codes", "scales", "eid", "rn", "base", "rows", "caps"},
                                                {"y"}, src, nax_detail::header());
    constexpr int SG = 4;
    const int groups = (O / 32 + SG - 1) / SG;
    const float cap[2] = {swiglu ? gate_cap : 1.f, swiglu ? up_cap : 1.f};
    const auto out_dtype = swiglu ? mx::float16 : mx::bfloat16;
    return kernel({x, w.codes, w.scales, eid, rn, base, rows, mx::array(cap, {2}, mx::float32)},
                  {{P, swiglu ? O / 2 : O}}, {out_dtype},
                  {groups * 32 * SG, P, 1}, {32 * SG, 1, 1},
                  {{"XT", x.dtype()}, {"YT", out_dtype}, {"O", O}, {"K", K}, {"SG", SG},
                   {"SWIGLU", int(swiglu)}, {"GATHER", int(gather)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

inline std::pair<int, int> pick_dense_nax_grid(int O, int K) {
    const int NB = (O + 31) / 32;
    const int groups_k = K / 64;
    if (NB <= 96) {
        for (int sp : {4, 3, 2, 1}) {
            if (groups_k % sp == 0 && (K / sp) % 64 == 0) return {sp, sp};
        }
    }
    if (NB <= 256 && (groups_k % 2 == 0) && ((K / 2) % 64 == 0)) return {2, 2};
    return {4, 1};
}

// NAX 4-bit group-64 affine dense matmul for 1..16 rows (bfloat16 or float16 input, bfloat16 output)
inline mlx::core::array inkling2_nax_affine4(const mlx::core::array& x, const NaxAffine4& w) {
    namespace mx = mlx::core;
    const int n = x.ndim() == 2 ? x.shape(0) : 0;
    if (n < 1 || n > 16 || x.shape(1) != w.K) throw std::invalid_argument("inkling2_nax_affine4 shape");
    auto xin = (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) ? x : mx::astype(x, mx::bfloat16);
    const int NB = (w.O + 31) / 32;
    const auto [sg, split] = pick_dense_nax_grid(w.O, w.K);
    const int bpt = sg / split;
    const int groups = (NB + bpt - 1) / bpt;
    static const char* src = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SG / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT, sp_id = sg % SPLIT;
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    if (blk * 32u >= uint(O)) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const device uint2* wp = (const device uint2*)codes + ((size_t)blk * (K / 16) + sp_id * (KS / 16)) * 32 + lane;
    const device half* sp = scales + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const device half* bp = biases + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const bool has0 = fm < MR, has1 = fm + 8 < MR;
    const device XT* x0 = x + (size_t)(has0 ? fm : 0) * K + fn + sp_id * KS;
    const device XT* x1 = x + (size_t)(has1 ? fm + 8 : 0) * K + fn + sp_id * KS;
    for (int g = 0; g < KS / 64; ++g) {
        const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
        const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
        const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
        const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
        for (short t = 0; t < 4; ++t) {
            const int ks = g * 4 + t;
            const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
            const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            const uint2 w = wp[ks * 32];
            for (short p = 0; p < 4; ++p) {
                const uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                const half2 q0 = as_type<half2>(l0 | 0x64006400u) - half2(1024.0h);
                const half2 q1 = as_type<half2>(l1 | 0x64006400u) - half2(1024.0h);
                const half2 v0 = fma(q0, half2(s0[p]), half2(b0[p]));
                const half2 v1 = fma(q1, half2(s1[p]), half2(b1[p]));
                cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
            }
            op.run(ca, cb, cc);
        }
    }
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 16 : 1];
    if (SPLIT > 1) {
        threadgroup float* mine = part + ((local * SPLIT + sp_id) * 32 + lane) * 16;
        for (short i = 0; i < 16; ++i) mine[i] = cc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp_id != 0u) return;
        for (uint p = 1; p < SPLIT; ++p) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 16;
            for (short i = 0; i < 16; ++i) cc[i] += other[i];
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    for (short i = 0; i < 16; ++i) {
        const int r = int(fm + ((i & 7) >> 2) * 8);
        const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
        if (r < MR && col < uint(O)) y[size_t(r) * O + col] = bfloat16_t(float(cc[i]));
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_affine4",
                                                {"x", "codes", "scales", "biases"}, {"y"}, src, nax_detail::header());
    return kernel({xin, w.codes, w.scales, w.biases}, {{n, w.O}}, {mx::bfloat16},
                  {groups * 32 * sg, 1, 1}, {32 * sg, 1, 1},
                  {{"XT", xin.dtype()}, {"O", w.O}, {"K", w.K}, {"MR", n}, {"SG", sg}, {"SPLIT", split}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// NAX 8-bit group-64 affine dense matmul for 1..16 rows (bfloat16 or float16 input, bfloat16 output)
inline mlx::core::array inkling2_nax_affine8(const mlx::core::array& x, const NaxAffine8& w) {
    namespace mx = mlx::core;
    const int n = x.ndim() == 2 ? x.shape(0) : 0;
    if (n < 1 || n > 16 || x.shape(1) != w.K) throw std::invalid_argument("inkling2_nax_affine8 shape");
    auto xin = (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) ? x : mx::astype(x, mx::bfloat16);
    const int NB = (w.O + 31) / 32;
    const auto [sg, split] = pick_dense_nax_grid(w.O, w.K);
    const int bpt = sg / split;
    const int groups = (NB + bpt - 1) / bpt;
    static const char* src = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SG / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT, sp_id = sg % SPLIT;
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    if (blk * 32u >= uint(O)) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const device uint4* wp = (const device uint4*)codes + ((size_t)blk * (K / 16) + sp_id * (KS / 16)) * 32 + lane;
    const device half* sp = scales + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const device half* bp = biases + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const bool has0 = fm < MR, has1 = fm + 8 < MR;
    const device XT* x0 = x + (size_t)(has0 ? fm : 0) * K + fn + sp_id * KS;
    const device XT* x1 = x + (size_t)(has1 ? fm + 8 : 0) * K + fn + sp_id * KS;
    for (int g = 0; g < KS / 64; ++g) {
        const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
        const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
        const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
        const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
        for (short t = 0; t < 4; ++t) {
            const int ks = g * 4 + t;
            const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
            const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            const uint4 w = wp[ks * 32];
            for (short p = 0; p < 4; ++p) {
                const half sa = s0[p], sb = s1[p], ba = b0[p], bb = b1[p];
                cb[p]      = fma(half((w.x >> (8 * p)) & 255u), sa, ba);
                cb[p + 4]  = fma(half((w.y >> (8 * p)) & 255u), sa, ba);
                cb[8 + p]  = fma(half((w.z >> (8 * p)) & 255u), sb, bb);
                cb[12 + p] = fma(half((w.w >> (8 * p)) & 255u), sb, bb);
            }
            op.run(ca, cb, cc);
        }
    }
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 16 : 1];
    if (SPLIT > 1) {
        threadgroup float* mine = part + ((local * SPLIT + sp_id) * 32 + lane) * 16;
        for (short i = 0; i < 16; ++i) mine[i] = cc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp_id != 0u) return;
        for (uint p = 1; p < SPLIT; ++p) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 16;
            for (short i = 0; i < 16; ++i) cc[i] += other[i];
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    for (short i = 0; i < 16; ++i) {
        const int r = int(fm + ((i & 7) >> 2) * 8);
        const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
        if (r < MR && col < uint(O)) y[size_t(r) * O + col] = bfloat16_t(float(cc[i]));
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_affine8",
                                                {"x", "codes", "scales", "biases"}, {"y"}, src, nax_detail::header());
    return kernel({xin, w.codes, w.scales, w.biases}, {{n, w.O}}, {mx::bfloat16},
                  {groups * 32 * sg, 1, 1}, {32 * sg, 1, 1},
                  {{"XT", xin.dtype()}, {"O", w.O}, {"K", w.K}, {"MR", n}, {"SG", sg}, {"SPLIT", split}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused attn_gate + NAX 8-bit wo_ud projection: reads att [1, H, n, 128] and gate [n, H*128] directly (-48 launches/step).
inline mlx::core::array inkling2_nax_affine8_gated(const mlx::core::array& att, const mlx::core::array& gate, const NaxAffine8& w) {
    namespace mx = mlx::core;
    const int H = att.shape(1), n = att.shape(2), HD = att.shape(3);
    if (att.ndim() != 4 || att.shape(0) != 1 || HD != 128 || H * HD != w.K || n < 1 || n > 16 || gate.shape() != mx::Shape{n, w.K})
        throw std::invalid_argument("inkling2_nax_affine8_gated shape");
    const int NB = (w.O + 31) / 32;
    const auto [sg, split] = pick_dense_nax_grid(w.O, w.K);
    const int bpt = sg / split;
    const int groups = (NB + bpt - 1) / bpt;
    static const char* src = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SG / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT, sp_id = sg % SPLIT;
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    if (blk * 32u >= uint(O)) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const device uint4* wp = (const device uint4*)codes + ((size_t)blk * (K / 16) + sp_id * (KS / 16)) * 32 + lane;
    const device half* sp = scales + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const device half* bp = biases + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const bool has0 = fm < MR, has1 = fm + 8 < MR;
    const uint k_off = sp_id * KS;
    const device bfloat16_t* g0_base = gate + (size_t)(has0 ? fm : 0) * K + k_off + fn;
    const device bfloat16_t* g1_base = gate + (size_t)(has1 ? fm + 8 : 0) * K + k_off + fn;
    for (int g = 0; g < KS / 64; ++g) {
        const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
        const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
        const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
        const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
        for (short t = 0; t < 4; ++t) {
            const int ks = g * 4 + t;
            const uint col = k_off + uint(ks) * 16u + uint(fn);
            const uint h = col >> 7, d = col & 127u;
            if (has0) {
                const device bfloat16_t* ap = att + (size_t(h) * MR + fm) * 128u + d;
                const device bfloat16_t* gp = g0_base + ks * 16;
                for (short i = 0; i < 4; ++i)
                    ca[i] = half(bfloat16_t(float(ap[i]) / (1.0f + metal::precise::exp(-float(gp[i])))));
            } else {
                for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
            }
            if (has1) {
                const device bfloat16_t* ap = att + (size_t(h) * MR + (fm + 8)) * 128u + d;
                const device bfloat16_t* gp = g1_base + ks * 16;
                for (short i = 0; i < 4; ++i)
                    ca[4 + i] = half(bfloat16_t(float(ap[i]) / (1.0f + metal::precise::exp(-float(gp[i])))));
            } else {
                for (short i = 0; i < 4; ++i) ca[4 + i] = 0.0h;
            }
            const uint4 w = wp[ks * 32];
            for (short p = 0; p < 4; ++p) {
                const half sa = s0[p], sb = s1[p], ba = b0[p], bb = b1[p];
                cb[p]      = fma(half((w.x >> (8 * p)) & 255u), sa, ba);
                cb[p + 4]  = fma(half((w.y >> (8 * p)) & 255u), sa, ba);
                cb[8 + p]  = fma(half((w.z >> (8 * p)) & 255u), sb, bb);
                cb[12 + p] = fma(half((w.w >> (8 * p)) & 255u), sb, bb);
            }
            op.run(ca, cb, cc);
        }
    }
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 16 : 1];
    if (SPLIT > 1) {
        threadgroup float* mine = part + ((local * SPLIT + sp_id) * 32 + lane) * 16;
        for (short i = 0; i < 16; ++i) mine[i] = cc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp_id != 0u) return;
        for (uint p = 1; p < SPLIT; ++p) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 16;
            for (short i = 0; i < 16; ++i) cc[i] += other[i];
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    for (short i = 0; i < 16; ++i) {
        const int r = int(fm + ((i & 7) >> 2) * 8);
        const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
        if (r < MR && col < uint(O)) y[size_t(r) * O + col] = bfloat16_t(float(cc[i]));
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_affine8_gated",
                                                {"att", "gate", "codes", "scales", "biases"}, {"y"}, src, nax_detail::header());
    return kernel({mx::astype(att, mx::bfloat16), mx::astype(gate, mx::bfloat16), w.codes, w.scales, w.biases},
                  {{n, w.O}}, {mx::bfloat16},
                  {groups * 32 * sg, 1, 1}, {32 * sg, 1, 1},
                  {{"O", w.O}, {"K", w.K}, {"MR", n}, {"SG", sg}, {"SPLIT", split}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// NAX 6-bit group-64 affine dense matmul for 1..16 rows (-25% DRAM vs 8-bit, 4x finer than 4-bit).
inline mlx::core::array inkling2_nax_affine6(const mlx::core::array& x, const NaxAffine6& w) {
    namespace mx = mlx::core;
    const int n = x.ndim() == 2 ? x.shape(0) : 0;
    if (n < 1 || n > 16 || x.shape(1) != w.K) throw std::invalid_argument("inkling2_nax_affine6 shape");
    auto xin = (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) ? x : mx::astype(x, mx::bfloat16);
    const int NB = (w.O + 31) / 32;
    const auto [sg, split] = pick_dense_nax_grid(w.O, w.K);
    const int bpt = sg / split;
    const int groups = (NB + bpt - 1) / bpt;
    static const char* src = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SG / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT, sp_id = sg % SPLIT;
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    if (blk * 32u >= uint(O)) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const device uint2* wp = (const device uint2*)lo + ((size_t)blk * (K / 16) + sp_id * (KS / 16)) * 32 + lane;
    const device uint* hp = hi + ((size_t)blk * (K / 16) + sp_id * (KS / 16)) * 32 + lane;
    const device half* sp = scales + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const device half* bp = biases + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const bool has0 = fm < MR, has1 = fm + 8 < MR;
    const device XT* x0 = x + (size_t)(has0 ? fm : 0) * K + fn + sp_id * KS;
    const device XT* x1 = x + (size_t)(has1 ? fm + 8 : 0) * K + fn + sp_id * KS;
    for (int g = 0; g < KS / 64; ++g) {
        const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
        const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
        const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
        const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
        for (short t = 0; t < 4; ++t) {
            const int ks = g * 4 + t;
            const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
            const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
            for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
            const uint2 w = wp[ks * 32];
            const uint h = hp[ks * 32];
            for (short p = 0; p < 4; ++p) {
                uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                l0 |= ((h >> (2 * p)) & 0x00030003u) << 4;
                l1 |= ((h >> (8 + 2 * p)) & 0x00030003u) << 4;
                const half2 q0 = as_type<half2>(l0 | 0x64006400u) - half2(1024.0h);
                const half2 q1 = as_type<half2>(l1 | 0x64006400u) - half2(1024.0h);
                const half2 v0 = fma(q0, half2(s0[p]), half2(b0[p]));
                const half2 v1 = fma(q1, half2(s1[p]), half2(b1[p]));
                cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
            }
            op.run(ca, cb, cc);
        }
    }
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 16 : 1];
    if (SPLIT > 1) {
        threadgroup float* mine = part + ((local * SPLIT + sp_id) * 32 + lane) * 16;
        for (short i = 0; i < 16; ++i) mine[i] = cc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp_id != 0u) return;
        for (uint p = 1; p < SPLIT; ++p) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 16;
            for (short i = 0; i < 16; ++i) cc[i] += other[i];
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    for (short i = 0; i < 16; ++i) {
        const int r = int(fm + ((i & 7) >> 2) * 8);
        const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
        if (r < MR && col < uint(O)) y[size_t(r) * O + col] = bfloat16_t(float(cc[i]));
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_affine6",
                                                {"x", "lo", "hi", "scales", "biases"}, {"y"}, src, nax_detail::header());
    return kernel({xin, w.lo, w.hi, w.scales, w.biases}, {{n, w.O}}, {mx::bfloat16},
                  {groups * 32 * sg, 1, 1}, {32 * sg, 1, 1},
                  {{"XT", xin.dtype()}, {"O", w.O}, {"K", w.K}, {"MR", n}, {"SG", sg}, {"SPLIT", split}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused attn_gate + NAX 6-bit wo_ud projection (-48 launches/step + -25% wo_ud DRAM).
inline mlx::core::array inkling2_nax_affine6_gated(const mlx::core::array& att, const mlx::core::array& gate, const NaxAffine6& w) {
    namespace mx = mlx::core;
    const int H = att.shape(1), n = att.shape(2), HD = att.shape(3);
    if (att.ndim() != 4 || att.shape(0) != 1 || HD != 128 || H * HD != w.K || n < 1 || n > 16 || gate.shape() != mx::Shape{n, w.K})
        throw std::invalid_argument("inkling2_nax_affine6_gated shape");
    const int NB = (w.O + 31) / 32;
    const auto [sg, split] = pick_dense_nax_grid(w.O, w.K);
    const int bpt = sg / split;
    const int groups = (NB + bpt - 1) / bpt;
    static const char* src = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SG / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT, sp_id = sg % SPLIT;
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    if (blk * 32u >= uint(O)) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const device uint2* wp = (const device uint2*)lo + ((size_t)blk * (K / 16) + sp_id * (KS / 16)) * 32 + lane;
    const device uint* hp = hi + ((size_t)blk * (K / 16) + sp_id * (KS / 16)) * 32 + lane;
    const device half* sp = scales + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const device half* bp = biases + ((size_t)blk * (K / 64) + sp_id * (KS / 64)) * 32;
    const bool has0 = fm < MR, has1 = fm + 8 < MR;
    const uint k_off = sp_id * KS;
    const device bfloat16_t* g0_base = gate + (size_t)(has0 ? fm : 0) * K + k_off + fn;
    const device bfloat16_t* g1_base = gate + (size_t)(has1 ? fm + 8 : 0) * K + k_off + fn;
    for (int g = 0; g < KS / 64; ++g) {
        const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
        const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
        const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
        const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
        for (short t = 0; t < 4; ++t) {
            const int ks = g * 4 + t;
            const uint col = k_off + uint(ks) * 16u + uint(fn);
            const uint h_idx = col >> 7, d = col & 127u;
            if (has0) {
                const device bfloat16_t* ap = att + (size_t(h_idx) * MR + fm) * 128u + d;
                const device bfloat16_t* gp = g0_base + ks * 16;
                for (short i = 0; i < 4; ++i)
                    ca[i] = half(bfloat16_t(float(ap[i]) / (1.0f + metal::precise::exp(-float(gp[i])))));
            } else {
                for (short i = 0; i < 4; ++i) ca[i] = 0.0h;
            }
            if (has1) {
                const device bfloat16_t* ap = att + (size_t(h_idx) * MR + (fm + 8)) * 128u + d;
                const device bfloat16_t* gp = g1_base + ks * 16;
                for (short i = 0; i < 4; ++i)
                    ca[4 + i] = half(bfloat16_t(float(ap[i]) / (1.0f + metal::precise::exp(-float(gp[i])))));
            } else {
                for (short i = 0; i < 4; ++i) ca[4 + i] = 0.0h;
            }
            const uint2 w = wp[ks * 32];
            const uint h = hp[ks * 32];
            for (short p = 0; p < 4; ++p) {
                uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                l0 |= ((h >> (2 * p)) & 0x00030003u) << 4;
                l1 |= ((h >> (8 + 2 * p)) & 0x00030003u) << 4;
                const half2 q0 = as_type<half2>(l0 | 0x64006400u) - half2(1024.0h);
                const half2 q1 = as_type<half2>(l1 | 0x64006400u) - half2(1024.0h);
                const half2 v0 = fma(q0, half2(s0[p]), half2(b0[p]));
                const half2 v1 = fma(q1, half2(s1[p]), half2(b1[p]));
                cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
            }
            op.run(ca, cb, cc);
        }
    }
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 16 : 1];
    if (SPLIT > 1) {
        threadgroup float* mine = part + ((local * SPLIT + sp_id) * 32 + lane) * 16;
        for (short i = 0; i < 16; ++i) mine[i] = cc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp_id != 0u) return;
        for (uint p = 1; p < SPLIT; ++p) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 16;
            for (short i = 0; i < 16; ++i) cc[i] += other[i];
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    for (short i = 0; i < 16; ++i) {
        const int r = int(fm + ((i & 7) >> 2) * 8);
        const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
        if (r < MR && col < uint(O)) y[size_t(r) * O + col] = bfloat16_t(float(cc[i]));
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_affine6_gated",
                                                {"att", "gate", "lo", "hi", "scales", "biases"}, {"y"}, src, nax_detail::header());
    return kernel({mx::astype(att, mx::bfloat16), mx::astype(gate, mx::bfloat16), w.lo, w.hi, w.scales, w.biases},
                  {{n, w.O}}, {mx::bfloat16},
                  {groups * 32 * sg, 1, 1}, {32 * sg, 1, 1},
                  {{"O", w.O}, {"K", w.K}, {"MR", n}, {"SG", sg}, {"SPLIT", split}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused NAX 4-bit LM head + argmax over [0, V) for 1..16 rows: avoids writing/reading the [n, V] logits buffer.
inline mlx::core::array inkling2_nax_affine4_argmax(const mlx::core::array& x, const NaxAffine4& w, int V) {
    namespace mx = mlx::core;
    const int n = x.ndim() == 2 ? x.shape(0) : 0;
    if (n < 1 || n > 16 || x.shape(1) != w.K || V < 1 || V > w.O) throw std::invalid_argument("inkling2_nax_affine4_argmax shape");
    auto xin = (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) ? x : mx::astype(x, mx::bfloat16);
    constexpr int SG = 4;
    const int NB = (V + 31) / 32;
    const int groups = (NB + SG - 1) / SG;
    static const char* p1 = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const uint blk = tg * 4u + sg;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    threadgroup float bval[16][4];
    threadgroup uint bid[16][4];
    if (blk * 32u < uint(V)) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                                 metal::remove_addrspace_t<decltype(cb)>, float>();
        for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
        const device uint2* wp = (const device uint2*)codes + (size_t)blk * (K / 16) * 32 + lane;
        const device half* sp = scales + (size_t)blk * (K / 64) * 32;
        const device half* bp = biases + (size_t)blk * (K / 64) * 32;
        const bool has0 = fm < MR, has1 = fm + 8 < MR;
        const device XT* x0 = x + (size_t)(has0 ? fm : 0) * K + fn;
        const device XT* x1 = x + (size_t)(has1 ? fm + 8 : 0) * K + fn;
        for (int g = 0; g < K / 64; ++g) {
            const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
            const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
            const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
            const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
            for (short t = 0; t < 4; ++t) {
                const int ks = g * 4 + t;
                const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
                const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
                for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                const uint2 w = wp[ks * 32];
                for (short p = 0; p < 4; ++p) {
                    const uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                    const half2 q0 = as_type<half2>(l0 | 0x64006400u) - half2(1024.0h);
                    const half2 q1 = as_type<half2>(l1 | 0x64006400u) - half2(1024.0h);
                    const half2 v0 = fma(q0, half2(s0[p]), half2(b0[p]));
                    const half2 v1 = fma(q1, half2(s1[p]), half2(b1[p]));
                    cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
                }
                op.run(ca, cb, cc);
            }
        }
        // Reduce across the 4 lanes that share each row fm (lanes differing in bits 0 and 3 -> xor 1, xor 8)
        const uint col0 = blk * 32u + uint(fn);
        float bv[2] = {-INFINITY, -INFINITY};
        uint bi[2] = {0xffffffffu, 0xffffffffu};
        for (short i = 0; i < 16; ++i) {
            const int half_r = (i & 7) >> 2;
            const int r = int(fm) + half_r * 8;
            const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
            if (r < MR && col < uint(V)) {
                const float v = float(bfloat16_t(float(cc[i])));
                if (v > bv[half_r] || (v == bv[half_r] && col < bi[half_r])) { bv[half_r] = v; bi[half_r] = col; }
            }
        }
        for (int hr = 0; hr < 2; ++hr) {
            float v = bv[hr]; uint c = bi[hr];
            for (ushort mask : {ushort(1), ushort(8)}) {
                const float ov = simd_shuffle_xor(v, mask);
                const uint oc = simd_shuffle_xor(c, mask);
                if (ov > v || (ov == v && oc < c)) { v = ov; c = oc; }
            }
            if ((lane & 9u) == 0u && int(fm) + hr * 8 < MR) {
                bval[fm + hr * 8][sg] = v;
                bid[fm + hr * 8][sg] = c;
            }
        }
    } else if ((lane & 9u) == 0u) {
        if (fm < MR) { bval[fm][sg] = -INFINITY; bid[fm][sg] = 0xffffffffu; }
        if (fm + 8 < MR) { bval[fm + 8][sg] = -INFINITY; bid[fm + 8][sg] = 0xffffffffu; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < uint(MR)) {
        float bv = bval[lane][0]; uint bi = bid[lane][0];
        for (uint s = 1u; s < 4u; ++s) {
            if (bval[lane][s] > bv || (bval[lane][s] == bv && bid[lane][s] < bi)) { bv = bval[lane][s]; bi = bid[lane][s]; }
        }
        pval[size_t(lane) * GROUPS + tg] = bv;
        pid[size_t(lane) * GROUPS + tg] = bi;
    }
)METAL";
    static const char* p2 = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    float bv = -INFINITY; uint bi = 0xffffffffu;
    for (uint i = tid; i < uint(GROUPS); i += 256u) {
        const float v = pval[size_t(r) * GROUPS + i];
        const uint id = pid[size_t(r) * GROUPS + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const uint oc = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oc < bi)) { bv = ov; bi = oc; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bv = sv[0]; bi = si[0];
        for (uint s = 1u; s < 8u; ++s) if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        out[r] = bi;
    }
)METAL";
    static auto k1 = mx::fast::metal_kernel("tqllm_inkling2_nax_affine4_am1", {"x", "codes", "scales", "biases"},
                                            {"pval", "pid"}, p1, nax_detail::header());
    static auto k2 = mx::fast::metal_kernel("tqllm_inkling2_nax_affine4_am2", {"pval", "pid"}, {"out"}, p2);
    auto part = k1({xin, w.codes, w.scales, w.biases}, {{n, groups}, {n, groups}}, {mx::float32, mx::uint32},
                   {groups * 128, 1, 1}, {128, 1, 1},
                   {{"XT", xin.dtype()}, {"K", w.K}, {"V", V}, {"MR", n}, {"GROUPS", groups}},
                   std::nullopt, false, mx::Device(mx::Device::gpu));
    return k2({part[0], part[1]}, {{n}}, {mx::uint32}, {256, n, 1}, {256, 1, 1},
              {{"GROUPS", groups}}, std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Native BF16 NAX dense matmul for 1..16 rows (row-invariant: bit-identical across 1..16 rows, 248-279 GB/s on M5).
inline mlx::core::array inkling2_nax_bf16(const mlx::core::array& x, const NaxBf16& w) {
    namespace mx = mlx::core;
    const int n = x.ndim() == 2 ? x.shape(0) : 0;
    if (n < 1 || n > 16 || x.shape(1) != w.K) throw std::invalid_argument("inkling2_nax_bf16 shape");
    auto xin = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    const int NB = (w.O + 31) / 32;
    int sg = 4, split = 1;
    if (NB <= 48) {
        for (int sp : {4, 3, 2, 1}) {
            if ((w.K / 16) % sp == 0) { sg = sp; split = sp; break; }
        }
    }
    const int bpt = sg / split;
    const int groups = (NB + bpt - 1) / bpt;
    static const char* src = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr int BPT = SG / SPLIT, KS = K / SPLIT;
    const uint local = sg / SPLIT, sp_id = sg % SPLIT;
    const uint blk = threadgroup_position_in_grid.x * BPT + local;
    if (blk * 32u >= uint(O)) return;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto cb = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                             metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
    const size_t wblk = size_t(BLK0) + size_t(blk);
    const device uint4* wp = (const device uint4*)w + ((wblk * (K / 16) + sp_id * (KS / 16)) * 32 + lane) * 2;
    const bool has0 = fm < MR, has1 = fm + 8 < MR;
    const device bfloat16_t* x0 = x + size_t(has0 ? fm : 0) * K + fn + sp_id * KS;
    const device bfloat16_t* x1 = x + size_t(has1 ? fm + 8 : 0) * K + fn + sp_id * KS;
    typedef vec<bfloat16_t, 4> bf4;
    for (int ks = 0; ks < KS / 16; ++ks) {
        const bf4 a0 = has0 ? *(const device bf4*)(x0 + ks * 16) : bf4(bfloat16_t(0.0f));
        const bf4 a1 = has1 ? *(const device bf4*)(x1 + ks * 16) : bf4(bfloat16_t(0.0f));
        for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
        const uint4 u0 = wp[ks * 64];
        const uint4 u1 = wp[ks * 64 + 1];
        const thread bfloat16_t* b0 = (const thread bfloat16_t*)&u0;
        const thread bfloat16_t* b1 = (const thread bfloat16_t*)&u1;
        for (short i = 0; i < 8; ++i) { cb[i] = b0[i]; cb[8 + i] = b1[i]; }
        op.run(ca, cb, cc);
    }
    threadgroup float part[SPLIT > 1 ? BPT * SPLIT * 32 * 16 : 1];
    if (SPLIT > 1) {
        threadgroup float* mine = part + ((local * SPLIT + sp_id) * 32 + lane) * 16;
        for (short i = 0; i < 16; ++i) mine[i] = cc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp_id != 0u) return;
        for (uint p = 1; p < SPLIT; ++p) {
            const threadgroup float* other = part + ((local * SPLIT + p) * 32 + lane) * 16;
            for (short i = 0; i < 16; ++i) cc[i] += other[i];
        }
    }
    const uint col0 = blk * 32u + uint(fn);
    for (short i = 0; i < 16; ++i) {
        const int r = int(fm + ((i & 7) >> 2) * 8);
        const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
        if (r < MR && col < uint(O)) y[size_t(r) * O + col] = bfloat16_t(float(cc[i]));
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_bf16", {"x", "w"}, {"y"}, src, nax_detail::header());
    return kernel({mx::contiguous(xin), w.w}, {{n, w.O}}, {mx::bfloat16},
                  {groups * 32 * sg, 1, 1}, {32 * sg, 1, 1},
                  {{"O", w.O}, {"K", w.K}, {"MR", n}, {"SG", sg}, {"SPLIT", split}, {"BLK0", w.blk0}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused NAX 4-bit LM head + top-16 extraction over [0, V) for 1..16 rows: avoids writing/reading [n, V] logits.
// Returns {ids [n, 16] uint32, vals [n, 16] float32} matching dflash_top16(inkling2_nax_affine4(x, w), V).
inline std::pair<mlx::core::array, mlx::core::array> inkling2_nax_affine4_top16(
    const mlx::core::array& x, const NaxAffine4& w, int V) {
    namespace mx = mlx::core;
    const int n = x.ndim() == 2 ? x.shape(0) : 0;
    if (n < 1 || n > 16 || x.shape(1) != w.K || V < 16 || V > w.O)
        throw std::invalid_argument("inkling2_nax_affine4_top16 shape");
    auto xin = (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) ? x : mx::astype(x, mx::bfloat16);
    constexpr int SG = 4;
    const int NB = (V + 31) / 32;
    const int groups = (NB + SG - 1) / SG;
    static const char* p1 = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const uint blk = tg * 4u + sg;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    threadgroup float scores[MR][128];
    if (blk * 32u < uint(V)) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                                 metal::remove_addrspace_t<decltype(cb)>, float>();
        for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
        const device uint2* wp = (const device uint2*)codes + (size_t)blk * (K / 16) * 32 + lane;
        const device half* sp = scales + (size_t)blk * (K / 64) * 32;
        const device half* bp = biases + (size_t)blk * (K / 64) * 32;
        const bool has0 = fm < MR, has1 = fm + 8 < MR;
        const device XT* x0 = x + (size_t)(has0 ? fm : 0) * K + fn;
        const device XT* x1 = x + (size_t)(has1 ? fm + 8 : 0) * K + fn;
        for (int g = 0; g < K / 64; ++g) {
            const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
            const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
            const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
            const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
            for (short t = 0; t < 4; ++t) {
                const int ks = g * 4 + t;
                const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
                const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
                for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                const uint2 w = wp[ks * 32];
                for (short p = 0; p < 4; ++p) {
                    const uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                    const half2 q0 = as_type<half2>(l0 | 0x64006400u) - half2(1024.0h);
                    const half2 q1 = as_type<half2>(l1 | 0x64006400u) - half2(1024.0h);
                    const half2 v0 = fma(q0, half2(s0[p]), half2(b0[p]));
                    const half2 v1 = fma(q1, half2(s1[p]), half2(b1[p]));
                    cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
                }
                op.run(ca, cb, cc);
            }
        }
        for (short i = 0; i < 16; ++i) {
            const int r = int(fm) + ((i & 7) >> 2) * 8;
            if (r < MR) {
                const uint lc = uint(fn) + uint((i >> 3) * 16 + (i & 3));
                const uint col = blk * 32u + lc;
                scores[r][sg * 32u + lc] = col < uint(V) ? float(bfloat16_t(float(cc[i]))) : -INFINITY;
            }
        }
    } else {
        for (int r = 0; r < MR; ++r) scores[r][sg * 32u + lane] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = int(sg); r < MR; r += 4) {
        float lv[4]; uint li[4];
        for (uint j = 0; j < 4u; ++j) {
            const uint c = lane * 4u + j;
            lv[j] = scores[r][c];
            li[j] = tg * 128u + c;
        }
        for (uint k = 0; k < 16u; ++k) {
            float bv = lv[0]; uint bi = li[0];
            for (uint j = 1; j < 4u; ++j)
                if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; }
            const float top = simd_max(bv);
            const uint top_id = simd_min(bv == top ? bi : 0xffffffffu);
            if (lane == 0u) {
                pval[(size_t(r) * GROUPS + tg) * 16u + k] = top;
                pid[(size_t(r) * GROUPS + tg) * 16u + k] = top_id;
            }
            for (uint j = 0; j < 4u; ++j)
                if (li[j] == top_id && lv[j] == top) { lv[j] = -INFINITY; li[j] = 0xffffffffu; }
        }
    }
)METAL";
    static const char* merge_src = R"METAL(
    const uint lane = thread_index_in_simdgroup;
    const uint part = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    const uint begin = part * uint(SPAN), end = min(begin + uint(SPAN), uint(N));
    float v[16]; uint id[16];
    for (uint j = 0; j < 16u; ++j) { v[j] = -INFINITY; id[j] = 0xffffffffu; }
    float lo = -INFINITY; uint lo_id = 0xffffffffu, lo_at = 0;
    for (uint c = begin + lane; c < end; c += 32u) {
        const float x = in_val[size_t(row) * N + c];
        const uint xi = in_id[size_t(row) * N + c];
        if (x > lo || (x == lo && xi < lo_id)) {
            for (uint j = 0; j < 16u; ++j) if (j == lo_at) { v[j] = x; id[j] = xi; }
            lo = v[0]; lo_id = id[0]; lo_at = 0;
            for (uint j = 1; j < 16u; ++j) if (v[j] < lo || (v[j] == lo && id[j] > lo_id)) { lo = v[j]; lo_id = id[j]; lo_at = j; }
        }
    }
    for (uint k = 0; k < 16u; ++k) {
        float best = v[0]; uint best_id = id[0];
        for (uint j = 1; j < 16u; ++j) if (v[j] > best || (v[j] == best && id[j] < best_id)) { best = v[j]; best_id = id[j]; }
        const float top = simd_max(best);
        const uint top_id = simd_min(best == top ? best_id : 0xffffffffu);
        if (lane == 0u) {
            out_val[(size_t(row) * PARTS + part) * 16u + k] = top;
            out_id[(size_t(row) * PARTS + part) * 16u + k] = top_id;
        }
        for (uint j = 0; j < 16u; ++j) if (id[j] == top_id && v[j] == top) { v[j] = -INFINITY; id[j] = 0xffffffffu; }
    }
)METAL";
    static auto k1 = mx::fast::metal_kernel("tqllm_inkling2_nax_a4_t16_p1", {"x", "codes", "scales", "biases"},
                                            {"pval", "pid"}, p1, nax_detail::header());
    static auto km = mx::fast::metal_kernel("tqllm_inkling2_nax_a4_t16_merge", {"in_val", "in_id"},
                                            {"out_val", "out_id"}, merge_src);
    const auto gpu = mx::Device(mx::Device::gpu);
    auto part = k1({xin, w.codes, w.scales, w.biases}, {{n, groups * 16}, {n, groups * 16}}, {mx::float32, mx::uint32},
                   {groups * 128, 1, 1}, {128, 1, 1},
                   {{"XT", xin.dtype()}, {"K", w.K}, {"V", V}, {"MR", n}, {"GROUPS", groups}},
                   std::nullopt, false, gpu);
    const int total = groups * 16;
    if (groups > 64) {
        const int mid_parts = 16;
        const int span = ((total + mid_parts - 1) / mid_parts + 15) & ~15;
        auto mid = km({part[0], part[1]}, {{n, mid_parts * 16}, {n, mid_parts * 16}}, {mx::float32, mx::uint32},
                      {32 * mid_parts, n, 1}, {32, 1, 1}, {{"N", total}, {"SPAN", span}, {"PARTS", mid_parts}},
                      std::nullopt, false, gpu);
        auto top = km({mid[0], mid[1]}, {{n, 16}, {n, 16}}, {mx::float32, mx::uint32},
                      {32, n, 1}, {32, 1, 1}, {{"N", mid_parts * 16}, {"SPAN", mid_parts * 16}, {"PARTS", 1}},
                      std::nullopt, false, gpu);
        return {top[1], top[0]};
    }
    auto top = km({part[0], part[1]}, {{n, 16}, {n, 16}}, {mx::float32, mx::uint32},
                  {32, n, 1}, {32, 1, 1}, {{"N", total}, {"SPAN", total}, {"PARTS", 1}},
                  std::nullopt, false, gpu);
    return {top[1], top[0]};
}

// Certified exact BF16 LM head argmax using NAX 6-bit approximation + per-row error bound (1..16 rows).
// Recomputes in exact BF16 only the rows that can still beat the best row's lower bound; bit-identical to full BF16 head.
inline mlx::core::array inkling2_nax_head6_argmax(const mlx::core::array& x, const mlx::core::array& w_bf16,
                                                  const NaxAffine6& w6, const mlx::core::array& bound,
                                                  int V, float cap) {
    namespace mx = mlx::core;
    const int n = x.ndim() == 2 ? x.shape(0) : 0, K = w6.K;
    if (n < 1 || n > 16 || x.shape(1) != K || w_bf16.shape(1) != K || w_bf16.shape(0) < V ||
        w_bf16.dtype() != mx::bfloat16 || V < 1 || V > w6.O || bound.size() < size_t(V) || K % 256)
        throw std::invalid_argument("inkling2_nax_head6_argmax shape");
    auto xb = x.dtype() == mx::bfloat16 ? mx::contiguous(x) : mx::contiguous(mx::astype(x, mx::bfloat16));
    constexpr int SG = 4;
    const int NB = (V + 31) / 32;
    const int groups = (NB + SG - 1) / SG;
    const int tgs = (V + 255) / 256;
    static const char* p1 = R"METAL(
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const uint blk = tg * 4u + sg;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    threadgroup float bval[16][4];
    threadgroup uint bid[16][4];
    if (blk * 32u < uint(V)) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
        auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                                 metal::remove_addrspace_t<decltype(cb)>, float>();
        for (short i = 0; i < 16; ++i) cc[i] = 0.0f;
        const device uint2* wp = (const device uint2*)lo + (size_t)blk * (K / 16) * 32 + lane;
        const device uint* hp = hi + (size_t)blk * (K / 16) * 32 + lane;
        const device half* sp = scales + (size_t)blk * (K / 64) * 32;
        const device half* bp = biases + (size_t)blk * (K / 64) * 32;
        const bool has0 = fm < MR, has1 = fm + 8 < MR;
        const device bfloat16_t* x0 = x + (size_t)(has0 ? fm : 0) * K + fn;
        const device bfloat16_t* x1 = x + (size_t)(has1 ? fm + 8 : 0) * K + fn;
        for (int g = 0; g < K / 64; ++g) {
            const half4 s0 = *(const device half4*)(sp + g * 32 + fn);
            const half4 s1 = *(const device half4*)(sp + g * 32 + 16 + fn);
            const half4 b0 = *(const device half4*)(bp + g * 32 + fn);
            const half4 b1 = *(const device half4*)(bp + g * 32 + 16 + fn);
            for (short t = 0; t < 4; ++t) {
                const int ks = g * 4 + t;
                const half4 a0 = has0 ? load_half4(x0 + ks * 16) : half4(0.0h);
                const half4 a1 = has1 ? load_half4(x1 + ks * 16) : half4(0.0h);
                for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                const uint2 w = wp[ks * 32];
                const uint h = hp[ks * 32];
                for (short p = 0; p < 4; ++p) {
                    uint l0 = (w.x >> (4 * p)) & 0x000F000Fu, l1 = (w.y >> (4 * p)) & 0x000F000Fu;
                    l0 |= ((h >> (2 * p)) & 0x00030003u) << 4;
                    l1 |= ((h >> (8 + 2 * p)) & 0x00030003u) << 4;
                    const half2 q0 = as_type<half2>(l0 | 0x64006400u) - half2(1024.0h);
                    const half2 q1 = as_type<half2>(l1 | 0x64006400u) - half2(1024.0h);
                    const half2 v0 = fma(q0, half2(s0[p]), half2(b0[p]));
                    const half2 v1 = fma(q1, half2(s1[p]), half2(b1[p]));
                    cb[p] = v0.x; cb[p + 4] = v0.y; cb[8 + p] = v1.x; cb[12 + p] = v1.y;
                }
                op.run(ca, cb, cc);
            }
        }
        const uint col0 = blk * 32u + uint(fn);
        float bv[2] = {-INFINITY, -INFINITY};
        uint bi[2] = {0xffffffffu, 0xffffffffu};
        for (short i = 0; i < 16; ++i) {
            const int half_r = (i & 7) >> 2;
            const int r = int(fm) + half_r * 8;
            const uint col = col0 + uint((i >> 3) * 16 + (i & 3));
            if (r < MR && col < uint(V)) {
                const float v = float(cc[i]);
                approx[size_t(r) * V + col] = v;
                if (v > bv[half_r] || (v == bv[half_r] && col < bi[half_r])) { bv[half_r] = v; bi[half_r] = col; }
            }
        }
        for (int hr = 0; hr < 2; ++hr) {
            float v = bv[hr]; uint c = bi[hr];
            for (ushort mask : {ushort(1), ushort(8)}) {
                const float ov = simd_shuffle_xor(v, mask);
                const uint oc = simd_shuffle_xor(c, mask);
                if (ov > v || (ov == v && oc < c)) { v = ov; c = oc; }
            }
            if ((lane & 9u) == 0u && int(fm) + hr * 8 < MR) {
                bval[fm + hr * 8][sg] = v;
                bid[fm + hr * 8][sg] = c;
            }
        }
    } else if ((lane & 9u) == 0u) {
        if (fm < MR) { bval[fm][sg] = -INFINITY; bid[fm][sg] = 0xffffffffu; }
        if (fm + 8 < MR) { bval[fm + 8][sg] = -INFINITY; bid[fm + 8][sg] = 0xffffffffu; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < uint(MR)) {
        float bv = bval[lane][0]; uint bi = bid[lane][0];
        for (uint s = 1u; s < 4u; ++s) {
            if (bval[lane][s] > bv || (bval[lane][s] == bv && bid[lane][s] < bi)) { bv = bval[lane][s]; bi = bid[lane][s]; }
        }
        pval[size_t(lane) * GROUPS + tg] = bv;
        pid[size_t(lane) * GROUPS + tg] = bi;
    }
)METAL";
    static const char* p2 = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    float bv = -INFINITY; uint bi = 0xffffffffu;
    for (uint i = tid; i < uint(GROUPS); i += 256u) {
        const float v = pval[size_t(r) * GROUPS + i];
        const uint id = pid[size_t(r) * GROUPS + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const uint oc = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oc < bi)) { bv = ov; bi = oc; }
    }
    float sq = 0.0f;
    const device bfloat16_t* xr = x + size_t(r) * K;
    for (uint k = tid; k < uint(K); k += 256u) {
        const float xv = float(xr[k]);
        sq = fma(xv, xv, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sv[8], sn[8]; threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; sn[sg] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bv = sv[0]; bi = si[0]; float tot = sn[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
            tot += sn[s];
        }
        const float nx = sqrt(tot);
        const float margin = nx * bound[bi];
        r_nx[r] = nx;
        r_flr[r] = bv - margin - (fabs(bv) + margin + 1.0f) * (1.0f / 64.0f) - 1e-5f;
    }
)METAL";
    static const char* p3 = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint tg = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
    const uint c = tg * 256u + tid;
    const float nx = r_nx[r], flr = r_flr[r];
    const bool keep = (c < uint(V)) && (approx[size_t(r) * V + c] + nx * bound[c] + 1e-5f >= flr);
    uint mask = simd_sum(keep ? (1u << lane) : 0u);
    threadgroup uint smask[8];
    if (lane == 0u) smask[sg] = mask;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((smask[0] | smask[1] | smask[2] | smask[3] | smask[4] | smask[5] | smask[6] | smask[7]) == 0u) {
        if (tid == 0u) { tg_val[size_t(r) * TGS + tg] = -INFINITY; tg_id[size_t(r) * TGS + tg] = 0xffffffffu; }
        return;
    }
    float bv = -INFINITY; uint bi = 0xffffffffu;
    const device bfloat16_t* xi = x + size_t(r) * K;
    const float c_cap = float(cap);
    while (mask != 0u) {
        const uint bit = metal::ctz(mask);
        mask &= mask - 1u;
        const uint col = tg * 256u + sg * 32u + bit;
        const device bfloat16_t* wr = w_bf16 + size_t(col) * K;
        float acc = 0.0f;
        for (int k = int(lane) * 8; k < K; k += 256)
            for (int j = 0; j < 8; ++j) acc += float(xi[k + j]) * float(wr[k + j]);
        acc = simd_sum(acc);
        const float v = c_cap * metal::precise::tanh(float(bfloat16_t(acc)) / c_cap);
        if (v > bv || (v == bv && col < bi)) { bv = v; bi = col; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bv = sv[0]; bi = si[0];
        for (uint s = 1u; s < 8u; ++s) if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        tg_val[size_t(r) * TGS + tg] = bv;
        tg_id[size_t(r) * TGS + tg] = bi;
    }
)METAL";
    static const char* p4 = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    float bv = -INFINITY; uint bi = 0xffffffffu;
    for (uint i = tid; i < uint(TGS); i += 256u) {
        const float v = tg_val[size_t(r) * TGS + i];
        const uint id = tg_id[size_t(r) * TGS + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const uint oc = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oc < bi)) { bv = ov; bi = oc; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bv = sv[0]; bi = si[0];
        for (uint s = 1u; s < 8u; ++s) if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        out[r] = bi;
    }
)METAL";
    static auto k1 = mx::fast::metal_kernel("tqllm_inkling2_nax_h6_p1", {"x", "lo", "hi", "scales", "biases"},
                                            {"approx", "pval", "pid"}, p1, nax_detail::header());
    static auto k2 = mx::fast::metal_kernel("tqllm_inkling2_nax_h6_p2", {"x", "pval", "pid", "bound"},
                                            {"r_nx", "r_flr"}, p2);
    static auto k3 = mx::fast::metal_kernel("tqllm_inkling2_nax_h6_p3", {"x", "w_bf16", "approx", "bound", "r_nx", "r_flr", "cap"},
                                            {"tg_val", "tg_id"}, p3);
    static auto k4 = mx::fast::metal_kernel("tqllm_inkling2_nax_h6_p4", {"tg_val", "tg_id"}, {"out"}, p4);
    const auto gpu = mx::Device(mx::Device::gpu);
    auto s1 = k1({xb, w6.lo, w6.hi, w6.scales, w6.biases}, {{n, V}, {n, groups}, {n, groups}},
                 {mx::float32, mx::float32, mx::uint32}, {groups * 128, 1, 1}, {128, 1, 1},
                 {{"K", K}, {"V", V}, {"MR", n}, {"GROUPS", groups}}, std::nullopt, false, gpu);
    auto s2 = k2({xb, s1[1], s1[2], bound}, {{n}, {n}}, {mx::float32, mx::float32},
                 {256, n, 1}, {256, 1, 1}, {{"K", K}, {"GROUPS", groups}}, std::nullopt, false, gpu);
    auto s3 = k3({xb, w_bf16, s1[0], bound, s2[0], s2[1], mx::array(cap)},
                 {{n, tgs}, {n, tgs}}, {mx::float32, mx::uint32},
                 {tgs * 256, n, 1}, {256, 1, 1}, {{"K", K}, {"V", V}, {"TGS", tgs}}, std::nullopt, false, gpu);
    return k4({s3[0], s3[1]}, {{n}}, {mx::uint32}, {256, n, 1}, {256, 1, 1},
              {{"TGS", tgs}}, std::nullopt, false, gpu)[0];
}

// Fused controller down-projection: low [n, R] F32 = bf16([norm(h), norm(msg)] @ down_w^T), n <= 16.
// Replaces norm(h) + norm(msg) + concat + rows_linear(down_w) with 1 launch (row-invariant).
inline mlx::core::array inkling2_ctrl_down(const mlx::core::array& h, const mlx::core::array& msg,
                                           const mlx::core::array& down_w) {
    namespace mx = mlx::core;
    const int n = h.ndim() == 2 ? h.shape(0) : 0, D = h.ndim() == 2 ? h.shape(1) : 0;
    const int R = down_w.ndim() == 2 ? down_w.shape(0) : 0;
    if (n < 1 || n > 16 || msg.shape() != h.shape() || down_w.shape() != mx::Shape{R, 2 * D} ||
        down_w.dtype() != mx::bfloat16 || D % 64 || R % 2)
        throw std::invalid_argument("inkling2_ctrl_down shape");
    static const char* src = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float red[2][2], inv_h[16], inv_m[16];
    for (int r = 0; r < N; ++r) {
        float sh = 0.0f, sm = 0.0f;
        for (int k = int(tid); k < D; k += 64) {
            const float vh = float(h[size_t(r) * D + k]);
            const float vm = float(msg[size_t(r) * D + k]);
            sh = fma(vh, vh, sh);
            sm = fma(vm, vm, sm);
        }
        const float th = simd_sum(sh), tm = simd_sum(sm);
        if (lane == 0u) { red[sg][0] = th; red[sg][1] = tm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            inv_h[r] = rsqrt((red[0][0] + red[1][0]) / float(D) + 1e-6f);
            inv_m[r] = rsqrt((red[0][1] + red[1][1]) / float(D) + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint o = threadgroup_position_in_grid.x * 2u + sg;
    if (o >= uint(R)) return;
    float acc[N];
    for (int r = 0; r < N; ++r) acc[r] = 0.0f;
    const device bfloat16_t* w0 = down_w + size_t(o) * (2 * D);
    const device bfloat16_t* w1 = w0 + D;
    for (uint k = lane * 8u; k < uint(D); k += 256u) {
        const uint4 u0 = *(const device uint4*)(w0 + k);
        const uint4 u1 = *(const device uint4*)(w1 + k);
        const uint a0[4] = {u0.x, u0.y, u0.z, u0.w}, a1[4] = {u1.x, u1.y, u1.z, u1.w};
        float wh[8], wm[8];
        for (int i = 0; i < 4; ++i) {
            wh[2 * i] = as_type<float>(a0[i] << 16); wh[2 * i + 1] = as_type<float>(a0[i] & 0xffff0000u);
            wm[2 * i] = as_type<float>(a1[i] << 16); wm[2 * i + 1] = as_type<float>(a1[i] & 0xffff0000u);
        }
        for (int r = 0; r < N; ++r) {
            const float ih = inv_h[r], im = inv_m[r];
            for (int i = 0; i < 8; ++i) {
                const float xh = float(bfloat16_t(float(h[size_t(r) * D + k + i]) * ih));
                const float xm = float(bfloat16_t(float(msg[size_t(r) * D + k + i]) * im));
                acc[r] = fma(xh, wh[i], acc[r]);
                acc[r] = fma(xm, wm[i], acc[r]);
            }
        }
    }
    for (int r = 0; r < N; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u) low[size_t(r) * R + o] = float(bfloat16_t(v));
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_ctrl_down", {"h", "msg", "down_w"}, {"low"}, src);
    return kernel({mx::contiguous(h), mx::contiguous(msg), down_w}, {{n, R}}, {mx::float32},
                  {(R / 2) * 64, 1, 1}, {64, 1, 1},
                  {{"HT", h.dtype()}, {"MT", msg.dtype()}, {"N", n}, {"D", D}, {"R", R}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused controller forget+gain projection: fg [n, O] F32 = low [n, R] @ fg_w [O, R]^T (R = 64, all 32 lanes active).
inline mlx::core::array inkling2_ctrl_fg(const mlx::core::array& low, const mlx::core::array& fg_w) {
    namespace mx = mlx::core;
    const int n = low.ndim() == 2 ? low.shape(0) : 0, R = low.ndim() == 2 ? low.shape(1) : 0;
    const int O = fg_w.ndim() == 2 ? fg_w.shape(0) : 0;
    if (n < 1 || n > 16 || R != 64 || fg_w.shape(1) != R || O % 16)
        throw std::invalid_argument("inkling2_ctrl_fg shape");
    static const char* src = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float ls[16][64];
    for (uint i = tid; i < uint(N * 64); i += 128u) ls[i >> 6][i & 63u] = float(low[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint o0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u;
    if (o0 >= uint(O)) return;
    const uint k = lane * 2u;
    float w0[4], w1[4];
    for (int t = 0; t < 4; ++t) {
        const device WT* wr = fg_w + size_t(o0 + t) * 64u + k;
        w0[t] = float(wr[0]);
        w1[t] = float(wr[1]);
    }
    for (int r = 0; r < N; ++r) {
        const float x0 = ls[r][k], x1 = ls[r][k + 1u];
        for (int t = 0; t < 4; ++t) {
            const float v = simd_sum(fma(x0, w0[t], x1 * w1[t]));
            if (lane == 0u) fg[size_t(r) * O + o0 + t] = v;
        }
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_ctrl_fg", {"low", "fg_w"}, {"fg"}, src);
    return kernel({mx::contiguous(mx::astype(low, mx::float32)), fg_w}, {{n, O}}, {mx::float32},
                  {(O / 16) * 128, 1, 1}, {128, 1, 1},
                  {{"WT", fg_w.dtype()}, {"N", n}, {"O", O}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused attention output transpose + sigmoid gate: att [1, H, n, HD] (BF16) and gate [n, H*HD] -> out [n, H*HD] (BF16).
inline mlx::core::array inkling2_attn_gate(const mlx::core::array& att, const mlx::core::array& gate) {
    namespace mx = mlx::core;
    const int H = att.shape(1), n = att.shape(2), HD = att.shape(3), C = H * HD;
    if (att.ndim() != 4 || att.shape(0) != 1 || gate.shape() != mx::Shape{n, C})
        throw std::invalid_argument("inkling2_attn_gate shape");
    static const char* src = R"METAL(
    const uint col = thread_position_in_grid.x, r = thread_position_in_grid.y;
    if (col >= uint(C) || r >= uint(N)) return;
    const uint h = col / uint(HD), d = col % uint(HD);
    const float a = float(att[(size_t(h) * N + r) * HD + d]);
    const float g = float(gate[size_t(r) * C + col]);
    out[size_t(r) * C + col] = bfloat16_t(a / (1.0f + metal::precise::exp(-g)));
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_attn_gate", {"att", "gate"}, {"out"}, src);
    return kernel({mx::contiguous(att), mx::contiguous(gate)}, {{n, C}}, {mx::bfloat16},
                  {((C + 255) / 256) * 256, n, 1}, {256, 1, 1},
                  {{"AT", att.dtype()}, {"GT", gate.dtype()}, {"N", n}, {"HD", HD}, {"C", C}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Roll back all 4 convolution histories of a visit in one kernel (192 launches -> 48 per step).
// src_idx[j] (j=0..2): < 0 reads before[3 + src_idx[j]], >= 0 reads input[src_idx[j]] (handles chains and trees).
inline std::array<mlx::core::array, 4> inkling2_history_rollback4(
    const mlx::core::array& b0, const mlx::core::array& i0,
    const mlx::core::array& b1, const mlx::core::array& i1,
    const mlx::core::array& b2, const mlx::core::array& i2,
    const mlx::core::array& b3, const mlx::core::array& i3,
    const std::array<int32_t, 3>& src_idx) {
    namespace mx = mlx::core;
    const int KV = b0.shape(1), D = b2.shape(1);
    if (b1.shape(1) != KV || b3.shape(1) != D) throw std::invalid_argument("inkling2_history_rollback4 shape");
    static const char* src = R"METAL(
    const int c = int(thread_position_in_grid.x), j = int(thread_position_in_grid.y);
    const int u = idx[j];
    if (c < KV) {
        o0[size_t(j) * KV + c] = u < 0 ? float(b0[size_t(3 + u) * KV + c]) : float(i0[size_t(u) * KV + c]);
        o1[size_t(j) * KV + c] = u < 0 ? float(b1[size_t(3 + u) * KV + c]) : float(i1[size_t(u) * KV + c]);
    }
    if (c < D) {
        o2[size_t(j) * D + c] = u < 0 ? float(b2[size_t(3 + u) * D + c]) : float(i2[size_t(u) * D + c]);
        o3[size_t(j) * D + c] = u < 0 ? float(b3[size_t(3 + u) * D + c]) : float(i3[size_t(u) * D + c]);
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_history_rollback4",
                                                {"b0", "i0", "b1", "i1", "b2", "i2", "b3", "i3", "idx"},
                                                {"o0", "o1", "o2", "o3"}, src);
    const int W = std::max(KV, D);
    auto r = kernel({b0, i0, b1, i1, b2, i2, b3, i3, mx::array(src_idx.data(), {3}, mx::int32)},
                    {{3, KV}, {3, KV}, {3, D}, {3, D}}, {mx::float32, mx::float32, mx::float32, mx::float32},
                    {((W + 255) / 256) * 256, 3, 1}, {256, 1, 1},
                    {{"KV", KV}, {"D", D}}, std::nullopt, false, mx::Device(mx::Device::gpu));
    return {r[0], r[1], r[2], r[3]};
}

// Runtime check: M5+ GPU generation AND a quick self-check of NAX affine4 against MLX quantized_matmul.
inline bool inkling2_m5_nax() {
    static const bool ok = [] {
        if (tqllm::debug_on("no_matrix_unit")) return false;
        if (nax_detail::gpu_generation() < 17) return false;
        try {
            namespace mx = mlx::core;
            auto w = mx::astype(mx::multiply(mx::random::normal({64, 128}), mx::array(0.1f)), mx::bfloat16);
            auto x = mx::astype(mx::random::normal({8, 128}), mx::bfloat16);
            auto q = mx::quantize(w, 64, 4);
            auto nax = pack_affine4_nax(q[0], q[1], q[2]);
            auto got = inkling2_nax_affine4(x, nax);
            auto ref = mx::quantized_matmul(x, q[0], q[1], q[2], true, 64, 4);
            auto diff = mx::sqrt(mx::divide(mx::sum(mx::square(mx::subtract(mx::astype(got, mx::float32), mx::astype(ref, mx::float32)))),
                                            mx::add(mx::sum(mx::square(mx::astype(ref, mx::float32))), mx::array(1e-30f))));
            const float err = diff.item<float>();
            if (!(err < 1e-2f)) {
                std::fprintf(stderr, "inkling2 MLX: NAX self-check failed (rel err %.4g); falling back\n", err);
                return false;
            }
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "inkling2 MLX: NAX self-check error (%s); falling back\n", e.what());
            return false;
        }
    }();
    return ok;
}
}  // namespace tqllm::mlx_backend
