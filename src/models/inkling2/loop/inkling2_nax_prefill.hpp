#pragma once
// 64-row-per-tile grouped NAX NVFP4/MXFP8 prefill kernels for Inkling-2-Mini on Apple M5.
// All 4 simdgroups cooperatively stage a 64x32 input tile into threadgroup memory once per 32 K-dims,
// then each simdgroup dequantizes a 16x32 weight tile once and runs up to four 16x32 NAX MMAs (rows 0..63),
// fusing token gather and capped SwiGLU to eliminate intermediate gather(x) and gu DRAM traffic.
#include "inkling2_nax.hpp"

namespace tqllm::mlx_backend {

inline std::array<mlx::core::array, 3> inkling2_nax_prefill_tiles(const mlx::core::array& sorted_e, int E) {
    namespace mx = mlx::core;
    const uint32_t P = uint32_t(sorted_e.shape(0));
    const uint32_t T_max = (P + 63u) / 64u + uint32_t(E);
    static const char* src = R"METAL(
    const uint tid = thread_position_in_threadgroup.x;
    const uint P = params[0], T_max = params[1];
    threadgroup uint starts[E], counts[E], ntiles[E], tile_off[E], total_tiles;
    if (tid < uint(E)) {
        auto lb = [&](uint target) -> uint {
            uint lo = 0u, hi = P;
            while (lo < hi) {
                const uint mid = (lo + hi) >> 1;
                if (sorted_e[mid] < target) lo = mid + 1u;
                else hi = mid;
            }
            return lo;
        };
        const uint lo = lb(tid), hi = lb(tid + 1u);
        starts[tid] = lo;
        counts[tid] = hi - lo;
        ntiles[tid] = (hi - lo + 63u) >> 6;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < uint(E); ++e) {
            tile_off[e] = acc;
            acc += ntiles[e];
        }
        total_tiles = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(E)) {
        const uint off = tile_off[tid], nt = ntiles[tid], st = starts[tid], cnt = counts[tid];
        for (uint t = 0u; t < nt; ++t) {
            const uint idx = off + t;
            tile_e[idx] = tid;
            tile_base[idx] = st + t * 64u;
            tile_nr[idx] = min(64u, cnt - t * 64u);
        }
    }
    for (uint idx = total_tiles + tid; idx < T_max; idx += 256u) {
        tile_e[idx] = 0u;
        tile_base[idx] = 0u;
        tile_nr[idx] = 0u;
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_prefill_tiles64", {"sorted_e", "params"},
                                                {"tile_e", "tile_base", "tile_nr"}, src);
    const uint32_t params[2] = {P, T_max};
    auto out = kernel({mx::astype(sorted_e, mx::uint32), mx::array(params, {2}, mx::uint32)},
                      {{int(T_max)}, {int(T_max)}, {int(T_max)}}, {mx::uint32, mx::uint32, mx::uint32},
                      {256, 1, 1}, {256, 1, 1}, {{"E", E}},
                      std::nullopt, false, mx::Device(mx::Device::gpu));
    return {out[0], out[1], out[2]};
}

inline mlx::core::array inkling2_nax_prefill_nvfp4(const mlx::core::array& x, const NaxNvfp4Experts& w,
                                                   const mlx::core::array& tile_e, const mlx::core::array& tile_base,
                                                   const mlx::core::array& tile_nr, const mlx::core::array& order,
                                                   int P, int topk, bool swiglu, float gate_cap = 0.f,
                                                   float up_cap = 0.f, bool gather = true) {
    namespace mx = mlx::core;
    const int O = w.O, K = w.K, T_max = tile_nr.shape(0);
    const bool x_bf16 = x.dtype() == mx::bfloat16;
    if (P < 1 || x.ndim() != 2 || x.shape(1) != K || (!x_bf16 && x.dtype() != mx::float16))
        throw std::invalid_argument("inkling2_nax_prefill_nvfp4 shape");
    static const char* src = R"METAL(
    const uint slot = threadgroup_position_in_grid.y;
    const uint nr = tile_nr[slot];
    if (nr == 0u) return;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * SG + sg;
    const bool col_ok = blk * 32u < uint(O);
    const uint e = tile_e[slot];
    const uint b = tile_base[slot];
    threadgroup uint tok_row[64];
    threadgroup half Xs[64][36];
    if (tid < 64u) {
        tok_row[tid] = (tid < nr) ? (GATHER ? order[b + tid] / uint(TOPK) : b + tid) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lr = tid >> 1, lc = (tid & 1u) * 16u;
    const bool l_ok = lr < nr;
    const device XT* lx = x + size_t(tok_row[lr]) * K + lc;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) { cc0[i] = 0.0f; cc1[i] = 0.0f; cc2[i] = 0.0f; cc3[i] = 0.0f; }
    const size_t eb = size_t(e) * (O / 32) + (col_ok ? blk : 0u);
    const device uint2* wp = (const device uint2*)codes + eb * (K / 16) * 32 + lane;
    const device uchar* sp = scales + eb * (K / 16) * 32;
    const bool h1 = nr > 16u, h2 = nr > 32u, h3 = nr > 48u;
    for (int kg = 0; kg < K / 32; ++kg) {
        if (l_ok) {
            const device XT* p = lx + kg * 32;
            *(threadgroup half4*)&Xs[lr][lc]      = load_half4(p);
            *(threadgroup half4*)&Xs[lr][lc + 4]  = load_half4(p + 4);
            *(threadgroup half4*)&Xs[lr][lc + 8]  = load_half4(p + 8);
            *(threadgroup half4*)&Xs[lr][lc + 12] = load_half4(p + 12);
        } else {
            *(threadgroup half4*)&Xs[lr][lc]      = half4(0.0h);
            *(threadgroup half4*)&Xs[lr][lc + 4]  = half4(0.0h);
            *(threadgroup half4*)&Xs[lr][lc + 8]  = half4(0.0h);
            *(threadgroup half4*)&Xs[lr][lc + 12] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col_ok) {
            for (int sub = 0; sub < 2; ++sub) {
                const int ks = kg * 2 + sub;
                const int xoff = sub * 16 + fn;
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
                {
                    const half4 a0 = *(const threadgroup half4*)&Xs[fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[8 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc0);
                }
                if (h1) {
                    const half4 a0 = *(const threadgroup half4*)&Xs[16 + fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[24 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc1);
                }
                if (h2) {
                    const half4 a0 = *(const threadgroup half4*)&Xs[32 + fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[40 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc2);
                }
                if (h3) {
                    const half4 a0 = *(const threadgroup half4*)&Xs[48 + fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[56 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc3);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!col_ok) return;
    const float g = global[e];
    const uint col0 = blk * 32u + uint(fn);
    if (SWIGLU) {
        const float gc = caps[0], uc = caps[1];
        auto emit_sw = [&](uint r_off, float gv_raw, float uv_raw, uint c_off) {
            if (r_off < nr) {
                const float gv = float(bfloat16_t(gv_raw * g));
                const float uv = float(bfloat16_t(uv_raw * g));
                const float sig = 1.0f / (1.0f + exp(-gv));
                const float a = tanh(gv / gc) * gc * sig * (tanh(uv / uc) * uc);
                y[size_t(b + r_off) * (O / 2) + c_off / 2u] = YT(float(bfloat16_t(a)));
            }
        };
        for (short i = 0; i < 16; i += 2) {
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            const uint c = col0 + uint((i >> 3) * 16 + (i & 3));
            emit_sw(r, float(cc0[i]), float(cc0[i + 1]), c);
            if (h1) emit_sw(r + 16u, float(cc1[i]), float(cc1[i + 1]), c);
            if (h2) emit_sw(r + 32u, float(cc2[i]), float(cc2[i + 1]), c);
            if (h3) emit_sw(r + 48u, float(cc3[i]), float(cc3[i + 1]), c);
        }
    } else {
        for (short i = 0; i < 16; ++i) {
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            const uint c = col0 + uint((i >> 3) * 16 + (i & 3));
            if (r < nr) y[size_t(b + r) * O + c] = YT(float(cc0[i]) * g);
            if (h1 && r + 16u < nr) y[size_t(b + r + 16u) * O + c] = YT(float(cc1[i]) * g);
            if (h2 && r + 32u < nr) y[size_t(b + r + 32u) * O + c] = YT(float(cc2[i]) * g);
            if (h3 && r + 48u < nr) y[size_t(b + r + 48u) * O + c] = YT(float(cc3[i]) * g);
        }
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_prefill64_nvfp4",
                                                {"x", "codes", "scales", "global", "tile_e", "tile_base", "tile_nr", "order", "caps"},
                                                {"y"}, src, nax_detail::header());
    constexpr int SG = 4;
    const int groups = (O / 32 + SG - 1) / SG;
    const float cap[2] = {swiglu ? gate_cap : 1.f, swiglu ? up_cap : 1.f};
    const auto out_dtype = swiglu ? mx::float16 : mx::bfloat16;
    return kernel({x, w.codes, w.scales, w.global, tile_e, tile_base, tile_nr, mx::astype(order, mx::uint32), mx::array(cap, {2}, mx::float32)},
                  {{P, swiglu ? O / 2 : O}}, {out_dtype},
                  {groups * 32 * SG, T_max, 1}, {32 * SG, 1, 1},
                  {{"XT", x.dtype()}, {"YT", out_dtype}, {"O", O}, {"K", K}, {"SG", SG},
                   {"TOPK", topk}, {"SWIGLU", int(swiglu)}, {"GATHER", int(gather)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

inline mlx::core::array inkling2_nax_prefill_mxfp8(const mlx::core::array& x, const NaxMxfp8Experts& w,
                                                   const mlx::core::array& tile_e, const mlx::core::array& tile_base,
                                                   const mlx::core::array& tile_nr, const mlx::core::array& order,
                                                   int P, int topk, bool swiglu, float gate_cap = 0.f,
                                                   float up_cap = 0.f, bool gather = true) {
    namespace mx = mlx::core;
    const int O = w.O, K = w.K, T_max = tile_nr.shape(0);
    const bool x_bf16 = x.dtype() == mx::bfloat16;
    if (P < 1 || x.ndim() != 2 || x.shape(1) != K || (!x_bf16 && x.dtype() != mx::float16))
        throw std::invalid_argument("inkling2_nax_prefill_mxfp8 shape");
    static const char* src = R"METAL(
    const uint slot = threadgroup_position_in_grid.y;
    const uint nr = tile_nr[slot];
    if (nr == 0u) return;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * SG + sg;
    const bool col_ok = blk * 32u < uint(O);
    const uint e = tile_e[slot];
    const uint b = tile_base[slot];
    threadgroup uint tok_row[64];
    threadgroup half Xs[64][36];
    if (tid < 64u) {
        tok_row[tid] = (tid < nr) ? (GATHER ? order[b + tid] / uint(TOPK) : b + tid) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lr = tid >> 1, lc = (tid & 1u) * 16u;
    const bool l_ok = lr < nr;
    const device XT* lx = x + size_t(tok_row[lr]) * K + lc;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    auto cc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    for (short i = 0; i < 16; ++i) { cc0[i] = 0.0f; cc1[i] = 0.0f; cc2[i] = 0.0f; cc3[i] = 0.0f; }
    const size_t eb = size_t(e) * (O / 32) + (col_ok ? blk : 0u);
    const device uint4* wp = (const device uint4*)codes + eb * (K / 16) * 32 + lane;
    const device uchar* sp = scales + eb * (K / 32) * 32;
    const bool h1 = nr > 16u, h2 = nr > 32u, h3 = nr > 48u;
    for (int kg = 0; kg < K / 32; ++kg) {
        if (l_ok) {
            const device XT* p = lx + kg * 32;
            *(threadgroup half4*)&Xs[lr][lc]      = load_half4(p);
            *(threadgroup half4*)&Xs[lr][lc + 4]  = load_half4(p + 4);
            *(threadgroup half4*)&Xs[lr][lc + 8]  = load_half4(p + 8);
            *(threadgroup half4*)&Xs[lr][lc + 12] = load_half4(p + 12);
        } else {
            *(threadgroup half4*)&Xs[lr][lc]      = half4(0.0h);
            *(threadgroup half4*)&Xs[lr][lc + 4]  = half4(0.0h);
            *(threadgroup half4*)&Xs[lr][lc + 8]  = half4(0.0h);
            *(threadgroup half4*)&Xs[lr][lc + 12] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col_ok) {
            const uchar4 s0b = *(const device uchar4*)(sp + kg * 32 + fn);
            const uchar4 s1b = *(const device uchar4*)(sp + kg * 32 + 16 + fn);
            float s0[4], s1[4];
            for (short p = 0; p < 4; ++p) {
                s0[p] = as_type<float>(uint(s0b[p]) << 23);
                s1[p] = as_type<float>(uint(s1b[p]) << 23);
            }
            for (int sub = 0; sub < 2; ++sub) {
                const int ks = kg * 2 + sub;
                const int xoff = sub * 16 + fn;
                const uint4 w = wp[ks * 32];
                for (short p = 0; p < 4; ++p) {
                    const float c0 = s0[p], c1 = s1[p];
                    cb[p]      = half(float(E4M3H[(w.x >> (8 * p)) & 255u]) * c0);
                    cb[p + 4]  = half(float(E4M3H[(w.y >> (8 * p)) & 255u]) * c0);
                    cb[8 + p]  = half(float(E4M3H[(w.z >> (8 * p)) & 255u]) * c1);
                    cb[12 + p] = half(float(E4M3H[(w.w >> (8 * p)) & 255u]) * c1);
                }
                {
                    const half4 a0 = *(const threadgroup half4*)&Xs[fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[8 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc0);
                }
                if (h1) {
                    const half4 a0 = *(const threadgroup half4*)&Xs[16 + fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[24 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc1);
                }
                if (h2) {
                    const half4 a0 = *(const threadgroup half4*)&Xs[32 + fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[40 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc2);
                }
                if (h3) {
                    const half4 a0 = *(const threadgroup half4*)&Xs[48 + fm][xoff];
                    const half4 a1 = *(const threadgroup half4*)&Xs[56 + fm][xoff];
                    for (short i = 0; i < 4; ++i) { ca[i] = a0[i]; ca[4 + i] = a1[i]; }
                    op.run(ca, cb, cc3);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!col_ok) return;
    const uint col0 = blk * 32u + uint(fn);
    if (SWIGLU) {
        const float gc = caps[0], uc = caps[1];
        auto emit_sw = [&](uint r_off, float gv_raw, float uv_raw, uint c_off) {
            if (r_off < nr) {
                const float gv = float(bfloat16_t(gv_raw));
                const float uv = float(bfloat16_t(uv_raw));
                const float sig = 1.0f / (1.0f + exp(-gv));
                const float a = tanh(gv / gc) * gc * sig * (tanh(uv / uc) * uc);
                y[size_t(b + r_off) * (O / 2) + c_off / 2u] = YT(float(bfloat16_t(a)));
            }
        };
        for (short i = 0; i < 16; i += 2) {
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            const uint c = col0 + uint((i >> 3) * 16 + (i & 3));
            emit_sw(r, float(cc0[i]), float(cc0[i + 1]), c);
            if (h1) emit_sw(r + 16u, float(cc1[i]), float(cc1[i + 1]), c);
            if (h2) emit_sw(r + 32u, float(cc2[i]), float(cc2[i + 1]), c);
            if (h3) emit_sw(r + 48u, float(cc3[i]), float(cc3[i + 1]), c);
        }
    } else {
        for (short i = 0; i < 16; ++i) {
            const uint r = uint(fm + ((i & 7) >> 2) * 8);
            const uint c = col0 + uint((i >> 3) * 16 + (i & 3));
            if (r < nr) y[size_t(b + r) * O + c] = YT(float(cc0[i]));
            if (h1 && r + 16u < nr) y[size_t(b + r + 16u) * O + c] = YT(float(cc1[i]));
            if (h2 && r + 32u < nr) y[size_t(b + r + 32u) * O + c] = YT(float(cc2[i]));
            if (h3 && r + 48u < nr) y[size_t(b + r + 48u) * O + c] = YT(float(cc3[i]));
        }
    }
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_prefill64_mxfp8",
                                                {"x", "codes", "scales", "tile_e", "tile_base", "tile_nr", "order", "caps"},
                                                {"y"}, src, nax_detail::header());
    constexpr int SG = 4;
    const int groups = (O / 32 + SG - 1) / SG;
    const float cap[2] = {swiglu ? gate_cap : 1.f, swiglu ? up_cap : 1.f};
    const auto out_dtype = swiglu ? mx::float16 : mx::bfloat16;
    return kernel({x, w.codes, w.scales, tile_e, tile_base, tile_nr, mx::astype(order, mx::uint32), mx::array(cap, {2}, mx::float32)},
                  {{P, swiglu ? O / 2 : O}}, {out_dtype},
                  {groups * 32 * SG, T_max, 1}, {32 * SG, 1, 1},
                  {{"XT", x.dtype()}, {"YT", out_dtype}, {"O", O}, {"K", K}, {"SG", SG},
                   {"TOPK", topk}, {"SWIGLU", int(swiglu)}, {"GATHER", int(gather)}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Fused attn_gate + NAX 4-bit group-64 wo_ud projection for 1..16 rows (eliminates 48 attn_gate launches/step in offq4).
inline mlx::core::array inkling2_nax_affine4_gated(const mlx::core::array& att, const mlx::core::array& gate, const NaxAffine4& w) {
    namespace mx = mlx::core;
    const int H = att.shape(1), n = att.shape(2), HD = att.shape(3);
    if (att.ndim() != 4 || att.shape(0) != 1 || HD != 128 || H * HD != w.K || n < 1 || n > 16 || gate.shape() != mx::Shape{n, w.K})
        throw std::invalid_argument("inkling2_nax_affine4_gated shape");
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
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_nax_affine4_gated",
                                                {"att", "gate", "codes", "scales", "biases"}, {"y"}, src, nax_detail::header());
    return kernel({mx::astype(att, mx::bfloat16), mx::astype(gate, mx::bfloat16), w.codes, w.scales, w.biases},
                  {{n, w.O}}, {mx::bfloat16},
                  {groups * 32 * sg, 1, 1}, {32 * sg, 1, 1},
                  {{"O", w.O}, {"K", w.K}, {"MR", n}, {"SG", sg}, {"SPLIT", split}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

// Exact MXFP8 -> F32 dequantizer matching pack_mxfp8_nax / inkling2_nax_experts_mxfp8.
inline mlx::core::array inkling2_dequant_mxfp8_f32(const mlx::core::array& codes_u32, const mlx::core::array& scales_u8) {
    namespace mx = mlx::core;
    const int E = codes_u32.shape(0), O = codes_u32.shape(1), K = codes_u32.shape(2) * 4;
    static const char* src = R"METAL(
    const uint k = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    if (k >= uint(K)) return;
    const float s = as_type<float>(uint(scales[size_t(row) * (K / 32) + (k >> 5)]) << 23);
    out[size_t(row) * K + k] = float(E4M3H[bytes[size_t(row) * K + k]]) * s;
)METAL";
    static auto kernel = mx::fast::metal_kernel("tqllm_inkling2_dequant_mxfp8_f32", {"bytes", "scales"}, {"out"},
                                                src, nax_detail::header());
    return kernel({mx::contiguous(mx::view(codes_u32, mx::uint8)), mx::contiguous(scales_u8)},
                  {{E, O, K}}, {mx::float32},
                  {(K + 255) / 256 * 256, E * O, 1}, {256, 1, 1}, {{"K", K}},
                  std::nullopt, false, mx::Device(mx::Device::gpu))[0];
}

}  // namespace tqllm::mlx_backend
