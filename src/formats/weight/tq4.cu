#include "tq4_matvec.cuh"
#include "qwen2_kernels.cuh"
#include "qwen35_kernels.cuh"

namespace tqllm_cuda {
// ---- int8 tensor-core path (prototype): activations quantised per 128-group, expand() levels straight into mma.s8,
// one FP32 FMA per 128-group with (row scale x column scale). Sum order and the int8 activation step differ from the FP16
// path (not byte-identical: KLD-gated).
__global__ void tq4_xquant_k(const __half * xh, int8_t * xq, float * sx, int k, int ncols) {  // one warp per (col, group)
    const int col = blockIdx.x / (k / 128), grp = blockIdx.x % (k / 128), lane = threadIdx.x;
    const __half * src = xh + int64_t(col) * k + grp * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2 *>(src);
    const __half2 h0 = *reinterpret_cast<const __half2 *>(&raw.x), h1 = *reinterpret_cast<const __half2 *>(&raw.y);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    const float v[4] = {f0.x, f0.y, f1.x, f1.y};
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sq = mx / 127.f;
    uint32_t pk = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) pk |= (uint32_t(sq > 0.f ? __float2int_rn(v[j] / sq) : 0) & 0xFFu) << (8 * j);
    *reinterpret_cast<uint32_t *>(xq + int64_t(col) * k + grp * 128 + lane * 4) = pk;
    if (lane == 0) sx[col * (k / 128) + grp] = sq;
    if (ncols == 0) sx[0] = 0.f;  // keeps the parameter used
}

template <int MT, class OUT>
__global__ void __launch_bounds__(256, MT == 1 ? 4 : 2) tq4_matvec_i8_k(const uint8_t * w4, const __half * sc, const int8_t * xq, const float * sx,
                                                          OUT * y, int rows, int k, int nc, int ldy) {
    __shared__ float red[8][32][4 * MT];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int row0 = blockIdx.x * 16 * MT, nb = k / 32, ng = k / 128;
    float c[MT][4] = {};
    int ra[MT], rb[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) ra[m] = min(row0 + m * 16 + g, rows - 1), rb[m] = min(row0 + m * 16 + g + 8, rows - 1);
    const bool colg = g < nc, col0 = 2 * t < nc, col1 = 2 * t + 1 < nc;
    for (int s0 = warp * 4; s0 < nb; s0 += 32) {
        const int s = s0 + t, grp = s0 / 4;
        const bool ok = s < nb;
        uint4 xa = make_uint4(0, 0, 0, 0), xb = make_uint4(0, 0, 0, 0);
        if (ok && colg) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xq + int64_t(g) * k + int64_t(s) * 32);
            xa = __ldg(xp), xb = __ldg(xp + 1);
        }
        const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float sx0 = ok && col0 ? __ldg(sx + (2 * t) * ng + grp) : 0.f, sx1 = ok && col1 ? __ldg(sx + (2 * t + 1) * ng + grp) : 0.f;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            uint4 wa = make_uint4(0, 0, 0, 0), wb = make_uint4(0, 0, 0, 0);
            float swa = 0.f, swb = 0.f;
            if (ok) {
                wa = __ldg(reinterpret_cast<const uint4 *>(w4 + int64_t(ra[m]) * (k / 2) + int64_t(s) * 16));
                wb = __ldg(reinterpret_cast<const uint4 *>(w4 + int64_t(rb[m]) * (k / 2) + int64_t(s) * 16));
                swa = __half2float(sc[int64_t(ra[m]) * ng + grp]);
                swb = __half2float(sc[int64_t(rb[m]) * ng + grp]);
            }
            const uint32_t fw[4] = {wa.x, wa.y, wa.z, wa.w}, gw[4] = {wb.x, wb.y, wb.z, wb.w};
            int acc[4] = {0, 0, 0, 0};
#pragma unroll
            for (int u = 0; u < 4; ++u) {  // weights 8u..8u+7 of the lane's block: fields 2u (slots 4t..) and 2u+1 (slots 16+4t..)
                const uint32_t a0 = tq4k::expand(fw[u] & 0xFFFFu), a2 = tq4k::expand(fw[u] >> 16);
                const uint32_t a1 = tq4k::expand(gw[u] & 0xFFFFu), a3 = tq4k::expand(gw[u] >> 16);
                mma_s8(acc, a0, a1, a2, a3, xw[2 * u], xw[2 * u + 1]);
            }
            c[m][0] += float(acc[0]) * swa * sx0;
            c[m][1] += float(acc[1]) * swa * sx1;
            c[m][2] += float(acc[2]) * swb * sx0;
            c[m][3] += float(acc[3]) * swb * sx1;
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp][lane][4 * m + i] = c[m][i];
    __syncthreads();
    if (warp < MT) {
        const int m = warp;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w2 = 0; w2 < 8; ++w2)
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] += red[w2][lane][4 * m + i];
        const int n0 = 2 * t, n1 = n0 + 1, r = row0 + m * 16 + g;
        auto put = [&](int64_t i, float v2) {
            if constexpr (std::is_same_v<OUT, float>) y[i] = v2;
            else y[i] = __float2bfloat16_rn(v2);
        };
        if (r < rows) {
            if (n0 < nc) put(int64_t(n0) * ldy + r, v[0]);
            if (n1 < nc) put(int64_t(n1) * ldy + r, v[1]);
        }
        if (r + 8 < rows) {
            if (n0 < nc) put(int64_t(n0) * ldy + r + 8, v[2]);
            if (n1 < nc) put(int64_t(n1) * ldy + r + 8, v[3]);
        }
    }
}

void tq4_matvec_i8_bf16(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                        cudaStream_t s, int mt) {
    tqllm::require_mma("tq4_matvec_i8_bf16");
    if (k % 128 || ncols < 1 || ncols > 8) throw std::invalid_argument("tq4_matvec_i8: k % 128 == 0, 1..8 columns");
    static int8_t * xq = nullptr;
    static float * sx = nullptr;
    static size_t cap = 0;
    const size_t need = size_t(8) * k;
    if (need > cap) {  // prototype scratch (grown, never freed)
        if (xq) cudaFree(xq), cudaFree(sx);
        xq = nullptr, sx = nullptr, cap = 0;
        if (cudaMalloc(&xq, need) != cudaSuccess || cudaMalloc(&sx, need / 128 * 4) != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error("tq4_matvec_i8: scratch allocation failed");
        }
        cap = need;
    }
    tq4_xquant_k<<<ncols * (k / 128), 32, 0, s>>>(xh, xq, sx, k, ncols);
    if (mt == 1) tq4_matvec_i8_k<1, __nv_bfloat16><<<(rows + 15) / 16, 256, 0, s>>>(w4, sc, xq, sx, y, rows, k, ncols, rows);
    else tq4_matvec_i8_k<2, __nv_bfloat16><<<(rows + 31) / 32, 256, 0, s>>>(w4, sc, xq, sx, y, rows, k, ncols, rows);
}

__global__ void tq4_dequant_h_k(const uint8_t * w4, const __half * sc, __half * out, int64_t nfields) {
    const int64_t f = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // 4 weights
    if (f >= nfields) return;
    const uint32_t c = reinterpret_cast<const uint16_t *>(w4)[f];
    const uint32_t lv = tq4k::expand(c);
    const float s = __half2float(sc[f / 32]);
    __align__(8) __half v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __float2half_rn(float(int8_t(lv >> (8 * j))) * s);
    reinterpret_cast<uint2 *>(out)[f] = *reinterpret_cast<const uint2 *>(v);
}

__global__ void tq4b3_dequant_h_k(const uint8_t * w3, const __half * sc, __half * out, int64_t nfields, int k) {
    const int64_t f = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // 4 weights; 8 fields per 32-weight segment
    if (f >= nfields) return;
    const int nb = k / 32;
    const int64_t row = f / (k / 4), seg = (f % (k / 4)) / 8;
    const uint32_t * b = reinterpret_cast<const uint32_t *>(w3) + row * nb * 3 + seg;
    const uint32_t p[3] = {b[0], b[nb], b[2 * nb]};
    const int q = int(f % 8);  // codes 4q .. 4q + 3: nibble field q % 2 of TQ4-layout word q / 2
    const uint4 n = tq4k::nibbles3(p[0], p[1], p[2]);
    const uint32_t word = q / 2 == 0 ? n.x : q / 2 == 1 ? n.y : q / 2 == 2 ? n.z : n.w;
    const uint32_t c = (word >> (16 * (q % 2))) & 0xFFFFu;
    const uint32_t lv = tq4k::expand_b<3>(c);
    const float s = __half2float(sc[f / 32]);
    __align__(8) __half v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __float2half_rn(float(int8_t(lv >> (8 * j))) * s);
    reinterpret_cast<uint2 *>(out)[f] = *reinterpret_cast<const uint2 *>(v);
}

// xh[n] = R x[n] per 128 (x BF16), optionally x = bf16(x * rsqrt(sum(partial) / k + eps) * w) first. Warp per 128.
template <bool NORM>
__global__ void tq4_rotate_h_k(const __nv_bfloat16 * x, const float * w, const float * partial, int nparts, float eps,
                               __half * xh, int k) {
    const int col = blockIdx.y, lane = threadIdx.x % 32, grp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (grp * 128 >= k) return;
    float inv_s = 1.f;
    if constexpr (NORM) {
        float tt = 0.f;
        for (int i = lane; i < nparts; i += 32) tt += partial[col * nparts + i];
        for (int o = 16; o; o >>= 1) tt += __shfl_xor_sync(0xffffffffu, tt, o);
        inv_s = rsqrtf(tt / k + eps);
    }
    const int64_t base = int64_t(col) * k + grp * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float xv = __bfloat162float(x[base + j]);
        if constexpr (NORM) xv = __bfloat162float(__float2bfloat16_rn(xv * inv_s * w[grp * 128 + lane * 4 + j]));
        v[j] = ((tq4k::S1[lane / 8] >> ((lane * 4 + j) % 32)) & 1u) ? -xv : xv;
    }
    float a = v[0], b = v[1];
    v[0] = a + b, v[1] = a - b;
    a = v[2], b = v[3];
    v[2] = a + b, v[3] = a - b;
    a = v[0], b = v[2];
    v[0] = a + b, v[2] = a - b;
    a = v[1], b = v[3];
    v[1] = a + b, v[3] = a - b;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? other - v[j] : v[j] + other;
        }
#pragma unroll
    for (int j = 0; j < 4; ++j) xh[base + j] = __float2half_rn(v[j] * 0.08838834764831845f);
}

// Element op fused with the TQ4 128-point input rotation (same transform, signs and scaling as tq4_rotate_h_k):
// OP 1 swiglu (gu [n][2F] -> act), OP 2 attention sigmoid gate (o *= bf16(sigmoid(gate)), o written back),
// OP 3 swiglu on an FP16 gu (the prefill GEMM output, rounded to BF16 first: same values as OP 1 after h_to_bf16).
template <int OP>
__global__ void tq4_rot_op_k(const __nv_bfloat16 * a0, __nv_bfloat16 * o, int ts, int dim, __half * xh, int k) {
    const int col = blockIdx.y, lane = threadIdx.x % 32, grp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (grp * 128 >= k) return;
    const int64_t base = int64_t(col) * k + grp * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = grp * 128 + lane * 4 + j;
        float xv;
        if constexpr (OP == 1 || OP == 3) {
            float a, u;
            if constexpr (OP == 3) {
                const __half * gh = reinterpret_cast<const __half *>(a0);
                a = __bfloat162float(__float2bfloat16_rn(__half2float(gh[int64_t(col) * 2 * k + e])));
                u = __bfloat162float(__float2bfloat16_rn(__half2float(gh[int64_t(col) * 2 * k + k + e])));
            } else {
                a = __bfloat162float(a0[int64_t(col) * 2 * k + e]), u = __bfloat162float(a0[int64_t(col) * 2 * k + k + e]);
            }
            xv = __bfloat162float(__float2bfloat16_rn(a / (1.f + expf(-a)) * u));
        } else {
            const int h = e / dim, d = e % dim;
            const float g = __bfloat162float(a0[int64_t(col) * ts + int64_t(h) * 2 * dim + dim + d]);
            const float sg = __bfloat162float(__float2bfloat16_rn(1.f / (1.f + expf(-g))));
            const __nv_bfloat16 r = __float2bfloat16_rn(__bfloat162float(o[base + j]) * sg);
            o[base + j] = r;
            xv = __bfloat162float(r);
        }
        v[j] = ((tq4k::S1[lane / 8] >> ((lane * 4 + j) % 32)) & 1u) ? -xv : xv;
    }
    float a = v[0], b = v[1];
    v[0] = a + b, v[1] = a - b;
    a = v[2], b = v[3];
    v[2] = a + b, v[3] = a - b;
    a = v[0], b = v[2];
    v[0] = a + b, v[2] = a - b;
    a = v[1], b = v[3];
    v[1] = a + b, v[3] = a - b;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? other - v[j] : v[j] + other;
        }
#pragma unroll
    for (int j = 0; j < 4; ++j) xh[base + j] = __float2half_rn(v[j] * 0.08838834764831845f);
}

// Variants (tests / benches; the engine runs 0): 0 MT 2 (default), 1 MT 2 + prefetch, 2 MT 1, 3 MT 1 + prefetch, 4 MT 4,
// 5 MT 4 + prefetch, 6 MT 2 + weights-only prefetch, 7 MT 1 + weights-only prefetch, 8 MT 2 + two blocks per iteration
// (loads hoisted), 9 MT 1 + two blocks per iteration. All bit-identical per column (test tq4_matvec_variants in tests/quant.cu). MT 4 only up to 8 columns (the
// reduction buffer); wider calls fall back to MT 2 with the same prefetch setting.



// IQ4N (engine format 1008): IQ4_XS repacked to natural nibble order (byte j = weights 2j, 2j + 1) + its 8-byte record
// per 256 weights, on the 16-row split-K kernel; <= 16 columns. pf: 0 / 1 / 2 prefetch mode (same results).
template <class OUT>
static void iq4n_launch(const uint8_t * w, const uint8_t * rec, const __half * xh, OUT * y, int rows, int k, int ncols,
                        int pf, cudaStream_t s, int ldy) {
    tqllm::require_mma("iq4n_launch");
    if (ncols < 1 || ncols > 16) throw std::invalid_argument("iq4n_matvec: 1..16 columns");
    if (k % 256) throw std::invalid_argument("iq4n_matvec: k must be a multiple of 256");
    if (ldy <= 0) ldy = rows;
    const auto * w32 = reinterpret_cast<const uint32_t *>(w);
    const auto * sc = reinterpret_cast<const __half *>(rec);
    const int grid = (rows + 15) / 16;
    auto go = [&](auto ncol_c, auto pf_c) {
        constexpr int NC = decltype(ncol_c)::value, P = decltype(pf_c)::value;
        tq3b_matvec_h_k<NC, OUT, P, 1, false, 14><<<grid, 256, 0, s>>>(w32, sc, xh, y, rows, k, ncols, ldy);
    };
    auto by_pf = [&](auto ncol_c) {
        if (pf == 2) go(ncol_c, std::integral_constant<int, 2>{});
        else if (pf == 1) go(ncol_c, std::integral_constant<int, 1>{});
        else go(ncol_c, std::integral_constant<int, 0>{});
    };
    if (ncols <= 8) by_pf(std::integral_constant<int, 8>{});
    else by_pf(std::integral_constant<int, 16>{});
}
void iq4n_matvec_bf16(const uint8_t * w, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                      int ncols, int pf, cudaStream_t s, int ldy) {
    iq4n_launch(w, rec, xh, y, rows, k, ncols, pf, s, ldy);
}
void iq4n_matvec(const uint8_t * w, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols, int pf,
                 cudaStream_t s) {
    iq4n_launch(w, rec, xh, y, rows, k, ncols, pf, s, rows);
}
// IQ4L (engine format 1009): IQ4_NL in natural nibble order (16 B per 32 weights) + one FP16 scale per 32 weights, on the
// 16-row split-K kernel; <= 16 columns. pf: 0 / 1 / 2 prefetch mode (same results).
template <class OUT>
static void iq4l_launch(const uint8_t * w, const __half * sc, const __half * xh, OUT * y, int rows, int k, int ncols, int pf,
                        cudaStream_t s, int ldy) {
    tqllm::require_mma("iq4l_launch");
    if (ncols < 1 || ncols > 16) throw std::invalid_argument("iq4l_matvec: 1..16 columns");
    if (k % 128) throw std::invalid_argument("iq4l_matvec: k must be a multiple of 128");
    if (ldy <= 0) ldy = rows;
    const auto * w32 = reinterpret_cast<const uint32_t *>(w);
    const int grid = (rows + 15) / 16;
    auto go = [&](auto ncol_c, auto pf_c) {
        constexpr int NC = decltype(ncol_c)::value, P = decltype(pf_c)::value;
        tq3b_matvec_h_k<NC, OUT, P, 1, false, 15><<<grid, 256, 0, s>>>(w32, sc, xh, y, rows, k, ncols, ldy);
    };
    auto by_pf = [&](auto ncol_c) {
        if (pf == 2) go(ncol_c, std::integral_constant<int, 2>{});
        else if (pf == 1) go(ncol_c, std::integral_constant<int, 1>{});
        else go(ncol_c, std::integral_constant<int, 0>{});
    };
    if (ncols <= 8) by_pf(std::integral_constant<int, 8>{});
    else by_pf(std::integral_constant<int, 16>{});
}
void iq4l_matvec_bf16(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                      int pf, cudaStream_t s, int ldy) {
    iq4l_launch(w, sc, xh, y, rows, k, ncols, pf, s, ldy);
}
void iq4l_matvec(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, int pf,
                 cudaStream_t s) {
    iq4l_launch(w, sc, xh, y, rows, k, ncols, pf, s, rows);
}
// IQ3 (engine format 1006, IQ3_S: 12 B per 32 weights + 16 B record per 256) on the 16-row split-K kernel, <= 16 columns
template <class OUT>
static void iq3s_launch(const uint8_t * w, const uint8_t * rec, const __half * xh, OUT * y, int rows, int k, int ncols,
                        int pf, cudaStream_t s, int ldy) {
    if (!tqllm::has_mma_m16n8()) return volta::kq_gemv(4, w, rec, xh, y, rows, k, ncols, s, ldy);  // same IQ3_S layout (u4h 4)
    if (ncols < 1 || ncols > 16) throw std::invalid_argument("iq3_matvec_split: 1..16 columns");
    if (k % 256) throw std::invalid_argument("iq3_matvec_split: k must be a multiple of 256");
    if (ldy <= 0) ldy = rows;
    const auto * w32 = reinterpret_cast<const uint32_t *>(w);
    const auto * sc = reinterpret_cast<const __half *>(rec);
    const int grid = (rows + 15) / 16;
    auto go = [&](auto ncol_c, auto pf_c) {
        constexpr int NC = decltype(ncol_c)::value, P = decltype(pf_c)::value;
        tq3b_matvec_h_k<NC, OUT, P, 1, false, 21><<<grid, 256, 0, s>>>(w32, sc, xh, y, rows, k, ncols, ldy);
    };
    auto by_pf = [&](auto ncol_c) {
        if (pf == 2) go(ncol_c, std::integral_constant<int, 2>{});
        else if (pf == 1) go(ncol_c, std::integral_constant<int, 1>{});
        else go(ncol_c, std::integral_constant<int, 0>{});
    };
    if (ncols <= 8) by_pf(std::integral_constant<int, 8>{});
    else by_pf(std::integral_constant<int, 16>{});
}
void iq3_matvec_split_bf16(const uint8_t * w, const uint8_t * rec, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                           int ncols, int pf, cudaStream_t s, int ldy) {
    iq3s_launch(w, rec, xh, y, rows, k, ncols, pf, s, ldy);
}
void iq3_matvec_split(const uint8_t * w, const uint8_t * rec, const __half * xh, float * y, int rows, int k, int ncols,
                      int pf, cudaStream_t s) {
    iq3s_launch(w, rec, xh, y, rows, k, ncols, pf, s, rows);
}

// dequantise IQ4N to FP16 [rows][k] (prefill GEMM operand); one thread per 16-weight group, two 16-byte stores
__global__ void iq4n_dequant_h_k(const uint8_t * w, const uint8_t * rec, __half * out, int64_t ngroups, int k) {
    const int64_t gi = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gi >= ngroups) return;
    const int64_t blk = gi / 2;
    const int h = int(gi % 2), nb = k / 32;
    const int64_t row = blk / nb;
    const int b = int(blk % nb);
    const __half sc = tq4k::iq4_scale(rec + (row * (nb / 8) + b / 8) * 8, b % 8);
    const uint2 q = *reinterpret_cast<const uint2 *>(w + blk * 16 + h * 8);
    const uint32_t qw[2] = {q.x, q.y};
    __align__(16) __half v[16];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t lv = tq4k::iq4_levels((u & 1) ? qw[u / 2] >> 16 : qw[u / 2]);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[4 * u + e] = __hmul(__int2half_rn(int((lv >> (8 * e)) & 0xFF) - 128), sc);
    }
    reinterpret_cast<uint4 *>(out)[gi * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[gi * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}
void iq4n_dequant_h(const uint8_t * w, const uint8_t * rec, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t n = int64_t(rows) * (k / 16);
    iq4n_dequant_h_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(w, rec, out, n, k);
}

// The 16 FP16 weights of group gi exactly as iq4n_dequant_h_k writes them.
__device__ __forceinline__ void iq4n_group_h(const uint8_t * w, const uint8_t * rec, int64_t gi, int k, __half (&v)[16]) {
    const int64_t blk = gi / 2;
    const int h = int(gi % 2), nb = k / 32;
    const int64_t row = blk / nb;
    const int b = int(blk % nb);
    const __half sc = tq4k::iq4_scale(rec + (row * (nb / 8) + b / 8) * 8, b % 8);
    const uint2 q = *reinterpret_cast<const uint2 *>(w + blk * 16 + h * 8);
    const uint32_t qw[2] = {q.x, q.y};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t lv = tq4k::iq4_levels((u & 1) ? qw[u / 2] >> 16 : qw[u / 2]);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[4 * u + e] = __hmul(__int2half_rn(int((lv >> (8 * e)) & 0xFF) - 128), sc);
    }
}

// IQ4N straight to int8 [rows][k] for the int8 prefill GEMM, one block per row: the row scale amax/127 of the FP16 row
// iq4n_dequant_h writes (1 for a zero row), then the values int8_quant_rows makes of that row - the same int8 operand and
// scales as dequant_h + int8_quant_rows, without the FP16 round trip (the second pass re-reads the row from L1/L2).
// cm (k floats, optional): the FP16 values times cm[column] first (SmoothQuant column scales).
template <bool CM>
__global__ void __launch_bounds__(64) iq4n_dequant_i8_k(const uint8_t * w, const uint8_t * rec, int k, int8_t * out, float * scale,
                                                        const float * cm) {
    // 64 threads per row: 5120 / 17408 columns are 320 / 1088 groups of 16, a multiple of 64 (no idle second pass)
    const int64_t r = blockIdx.x, g0 = r * (k / 16);
    const int ng = k / 16;
    auto group = [&](int g, float (&f)[16]) {
        __half v[16];
        iq4n_group_h(w, rec, g0 + g, k, v);
        if constexpr (CM) {
            const float4 * c4 = reinterpret_cast<const float4 *>(cm + g * 16);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 c = __ldg(c4 + q);
                f[4 * q] = __half2float(v[4 * q]) * c.x;
                f[4 * q + 1] = __half2float(v[4 * q + 1]) * c.y;
                f[4 * q + 2] = __half2float(v[4 * q + 2]) * c.z;
                f[4 * q + 3] = __half2float(v[4 * q + 3]) * c.w;
            }
        } else {
#pragma unroll
            for (int e = 0; e < 16; ++e) f[e] = __half2float(v[e]);
        }
    };
    float m = 0.f;
    for (int g = threadIdx.x; g < ng; g += 64) {
        float f[16];
        group(g, f);
#pragma unroll
        for (int e = 0; e < 16; ++e) m = fmaxf(m, fabsf(f[e]));
    }
    __shared__ float red[2];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = fmaxf(red[0], red[1]);
    const float sc = m > 0.f ? m / 127.f : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) scale[r] = sc;
    for (int g = threadIdx.x; g < ng; g += 64) {
        float f[16];
        group(g, f);
        __align__(16) int8_t q[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) q[e] = int8_t(__float2int_rn(fminf(fmaxf(f[e] * inv, -127.f), 127.f)));
        reinterpret_cast<uint4 *>(out)[g0 + g] = *reinterpret_cast<const uint4 *>(q);
    }
}
void iq4n_dequant_i8(const uint8_t * w, const uint8_t * rec, int8_t * out, float * scale, int rows, int k, cudaStream_t s,
                     const float * cm) {
    if (rows < 1) return;
    if (cm) iq4n_dequant_i8_k<true><<<rows, 64, 0, s>>>(w, rec, k, out, scale, cm);
    else iq4n_dequant_i8_k<false><<<rows, 64, 0, s>>>(w, rec, k, out, scale, nullptr);
}

// dequantise IQ4L to FP16 [rows][k]; one thread per 16-weight group, two 16-byte stores
__global__ void iq4l_dequant_h_k(const uint8_t * w, const __half * sc, __half * out, int64_t ngroups) {
    const int64_t gi = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gi >= ngroups) return;
    const int64_t blk = gi / 2;
    const int h = int(gi % 2);
    const __half d = sc[blk];
    const uint2 q = *reinterpret_cast<const uint2 *>(w + blk * 16 + h * 8);
    const uint32_t qw[2] = {q.x, q.y};
    __align__(16) __half v[16];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t lv = tq4k::iq4_levels((u & 1) ? qw[u / 2] >> 16 : qw[u / 2]);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[4 * u + e] = __hmul(__int2half_rn(int((lv >> (8 * e)) & 0xFF) - 128), d);
    }
    reinterpret_cast<uint4 *>(out)[gi * 2] = reinterpret_cast<const uint4 *>(v)[0];
    reinterpret_cast<uint4 *>(out)[gi * 2 + 1] = reinterpret_cast<const uint4 *>(v)[1];
}
void iq4l_dequant_h(const uint8_t * w, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t n = int64_t(rows) * (k / 16);
    iq4l_dequant_h_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(w, sc, out, n);
}

void tq4b3_dequant_h(const uint8_t * w3, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t nf = int64_t(rows) * k / 4;
    tq4b3_dequant_h_k<<<unsigned((nf + 255) / 256), 256, 0, s>>>(w3, sc, out, nf, k);
}
void tq4_dequant_h(const uint8_t * w4, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t nf = int64_t(rows) * k / 4;
    tq4_dequant_h_k<<<unsigned((nf + 255) / 256), 256, 0, s>>>(w4, sc, out, nf);
}
void tq4_rotate_h(const __nv_bfloat16 * x, __half * xh, int k, int ncols, cudaStream_t s) {
    tq4_rotate_h_k<false><<<dim3((k / 128 + 7) / 8, ncols), 256, 0, s>>>(x, nullptr, nullptr, 0, 0.f, xh, k);
}
void tq4_swiglu_rot_h(const __nv_bfloat16 * gu, int n, int F, __half * xh, cudaStream_t s) {
    if (F % 128) throw std::invalid_argument("tq4_swiglu_rot_h: F % 128");
    tq4_rot_op_k<1><<<dim3((F / 128 + 7) / 8, n), 256, 0, s>>>(gu, nullptr, 0, 0, xh, F);
}
void tq4_swiglu_rot_from_h(const __half * gu, int n, int F, __half * xh, cudaStream_t s) {
    if (F % 128) throw std::invalid_argument("tq4_swiglu_rot_from_h: F % 128");
    tq4_rot_op_k<3><<<dim3((F / 128 + 7) / 8, n), 256, 0, s>>>(reinterpret_cast<const __nv_bfloat16 *>(gu), nullptr, 0, 0,
                                                                  xh, F);
}
void tq4_sigmoid_gate_rot_h(__nv_bfloat16 * o, const __nv_bfloat16 * qg0, int ts, int n, int heads, int dim, __half * xh,
                            cudaStream_t s) {
    if ((heads * dim) % 128) throw std::invalid_argument("tq4_sigmoid_gate_rot_h: heads * dim % 128");
    tq4_rot_op_k<2><<<dim3((heads * dim / 128 + 7) / 8, n), 256, 0, s>>>(qg0, o, ts, dim, xh, heads * dim);
}
void tq4_norm_rotate_h(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, __half * xh, int k,
                       int ncols, cudaStream_t s) {
    tq4_rotate_h_k<true><<<dim3((k / 128 + 7) / 8, ncols), 256, 0, s>>>(x, w, partial, (k + 255) / 256, eps, xh, k);
}


// ---- Prefill GEMM on TQ4 / TQ3 weights without an FP16 copy of the matrix ----
// y[c][r] (row stride ldy) = sum_k W[r][k] xh[c][k] for c < n. A CTA owns 128 rows x 64 columns and walks K one quant
// block (128 weights) at a time: the raw codes are decoded with their scale straight into shared memory (W = level * s
// rounded to FP16, the values tq4_dequant_h writes), the activations are staged next to them, and 8 warps run
// mma.m16n8k16 with FP16 accumulation inside the block and FP32 accumulation across blocks. The next block's codes and
// activations are loaded into registers while the current one computes. Replaces dequant + cuBLAS, which writes and
// reads back an FP16 copy of every weight per prefill chunk.
namespace tqg {
constexpr int BM = 128, BN = 64, BK = 128, LDS = BK + 8;  // LDS: padded row (halves) -> conflict-free fragment loads
constexpr size_t kSmem = size_t(BM + BN) * LDS * sizeof(__half);
__device__ __forceinline__ void mma16816(uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    tqllm_dev::mma_f16acc_k16r(d[0], d[1], a[0], a[1], a[2], a[3], b[0], b[1]);
}
// 8 int8 levels (two expand() words) times the block scale -> 8 halves
__device__ __forceinline__ uint4 levels_to_h(uint32_t lv0, uint32_t lv1, float s) {
    __align__(16) __half v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __float2half_rn(float(int8_t(lv0 >> (8 * j))) * s);
        v[4 + j] = __float2half_rn(float(int8_t(lv1 >> (8 * j))) * s);
    }
    return *reinterpret_cast<const uint4 *>(v);
}
}  // namespace tqg

// BITS 4: w = codes [rows][k / 2] (nibble j of a 16-bit field = weight j). BITS 3: w = planes [rows][A0 | A1 | C][k / 32].
template <int BITS>
__global__ void __launch_bounds__(256) tq_gemm_h_k(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y,
                                                   int rows, int k, int n, int ldy) {
    using namespace tqg;
    extern __shared__ __align__(16) __half smem[];
    __half * Ws = smem;               // [BM][LDS]
    __half * Xs = smem + BM * LDS;    // [BN][LDS]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, nb128 = k / BK;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    // per-thread load slots: W - two (row, 32-weight segment) pairs; X - four 8-half pieces
    uint4 wraw[2]; uint32_t w3raw[2][3]; uint4 xraw[4]; float wsc[2];
    auto load = [&](int kb) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + 256 * j, r = u >> 2, seg = u & 3, row = m0 + r;
            wsc[j] = row < rows ? __half2float(sc[size_t(row) * nb128 + kb]) : 0.f;
            if constexpr (BITS == 4) {
                wraw[j] = row < rows ? __ldg(reinterpret_cast<const uint4 *>(w + size_t(row) * (k / 2) + size_t(kb) * 64) + seg)
                                     : make_uint4(0, 0, 0, 0);
            } else {
                const int nb = k / 32;
                const uint32_t * p = reinterpret_cast<const uint32_t *>(w) + size_t(row) * nb * 3 + kb * 4 + seg;
#pragma unroll
                for (int pl = 0; pl < 3; ++pl) w3raw[j][pl] = row < rows ? __ldg(p + pl * nb) : 0u;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + 256 * j, c = u >> 4, part = u & 15, col = n0 + c;
            xraw[j] = col < n ? __ldg(reinterpret_cast<const uint4 *>(xh + size_t(col) * k + size_t(kb) * BK) + part)
                              : make_uint4(0, 0, 0, 0);
        }
    };
    auto store = [&] {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + 256 * j, r = u >> 2, seg = u & 3;
            uint4 words;  // 32 weights as 4 words of 8 nibbles (TQ4 layout)
            if constexpr (BITS == 4) words = wraw[j];
            else words = tq4k::nibbles3(w3raw[j][0], w3raw[j][1], w3raw[j][2]);
            const uint32_t wd[4] = {words.x, words.y, words.z, words.w};
            uint4 * dst = reinterpret_cast<uint4 *>(Ws + r * LDS + seg * 32);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t lo = BITS == 4 ? tq4k::expand(wd[q] & 0xFFFFu) : tq4k::expand_b<3>(wd[q] & 0xFFFFu);
                const uint32_t hi = BITS == 4 ? tq4k::expand(wd[q] >> 16) : tq4k::expand_b<3>(wd[q] >> 16);
                dst[q] = levels_to_h(lo, hi, wsc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + 256 * j, c = u >> 4, part = u & 15;
            *reinterpret_cast<uint4 *>(Xs + c * LDS + part * 8) = xraw[j];
        }
    };
    float acc[2][4][4] = {};
    load(0);
    for (int kb = 0; kb < nb128; ++kb) {
        __syncthreads();
        store();
        __syncthreads();
        if (kb + 1 < nb128) load(kb + 1);  // overlaps the MMAs below
        uint32_t hacc[2][4][2] = {};
#pragma unroll
        for (int k16 = 0; k16 < BK; k16 += 16) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const __half * base = Ws + (wm + mi * 16 + g) * LDS + k16 + 2 * t;
                a[mi][0] = *reinterpret_cast<const uint32_t *>(base);
                a[mi][1] = *reinterpret_cast<const uint32_t *>(base + 8 * LDS);
                a[mi][2] = *reinterpret_cast<const uint32_t *>(base + 8);
                a[mi][3] = *reinterpret_cast<const uint32_t *>(base + 8 * LDS + 8);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const __half * base = Xs + (wn + ni * 8 + g) * LDS + k16 + 2 * t;
                b[ni][0] = *reinterpret_cast<const uint32_t *>(base);
                b[ni][1] = *reinterpret_cast<const uint32_t *>(base + 8);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) tqg::mma16816(hacc[mi][ni], a[mi], b[ni]);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[mi][ni][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2 *>(&hacc[mi][ni][1]));
                acc[mi][ni][0] += lo.x; acc[mi][ni][1] += lo.y; acc[mi][ni][2] += hi.x; acc[mi][ni][3] += hi.y;
            }
    }
    // C fragment: (row g, cols 2t, 2t + 1) and (row g + 8, same cols)
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int r0 = m0 + wm + mi * 16 + g, c0 = n0 + wn + ni * 8 + 2 * t;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + 8 * h;
                if (r >= rows) continue;
                if (c0 < n) y[size_t(c0) * ldy + r] = __float2bfloat16_rn(acc[mi][ni][2 * h]);
                if (c0 + 1 < n) y[size_t(c0 + 1) * ldy + r] = __float2bfloat16_rn(acc[mi][ni][2 * h + 1]);
            }
        }
}

template <int BITS>
static void tq_gemm_h(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n,
                      int ldy, cudaStream_t s) {
    if (k % 128 || n < 1 || rows < 1) throw std::invalid_argument("tq_gemm_h: k % 128 == 0, n >= 1");
    if (!tqllm::has_mma_m16n8()) {  // no tensor-core GEMM on Volta (has_gemm() is false there): the SIMT matvec, 8 columns per pass
        volta::tq_gemv(BITS, w, sc, xh, y, rows, k, n, s, ldy);
        return;
    }
    static bool attr = false;
    if (!attr) {
        tqllm_dev::set_dyn_smem(tq_gemm_h_k<BITS>, int(tqg::kSmem), "tq_gemm_h_k<BITS>");
        attr = true;
    }
    const dim3 grid(unsigned((rows + tqg::BM - 1) / tqg::BM), unsigned((n + tqg::BN - 1) / tqg::BN));
    tq_gemm_h_k<BITS><<<grid, 256, tqg::kSmem, s>>>(w, sc, xh, y, rows, k, n, ldy);
}
void tq4_gemm_h(const uint8_t * w4, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                cudaStream_t s) { tq_gemm_h<4>(w4, sc, xh, y, rows, k, n, ldy, s); }
void tq4b3_gemm_h(const uint8_t * w3, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                  cudaStream_t s) { tq_gemm_h<3>(w3, sc, xh, y, rows, k, n, ldy, s); }
}  // namespace tqllm_cuda
