// TQT weight format kernels (host side src/formats/weight/tqt.cpp; format: docs/reference/formats.md, "TQT").
//
// TQT = a tail-biting bitshift-trellis code (QTIP-style, V = 2 weights per 8-bit step, 18-bit window) in TQ4's rotated
// basis. Per 128 weights of a row: one FP16 scale + 64 stream bytes B_0..B_63. Weight pair p (weights 2p, 2p+1) reads
// the 18-bit window w = (B_p | B_{p+1} << 8 | B_{p+2} << 16) & 0x3FFFF (byte indices mod 64: the stream wraps inside the
// block) and decodes it with the table-free code "c2" (tag tqt-c2-v1):
//   x = (w * 0x9E3779B1 + 0x7F4A7C15) << 14;  y = rotl(x, 16);  z = y * 0x2C1B3C6D + 0x9E3779B9;
//   z2 = z * 0x297A2D39 + 0x7F4A7C15;  h(v) = (v & 0x8FFF8FFF) ^ 0x3B603B60 (two FP16);
//   (weight 2p, weight 2p+1) = FP16x2 h(z) + h(z2) (round to nearest), times the scale.
// The low 16 bits are weight 2p. The encoder (tools/convert/qwen35/tqt.py) is a Viterbi search over the 1024-state trellis.
//
// Device layout (tqt.cpp load): codes [rows][k / 32] uint4 (16 stream bytes = 16 pairs per 32-weight segment, k / 2 bytes
// per row, as TQ4) and scales [rows][k / 128] FP16, so a row range is a matrix of its own (row_bytes / aux_row_bytes).
// A segment's last two pairs read the first two bytes of the next segment of the same block (the first after the last).
//
// Matvec: the TQV-12 kernel skeleton (tqv.cu): CTA = 8 warps on 16 x MT rows, the 4 lanes of a quad take the 4 segments
// of one 128-weight block (the next segment's first word by an L1-hit load), MMA u takes pairs 2u, 2u+1 of each lane's
// segment for rows g and g + 8; the per-128 scale multiplies the FP32 MMA partials once per step. Per row and column the
// k split, MMA order and 8-warp reduction do not depend on MT, PF, the grid or the column count: the same numbers in
// every configuration (tests/tqt_format.cu). No table: the decode is 7 integer ops and one FP16x2 add per pair.
#include "common.cuh"
#include "device_caps.hpp"
#include "quant_kernels.cuh"
#include "tqt_decode.cuh"
#include "volta_trellis.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {
using namespace tqllm_dev;

namespace {
template <int KB>
struct TqtSeg {
    uint32_t e[KB == 8 ? 5 : 4];
};

template <int KB>
__device__ __forceinline__ TqtSeg<KB> tqt_load_seg_idx(const void * w, int64_t seg_idx) {
    TqtSeg<KB> s;
    const int64_t nx_idx = (seg_idx & ~int64_t(3)) | ((seg_idx + 1) & 3);
    if constexpr (KB == 8) {
        const uint4 * w4 = static_cast<const uint4 *>(w);
        const uint4 v = __ldg(w4 + seg_idx);
        s.e[0] = v.x;
        s.e[1] = v.y;
        s.e[2] = v.z;
        s.e[3] = v.w;
        s.e[4] = __ldg(reinterpret_cast<const uint32_t *>(w4 + nx_idx));
    } else {
        static_assert(KB == 6, "TQT dense supports KB=8 or KB=6");
        const uint32_t * w3 = static_cast<const uint32_t *>(w);
        const int64_t b0 = seg_idx * 3;
        s.e[0] = __ldg(w3 + b0);
        s.e[1] = __ldg(w3 + b0 + 1);
        s.e[2] = __ldg(w3 + b0 + 2);
        s.e[3] = __ldg(w3 + nx_idx * 3);
    }
    return s;
}

template <int KB>
__device__ __forceinline__ uint32_t tqt_seg_pair(const TqtSeg<KB> & s, int p) {
    if constexpr (KB == 8) {
        return tqtk::pair(s.e, p);
    } else {
        const int o = 6 * p, i = o >> 5, sh = o & 31;
        return tqtk::pair_win(sh == 0 ? s.e[i] : __funnelshift_r(s.e[i], s.e[i + 1], sh));
    }
}

template <int KB>
__device__ __forceinline__ void tqt_segment_h(const TqtSeg<KB> & seg, __half s, __half (&o)[32]) {
    const __half2 s2 = __half2half2(s);
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const uint32_t h = tqllm_dev::hmul2u(tqt_seg_pair<KB>(seg, p), *reinterpret_cast<const uint32_t *>(&s2));
        o[2 * p] = __ushort_as_half((unsigned short)(h & 0xFFFFu));
        o[2 * p + 1] = __ushort_as_half((unsigned short)(h >> 16));
    }
}
}  // namespace

// y[n][r] (row stride ldy) = sum_k W[r][k] xh[n][k]; NCOL 8 / 16 column capacity, nc <= NCOL present.
// Grid: any number of CTAs; each loops over the 16 x MT row tiles blockIdx.x, + gridDim.x, ... (persistent when the grid
// is smaller than the tile count). L1: the same code as a second instance that prefers L1 over shared memory (prefer_l1,
// 5-8 columns); the carveout is per function, so 1-column decode keeps the driver default on the plain instance.
template <int KB, int NCOL, int MT, int PF, class OUT, bool L1 = false>
__global__ void __launch_bounds__(256, (MT == 1 && PF == 0) ? 3 : 2) tqt_matvec_k(const void * __restrict__ w, const __half * __restrict__ sc,
                                                         const __half * __restrict__ xh, OUT * __restrict__ y, int rows,
                                                         int k, int nc, int ldy) {
    constexpr int NACC = NCOL > 8 ? 8 : 4;
    __shared__ float red[8][32][MT * NACC];

    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int nb = k / 32, ng = k / 128;
    const int ntiles = (rows + 16 * MT - 1) / (16 * MT);
    // nx: the first word of the next segment of the block (another lane's load: an L1 hit). A quad shuffle instead
    // costs 5-10 % here: in this library's relocatable-device-code build the shuffle's divergent-warp fallback is a call
    // and the kernel needs 24 more registers.
    struct Q { TqtSeg<KB> q[MT][2]; float s[MT][2]; };
    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int row0 = tile * 16 * MT;
        int rr[MT][2];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) rr[m][h] = min(row0 + 16 * m + g + 8 * h, rows - 1);
        float c[MT][NACC] = {};
        auto loadq = [&](int b, Q & q) {
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int64_t r = rr[m][h];
                    q.q[m][h] = tqt_load_seg_idx<KB>(w, r * nb + b);
                    q.s[m][h] = __half2float(sc[r * ng + b / 4]);
                }
        };
        auto step_mt1 = [&](const Q & cur, int b) {
            float tmp[NACC] = {};
            const TqtSeg<KB> & qa = cur.q[0][0], & qb = cur.q[0][1];
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(g) * k + int64_t(b) * 32);
            const uint4 * xp2 = reinterpret_cast<const uint4 *>(xh + int64_t(g + 8) * k + int64_t(b) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x0 = g < nc ? __ldg(&xp[i]) : make_uint4(0, 0, 0, 0);
                uint4 x1 = make_uint4(0, 0, 0, 0);
                if constexpr (NCOL > 8) {
                    if (g + 8 < nc) x1 = __ldg(&xp2[i]);
                }
                {
                    const int u = 2 * i;
                    const uint32_t a01 = tqt_seg_pair<KB>(qa, 2 * u), a23 = tqt_seg_pair<KB>(qa, 2 * u + 1);
                    const uint32_t b01 = tqt_seg_pair<KB>(qb, 2 * u), b23 = tqt_seg_pair<KB>(qb, 2 * u + 1);
                    mma_f16(tmp, a01, b01, a23, b23, x0.x, x0.y);
                    if constexpr (NCOL > 8) mma_f16(tmp + 4, a01, b01, a23, b23, x1.x, x1.y);
                }
                {
                    const int u = 2 * i + 1;
                    const uint32_t a01 = tqt_seg_pair<KB>(qa, 2 * u), a23 = tqt_seg_pair<KB>(qa, 2 * u + 1);
                    const uint32_t b01 = tqt_seg_pair<KB>(qb, 2 * u), b23 = tqt_seg_pair<KB>(qb, 2 * u + 1);
                    mma_f16(tmp, a01, b01, a23, b23, x0.z, x0.w);
                    if constexpr (NCOL > 8) mma_f16(tmp + 4, a01, b01, a23, b23, x1.z, x1.w);
                }
            }
#pragma unroll
            for (int hh = 0; hh < NACC / 4; ++hh) {
                c[0][4 * hh + 0] = fmaf(cur.s[0][0], tmp[4 * hh + 0], c[0][4 * hh + 0]);
                c[0][4 * hh + 1] = fmaf(cur.s[0][0], tmp[4 * hh + 1], c[0][4 * hh + 1]);
                c[0][4 * hh + 2] = fmaf(cur.s[0][1], tmp[4 * hh + 2], c[0][4 * hh + 2]);
                c[0][4 * hh + 3] = fmaf(cur.s[0][1], tmp[4 * hh + 3], c[0][4 * hh + 3]);
            }
        };
        auto step_mt2 = [&](const Q & cur, int b) {
            float tmp0[NACC] = {};
            float tmp1[NACC] = {};
            const TqtSeg<KB> & qa0 = cur.q[0][0], & qb0 = cur.q[0][1];
            const TqtSeg<KB> & qa1 = cur.q[1][0], & qb1 = cur.q[1][1];
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(g) * k + int64_t(b) * 32);
            const uint4 * xp2 = reinterpret_cast<const uint4 *>(xh + int64_t(g + 8) * k + int64_t(b) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 x0 = g < nc ? __ldg(&xp[i]) : make_uint4(0, 0, 0, 0);
                uint4 x1 = make_uint4(0, 0, 0, 0);
                if constexpr (NCOL > 8) {
                    if (g + 8 < nc) x1 = __ldg(&xp2[i]);
                }
                {
                    const int u = 2 * i;
                    const uint32_t a01 = tqt_seg_pair<KB>(qa0, 2 * u), a23 = tqt_seg_pair<KB>(qa0, 2 * u + 1);
                    const uint32_t b01 = tqt_seg_pair<KB>(qb0, 2 * u), b23 = tqt_seg_pair<KB>(qb0, 2 * u + 1);
                    mma_f16(tmp0, a01, b01, a23, b23, x0.x, x0.y);
                    if constexpr (NCOL > 8) mma_f16(tmp0 + 4, a01, b01, a23, b23, x1.x, x1.y);
                    const uint32_t c01 = tqt_seg_pair<KB>(qa1, 2 * u), c23 = tqt_seg_pair<KB>(qa1, 2 * u + 1);
                    const uint32_t d01 = tqt_seg_pair<KB>(qb1, 2 * u), d23 = tqt_seg_pair<KB>(qb1, 2 * u + 1);
                    mma_f16(tmp1, c01, d01, c23, d23, x0.x, x0.y);
                    if constexpr (NCOL > 8) mma_f16(tmp1 + 4, c01, d01, c23, d23, x1.x, x1.y);
                }
                {
                    const int u = 2 * i + 1;
                    const uint32_t a01 = tqt_seg_pair<KB>(qa0, 2 * u), a23 = tqt_seg_pair<KB>(qa0, 2 * u + 1);
                    const uint32_t b01 = tqt_seg_pair<KB>(qb0, 2 * u), b23 = tqt_seg_pair<KB>(qb0, 2 * u + 1);
                    mma_f16(tmp0, a01, b01, a23, b23, x0.z, x0.w);
                    if constexpr (NCOL > 8) mma_f16(tmp0 + 4, a01, b01, a23, b23, x1.z, x1.w);
                    const uint32_t c01 = tqt_seg_pair<KB>(qa1, 2 * u), c23 = tqt_seg_pair<KB>(qa1, 2 * u + 1);
                    const uint32_t d01 = tqt_seg_pair<KB>(qb1, 2 * u), d23 = tqt_seg_pair<KB>(qb1, 2 * u + 1);
                    mma_f16(tmp1, c01, d01, c23, d23, x0.z, x0.w);
                    if constexpr (NCOL > 8) mma_f16(tmp1 + 4, c01, d01, c23, d23, x1.z, x1.w);
                }
            }
#pragma unroll
            for (int hh = 0; hh < NACC / 4; ++hh) {
                c[0][4 * hh + 0] = fmaf(cur.s[0][0], tmp0[4 * hh + 0], c[0][4 * hh + 0]);
                c[0][4 * hh + 1] = fmaf(cur.s[0][0], tmp0[4 * hh + 1], c[0][4 * hh + 1]);
                c[0][4 * hh + 2] = fmaf(cur.s[0][1], tmp0[4 * hh + 2], c[0][4 * hh + 2]);
                c[0][4 * hh + 3] = fmaf(cur.s[0][1], tmp0[4 * hh + 3], c[0][4 * hh + 3]);
                c[1][4 * hh + 0] = fmaf(cur.s[1][0], tmp1[4 * hh + 0], c[1][4 * hh + 0]);
                c[1][4 * hh + 1] = fmaf(cur.s[1][0], tmp1[4 * hh + 1], c[1][4 * hh + 1]);
                c[1][4 * hh + 2] = fmaf(cur.s[1][1], tmp1[4 * hh + 2], c[1][4 * hh + 2]);
                c[1][4 * hh + 3] = fmaf(cur.s[1][1], tmp1[4 * hh + 3], c[1][4 * hh + 3]);
            }
        };
        Q nxt;
        if (warp * 4 < nb) loadq(warp * 4 + t, nxt);
        for (int b0 = warp * 4; b0 < nb; b0 += 32) {
            const int b = b0 + t;
            const Q cur = nxt;
            if constexpr (PF == 1) {  // next step's weights in flight
                if (b0 + 32 < nb) loadq(b + 32, nxt);
            }
            if constexpr (MT == 1) {
                step_mt1(cur, b);
            } else {
                step_mt2(cur, b);
            }
            if constexpr (PF == 0) {
                if (b0 + 32 < nb) loadq(b + 32, nxt);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int i = 0; i < NACC; ++i) red[warp][lane][m * NACC + i] = c[m][i];
        __syncthreads();
        if (warp < MT) {
            const int m = warp;
            float v[NACC] = {};
            for (int w2 = 0; w2 < 8; ++w2)
#pragma unroll
                for (int i = 0; i < NACC; ++i) v[i] += red[w2][lane][m * NACC + i];
            auto put = [&](int n, int r, float v2) {
                if (n < nc && r < rows) y[int64_t(n) * ldy + r] = tqtk::out_cast<OUT>(v2);
            };
            const int n0 = 2 * t, r = row0 + 16 * m + g;
#pragma unroll
            for (int h = 0; h < NACC / 4; ++h) {
                put(n0 + 8 * h, r, v[4 * h]), put(n0 + 1 + 8 * h, r, v[4 * h + 1]);
                put(n0 + 8 * h, r + 8, v[4 * h + 2]), put(n0 + 1 + 8 * h, r + 8, v[4 * h + 3]);
            }
        }
        __syncthreads();  // red is rewritten by the next tile
    }
}

namespace {
// Kernel choice per shape (3090 measurements in tqt_pick's comments; same numbers in every choice).
struct TqtPick { int mt, pf, persist; };
TqtPick tqt_pick(int rows, int k, int nc, int variant) {
    if (variant > 0) {  // tests / benches: variant - 1 = mt2 * 4 + pf * 2 + persist
        const int v = variant - 1;
        return {(v >> 2) & 1 ? 2 : 1, (v >> 1) & 1, v & 1};
    }
    // 3090 (cc 8.6): 1-8 columns MT=1; 9-16 columns MT=2 for tall matrices (gu/qkvg),
    // but MT=1 for rows <= 8192 (e.g. down 6656x19968: MT=1 121 us vs MT=2 158 us tail-wave cliff).
    (void)k;
    return (tqllm::device_caps().cc == 86 && nc > 8 && rows > 8192) ? TqtPick{2, 0, 0} : TqtPick{1, 0, 0};
}

template <int KB, int NCOL, int MT, int PF, class OUT>
void tqt_go(const void * w, const __half * sc, const __half * xh, OUT * y, int rows, int k, int nc, int ldy, bool persist,
              cudaStream_t s) {
    auto kern = tqt_matvec_k<KB, NCOL, MT, PF, OUT>;
    // 5-16 columns: keep the activations every 16-row block re-reads in L1 (for MT=1, red is 4-8 KB)
    const bool l1 = nc > 4 && (NCOL <= 8 || MT == 1);
    if (l1) prefer_l1(reinterpret_cast<const void *>(tqt_matvec_k<KB, NCOL, MT, PF, OUT, true>), 256);
    static const int cap = [&] {
        int per_sm = 0, nsm = 0, dev = 0;
        cudaGetDevice(&dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 256, 0);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        return std::max(1, per_sm * nsm);
    }();
    const int ntiles = (rows + 16 * MT - 1) / (16 * MT);
    const int grid = persist ? std::min(ntiles, cap) : ntiles;
    if (l1) tqt_matvec_k<KB, NCOL, MT, PF, OUT, true><<<grid, 256, 0, s>>>(w, sc, xh, y, rows, k, nc, ldy);
    else kern<<<grid, 256, 0, s>>>(w, sc, xh, y, rows, k, nc, ldy);
}

template <int KB, class OUT>
void tqt_launch(const uint8_t * w, const __half * sc, const __half * xh, OUT * y, int rows, int k, int nc, int ldy, int variant,
                  cudaStream_t s) {
    if (k % 128) throw std::invalid_argument("tqt_matvec: k must be a multiple of 128");
    if (nc < 1 || nc > 16) throw std::invalid_argument("tqt_matvec: 1..16 columns");
    if (ldy == 0) ldy = rows;
    if (!tqllm::has_mma_m16n8()) {
        // Unconditional default on sm_70 (V100): verified bit-exact across nc/variants,
        // zero FP16 overflow (max |xh|=18.2), 2.9x faster DFlash2. Variant 10 selects the
        // SIMT reference for tqt-format parity checks.
        if (tqllm::device_caps().cc == 70 && variant != 10) {
            using Code = std::conditional_t<KB == 8, fntk::TqtCode, fntk::Tqt3Code>;
            volta_trellis::dense_tqt_mma884<Code, OUT>(w, sc, xh, y, rows, k, nc, ldy, s);
            return;
        }
        if constexpr (KB == 8) {
            volta_trellis::tqt_mv<OUT>(w, sc, xh, y, rows, k, nc, ldy, s);
        } else {
            const dim3 grid(unsigned((rows + 3) / 4), unsigned((nc + 7) / 8), 1u);
            volta_trellis::ex_simt_mv_k<fntk::Tqt3Code, 0, OUT, false, true, false, false><<<grid, 128, 0, s>>>(
                reinterpret_cast<const uint32_t *>(w), sc, nullptr, nullptr, xh, y, nullptr,
                rows, k, ldy, 1, nullptr, nc, 1, 1, nullptr, 0);
        }
        return;
    }
    const TqtPick p = tqt_pick(rows, k, nc, variant);
    auto by = [&](auto ncol_c) {
        constexpr int NC = decltype(ncol_c)::value;
        if (p.mt == 2) {
            if (p.pf) tqt_go<KB, NC, 2, 1>(w, sc, xh, y, rows, k, nc, ldy, p.persist, s);
            else tqt_go<KB, NC, 2, 0>(w, sc, xh, y, rows, k, nc, ldy, p.persist, s);
        } else {
            if (p.pf) tqt_go<KB, NC, 1, 1>(w, sc, xh, y, rows, k, nc, ldy, p.persist, s);
            else tqt_go<KB, NC, 1, 0>(w, sc, xh, y, rows, k, nc, ldy, p.persist, s);
        }
    };
    if (nc <= 8) by(std::integral_constant<int, 8>{});
    else by(std::integral_constant<int, 16>{});
}

// FP16 [rows][k]: one thread per 32-weight segment, four 16-byte stores
template <int KB>
__global__ void tqt_dequant_h_k(const void * w, const __half * sc, __half * out, int64_t nseg) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nseg) return;
    __align__(16) __half v[32];
    tqt_segment_h<KB>(tqt_load_seg_idx<KB>(w, i), sc[i / 4], v);
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint4 *>(out)[i * 4 + j] = reinterpret_cast<const uint4 *>(v)[j];
}

// int8 [rows][k] + row scales: one block per row, the row scale amax/127 of the FP16 row tqt_dequant_h writes (1 for a
// zero row), then the values int8_quant_rows makes of it (src/core/int8_gemm.cu): the dequant_h + int8_quant_rows
// operand without the FP16 round trip. cm (optional): FP16 values times cm[column] first.
template <int KB, bool CM>
__global__ void __launch_bounds__(128) tqt_dequant_i8_k(const void * w, const __half * sc, int k, int8_t * out, float * scale,
                                                          const float * cm) {
    const int64_t r = blockIdx.x, s0 = r * (k / 32);
    const int nseg = k / 32;
    auto seg = [&](int j, float (&f)[32]) {
        __half v[32];
        tqt_segment_h<KB>(tqt_load_seg_idx<KB>(w, s0 + j), sc[(s0 + j) / 4], v);
#pragma unroll
        for (int e = 0; e < 32; ++e) f[e] = __half2float(v[e]);
        if constexpr (CM) {
#pragma unroll
            for (int e = 0; e < 32; ++e) f[e] *= __ldg(cm + 32 * j + e);
        }
    };
    float m = 0.f;
    for (int j = threadIdx.x; j < nseg; j += 128) {
        float f[32];
        seg(j, f);
#pragma unroll
        for (int e = 0; e < 32; ++e) m = fmaxf(m, fabsf(f[e]));
    }
    __shared__ float red[4];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float scl = m > 0.f ? m / 127.f : 1.f, inv = 1.f / scl;
    if (threadIdx.x == 0) scale[r] = scl;
    for (int j = threadIdx.x; j < nseg; j += 128) {
        float f[32];
        seg(j, f);
        __align__(16) int8_t q[32];
#pragma unroll
        for (int e = 0; e < 32; ++e) q[e] = int8_t(__float2int_rn(fminf(fmaxf(f[e] * inv, -127.f), 127.f)));
        reinterpret_cast<uint4 *>(out)[(s0 + j) * 2] = reinterpret_cast<const uint4 *>(q)[0];
        reinterpret_cast<uint4 *>(out)[(s0 + j) * 2 + 1] = reinterpret_cast<const uint4 *>(q)[1];
    }
}

// ---- Prefill GEMM without an FP16 copy of the matrix: tq_gemm_h_k of tq4.cu (CTA 128 rows x 64 columns, one 128-weight
// block per step, FP16 MMA accumulation inside the block, FP32 across blocks) with the TQT segment decode in its store
// step (the values tqt_dequant_h writes).
namespace tqtg {
constexpr int BM = 128, BN = 64, BK = 128, LDS = BK + 8;
constexpr size_t kSmem = size_t(BM + BN) * LDS * sizeof(__half);
__device__ __forceinline__ void mma16816(uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    tqllm_dev::mma_f16acc_k16r(d[0], d[1], a[0], a[1], a[2], a[3], b[0], b[1]);
}
}  // namespace tqtg

template <int KB>
__global__ void __launch_bounds__(256) tqt_gemm_h_k(const void * w, const __half * sc, const __half * xh, __nv_bfloat16 * y,
                                                      int rows, int k, int n, int ldy) {
    using namespace tqtg;
    extern __shared__ __align__(16) __half smem[];
    __half * Ws = smem;               // [BM][LDS]
    __half * Xs = smem + BM * LDS;    // [BN][LDS]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, nb128 = k / BK, nb = k / 32;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    TqtSeg<KB> wseg[2];
    uint4 xraw[4];
    __half wsc[2];
    auto load = [&](int kb) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + 256 * j, r = u >> 2, seg = u & 3, row = m0 + r;
            wsc[j] = row < rows ? sc[size_t(row) * nb128 + kb] : __float2half(0.f);
            if (row < rows) {
                wseg[j] = tqt_load_seg_idx<KB>(w, int64_t(row) * nb + int64_t(kb) * 4 + seg);
            } else {
                wseg[j] = {};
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
            __align__(16) __half v[32];
            tqt_segment_h<KB>(wseg[j], wsc[j], v);
            uint4 * dst = reinterpret_cast<uint4 *>(Ws + r * LDS + seg * 32);
#pragma unroll
            for (int q = 0; q < 4; ++q) dst[q] = reinterpret_cast<const uint4 *>(v)[q];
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
        if (kb + 1 < nb128) load(kb + 1);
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
                for (int ni = 0; ni < 4; ++ni) mma16816(hacc[mi][ni], a[mi], b[ni]);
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
}  // namespace

void tqt_matvec_bf16(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                       int ldy, cudaStream_t s) {
    tqt_launch<8>(w, sc, xh, y, rows, k, ncols, ldy, 0, s);
}
void tqt_matvec(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, cudaStream_t s) {
    tqt_launch<8>(w, sc, xh, y, rows, k, ncols, rows, 0, s);
}
void tqt_matvec_variant(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, int variant,
                          cudaStream_t s) {
    tqt_launch<8>(w, sc, xh, y, rows, k, ncols, rows, variant, s);
}
void tqt_dequant_h(const uint8_t * w, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t n = int64_t(rows) * (k / 32);
    if (n > 0) tqt_dequant_h_k<8><<<unsigned((n + 255) / 256), 256, 0, s>>>(w, sc, out, n);
}
void tqt_gemm_h(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                  cudaStream_t s) {
    if (k % 128 || n < 1 || rows < 1) throw std::invalid_argument("tqt_gemm_h: k % 128 == 0, n >= 1");
    if (!tqllm::has_mma_m16n8()) {
        volta_trellis::tqt_mv<__nv_bfloat16>(w, sc, xh, y, rows, k, n, ldy, s);
        return;
    }
    static const bool attr = [] {
        tqllm_dev::set_dyn_smem(tqt_gemm_h_k<8>, int(tqtg::kSmem), "tqt_gemm_h_k");
        return true;
    }();
    (void)attr;
    const dim3 grid(unsigned((rows + tqtg::BM - 1) / tqtg::BM), unsigned((n + tqtg::BN - 1) / tqtg::BN));
    tqt_gemm_h_k<8><<<grid, 256, tqtg::kSmem, s>>>(w, sc, xh, y, rows, k, n, ldy);
}
void tqt_dequant_i8(const uint8_t * w, const __half * sc, int8_t * out, float * scale, int rows, int k, cudaStream_t s,
                      const float * cm) {
    if (rows < 1) return;
    if (cm) tqt_dequant_i8_k<8, true><<<rows, 128, 0, s>>>(w, sc, k, out, scale, cm);
    else tqt_dequant_i8_k<8, false><<<rows, 128, 0, s>>>(w, sc, k, out, scale, nullptr);
}

void tqt3_matvec_bf16(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                        int ldy, cudaStream_t s) {
    tqt_launch<6>(w, sc, xh, y, rows, k, ncols, ldy, 0, s);
}
void tqt3_matvec(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, cudaStream_t s) {
    tqt_launch<6>(w, sc, xh, y, rows, k, ncols, rows, 0, s);
}
void tqt3_matvec_variant(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                           int variant, cudaStream_t s) {
    tqt_launch<6>(w, sc, xh, y, rows, k, ncols, rows, variant, s);
}
void tqt3_dequant_h(const uint8_t * w, const __half * sc, __half * out, int rows, int k, cudaStream_t s) {
    const int64_t n = int64_t(rows) * (k / 32);
    if (n > 0) tqt_dequant_h_k<6><<<unsigned((n + 255) / 256), 256, 0, s>>>(w, sc, out, n);
}
void tqt3_gemm_h(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                   cudaStream_t s) {
    if (k % 128 || n < 1 || rows < 1) throw std::invalid_argument("tqt3_gemm_h: k % 128 == 0, n >= 1");
    if (!tqllm::has_mma_m16n8()) {
        const dim3 grid(unsigned((rows + 3) / 4), unsigned((n + 7) / 8), 1u);
        volta_trellis::ex_simt_mv_k<fntk::Tqt3Code, 0, __nv_bfloat16, false, true, false, false><<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint32_t *>(w), sc, nullptr, nullptr, xh, y, nullptr,
            rows, k, ldy ? ldy : rows, 1, nullptr, n, 1, 1, nullptr, 0);
        return;
    }
    static const bool attr = [] {
        tqllm_dev::set_dyn_smem(tqt_gemm_h_k<6>, int(tqtg::kSmem), "tqt3_gemm_h_k");
        return true;
    }();
    (void)attr;
    const dim3 grid(unsigned((rows + tqtg::BM - 1) / tqtg::BM), unsigned((n + tqtg::BN - 1) / tqtg::BN));
    tqt_gemm_h_k<6><<<grid, 256, tqtg::kSmem, s>>>(w, sc, xh, y, rows, k, n, ldy);
}
void tqt3_dequant_i8(const uint8_t * w, const __half * sc, int8_t * out, float * scale, int rows, int k, cudaStream_t s,
                       const float * cm) {
    if (rows < 1) return;
    if (cm) tqt_dequant_i8_k<6, true><<<rows, 128, 0, s>>>(w, sc, k, out, scale, cm);
    else tqt_dequant_i8_k<6, false><<<rows, 128, 0, s>>>(w, sc, k, out, scale, nullptr);
}

}  // namespace tqllm_cuda
