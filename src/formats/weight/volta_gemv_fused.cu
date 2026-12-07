// Fused Volta (sm_70) decode matvec kernels: HC up + mix, paired dense projections, I8H split & SwiGLU.
#include "volta_iq_formats.cuh"
#include "volta_kq_formats.cuh"

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda::volta {
namespace {

template <class F>
__global__ void __launch_bounds__(128, TQLLM_VOLTA_MINB) mma_pair_k(
    Args wa, Args wb, const __half * __restrict__ x, float * __restrict__ ya, float * __restrict__ yb, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float part[16][8][8];
    const int na_blk = (wa.rows + 7) / 8;
    const bool is_b = int(blockIdx.x) >= na_blk;
    const Args a = is_b ? wb : wa;
    float * const y = is_b ? yb : ya;
    const int row0 = (is_b ? int(blockIdx.x) - na_blk : int(blockIdx.x)) * 8;
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = warp * 4 + (lane & 15) / 4;
    const int srow = min(row0 + i, a.rows - 1);
    const bool xcol = i < nc;
    const __half * xc = x + int64_t(i) * a.k;
    float d[8] = {}, d2[8] = {};
    const __half2 off = __float2half2_rn(1152.f);
    using Gp = Group<F>;
    constexpr int B = Gp::kBPS;
    const int nb = a.k / 32, ng = nb / B;
    typename Gp::G nblk{};
    uint4 nx[4] = {};
    auto fetch_x = [&](int sb) {
        if (xcol && sb < nb)
#pragma unroll
            for (int q = 0; q < 4; ++q) nx[q] = __ldg(reinterpret_cast<const uint4 *>(xc + int64_t(sb) * 32) + q);
    };
    if (slot < ng) nblk = Gp::load(a, srow, slot);
    fetch_x(slot * B);
    for (int base = 0; base < ng; base += 16) {
        const int g = base + slot;
        const bool have = g < ng;
        const typename Gp::G blk = nblk;
        if (g + 16 < ng) nblk = Gp::load(a, srow, g + 16);
        float t[8] = {}, t2[8] = {};
        float s0_blk = 0.f, s1_blk = 0.f;
#pragma unroll
        for (int jb = 0; jb < B; ++jb) {
            const int sb = g * B + jb;
            Dec w{};
            uint4 xv[4] = {nx[0], nx[1], nx[2], nx[3]};
            fetch_x(jb + 1 < B ? sb + 1 : (g + 16) * B);
            if (have) {
                w = Gp::decode(blk, jb, sb);
                s0_blk = w.s0; s1_blk = w.s1;
            } else {
                xv[0] = xv[1] = xv[2] = xv[3] = make_uint4(0, 0, 0, 0);
            }
            const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
            if constexpr (!Gp::kHasMin) {
                constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) {
                    const int j = Gp::kOneScale ? ii : JOrder[ii];
                    const uint32_t c = w.cw[j] ^ 0x80808080u;
                    const uint32_t lo = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off));
                    const uint32_t hi = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off));
                    if constexpr (Gp::kOneScale) {
                        if (j & 1) mma884(t2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                        else mma884(t, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    } else {
                        if (j < 4) mma884(t, lo, hi, xw[2 * j], xw[2 * j + 1]);
                        else mma884(t2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    }
                }
            } else {
                const __half2 s0 = __float2half2_rn(w.s0), s1 = __float2half2_rn(w.s1), m = __float2half2_rn(w.m);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t c = w.cw[j] ^ 0x80808080u;
                    const __half2 sc = j < 4 ? s0 : s1;
                    const uint32_t lo = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off), sc, m));
                    const uint32_t hi = h2u(__hfma2(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off), sc, m));
                    if (j & 1) mma884(d2, lo, hi, xw[2 * j], xw[2 * j + 1]);
                    else mma884(d, lo, hi, xw[2 * j], xw[2 * j + 1]);
                }
            }
        }
        if constexpr (!Gp::kHasMin) {
            const int own = (lane & 1) + (lane & 28);
            if constexpr (Gp::kOneScale) {
                const float sa = __shfl_sync(0xFFFFFFFFu, s0_blk, own), sb2 = __shfl_sync(0xFFFFFFFFu, s0_blk, own + 2);
#pragma unroll
                for (int e = 0; e < 8; ++e) d[e] = fmaf(t[e] + t2[e], (e >> 1) & 1 ? sb2 : sa, d[e]);
            } else {
                const float sa0 = __shfl_sync(0xFFFFFFFFu, s0_blk, own), sb0 = __shfl_sync(0xFFFFFFFFu, s0_blk, own + 2);
                const float sa1 = __shfl_sync(0xFFFFFFFFu, s1_blk, own), sb1 = __shfl_sync(0xFFFFFFFFu, s1_blk, own + 2);
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    d[e] = fmaf(t[e], (e >> 1) & 1 ? sb0 : sa0, fmaf(t2[e], (e >> 1) & 1 ? sb1 : sa1, d[e]));
            }
        }
    }
    const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
#pragma unroll
    for (int e = 0; e < 8; ++e) d[e] += d2[e];
#pragma unroll
    for (int e = 0; e < 8; ++e) part[slot][rb + ((e >> 1) & 1) * 2][cb + (e & 1) + (e >= 4 ? 4 : 0)] = d[e];
    __syncthreads();
    if (threadIdx.x < 64) {
        const int rr = int(threadIdx.x) / 8, c = int(threadIdx.x) % 8;
        float v = 0.f;
#pragma unroll
        for (int t = 0; t < 16; ++t) v += part[t][rr][c];
        if (c < nc && row0 + rr < a.rows) y[int64_t(c) * a.ld + row0 + rr] = v;
    }
#endif
}

__global__ void __launch_bounds__(128) k6_volta_hc_up_mix_rs_k(
    const uint8_t * __restrict__ w6, const void * __restrict__ kr, const __half * __restrict__ lowh,
    const float * __restrict__ rs_x, const float * __restrict__ rs, const float * __restrict__ gamma,
    float * __restrict__ mixed, __half * __restrict__ mixed_h, int h, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float gate[4][8][8];
    const int tid = int(threadIdx.x), warp = tid / 32, lane = tid & 31;
    const int s = warp, row_base = int(blockIdx.x) * 8;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = (lane & 15) / 4;
    const int srow = s * h + min(row_base + i, h - 1);
    const Args a{w6, kr, 4 * h, 256, 4 * h, nullptr};
    const bool xcol = i < nc;
    const __half * xc = lowh + int64_t(i) * 256;
    float d[8] = {};
    const __half2 off = __float2half2_rn(1152.f);
    K6::Blk nblk = K6::load(a, srow, slot);
    uint4 nx[4] = {};
    auto fetch_x = [&](int sb) {
        if (xcol) {
            const uint4 * p = reinterpret_cast<const uint4 *>(xc + int64_t(sb) * 32);
#pragma unroll
            for (int q = 0; q < 4; ++q) nx[q] = __ldg(p + q);
        }
    };
    fetch_x(slot);
    constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
#pragma unroll
    for (int base = 0; base < 8; base += 4) {
        const int sb = base + slot;
        const K6::Blk blk = nblk;
        if (base == 0) nblk = K6::load(a, srow, slot + 4);
        uint4 xv[4] = {nx[0], nx[1], nx[2], nx[3]};
        if (base == 0) fetch_x(slot + 4);
        const Dec w = K6::decode(blk, sb);
        const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
        float t0[8] = {}, t1[8] = {};
#pragma unroll
        for (int ii = 0; ii < 8; ++ii) {
            const int j = JOrder[ii];
            const uint32_t c = w.cw[j] ^ 0x80808080u;
            const uint32_t lo = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off));
            const uint32_t hi = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off));
            if (j < 4) mma884(t0, lo, hi, xw[2 * j], xw[2 * j + 1]);
            else mma884(t1, lo, hi, xw[2 * j], xw[2 * j + 1]);
        }
        const int own = (lane & 1) + (lane & 28);
        const float sa0 = __shfl_sync(0xFFFFFFFFu, w.s0, own), sb0 = __shfl_sync(0xFFFFFFFFu, w.s0, own + 2);
        const float sa1 = __shfl_sync(0xFFFFFFFFu, w.s1, own), sb1 = __shfl_sync(0xFFFFFFFFu, w.s1, own + 2);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            d[e] = fmaf(t0[e], (e >> 1) & 1 ? sb0 : sa0, fmaf(t1[e], (e >> 1) & 1 ? sb1 : sa1, d[e]));
    }
    const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        d[e] += __shfl_xor_sync(0xFFFFFFFFu, d[e], 4);
        d[e] += __shfl_xor_sync(0xFFFFFFFFu, d[e], 8);
    }
    if (slot == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e)
            gate[s][rb + ((e >> 1) & 1) * 2][cb + (e & 1) + (e >= 4 ? 4 : 0)] = d[e];
    }
    __syncthreads();
    if (tid < 64) {
        const int col = tid >> 3, dr = tid & 7, j = row_base + dr;
        if (col < nc && j < h) {
            float sum = 0.f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int64_t at = (int64_t(col) * 4 + st) * h + j;
                const float normed = __fmul_rn(__fmul_rn(rs_x[at], rs[col * 4 + st]), gamma[st * h + j]);
                const float gt = 1.f / (1.f + expf(-gate[st][dr][col]));
                sum = __fadd_rn(sum, __fmul_rn(normed, gt));
            }
            const float v = sum * 0.25f;
            const int64_t oi = int64_t(col) * h + j;
            mixed[oi] = v;
            if (mixed_h) mixed_h[oi] = __float2half_rn(v);
        }
    }
#endif
}

__global__ void __launch_bounds__(128) i8h_volta_split_k(
    Args a, const __half * __restrict__ x, __half * __restrict__ lowh, float * __restrict__ inject,
    int lr, int streams, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float part[16][8][8];
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = warp * 4 + (lane & 15) / 4;
    const int row0 = int(blockIdx.x) * 8;
    const int srow = min(row0 + i, a.rows - 1);
    const bool xcol = i < nc;
    const __half * xc = x + int64_t(i) * a.k;
    float d[8] = {};
    const __half2 off = __float2half2_rn(1152.f);
    const int nb = a.k / 32;
    I8h::Blk nblk{};
    uint4 nx[4] = {};
    auto fetch_x = [&](int sb) {
        if (xcol && sb < nb)
#pragma unroll
            for (int q = 0; q < 4; ++q) nx[q] = __ldg(reinterpret_cast<const uint4 *>(xc + int64_t(sb) * 32) + q);
    };
    if (slot < nb) nblk = I8h::load(a, srow, slot);
    fetch_x(slot);
    constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    for (int base = 0; base < nb; base += 16) {
        const int g = base + slot;
        const bool have = g < nb;
        const I8h::Blk blk = nblk;
        if (g + 16 < nb) nblk = I8h::load(a, srow, g + 16);
        Dec w{};
        uint4 xv[4] = {nx[0], nx[1], nx[2], nx[3]};
        fetch_x(g + 16);
        if (have) w = I8h::decode(blk, g);
        else xv[0] = xv[1] = xv[2] = xv[3] = make_uint4(0, 0, 0, 0);
        const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
        float t0[8] = {}, t1[8] = {};
#pragma unroll
        for (int ii = 0; ii < 8; ++ii) {
            const int j = JOrder[ii];
            const uint32_t c = w.cw[j] ^ 0x80808080u;
            const uint32_t lo = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off));
            const uint32_t hi = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off));
            if (j < 4) mma884(t0, lo, hi, xw[2 * j], xw[2 * j + 1]);
            else mma884(t1, lo, hi, xw[2 * j], xw[2 * j + 1]);
        }
        const int own = (lane & 1) + (lane & 28);
        const float sa0 = __shfl_sync(0xFFFFFFFFu, w.s0, own), sb0 = __shfl_sync(0xFFFFFFFFu, w.s0, own + 2);
        const float sa1 = __shfl_sync(0xFFFFFFFFu, w.s1, own), sb1 = __shfl_sync(0xFFFFFFFFu, w.s1, own + 2);
#pragma unroll
        for (int e = 0; e < 8; ++e)
            d[e] = fmaf(t0[e], (e >> 1) & 1 ? sb0 : sa0, fmaf(t1[e], (e >> 1) & 1 ? sb1 : sa1, d[e]));
    }
    const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
#pragma unroll
    for (int e = 0; e < 8; ++e) part[slot][rb + ((e >> 1) & 1) * 2][cb + (e & 1) + (e >= 4 ? 4 : 0)] = d[e];
    __syncthreads();
    if (threadIdx.x < 64) {
        const int rr = int(threadIdx.x) / 8, c = int(threadIdx.x) % 8, row = row0 + rr;
        float v = 0.f;
#pragma unroll
        for (int t = 0; t < 16; ++t) v += part[t][rr][c];
        if (c < nc && row < a.rows) {
            if (row < lr) {
                const float s = v / streams;
                lowh[int64_t(c) * lr + row] = __float2half_rn(s / (1.f + expf(-s)));
            } else {
                inject[int64_t(c) * streams + (row - lr)] = v;
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(128) i8h_volta_swiglu_k(
    Args ag, Args au, const __half * __restrict__ x, float * __restrict__ out, __half * __restrict__ out_h, int nc) {
#if TQLLM_VOLTA_BODY
    __shared__ float part_g[16][8][8], part_u[16][8][8];
    const int warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) & 31;
    const int i = (lane & 3) + (lane >= 16 ? 4 : 0), slot = warp * 4 + (lane & 15) / 4;
    const int row0 = int(blockIdx.x) * 8;
    const int srow = min(row0 + i, ag.rows - 1);
    const bool xcol = i < nc;
    const __half * xc = x + int64_t(i) * ag.k;
    float dg[8] = {}, du[8] = {};
    const __half2 off = __float2half2_rn(1152.f);
    const int nb = ag.k / 32;
    I8h::Blk ng{}, nu{};
    uint4 nx[4] = {};
    auto fetch_x = [&](int sb) {
        if (xcol && sb < nb)
#pragma unroll
            for (int q = 0; q < 4; ++q) nx[q] = __ldg(reinterpret_cast<const uint4 *>(xc + int64_t(sb) * 32) + q);
    };
    if (slot < nb) { ng = I8h::load(ag, srow, slot); nu = I8h::load(au, srow, slot); }
    fetch_x(slot);
    constexpr int JOrder[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    for (int base = 0; base < nb; base += 16) {
        const int g = base + slot;
        const bool have = g < nb;
        const I8h::Blk bg = ng, bu = nu;
        if (g + 16 < nb) { ng = I8h::load(ag, srow, g + 16); nu = I8h::load(au, srow, g + 16); }
        Dec w{};
        uint4 xv[4] = {nx[0], nx[1], nx[2], nx[3]};
        fetch_x(g + 16);
        if (!have) xv[0] = xv[1] = xv[2] = xv[3] = make_uint4(0, 0, 0, 0);
        const uint32_t * xw = reinterpret_cast<const uint32_t *>(xv);
        const int own = (lane & 1) + (lane & 28);
        auto accum = [&](const I8h::Blk & blk, float (&acc)[8]) {
            w = have ? I8h::decode(blk, g) : Dec{};
            const float s0a = __shfl_sync(0xFFFFFFFFu, w.s0, own), s0b = __shfl_sync(0xFFFFFFFFu, w.s0, own + 2);
            const float s1a = __shfl_sync(0xFFFFFFFFu, w.s1, own), s1b = __shfl_sync(0xFFFFFFFFu, w.s1, own + 2);
            float t0[8] = {}, t1[8] = {};
#pragma unroll
            for (int ii = 0; ii < 8; ++ii) {
                const int j = JOrder[ii];
                const uint32_t c = w.cw[j] ^ 0x80808080u;
                const uint32_t lo = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5140)), off));
                const uint32_t hi = h2u(__hsub2(u2h(__byte_perm(c, 0x64646464u, 0x5342)), off));
                if (j < 4) mma884(t0, lo, hi, xw[2 * j], xw[2 * j + 1]);
                else mma884(t1, lo, hi, xw[2 * j], xw[2 * j + 1]);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e)
                acc[e] = fmaf(t0[e], (e >> 1) & 1 ? s0b : s0a, fmaf(t1[e], (e >> 1) & 1 ? s1b : s1a, acc[e]));
        };
        accum(bg, dg);
        accum(bu, du);
    }
    const int rb = (lane & 1) + (lane >= 16 ? 4 : 0), cb = lane & 2;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int rr = rb + ((e >> 1) & 1) * 2, cc = cb + (e & 1) + (e >= 4 ? 4 : 0);
        part_g[slot][rr][cc] = dg[e];
        part_u[slot][rr][cc] = du[e];
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        const int rr = int(threadIdx.x) / 8, c = int(threadIdx.x) % 8, row = row0 + rr;
        float vg = 0.f, vu = 0.f;
#pragma unroll
        for (int t = 0; t < 16; ++t) { vg += part_g[t][rr][c]; vu += part_u[t][rr][c]; }
        if (c < nc && row < ag.rows) {
            const float v = (vg / (1.f + expf(-vg))) * vu;
            const int64_t idx = int64_t(c) * ag.ld + row;
            out[idx] = v;
            if (out_h) out_h[idx] = __float2half_rn(v);
        }
    }
#endif
}

template <class F>
void pair_go(const Args & wa, const Args & wb, const __half * x, float * ya, float * yb, int ncols, cudaStream_t s) {
    const dim3 grid(unsigned((wa.rows + 7) / 8 + (wb.rows + 7) / 8));
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        mma_pair_k<F><<<grid, 128, 0, s>>>(wa, wb, x + int64_t(c0) * wa.k,
                                           ya + int64_t(c0) * wa.ld, yb + int64_t(c0) * wb.ld, nc);
    }
}

}  // namespace

bool kq_k6_hc_up_mix_rs(const uint8_t * w6, const void * kr, const __half * lowh,
                         const float * rs_x, const float * rs, const float * gamma,
                         float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s) {
    if (!w6 || !kr || !lowh || !rs_x || !rs || !gamma || !mixed || h <= 0 || ncols < 1 || ncols > 16) return false;
    const unsigned grid = unsigned((h + 7) / 8);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        k6_volta_hc_up_mix_rs_k<<<grid, 128, 0, s>>>(
            w6, kr, lowh + int64_t(c0) * 256, rs_x + int64_t(c0) * 4 * h, rs + c0 * 4, gamma,
            mixed + int64_t(c0) * h, mixed_h ? mixed_h + int64_t(c0) * h : nullptr, h, nc);
    }
    return true;
}

bool kq_pair_f32(int fmt, const uint8_t * wa, const void * axa, int rows_a, float * ya,
                 const uint8_t * wb, const void * axb, int rows_b, float * yb,
                 const __half * x, int k, int ncols, cudaStream_t s) {
    if (!wa || !wb || !x || !ya || !yb || rows_a <= 0 || rows_b <= 0 || k <= 0 || k % 32 || ncols < 1 || ncols > 16)
        return false;
    if (fmt != 15 && fmt != 18 && fmt != 14 && k % 256) return false;
    const Args aa{wa, axa, rows_a, k, rows_a, nullptr}, ab{wb, axb, rows_b, k, rows_b, nullptr};
    switch (fmt) {
        case 0: pair_go<U4h>(aa, ab, x, ya, yb, ncols, s); return true;
        case 1: pair_go<K4>(aa, ab, x, ya, yb, ncols, s); return true;
        case 2: pair_go<K3>(aa, ab, x, ya, yb, ncols, s); return true;
        case 4: pair_go<Iq3s>(aa, ab, x, ya, yb, ncols, s); return true;
        case 5: pair_go<Iq3x>(aa, ab, x, ya, yb, ncols, s); return true;
        case 6: pair_go<K5>(aa, ab, x, ya, yb, ncols, s); return true;
        case 7: pair_go<K6>(aa, ab, x, ya, yb, ncols, s); return true;
        case 10: pair_go<Iq2s>(aa, ab, x, ya, yb, ncols, s); return true;
        case 13: pair_go<Iq4x>(aa, ab, x, ya, yb, ncols, s); return true;
        case 14: pair_go<Iq4l>(aa, ab, x, ya, yb, ncols, s); return true;
        case 15: pair_go<I8h>(aa, ab, x, ya, yb, ncols, s); return true;
        case 18: pair_go<Q8e>(aa, ab, x, ya, yb, ncols, s); return true;
        default: return false;
    }
}

bool kq_i8h_split(const int8_t * w8, const __half * sc, const __half * xh, __half * lowh, float * inject,
                  int lr, int streams, int k, int ncols, cudaStream_t s) {
    if (!w8 || !sc || !xh || !lowh || !inject || lr <= 0 || streams <= 0 || k <= 0 || k % 32 || ncols < 1 || ncols > 16)
        return false;
    const int rows = lr + streams;
    const Args a{reinterpret_cast<const uint8_t *>(w8), sc, rows, k, rows, nullptr};
    const dim3 grid(unsigned((rows + 7) / 8));
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        i8h_volta_split_k<<<grid, 128, 0, s>>>(a, xh + int64_t(c0) * k, lowh + int64_t(c0) * lr,
                                                inject + int64_t(c0) * streams, lr, streams, nc);
    }
    return true;
}

bool kq_i8h_swiglu(const int8_t * wg, const __half * sg, const int8_t * wu, const __half * su, const __half * xh,
                   float * out, __half * out_h, int rows, int k, int ncols, cudaStream_t s) {
    if (!wg || !sg || !wu || !su || !xh || !out || rows <= 0 || k <= 0 || k % 32 || ncols < 1 || ncols > 16)
        return false;
    const Args ag{reinterpret_cast<const uint8_t *>(wg), sg, rows, k, rows, nullptr};
    const Args au{reinterpret_cast<const uint8_t *>(wu), su, rows, k, rows, nullptr};
    const dim3 grid(unsigned((rows + 7) / 8));
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        i8h_volta_swiglu_k<<<grid, 128, 0, s>>>(ag, au, xh + int64_t(c0) * k, out + int64_t(c0) * rows,
                                                 out_h ? out_h + int64_t(c0) * rows : nullptr, nc);
    }
    return true;
}

}  // namespace tqllm_cuda::volta
