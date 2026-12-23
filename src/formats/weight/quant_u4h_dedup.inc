// Decode dedup expert matvec for IQ3_XXS and IQ2_S gate / up (u4h FMT 5, 10; the Flash-Next files' 2-3 bit experts).
// Included by quant_experts.cu after quant_u4h.cuh (kernels only). Same launch grid, per-row k split, MMA order and 8-warp sum as
// u4h_matvec_k's grouped dedup path, so the same output bits (test-expert-dedup); less work per block: the IQ codes are
// decoded in the signed-scale form (iq_half_decode.cuh, IQ3_XXS from an FP16 grid), a lane's code / record pointers advance
// by a fixed stride, and the (tile, chain) units are dealt so that no warp waits at the sum for a longer chain.
#include "iq_half_decode.cuh"

__host__ __device__ constexpr bool dedup_fast_fmt(int f) { return f == 5 || f == 10; }
__host__ __device__ constexpr int dedup_fast_mt(int f) { return f == 5 ? 2 : 1; }  // row tiles per CTA (3090: the faster of 1 / 2)

template <int FMT>
struct DedupBlock {  // one row's 32-weight block
    static constexpr int BPB = FMT == 10 ? 8 : 12, RB = FMT == 10 ? 20 : 4;  // code bytes per 32, record bytes per 256
    // IQ3_XXS: 256 grid words staged as FP16 pairs; IQ2_S: its 2048 grid words as bytes (16 KB of FP16 pairs cost more
    // in staging and occupancy than the conversion in frags)
    static constexpr int GW = FMT == 5 ? 512 : 2048;
    uint32_t c0 = 0, c1 = 0, c2 = 0, r0 = 0, r1 = 0, r2 = 0;  // raw codes, raw record fields
    uint32_t sv[2] = {}, cv[2] = {};  // per 16-group: (s, s) and c = fma(base, s, m)
    // p: the block's codes, q: its 256-weight record, ib = block % 8
    __device__ __forceinline__ void fetch(const uint8_t * p, const uint8_t * q, int ib) {
        const auto * wp = reinterpret_cast<const uint32_t *>(p);
        c0 = __ldg(wp), c1 = __ldg(wp + 1);
        r0 = __ldg(reinterpret_cast<const uint16_t *>(q));
        if constexpr (FMT == 5) c2 = __ldg(wp + 2);
        else r1 = __ldg(q + 2 + ib), r2 = __ldg(q + 10 + ib);
    }
    static __device__ __forceinline__ void scale(float db, uint32_t & sv, uint32_t & cv) {
        const __half2 p = __floats2half2_rn(db, -64.f * db), s2 = __low2half2(p), m2 = __high2half2(p);  // U4hTile's (s, m)
        sv = *reinterpret_cast<const uint32_t *>(&s2);
        cv = iqh_c(0x5400u, sv, *reinterpret_cast<const uint32_t *>(&m2));  // codes are 64 +- g
    }
    __device__ __forceinline__ void prep() {  // the float math of U4hTile::load / ud_group
        const float d = __half2float(__ushort_as_half(uint16_t(r0)));
        if constexpr (FMT == 10) {
#pragma unroll
            for (int h = 0; h < 2; ++h) scale(d * (0.5f + float(h ? r2 >> 4 : r2 & 0xF)) * 0.25f, sv[h], cv[h]);
        } else {
            scale(d * (0.5f + float(c2 >> 28)) * 0.5f, sv[0], cv[0]);
            sv[1] = sv[0], cv[1] = cv[0];
        }
    }
    // A-fragment pairs of code word u of 16-group h: weights 4u, 4u + 1 (lo) and 4u + 2, 4u + 3 (hi)
    __device__ __forceinline__ void frags(int h, int u, const uint32_t * grid, uint32_t & lo, uint32_t & hi) const {
        const int w = 4 * h + u;
        if constexpr (FMT == 5) {  // grid index byte u of word h; signs: 7-bit index per word pair, 8th bit = parity
            const uint2 g2 = reinterpret_cast<const uint2 *>(grid)[((h ? c1 : c0) >> (8 * u)) & 0xFF];
            const uint32_t i7 = (c2 >> (7 * (w / 2))) & 127, sg = i7 | ((__popc(i7) & 1) << 7);
            lo = iqh_fma2(g2.x, iqh_sv_lo(sg, 4 * (u & 1), sv[h]), cv[h]);
            hi = iqh_fma2(g2.y, iqh_sv_hi(sg, 4 * (u & 1), sv[h]), cv[h]);
        } else {  // grid entry l = w / 2 (index: qs byte l, 2 qh bits) holds words 2l, 2l + 1; sign nibble w of c1
            const int l = w / 2;
            const uint32_t idx = ((c0 >> (8 * l)) & 0xFF) | ((r1 << (8 - 2 * l)) & 0x300);
            const uint2 g2 = iqh_mag_pairs(grid[2 * idx + (w & 1)]);
            const uint32_t sw = h ? c1 >> 16 : c1;
            lo = iqh_fma2(g2.x, iqh_sv_lo(sw, 4 * u, sv[h]), cv[h]);
            hi = iqh_fma2(g2.y, iqh_sv_hi(sw, 4 * u, sv[h]), cv[h]);
        }
    }
};

// grid (rows / (16 MT), min(groups, kDedupGridGroups), matrices): one CTA per 16 MT rows of one group and matrix, as the
// old launch. Needs rows % (16 MT) == 0 and k % 256 == 0 (every lane of a quad has its block).
template <int FMT, int MT>
__global__ void __launch_bounds__(256, MT == 1 ? 4 : 3) u4h_dedup_k(const uint8_t * w4, const __half2 * sm, const __half * xh,
                                                                    __nv_bfloat16 * y, int rows, int k, const int * dmaps, int ngroups,
                                                                    const uint8_t * w4b, const __half2 * smb, __nv_bfloat16 * yb) {
    using B = DedupBlock<FMT>;
    if (blockIdx.z) { w4 = w4b; sm = smb; y = yb; }  // second matrix of a paired launch (gate + up)
    if (dmaps[int64_t(blockIdx.y) * tqllm_cuda::kDedupStride] < 0) return;  // groups end at the first slot -1
    __shared__ float red[MT][8][32][4];
    __shared__ __align__(16) uint32_t grid[B::GW];
    if constexpr (FMT == 5) {
        if (threadIdx.x < 128) {  // FP16 magnitude pairs of the 256 grid words
            const uint2 sw = __ldg(reinterpret_cast<const uint2 *>(iq3xxs_grid_d) + threadIdx.x);
            const uint2 a = iqh_mag_pairs(sw.x), b = iqh_mag_pairs(sw.y);
            reinterpret_cast<uint4 *>(grid)[threadIdx.x] = make_uint4(a.x, a.y, b.x, b.y);
        }
    } else {
        for (int i = threadIdx.x; i < B::GW / 4; i += 256) reinterpret_cast<uint4 *>(grid)[i] = __ldg(reinterpret_cast<const uint4 *>(iq2s_grid_d) + i);
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int row0 = int(blockIdx.x) * 16 * MT, nb = k / 32, rr = k / 256 * B::RB;
    const bool tl = c_tiled_experts != 0 && (nb & 3) == 0;
    const int64_t cstride = tl ? 512 * B::BPB : 32 * B::BPB;  // a lane's blocks s and s + 32: 8 tiles of 16 rows x 4 blocks apart
    const auto * rec = reinterpret_cast<const uint8_t *>(sm);
    // A row tile has u4h_matvec_k's 8 k chains (chain c: blocks 4c + t + 32 i in i order, then the sum over c). The MT x 8
    // (tile, chain) units are dealt to the warps longest first.
    const int nl = (nb % 32 + 3) / 4;  // chains one block quad longer than the others
    for (int gi = int(blockIdx.y);; gi += int(gridDim.y)) {
        if (gi != int(blockIdx.y)) {
            if (gi >= ngroups || dmaps[int64_t(gi) * tqllm_cuda::kDedupStride] < 0) return;
            __syncthreads();  // red of the previous group is read before this one writes it
        }
        const int * dmap = dmaps + int64_t(gi) * tqllm_cuda::kDedupStride;
        const int source_row = dmap[0] * rows, nc = dmap[1];
        const __half * xg = xh + (g < nc ? int64_t(dmap[2 + g]) * k : 0);
#pragma unroll 1
        for (int j = warp; j < 8 * MT; j += 8) {
            const int jl = j - nl * MT, tile = j < nl * MT ? j % MT : jl % MT, ch = j < nl * MT ? j / MT : nl + jl / MT;
            const int sf = ch * 4 + t, ib = sf % 8;
            const int ra = row0 + 16 * tile + g + source_row, rb = ra + 8;
            const uint8_t * pa = w4 + u4h_block_off(ra, sf, nb, B::BPB, tl), * pb = w4 + u4h_block_off(rb, sf, nb, B::BPB, tl);
            const uint8_t * qa = rec + int64_t(ra) * rr + sf / 8 * B::RB, * qb = rec + int64_t(rb) * rr + sf / 8 * B::RB;
            const uint4 * xp = reinterpret_cast<const uint4 *>(xg + int64_t(sf) * 32);
            float c[4] = {};
            for (int s0 = ch * 4, i = 0; s0 < nb; s0 += 32, ++i) {
                uint4 x[4] = {};
                if (g < nc) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) x[q] = __ldg(xp + 128 * i + q);
                }
                B a, b;
                a.fetch(pa + i * cstride, qa + i * 4 * B::RB, ib);
                b.fetch(pb + i * cstride, qb + i * 4 * B::RB, ib);
                a.prep();
                b.prep();
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t xw[8] = {x[2 * h].x, x[2 * h].y, x[2 * h].z, x[2 * h].w, x[2 * h + 1].x, x[2 * h + 1].y, x[2 * h + 1].z, x[2 * h + 1].w};
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t alo, ahi, blo, bhi;
                        a.frags(h, u, grid, alo, ahi);
                        b.frags(h, u, grid, blo, bhi);
                        mma_f16(c, alo, blo, ahi, bhi, xw[2 * u], xw[2 * u + 1]);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) red[tile][ch][lane][q] = c[q];
        }
        __syncthreads();
        if (warp < MT) {
            const int tile = warp;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int w2 = 0; w2 < 8; ++w2)
#pragma unroll
                for (int q = 0; q < 4; ++q) v[q] += red[tile][w2][lane][q];
            const int n0 = 2 * t, n1 = n0 + 1, r = row0 + 16 * tile + g;
            const int64_t o0 = n0 < nc ? dmap[2 + tqllm_cuda::kDedupCols + n0] : 0, o1 = n1 < nc ? dmap[2 + tqllm_cuda::kDedupCols + n1] : 0;
            if (n0 < nc) y[o0 * rows + r] = __float2bfloat16_rn(v[0]), y[o0 * rows + r + 8] = __float2bfloat16_rn(v[2]);
            if (n1 < nc) y[o1 * rows + r] = __float2bfloat16_rn(v[1]), y[o1 * rows + r + 8] = __float2bfloat16_rn(v[3]);
        }
    }
}

template <int FMT, int NW = 8>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 6 : 3) u4h_dedup2_swiglu_k(const uint8_t * wg, const __half2 * smg,
                                                            const uint8_t * wu, const __half2 * smu,
                                                            const __half * xh, __half * ax, int rows, int k,
                                                            const int * dmaps, int ngroups) {
    static_assert(8 % NW == 0, "NW must divide 8");
    if (dmaps[int64_t(blockIdx.y) * tqllm_cuda::kDedupStride] < 0) return;
    __shared__ float red_g[8][32][4], red_u[8][32][4];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int row0 = int(blockIdx.x) * 16;
    const uint32_t NEG1024 = 0xE400E400u;
    const int nb = k / 32;
    const int ra0 = min(row0 + g, rows - 1), rb0 = min(row0 + g + 8, rows - 1);
    for (int gi = int(blockIdx.y);; gi += int(gridDim.y)) {
        if (gi != int(blockIdx.y)) {
            if (gi >= ngroups || dmaps[int64_t(gi) * tqllm_cuda::kDedupStride] < 0) return;
            __syncthreads();
        }
        const int * dmap = dmaps + int64_t(gi) * tqllm_cuda::kDedupStride;
        const int source_row = dmap[0] * rows, nc = dmap[1];
        const int ra = ra0 + source_row, rb = rb0 + source_row;
        const __half * xg = xh + (g < nc ? int64_t(dmap[2 + g]) * k : 0);
        // Split k chains in exact 8-warp order (stride 32 across 8/NW passes) so NW=4 matches dedup2 bits.
#pragma unroll
        for (int pass = 0; pass < 8 / NW; ++pass) {
            const int ch = warp + pass * NW;
            float cg[4] = {}, cu[4] = {};
            for (int s0 = ch * 4; s0 < nb; s0 += 32) {
                const int s = s0 + t;
                const bool ok = s < nb;
                uint4 x[4] = {};
                if (ok && g < nc) {
                    const uint4 * xp = reinterpret_cast<const uint4 *>(xg + int64_t(s) * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) x[i] = __ldg(&xp[i]);
                }
                auto deq = [&](uint32_t w, uint32_t sel, uint32_t su, uint32_t mu) {
                    return hfma2u(hadd2u(__byte_perm(w, 0x64646464u, sel), NEG1024), su, mu);
                };
                U4hTile<FMT, true, false> qg, qu;
                qg.load(wg, smg, k, ra, rb, s, nb, ok);
                qu.load(wu, smu, k, ra, rb, s, nb, ok);
                auto step = [&](U4hTile<FMT, true, false> & q, float c[4]) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t wa4[4], wb4[4];
                        q.codes(h, s, ok, nullptr, wa4, wb4);
                        const uint4 xa = x[2 * h], xb = x[2 * h + 1];
                        const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const uint32_t d0 = deq(wa4[u], 0x5140, q.sa[h], q.ma[h]), d1 = deq(wb4[u], 0x5140, q.sb[h], q.mb[h]),
                                           d2 = deq(wa4[u], 0x5342, q.sa[h], q.ma[h]), d3 = deq(wb4[u], 0x5342, q.sb[h], q.mb[h]);
                            mma_f16(c, d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                        }
                    }
                };
                step(qg, cg);
                step(qu, cu);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { red_g[ch][lane][i] = cg[i]; red_u[ch][lane][i] = cu[i]; }
        }
        __syncthreads();
        if (warp == 0) {
            float vg[4] = {}, vu[4] = {};
            for (int w2 = 0; w2 < 8; ++w2)
#pragma unroll
                for (int i = 0; i < 4; ++i) { vg[i] += red_g[w2][lane][i]; vu[i] += red_u[w2][lane][i]; }
            const int n0 = 2 * t, n1 = n0 + 1, r = row0 + g;
            const int64_t o0 = n0 < nc ? dmap[2 + tqllm_cuda::kDedupCols + n0] : 0;
            const int64_t o1 = n1 < nc ? dmap[2 + tqllm_cuda::kDedupCols + n1] : 0;
            auto put = [&](int64_t idx, float gv, float uv) {
                const float a = __bfloat162float(__float2bfloat16_rn(gv)), b = __bfloat162float(__float2bfloat16_rn(uv));
                ax[idx] = __float2half_rn(a / (1.f + expf(-a)) * b);
            };
            if (r < rows) {
                if (n0 < nc) put(o0 * rows + r, vg[0], vu[0]);
                if (n1 < nc) put(o1 * rows + r, vg[1], vu[1]);
            }
            if (r + 8 < rows) {
                if (n0 < nc) put(o0 * rows + r + 8, vg[2], vu[2]);
                if (n1 < nc) put(o1 * rows + r + 8, vg[3], vu[3]);
            }
        }
    }
}
