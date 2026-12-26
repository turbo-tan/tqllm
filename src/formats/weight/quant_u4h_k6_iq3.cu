#include "quant_u4h_launch.cuh"  // split from quant.cu: dense u4h_launch for Q6_K (also stored tiled), IQ3_S, IQ3_XXS

namespace {
// CHAINS 1: one sum over the 8 blocks. CHAINS 2: blocks 0..3 and 4..7 summed apart, then added: the order of u4h_matvec_k at 256
// columns, so up + mix has the bits of the separate up launch + hc_mix. rs null: rs_x holds the normalized rows themselves.
// FMT 7 (Q6_K) or 15 (Q8_0)
template <int FMT, bool DT, bool HALF_ROW = false, int NT = 1, int CHAINS = 1>
__global__ void __launch_bounds__(128) mma_hc_up_mix_k(
    const uint8_t * __restrict__ w6, const __half2 * __restrict__ kr, const __half * __restrict__ lowh,
    const float * __restrict__ rs_x, const float * __restrict__ rs, const float * __restrict__ gamma,
    float * __restrict__ mixed, __half * __restrict__ mixed_h, int h, int nc) {
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row_base = int(blockIdx.x) * (HALF_ROW ? 8 : 16);
    if (row_base >= h) return;
    const int s = warp;  // stream 0..3
    const int ra = s * h + min(row_base + g, h - 1);
    const int rb = HALF_ROW ? ra : (s * h + min(row_base + g + 8, h - 1));
    const uint32_t NEG1024 = 0xE400E400u;
    float c[NT][4] = {}; [[maybe_unused]] float first[CHAINS == 2 ? NT : 1][4] = {};
    for (int sb = t; sb < 8; sb += 4) {
        if constexpr (CHAINS == 2) {  // braces: nvcc 12.8 on Windows loses the statement after a bare pragma here
            if (sb >= 4) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int i = 0; i < 4; ++i) { first[nt][i] = c[nt][i]; c[nt][i] = 0.f; }
            }
        }
        uint4 x[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[nt][i] = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (8 * nt + g < nc) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(lowh + int64_t(8 * nt + g) * 256 + int64_t(sb) * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) x[nt][i] = __ldg(&xp[i]);
            }
        }
        U4hTile<FMT, false, DT> q;
        q.load(w6, kr, 256, ra, rb, sb, 8, true);
        auto deq = [&](uint32_t w, uint32_t sel, uint32_t su, uint32_t mu) {
            return hfma2u(hadd2u(__byte_perm(w, 0x64646464u, sel), NEG1024), su, mu);
        };
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            uint32_t wa4[4], wb4[4];
            q.codes(hh, sb, true, nullptr, wa4, wb4);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t d0 = deq(wa4[u], 0x5140, q.sa[hh], q.ma[hh]), d1 = deq(wb4[u], 0x5140, q.sb[hh], q.mb[hh]),
                               d2 = deq(wa4[u], 0x5342, q.sa[hh], q.ma[hh]), d3 = deq(wb4[u], 0x5342, q.sb[hh], q.mb[hh]);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint4 xa = x[nt][2 * hh], xb = x[nt][2 * hh + 1];
                    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    mma_f16(c[nt], d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                }
            }
        }
    }
    if constexpr (CHAINS == 2) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) c[nt][i] = __fadd_rn(first[nt][i], c[nt][i]);
    }
    __shared__ float sm[4][8 * NT][HALF_ROW ? 8 : 16];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        sm[s][nt * 8 + 2 * t][g] = c[nt][0];
        sm[s][nt * 8 + 2 * t + 1][g] = c[nt][1];
        if constexpr (!HALF_ROW) {
            sm[s][nt * 8 + 2 * t][g + 8] = c[nt][2];
            sm[s][nt * 8 + 2 * t + 1][g + 8] = c[nt][3];
        }
    }
    __syncthreads();
    const int col0 = HALF_ROW ? (tid >> 3) : (tid >> 4), dr = HALF_ROW ? (tid & 7) : (tid & 15), j = row_base + dr;
    if ((!HALF_ROW || tid < 64) && j < h) {
        for (int col = col0; col < nc; col += 8) {
            float sum = 0.f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int64_t at = (int64_t(col) * 4 + st) * h + j;
                const float normed = rs ? __fmul_rn(__fmul_rn(rs_x[at], rs[col * 4 + st]), gamma[st * h + j]) : rs_x[at];
                const float gate = 1.f / (1.f + expf(-sm[st][col][dr]));
                sum = __fadd_rn(sum, __fmul_rn(normed, gate));
            }
            const float v = sum * 0.25f;
            const int64_t oi = int64_t(col) * h + j;
            mixed[oi] = v;
            if (mixed_h) mixed_h[oi] = __float2half_rn(v);
        }
    }
}

// FMT 7 (Q6_K) or 6 (Q5_K): the head's own format
template <int FMT, bool DT>
__device__ __forceinline__ void k6_rescore_argmax_body(
    const uint8_t * __restrict__ w6, const __half2 * __restrict__ kr, const __half * __restrict__ xh,
    const uint32_t * cand_row, int k, int c, uint32_t * __restrict__ out) {
    __shared__ float red[8][32][2];
    __shared__ float sv[16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nb = k / 32;
    // an empty slot (0xffffffff: fewer than 16 candidates had a finite score) reads row 0 and is left out below
    const uint32_t ca = cand_row[g], cb = cand_row[g + 8];
    const uint32_t ra = ca == 0xffffffffu ? 0u : ca, rb = cb == 0xffffffffu ? 0u : cb;
    const uint32_t NEG1024 = 0xE400E400u;
    float acc[4] = {};
    for (int s0 = warp * 4; s0 < nb; s0 += 32) {
        const int s = s0 + t;
        uint4 x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = make_uint4(0, 0, 0, 0);
        if (g == 0) {
            const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(c) * k + int64_t(s) * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = __ldg(&xp[i]);
        }
        U4hTile<FMT, false, DT> q;
        q.load(w6, kr, k, int(ra), int(rb), s, nb, true);
        auto deq = [&](uint32_t w, uint32_t sel, uint32_t su, uint32_t mu) {
            return hfma2u(hadd2u(__byte_perm(w, 0x64646464u, sel), NEG1024), su, mu);
        };
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t wa4[4], wb4[4];
            q.codes(h, s, true, nullptr, wa4, wb4);
            const uint4 xa = x[2 * h], xb = x[2 * h + 1];
            const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t d0 = deq(wa4[u], 0x5140, q.sa[h], q.ma[h]), d1 = deq(wb4[u], 0x5140, q.sb[h], q.mb[h]),
                               d2 = deq(wa4[u], 0x5342, q.sa[h], q.ma[h]), d3 = deq(wb4[u], 0x5342, q.sb[h], q.mb[h]);
                mma_f16(acc, d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
            }
        }
    }
    red[warp][lane][0] = acc[0];
    red[warp][lane][1] = acc[2];
    __syncthreads();
    if (warp == 0 && t == 0) {
        float v0 = 0.f, v2 = 0.f;
        for (int w2 = 0; w2 < 8; ++w2) {
            v0 += red[w2][lane][0];
            v2 += red[w2][lane][1];
        }
        sv[g] = v0;
        sv[g + 8] = v2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // a NaN score never wins; 0xffffffff (an invalid token for the caller) when no candidate is left
        float bv = -CUDART_INF_F;
        uint32_t bi = 0xffffffffu;
        for (int j = 0; j < 16; ++j) {
            const uint32_t id = cand_row[j];
            if (id != 0xffffffffu && (sv[j] > bv || (sv[j] == bv && id < bi))) bv = sv[j], bi = id;
        }
        out[c] = bi;
    }
}

template <int FMT, bool DT>
__global__ void __launch_bounds__(256) k6_rescore_argmax_k(
    const uint8_t * __restrict__ w6, const __half2 * __restrict__ kr, const __half * __restrict__ xh,
    const uint32_t * __restrict__ cand, int k, uint32_t * __restrict__ out) {
    const int c = int(blockIdx.x);
    k6_rescore_argmax_body<FMT, DT>(w6, kr, xh, cand + c * 16, k, c, out);
}

template <int FMT, bool DT>
__global__ void __launch_bounds__(256) k6_merge_rescore_argmax_k(
    const uint8_t * __restrict__ w6, const __half2 * __restrict__ kr, const __half * __restrict__ xh,
    const float * __restrict__ cv, const uint32_t * __restrict__ ci, int ncand, int k, uint32_t * __restrict__ out) {
    __shared__ float cand_v[16];
    __shared__ uint32_t cand_i[16];
    const int c = int(blockIdx.x);
    tqllm_cuda::u4h_topk16_merge_body<16>(cv, ci, ncand, c, cand_v, cand_i);
    __syncthreads();
    k6_rescore_argmax_body<FMT, DT>(w6, kr, xh, cand_i, k, c, out);
}
} // namespace

namespace tqllm_cuda {
TQ_U4H_BOTH(7);
TQ_U4H_LAUNCH(float, 7, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 7, true);
TQ_U4H_BOTH(4);
TQ_U4H_BOTH(5);

void k6_rescore_argmax(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * xh,
                       const uint32_t * cand, int k, int ncols, uint32_t * out, cudaStream_t s, int fmt) {
    if ((fmt != 6 && fmt != 7) || !w6 || !kr || !xh || !cand || !out || k <= 0 || k % 256 || ncols <= 0)
        throw std::invalid_argument("k6_rescore_argmax: invalid argument");
    const auto * kh = reinterpret_cast<const __half2 *>(kr);
    const auto launch = [&](auto tag) {  // C++17: the Windows build
        constexpr int F = decltype(tag)::value;
        if (tiled) k6_rescore_argmax_k<F, true><<<ncols, 256, 0, s>>>(w6, kh, xh, cand, k, out);
        else k6_rescore_argmax_k<F, false><<<ncols, 256, 0, s>>>(w6, kh, xh, cand, k, out);
    };
    if (fmt == 6) launch(std::integral_constant<int, 6>{}); else launch(std::integral_constant<int, 7>{});
}

void k6_merge_rescore_argmax(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * xh,
                             const void * scratch, int ncand, int k, int ncols, uint32_t * out, cudaStream_t s, int fmt) {
    if ((fmt != 6 && fmt != 7) || !w6 || !kr || !xh || !scratch || !out || ncand <= 0 || ncand > 16 * 256 || k <= 0 || k % 256 || ncols <= 0 || ncols > 16)
        throw std::invalid_argument("k6_merge_rescore_argmax: invalid argument");
    const auto * cv = static_cast<const float *>(scratch);
    const auto * ci = reinterpret_cast<const uint32_t *>(cv + size_t(ncols) * size_t(ncand));
    const auto * kh = reinterpret_cast<const __half2 *>(kr);
    const auto launch = [&](auto tag) {  // C++17: the Windows build
        constexpr int F = decltype(tag)::value;
        if (tiled) k6_merge_rescore_argmax_k<F, true><<<ncols, 256, 0, s>>>(w6, kh, xh, cv, ci, ncand, k, out);
        else k6_merge_rescore_argmax_k<F, false><<<ncols, 256, 0, s>>>(w6, kh, xh, cv, ci, ncand, k, out);
    };
    if (fmt == 6) launch(std::integral_constant<int, 6>{}); else launch(std::integral_constant<int, 7>{});
}

template <int CHAINS, int FMT = 7>
static void up_mix_launch(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * lowh, const float * rs_x, const float * rs,
                             const float * gamma, float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s) {
    if (!w6 || !kr || !lowh || !rs_x || (rs && !gamma) || !mixed || h <= 0 || h % 16 || ncols < 1)
        throw std::invalid_argument("mma_hc_up_mix: invalid shape");
    const bool half_row = h <= 2048;
    const unsigned grid = unsigned(half_row ? (h + 7) / 8 : (h + 15) / 16);
    const auto * kh = reinterpret_cast<const __half2 *>(kr);
    for (int c0 = 0; c0 < ncols; c0 += 16) {
        const int nc = std::min(16, ncols - c0);
        const auto go = [&](auto dt, auto half, auto nt) {
            constexpr bool DT = decltype(dt)::value, HALF = decltype(half)::value;
            constexpr int NT = decltype(nt)::value;
            mma_hc_up_mix_k<FMT, DT, HALF, NT, CHAINS><<<grid, 128, 0, s>>>(
                w6, kh, lowh + int64_t(c0) * 256, rs_x + int64_t(c0) * 4 * h, rs ? rs + int64_t(c0) * 4 : nullptr, gamma,
                mixed + int64_t(c0) * h, mixed_h ? mixed_h + int64_t(c0) * h : nullptr, h, nc);
        };
        const auto width = [&](auto dt, auto half) {
            if (nc > 8) go(dt, half, std::integral_constant<int, 2>{}); else go(dt, half, std::integral_constant<int, 1>{});
        };
        const auto rows = [&](auto dt) { if (half_row) width(dt, std::true_type{}); else width(dt, std::false_type{}); };
        if constexpr (FMT == 15) rows(std::false_type{});  // Q8_0 mixers are not stored tiled
        else if (tiled) rows(std::true_type{}); else rows(std::false_type{});
    }
}
void k6_mma_hc_up_mix_rs(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * lowh,
                         const float * rs_x, const float * rs, const float * gamma,
                         float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s) {
    if (!rs) throw std::invalid_argument("k6_mma_hc_up_mix_rs: no row scales");
    up_mix_launch<1>(w6, kr, tiled, lowh, rs_x, rs, gamma, mixed, mixed_h, h, ncols, s);
}
void k6_mma_hc_up_mix(const uint8_t * w6, const uint8_t * kr, bool tiled, const __half * lowh, const float * normalized,
                      float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s) {
    up_mix_launch<2>(w6, kr, tiled, lowh, normalized, nullptr, nullptr, mixed, mixed_h, h, ncols, s);
}
void i8h_mma_hc_up_mix(const int8_t * w8, const __half * sc, const __half * lowh, const float * x, const float * rs, const float * gamma,
                       float * mixed, __half * mixed_h, int h, int ncols, cudaStream_t s) {
    up_mix_launch<2, 15>(reinterpret_cast<const uint8_t *>(w8), reinterpret_cast<const uint8_t *>(sc), false, lowh, x, rs, gamma, mixed, mixed_h, h, ncols, s);
}

TQ_U4H_BOTH(20);
TQ_U4H_LAUNCH(float, 20, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 20, true);
} // namespace tqllm_cuda
