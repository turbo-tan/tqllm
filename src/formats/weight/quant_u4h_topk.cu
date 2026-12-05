#include "quant_u4h.cuh"

namespace {

constexpr int kTopkChunks = 246;  // 3 x 82 SMs (RTX 3090), <= 256 so 246 * 16 = 3936 candidates fit 16/lane in warp merge

// Fused U4H / K3 matvec + per-warp register top-16: each warp 0..nc-1 tracks its column's top-16 in registers,
// avoiding writing/re-reading the full logit buffer and serializing column updates.
template <int FMT, bool DT>
__global__ void __launch_bounds__(256, 3) u4h_topk16_k(const uint8_t * w4, const __half2 * sm, const __half * xh,
                                                       int rows, int k, int nc, float * cv, uint32_t * ci, int nchunks) {
    __shared__ float red[8][32][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nb = k / 32;
    const uint32_t NEG1024 = 0xE400E400u;
    const int total_tiles = (rows + 15) / 16;

    float my_v = -CUDART_INF_F;
    uint32_t my_i = 0xffffffffu;
    float mv = -CUDART_INF_F;
    uint32_t mi = 0xffffffffu;

    auto beats = [](float a, uint32_t ai, float b, uint32_t bi) {
        return a > b || (a == b && ai < bi);
    };

    for (int tile = int(blockIdx.x); tile < total_tiles; tile += nchunks) {
        const int row0 = tile * 16;
        const int ra = min(row0 + g, rows - 1), rb = min(row0 + g + 8, rows - 1);
        float c[4] = {};
        for (int s0 = warp * 4; s0 < nb; s0 += 32) {
            const int s = s0 + t;
            const bool ok = s < nb;
            U4hTile<FMT, false, false> q;
            if constexpr (DT && FMT == 0) {
                if (ok) {
                    q.wa = __ldg(reinterpret_cast<const uint4 *>(w4 + u4h_block_off(ra, s, nb, 16, true)));
                    q.wb = __ldg(reinterpret_cast<const uint4 *>(w4 + u4h_block_off(rb, s, nb, 16, true)));
                    const __half2 pa = __ldg(sm + u4h_block_off(ra, s, nb, 1, true));
                    const __half2 pb = __ldg(sm + u4h_block_off(rb, s, nb, 1, true));
                    q.pk(pa, q.sa[0], q.ma[0]);
                    q.pk(pb, q.sb[0], q.mb[0]);
                    q.sa[1] = q.sa[0]; q.ma[1] = q.ma[0]; q.sb[1] = q.sb[0]; q.mb[1] = q.mb[0];
                }
            } else if constexpr (DT && FMT == 2) {
                if (ok) {
                    const auto * wpa = reinterpret_cast<const uint32_t *>(w4 + u4h_block_off(ra, s, nb, 12, true));
                    const auto * wpb = reinterpret_cast<const uint32_t *>(w4 + u4h_block_off(rb, s, nb, 12, true));
                    q.wa = make_uint4(__ldg(wpa), __ldg(wpa + 1), __ldg(wpa + 2), 0);
                    q.wb = make_uint4(__ldg(wpb), __ldg(wpb + 1), __ldg(wpb + 2), 0);
                    const auto * kh = reinterpret_cast<const uint8_t *>(sm);
                    const uint8_t * rca = kh + (int64_t(ra) * (k / 256) + s / 8) * 20;
                    const uint8_t * rcb = kh + (int64_t(rb) * (k / 256) + s / 8) * 20;
                    const float da = __half2float(__ldg(reinterpret_cast<const __half *>(rca + 16)));
                    const float db = __half2float(__ldg(reinterpret_cast<const __half *>(rcb + 16)));
                    const uint16_t sa2 = __ldg(reinterpret_cast<const uint16_t *>(rca + (s % 8) * 2));
                    const uint16_t sb2 = __ldg(reinterpret_cast<const uint16_t *>(rcb + (s % 8) * 2));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float fa = da * float(int8_t(uint8_t(sa2 >> (8 * h))));
                        const float fb = db * float(int8_t(uint8_t(sb2 >> (8 * h))));
                        q.pk(__floats2half2_rn(fa, -4.f * fa), q.sa[h], q.ma[h]);
                        q.pk(__floats2half2_rn(fb, -4.f * fb), q.sb[h], q.mb[h]);
                    }
                }
            } else {
                q.load(w4, sm, k, ra, rb, s, nb, ok);
            }
            uint4 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = make_uint4(0, 0, 0, 0);
            if (ok && g < nc) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(g) * k + int64_t(s) * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) x[i] = __ldg(&xp[i]);
            }
            auto deq = [&](uint32_t w, uint32_t sel, uint32_t su, uint32_t mu) {
                return hfma2u(hadd2u(__byte_perm(w, 0x64646464u, sel), NEG1024), su, mu);
            };
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t wa4[4], wb4[4];
                q.codes(h, s, ok, nullptr, wa4, wb4);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t d0 = deq(wa4[u], 0x5140, q.sa[h], q.ma[h]),
                                   d1 = deq(wb4[u], 0x5140, q.sb[h], q.mb[h]),
                                   d2 = deq(wa4[u], 0x5342, q.sa[h], q.ma[h]),
                                   d3 = deq(wb4[u], 0x5342, q.sb[h], q.mb[h]);
                    const uint4 xa = x[2 * h], xb = x[2 * h + 1];
                    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    mma_f16(c, d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                }
            }
        }
        // Barrier ensures warps finished reading prev tile's red before any warp overwrites it.
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp][lane][i] = c[i];
        __syncthreads();

        if (warp < nc) {
            const int p = lane & 15;
            const int src_lane = ((p & 7) << 2) | (warp >> 1);
            const int src_c = (warp & 1) + ((p >> 3) << 1);
            float val = 0.f;
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2) val += red[w2][src_lane][src_c];
            const uint32_t r = uint32_t(row0 + p);
            const bool active = lane < 16 && int(r) < rows;
            uint32_t hmask = __ballot_sync(0xffffffffu, active && beats(val, r, mv, mi));
            if (hmask && lane < 16) {
                while (hmask) {
                    const int bit = __ffs(hmask) - 1;
                    hmask &= hmask - 1;
                    const float nv = __shfl_sync(0xffffu, val, bit);
                    const uint32_t ni = uint32_t(row0 + bit);
                    if (!beats(nv, ni, mv, mi)) continue;
                    const int pos = __popc(__ballot_sync(0xffffu, beats(my_v, my_i, nv, ni)));
                    const float up_v = __shfl_up_sync(0xffffu, my_v, 1);
                    const uint32_t up_i = __shfl_up_sync(0xffffu, my_i, 1);
                    if (lane == pos) { my_v = nv; my_i = ni; }
                    else if (lane > pos) { my_v = up_v; my_i = up_i; }
                    mv = __shfl_sync(0xffffu, my_v, 15);
                    mi = __shfl_sync(0xffffu, my_i, 15);
                }
            }
        }
    }
    if (warp < nc && lane < 16) {
        const int64_t dst = (int64_t(warp) * nchunks + blockIdx.x) * 16 + lane;
        cv[dst] = my_v;
        ci[dst] = my_i;
    }
}

template <int ITEMS>
__global__ void __launch_bounds__(256) u4h_topk16_merge_k(const float * cv, const uint32_t * ci, int ncand,
                                                          float * vals, uint32_t * idx) {
    __shared__ float sv[8][16];
    __shared__ uint32_t si[8][16];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * v = cv + int64_t(row) * ncand;
    const uint32_t * ix = ci + int64_t(row) * ncand;
    float mv[ITEMS];
    uint32_t mi[ITEMS];
    const int base = warp * 32 * ITEMS;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = base + lane + j * 32;
        mv[j] = i < ncand ? v[i] : -CUDART_INF_F;
        mi[j] = i < ncand ? ix[i] : 0xffffffffu;
    }
    float lv = CUDART_INF_F;
    uint32_t li = 0xffffffffu;
    for (int r = 0; r < 16; ++r) {
        float bv = -CUDART_INF_F;
        uint32_t bi = 0xffffffffu;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const float a = mv[j];
            const uint32_t id = mi[j];
            if ((a < lv || (a == lv && id > li)) && (a > bv || (a == bv && id < bi))) {
                bv = a;
                bi = id;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) { sv[warp][r] = bv; si[warp][r] = bi; }
        lv = bv;
        li = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float c_v[4];
        uint32_t c_i[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k2 = lane + j * 32;
            c_v[j] = sv[k2 >> 4][k2 & 15];
            c_i[j] = si[k2 >> 4][k2 & 15];
        }
        float glv = CUDART_INF_F;
        uint32_t gli = 0xffffffffu;
        for (int r = 0; r < 16; ++r) {
            float bv = -CUDART_INF_F;
            uint32_t bi = 0xffffffffu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = c_v[j];
                const uint32_t id = c_i[j];
                if ((a < glv || (a == glv && id > gli)) && (a > bv || (a == bv && id < bi))) {
                    bv = a;
                    bi = id;
                }
            }
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                vals[int64_t(row) * 16 + r] = bv;
                idx[int64_t(row) * 16 + r] = bi;
            }
            glv = bv;
            gli = bi;
        }
    }
}

template <int FMT, bool DT>
void launch_u4h_topk16_impl(const uint8_t * w, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                            float * vals, uint32_t * idx, void * scratch, cudaStream_t s) {
    tqllm::require_mma("u4h_topk16");
    if (rows <= 0 || k <= 0 || ncols < 1) throw std::invalid_argument("u4h_topk16: invalid shape");
    if ((FMT == 2 && k % 256) || (k % 64)) throw std::invalid_argument("u4h_topk16: incompatible k");
    if (DT && k % 128) throw std::invalid_argument("u4h_topk16: tiled requires k % 128 == 0");
    const int nchunks = std::min(kTopkChunks, (rows + 15) / 16);
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(std::min(8, ncols)) * nchunks * 16);
    tqllm_dev::prefer_l1(reinterpret_cast<const void *>(u4h_topk16_k<FMT, DT>), 256);
    for (int b = 0; b < ncols; b += 8) {
        const int nc = std::min(8, ncols - b);
        const __half * xb = xh + size_t(b) * k;
        float * vb = vals + size_t(b) * 16;
        uint32_t * ib = idx + size_t(b) * 16;
        u4h_topk16_k<FMT, DT><<<nchunks, 256, 0, s>>>(w, sm, xb, rows, k, nc, cv, ci, nchunks);
        u4h_topk16_merge_k<16><<<nc, 256, 0, s>>>(cv, ci, nchunks * 16, vb, ib);
    }
}

}  // namespace

namespace tqllm_cuda {

size_t u4h_topk16_scratch_bytes(int ncols) {
    return size_t(std::min(8, std::max(1, ncols))) * size_t(kTopkChunks) * 16 * 8;
}

void u4h_topk16(const uint8_t * w4, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                float * vals, uint32_t * idx, void * scratch, cudaStream_t s, bool tiled) {
    if (tiled) launch_u4h_topk16_impl<0, true>(w4, sm, xh, rows, k, ncols, vals, idx, scratch, s);
    else launch_u4h_topk16_impl<0, false>(w4, sm, xh, rows, k, ncols, vals, idx, scratch, s);
}

void k3_topk16(const uint8_t * w3, const uint8_t * kr, const __half * xh, int rows, int k, int ncols,
               float * vals, uint32_t * idx, void * scratch, cudaStream_t s, bool tiled) {
    const auto * sm = reinterpret_cast<const __half2 *>(kr);
    if (tiled) launch_u4h_topk16_impl<2, true>(w3, sm, xh, rows, k, ncols, vals, idx, scratch, s);
    else launch_u4h_topk16_impl<2, false>(w3, sm, xh, rows, k, ncols, vals, idx, scratch, s);
}

}  // namespace tqllm_cuda
