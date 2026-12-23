#include "quant_u4h.cuh"

namespace {

constexpr int kTopkChunks = 246;  // 3 x 82 SMs (RTX 3090), <= 256 so 246 * 16 = 3936 candidates fit 16/lane in warp merge

// Fused U4H / K3 matvec + per-warp register top-16: each warp 0..7 tracks its column's top-16 in registers,
// avoiding writing/re-reading the full logit buffer and serializing column updates.
template <int FMT, bool DT, int MT, int PASSES>
__global__ void __launch_bounds__(256) u4h_topk16_k(const uint8_t * w4, const __half2 * sm, const __half * xh,
                                                    int rows, int k, int nc, float * cv, uint32_t * ci, int nchunks) {
    __shared__ float red[8][32][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int nb = k / 32;
    const uint32_t NEG1024 = 0xE400E400u;
    const int total_tiles = (rows + 16 * MT - 1) / (16 * MT);

    float my_v[PASSES];
    uint32_t my_i[PASSES];
    float mv[PASSES];
    uint32_t mi[PASSES];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        my_v[p] = -CUDART_INF_F;
        my_i[p] = 0xffffffffu;
        mv[p] = -CUDART_INF_F;
        mi[p] = 0xffffffffu;
    }

    auto beats = [](float a, uint32_t ai, float b, uint32_t bi) {
        return a > b || (a == b && ai < bi);
    };
    auto deq = [&](uint32_t w, uint32_t sel, uint32_t su, uint32_t mu) {
        return hfma2u(hadd2u(__byte_perm(w, 0x64646464u, sel), NEG1024), su, mu);
    };

    for (int tile = int(blockIdx.x); tile < total_tiles; tile += nchunks) {
        const int base_row0 = tile * 16 * MT;
        float c[MT][PASSES][4] = {};
        for (int s0 = warp * 4; s0 < nb; s0 += 32) {
            const int s = s0 + t;
            const bool ok = s < nb;
            uint4 x[PASSES][4];
#pragma unroll
            for (int p = 0; p < PASSES; ++p) {
#pragma unroll
                for (int i = 0; i < 4; ++i) x[p][i] = make_uint4(0, 0, 0, 0);
                const int col_x = p * 8 + g;
                if (ok && col_x < nc) {
                    const uint4 * xp = reinterpret_cast<const uint4 *>(xh + int64_t(col_x) * k + int64_t(s) * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) x[p][i] = __ldg(&xp[i]);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int row0 = base_row0 + m * 16;
                if (row0 >= rows) break;
                const int ra = min(row0 + g, rows - 1), rb = min(row0 + g + 8, rows - 1);
                U4hTile<FMT, false, DT && (FMT == 16)> q;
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
#pragma unroll
                        for (int p = 0; p < PASSES; ++p) {
                            const uint4 xa = x[p][2 * h], xb = x[p][2 * h + 1];
                            const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                            mma_f16(c[m][p], d0, d1, d2, d3, xw[2 * u], xw[2 * u + 1]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int row0 = base_row0 + m * 16;
            if (row0 >= rows) break;
#pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int nc_pass = min(8, nc - p * 8);
                if (nc_pass <= 0) break;
                __syncthreads();
#pragma unroll
                for (int i = 0; i < 4; ++i) red[warp][lane][i] = c[m][p][i];
                __syncthreads();

                if (warp < nc_pass) {
                    const int pp = lane & 15;
                    const int src_lane = ((pp & 7) << 2) | (warp >> 1);
                    const int src_c = (warp & 1) + ((pp >> 3) << 1);
                    float val = 0.f;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) val += red[w2][src_lane][src_c];
                    const uint32_t r = uint32_t(row0 + pp);
                    const bool active = lane < 16 && int(r) < rows;
                    uint32_t hmask = __ballot_sync(0xffffffffu, active && beats(val, r, mv[p], mi[p]));
                    if (hmask && lane < 16) {
                        while (hmask) {
                            const int bit = __ffs(hmask) - 1;
                            hmask &= hmask - 1;
                            const float nv = __shfl_sync(0xffffu, val, bit);
                            const uint32_t ni = uint32_t(row0 + bit);
                            if (!beats(nv, ni, mv[p], mi[p])) continue;
                            const int pos = __popc(__ballot_sync(0xffffu, beats(my_v[p], my_i[p], nv, ni)));
                            const float up_v = __shfl_up_sync(0xffffu, my_v[p], 1);
                            const uint32_t up_i = __shfl_up_sync(0xffffu, my_i[p], 1);
                            if (lane == pos) { my_v[p] = nv; my_i[p] = ni; }
                            else if (lane > pos) { my_v[p] = up_v; my_i[p] = up_i; }
                            mv[p] = __shfl_sync(0xffffu, my_v[p], 15);
                            mi[p] = __shfl_sync(0xffffu, my_i[p], 15);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int col = p * 8 + warp;
        if (col < nc && lane < 16) {
            const int64_t dst = (int64_t(col) * nchunks + blockIdx.x) * 16 + lane;
            cv[dst] = my_v[p];
            ci[dst] = my_i[p];
        }
    }
}

template <int ITEMS>
__global__ void __launch_bounds__(256) u4h_topk16_merge_k(const float * cv, const uint32_t * ci, int ncand,
                                                          float * vals, uint32_t * idx) {
    const int row = blockIdx.x;
    tqllm_cuda::u4h_topk16_merge_body<ITEMS>(cv, ci, ncand, row, vals + int64_t(row) * 16, idx + int64_t(row) * 16);
}

inline int topk16_nchunks(int rows) {
    static const int sm_aligned_chunks = [] {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 && sms <= kTopkChunks)
            return std::min(kTopkChunks, (kTopkChunks / sms) * sms);
        return kTopkChunks;
    }();
    return std::min(sm_aligned_chunks, (rows + 16 * 2 - 1) / (16 * 2));
}

template <int FMT, bool DT, int MT = 2>
int launch_u4h_topk16_batch(const uint8_t * w, const __half2 * sm, const __half * xh, int rows, int k, int nc,
                            float * cv, uint32_t * ci, cudaStream_t s) {
    const int nchunks = topk16_nchunks(rows);
    if (nc <= 8) {
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(u4h_topk16_k<FMT, DT, MT, 1>), 256);
        u4h_topk16_k<FMT, DT, MT, 1><<<nchunks, 256, 0, s>>>(w, sm, xh, rows, k, nc, cv, ci, nchunks);
    } else {
        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(u4h_topk16_k<FMT, DT, MT, 2>), 256);
        u4h_topk16_k<FMT, DT, MT, 2><<<nchunks, 256, 0, s>>>(w, sm, xh, rows, k, nc, cv, ci, nchunks);
    }
    return nchunks;
}

template <int FMT, bool DT>
void launch_u4h_topk16_impl(const uint8_t * w, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                            float * vals, uint32_t * idx, void * scratch, cudaStream_t s) {
    tqllm::require_mma("u4h_topk16");
    if (rows <= 0 || k <= 0 || ncols < 1) throw std::invalid_argument("u4h_topk16: invalid shape");
    if ((FMT == 2 && k % 256) || (k % 64)) throw std::invalid_argument("u4h_topk16: incompatible k");
    if (DT && k % 128) throw std::invalid_argument("u4h_topk16: tiled requires k % 128 == 0");
    const int nchunks = topk16_nchunks(rows);
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(std::min(16, ncols)) * nchunks * 16);
    for (int b = 0; b < ncols; b += 16) {
        const int nc = std::min(16, ncols - b);
        if (nc > 8) launch_u4h_topk16_batch<FMT, DT, 4>(w, sm, xh + size_t(b) * k, rows, k, nc, cv, ci, s);
        else launch_u4h_topk16_batch<FMT, DT>(w, sm, xh + size_t(b) * k, rows, k, nc, cv, ci, s);
        u4h_topk16_merge_k<16><<<nc, 256, 0, s>>>(cv, ci, nchunks * 16, vals + size_t(b) * 16, idx + size_t(b) * 16);
    }
}

template <int FMT, bool DT>
int launch_u4h_topk16_chunks_impl(const uint8_t * w, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                                  void * scratch, cudaStream_t s) {
    tqllm::require_mma("u4h_topk16_chunks");
    if (rows <= 0 || k <= 0 || ncols < 1 || ncols > 16) throw std::invalid_argument("u4h_topk16_chunks: invalid shape");
    if ((FMT == 2 && k % 256) || (k % 64)) throw std::invalid_argument("u4h_topk16_chunks: incompatible k");
    if (DT && k % 128) throw std::invalid_argument("u4h_topk16_chunks: tiled requires k % 128 == 0");
    const int nchunks = topk16_nchunks(rows);
    auto * cv = static_cast<float *>(scratch);
    auto * ci = reinterpret_cast<uint32_t *>(cv + size_t(ncols) * nchunks * 16);
    static const int env_mt = std::getenv("TQLLM_TOPK_MT") ? std::atoi(std::getenv("TQLLM_TOPK_MT")) : 0;
    if constexpr (FMT == 2 && DT) {
        if (env_mt == 1)
            launch_u4h_topk16_batch<FMT, DT, 1>(w, sm, xh, rows, k, ncols, cv, ci, s);
        else if (ncols > 8 && env_mt != 2)
            launch_u4h_topk16_batch<FMT, DT, 4>(w, sm, xh, rows, k, ncols, cv, ci, s);
        else
            launch_u4h_topk16_batch<FMT, DT, 2>(w, sm, xh, rows, k, ncols, cv, ci, s);
    } else if (ncols > 8) {
        launch_u4h_topk16_batch<FMT, DT, 4>(w, sm, xh, rows, k, ncols, cv, ci, s);
    } else {
        launch_u4h_topk16_batch<FMT, DT, 2>(w, sm, xh, rows, k, ncols, cv, ci, s);
    }
    return nchunks * 16;
}

}  // namespace

namespace tqllm_cuda {

size_t u4h_topk16_scratch_bytes(int ncols) {
    return size_t(std::min(16, std::max(1, ncols))) * size_t(kTopkChunks) * 16 * 8;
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

void nvf4_topk16(const uint8_t * w4, const void * aux, const __half * xh, int rows, int k, int ncols,
                 float * vals, uint32_t * idx, void * scratch, cudaStream_t s, bool tiled) {
    const auto * sm = reinterpret_cast<const __half2 *>(aux);
    if (tiled) launch_u4h_topk16_impl<16, true>(w4, sm, xh, rows, k, ncols, vals, idx, scratch, s);
    else launch_u4h_topk16_impl<16, false>(w4, sm, xh, rows, k, ncols, vals, idx, scratch, s);
}

int u4h_topk16_chunks(const uint8_t * w4, const __half2 * sm, const __half * xh, int rows, int k, int ncols,
                      void * scratch, cudaStream_t s, bool tiled) {
    return tiled ? launch_u4h_topk16_chunks_impl<0, true>(w4, sm, xh, rows, k, ncols, scratch, s)
                 : launch_u4h_topk16_chunks_impl<0, false>(w4, sm, xh, rows, k, ncols, scratch, s);
}

int k3_topk16_chunks(const uint8_t * w3, const uint8_t * kr, const __half * xh, int rows, int k, int ncols,
                     void * scratch, cudaStream_t s, bool tiled) {
    const auto * sm = reinterpret_cast<const __half2 *>(kr);
    return tiled ? launch_u4h_topk16_chunks_impl<2, true>(w3, sm, xh, rows, k, ncols, scratch, s)
                 : launch_u4h_topk16_chunks_impl<2, false>(w3, sm, xh, rows, k, ncols, scratch, s);
}

}  // namespace tqllm_cuda
