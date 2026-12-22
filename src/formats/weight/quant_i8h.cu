#include "quant_common.cuh"

namespace {

using namespace tqllm_cuda;

#include "quant_q6k_i8h.inc"

// Q8_0 -> int8 + FP16 scale per 16: exact (a Q8_0 block is 32 int8 values with one FP16 scale; both halves take it).
// One thread per 16-group.
__global__ void q8_0_to_i8_k(const uint8_t * w, int8_t * w8, __half * sc, int64_t ngroups) {
    const int64_t gi = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gi >= ngroups) return;
    const uint8_t * blk = w + (gi / 2) * 34;
    const int8_t * q = reinterpret_cast<const int8_t *>(blk + 2) + (gi % 2) * 16;
    for (int t = 0; t < 16; ++t) w8[gi * 16 + t] = q[t];
    sc[gi] = reinterpret_cast<const __half *>(blk)[0];
}

// Q5_K -> int8 + FP16 scale per 16 (symmetric, max-abs / 127): the affine Q5_K values are not exactly representable,
// int8 adds about 1/8 of a Q5_K step of error. One thread per 16-group.
__global__ void q5k_to_i8_k(const uint8_t * w, int8_t * w8, __half * sc, int64_t ngroups) {
    const int64_t gi = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gi >= ngroups) return;
    const uint8_t * blk = w + (gi / 16) * 176;
    const int e0 = int(gi % 16) * 16, j = e0 / 32;
    const uint8_t *scr = blk + 4, *qh = blk + 16, *qs = blk + 48;
    int s, m;
    if (j < 4) {
        s = scr[j] & 63;
        m = scr[j + 4] & 63;
    } else {
        s = (scr[j + 4] & 0xF) | ((scr[j - 4] >> 6) << 4);
        m = (scr[j + 4] >> 4) | ((scr[j] >> 6) << 4);
    }
    const float d = __half2float(reinterpret_cast<const __half *>(blk)[0]) * float(s);
    const float mn = __half2float(reinterpret_cast<const __half *>(blk)[1]) * float(m);
    float v[16], amax = 0.f;
    for (int t = 0; t < 16; ++t) {
        const int l = (e0 + t) % 32;
        const uint8_t q = qs[32 * (j / 2) + l];
        const int c = (j % 2 ? q >> 4 : q & 0xF) + ((qh[l] >> j) & 1) * 16;
        v[t] = d * float(c) - mn;
        amax = fmaxf(amax, fabsf(v[t]));
    }
    const __half sh = __float2half_rn(amax / 127.f);
    const float st = __half2float(sh), inv = st > 0.f ? 1.f / st : 0.f;
    for (int t = 0; t < 16; ++t) w8[gi * 16 + t] = int8_t(max(-127, min(127, __float2int_rn(v[t] * inv))));
    sc[gi] = sh;
}

// Exact int8 re-score of 16 candidate rows per column (candidates from the 4-bit head), argmax (ties -> lower id).
// Weight rounding as in i8h_matvec_k (q * s in FP16), FP32 accumulation. grid = ncols, 16 warps (one per candidate).
__global__ void __launch_bounds__(512) i8h_rescore_argmax_k(const int8_t * w8, const __half * sc, const __half * xh,
                                                            const uint32_t * cand, int k, uint32_t * out, float * scores) {
    __shared__ float sv[16];
    const int c = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t row = cand[c * 16 + warp];
    const int8_t * wr = w8 + int64_t(row) * k;
    const __half * sr = sc + int64_t(row) * (k / 16);
    const __half * xr = xh + int64_t(c) * k;
    float acc = 0.f;
    for (int i = lane * 8; i < k; i += 256) {
        const uint2 wq = __ldg(reinterpret_cast<const uint2 *>(wr + i));
        const uint4 xq = __ldg(reinterpret_cast<const uint4 *>(xr + i));
        const __half s = sr[i / 16];
        const int8_t * wb = reinterpret_cast<const int8_t *>(&wq);
        const __half * xv = reinterpret_cast<const __half *>(&xq);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc += __half2float(__hmul(__int2half_rn(wb[e]), s)) * __half2float(xv[e]);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        sv[warp] = acc;
        if (scores) scores[c * 16 + warp] = acc;  // exact logits of the 16 candidates (sampling)
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0];
        uint32_t bi = cand[c * 16];
        for (int j = 1; j < 16; ++j) {
            const uint32_t id = cand[c * 16 + j];
            if (sv[j] > bv || (sv[j] == bv && id < bi)) bv = sv[j], bi = id;
        }
        out[c] = bi;
    }
}

// Pack one 256-weight block into k3 format (Q3_K symmetric -4..3 with 5-bit per-16 scales and FP16 block d).
template <typename LoadFn>
__device__ __forceinline__ void k3_pack_blk(int64_t b, uint8_t * w3, uint8_t * kr, LoadFn load_val) {
    float scl[16], dmax = 0.f;
    for (int j = 0; j < 16; ++j) {
        float lo = 0.f, hi = 0.f;
        for (int i = 0; i < 16; ++i) {
            const float v = load_val(j * 16 + i);
            lo = fminf(lo, v), hi = fmaxf(hi, v);
        }
        scl[j] = fmaxf(hi / 3.f, -lo / 4.f);
        dmax = fmaxf(dmax, scl[j]);
    }
    const __half hd = __float2half_rn(dmax / 31.f);
    const float d = __half2float(hd);
    uint8_t * o = w3 + b * 96;
    uint8_t * r = kr + b * 20;
    for (int i = 0; i < 96; ++i) o[i] = 0;
    for (int j = 0; j < 16; ++j) {
        const int sj = d > 0.f ? max(scl[j] > 0.f ? 1 : 0, min(31, __float2int_rn(scl[j] / d))) : 0;
        r[(j / 2) * 2 + j % 2] = uint8_t(int8_t(sj));  // index (32-block % 8) * 2 + half == j
        const float s = d * float(sj);
        for (int i = 0; i < 16; ++i) {
            const int e = j * 16 + i;
            const float v = load_val(e);
            const int q = s > 0.f ? max(-4, min(3, __float2int_rn(v / s))) : 0;
            const int code = q + 4;
            uint8_t * ob = o + (e / 32) * 12;
            const int g = (e % 32) / 16, ei = e % 16, u = ei / 4, jj = ei % 4;
            ob[g * 4 + jj] |= uint8_t((code & 3) << (2 * u));
            ob[8 + jj] |= uint8_t((code >> 2) << (u + 4 * g));
        }
    }
    *reinterpret_cast<__half *>(r + 16) = hd;
    r[18] = r[19] = 0;
}

__global__ void k3_from_i8h_k(const int8_t * w8, const __half * sc, uint8_t * w3, uint8_t * kr, int64_t nblk) {
    const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    k3_pack_blk(b, w3, kr, [&](int e) {
        return float(w8[b * 256 + e]) * __half2float(sc[b * 16 + e / 16]);
    });
}

__global__ void k3_from_half_k(const __half * w, uint8_t * w3, uint8_t * kr, int64_t nblk) {
    const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    k3_pack_blk(b, w3, kr, [&](int e) { return __half2float(w[b * 256 + e]); });
}

} // namespace

namespace tqllm_cuda {

void q6k_matvec(const void * w, const float * x, float * y, int rows, int k, int ncols, cudaStream_t s) {
    if (k % Q6K_BLOCK) throw std::invalid_argument("q6k_matvec: k must be a multiple of 256");
    switch (ncols) {
        case 1: return q6k_launch<1>(w, x, y, rows, k, s);
        case 2: return q6k_launch<2>(w, x, y, rows, k, s);
        case 3: return q6k_launch<3>(w, x, y, rows, k, s);
        case 4: return q6k_launch<4>(w, x, y, rows, k, s);
        case 5: return q6k_launch<5>(w, x, y, rows, k, s);
        case 6: return q6k_launch<6>(w, x, y, rows, k, s);
        case 7: return q6k_launch<7>(w, x, y, rows, k, s);
        case 8: return q6k_launch<8>(w, x, y, rows, k, s);
        case 9: return q6k_launch<9>(w, x, y, rows, k, s);
        case 10: return q6k_launch<10>(w, x, y, rows, k, s);
        case 11: return q6k_launch<11>(w, x, y, rows, k, s);
        case 12: return q6k_launch<12>(w, x, y, rows, k, s);
        case 13: return q6k_launch<13>(w, x, y, rows, k, s);
        case 14: return q6k_launch<14>(w, x, y, rows, k, s);
        case 15: return q6k_launch<15>(w, x, y, rows, k, s);
        default: throw std::invalid_argument("q6k_matvec: 1..16 columns");
    }
}

void q6k_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t s) {
    q6k_row_k<<<(k + 255) / 256, 256, 0, s>>>(static_cast<const uint8_t *>(w), row, y, k);
}

void embed_multi_q6k(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    q6k_row_k<<<dim3((k + 255) / 256, n), 256, 0, s>>>(static_cast<const uint8_t *>(w), 0, y, k, dtok);
}

void q5k_to_i8(const void * q5k, int8_t * w8, __half * sc, int rows, int k, cudaStream_t s) {
    require_device_memory(q5k, "q5k_to_i8 source"); require_device_memory(w8, "q5k_to_i8 int8 rows"); require_device_memory(sc, "q5k_to_i8 scales");
    const int64_t ng = int64_t(rows) * k / 16;
    q5k_to_i8_k<<<int((ng + 255) / 256), 256, 0, s>>>(static_cast<const uint8_t *>(q5k), w8, sc, ng);
}

void q8_0_to_i8(const void * q8, int8_t * w8, __half * sc, int rows, int k, cudaStream_t s) {
    require_device_memory(q8, "q8_0_to_i8 source"); require_device_memory(w8, "q8_0_to_i8 int8 rows"); require_device_memory(sc, "q8_0_to_i8 scales");
    if (k % 32) throw std::invalid_argument("q8_0_to_i8: row length not a multiple of 32");
    const int64_t ng = int64_t(rows) * k / 16;
    q8_0_to_i8_k<<<int((ng + 255) / 256), 256, 0, s>>>(static_cast<const uint8_t *>(q8), w8, sc, ng);
}

void q6k_to_i8(const void * q6k, int8_t * w8, __half * sc, int rows, int k, cudaStream_t s) {
    require_device_memory(q6k, "q6k_to_i8 source"); require_device_memory(w8, "q6k_to_i8 int8 rows"); require_device_memory(sc, "q6k_to_i8 scales");
    const int64_t n = int64_t(rows) * k;
    q6k_to_i8_k<<<int((n + 255) / 256), 256, 0, s>>>(static_cast<const uint8_t *>(q6k), w8, sc, rows, k);
}

// With the int8 head in host memory (fit, 12/16 GB cards) this is a deliberate zero-copy gather: 16 candidate rows per
// column, ids from the device's 4-bit top-k inside captured graphs; not guarded (zero_copy_guard.hpp)
void i8h_rescore_argmax(const int8_t * w8, const __half * sc, const __half * xh, const uint32_t * cand, int k,
                        int ncols, uint32_t * out, cudaStream_t s, float * scores) {
    if (k % 256) throw std::invalid_argument("i8h_rescore_argmax: k must be a multiple of 256");
    i8h_rescore_argmax_k<<<ncols, 512, 0, s>>>(w8, sc, xh, cand, k, out, scores);
}

void i8h_matvec(const int8_t * w8, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols,
                cudaStream_t s) {
    if (!tqllm::has_mma_m16n8()) {
        volta::kq_gemv(15, reinterpret_cast<const uint8_t *>(w8), sc, xh, y, rows, k, ncols, s);
        return;
    }
    const int grid = (rows + 15) / 16;
    switch (ncols) {
        case 1: i8h_matvec_k<1><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 2: i8h_matvec_k<2><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 3: i8h_matvec_k<3><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 4: i8h_matvec_k<4><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 5: i8h_matvec_k<5><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 6: i8h_matvec_k<6><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 7: i8h_matvec_k<7><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 8: i8h_matvec_k<8><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 9: i8h_matvec_k<9><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 10: i8h_matvec_k<10><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 11: i8h_matvec_k<11><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 12: i8h_matvec_k<12><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 13: i8h_matvec_k<13><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 14: i8h_matvec_k<14><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        case 15: i8h_matvec_k<15><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k); break;
        default: throw std::invalid_argument("i8h_matvec: 1..16 columns");
    }
}

void i8h_quantize(const float * x, int8_t * w8, __half * sc, int64_t n, cudaStream_t s) {
    const int64_t ng = n / 16;
    i8h_quantize_k<<<int((ng + 255) / 256), 256, 0, s>>>(x, w8, sc, ng);
}

void i8h_matvec_bf16(const int8_t * w8, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k,
                     int ncols, cudaStream_t s, int ldy) {
    if (!tqllm::has_mma_m16n8()) {
        volta::kq_gemv(15, reinterpret_cast<const uint8_t *>(w8), sc, xh, y, rows, k, ncols, s, ldy);
        return;
    }
    const int grid = (rows + 15) / 16;
    switch (ncols) {
        case 1: i8h_matvec_k<1, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 2: i8h_matvec_k<2, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 3: i8h_matvec_k<3, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 4: i8h_matvec_k<4, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 5: i8h_matvec_k<5, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 6: i8h_matvec_k<6, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 7: i8h_matvec_k<7, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 8: i8h_matvec_k<8, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 9: i8h_matvec_k<9, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 10: i8h_matvec_k<10, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 11: i8h_matvec_k<11, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 12: i8h_matvec_k<12, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 13: i8h_matvec_k<13, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 14: i8h_matvec_k<14, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        case 15: i8h_matvec_k<15, __nv_bfloat16><<<grid, 256, 0, s>>>(w8, sc, xh, y, rows, k, ldy); break;
        default: throw std::invalid_argument("i8h_matvec_bf16: 1..16 columns");
    }
}

void k3_from_i8h(const int8_t * w8, const __half * sc, uint8_t * w3, uint8_t * kr, int64_t n, cudaStream_t s) {
    require_device_memory(w8, "k3_from_i8h int8 rows"); require_device_memory(sc, "k3_from_i8h scales");
    const int64_t nblk = n / 256;
    k3_from_i8h_k<<<unsigned((nblk + 127) / 128), 128, 0, s>>>(w8, sc, w3, kr, nblk);
}

void k3_from_half(const __half * w, uint8_t * w3, uint8_t * kr, int64_t n, cudaStream_t s) {
    require_device_memory(w, "k3_from_half fp16 rows");
    const int64_t nblk = n / 256;
    if (nblk > 0) k3_from_half_k<<<unsigned((nblk + 127) / 128), 128, 0, s>>>(w, w3, kr, nblk);
}

void u4h_from_i8h(const int8_t * w8, const __half * sc, uint8_t * w4, __half2 * sm, int64_t n, cudaStream_t s) {
    require_device_memory(w8, "u4h_from_i8h int8 rows"); require_device_memory(sc, "u4h_from_i8h scales");
    require_device_memory(w4, "u4h_from_i8h 4-bit rows"); require_device_memory(sm, "u4h_from_i8h 4-bit scales");
    const int64_t nblk = n / 32;
    u4h_from_i8h_k<<<unsigned((nblk + 255) / 256), 256, 0, s>>>(w8, sc, w4, sm, nblk);
}

} // namespace tqllm_cuda
