// HC row-scale norm and combine-norm kernels split from qwen4exp.cu (v4 paths uniform for float and BF16 on sm_70+)
#include "qwen4exp_gemv.cuh"
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {
namespace {
template<class T> __device__ __forceinline__ void store_norm4(const float4 & v, const float4 & g, float inv, T * ob, __nv_bfloat16 * ob2, int b) {
    const float a0 = __fmul_rn(__fmul_rn(v.x, inv), g.x), a1 = __fmul_rn(__fmul_rn(v.y, inv), g.y);
    const float a2 = __fmul_rn(__fmul_rn(v.z, inv), g.z), a3 = __fmul_rn(__fmul_rn(v.w, inv), g.w);
    ob[b] = img16<T>(a0); ob[b + 1] = img16<T>(a1); ob[b + 2] = img16<T>(a2); ob[b + 3] = img16<T>(a3);
    if (ob2) {
        ob2[b] = __float2bfloat16_rn(a0); ob2[b + 1] = __float2bfloat16_rn(a1);
        ob2[b + 2] = __float2bfloat16_rn(a2); ob2[b + 3] = __float2bfloat16_rn(a3);
    }
}
template<class T, class R = float>
__global__ void norm_rs_k(const R * x, const float * gamma, float * rs, T * outb, int h, int c, float eps, __nv_bfloat16 * outb2 = nullptr) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n4 = h >> 2;
    const R * src = x + int64_t(row) * h; const float * gm = gamma + (row % c) * h;
    float sum = 0.f; float4 kv4[4]; const bool v4 = (h & 3) == 0 && h <= 4096;
    if (v4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = tid + 256 * k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < n4) {
                if constexpr (std::is_same_v<R, float>) v = reinterpret_cast<const float4 *>(src)[j];
                else {
                    const uint2 p = reinterpret_cast<const uint2 *>(src)[j];
                    const __nv_bfloat16 * b = reinterpret_cast<const __nv_bfloat16 *>(&p);
                    v = make_float4(rdf(b[0]), rdf(b[1]), rdf(b[2]), rdf(b[3]));
                }
            }
            kv4[k] = v; sum = hc_sq_acc4(sum, v);
        }
    } else for (int j = tid; j < h; j += 256) { const float v = rdf(src[j]); sum = hc_sq_acc(sum, v); }
    for (int d = 16; d; d >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d));
    __shared__ float ws[8]; if (!lane) ws[warp] = sum; __syncthreads();
    if (!warp) { float v = lane < 8 ? ws[lane] : 0.f; for (int d = 4; d; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d)); if (!lane) { ws[0] = hc_rsqrt_mean(v, h, eps); rs[row] = ws[0]; } }
    __syncthreads(); const float inv = ws[0];
    if (v4) {
        const float4 * g4 = reinterpret_cast<const float4 *>(gm); T * ob = outb + int64_t(row) * h; __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { const int j = tid + 256 * k; if (j < n4) store_norm4(kv4[k], g4[j], inv, ob, ob2, j << 2); }
        return;
    }
    for (int j = tid; j < h; j += 256) {
        const float v = __fmul_rn(__fmul_rn(rdf(src[j]), inv), gm[j]);
        outb[int64_t(row) * h + j] = img16<T>(v);
        if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v);
    }
}
template<class T, class RI = float, class RO = float>
__global__ void combine_norm_rs_k(const RI * residual, const float * block, const float * inject, RO * out, const float * gamma,
                                  float * rs, T * outb, int h, int c, float eps, __nv_bfloat16 * outb2 = nullptr) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, token = row / c, stream = row % c, n4 = h >> 2;
    const float scatter = hc_scatter(inject[token * c + stream], c);
    const RI * res = residual + int64_t(row) * h; const float * blk = block + int64_t(token) * h; RO * dst = out + int64_t(row) * h;
    const float * gm = gamma + stream * h; float sum = 0.f; float4 kv4[4];
    const bool v4 = (h & 3) == 0 && h <= 4096;
    if (v4) {
        const float4 * b4 = reinterpret_cast<const float4 *>(blk);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = tid + 256 * k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < n4) {
                float4 rv;
                if constexpr (std::is_same_v<RI, float>) rv = reinterpret_cast<const float4 *>(res)[j];
                else {
                    const uint2 p = reinterpret_cast<const uint2 *>(res)[j];
                    const __nv_bfloat16 * b = reinterpret_cast<const __nv_bfloat16 *>(&p);
                    rv = make_float4(rdf(b[0]), rdf(b[1]), rdf(b[2]), rdf(b[3]));
                }
                const float4 bv = b4[j];
                v = make_float4(rdf(wr<RO>(__fadd_rn(rv.x, __fmul_rn(bv.x, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.y, __fmul_rn(bv.y, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.z, __fmul_rn(bv.z, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.w, __fmul_rn(bv.w, scatter)))));
                if constexpr (std::is_same_v<RO, float>) reinterpret_cast<float4 *>(dst)[j] = v;
                else {
                    const __nv_bfloat16 b[4] = {wr<RO>(v.x), wr<RO>(v.y), wr<RO>(v.z), wr<RO>(v.w)};
                    reinterpret_cast<uint2 *>(dst)[j] = *reinterpret_cast<const uint2 *>(b);
                }
            }
            kv4[k] = v; sum = hc_sq_acc4(sum, v);
        }
    } else for (int j = tid; j < h; j += 256) { const float v = rdf(wr<RO>(__fadd_rn(rdf(res[j]), __fmul_rn(blk[j], scatter)))); dst[j] = wr<RO>(v); sum = hc_sq_acc(sum, v); }
    for (int d = 16; d; d >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d));
    __shared__ float ws[8]; if (!lane) ws[warp] = sum; __syncthreads();
    if (!warp) { float v = lane < 8 ? ws[lane] : 0.f; for (int d = 4; d; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d)); if (!lane) { ws[0] = hc_rsqrt_mean(v, h, eps); rs[row] = ws[0]; } }
    __syncthreads(); const float inv = ws[0];
    if (v4) {
        const float4 * g4 = reinterpret_cast<const float4 *>(gm); T * ob = outb + int64_t(row) * h; __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
        #pragma unroll
        for (int k = 0; k < 4; ++k) { const int j = tid + 256 * k; if (j < n4) store_norm4(kv4[k], g4[j], inv, ob, ob2, j << 2); }
        return;
    }
    for (int j = tid; j < h; j += 256) {
        const float v = __fmul_rn(__fmul_rn(rdf(dst[j]), inv), gm[j]);
        outb[int64_t(row) * h + j] = img16<T>(v);
        if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v);
    }
}
template<class RI, class RO> static void combine_norm_rs_h_run(const RI * residual, const float * block, const float * inject, RO * out, const float * gamma,
                                                               float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    hc_shape(h, c, n);
    if (!residual || !block || !inject || !out || !gamma || !rs || !outh || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC combine + norm (rs, fp16): invalid pointer or epsilon");
    combine_norm_rs_k<<<c * n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb);
}
template<class R> static void norm_rs_h_run(const R * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                                            __nv_bfloat16 * outb) {
    hc_shape(h, c, n);
    if (!x || !gamma || !rs || !outh || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm (rs, fp16): invalid pointer or epsilon");
    norm_rs_k<<<c * n, 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb);
}
}  // namespace

void hc_combine_norm_rs_bf16(const float * residual, const float * block, const float * inject, float * out, const float * gamma,
                             float * rs, __nv_bfloat16 * outb, int h, int c, int n, float eps, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!residual || !block || !inject || !out || !gamma || !rs || !outb || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC combine + norm (rs): invalid pointer or epsilon");
    combine_norm_rs_k<<<c * n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outb, h, c, eps);
}
void hc_combine_norm_rs_h(const float * residual, const float * block, const float * inject, float * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_combine_norm_rs_h(const float * residual, const float * block, const float * inject, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_combine_norm_rs_h(const __nv_bfloat16 * residual, const float * block, const float * inject, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_norm_rs_bf16(const float * x, const float * gamma, float * rs, __nv_bfloat16 * outb, int h, int c, int n, float eps, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!x || !gamma || !rs || !outb || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm (rs): invalid pointer or epsilon");
    norm_rs_k<<<c * n, 256, 0, s>>>(x, gamma, rs, outb, h, c, eps);
}
void hc_norm_rs_h(const float * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                  __nv_bfloat16 * outb) { norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb); }
void hc_norm_rs_h(const __nv_bfloat16 * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                  __nv_bfloat16 * outb) { norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb); }
template <typename OutT>
__global__ void fn_gather_q5k_rows_k(const uint8_t * table, const int * ids, OutT * out, int hidden, int n, int vocab) {
    const int blk = int(blockIdx.x), row = int(blockIdx.y);
    const int j = int(threadIdx.x) >> 5, l = int(threadIdx.x) & 31;
    const int id = ids[row];
    const size_t dst = size_t(row) * size_t(hidden) + size_t(blk) * 256 + size_t(threadIdx.x);
    if (id < 0 || id >= vocab) {
        out[dst] = OutT(0.f);
        return;
    }
    const size_t row_bytes = size_t(hidden >> 8) * 176;
    const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 176;
    const uint32_t d_dm = *reinterpret_cast<const uint32_t *>(b);
    const float d = __half2float(__ushort_as_half(uint16_t(d_dm & 0xFFFFu)));
    const float mn = __half2float(__ushort_as_half(uint16_t(d_dm >> 16)));
    const uint8_t * sc = b + 4, * qh = b + 16, * q = b + 48;
    uint8_t s, m;
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const uint8_t qb = q[32 * (j >> 1) + l];
    const int v = ((j & 1) ? (qb >> 4) : (qb & 0xF)) + (((qh[l] >> j) & 1) << 4);
    const float val = __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(v)), __fmul_rn(mn, float(m)));
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) out[dst] = __float2bfloat16_rn(val);
    else out[dst] = val;
}
void fn_gather_q5k_rows_f32(const uint8_t * table, const int * ids, float * out, int hidden, int n, int vocab, cudaStream_t s) {
    if (n <= 0 || hidden <= 0 || (hidden % 256) || !table || !ids || !out || vocab <= 0)
        throw std::invalid_argument("Flash-Next gather Q5_K f32: invalid shape or pointer");
    fn_gather_q5k_rows_k<float><<<dim3(hidden / 256, n), 256, 0, s>>>(table, ids, out, hidden, n, vocab);
}
void fn_gather_q5k_rows_bf16(const uint8_t * table, const int * ids, __nv_bfloat16 * out, int hidden, int n, int vocab, cudaStream_t s) {
    if (n <= 0 || hidden <= 0 || (hidden % 256) || !table || !ids || !out || vocab <= 0)
        throw std::invalid_argument("Flash-Next gather Q5_K bf16: invalid shape or pointer");
    fn_gather_q5k_rows_k<__nv_bfloat16><<<dim3(hidden / 256, n), 256, 0, s>>>(table, ids, out, hidden, n, vocab);
}
}  // namespace tqllm_cuda
