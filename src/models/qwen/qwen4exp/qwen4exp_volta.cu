// HC row-scale norm and combine-norm kernels split from qwen4exp.cu (v4 paths uniform for float and BF16 on sm_70+)
#include "gguf.hpp"
#include "../../../core/mxfp8_quant.cuh"
#include "qwen4exp_gemv.cuh"
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace tqllm_cuda {
namespace {
template<class T, bool Mxfp8 = false>
__device__ __forceinline__ void store_norm4(const float4 & v, const float4 & g, float inv, T * ob, __nv_bfloat16 * ob2, int b,
                                            uint8_t * out8 = nullptr, uint8_t * scale_swiz = nullptr, int token = 0, int stream = 0,
                                            int h = 0, int c = 0, int lane8 = 0, int j = 0) {
    const float a0 = __fmul_rn(__fmul_rn(v.x, inv), g.x), a1 = __fmul_rn(__fmul_rn(v.y, inv), g.y);
    const float a2 = __fmul_rn(__fmul_rn(v.z, inv), g.z), a3 = __fmul_rn(__fmul_rn(v.w, inv), g.w);
    if (ob) {
        if constexpr (std::is_same_v<T, __half>) {
            const __half2 h0 = __floats2half2_rn(a0, a1), h1 = __floats2half2_rn(a2, a3);
            uint2 pk; memcpy(&pk, &h0, 4); memcpy(reinterpret_cast<char *>(&pk) + 4, &h1, 4);
            reinterpret_cast<uint2 *>(ob)[b >> 2] = pk;
        } else {
            ob[b] = img16<T>(a0); ob[b + 1] = img16<T>(a1); ob[b + 2] = img16<T>(a2); ob[b + 3] = img16<T>(a3);
        }
    }
    if (ob2) {
        ob2[b] = __float2bfloat16_rn(a0); ob2[b + 1] = __float2bfloat16_rn(a1);
        ob2[b + 2] = __float2bfloat16_rn(a2); ob2[b + 3] = __float2bfloat16_rn(a3);
    }
    if constexpr (Mxfp8) {
        if (out8) {
            const int width = c * h;
            const int kb = stream * (h >> 5) + (j >> 3);
            const int k_tiles = ((width >> 5) + 3) >> 2;
            const float h0 = __half2float(__float2half_rn(a0)), h1 = __half2float(__float2half_rn(a1));
            const float h2 = __half2float(__float2half_rn(a2)), h3 = __half2float(__float2half_rn(a3));
            mxfp8_quant_vec4_store(h0, h1, h2, h3, token, kb, k_tiles, width, lane8, out8, scale_swiz);
        }
    }
}
template<bool Mxfp8 = false>
__device__ __forceinline__ void store_mxfp8_tail(uint8_t * out8, uint8_t * scale_swiz, int token, int stream,
                                                 int h, int c, int n_tok, int tid) {
    if constexpr (Mxfp8) {
        if (!out8 || token != n_tok - 1) return;
        const int r_pad = (n_tok + 127) & ~127;
        const int kb_s = h >> 5;
        const int k_tiles = (((c * h) >> 5) + 3) >> 2;
        for (int rr = n_tok; rr < r_pad; ++rr) {
            for (int kbi = tid; kbi < kb_s; kbi += 256)
                scale_swiz[mxfp8_swiz_idx(rr, stream * kb_s + kbi, k_tiles)] = 127;
        }
    }
}
template<class T, class R = float, bool Mxfp8 = false, int MAX4 = 4>
__global__ void norm_rs_k(const R * x, const float * gamma, float * rs, T * outb, int h, int c, float eps, __nv_bfloat16 * outb2 = nullptr,
                          uint8_t * out8 = nullptr, uint8_t * scale_swiz = nullptr, int n_tok = 0) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n4 = h >> 2;
    const int token = row / c, stream = row % c;
    const R * src = x + int64_t(row) * h; const float * gm = gamma + stream * h;
    float sum = 0.f; float4 kv4[MAX4]; const bool v4 = (h & 3) == 0 && h <= MAX4 * 1024;
    if (v4) {
        #pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < n4) {
                if constexpr (std::is_same_v<R, float>) v = __ldg(&reinterpret_cast<const float4 *>(src)[j]);
                else {
                    const uint2 p = __ldg(&reinterpret_cast<const uint2 *>(src)[j]);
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
        const float4 * g4 = reinterpret_cast<const float4 *>(gm);
        T * ob = outb ? outb + int64_t(row) * h : nullptr;
        __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
        const int lane8 = lane & 7;
        #pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            if (j < n4) store_norm4<T, Mxfp8>(kv4[k], __ldg(&g4[j]), inv, ob, ob2, j << 2, out8, scale_swiz, token, stream, h, c, lane8, j);
        }
        store_mxfp8_tail<Mxfp8>(out8, scale_swiz, token, stream, h, c, n_tok, tid);
        return;
    }
    for (int j = tid; j < h; j += 256) {
        const float v = __fmul_rn(__fmul_rn(rdf(src[j]), inv), gm[j]);
        outb[int64_t(row) * h + j] = img16<T>(v);
        if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v);
    }
}
template<class T, class RI = float, class RO = float, bool Mxfp8 = false, int MAX4 = 4>
__global__ void combine_norm_rs_k(const RI * residual, const float * block, const float * inject, RO * out, const float * gamma,
                                  float * rs, T * outb, int h, int c, float eps, __nv_bfloat16 * outb2 = nullptr,
                                  uint8_t * out8 = nullptr, uint8_t * scale_swiz = nullptr, int n_tok = 0) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, token = row / c, stream = row % c, n4 = h >> 2;
    const float scatter = hc_scatter(__ldg(&inject[token * c + stream]), c);
    const RI * res = residual + int64_t(row) * h; const float * blk = block + int64_t(token) * h; RO * dst = out + int64_t(row) * h;
    const float * gm = gamma + stream * h; float sum = 0.f; float4 kv4[MAX4];
    const bool v4 = (h & 3) == 0 && h <= MAX4 * 1024;
    if (v4) {
        const float4 * b4 = reinterpret_cast<const float4 *>(blk);
        #pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < n4) {
                float4 rv;
                if constexpr (std::is_same_v<RI, float>) rv = __ldg(&reinterpret_cast<const float4 *>(res)[j]);
                else {
                    const uint2 p = __ldg(&reinterpret_cast<const uint2 *>(res)[j]);
                    const __nv_bfloat16 * b = reinterpret_cast<const __nv_bfloat16 *>(&p);
                    rv = make_float4(rdf(b[0]), rdf(b[1]), rdf(b[2]), rdf(b[3]));
                }
                const float4 bv = __ldg(&b4[j]);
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
        const float4 * g4 = reinterpret_cast<const float4 *>(gm);
        T * ob = outb ? outb + int64_t(row) * h : nullptr;
        __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
        const int lane8 = lane & 7;
        #pragma unroll
        for (int k = 0; k < MAX4; ++k) {
            const int j = tid + 256 * k;
            if (j < n4) store_norm4<T, Mxfp8>(kv4[k], __ldg(&g4[j]), inv, ob, ob2, j << 2, out8, scale_swiz, token, stream, h, c, lane8, j);
        }
        store_mxfp8_tail<Mxfp8>(out8, scale_swiz, token, stream, h, c, n_tok, tid);
        return;
    }
    for (int j = tid; j < h; j += 256) {
        const float v = __fmul_rn(__fmul_rn(rdf(dst[j]), inv), gm[j]);
        outb[int64_t(row) * h + j] = img16<T>(v);
        if (outb2) outb2[int64_t(row) * h + j] = __float2bfloat16_rn(v);
    }
}
template<class T, class RI = float, class RO = float, bool Mxfp8 = false, int NK = 4>
__global__ void combine_norm_rs4_k(const RI * residual, const float * block, const float * inject, RO * out, const float * gamma,
                                   float * rs, T * outb, int h, float eps, __nv_bfloat16 * outb2 = nullptr,
                                   uint8_t * out8 = nullptr, uint8_t * scale_swiz = nullptr, int n_tok = 0) {
    const int token = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n4 = h >> 2, lane8 = lane & 7;
    const float4 * b4 = reinterpret_cast<const float4 *>(block + int64_t(token) * h);
    float4 bv[NK];
    #pragma unroll
    for (int k = 0; k < NK; ++k) {
        const int j = tid + 256 * k;
        bv[k] = j < n4 ? b4[j] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __shared__ float ws[8];
    #pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
        const int row = token * 4 + stream;
        const float scatter = hc_scatter(inject[row], 4);
        const RI * res = residual + int64_t(row) * h; RO * dst = out + int64_t(row) * h;
        const float * gm = gamma + stream * h; float sum = 0.f; float4 kv4[NK];
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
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
                v = make_float4(rdf(wr<RO>(__fadd_rn(rv.x, __fmul_rn(bv[k].x, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.y, __fmul_rn(bv[k].y, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.z, __fmul_rn(bv[k].z, scatter)))),
                                rdf(wr<RO>(__fadd_rn(rv.w, __fmul_rn(bv[k].w, scatter)))));
                if constexpr (std::is_same_v<RO, float>) reinterpret_cast<float4 *>(dst)[j] = v;
                else {
                    const __nv_bfloat16 b[4] = {wr<RO>(v.x), wr<RO>(v.y), wr<RO>(v.z), wr<RO>(v.w)};
                    reinterpret_cast<uint2 *>(dst)[j] = *reinterpret_cast<const uint2 *>(b);
                }
            }
            kv4[k] = v; sum = hc_sq_acc4(sum, v);
        }
        for (int d = 16; d; d >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, d));
        if (!lane) ws[warp] = sum; __syncthreads();
        if (!warp) { float v = lane < 8 ? ws[lane] : 0.f; for (int d = 4; d; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d)); if (!lane) { ws[0] = hc_rsqrt_mean(v, h, eps); rs[row] = ws[0]; } }
        __syncthreads(); const float inv = ws[0];
        const float4 * g4 = reinterpret_cast<const float4 *>(gm);
        T * ob = outb ? outb + int64_t(row) * h : nullptr;
        __nv_bfloat16 * ob2 = outb2 ? outb2 + int64_t(row) * h : nullptr;
        #pragma unroll
        for (int k = 0; k < NK; ++k) {
            const int j = tid + 256 * k;
            if (j < n4) store_norm4<T, Mxfp8>(kv4[k], g4[j], inv, ob, ob2, j << 2, out8, scale_swiz, token, stream, h, 4, lane8, j);
        }
        store_mxfp8_tail<Mxfp8>(out8, scale_swiz, token, stream, h, 4, n_tok, tid);
    }
}
template<class RI, class RO> static void combine_norm_rs_h_run(const RI * residual, const float * block, const float * inject, RO * out, const float * gamma,
                                                               float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb,
                                                               uint8_t * out8, uint8_t * scale_swiz) {
    hc_shape(h, c, n);
    if (!residual || !block || !inject || !out || !gamma || !rs || (!outh && (!out8 || !scale_swiz)) || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC combine + norm (rs, fp16): invalid pointer or epsilon");
    if (out8 && ((h & 127) != 0 || h > 4096))
        throw std::invalid_argument("HC combine + norm (rs, fp16): fused MXFP8 requires h <= 4096 and h % 128 == 0");
    // Grouped 4-stream norm saves reading `block` when MXFP8 output is requested or many tokens saturate SMs;
    // at small n without MXFP8, launching c * n parallel blocks keeps discrete GPUs utilized.
    if (out8) {
        if (c == 4 && (h & 3) == 0 && h <= 2048)
            combine_norm_rs4_k<__half, RI, RO, true, 2><<<n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb, out8, scale_swiz, n);
        else if (c == 4 && (h & 3) == 0 && h <= 4096)
            combine_norm_rs4_k<__half, RI, RO, true, 4><<<n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb, out8, scale_swiz, n);
        else
            combine_norm_rs_k<__half, RI, RO, true><<<c * n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb, out8, scale_swiz, n);
    } else if (c == 4 && (h & 3) == 0 && h <= 2048 && n >= 16) {
        combine_norm_rs4_k<__half, RI, RO, false, 2><<<n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb);
    } else if (c == 4 && (h & 3) == 0 && h <= 4096 && n >= 16) {
        combine_norm_rs4_k<__half, RI, RO, false, 4><<<n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, eps, outb);
    } else if ((h & 3) == 0 && h <= 2048) {
        combine_norm_rs_k<__half, RI, RO, false, 2><<<c * n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb);
    } else {
        combine_norm_rs_k<__half, RI, RO, false><<<c * n, 256, 0, s>>>(residual, block, inject, out, gamma, rs, outh, h, c, eps, outb);
    }
}
template<class R> static void norm_rs_h_run(const R * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                                            __nv_bfloat16 * outb, uint8_t * out8, uint8_t * scale_swiz) {
    hc_shape(h, c, n);
    if (!x || !gamma || !rs || (!outh && (!out8 || !scale_swiz)) || !std::isfinite(eps) || eps <= 0.f)
        throw std::invalid_argument("HC norm (rs, fp16): invalid pointer or epsilon");
    if (out8 && ((h & 127) != 0 || h > 4096))
        throw std::invalid_argument("HC norm (rs, fp16): fused MXFP8 requires h <= 4096 and h % 128 == 0");
    if (out8)
        norm_rs_k<__half, R, true><<<c * n, 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb, out8, scale_swiz, n);
    else if ((h & 3) == 0 && h <= 2048)
        norm_rs_k<__half, R, false, 2><<<c * n, 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb);
    else
        norm_rs_k<__half, R, false><<<c * n, 256, 0, s>>>(x, gamma, rs, outh, h, c, eps, outb);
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
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb,
                          uint8_t * out8, uint8_t * scale_swiz) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb, out8, scale_swiz); }
void hc_combine_norm_rs_h(const float * residual, const float * block, const float * inject, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb,
                          uint8_t * out8, uint8_t * scale_swiz) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb, out8, scale_swiz); }
void hc_combine_norm_rs_h(const __nv_bfloat16 * residual, const float * block, const float * inject, __nv_bfloat16 * out, const float * gamma,
                          float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s, __nv_bfloat16 * outb,
                          uint8_t * out8, uint8_t * scale_swiz) {
    combine_norm_rs_h_run(residual, block, inject, out, gamma, rs, outh, h, c, n, eps, s, outb, out8, scale_swiz); }
void hc_norm_rs_bf16(const float * x, const float * gamma, float * rs, __nv_bfloat16 * outb, int h, int c, int n, float eps, cudaStream_t s) {
    hc_shape(h, c, n);
    if (!x || !gamma || !rs || !outb || !std::isfinite(eps) || eps <= 0.f) throw std::invalid_argument("HC norm (rs): invalid pointer or epsilon");
    norm_rs_k<<<c * n, 256, 0, s>>>(x, gamma, rs, outb, h, c, eps);
}
void hc_norm_rs_h(const float * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                  __nv_bfloat16 * outb, uint8_t * out8, uint8_t * scale_swiz) {
    norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb, out8, scale_swiz); }
void hc_norm_rs_h(const __nv_bfloat16 * x, const float * gamma, float * rs, __half * outh, int h, int c, int n, float eps, cudaStream_t s,
                  __nv_bfloat16 * outb, uint8_t * out8, uint8_t * scale_swiz) {
    norm_rs_h_run(x, gamma, rs, outh, h, c, n, eps, s, outb, out8, scale_swiz); }
bool fn_embd_gpu_type_supported(uint32_t type) {
    switch (type) {
        case tqllm::GGML_F16:
        case tqllm::GGML_Q8_0:
        case tqllm::GGML_Q4_K:
        case tqllm::GGML_Q5_K:
        case tqllm::GGML_Q6_K:
        case tqllm::GGML_BF16:
            return true;
        default:
            return false;
    }
}

bool fn_ple_gpu_type_supported(uint32_t type) {
    switch (type) {
        case tqllm::GGML_F16:
        case tqllm::GGML_Q4_0:
        case tqllm::GGML_Q8_0:
        case tqllm::GGML_IQ4_NL:
        case tqllm::GGML_BF16:
            return true;
        default:
            return false;
    }
}

// All supported GGUF embedding/PLE block sizes and scale offsets are even; host dispatch enforces 2-byte table alignment.
__device__ __forceinline__ uint16_t fn_ld_u16(const uint8_t * p) {
    return *reinterpret_cast<const uint16_t *>(p);
}

template <uint32_t TYPE>
__device__ __forceinline__ float fn_decode_embd_elem(const uint8_t * __restrict__ table, int id, int col, int hidden) {
    if constexpr (TYPE == tqllm::GGML_Q5_K) {
        const int blk = col >> 8, j = (col & 255) >> 5, l = col & 31;
        const size_t row_bytes = size_t(hidden >> 8) * 176;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 176;
        const float d = __half2float(__ushort_as_half(fn_ld_u16(b)));
        const float mn = __half2float(__ushort_as_half(fn_ld_u16(b + 2)));
        const uint8_t * sc = b + 4, * qh = b + 16, * q = b + 48;
        uint8_t s, m;
        if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
        else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const uint8_t qb = q[32 * (j >> 1) + l];
        const int v = ((j & 1) ? (qb >> 4) : (qb & 0xF)) + (((qh[l] >> j) & 1) << 4);
        return __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(v)), __fmul_rn(mn, float(m)));
    } else if constexpr (TYPE == tqllm::GGML_Q6_K) {
        const int blk = col >> 8, off = col & 255, n128 = off >> 7, q32 = (off >> 5) & 3, l = off & 31;
        const size_t row_bytes = size_t(hidden >> 8) * 210;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 210;
        const uint8_t * ql = b + n128 * 64;
        const uint8_t * qh = b + 128 + n128 * 32;
        const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192 + n128 * 8);
        const float d = __half2float(__ushort_as_half(fn_ld_u16(b + 208)));
        const uint8_t ql_b = ql[((q32 & 1) << 5) + l];
        const int ql_nib = (q32 & 2) ? (ql_b >> 4) : (ql_b & 0xF);
        const int qh_bits = (qh[l] >> (q32 << 1)) & 3;
        const int qv = (ql_nib | (qh_bits << 4)) - 32;
        const int8_t s = sc[(q32 << 1) + (l >> 4)];
        return __fmul_rn(__fmul_rn(d, float(s)), float(qv));
    } else if constexpr (TYPE == tqllm::GGML_Q4_K) {
        const int blk = col >> 8, j = (col & 255) >> 5, l = col & 31;
        const size_t row_bytes = size_t(hidden >> 8) * 144;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 144;
        const float d = __half2float(__ushort_as_half(fn_ld_u16(b)));
        const float mn = __half2float(__ushort_as_half(fn_ld_u16(b + 2)));
        const uint8_t * sc = b + 4, * q = b + 16;
        uint8_t s, m;
        if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
        else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        const uint8_t qb = q[32 * (j >> 1) + l];
        const int v = (j & 1) ? (qb >> 4) : (qb & 0xF);
        return __fsub_rn(__fmul_rn(__fmul_rn(d, float(s)), float(v)), __fmul_rn(mn, float(m)));
    } else if constexpr (TYPE == tqllm::GGML_Q8_0) {
        const int blk = col >> 5, l = col & 31;
        const size_t row_bytes = size_t(hidden >> 5) * 34;
        const uint8_t * b = table + size_t(id) * row_bytes + size_t(blk) * 34;
        return __fmul_rn(__half2float(__ushort_as_half(fn_ld_u16(b))), float(int8_t(b[2 + l])));
    } else if constexpr (TYPE == tqllm::GGML_BF16) {
        const uint8_t * p = table + (size_t(id) * size_t(hidden) + size_t(col)) * 2;
        return __uint_as_float(uint32_t(fn_ld_u16(p)) << 16);
    } else {
        static_assert(TYPE == tqllm::GGML_F16, "unsupported embedding type");
        const uint8_t * p = table + (size_t(id) * size_t(hidden) + size_t(col)) * 2;
        return __half2float(__ushort_as_half(fn_ld_u16(p)));
    }
}

template <uint32_t TYPE, typename OutT>
__global__ void fn_gather_embd_rows_k(const uint8_t * __restrict__ table, const int * __restrict__ ids,
                                      OutT * __restrict__ out, int hidden, int n, int vocab) {
    const int row = int(blockIdx.x), blk = int(blockIdx.y);
    const int col = blk * 256 + int(threadIdx.x);
    const int id = ids[row];
    const size_t dst = size_t(row) * size_t(hidden) + size_t(col);
    if (id < 0 || id >= vocab) {
        out[dst] = OutT(0.f);
        return;
    }
    const float val = fn_decode_embd_elem<TYPE>(table, id, col, hidden);
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) out[dst] = __float2bfloat16_rn(val);
    else out[dst] = val;
}

template <typename OutT>
static void fn_gather_embd_rows_dispatch(uint32_t type, const uint8_t * table, const int * ids, OutT * out,
                                         int hidden, int n, int vocab, cudaStream_t s) {
    if (n <= 0 || hidden <= 0 || (hidden % 256) || (hidden / 256) > 65535 || !table || (uintptr_t(table) & 1u) ||
        !ids || !out || vocab <= 0)
        throw std::invalid_argument("Flash-Next gather embd: invalid shape, alignment, or pointer");
    const dim3 grid(unsigned(n), unsigned(hidden / 256));
    switch (type) {
        case tqllm::GGML_Q5_K: fn_gather_embd_rows_k<tqllm::GGML_Q5_K, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, n, vocab); return;
        case tqllm::GGML_Q6_K: fn_gather_embd_rows_k<tqllm::GGML_Q6_K, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, n, vocab); return;
        case tqllm::GGML_Q4_K: fn_gather_embd_rows_k<tqllm::GGML_Q4_K, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, n, vocab); return;
        case tqllm::GGML_Q8_0: fn_gather_embd_rows_k<tqllm::GGML_Q8_0, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, n, vocab); return;
        case tqllm::GGML_BF16: fn_gather_embd_rows_k<tqllm::GGML_BF16, OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, n, vocab); return;
        case tqllm::GGML_F16:  fn_gather_embd_rows_k<tqllm::GGML_F16,  OutT><<<grid, 256, 0, s>>>(table, ids, out, hidden, n, vocab); return;
        default: throw std::invalid_argument("Flash-Next gather embd: unsupported dtype");
    }
}

void fn_gather_embd_rows_f32(uint32_t type, const uint8_t * table, const int * ids, float * out, int hidden, int n, int vocab, cudaStream_t s) {
    fn_gather_embd_rows_dispatch<float>(type, table, ids, out, hidden, n, vocab, s);
}
void fn_gather_embd_rows_bf16(uint32_t type, const uint8_t * table, const int * ids, __nv_bfloat16 * out, int hidden, int n, int vocab, cudaStream_t s) {
    fn_gather_embd_rows_dispatch<__nv_bfloat16>(type, table, ids, out, hidden, n, vocab, s);
}

static __constant__ int8_t c_ple_iq4nl[16] = {
#include "../../../formats/weight/kvalues_iq4nl.inc"
};

template <uint32_t TYPE>
__global__ void __launch_bounds__(256) fn_gather_ple_k(
    const uint8_t * __restrict__ table, const int * __restrict__ meta, const int * __restrict__ toks,
    float * __restrict__ out, PleHashDevice cfg, int n, const int * __restrict__ parents) {
    const int warp_id = (int(blockIdx.x) * blockDim.x + int(threadIdx.x)) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int num_heads = (cfg.ngram - 1) * cfg.heads_per_ngram;
    if (warp_id >= n * num_heads) return;
    const int t = warp_id / num_heads, hd = warp_id % num_heads;
    unsigned long long row_ull = 0;
    if (lane == 0) {
        const int hist_len = meta[0];
        const int * hist_tail = meta + 1;
        const int length = 2 + hd / cfg.heads_per_ngram;
        const uint64_t eos_u = uint64_t(cfg.eos);
        uint64_t hash = uint64_t(toks[t]) * cfg.multipliers[0];
        bool stopped = false;
        if (parents) {
            int a = t, past = 0;
            for (int back = 1; back < length; ++back) {
                uint64_t v = eos_u;
                if (!stopped) {
                    int32_t prior = cfg.eos;
                    if (a >= 0) {
                        a = parents[a];
                        if (a >= 0) prior = toks[a];
                    }
                    if (a < 0) {
                        ++past;
                        if (past > hist_len) stopped = true;
                        else prior = hist_tail[past - 1];
                    }
                    if (!stopped) {
                        if (prior == cfg.eos) stopped = true;
                        else v = uint64_t(prior);
                    }
                }
                hash ^= v * cfg.multipliers[back];
            }
        } else {
            for (int back = 1; back < length; ++back) {
                uint64_t v = eos_u;
                if (!stopped) {
                    if (back > hist_len + t) {
                        stopped = true;
                    } else {
                        const int32_t prior = (t >= back) ? toks[t - back] : hist_tail[back - 1 - t];
                        if (prior == cfg.eos) stopped = true;
                        else v = uint64_t(prior);
                    }
                }
                hash ^= v * cfg.multipliers[back];
            }
        }
        row_ull = static_cast<unsigned long long>((hash % cfg.vocab_sizes[hd]) + cfg.offsets[hd]);
    }
    const uint64_t row = uint64_t(__shfl_sync(0xffffffffu, row_ull, 0));
    const int nb = cfg.ple_dim >> 5;
    constexpr size_t kBlkBytes =
        (TYPE == tqllm::GGML_IQ4_NL || TYPE == tqllm::GGML_Q4_0) ? 18u :
        (TYPE == tqllm::GGML_Q8_0) ? 34u : 64u;
    const size_t stride = size_t(nb) * kBlkBytes;
    const uint8_t * row_ptr = table + row * stride;
    float * dst = out + (int64_t(t) * num_heads + hd) * cfg.ple_dim;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row_ptr + size_t(b) * kBlkBytes;
        if constexpr (TYPE == tqllm::GGML_IQ4_NL) {
            const float d = __half2float(__ushort_as_half(fn_ld_u16(blk)));
            const uint8_t q = blk[2 + (lane & 15)];
            const int idx = (lane < 16) ? (q & 0xf) : (q >> 4);
            dst[b * 32 + lane] = __fmul_rn(d, float(c_ple_iq4nl[idx]));
        } else if constexpr (TYPE == tqllm::GGML_Q8_0) {
            const float d = __half2float(__ushort_as_half(fn_ld_u16(blk)));
            dst[b * 32 + lane] = __fmul_rn(d, float(int8_t(blk[2 + lane])));
        } else if constexpr (TYPE == tqllm::GGML_Q4_0) {
            const float d = __half2float(__ushort_as_half(fn_ld_u16(blk)));
            const uint8_t q = blk[2 + (lane & 15)];
            const int v = (lane < 16) ? int(q & 0xf) : int(q >> 4);
            dst[b * 32 + lane] = __fmul_rn(float(v - 8), d);
        } else if constexpr (TYPE == tqllm::GGML_BF16) {
            dst[b * 32 + lane] = __uint_as_float(uint32_t(fn_ld_u16(blk + size_t(lane) * 2)) << 16);
        } else {
            static_assert(TYPE == tqllm::GGML_F16, "unsupported PLE dtype");
            dst[b * 32 + lane] = __half2float(__ushort_as_half(fn_ld_u16(blk + size_t(lane) * 2)));
        }
    }
}

void fn_gather_ple(uint32_t type, const uint8_t * table, const int * meta, const int * toks, float * out,
                   const PleHashDevice & cfg, int n, cudaStream_t s, const int * parents) {
    if (n <= 0 || !table || (uintptr_t(table) & 1u) || !meta || !toks || !out ||
        cfg.ngram < 2 || cfg.ngram > kMaxPleNgram || cfg.heads_per_ngram <= 0 ||
        cfg.ple_dim <= 0 || (cfg.ple_dim & 31) || !cfg.multipliers || !cfg.offsets || !cfg.vocab_sizes)
        throw std::invalid_argument("Flash-Next gather PLE: invalid shape, alignment, or pointer");
    const int64_t warps64 = int64_t(n) * int64_t(cfg.ngram - 1) * int64_t(cfg.heads_per_ngram);
    if (warps64 <= 0 || warps64 > int64_t(INT_MAX) - 7)
        throw std::invalid_argument("Flash-Next gather PLE: warp count overflow");
    const unsigned blocks = unsigned((warps64 + 7) / 8);
    switch (type) {
        case tqllm::GGML_IQ4_NL: fn_gather_ple_k<tqllm::GGML_IQ4_NL><<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); return;
        case tqllm::GGML_Q8_0:   fn_gather_ple_k<tqllm::GGML_Q8_0>  <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); return;
        case tqllm::GGML_Q4_0:   fn_gather_ple_k<tqllm::GGML_Q4_0>  <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); return;
        case tqllm::GGML_BF16:   fn_gather_ple_k<tqllm::GGML_BF16>  <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); return;
        case tqllm::GGML_F16:    fn_gather_ple_k<tqllm::GGML_F16>   <<<blocks, 256, 0, s>>>(table, meta, toks, out, cfg, n, parents); return;
        default: throw std::invalid_argument("Flash-Next gather PLE: unsupported dtype");
    }
}

template <uint32_t TYPE, int MAX_K>
__global__ void __launch_bounds__(256) fn_mtp_embed_hnorm_cat_k(
    const uint8_t * __restrict__ table, const int * __restrict__ ids, const float * __restrict__ h_rows,
    const float * __restrict__ enorm_w, const float * __restrict__ hnorm_w, float * __restrict__ cat,
    int h, int hc, int n, int vocab, float eps) {
    const int tid = int(threadIdx.x), bidx = int(blockIdx.x);
    __shared__ float partial[256];
    float vals[MAX_K];
    float sum = 0.f;
    if (bidx < n) {
        const int id = ids[bidx];
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            float val = 0.f;
            if (col < h) {
                val = (id >= 0 && id < vocab) ? fn_decode_embd_elem<TYPE>(table, id, col, h) : 0.f;
                sum += val * val;
            }
            vals[k] = val;
        }
        partial[tid] = sum;
        __syncthreads();
        for (int stride = 128; stride; stride >>= 1) {
            if (tid < stride) partial[tid] += partial[tid + stride];
            __syncthreads();
        }
        const float inv = rsqrtf(partial[0] / h + eps);
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            if (col < h) {
                const float v = __fmul_rn(__fmul_rn(vals[k], inv), enorm_w[col]);
                for (int s = 0; s < hc; ++s) cat[(int64_t(bidx) * hc + s) * 2 * h + col] = v;
            }
        }
    } else {
        const int r = bidx - n, t = r / hc, s = r % hc;
        const float * src = h_rows + int64_t(r) * h;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            float x = 0.f;
            if (col < h) {
                x = src[col];
                sum += x * x;
            }
            vals[k] = x;
        }
        partial[tid] = sum;
        __syncthreads();
        for (int stride = 128; stride; stride >>= 1) {
            if (tid < stride) partial[tid] += partial[tid + stride];
            __syncthreads();
        }
        const float inv = rsqrtf(partial[0] / h + eps);
        const float * gw = hnorm_w + int64_t(s) * h;
        float * dst = cat + (int64_t(t) * hc + s) * 2 * h + h;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            const int col = k * 256 + tid;
            if (col < h) dst[col] = __fmul_rn(__fmul_rn(vals[k], inv), gw[col]);
        }
    }
}

template <int MAX_K>
static bool fn_mtp_embed_hnorm_cat_dispatch(uint32_t type, const uint8_t * table, const int * ids, const float * h_rows,
                                            const float * enorm_w, const float * hnorm_w, float * cat,
                                            int h, int hc, int n, int vocab, float eps, unsigned blocks, cudaStream_t s) {
    switch (type) {
        case tqllm::GGML_Q5_K: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q5_K, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); return true;
        case tqllm::GGML_Q6_K: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q6_K, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); return true;
        case tqllm::GGML_Q4_K: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q4_K, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); return true;
        case tqllm::GGML_Q8_0: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_Q8_0, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); return true;
        case tqllm::GGML_BF16: fn_mtp_embed_hnorm_cat_k<tqllm::GGML_BF16, MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); return true;
        case tqllm::GGML_F16:  fn_mtp_embed_hnorm_cat_k<tqllm::GGML_F16,  MAX_K><<<blocks, 256, 0, s>>>(table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps); return true;
        default: return false;
    }
}

bool fn_mtp_embed_hnorm_cat(uint32_t type, const uint8_t * table, const int * ids, const float * h_rows,
                             const float * enorm_w, const float * hnorm_w, float * cat,
                             int h, int hc, int n, int vocab, float eps, cudaStream_t s) {
    if (!table || (uintptr_t(table) & 1u) || !ids || !h_rows || !enorm_w || !hnorm_w || !cat ||
        h <= 0 || h > 4096 || (h % 256) || hc <= 0 || n <= 0 || vocab <= 0 ||
        !std::isfinite(eps) || eps <= 0.f)
        return false;
    const int64_t blocks64 = int64_t(n) * (int64_t(1) + int64_t(hc));
    if (blocks64 <= 0 || blocks64 > int64_t(INT_MAX)) return false;
    const unsigned blocks = unsigned(blocks64);
    if (h <= 2048) return fn_mtp_embed_hnorm_cat_dispatch<8>(type, table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps, blocks, s);
    return fn_mtp_embed_hnorm_cat_dispatch<16>(type, table, ids, h_rows, enorm_w, hnorm_w, cat, h, hc, n, vocab, eps, blocks, s);
}
__global__ void h_to_f32_k(const __half * x, float * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < n) y[i] = __half2float(x[i]);
}
__global__ void h_to_f32_v8_k(const __half * __restrict__ x, float * __restrict__ y, int64_t n8) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 h8 = __ldg(reinterpret_cast<const uint4 *>(x) + i);
    const __half2 * h2 = reinterpret_cast<const __half2 *>(&h8);
    const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
    const float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
    reinterpret_cast<float4 *>(y)[2 * i + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
    reinterpret_cast<float4 *>(y)[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}
void h_to_f32(const __half * x, float * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    if ((n & 7) == 0 && (uintptr_t(x) & 15) == 0 && (uintptr_t(y) & 15) == 0) {
        const int64_t n8 = n >> 3;
        h_to_f32_v8_k<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(x, y, n8);
        return;
    }
    h_to_f32_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

}  // namespace tqllm_cuda
