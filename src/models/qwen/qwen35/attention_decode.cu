// Split-KV decode attention (flash-decoding) for one query token, GQA, head_dim 64 or 256.
// Pass 1: block (kv_head, split) stages one chunk of K/V in shared memory once and serves every query head of the
// GQA group, writing an unnormalised partial output plus its max and sum. Pass 2 merges the splits.
#include "attention_decode.cuh"

#include <math_constants.h>

#include <cstdint>
#include <stdexcept>

namespace {

constexpr int ATT_MAXG = 8;

template <int DIM> __host__ __device__ constexpr int att_chunk() { return DIM <= 64 ? 128 : 64; }

template <int DIM>
__global__ void attn_split_k(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, float * part,
                             int seq0, int heads, int kvheads, float scale, int nsplit, const int * dseq0 = nullptr) {
    if (dseq0) seq0 = *dseq0;
    const int z = blockIdx.z, seq = seq0 + z;  // query z of a verify batch sees seq0 + z keys (causal)
    if (int(blockIdx.y) * att_chunk<DIM>() >= seq) return;
    q += int64_t(z) * heads * DIM;
    part += int64_t(z) * heads * nsplit * (DIM + 2);
    constexpr int CHUNK = att_chunk<DIM>();
    __shared__ float qs[ATT_MAXG][DIM];
    __shared__ float sc[ATT_MAXG][CHUNK];
    __shared__ __align__(16) __nv_bfloat16 vs[CHUNK][DIM];
    __shared__ float mx[ATT_MAXG], sm[ATT_MAXG];
    const int kh = blockIdx.x, split = blockIdx.y, t = threadIdx.x;
    const int g = heads / kvheads, start = split * CHUNK, n = min(CHUNK, seq - start);

    for (int i = t; i < g * DIM; i += blockDim.x)
        qs[i / DIM][i % DIM] = __bfloat162float(q[(kh * g + i / DIM) * DIM + i % DIM]);
    for (int i = t; i < n * (DIM / 8); i += blockDim.x) {
        const int p = i / (DIM / 8), c = i % (DIM / 8);
        reinterpret_cast<uint4 *>(&vs[p][0])[c] =
            reinterpret_cast<const uint4 *>(vc + (int64_t(start + p) * kvheads + kh) * DIM)[c];
    }
    __syncthreads();

    if (t < CHUNK) {
        float s[ATT_MAXG];
        for (int h = 0; h < ATT_MAXG; ++h) s[h] = 0.f;
        if (t < n) {
            const uint4 * kr = reinterpret_cast<const uint4 *>(kc + (int64_t(start + t) * kvheads + kh) * DIM);
            for (int c = 0; c < DIM / 8; ++c) {
                const uint4 raw = kr[c];
                const __nv_bfloat16 * kv = reinterpret_cast<const __nv_bfloat16 *>(&raw);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float kf = __bfloat162float(kv[e]);
                    for (int h = 0; h < g; ++h) s[h] += qs[h][c * 8 + e] * kf;
                }
            }
        }
        for (int h = 0; h < g; ++h) sc[h][t] = t < n ? s[h] * scale : -CUDART_INF_F;
    }
    __syncthreads();

    const int warp = t / 32, lane = t % 32, nwarps = blockDim.x / 32;
    for (int h = warp; h < g; h += nwarps) {
        float m = -CUDART_INF_F;
        for (int p = lane; p < CHUNK; p += 32) m = fmaxf(m, sc[h][p]);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float z = 0.f;
        for (int p = lane; p < CHUNK; p += 32) {
            const float e = p < n ? expf(sc[h][p] - m) : 0.f;
            sc[h][p] = e;
            z += e;
        }
        for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
        if (lane == 0) {
            mx[h] = m;
            sm[h] = z;
        }
    }
    __syncthreads();

    // partial layout: [heads][nsplit][DIM + 2] = unnormalised output, max, sum
    for (int i = t; i < g * DIM; i += blockDim.x) {
        const int h = i / DIM, d = i % DIM;
        float acc = 0.f;
        for (int p = 0; p < n; ++p) acc += sc[h][p] * __bfloat162float(vs[p][d]);
        float * out = part + (int64_t(kh * g + h) * nsplit + split) * (DIM + 2);
        out[d] = acc;
        if (d == 0) {
            out[DIM] = mx[h];
            out[DIM + 1] = sm[h];
        }
    }
}

template <int DIM>
__global__ void attn_merge_k(const float * part, __nv_bfloat16 * y, int nsplit_max, int seq0, int heads,
                             const int * dseq0 = nullptr) {
    if (dseq0) seq0 = *dseq0;
    const int h = blockIdx.x, d = threadIdx.x, qz = blockIdx.y;
    const int nsplit = (seq0 + qz + att_chunk<DIM>() - 1) / att_chunk<DIM>();
    const float * base = part + (int64_t(qz) * heads + h) * nsplit_max * (DIM + 2);
    y += int64_t(qz) * heads * DIM;
    float m = -CUDART_INF_F;
    for (int s = 0; s < nsplit; ++s) m = fmaxf(m, base[s * (DIM + 2) + DIM]);
    float z = 0.f, acc = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float * p = base + s * (DIM + 2);
        const float w = expf(p[DIM] - m);
        z += p[DIM + 1] * w;
        acc += p[d] * w;
    }
    y[h * DIM + d] = __float2bfloat16_rn(acc / z);
}

template <int DIM>
void launch(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y, float * part,
            int seq0, int nq, int h, int kh, float scale, cudaStream_t s) {
    const int nsplit = (seq0 + nq - 1 + att_chunk<DIM>() - 1) / att_chunk<DIM>();  // for the longest query
    attn_split_k<DIM><<<dim3(kh, nsplit, nq), 128, 0, s>>>(q, kc, vc, part, seq0, h, kh, scale, nsplit);
    attn_merge_k<DIM><<<dim3(h, nq), DIM, 0, s>>>(part, y, nsplit, seq0, h);
}

} // namespace

namespace tqllm_cuda {

int attention_partial_floats(int heads, int context, int dim) {
    const int chunk = dim <= 64 ? att_chunk<64>() : att_chunk<256>();
    return heads * ((context + chunk - 1) / chunk) * (dim + 2);
}

void attention_decode(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc, __nv_bfloat16 * y,
                      float * part, int seq, int h, int kh, int d, float scale, cudaStream_t s) {
    if (h % kh || h / kh > ATT_MAXG) throw std::invalid_argument("attention_decode: <= 8 query heads per KV head");
    if (d == 64) launch<64>(q, kc, vc, y, part, seq, 1, h, kh, scale, s);
    else if (d == 256) launch<256>(q, kc, vc, y, part, seq, 1, h, kh, scale, s);
    else throw std::invalid_argument("attention_decode: head_dim must be 64 or 256");
}

void attention_decode_multi_dev(const __nv_bfloat16 * q, const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                                __nv_bfloat16 * y, float * part, const int * dseq0, int max_seq, int nq, int h, int kh,
                                int d, float scale, cudaStream_t s) {
    if (d != 256 || h % kh || h / kh > ATT_MAXG) throw std::invalid_argument("attention_decode_multi_dev: head_dim 256");
    const int nsplit = (max_seq + att_chunk<256>() - 1) / att_chunk<256>();
    attn_split_k<256><<<dim3(kh, nsplit, nq), 128, 0, s>>>(q, kc, vc, part, 0, h, kh, scale, nsplit, dseq0);
    attn_merge_k<256><<<dim3(h, nq), 256, 0, s>>>(part, y, nsplit, 0, h, dseq0);
}

} // namespace tqllm_cuda
