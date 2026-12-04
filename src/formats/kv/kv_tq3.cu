#include "kv_tq3_attn.cuh"
#include "qwen2_kernels.cuh"
#include "qwen35_kernels.cuh"

namespace tqllm_cuda {
// y [nq][heads][256]: undo the TQ3_0 rotation per 32 (WHT / sqrt(32), then signs); one warp per 32 values
__global__ void tq3_inverse_k(__nv_bfloat16 * y, int64_t nblocks) {
    const int64_t b = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (b >= nblocks) return;
    __nv_bfloat16 * p = y + b * 32 + lane;
    float v = __bfloat162float(*p);
    for (int m = 1; m < 32; m <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, m);
        v = (lane & m) ? other - v : v + other;
    }
    *p = __float2bfloat16_rn(v * 0.17677669529663687f * tq3a::SIGNS[lane]);
}

void kv_tq3_inverse(__nv_bfloat16 * y, int64_t nb, cudaStream_t s) { tq3_inverse_k<<<unsigned((nb + 7) / 8), 256, 0, s>>>(y, nb); }

// prefill split partials -> BF16 rows (the split count of the chunk, see pf_keys in attn_tq3kv_k; ns == 1: written by
// the attention kernel). Natural-log maxima as attn_gen_merge_k; one reciprocal per row as the unsplit kernel.
__global__ void __launch_bounds__(256) pf_merge_k(const float * part, __nv_bfloat16 * y, int nsplit, int heads,
                                                  const int * dseq0, int pf_keys) {
    const int ns = max(1, min(nsplit, (*dseq0 - 1) / pf_keys));
    if (ns == 1) return;
    const int h = blockIdx.x, d = threadIdx.x, qz = blockIdx.y;
    const float * base = part + (int64_t(qz) * heads + h) * nsplit * (tq3a::DIM + 2);
    float m = -CUDART_INF_F;
    for (int s = 0; s < ns; ++s) m = fmaxf(m, base[s * (tq3a::DIM + 2) + tq3a::DIM]);
    float zz = 0.f, acc = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float * pp = base + s * (tq3a::DIM + 2);
        if (!(pp[tq3a::DIM + 1] > 0.f)) continue;
        const float w = expf(pp[tq3a::DIM] - m);
        zz += pp[tq3a::DIM + 1] * w;
        acc += pp[d] * w;
    }
    y[(int64_t(qz) * heads + h) * tq3a::DIM + d] = __float2bfloat16_rn(acc * (zz > 0.f ? 1.f / zz : 0.f));
}

void kv_pf_merge(const float * part, __nv_bfloat16 * y, int ns, int heads, int nq, const int * dseq0, int pf_keys, cudaStream_t s) {
    pf_merge_k<<<dim3(heads, nq), 256, 0, s>>>(part, y, ns, heads, dseq0, pf_keys);
}

size_t kv_prefill_partial_floats(int nbuf, int heads, int kvheads) {
    size_t most = 0;
    for (int nq = 1; nq <= nbuf; ++nq)
        if ((heads / kvheads) * nq > 64) most = std::max(most, size_t(nq) * heads * (tq3a::DIM + 2) * pf_splits(nq, heads, kvheads));
    return most;
}
// y [rows][256]: undo the TCQ rotation per 128-value group, x = S1 * H(S2 * z) / sqrt(128); one block of 128 threads
// per group.
__global__ void tcq_inverse_k(__nv_bfloat16 * y) {
    __shared__ float x[128];
    __nv_bfloat16 * p = y + int64_t(blockIdx.x) * 128;
    const int t = threadIdx.x, lane = t & 31;
    float v = __bfloat162float(p[t]) * tcq::S2[t];
    for (int m = 1; m < 32; m <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, m);
        v = (lane & m) ? other - v : v + other;
    }
    x[t] = v;
    __syncthreads();
    if (t < 64) {
        const int j = ((t >> 5) << 6) + (t & 31);
        const float a = x[j], b = x[j + 32];
        x[j] = a + b, x[j + 32] = a - b;
    }
    __syncthreads();
    if (t < 64) {
        const float a = x[t], b = x[t + 64];
        x[t] = a + b, x[t + 64] = a - b;
    }
    __syncthreads();
    p[t] = __float2bfloat16_rn(x[t] * tcq::INV_SQRT_128 * tcq::S1[t]);
}
void kvc::Tcq2::inverse(__nv_bfloat16 * y, int64_t rows, cudaStream_t s) {
    tcq_inverse_k<<<unsigned(rows * 2), 128, 0, s>>>(y);
}

// TCQ writer (KB = 2: 256-state V, KB = 3: 512-state K): one block, one thread per trellis state, per (token, kv head, 128-value
// group). Unit norm, 128-point WHT (S1, butterflies, 1/sqrt(128), S2), Viterbi over the right-shift trellis
// ns = (prev >> KB) | (out << 6) with a free initial state, backtrack, norm = original / reconstructed * alpha.
template <int KB>
__global__ void __launch_bounds__(64 << KB) cache_write_tcq(const __nv_bfloat16 * x0, int ts, uint32_t * c, const int * dpos0,
                                                         int kvheads, int dim) {
    constexpr int STATES = 64 << KB, NP = 1 << KB, NWARP = STATES / 32, WPG = (6 + 128 * KB + 31) / 32;
    const float * cbk = KB == 2 ? tcq::CB2V : tcq::CB3K;
    __shared__ float x[128], cost[STATES], cost_b[STATES], wmc[NWARP];
    __shared__ int wmi[NWARP], init_state;
    __shared__ uint8_t bt[128 * 64];
    const int grp = blockIdx.x % 2, kh = blockIdx.x / 2, tkn = blockIdx.y, sid = threadIdx.x;
    if (sid < 128) x[sid] = __bfloat162float(x0[int64_t(tkn) * ts + kh * dim + grp * 128 + sid]);
    __syncthreads();
    cost[sid] = sid < 128 ? x[sid] * x[sid] : 0.f;
    __syncthreads();
    for (int st = STATES / 2; st >= 32; st >>= 1) {
        if (sid < st) cost[sid] += cost[sid + st];
        __syncthreads();
    }
    if (sid < 32) {
        float v = cost[sid];
        for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (sid == 0) cost[0] = v;
    }
    __syncthreads();
    const float gnorm = sqrtf(cost[0]), inv = gnorm > 1e-10f ? 1.f / gnorm : 0.f;
    __syncthreads();
    if (sid < 128) {
        float v = x[sid] * inv * tcq::S1[sid];
        const int lane = sid & 31;
        for (int m = 1; m < 32; m <<= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, v, m);
            v = (lane & m) ? other - v : v + other;
        }
        x[sid] = v;
    }
    __syncthreads();
    if (sid < 64) {
        const int j = ((sid >> 5) << 6) + (sid & 31);
        const float a = x[j], b = x[j + 32];
        x[j] = a + b, x[j + 32] = a - b;
    }
    __syncthreads();
    if (sid < 64) {
        const float a = x[sid], b = x[sid + 64];
        x[sid] = a + b, x[sid + 64] = a - b;
    }
    __syncthreads();
    if (sid < 128) x[sid] *= tcq::INV_SQRT_128 * tcq::S2[sid];
    cost[sid] = 0.f;
    const float cb = cbk[sid];
    __syncthreads();
    for (int t = 0; t < 128; ++t) {
        const float * rd = (t & 1) ? cost_b : cost;
        float * wr = (t & 1) ? cost : cost_b;
        const int base = (sid & 0x3F) << KB;
        float best = rd[base];
        int bp = 0;
#pragma unroll
        for (int p = 1; p < NP; ++p) {
            const float cc = rd[base | p];
            if (cc < best) best = cc, bp = p;
        }
        if (sid < 64) bt[t * 64 + sid] = uint8_t(bp);
        const float d = x[t] - cb;
        wr[sid] = best + d * d;
        __syncthreads();
    }
    {
        float mc = cost[sid];
        int mi = sid;
        for (int o = 16; o; o >>= 1) {
            const float oc = __shfl_xor_sync(0xffffffffu, mc, o);
            const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (oc < mc) mc = oc, mi = oi;
        }
        if (sid % 32 == 0) wmc[sid / 32] = mc, wmi[sid / 32] = mi;
    }
    __syncthreads();
    if (sid < 32) {
        float best = sid < NWARP ? wmc[sid] : 3.4028234663852886e38f;
        int bi = sid < NWARP ? wmi[sid] : 0;
        for (int o = 16; o; o >>= 1) {
            const float oc = __shfl_down_sync(0xffffffffu, best, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (oc < best) best = oc, bi = oi;
        }
        if (sid == 0) init_state = bi;
    }
    __syncthreads();
    uint8_t * out = reinterpret_cast<uint8_t *>(x);
    if (sid == 0) {
        int state = init_state;
        for (int t = 127; t >= 0; --t) {
            out[t] = uint8_t(state >> 6);
            state = ((state & 0x3F) << KB) | bt[t * 64 + (state & 0x3F)];
        }
        init_state = state;
    }
    __syncthreads();
    float rsq = 0.f;
    if (sid < 128) {
        int cs = init_state;
        for (int t = 0; t <= sid; ++t) cs = (cs >> KB) | (int(out[t]) << 6);
        const float cv = cbk[cs];
        rsq = cv * cv;
    }
    cost[sid] = rsq;
    __syncthreads();
    for (int st = STATES / 2; st >= 32; st >>= 1) {
        if (sid < st) cost[sid] += cost[sid + st];
        __syncthreads();
    }
    if (sid < 32) {
        float v = cost[sid];
        for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (sid == 0) cost[0] = v;
    }
    __syncthreads();
    const float rn = sqrtf(cost[0]);
    const float norm = (rn > 1e-10f ? gnorm / rn : gnorm) * (KB == 2 ? tcq::ALPHA_V : tcq::ALPHA_K);
    if (sid < WPG) {
        const int ib = (init_state >> KB) & 0x3F, nbits = 6 + 128 * KB;
        uint32_t word = 0;
        for (int bit = 0; bit < 32; ++bit) {
            const int pos = sid * 32 + bit;
            int v = 0;
            if (pos < 6) v = (ib >> pos) & 1;
            else if (pos < nbits) v = (out[(pos - 6) / KB] >> ((pos - 6) % KB)) & 1;
            word |= uint32_t(v) << bit;
        }
        if (sid == WPG - 1) {
            const __half nh = __float2half(norm);
            word |= uint32_t(*reinterpret_cast<const unsigned short *>(&nh)) << 16;
        }
        c[(int64_t(*dpos0 + tkn) * kvheads + kh) * (2 * WPG) + WPG * grp + sid] = word;
    }
}

// attention_kc_vc's instantiations live in kv_tq3_k_*.cu (one K codec each)
TQ_KV_K_EXTERN(kvc::Tq3); TQ_KV_K_EXTERN(kvc::Q8); TQ_KV_K_EXTERN(kvc::Q4); TQ_KV_K_EXTERN(kvc::Tcq3);

void attention_kv_split(KvCodec kcodec, KvCodec vcodec, const __nv_bfloat16 * q, const void * kc, const void * vc,
                        __nv_bfloat16 * y, float * part, const int * dseq0, int nq, int h, int kh, float scale, int nsplit,
                        cudaStream_t s, const int * par, const int * dep, const KvCompactSeg * cs, const int32_t * qsa_sel,
                        int qsa_from, bool qsa_mixed, size_t part_cap) {
    auto with_v = [&](auto kt) {
        using KC = decltype(kt);
        switch (vcodec) {
            case KvCodec::Tq3: attention_kc_vc<KC, kvc::Tq3>(q, kc, vc, y, part, dseq0, nq, h, kh, scale, nsplit, s, par, dep, cs, qsa_sel, qsa_from, qsa_mixed, part_cap); return;
            case KvCodec::Tq2s: attention_kc_vc<KC, kvc::Tq2s>(q, kc, vc, y, part, dseq0, nq, h, kh, scale, nsplit, s, par, dep, cs, qsa_sel, qsa_from, qsa_mixed, part_cap); return;
            case KvCodec::Q8: attention_kc_vc<KC, kvc::Q8>(q, kc, vc, y, part, dseq0, nq, h, kh, scale, nsplit, s, par, dep, cs, qsa_sel, qsa_from, qsa_mixed, part_cap); return;
            case KvCodec::Q4: attention_kc_vc<KC, kvc::Q4>(q, kc, vc, y, part, dseq0, nq, h, kh, scale, nsplit, s, par, dep, cs, qsa_sel, qsa_from, qsa_mixed, part_cap); return;
            case KvCodec::Tcq2: attention_kc_vc<KC, kvc::Tcq2>(q, kc, vc, y, part, dseq0, nq, h, kh, scale, nsplit, s, par, dep, cs, qsa_sel, qsa_from, qsa_mixed, part_cap); return;
            case KvCodec::Tcq3: break;  // K only
        }
        throw std::invalid_argument("attention_kv_split: unsupported V codec");
    };
    switch (kcodec) {
        case KvCodec::Tq3: with_v(kvc::Tq3{}); return;
        case KvCodec::Q8: with_v(kvc::Q8{}); return;
        case KvCodec::Q4: with_v(kvc::Q4{}); return;
        case KvCodec::Tcq3: with_v(kvc::Tcq3{}); return;
        default: throw std::invalid_argument("attention_kv_split: unsupported K codec");
    }
}

void attention_tq3kv(const __nv_bfloat16 * q, const Tq3KV256 * kc, const Tq3KV256 * vc, __nv_bfloat16 * y, float * part,
                     const int * dseq0, int nq, int h, int kh, float scale, int nsplit, cudaStream_t s) {
    attention_kv_split(KvCodec::Tq3, KvCodec::Tq3, q, kc, vc, y, part, dseq0, nq, h, kh, scale, nsplit, s);
}

void attention_tq3k_tq2v(const __nv_bfloat16 * q, const Tq3KV256 * kc, const Tq2V256 * vc, __nv_bfloat16 * y,
                         float * part, const int * dseq0, int nq, int h, int kh, float scale, int nsplit,
                         cudaStream_t s) {
    attention_kv_split(KvCodec::Tq3, KvCodec::Tq2s, q, kc, vc, y, part, dseq0, nq, h, kh, scale, nsplit, s);
}

// TQ3_0 writer: one warp per (token, kv head, 32-value block).
__global__ void cache_write_multi_tq3_k(const __nv_bfloat16 * x0, int ts, tqllm_cuda::Tq3KV256 * c, const int * dpos0,
                                        int kvheads, int dim) {
    const int lane = threadIdx.x, blk = blockIdx.x % (dim / 32), kh = blockIdx.x / (dim / 32), tkn = blockIdx.y;
    const float in = __bfloat162float(x0[int64_t(tkn) * ts + kh * dim + blk * 32 + lane]);
    float ss = in * in;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float rms = sqrtf(ss / 32.f);
    if (rms < 1e-10f) rms = 1.f;
    const __half rh = __float2half_rn(rms);
    rms = __half2float(rh);
    float v = in / rms * tq3a::SIGNS[lane];
    for (int m = 1; m < 32; m <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, m);
        v = (lane & m) ? other - v : v + other;
    }
    const float r = v * 0.17677669529663687f;
    uint32_t idx = 0;
#pragma unroll
    for (int b = 0; b < 7; ++b) idx = r > tq3a::BOUND[b] ? b + 1 : idx;
    tqllm_cuda::Tq3KV256 * rec = c + int64_t(*dpos0 + tkn) * kvheads + kh;
    const int bit = 3 * lane;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int sh = bit - 32 * k;
        const uint32_t part = sh >= 32 || sh <= -3 ? 0u : sh >= 0 ? idx << sh : idx >> -sh;
        const uint32_t word = tqllm_dev::warp_reduce_or(0xffffffffu, part);
        if (lane == k) rec->w[3 * blk + k] = word;
    }
    if (lane == 0) rec->rms[blk] = rh;
}

void cache_write_multi_tq3kv(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Tq3KV256 * kc,
                             Tq3KV256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s) {
    if (dim != 256) throw std::invalid_argument("cache_write_multi_tq3kv: head_dim must be 256");
    cache_write_multi_tq3_k<<<dim3(kvheads * (dim / 32), n), 32, 0, s>>>(k0, ts, kc, dpos0, kvheads, dim);
    cache_write_multi_tq3_k<<<dim3(kvheads * (dim / 32), n), 32, 0, s>>>(v0, ts, vc, dpos0, kvheads, dim);
}

__global__ void cache_write_multi_tq2v_v(const __nv_bfloat16 * x0, int ts, Tq2V256 * c, const int * dpos0,
                                         int kvheads, int dim) {
    const int lane = threadIdx.x, blk = blockIdx.x % (dim / 32), kh = blockIdx.x / (dim / 32), tkn = blockIdx.y;
    const float in = __bfloat162float(x0[int64_t(tkn) * ts + kh * dim + blk * 32 + lane]);
    float ss = in * in;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float rms = sqrtf(ss / 32.f);
    if (rms < 1e-10f) rms = 1.f;
    const __half rh = __float2half_rn(rms);
    rms = __half2float(rh);
    float v = in / rms * tq3a::SIGNS[lane];
    for (int m = 1; m < 32; m <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, m);
        v = (lane & m) ? other - v : v + other;
    }
    const float r = v * 0.17677669529663687f;
    const uint32_t code = r < -0.9816f ? 0u : r < 0.f ? 1u : r < 0.9816f ? 2u : 3u;
    Tq2V256 * rec = c + int64_t(*dpos0 + tkn) * kvheads + kh;
    const int word = lane / 16, shift = (lane % 16) * 2;
    const unsigned mask = lane < 16 ? 0x0000ffffu : 0xffff0000u;
    const uint32_t packed = tqllm_dev::warp_reduce_or(mask, code << shift);
    if ((lane & 15) == 0) rec->w[2 * blk + word] = packed;
    if (lane == 0) rec->rms[blk] = rh;
}

// Rotated q8 / q4 writer: one warp per (token, kv head, 32-value block), TQ3_0 rotation, then absmax int8 or q4_0-style
// signed-max 4-bit (value (q - 8) * d).
template <bool Q4>
__global__ void cache_write_multi_qn(const __nv_bfloat16 * x0, int ts, uint8_t * c, const int * dpos0, int kvheads, int dim) {
    const int lane = threadIdx.x, blk = blockIdx.x % (dim / 32), kh = blockIdx.x / (dim / 32), tkn = blockIdx.y;
    float v = __bfloat162float(x0[int64_t(tkn) * ts + kh * dim + blk * 32 + lane]) * tq3a::SIGNS[lane];
    for (int m = 1; m < 32; m <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, m);
        v = (lane & m) ? other - v : v + other;
    }
    v *= 0.17677669529663687f;
    float amax = fabsf(v), mx = v;
    for (int o = 16; o; o >>= 1) {
        const float a2 = __shfl_xor_sync(0xffffffffu, amax, o), m2 = __shfl_xor_sync(0xffffffffu, mx, o);
        if (a2 > amax) amax = a2, mx = m2;
    }
    constexpr int RB = Q4 ? sizeof(Q4KV256) : sizeof(Q8KV256);
    uint8_t * rec = c + (int64_t(*dpos0 + tkn) * kvheads + kh) * RB;
    const __half dh = __float2half_rn(Q4 ? mx / -8.f : amax / 127.f);
    const float d = __half2float(dh), id = d != 0.f ? 1.f / d : 0.f;
    if constexpr (Q4) {
        const int qv = min(15, max(0, __float2int_rn(v * id) + 8));
        const int hi = __shfl_down_sync(0xffffffffu, qv, 1);
        if (!(lane & 1)) rec[16 + 16 * blk + lane / 2] = uint8_t(qv | (hi << 4));
    } else {
        rec[16 + 32 * blk + lane] = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v * id)))));
    }
    if (lane == 0) reinterpret_cast<__half *>(rec)[blk] = dh;
}

void cache_write_kv_side(KvCodec codec, const __nv_bfloat16 * x0, int ts, int n, void * c, const int * dpos0, int kvheads,
                         int dim, cudaStream_t s) {
    if (dim != 256) throw std::invalid_argument("cache_write_kv_side: head_dim must be 256");
    if (codec != KvCodec::Tq3 && tqllm_dev::attn_volta())
        throw std::invalid_argument("compressed KV below sm_80: only tq3 K + V has kernels; use tq3 or the BF16 KV cache");
    const dim3 grid(kvheads * (dim / 32), n);
    switch (codec) {
        case KvCodec::Tq3: cache_write_multi_tq3_k<<<grid, 32, 0, s>>>(x0, ts, static_cast<Tq3KV256 *>(c), dpos0, kvheads, dim); return;
        case KvCodec::Tq2s: cache_write_multi_tq2v_v<<<grid, 32, 0, s>>>(x0, ts, static_cast<Tq2V256 *>(c), dpos0, kvheads, dim); return;
        case KvCodec::Q8: cache_write_multi_qn<false><<<grid, 32, 0, s>>>(x0, ts, static_cast<uint8_t *>(c), dpos0, kvheads, dim); return;
        case KvCodec::Q4: cache_write_multi_qn<true><<<grid, 32, 0, s>>>(x0, ts, static_cast<uint8_t *>(c), dpos0, kvheads, dim); return;
        case KvCodec::Tcq2: cache_write_tcq<2><<<dim3(kvheads * 2, n), 256, 0, s>>>(x0, ts, static_cast<uint32_t *>(c), dpos0, kvheads, dim); return;
        case KvCodec::Tcq3: cache_write_tcq<3><<<dim3(kvheads * 2, n), 512, 0, s>>>(x0, ts, static_cast<uint32_t *>(c), dpos0, kvheads, dim); return;
    }
    throw std::invalid_argument("cache_write_kv_side: unsupported codec");
}

void cache_write_multi_tq3k_tq2v(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, Tq3KV256 * kc,
                                 Tq2V256 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t s) {
    if (dim != 256) throw std::invalid_argument("cache_write_multi_tq3k_tq2v: head_dim must be 256");
    cache_write_multi_tq3_k<<<dim3(kvheads * (dim / 32), n), 32, 0, s>>>(k0, ts, kc, dpos0, kvheads, dim);
    cache_write_multi_tq2v_v<<<dim3(kvheads * (dim / 32), n), 32, 0, s>>>(v0, ts, vc, dpos0, kvheads, dim);
}

}  // namespace tqllm_cuda
