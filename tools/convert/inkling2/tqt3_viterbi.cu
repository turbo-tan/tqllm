// TQT3 encoder (tools/convert/inkling2/tqt3.py): tail-biting Viterbi over the 3-bit trellis code "tqt3-c1-v1".
// A block of 128 weights = 64 pairs; the stream is 64 six-bit symbols s_0..s_63 (cyclic, 384 bits), pair p reads the 18-bit
// window w_p = s_p | s_{p+1} << 6 | s_{p+2} << 12 and decodes it with the hash of tqt-c2-v1 (L = 18).
// State before step p = (s_p, s_{p+1}) (12 bits), step p picks s_{p+2}; a state has 64 predecessors (the dropped symbol z)
// and 64 successors. One CTA (NT threads: 512 by default, 8 successors per thread) per 128-weight sequence.
// Tail-biting as TQT: a first pass over A steps before and B after the wrap point (free start) picks the shared state at the
// wrap, the second pass starts and ends in it. Branch metric |x - c|^2 in FP32 on the FP16 pair values (bit-exact).
// Built on first use by tqt3.py with nvcc (loaded with ctypes; inputs are device pointers).
#include <cuda_fp16.h>
#include <cstdint>

#define HA 0x9E3779B1u
#define HB 0x7F4A7C15u
#define CC1 0x2C1B3C6Du
#define CD1 0x9E3779B9u
#define CC2 0x297A2D39u
#define CD2 0x7F4A7C15u

constexpr int S = 4096, P = 64;
#ifndef TQT3_NT
#define TQT3_NT 256
#endif
constexpr int NT = TQT3_NT;
constexpr int NC = P / (NT / 64);
constexpr int MIN_CTAS = (NT == 1024) ? 1 : 3;

// Bank-conflict-free shared-memory address for state s = (hi << 6) | lo (both pm[r][z] reads and pn[c][r] writes).
__device__ __forceinline__ int swiz(int s) {
    return s ^ ((s >> 6) & 31);
}

// Precompute the 2^18-entry code table in [z][c][r] order (32 consecutive lanes r = 0..31 / 32..63 hit one cache line).
__global__ void build_tqt3_ctab_k(__half2 * __restrict__ ctab) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (1u << 18)) return;
    const uint32_t z = idx >> 12;
    const uint32_t c = (idx >> 6) & 63u;
    const uint32_t r = idx & 63u;
    const uint32_t w = z | (r << 6) | (c << 12);
    const uint32_t x = (w * HA + HB) << 14, y = (x << 16) | (x >> 16);
    const uint32_t z1 = y * CC1 + CD1, z2 = z1 * CC2 + CD2;
    const uint32_t h1 = (z1 & 0x8FFF8FFFu) ^ 0x3B603B60u, h2 = (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const __half2 a = *reinterpret_cast<const __half2 *>(&h1), b = *reinterpret_cast<const __half2 *>(&h2);
    ctab[idx] = __hadd2(a, b);
}

// steps k = 0 .. nsteps - 1 process pair (p0 + k) % 64; start < 0: every state starts at 0, else only `start`.
// Returns the shared-memory buffer (pmA or pmB) holding the final path metrics.
__device__ float * run(const float * xs, float * pmA, float * pmB, uint8_t * bp,
                       const __half2 * __restrict__ ctab, int p0, int nsteps, int start) {
    const int tid = int(threadIdx.x), r = tid & 63, g = tid >> 6;
    float * pm = pmA;
    float * pn = pmB;
    for (int s = tid; s < S; s += NT) {
        pm[swiz(s)] = (start < 0 || s == start) ? 0.f : 1e30f;
    }
    const __half2 * c_base = ctab + (((g * NC) << 6) | r);
    for (int k = 0; k < nsteps; ++k) {
        const int p = (p0 + k) % P;
        const float x0 = xs[2 * p], x1 = xs[2 * p + 1];
        uint8_t * bpk = bp + size_t(k) * S;
        __syncthreads();
        float best[NC];
        int bz[NC];
#pragma unroll
        for (int ci = 0; ci < NC; ++ci) {
            best[ci] = 3e38f;
            bz[ci] = 0;
        }
#pragma unroll 1
        for (int z = 0; z < 64; ++z) {
            const float pm_rz = pm[swiz((r << 6) | z)];
            const __half2 * cz = c_base + (z << 12);
#pragma unroll
            for (int ci = 0; ci < NC; ++ci) {
                const float2 v = __half22float2(__ldg(cz + (ci << 6)));
                const float d0 = x0 - v.x, d1 = x1 - v.y;
                const float m = pm_rz + d0 * d0 + d1 * d1;
                if (m < best[ci]) {
                    best[ci] = m;
                    bz[ci] = z;
                }
            }
        }
#pragma unroll
        for (int ci = 0; ci < NC; ++ci) {
            const int c = g * NC + ci;
            pn[swiz((c << 6) | r)] = best[ci];
            bpk[(c << 6) | r] = uint8_t(bz[ci]);
        }
        float * tmp = pm;
        pm = pn;
        pn = tmp;
    }
    __syncthreads();
    return pm;
}

// state after step k (k = 1 .. nsteps) of the best path ending in `end`, reading the pointers back to step `upto`
__device__ int state_at(const uint8_t * bp, int nsteps, int end, int upto) {
    int s = end;
    for (int k = nsteps - 1; k >= upto; --k) {  // state after step k = s; its predecessor before step k
        const int z = bp[size_t(k) * S + s];
        s = ((s & 63) << 6) | z;
    }
    return s;  // the state before step `upto`
}

__global__ void __launch_bounds__(NT, MIN_CTAS) viterbi_k(const float * __restrict__ X, int nseq, uint8_t * out, float * cost_out,
                                                          uint8_t * bp_all, int bp_steps, int seq0, int A, int B,
                                                          const __half2 * __restrict__ ctab) {
    __shared__ float pmA[S], pmB[S], xs[128];
    const int tid = int(threadIdx.x), seq = seq0 + int(blockIdx.x);
    if (seq >= nseq) return;
    uint8_t * bp = bp_all + size_t(blockIdx.x) * size_t(bp_steps) * S;
    for (int i = tid; i < 128; i += NT) xs[i] = X[size_t(seq) * 128 + i];
    __syncthreads();
    // pass 1 around the wrap point: steps P - A .. P - 1, 0 .. B - 1
    float * pm1 = run(xs, pmA, pmB, bp, ctab, P - A, A + B, -1);
    float * scratch = (pm1 == pmA) ? pmB : pmA;

    // Parallel block argmin over 4096 states preserving exact lowest-index tie-breaking.
    float bv = 3e38f;
    int bs = S;
    for (int s = tid; s < S; s += NT) {
        const float v = pm1[swiz(s)];
        if (v < bv || (v == bv && s < bs)) {
            bv = v;
            bs = s;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int os = __shfl_xor_sync(0xffffffffu, bs, off);
        if (ov < bv || (ov == bv && os < bs)) {
            bv = ov;
            bs = os;
        }
    }
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) {
        scratch[warp] = bv;
        reinterpret_cast<int *>(scratch)[32 + warp] = bs;
    }
    __syncthreads();
    if (tid == 0) {
        float best_v = scratch[0];
        int best = reinterpret_cast<int *>(scratch)[32];
        for (int w = 1; w < NT / 32; ++w) {
            const float wv = scratch[w];
            const int ws = reinterpret_cast<int *>(scratch)[32 + w];
            if (wv < best_v || (wv == best_v && ws < best)) {
                best_v = wv;
                best = ws;
            }
        }
        reinterpret_cast<int *>(scratch)[64] = state_at(bp, A + B, best, A);
    }
    __syncthreads();
    const int s0 = reinterpret_cast<int *>(scratch)[64];
    __syncthreads();
    const float * pm2 = run(xs, pmA, pmB, bp, ctab, 0, P, s0);
    if (tid == 0) {
        const float c = pm2[swiz(s0)];
        uint8_t * o = out + size_t(seq) * 48;
        int s = s0;
        uint32_t * nib = reinterpret_cast<uint32_t *>(xs);  // xs is free after pass 2 (0 stack frame)
        for (int k = P - 1; k >= 0; --k) {  // state after step k = s
            const int z = bp[size_t(k) * S + s];
            const int prev = ((s & 63) << 6) | z;
            nib[k] = z;  // s_k, the symbol dropped at step k
            s = prev;
        }
        for (int i = 0; i < 48; ++i) o[i] = 0;
        for (int i = 0; i < P; ++i)  // symbol i at bit 6 i, little-endian bit order
            for (int b = 0; b < 6; ++b) o[(6 * i + b) >> 3] |= uint8_t(((nib[i] >> b) & 1u) << ((6 * i + b) & 7));
        cost_out[seq] = c < 1e29f ? c : -1e39f;
    }
}

extern "C" int tqt3_viterbi_stream(const float * X, int nseq, uint8_t * out, float * cost_out, int A, int B, void * stream) {
    if (nseq <= 0) return 0;
    if (A < 1 || B < 1 || A > P) return 4;
    int dev = 0, nsm = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return 3;
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    static bool carv_set[16] = {};
    if (!carv_set[dev]) {
        cudaFuncSetAttribute(viterbi_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        carv_set[dev] = true;
    }

    static __half2 * ctab_buf[16] = {};
    if (!ctab_buf[dev]) {
        __half2 * ctab_tmp = nullptr;
        if (cudaMalloc(&ctab_tmp, (1u << 18) * sizeof(__half2)) != cudaSuccess) return 2;
        build_tqt3_ctab_k<<<(1u << 18) / 256, 256, 0, st>>>(ctab_tmp);
        int err = int(cudaGetLastError());
        if (!err) err = int(cudaStreamSynchronize(st));
        if (err) {
            cudaFree(ctab_tmp);
            return err;
        }
        ctab_buf[dev] = ctab_tmp;
    }

    const int bp_steps = (A + B > P) ? (A + B) : P;
    const int max_wave = nsm * 32;
    int wave = nseq < max_wave ? nseq : max_wave;
    size_t need = size_t(wave) * size_t(bp_steps) * S;

    static uint8_t * bp_buf[16] = {};
    static size_t bp_bytes[16] = {};
    if (need > bp_bytes[dev]) {
        if (bp_buf[dev]) {
            cudaStreamSynchronize(st);
            cudaFree(bp_buf[dev]);
            bp_buf[dev] = nullptr;
            bp_bytes[dev] = 0;
        }
        if (cudaMalloc(&bp_buf[dev], need) != cudaSuccess) {
            (void)cudaGetLastError();
            wave = nseq < nsm * 16 ? nseq : nsm * 16;
            need = size_t(wave) * size_t(bp_steps) * S;
            if (cudaMalloc(&bp_buf[dev], need) != cudaSuccess) {
                (void)cudaGetLastError();
                wave = nseq < nsm * 4 ? nseq : nsm * 4;
                need = size_t(wave) * size_t(bp_steps) * S;
                if (cudaMalloc(&bp_buf[dev], need) != cudaSuccess) return 2;
            }
        }
        bp_bytes[dev] = need;
    }

    uint8_t * bp = bp_buf[dev];
    const __half2 * ctab = ctab_buf[dev];
    int err = 0;
    for (int s0 = 0; s0 < nseq; s0 += wave) {
        const int n = nseq - s0 < wave ? nseq - s0 : wave;
        viterbi_k<<<n, NT, 0, st>>>(X, nseq, out, cost_out, bp, bp_steps, s0, A, B, ctab);
        if ((err = int(cudaGetLastError()))) break;
    }
    return err;
}

extern "C" int tqt3_viterbi(const float * X, int nseq, uint8_t * out, float * cost_out, int A, int B) {
    int err = tqt3_viterbi_stream(X, nseq, out, cost_out, A, B, nullptr);
    if (!err) err = int(cudaDeviceSynchronize());
    return err;
}
