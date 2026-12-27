#pragma once
// Multi-CTA norm and basis-prep kernels for Muse Glimmer small-row decode/verify (sm_70+ compatible).
// Included inside muse_kernels.cu's anonymous namespace so it shares PrepOut, warp_sum, kMuseTq3Signs,
// muse_tq4_sign, and emit_prep_elem without duplicating constant tables.

static constexpr int kNormTile = 128;
static constexpr int kNormMaxSplits = 64;
static constexpr int kNormMultiCtaMaxRows = 32;

inline int norm_multi_cta_splits(int rows, int n, const float * part, size_t part_floats) {
    if (!part || rows <= 0 || rows > kNormMultiCtaMaxRows || n <= kNormTile) return 1;
    const int n_splits = std::min((n + kNormTile - 1) / kNormTile, kNormMaxSplits);
    return (n_splits > 1 && part_floats >= 2u * size_t(rows) * size_t(n_splits)) ? n_splits : 1;
}

// 128-thread block helper: one 128-element TQ4 rotation per step (i = i0 + threadIdx.x).
// All 128 threads in the CTA must execute this helper together; sm_rot has 256 floats (ping-ponged across stages 32/64).
__device__ __forceinline__ void emit_prep_tq4_128(
    __half * out, size_t base, int i0, int n, float val, float * sm_rot
) {
    const int tid = int(threadIdx.x);
    const int i = i0 + tid;
    float v = 0.0f;
    if (i < n) {
        const bf16 b = __float2bfloat16_rn(val);
        v = __bfloat162float(b) * muse_tq4_sign(tid);
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, s);
        v = (tid & s) ? (o - v) : (v + o);
    }
    sm_rot[tid] = v;
    __syncthreads();
    v = (tid & 32) ? (sm_rot[tid ^ 32] - v) : (v + sm_rot[tid ^ 32]);
    sm_rot[128 + tid] = v;
    __syncthreads();
    v = (tid & 64) ? (sm_rot[128 + (tid ^ 64)] - v) : (v + sm_rot[128 + (tid ^ 64)]);
    if (i < n) {
        out[base + size_t(i)] = __float2half_rn(v * 0.08838834764831845f);
    }
}

__device__ __forceinline__ float block_sum_128(float v, float * smem) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) {
        smem[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        total += smem[w];
    }
    __syncthreads();
    return total;
}

// Deterministic reduction of n_splits <= 64 partial sums across threads 0..63 in a 128-thread CTA.
__device__ __forceinline__ float reduce_part_row(const float * part_row, int n_splits, float * smem) {
    const int tid = int(threadIdx.x);
    float v = (tid < n_splits) ? __ldg(part_row + tid) : 0.0f;
    v = warp_sum(v);
    if ((tid & 31) == 0) {
        smem[tid >> 5] = v;
    }
    __syncthreads();
    const float total = smem[0] + smem[1];
    __syncthreads();
    return total;
}

// Pass 1 for multi-CTA RMSNorm: writes per-CTA partial sum-of-squares to part[row * n_splits + split].
__global__ void __launch_bounds__(128) muse_norm_sum_sq_part_k(
    const bf16 * __restrict__ x, float * __restrict__ part, int n
) {
    __shared__ float smem[4];
    const int split = int(blockIdx.x), n_splits = int(gridDim.x), row = int(blockIdx.y);
    const size_t base = size_t(row) * size_t(n);
    const int num_tiles = (n + kNormTile - 1) / kNormTile;
    float sum = 0.0f;
    for (int tile = split; tile < num_tiles; tile += n_splits) {
        const int i = tile * kNormTile + int(threadIdx.x);
        if (i < n) {
            const float a = __bfloat162float(x[base + size_t(i)]);
            sum += a * a;
        }
    }
    const float bsum = block_sum_128(sum, smem);
    if (threadIdx.x == 0) part[size_t(row) * size_t(n_splits) + size_t(split)] = bsum;
}

// Pass 2 for multi-CTA rms_scaleless_and_prenorm: normalizes x in place and writes partial sum-of-squares to part2.
__global__ void __launch_bounds__(128) muse_rms_scaleless_update_part_k(
    bf16 * __restrict__ x, float * __restrict__ part, int n, float eps
) {
    __shared__ float smem[4];
    const int split = int(blockIdx.x), n_splits = int(gridDim.x), row = int(blockIdx.y), rows = int(gridDim.y);
    const size_t base = size_t(row) * size_t(n);
    const float inv0 = rsqrtf(reduce_part_row(part + size_t(row) * size_t(n_splits), n_splits, smem) / float(n) + eps);
    const int num_tiles = (n + kNormTile - 1) / kNormTile;
    float sum1 = 0.0f;
    for (int tile = split; tile < num_tiles; tile += n_splits) {
        const int i = tile * kNormTile + int(threadIdx.x);
        if (i < n) {
            const bf16 xb = __float2bfloat16_rn(__bfloat162float(x[base + size_t(i)]) * inv0);
            x[base + size_t(i)] = xb;
            const float xn = __bfloat162float(xb);
            sum1 += xn * xn;
        }
    }
    const float bsum = block_sum_128(sum1, smem);
    if (threadIdx.x == 0) part[size_t(rows + row) * size_t(n_splits) + size_t(split)] = bsum;
}

// Pass 2 for multi-CTA post_resid_prenorm_prep: updates residual x in place and writes partial sum-of-squares to part2.
__global__ void __launch_bounds__(128) muse_post_resid_update_part_k(
    const bf16 * __restrict__ pr, const float * __restrict__ post_w, float post_eps, float post_offset,
    bf16 * __restrict__ x, float * __restrict__ part, int n
) {
    __shared__ float smem[4];
    const int split = int(blockIdx.x), n_splits = int(gridDim.x), row = int(blockIdx.y), rows = int(gridDim.y);
    const size_t base = size_t(row) * size_t(n);
    const float inv_post =
        rsqrtf(reduce_part_row(part + size_t(row) * size_t(n_splits), n_splits, smem) / float(n) + post_eps);
    const int num_tiles = (n + kNormTile - 1) / kNormTile;
    float sum_x = 0.0f;
    for (int tile = split; tile < num_tiles; tile += n_splits) {
        const int i = tile * kNormTile + int(threadIdx.x);
        if (i < n) {
            const bf16 po = __float2bfloat16_rn((post_w[i] + post_offset) * (__bfloat162float(pr[base + size_t(i)]) * inv_post));
            const bf16 x_new = __float2bfloat16_rn(__bfloat162float(x[base + size_t(i)]) + __bfloat162float(po));
            x[base + size_t(i)] = x_new;
            const float xn = __bfloat162float(x_new);
            sum_x += xn * xn;
        }
    }
    const float bsum = block_sum_128(sum_x, smem);
    if (threadIdx.x == 0) part[size_t(rows + row) * size_t(n_splits) + size_t(split)] = bsum;
}

// Pass 3 shared by multi-CTA prenorm kernels: reads partial sum-of-squares from part2 and emits PrepOut.
template <PrepOut MODE>
__global__ void __launch_bounds__(128) muse_prenorm_prep_from_part_k(
    const bf16 * __restrict__ x, const float * __restrict__ w, const float * __restrict__ part,
    void * __restrict__ out, int n, float eps, float offset
) {
    __shared__ float smem[4];
    __shared__ float sm_rot[MODE == PrepOut::F16Tq4Rot128 ? 256 : 1];
    const int split = int(blockIdx.x), n_splits = int(gridDim.x), row = int(blockIdx.y), rows = int(gridDim.y);
    const size_t base = size_t(row) * size_t(n);
    const float inv =
        rsqrtf(reduce_part_row(part + size_t(rows + row) * size_t(n_splits), n_splits, smem) / float(n) + eps);
    const int num_tiles = (n + kNormTile - 1) / kNormTile;
    const int lane = int(threadIdx.x) & 31;
    for (int tile = split; tile < num_tiles; tile += n_splits) {
        const int i0 = tile * kNormTile;
        const int i = i0 + int(threadIdx.x);
        const float scaled = (i < n) ? ((w[i] + offset) * (__bfloat162float(x[base + size_t(i)]) * inv)) : 0.0f;
        if constexpr (MODE == PrepOut::F16Tq4Rot128) {
            emit_prep_tq4_128(static_cast<__half *>(out), base, i0, n, scaled, sm_rot);
        } else if constexpr (MODE == PrepOut::F16Tq3Rot32) {
            const bf16 b = __float2bfloat16_rn(scaled);
            const float r = muse_wht32(__bfloat162float(b) * kMuseTq3Signs[lane], lane);
            if (i < n) static_cast<__half *>(out)[base + size_t(i)] = __float2half_rn(r);
        } else if (i < n) {
            emit_prep_elem<MODE>(out, base + size_t(i), scaled, lane);
        }
    }
}

inline void launch_prenorm_prep_from_part(const bf16 * x, const float * w, const float * part, void * out,
                                          int rows, int n, int n_splits, float eps, float offset,
                                          PrepOut mode, cudaStream_t s) {
    const dim3 grid{unsigned(n_splits), unsigned(rows), 1u};
    switch (mode) {
        case PrepOut::Bf16:
            muse_prenorm_prep_from_part_k<PrepOut::Bf16><<<grid, 128, 0, s>>>(x, w, part, out, n, eps, offset);
            break;
        case PrepOut::F16Plain:
            muse_prenorm_prep_from_part_k<PrepOut::F16Plain><<<grid, 128, 0, s>>>(x, w, part, out, n, eps, offset);
            break;
        case PrepOut::F16Tq3Rot32:
            muse_prenorm_prep_from_part_k<PrepOut::F16Tq3Rot32><<<grid, 128, 0, s>>>(x, w, part, out, n, eps, offset);
            break;
        case PrepOut::F16Tq4Rot128:
            muse_prenorm_prep_from_part_k<PrepOut::F16Tq4Rot128><<<grid, 128, 0, s>>>(x, w, part, out, n, eps, offset);
            break;
    }
}
