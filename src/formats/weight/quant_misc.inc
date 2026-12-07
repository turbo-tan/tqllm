// Dequant / convert / top-16 kernels. Included by quant.cu inside its anonymous namespace (kernels only; no includes here).
__global__ void f32_to_bf16_k(const float * x, __nv_bfloat16 * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}

// stage 1: grid (chunks, rows), one top-16 per chunk; stage 2: top-16 over chunks*16 candidates per row
template <bool REG>
__global__ void topk16_chunk_k(const float * x, int len, int chunk, float * cv, uint32_t * ci) {
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float lv_s;
    __shared__ uint32_t li_s;
    const int row = blockIdx.y, c = blockIdx.x;
    const int beg = c * chunk, end = min(len, beg + chunk);
    const float * xr = x + int64_t(row) * len;
    if (threadIdx.x == 0) {
        lv_s = CUDART_INF_F;
        li_s = 0xffffffffu;
    }
    __syncthreads();
    float my_v[REG ? 16 : 1];
    int my_n = 0;
    for (int r = 0; r < 16; ++r) {
        float bv = -CUDART_INF_F;
        uint32_t bi = 0xffffffffu;
        const float lv = lv_s;
        const uint32_t li = li_s;
        if constexpr (REG) {
            if (r == 0) {
                for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
                    const float v = xr[i];
                    my_v[my_n++] = v;
                    if (v > bv || (v == bv && uint32_t(i) < bi)) {
                        bv = v;
                        bi = i;
                    }
                }
            } else {
                for (int j = 0; j < my_n; ++j) {
                    const uint32_t i = uint32_t(beg + threadIdx.x + j * int(blockDim.x));
                    const float v = my_v[j];
                    const bool below = v < lv || (v == lv && i > li);
                    if (below && (v > bv || (v == bv && i < bi))) {
                        bv = v;
                        bi = i;
                    }
                }
            }
        } else {
            for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
                const float v = xr[i];
                const bool below = v < lv || (v == lv && uint32_t(i) > li);
                if (below && (v > bv || (v == bv && uint32_t(i) < bi))) {
                    bv = v;
                    bi = i;
                }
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
        if (threadIdx.x % 32 == 0) {
            sv[threadIdx.x / 32] = bv;
            si[threadIdx.x / 32] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < 8; ++w)
                if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                    bv = sv[w];
                    bi = si[w];
                }
            const int64_t o = (int64_t(row) * gridDim.x + c) * 16 + r;
            cv[o] = bv;
            ci[o] = bi;
            lv_s = bv;
            li_s = bi;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) topk16_merge_k(const float * cv, const uint32_t * ci, int ncand, float * vals, uint32_t * idx) {
    // 8 warps per row; register-cache <= 4 candidates/thread (ncand <= 1024) for 1x GMEM read across all 16 rounds.
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float lv_s;
    __shared__ uint32_t li_s;
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * v = cv + int64_t(row) * ncand;
    const uint32_t * ix = ci + int64_t(row) * ncand;
    if (tid == 0) {
        lv_s = CUDART_INF_F;
        li_s = 0xffffffffu;
    }
    __syncthreads();
    float mv[4];
    uint32_t mi[4];
    int mn = 0;
    const bool cache = ncand <= 1024;
    if (cache) {
        for (int i = tid; i < ncand; i += 256) {
            mv[mn] = v[i];
            mi[mn] = ix[i];
            ++mn;
        }
    }
    for (int r = 0; r < 16; ++r) {
        float bv = -CUDART_INF_F;
        uint32_t bi = 0xffffffffu;
        const float lv = lv_s;
        const uint32_t li = li_s;
        if (cache) {
            for (int j = 0; j < mn; ++j) {
                const float a = mv[j];
                const uint32_t id = mi[j];
                const bool below = a < lv || (a == lv && id > li);
                if (below && (a > bv || (a == bv && id < bi))) {
                    bv = a;
                    bi = id;
                }
            }
        } else {
            for (int i = tid; i < ncand; i += 256) {
                const float a = v[i];
                const uint32_t id = ix[i];
                const bool below = a < lv || (a == lv && id > li);
                if (below && (a > bv || (a == bv && id < bi))) {
                    bv = a;
                    bi = id;
                }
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
            sv[warp] = bv;
            si[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < 8; ++w)
                if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                    bv = sv[w];
                    bi = si[w];
                }
            vals[row * 16 + r] = bv;
            idx[row * 16 + r] = bi;
            lv_s = bv;
            li_s = bi;
        }
        __syncthreads();
    }
}

__global__ void bf16_to_h_k(const __nv_bfloat16 * x, __half * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(__bfloat162float(x[i]));
}

__global__ void bf16_to_f32_k(const __nv_bfloat16 * x, float * y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}
