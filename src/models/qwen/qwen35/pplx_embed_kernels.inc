// Packed varlen, chunked GDN, and FP8/MXFP8 kernels for pplx_embed.cu (included inside anonymous namespace).
// Vectorized Q8_0 [rows][cols] -> BF16 [rows][cols] (1 thread per 8 weights, 16-byte coalesced stores, bit-identical to embed_multi_q8_0)
__global__ void k_q8_0_to_bf16_vec(const uint8_t * w, size_t total_groups, __nv_bfloat16 * out) {
    for (size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g < total_groups; g += size_t(gridDim.x) * blockDim.x) {
        const size_t b = g >> 2;
        const int q = int(g & 3);
        const uint8_t * blk = w + b * 34;
        const float d = __half2float(*reinterpret_cast<const __half *>(blk));
        const uint16_t * p = reinterpret_cast<const uint16_t *>(blk + 2 + q * 8);
        __nv_bfloat162 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t w16 = p[i];
            const int8_t a = static_cast<int8_t>(w16 & 0xFFu);
            const int8_t c = static_cast<int8_t>(w16 >> 8);
            v[i] = __floats2bfloat162_rn(d * float(a), d * float(c));
        }
        reinterpret_cast<uint4 *>(out)[g] = *reinterpret_cast<const uint4 *>(v);
    }
}

// Vectorized I8H -> BF16 (1 thread per 8 weights, n % 16 == 0, bit-identical to k_i8h_to_bf16)
__global__ void k_i8h_to_bf16_vec(const int8_t * q, const __half * s, size_t total_groups, __nv_bfloat16 * out) {
    for (size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x; g < total_groups; g += size_t(gridDim.x) * blockDim.x) {
        const float d = __half2float(s[g >> 1]);
        const uint2 raw = reinterpret_cast<const uint2 *>(q)[g];
        const int8_t * qi = reinterpret_cast<const int8_t *>(&raw);
        __nv_bfloat162 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = __floats2bfloat162_rn(d * float(qi[2 * i]), d * float(qi[2 * i + 1]));
        reinterpret_cast<uint4 *>(out)[g] = *reinterpret_cast<const uint4 *>(v);
    }
}

// Fused x = bf16(x + y) followed by h = bf16(rmsnorm(x) * w), exact BF16 residual rounding, zero stack spills.
__global__ void k_add_rms_bf16(__nv_bfloat16 * x, const __nv_bfloat16 * y, const float * w, __nv_bfloat16 * h,
                               int cols, float eps) {
    __shared__ float sh[32];
    const size_t row = size_t(blockIdx.x) * cols;
    __nv_bfloat16 * xr = x + row;
    const __nv_bfloat16 * yr = y + row;
    __nv_bfloat16 * hr = h + row;
    const int n8 = cols >> 3;
    if (n8 == 512 && blockDim.x == 256) {
        const int g0 = threadIdx.x, g1 = threadIdx.x + 256;
        const uint4 ax0 = reinterpret_cast<const uint4 *>(xr)[g0], ay0 = reinterpret_cast<const uint4 *>(yr)[g0];
        const uint4 ax1 = reinterpret_cast<const uint4 *>(xr)[g1], ay1 = reinterpret_cast<const uint4 *>(yr)[g1];
        const __nv_bfloat162 * bx0 = reinterpret_cast<const __nv_bfloat162 *>(&ax0);
        const __nv_bfloat162 * by0 = reinterpret_cast<const __nv_bfloat162 *>(&ay0);
        const __nv_bfloat162 * bx1 = reinterpret_cast<const __nv_bfloat162 *>(&ax1);
        const __nv_bfloat162 * by1 = reinterpret_cast<const __nv_bfloat162 *>(&ay1);
        __nv_bfloat162 s0[4], s1[4];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(bx0[i]), fy = __bfloat1622float2(by0[i]);
            s0[i] = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
            const float2 fs = __bfloat1622float2(s0[i]);
            ss += fs.x * fs.x + fs.y * fs.y;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(bx1[i]), fy = __bfloat1622float2(by1[i]);
            s1[i] = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
            const float2 fs = __bfloat1622float2(s1[i]);
            ss += fs.x * fs.x + fs.y * fs.y;
        }
        reinterpret_cast<uint4 *>(xr)[g0] = *reinterpret_cast<const uint4 *>(s0);
        reinterpret_cast<uint4 *>(xr)[g1] = *reinterpret_cast<const uint4 *>(s1);
        const float inv = rsqrtf(block_sum(ss, sh) / float(cols) + eps);
        const float4 w0a = reinterpret_cast<const float4 *>(w)[2 * g0], w0b = reinterpret_cast<const float4 *>(w)[2 * g0 + 1];
        const float4 w1a = reinterpret_cast<const float4 *>(w)[2 * g1], w1b = reinterpret_cast<const float4 *>(w)[2 * g1 + 1];
        __nv_bfloat162 h0[4], h1[4];
        const float2 p0 = __bfloat1622float2(s0[0]), p1 = __bfloat1622float2(s0[1]), p2 = __bfloat1622float2(s0[2]), p3 = __bfloat1622float2(s0[3]);
        h0[0] = __floats2bfloat162_rn(p0.x * inv * w0a.x, p0.y * inv * w0a.y);
        h0[1] = __floats2bfloat162_rn(p1.x * inv * w0a.z, p1.y * inv * w0a.w);
        h0[2] = __floats2bfloat162_rn(p2.x * inv * w0b.x, p2.y * inv * w0b.y);
        h0[3] = __floats2bfloat162_rn(p3.x * inv * w0b.z, p3.y * inv * w0b.w);
        const float2 q0 = __bfloat1622float2(s1[0]), q1 = __bfloat1622float2(s1[1]), q2 = __bfloat1622float2(s1[2]), q3 = __bfloat1622float2(s1[3]);
        h1[0] = __floats2bfloat162_rn(q0.x * inv * w1a.x, q0.y * inv * w1a.y);
        h1[1] = __floats2bfloat162_rn(q1.x * inv * w1a.z, q1.y * inv * w1a.w);
        h1[2] = __floats2bfloat162_rn(q2.x * inv * w1b.x, q2.y * inv * w1b.y);
        h1[3] = __floats2bfloat162_rn(q3.x * inv * w1b.z, q3.y * inv * w1b.w);
        reinterpret_cast<uint4 *>(hr)[g0] = *reinterpret_cast<const uint4 *>(h0);
        reinterpret_cast<uint4 *>(hr)[g1] = *reinterpret_cast<const uint4 *>(h1);
        return;
    }
    float ss = 0.f;
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        const uint4 ax = reinterpret_cast<const uint4 *>(xr)[g];
        const uint4 ay = reinterpret_cast<const uint4 *>(yr)[g];
        const __nv_bfloat162 * bx = reinterpret_cast<const __nv_bfloat162 *>(&ax);
        const __nv_bfloat162 * by = reinterpret_cast<const __nv_bfloat162 *>(&ay);
        __nv_bfloat162 out2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fx = __bfloat1622float2(bx[i]), fy = __bfloat1622float2(by[i]);
            const __nv_bfloat162 sum2 = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
            out2[i] = sum2;
            const float2 fs = __bfloat1622float2(sum2);
            ss += fs.x * fs.x + fs.y * fs.y;
        }
        reinterpret_cast<uint4 *>(xr)[g] = *reinterpret_cast<const uint4 *>(out2);
    }
    const float inv = rsqrtf(block_sum(ss, sh) / float(cols) + eps);
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        const uint4 ax = reinterpret_cast<const uint4 *>(xr)[g];
        const __nv_bfloat162 * bx = reinterpret_cast<const __nv_bfloat162 *>(&ax);
        const float4 w0 = reinterpret_cast<const float4 *>(w)[2 * g];
        const float4 w1 = reinterpret_cast<const float4 *>(w)[2 * g + 1];
        const float2 f0 = __bfloat1622float2(bx[0]), f1 = __bfloat1622float2(bx[1]);
        const float2 f2 = __bfloat1622float2(bx[2]), f3 = __bfloat1622float2(bx[3]);
        __nv_bfloat162 h2[4];
        h2[0] = __floats2bfloat162_rn(f0.x * inv * w0.x, f0.y * inv * w0.y);
        h2[1] = __floats2bfloat162_rn(f1.x * inv * w0.z, f1.y * inv * w0.w);
        h2[2] = __floats2bfloat162_rn(f2.x * inv * w1.x, f2.y * inv * w1.y);
        h2[3] = __floats2bfloat162_rn(f3.x * inv * w1.z, f3.y * inv * w1.w);
        reinterpret_cast<uint4 *>(hr)[g] = *reinterpret_cast<const uint4 *>(h2);
    }
}

// Initial RMSNorm: BF16 x -> BF16 h (vectorized uint4, cols % 8 == 0).
__global__ void k_rms_bf16(const __nv_bfloat16 * x, const float * w, __nv_bfloat16 * h, int cols, float eps) {
    __shared__ float sh[32];
    const size_t row = size_t(blockIdx.x) * cols;
    const __nv_bfloat16 * xr = x + row;
    __nv_bfloat16 * hr = h + row;
    const int n8 = cols >> 3;
    float ss = 0.f;
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        const uint4 ax = reinterpret_cast<const uint4 *>(xr)[g];
        const __nv_bfloat162 * bx = reinterpret_cast<const __nv_bfloat162 *>(&ax);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(bx[i]);
            ss += f.x * f.x + f.y * f.y;
        }
    }
    const float inv = rsqrtf(block_sum(ss, sh) / float(cols) + eps);
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        const uint4 ax = reinterpret_cast<const uint4 *>(xr)[g];
        const __nv_bfloat162 * bx = reinterpret_cast<const __nv_bfloat162 *>(&ax);
        const float4 w0 = reinterpret_cast<const float4 *>(w)[2 * g];
        const float4 w1 = reinterpret_cast<const float4 *>(w)[2 * g + 1];
        const float2 f0 = __bfloat1622float2(bx[0]), f1 = __bfloat1622float2(bx[1]);
        const float2 f2 = __bfloat1622float2(bx[2]), f3 = __bfloat1622float2(bx[3]);
        __nv_bfloat162 h2[4];
        h2[0] = __floats2bfloat162_rn(f0.x * inv * w0.x, f0.y * inv * w0.y);
        h2[1] = __floats2bfloat162_rn(f1.x * inv * w0.z, f1.y * inv * w0.w);
        h2[2] = __floats2bfloat162_rn(f2.x * inv * w1.x, f2.y * inv * w1.y);
        h2[3] = __floats2bfloat162_rn(f3.x * inv * w1.z, f3.y * inv * w1.w);
        reinterpret_cast<uint4 *>(hr)[g] = *reinterpret_cast<const uint4 *>(h2);
    }
}

// Vectorized SwiGLU on BF16 gu -> BF16 act, F % 8 == 0.
__global__ void k_swiglu_bf16_vec(const __nv_bfloat16 * gu, int F, __nv_bfloat16 * act) {
    const int tkn = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = F >> 3;
    if (g >= n8) return;
    const uint4 ag = __ldg(reinterpret_cast<const uint4 *>(gu + int64_t(tkn) * 2 * F) + g);
    const uint4 au = __ldg(reinterpret_cast<const uint4 *>(gu + int64_t(tkn) * 2 * F + F) + g);
    const __nv_bfloat162 * bg = reinterpret_cast<const __nv_bfloat162 *>(&ag);
    const __nv_bfloat162 * bu = reinterpret_cast<const __nv_bfloat162 *>(&au);
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fg = __bfloat1622float2(bg[i]), fu = __bfloat1622float2(bu[i]);
        const float s0 = fg.x / (1.f + expf(-fg.x));
        const float s1 = fg.y / (1.f + expf(-fg.y));
        out2[i] = __floats2bfloat162_rn(s0 * fu.x, s1 * fu.y);
    }
    reinterpret_cast<uint4 *>(act + int64_t(tkn) * F)[g] = *reinterpret_cast<const uint4 *>(out2);
}

// Vectorized in-place attention sigmoid gate: BF16 o *= bf16(sigmoid(BF16 gate)), bit-identical to sigmoid_gate_multi_k.
__global__ void k_sigmoid_gate_bf16_vec(__nv_bfloat16 * o, const __nv_bfloat16 * qg0, int ts, int heads, int hd) {
    const int tkn = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int hd8 = hd >> 3;
    if (g >= heads * hd8) return;
    const int h = g / hd8, d8 = g % hd8;
    __nv_bfloat16 * dst = o + (int64_t(tkn) * heads + h) * hd;
    const uint4 ao = reinterpret_cast<const uint4 *>(dst)[d8];
    const uint4 ag = __ldg(reinterpret_cast<const uint4 *>(qg0 + int64_t(tkn) * ts + int64_t(h) * 2 * hd + hd) + d8);
    const __nv_bfloat162 * bo = reinterpret_cast<const __nv_bfloat162 *>(&ao);
    const __nv_bfloat162 * bg = reinterpret_cast<const __nv_bfloat162 *>(&ag);
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fo = __bfloat1622float2(bo[i]), fg = __bfloat1622float2(bg[i]);
        const float sg0 = __bfloat162float(__float2bfloat16_rn(1.f / (1.f + expf(-fg.x))));
        const float sg1 = __bfloat162float(__float2bfloat16_rn(1.f / (1.f + expf(-fg.y))));
        out2[i] = __floats2bfloat162_rn(fo.x * sg0, fo.y * sg1);
    }
    reinterpret_cast<uint4 *>(dst)[d8] = *reinterpret_cast<const uint4 *>(out2);
}

// Warp-per-head gated RMSNorm: BF16 x, BF16 z -> BF16 y (dim == 128, 4 warps/block, bit-identical to gated_rms_multi_k).
__global__ void k_gated_rms_bf16_warp(const __nv_bfloat16 * x, const __nv_bfloat16 * z0, int zs, int heads, int total_rows,
                                      const float * w, __nv_bfloat16 * y, float eps) {
    const int row_idx = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row_idx >= total_rows) return;
    const int lane = threadIdx.x & 31;
    const int tkn = row_idx / heads, h = row_idx % heads;
    const uint2 ax = reinterpret_cast<const uint2 *>(x + int64_t(row_idx) * 128)[lane];
    const uint2 az = __ldg(reinterpret_cast<const uint2 *>(z0 + int64_t(tkn) * zs + int64_t(h) * 128) + lane);
    const float4 wf = reinterpret_cast<const float4 *>(w)[lane];
    const __nv_bfloat162 * bx = reinterpret_cast<const __nv_bfloat162 *>(&ax);
    const __nv_bfloat162 * bz = reinterpret_cast<const __nv_bfloat162 *>(&az);
    const float2 fx0 = __bfloat1622float2(bx[0]), fx1 = __bfloat1622float2(bx[1]);
    const float2 fz0 = __bfloat1622float2(bz[0]), fz1 = __bfloat1622float2(bz[1]);
    const float ss = warp_sum(fx0.x * fx0.x + fx0.y * fx0.y + fx1.x * fx1.x + fx1.y * fx1.y);
    const float inv = rsqrtf(ss / 128.f + eps);
    const float n0x = __bfloat162float(__float2bfloat16_rn(fx0.x * inv));
    const float n0y = __bfloat162float(__float2bfloat16_rn(fx0.y * inv));
    const float n1x = __bfloat162float(__float2bfloat16_rn(fx1.x * inv));
    const float n1y = __bfloat162float(__float2bfloat16_rn(fx1.y * inv));
    __nv_bfloat162 out2[2];
    out2[0] = __floats2bfloat162_rn(wf.x * n0x * silu(fz0.x), wf.y * n0y * silu(fz0.y));
    out2[1] = __floats2bfloat162_rn(wf.z * n1x * silu(fz1.x), wf.w * n1y * silu(fz1.y));
    reinterpret_cast<uint2 *>(y + int64_t(row_idx) * 128)[lane] = *reinterpret_cast<const uint2 *>(out2);
}

// Single-launch RMSNorm + RoPE from BF16 input -> BF16 output (uses precomputed inv_freq + sincosf).
__global__ void k_rms_rope_bf16_varlen(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts,
                                       int yrs, int len, int rows, float eps, int rot, const int * d_pos, const float * inv_freq) {
    __shared__ float sh[32];
    __shared__ __nv_bfloat16 sy[512];
    const int i = blockIdx.x / rows, r = blockIdx.x % rows, j = threadIdx.x, half = rot / 2;
    const __nv_bfloat16 * xr = x + int64_t(i) * xts + int64_t(r) * xrs;
    __nv_bfloat16 * yr = y + int64_t(i) * yts + int64_t(r) * yrs;
    const float v = __bfloat162float(xr[j]);
    const float inv = rsqrtf(block_sum(v * v, sh) / len + eps);
    sy[j] = __float2bfloat16_rn(v * inv * w[j]);
    __syncthreads();
    if (j < half) {
        const int p = d_pos[i];
        const float ang = float(p) * __ldg(&inv_freq[j]);
        float sf, cf;
        sincosf(ang, &sf, &cf);
        const float c = __bfloat162float(__float2bfloat16_rn(cf));
        const float s = __bfloat162float(__float2bfloat16_rn(sf));
        const float a = __bfloat162float(sy[j]), b = __bfloat162float(sy[j + half]);
        yr[j] = __float2bfloat16_rn(a * c - b * s);
        yr[j + half] = __float2bfloat16_rn(b * c + a * s);
    } else if (j >= rot) {
        yr[j] = sy[j];
    }
}

// Vectorized 8-channel varlen 4-tap causal depthwise conv + SiLU (C % 8 == 0 && xs % 8 == 0, 16-byte coalesced I/O).
__global__ void k_conv_varlen_bf16_vec(const __nv_bfloat16 * xin, int xs, int T, const int * d_pos, const float * w,
                                       __nv_bfloat16 * y, int C) {
    constexpr int RUN = 32;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * RUN;
    if (g >= (C >> 3) || t0 >= T) return;
    const int c0 = g << 3;
    float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wf = reinterpret_cast<const float4 *>(w)[c0 + e];
        w0[e] = wf.x; w1[e] = wf.y; w2[e] = wf.z; w3[e] = wf.w;
    }
    auto unpack8 = [](uint4 v, float (&f)[8]) {
        const __nv_bfloat162 * b = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 t = __bfloat1622float2(b[i]);
            f[2 * i] = t.x; f[2 * i + 1] = t.y;
        }
    };
    const int t1 = min(T, t0 + RUN);
    const int xs8 = xs >> 3, c8 = C >> 3;
    const uint4 * x4 = reinterpret_cast<const uint4 *>(xin);
    uint4 * y4 = reinterpret_cast<uint4 *>(y);
    float s0[8] = {}, s1[8] = {}, s2[8] = {};
    for (int t = t0; t < t1; ++t) {
        const int p = d_pos[t];
        if (t == t0 || p == 0) {
            if (p >= 3) unpack8(__ldg(x4 + int64_t(t - 3) * xs8 + g), s0);
            else { for (int e = 0; e < 8; ++e) s0[e] = 0.f; }
            if (p >= 2) unpack8(__ldg(x4 + int64_t(t - 2) * xs8 + g), s1);
            else { for (int e = 0; e < 8; ++e) s1[e] = 0.f; }
            if (p >= 1) unpack8(__ldg(x4 + int64_t(t - 1) * xs8 + g), s2);
            else { for (int e = 0; e < 8; ++e) s2[e] = 0.f; }
        }
        float xc[8];
        unpack8(__ldg(x4 + int64_t(t) * xs8 + g), xc);
        __nv_bfloat162 out2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e0 = 2 * i, e1 = 2 * i + 1;
            const float a0 = w0[e0] * s0[e0] + w1[e0] * s1[e0] + w2[e0] * s2[e0] + w3[e0] * xc[e0];
            const float a1 = w0[e1] * s0[e1] + w1[e1] * s1[e1] + w2[e1] * s2[e1] + w3[e1] * xc[e1];
            const float cv0 = __bfloat162float(__float2bfloat16_rn(a0));
            const float cv1 = __bfloat162float(__float2bfloat16_rn(a1));
            out2[i] = __floats2bfloat162_rn(cv0 / (1.f + expf(-cv0)), cv1 / (1.f + expf(-cv1)));
        }
        y4[int64_t(t) * c8 + g] = *reinterpret_cast<const uint4 *>(out2);
#pragma unroll
        for (int e = 0; e < 8; ++e) { s0[e] = s1[e]; s1[e] = s2[e]; s2[e] = xc[e]; }
    }
}

// Single-launch varlen 4-tap causal depthwise conv + SiLU across all packed segments (d_pos[t] == 0 resets history).
__global__ void k_conv_varlen_bf16(const __nv_bfloat16 * xin, int xs, int T, const int * d_pos, const float * w,
                                   __nv_bfloat16 * y, int C) {
    constexpr int RUN = 32;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * RUN;
    if (c >= C || t0 >= T) return;
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const int t1 = min(T, t0 + RUN);
    const __nv_bfloat16 z = __float2bfloat16_rn(0.f);
    __nv_bfloat16 s0 = z, s1 = z, s2 = z;
    for (int t = t0; t < t1; ++t) {
        const int p = d_pos[t];
        if (t == t0 || p == 0) {
            s0 = p >= 3 ? xin[int64_t(t - 3) * xs + c] : z;
            s1 = p >= 2 ? xin[int64_t(t - 2) * xs + c] : z;
            s2 = p >= 1 ? xin[int64_t(t - 1) * xs + c] : z;
        }
        const __nv_bfloat16 xc = xin[int64_t(t) * xs + c];
        const float acc = w0 * __bfloat162float(s0) + w1 * __bfloat162float(s1) + w2 * __bfloat162float(s2) +
                          w3 * __bfloat162float(xc);
        const float cv = __bfloat162float(__float2bfloat16_rn(acc));
        y[int64_t(t) * C + c] = __float2bfloat16_rn(cv / (1.f + expf(-cv)));
        s0 = s1;
        s1 = s2;
        s2 = xc;
    }
}

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}
__device__ __forceinline__ uint32_t pack_bf2(__nv_bfloat16 a, __nv_bfloat16 b) {
    const __nv_bfloat162 h = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Single-launch exact FP32 sequential GDN for short segments (n <= 64): zero global state, 4+ blocks/SM, cosine 1.0.
template <typename AB_T>
__global__ void __launch_bounds__(128) k_gdn_seq_varlen(
    const __nv_bfloat16 * qkv, const AB_T * a0, const AB_T * b0, int abs_,
    const float * neg_a, const float * dt_bias, const int * cu_seqlens, const int * seg_ids,
    __nv_bfloat16 * y, int kheads, int vheads, int dv, bool tiled) {
    constexpr int DK = 128, SL = 4, CPW = 32 / SL, CPB = 4 * CPW, R = DK / SL, NMAX = 16;
    __shared__ __align__(16) __nv_bfloat16 qs[NMAX][DK], ks[NMAX][DK];
    __shared__ float coef[NMAX][5];
    __shared__ float vsh[NMAX][CPB];

    const int idx = int(blockIdx.x) / vheads, h = int(blockIdx.x) % vheads;
    const int seg = seg_ids ? seg_ids[idx] : idx;
    const int seg_start = cu_seqlens[seg], n = cu_seqlens[seg + 1] - seg_start;
    if (n <= 0) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int sl = lane / CPW, j = int(blockIdx.y) * CPB + warp * CPW + lane % CPW;
    const int kh = tiled ? (h % kheads) : (h / (vheads / kheads));
    const int qkv_dim = 2 * kheads * DK + vheads * dv;
    const float na_h = neg_a[h], dt_h = dt_bias[h];

    float S[R];
#pragma unroll
    for (int i = 0; i < R; ++i) S[i] = 0.f;

    for (int g0 = 0; g0 < n; g0 += NMAX) {
        const int ng = min(NMAX, n - g0);
        for (int tkn = 0; tkn < ng; ++tkn) {
            const __nv_bfloat16 * row = qkv + int64_t(seg_start + g0 + tkn) * qkv_dim;
            qs[tkn][t] = row[kh * DK + t];
            ks[tkn][t] = row[kheads * DK + kh * DK + t];
            if (sl == 0) vsh[tkn][warp * CPW + lane % CPW] = __bfloat162float(row[2 * kheads * DK + h * dv + j]);
        }
        if (t < ng) {
            const int64_t tok = int64_t(seg_start + g0 + t);
            coef[t][3] = 1.f / (1.f + expf(-to_f32(b0[tok * abs_ + h])));
            const float x = to_f32(a0[tok * abs_ + h]) + dt_h;
            coef[t][4] = expf(na_h * (x > 20.f ? x : log1pf(expf(x))));
        }
        __syncthreads();
        for (int tkn = warp; tkn < ng; tkn += 4) {
            float sq = 0.f, sk = 0.f, kq = 0.f;
            for (int i = lane; i < DK; i += 32) {
                const float qv = __bfloat162float(qs[tkn][i]), kv = __bfloat162float(ks[tkn][i]);
                sq += qv * qv; sk += kv * kv; kq += kv * qv;
            }
            sq = warp_sum(sq); sk = warp_sum(sk); kq = warp_sum(kq);
            if (lane == 0) {
                const float nq = rsqrtf(sq + 1e-6f) * 0.08838834764831845f, nk = rsqrtf(sk + 1e-6f);
                coef[tkn][0] = nq; coef[tkn][1] = nk; coef[tkn][2] = kq * nk * nq;
            }
        }
        __syncthreads();
        for (int tkn = 0; tkn < ng; ++tkn) {
            const float nq = coef[tkn][0], nk = coef[tkn][1], kq = coef[tkn][2], beta = coef[tkn][3], decay = coef[tkn][4];
            float kv_mem = 0.f, sq_out = 0.f;
#pragma unroll
            for (int i = 0; i < R; i += 4) {
                const uint2 k4 = *reinterpret_cast<const uint2 *>(&ks[tkn][sl * R + i]);
                const uint2 q4 = *reinterpret_cast<const uint2 *>(&qs[tkn][sl * R + i]);
                const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&k4.x));
                const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&k4.y));
                const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q4.x));
                const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q4.y));
                const float kr[4] = {k01.x, k01.y, k23.x, k23.y}, qr[4] = {q01.x, q01.y, q23.x, q23.y};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    S[i + e] *= decay;
                    kv_mem += S[i + e] * kr[e];
                    sq_out += S[i + e] * qr[e];
                }
            }
#pragma unroll
            for (int o = CPW; o < 32; o <<= 1) kv_mem += __shfl_xor_sync(0xffffffffu, kv_mem, o);
#pragma unroll
            for (int o = CPW; o < 32; o <<= 1) sq_out += __shfl_xor_sync(0xffffffffu, sq_out, o);
            const float delta = (vsh[tkn][warp * CPW + lane % CPW] - kv_mem * nk) * beta;
#pragma unroll
            for (int i = 0; i < R; i += 4) {
                const uint2 k4 = *reinterpret_cast<const uint2 *>(&ks[tkn][sl * R + i]);
                const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&k4.x));
                const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&k4.y));
                const float kr[4] = {k01.x, k01.y, k23.x, k23.y};
#pragma unroll
                for (int e = 0; e < 4; ++e) S[i + e] += kr[e] * nk * delta;
            }
            if (sl == 0) y[(int64_t(seg_start + g0 + tkn) * vheads + h) * dv + j] = __float2bfloat16_rn(sq_out * nq + delta * kq);
        }
        __syncthreads();
    }
}

// Single-launch Chunked WY Gated Delta Net for long segments (BT=32, DK=128, DV_TILE=64, 8 warps = 256 threads).
// BF16 shared memory (~40.4 KB -> 2 blocks/SM) + mma.m16n8k16.f32.bf16 (full FP32 exponent range, zero underflow/overflow).
// Exact FP32 state S_T[64][128] in registers and exact FP32 T=(I+M)^-1 forward substitution.
namespace gdn_chunk {
constexpr int BT = 32, DK = 128, DV_TILE = 64, NW = 8;
constexpr int SQ = DK + 8, SV = DV_TILE + 8, STF = BT + 4, STH = BT + 8;
constexpr size_t smem_bytes() {
    // 4-byte aligned layout: float arrays first (o_s, t_s, meta), then bf16 arrays (q_s, k_s, u_s, t_h, a_h)
    return (size_t(BT) * SV + size_t(BT) * STF + 3 * BT) * sizeof(float) +
           (size_t(BT) * SQ * 2 + size_t(BT) * SV + size_t(BT) * STH * 2) * sizeof(__nv_bfloat16);
}
}  // namespace gdn_chunk

template <typename AB_T>
__global__ void __launch_bounds__(gdn_chunk::NW * 32, 2) k_gdn_chunked_varlen_bf16(
    const __nv_bfloat16 * qkv, const AB_T * a0, const AB_T * b0, int abs_,
    const float * neg_a, const float * dt_bias, const int * cu_seqlens, const int * seg_ids,
    __nv_bfloat16 * y, int kheads, int vheads, int dv, bool tiled) {
    using namespace gdn_chunk;
    extern __shared__ __align__(16) float smem[];
    float * o_s = smem;                                               // [BT][SV] FP32 O_inter
    float * t_s = o_s + BT * SV;                                      // [BT][STF] FP32 M -> T=(I+M)^-1 (reused as bf16[BT][SV] wp0 in 5d)
    float * g_s = t_s + BT * STF;                                     // [BT]
    float * gamma_s = g_s + BT;                                       // [BT]
    float * beta_s = gamma_s + BT;                                    // [BT]
    __nv_bfloat16 * q_s = reinterpret_cast<__nv_bfloat16 *>(beta_s + BT);  // [BT][SQ] BF16 Q -> Q_decay, then W
    __nv_bfloat16 * k_s = q_s + BT * SQ;                              // [BT][SQ] BF16 K -> K_decay
    __nv_bfloat16 * u_s = k_s + BT * SQ;                              // [BT][SV] BF16 beta*V -> U -> U_hat
    __nv_bfloat16 * t_h = u_s + BT * SV;                              // [BT][STH] BF16 T -> T*diag(beta*exp(gamma))
    __nv_bfloat16 * a_h = t_h + BT * STH;                             // [BT][STH] BF16 A = tril(Q K^T * decay)

    const int idx = int(blockIdx.x) / vheads, h = int(blockIdx.x) % vheads;
    const int seg = seg_ids ? seg_ids[idx] : idx;
    const int j0 = int(blockIdx.y) * DV_TILE;
    const int seg_start = cu_seqlens[seg], n = cu_seqlens[seg + 1] - seg_start;
    if (n <= 0) return;
    const int kh = tiled ? (h % kheads) : (h / (vheads / kheads));
    const int qkv_dim = 2 * kheads * DK + vheads * dv;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wv = warp >> 1, wk = warp & 1;
    const float na_h = neg_a[h], dt_h = dt_bias[h];

    float S_T[8][4];  // [16][64] tile of S_T[DV_TILE][DK] in C/D MMA layout -> already A-operand layout for m16n8k16!
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) S_T[kt][0] = S_T[kt][1] = S_T[kt][2] = S_T[kt][3] = 0.f;

    // out[4][4] = S_T_tile[16][64] @ mat_s^T[64][32] with ZERO shuffles (4 k16 steps!)
    auto mul_st_matT = [&](const __nv_bfloat16 * mat_s, float (&out)[4][4]) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) out[nt][0] = out[nt][1] = out[nt][2] = out[nt][3] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t a0 = pack_bf16(S_T[2 * kt][0], S_T[2 * kt][1]);
            const uint32_t a1 = pack_bf16(S_T[2 * kt][2], S_T[2 * kt][3]);
            const uint32_t a2 = pack_bf16(S_T[2 * kt + 1][0], S_T[2 * kt + 1][1]);
            const uint32_t a3 = pack_bf16(S_T[2 * kt + 1][2], S_T[2 * kt + 1][3]);
            const int k0 = wk * 64 + kt * 16;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __nv_bfloat16 * mr = mat_s + (nt * 8 + gid) * SQ + k0;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(mr + 2 * tig);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(mr + 2 * tig + 8);
                mma_bf16(out[nt], a0, a1, a2, a3, b0, b1);
            }
        }
    };

    for (int c0 = 0; c0 < n; c0 += BT) {
        const int m = min(BT, n - c0);
        const bool has_prev = (c0 > 0);
        const bool has_next = (c0 + BT < n);

        // 1. Load & normalize Q, K -> BF16; load beta*V -> BF16 u_s; compute beta, g
        for (int i = warp; i < BT; i += NW) {
            if (i < m) {
                const int64_t tok = int64_t(seg_start + c0 + i);
                const __nv_bfloat16 * row = qkv + tok * qkv_dim;
                const uint2 q4 = reinterpret_cast<const uint2 *>(row + kh * DK)[lane];
                const uint2 k4 = reinterpret_cast<const uint2 *>(row + kheads * DK + kh * DK)[lane];
                const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q4.x));
                const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&q4.y));
                const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&k4.x));
                const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&k4.y));
                const float sq = warp_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
                const float sk = warp_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
                const float nq = rsqrtf(sq + 1e-6f) * 0.08838834764831845f;
                const float nk = rsqrtf(sk + 1e-6f);
                const uint2 qh = make_uint2(pack_bf16(q01.x * nq, q01.y * nq), pack_bf16(q23.x * nq, q23.y * nq));
                const uint2 kh2 = make_uint2(pack_bf16(k01.x * nk, k01.y * nk), pack_bf16(k23.x * nk, k23.y * nk));
                reinterpret_cast<uint2 *>(q_s + i * SQ)[lane] = qh;
                reinterpret_cast<uint2 *>(k_s + i * SQ)[lane] = kh2;
                float beta = 0.f;
                if (lane == 0) {
                    const float bf = to_f32(b0[tok * abs_ + h]);
                    const float af = to_f32(a0[tok * abs_ + h]) + dt_h;
                    beta = 1.f / (1.f + expf(-bf));
                    beta_s[i] = beta;
                    g_s[i] = na_h * (af > 20.f ? af : log1pf(expf(af)));
                }
                beta = __shfl_sync(0xffffffffu, beta, 0);
                const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162 *>(row + 2 * kheads * DK + h * dv + j0)[lane];
                const float2 fv = __bfloat1622float2(v2);
                reinterpret_cast<__nv_bfloat162 *>(u_s + i * SV)[lane] = __floats2bfloat162_rn(fv.x * beta, fv.y * beta);
            } else {
                reinterpret_cast<uint2 *>(q_s + i * SQ)[lane] = make_uint2(0, 0);
                reinterpret_cast<uint2 *>(k_s + i * SQ)[lane] = make_uint2(0, 0);
                reinterpret_cast<uint32_t *>(u_s + i * SV)[lane] = 0u;
                if (lane == 0) { beta_s[i] = 0.f; g_s[i] = 0.f; }
            }
        }
        __syncthreads();

        if (warp == 0) {
            float gv = g_s[lane];
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, gv, d);
                if (lane >= d) gv += up;
            }
            gamma_s[lane] = gv;
        }
        __syncthreads();

        // 2. K K^T -> M (in FP32 t_s) and Q K^T -> A (in BF16 a_h), 8 k16 steps, 1 tile per warp
        {
            const int tm = (warp >> 2) * 16, tn = (warp & 3) * 8;
            float ck[4] = {}, cq[4] = {};
#pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                const __nv_bfloat16 * k_bt = k_s + (tn + gid) * SQ + kk;
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(k_bt + 2 * tig);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(k_bt + 2 * tig + 8);
                const __nv_bfloat16 * k_a0 = k_s + (tm + gid) * SQ + kk;
                const __nv_bfloat16 * k_a1 = k_s + (tm + gid + 8) * SQ + kk;
                mma_bf16(ck, *reinterpret_cast<const uint32_t *>(k_a0 + 2 * tig),
                         *reinterpret_cast<const uint32_t *>(k_a1 + 2 * tig),
                         *reinterpret_cast<const uint32_t *>(k_a0 + 2 * tig + 8),
                         *reinterpret_cast<const uint32_t *>(k_a1 + 2 * tig + 8), b0, b1);
                const __nv_bfloat16 * q_a0 = q_s + (tm + gid) * SQ + kk;
                const __nv_bfloat16 * q_a1 = q_s + (tm + gid + 8) * SQ + kk;
                mma_bf16(cq, *reinterpret_cast<const uint32_t *>(q_a0 + 2 * tig),
                         *reinterpret_cast<const uint32_t *>(q_a1 + 2 * tig),
                         *reinterpret_cast<const uint32_t *>(q_a0 + 2 * tig + 8),
                         *reinterpret_cast<const uint32_t *>(q_a1 + 2 * tig + 8), b0, b1);
            }
            const int rs[2] = {tm + gid, tm + gid + 8};
            const int cs[2] = {tn + 2 * tig, tn + 2 * tig + 1};
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = rs[ri];
                const float gr = gamma_s[r], br = beta_s[r];
#pragma unroll
                for (int ci = 0; ci < 2; ++ci) {
                    const int c = cs[ci];
                    const float dec = (c <= r && r < m) ? expf(gr - gamma_s[c]) : 0.f;
                    t_s[r * STF + c] = (c < r && r < m) ? (br * dec * ck[ri * 2 + ci]) : 0.f;
                    a_h[r * STH + c] = __float2bfloat16_rn((c <= r && r < m) ? (dec * cq[ri * 2 + ci]) : 0.f);
                }
            }
        }
        __syncthreads();

        // 3. Invert T = (I + M)^-1 in-place in FP32 t_s (warp 0)
        if (warp == 0) {
            const int c = lane;
            if (c < m) t_s[c * STF + c] = 1.f;
            for (int r = 1; r < m; ++r) {
                float val = 0.f;
                if (c < r) {
                    val = t_s[r * STF + c];
                    for (int j = c + 1; j < r; ++j) val += t_s[r * STF + j] * t_s[j * STF + c];
                }
                __syncwarp();
                if (c < r) t_s[r * STF + c] = -val;
                __syncwarp();
            }
        }
        __syncthreads();

        // Cast T -> BF16 t_h (all 8 warps, 4 rows each)
        for (int i = warp; i < BT; i += NW)
            t_h[i * STH + lane] = __float2bfloat16_rn(t_s[i * STF + lane]);
        __syncthreads();

        // 4. U = T @ (beta * V) in-place into BF16 u_s (2 k16 steps!)
        {
            const int tm = (warp >> 2) * 16, tn0 = (warp & 3) * 16;
            float u0[4] = {}, u1[4] = {};
#pragma unroll
            for (int kk = 0; kk < BT; kk += 16) {
                const __nv_bfloat16 * ta0 = t_h + (tm + gid) * STH + kk;
                const __nv_bfloat16 * ta1 = t_h + (tm + gid + 8) * STH + kk;
                const uint32_t a0 = *reinterpret_cast<const uint32_t *>(ta0 + 2 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t *>(ta1 + 2 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t *>(ta0 + 2 * tig + 8);
                const uint32_t a3 = *reinterpret_cast<const uint32_t *>(ta1 + 2 * tig + 8);
                const int c0g = tn0 + gid, c1g = tn0 + 8 + gid;
                mma_bf16(u0, a0, a1, a2, a3,
                         pack_bf2(u_s[(kk + 2 * tig) * SV + c0g], u_s[(kk + 2 * tig + 1) * SV + c0g]),
                         pack_bf2(u_s[(kk + 2 * tig + 8) * SV + c0g], u_s[(kk + 2 * tig + 9) * SV + c0g]));
                mma_bf16(u1, a0, a1, a2, a3,
                         pack_bf2(u_s[(kk + 2 * tig) * SV + c1g], u_s[(kk + 2 * tig + 1) * SV + c1g]),
                         pack_bf2(u_s[(kk + 2 * tig + 8) * SV + c1g], u_s[(kk + 2 * tig + 9) * SV + c1g]));
            }
            __syncthreads();
            const int r0 = tm + gid, r1 = tm + gid + 8, c0l = tn0 + 2 * tig, c1l = c0l + 8;
            *reinterpret_cast<__nv_bfloat162 *>(u_s + r0 * SV + c0l) = __floats2bfloat162_rn(u0[0], u0[1]);
            *reinterpret_cast<__nv_bfloat162 *>(u_s + r1 * SV + c0l) = __floats2bfloat162_rn(u0[2], u0[3]);
            *reinterpret_cast<__nv_bfloat162 *>(u_s + r0 * SV + c1l) = __floats2bfloat162_rn(u1[0], u1[1]);
            *reinterpret_cast<__nv_bfloat162 *>(u_s + r1 * SV + c1l) = __floats2bfloat162_rn(u1[2], u1[3]);
        }
        __syncthreads();

        if (!has_prev) {
            // Chunk 0 (S = 0): U_hat = U, O = A @ U
            const int tm = (warp >> 2) * 16, tn0 = (warp & 3) * 16;
            float o0[4] = {}, o1[4] = {};
#pragma unroll
            for (int kk = 0; kk < BT; kk += 16) {
                const __nv_bfloat16 * aa0 = a_h + (tm + gid) * STH + kk;
                const __nv_bfloat16 * aa1 = a_h + (tm + gid + 8) * STH + kk;
                const uint32_t a0 = *reinterpret_cast<const uint32_t *>(aa0 + 2 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t *>(aa1 + 2 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t *>(aa0 + 2 * tig + 8);
                const uint32_t a3 = *reinterpret_cast<const uint32_t *>(aa1 + 2 * tig + 8);
                const int c0g = tn0 + gid, c1g = tn0 + 8 + gid;
                mma_bf16(o0, a0, a1, a2, a3,
                         pack_bf2(u_s[(kk + 2 * tig) * SV + c0g], u_s[(kk + 2 * tig + 1) * SV + c0g]),
                         pack_bf2(u_s[(kk + 2 * tig + 8) * SV + c0g], u_s[(kk + 2 * tig + 9) * SV + c0g]));
                mma_bf16(o1, a0, a1, a2, a3,
                         pack_bf2(u_s[(kk + 2 * tig) * SV + c1g], u_s[(kk + 2 * tig + 1) * SV + c1g]),
                         pack_bf2(u_s[(kk + 2 * tig + 8) * SV + c1g], u_s[(kk + 2 * tig + 9) * SV + c1g]));
            }
            const int r0 = tm + gid, r1 = tm + gid + 8, c0l = tn0 + 2 * tig, c1l = c0l + 8;
            if (r0 < m) {
                __nv_bfloat16 * yr = y + (int64_t(seg_start + c0 + r0) * vheads + h) * dv + j0;
                *reinterpret_cast<__nv_bfloat162 *>(yr + c0l) = __floats2bfloat162_rn(o0[0], o0[1]);
                *reinterpret_cast<__nv_bfloat162 *>(yr + c1l) = __floats2bfloat162_rn(o1[0], o1[1]);
            }
            if (r1 < m) {
                __nv_bfloat16 * yr = y + (int64_t(seg_start + c0 + r1) * vheads + h) * dv + j0;
                *reinterpret_cast<__nv_bfloat162 *>(yr + c0l) = __floats2bfloat162_rn(o0[2], o0[3]);
                *reinterpret_cast<__nv_bfloat162 *>(yr + c1l) = __floats2bfloat162_rn(o1[2], o1[3]);
            }
        } else {
            // 5a. Scale Q -> Q_decay in q_s, and T_scaled -> t_h
            for (int i = warp; i < BT; i += NW) {
                const float eg = (i < m) ? expf(gamma_s[i]) : 0.f;
                const uint2 qv = reinterpret_cast<const uint2 *>(q_s + i * SQ)[lane];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&qv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&qv.y));
                reinterpret_cast<uint2 *>(q_s + i * SQ)[lane] = make_uint2(pack_bf16(f0.x * eg, f0.y * eg), pack_bf16(f1.x * eg, f1.y * eg));
                const float sc = (lane < m) ? (beta_s[lane] * expf(gamma_s[lane])) : 0.f;
                t_h[i * STH + lane] = __float2bfloat16_rn(t_s[i * STF + lane] * sc);
            }
            __syncthreads();

            // 5b. O_inter = Q_decay @ S -> FP32 o_s
            {
                float op[4][4];
                mul_st_matT(q_s, op);
                const int d0 = wv * 16 + gid, d1 = d0 + 8;
                if (wk == 0) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int t0l = nt * 8 + 2 * tig;
                        o_s[t0l * SV + d0] = op[nt][0]; o_s[(t0l + 1) * SV + d0] = op[nt][1];
                        o_s[t0l * SV + d1] = op[nt][2]; o_s[(t0l + 1) * SV + d1] = op[nt][3];
                    }
                }
                __syncthreads();
                if (wk == 1) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int t0l = nt * 8 + 2 * tig;
                        o_s[t0l * SV + d0] += op[nt][0]; o_s[(t0l + 1) * SV + d0] += op[nt][1];
                        o_s[t0l * SV + d1] += op[nt][2]; o_s[(t0l + 1) * SV + d1] += op[nt][3];
                    }
                }
                __syncthreads();
            }

            // 5c. W = T_scaled @ K -> q_s (2 k16 steps, 4 tiles per warp)
            {
                const int tm = (warp >> 2) * 16, tn0 = (warp & 3) * 32;
                float w0[4] = {}, w1[4] = {}, w2[4] = {}, w3[4] = {};
#pragma unroll
                for (int kk = 0; kk < BT; kk += 16) {
                    const __nv_bfloat16 * ta0 = t_h + (tm + gid) * STH + kk;
                    const __nv_bfloat16 * ta1 = t_h + (tm + gid + 8) * STH + kk;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t *>(ta0 + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t *>(ta1 + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t *>(ta0 + 2 * tig + 8);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t *>(ta1 + 2 * tig + 8);
                    const int c0g = tn0 + gid;
                    mma_bf16(w0, a0, a1, a2, a3,
                             pack_bf2(k_s[(kk + 2 * tig) * SQ + c0g], k_s[(kk + 2 * tig + 1) * SQ + c0g]),
                             pack_bf2(k_s[(kk + 2 * tig + 8) * SQ + c0g], k_s[(kk + 2 * tig + 9) * SQ + c0g]));
                    mma_bf16(w1, a0, a1, a2, a3,
                             pack_bf2(k_s[(kk + 2 * tig) * SQ + c0g + 8], k_s[(kk + 2 * tig + 1) * SQ + c0g + 8]),
                             pack_bf2(k_s[(kk + 2 * tig + 8) * SQ + c0g + 8], k_s[(kk + 2 * tig + 9) * SQ + c0g + 8]));
                    mma_bf16(w2, a0, a1, a2, a3,
                             pack_bf2(k_s[(kk + 2 * tig) * SQ + c0g + 16], k_s[(kk + 2 * tig + 1) * SQ + c0g + 16]),
                             pack_bf2(k_s[(kk + 2 * tig + 8) * SQ + c0g + 16], k_s[(kk + 2 * tig + 9) * SQ + c0g + 16]));
                    mma_bf16(w3, a0, a1, a2, a3,
                             pack_bf2(k_s[(kk + 2 * tig) * SQ + c0g + 24], k_s[(kk + 2 * tig + 1) * SQ + c0g + 24]),
                             pack_bf2(k_s[(kk + 2 * tig + 8) * SQ + c0g + 24], k_s[(kk + 2 * tig + 9) * SQ + c0g + 24]));
                }
                const int r0 = tm + gid, r1 = tm + gid + 8, c0l = tn0 + 2 * tig;
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r0 * SQ + c0l) = __floats2bfloat162_rn(w0[0], w0[1]);
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r1 * SQ + c0l) = __floats2bfloat162_rn(w0[2], w0[3]);
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r0 * SQ + c0l + 8) = __floats2bfloat162_rn(w1[0], w1[1]);
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r1 * SQ + c0l + 8) = __floats2bfloat162_rn(w1[2], w1[3]);
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r0 * SQ + c0l + 16) = __floats2bfloat162_rn(w2[0], w2[1]);
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r1 * SQ + c0l + 16) = __floats2bfloat162_rn(w2[2], w2[3]);
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r0 * SQ + c0l + 24) = __floats2bfloat162_rn(w3[0], w3[1]);
                *reinterpret_cast<__nv_bfloat162 *>(q_s + r1 * SQ + c0l + 24) = __floats2bfloat162_rn(w3[2], w3[3]);
            }
            __syncthreads();

            // 5d. U_hat = U - W @ S -> u_s (reuse dead t_s [4608 B] as bf16 wp0_s[BT][SV])
            {
                float wp[4][4];
                mul_st_matT(q_s, wp);
                __nv_bfloat16 * wp0_s = reinterpret_cast<__nv_bfloat16 *>(t_s);
                const int d0 = wv * 16 + gid, d1 = d0 + 8;
                if (wk == 0) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int t0l = nt * 8 + 2 * tig;
                        wp0_s[t0l * SV + d0] = __float2bfloat16_rn(wp[nt][0]);
                        wp0_s[(t0l + 1) * SV + d0] = __float2bfloat16_rn(wp[nt][1]);
                        wp0_s[t0l * SV + d1] = __float2bfloat16_rn(wp[nt][2]);
                        wp0_s[(t0l + 1) * SV + d1] = __float2bfloat16_rn(wp[nt][3]);
                    }
                }
                __syncthreads();
                if (wk == 1) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int t0l = nt * 8 + 2 * tig;
                        u_s[t0l * SV + d0] = __float2bfloat16_rn(__bfloat162float(u_s[t0l * SV + d0]) - (__bfloat162float(wp0_s[t0l * SV + d0]) + wp[nt][0]));
                        u_s[(t0l + 1) * SV + d0] = __float2bfloat16_rn(__bfloat162float(u_s[(t0l + 1) * SV + d0]) - (__bfloat162float(wp0_s[(t0l + 1) * SV + d0]) + wp[nt][1]));
                        u_s[t0l * SV + d1] = __float2bfloat16_rn(__bfloat162float(u_s[t0l * SV + d1]) - (__bfloat162float(wp0_s[t0l * SV + d1]) + wp[nt][2]));
                        u_s[(t0l + 1) * SV + d1] = __float2bfloat16_rn(__bfloat162float(u_s[(t0l + 1) * SV + d1]) - (__bfloat162float(wp0_s[(t0l + 1) * SV + d1]) + wp[nt][3]));
                    }
                }
                __syncthreads();
            }

            // 5e. O = O_inter + A @ U_hat -> global y (BF16)
            {
                const int tm = (warp >> 2) * 16, tn0 = (warp & 3) * 16;
                const int r0 = tm + gid, r1 = tm + gid + 8, c0l = tn0 + 2 * tig, c1l = c0l + 8;
                float o0[4] = {o_s[r0 * SV + c0l], o_s[r0 * SV + c0l + 1], o_s[r1 * SV + c0l], o_s[r1 * SV + c0l + 1]};
                float o1[4] = {o_s[r0 * SV + c1l], o_s[r0 * SV + c1l + 1], o_s[r1 * SV + c1l], o_s[r1 * SV + c1l + 1]};
#pragma unroll
                for (int kk = 0; kk < BT; kk += 16) {
                    const __nv_bfloat16 * aa0 = a_h + r0 * STH + kk;
                    const __nv_bfloat16 * aa1 = a_h + r1 * STH + kk;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t *>(aa0 + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t *>(aa1 + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t *>(aa0 + 2 * tig + 8);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t *>(aa1 + 2 * tig + 8);
                    const int c0g = tn0 + gid, c1g = tn0 + 8 + gid;
                    mma_bf16(o0, a0, a1, a2, a3,
                             pack_bf2(u_s[(kk + 2 * tig) * SV + c0g], u_s[(kk + 2 * tig + 1) * SV + c0g]),
                             pack_bf2(u_s[(kk + 2 * tig + 8) * SV + c0g], u_s[(kk + 2 * tig + 9) * SV + c0g]));
                    mma_bf16(o1, a0, a1, a2, a3,
                             pack_bf2(u_s[(kk + 2 * tig) * SV + c1g], u_s[(kk + 2 * tig + 1) * SV + c1g]),
                             pack_bf2(u_s[(kk + 2 * tig + 8) * SV + c1g], u_s[(kk + 2 * tig + 9) * SV + c1g]));
                }
                if (r0 < m) {
                    __nv_bfloat16 * yr = y + (int64_t(seg_start + c0 + r0) * vheads + h) * dv + j0;
                    *reinterpret_cast<__nv_bfloat162 *>(yr + c0l) = __floats2bfloat162_rn(o0[0], o0[1]);
                    *reinterpret_cast<__nv_bfloat162 *>(yr + c1l) = __floats2bfloat162_rn(o1[0], o1[1]);
                }
                if (r1 < m) {
                    __nv_bfloat16 * yr = y + (int64_t(seg_start + c0 + r1) * vheads + h) * dv + j0;
                    *reinterpret_cast<__nv_bfloat162 *>(yr + c0l) = __floats2bfloat162_rn(o0[2], o0[3]);
                    *reinterpret_cast<__nv_bfloat162 *>(yr + c1l) = __floats2bfloat162_rn(o1[2], o1[3]);
                }
            }
        }

        // 6. State update S_T = exp(gamma_{m-1}) S_T + U_hat^T @ K_decay (2 k16 steps!)
        if (has_next) {
            const float g_end = gamma_s[m - 1];
            const float chunk_dec = expf(g_end);
            for (int i = warp; i < BT; i += NW) {
                const float ek = (i < m) ? expf(g_end - gamma_s[i]) : 0.f;
                const uint2 kv = reinterpret_cast<const uint2 *>(k_s + i * SQ)[lane];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kv.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kv.y));
                reinterpret_cast<uint2 *>(k_s + i * SQ)[lane] = make_uint2(pack_bf16(f0.x * ek, f0.y * ek), pack_bf16(f1.x * ek, f1.y * ek));
            }
            if (has_prev) {
#pragma unroll
                for (int kt = 0; kt < 8; ++kt)
                    S_T[kt][0] *= chunk_dec, S_T[kt][1] *= chunk_dec, S_T[kt][2] *= chunk_dec, S_T[kt][3] *= chunk_dec;
            }
            __syncthreads();
            const int dv0 = wv * 16 + gid, dv1 = dv0 + 8;
#pragma unroll
            for (int kk = 0; kk < BT; kk += 16) {
                const uint32_t a0 = pack_bf2(u_s[(kk + 2 * tig) * SV + dv0], u_s[(kk + 2 * tig + 1) * SV + dv0]);
                const uint32_t a1 = pack_bf2(u_s[(kk + 2 * tig) * SV + dv1], u_s[(kk + 2 * tig + 1) * SV + dv1]);
                const uint32_t a2 = pack_bf2(u_s[(kk + 2 * tig + 8) * SV + dv0], u_s[(kk + 2 * tig + 9) * SV + dv0]);
                const uint32_t a3 = pack_bf2(u_s[(kk + 2 * tig + 8) * SV + dv1], u_s[(kk + 2 * tig + 9) * SV + dv1]);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int kc = wk * 64 + kt * 8 + gid;
                    mma_bf16(S_T[kt], a0, a1, a2, a3,
                             pack_bf2(k_s[(kk + 2 * tig) * SQ + kc], k_s[(kk + 2 * tig + 1) * SQ + kc]),
                             pack_bf2(k_s[(kk + 2 * tig + 8) * SQ + kc], k_s[(kk + 2 * tig + 9) * SQ + kc]));
                }
            }
            __syncthreads();
        }
    }
}

template <typename AB_T>
void launch_gdn_varlen(const __nv_bfloat16 * qkv, const AB_T * a0, const AB_T * b0, int abs_,
                       const float * neg_a, const float * dt_bias, const int * cu_seqlens,
                       const int * short_ids, int nshort, const int * long_ids, int nlong,
                       __nv_bfloat16 * y, int kheads, int vheads, int dv, bool tiled, cudaStream_t s) {
    if (nshort > 0) {
        const dim3 grid(unsigned(nshort * vheads), unsigned(dv / 32));
        k_gdn_seq_varlen<AB_T><<<grid, 128, 0, s>>>(
            qkv, a0, b0, abs_, neg_a, dt_bias, cu_seqlens, short_ids, y, kheads, vheads, dv, tiled);
    }
    if (nlong > 0) {
        const dim3 grid(unsigned(nlong * vheads), unsigned(dv / gdn_chunk::DV_TILE));
        k_gdn_chunked_varlen_bf16<AB_T><<<grid, gdn_chunk::NW * 32, gdn_chunk::smem_bytes(), s>>>(
            qkv, a0, b0, abs_, neg_a, dt_bias, cu_seqlens, long_ids, y, kheads, vheads, dv, tiled);
    }
}

// Blackwell MXFP8 (VEC32_UE8M0) 128x4 swizzled scale factor layout and warp-per-32-block quantizer.
__device__ __host__ __forceinline__ size_t mxfp8_swiz_idx(int r, int kb, int k_blocks) {
    const int k_tiles = (k_blocks + 3) >> 2;
    return (size_t(r >> 7) * size_t(k_tiles) + size_t(kb >> 2)) * 512 +
           size_t(r & 31) * 16 + size_t((r & 127) >> 5) * 4 + size_t(kb & 3);
}
inline size_t mxfp8_scale_bytes(int rows, int cols) {
    const int r_tiles = (rows + 127) >> 7;
    const int k_tiles = ((cols >> 5) + 3) >> 2;
    return size_t(r_tiles) * size_t(k_tiles) * 512;
}
__global__ void __launch_bounds__(256) k_bf16_to_mxfp8_swiz(const __nv_bfloat16 * in, int rows, int cols,
                                                            uint8_t * out, uint8_t * scale_swiz) {
    const int k_blocks = cols >> 5;
    const size_t total_blocks = size_t(rows) * size_t(k_blocks);
    const size_t blk = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int r = int(blk / size_t(k_blocks));
    const int kb = int(blk % size_t(k_blocks));
    const size_t off = size_t(r) * size_t(cols) + size_t(kb << 5) + size_t(lane);
    const float v = __bfloat162float(__ldg(in + off));
    float mx = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
    int exp = 127;
    float inv = 1.f;
    if (mx > 0.f) {
        const uint32_t u = __float_as_uint(mx * (1.f / 448.f));
        exp = int((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
        exp = max(1, min(254, exp));
        inv = __uint_as_float(uint32_t(254 - exp) << 23);
    }
    out[off] = __nv_fp8_e4m3(v * inv).__x;
    if (lane == 0) scale_swiz[mxfp8_swiz_idx(r, kb, k_blocks)] = uint8_t(exp);
}

// BF16 [rows][cols] -> FP8 E4M3 [rows][cols] + per-row scale (max_c |x| / 448), for --exact off --prefill-fp8 on.
constexpr float kFp8Max = 448.f;
__global__ void __launch_bounds__(256) k_bf16_to_fp8_rows(const __nv_bfloat16 * in, int cols, uint8_t * out, float * scale) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const __nv_bfloat16 * row = in + size_t(r) * cols;
    float mx = 0.f;
    if ((cols & 7) == 0) {
        const int n8 = cols >> 3;
        for (int g = threadIdx.x; g < n8; g += 256) {
            const uint4 a = reinterpret_cast<const uint4 *>(row)[g];
            const __nv_bfloat162 * b = reinterpret_cast<const __nv_bfloat162 *>(&a);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b[i]);
                mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += 256) mx = fmaxf(mx, fabsf(__bfloat162float(row[c])));
    }
    mx = block_max(mx, sh);
    const float sc = mx > 0.f ? mx / kFp8Max : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) scale[r] = sc;
    uint8_t * o = out + size_t(r) * cols;
    if ((cols & 7) == 0) {
        const int n8 = cols >> 3;
        for (int g = threadIdx.x; g < n8; g += 256) {
            const uint4 a = reinterpret_cast<const uint4 *>(row)[g];
            const __nv_bfloat162 * b = reinterpret_cast<const __nv_bfloat162 *>(&a);
            uint8_t q[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b[i]);
                q[2 * i] = __nv_fp8_e4m3(f.x * inv).__x;
                q[2 * i + 1] = __nv_fp8_e4m3(f.y * inv).__x;
            }
            reinterpret_cast<uint2 *>(o)[g] = *reinterpret_cast<const uint2 *>(q);
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += 256) o[c] = __nv_fp8_e4m3(__bfloat162float(row[c]) * inv).__x;
    }
}

__global__ void k_fp8_h_to_bf16_scaled_vec(const __half * c, __nv_bfloat16 * out, int ntok, int ldo,
                                           const float * sw, const float * sx, float mul) {
    const int m = blockIdx.y;
    if (m >= ntok) return;
    const float sm = sx[m] * mul;
    if ((ldo & 7) == 0) {
        const int g = blockIdx.x * blockDim.x + threadIdx.x;
        if (g >= (ldo >> 3)) return;
        const uint4 ac = reinterpret_cast<const uint4 *>(c + size_t(m) * ldo)[g];
        const __half2 * hc = reinterpret_cast<const __half2 *>(&ac);
        const float4 w0 = reinterpret_cast<const float4 *>(sw)[2 * g];
        const float4 w1 = reinterpret_cast<const float4 *>(sw)[2 * g + 1];
        const float2 f0 = __half22float2(hc[0]), f1 = __half22float2(hc[1]);
        const float2 f2 = __half22float2(hc[2]), f3 = __half22float2(hc[3]);
        __nv_bfloat162 out2[4];
        out2[0] = __floats2bfloat162_rn(f0.x * w0.x * sm, f0.y * w0.y * sm);
        out2[1] = __floats2bfloat162_rn(f1.x * w0.z * sm, f1.y * w0.w * sm);
        out2[2] = __floats2bfloat162_rn(f2.x * w1.x * sm, f2.y * w1.y * sm);
        out2[3] = __floats2bfloat162_rn(f3.x * w1.z * sm, f3.y * w1.w * sm);
        reinterpret_cast<uint4 *>(out + size_t(m) * ldo)[g] = *reinterpret_cast<const uint4 *>(out2);
    } else {
        const int n = blockIdx.x * blockDim.x + threadIdx.x;
        if (n >= ldo) return;
        const size_t i = size_t(m) * ldo + n;
        out[i] = __float2bfloat16_rn(__half2float(c[i]) * sw[n] * sm);
    }
}

