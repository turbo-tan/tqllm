// Gated delta rule for long prefills on the tensor cores, 16 tokens a step (dim 128). Within a chunk, with g_t the running
// decay and S0 the state before it: e = T (b V - b g (K S0^T)), o = g (Q S0^T) + M e, S = g_C S0 + sum_j (g_C / g_j) e_j k_j^T.
// T and M depend on q, k and the gates only, so gdn_tc16_coef_k makes CE = (g_C / g_t) T and CO = M T for every chunk in
// parallel; gdn_tc16_scan_k walks the chunks with two small GEMMs each. The state stays FP32 (accumulators); its FP16 copy
// only feeds the product with K and Q, so rounding does not add up over the prompt. State and update rows are scaled to the
// FP16 range row by row.
#pragma once
namespace gdntc {
constexpr int C = 16, S = 128, VS = 32;
// FP16 image scale of a row whose largest magnitude is m: the largest value lands on 32768, so no finite row overflows
__device__ __forceinline__ float row_scale(float m) { return fmaxf(m, 1e-30f) * (1.f / 32768.f); }
struct Coef { float ce[C][C], co[C][C], b[C], bg[C], g[C], gc, pad[3]; };
static_assert(sizeof(Coef) % 16 == 0, "copied in 16-byte pieces");
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}
__device__ __forceinline__ uint32_t pack(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}
}  // namespace gdntc
// per (key head, chunk): K and Q rows as FP16, [2C][S] (K first), and K transposed [S][C]
__global__ void __launch_bounds__(128) gdn_tc16_pack_k(const float * __restrict__ qk, __half * __restrict__ kq, __half * __restrict__ kt, int kh, int n) {
    using namespace gdntc;
    __shared__ __align__(16) __half T[S][C];
    const int h = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, d4 = tid & 31, t4 = (tid >> 5) * 4;
    uint2 * o = reinterpret_cast<uint2 *>(kq + (int64_t(h) * gridDim.y + c) * 2 * C * S);
    float4 k[4], q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t tt = int64_t(c) * C + t4 + i; const float4 * r = reinterpret_cast<const float4 *>(qk) + tt * 2 * kh * 32 + h * 32 + d4;
        k[i] = tt < n ? r[kh * 32] : make_float4(0.f, 0.f, 0.f, 0.f); q[i] = tt < n ? r[0] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[(t4 + i) * 32 + d4] = make_uint2(pack(k[i].x, k[i].y), pack(k[i].z, k[i].w));
        o[(C + t4 + i) * 32 + d4] = make_uint2(pack(q[i].x, q[i].y), pack(q[i].z, q[i].w));
    }
    auto tr = [&](int d, float a, float b2, float c2, float e) { *reinterpret_cast<uint2 *>(&T[d][t4]) = make_uint2(pack(a, b2), pack(c2, e)); };
    tr(d4 * 4, k[0].x, k[1].x, k[2].x, k[3].x); tr(d4 * 4 + 1, k[0].y, k[1].y, k[2].y, k[3].y);
    tr(d4 * 4 + 2, k[0].z, k[1].z, k[2].z, k[3].z); tr(d4 * 4 + 3, k[0].w, k[1].w, k[2].w, k[3].w);
    __syncthreads();
    uint4 * ot = reinterpret_cast<uint4 *>(kt + (int64_t(h) * gridDim.y + c) * S * C);
#pragma unroll
    for (int i = 0; i < 2; ++i) ot[tid + i * 128] = reinterpret_cast<const uint4 *>(&T[0][0])[tid + i * 128];
}
// block = (key head, chunk): the two Gram matrices once, then one set of coefficients per value head of the key head
__global__ void __launch_bounds__(128) gdn_tc16_coef_k(const __half * __restrict__ kq, const float * __restrict__ gates, gdntc::Coef * __restrict__ out,
                                                       int kh, int vh, int n, bool grouped) {
    using namespace gdntc;
    __shared__ __align__(16) __half R[2 * C][S];
    __shared__ float G[2 * C][C], T[C][C], P[C][C], lg[C], bt[C];  // P[t][j] = g_t / g_j <= 1: 1 / g_j alone overflows where a token clears the state
    const int key = blockIdx.x, chunk = blockIdx.y, t0 = chunk * C, cn = min(C, n - t0), tid = threadIdx.x;
    const float4 * src = reinterpret_cast<const float4 *>(kq + (int64_t(key) * gridDim.y + chunk) * 2 * C * S);
    float4 r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r4[i] = src[tid + i * 128];
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<float4 *>(&R[0][0])[tid + i * 128] = r4[i];
    __syncthreads();
    {   const int lane = tid & 31, w = tid >> 5, g = lane >> 2, tg = (lane & 3) * 2, r0 = (w >> 1) * C, c0 = (w & 1) * 8; float d[4] = {};
#pragma unroll
        for (int k = 0; k < S; k += 16) {
            const uint32_t a[4] = {*reinterpret_cast<const uint32_t *>(&R[r0 + g][k + tg]), *reinterpret_cast<const uint32_t *>(&R[r0 + g + 8][k + tg]),
                                   *reinterpret_cast<const uint32_t *>(&R[r0 + g][k + 8 + tg]), *reinterpret_cast<const uint32_t *>(&R[r0 + g + 8][k + 8 + tg])};
            mma(d, a, *reinterpret_cast<const uint32_t *>(&R[c0 + g][k + tg]), *reinterpret_cast<const uint32_t *>(&R[c0 + g][k + 8 + tg]));
        }
        G[r0 + g][c0 + tg] = d[0]; G[r0 + g][c0 + tg + 1] = d[1]; G[r0 + g + 8][c0 + tg] = d[2]; G[r0 + g + 8][c0 + tg + 1] = d[3]; }
    for (int x = 0; x < vh / kh; ++x) {
        const int head = grouped ? key * (vh / kh) + x : key + x * kh;
        __syncthreads();
        if (tid < 32) {
            const bool in = tid < cn; float l = 0.f, bb = 0.f;
            if (in) { const float2 v = reinterpret_cast<const float2 *>(gates)[(int64_t(t0) + tid) * vh + head]; l = logf(fmaxf(v.x, 1e-30f)); bb = v.y; }
            for (int o = 1; o < 32; o <<= 1) { const float y = __shfl_up_sync(0xffffffffu, l, o); if (tid >= o) l += y; }
            if (tid < C) { lg[tid] = l; bt[tid] = bb; }
        }
        __syncthreads();
#pragma unroll
        for (int i = tid; i < C * C; i += 128) P[i / C][i % C] = i % C <= i / C ? expf(lg[i / C] - lg[i % C]) : 0.f;
        __syncthreads();
        if (tid < C) {  // column tid of (I + A)^-1, A_tj = b_t (g_t / g_j) k_t.k_j
            float col[C];
#pragma unroll
            for (int t = 0; t < C; ++t) {
                float acc = 0.f;
#pragma unroll
                for (int j = 0; j < t; ++j) acc = fmaf(G[t][j] * P[t][j], col[j], acc);
                const float v = t < tid ? 0.f : (t == tid ? 1.f : -bt[t] * acc);
                T[t][tid] = v; col[t] = v;
            }
        }
        __syncthreads();
        Coef & o = out[int64_t(head) * gridDim.y + chunk];
        for (int i = tid; i < C * C; i += 128) {
            const int t = i / C, j = i % C; float m = 0.f, ce = 0.f;
            if (t < cn) { for (int y = j; y <= t; ++y) m += G[C + t][y] * P[t][y] * T[y][j]; ce = P[cn - 1][t] * T[t][j]; }
            o.ce[t][j] = ce; o.co[t][j] = m;
        }
        if (tid < C) { const float g = expf(lg[tid]); o.g[tid] = g; o.b[tid] = bt[tid]; o.bg[tid] = bt[tid] * g; }
        if (tid == 0) o.gc = expf(lg[cn - 1]);
    }
}
// block = one value head x VS value columns; warp w holds the state tile rows (w & 1) * 16.. and key columns (w >> 1) * 64..
__global__ void __launch_bounds__(128) gdn_tc16_scan_k(const float * __restrict__ qkv, const __half * __restrict__ kq, const __half * __restrict__ kt,
                                                       const gdntc::Coef * __restrict__ cf, const float * __restrict__ state, float * __restrict__ next,
                                                       float * __restrict__ out, int kh, int vh, int n, int chunks, bool state_f16, bool grouped) {
    using namespace gdntc;
    __shared__ __align__(16) __half KQ[2][2 * C][S], KT[2][S][C], SH[VS][S + 8], ES[VS][C];
    __shared__ __align__(16) float V[2][C][VS], PQ[VS][2 * C];
    __shared__ __align__(16) Coef cs[2];
    __shared__ float smax[2][VS], emax[4][VS];  // largest state / update magnitude of a row, by the warps that hold parts of it
    const int head = blockIdx.x, v0 = blockIdx.y * VS, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tg = (lane & 3) * 2;
    const int key = gdn_key_head(head, kh, vh, grouped), vr = (w & 1) * 16 + g, kb = (w >> 1) * 64;
    const int64_t channels = int64_t(2 * kh + vh) * S;
    float st[8][4], ss[2];  // ss: the FP16 scales of state rows vr and vr + 8
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            st[i][e] = gdn_ld(state, (int64_t(head) * S + v0 + vr + (e >> 1) * 8) * S + kb + i * 8 + tg + (e & 1), state_f16);
    auto put_state = [&] {
        float m[2] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) { m[0] = fmaxf(m[0], fmaxf(fabsf(st[i][0]), fabsf(st[i][1]))); m[1] = fmaxf(m[1], fmaxf(fabsf(st[i][2]), fabsf(st[i][3]))); }
#pragma unroll
        for (int k = 0; k < 2; ++k) {  // the 4 lanes of a row
            m[k] = fmaxf(m[k], __shfl_xor_sync(0xffffffffu, m[k], 1)); m[k] = fmaxf(m[k], __shfl_xor_sync(0xffffffffu, m[k], 2));
            if (!(lane & 3)) smax[w >> 1][vr + k * 8] = m[k];
        }
        __syncthreads();  // also: every thread is done reading this chunk's buffers before the next pass stages into them
        float inv[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) { ss[k] = row_scale(fmaxf(smax[0][vr + k * 8], smax[1][vr + k * 8])); inv[k] = 1.f / ss[k]; }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            *reinterpret_cast<uint32_t *>(&SH[vr][kb + i * 8 + tg]) = pack(st[i][0] * inv[0], st[i][1] * inv[0]);
            *reinterpret_cast<uint32_t *>(&SH[vr + 8][kb + i * 8 + tg]) = pack(st[i][2] * inv[1], st[i][3] * inv[1]);
        }
    };
    auto stage = [&](int c) {
        const int b = c & 1; const char * s; char * d;
        s = reinterpret_cast<const char *>(kq + (int64_t(key) * chunks + c) * 2 * C * S); d = reinterpret_cast<char *>(&KQ[b][0][0]);
#pragma unroll
        for (int i = 0; i < 4; ++i) tqllm_dev::cp_async_cg16(d + (tid + i * 128) * 16, s + (tid + i * 128) * 16);
        s = reinterpret_cast<const char *>(kt + (int64_t(key) * chunks + c) * S * C); d = reinterpret_cast<char *>(&KT[b][0][0]);
#pragma unroll
        for (int i = 0; i < 2; ++i) tqllm_dev::cp_async_cg16(d + (tid + i * 128) * 16, s + (tid + i * 128) * 16);
        s = reinterpret_cast<const char *>(cf + int64_t(head) * chunks + c); d = reinterpret_cast<char *>(&cs[b]);
        for (int i = tid; i < int(sizeof(Coef) / 16); i += 128) tqllm_dev::cp_async_cg16(d + i * 16, s + i * 16);
        const int t = tid >> 3, v4 = (tid & 7) * 4;
        if (c * C + t >= n) *reinterpret_cast<float4 *>(&V[b][t][v4]) = make_float4(0.f, 0.f, 0.f, 0.f);
        else tqllm_dev::cp_async_cg16(&V[b][t][v4], qkv + (int64_t(c) * C + t) * channels + int64_t(2 * kh + head) * S + v0 + v4);
    };
    stage(0); tqllm_dev::cp_async_commit();
    put_state();
    for (int c = 0; c < chunks; ++c) {
        if (c + 1 < chunks) stage(c + 1);
        tqllm_dev::cp_async_commit(); tqllm_dev::cp_async_wait<1>();
        __syncthreads();
        const int b = c & 1, cn = min(C, n - c * C); const Coef & q = cs[b];
        {   float d[2][4] = {};
#pragma unroll
            for (int k = 0; k < S; k += 16) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t *>(&SH[vr][k + tg]); a[1] = *reinterpret_cast<const uint32_t *>(&SH[vr + 8][k + tg]);
                a[2] = *reinterpret_cast<const uint32_t *>(&SH[vr][k + 8 + tg]); a[3] = *reinterpret_cast<const uint32_t *>(&SH[vr + 8][k + 8 + tg]);
#pragma unroll
                for (int i = 0; i < 2; ++i) { const __half * r = &KQ[b][(w >> 1) * 16 + i * 8 + g][k + tg];
                    mma(d[i], a, *reinterpret_cast<const uint32_t *>(r), *reinterpret_cast<const uint32_t *>(r + 8)); }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) { const int x = (w >> 1) * 16 + i * 8 + tg;
                *reinterpret_cast<float2 *>(&PQ[vr][x]) = make_float2(d[i][0] * ss[0], d[i][1] * ss[0]); *reinterpret_cast<float2 *>(&PQ[vr + 8][x]) = make_float2(d[i][2] * ss[1], d[i][3] * ss[1]); } }
        __syncthreads();
        {   const int v = tid & 31, tq = (tid >> 5) * 4; float e[4] = {}, o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = q.g[tq + i] * PQ[v][C + tq + i];
#pragma unroll
            for (int j = 0; j < C; ++j) {  // rows past the end: zero coefficients
                const float r = q.b[j] * V[b][j][v] - q.bg[j] * PQ[v][j];
#pragma unroll
                for (int i = 0; i < 4; ++i) { e[i] = fmaf(q.ce[tq + i][j], r, e[i]); o[i] = fmaf(q.co[tq + i][j], r, o[i]); }
            }
            emax[tid >> 5][v] = fmaxf(fmaxf(fabsf(e[0]), fabsf(e[1])), fmaxf(fabsf(e[2]), fabsf(e[3])));
            __syncthreads();
            const float inv = 1.f / row_scale(fmaxf(fmaxf(emax[0][v], emax[1][v]), fmaxf(emax[2][v], emax[3][v])));
            *reinterpret_cast<uint32_t *>(&ES[v][tq]) = pack(e[0] * inv, e[1] * inv); *reinterpret_cast<uint32_t *>(&ES[v][tq + 2]) = pack(e[2] * inv, e[3] * inv);
#pragma unroll
            for (int i = 0; i < 4; ++i) if (tq + i < cn) out[((int64_t(c) * C + tq + i) * vh + head) * S + v0 + v] = o[i]; }
        __syncthreads();
        {   uint32_t a[4]; const float gc = q.gc; float es[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) { const int r = vr + k * 8; es[k] = row_scale(fmaxf(fmaxf(emax[0][r], emax[1][r]), fmaxf(emax[2][r], emax[3][r]))); }
            a[0] = *reinterpret_cast<const uint32_t *>(&ES[vr][tg]); a[1] = *reinterpret_cast<const uint32_t *>(&ES[vr + 8][tg]);
            a[2] = *reinterpret_cast<const uint32_t *>(&ES[vr][8 + tg]); a[3] = *reinterpret_cast<const uint32_t *>(&ES[vr + 8][8 + tg]);
#pragma unroll
            for (int i = 0; i < 8; ++i) { const __half * r = &KT[b][kb + i * 8 + g][tg]; float d[4] = {};
                mma(d, a, *reinterpret_cast<const uint32_t *>(r), *reinterpret_cast<const uint32_t *>(r + 8));
#pragma unroll
                for (int x = 0; x < 4; ++x) st[i][x] = fmaf(d[x], es[x >> 1], st[i][x] * gc); } }
        put_state();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            gdn_st(next, (int64_t(head) * S + v0 + vr + (e >> 1) * 8) * S + kb + i * 8 + tg + (e & 1), st[i][e], state_f16);
}
