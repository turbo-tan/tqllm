#include "nemochonk_kernels.cuh"
#include "common_kernels.cuh"

#include <array>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace tqllm::nemochonk_cuda {
namespace {

using tqllm_cuda::common::block_sum;

void check_launch(const char * what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float clamped_relu_sqr_dev(float x, float clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float c = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(x / clamp_scale)) : x;
    return c * c;
}

__global__ void hc_init_streams_k(const float * __restrict__ emb, float * __restrict__ streams,
                                  int hc_mult, int hidden, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hidden;
    if (idx >= total) return;
    const int t = idx / hidden;
    const int d = idx - t * hidden;
    const float v = emb[idx];
    float * dst = streams + size_t(t) * size_t(hc_mult) * size_t(hidden) + d;
    for (int s = 0; s < hc_mult; ++s) {
        dst[size_t(s) * size_t(hidden)] = v;
    }
}

__global__ void hc_read_rmsnorm_k(const float * __restrict__ streams, const float * __restrict__ w_read,
                                  const float * __restrict__ norm_w, float * __restrict__ out_f32,
                                  __half * __restrict__ out_h, float * __restrict__ raw_out,
                                  int hidden, float eps) {
    const int t = blockIdx.x;
    const float * st = streams + size_t(t) * 3u * size_t(hidden);
    float * yt = out_f32 ? (out_f32 + size_t(t) * size_t(hidden)) : nullptr;
    __half * yh = out_h ? (out_h + size_t(t) * size_t(hidden)) : nullptr;
    float * rt = raw_out ? (raw_out + size_t(t) * size_t(hidden)) : nullptr;

    const float wr0 = w_read[0], wr1 = w_read[1], wr2 = w_read[2];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float acc = wr0 * st[d] + wr1 * st[hidden + d] + wr2 * st[2 * hidden + d];
        if (rt) rt[d] = acc;
        if (yt) yt[d] = acc;
        ss += acc * acc;
    }
    if (!norm_w || (!yt && !yh)) return;
    __shared__ float smem[32];
    const float total_ss = block_sum(ss, smem);
    const float inv = rsqrtf(total_ss / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float raw = yt ? yt[d] : (rt ? rt[d] : (wr0 * st[d] + wr1 * st[hidden + d] + wr2 * st[2 * hidden + d]));
        const float v = raw * inv * norm_w[d];
        if (yt) yt[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

__global__ void __launch_bounds__(256) hc_read_raw_vec4_k(
        const float * __restrict__ streams, const float * __restrict__ w_read,
        float * __restrict__ out_f32, float * __restrict__ raw_out,
        int hidden4, int n) {
    const int t = int(blockIdx.y);
    const int d4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (t >= n || d4 >= hidden4) return;
    const float wr0 = w_read[0], wr1 = w_read[1], wr2 = w_read[2];
    const float4 * st4 = reinterpret_cast<const float4 *>(streams + size_t(t) * 3u * size_t(hidden4) * 4u);
    const float4 a = st4[d4];
    const float4 b = st4[hidden4 + d4];
    const float4 c = st4[2 * hidden4 + d4];
    const float4 acc = make_float4(
        wr0 * a.x + wr1 * b.x + wr2 * c.x,
        wr0 * a.y + wr1 * b.y + wr2 * c.y,
        wr0 * a.z + wr1 * b.z + wr2 * c.z,
        wr0 * a.w + wr1 * b.w + wr2 * c.w);
    if (raw_out) reinterpret_cast<float4 *>(raw_out + size_t(t) * size_t(hidden4) * 4u)[d4] = acc;
    if (out_f32) reinterpret_cast<float4 *>(out_f32 + size_t(t) * size_t(hidden4) * 4u)[d4] = acc;
}

template <int MAX_V4, int THREADS>
__global__ void __launch_bounds__(THREADS) hc_read_rmsnorm_vec4_k(
        const float * __restrict__ streams, const float * __restrict__ w_read,
        const float * __restrict__ norm_w, float * __restrict__ out_f32,
        __half * __restrict__ out_h, float * __restrict__ raw_out,
        int hidden4, float eps) {
    const int t = int(blockIdx.x);
    const float4 * st4 = reinterpret_cast<const float4 *>(streams + size_t(t) * 3u * size_t(hidden4) * 4u);
    float4 * yt4 = out_f32 ? reinterpret_cast<float4 *>(out_f32 + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    uint2 * yh2 = out_h ? reinterpret_cast<uint2 *>(out_h + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    float4 * rt4 = raw_out ? reinterpret_cast<float4 *>(raw_out + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    const float4 * nw4 = norm_w ? reinterpret_cast<const float4 *>(norm_w) : nullptr;

    const float wr0 = w_read[0], wr1 = w_read[1], wr2 = w_read[2];
    float4 reg[MAX_V4];
    float ss = 0.0f;
    int cnt = 0;
    for (int d4 = int(threadIdx.x); d4 < hidden4; d4 += THREADS) {
        const float4 a = st4[d4];
        const float4 b = st4[hidden4 + d4];
        const float4 c = st4[2 * hidden4 + d4];
        const float4 acc = make_float4(
            wr0 * a.x + wr1 * b.x + wr2 * c.x,
            wr0 * a.y + wr1 * b.y + wr2 * c.y,
            wr0 * a.z + wr1 * b.z + wr2 * c.z,
            wr0 * a.w + wr1 * b.w + wr2 * c.w);
        if (rt4) rt4[d4] = acc;
        if (cnt < MAX_V4) reg[cnt++] = acc;
        ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    }
    if (!nw4 || (!yt4 && !yh2)) return;
    __shared__ float smem[32];
    const float total_ss = block_sum(ss, smem);
    const float inv = rsqrtf(total_ss / float(hidden4 * 4) + eps);
    int r_i = 0;
    for (int d4 = int(threadIdx.x); d4 < hidden4; d4 += THREADS) {
        const float4 raw = reg[r_i++];
        const float4 nw = nw4[d4];
        const float4 v = make_float4(raw.x * inv * nw.x, raw.y * inv * nw.y,
                                     raw.z * inv * nw.z, raw.w * inv * nw.w);
        if (yt4) yt4[d4] = v;
        if (yh2) {
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            yh2[d4] = u;
        }
    }
}

template <int MAX_V4, int THREADS>
__global__ void __launch_bounds__(THREADS) hc_read_rmsnorm_dual_vec4_k(
        const float * __restrict__ streams,
        const float * __restrict__ w_read_a, const float * __restrict__ norm_w_a,
        float * __restrict__ out_f32_a, __half * __restrict__ out_h_a,
        const float * __restrict__ w_read_b, const float * __restrict__ norm_w_b,
        float * __restrict__ out_f32_b, __half * __restrict__ out_h_b,
        int hidden4, float eps) {
    const int t = int(blockIdx.x);
    const float4 * st4 = reinterpret_cast<const float4 *>(streams + size_t(t) * 3u * size_t(hidden4) * 4u);
    float4 * ya4 = out_f32_a ? reinterpret_cast<float4 *>(out_f32_a + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    uint2 * yha2 = out_h_a ? reinterpret_cast<uint2 *>(out_h_a + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    float4 * yb4 = out_f32_b ? reinterpret_cast<float4 *>(out_f32_b + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    uint2 * yhb2 = out_h_b ? reinterpret_cast<uint2 *>(out_h_b + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    const float4 * nwa4 = reinterpret_cast<const float4 *>(norm_w_a);
    const float4 * nwb4 = reinterpret_cast<const float4 *>(norm_w_b);

    const float wa0 = w_read_a[0], wa1 = w_read_a[1], wa2 = w_read_a[2];
    const float wb0 = w_read_b[0], wb1 = w_read_b[1], wb2 = w_read_b[2];
    float4 reg_a[MAX_V4], reg_b[MAX_V4];
    float ssa = 0.0f, ssb = 0.0f;
    int cnt = 0;
    for (int d4 = int(threadIdx.x); d4 < hidden4; d4 += THREADS) {
        const float4 a = st4[d4];
        const float4 b = st4[hidden4 + d4];
        const float4 c = st4[2 * hidden4 + d4];
        const float4 acc_a = make_float4(
            wa0 * a.x + wa1 * b.x + wa2 * c.x, wa0 * a.y + wa1 * b.y + wa2 * c.y,
            wa0 * a.z + wa1 * b.z + wa2 * c.z, wa0 * a.w + wa1 * b.w + wa2 * c.w);
        const float4 acc_b = make_float4(
            wb0 * a.x + wb1 * b.x + wb2 * c.x, wb0 * a.y + wb1 * b.y + wb2 * c.y,
            wb0 * a.z + wb1 * b.z + wb2 * c.z, wb0 * a.w + wb1 * b.w + wb2 * c.w);
        if (cnt < MAX_V4) {
            reg_a[cnt] = acc_a;
            reg_b[cnt] = acc_b;
            ++cnt;
        }
        ssa += acc_a.x * acc_a.x + acc_a.y * acc_a.y + acc_a.z * acc_a.z + acc_a.w * acc_a.w;
        ssb += acc_b.x * acc_b.x + acc_b.y * acc_b.y + acc_b.z * acc_b.z + acc_b.w * acc_b.w;
    }
    const float wa_sum = tqllm_cuda::common::warp_sum(ssa);
    const float wb_sum = tqllm_cuda::common::warp_sum(ssb);
    __shared__ float smem_a[32], smem_b[32];
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5, nw = int(THREADS) >> 5;
    if (lane == 0) {
        smem_a[warp] = wa_sum;
        smem_b[warp] = wb_sum;
    }
    __syncthreads();
    const float tot_a = tqllm_cuda::common::warp_sum(lane < nw ? smem_a[lane] : 0.0f);
    const float tot_b = tqllm_cuda::common::warp_sum(lane < nw ? smem_b[lane] : 0.0f);
    const float inv_a = rsqrtf(tot_a / float(hidden4 * 4) + eps);
    const float inv_b = rsqrtf(tot_b / float(hidden4 * 4) + eps);

    int r_i = 0;
    for (int d4 = int(threadIdx.x); d4 < hidden4; d4 += THREADS) {
        const float4 ra = reg_a[r_i], rb = reg_b[r_i];
        ++r_i;
        const float4 nwa = nwa4[d4], nwb = nwb4[d4];
        const float4 va = make_float4(ra.x * inv_a * nwa.x, ra.y * inv_a * nwa.y,
                                      ra.z * inv_a * nwa.z, ra.w * inv_a * nwa.w);
        const float4 vb = make_float4(rb.x * inv_b * nwb.x, rb.y * inv_b * nwb.y,
                                      rb.z * inv_b * nwb.z, rb.w * inv_b * nwb.w);
        if (ya4) ya4[d4] = va;
        if (yha2) {
            const __half2 h0 = __floats2half2_rn(va.x, va.y);
            const __half2 h1 = __floats2half2_rn(va.z, va.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            yha2[d4] = u;
        }
        if (yb4) yb4[d4] = vb;
        if (yhb2) {
            const __half2 h0 = __floats2half2_rn(vb.x, vb.y);
            const __half2 h1 = __floats2half2_rn(vb.z, vb.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            yhb2[d4] = u;
        }
    }
}

template <int MAX_V4, int THREADS>
__global__ void __launch_bounds__(THREADS) hc_write_and_read_rmsnorm_vec4_k(
        float * __restrict__ streams, const float * __restrict__ update,
        const float * __restrict__ mix, const float * __restrict__ w_write,
        const float * __restrict__ w_read, const float * __restrict__ norm_w,
        float * __restrict__ out_f32, __half * __restrict__ out_h,
        int hidden4, float eps) {
    __shared__ float s_m[9], s_w[3], s_r[3];
    if (threadIdx.x < 9) s_m[threadIdx.x] = mix[threadIdx.x];
    if (threadIdx.x < 3) {
        s_w[threadIdx.x] = w_write[threadIdx.x];
        s_r[threadIdx.x] = w_read[threadIdx.x];
    }
    __syncthreads();

    const int t = int(blockIdx.x);
    float4 * __restrict__ st4 = reinterpret_cast<float4 *>(streams + size_t(t) * 3u * size_t(hidden4) * 4u);
    const float4 * __restrict__ u4 = reinterpret_cast<const float4 *>(update + size_t(t) * size_t(hidden4) * 4u);
    float4 * yt4 = out_f32 ? reinterpret_cast<float4 *>(out_f32 + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    uint2 * yh2 = out_h ? reinterpret_cast<uint2 *>(out_h + size_t(t) * size_t(hidden4) * 4u) : nullptr;
    const float4 * nw4 = reinterpret_cast<const float4 *>(norm_w);

    float4 reg[MAX_V4];
    float ss = 0.0f;
    int cnt = 0;
    for (int d4 = int(threadIdx.x); d4 < hidden4; d4 += THREADS) {
        const float4 a = st4[d4];
        const float4 b = st4[hidden4 + d4];
        const float4 c = st4[2 * hidden4 + d4];
        const float4 u = __ldg(u4 + d4);

        const float4 s0p = make_float4(
            s_m[0] * a.x + s_m[1] * b.x + s_m[2] * c.x + s_w[0] * u.x,
            s_m[0] * a.y + s_m[1] * b.y + s_m[2] * c.y + s_w[0] * u.y,
            s_m[0] * a.z + s_m[1] * b.z + s_m[2] * c.z + s_w[0] * u.z,
            s_m[0] * a.w + s_m[1] * b.w + s_m[2] * c.w + s_w[0] * u.w);
        const float4 s1p = make_float4(
            s_m[3] * a.x + s_m[4] * b.x + s_m[5] * c.x + s_w[1] * u.x,
            s_m[3] * a.y + s_m[4] * b.y + s_m[5] * c.y + s_w[1] * u.y,
            s_m[3] * a.z + s_m[4] * b.z + s_m[5] * c.z + s_w[1] * u.z,
            s_m[3] * a.w + s_m[4] * b.w + s_m[5] * c.w + s_w[1] * u.w);
        const float4 s2p = make_float4(
            s_m[6] * a.x + s_m[7] * b.x + s_m[8] * c.x + s_w[2] * u.x,
            s_m[6] * a.y + s_m[7] * b.y + s_m[8] * c.y + s_w[2] * u.y,
            s_m[6] * a.z + s_m[7] * b.z + s_m[8] * c.z + s_w[2] * u.z,
            s_m[6] * a.w + s_m[7] * b.w + s_m[8] * c.w + s_w[2] * u.w);
        st4[d4] = s0p;
        st4[hidden4 + d4] = s1p;
        st4[2 * hidden4 + d4] = s2p;

        const float4 acc = make_float4(
            s_r[0] * s0p.x + s_r[1] * s1p.x + s_r[2] * s2p.x,
            s_r[0] * s0p.y + s_r[1] * s1p.y + s_r[2] * s2p.y,
            s_r[0] * s0p.z + s_r[1] * s1p.z + s_r[2] * s2p.z,
            s_r[0] * s0p.w + s_r[1] * s1p.w + s_r[2] * s2p.w);
        if (cnt < MAX_V4) reg[cnt++] = acc;
        ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    }
    __shared__ float smem[32];
    const float total_ss = block_sum(ss, smem);
    const float inv = rsqrtf(total_ss / float(hidden4 * 4) + eps);
    int r_i = 0;
    for (int d4 = int(threadIdx.x); d4 < hidden4; d4 += THREADS) {
        const float4 raw = reg[r_i++];
        const float4 nw = nw4[d4];
        const float4 v = make_float4(raw.x * inv * nw.x, raw.y * inv * nw.y,
                                     raw.z * inv * nw.z, raw.w * inv * nw.w);
        if (yt4) yt4[d4] = v;
        if (yh2) {
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            yh2[d4] = u;
        }
    }
}

__global__ void mtp_cat_norms_f32_k(const float * __restrict__ emb, const float * __restrict__ h,
                                    const float * __restrict__ enorm_w, const float * __restrict__ hnorm_w,
                                    float * __restrict__ out_f32, __half * __restrict__ out_h,
                                    int hidden, float eps, bool h_first) {
    const int t = blockIdx.x;
    const float * et = emb + size_t(t) * size_t(hidden);
    const float * ht = h + size_t(t) * size_t(hidden);
    float * yt = out_f32 + size_t(t) * 2u * size_t(hidden);
    __half * yh = out_h ? (out_h + size_t(t) * 2u * size_t(hidden)) : nullptr;

    float sse = 0.0f, ssh = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float ev = et[d], hv = ht[d];
        sse += ev * ev;
        ssh += hv * hv;
    }
    __shared__ float smem[32];
    const float inv_e = rsqrtf(block_sum(sse, smem) / float(hidden) + eps);
    const float inv_h = rsqrtf(block_sum(ssh, smem) / float(hidden) + eps);
    const int off_e = h_first ? hidden : 0;
    const int off_h = h_first ? 0 : hidden;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const float ve = et[d] * inv_e * enorm_w[d];
        const float vh = ht[d] * inv_h * hnorm_w[d];
        yt[off_e + d] = ve;
        yt[off_h + d] = vh;
        if (yh) {
            yh[off_e + d] = __float2half(ve);
            yh[off_h + d] = __float2half(vh);
        }
    }
}

__global__ void hc_write_inplace_k(float * __restrict__ streams, const float * __restrict__ update,
                                   const float * __restrict__ mix, const float * __restrict__ w_write,
                                   int hidden, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hidden;
    if (idx >= total) return;
    const int t = idx / hidden;
    const int d = idx - t * hidden;
    float * st = streams + size_t(t) * 3u * size_t(hidden) + d;
    const float u = update[idx];

    const float s0 = st[0];
    const float s1 = st[hidden];
    const float s2 = st[2 * hidden];
    st[0]          = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w_write[0] * u;
    st[hidden]     = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w_write[1] * u;
    st[2 * hidden] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w_write[2] * u;
}

__global__ void __launch_bounds__(256) hc_write_inplace_vec4_k(
        float * __restrict__ streams, const float * __restrict__ update,
        const float * __restrict__ mix, const float * __restrict__ w_write,
        int hidden4, int n) {
    __shared__ float s_m[9], s_w[3];
    if (threadIdx.x < 9) s_m[threadIdx.x] = mix[threadIdx.x];
    if (threadIdx.x < 3) s_w[threadIdx.x] = w_write[threadIdx.x];
    __syncthreads();

    const int t = int(blockIdx.y);
    const int d4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (t >= n || d4 >= hidden4) return;
    float4 * __restrict__ st4 = reinterpret_cast<float4 *>(streams + size_t(t) * 3u * size_t(hidden4) * 4u) + d4;
    const float4 u = __ldg(reinterpret_cast<const float4 *>(update) + size_t(t) * size_t(hidden4) + size_t(d4));
    const float4 a = st4[0];
    const float4 b = st4[hidden4];
    const float4 c = st4[2 * hidden4];

    st4[0] = make_float4(
        s_m[0] * a.x + s_m[1] * b.x + s_m[2] * c.x + s_w[0] * u.x,
        s_m[0] * a.y + s_m[1] * b.y + s_m[2] * c.y + s_w[0] * u.y,
        s_m[0] * a.z + s_m[1] * b.z + s_m[2] * c.z + s_w[0] * u.z,
        s_m[0] * a.w + s_m[1] * b.w + s_m[2] * c.w + s_w[0] * u.w);
    st4[hidden4] = make_float4(
        s_m[3] * a.x + s_m[4] * b.x + s_m[5] * c.x + s_w[1] * u.x,
        s_m[3] * a.y + s_m[4] * b.y + s_m[5] * c.y + s_w[1] * u.y,
        s_m[3] * a.z + s_m[4] * b.z + s_m[5] * c.z + s_w[1] * u.z,
        s_m[3] * a.w + s_m[4] * b.w + s_m[5] * c.w + s_w[1] * u.w);
    st4[2 * hidden4] = make_float4(
        s_m[6] * a.x + s_m[7] * b.x + s_m[8] * c.x + s_w[2] * u.x,
        s_m[6] * a.y + s_m[7] * b.y + s_m[8] * c.y + s_w[2] * u.y,
        s_m[6] * a.z + s_m[7] * b.z + s_m[8] * c.z + s_w[2] * u.z,
        s_m[6] * a.w + s_m[7] * b.w + s_m[8] * c.w + s_w[2] * u.w);
}

__global__ void __launch_bounds__(256) hc_write_inplace_add2_vec4_k(
        float * __restrict__ streams, const float * __restrict__ update_a,
        const float * __restrict__ update_b, const float * __restrict__ mix,
        const float * __restrict__ w_write, int hidden4, int n) {
    __shared__ float s_m[9], s_w[3];
    if (threadIdx.x < 9) s_m[threadIdx.x] = mix[threadIdx.x];
    if (threadIdx.x < 3) s_w[threadIdx.x] = w_write[threadIdx.x];
    __syncthreads();

    const int t = int(blockIdx.y);
    const int d4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (t >= n || d4 >= hidden4) return;
    float4 * __restrict__ st4 = reinterpret_cast<float4 *>(streams + size_t(t) * 3u * size_t(hidden4) * 4u) + d4;
    const size_t u_off = size_t(t) * size_t(hidden4) + size_t(d4);
    const float4 ua = __ldg(reinterpret_cast<const float4 *>(update_a) + u_off);
    const float4 ub = __ldg(reinterpret_cast<const float4 *>(update_b) + u_off);
    const float4 u = make_float4(ua.x + ub.x, ua.y + ub.y, ua.z + ub.z, ua.w + ub.w);
    const float4 a = st4[0];
    const float4 b = st4[hidden4];
    const float4 c = st4[2 * hidden4];

    st4[0] = make_float4(
        s_m[0] * a.x + s_m[1] * b.x + s_m[2] * c.x + s_w[0] * u.x,
        s_m[0] * a.y + s_m[1] * b.y + s_m[2] * c.y + s_w[0] * u.y,
        s_m[0] * a.z + s_m[1] * b.z + s_m[2] * c.z + s_w[0] * u.z,
        s_m[0] * a.w + s_m[1] * b.w + s_m[2] * c.w + s_w[0] * u.w);
    st4[hidden4] = make_float4(
        s_m[3] * a.x + s_m[4] * b.x + s_m[5] * c.x + s_w[1] * u.x,
        s_m[3] * a.y + s_m[4] * b.y + s_m[5] * c.y + s_w[1] * u.y,
        s_m[3] * a.z + s_m[4] * b.z + s_m[5] * c.z + s_w[1] * u.z,
        s_m[3] * a.w + s_m[4] * b.w + s_m[5] * c.w + s_w[1] * u.w);
    st4[2 * hidden4] = make_float4(
        s_m[6] * a.x + s_m[7] * b.x + s_m[8] * c.x + s_w[2] * u.x,
        s_m[6] * a.y + s_m[7] * b.y + s_m[8] * c.y + s_w[2] * u.y,
        s_m[6] * a.z + s_m[7] * b.z + s_m[8] * c.z + s_w[2] * u.z,
        s_m[6] * a.w + s_m[7] * b.w + s_m[8] * c.w + s_w[2] * u.w);
}

__global__ void hc_write_inplace_add2_k(float * __restrict__ streams, const float * __restrict__ update_a,
                                        const float * __restrict__ update_b, const float * __restrict__ mix,
                                        const float * __restrict__ w_write, int hidden, int n) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= n * hidden) return;
    const int t = idx / hidden;
    const int d = idx - t * hidden;
    float * st = streams + size_t(t) * 3u * size_t(hidden) + d;
    const float u = update_a[idx] + update_b[idx];
    const float s0 = st[0], s1 = st[hidden], s2 = st[2 * hidden];
    st[0]          = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w_write[0] * u;
    st[hidden]     = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w_write[1] * u;
    st[2 * hidden] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w_write[2] * u;
}

__global__ void layernorm_f32_k(const float * __restrict__ x, const float * __restrict__ w,
                                const float * __restrict__ b, float * __restrict__ out_f32,
                                __half * __restrict__ out_h, int dim, float eps) {
    const int t = blockIdx.x;
    const float * xt = x + size_t(t) * size_t(dim);
    float * yt = out_f32 + size_t(t) * size_t(dim);
    __half * yh = out_h ? (out_h + size_t(t) * size_t(dim)) : nullptr;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) sum += xt[d];
    __shared__ float smem[32];
    const float mean = block_sum(sum, smem) / float(dim);

    float var = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float diff = xt[d] - mean;
        var += diff * diff;
    }
    const float inv = rsqrtf(block_sum(var, smem) / float(dim) + eps);

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = (xt[d] - mean) * inv * w[d] + b[d];
        yt[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

__global__ void clamped_relu_sqr_f32_k(const float * in, float * out_f32,
                                       __half * __restrict__ out_h, int count, float clamp_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = clamped_relu_sqr_dev(in[i], clamp_scale);
    if (out_f32) out_f32[i] = v;
    if (out_h) out_h[i] = __float2half(v);
}

__global__ void clamped_relu_sqr_bf16_to_half_k(const __nv_bfloat16 * in, __half * out,
                                                int count, float clamp_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = clamped_relu_sqr_dev(__bfloat162float(in[i]), clamp_scale);
    out[i] = __float2half(v);
}

__global__ void clamped_relu_sqr_bf16_to_half_grouped_k(const __nv_bfloat16 * in, __half * out,
                                                        const int * __restrict__ counts,
                                                        const int * __restrict__ groups,
                                                        int group_cap, int width, float clamp_scale) {
    const int slot = int(blockIdx.z);
    const int cnt = counts[slot];
    if (int(blockIdx.y) >= cnt) return;
    const int d = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (d >= width) return;
    for (int m = int(blockIdx.y); m < cnt; m += int(gridDim.y)) {
        const int a = groups[size_t(slot) * size_t(group_cap) + size_t(m)];
        if (a < 0) continue;
        const size_t idx = size_t(a) * size_t(width) + size_t(d);
        const float v = clamped_relu_sqr_dev(__bfloat162float(in[idx]), clamp_scale);
        out[idx] = __float2half(v);
    }
}

__global__ void gather_rows_half_k(const __half * __restrict__ src, const int * __restrict__ src_idx,
                                   __half * __restrict__ dst, int count, int width) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int in_r = src_idx[r];
    if (in_r < 0) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    dst[size_t(r) * size_t(width) + size_t(d)] = src[size_t(in_r) * size_t(width) + size_t(d)];
}

__global__ void gather_rows_half_vec8_k(const uint4 * __restrict__ src, const int * __restrict__ src_idx,
                                        uint4 * __restrict__ dst, int count, int width8) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int in_r = src_idx[r];
    if (in_r < 0) return;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d8 >= width8) return;
    dst[size_t(r) * size_t(width8) + size_t(d8)] = src[size_t(in_r) * size_t(width8) + size_t(d8)];
}

__global__ void scatter_rows_bf16_k(const __nv_bfloat16 * __restrict__ src, const int * __restrict__ dst_idx,
                                    __nv_bfloat16 * __restrict__ dst, int count, int width) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int out_r = dst_idx[r];
    if (out_r < 0) return;
    dst[size_t(out_r) * size_t(width) + d] = src[size_t(r) * size_t(width) + d];
}

__global__ void gather_rows_h_k(const __half * __restrict__ src, const int * __restrict__ src_idx,
                                __half * __restrict__ dst, int count, int width) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int in_r = src_idx[r];
    dst[size_t(r) * size_t(width) + size_t(d)] = (in_r >= 0) ? src[size_t(in_r) * size_t(width) + size_t(d)] : __float2half(0.0f);
}

__global__ void weighted_scatter_add_bf16_f32_k(const __nv_bfloat16 * __restrict__ src,
                                                const int * __restrict__ asg_idx,
                                                const float * __restrict__ weights,
                                                float * __restrict__ dst, int count, int width, int top_k) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int a = asg_idx[r];
    if (a < 0) return;
    const int tok = a / top_k;
    const float w = weights[a];
    const float v = __bfloat162float(src[size_t(r) * size_t(width) + size_t(d)]);
    atomicAdd(&dst[size_t(tok) * size_t(width) + size_t(d)], w * v);
}

// Deterministic merge: rows sorted by assignment id (token-major), one thread per (token run, column) adds the run's
// rows in order, so the FP32 sum never depends on atomic arrival order.
__global__ void weighted_sorted_add_bf16_f32_k(const __nv_bfloat16 * __restrict__ src, const int * __restrict__ sorted_asg,
                                               const int * __restrict__ src_row, const float * __restrict__ weights,
                                               float * __restrict__ dst, int count, int width, int top_k) {
    const int i = blockIdx.y;
    if (i >= count) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int tok = sorted_asg[i] / top_k;
    if (i > 0 && sorted_asg[i - 1] / top_k == tok) return;  // not the first row of its token run
    float acc = dst[size_t(tok) * size_t(width) + size_t(d)];
    for (int j = i; j < count && sorted_asg[j] / top_k == tok; ++j) {
        const int a = sorted_asg[j];
        acc = __fadd_rn(acc, __fmul_rn(weights[a], __bfloat162float(src[size_t(src_row[j]) * size_t(width) + size_t(d)])));
    }
    dst[size_t(tok) * size_t(width) + size_t(d)] = acc;
}

__global__ void scatter_rows_bf16_vec8_k(const uint4 * __restrict__ src, const int * __restrict__ dst_idx,
                                         uint4 * __restrict__ dst, int count, int width8) {
    const int r = blockIdx.y;
    if (r >= count) return;
    const int out_r = dst_idx[r];
    if (out_r < 0) return;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d8 >= width8) return;
    dst[size_t(out_r) * size_t(width8) + size_t(d8)] = src[size_t(r) * size_t(width8) + size_t(d8)];
}

template <int N>
struct SplitPlan {
    float * dst[N];
    int width[N];
    int off[N + 1];
};

template <int N>
__global__ void split_n_f32_k(const float * __restrict__ src, SplitPlan<N> plan, int n) {
    const int stride = plan.off[N];
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n || i >= stride) return;
    const float v = src[size_t(t) * size_t(stride) + size_t(i)];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        if (i < plan.off[k + 1]) {
            plan.dst[k][size_t(t) * size_t(plan.width[k]) + size_t(i - plan.off[k])] = v;
            return;
        }
    }
}

template <int N>
__global__ void __launch_bounds__(256) split_n_f32_vec4_k(const float4 * __restrict__ src4, SplitPlan<N> plan, int n, int stride4) {
    const int t = int(blockIdx.y);
    if (t >= n) return;
    const float4 * __restrict__ row4 = src4 + size_t(t) * size_t(stride4);
    const int step4 = int(gridDim.x) * 256;
    for (int i4 = int(blockIdx.x) * 256 + int(threadIdx.x); i4 < stride4; i4 += step4) {
        const float4 v = __ldg(row4 + i4);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const int end4 = plan.off[k + 1] >> 2;
            if (i4 < end4) {
                const int off4 = plan.off[k] >> 2;
                const int w4 = plan.width[k] >> 2;
                float4 * __restrict__ d4 = reinterpret_cast<float4 *>(plan.dst[k]);
                d4[size_t(t) * size_t(w4) + size_t(i4 - off4)] = v;
                break;
            }
        }
    }
}

template <int N>
void launch_split_n(const float * src, const SplitPlan<N> & plan, int n, cudaStream_t s) {
    const int stride = plan.off[N];
    if (n <= 0 || stride <= 0) return;
    bool ok4 = ((stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    for (int k = 0; k < N && ok4; ++k) {
        if ((plan.width[k] & 3) != 0 || (reinterpret_cast<uintptr_t>(plan.dst[k]) & 15u) != 0u) ok4 = false;
    }
    const int threads = 256;
    if (ok4) {
        const int stride4 = stride >> 2;
        const int gx = std::max(1, std::min(4, (stride4 + threads - 1) / threads));
        const dim3 grid{unsigned(gx), unsigned(n)};
        split_n_f32_vec4_k<N><<<grid, threads, 0, s>>>(reinterpret_cast<const float4 *>(src), plan, n, stride4);
        check_launch("split_n_f32_vec4");
        return;
    }
    const dim3 grid((stride + threads - 1) / threads, n);
    split_n_f32_k<N><<<grid, threads, 0, s>>>(src, plan, n);
    check_launch("split_n_f32");
}

template <typename T>
__device__ __forceinline__ float load_f32(T v);

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_f32<float>(float v) {
    return v;
}

template <typename T>
__global__ void moe_combine_rmsnorm_k(const T * __restrict__ routed_lat, const float * __restrict__ weights,
                                      const float * __restrict__ norm_w, float * __restrict__ out_f32,
                                      __half * __restrict__ out_h, int top_k, int latent_dim, float eps) {
    const int t = blockIdx.x;
    const T * base = routed_lat + size_t(t) * size_t(top_k) * size_t(latent_dim);
    const float * wt = weights + size_t(t) * size_t(top_k);
    float * yt = out_f32 + size_t(t) * size_t(latent_dim);
    __half * yh = out_h ? (out_h + size_t(t) * size_t(latent_dim)) : nullptr;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += wt[k] * load_f32<T>(base[size_t(k) * size_t(latent_dim) + d]);
        }
        yt[d] = acc;
        ss += acc * acc;
    }
    __shared__ float smem[32];
    const float total_ss = block_sum(ss, smem);
    const float inv = rsqrtf(total_ss / float(latent_dim) + eps);
    for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        const float v = yt[d] * inv * norm_w[d];
        yt[d] = v;
        if (yh) yh[d] = __float2half(v);
    }
}

__device__ __forceinline__ float scaled_exp_diff(float diff_nonpos, float inv_temp) {
    if (diff_nonpos >= 0.0f) return 1.0f;
    if (isinf(inv_temp)) return 0.0f;
    return expf(diff_nonpos * inv_temp);
}

__device__ __forceinline__ void combine_online_argmax(float & vA, int & iA, float & lA,
                                                      float vB, int iB, float lB, float inv_temp) {
    if (iB < 0) return;
    if (iA < 0) {
        vA = vB; iA = iB; lA = lB;
        return;
    }
    if (vB > vA || (vB == vA && iB < iA)) {
        lA = lA * scaled_exp_diff(vA - vB, inv_temp) + lB;
        vA = vB;
        iA = iB;
    } else {
        lA += lB * scaled_exp_diff(vB - vA, inv_temp);
    }
}

__device__ __forceinline__ void block_online_argmax(float & bv, int & bi, float & ls, float inv_temp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
        combine_online_argmax(bv, bi, ls, ov, oi, ol, inv_temp);
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float sl[32];
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
        sl[warp] = ls;
    }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane];
        bi = si[lane];
        ls = sl[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
            combine_online_argmax(bv, bi, ls, ov, oi, ol, inv_temp);
        }
    }
}

__global__ void __launch_bounds__(1024) argmax_top1_prob_k(const float * __restrict__ logits, int vocab,
                                                           int * __restrict__ out_id, float * __restrict__ out_prob) {
    float bv = -INFINITY;
    int bi = -1;
    float ls = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += 1024) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if (bi < 0) {
            bv = v; bi = i; ls = 1.0f;
        } else if (v > bv) {
            ls = ls * expf(bv - v) + 1.0f;
            bv = v; bi = i;
        } else {
            ls += expf(v - bv);
        }
    }
    block_online_argmax(bv, bi, ls, 1.0f);
    if (threadIdx.x == 0) {
        out_id[0] = bi;
        out_prob[0] = (bi >= 0 && ls > 0.0f) ? (1.0f / ls) : 0.0f;
    }
}

constexpr int kTop1ProbBlocks = 128;

template <bool VEC4>
__global__ void __launch_bounds__(256) argmax_top1_prob_p1_k(
        const float * __restrict__ logits, int vocab,
        float * __restrict__ sv, int * __restrict__ si, float * __restrict__ sl) {
    float bv = -INFINITY;
    int bi = -1;
    float ls = 0.0f;
    auto push_val = [&](float v, int idx) {
        if (!isfinite(v)) return;
        if (bi < 0) {
            bv = v; bi = idx; ls = 1.0f;
        } else if (v > bv) {
            ls = ls * expf(bv - v) + 1.0f;
            bv = v; bi = idx;
        } else {
            ls += expf(v - bv);
        }
    };
    if constexpr (VEC4) {
        const int v4 = vocab >> 2;
        const float4 * l4 = reinterpret_cast<const float4 *>(logits);
        for (int i4 = int(blockIdx.x) * 256 + int(threadIdx.x); i4 < v4; i4 += kTop1ProbBlocks * 256) {
            const float4 x = l4[i4];
            const int b = i4 << 2;
            push_val(x.x, b);
            push_val(x.y, b + 1);
            push_val(x.z, b + 2);
            push_val(x.w, b + 3);
        }
    } else {
        for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < vocab; i += kTop1ProbBlocks * 256) {
            push_val(logits[i], i);
        }
    }
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
        combine_online_argmax(bv, bi, ls, ov, oi, ol, 1.0f);
    }
    __shared__ float sbv[8], sbl[8];
    __shared__ int sbi[8];
    if (lane == 0) { sbv[warp] = bv; sbi[warp] = bi; sbl[warp] = ls; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sbv[lane] : -INFINITY;
        bi = (lane < 8) ? sbi[lane] : -1;
        ls = (lane < 8) ? sbl[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
            combine_online_argmax(bv, bi, ls, ov, oi, ol, 1.0f);
        }
        if (lane == 0) {
            sv[blockIdx.x] = bv;
            si[blockIdx.x] = bi;
            sl[blockIdx.x] = ls;
        }
    }
}

__global__ void __launch_bounds__(kTop1ProbBlocks) argmax_top1_prob_p2_k(
        const float * __restrict__ sv, const int * __restrict__ si, const float * __restrict__ sl,
        int * __restrict__ out_id, float * __restrict__ out_prob) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int NWARPS = kTop1ProbBlocks >> 5;
    float bv = sv[tid];
    int bi = si[tid];
    float ls = sl[tid];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
        combine_online_argmax(bv, bi, ls, ov, oi, ol, 1.0f);
    }
    __shared__ float sbv[NWARPS], sbl[NWARPS];
    __shared__ int sbi[NWARPS];
    if (lane == 0) { sbv[warp] = bv; sbi[warp] = bi; sbl[warp] = ls; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < NWARPS) ? sbv[lane] : -INFINITY;
        bi = (lane < NWARPS) ? sbi[lane] : -1;
        ls = (lane < NWARPS) ? sbl[lane] : 0.0f;
#pragma unroll
        for (int o = (NWARPS >> 1); o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float ol = __shfl_xor_sync(0xffffffffu, ls, o);
            combine_online_argmax(bv, bi, ls, ov, oi, ol, 1.0f);
        }
        if (lane == 0) {
            out_id[0] = bi;
            out_prob[0] = (bi >= 0 && ls > 0.0f) ? (1.0f / ls) : 0.0f;
        }
    }
}

struct Top1ProbScratch {
    float * v = nullptr;
    int * i = nullptr;
    float * l = nullptr;
};
std::mutex g_top1_mu;
std::array<Top1ProbScratch, 64> g_top1_scr{};

const Top1ProbScratch * acquire_top1_scratch(cudaStream_t s, bool allow_alloc) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return nullptr;
    std::lock_guard<std::mutex> lk(g_top1_mu);
    auto & ent = g_top1_scr[size_t(dev)];
    if (ent.v && ent.i && ent.l) return &ent;
    if (!allow_alloc) return nullptr;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (s && cudaStreamIsCapturing(s, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) return nullptr;
    float * v = nullptr;
    int * i = nullptr;
    float * l = nullptr;
    if (cudaMalloc(&v, size_t(kTop1ProbBlocks) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&i, size_t(kTop1ProbBlocks) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&l, size_t(kTop1ProbBlocks) * sizeof(float)) != cudaSuccess) {
        if (v) cudaFree(v);
        if (i) cudaFree(i);
        if (l) cudaFree(l);
        (void)cudaGetLastError();
        return nullptr;
    }
    ent = {v, i, l};
    return &ent;
}

__global__ void __launch_bounds__(1024) token_softmax_prob_k(const float * __restrict__ logits, int vocab,
                                                             const int * __restrict__ picked_id, float inv_temp,
                                                             float * __restrict__ out_prob) {
    if (!(inv_temp > 0.0f)) {
        if (threadIdx.x == 0) out_prob[0] = 0.0f;
        return;
    }
    float bv = -INFINITY;
    int bi = -1;
    float ls = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += 1024) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        if (bi < 0) {
            bv = v; bi = i; ls = 1.0f;
        } else if (v > bv) {
            ls = ls * scaled_exp_diff(bv - v, inv_temp) + 1.0f;
            bv = v; bi = i;
        } else {
            ls += scaled_exp_diff(v - bv, inv_temp);
        }
    }
    block_online_argmax(bv, bi, ls, inv_temp);
    if (threadIdx.x == 0) {
        const int pid = picked_id[0];
        float p = 0.0f;
        if (bi >= 0 && ls > 0.0f && pid >= 0 && pid < vocab) {
            const float rv = logits[pid];
            if (isfinite(rv)) p = scaled_exp_diff(rv - bv, inv_temp) / ls;
        }
        out_prob[0] = p;
    }
}

}  // namespace

void hc_init_streams(const float * emb, float * streams, int hc_mult, int hidden, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int total = n * hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    hc_init_streams_k<<<blocks, threads, 0, s>>>(emb, streams, hc_mult, hidden, n);
    check_launch("hc_init_streams");
}

void hc_read_rmsnorm(const float * streams, const float * w_read, const float * norm_w,
                     float * out_f32, __half * out_h, int hidden, float eps, int n, cudaStream_t s,
                     float * raw_out) {
    if (n <= 0 || hidden <= 0) return;
    if ((hidden & 3) == 0 && hidden <= 8192 &&
        (reinterpret_cast<uintptr_t>(streams) & 15u) == 0 &&
        (!norm_w || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0) &&
        (!out_f32 || (reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0) &&
        (!raw_out || (reinterpret_cast<uintptr_t>(raw_out) & 15u) == 0) &&
        (!out_h || (reinterpret_cast<uintptr_t>(out_h) & 7u) == 0)) {
        const int hidden4 = hidden >> 2;
        if (!norm_w || (!out_f32 && !out_h)) {
            const dim3 grid{unsigned((hidden4 + 255) / 256), unsigned(n)};
            hc_read_raw_vec4_k<<<grid, 256, 0, s>>>(streams, w_read, out_f32, raw_out, hidden4, n);
            check_launch("hc_read_raw_vec4");
            return;
        }
        if (hidden4 <= 512) {
            hc_read_rmsnorm_vec4_k<2, 256><<<n, 256, 0, s>>>(streams, w_read, norm_w, out_f32, out_h, raw_out, hidden4, eps);
        } else if (hidden4 <= 1024) {
            hc_read_rmsnorm_vec4_k<1, 1024><<<n, 1024, 0, s>>>(streams, w_read, norm_w, out_f32, out_h, raw_out, hidden4, eps);
        } else {
            hc_read_rmsnorm_vec4_k<8, 256><<<n, 256, 0, s>>>(streams, w_read, norm_w, out_f32, out_h, raw_out, hidden4, eps);
        }
        check_launch("hc_read_rmsnorm_vec4");
        return;
    }
    const int threads = (hidden >= 512) ? 256 : 128;
    hc_read_rmsnorm_k<<<n, threads, 0, s>>>(streams, w_read, norm_w, out_f32, out_h, raw_out, hidden, eps);
    check_launch("hc_read_rmsnorm");
}

void hc_read_rmsnorm_dual(const float * streams,
                          const float * w_read_a, const float * norm_w_a, float * out_f32_a, __half * out_h_a,
                          const float * w_read_b, const float * norm_w_b, float * out_f32_b, __half * out_h_b,
                          int hidden, float eps, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    if ((hidden & 3) == 0 && hidden <= 8192 && norm_w_a && norm_w_b &&
        (out_f32_a || out_h_a) && (out_f32_b || out_h_b) &&
        (reinterpret_cast<uintptr_t>(streams) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(norm_w_a) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(norm_w_b) & 15u) == 0 &&
        (!out_f32_a || (reinterpret_cast<uintptr_t>(out_f32_a) & 15u) == 0) &&
        (!out_f32_b || (reinterpret_cast<uintptr_t>(out_f32_b) & 15u) == 0) &&
        (!out_h_a || (reinterpret_cast<uintptr_t>(out_h_a) & 7u) == 0) &&
        (!out_h_b || (reinterpret_cast<uintptr_t>(out_h_b) & 7u) == 0)) {
        const int hidden4 = hidden >> 2;
        if (hidden4 <= 512) {
            hc_read_rmsnorm_dual_vec4_k<2, 256><<<n, 256, 0, s>>>(
                streams, w_read_a, norm_w_a, out_f32_a, out_h_a,
                w_read_b, norm_w_b, out_f32_b, out_h_b, hidden4, eps);
        } else if (hidden4 <= 1024) {
            hc_read_rmsnorm_dual_vec4_k<1, 1024><<<n, 1024, 0, s>>>(
                streams, w_read_a, norm_w_a, out_f32_a, out_h_a,
                w_read_b, norm_w_b, out_f32_b, out_h_b, hidden4, eps);
        } else {
            hc_read_rmsnorm_dual_vec4_k<8, 256><<<n, 256, 0, s>>>(
                streams, w_read_a, norm_w_a, out_f32_a, out_h_a,
                w_read_b, norm_w_b, out_f32_b, out_h_b, hidden4, eps);
        }
        check_launch("hc_read_rmsnorm_dual_vec4");
        return;
    }
    hc_read_rmsnorm(streams, w_read_a, norm_w_a, out_f32_a, out_h_a, hidden, eps, n, s);
    hc_read_rmsnorm(streams, w_read_b, norm_w_b, out_f32_b, out_h_b, hidden, eps, n, s);
}

void hc_write_and_read_rmsnorm(float * streams, const float * update, const float * mix, const float * w_write,
                               const float * w_read, const float * norm_w,
                               float * out_f32, __half * out_h, int hidden, float eps, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    if ((hidden & 3) == 0 && hidden <= 8192 && norm_w && (out_f32 || out_h) &&
        (reinterpret_cast<uintptr_t>(streams) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(update) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0 &&
        (!out_f32 || (reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0) &&
        (!out_h || (reinterpret_cast<uintptr_t>(out_h) & 7u) == 0)) {
        const int hidden4 = hidden >> 2;
        if (hidden4 <= 512) {
            hc_write_and_read_rmsnorm_vec4_k<2, 256><<<n, 256, 0, s>>>(
                streams, update, mix, w_write, w_read, norm_w, out_f32, out_h, hidden4, eps);
        } else if (hidden4 <= 1024) {
            hc_write_and_read_rmsnorm_vec4_k<1, 1024><<<n, 1024, 0, s>>>(
                streams, update, mix, w_write, w_read, norm_w, out_f32, out_h, hidden4, eps);
        } else {
            hc_write_and_read_rmsnorm_vec4_k<8, 256><<<n, 256, 0, s>>>(
                streams, update, mix, w_write, w_read, norm_w, out_f32, out_h, hidden4, eps);
        }
        check_launch("hc_write_and_read_rmsnorm_vec4");
        return;
    }
    hc_write_inplace(streams, update, mix, w_write, hidden, n, s);
    hc_read_rmsnorm(streams, w_read, norm_w, out_f32, out_h, hidden, eps, n, s);
}

void mtp_cat_norms_f32(const float * emb, const float * h, const float * enorm_w, const float * hnorm_w,
                       float * out_f32, __half * out_h, int hidden, float eps, bool h_first, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    const int threads = (hidden >= 512) ? 256 : 128;
    mtp_cat_norms_f32_k<<<n, threads, 0, s>>>(emb, h, enorm_w, hnorm_w, out_f32, out_h, hidden, eps, h_first);
    check_launch("mtp_cat_norms_f32");
}

void ensure_top1_prob_scratch() {
    (void)acquire_top1_scratch(nullptr, /*allow_alloc=*/true);
}

void argmax_top1_prob(const float * logits, int vocab, int * out_id, float * out_prob, cudaStream_t s) {
    if (vocab <= 0 || !logits || !out_id || !out_prob) return;
    if (vocab >= 16384) {
        if (const Top1ProbScratch * scr = acquire_top1_scratch(s, /*allow_alloc=*/true)) {
            if ((vocab & 3) == 0 && (reinterpret_cast<uintptr_t>(logits) & 15u) == 0) {
                argmax_top1_prob_p1_k<true><<<kTop1ProbBlocks, 256, 0, s>>>(logits, vocab, scr->v, scr->i, scr->l);
            } else {
                argmax_top1_prob_p1_k<false><<<kTop1ProbBlocks, 256, 0, s>>>(logits, vocab, scr->v, scr->i, scr->l);
            }
            check_launch("argmax_top1_prob_p1");
            argmax_top1_prob_p2_k<<<1, kTop1ProbBlocks, 0, s>>>(scr->v, scr->i, scr->l, out_id, out_prob);
            check_launch("argmax_top1_prob_p2");
            return;
        }
    }
    argmax_top1_prob_k<<<1, 1024, 0, s>>>(logits, vocab, out_id, out_prob);
    check_launch("argmax_top1_prob");
}

void token_softmax_prob(const float * logits, int vocab, const int * picked_id, float inv_temp,
                        float * out_prob, cudaStream_t s) {
    if (vocab <= 0 || !logits || !picked_id || !out_prob) return;
    token_softmax_prob_k<<<1, 1024, 0, s>>>(logits, vocab, picked_id, inv_temp, out_prob);
    check_launch("token_softmax_prob");
}

void hc_write_inplace(float * streams, const float * update, const float * mix, const float * w_write,
                      int hidden, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(streams) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(update) & 15u) == 0) {
        const int hidden4 = hidden >> 2;
        const dim3 grid{unsigned((hidden4 + 255) / 256), unsigned(n)};
        hc_write_inplace_vec4_k<<<grid, 256, 0, s>>>(streams, update, mix, w_write, hidden4, n);
        check_launch("hc_write_inplace_vec4");
        return;
    }
    const int total = n * hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    hc_write_inplace_k<<<blocks, threads, 0, s>>>(streams, update, mix, w_write, hidden, n);
    check_launch("hc_write_inplace");
}

void hc_write_inplace_add2(float * streams, const float * update_a, const float * update_b,
                           const float * mix, const float * w_write, int hidden, int n, cudaStream_t s) {
    if (n <= 0 || hidden <= 0) return;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(streams) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(update_a) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(update_b) & 15u) == 0) {
        const int hidden4 = hidden >> 2;
        const dim3 grid{unsigned((hidden4 + 255) / 256), unsigned(n)};
        hc_write_inplace_add2_vec4_k<<<grid, 256, 0, s>>>(streams, update_a, update_b, mix, w_write, hidden4, n);
        check_launch("hc_write_inplace_add2_vec4");
        return;
    }
    const int total = n * hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    hc_write_inplace_add2_k<<<blocks, threads, 0, s>>>(streams, update_a, update_b, mix, w_write, hidden, n);
    check_launch("hc_write_inplace_add2");
}

void layernorm_f32(const float * x, const float * w, const float * b,
                   float * out_f32, __half * out_h, int dim, float eps, int n, cudaStream_t s) {
    if (n <= 0 || dim <= 0) return;
    const int threads = (dim >= 512) ? 256 : 128;
    layernorm_f32_k<<<n, threads, 0, s>>>(x, w, b, out_f32, out_h, dim, eps);
    check_launch("layernorm_f32");
}

void clamped_relu_sqr_f32(const float * in, float * out_f32, __half * out_h,
                          int count, float clamp_scale, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    clamped_relu_sqr_f32_k<<<blocks, threads, 0, s>>>(in, out_f32, out_h, count, clamp_scale);
    check_launch("clamped_relu_sqr_f32");
}

void clamped_relu_sqr_bf16_to_half(const __nv_bfloat16 * in, __half * out,
                                   int count, float clamp_scale, cudaStream_t s) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    clamped_relu_sqr_bf16_to_half_k<<<blocks, threads, 0, s>>>(in, out, count, clamp_scale);
    check_launch("clamped_relu_sqr_bf16_to_half");
}

void clamped_relu_sqr_bf16_to_half_grouped(const __nv_bfloat16 * in, __half * out,
                                           const int * counts, const int * groups,
                                           int n_slots, int group_cap, int width,
                                           float clamp_scale, cudaStream_t s) {
    if (n_slots <= 0 || group_cap <= 0 || width <= 0) return;
    const int threads = 256;
    const unsigned gx = unsigned((width + threads - 1) / threads);
    const unsigned gy = unsigned(group_cap < 1024 ? group_cap : 1024);
    const dim3 grid(gx, gy, unsigned(n_slots));
    clamped_relu_sqr_bf16_to_half_grouped_k<<<grid, threads, 0, s>>>(
        in, out, counts, groups, group_cap, width, clamp_scale);
    check_launch("clamped_relu_sqr_bf16_to_half_grouped");
}

void gather_rows_half(const __half * src, const int * src_idx, __half * dst,
                      int count, int width, cudaStream_t s) {
    if (count <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        const int width8 = width >> 3;
        const int threads = (width8 >= 128) ? 256 : 128;
        const dim3 grid((width8 + threads - 1) / threads, count);
        gather_rows_half_vec8_k<<<grid, threads, 0, s>>>(
            reinterpret_cast<const uint4 *>(src), src_idx, reinterpret_cast<uint4 *>(dst), count, width8);
    } else {
        const int threads = 256;
        const dim3 grid((width + threads - 1) / threads, count);
        gather_rows_half_k<<<grid, threads, 0, s>>>(src, src_idx, dst, count, width);
    }
    check_launch("gather_rows_half");
}

void scatter_rows_bf16(const __nv_bfloat16 * src, const int * dst_idx, __nv_bfloat16 * dst,
                       int count, int width, cudaStream_t s) {
    if (count <= 0 || width <= 0) return;
    if ((width & 7) == 0 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
        const int width8 = width >> 3;
        const int threads = (width8 >= 128) ? 256 : 128;
        const dim3 grid((width8 + threads - 1) / threads, count);
        scatter_rows_bf16_vec8_k<<<grid, threads, 0, s>>>(
            reinterpret_cast<const uint4 *>(src), dst_idx, reinterpret_cast<uint4 *>(dst), count, width8);
    } else {
        const int threads = 256;
        const dim3 grid((width + threads - 1) / threads, count);
        scatter_rows_bf16_k<<<grid, threads, 0, s>>>(src, dst_idx, dst, count, width);
    }
    check_launch("scatter_rows_bf16");
}

void gather_rows_h(const __half * src, const int * src_idx, __half * dst,
                   int count, int width, cudaStream_t s) {
    if (count <= 0 || width <= 0) return;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, count);
    gather_rows_h_k<<<grid, threads, 0, s>>>(src, src_idx, dst, count, width);
    check_launch("gather_rows_h");
}

void weighted_scatter_add_bf16_f32(const __nv_bfloat16 * src, const int * asg_idx, const float * weights,
                                   float * dst, int count, int width, int top_k, cudaStream_t s) {
    if (count <= 0 || width <= 0 || top_k <= 0) return;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, count);
    weighted_scatter_add_bf16_f32_k<<<grid, threads, 0, s>>>(src, asg_idx, weights, dst, count, width, top_k);
    check_launch("weighted_scatter_add_bf16_f32");
}

void weighted_sorted_add_bf16_f32(const __nv_bfloat16 * src, const int * sorted_asg, const int * src_row,
                                  const float * weights, float * dst, int count, int width, int top_k, cudaStream_t s) {
    if (count <= 0 || width <= 0 || top_k <= 0) return;
    const int threads = 256;
    const dim3 grid((width + threads - 1) / threads, count);
    weighted_sorted_add_bf16_f32_k<<<grid, threads, 0, s>>>(src, sorted_asg, src_row, weights, dst, count, width, top_k);
    check_launch("weighted_sorted_add_bf16_f32");
}

void split_2_f32(const float * src, float * d0, int w0, float * d1, int w1, int n, cudaStream_t s) {
    SplitPlan<2> p{{d0, d1}, {w0, w1}, {0, w0, w0 + w1}};
    launch_split_n(src, p, n, s);
}

void split_3_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2;
    SplitPlan<3> p{{d0, d1, d2}, {w0, w1, w2}, {0, o1, o2, o3}};
    launch_split_n(src, p, n, s);
}

void split_4_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3;
    SplitPlan<4> p{{d0, d1, d2, d3}, {w0, w1, w2, w3}, {0, o1, o2, o3, o4}};
    launch_split_n(src, p, n, s);
}

void split_5_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3, o5 = o4 + w4;
    SplitPlan<5> p{{d0, d1, d2, d3, d4}, {w0, w1, w2, w3, w4}, {0, o1, o2, o3, o4, o5}};
    launch_split_n(src, p, n, s);
}

void split_6_f32(const float * src, float * d0, int w0, float * d1, int w1, float * d2, int w2,
                 float * d3, int w3, float * d4, int w4, float * d5, int w5, int n, cudaStream_t s) {
    const int o1 = w0, o2 = o1 + w1, o3 = o2 + w2, o4 = o3 + w3, o5 = o4 + w4, o6 = o5 + w5;
    SplitPlan<6> p{{d0, d1, d2, d3, d4, d5}, {w0, w1, w2, w3, w4, w5}, {0, o1, o2, o3, o4, o5, o6}};
    launch_split_n(src, p, n, s);
}

void moe_combine_rmsnorm_bf16(const __nv_bfloat16 * routed_lat, const float * weights, const float * norm_w,
                              float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                              int n, cudaStream_t s) {
    if (n <= 0 || latent_dim <= 0) return;
    const int threads = (latent_dim >= 512) ? 256 : 128;
    moe_combine_rmsnorm_k<__nv_bfloat16><<<n, threads, 0, s>>>(routed_lat, weights, norm_w, out_f32, out_h,
                                                               top_k, latent_dim, eps);
    check_launch("moe_combine_rmsnorm_bf16");
}

void moe_combine_rmsnorm_f32(const float * routed_lat, const float * weights, const float * norm_w,
                             float * out_f32, __half * out_h, int top_k, int latent_dim, float eps,
                             int n, cudaStream_t s) {
    if (n <= 0 || latent_dim <= 0) return;
    const int threads = (latent_dim >= 512) ? 256 : 128;
    moe_combine_rmsnorm_k<float><<<n, threads, 0, s>>>(routed_lat, weights, norm_w, out_f32, out_h,
                                                       top_k, latent_dim, eps);
    check_launch("moe_combine_rmsnorm_f32");
}

}  // namespace tqllm::nemochonk_cuda
