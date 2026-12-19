#include "vision_kernels.cuh"

#include <cmath>

namespace tqllm_cuda {
namespace {

__device__ __forceinline__ float block_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : 0.f;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float block_max(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : -INFINITY;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    v = sh[0];
    __syncthreads();
    return v;
}

__global__ void layer_norm_k(const float * x, const float * w, const float * b, float * y, int d, float eps) {
    __shared__ float sh[32];
    const float * xr = x + int64_t(blockIdx.x) * d;
    float * yr = y + int64_t(blockIdx.x) * d;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, sh) / d;
    float v = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = rsqrtf(block_sum(v, sh) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void rms_norm_k(const float * x, const float * w, float * y, int d, float eps) {
    __shared__ float sh[32];
    const float * xr = x + int64_t(blockIdx.x) * d;
    float * yr = y + int64_t(blockIdx.x) * d;
    float v = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(v, sh) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

__global__ void gather_rows_k(const float * src, const int * idx, float * dst, int d) {
    const int row = int(blockIdx.x);
    const int srow = idx[row];
    const float * s = src + int64_t(srow) * d;
    float * y = dst + int64_t(row) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[i] = s[i];
}

__global__ void bias_k(float * y, const float * b, int64_t n, int d, bool gelu) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = b ? (y[i] + b[i % d]) : y[i];
    if (gelu) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * v * (1.f + 0.044715f * v * v)));
    y[i] = v;
}

__global__ void bias_gelu_erf_k(float * y, const float * b, int64_t n, int d) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = b ? (y[i] + b[i % d]) : y[i];
    y[i] = 0.5f * v * (1.f + erff(v * 0.7071067811865475244f));
}

__global__ void swiglu_k(const float * gate, const float * up, float * out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.f + expf(-g))) * up[i];
}

__global__ void add_k(float * y, const float * x, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ void to_h_k(const float * x, __half * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

// Bitwise round-to-nearest-even FP32 -> BF16 (native on all CUDA architectures including Volta sm_70).
__global__ void to_bf16_k(const float * x, __nv_bfloat16 * y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t u = __float_as_uint(x[i]);
    uint16_t bits;
    if ((u & 0x7F800000u) == 0x7F800000u) {
        bits = uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    } else {
        u += 0x7FFFu + ((u >> 16) & 1u);
        bits = uint16_t(u >> 16);
    }
    reinterpret_cast<uint16_t *>(y)[i] = bits;
}

__global__ void unfold_merge_k(const float * x, float * out, int ph, int pw, int d, int merge, int nx) {
    const int g = int(blockIdx.x);
    const int gy = g / nx, gx = g % nx;
    const int m2 = merge * merge;
    const int out_w = d * m2;
    float * dst = out + int64_t(g) * out_w;
    for (int col = threadIdx.x; col < out_w; col += blockDim.x) {
        const int c = col / m2;
        const int rem = col % m2;
        const int dy = rem / merge;
        const int dx = rem % merge;
        const int py = gy * merge + dy;
        const int px = gx * merge + dx;
        dst[col] = (py < ph && px < pw) ? x[(int64_t(py) * pw + px) * d + c] : 0.f;
    }
}

__global__ void assemble_ds41_k(const float * grid, const float * img_start, const float * image_newline,
                                const float * img_end, float * out, int nx, int ny, int proj) {
    const int row = int(blockIdx.x);
    const int n_out = ny * (nx + 1) + 2;
    const float * src = nullptr;
    if (row == 0) {
        src = img_start;
    } else if (row == n_out - 1) {
        src = img_end;
    } else {
        const int body = row - 1;
        const int gy = body / (nx + 1);
        const int gx = body % (nx + 1);
        src = (gx == nx) ? image_newline : (grid + int64_t(gy * nx + gx) * proj);
    }
    float * dst = out + int64_t(row) * proj;
    for (int i = threadIdx.x; i < proj; i += blockDim.x) dst[i] = src[i];
}

__global__ void assemble_pixtral_k(const float * grid, const float * img_break, const float * img_end,
                                   float * out, int nx, int ny, int proj) {
    const int row = int(blockIdx.x);
    const int gy = row / (nx + 1);
    const int gx = row % (nx + 1);
    const float * src = (gx < nx) ? (grid + int64_t(gy * nx + gx) * proj)
                                  : ((gy + 1 < ny) ? img_break : img_end);
    float * dst = out + int64_t(row) * proj;
    for (int i = threadIdx.x; i < proj; i += blockDim.x) dst[i] = src[i];
}

// one block per row, one thread per (head, pair) of q and of k
__global__ void rope_k(float * qkv, const int * pos, int heads, int hd, int ld, float base) {
    const int r = blockIdx.x, half = hd / 2, quarter = hd / 4;
    float * row = qkv + int64_t(r) * ld;
    for (int t = threadIdx.x; t < 2 * heads * half; t += blockDim.x) {
        const int m = t / (heads * half), h = (t / half) % heads, j = t % half;  // m: 0 = q, 1 = k
        const float p = float(pos[2 * r + (j < quarter ? 0 : 1)]);
        const int e = j < quarter ? j : j - quarter;
        const float theta = p * powf(base, -2.f * float(e) / float(half));
        float s, c;
        sincosf(theta, &s, &c);
        float * v = row + m * heads * hd + h * hd;
        const float x0 = v[j], x1 = v[j + half];
        v[j] = x0 * c - x1 * s;
        v[j + half] = x0 * s + x1 * c;
    }
}

__global__ void rope_pixtral_k(float * qkv, const int * pos, int heads, int hd, int ld, float base) {
    const int r = blockIdx.x, half = hd / 2, quarter = hd / 4;
    float * row = qkv + int64_t(r) * ld;
    for (int t = threadIdx.x; t < 2 * heads * half; t += blockDim.x) {
        const int m = t / (heads * half), h = (t / half) % heads, j = t % half;  // m: 0 = q, 1 = k
        const bool is_h = (j < quarter);
        const float p = float(pos[2 * r + (is_h ? 0 : 1)]);
        const int e = is_h ? j : (j - quarter);
        const float exp_num = is_h ? float(4 * e) : float(4 * e + 2);
        const float theta = p * powf(base, -exp_num / float(hd));
        float s, c;
        sincosf(theta, &s, &c);
        float * v = row + m * heads * hd + h * hd;
        const float x0 = v[2 * j], x1 = v[2 * j + 1];
        v[2 * j]     = x0 * c - x1 * s;
        v[2 * j + 1] = x0 * s + x1 * c;
    }
}

__global__ void softmax_k(float * s, int cols) {
    __shared__ float sh[32];
    float * r = s + int64_t(blockIdx.x) * cols;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, r[i]);
    m = block_max(m, sh);
    float z = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float e = __expf(r[i] - m);
        r[i] = e;
        z += e;
    }
    const float inv = 1.f / block_sum(z, sh);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) r[i] *= inv;
}

__global__ void scatter_k(__nv_bfloat16 * x, const int * tab, const __nv_bfloat16 * img, int h) {
    const int src = tab[4 * blockIdx.x];
    if (src < 0) return;
    for (int i = threadIdx.x; i < h; i += blockDim.x) x[int64_t(blockIdx.x) * h + i] = img[int64_t(src) * h + i];
}

unsigned blocks(int64_t n) { return unsigned((n + 255) / 256); }

}  // namespace

void vis_layer_norm(const float * x, const float * w, const float * b, float * y, int n, int d, float eps, cudaStream_t s) {
    layer_norm_k<<<n, 256, 0, s>>>(x, w, b, y, d, eps);
}
void vis_rms_norm(const float * x, const float * w, float * y, int n, int d, float eps, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    rms_norm_k<<<unsigned(n), 256, 0, s>>>(x, w, y, d, eps);
}
void vis_gather_rows(const float * src, const int * idx, float * dst, int n, int d, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    gather_rows_k<<<unsigned(n), 256, 0, s>>>(src, idx, dst, d);
}
void vis_bias(float * y, const float * b, int n, int d, bool gelu, cudaStream_t s) {
    bias_k<<<blocks(int64_t(n) * d), 256, 0, s>>>(y, b, int64_t(n) * d, d, gelu);
}
void vis_bias_gelu_erf(float * y, const float * b, int n, int d, cudaStream_t s) {
    const int64_t total = int64_t(n) * d;
    if (total <= 0) return;
    bias_gelu_erf_k<<<blocks(total), 256, 0, s>>>(y, b, total, d);
}
void vis_swiglu(const float * gate, const float * up, float * out, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_k<<<blocks(n), 256, 0, s>>>(gate, up, out, n);
}
void vis_add(float * y, const float * x, int64_t n, cudaStream_t s) { add_k<<<blocks(n), 256, 0, s>>>(y, x, n); }
void vis_f32_to_h(const float * x, __half * y, int64_t n, cudaStream_t s) { to_h_k<<<blocks(n), 256, 0, s>>>(x, y, n); }
void vis_f32_to_bf16(const float * x, __nv_bfloat16 * y, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    to_bf16_k<<<blocks(n), 256, 0, s>>>(x, y, n);
}
void vis_rope(float * qkv, const int * pos, int n, int heads, int hd, int ld, float base, cudaStream_t s) {
    rope_k<<<n, 256, 0, s>>>(qkv, pos, heads, hd, ld, base);
}
void vis_rope_pixtral(float * qkv, const int * pos, int n, int heads, int hd, int ld, float base, cudaStream_t s) {
    if (n <= 0 || heads <= 0 || hd <= 0) return;
    rope_pixtral_k<<<unsigned(n), 256, 0, s>>>(qkv, pos, heads, hd, ld, base);
}
void vis_unfold_merge(const float * x, float * out, int ph, int pw, int d, int merge, cudaStream_t s) {
    if (ph <= 0 || pw <= 0 || d <= 0 || merge <= 0) return;
    const int nx = (pw + merge - 1) / merge;
    const int ny = (ph + merge - 1) / merge;
    unfold_merge_k<<<unsigned(nx * ny), 256, 0, s>>>(x, out, ph, pw, d, merge, nx);
}
void vis_assemble_ds41(const float * grid, const float * img_start, const float * image_newline, const float * img_end,
                       float * out, int nx, int ny, int proj, cudaStream_t s) {
    if (nx <= 0 || ny <= 0 || proj <= 0) return;
    const int n_out = ny * (nx + 1) + 2;
    assemble_ds41_k<<<unsigned(n_out), 256, 0, s>>>(grid, img_start, image_newline, img_end, out, nx, ny, proj);
}
void vis_assemble_pixtral(const float * grid, const float * img_break, const float * img_end,
                          float * out, int nx, int ny, int proj, cudaStream_t s) {
    if (nx <= 0 || ny <= 0 || proj <= 0) return;
    const int n_out = ny * (nx + 1) - (img_end ? 0 : 1);
    if (n_out <= 0) return;
    assemble_pixtral_k<<<unsigned(n_out), 256, 0, s>>>(grid, img_break, img_end, out, nx, ny, proj);
}
void mm_scatter(__nv_bfloat16 * x, const int * tab, int n, const __nv_bfloat16 * img, int h, cudaStream_t s) {
    scatter_k<<<n, 256, 0, s>>>(x, tab, img, h);
}
void vis_softmax_rows(float * s, int rows, int cols, cudaStream_t st) { softmax_k<<<rows, 256, 0, st>>>(s, cols); }

}  // namespace tqllm_cuda
