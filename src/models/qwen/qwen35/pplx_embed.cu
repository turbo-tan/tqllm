#include "pplx_embed.hpp"
#include "pplx_gemm_policy.hpp"
#include "common_kernels.cuh"

#include "device_caps.hpp"
#include "device_free_cuda.hpp"
#include "fp8_gemm.cuh"
#include "gguf.hpp"
#include "tqsense.hpp"
#include "kv_dense.cuh"
#include "qwen35_kernels.cuh"
#include "quant_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cublasLt.h>
#include <cublas_v2.h>

#include <string>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace tqllm {
namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("pplx embed: ") + what + ": " + cudaGetErrorString(e));
}
void ck(cublasStatus_t e, const char * what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("pplx embed: ") + what + ": cuBLAS status " + std::to_string(int(e)));
}

constexpr uint32_t kF32 = 0, kQ8 = 8, kBF16 = 30, kTQ4 = 300, kI8H = 1000;  // kI8H: a chat engine's matrix (WeightView)

__device__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// every thread of the block gets the sum (blockDim.x a multiple of 32, <= 1024)
__device__ float block_sum(float v, float * sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : 0.f;
    return warp_sum(v);
}
__device__ float block_max(float v, float * sh) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : -INFINITY;
    return warp_max(v);
}
__device__ float silu(float x) { return x / (1.f + expf(-x)); }

__global__ void k_embed(const void * table, bool f32, const uint32_t * ids, float * out, int H) {
    const size_t row = size_t(ids[blockIdx.x]) * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
        out[size_t(blockIdx.x) * H + c] = f32 ? static_cast<const float *>(table)[row + c]
                                              : __uint_as_float(uint32_t(static_cast<const uint16_t *>(table)[row + c]) << 16);
}

// I8H -> BF16: the product Q8_0 dequantization forms (scale x int8, rounded once), so a shared engine matrix decodes to the
// same BF16 values as the GGUF's Q8_0 blocks
__global__ void k_i8h_to_bf16(const int8_t * q, const __half * s, __nv_bfloat16 * out, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = __float2bfloat16_rn(__half2float(s[i / 16]) * float(q[i]));
}
// y = x * rsqrt(mean(x^2) + eps) * w, one row of d per block; in place when y == x
__global__ void k_rmsnorm(const float * x, const float * w, float * y, int d, float eps) {
    __shared__ float sh[32];
    const float * r = x + size_t(blockIdx.x) * d;
    float s = 0.f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) s += r[c] * r[c];
    const float inv = rsqrtf(block_sum(s, sh) / d + eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) y[size_t(blockIdx.x) * d + c] = r[c] * inv * w[c];
}

// q_proj output [n][heads][2*hd] -> q [n][heads][hd], gate [n][heads][hd]
__global__ void k_split_qgate(const float * qg, float * q, float * gate, int heads, int hd) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < heads * hd; i += blockDim.x) {
        const int h = i / hd, c = i % hd;
        q[t * heads * hd + i] = qg[(t * heads + h) * 2 * hd + c];
        gate[t * heads * hd + i] = qg[(t * heads + h) * 2 * hd + hd + c];
    }
}

// rotate_half rope on the first `rot` dims of every head (x [n][heads][hd]); position = token index
__global__ void k_rope(float * x, const float * inv_freq, int heads, int hd, int rot) {
    const int t = blockIdx.x, half = rot / 2;
    for (int i = threadIdx.x; i < heads * half; i += blockDim.x) {
        const int h = i / half, j = i % half;
        float * v = x + (size_t(t) * heads + h) * hd;
        const float a = float(t) * inv_freq[j], c = cosf(a), s = sinf(a);
        const float x1 = v[j], x2 = v[j + half];
        v[j] = x1 * c - x2 * s;
        v[j + half] = x2 * c + x1 * s;
    }
}

__global__ void k_softmax_rows(float * s, int n) {
    __shared__ float sh[32];
    float * r = s + size_t(blockIdx.x) * n;
    float m = -INFINITY;
    for (int c = threadIdx.x; c < n; c += blockDim.x) m = fmaxf(m, r[c]);
    m = block_max(m, sh);
    float z = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) { const float e = expf(r[c] - m); r[c] = e; z += e; }
    const float inv = 1.f / block_sum(z, sh);
    for (int c = threadIdx.x; c < n; c += blockDim.x) r[c] *= inv;
}

__global__ void k_sigmoid_mul(float * x, const float * gate, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        x[i] *= 1.f / (1.f + expf(-gate[i]));
}
__global__ void k_silu_mul(float * g, const float * u, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        g[i] = silu(g[i]) * u[i];
}
__global__ void k_add(float * x, const float * y, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) x[i] += y[i];
}

// causal depthwise conv (kernel K, zero history) + SiLU: out[t][c] = silu(sum_j w[c][j] * x[t - K + 1 + j][c])
__global__ void k_conv_silu(const float * x, const float * w, float * out, int n, int C, int K) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.f;
        for (int j = 0; j < K; ++j) {
            const int src = t - K + 1 + j;
            if (src >= 0) s += w[size_t(c) * K + j] * x[size_t(src) * C + c];
        }
        out[size_t(t) * C + c] = silu(s);
    }
}

// per (token, key head), blockDim = dk: q, k L2-normalised (q also * dk^-1/2). conv [n][2*kh*dk + vh*dv] = q | k | v.
__global__ void k_gdn_qk(const float * conv, float * q, float * k, int kh, int vh, int dk, int dv) {
    __shared__ float sh[32];
    const int t = blockIdx.x / kh, h = blockIdx.x % kh, c = threadIdx.x;
    const size_t row = size_t(t) * (2 * kh * dk + vh * dv);
    const float qv = conv[row + h * dk + c], kv = conv[row + kh * dk + h * dk + c];
    const float qn = rsqrtf(block_sum(qv * qv, sh) + 1e-6f), kn = rsqrtf(block_sum(kv * kv, sh) + 1e-6f);
    q[(size_t(t) * kh + h) * dk + c] = qv * qn * rsqrtf(float(dk));
    k[(size_t(t) * kh + h) * dk + c] = kv * kn;
}
// per (token, value head), blockDim = dv: v copied, g = A * softplus(a + dt_bias), beta = sigmoid(b)
__global__ void k_gdn_vgb(const float * conv, const float * a, const float * b, const float * A, const float * dt_bias,
                          float * v, float * g, float * beta, int kh, int vh, int dk, int dv) {
    const int t = blockIdx.x / vh, h = blockIdx.x % vh, c = threadIdx.x;
    const size_t row = size_t(t) * (2 * kh * dk + vh * dv);
    v[(size_t(t) * vh + h) * dv + c] = conv[row + 2 * kh * dk + h * dv + c];
    if (c == 0) {
        const float x = a[size_t(t) * vh + h] + dt_bias[h];
        const float sp = x > 20.f ? x : log1pf(expf(x));
        g[size_t(t) * vh + h] = A[h] * sp;
        beta[size_t(t) * vh + h] = 1.f / (1.f + expf(-b[size_t(t) * vh + h]));
    }
}

// gated delta rule, sequential over tokens: one warp per (head, value column j); lane holds S[i][j] for i = lane + 32 r.
// S *= exp(g); kv = S^T k; S += k (beta (v - kv))^T; o = S^T q. Value head h reads key head h / (vh / kh).
template <int DK>
__global__ void k_gdn_scan(const float * q, const float * k, const float * v, const float * g, const float * beta,
                           float * o, int n, int kh, int heads, int dv) {
    constexpr int R = DK / 32;
    const int h = blockIdx.x, j = blockIdx.y * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int hk = h / (heads / kh);
    if (j >= dv) return;
    float S[R];
    for (int r = 0; r < R; ++r) S[r] = 0.f;
    for (int t = 0; t < n; ++t) {
        const size_t th = size_t(t) * heads + h, tk = size_t(t) * kh + hk;
        const float decay = expf(g[th]);
        float kv = 0.f, kr[R];
        for (int r = 0; r < R; ++r) {
            kr[r] = k[tk * DK + lane + 32 * r];
            S[r] *= decay;
            kv += S[r] * kr[r];
        }
        kv = warp_sum(kv);
        const float delta = (v[th * dv + j] - kv) * beta[th];
        float out = 0.f;
        for (int r = 0; r < R; ++r) {
            S[r] += kr[r] * delta;
            out += S[r] * q[tk * DK + lane + 32 * r];
        }
        out = warp_sum(out);
        if (lane == 0) o[th * dv + j] = out;
    }
}

// per (token, head): o = rmsnorm(o) * w * silu(z), blockDim = dv
__global__ void k_gated_norm(float * o, const float * z, const float * w, float eps) {
    __shared__ float sh[32];
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const float x = o[i];
    const float inv = rsqrtf(block_sum(x * x, sh) / blockDim.x + eps);
    o[i] = w[threadIdx.x] * (x * inv) * silu(z[i]);
}

// out[s][c] = mean of x[t][c] over span s
__global__ void k_pool(const float * x, const uint32_t * spans, float * out, int H) {
    const int s = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= H) return;
    const uint32_t b = spans[2 * s], e = spans[2 * s + 1];
    float sum = 0.f;
    for (uint32_t t = b; t < e; ++t) sum += x[size_t(t) * H + c];
    out[size_t(s) * H + c] = sum / float(e > b ? e - b : 1);
}

__global__ void k_to_bf16(const float * x, uint16_t * y, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t u = __float_as_uint(x[i]);
        y[i] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);  // round to nearest even
    }
}

__global__ void k_embed_bf16(const void * table, bool f32, const uint32_t * ids, __nv_bfloat16 * out, int H) {
    const size_t row = size_t(ids[blockIdx.x]) * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
        out[size_t(blockIdx.x) * H + c] = f32 ? __float2bfloat16_rn(static_cast<const float *>(table)[row + c])
                                              : static_cast<const __nv_bfloat16 *>(table)[row + c];
}
// x = bf16(x + y): residual add of a BF16 run, fused into k_add_rms_bf16 below.
__global__ void k_pool_bf16(const __nv_bfloat16 * x, const uint32_t * spans, float * out, int H) {
    const int s = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= H) return;
    const uint32_t b = spans[2 * s], e = spans[2 * s + 1];
    float sum = 0.f;
    for (uint32_t t = b; t < e; ++t) sum += __bfloat162float(x[size_t(t) * H + c]);
    out[size_t(s) * H + c] = sum / float(e > b ? e - b : 1);
}

// TQ4 (GGUF 300) rows -> BF16 in the original basis: per 128 weights an FP16 scale and 64 bytes of 4-bit codes (low nibble =
// even column); w_rot = L[code] * scale (int8 Turbo4 levels), w = w_rot R with R = H diag(s1) / sqrt(128) (H Sylvester
// Hadamard, s1 the Turbo4 signs): a fast Walsh-Hadamard transform per group. One warp per group, 4 weights per lane.
__constant__ float kTq4Levels[16] = {6, 18, 31, 44, 58, 75, 96, 127, -6, -18, -31, -44, -58, -75, -96, -127};
__constant__ uint32_t kTq4Signs[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
__global__ void k_tq4_unrot(const uint8_t * w, size_t groups, __nv_bfloat16 * out) {
    const size_t g = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (g >= groups) return;
    const uint8_t * b = w + g * 66;
    const float sc = __half2float(*reinterpret_cast<const __half *>(b));
    const uint8_t c0 = b[2 + 2 * lane], c1 = b[3 + 2 * lane];
    float v[4] = {kTq4Levels[c0 & 15] * sc, kTq4Levels[c0 >> 4] * sc, kTq4Levels[c1 & 15] * sc, kTq4Levels[c1 >> 4] * sc};
    float a = v[0], c = v[1]; v[0] = a + c; v[1] = a - c;   // h = 1
    a = v[2]; c = v[3]; v[2] = a + c; v[3] = a - c;
    a = v[0]; c = v[2]; v[0] = a + c; v[2] = a - c;         // h = 2
    a = v[1]; c = v[3]; v[1] = a + c; v[3] = a - c;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {                       // h = 4 m: partner lane ^ m
        const bool hi = lane & m;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, v[e], m);
            v[e] = hi ? o - v[e] : v[e] + o;
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int j = 4 * lane + e;
        const float s = (kTq4Signs[j / 32] >> (j % 32) & 1) ? -1.f : 1.f;
        out[g * 128 + j] = __float2bfloat16_rn(v[e] * s * 0.08838834764831845f);
    }
}

int grid_for(size_t n) { return int(std::min<size_t>((n + 255) / 256, 4096)); }

#include "pplx_embed_kernels.inc"

size_t host_mem_available() {
    std::ifstream mi("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    while (mi >> key >> kb) {
        if (key == "MemAvailable:") return kb << 10;
        mi.ignore(1 << 16, '\n');
    }
    return size_t(1) << 50;
}

struct Buf {
    float * p = nullptr;
    size_t cap = 0;
    float * get(size_t n) {
        if (n > cap) {
            if (p) cudaFree(p);
            p = nullptr;
            cap = 0;  // a failed allocation leaves no buffer, not a null one that a smaller request would write through
            ck(cudaMalloc(&p, n * sizeof(float)), "allocate activations");
            cap = n;
        }
        return p;
    }
    ~Buf() { if (p) cudaFree(p); }
};

// a fused projection of the fast mode: resident BF16, resident FP8, or resident quantized parts decoded to BF16 before GEMM
struct FMat {
    __nv_bfloat16 * bf16 = nullptr;
    uint8_t * fp8 = nullptr;
    float * fp8_sc = nullptr;
    uint8_t * mx_sc = nullptr;  // Blackwell MXFP8 UE8M0 128x4 swizzled block-32 scales (when non-null)
    struct Part { uint32_t type; const uint8_t * data; int rows; const void * scales = nullptr; };  // Q8_0, TQ4 (300), I8H (scales) or BF16
    std::vector<Part> q8;  // quantized (or mixed) parts, decoded into the scratch before the GEMM
    int rows = 0, cols = 0;
    struct Lora { int row0 = 0, rows = 0, rank = 0; const __nv_bfloat16 * a = nullptr, * b = nullptr; };  // a tqSense add-on of a part
    std::vector<Lora> lora;
};
// fast mode: one BF16 matrix per fused projection. Full attention: in = [q+gate | k | v]; GDN: in = [qkv | z | a | b].
struct FastLayer {
    bool full = false;
    int rin = 0;  // rows of `in`
    FMat in, out, gu, down;
    float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *ssm_a = nullptr, *dt_bias = nullptr, *conv = nullptr, *ssm_norm = nullptr;
};

struct Layer {
    bool full = false;
    float *attn_norm = nullptr, *post_norm = nullptr, *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
    float *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *wqkv = nullptr, *wz = nullptr, *walpha = nullptr, *wbeta = nullptr, *wout = nullptr;
    float *ssm_a = nullptr, *dt_bias = nullptr, *conv = nullptr, *ssm_norm = nullptr;
};

class Embedder final : public PplxEmbedder {
public:
    Embedder(const std::string & path, int device, Mode mode, const TqSenseEmbed * ts, const PplxEmbedOptions * opts)
        : bf16_(mode == Mode::bf16_products), fast_(mode == Mode::fast) {
        ck(cudaSetDevice(device), "set device");
        if (opts && fast_ && !opts->exact && opts->prefill_fp8 == 1) {
            if (tqllm_cuda::Fp8Gemm::supported()) fp8_ = true;
            else std::fprintf(stderr, "tqllm: embed --prefill-fp8 needs FP8 tensor cores (sm_89+); BF16 prefill\n");
        }
        const auto f = gguf_open(path);
        std::string X;  // where the pooling metadata lives: pplx.*, or tqsense.<mode>.pplx.*
        if (ts) {
            for (auto & m : tqsense_modes(f))
                if (m.name == ts->mode) mode_ = std::move(m);
            if (mode_.name.empty() || mode_.kind != "embedding")
                throw std::runtime_error("pplx embed: " + path + " has no embedding mode " + ts->mode);
            if (!fast_) throw std::runtime_error("pplx embed: a tqSense embedding mode runs in the fast mode only");
            shared_ = ts->shared;
            tqs_ = true;
            tiled_ = true;  // the qwen35 GGUF base keeps the GDN value heads tiled (llama.cpp's layout)
            X = mode_.key("");
        }
        if (!f.has(X + "pplx.embedding_length")) throw std::runtime_error("not a contextual embedding GGUF (no pplx.* metadata): " + path);
        if (f.has(X + "pplx.attention_causal") && f.num(X + "pplx.attention_causal") != 0)
            throw std::runtime_error("pplx embed: causal attention is not implemented (pplx.attention_causal)");
        const std::string A = "qwen35.";
        L_ = int(f.num(A + "block_count")); H_ = int(f.num(A + "embedding_length")); I_ = int(f.num(A + "feed_forward_length"));
        nh_ = int(f.num(A + "attention.head_count")); nkv_ = int(f.num(A + "attention.head_count_kv"));
        hd_ = int(f.num(A + "attention.key_length")); rot_ = int(f.num(A + "rope.dimension_count"));
        eps_ = float(f.num(A + "attention.layer_norm_rms_epsilon"));
        conv_k_ = int(f.num(A + "ssm.conv_kernel")); dv_ = int(f.num(A + "ssm.state_size"));
        gh_ = int(f.num(A + "ssm.group_count")); vh_ = int(f.num(A + "ssm.time_step_rank")); dk_ = dv_;
        if (vh_ % gh_) throw std::runtime_error("pplx embed: GDN value heads are not a multiple of the key heads");
        if (dk_ != 128) throw std::runtime_error("pplx embed: GDN head dim " + std::to_string(dk_) + " (128 implemented)");
        const int interval = int(f.num(A + "full_attention_interval"));
        ctx_ = size_t(f.num(A + "context_length"));
        dim_ = int(f.num(X + "pplx.embedding_length"));
        prompt_.document_prefix = f.str(X + "pplx.document_prefix");
        prompt_.boundary_marker = f.str(X + "pplx.boundary_marker");
        prompt_.query_prefix_id = uint32_t(f.num(X + "pplx.query_prefix_token_id"));
        const double theta = f.num(A + "rope.freq_base");
        std::vector<float> inv(rot_ / 2);
        for (int i = 0; i < rot_ / 2; ++i) inv[i] = float(1.0 / std::pow(theta, double(2 * i) / rot_));
        inv_freq_ = upload(inv);

        const std::string embd_name = "token_embd.weight";  // a named string: no -Wdangling-reference on te
        const auto & te = tensor(f, embd_name);
        if ((te.type != kBF16 && te.type != kF32 && te.type != kQ8) || te.ne[0] != uint64_t(H_))
            throw std::runtime_error("pplx embed: token_embd must be BF16, F32 or Q8_0 [H, vocab]");
        if (te.type == kQ8 && !fast_) throw std::runtime_error("pplx embed: a Q8_0 model runs in the fast mode only");
        embed_f32_ = te.type == kF32;
        embed_q8_ = te.type == kQ8;
        vocab_ = te.ne[1];
        WeightView tv;
        if (shared_ && te.type == kQ8 && shared_(embd_name, tv) && tv.kind == WeightView::Q8_0 && tv.cols == H_ && uint64_t(tv.rows) == vocab_) {
            embed_ = const_cast<void *>(tv.data);  // the chat engine's table, read in place
            embed_owned_ = false;
        } else {
            const auto raw = f.read(te);
            ck(cudaMalloc(&embed_, raw.size()), "allocate the token embedding");
            ck(cudaMemcpy(embed_, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload the token embedding");
        }
        if (tqs_ && mode_.lora.count(embd_name)) {  // the mode's token-table add-on: row id += B[id] A
            const LoraTensor t = tqsense_lora(f, mode_, embd_name);
            tok_r_ = t.rank;
            tok_a_ = upload_bf16(t.a);
            tok_b_ = upload_bf16(t.b);
        }
        output_norm_ = weight(f, "output_norm.weight", {uint64_t(H_)});
        proj_ = weight(f, "contextual.projection.weight", {uint64_t(H_), uint64_t(dim_)});
        ck(cublasCreate(&blas_), "cublasCreate");
        ck(cublasSetMathMode(blas_, CUBLAS_PEDANTIC_MATH), "cuBLAS FP32 math");
        // the kernels launch on the calling thread's default stream (built with per-thread default streams); cuBLAS on its
        // NULL stream would use the legacy stream, which synchronises with it and serialises embedders on other threads
        ck(cublasSetStream(blas_, cudaStreamPerThread), "cuBLAS stream");
        if (fast_) { load_fast(f, interval); return; }
        layers_.resize(L_);
        for (int l = 0; l < L_; ++l) {
            auto & y = layers_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            y.full = (l + 1) % interval == 0;
            const uint64_t H = H_, I = I_;
            y.attn_norm = weight(f, p + "attn_norm.weight", {H});
            y.post_norm = weight(f, p + "post_attention_norm.weight", {H});
            y.ffn_gate = mat(f, p + "ffn_gate.weight", {H, I});
            y.ffn_up = mat(f, p + "ffn_up.weight", {H, I});
            y.ffn_down = mat(f, p + "ffn_down.weight", {I, H});
            if (y.full) {
                y.wq = mat(f, p + "attn_q.weight", {H, uint64_t(2 * nh_ * hd_)});
                y.wk = mat(f, p + "attn_k.weight", {H, uint64_t(nkv_ * hd_)});
                y.wv = mat(f, p + "attn_v.weight", {H, uint64_t(nkv_ * hd_)});
                y.wo = mat(f, p + "attn_output.weight", {uint64_t(nh_ * hd_), H});
                y.q_norm = weight(f, p + "attn_q_norm.weight", {uint64_t(hd_)});
                y.k_norm = weight(f, p + "attn_k_norm.weight", {uint64_t(hd_)});
            } else {
                const uint64_t C = 2 * gh_ * dk_ + vh_ * dv_, V = uint64_t(vh_) * dv_;
                y.wqkv = mat(f, p + "attn_qkv.weight", {H, C});
                y.wz = mat(f, p + "attn_gate.weight", {H, V});
                y.walpha = mat(f, p + "ssm_alpha.weight", {H, uint64_t(vh_)});
                y.wbeta = mat(f, p + "ssm_beta.weight", {H, uint64_t(vh_)});
                y.wout = mat(f, p + "ssm_out.weight", {V, H});
                y.ssm_a = weight(f, p + "ssm_a", {uint64_t(vh_)});
                y.dt_bias = weight(f, p + "ssm_dt.bias", {uint64_t(vh_)});
                y.conv = weight(f, p + "ssm_conv1d.weight", {uint64_t(conv_k_), C});
                y.ssm_norm = weight(f, p + "ssm_norm.weight", {uint64_t(dv_)});
            }
        }
    }
    ~Embedder() override {
        if (blas_) cublasDestroy(blas_);
        if (blas_fast_) cublasDestroy(blas_fast_);
        if (blas_lt_) cublasLtDestroy(blas_lt_);
        for (void * p : {static_cast<void *>(conv_zero_), static_cast<void *>(gdn_zero_), static_cast<void *>(dconst_),
                         static_cast<void *>(lt_ws_), static_cast<void *>(wq_), static_cast<void *>(rowidx_)})
            if (p) cudaFree(p);
        for (int j = 0; j < kSide; ++j) {
            if (conv_scratch_[j]) cudaFree(conv_scratch_[j]);
            if (gdn_scratch_[j]) cudaFree(gdn_scratch_[j]);
            if (side_[j]) cudaStreamDestroy(side_[j]);
            if (joined_[j]) cudaEventDestroy(joined_[j]);
        }
        if (forked_) cudaEventDestroy(forked_);
        for (auto * p : owned_) cudaFree(p);
        if (embed_ && embed_owned_) cudaFree(embed_);
    }

    const EmbedPrompt & prompt() const override { return prompt_; }
    int dim() const override { return dim_; }
    size_t max_tokens() const override { return ctx_; }

    std::vector<float> embed(const EmbedInput & in, std::vector<std::vector<float>> * layers) override {
        if (fast_) return std::move(forward_fast({&in}, layers)[0]);
        const size_t n = in.ids.size(), m = in.spans.size();
        if (n == 0 || m == 0) throw std::runtime_error("pplx embed: empty input");
        if (n > ctx_) throw std::runtime_error("pplx embed: " + std::to_string(n) + " tokens, the model takes " + std::to_string(ctx_));
        for (auto id : in.ids) if (id >= vocab_) throw std::runtime_error("pplx embed: token id out of range");
        for (auto [b, e] : in.spans) if (b >= e || e > n) throw std::runtime_error("pplx embed: bad span");
        const int H = H_;
        uint32_t * ids = reinterpret_cast<uint32_t *>(ids_.get((n + 2 * m + 1)));
        ck(cudaMemcpy(ids, in.ids.data(), n * 4, cudaMemcpyHostToDevice), "upload ids");
        uint32_t * spans = ids + n;
        ck(cudaMemcpy(spans, in.spans.data(), m * 8, cudaMemcpyHostToDevice), "upload spans");
        float * x = x_.get(n * H), * h = h_.get(n * H), * y = y_.get(n * H);
        k_embed<<<unsigned(n), 256>>>(embed_, embed_f32_, ids, x, H);
        ck(cudaGetLastError(), "embed");
        if (layers) layers->clear();
        for (const auto & ly : layers_) {
            k_rmsnorm<<<unsigned(n), 256>>>(x, ly.attn_norm, h, H, eps_);
            if (ly.full) attention(ly, h, y, n); else gdn(ly, h, y, n);
            k_add<<<grid_for(n * H), 256>>>(x, y, n * H);
            k_rmsnorm<<<unsigned(n), 256>>>(x, ly.post_norm, h, H, eps_);
            float * g = a_.get(n * I_), * u = b_.get(n * I_);
            gemm(h, ly.ffn_gate, g, n, H, I_);
            gemm(h, ly.ffn_up, u, n, H, I_);
            k_silu_mul<<<grid_for(n * I_), 256>>>(g, u, n * I_);
            gemm(g, ly.ffn_down, y, n, I_, H);
            k_add<<<grid_for(n * H), 256>>>(x, y, n * H);
            ck(cudaGetLastError(), "layer");
            if (layers) layers->push_back(download(x, n * H));
        }
        k_rmsnorm<<<unsigned(n), 256>>>(x, output_norm_, h, H, eps_);
        if (layers) layers->push_back(download(h, n * H));
        float * pooled = pool_.get(m * H);
        k_pool<<<dim3(unsigned(m), unsigned((H + 255) / 256)), 256>>>(h, spans, pooled, H);
        float * out = out_.get(m * dim_);
        gemm(pooled, proj_, out, m, H, dim_);
        ck(cudaGetLastError(), "pool");
        return download(out, m * size_t(dim_));
    }

    std::vector<std::vector<float>> embed_many(const std::vector<EmbedInput> & in) override {
        if (!fast_) return PplxEmbedder::embed_many(in);
        // first-fit decreasing by length into passes of at most pass_tokens_ (one longer input runs alone): fewer, fuller
        // passes than packing in arrival order (50 gate docs at 12K: 21 passes, none single, vs 26 with 7 single)
        std::vector<size_t> order(in.size());
        for (size_t i = 0; i < in.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return in[a].ids.size() > in[b].ids.size(); });
        std::vector<std::pair<size_t, std::vector<size_t>>> bins;  // tokens, inputs
        for (size_t i : order) {
            auto it = std::find_if(bins.begin(), bins.end(), [&](const auto & b) { return b.first + in[i].ids.size() <= pass_tokens_; });
            if (it == bins.end()) bins.push_back({in[i].ids.size(), {i}});
            else { it->first += in[i].ids.size(); it->second.push_back(i); }
        }
        std::vector<std::vector<float>> out(in.size());
        for (const auto & b : bins) {
            std::vector<const EmbedInput *> p;
            for (size_t i : b.second) p.push_back(&in[i]);
            auto v = forward_fast(p, nullptr);
            for (size_t k = 0; k < b.second.size(); ++k) out[b.second[k]] = std::move(v[k]);
        }
        return out;
    }

private:
    void check_input(const EmbedInput & in) const {
        const size_t n = in.ids.size();
        if (n == 0 || in.spans.empty()) throw std::runtime_error("pplx embed: empty input");
        if (n > ctx_) throw std::runtime_error("pplx embed: " + std::to_string(n) + " tokens, the model takes " + std::to_string(ctx_));
        for (auto id : in.ids) if (id >= vocab_) throw std::runtime_error("pplx embed: token id out of range");
        for (auto [b, e] : in.spans) if (b >= e || e > n) throw std::runtime_error("pplx embed: bad span");
    }

    // ---- fast mode -------------------------------------------------------------------------------------------------
    void load_fast(const GgufFile & f, int interval) {
        ck(cublasCreate(&blas_fast_), "cublasCreate");
        ck(cublasSetStream(blas_fast_, cudaStreamPerThread), "cuBLAS stream");
        lt_ws_bytes_ = size_t(32) << 20;
        if (cudaMalloc(&lt_ws_, lt_ws_bytes_) == cudaSuccess) {
            cublasSetWorkspace(blas_fast_, lt_ws_, lt_ws_bytes_);
        } else {
            cudaGetLastError();
            lt_ws_ = nullptr;
            lt_ws_bytes_ = 0;
        }
        ck(cublasLtCreate(&blas_lt_), "cublasLtCreate");

        const uint64_t H = H_, I = I_;
        const int qd = nh_ * hd_, kd = nkv_ * hd_, C = 2 * gh_ * dk_ + vh_ * dv_, V = vh_ * dv_;
        // Estimate resident BF16 projection footprint to decide whether to promote Q8_0/I8H weights once at load time.
        size_t bf16_total = 0;
        size_t max_mat_elems = 0;
        for (int l = 0; l < L_; ++l) {
            const bool full = (l + 1) % interval == 0;
            const size_t rin = full ? size_t(2 * qd + 2 * kd) : size_t(C + V + 2 * vh_);
            const size_t rout = full ? size_t(qd) : size_t(V);
            const size_t elems[4] = {rin * H, H * rout, 2 * I * H, H * I};
            for (size_t e : elems) {
                bf16_total += e * 2;
                max_mat_elems = std::max(max_mat_elems, e);
            }
        }
        int integrated = 0, cc_major = 0;
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
        auto free_now = [&] { return integrated ? std::min(host_mem_available(), vram_room_bytes()) : driver_free_bytes(); };
        const size_t avail = free_now();
        const size_t reserve = tqs_ ? (size_t(16) << 30) : (size_t(5) << 30);
        const bool promote_bf16 = !fp8_ && (avail >= bf16_total + reserve);
        const bool promote_fp8 = fp8_ && (avail >= bf16_total / 2 + reserve);
#if CUDART_VERSION >= 12080
        mxfp8_ = promote_fp8 && (cc_major >= 12);
#endif

        // Temporary staging buffers used only during load-time promotion (freed before returning).
        uint8_t * tmp_raw = nullptr;
        size_t tmp_raw_cap = 0;
        __nv_bfloat16 * tmp_bf16 = nullptr;
        if (promote_fp8) ck(cudaMalloc(&tmp_bf16, max_mat_elems * 2), "FP8 load staging");
        auto stage_raw = [&](const auto & raw) -> uint8_t * {
            if (raw.size() > tmp_raw_cap) {
                if (tmp_raw) cudaFree(tmp_raw);
                tmp_raw = nullptr;
                tmp_raw_cap = 0;
                ck(cudaMalloc(&tmp_raw, raw.size()), "stage quantized weights");
                tmp_raw_cap = raw.size();
            }
            ck(cudaMemcpy(tmp_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload quantized weights");
            return tmp_raw;
        };

        auto cat = [&](std::initializer_list<std::pair<std::string, std::vector<uint64_t>>> parts, bool allow_fp8 = true) {
            FMat mtx;
            for (const auto & [name, ne] : parts) {
                const auto & t = tensor(f, name);
                if (t.ne != ne) throw std::runtime_error("pplx embed: " + name + " has shape " + gguf_shape_string(t));
                mtx.cols = int(ne[0]);
                if (tqs_ && mode_.lora.count(name)) {
                    const LoraTensor lt = tqsense_lora(f, mode_, name);
                    mtx.lora.push_back({mtx.rows, lt.rows, lt.rank, upload_bf16(lt.a), upload_bf16(lt.b)});
                    lora_rmax_ = std::max(lora_rmax_, lt.rank);
                }
                mtx.rows += int(ne[1]);
            }
            const bool can_fp8 = promote_fp8 && allow_fp8 && (mtx.rows % 16 == 0) && (mtx.cols % 16 == 0);
            const bool can_res_bf16 = promote_bf16 || (promote_fp8 && !can_fp8);
            if (can_res_bf16 || can_fp8) {
                __nv_bfloat16 * dst_mat = nullptr;
                if (can_fp8) {
                    dst_mat = tmp_bf16;
                } else {
                    ck(cudaMalloc(&dst_mat, size_t(mtx.rows) * mtx.cols * 2), "allocate resident BF16 weights");
                    owned_.push_back(reinterpret_cast<float *>(dst_mat));
                }
                int r0 = 0;
                for (const auto & [name, ne] : parts) {
                    const auto & t = tensor(f, name);
                    const int prows = int(ne[1]);
                    const size_t n = size_t(prows) * mtx.cols;
                    __nv_bfloat16 * dst = dst_mat + size_t(r0) * mtx.cols;
                    WeightView v;
                    if (shared_ && t.type == kQ8 && shared_(name, v) && v.rows == prows && v.cols == mtx.cols && v.kind != WeightView::None) {
                        if (v.kind == WeightView::I8H)
                            k_i8h_to_bf16_vec<<<grid_for(n / 8), 256>>>(static_cast<const int8_t *>(v.data), static_cast<const __half *>(v.scales), n / 8, dst);
                        else
                            k_q8_0_to_bf16_vec<<<grid_for(n / 8), 256>>>(static_cast<const uint8_t *>(v.data), n / 8, dst);
                        ++shared_parts_;
                    } else if (t.type == kQ8) {
                        const uint8_t * d = stage_raw(f.read(t));
                        k_q8_0_to_bf16_vec<<<grid_for(n / 8), 256>>>(d, n / 8, dst);
                        ck(cudaDeviceSynchronize(), "promote Q8_0");
                    } else if (t.type == kTQ4) {
                        const uint8_t * d = stage_raw(f.read(t));
                        k_tq4_unrot<<<unsigned((n / 128 * 32 + 255) / 256), 256>>>(d, n / 128, dst);
                        ck(cudaDeviceSynchronize(), "promote TQ4");
                    } else {
                        const auto hv = host(f, name, ne);
                        std::vector<uint16_t> b(hv.size());
                        for (size_t i = 0; i < hv.size(); ++i) {
                            uint32_t u; std::memcpy(&u, &hv[i], 4);
                            b[i] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                        }
                        ck(cudaMemcpy(dst, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "upload BF16 part");
                    }
                    r0 += prows;
                }
                if (can_fp8) {
                    const size_t total = size_t(mtx.rows) * mtx.cols;
                    ck(cudaMalloc(&mtx.fp8, total), "allocate resident FP8 weights");
                    owned_.push_back(reinterpret_cast<float *>(mtx.fp8));
                    if (mxfp8_ && (mtx.cols % 32 == 0)) {
                        const size_t sb = mxfp8_scale_bytes(mtx.rows, mtx.cols);
                        ck(cudaMalloc(&mtx.mx_sc, sb), "allocate MXFP8 scales");
                        ck(cudaMemset(mtx.mx_sc, 127, sb), "init MXFP8 scales");
                        owned_.push_back(reinterpret_cast<float *>(mtx.mx_sc));
                        const size_t nblk = size_t(mtx.rows) * size_t(mtx.cols >> 5);
                        k_bf16_to_mxfp8_swiz<<<unsigned((nblk + 7) / 8), 256>>>(dst_mat, mtx.rows, mtx.cols, mtx.fp8, mtx.mx_sc);
                    } else {
                        ck(cudaMalloc(&mtx.fp8_sc, size_t(mtx.rows) * 4), "allocate FP8 scales");
                        owned_.push_back(mtx.fp8_sc);
                        k_bf16_to_fp8_rows<<<unsigned(mtx.rows), 256>>>(dst_mat, mtx.cols, mtx.fp8, mtx.fp8_sc);
                    }
                    ck(cudaDeviceSynchronize(), "quantize FP8 weights");
                } else {
                    mtx.bf16 = dst_mat;
                }
                return mtx;
            }
            // Fallback (tight VRAM): keep quantized parts on device and decode with vectorized kernels before each GEMM.
            std::vector<float> all;
            for (const auto & [name, ne] : parts) {
                const auto & t = tensor(f, name);
                WeightView v;
                if (shared_ && t.type == kQ8 && shared_(name, v) && v.rows == int(ne[1]) && v.cols == int(ne[0]) && v.kind != WeightView::None) {
                    mtx.q8.push_back({v.kind == WeightView::I8H ? kI8H : kQ8, static_cast<const uint8_t *>(v.data), int(ne[1]), v.scales});
                    ++shared_parts_;
                } else if (t.type == kQ8 || t.type == kTQ4) {
                    const auto raw = f.read(t);
                    uint8_t * d = nullptr;
                    ck(cudaMalloc(&d, raw.size()), "allocate quantized weights");
                    ck(cudaMemcpy(d, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload quantized weights");
                    owned_.push_back(reinterpret_cast<float *>(d));
                    mtx.q8.push_back({t.type, d, int(ne[1])});
                } else {
                    auto hv = host(f, name, ne);
                    mtx.q8.push_back({kBF16, nullptr, int(ne[1])});
                    all.insert(all.end(), hv.begin(), hv.end());
                }
            }
            const bool quantized = std::any_of(mtx.q8.begin(), mtx.q8.end(), [](const FMat::Part & p) { return p.type != kBF16; });
            if (quantized) {
                size_t at = 0;
                for (auto & p : mtx.q8)
                    if (p.type == kBF16) {
                        const size_t n = size_t(p.rows) * mtx.cols;
                        p.data = reinterpret_cast<const uint8_t *>(upload_bf16(std::vector<float>(all.begin() + at, all.begin() + at + n)));
                        at += n;
                    }
                for (const auto & p : mtx.q8) q8_rows_ = std::max(q8_rows_, p.rows);
                q8_elems_ = std::max(q8_elems_, size_t(mtx.rows) * mtx.cols);
                return mtx;
            }
            mtx.q8.clear();
            mtx.bf16 = upload_bf16(all);
            return mtx;
        };
        fast_layers_.resize(L_);
        for (int l = 0; l < L_; ++l) {
            auto & y = fast_layers_[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool edge = (l == 0 || l == L_ - 1);
            y.full = (l + 1) % interval == 0;
            y.attn_norm = weight(f, p + "attn_norm.weight", {H});
            y.post_norm = weight(f, p + "post_attention_norm.weight", {H});
            y.gu = cat({{p + "ffn_gate.weight", {H, I}}, {p + "ffn_up.weight", {H, I}}}, !edge);
            y.down = cat({{p + "ffn_down.weight", {I, H}}}, false);
            if (y.full) {
                y.rin = 2 * qd + 2 * kd;
                y.in = cat({{p + "attn_q.weight", {H, uint64_t(2 * qd)}}, {p + "attn_k.weight", {H, uint64_t(kd)}},
                            {p + "attn_v.weight", {H, uint64_t(kd)}}}, !edge);
                y.out = cat({{p + "attn_output.weight", {uint64_t(qd), H}}}, false);
                y.q_norm = weight(f, p + "attn_q_norm.weight", {uint64_t(hd_)});
                y.k_norm = weight(f, p + "attn_k_norm.weight", {uint64_t(hd_)});
            } else {
                y.rin = C + V + 2 * vh_;
                y.in = cat({{p + "attn_qkv.weight", {H, uint64_t(C)}}, {p + "attn_gate.weight", {H, uint64_t(V)}},
                            {p + "ssm_alpha.weight", {H, uint64_t(vh_)}}, {p + "ssm_beta.weight", {H, uint64_t(vh_)}}}, !edge);
                y.out = cat({{p + "ssm_out.weight", {uint64_t(V), H}}}, false);
                y.ssm_a = weight(f, p + "ssm_a", {uint64_t(vh_)});
                y.dt_bias = weight(f, p + "ssm_dt.bias", {uint64_t(vh_)});
                y.conv = weight(f, p + "ssm_conv1d.weight", {uint64_t(conv_k_), uint64_t(C)});
                y.ssm_norm = weight(f, p + "ssm_norm.weight", {uint64_t(dv_)});
            }
        }
        if (tmp_raw) cudaFree(tmp_raw);
        if (tmp_bf16) cudaFree(tmp_bf16);
        if (conv_k_ != 4) throw std::runtime_error("pplx embed: the fast path's conv kernel is 4 taps");
        if (q8_elems_) ck(cudaMalloc(&wq_, q8_elems_ * 2), "Q8_0 dequantization scratch");

        const size_t avail_after = free_now();
        pass_tokens_ = (!tqs_ && avail_after >= (size_t(6) << 30)) ? size_t(24576) : size_t(12288);
        std::fprintf(stderr, "tqllm: pplx embed: %s weights (%.2f GB), pass_tokens=%zu\n",
                     mxfp8_ ? "resident MXFP8 (inexact, block-32)" : promote_fp8 ? "resident FP8 (inexact)" : promote_bf16 ? "resident BF16" : "quantized (vectorized dequant)",
                     double(promote_fp8 ? bf16_total / 2 : bf16_total) / 1e9, pass_tokens_);
        if (tqs_)
            std::fprintf(stderr, "tqllm: tqSense mode %s: %d base matrices read in place from the chat engine, add-ons up to rank %d%s\n",
                         mode_.name.c_str(), shared_parts_, lora_rmax_, tok_r_ ? " (token table too)" : "");

        if (dv_ % gdn_chunk::DV_TILE != 0) {
            ck(cudaMalloc(&conv_zero_, size_t(3) * C * 2), "conv state"); ck(cudaMemset(conv_zero_, 0, size_t(3) * C * 2), "conv state");
            for (auto & p : conv_scratch_) ck(cudaMalloc(&p, size_t(3) * C * 2), "conv state");
            const size_t sb = size_t(vh_) * dk_ * dv_ * 4;
            ck(cudaMalloc(&gdn_zero_, sb), "gdn state"); ck(cudaMemset(gdn_zero_, 0, sb), "gdn state");
            for (auto & p : gdn_scratch_) ck(cudaMalloc(&p, sb), "gdn state");
            for (int j = 0; j < kSide; ++j) {
                ck(cudaStreamCreateWithFlags(&side_[j], cudaStreamNonBlocking), "segment streams");
                ck(cudaEventCreateWithFlags(&joined_[j], cudaEventDisableTiming), "segment events");
            }
            ck(cudaEventCreateWithFlags(&forked_, cudaEventDisableTiming), "segment events");
        }
        const int consts[2] = {0, 1};
        ck(cudaMalloc(&dconst_, sizeof consts), "constants");
        ck(cudaMemcpy(dconst_, consts, sizeof consts, cudaMemcpyHostToDevice), "constants");
        theta_ = float(f.num("qwen35.rope.freq_base"));
    }
    __nv_bfloat16 * upload_bf16(const std::vector<float> & v) {
        std::vector<uint16_t> b(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            uint32_t u; std::memcpy(&u, &v[i], 4);
            b[i] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        __nv_bfloat16 * d = nullptr;
        ck(cudaMalloc(&d, b.size() * 2), "allocate BF16 weights");
        ck(cudaMemcpy(d, b.data(), b.size() * 2, cudaMemcpyHostToDevice), "upload BF16 weights");
        owned_.push_back(reinterpret_cast<float *>(d));
        return d;
    }
    const __nv_bfloat16 * wget_bf16(const FMat & m) {
        if (m.bf16) return m.bf16;
        int r0 = 0;
        for (const auto & p : m.q8) {
            __nv_bfloat16 * dst = wq_ + size_t(r0) * m.cols;
            const size_t n = size_t(p.rows) * m.cols;
            if (p.type == kQ8) k_q8_0_to_bf16_vec<<<grid_for(n / 8), 256>>>(p.data, n / 8, dst);
            else if (p.type == kI8H) k_i8h_to_bf16_vec<<<grid_for(n / 8), 256>>>(reinterpret_cast<const int8_t *>(p.data), static_cast<const __half *>(p.scales), n / 8, dst);
            else if (p.type == kTQ4) k_tq4_unrot<<<unsigned((n / 128 * 32 + 255) / 256), 256>>>(p.data, n / 128, dst);
            else ck(cudaMemcpyAsync(dst, p.data, n * 2, cudaMemcpyDeviceToDevice, 0), "BF16 part");
            r0 += p.rows;
        }
        return wq_;
    }
    // FP8 E4M3 GEMM via cuBLASLt (resident E4M3 weights, per-row x per-token scales, FP16 intermediate -> BF16 output)
    void gemm_fp8(const __nv_bfloat16 * X, const FMat & M, __nv_bfloat16 * Y, size_t rows, int in, int out) {
        const int r = int(rows);
        uint8_t * x8 = reinterpret_cast<uint8_t *>(fp8_x_.get((rows * size_t(in) + 3) / 4));
        float * sx = fp8_sx_.get(rows);
        __half * yc = reinterpret_cast<__half *>(fp8_c_.get((rows * size_t(out) + 1) / 2));
        k_bf16_to_fp8_rows<<<unsigned(r), 256>>>(X, in, x8, sx);

        cublasLtMatmulDesc_t op;
        ck(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "fp8 desc");
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "fp8 transa");
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "fp8 transb");
        cublasLtMatrixLayout_t la, lb, lc;
        ck(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, in, out, in), "fp8 la");
        ck(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, in, r, in), "fp8 lb");
        ck(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, out, r, out), "fp8 lc");

        const int rb = (r <= 256) ? 256 : (r <= 1024) ? 1024 : (r <= 4096) ? 4096 : 16384;
        const auto key = std::make_tuple(out, in, rb);
        auto it = fp8_algos_.find(key);
        const float alpha = 1.f / (kFp8Max * kFp8Max), beta = 0.f;
        auto pick_algo = [&]() {
            cublasLtMatmulPreference_t pref;
            ck(cublasLtMatmulPreferenceCreate(&pref), "fp8 pref");
            ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes_, sizeof(lt_ws_bytes_)), "fp8 ws");
            cublasLtMatmulHeuristicResult_t h[8]{};
            int nh = 0;
            ck(cublasLtMatmulAlgoGetHeuristic(blas_lt_, op, la, lb, lc, lc, pref, 8, h, &nh), "fp8 heuristic");
            cublasLtMatmulPreferenceDestroy(pref);
            if (!nh) throw std::runtime_error("pplx embed: no cuBLASLt FP8 algorithm for shape");
            int best = 0;
            if (nh > 1) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float best_ms = 1e30f;
                for (int i = 0; i < nh; ++i) {
                    if (cublasLtMatmul(blas_lt_, op, &alpha, M.fp8, la, x8, lb, &beta, yc, lc, yc, lc, &h[i].algo, lt_ws_, lt_ws_bytes_, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, cudaStreamPerThread);
                    const bool ok = cublasLtMatmul(blas_lt_, op, &alpha, M.fp8, la, x8, lb, &beta, yc, lc, yc, lc, &h[i].algo, lt_ws_, lt_ws_bytes_, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS;
                    cudaEventRecord(e1, cudaStreamPerThread);
                    cudaEventSynchronize(e1);
                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ok && ms < best_ms) best_ms = ms, best = i;
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            return h[best].algo;
        };
        if (it == fp8_algos_.end()) it = fp8_algos_.emplace(key, pick_algo()).first;
        if (cublasLtMatmul(blas_lt_, op, &alpha, M.fp8, la, x8, lb, &beta, yc, lc, yc, lc, &it->second, lt_ws_, lt_ws_bytes_, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS) {
            it->second = pick_algo();
            ck(cublasLtMatmul(blas_lt_, op, &alpha, M.fp8, la, x8, lb, &beta, yc, lc, yc, lc, &it->second, lt_ws_, lt_ws_bytes_, cudaStreamPerThread), "fp8 matmul");
        }
        cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatmulDescDestroy(op);

        const int gx = ((out & 7) == 0) ? ((out >> 3) + 255) / 256 : (out + 255) / 256;
        for (int t0 = 0; t0 < r; t0 += int(kGridY)) {
            const int nt = std::min(int(kGridY), r - t0);
            k_fp8_h_to_bf16_scaled_vec<<<dim3(unsigned(gx), unsigned(nt)), 256>>>(
                yc + size_t(t0) * out, Y + size_t(t0) * out, nt, out, M.fp8_sc, sx + t0, kFp8Max * kFp8Max);
        }
    }
#if CUDART_VERSION >= 12080
    // Blackwell native MXFP8 (block-32 UE8M0) GEMM via cuBLASLt -> direct BF16 output (zero post-scaling kernel).
    void gemm_mxfp8(const __nv_bfloat16 * X, const FMat & M, __nv_bfloat16 * Y, size_t rows, int in, int out) {
        const int r = int(rows);
        uint8_t * x8 = reinterpret_cast<uint8_t *>(fp8_x_.get((rows * size_t(in) + 3) / 4));
        const size_t sb_bytes = mxfp8_scale_bytes(r, in);
        uint8_t * sx = reinterpret_cast<uint8_t *>(fp8_sx_.get((sb_bytes + 3) / 4));
        if ((r & 127) != 0) {
            const size_t tile_bytes = size_t(((in >> 5) + 3) >> 2) * 512;
            ck(cudaMemsetAsync(sx + size_t(r >> 7) * tile_bytes, 127, tile_bytes, 0), "init MXFP8 tail scales");
        }
        const size_t nblk = rows * size_t(in >> 5);
        k_bf16_to_mxfp8_swiz<<<unsigned((nblk + 7) / 8), 256>>>(X, r, in, x8, sx);

        cublasLtMatmulDesc_t op;
        ck(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "mxfp8 desc");
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "mxfp8 ta");
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "mxfp8 tb");
        const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)), "mxfp8 asm");
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)), "mxfp8 bsm");
        const void * sa = M.mx_sc;
        const void * sb = sx;
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)), "mxfp8 asp");
        ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)), "mxfp8 bsp");
        cublasLtMatrixLayout_t la, lb, lc;
        ck(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, in, out, in), "mxfp8 la");
        ck(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, in, r, in), "mxfp8 lb");
        ck(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, out, r, out), "mxfp8 lc");

        const int rb = (r <= 256) ? 256 : (r <= 1024) ? 1024 : (r <= 4096) ? 4096 : 16384;
        const auto key = std::make_tuple(out, in, rb);
        auto it = fp8_algos_.find(key);
        const float one = 1.f, zero = 0.f;
        auto pick_algo = [&]() {
            cublasLtMatmulPreference_t pref;
            ck(cublasLtMatmulPreferenceCreate(&pref), "mxfp8 pref");
            ck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes_, sizeof(lt_ws_bytes_)), "mxfp8 ws");
            cublasLtMatmulHeuristicResult_t h[16]{};
            int nh = 0;
            ck(cublasLtMatmulAlgoGetHeuristic(blas_lt_, op, la, lb, lc, lc, pref, 16, h, &nh), "mxfp8 heuristic");
            cublasLtMatmulPreferenceDestroy(pref);
            if (!nh) throw std::runtime_error("pplx embed: no cuBLASLt MXFP8 algorithm for shape");
            int best = 0;
            if (nh > 1) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float best_ms = 1e30f;
                for (int i = 0; i < nh; ++i) {
                    if (cublasLtMatmul(blas_lt_, op, &one, M.fp8, la, x8, lb, &zero, Y, lc, Y, lc, &h[i].algo, lt_ws_, lt_ws_bytes_, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, cudaStreamPerThread);
                    const bool ok = cublasLtMatmul(blas_lt_, op, &one, M.fp8, la, x8, lb, &zero, Y, lc, Y, lc, &h[i].algo, lt_ws_, lt_ws_bytes_, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS;
                    cudaEventRecord(e1, cudaStreamPerThread);
                    cudaEventSynchronize(e1);
                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ok && ms < best_ms) best_ms = ms, best = i;
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            return h[best].algo;
        };
        if (it == fp8_algos_.end()) it = fp8_algos_.emplace(key, pick_algo()).first;
        if (cublasLtMatmul(blas_lt_, op, &one, M.fp8, la, x8, lb, &zero, Y, lc, Y, lc, &it->second, lt_ws_, lt_ws_bytes_, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS) {
            it->second = pick_algo();
            ck(cublasLtMatmul(blas_lt_, op, &one, M.fp8, la, x8, lb, &zero, Y, lc, Y, lc, &it->second, lt_ws_, lt_ws_bytes_, cudaStreamPerThread), "mxfp8 matmul");
        }
        cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatmulDescDestroy(op);
    }
#endif
    // Exact BF16 GEMM via a single fixed row-invariant cuBLASLt algorithm per (out, in), falling back to cublasGemmEx.
    void gemm_bf16_lt(const __nv_bfloat16 * X, const __nv_bfloat16 * W, __nv_bfloat16 * Y, size_t rows, int in, int out) {
        static_assert(static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE) == 0u,
                      "pplx_bf16_algo_row_invariant expects CUBLASLT_REDUCTION_SCHEME_NONE == 0");
        struct LtDesc {
            cublasLtMatmulDesc_t h = nullptr;
            LtDesc() = default;
            LtDesc(const LtDesc &) = delete;
            LtDesc & operator=(const LtDesc &) = delete;
            ~LtDesc() { if (h) cublasLtMatmulDescDestroy(h); }
        };
        struct LtLayout {
            cublasLtMatrixLayout_t h = nullptr;
            LtLayout() = default;
            LtLayout(const LtLayout &) = delete;
            LtLayout & operator=(const LtLayout &) = delete;
            ~LtLayout() { if (h) cublasLtMatrixLayoutDestroy(h); }
        };
        struct LtPref {
            cublasLtMatmulPreference_t h = nullptr;
            LtPref() = default;
            LtPref(const LtPref &) = delete;
            LtPref & operator=(const LtPref &) = delete;
            ~LtPref() { if (h) cublasLtMatmulPreferenceDestroy(h); }
        };
        const int r = int(rows);
        const float one = 1.f, zero = 0.f;
        auto fallback_gemm = [&]() {
            ck(cublasGemmEx(blas_fast_, CUBLAS_OP_T, CUBLAS_OP_N, out, r, in, &one, W, CUDA_R_16BF, in,
                            X, CUDA_R_16BF, in, &zero, Y, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gemm (bf16)");
        };
        if (!blas_lt_) {
            fallback_gemm();
            return;
        }
        const auto key = std::make_pair(out, in);
        auto it = bf16_algos_.find(key);
        if (it != bf16_algos_.end() && !it->second.valid) {
            fallback_gemm();
            return;
        }
        LtDesc op;
        ck(cublasLtMatmulDescCreate(&op.h, CUBLAS_COMPUTE_32F, CUDA_R_32F), "bf16 desc");
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        ck(cublasLtMatmulDescSetAttribute(op.h, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "bf16 ta");
        ck(cublasLtMatmulDescSetAttribute(op.h, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "bf16 tb");
        LtLayout la;
        ck(cublasLtMatrixLayoutCreate(&la.h, CUDA_R_16BF, in, out, in), "bf16 la");

        auto pick_algo = [&](int out_dim, int in_dim) -> CachedAlgo {
            CachedAlgo picked{};
            const uint64_t max_ws = uint64_t(lt_ws_bytes_);
            const uint32_t red_none = CUBLASLT_REDUCTION_SCHEME_NONE;
            for (int probe_r : pplx_bf16_probe_rows()) {
                LtLayout lb_p, lc_p;
                ck(cublasLtMatrixLayoutCreate(&lb_p.h, CUDA_R_16BF, in_dim, probe_r, in_dim), "bf16 probe lb");
                ck(cublasLtMatrixLayoutCreate(&lc_p.h, CUDA_R_16BF, out_dim, probe_r, out_dim), "bf16 probe lc");
                LtPref pref;
                ck(cublasLtMatmulPreferenceCreate(&pref.h), "bf16 pref");
                ck(cublasLtMatmulPreferenceSetAttribute(pref.h, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)), "bf16 ws");
                // Soft hint only: AlgoConfigGetAttribute + pplx_bf16_algo_row_invariant enforce red_scheme == 0u.
                (void)cublasLtMatmulPreferenceSetAttribute(pref.h, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_none, sizeof(red_none));
                cublasLtMatmulHeuristicResult_t h[32]{};
                int nh = 0;
                const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(blas_lt_, op.h, la.h, lb_p.h, lc_p.h, lc_p.h, pref.h, 32, h, &nh);
                if (hst != CUBLAS_STATUS_SUCCESS || nh <= 0) continue;

                std::vector<PplxBf16AlgoCandidate> cands(static_cast<size_t>(nh));
                for (int i = 0; i < nh; ++i) {
                    if (h[i].state != CUBLAS_STATUS_SUCCESS) {
                        cands[static_cast<size_t>(i)] = PplxBf16AlgoCandidate{2, 0u, h[i].workspaceSize};
                        continue;
                    }
                    int32_t splitk = 0;
                    uint32_t red = 0;
                    size_t sz_s = 0, sz_r = 0;
                    const bool ok_s = cublasLtMatmulAlgoConfigGetAttribute(&h[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz_s) == CUBLAS_STATUS_SUCCESS && sz_s == sizeof(splitk);
                    const bool ok_r = cublasLtMatmulAlgoConfigGetAttribute(&h[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz_r) == CUBLAS_STATUS_SUCCESS && sz_r == sizeof(red);
                    cands[static_cast<size_t>(i)] = (ok_s && ok_r) ? PplxBf16AlgoCandidate{int(splitk), red, h[i].workspaceSize}
                                                      : PplxBf16AlgoCandidate{2, 0u, h[i].workspaceSize};
                }
                const int best = pplx_bf16_select_algo(cands, lt_ws_bytes_, int(pass_tokens_), [&](size_t idx, int cr) {
                    LtLayout lb_c, lc_c;
                    if (cublasLtMatrixLayoutCreate(&lb_c.h, CUDA_R_16BF, in_dim, cr, in_dim) != CUBLAS_STATUS_SUCCESS) return false;
                    if (cublasLtMatrixLayoutCreate(&lc_c.h, CUDA_R_16BF, out_dim, cr, out_dim) != CUBLAS_STATUS_SUCCESS) return false;
                    cublasLtMatmulHeuristicResult_t chk{};
                    const cublasStatus_t cst = cublasLtMatmulAlgoCheck(blas_lt_, op.h, la.h, lb_c.h, lc_c.h, lc_c.h, &h[idx].algo, &chk);
                    return cst == CUBLAS_STATUS_SUCCESS && chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= lt_ws_bytes_;
                });
                if (best >= 0) {
                    picked.algo = h[best].algo;
                    picked.valid = true;
                    break;
                }
            }
            return picked;
        };

        if (it == bf16_algos_.end()) it = bf16_algos_.emplace(key, pick_algo(out, in)).first;
        const CachedAlgo & cached = it->second;
        bool ok = false;
        if (cached.valid) {
            LtLayout lb, lc;
            ck(cublasLtMatrixLayoutCreate(&lb.h, CUDA_R_16BF, in, r, in), "bf16 lb");
            ck(cublasLtMatrixLayoutCreate(&lc.h, CUDA_R_16BF, out, r, out), "bf16 lc");
            ok = cublasLtMatmul(blas_lt_, op.h, &one, W, la.h, X, lb.h, &zero, Y, lc.h, Y, lc.h, &cached.algo,
                                lt_ws_, lt_ws_bytes_, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS;
        }
        if (!ok) fallback_gemm();
    }
    // Y[rows][out] = X W^T (exact BF16 Tensor Cores with FP32 accumulate, or MXFP8/FP8 when --exact off --prefill-fp8 on)
    void mm_bf16(const __nv_bfloat16 * X, const FMat & M, __nv_bfloat16 * Y, size_t rows, int in, int out) {
#if CUDART_VERSION >= 12080
        if (M.fp8 && M.mx_sc) {
            gemm_mxfp8(X, M, Y, rows, in, out);
        } else
#endif
        if (M.fp8) {
            gemm_fp8(X, M, Y, rows, in, out);
        } else {
            gemm_bf16_lt(X, wget_bf16(M), Y, rows, in, out);
        }
        if (M.lora.empty()) return;
        __nv_bfloat16 * t = bget(lt_, rows * size_t(lora_rmax_));
        const float one = 1.f, zero = 0.f;
        for (const auto & l : M.lora) {
            ck(cublasGemmEx(blas_fast_, CUBLAS_OP_T, CUBLAS_OP_N, l.rank, int(rows), in, &one, l.a, CUDA_R_16BF, in, X, CUDA_R_16BF, in,
                            &zero, t, CUDA_R_16BF, l.rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "add-on A x");
            ck(cublasGemmEx(blas_fast_, CUBLAS_OP_T, CUBLAS_OP_N, l.rows, int(rows), l.rank, &one, l.b, CUDA_R_16BF, l.rank, t, CUDA_R_16BF,
                            l.rank, &one, Y + l.row0, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "add-on B (A x)");
        }
    }
    __nv_bfloat16 * bget(Buf & b, size_t elems) { return reinterpret_cast<__nv_bfloat16 *>(b.get((elems + 1) / 2)); }

    // Segments: the inputs concatenated; GEMMs (BF16+FP32acc / FP8), norms, conv, GDN, RoPE and bidirectional attention all run
    // in single packed varlen launches over every segment (zero per-segment launch loops, zero stream fork/join).
    std::vector<std::vector<float>> forward_fast(const std::vector<const EmbedInput *> & ins, std::vector<std::vector<float>> * layers) {
        std::vector<size_t> off{0};
        size_t m = 0;
        for (const auto * in : ins) { check_input(*in); off.push_back(off.back() + in->ids.size()); m += in->spans.size(); }
        const size_t T = off.back();
        const size_t align = fp8_ ? size_t(16) : size_t(8);
        const size_t T_pad = (T + align - 1) & ~(align - 1);
        const int H = H_, qd = nh_ * hd_, kd = nkv_ * hd_, C = 2 * gh_ * dk_ + vh_ * dv_, V = vh_ * dv_;
        const int nsegs = int(ins.size());
        const size_t Tc = std::max(T_pad, pass_tokens_), mc = std::max<size_t>(m, 4096);

        // Pack ids, spans, cu_seqlens, per-token local positions, short/long segment ids, and bidir attention tiles in one H2D copy.
        std::vector<tqllm_cuda::BidirAttnTile> h_tiles;
        std::vector<int> h_short, h_long;
        const int g_attn = nh_ / nkv_, tile_rows = tqllm_cuda::bidir_attn_tile_rows();
        // segments over 64 tokens take the chunked GDN (m16n8 tensor cores); without them (Volta) every segment takes the
        // sequential FP32 kernel, which runs any length
        const size_t seq_gdn_max = tqllm::has_mma_m16n8() ? 64 : SIZE_MAX;
        h_tiles.reserve(size_t(nsegs) + (T * size_t(g_attn)) / tile_rows);
        for (int i = 0; i < nsegs; ++i) {
            const int s0 = int(off[i]), slen = int(off[i + 1] - off[i]);
            if (size_t(slen) <= seq_gdn_max) h_short.push_back(i);
            else h_long.push_back(i);
            const int rows = slen * g_attn;
            for (int r0 = 0; r0 < rows; r0 += tile_rows)
                h_tiles.push_back({s0, slen, r0});
        }
        const int ntiles = int(h_tiles.size()), nshort = int(h_short.size()), nlong = int(h_long.size());
        const size_t meta_u32 = T + 2 * m + size_t(nsegs + 1) + T + size_t(nshort + nlong) + size_t(ntiles) * 3;
        const size_t meta_cap = Tc + 2 * mc + std::max<size_t>(size_t(nsegs + 1), 4096) + Tc +
                                std::max<size_t>(size_t(nsegs), 4096) +
                                std::max<size_t>(size_t(ntiles), Tc * size_t(g_attn) / tile_rows + 4096) * 3;
        uint32_t * meta_dev = reinterpret_cast<uint32_t *>(ids_.get(meta_cap));
        std::vector<uint32_t> hmeta(meta_u32);
        size_t sp = T;
        for (size_t i = 0; i < ins.size(); ++i) {
            std::copy(ins[i]->ids.begin(), ins[i]->ids.end(), hmeta.begin() + off[i]);
            for (auto [b, e] : ins[i]->spans) { hmeta[sp++] = uint32_t(off[i] + b); hmeta[sp++] = uint32_t(off[i] + e); }
        }
        const size_t off_cu = T + 2 * m;
        for (int i = 0; i <= nsegs; ++i) hmeta[off_cu + i] = uint32_t(off[i]);
        const size_t off_pos = off_cu + size_t(nsegs + 1);
        for (int i = 0; i < nsegs; ++i) {
            const size_t s0 = off[i], slen = off[i + 1] - s0;
            for (size_t k = 0; k < slen; ++k) hmeta[off_pos + s0 + k] = uint32_t(k);
        }
        const size_t off_short = off_pos + T;
        const size_t off_long = off_short + size_t(nshort);
        if (nshort) std::memcpy(hmeta.data() + off_short, h_short.data(), size_t(nshort) * 4);
        if (nlong) std::memcpy(hmeta.data() + off_long, h_long.data(), size_t(nlong) * 4);
        const size_t off_tiles = off_long + size_t(nlong);
        static_assert(sizeof(tqllm_cuda::BidirAttnTile) == 12, "BidirAttnTile must be 3 ints");
        if (ntiles) std::memcpy(hmeta.data() + off_tiles, h_tiles.data(), size_t(ntiles) * sizeof(tqllm_cuda::BidirAttnTile));
        ck(cudaMemcpyAsync(meta_dev, hmeta.data(), hmeta.size() * 4, cudaMemcpyHostToDevice, 0), "upload meta");

        const uint32_t * ids = meta_dev;
        const uint32_t * spans = meta_dev + T;
        const int * d_cu_seqlens = reinterpret_cast<const int *>(meta_dev + off_cu);
        const int * d_pos = reinterpret_cast<const int *>(meta_dev + off_pos);
        const int * d_short = nshort ? reinterpret_cast<const int *>(meta_dev + off_short) : nullptr;
        const int * d_long = nlong ? reinterpret_cast<const int *>(meta_dev + off_long) : nullptr;
        const tqllm_cuda::BidirAttnTile * d_tiles = reinterpret_cast<const tqllm_cuda::BidirAttnTile *>(meta_dev + off_tiles);

        __nv_bfloat16 * x = bget(x_, Tc * H);
        __nv_bfloat16 * h = bget(h_, Tc * H);
        __nv_bfloat16 * y = bget(y_, Tc * H);
        size_t rmax = size_t(2) * I_;
        for (const auto & ly : fast_layers_) rmax = std::max<size_t>(rmax, ly.rin);
        __nv_bfloat16 * big = bget(a_, Tc * rmax);

        if (embed_q8_) tqllm_cuda::embed_multi_q8_0(embed_, ids, int(T), x, H, 0);
        else k_embed_bf16<<<unsigned(T), 256>>>(embed_, embed_f32_, ids, x, H);
        if (tok_r_) {
            __nv_bfloat16 * tb = bget(lt_, T * size_t(std::max(tok_r_, lora_rmax_)));
            tqllm_cuda::common::gather_bf16(tok_b_, ids, tb, int(T), tok_r_, nullptr);
            const float one = 1.f;
            ck(cublasGemmEx(blas_fast_, CUBLAS_OP_N, CUBLAS_OP_N, H, int(T), tok_r_, &one, tok_a_, CUDA_R_16BF, H, tb, CUDA_R_16BF, tok_r_,
                            &one, x, CUDA_R_16BF, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "token add-on");
        }
        if (T_pad > T) ck(cudaMemsetAsync(x + T * H, 0, (T_pad - T) * size_t(H) * 2, 0), "zero pad x");
        ck(cudaGetLastError(), "embed");

        const float scale = 1.f / std::sqrt(float(hd_));
        const bool use_chunked_gdn = (dk_ == 128) && (dv_ % gdn_chunk::DV_TILE == 0);

        if (layers) layers->clear();
        if (!fast_layers_.empty())
            k_rms_bf16<<<unsigned(T_pad), 256>>>(x, fast_layers_[0].attn_norm, h, H, eps_);
        for (int l = 0; l < L_; ++l) {
            const auto & ly = fast_layers_[l];
            mm_bf16(h, ly.in, big, T_pad, H, ly.rin);
            const int R = ly.rin;
            if (ly.full) {
                __nv_bfloat16 * q = bget(q_, Tc * std::max(qd, C));
                __nv_bfloat16 * k = bget(k_, Tc * std::max(kd, V));
                __nv_bfloat16 * ao = bget(o_, Tc * std::max(qd, V));
                k_rms_rope_bf16_varlen<<<unsigned(nh_ * T), unsigned(hd_)>>>(
                    big, R, 2 * hd_, ly.q_norm, q, qd, hd_, hd_, nh_, eps_, rot_, d_pos, inv_freq_);
                k_rms_rope_bf16_varlen<<<unsigned(nkv_ * T), unsigned(hd_)>>>(
                    big + 2 * qd, R, hd_, ly.k_norm, k, kd, hd_, hd_, nkv_, eps_, rot_, d_pos, inv_freq_);
                tqllm_cuda::attention_mq256_prefill_bidir_varlen(q, k, big + 2 * qd + kd, R, ao, d_tiles, ntiles, nh_, nkv_, scale, 0);
                for (size_t t0 = 0; t0 < T; t0 += kGridY) {
                    const int nt = int(std::min(kGridY, T - t0));
                    k_sigmoid_gate_bf16_vec<<<dim3(unsigned((nh_ * (hd_ >> 3) + 255) / 256), unsigned(nt)), 256>>>(
                        ao + t0 * qd, big + t0 * R, R, nh_, hd_);
                }
                if (T_pad > T) ck(cudaMemsetAsync(ao + T * qd, 0, (T_pad - T) * size_t(qd) * 2, 0), "zero pad ao");
                mm_bf16(ao, ly.out, y, T_pad, qd, H);
            } else {
                __nv_bfloat16 * cv = bget(q_, Tc * std::max(qd, C));
                __nv_bfloat16 * gy = bget(o_, Tc * std::max(qd, V));
                __nv_bfloat16 * gn = bget(k_, Tc * std::max(kd, V));
                if ((C & 7) == 0 && (R & 7) == 0)
                    k_conv_varlen_bf16_vec<<<dim3(unsigned(((C >> 3) + 127) / 128), unsigned((T + 31) / 32)), 128>>>(big, R, int(T), d_pos, ly.conv, cv, C);
                else
                    k_conv_varlen_bf16<<<dim3(unsigned((C + 127) / 128), unsigned((T + 31) / 32)), 128>>>(big, R, int(T), d_pos, ly.conv, cv, C);
                if (use_chunked_gdn) {
                    launch_gdn_varlen<__nv_bfloat16>(cv, big + C + V, big + C + V + vh_, R, ly.ssm_a, ly.dt_bias,
                                                     d_cu_seqlens, d_short, nshort, d_long, nlong, gy, gh_, vh_, dv_, tiled_, 0);
                } else {
                    throw std::runtime_error("pplx embed: GDN requires dk == 128 and dv % 64 == 0");
                }
                const int total_rows = int(T) * vh_;
                k_gated_rms_bf16_warp<<<unsigned((total_rows + 3) / 4), 128>>>(gy, big + C, R, vh_, total_rows, ly.ssm_norm, gn, eps_);
                if (T_pad > T) ck(cudaMemsetAsync(gn + T * V, 0, (T_pad - T) * size_t(V) * 2, 0), "zero pad gn");
                mm_bf16(gn, ly.out, y, T_pad, V, H);
            }
            k_add_rms_bf16<<<unsigned(T_pad), 256>>>(x, y, ly.post_norm, h, H, eps_);
            mm_bf16(h, ly.gu, big, T_pad, H, 2 * I_);
            __nv_bfloat16 * act = bget(b_, Tc * std::max(I_, qd));
            for (size_t t0 = 0; t0 < T_pad; t0 += kGridY) {
                const int nt = int(std::min(kGridY, T_pad - t0));
                k_swiglu_bf16_vec<<<dim3(unsigned(((I_ >> 3) + 255) / 256), unsigned(nt)), 256>>>(big + t0 * 2 * I_, I_, act + t0 * I_);
            }
            mm_bf16(act, ly.down, y, T_pad, I_, H);
            k_add_rms_bf16<<<unsigned(T_pad), 256>>>(x, y, (l + 1 < L_) ? fast_layers_[l + 1].attn_norm : output_norm_, h, H, eps_);
            ck(cudaGetLastError(), "fast layer");
            if (layers) layers->push_back(download_bf16(x, T * H));
        }
        if (fast_layers_.empty())
            tqllm_cuda::rms_f_multi(x, H, 0, output_norm_, h, H, 0, H, 1, int(T), eps_, 0);
        if (layers) layers->push_back(download_bf16(h, T * H));
        float * pooled = pool_.get(mc * H);
        k_pool_bf16<<<dim3(unsigned(m), unsigned((H + 255) / 256)), 256>>>(h, spans, pooled, H);
        float * out = out_.get(mc * dim_);
        gemm(pooled, proj_, out, m, H, dim_);
        ck(cudaGetLastError(), "pool");
        const auto all = download(out, m * size_t(dim_));
        std::vector<std::vector<float>> res;
        size_t r = 0;
        for (const auto * in : ins) {
            const size_t k = in->spans.size() * size_t(dim_);
            res.emplace_back(all.begin() + r, all.begin() + r + k);
            r += k;
        }
        return res;
    }
    std::vector<float> download_bf16(const __nv_bfloat16 * d, size_t count) {
        float * f = s_.get(count);
        tqllm_cuda::common::bf16_to_f32(d, f, int64_t(count), nullptr);
        return download(f, count);
    }

    // a small tensor or the projection: the tqSense mode's own value when it has one, else the base's
    const GgufTensor & tensor(const GgufFile & f, const std::string & name) const {
        std::string n = name;
        if (tqs_)
            if (const auto v = mode_.values.find(name); v != mode_.values.end()) n = v->second;
        const auto it = f.tensors.find(n);
        if (it == f.tensors.end()) throw std::runtime_error("pplx embed: GGUF has no " + name);
        return it->second;
    }
    float * upload(const std::vector<float> & v) {
        float * d = nullptr;
        ck(cudaMalloc(&d, v.size() * 4), "allocate weights");
        ck(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "upload weights");
        owned_.push_back(d);
        return d;
    }
    float * weight(const GgufFile & f, const std::string & name, const std::vector<uint64_t> & ne) { return upload(host(f, name, ne)); }
    // F32 host copy of a BF16 / F32 tensor of shape ne (ne[0] contiguous)
    std::vector<float> host(const GgufFile & f, const std::string & name, const std::vector<uint64_t> & ne) const {
        const auto & t = tensor(f, name);
        if (t.ne != ne) throw std::runtime_error("pplx embed: " + name + " has shape " + gguf_shape_string(t));
        const auto raw = f.read(t);
        size_t count = 1;
        for (auto d : ne) count *= d;
        std::vector<float> v(count);
        if (t.type == kF32) {
            std::memcpy(v.data(), raw.data(), count * 4);
        } else if (t.type == kBF16) {
            const auto * b = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0; i < count; ++i) { const uint32_t u = uint32_t(b[i]) << 16; std::memcpy(&v[i], &u, 4); }
        } else {
            throw std::runtime_error("pplx embed: " + name + " must be BF16 or F32");
        }
        return v;
    }
    // a matrix: F32 copy, plus a BF16 one in bf16 mode (looked up by the F32 pointer in gemm)
    float * mat(const GgufFile & f, const std::string & name, const std::vector<uint64_t> & ne) {
        float * w = weight(f, name, ne);
        if (bf16_) {
            const size_t count = ne[0] * ne[1];
            uint16_t * b = nullptr;
            ck(cudaMalloc(&b, count * 2), "allocate BF16 weights");
            k_to_bf16<<<grid_for(count), 256>>>(w, b, count);
            ck(cudaGetLastError(), "BF16 weights");
            owned_.push_back(reinterpret_cast<float *>(b));
            bf16_of_[w] = b;
        }
        return w;
    }
    std::vector<float> download(const float * d, size_t count) {
        std::vector<float> v(count);
        ck(cudaMemcpy(v.data(), d, count * 4, cudaMemcpyDeviceToHost), "download");
        return v;
    }
    // Y[rows][out] = X[rows][in] W[out][in]^T
    void gemm(const float * X, const float * W, float * Y, size_t rows, int in, int out) {
        const float one = 1.f, zero = 0.f;
        if (const auto it = bf16_of_.find(W); it != bf16_of_.end()) {
            uint16_t * xb = reinterpret_cast<uint16_t *>(xb_.get((rows * in + 1) / 2));
            k_to_bf16<<<grid_for(rows * in), 256>>>(X, xb, rows * in);
            ck(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, out, int(rows), in, &one, it->second, CUDA_R_16BF, in, xb, CUDA_R_16BF, in,
                            &zero, Y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "gemm (BF16)");
            return;
        }
        ck(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, out, int(rows), in, &one, W, in, X, in, &zero, Y, out), "gemm");
    }

    void attention(const Layer & ly, const float * h, float * y, size_t n) {
        const int qd = nh_ * hd_, kd = nkv_ * hd_;
        float * qg = a_.get(n * std::max<size_t>(2 * qd, I_));
        float * q = q_.get(n * qd), * gate = gate_.get(n * qd), * k = k_.get(n * kd), * v = v_.get(n * kd);
        float * ao = o_.get(n * qd);
        gemm(h, ly.wq, qg, n, H_, 2 * qd);
        gemm(h, ly.wk, k, n, H_, kd);
        gemm(h, ly.wv, v, n, H_, kd);
        k_split_qgate<<<unsigned(n), 256>>>(qg, q, gate, nh_, hd_);
        k_rmsnorm<<<unsigned(n * nh_), 256>>>(q, ly.q_norm, q, hd_, eps_);
        k_rmsnorm<<<unsigned(n * nkv_), 256>>>(k, ly.k_norm, k, hd_, eps_);
        k_rope<<<unsigned(n), 256>>>(q, inv_freq_, nh_, hd_, rot_);
        k_rope<<<unsigned(n), 256>>>(k, inv_freq_, nkv_, hd_, rot_);
        // bidirectional: every query row sees all n keys; scores in row chunks of at most ~256 MB
        const size_t rows = std::max<size_t>(1, std::min<size_t>(n, (size_t(64) << 20) / n));
        float * s = s_.get(rows * n);
        const float scale = 1.f / std::sqrt(float(hd_)), one = 1.f, zero = 0.f;
        const int group = nh_ / nkv_;
        for (int hh = 0; hh < nh_; ++hh) {
            const float * kh = k + (hh / group) * hd_, * vh = v + (hh / group) * hd_;
            for (size_t r0 = 0; r0 < n; r0 += rows) {
                const int R = int(std::min(rows, n - r0));
                ck(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, int(n), R, hd_, &scale, kh, kd, q + r0 * qd + hh * hd_, qd,
                               &zero, s, int(n)), "attention scores");
                k_softmax_rows<<<unsigned(R), 256>>>(s, int(n));
                ck(cublasSgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, hd_, R, int(n), &one, vh, kd, s, int(n), &zero,
                               ao + r0 * qd + hh * hd_, qd), "attention values");
            }
        }
        k_sigmoid_mul<<<grid_for(n * qd), 256>>>(ao, gate, n * qd);
        gemm(ao, ly.wo, y, n, qd, H_);
        ck(cudaGetLastError(), "attention");
    }

    void gdn(const Layer & ly, const float * h, float * y, size_t n) {
        const int C = 2 * gh_ * dk_ + vh_ * dv_, V = vh_ * dv_;
        float * qkv = a_.get(n * std::max<size_t>(C, I_)), * conv = b_.get(n * std::max<size_t>(C, I_));
        float * z = gate_.get(n * std::max(V, nh_ * hd_));
        float * al = al_.get(n * vh_), * be = be_.get(n * vh_), * g = gg_.get(n * vh_), * beta = gb_.get(n * vh_);
        float * q = q_.get(n * std::max(gh_ * dk_, nh_ * hd_)), * k = k_.get(n * std::max(gh_ * dk_, nkv_ * hd_));
        float * v = v_.get(n * std::max(V, nkv_ * hd_)), * o = o_.get(n * std::max(V, nh_ * hd_));
        gemm(h, ly.wqkv, qkv, n, H_, C);
        gemm(h, ly.wz, z, n, H_, V);
        gemm(h, ly.walpha, al, n, H_, vh_);
        gemm(h, ly.wbeta, be, n, H_, vh_);
        k_conv_silu<<<unsigned(n), 256>>>(qkv, ly.conv, conv, int(n), C, conv_k_);
        k_gdn_qk<<<unsigned(n * gh_), dk_>>>(conv, q, k, gh_, vh_, dk_, dv_);
        k_gdn_vgb<<<unsigned(n * vh_), dv_>>>(conv, al, be, ly.ssm_a, ly.dt_bias, v, g, beta, gh_, vh_, dk_, dv_);
        constexpr int warps = 4;
        k_gdn_scan<128><<<dim3(vh_, (dv_ + warps - 1) / warps), 32 * warps>>>(q, k, v, g, beta, o, int(n), gh_, vh_, dv_);
        k_gated_norm<<<unsigned(n * vh_), dv_>>>(o, z, ly.ssm_norm, eps_);
        gemm(o, ly.wout, y, n, V, H_);
        ck(cudaGetLastError(), "gated delta net");
    }

    int L_ = 0, H_ = 0, I_ = 0, nh_ = 0, nkv_ = 0, hd_ = 0, rot_ = 0, conv_k_ = 0, gh_ = 0, vh_ = 0, dk_ = 0, dv_ = 0, dim_ = 0;
    float eps_ = 1e-6f;
    bool bf16_ = false, fast_ = false, fp8_ = false, mxfp8_ = false;
    std::vector<FastLayer> fast_layers_;
    cublasHandle_t blas_fast_ = nullptr;
    cublasLtHandle_t blas_lt_ = nullptr;
    void * lt_ws_ = nullptr;
    size_t lt_ws_bytes_ = 0;
    struct CachedAlgo {
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    std::map<std::tuple<int, int, int>, cublasLtMatmulAlgo_t> fp8_algos_;
    std::map<std::pair<int, int>, CachedAlgo> bf16_algos_;
    Buf fp8_x_, fp8_sx_, fp8_c_;
    static constexpr int kSide = 8;
    static constexpr size_t kGridY = 65535;
    size_t pass_tokens_ = 12288;
    __nv_bfloat16 * conv_zero_ = nullptr, * conv_scratch_[kSide] = {};
    float * gdn_zero_ = nullptr, * gdn_scratch_[kSide] = {}, theta_ = 0.f;
    cudaStream_t side_[kSide] = {};
    cudaEvent_t joined_[kSide] = {}, forked_ = nullptr;
    int * dconst_ = nullptr;
    std::unordered_map<const float *, uint16_t *> bf16_of_;
    size_t ctx_ = 0;
    uint64_t vocab_ = 0;
    EmbedPrompt prompt_;
    void * embed_ = nullptr;
    bool embed_f32_ = false, embed_q8_ = false, embed_owned_ = true;
    // tqSense embedding mode: the mode, the base matrices read in place, the GDN value heads in tiled order, the add-ons
    TqSenseMode mode_;
    std::function<bool(const std::string &, WeightView &)> shared_;
    bool tqs_ = false, tiled_ = false;
    int shared_parts_ = 0, lora_rmax_ = 0, tok_r_ = 0;
    const __nv_bfloat16 * tok_a_ = nullptr, * tok_b_ = nullptr;
    Buf lt_;
    int q8_rows_ = 0;
    size_t q8_elems_ = 0;
    uint32_t * rowidx_ = nullptr;
    __nv_bfloat16 * wq_ = nullptr;
    float * output_norm_ = nullptr, * proj_ = nullptr, * inv_freq_ = nullptr;
    std::vector<Layer> layers_;
    std::vector<float *> owned_;
    cublasHandle_t blas_ = nullptr;
    Buf xb_, ids_, pool_, out_, x_, h_, y_, a_, b_, q_, gate_, k_, v_, o_, s_, al_, be_, gg_, gb_;
};

}  // namespace

std::unique_ptr<PplxEmbedder> PplxEmbedder::load(const std::string & gguf_path, int device, Mode mode,
                                                 const TqSenseEmbed * tqsense, const PplxEmbedOptions * opts) {
    return std::make_unique<Embedder>(gguf_path, device, mode, tqsense, opts);
}
void pplx_i8h_to_bf16(const void * q, const void * scales, size_t n, void * out) {  // unit test entry (tests/tqsense_embed.cu)
    if ((n & 15) == 0) k_i8h_to_bf16_vec<<<grid_for(n / 8), 256>>>(static_cast<const int8_t *>(q), static_cast<const __half *>(scales), n / 8, static_cast<__nv_bfloat16 *>(out));
    else k_i8h_to_bf16<<<grid_for(n), 256>>>(static_cast<const int8_t *>(q), static_cast<const __half *>(scales), static_cast<__nv_bfloat16 *>(out), n);
}

void pplx_tq4_to_bf16(const void * w, size_t groups, void * out) {  // unit test entry (tests/pplx_tq4.cu)
    k_tq4_unrot<<<unsigned((groups * 32 + 255) / 256), 256>>>(static_cast<const uint8_t *>(w), groups, static_cast<__nv_bfloat16 *>(out));
}

void pplx_q8_0_to_bf16_vec(const void * q8, int rows, int cols, void * out) {
    const size_t n8 = (size_t(rows) * size_t(cols)) / 8;
    k_q8_0_to_bf16_vec<<<grid_for(n8), 256>>>(static_cast<const uint8_t *>(q8), n8, static_cast<__nv_bfloat16 *>(out));
}

void pplx_add_rms_bf16(void * x, const void * y, const float * w, void * h, int rows, int cols, float eps) {
    k_add_rms_bf16<<<unsigned(rows), 256>>>(static_cast<__nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(y),
                                            w, static_cast<__nv_bfloat16 *>(h), cols, eps);
}

void pplx_conv_varlen_bf16(const void * xin, int x_stride, int T, const int * d_pos, const float * w, void * out, int C) {
    if ((C & 7) == 0 && (x_stride & 7) == 0)
        k_conv_varlen_bf16_vec<<<dim3(unsigned(((C >> 3) + 127) / 128), unsigned((T + 31) / 32)), 128>>>(
            static_cast<const __nv_bfloat16 *>(xin), x_stride, T, d_pos, w, static_cast<__nv_bfloat16 *>(out), C);
    else
        k_conv_varlen_bf16<<<dim3(unsigned((C + 127) / 128), unsigned((T + 31) / 32)), 128>>>(
            static_cast<const __nv_bfloat16 *>(xin), x_stride, T, d_pos, w, static_cast<__nv_bfloat16 *>(out), C);
}

void pplx_gdn_chunked_varlen(const void * qkv, const void * a0, const void * b0, int ab_stride,
                             const float * neg_a, const float * dt_bias, const int * cu_seqlens, int num_segs,
                             void * y, int kheads, int vheads, int dk, int dv, bool tiled) {
    if (dk != 128 || dv % gdn_chunk::DV_TILE != 0)
        throw std::invalid_argument("pplx_gdn_chunked_varlen: requires dk == 128 and dv % 64 == 0");
    // Exercise the BF16-smem chunked WY kernel across all segments in the unit test; without m16n8 tensor cores (Volta)
    // the sequential kernel the fast path runs there instead
    if (!tqllm::has_mma_m16n8()) {
        k_gdn_seq_varlen<__nv_bfloat16><<<dim3(unsigned(num_segs * vheads), unsigned(dv / 32)), 128, 0, 0>>>(
            static_cast<const __nv_bfloat16 *>(qkv), static_cast<const __nv_bfloat16 *>(a0),
            static_cast<const __nv_bfloat16 *>(b0), ab_stride, neg_a, dt_bias, cu_seqlens, nullptr,
            static_cast<__nv_bfloat16 *>(y), kheads, vheads, dv, tiled);
        return;
    }
    const dim3 grid(unsigned(num_segs * vheads), unsigned(dv / gdn_chunk::DV_TILE));
    k_gdn_chunked_varlen_bf16<__nv_bfloat16><<<grid, gdn_chunk::NW * 32, gdn_chunk::smem_bytes(), 0>>>(
        static_cast<const __nv_bfloat16 *>(qkv), static_cast<const __nv_bfloat16 *>(a0),
        static_cast<const __nv_bfloat16 *>(b0), ab_stride, neg_a, dt_bias, cu_seqlens, nullptr,
        static_cast<__nv_bfloat16 *>(y), kheads, vheads, dv, tiled);
}

bool PplxEmbedder::is_embedding_gguf(const std::string & gguf_path) {
    if (gguf_path.size() < 5 || gguf_path.compare(gguf_path.size() - 5, 5, ".gguf") != 0) return false;
    // header only: tqserve asks this of every --model .gguf, including RCO files with type-42 experts (#225)
    return gguf_open(gguf_path, GgufDialect::Metadata).has("pplx.embedding_length");
}

}  // namespace tqllm
