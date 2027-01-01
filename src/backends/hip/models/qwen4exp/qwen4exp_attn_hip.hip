// Native AMD ROCm/HIP wave32 FlashNext / Qwen4 attention prep and dense / multi attention kernels
// for RDNA3 / RDNA4 (gfx11xx / gfx12xx). Tree and split-GQA kernels compile directly from shared qwen4exp_tree.cu.
#include "hip_device.cuh"

#include "models/qwen/qwen4exp/qwen4exp_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {

using tqllm_hip::kWave32Mask;
using tqllm_hip::shfl_xor;

// ---- Attention prep / dense / multi ----

__device__ __forceinline__ void attn_prep_row_body(
    bool is_q, const float * src, const float * weight, const float2 * tab_row,
    float * q_dst, __nv_bfloat16 * kc_dst, __nv_bfloat16 * vc_dst, const float * v_src,
    int dim, int rotary, float eps, int lane
) {
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
    for (int step = 16; step; step >>= 1) ss += shfl_xor(kWave32Mask, ss, step);
    const float inv = rsqrtf(ss / dim + eps);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float val = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const float2 cs = tab_row[d % half];
            const int od = d < half ? d + half : d - half;
            const float other = __fmul_rn(__fmul_rn(src[od], inv), weight[od]);
            val = d < half ? val * cs.x - other * cs.y : val * cs.x + other * cs.y;
        }
        if (is_q) q_dst[d] = val;
        else {
            kc_dst[d] = __float2bfloat16_rn(val);
            vc_dst[d] = __float2bfloat16_rn(v_src[d]);
        }
    }
}

__global__ void fn_attention_prep_k(const float * qg, const float * k, const float * v, const float * qw,
                                    const float * kw, float * q, __nv_bfloat16 * kc, __nv_bfloat16 * vc,
                                    const float2 * tab, int heads, int kvheads, int dim, int n, int rotary,
                                    float eps, const int * d_pos = nullptr, bool cache_linear = false) {
    const int row = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5), lane = int(threadIdx.x) & 31, qrows = heads * n;
    if (row >= qrows + kvheads * n) return;
    const bool is_q = row < qrows;
    const int r = is_q ? row : row - qrows, hs = is_q ? heads : kvheads, head = r % hs, token = r / hs;
    const float * src = is_q ? qg + (int64_t(token) * heads + head) * dim * 2 : k + (int64_t(token) * kvheads + head) * dim;
    const int half = rotary / 2;
    const int pos = d_pos ? *d_pos : 0;
    const int cpos = cache_linear ? 0 : pos;
    const float2 * tab_row = tab + int64_t(pos + token) * half;
    const int64_t dst_off = int64_t(r) * dim;
    const int64_t cache_off = (int64_t(cpos) * kvheads + r) * dim;
    attn_prep_row_body(is_q, src, is_q ? qw : kw, tab_row, q + dst_off, kc + cache_off, vc + cache_off, v + dst_off,
                       dim, rotary, eps, lane);
}

__device__ __forceinline__ int attn_seq_of(const AttnSeqs & s, int row) {
    int q = 0;
    while (q + 1 < s.count && row >= s.off[q + 1]) ++q;
    return q;
}

__global__ void fn_rope_table_multi_k(float2 * tab, const AttnSeqs seqs, int n, int rotary, float theta) {
    const int half = rotary / 2, i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n * half) return;
    const int row = i / half, pair = i % half, sq = attn_seq_of(seqs, row);
    const double angle = double(seqs.pos[sq] + row - seqs.off[sq]) / pow(double(theta), double(2 * pair) / rotary);
    tab[i] = make_float2(float(cos(angle)), float(sin(angle)));
}

__global__ void fn_attention_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v,
                               float * out, int heads, int kvheads, int dim, int pos) {
    const int head = int(blockIdx.x), token = int(blockIdx.y), tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int kh = head / (heads / kvheads), count = pos + token + 1;
    const float * query = q + (int64_t(token) * heads + head) * dim;
    extern __shared__ float scores[];
    __shared__ float reduction[128];
    for (int key = warp; key < count; key += 4) {
        float dot = 0.f;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(k[(int64_t(key) * kvheads + kh) * dim + d]);
        for (int step = 16; step; step >>= 1) dot += shfl_xor(kWave32Mask, dot, step);
        if (!lane) scores[key] = dot / sqrtf(float(dim));
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int key = tid; key < count; key += 128) maximum = fmaxf(maximum, scores[key]);
    reduction[tid] = maximum;
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (tid < step) reduction[tid] = fmaxf(reduction[tid], reduction[tid + step]);
        __syncthreads();
    }
    maximum = reduction[0];
    __syncthreads();
    float sum = 0.f;
    for (int key = tid; key < count; key += 128) {
        scores[key] = expf(scores[key] - maximum);
        sum += scores[key];
    }
    reduction[tid] = sum;
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if (tid < step) reduction[tid] += reduction[tid + step];
        __syncthreads();
    }
    const float inv = 1.f / reduction[0];
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        for (int key = 0; key < count; ++key) value += scores[key] * __bfloat162float(v[(int64_t(key) * kvheads + kh) * dim + d]);
        out[(int64_t(token) * heads + head) * dim + d] = value * inv;
    }
}

__device__ __forceinline__ void attention_split_body(const float * query, const __nv_bfloat16 * k, const __nv_bfloat16 * v,
                                                     float * out, int kh, int kvheads, int dim, int count, int split, int chunk) {
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int begin = split * chunk, end = min(count, begin + chunk);
    extern __shared__ float sm[];
    float * scores = sm;
    float * acc = sm + chunk;
    __shared__ float red[8];
    if (begin >= end) {
        if (!tid) { out[dim] = -INFINITY; out[dim + 1] = 0.f; }
        return;
    }
    const float scale = 1.f / sqrtf(float(dim));
    for (int key = begin + warp; key < end; key += 8) {
        float dot = 0.f;
        const __nv_bfloat16 * kr = k + (int64_t(key) * kvheads + kh) * dim;
        for (int d = lane; d < dim; d += 32) dot += query[d] * __bfloat162float(kr[d]);
        for (int st = 16; st; st >>= 1) dot += shfl_xor(kWave32Mask, dot, st);
        if (!lane) scores[key - begin] = dot * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int i = tid; i < end - begin; i += int(blockDim.x)) m = fmaxf(m, scores[i]);
    for (int st = 16; st; st >>= 1) m = fmaxf(m, shfl_xor(kWave32Mask, m, st));
    if (!lane) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float l = 0.f;
    for (int i = tid; i < end - begin; i += int(blockDim.x)) {
        const float e = expf(scores[i] - m);
        scores[i] = e;
        l += e;
    }
    for (int st = 16; st; st >>= 1) l += shfl_xor(kWave32Mask, l, st);
    if (!lane) red[warp] = l;
    __syncthreads();
    float a[8] = {};
    const int per = dim / 32;
    for (int key = begin + warp; key < end; key += 8) {
        const float w = scores[key - begin];
        const __nv_bfloat16 * vr = v + (int64_t(key) * kvheads + kh) * dim;
        for (int j = 0; j < per; ++j) a[j] += w * __bfloat162float(vr[lane + 32 * j]);
    }
    for (int j = 0; j < per; ++j) acc[warp * dim + lane + 32 * j] = a[j];
    __syncthreads();
    for (int d = tid; d < dim; d += int(blockDim.x)) {
        float t = 0.f;
        for (int w = 0; w < 8; ++w) t += acc[w * dim + d];
        out[d] = t;
    }
    if (!tid) {
        float t = 0.f;
        for (int w = 0; w < 8; ++w) t += red[w];
        out[dim] = m;
        out[dim + 1] = t;
    }
}

__global__ void fn_attention_split_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                     int heads, int kvheads, int dim, int pos, int chunk, int splits) {
    const int head = int(blockIdx.x), token = int(blockIdx.y), split = int(blockIdx.z);
    attention_split_body(q + (int64_t(token) * heads + head) * dim, k, v,
                         part + ((int64_t(token) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, pos + token + 1, split, chunk);
}

__global__ void fn_attention_split_dpos_k(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * part,
                                          int heads, int kvheads, int dim, const int * d_pos, int chunk, int splits,
                                          int tok_off = 0) {
    const int head = int(blockIdx.x), token = int(blockIdx.y), split = int(blockIdx.z);
    attention_split_body(q + (int64_t(token) * heads + head) * dim, k, v,
                         part + ((int64_t(token) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, (*d_pos) + tok_off + token + 1, split, chunk);
}

__global__ void fn_attention_split_multi_k(const float * q, const AttnSeqs seqs, float * part, int heads, int kvheads,
                                           int dim, int chunk, int splits) {
    const int head = int(blockIdx.x), row = int(blockIdx.y), split = int(blockIdx.z), sq = attn_seq_of(seqs, row);
    const int pos = seqs.d_pos ? seqs.d_pos[sq] : seqs.pos[sq];
    attention_split_body(q + (int64_t(row) * heads + head) * dim, seqs.k[sq], seqs.v[sq],
                         part + ((int64_t(row) * heads + head) * splits + split) * (dim + 2),
                         head / (heads / kvheads), kvheads, dim, pos + row - seqs.off[sq] + 1, split, chunk);
}

__global__ void fn_attention_merge_k(const float * part, float * out, int heads, int dim, int splits) {
    const int head = int(blockIdx.x), token = int(blockIdx.y);
    const float * p = part + (int64_t(token) * heads + head) * splits * (dim + 2);
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) M = fmaxf(M, p[s * (dim + 2) + dim]);
    float L = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float mm = p[s * (dim + 2) + dim];
        if (mm > -INFINITY) L += expf(mm - M) * p[s * (dim + 2) + dim + 1];
    }
    for (int d = int(threadIdx.x); d < dim; d += int(blockDim.x)) {
        float t = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float mm = p[s * (dim + 2) + dim];
            if (mm > -INFINITY) t += expf(mm - M) * p[s * (dim + 2) + d];
        }
        out[(int64_t(token) * heads + head) * dim + d] = t / L;
    }
}

int attn_workspace_block(int heads, int dim, int n, int max_splits) {
    const size_t per_query = size_t(heads) * size_t(max_splits) * size_t(dim + 2) * sizeof(float);
    return int(std::max<size_t>(1u, std::min<size_t>(size_t(n), (size_t(64) << 20) / per_query)));
}

struct AsyncFloatGuard {
    float * p = nullptr;
    cudaStream_t s = nullptr;
    ~AsyncFloatGuard() noexcept { if (p) (void) cudaFreeAsync(p, s); }
};


int attn_seqs_rows(const AttnSeqs & seqs, bool need_kv) {
    int rows = 0;
    if (seqs.count <= 0 || seqs.count > AttnSeqs::kMax) {
        throw std::invalid_argument("Flash-Next attention (multi): invalid sequence count");
    }
    for (int q = 0; q < seqs.count; ++q) {
        if (seqs.off[q] != rows || seqs.n[q] <= 0 || seqs.pos[q] < 0 ||
            int64_t(seqs.pos[q]) + seqs.n[q] > (1 << 20) || (need_kv && (!seqs.k[q] || !seqs.v[q]))) {
            throw std::invalid_argument("Flash-Next attention (multi): sequences must be contiguous, non-empty, with K/V");
        }
        rows += seqs.n[q];
    }
    return rows;
}

int attn_seqs_longest(const AttnSeqs & seqs) {
    int longest = 1;
    for (int q = 0; q < seqs.count; ++q) longest = std::max(longest, seqs.pos[q] + seqs.n[q]);
    return longest;
}

int attn_seqs_chunk(const AttnSeqs & seqs, bool exact) { return (exact || attn_seqs_longest(seqs) > 520) ? 128 : 64; }
int attn_seqs_splits(const AttnSeqs & seqs, bool exact) {
    const int c = attn_seqs_chunk(seqs, exact);
    return (attn_seqs_longest(seqs) + c - 1) / c;
}

}  // namespace

// ---- Public API definitions ----

bool fn_attention_prep(const float * qg, const float * k, const float * v, const float * q_weight, const float * k_weight,
                       float * q, __nv_bfloat16 * k_cache, __nv_bfloat16 * v_cache, int heads, int kvheads, int dim,
                       int n, int pos, int rot, float theta, float eps, cudaStream_t s, bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n >= 64 || pos < 0 || rot < 2 || rot > dim || (rot % 2) != 0 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(eps) || eps <= 0.f ||
        !qg || !k || !v || !q_weight || !k_weight || !q || !k_cache || !v_cache) {
        throw std::invalid_argument("Flash-Next attention prep: invalid shape, position, pointer or epsilon");
    }
    const float2 * tab = fn_rope_positions(int64_t(pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_k<<<unsigned((rows + 7) / 8), 256, 0, s>>>(
        qg, k, v, q_weight, k_weight, q, k_cache, v_cache, tab + size_t(pos) * size_t(rot / 2),
        heads, kvheads, dim, n, rot, eps, nullptr, cache_linear);
    tqllm_hip::check_launch("fn_attention_prep");
    return true;
}

bool fn_attention_prep_dpos(const float * qg, const float * k, const float * v, const float * q_weight,
                            const float * k_weight, float * q, __nv_bfloat16 * k_cache_base,
                            __nv_bfloat16 * v_cache_base, int heads, int kvheads, int dim, int n,
                            const int * d_pos, int max_pos, int rot, float theta, float eps, cudaStream_t s,
                            bool cache_linear) {
    if (heads <= 0 || kvheads <= 0 || dim <= 0 || n <= 0 || n >= 64 || !d_pos || max_pos < 0 ||
        rot < 2 || rot > dim || (rot % 2) != 0 || !std::isfinite(theta) || theta <= 0.f ||
        !std::isfinite(eps) || eps <= 0.f || !qg || !k || !v || !q_weight || !k_weight || !q ||
        !k_cache_base || !v_cache_base) {
        throw std::invalid_argument("Flash-Next attention prep dpos: invalid shape, pointer or epsilon");
    }
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + n - 1, rot, theta, s);
    if (!tab) return false;
    const int rows = (heads + kvheads) * n;
    fn_attention_prep_k<<<unsigned((rows + 7) / 8), 256, 0, s>>>(
        qg, k, v, q_weight, k_weight, q, k_cache_base, v_cache_base, tab,
        heads, kvheads, dim, n, rot, eps, d_pos, cache_linear);
    tqllm_hip::check_launch("fn_attention_prep_dpos");
    return true;
}

size_t fn_dense_attention_workspace(int heads, int dim, int n, int pos) {
    if (heads <= 0 || dim <= 0 || n <= 0 || pos < 0 || (dim % 32) != 0 || dim > 256) return 0;
    const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
    const size_t per_query = size_t(heads) * size_t(max_splits) * size_t(dim + 2);
    return size_t(attn_workspace_block(heads, dim, n, max_splits)) * per_query;
}

void fn_dense_attention(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                        int heads, int kvheads, int dim, int n, int pos, cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || (heads % kvheads) != 0 || dim <= 0 || dim > 256 ||
        n <= 0 || pos < 0 || int64_t(pos) + n > (1 << 20) || !q || !k || !v || !out || out == q) {
        throw std::invalid_argument("Flash-Next dense attention: invalid shape or context exceeds QSA budget");
    }
    if ((dim % 32) == 0 && dim <= 256) {
        const int chunk = 128, max_splits = (pos + n + chunk - 1) / chunk;
        const size_t per_query = size_t(heads) * size_t(max_splits) * size_t(dim + 2) * sizeof(float);
        const int block = attn_workspace_block(heads, dim, n, max_splits);
        AsyncFloatGuard owned{nullptr, s};
        float * part = workspace;
        if (!part) {
            if (cudaMallocAsync(reinterpret_cast<void **>(&owned.p), size_t(block) * per_query, s) != cudaSuccess) {
                (void) cudaGetLastError();
                throw std::runtime_error("Flash-Next attention: workspace allocation failed");
            }
            part = owned.p;
        }
        const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
        const bool q_aligned16 = (reinterpret_cast<uintptr_t>(q) & 15u) == 0u;
        for (int b = 0; b < n; b += block) {
            const int nb = std::min(block, n - b), splits = (pos + b + nb + chunk - 1) / chunk;
            const float * qb = q + int64_t(b) * heads * dim;
            float * ob = out + int64_t(b) * heads * dim;
            if (dim == 256 && ((heads / kvheads) % 8) == 0 && kv_aligned16 && q_aligned16) {
                fn_attention_split_gqa8(qb, k, v, part, heads, kvheads, nb, pos + b, nullptr, chunk, splits, s);
            } else if ((heads / kvheads) <= 4 && kv_aligned16) {
                fn_attention_split_gqa(qb, k, v, part, heads, kvheads, dim, nb, pos + b, nullptr, chunk, splits, s);
            } else {
                fn_attention_split_k<<<dim3(unsigned(heads), unsigned(nb), unsigned(splits)), 256,
                                       size_t(chunk + 8 * dim) * sizeof(float), s>>>(qb, k, v, part, heads, kvheads, dim, pos + b, chunk, splits);
                tqllm_hip::check_launch("fn_attention_split_k");
            }
            fn_attention_merge_k<<<dim3(unsigned(heads), unsigned(nb)), 128, 0, s>>>(part, ob, heads, dim, splits);
            tqllm_hip::check_launch("fn_attention_merge_k");
        }
        return;
    }
    fn_attention_k<<<dim3(unsigned(heads), unsigned(n)), 128, size_t(pos + n) * sizeof(float), s>>>(q, k, v, out, heads, kvheads, dim, pos);
    tqllm_hip::check_launch("fn_attention_k");
}

void fn_dense_attention_dpos(const float * q, const __nv_bfloat16 * k, const __nv_bfloat16 * v, float * out,
                             int heads, int kvheads, int dim, int n, const int * d_pos, int max_pos,
                             cudaStream_t s, float * workspace) {
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || (heads % kvheads) != 0 || dim <= 0 || dim > 256 ||
        (dim % 32) != 0 || n <= 0 || !d_pos || max_pos < 0 || !q || !k || !v || !out || out == q || !workspace) {
        throw std::invalid_argument("Flash-Next dense attention dpos: invalid shape or workspace");
    }
    const int chunk = 128, splits = (max_pos + n + chunk - 1) / chunk;
    const int block = attn_workspace_block(heads, dim, n, splits);
    const bool kv_aligned16 = ((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(q) & 15u) == 0u;
    for (int b = 0; b < n; b += block) {
        const int nb = std::min(block, n - b);
        const float * qb = q + int64_t(b) * heads * dim;
        float * ob = out + int64_t(b) * heads * dim;
        if (dim == 256 && ((heads / kvheads) % 8) == 0 && kv_aligned16 && q_aligned16) {
            fn_attention_split_gqa8(qb, k, v, workspace, heads, kvheads, nb, 0, d_pos, chunk, splits, s, b);
        } else if ((heads / kvheads) <= 4 && kv_aligned16) {
            fn_attention_split_gqa(qb, k, v, workspace, heads, kvheads, dim, nb, 0, d_pos, chunk, splits, s, b);
        } else {
            fn_attention_split_dpos_k<<<dim3(unsigned(heads), unsigned(nb), unsigned(splits)), 256,
                                        size_t(chunk + 8 * dim) * sizeof(float), s>>>(qb, k, v, workspace, heads, kvheads, dim, d_pos, chunk, splits, b);
            tqllm_hip::check_launch("fn_attention_split_dpos_k");
        }
        fn_attention_merge_k<<<dim3(unsigned(heads), unsigned(nb)), 128, 0, s>>>(workspace, ob, heads, dim, splits);
        tqllm_hip::check_launch("fn_attention_merge_k");
    }
}

void fn_rope_table_multi(float2 * table, const AttnSeqs & seqs, int rot, float theta, cudaStream_t s) {
    const int n = attn_seqs_rows(seqs, false);
    if (rot < 2 || (rot % 2) != 0 || !std::isfinite(theta) || theta <= 0.f || !table) {
        throw std::invalid_argument("Flash-Next RoPE table (multi): invalid rotary or pointer");
    }
    if (fn_rope_override_on()) {
        throw std::runtime_error("image prompt: several sequences in one step (its M-RoPE table is its own)");
    }
    fn_rope_table_multi_k<<<unsigned((n * (rot / 2) + 255) / 256), 256, 0, s>>>(table, seqs, n, rot, theta);
    tqllm_hip::check_launch("fn_rope_table_multi");
}

size_t fn_dense_attention_multi_workspace(int heads, int dim, const AttnSeqs & seqs, bool exact) {
    return size_t(attn_seqs_rows(seqs, false)) * size_t(heads) * size_t(attn_seqs_splits(seqs, exact)) * size_t(dim + 2);
}

void fn_dense_attention_multi(const float * q, const AttnSeqs & seqs, float * out, int heads, int kvheads, int dim,
                              float * workspace, cudaStream_t s, bool exact) {
    const int n = attn_seqs_rows(seqs, true);
    if (heads <= 0 || heads > 65535 || kvheads <= 0 || (heads % kvheads) != 0 || dim <= 0 || dim > 256 ||
        (dim % 32) != 0 || n > 65535 || !q || !out || !workspace || out == q) {
        throw std::invalid_argument("Flash-Next dense attention (multi): invalid shape or pointer");
    }
    const int chunk = attn_seqs_chunk(seqs, exact), splits = attn_seqs_splits(seqs, exact);
    if (!fn_attention_split_gqa8_multi(q, seqs, workspace, heads, kvheads, dim, n, chunk, splits, s)) {
        fn_attention_split_multi_k<<<dim3(unsigned(heads), unsigned(n), unsigned(splits)), 256,
                                     size_t(chunk + 8 * dim) * sizeof(float), s>>>(q, seqs, workspace, heads, kvheads, dim, chunk, splits);
        tqllm_hip::check_launch("fn_attention_split_multi");
    }
    fn_attention_merge_k<<<dim3(unsigned(heads), unsigned(n)), 128, 0, s>>>(workspace, out, heads, dim, splits);
    tqllm_hip::check_launch("fn_attention_merge_multi");
}

}  // namespace tqllm_cuda
