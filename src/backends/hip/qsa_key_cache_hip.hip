// Native AMD ROCm/HIP wave32 QSA raw-key ring cache + pinned host mirror (QsaRawKeyCache),
// pooled block norm/RoPE, and flat BF16 gather / selected attention baselines (qsa_select.cuh).
#include "qsa_select.cuh"
#include "qsa_host_pool.hpp"
#include "device_free_cuda.hpp"
#include "hip_device.cuh"
#include "moe_kernels.cuh"
#include "norm_rope.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tqllm_cuda {
namespace {

using tqllm_hip::block128_max;
using tqllm_hip::block128_sum;
using tqllm_hip::check_hip;
using tqllm_hip::check_launch;
using tqllm_hip::kWave32Mask;
using tqllm_hip::shfl_down;
using tqllm_hip::shfl_xor;

void ck(cudaError_t e, int line = __builtin_LINE()) {
    check_hip(e, "qsa_key_cache_hip", line);
}

// Tracks the lowest logical cell still intact in each cache's circular `raw_` buffer so arbitrary
// sequences of small or large truncates always restore evicted partial blocks from `host_raw_`.
struct RawCacheTracker {
    std::mutex mu;
    std::unordered_map<const QsaRawKeyCache *, int> resident_lo;

    int get(const QsaRawKeyCache * p) {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = resident_lo.find(p);
        return it != resident_lo.end() ? it->second : 0;
    }
    void set(const QsaRawKeyCache * p, int lo) {
        std::lock_guard<std::mutex> lk(mu);
        resident_lo[p] = std::max(0, lo);
    }
    void advance(const QsaRawKeyCache * p, int end, int ring) {
        std::lock_guard<std::mutex> lk(mu);
        int & lo = resident_lo[p];
        lo = std::max(lo, end - ring);
    }
    void erase(const QsaRawKeyCache * p) {
        std::lock_guard<std::mutex> lk(mu);
        resident_lo.erase(p);
    }
};

RawCacheTracker & raw_tracker() {
    static RawCacheTracker tracker;
    return tracker;
}

bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
}

__device__ __forceinline__ void wave_mem_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#endif
}

__device__ __forceinline__ void pool_block_strided(const float * raw, float * pooled, int b, int ratio, int dim,
                                                   int ring, int pring, int start, int step) {
    for (int d = start; d < dim; d += step) {
        float sum = raw[((int64_t(b) * ratio) % ring) * dim + d];
        for (int r = 1; r < ratio; ++r) {
            sum = __fadd_rn(sum, raw[((int64_t(b) * ratio + r) % ring) * dim + d]);
        }
        pooled[int64_t(pring ? b % pring : b) * dim + d] = __fmul_rn(sum, 1.f / float(ratio));
    }
}

__global__ void __launch_bounds__(128) pool_raw_keys(const float * raw, float * pooled, int first_block,
                                                     int nblocks, int ratio, int dim, int ring, int pring) {
    if (int(blockIdx.x) >= nblocks) return;
    pool_block_strided(raw, pooled, first_block + int(blockIdx.x), ratio, dim, ring, pring,
                       int(threadIdx.x), int(blockDim.x));
}

__global__ void __launch_bounds__(128) pool_raw_keys_multi(const QsaBlockJobs jobs, int ratio, int dim) {
    const int j = int(blockIdx.y);
    if (int(blockIdx.x) >= jobs.blocks[j]) return;
    pool_block_strided(jobs.in[j], jobs.out[j], jobs.first[j] + int(blockIdx.x), ratio, dim, jobs.ring[j],
                       jobs.pring[j], int(threadIdx.x), int(blockDim.x));
}

template <bool UseTab = true>
__device__ __forceinline__ void norm_rope_block(const float * pooled, const float * weight, float * normalized,
                                                int block, int ratio, int dim, int rotary, float theta, float epsilon,
                                                const float2 * tab, int pring) {
    const int lane = int(threadIdx.x) & 31;
    const float * src = pooled + int64_t(pring ? block % pring : block) * dim;
    float ss = 0.f;
    for (int d = lane; d < dim; d += 32) ss += src[d] * src[d];
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) ss += shfl_xor(kWave32Mask, ss, delta);
    const float inv = rsqrtf(ss / float(dim) + epsilon);
    const int half = rotary / 2;
    for (int d = lane; d < dim; d += 32) {
        float value = __fmul_rn(__fmul_rn(src[d], inv), weight[d]);
        if (d < rotary) {
            const int pair = d % half;
            float cosine, sine;
            if constexpr (UseTab) {
                const float2 cs = tab[int64_t(block) * ratio * half + pair];
                cosine = cs.x;
                sine = cs.y;
            } else {
                const double angle = double(int64_t(block) * ratio) / pow(double(theta), double(2 * pair) / rotary);
                cosine = float(cos(angle));
                sine = float(sin(angle));
            }
            const int other = d < half ? d + half : d - half;
            const float paired = __fmul_rn(__fmul_rn(src[other], inv), weight[other]);
            value = d < half ? value * cosine - paired * sine : value * cosine + paired * sine;
        }
        normalized[int64_t(block) * dim + d] = value;
    }
}

__global__ void __launch_bounds__(32) norm_rope_blocks(const float * pooled, const float * weight, float * normalized,
                                                       int first_block, int ratio, int dim, int rotary,
                                                       float theta, float epsilon, const float2 * tab, int pring) {
    if (tab) {
        norm_rope_block<true>(pooled, weight, normalized, first_block + int(blockIdx.x), ratio, dim, rotary,
                              theta, epsilon, tab, pring);
    } else {
        norm_rope_block<false>(pooled, weight, normalized, first_block + int(blockIdx.x), ratio, dim, rotary,
                               theta, epsilon, nullptr, pring);
    }
}

__global__ void __launch_bounds__(32) norm_rope_blocks_multi(const QsaBlockJobs jobs, const float * weight,
                                                             int ratio, int dim, int rotary, float theta,
                                                             float epsilon, const float2 * tab) {
    const int j = int(blockIdx.y);
    if (int(blockIdx.x) >= jobs.blocks[j]) return;
    if (tab) {
        norm_rope_block<true>(jobs.in[j], weight, jobs.out[j], jobs.first[j] + int(blockIdx.x), ratio, dim, rotary,
                              theta, epsilon, tab, jobs.pring[j]);
    } else {
        norm_rope_block<false>(jobs.in[j], weight, jobs.out[j], jobs.first[j] + int(blockIdx.x), ratio, dim, rotary,
                               theta, epsilon, nullptr, jobs.pring[j]);
    }
}

template <bool DoNorm>
__device__ __forceinline__ void append_pool_dpos_body(
    const float * keys, float * raw, float * host_raw, float * pooled, const float * weight, float * normalized,
    int pos, int tokens, int ratio, int dim, int ring, int pring, int rotary, float epsilon, const float2 * tab
) {
    const int end = pos + tokens, total = tokens * dim;
    for (int idx = int(threadIdx.x); idx < total; idx += int(blockDim.x)) {
        const int t = idx / dim, d = idx % dim;
        const float v = keys[idx];
        raw[int64_t((pos + t) % ring) * dim + d] = v;
        if (host_raw) host_raw[int64_t(pos + t) * dim + d] = v;
    }
    __syncthreads();
    const int first = pos / ratio, count = end / ratio - first;
    const int warp = int(threadIdx.x) >> 5, nwarps = int(blockDim.x) >> 5, lane = int(threadIdx.x) & 31;
    for (int b = first + warp; b < first + count; b += nwarps) {
        pool_block_strided(raw, pooled, b, ratio, dim, ring, pring, lane, 32);
        if constexpr (DoNorm) {
            wave_mem_barrier();
            norm_rope_block<true>(pooled, weight, normalized, b, ratio, dim, rotary, 0.f, epsilon, tab, pring);
            wave_mem_barrier();
        }
    }
}

__global__ void __launch_bounds__(256) qsa_append_norm_dpos_k(
    const float * keys, float * raw, float * host_raw, float * pooled, const float * weight, float * normalized,
    const int * d_pos, int tokens, int ratio, int dim, int ring, int pring,
    int rotary, float epsilon, const float2 * tab
) {
    append_pool_dpos_body<true>(keys, raw, host_raw, pooled, weight, normalized, *d_pos, tokens, ratio, dim,
                                ring, pring, rotary, epsilon, tab);
}

__global__ void __launch_bounds__(256) qsa_append_pool_dpos_k(
    const float * keys, float * raw, float * host_raw, float * pooled,
    const int * d_pos, int tokens, int ratio, int dim, int ring, int pring
) {
    append_pool_dpos_body<false>(keys, raw, host_raw, pooled, nullptr, nullptr, *d_pos, tokens, ratio, dim,
                                 ring, pring, 0, 0.f, nullptr);
}

__global__ void __launch_bounds__(32) qsa_norm_rope_dpos_notab_k(
    const float * pooled, const float * weight, float * normalized,
    const int * d_pos, int tokens, int ratio, int dim, int pring,
    int rotary, float theta, float epsilon
) {
    const int pos = *d_pos, first = pos / ratio, count = (pos + tokens) / ratio - first;
    if (int(blockIdx.x) >= count) return;
    norm_rope_block<false>(pooled, weight, normalized, first + int(blockIdx.x), ratio, dim, rotary,
                           theta, epsilon, nullptr, pring);
}

struct QsaDposSeqs {
    static constexpr int kMax = 32;
    int count = 0, off[kMax] = {}, n[kMax] = {}, ring[kMax] = {}, pring[kMax] = {};
    float * raw[kMax] = {}, * host_dev[kMax] = {}, * pooled[kMax] = {}, * normalized[kMax] = {};
};

__global__ void __launch_bounds__(256) qsa_append_norm_multi_dpos_k(
    const float * keys, const QsaDposSeqs seqs, const float * weight,
    const int * d_pos, int ratio, int dim, int rotary, float epsilon, const float2 * tab
) {
    const int sq = int(blockIdx.x);
    append_pool_dpos_body<true>(keys + int64_t(seqs.off[sq]) * dim, seqs.raw[sq], seqs.host_dev[sq],
                                seqs.pooled[sq], weight, seqs.normalized[sq], d_pos[sq], seqs.n[sq],
                                ratio, dim, seqs.ring[sq], seqs.pring[sq], rotary, epsilon, tab);
}

__global__ void __launch_bounds__(256) qsa_append_pool_multi_dpos_k(
    const float * keys, const QsaDposSeqs seqs, const int * d_pos, int ratio, int dim
) {
    const int sq = int(blockIdx.x);
    append_pool_dpos_body<false>(keys + int64_t(seqs.off[sq]) * dim, seqs.raw[sq], seqs.host_dev[sq],
                                 seqs.pooled[sq], nullptr, nullptr, d_pos[sq], seqs.n[sq],
                                 ratio, dim, seqs.ring[sq], seqs.pring[sq], 0, 0.f, nullptr);
}

__global__ void __launch_bounds__(32) qsa_norm_rope_multi_dpos_notab_k(
    const QsaDposSeqs seqs, const float * weight, const int * d_pos,
    int ratio, int dim, int rotary, float theta, float epsilon
) {
    const int sq = int(blockIdx.y);
    const int pos = d_pos[sq], first = pos / ratio, count = (pos + seqs.n[sq]) / ratio - first;
    if (int(blockIdx.x) >= count) return;
    norm_rope_block<false>(seqs.pooled[sq], weight, seqs.normalized[sq], first + int(blockIdx.x), ratio, dim, rotary,
                           theta, epsilon, nullptr, seqs.pring[sq]);
}

__global__ void __launch_bounds__(256) gather_flat_bf16(
    const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
    const int32_t * positions, const uint8_t * valid,
    __nv_bfloat16 * gathered_keys, __nv_bfloat16 * gathered_values,
    int width, int cells, int row
) {
    const int i = int(blockIdx.x);
    if (i >= width) return;
    const int pos = positions[i];
    const bool fetch = valid[i] && pos >= 0 && pos < cells;
    for (int j = int(threadIdx.x); j < row; j += int(blockDim.x)) {
        const int64_t out = int64_t(i) * row + j;
        gathered_keys[out] = fetch ? keys[int64_t(pos) * row + j] : __float2bfloat16(0.f);
        gathered_values[out] = fetch ? values[int64_t(pos) * row + j] : __float2bfloat16(0.f);
    }
}

__global__ void __launch_bounds__(128) attention_selected(
    const float * query, const __nv_bfloat16 * keys,
    const __nv_bfloat16 * values, const uint8_t * valid,
    float * output, int width, int heads, int kv_heads, int dim
) {
    const int head = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int kv_head = head / (heads / kv_heads);
    const float * q = query + int64_t(head) * dim;
    extern __shared__ float scores[];
    __shared__ float wbuf[4];
    for (int row = warp; row < width; row += 4) {
        float dot = 0.f;
        if (valid[row]) {
            for (int d = lane; d < dim; d += 32) {
                dot = fmaf(q[d], __bfloat162float(keys[(int64_t(row) * kv_heads + kv_head) * dim + d]), dot);
            }
        }
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) dot += shfl_down(kWave32Mask, dot, delta);
        if (lane == 0) scores[row] = valid[row] ? dot * rsqrtf(float(dim)) : -INFINITY;
    }
    __syncthreads();
    float maximum = -INFINITY;
    for (int row = tid; row < width; row += 128) maximum = fmaxf(maximum, scores[row]);
    maximum = block128_max(maximum, wbuf, warp, lane);
    if (!isfinite(maximum)) {
        for (int d = tid; d < dim; d += 128) output[int64_t(head) * dim + d] = 0.f;
        return;
    }
    float sum = 0.f;
    for (int row = tid; row < width; row += 128) {
        const float weight = valid[row] ? expf(scores[row] - maximum) : 0.f;
        scores[row] = weight;
        sum += weight;
    }
    const float inv = 1.f / block128_sum(sum, wbuf, warp, lane);
    for (int d = tid; d < dim; d += 128) {
        float value = 0.f;
        for (int row = 0; row < width; ++row) {
            value = fmaf(scores[row], __bfloat162float(values[(int64_t(row) * kv_heads + kv_head) * dim + d]), value);
        }
        output[int64_t(head) * dim + d] = value * inv;
    }
}

}  // namespace

void qsa_norm_rope_blocks(const float * pooled, const float * weight, float * normalized,
                          int first_block, int blocks, int ratio, int dim, int rotary,
                          float theta, float epsilon, cudaStream_t stream, int pooled_ring) {
    if (!pooled || !weight || !normalized || normalized == pooled || normalized == weight ||
        first_block < 0 || blocks <= 0 || ratio <= 0 || dim <= 0 ||
        rotary < 2 || rotary > dim || (rotary % 2) != 0 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(epsilon) || epsilon <= 0.f ||
        (int64_t(first_block) + blocks - 1) * ratio > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("QSA norm/RoPE: invalid dimensions or pointer");
    }
    const float2 * tab = fn_rope_positions((int64_t(first_block) + blocks - 1) * ratio, rotary, theta, stream);
    norm_rope_blocks<<<unsigned(blocks), 32, 0, stream>>>(pooled, weight, normalized, first_block,
                                                          ratio, dim, rotary, theta, epsilon, tab, pooled_ring);
    check_launch("norm_rope_blocks");
}

QsaRawKeyCache::QsaRawKeyCache(int max_cells, int ratio, int dim, int ring)
    : max_cells_(max_cells), ratio_(ratio), dim_(dim) {
    if (max_cells <= 0 || ratio <= 0 || ratio > 64 || dim <= 0 ||
        size_t(int64_t(max_cells) * dim) > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::invalid_argument("QSA raw-key cache: invalid dimensions");
    }
    auto qsa_malloc = [](void ** ptr, size_t bytes) {
        cudaError_t e = cudaMalloc(ptr, bytes);
        if (e == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            (void) cudaDeviceSynchronize();
            (void) tqllm::trim_device_pool();
            e = cudaMalloc(ptr, bytes);
        }
        ck(e);
    };
    try {
        ring_ = std::min(max_cells, ring > 0 ? ring : 4096 + 2 * ratio + kRollback);
        qsa_malloc(reinterpret_cast<void **>(&raw_), size_t(ring_) * size_t(dim) * sizeof(float));
        if (ring_ < max_cells) host_raw_ = qsa_host_pool().alloc(size_t(max_cells) * size_t(dim) * sizeof(float));
        if (max_cells >= ratio) {
            pooled_ring_ = std::max(1, std::min(max_cells / ratio, (ring_ + ratio - 1) / ratio));
            qsa_malloc(reinterpret_cast<void **>(&pooled_), size_t(pooled_ring_) * size_t(dim) * sizeof(float));
            qsa_malloc(reinterpret_cast<void **>(&normalized_), size_t(max_cells / ratio) * size_t(dim) * sizeof(float));
        }
        raw_tracker().set(this, 0);
    } catch (...) {
        (void) cudaFree(normalized_);
        (void) cudaFree(pooled_);
        (void) cudaFree(raw_);
        if (host_raw_) qsa_host_pool().put(host_raw_);
        throw;
    }
}

QsaRawKeyCache::~QsaRawKeyCache() {
    raw_tracker().erase(this);
    if (host_raw_) qsa_host_pool().put(host_raw_);
    (void) cudaFree(normalized_);
    (void) cudaFree(pooled_);
    (void) cudaFree(raw_);
}

void QsaRawKeyCache::normalize_new(const float * weight, int rotary, float theta,
                                   float epsilon, cudaStream_t stream) {
    const int count = complete_blocks() - normalized_blocks_;
    if (!count) return;
    qsa_norm_rope_blocks(pooled_, weight, normalized_, normalized_blocks_, count,
                         ratio_, dim_, rotary, theta, epsilon, stream, pooled_ring_);
    normalized_blocks_ += count;
}

void QsaRawKeyCache::reserve_dpos(int max_tokens, cudaStream_t stream) {
    reserve_ring(max_tokens + 3 * ratio_ + kRollback, stream);
    reserve_pooled(std::max(16, max_tokens / ratio_ + 4), stream);
}

void QsaRawKeyCache::append_norm_dpos(const float * keys, int tokens, const float * weight, int rotary, float theta,
                                      float epsilon, const int * d_pos, int max_pos, cudaStream_t stream) {
    if (!keys || !weight || !d_pos || tokens <= 0 || tokens > max_cells_ - size_ || max_pos < 0 ||
        rotary < 2 || rotary > dim_ || (rotary % 2) != 0 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(epsilon) || epsilon <= 0.f) {
        throw std::invalid_argument("QSA raw-key cache dpos: invalid append");
    }
    if (!stream_is_capturing(stream)) {
        reserve_dpos(tokens, stream);
    } else if (ring_ < std::min(max_cells_, tokens + ratio_) ||
               (pooled_ && pooled_ring_ < std::min(max_cells_ / ratio_, tokens / ratio_ + 2))) {
        throw std::runtime_error("QSA raw-key cache dpos: ring must be reserved outside capture");
    }
    float * host_dev = nullptr;
    if (host_raw_) ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&host_dev), host_raw_, 0));
    const float2 * tab = fn_rope_positions(int64_t(max_pos) + tokens, rotary, theta, stream);
    if (tab) {
        qsa_append_norm_dpos_k<<<1u, 256, 0, stream>>>(keys, raw_, host_dev, pooled_, weight, normalized_, d_pos, tokens,
                                                       ratio_, dim_, ring_, pooled_ring_, rotary, epsilon, tab);
        check_launch("qsa_append_norm_dpos");
    } else {
        qsa_append_pool_dpos_k<<<1u, 256, 0, stream>>>(keys, raw_, host_dev, pooled_, d_pos, tokens,
                                                       ratio_, dim_, ring_, pooled_ring_);
        check_launch("qsa_append_pool_dpos");
        qsa_norm_rope_dpos_notab_k<<<unsigned(tokens / ratio_ + 2), 32, 0, stream>>>(
            pooled_, weight, normalized_, d_pos, tokens, ratio_, dim_, pooled_ring_, rotary, theta, epsilon);
        check_launch("qsa_norm_rope_dpos_notab");
    }
    size_ += tokens;
    normalized_blocks_ = size_ / ratio_;
    raw_tracker().advance(this, size_, ring_);
}

void QsaRawKeyCache::reserve_ring(int cells, cudaStream_t stream) {
    cells = std::min(cells, max_cells_);
    if (cells <= ring_) return;
    float * next = nullptr;
    ck(cudaMalloc(&next, size_t(cells) * size_t(dim_) * sizeof(float)));
    const int keep = std::min({size_, ring_, size_ % ratio_ + kRollback + ratio_});
    for (int c = size_ - keep; c < size_;) {
        const int run = std::min({size_ - c, ring_ - c % ring_, cells - c % cells});
        ck(cudaMemcpyAsync(next + int64_t(c % cells) * dim_, raw_ + int64_t(c % ring_) * dim_,
                           size_t(run) * size_t(dim_) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        c += run;
    }
    ck(cudaStreamSynchronize(stream));
    (void) cudaFree(raw_);
    raw_ = next;
    ring_ = cells;
    raw_tracker().set(this, std::max(raw_tracker().get(this), size_ - keep));
}

void QsaRawKeyCache::reserve_pooled(int blocks, cudaStream_t stream) {
    blocks = std::min(blocks, max_cells_ / ratio_);
    if (!pooled_ || blocks <= pooled_ring_) return;
    const int cap = std::min(max_cells_ / ratio_, std::max(blocks, 2 * pooled_ring_));
    float * next = nullptr;
    ck(cudaMalloc(&next, size_t(cap) * size_t(dim_) * sizeof(float)));
    for (int b = normalized_blocks_; b < complete_blocks(); ++b) {
        ck(cudaMemcpyAsync(next + int64_t(b % cap) * dim_, pooled_ + int64_t(b % pooled_ring_) * dim_,
                           size_t(dim_) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    ck(cudaStreamSynchronize(stream));
    (void) cudaFree(pooled_);
    pooled_ = next;
    pooled_ring_ = cap;
}

void QsaRawKeyCache::append(const float * keys, int tokens, cudaStream_t stream) {
    if (!keys || tokens <= 0 || tokens > max_cells_ - size_) {
        throw std::invalid_argument("QSA raw-key cache: invalid append");
    }
    reserve_ring(tokens + size_ % ratio_ + 2 * ratio_ + kRollback, stream);
    const int end = size_ + tokens;
    for (int c = size_; c < end;) {
        const int run = std::min(end - c, ring_ - c % ring_);
        ck(cudaMemcpyAsync(raw_ + int64_t(c % ring_) * dim_, keys + int64_t(c - size_) * dim_,
                           size_t(run) * size_t(dim_) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        c += run;
    }
    if (host_raw_) {
        ck(cudaMemcpyAsync(host_raw_ + int64_t(size_) * dim_, keys,
                           size_t(tokens) * size_t(dim_) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    const int first = size_ / ratio_;
    const int count = end / ratio_ - first;
    if (count > 0) {
        reserve_pooled(end / ratio_ - normalized_blocks_, stream);
        pool_raw_keys<<<unsigned(count), 128, 0, stream>>>(raw_, pooled_, first, count, ratio_, dim_, ring_, pooled_ring_);
        check_launch("pool_raw_keys");
    }
    size_ = end;
    raw_tracker().advance(this, end, ring_);
}

void QsaRawKeyCache::append_deferred(const float * keys, int tokens,
                                     std::vector<std::pair<const float *, float *>> & runs,
                                     std::vector<size_t> & bytes, QsaBlockJobs & pools, cudaStream_t stream) {
    if (!keys || tokens <= 0 || tokens > max_cells_ - size_) {
        throw std::invalid_argument("QSA raw-key cache: invalid append");
    }
    reserve_ring(tokens + size_ % ratio_ + 2 * ratio_ + kRollback, stream);
    const int end = size_ + tokens;
    for (int c = size_; c < end;) {
        const int run = std::min(end - c, ring_ - c % ring_);
        runs.push_back({keys + int64_t(c - size_) * dim_, raw_ + int64_t(c % ring_) * dim_});
        bytes.push_back(size_t(run) * size_t(dim_) * sizeof(float));
        c += run;
    }
    if (host_raw_) {
        ck(cudaMemcpyAsync(host_raw_ + int64_t(size_) * dim_, keys,
                           size_t(tokens) * size_t(dim_) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    const int first = size_ / ratio_, count = end / ratio_ - first;
    if (count > 0) {
        reserve_pooled(end / ratio_ - normalized_blocks_, stream);
        const int j = pools.count++;
        pools.in[j] = raw_;
        pools.out[j] = pooled_;
        pools.first[j] = first;
        pools.blocks[j] = count;
        pools.ring[j] = ring_;
        pools.pring[j] = pooled_ring_;
    }
}

void QsaRawKeyCache::normalize_deferred(QsaBlockJobs & norms) {
    const int count = complete_blocks() - normalized_blocks_;
    if (!count) return;
    const int j = norms.count++;
    norms.in[j] = pooled_;
    norms.out[j] = normalized_;
    norms.first[j] = normalized_blocks_;
    norms.blocks[j] = count;
    norms.pring[j] = pooled_ring_;
    normalized_blocks_ += count;
}

void QsaRawKeyCache::append_multi(const std::vector<QsaRawKeyCache *> & caches, const float * keys,
                                  const std::vector<int> & off, const std::vector<int> & tokens,
                                  const float * weight, int rotary, float theta, float epsilon, cudaStream_t stream) {
    if (caches.empty() || caches.size() > size_t(QsaBlockJobs::kMax) || off.size() != caches.size() ||
        tokens.size() != caches.size() || !keys || !weight || rotary < 2 || (rotary % 2) != 0 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(epsilon) || epsilon <= 0.f || !caches[0]) {
        throw std::invalid_argument("QSA raw-key cache (multi): invalid batch");
    }
    const int ratio = caches[0]->ratio_, dim = caches[0]->dim_;
    // Validate every cache before reserving or mutating any logical size.
    for (size_t i = 0; i < caches.size(); ++i) {
        const auto * c = caches[i];
        if (!c || c->ratio_ != ratio || c->dim_ != dim || rotary > dim || off[i] < 0 ||
            tokens[i] <= 0 || tokens[i] > c->max_cells_ - c->size_) {
            throw std::invalid_argument("QSA raw-key cache (multi): invalid cache or mixed shapes");
        }
        for (size_t j = 0; j < i; ++j) {
            if (caches[j] == c) throw std::invalid_argument("QSA raw-key cache (multi): duplicate cache");
        }
    }
    for (size_t i = 0; i < caches.size(); ++i) {
        auto * c = caches[i];
        c->reserve_ring(tokens[i] + c->size_ % ratio + 2 * ratio + kRollback, stream);
        const int end = c->size_ + tokens[i];
        if (end / ratio > c->size_ / ratio) c->reserve_pooled(end / ratio - c->normalized_blocks_, stream);
    }
    std::vector<int> new_sizes(caches.size());
    for (size_t i = 0; i < caches.size(); ++i) new_sizes[i] = caches[i]->size_ + tokens[i];
    std::vector<std::pair<const float *, float *>> runs;
    std::vector<size_t> bytes;
    QsaBlockJobs pools, norms;
    for (size_t i = 0; i < caches.size(); ++i) {
        caches[i]->append_deferred(keys + int64_t(off[i]) * dim, tokens[i], runs, bytes, pools, stream);
    }
    std::vector<ScatterItem> items;
    items.reserve(runs.size());
    for (size_t i = 0; i < runs.size(); ++i) {
        items.push_back({reinterpret_cast<const char *>(runs[i].first),
                         reinterpret_cast<char *>(runs[i].second), bytes[i]});
    }
    if (!items.empty()) scatter_copy(items.data(), int(items.size()), stream);
    int most = 0;
    for (int j = 0; j < pools.count; ++j) most = std::max(most, pools.blocks[j]);
    if (pools.count) {
        pool_raw_keys_multi<<<dim3(unsigned(most), unsigned(pools.count)), 128, 0, stream>>>(pools, ratio, dim);
        check_launch("pool_raw_keys_multi");
    }
    for (size_t i = 0; i < caches.size(); ++i) {
        auto * c = caches[i];
        const int count = new_sizes[i] / ratio - c->normalized_blocks_;
        if (count <= 0) continue;
        const int j = norms.count++;
        norms.in[j] = c->pooled_;
        norms.out[j] = c->normalized_;
        norms.first[j] = c->normalized_blocks_;
        norms.blocks[j] = count;
        norms.pring[j] = c->pooled_ring_;
    }
    most = 0;
    for (int j = 0; j < norms.count; ++j) most = std::max(most, norms.blocks[j]);
    if (norms.count) {
        int64_t last = 0;
        for (int j = 0; j < norms.count; ++j) {
            last = std::max(last, (int64_t(norms.first[j]) + norms.blocks[j] - 1) * ratio);
        }
        const float2 * tab = fn_rope_positions(last, rotary, theta, stream);
        norm_rope_blocks_multi<<<dim3(unsigned(most), unsigned(norms.count)), 32, 0, stream>>>(
            norms, weight, ratio, dim, rotary, theta, epsilon, tab);
        check_launch("norm_rope_blocks_multi");
    }
    // Commit logical sizes only after all copies and launches have succeeded.
    for (size_t i = 0; i < caches.size(); ++i) {
        auto * c = caches[i];
        c->size_ = new_sizes[i];
        c->normalized_blocks_ = new_sizes[i] / ratio;
        raw_tracker().advance(c, c->size_, c->ring_);
    }
}

void QsaRawKeyCache::append_multi_dpos(const std::vector<QsaRawKeyCache *> & caches, const float * keys,
                                       const std::vector<int> & off, const std::vector<int> & tokens,
                                       const float * weight, int rotary, float theta, float epsilon,
                                       const int * d_pos, const std::vector<int> & max_pos, cudaStream_t stream) {
    if (caches.empty() || caches.size() > size_t(QsaDposSeqs::kMax) || off.size() != caches.size() ||
        tokens.size() != caches.size() || max_pos.size() != caches.size() || !keys || !weight || !d_pos ||
        !caches[0] || rotary < 2 || (rotary % 2) != 0 ||
        !std::isfinite(theta) || theta <= 0.f || !std::isfinite(epsilon) || epsilon <= 0.f) {
        throw std::invalid_argument("QSA raw-key cache multi dpos: invalid batch");
    }
    const int ratio = caches[0]->ratio_, dim = caches[0]->dim_;
    const bool capturing = stream_is_capturing(stream);
    for (size_t i = 0; i < caches.size(); ++i) {
        const auto * c = caches[i];
        if (!c || c->ratio_ != ratio || c->dim_ != dim || rotary > dim || off[i] < 0 || max_pos[i] < 0 ||
            tokens[i] <= 0 || tokens[i] > c->max_cells_ - c->size_) {
            throw std::invalid_argument("QSA raw-key cache multi dpos: invalid cache or mixed shapes");
        }
        if (capturing && (c->ring_ < std::min(c->max_cells_, tokens[i] + ratio) ||
                          (c->pooled_ && c->pooled_ring_ < std::min(c->max_cells_ / ratio, tokens[i] / ratio + 2)))) {
            throw std::runtime_error("QSA raw-key cache multi dpos: ring must be reserved outside capture");
        }
    }
    QsaDposSeqs seqs{};
    seqs.count = int(caches.size());
    int64_t last_pos = 0;
    for (size_t i = 0; i < caches.size(); ++i) {
        auto * c = caches[i];
        if (!capturing) c->reserve_dpos(tokens[i], stream);
        float * host_dev = nullptr;
        if (c->host_raw_) ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&host_dev), c->host_raw_, 0));
        seqs.off[i] = off[i];
        seqs.n[i] = tokens[i];
        seqs.ring[i] = c->ring_;
        seqs.pring[i] = c->pooled_ring_;
        seqs.raw[i] = c->raw_;
        seqs.host_dev[i] = host_dev;
        seqs.pooled[i] = c->pooled_;
        seqs.normalized[i] = c->normalized_;
        last_pos = std::max(last_pos, int64_t(max_pos[i]) + tokens[i]);
    }
    const float2 * tab = fn_rope_positions(last_pos, rotary, theta, stream);
    if (tab) {
        qsa_append_norm_multi_dpos_k<<<unsigned(seqs.count), 256, 0, stream>>>(
            keys, seqs, weight, d_pos, ratio, dim, rotary, epsilon, tab);
        check_launch("qsa_append_norm_multi_dpos");
    } else {
        int max_blk = 1;
        for (size_t i = 0; i < caches.size(); ++i) max_blk = std::max(max_blk, tokens[i] / ratio + 2);
        qsa_append_pool_multi_dpos_k<<<unsigned(seqs.count), 256, 0, stream>>>(keys, seqs, d_pos, ratio, dim);
        check_launch("qsa_append_pool_multi_dpos");
        qsa_norm_rope_multi_dpos_notab_k<<<dim3(unsigned(max_blk), unsigned(seqs.count)), 32, 0, stream>>>(
            seqs, weight, d_pos, ratio, dim, rotary, theta, epsilon);
        check_launch("qsa_norm_rope_multi_dpos_notab");
    }
    for (size_t i = 0; i < caches.size(); ++i) {
        caches[i]->advance_dpos(tokens[i]);
        raw_tracker().advance(caches[i], caches[i]->size_, caches[i]->ring_);
    }
}

void QsaRawKeyCache::export_cells(int cells, float * raw, float * pooled, float * normalized,
                                  cudaStream_t stream) const {
    if (cells < 0 || cells > size_) throw std::invalid_argument("QSA raw-key cache: invalid export");
    const size_t row = size_t(dim_) * sizeof(float);
    if (raw && cells > 0) {
        if (host_raw_) {
            ck(cudaMemcpyAsync(raw, host_raw_, size_t(cells) * row, cudaMemcpyHostToHost, stream));
        } else {
            ck(cudaMemcpyAsync(raw, raw_, size_t(cells) * row, cudaMemcpyDeviceToHost, stream));
        }
    }
    const int blocks = cells / ratio_, nb = std::min(normalized_blocks_, blocks);
    if (pooled) {
        for (int b = nb; b < blocks; ++b) {
            ck(cudaMemcpyAsync(pooled + int64_t(b) * dim_, pooled_ + int64_t(b % pooled_ring_) * dim_,
                               row, cudaMemcpyDeviceToHost, stream));
        }
    }
    if (nb && normalized) {
        ck(cudaMemcpyAsync(normalized, normalized_, size_t(nb) * row, cudaMemcpyDeviceToHost, stream));
    }
}

void QsaRawKeyCache::import_cells(int cells, int normalized_blocks, const float * raw, const float * pooled,
                                  const float * normalized, cudaStream_t stream) {
    const int blocks = cells / ratio_;
    if (size_ != 0 || cells < 0 || cells > max_cells_ || !raw || normalized_blocks < 0 || normalized_blocks > blocks) {
        throw std::invalid_argument("QSA raw-key cache: invalid import");
    }
    const size_t row = size_t(dim_) * sizeof(float);
    if (host_raw_ && cells > 0) {
        ck(cudaMemcpyAsync(host_raw_, raw, size_t(cells) * row, cudaMemcpyDefault, stream));
    }
    for (int c = std::max(0, cells - ring_); c < cells;) {
        const int run = std::min(cells - c, ring_ - c % ring_);
        ck(cudaMemcpyAsync(raw_ + int64_t(c % ring_) * dim_, raw + int64_t(c) * dim_,
                           size_t(run) * row, cudaMemcpyDefault, stream));
        c += run;
    }
    if (normalized_blocks) {
        ck(cudaMemcpyAsync(normalized_, normalized, size_t(normalized_blocks) * row, cudaMemcpyDefault, stream));
    }
    size_ = cells;
    normalized_blocks_ = normalized_blocks;
    raw_tracker().set(this, std::max(0, cells - ring_));
    reserve_pooled(blocks - normalized_blocks, stream);
    if (pooled) {
        for (int b = normalized_blocks; b < blocks; ++b) {
            ck(cudaMemcpyAsync(pooled_ + int64_t(b % pooled_ring_) * dim_, pooled + int64_t(b) * dim_,
                               row, cudaMemcpyDefault, stream));
        }
    }
}

void QsaRawKeyCache::import_from(const QsaRawKeyCache & o, int cells, cudaStream_t stream) {
    if (o.ratio_ != ratio_ || o.dim_ != dim_ || cells < 0 || cells > o.size_ ||
        (!o.host_raw_ && o.ring_ < o.max_cells_)) {
        throw std::invalid_argument("QSA raw-key cache: invalid import from another cache");
    }
    const int nb = std::min(o.normalized_blocks_, cells / ratio_);
    import_cells(cells, nb, o.host_raw_ ? o.host_raw_ : o.raw_, nullptr, o.normalized_, stream);
    for (int b = nb; b < cells / ratio_; ++b) {
        ck(cudaMemcpyAsync(pooled_ + int64_t(b % pooled_ring_) * dim_,
                           o.pooled_ + int64_t(b % o.pooled_ring_) * dim_,
                           size_t(dim_) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
}

void QsaRawKeyCache::truncate(int cells) {
    if (cells < 0 || cells > size_) throw std::invalid_argument("QSA raw-key cache: invalid truncate");
    // Fold size_ into the tracker in case inline advance_dpos() moved size_ during graph replay.
    raw_tracker().advance(this, size_, ring_);
    const int lo = raw_tracker().get(this);
    const int b0 = (cells / ratio_) * ratio_;
    if (host_raw_ && (cells % ratio_) != 0 && b0 < lo) {
        ck(cudaDeviceSynchronize());
        for (int c = b0; c < cells;) {
            const int run = std::min(cells - c, ring_ - c % ring_);
            ck(cudaMemcpy(raw_ + int64_t(c % ring_) * dim_, host_raw_ + int64_t(c) * dim_,
                          size_t(run) * size_t(dim_) * sizeof(float), cudaMemcpyHostToDevice));
            c += run;
        }
    }
    size_ = cells;
    normalized_blocks_ = std::min(normalized_blocks_, cells / ratio_);
}

void qsa_gather_flat_bf16(const __nv_bfloat16 * keys, const __nv_bfloat16 * values,
                          const QsaDeviceSelection & selected, __nv_bfloat16 * gathered_keys,
                          __nv_bfloat16 * gathered_values, int cells, int heads, int dim, cudaStream_t stream) {
    if (!keys || !values || !selected.positions || !selected.valid || !gathered_keys || !gathered_values ||
        selected.width <= 0 || cells <= 0 || heads <= 0 || dim <= 0 ||
        int64_t(heads) * dim > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("QSA flat gather: invalid dimensions or pointer");
    }
    gather_flat_bf16<<<unsigned(selected.width), 256, 0, stream>>>(
        keys, values, selected.positions, selected.valid,
        gathered_keys, gathered_values, selected.width, cells, heads * dim);
    check_launch("gather_flat_bf16");
}

void qsa_attention_selected(const float * query, const __nv_bfloat16 * gathered_keys,
                            const __nv_bfloat16 * gathered_values, const uint8_t * valid,
                            float * output, int width, int heads, int kv_heads, int dim, cudaStream_t stream) {
    if (!query || !gathered_keys || !gathered_values || !valid || !output ||
        width <= 0 || width > 8192 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0 ||
        dim <= 0 || dim > 256) {
        throw std::invalid_argument("QSA selected attention: invalid dimensions or pointer");
    }
    attention_selected<<<unsigned(heads), 128, size_t(width) * sizeof(float), stream>>>(
        query, gathered_keys, gathered_values, valid, output, width, heads, kv_heads, dim);
    check_launch("attention_selected");
}

}  // namespace tqllm_cuda
