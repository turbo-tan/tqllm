// Native AMD ROCm/HIP wave32 QsaGather (compact device buffer for host-resident K/V + 4-way set-associative
// LRU device cache), qsa_project, and qsa_gather_rows (zero CUB/rocPRIM dependency).
#include "qsa_select.cuh"
#include "qsa_gather_state.hpp"
#include "hip_device.cuh"
#include "radix_topk.cuh"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace tqllm_cuda {
namespace {

using tqllm_hip::check_hip;
using tqllm_hip::check_launch;
using tqllm_hip::kWave32Mask;
using tqllm_hip::shfl;
using tqllm_hip::shfl_xor;

void ck(cudaError_t e, const char * where = "qsa_gather_hip", int line = __builtin_LINE()) {
    check_hip(e, where, line);
}

// Device twin of qsa_gather_state.hpp::qsa_cache_set (exact bit-identical golden-ratio set mapping).
__device__ __forceinline__ int qsa_cache_set_dev(int c, int sets) noexcept {
    if (sets <= 1) return 0;
    const uint32_t u = uint32_t(c), s = uint32_t(sets);
    if ((s & (s - 1u)) == 0u) {
        const int sh = __ffs(int(s)) - 1;
        const uint32_t q = u >> sh, r = u & (s - 1u);
        uint32_t m = q * 0x9e3779b9u;
        m ^= m >> 16;
        return int((r + m) & (s - 1u));
    }
    const uint32_t q = u / s, r = u % s;
    uint32_t m = q * 0x9e3779b9u;
    m ^= m >> 16;
    return int((r + m) % s);
}

// ---- Recursive multi-level wave32 exclusive sum over int32 arrays (replaces cub::DeviceScan::ExclusiveSum) ----
constexpr int kScanBlock = 256;

size_t excl_scan_temp_bytes(int n) {
    size_t words = 0;
    int cur = n;
    while (cur > kScanBlock) {
        const int nb = (cur + kScanBlock - 1) / kScanBlock;
        words += size_t(nb) * 2u;  // block_sums + scanned_sums
        cur = nb;
    }
    return words * sizeof(uint32_t);
}

__global__ void __launch_bounds__(256) excl_scan_blocks_k(
    const uint32_t * __restrict__ in, uint32_t * __restrict__ out,
    uint32_t * __restrict__ block_sums, int n
) {
    __shared__ uint32_t warp_tot[8];
    const int i = int(blockIdx.x) * kScanBlock + int(threadIdx.x);
    const uint32_t v = (i < n) ? in[i] : 0u;
    uint32_t excl = 0u;
    const uint32_t total = common::block_excl_scan_u32<kScanBlock>(v, warp_tot, excl);
    if (i < n) out[i] = excl;
    if (block_sums && threadIdx.x == 0u) block_sums[blockIdx.x] = total;
}

__global__ void __launch_bounds__(256) excl_scan_add_offsets_k(
    uint32_t * __restrict__ out, const uint32_t * __restrict__ block_offsets, int n
) {
    const int i = int(blockIdx.x) * kScanBlock + int(threadIdx.x);
    if (i < n) out[i] += block_offsets[blockIdx.x];
}

void device_exclusive_sum_u32(const uint32_t * in, uint32_t * out, int n,
                              uint32_t * temp, size_t temp_words, cudaStream_t stream) {
    if (n <= 0) return;
    const int nb = (n + kScanBlock - 1) / kScanBlock;
    if (nb == 1) {
        excl_scan_blocks_k<<<1u, kScanBlock, 0, stream>>>(in, out, nullptr, n);
        check_launch("excl_scan_blocks_k");
        return;
    }
    if (temp_words < size_t(nb) * 2u) {
        throw std::runtime_error("QSA gather scan: insufficient exclusive-sum temp scratch");
    }
    uint32_t * sums = temp;
    uint32_t * scanned = temp + size_t(nb);
    excl_scan_blocks_k<<<unsigned(nb), kScanBlock, 0, stream>>>(in, out, sums, n);
    check_launch("excl_scan_blocks_k");
    device_exclusive_sum_u32(sums, scanned, nb, temp + size_t(nb) * 2u, temp_words - size_t(nb) * 2u, stream);
    excl_scan_add_offsets_k<<<unsigned(nb), kScanBlock, 0, stream>>>(out, scanned, n);
    check_launch("excl_scan_add_offsets_k");
}

// ---- qsa_project & qsa_gather_rows ----
__global__ void __launch_bounds__(256) project_k(
    const __half * __restrict__ x, const __half * __restrict__ w, float * __restrict__ y,
    int r0, int rows, int hidden
) {
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int r = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp;
    const int i = int(blockIdx.y);
    if (r >= rows) return;
    const uint4 * xr = reinterpret_cast<const uint4 *>(x + int64_t(i) * hidden) + lane;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(r0 + r) * hidden) + lane;
    float s = 0.0f;
    for (int j = 0; j < hidden / 256; ++j) {
        const uint4 xv = xr[j * 32], wv = wr[j * 32];
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 xf = __half22float2(__builtin_bit_cast(__half2, xw[e]));
            const float2 wf = __half22float2(__builtin_bit_cast(__half2, ww[e]));
            s = fmaf(wf.x, xf.x, s);
            s = fmaf(wf.y, xf.y, s);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += shfl_xor(kWave32Mask, s, o);
    if (lane == 0) y[int64_t(i) * rows + r] = s;
}

template <class Word>
__global__ void __launch_bounds__(256) gather_plane_k(
    const Word * __restrict__ plane, const int32_t * __restrict__ positions, Word * __restrict__ out,
    int64_t words, int row_words
) {
    const int64_t i = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (i < words) out[i] = plane[int64_t(positions[i / row_words]) * row_words + (i % row_words)];
}

template <class Word>
void launch_gather_plane(const void * plane, const int32_t * positions, int count, int row_bytes,
                         void * out, cudaStream_t stream) {
    const int row_words = row_bytes / int(sizeof(Word));
    const int64_t words = int64_t(count) * row_words;
    gather_plane_k<<<unsigned((words + 255) / 256), 256, 0, stream>>>(
        static_cast<const Word *>(plane), positions, static_cast<Word *>(out), words, row_words);
}

// ---- QsaGather device kernels ----
__global__ void __launch_bounds__(256) gather_mark_k(
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid,
    int tokens, int width, int first_cells, int * __restrict__ flags,
    const int * __restrict__ d_pos, int d_pos_add
) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    if (valid[i] && pos >= 0 && pos < cut) flags[pos] = 1;
}

__device__ void step_cache_epoch(uint32_t * cache_ctl, int * tag, uint32_t * stamp, int cache_rows) {
    if (!cache_ctl) return;
    __shared__ int s_wrap;
    if (threadIdx.x == 0u) {
        const uint32_t next = cache_ctl[0] + 1u;
        const bool wrap = next >= 0x7ffffffeu;
        s_wrap = wrap ? 1 : 0;
        cache_ctl[0] = wrap ? 1u : next;
        cache_ctl[1] = 0u;
    }
    __syncthreads();
    if (s_wrap) {
        for (int i = int(threadIdx.x); i < cache_rows; i += int(blockDim.x)) {
            tag[i] = -1;
            stamp[i] = 0u;
        }
    }
}

__global__ void __launch_bounds__(256) gather_cache_begin_k(
    uint32_t * cache_ctl, int * tag, uint32_t * stamp, int cache_rows
) {
    step_cache_epoch(cache_ctl, tag, stamp, cache_rows);
}

__device__ __forceinline__ int lookup_cache_slot(int c, int cache_rows, const int * tag) {
    if (cache_rows >= 4) {
        const int s = qsa_cache_set_dev(c, cache_rows >> 2);
        const int4 t4 = reinterpret_cast<const int4 *>(tag)[s];
        if (t4.x == c) return (s << 2);
        if (t4.y == c) return (s << 2) + 1;
        if (t4.z == c) return (s << 2) + 2;
        if (t4.w == c) return (s << 2) + 3;
        return -1;
    }
    for (int w = 0; w < cache_rows; ++w) {
        if (tag[w] == c) return w;
    }
    return -1;
}

__device__ __forceinline__ void reduce_cta_counters(int lane, uint32_t my_host, uint32_t my_hit,
                                                    unsigned long long * counters) {
    __shared__ uint32_t s_cnt[2];
    if (threadIdx.x < 2u) s_cnt[threadIdx.x] = 0u;
    __syncthreads();
    if (lane == 0 && my_host) {
        atomicAdd(&s_cnt[0], my_host);
        if (my_hit) atomicAdd(&s_cnt[1], my_hit);
    }
    __syncthreads();
    if (threadIdx.x == 0u && s_cnt[0]) {
        atomicAdd(counters, static_cast<unsigned long long>(s_cnt[0]));
        if (s_cnt[1]) atomicAdd(counters + 1, static_cast<unsigned long long>(s_cnt[1]));
    }
}

__device__ __forceinline__ void gather_copy_row(
    int c, int64_t dst, int lane, const uint4 * __restrict__ keys, const uint4 * __restrict__ values,
    uint4 * __restrict__ k_out, uint4 * __restrict__ v_out, int k_rv, int v_rv,
    int host_cells, int cache_rows, const int * __restrict__ tag, uint32_t * __restrict__ stamp,
    uint32_t * __restrict__ cache_ctl, int32_t * __restrict__ miss_cells,
    const uint4 * __restrict__ ck_buf, const uint4 * __restrict__ cv_buf,
    uint32_t epoch_hit, uint32_t & my_host, uint32_t & my_hit
) {
    const uint4 * ks = keys + int64_t(c) * k_rv;
    const uint4 * vs = values + int64_t(c) * v_rv;
    bool hit = false;
    if (c < host_cells) {
        if (cache_rows > 0) {
            const int slot = lookup_cache_slot(c, cache_rows, tag);
            if (slot >= 0) {
                hit = true;
                ks = ck_buf + int64_t(slot) * k_rv;
                vs = cv_buf + int64_t(slot) * v_rv;
                if (lane == 0) stamp[slot] = epoch_hit;
            } else if (lane == 0) {
                miss_cells[atomicAdd(&cache_ctl[1], 1u)] = c;
            }
        }
        if (lane == 0) {
            ++my_host;
            if (hit) ++my_hit;
        }
    }
    for (int j = lane; j < k_rv; j += 32) k_out[dst * k_rv + j] = ks[j];
    for (int j = lane; j < v_rv; j += 32) v_out[dst * v_rv + j] = vs[j];
}

__global__ void __launch_bounds__(256) gather_rows_k(
    const int * __restrict__ flags, const int * __restrict__ map, int cells,
    const uint4 * __restrict__ keys, const uint4 * __restrict__ values,
    uint4 * __restrict__ k_out, uint4 * __restrict__ v_out, int k_rv, int v_rv,
    int host_cells, int cache_rows, const int * __restrict__ tag, uint32_t * __restrict__ stamp,
    uint32_t * __restrict__ cache_ctl, int32_t * __restrict__ miss_cells,
    const uint4 * __restrict__ ck_buf, const uint4 * __restrict__ cv_buf,
    unsigned long long * __restrict__ counters
) {
    const int warp_gid = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int grid_warps = int((gridDim.x * blockDim.x) >> 5);
    const uint32_t epoch_hit = cache_ctl ? ((cache_ctl[0] << 1) | 1u) : 0u;
    uint32_t my_host = 0u, my_hit = 0u;
    for (int c = warp_gid; c < cells; c += grid_warps) {
        if (!flags[c]) continue;
        gather_copy_row(c, int64_t(map[c]), lane, keys, values, k_out, v_out, k_rv, v_rv,
                        host_cells, cache_rows, tag, stamp, cache_ctl, miss_cells, ck_buf, cv_buf,
                        epoch_hit, my_host, my_hit);
    }
    reduce_cta_counters(lane, my_host, my_hit, counters);
}

__global__ void __launch_bounds__(256) gather_fill_lru_k(
    const int32_t * __restrict__ miss_cells, const uint32_t * __restrict__ cache_ctl,
    const int * __restrict__ map, int cache_rows, int * __restrict__ tag, uint32_t * __restrict__ stamp,
    const uint4 * __restrict__ k_out, const uint4 * __restrict__ v_out,
    uint4 * __restrict__ ck_buf, uint4 * __restrict__ cv_buf, int k_rv, int v_rv
) {
    const uint32_t warp_gid = uint32_t((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const uint32_t grid_warps = uint32_t((gridDim.x * blockDim.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const uint32_t n_miss = cache_ctl[1], cur_base = cache_ctl[0] << 1;
    for (uint32_t m = warp_gid; m < n_miss; m += grid_warps) {
        const int c = miss_cells[m];
        int set_base = 0, ways = cache_rows;
        if (cache_rows >= 4) {
            set_base = qsa_cache_set_dev(c, cache_rows >> 2) << 2;
            ways = 4;
        }
        int claimed = -1;
        if (lane == 0) {
            for (int attempt = 0; attempt < ways; ++attempt) {
                int best_w = -1;
                uint32_t best_st = cur_base;
                for (int w = 0; w < ways; ++w) {
                    const uint32_t st = __hip_atomic_load(&stamp[set_base + w], __ATOMIC_RELAXED,
                                                          __HIP_MEMORY_SCOPE_AGENT);
                    if (st < best_st) {
                        best_st = st;
                        best_w = w;
                    }
                }
                if (best_w < 0) break;
                if (atomicCAS(&stamp[set_base + best_w], best_st, cur_base) == best_st) {
                    claimed = set_base + best_w;
                    break;
                }
            }
        }
        claimed = shfl(kWave32Mask, claimed, 0);
        if (claimed < 0) continue;
        const int64_t src = int64_t(map[c]), dst = int64_t(claimed);
        for (int j = lane; j < k_rv; j += 32) ck_buf[dst * k_rv + j] = k_out[src * k_rv + j];
        for (int j = lane; j < v_rv; j += 32) cv_buf[dst * v_rv + j] = v_out[src * v_rv + j];
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif
        if (lane == 0) tag[claimed] = c;
    }
}

__global__ void __launch_bounds__(256) gather_remap_k(
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid,
    int tokens, int width, int first_cells, const int * __restrict__ map,
    int32_t * __restrict__ out, const int * __restrict__ d_pos, int d_pos_add
) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    out[i] = (valid[i] && pos >= 0 && pos < cut) ? map[pos] : -1;
}

__global__ void __launch_bounds__(256) gather_begin_k(
    unsigned * ctl, uint32_t * cache_ctl, int * tag, uint32_t * stamp, int cache_rows
) {
    if (threadIdx.x == 0u) {
        if (++ctl[0] == 0u) ctl[0] = 1u;
        ctl[1] = 0u;
    }
    step_cache_epoch(cache_ctl, tag, stamp, cache_rows);
}

__global__ void __launch_bounds__(256) gather_mark_list_k(
    const int32_t * __restrict__ positions, const uint8_t * __restrict__ valid,
    int tokens, int width, int first_cells, unsigned * __restrict__ stamp,
    int * __restrict__ map, int * __restrict__ list, unsigned * __restrict__ ctl,
    const int * __restrict__ d_pos, int d_pos_add
) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    if (!valid[i] || pos < 0 || pos >= cut) return;
    const unsigned e = ctl[0];
    if (atomicExch(stamp + pos, e) != e) {
        const int j = int(atomicAdd(ctl + 1, 1u));
        map[pos] = j;
        list[j] = pos;
    }
}

__global__ void __launch_bounds__(256) gather_rows_list_k(
    const int * __restrict__ list, const unsigned * __restrict__ ctl,
    const uint4 * __restrict__ keys, const uint4 * __restrict__ values,
    uint4 * __restrict__ k_out, uint4 * __restrict__ v_out, int k_rv, int v_rv,
    int host_cells, int cache_rows, const int * __restrict__ tag, uint32_t * __restrict__ stamp,
    uint32_t * __restrict__ cache_ctl, int32_t * __restrict__ miss_cells,
    const uint4 * __restrict__ ck_buf, const uint4 * __restrict__ cv_buf,
    unsigned long long * __restrict__ counters
) {
    const int warp_gid = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = int(threadIdx.x) & 31;
    const int grid_warps = int((gridDim.x * blockDim.x) >> 5);
    const int n_list = int(ctl[1]);
    const uint32_t epoch_hit = cache_ctl ? ((cache_ctl[0] << 1) | 1u) : 0u;
    uint32_t my_host = 0u, my_hit = 0u;
    for (int j = warp_gid; j < n_list; j += grid_warps) {
        gather_copy_row(list[j], int64_t(j), lane, keys, values, k_out, v_out, k_rv, v_rv,
                        host_cells, cache_rows, tag, stamp, cache_ctl, miss_cells, ck_buf, cv_buf,
                        epoch_hit, my_host, my_hit);
    }
    reduce_cta_counters(lane, my_host, my_hit, counters);
}

bool g_gather_scan = false;

}  // namespace

void qsa_project(const __half * x, const __half * w, float * y, int r0, int rows, int n, int hidden,
                 cudaStream_t stream) {
    if (!x || !w || !y || rows <= 0 || n <= 0 || hidden <= 0 || (hidden % 256) != 0) {
        throw std::invalid_argument("QSA projection: hidden size must be a multiple of 256");
    }
    project_k<<<dim3(unsigned((rows + 7) / 8), unsigned(n)), 256, 0, stream>>>(x, w, y, r0, rows, hidden);
    check_launch("project_k");
}

void qsa_gather_rows(const void * plane, const int32_t * positions, int count, int row_bytes, void * out,
                     cudaStream_t stream) {
    if (!plane || !positions || !out || count <= 0 || row_bytes <= 0 || (row_bytes % 8) != 0) {
        throw std::invalid_argument("QSA row gather: invalid plane or row size");
    }
    if ((row_bytes % 16) == 0) launch_gather_plane<uint4>(plane, positions, count, row_bytes, out, stream);
    else launch_gather_plane<uint2>(plane, positions, count, row_bytes, out, stream);
    check_launch("gather_plane_k");
}

void qsa_gather_set_scan(bool on) { g_gather_scan = on; }

struct QsaGather::Scratch : QsaScratchState {
    ~Scratch() { if (owned) release_all([](void * p) { (void) cudaFree(p); }); }
    void need(int max_cells, int max_rows, size_t k_rb, size_t v_rb, cudaStream_t stream) {
        qsa_scratch_need(
            *this, max_cells, max_rows, k_rb, v_rb,
            [](size_t bytes) -> void * {
                void * p = nullptr;
                ck(cudaMalloc(&p, bytes));
                return p;
            },
            [](void * p, size_t bytes) { ck(cudaMemset(p, 0, bytes)); },
            [](void *, void *, int n) -> size_t { return excl_scan_temp_bytes(n); },
            [stream] { if (stream) ck(cudaStreamSynchronize(stream)); },
            [](void * p) { (void) cudaFree(p); });
    }
};

static QsaGather::Scratch & shared_gather_scratch() {
    static QsaGather::Scratch g;
    return g;
}

int QsaGather::shared_rows() { return shared_gather_scratch().rows; }
int QsaGather::scratch_rows() const { return sc_ ? sc_->rows : 0; }
int QsaGather::scratch_cells() const { return sc_ ? sc_->cells : 0; }
void QsaGather::reserve_scratch(int max_cells, int max_rows, cudaStream_t stream) {
    if (sc_) sc_->need(max_cells, max_rows, row_k_bytes_, row_v_bytes_, stream);
}

size_t QsaGather::shrink_shared(int max_rows) {
    Scratch & g = shared_gather_scratch();
    return qsa_scratch_shrink(
        g, max_rows,
        [] { ck(cudaDeviceSynchronize()); },
        [](void * p) { (void) cudaFree(p); },
        [&g](int keep_cells, int rows, size_t k_rb, size_t v_rb) { g.need(keep_cells, rows, k_rb, v_rb, nullptr); });
}

QsaGather::QsaGather(int max_cells, size_t row_k_bytes, size_t row_v_bytes, int cache_rows, int max_rows, bool shared)
    : row_k_bytes_(row_k_bytes), row_v_bytes_(row_v_bytes), cache_rows_(std::max(0, cache_rows)) {
    if (max_cells <= 0 || row_k_bytes == 0 || row_v_bytes == 0 || (row_k_bytes % 16) != 0 || (row_v_bytes % 16) != 0) {
        throw std::invalid_argument("QSA gather: invalid shape");
    }
    if (shared) {
        sc_ = &shared_gather_scratch();
    } else {
        own_ = std::make_unique<Scratch>();
        own_->owned = true;
        own_->scan = g_gather_scan;
        sc_ = own_.get();
    }
    try {
        ck(cudaMalloc(&counters_, 3 * sizeof(unsigned long long)));
        ck(cudaMemset(counters_, 0, 3 * sizeof(unsigned long long)));
        if (cache_rows_) {
            ck(cudaMalloc(&tag_, size_t(cache_rows_) * sizeof(int)));
            ck(cudaMemset(tag_, 0xff, size_t(cache_rows_) * sizeof(int)));
            ck(cudaMalloc(&stamp_, size_t(cache_rows_) * sizeof(uint32_t)));
            ck(cudaMemset(stamp_, 0, size_t(cache_rows_) * sizeof(uint32_t)));
            ck(cudaMalloc(&ck_, size_t(cache_rows_) * row_k_bytes_));
            ck(cudaMalloc(&cv_, size_t(cache_rows_) * row_v_bytes_));
        }
        sc_->need(max_cells, max_rows, row_k_bytes_, row_v_bytes_, nullptr);
    } catch (...) {
        (void) cudaFree(tag_);
        (void) cudaFree(stamp_);
        (void) cudaFree(ck_);
        (void) cudaFree(cv_);
        (void) cudaFree(counters_);
        throw;
    }
}

QsaGather::~QsaGather() {
    (void) cudaFree(tag_);
    (void) cudaFree(stamp_);
    (void) cudaFree(ck_);
    (void) cudaFree(cv_);
    (void) cudaFree(counters_);
}

const void * QsaGather::keys() const { return sc_->k; }
const void * QsaGather::values() const { return sc_->v; }
const int32_t * QsaGather::positions() const { return static_cast<const int32_t *>(sc_->pos); }

void QsaGather::reset_cache(const void * keys, cudaStream_t stream) {
    if (!cache_rows_) return;
    ck(cudaMemsetAsync(tag_, 0xff, size_t(cache_rows_) * sizeof(int), stream), "reset_cache(tag)");
    ck(cudaMemsetAsync(stamp_, 0, size_t(cache_rows_) * sizeof(uint32_t), stream), "reset_cache(stamp)");
    ck(cudaMemsetAsync(counters_ + 2, 0, sizeof(unsigned long long), stream), "reset_cache(epoch)");
    cached_keys_ = keys;
    cached_below_ = replay_below_;
}

void QsaGather::run(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                    const void * keys, const void * values, cudaStream_t stream, int host_cells, int written_from,
                    const int * d_pos, int d_pos_add) {
    const int cells = first_cells + tokens - 1;
    if (tokens <= 0 || width <= 0 || cells <= 0) throw std::invalid_argument("QSA gather: invalid call");
    Scratch & g = *sc_;
    g.need(cells, tokens * width, row_k_bytes_, row_v_bytes_, stream);
    const int items = tokens * width;
    const int krv = int(row_k_bytes_ / 16u), vrv = int(row_v_bytes_ / 16u);
    const int cached = cache_rows_ ? std::min(host_cells, cells) : 0;
    if (cache_rows_) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
        if ((keys != cached_keys_ || written_from < cached_below_) && (!d_pos || !capturing)) reset_cache(keys, stream);
        if (capturing) replay_below_ = std::max(replay_below_, d_pos ? std::max(0, host_cells) : cached);
    }
    cached_below_ = std::max({cached_below_, cached, replay_below_});
    uint32_t * const cache_ctl = cached > 0 ? reinterpret_cast<uint32_t *>(counters_ + 2) : nullptr;
    int32_t * const miss_cells = static_cast<int32_t *>(g.pos);

    if (g.scan) {
        ck(cudaMemsetAsync(g.flags, 0, size_t(cells) * sizeof(int), stream), "gather_scan_memset");
        gather_mark_k<<<unsigned((items + 255) / 256), 256, 0, stream>>>(
            positions, valid, tokens, width, first_cells, static_cast<int *>(g.flags), d_pos, d_pos_add);
        check_launch("gather_mark_k");
        device_exclusive_sum_u32(static_cast<const uint32_t *>(g.flags), static_cast<uint32_t *>(g.map),
                                 cells, static_cast<uint32_t *>(g.temp), g.temp_bytes / sizeof(uint32_t), stream);
        if (cache_ctl) {
            gather_cache_begin_k<<<1u, 256, 0, stream>>>(cache_ctl, tag_, stamp_, cache_rows_);
            check_launch("gather_cache_begin_k");
        }
        const int row_blocks = std::max<int>(1, int(std::min<int64_t>((int64_t(cells) * 32 + 255) / 256, 2048)));
        gather_rows_k<<<unsigned(row_blocks), 256, 0, stream>>>(
            static_cast<const int *>(g.flags), static_cast<const int *>(g.map), cells,
            static_cast<const uint4 *>(keys), static_cast<const uint4 *>(values),
            static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv,
            std::max(0, host_cells), cached > 0 ? cache_rows_ : 0, tag_, stamp_, cache_ctl, miss_cells,
            static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
        check_launch("gather_rows_k");
    } else {
        gather_begin_k<<<1u, 256, 0, stream>>>(static_cast<unsigned *>(g.ctl), cache_ctl, tag_, stamp_, cache_rows_);
        check_launch("gather_begin_k");
        gather_mark_list_k<<<unsigned((items + 255) / 256), 256, 0, stream>>>(
            positions, valid, tokens, width, first_cells, static_cast<unsigned *>(g.flags),
            static_cast<int *>(g.map), static_cast<int *>(g.list), static_cast<unsigned *>(g.ctl), d_pos, d_pos_add);
        check_launch("gather_mark_list_k");
        const int list_blocks = std::max<int>(1, int(std::min<int64_t>((int64_t(items) * 32 + 255) / 256, 1024)));
        gather_rows_list_k<<<unsigned(list_blocks), 256, 0, stream>>>(
            static_cast<const int *>(g.list), static_cast<const unsigned *>(g.ctl),
            static_cast<const uint4 *>(keys), static_cast<const uint4 *>(values),
            static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv,
            std::max(0, host_cells), cached > 0 ? cache_rows_ : 0, tag_, stamp_, cache_ctl, miss_cells,
            static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
        check_launch("gather_rows_list_k");
    }
    if (cache_ctl) {
        const int fill_blocks = std::max<int>(1, int(std::min<int64_t>((int64_t(std::min(items, cache_rows_)) * 32 + 255) / 256, 144)));
        gather_fill_lru_k<<<unsigned(fill_blocks), 256, 0, stream>>>(
            miss_cells, cache_ctl, static_cast<const int *>(g.map), cache_rows_, tag_, stamp_,
            static_cast<const uint4 *>(g.k), static_cast<const uint4 *>(g.v),
            static_cast<uint4 *>(ck_), static_cast<uint4 *>(cv_), krv, vrv);
        check_launch("gather_fill_lru_k");
    }
    gather_remap_k<<<unsigned((items + 255) / 256), 256, 0, stream>>>(
        positions, valid, tokens, width, first_cells, static_cast<const int *>(g.map),
        static_cast<int32_t *>(g.pos), d_pos, d_pos_add);
    check_launch("gather_remap_k");
}

QsaGather::Stats QsaGather::stats() const {
    unsigned long long c[2] = {0ull, 0ull};
    ck(cudaMemcpy(c, counters_, sizeof(c), cudaMemcpyDeviceToHost), "stats");
    return {c[0], c[1]};
}

}  // namespace tqllm_cuda
