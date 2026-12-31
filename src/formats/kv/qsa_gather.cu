// QsaGather (qsa_select.cuh): selected K/V rows copied into one compact device buffer before QSA attention when part
// of the K/V lives in host memory, the plain row gather and the indexer projection; split from qsa_select.cu (file size limit)
#include "qsa_select.cuh"
#include "qsa_gather_state.hpp"
#include "radix_topk.cuh"
#include <climits>
#include <cstdio>
#include <cstring>
#include <string>
#include <memory>
#include <stdexcept>
#include <vector>

namespace tqllm_cuda {
namespace {
void ck(cudaError_t e, const char * where = "qsa_gather", int line = __builtin_LINE()) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e) +
                                 " (qsa_gather.cu:" + std::to_string(line) + ")");
}

// Recursive multi-level 256-thread exclusive sum over uint32_t arrays (zero CUB dependency).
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

__global__ void __launch_bounds__(256) excl_scan_blocks_k(const uint32_t * __restrict__ in, uint32_t * __restrict__ out,
                                                          uint32_t * __restrict__ block_sums, int n) {
    __shared__ uint32_t warp_tot[8];
    const int i = int(blockIdx.x) * kScanBlock + int(threadIdx.x);
    const uint32_t v = i < n ? in[i] : 0u;
    uint32_t excl = 0u;
    const uint32_t total = common::block_excl_scan_u32<kScanBlock>(v, warp_tot, excl);
    if (i < n) out[i] = excl;
    if (block_sums && threadIdx.x == 0u) block_sums[blockIdx.x] = total;
}

__global__ void __launch_bounds__(256) excl_scan_add_offsets_k(uint32_t * __restrict__ out,
                                                               const uint32_t * __restrict__ block_offsets, int n) {
    const int i = int(blockIdx.x) * kScanBlock + int(threadIdx.x);
    if (i < n) out[i] += block_offsets[blockIdx.x];
}

void device_exclusive_sum_u32(const uint32_t * in, uint32_t * out, int n, uint32_t * temp, size_t temp_words,
                              cudaStream_t stream) {
    if (n <= 0) return;
    const int nb = (n + kScanBlock - 1) / kScanBlock;
    if (nb == 1) {
        excl_scan_blocks_k<<<1u, kScanBlock, 0, stream>>>(in, out, nullptr, n);
        ck(cudaGetLastError(), "excl_scan_blocks_k");
        return;
    }
    if (temp_words < size_t(nb) * 2u)
        throw std::runtime_error("QSA gather scan: insufficient exclusive-sum temp scratch");
    uint32_t * sums = temp;
    uint32_t * scanned = temp + size_t(nb);
    excl_scan_blocks_k<<<unsigned(nb), kScanBlock, 0, stream>>>(in, out, sums, n);
    ck(cudaGetLastError(), "excl_scan_blocks_k");
    device_exclusive_sum_u32(sums, scanned, nb, temp + size_t(nb) * 2u, temp_words - size_t(nb) * 2u, stream);
    excl_scan_add_offsets_k<<<unsigned(nb), kScanBlock, 0, stream>>>(out, scanned, n);
    ck(cudaGetLastError(), "excl_scan_add_offsets_k");
}

// one warp per (row, output): a lane sums its 8 columns of every 256 in order, then a fixed warp reduction
__global__ void project_k(const __half * x, const __half * w, float * y, int r0, int rows, int hidden) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * (blockDim.x / 32) + warp, i = blockIdx.y;
    if (r >= rows) return;
    const uint4 * xr = reinterpret_cast<const uint4 *>(x + int64_t(i) * hidden) + lane;
    const uint4 * wr = reinterpret_cast<const uint4 *>(w + int64_t(r0 + r) * hidden) + lane;
    float s = 0.f;
    for (int j = 0; j < hidden / 256; ++j) {
        const uint4 xv = xr[j * 32], wv = wr[j * 32];
        __half xh[8], wh[8];
        memcpy(xh, &xv, sizeof(xh));
        memcpy(wh, &wv, sizeof(wh));
#pragma unroll
        for (int e = 0; e < 8; ++e) s = fmaf(__half2float(wh[e]), __half2float(xh[e]), s);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) y[int64_t(i) * rows + r] = s;
}

template <class Word>
__global__ void gather_plane_k(const Word * __restrict__ plane, const int32_t * __restrict__ positions, Word * __restrict__ out,
                               int64_t words, int row_words) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words) out[i] = plane[int64_t(positions[i / row_words]) * row_words + i % row_words];
}
template <class Word>
void launch_gather_plane(const void * plane, const int32_t * positions, int count, int row_bytes, void * out, cudaStream_t stream) {
    const int row_words = row_bytes / int(sizeof(Word));
    const int64_t words = int64_t(count) * row_words;
    gather_plane_k<<<unsigned((words + 255) / 256), 256, 0, stream>>>(static_cast<const Word *>(plane), positions,
                                                                      static_cast<Word *>(out), words, row_words);
}
}  // namespace
void qsa_project(const __half * x, const __half * w, float * y, int r0, int rows, int n, int hidden, cudaStream_t stream) {
    if (!x || !w || !y || rows <= 0 || n <= 0 || hidden <= 0 || hidden % 256)
        throw std::invalid_argument("QSA projection: hidden size must be a multiple of 256");
    project_k<<<dim3(unsigned((rows + 7) / 8), unsigned(n)), 256, 0, stream>>>(x, w, y, r0, rows, hidden);
    ck(cudaGetLastError(), "project_k");
}
void qsa_gather_rows(const void * plane, const int32_t * positions, int count, int row_bytes, void * out, cudaStream_t stream) {
    if (!plane || !positions || !out || count <= 0 || row_bytes <= 0 || row_bytes % 8)
        throw std::invalid_argument("QSA row gather: invalid plane or row size");
    if (row_bytes % 16 == 0) launch_gather_plane<uint4>(plane, positions, count, row_bytes, out, stream);
    else launch_gather_plane<uint2>(plane, positions, count, row_bytes, out, stream);
    ck(cudaGetLastError(), "gather_plane_k");
}
namespace {
__global__ void gather_mark_k(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                              int * flags, const int * d_pos, int d_pos_add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    if (valid[i] && pos >= 0 && pos < cut) flags[pos] = 1;
}
// Advance per-gather 31-bit LRU epoch and reset miss counter; if the 31-bit epoch wraps after ~2.14B calls without an
// intervening reset_cache, clear tags and stamps on-device so captured CUDA graphs remain wrap-safe.
__device__ void step_cache_epoch(uint32_t * cache_ctl, int * tag, uint32_t * stamp, int cache_rows) {
    if (!cache_ctl) return;
    __shared__ int s_wrap;
    if (threadIdx.x == 0) {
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
__global__ void gather_cache_begin_k(uint32_t * cache_ctl, int * tag, uint32_t * stamp, int cache_rows) {
    step_cache_epoch(cache_ctl, tag, stamp, cache_rows);
}
__device__ inline int lookup_cache_slot(int c, int cache_rows, const int * tag) {
    if (cache_rows >= 4) {
        const int s = qsa_cache_set(c, cache_rows >> 2);
        const int4 t4 = reinterpret_cast<const int4 *>(tag)[s];
        if (t4.x == c) return (s << 2);
        if (t4.y == c) return (s << 2) + 1;
        if (t4.z == c) return (s << 2) + 2;
        if (t4.w == c) return (s << 2) + 3;
        return -1;
    }
    for (int w = 0; w < cache_rows; ++w)
        if (tag[w] == c) return w;
    return -1;
}
__device__ inline void reduce_cta_counters(int lane, uint32_t my_host, uint32_t my_hit, unsigned long long * counters) {
    __shared__ uint32_t s_cnt[2];
    if (threadIdx.x < 2) s_cnt[threadIdx.x] = 0u;
    __syncthreads();
    if (lane == 0 && my_host) {
        atomicAdd(&s_cnt[0], my_host);
        if (my_hit) atomicAdd(&s_cnt[1], my_hit);
    }
    __syncthreads();
    if (threadIdx.x == 0 && s_cnt[0]) {
        atomicAdd(counters, static_cast<unsigned long long>(s_cnt[0]));
        if (s_cnt[1]) atomicAdd(counters + 1, static_cast<unsigned long long>(s_cnt[1]));
    }
}
// one warp per cell (grid-stride): rows of the marked cells to their compact index (16-byte loads). A host cell (< host_cells)
// present in its 4-way set is read from ck/cv and refreshes its LRU stamp; a host miss reads from host memory and appends its
// cell id to miss_cells (reusing g.pos before gather_remap_k writes it) for gather_fill_lru_k.
__global__ void gather_rows_k(const int * flags, const int * map, int cells, const uint4 * keys, const uint4 * values,
                              uint4 * k_out, uint4 * v_out, int k_rv, int v_rv, int host_cells, int cache_rows,
                              const int * tag, uint32_t * stamp, uint32_t * cache_ctl, int32_t * miss_cells,
                              const uint4 * ck, const uint4 * cv, unsigned long long * counters) {
    const int warp_gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int grid_warps = (gridDim.x * blockDim.x) >> 5;
    const uint32_t epoch_hit = cache_ctl ? ((cache_ctl[0] << 1) | 1u) : 0u;
    uint32_t my_host = 0, my_hit = 0;
    for (int c = warp_gid; c < cells; c += grid_warps) {
        if (!flags[c]) continue;
        const uint4 * ks = keys + int64_t(c) * k_rv, * vs = values + int64_t(c) * v_rv;
        bool hit = false;
        if (c < host_cells) {
            if (cache_rows > 0) {
                const int slot = lookup_cache_slot(c, cache_rows, tag);
                if (slot >= 0) {
                    hit = true;
                    ks = ck + int64_t(slot) * k_rv;
                    vs = cv + int64_t(slot) * v_rv;
                    if (lane == 0) stamp[slot] = epoch_hit;
                } else if (lane == 0) {
                    miss_cells[atomicAdd(&cache_ctl[1], 1u)] = c;
                }
            }
            if (lane == 0) { ++my_host; if (hit) ++my_hit; }
        }
        const int64_t dst = int64_t(map[c]);
        for (int j = lane; j < k_rv; j += 32) k_out[dst * k_rv + j] = ks[j];
        for (int j = lane; j < v_rv; j += 32) v_out[dst * v_rv + j] = vs[j];
    }
    reduce_cta_counters(lane, my_host, my_hit, counters);
}
// Fill pass over only the missed host cells of this call: each miss claims the oldest non-hit way (stamp < cur_base) of its
// 4-way set via atomicCAS and copies its compact row into ck/cv, leaving any way hit or already claimed in this call intact.
__global__ void gather_fill_lru_k(const int32_t * miss_cells, const uint32_t * cache_ctl, const int * map,
                                  int cache_rows, int * tag, uint32_t * stamp, const uint4 * k_out,
                                  const uint4 * v_out, uint4 * ck, uint4 * cv, int k_rv, int v_rv) {
    const uint32_t warp_gid = uint32_t((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const uint32_t grid_warps = uint32_t((gridDim.x * blockDim.x) >> 5);
    const int lane = threadIdx.x & 31;
    const uint32_t n_miss = cache_ctl[1], cur_base = cache_ctl[0] << 1;
    for (uint32_t m = warp_gid; m < n_miss; m += grid_warps) {
        const int c = miss_cells[m];
        int set_base = 0, ways = cache_rows;
        if (cache_rows >= 4) {
            set_base = qsa_cache_set(c, cache_rows >> 2) << 2;
            ways = 4;
        }
        int claimed = -1;
        if (lane == 0) {
            const volatile uint32_t * vst = stamp;
            for (int attempt = 0; attempt < ways; ++attempt) {
                int best_w = -1;
                uint32_t best_st = cur_base;
                for (int w = 0; w < ways; ++w) {
                    const uint32_t st = vst[set_base + w];
                    if (st < best_st) { best_st = st; best_w = w; }
                }
                if (best_w < 0) break;
                if (atomicCAS(&stamp[set_base + best_w], best_st, cur_base) == best_st) {
                    claimed = set_base + best_w;
                    break;
                }
            }
        }
        claimed = __shfl_sync(0xffffffffu, claimed, 0);
        if (claimed < 0) continue;
        const int64_t src = int64_t(map[c]), dst = int64_t(claimed);
        for (int j = lane; j < k_rv; j += 32) ck[dst * k_rv + j] = k_out[src * k_rv + j];
        for (int j = lane; j < v_rv; j += 32) cv[dst * v_rv + j] = v_out[src * v_rv + j];
        __syncwarp();
        if (lane == 0) tag[claimed] = c;
    }
}
__global__ void gather_remap_k(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                               const int * map, int32_t * out, const int * d_pos, int d_pos_add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    out[i] = valid[i] && pos >= 0 && pos < cut ? map[pos] : -1;
}
// O(selected) marking (no pass over every cell): a cell's stamp is the call's epoch once one of its picks claimed it; that
// pick appends the cell to the list (its compact index is its list index, in claim order, which varies run to run). The
// attention after a gather reads per query (kv_reads_per_query), through the remapped position, so the order does not
// change its result; the grouped kernel would tile and sum by compact row
__global__ void gather_begin_k(unsigned * ctl, uint32_t * cache_ctl, int * tag, uint32_t * stamp, int cache_rows) {
    if (threadIdx.x == 0) {
        if (++ctl[0] == 0u) ctl[0] = 1u;
        ctl[1] = 0u;
    }
    step_cache_epoch(cache_ctl, tag, stamp, cache_rows);
}
__global__ void gather_mark_list_k(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                                   unsigned * stamp, int * map, int * list, unsigned * ctl, const int * d_pos, int d_pos_add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * width) return;
    const int t = i / width, pos = positions[i];
    const int cut = (d_pos ? (*d_pos + d_pos_add) : first_cells) + t;
    if (!valid[i] || pos < 0 || pos >= cut) return;
    const unsigned e = ctl[0];
    if (atomicExch(stamp + pos, e) != e) { const int j = int(atomicAdd(ctl + 1, 1u)); map[pos] = j; list[j] = pos; }
}
// gather_rows_k over the listed cells (grid-stride warps, CTA-reduced stats counters)
__global__ void gather_rows_list_k(const int * list, const unsigned * ctl, const uint4 * keys, const uint4 * values,
                                   uint4 * k_out, uint4 * v_out, int k_rv, int v_rv, int host_cells, int cache_rows,
                                   const int * tag, uint32_t * stamp, uint32_t * cache_ctl, int32_t * miss_cells,
                                   const uint4 * ck, const uint4 * cv, unsigned long long * counters) {
    const int warp_gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int grid_warps = (gridDim.x * blockDim.x) >> 5;
    const int n_list = int(ctl[1]);
    const uint32_t epoch_hit = cache_ctl ? ((cache_ctl[0] << 1) | 1u) : 0u;
    uint32_t my_host = 0, my_hit = 0;
    for (int j = warp_gid; j < n_list; j += grid_warps) {
        const int c = list[j];
        const uint4 * ks = keys + int64_t(c) * k_rv, * vs = values + int64_t(c) * v_rv;
        bool hit = false;
        if (c < host_cells) {
            if (cache_rows > 0) {
                const int slot = lookup_cache_slot(c, cache_rows, tag);
                if (slot >= 0) {
                    hit = true;
                    ks = ck + int64_t(slot) * k_rv;
                    vs = cv + int64_t(slot) * v_rv;
                    if (lane == 0) stamp[slot] = epoch_hit;
                } else if (lane == 0) {
                    miss_cells[atomicAdd(&cache_ctl[1], 1u)] = c;
                }
            }
            if (lane == 0) { ++my_host; if (hit) ++my_hit; }
        }
        const int64_t dst = int64_t(j);
        for (int x = lane; x < k_rv; x += 32) k_out[dst * k_rv + x] = ks[x];
        for (int x = lane; x < v_rv; x += 32) v_out[dst * v_rv + x] = vs[x];
    }
    reduce_cta_counters(lane, my_host, my_hit, counters);
}
}  // namespace

// the per-call buffers of a QsaGather; one set for every shared gather of the process (one GPU; grown, never shrunk; a grown
// set keeps the old buffers until exit: a captured decode graph may still name them)
static bool g_gather_scan = false;
void qsa_gather_set_scan(bool on) { g_gather_scan = on; }
struct QsaGather::Scratch : QsaScratchState {
    ~Scratch() { if (owned) release_all([](void * p) { cudaFree(p); }); }
    // sizes are recorded only once every buffer exists: a failed allocation (out of memory) must not leave cells / rows
    // claiming freed buffers or strand partial allocations (the next request failed "invalid dimensions" / illegal address)
    void need(int max_cells, int max_rows, size_t k_rb, size_t v_rb, cudaStream_t stream) {
        qsa_scratch_need(
            *this, max_cells, max_rows, k_rb, v_rb,
            [](size_t bytes) -> void * { void * p = nullptr; ck(cudaMalloc(&p, bytes)); return p; },
            [](void * p, size_t bytes) { ck(cudaMemset(p, 0, bytes)); },
            [](void *, void *, int n) -> size_t { return excl_scan_temp_bytes(n); },
            [stream] { if (stream) ck(cudaStreamSynchronize(stream)); },
            [](void * p) { cudaFree(p); });
    }
};
static QsaGather::Scratch & shared_gather_scratch() { static QsaGather::Scratch g; return g; }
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
        [] { ck(cudaDeviceSynchronize()); },  // every gather of the process reads these rows on its own stream
        [](void * p) { cudaFree(p); },
        [&g](int keep_cells, int rows, size_t k_rb, size_t v_rb) { g.need(keep_cells, rows, k_rb, v_rb, nullptr); });
}

QsaGather::QsaGather(int max_cells, size_t row_k_bytes, size_t row_v_bytes, int cache_rows, int max_rows, bool shared)
    : row_k_bytes_(row_k_bytes), row_v_bytes_(row_v_bytes), cache_rows_(std::max(0, cache_rows)) {
    if (max_cells <= 0 || row_k_bytes == 0 || row_v_bytes == 0 || row_k_bytes % 16 || row_v_bytes % 16)
        throw std::invalid_argument("QSA gather: invalid shape");
    if (shared) sc_ = &shared_gather_scratch();
    else { own_ = std::make_unique<Scratch>(); own_->owned = true; own_->scan = g_gather_scan; sc_ = own_.get(); }
    try {  // a throw here runs no destructor: what was allocated is freed before the caller sees out of memory
        ck(cudaMalloc(&counters_, 3 * sizeof(unsigned long long)));
        ck(cudaMemset(counters_, 0, 3 * sizeof(unsigned long long)));
        if (cache_rows_) {
            ck(cudaMalloc(&tag_, size_t(cache_rows_) * sizeof(int)));
            ck(cudaMemset(tag_, 0xff, size_t(cache_rows_) * sizeof(int)));  // -1: empty
            ck(cudaMalloc(&stamp_, size_t(cache_rows_) * sizeof(uint32_t)));
            ck(cudaMemset(stamp_, 0, size_t(cache_rows_) * sizeof(uint32_t)));  // 0: empty / oldest LRU stamp
            ck(cudaMalloc(&ck_, size_t(cache_rows_) * row_k_bytes_));
            ck(cudaMalloc(&cv_, size_t(cache_rows_) * row_v_bytes_));
        }
        sc_->need(max_cells, max_rows, row_k_bytes_, row_v_bytes_, nullptr);
    } catch (...) {
        cudaFree(tag_); cudaFree(stamp_); cudaFree(ck_); cudaFree(cv_); cudaFree(counters_);
        throw;
    }
}
QsaGather::~QsaGather() { cudaFree(tag_); cudaFree(stamp_); cudaFree(ck_); cudaFree(cv_); cudaFree(counters_); }
const void * QsaGather::keys() const { return sc_->k; }
const void * QsaGather::values() const { return sc_->v; }
const int32_t * QsaGather::positions() const { return static_cast<const int32_t *>(sc_->pos); }
void QsaGather::reset_cache(const void * keys, cudaStream_t stream) {
    if (!cache_rows_) return;
    ck(cudaMemsetAsync(tag_, 0xff, size_t(cache_rows_) * sizeof(int), stream), "reset_cache(tag)");
    ck(cudaMemsetAsync(stamp_, 0, size_t(cache_rows_) * sizeof(uint32_t), stream), "reset_cache(stamp)");
    ck(cudaMemsetAsync(counters_ + 2, 0, sizeof(unsigned long long), stream), "reset_cache(epoch)");
    cached_keys_ = keys;
    cached_below_ = replay_below_;  // a kept graph can fill these cells again without a run() here
}
void QsaGather::run(const int32_t * positions, const uint8_t * valid, int tokens, int width, int first_cells,
                    const void * keys, const void * values, cudaStream_t stream, int host_cells, int written_from,
                    const int * d_pos, int d_pos_add) {
    const int cells = first_cells + tokens - 1;
    if (tokens <= 0 || width <= 0 || cells <= 0) throw std::invalid_argument("QSA gather: invalid call");
    Scratch & g = *sc_;
    g.need(cells, tokens * width, row_k_bytes_, row_v_bytes_, stream);  // the attention state is sized per request: a longer one grows the maps
    const int items = tokens * width;
    const int krv = int(row_k_bytes_ / 16), vrv = int(row_v_bytes_ / 16), cached = cache_rows_ ? std::min(host_cells, cells) : 0;
    // other K/V, or rows rewritten at or below a cell the cache may hold: start empty, never serve a stale row.
    // Outside graph capture (including eager DFlash2 tree steps where d_pos != nullptr), reset immediately; inside capture,
    // the caller refreshed outside capture before epoch/key switches.
    if (cache_rows_) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
        if ((keys != cached_keys_ || written_from < cached_below_) && (!d_pos || !capturing)) reset_cache(keys, stream);
        if (capturing) replay_below_ = std::max(replay_below_, d_pos ? std::max(0, host_cells) : cached);
    }
    cached_below_ = std::max({cached_below_, cached, replay_below_});  // a graph can cache more on replay than it did at capture
    uint32_t * const cache_ctl = cached > 0 ? reinterpret_cast<uint32_t *>(counters_ + 2) : nullptr;
    int32_t * const miss_cells = static_cast<int32_t *>(g.pos);
    if (g.scan) {
        ck(cudaMemsetAsync(g.flags, 0, size_t(cells) * sizeof(int), stream), "gather_scan_memset");
        gather_mark_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, static_cast<int *>(g.flags), d_pos, d_pos_add);
        ck(cudaGetLastError(), "gather_mark_k");
        device_exclusive_sum_u32(static_cast<const uint32_t *>(g.flags), static_cast<uint32_t *>(g.map), cells,
                                 static_cast<uint32_t *>(g.temp), g.temp_bytes / sizeof(uint32_t), stream);
        if (cache_ctl) {
            gather_cache_begin_k<<<1, 256, 0, stream>>>(cache_ctl, tag_, stamp_, cache_rows_);
            ck(cudaGetLastError(), "gather_cache_begin_k");
        }
        const int row_blocks = std::max<int>(1, int(std::min<int64_t>((int64_t(cells) * 32 + 255) / 256, 2048)));
        gather_rows_k<<<row_blocks, 256, 0, stream>>>(
            static_cast<const int *>(g.flags), static_cast<const int *>(g.map), cells, static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv,
            std::max(0, host_cells), cached > 0 ? cache_rows_ : 0, tag_, stamp_, cache_ctl, miss_cells,
            static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
        ck(cudaGetLastError(), "gather_rows_k");
    } else {
        gather_begin_k<<<1, 256, 0, stream>>>(static_cast<unsigned *>(g.ctl), cache_ctl, tag_, stamp_, cache_rows_);
        ck(cudaGetLastError(), "gather_begin_k");
        gather_mark_list_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells,
            static_cast<unsigned *>(g.flags), static_cast<int *>(g.map), static_cast<int *>(g.list), static_cast<unsigned *>(g.ctl), d_pos, d_pos_add);
        ck(cudaGetLastError(), "gather_mark_list_k");
        const int list_blocks = std::max<int>(1, int(std::min<int64_t>((int64_t(items) * 32 + 255) / 256, 1024)));
        gather_rows_list_k<<<list_blocks, 256, 0, stream>>>(
            static_cast<const int *>(g.list), static_cast<const unsigned *>(g.ctl), static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv,
            std::max(0, host_cells), cached > 0 ? cache_rows_ : 0, tag_, stamp_, cache_ctl, miss_cells,
            static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
        ck(cudaGetLastError(), "gather_rows_list_k");
    }
    if (cache_ctl) {
        const int fill_blocks = std::max<int>(1, int(std::min<int64_t>((int64_t(std::min(items, cache_rows_)) * 32 + 255) / 256, 144)));
        gather_fill_lru_k<<<fill_blocks, 256, 0, stream>>>(
            miss_cells, cache_ctl, static_cast<const int *>(g.map), cache_rows_, tag_, stamp_,
            static_cast<const uint4 *>(g.k), static_cast<const uint4 *>(g.v),
            static_cast<uint4 *>(ck_), static_cast<uint4 *>(cv_), krv, vrv);
        ck(cudaGetLastError(), "gather_fill_lru_k");
    }
    gather_remap_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, static_cast<const int *>(g.map), static_cast<int32_t *>(g.pos), d_pos, d_pos_add);
    ck(cudaGetLastError(), "gather_remap_k");
}
QsaGather::Stats QsaGather::stats() const {
    unsigned long long c[2] = {0, 0}; ck(cudaMemcpy(c, counters_, sizeof(c), cudaMemcpyDeviceToHost), "stats");
    return {c[0], c[1]};
}
}  // namespace tqllm_cuda
