// QsaGather (qsa_select.cuh): selected K/V rows copied into one compact device buffer before QSA attention when part
// of the K/V lives in host memory, the plain row gather and the indexer projection; split from qsa_select.cu (file size limit)
#include "qsa_select.cuh"
#include "qsa_gather_state.hpp"
#include <cub/device/device_scan.cuh>
#include <climits>
#include <cstdio>
#include <string>
#include <memory>
#include <stdexcept>
#include <vector>

namespace tqllm_cuda {
namespace {
void ck(cudaError_t e, int line = __builtin_LINE()) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(e)) + " (qsa_gather.cu:" + std::to_string(line) + ")");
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
        const __half * xh = reinterpret_cast<const __half *>(&xv), * wh = reinterpret_cast<const __half *>(&wv);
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
    ck(cudaPeekAtLastError());
}
void qsa_gather_rows(const void * plane, const int32_t * positions, int count, int row_bytes, void * out, cudaStream_t stream) {
    if (!plane || !positions || !out || count <= 0 || row_bytes <= 0 || row_bytes % 8)
        throw std::invalid_argument("QSA row gather: invalid plane or row size");
    if (row_bytes % 16 == 0) launch_gather_plane<uint4>(plane, positions, count, row_bytes, out, stream);
    else launch_gather_plane<uint2>(plane, positions, count, row_bytes, out, stream);
    ck(cudaPeekAtLastError());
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
// one warp per cell: rows of the marked cells to their compact index (16-byte loads). A host cell (below host_cells) whose
// cache slot holds it is read from the device cache; a host cell that misses claims its slot (lowest cell wins) for the
// fill pass, which runs after every read of this call
__global__ void gather_rows_k(const int * flags, const int * map, int cells, const uint4 * keys, const uint4 * values,
                              uint4 * k_out, uint4 * v_out, int k_rv, int v_rv, int host_cells, int cache_rows, const int * tag,
                              int * claim, const uint4 * ck, const uint4 * cv, unsigned long long * counters) {
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (c >= cells || !flags[c]) return;
    const uint4 * ks = keys + int64_t(c) * k_rv, * vs = values + int64_t(c) * v_rv;
    bool hit = false;
    if (cache_rows > 0 && c < host_cells) {
        const int slot = c % cache_rows;
        hit = tag[slot] == c;
        if (hit) { ks = ck + int64_t(slot) * k_rv; vs = cv + int64_t(slot) * v_rv; }
        else if (lane == 0) atomicMin(claim + slot, c);
    }
    const int64_t dst = int64_t(map[c]);
    for (int j = lane; j < k_rv; j += 32) k_out[dst * k_rv + j] = ks[j];
    for (int j = lane; j < v_rv; j += 32) v_out[dst * v_rv + j] = vs[j];
    if (lane == 0 && c < host_cells) { atomicAdd(counters, 1ull); if (hit) atomicAdd(counters + 1, 1ull); }
}
// fill pass: each claimed slot takes its cell's row from the compact copy and its tag
__global__ void gather_fill_k(const int * map, int cells, int cache_rows, int * tag, int * claim, const uint4 * k_out,
                              const uint4 * v_out, uint4 * ck, uint4 * cv, int k_rv, int v_rv) {
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (slot >= cache_rows) return;
    const int c = claim[slot];
    if (c >= cells) return;  // unclaimed (INT_MAX) this call
    const int64_t src = int64_t(map[c]), dst = int64_t(slot);
    for (int j = lane; j < k_rv; j += 32) ck[dst * k_rv + j] = k_out[src * k_rv + j];
    for (int j = lane; j < v_rv; j += 32) cv[dst * v_rv + j] = v_out[src * v_rv + j];
    __syncwarp();
    if (lane == 0) { tag[slot] = c; claim[slot] = INT_MAX; }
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
__global__ void gather_begin_k(unsigned * ctl) { if (++ctl[0] == 0u) ctl[0] = 1u; ctl[1] = 0u; }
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
// gather_rows_k over the listed cells (one warp per entry)
__global__ void gather_rows_list_k(const int * list, const unsigned * ctl, const uint4 * keys, const uint4 * values,
                                   uint4 * k_out, uint4 * v_out, int k_rv, int v_rv, int host_cells, int cache_rows, const int * tag,
                                   int * claim, const uint4 * ck, const uint4 * cv, unsigned long long * counters) {
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (j >= int(ctl[1])) return;
    const int c = list[j];
    const uint4 * ks = keys + int64_t(c) * k_rv, * vs = values + int64_t(c) * v_rv;
    bool hit = false;
    if (cache_rows > 0 && c < host_cells) {
        const int slot = c % cache_rows;
        hit = tag[slot] == c;
        if (hit) { ks = ck + int64_t(slot) * k_rv; vs = cv + int64_t(slot) * v_rv; }
        else if (lane == 0) atomicMin(claim + slot, c);
    }
    const int64_t dst = int64_t(j);
    for (int x = lane; x < k_rv; x += 32) k_out[dst * k_rv + x] = ks[x];
    for (int x = lane; x < v_rv; x += 32) v_out[dst * v_rv + x] = vs[x];
    if (lane == 0 && c < host_cells) { atomicAdd(counters, 1ull); if (hit) atomicAdd(counters + 1, 1ull); }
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
            [](void * nf, void * nm, int n) -> size_t {
                size_t tb = 0;
                ck(cub::DeviceScan::ExclusiveSum(nullptr, tb, static_cast<int *>(nf), static_cast<int *>(nm), n));
                return tb;
            },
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
        ck(cudaMalloc(&counters_, 2 * sizeof(unsigned long long))); ck(cudaMemset(counters_, 0, 2 * sizeof(unsigned long long)));
        if (cache_rows_) {
            ck(cudaMalloc(&tag_, size_t(cache_rows_) * sizeof(int))); ck(cudaMemset(tag_, 0xff, size_t(cache_rows_) * sizeof(int)));  // -1: empty
            ck(cudaMalloc(&claim_, size_t(cache_rows_) * sizeof(int))); ck(cudaMemset(claim_, 0x7f, size_t(cache_rows_) * sizeof(int)));  // ~INT_MAX
            ck(cudaMalloc(&ck_, size_t(cache_rows_) * row_k_bytes_)); ck(cudaMalloc(&cv_, size_t(cache_rows_) * row_v_bytes_));
        }
        sc_->need(max_cells, max_rows, row_k_bytes_, row_v_bytes_, nullptr);
    } catch (...) {
        cudaFree(tag_); cudaFree(claim_); cudaFree(ck_); cudaFree(cv_); cudaFree(counters_);
        throw;
    }
}
QsaGather::~QsaGather() { cudaFree(tag_); cudaFree(claim_); cudaFree(ck_); cudaFree(cv_); cudaFree(counters_); }
const void * QsaGather::keys() const { return sc_->k; }
const void * QsaGather::values() const { return sc_->v; }
const int32_t * QsaGather::positions() const { return static_cast<const int32_t *>(sc_->pos); }
void QsaGather::reset_cache(const void * keys, cudaStream_t stream) {
    if (!cache_rows_) return;
    ck(cudaMemsetAsync(tag_, 0xff, size_t(cache_rows_) * sizeof(int), stream));
    cached_keys_ = keys;
    cached_below_ = 0;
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
    // other K/V, or rows rewritten at or below a cell the cache may hold: start empty, never serve a stale row
    // when d_pos != nullptr (graph capture), caller resets cache outside capture before epoch/key switches
    if (!d_pos && cache_rows_ && (keys != cached_keys_ || written_from < cached_below_)) {
        reset_cache(keys, stream);
    }
    cached_below_ = std::max(cached_below_, cached);
    if (g.scan) {
        ck(cudaMemsetAsync(g.flags, 0, size_t(cells) * sizeof(int), stream));
        gather_mark_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, static_cast<int *>(g.flags), d_pos, d_pos_add);
        size_t tb = g.temp_bytes; ck(cub::DeviceScan::ExclusiveSum(g.temp, tb, static_cast<int *>(g.flags), static_cast<int *>(g.map), cells, stream));
        gather_rows_k<<<(int64_t(cells) * 32 + 255) / 256, 256, 0, stream>>>(static_cast<const int *>(g.flags), static_cast<const int *>(g.map), cells, static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv, std::max(0, host_cells), cached ? cache_rows_ : 0,
            tag_, claim_, static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
    } else {
        gather_begin_k<<<1, 1, 0, stream>>>(static_cast<unsigned *>(g.ctl));
        gather_mark_list_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells,
            static_cast<unsigned *>(g.flags), static_cast<int *>(g.map), static_cast<int *>(g.list), static_cast<unsigned *>(g.ctl), d_pos, d_pos_add);
        gather_rows_list_k<<<(int64_t(items) * 32 + 255) / 256, 256, 0, stream>>>(static_cast<const int *>(g.list), static_cast<const unsigned *>(g.ctl), static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv, std::max(0, host_cells), cached ? cache_rows_ : 0,
            tag_, claim_, static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
    }
    if (cached) gather_fill_k<<<(int64_t(cache_rows_) * 32 + 255) / 256, 256, 0, stream>>>(static_cast<const int *>(g.map), cells, cache_rows_, tag_, claim_,
        static_cast<const uint4 *>(g.k), static_cast<const uint4 *>(g.v), static_cast<uint4 *>(ck_), static_cast<uint4 *>(cv_), krv, vrv);
    gather_remap_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, static_cast<const int *>(g.map), static_cast<int32_t *>(g.pos), d_pos, d_pos_add);
    ck(cudaPeekAtLastError());
}
QsaGather::Stats QsaGather::stats() const {
    unsigned long long c[2] = {0, 0}; ck(cudaMemcpy(c, counters_, sizeof(c), cudaMemcpyDeviceToHost));
    return {c[0], c[1]};
}
}  // namespace tqllm_cuda
