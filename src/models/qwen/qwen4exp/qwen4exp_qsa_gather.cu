// QsaGather (qwen4exp_kernels.cuh): selected K/V rows copied into one compact device buffer before QSA attention when part
// of the K/V lives in host memory; split from qwen4exp_qsa.cu (file size limit)
#include "qwen4exp_kernels.cuh"
#include "decode_rules.hpp"
#include <cub/device/device_radix_sort.cuh>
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
    if (e != cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(e)) + " (qwen4exp_qsa_gather.cu:" + std::to_string(line) + ")");
}

}  // namespace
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
// per-query attention reads each pick's row through the remapped position, so the order does not change its result; the
// grouped kernel (32+ queries) tiles and sums by compact row, so those calls renumber in cell order (gather_canonical)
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
// canonical numbering: the claimed cells sorted, then each cell's compact row is its rank (entries past the claim count
// sort last as `pad`, which is above every cell)
__global__ void gather_pad_list_k(int * list, const unsigned * ctl, int items, int pad) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < items && j >= int(ctl[1])) list[j] = pad;
}
__global__ void gather_rank_k(const int * sorted, const unsigned * ctl, int * list, int * map) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= int(ctl[1])) return;
    const int c = sorted[j];
    list[j] = c; map[c] = j;
}
}  // namespace

// the per-call buffers of a QsaGather; one set for every shared gather of the process (one GPU; grown, never shrunk; a grown
// set keeps the old buffers until exit: a captured decode graph may still name them)
static bool g_gather_scan = false;
void qsa_gather_set_scan(bool on) { g_gather_scan = on; }
struct QsaGather::Scratch {
    int cells = 0, rows = 0; size_t row_k_bytes = 0, row_v_bytes = 0, temp_bytes = 0; bool scan = false;
    int * flags = nullptr; int * map = nullptr; void * temp = nullptr; void * k = nullptr; void * v = nullptr; int32_t * pos = nullptr;
    int * list = nullptr; unsigned * ctl = nullptr;  // O(selected) marking: flags hold epochs (never cleared), list / ctl the claims
    int * sorted = nullptr; void * sort_temp = nullptr; size_t sort_temp_bytes = 0;  // canonical numbering (gather_canonical)
    std::vector<void *> retired; bool owned = false;
    ~Scratch() { if (owned) { for (void * p : retired) cudaFree(p); for (void * p : {static_cast<void *>(flags), static_cast<void *>(map), temp, k, v,
                                                    static_cast<void *>(pos), static_cast<void *>(list), static_cast<void *>(ctl),
                                                    static_cast<void *>(sorted), sort_temp}) cudaFree(p); } }
    void drop(void * p) { if (!p) return; if (owned) cudaFree(p); else retired.push_back(p); }
    // sizes are recorded only once every buffer exists: a failed allocation (out of memory) must not leave cells / rows
    // claiming freed buffers (the next request failed "invalid dimensions" / illegal address)
    void need(int max_cells, int max_rows, size_t k_rb, size_t v_rb, cudaStream_t stream) {
        if ((row_k_bytes && k_rb != row_k_bytes) || (row_v_bytes && v_rb != row_v_bytes))
            throw std::invalid_argument("QSA gather: shared buffers need one row size");
        row_k_bytes = k_rb; row_v_bytes = v_rb;
        if (max_cells > cells) {
            if (stream) ck(cudaStreamSynchronize(stream));
            drop(flags); drop(map); drop(temp); flags = map = nullptr; temp = nullptr; cells = 0; temp_bytes = 0;
            size_t tb = 0;
            ck(cudaMalloc(&flags, size_t(max_cells) * sizeof(int))); ck(cudaMalloc(&map, size_t(max_cells) * sizeof(int)));
            if (scan) { ck(cub::DeviceScan::ExclusiveSum(nullptr, tb, flags, map, max_cells)); ck(cudaMalloc(&temp, tb)); }
            else {
                ck(cudaMemset(flags, 0, size_t(max_cells) * sizeof(int)));  // epoch 0: never a call's (gather_begin_k skips it)
                if (!ctl) { ck(cudaMalloc(&ctl, 2 * sizeof(unsigned))); ck(cudaMemset(ctl, 0, 2 * sizeof(unsigned))); }
            }
            cells = max_cells; temp_bytes = tb;
        }
        if (max_rows > rows) {
            if (stream) ck(cudaStreamSynchronize(stream));
            drop(k); drop(v); drop(pos); drop(list); k = v = nullptr; pos = nullptr; list = nullptr; rows = 0;
            ck(cudaMalloc(&k, size_t(max_rows) * row_k_bytes)); ck(cudaMalloc(&v, size_t(max_rows) * row_v_bytes));
            ck(cudaMalloc(&pos, size_t(max_rows) * sizeof(int32_t)));
            drop(sorted); drop(sort_temp); sorted = nullptr; sort_temp = nullptr; sort_temp_bytes = 0;
            if (!scan) {
                ck(cudaMalloc(&list, size_t(max_rows) * sizeof(int))); ck(cudaMalloc(&sorted, size_t(max_rows) * sizeof(int)));
                ck(cub::DeviceRadixSort::SortKeys(nullptr, sort_temp_bytes, list, sorted, max_rows)); ck(cudaMalloc(&sort_temp, sort_temp_bytes));
            }
            rows = max_rows;
        }
    }
};
static QsaGather::Scratch & shared_gather_scratch() { static QsaGather::Scratch g; return g; }

QsaGather::QsaGather(int max_cells, size_t row_k_bytes, size_t row_v_bytes, int cache_rows, int max_rows, bool shared)
    : row_k_bytes_(row_k_bytes), row_v_bytes_(row_v_bytes), cache_rows_(std::max(0, cache_rows)) {
    if (max_cells <= 0 || row_k_bytes == 0 || row_v_bytes == 0 || row_k_bytes % 16 || row_v_bytes % 16)
        throw std::invalid_argument("QSA gather: invalid shape");
    if (shared) sc_ = &shared_gather_scratch();
    else { own_ = std::make_unique<Scratch>(); own_->owned = true; own_->scan = g_gather_scan; sc_ = own_.get(); }
    ck(cudaMalloc(&counters_, 2 * sizeof(unsigned long long))); ck(cudaMemset(counters_, 0, 2 * sizeof(unsigned long long)));
    if (cache_rows_) {
        ck(cudaMalloc(&tag_, size_t(cache_rows_) * sizeof(int))); ck(cudaMemset(tag_, 0xff, size_t(cache_rows_) * sizeof(int)));  // -1: empty
        ck(cudaMalloc(&claim_, size_t(cache_rows_) * sizeof(int))); ck(cudaMemset(claim_, 0x7f, size_t(cache_rows_) * sizeof(int)));  // ~INT_MAX
        ck(cudaMalloc(&ck_, size_t(cache_rows_) * row_k_bytes_)); ck(cudaMalloc(&cv_, size_t(cache_rows_) * row_v_bytes_));
    }
    sc_->need(max_cells, max_rows, row_k_bytes_, row_v_bytes_, nullptr);
}
QsaGather::~QsaGather() { cudaFree(tag_); cudaFree(claim_); cudaFree(ck_); cudaFree(cv_); cudaFree(counters_); }
const void * QsaGather::keys() const { return sc_->k; }
const void * QsaGather::values() const { return sc_->v; }
const int32_t * QsaGather::positions() const { return sc_->pos; }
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
        gather_mark_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, g.flags, d_pos, d_pos_add);
        size_t tb = g.temp_bytes; ck(cub::DeviceScan::ExclusiveSum(g.temp, tb, g.flags, g.map, cells, stream));
        gather_rows_k<<<(int64_t(cells) * 32 + 255) / 256, 256, 0, stream>>>(g.flags, g.map, cells, static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv, std::max(0, host_cells), cached ? cache_rows_ : 0,
            tag_, claim_, static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
    } else {
        gather_begin_k<<<1, 1, 0, stream>>>(g.ctl);
        gather_mark_list_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells,
            reinterpret_cast<unsigned *>(g.flags), g.map, g.list, g.ctl, d_pos, d_pos_add);
        if (tqllm::flashnext::gather_canonical(tokens)) {
            int bits = 1;
            while (bits < 31 && (1 << bits) <= cells) ++bits;  // 2^bits > cells: the pad sorts after every cell
            const int pad = bits < 31 ? (1 << bits) - 1 : INT_MAX;
            gather_pad_list_k<<<(items + 255) / 256, 256, 0, stream>>>(g.list, g.ctl, items, pad);
            size_t tb = g.sort_temp_bytes;
            ck(cub::DeviceRadixSort::SortKeys(g.sort_temp, tb, g.list, g.sorted, items, 0, bits, stream));
            gather_rank_k<<<(items + 255) / 256, 256, 0, stream>>>(g.sorted, g.ctl, g.list, g.map);
        }
        gather_rows_list_k<<<(int64_t(items) * 32 + 255) / 256, 256, 0, stream>>>(g.list, g.ctl, static_cast<const uint4 *>(keys),
            static_cast<const uint4 *>(values), static_cast<uint4 *>(g.k), static_cast<uint4 *>(g.v), krv, vrv, std::max(0, host_cells), cached ? cache_rows_ : 0,
            tag_, claim_, static_cast<const uint4 *>(ck_), static_cast<const uint4 *>(cv_), counters_);
    }
    if (cached) gather_fill_k<<<(int64_t(cache_rows_) * 32 + 255) / 256, 256, 0, stream>>>(g.map, cells, cache_rows_, tag_, claim_,
        static_cast<const uint4 *>(g.k), static_cast<const uint4 *>(g.v), static_cast<uint4 *>(ck_), static_cast<uint4 *>(cv_), krv, vrv);
    gather_remap_k<<<(items + 255) / 256, 256, 0, stream>>>(positions, valid, tokens, width, first_cells, g.map, g.pos, d_pos, d_pos_add);
    ck(cudaPeekAtLastError());
}
QsaGather::Stats QsaGather::stats() const {
    unsigned long long c[2] = {0, 0}; ck(cudaMemcpy(c, counters_, sizeof(c), cudaMemcpyDeviceToHost));
    return {c[0], c[1]};
}
}  // namespace tqllm_cuda
