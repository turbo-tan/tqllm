#pragma once
// Transactional state and grow/shrink helpers for QsaGather::Scratch (no CUDA), shared by qsa_gather.cu and CPU tests.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tqllm_cuda {

#if defined(__CUDACC__) || defined(TQLLM_DEVICE_CODE)
#define TQLLM_QSA_HD __host__ __device__
#else
#define TQLLM_QSA_HD
#endif

// Maps host cell c >= 0 onto [0, sets) for QsaGather's 4-way set-associative LRU cache:
//   - Within every aligned slice [q * sets, (q + 1) * sets), c -> set is a cyclic bijection, so at most 4 cells in
//     [0, 4 * sets) = [0, cache_rows) ever share a 4-way set (zero conflict misses whenever host_cells <= cache_rows).
//   - Periodic strides of `sets` or `cache_rows` (distinct quotients q = c / sets) receive golden-ratio shifts,
//     breaking power-of-2 modulo aliasing across long host K/V prefixes.
//   - Aligned 4-token QSA blocks share q when sets % 4 == 0 and stripe across 4 consecutive distinct sets.
TQLLM_QSA_HD inline int qsa_cache_set(int c, int sets) noexcept {
    if (sets <= 1) return 0;
    const uint32_t u = uint32_t(c), s = uint32_t(sets);
    if ((s & (s - 1u)) == 0u) {
#if defined(__CUDA_ARCH__)
        const int sh = __ffs(int(s)) - 1;
#elif defined(__GNUC__) || defined(__clang__)
        const int sh = __builtin_ctz(s);
#else
        int sh = 0;
        while ((1u << sh) < s) ++sh;
#endif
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

#undef TQLLM_QSA_HD

struct QsaScratchState {
    int cells = 0, rows = 0;
    size_t row_k_bytes = 0, row_v_bytes = 0, temp_bytes = 0, retired_bytes = 0;
    bool scan = false, owned = false;
    void * flags = nullptr;
    void * map = nullptr;
    void * temp = nullptr;
    void * k = nullptr;
    void * v = nullptr;
    void * pos = nullptr;
    void * list = nullptr;
    void * ctl = nullptr;
    std::vector<void *> retired;

    template <class FreeFn>
    void drop(void * p, size_t bytes, FreeFn && free_fn) {
        if (!p) return;
        if (owned) free_fn(p);
        else { retired.push_back(p); retired_bytes += bytes; }
    }
    template <class FreeFn>
    void release_all(FreeFn && free_fn) noexcept {
        for (void * p : retired) free_fn(p);
        for (void * p : {flags, map, temp, k, v, pos, list, ctl}) if (p) free_fn(p);
        retired.clear();
        retired_bytes = 0;
        flags = map = temp = k = v = pos = list = ctl = nullptr;
        cells = rows = 0;
        temp_bytes = row_k_bytes = row_v_bytes = 0;
    }
    bool has_any_buffer() const noexcept {
        return flags || map || temp || k || v || pos || list || ctl || !retired.empty();
    }
    size_t row_stride() const noexcept {
        return row_k_bytes + row_v_bytes + sizeof(int32_t) + (scan ? 0 : sizeof(int));
    }
    size_t cell_bytes() const noexcept {
        return size_t(cells) * 2 * sizeof(int) + temp_bytes + (ctl ? 2 * sizeof(unsigned) : 0);
    }
};

// Allocates any grown cell/row buffers into locals first, syncs the stream, and commits drop() + state only after
// every allocation/memset/sync succeeds. Throws leave `g` untouched and free every partial local allocation.
template <class AllocFn, class ZeroFn, class ScanTempFn, class SyncFn, class FreeFn>
inline void qsa_scratch_need(QsaScratchState & g, int max_cells, int max_rows, size_t k_rb, size_t v_rb,
                             AllocFn && alloc_fn, ZeroFn && zero_fn, ScanTempFn && scan_temp_fn,
                             SyncFn && sync_fn, FreeFn && free_fn) {
    if ((g.row_k_bytes && k_rb != g.row_k_bytes) || (g.row_v_bytes && v_rb != g.row_v_bytes))
        throw std::invalid_argument("QSA gather: shared buffers need one row size");
    const bool grow_cells = max_cells > g.cells;
    const bool grow_rows = max_rows > g.rows;
    if (!grow_cells && !grow_rows) return;

    void * nf = nullptr, * nm = nullptr, * nt = nullptr, * nc = nullptr;
    void * nk = nullptr, * nv = nullptr, * np = nullptr, * nl = nullptr;
    size_t ntb = 0;
    try {
        if (!g.owned) g.retired.reserve(g.retired.size() + 7);
        if (grow_cells) {
            const size_t cell_int_bytes = size_t(max_cells) * sizeof(int);
            nf = alloc_fn(cell_int_bytes);
            nm = alloc_fn(cell_int_bytes);
            if (g.scan) {
                ntb = scan_temp_fn(nf, nm, max_cells);
                if (ntb) nt = alloc_fn(ntb);
            } else {
                zero_fn(nf, cell_int_bytes);  // epoch 0: never a call's (gather_begin_k skips it)
                if (!g.ctl) {
                    nc = alloc_fn(2 * sizeof(unsigned));
                    zero_fn(nc, 2 * sizeof(unsigned));
                }
            }
        }
        if (grow_rows) {
            nk = alloc_fn(size_t(max_rows) * k_rb);
            nv = alloc_fn(size_t(max_rows) * v_rb);
            np = alloc_fn(size_t(max_rows) * sizeof(int32_t));
            if (!g.scan) nl = alloc_fn(size_t(max_rows) * sizeof(int));
        }
        sync_fn();
    } catch (...) {
        for (void * p : {nf, nm, nt, nc, nk, nv, np, nl}) if (p) free_fn(p);
        throw;
    }

    if (grow_cells) {
        g.drop(g.flags, size_t(g.cells) * sizeof(int), free_fn);
        g.drop(g.map, size_t(g.cells) * sizeof(int), free_fn);
        g.drop(g.temp, g.temp_bytes, free_fn);
        g.flags = nf; g.map = nm; g.temp = nt; g.temp_bytes = ntb;
        if (nc) g.ctl = nc;
        g.cells = max_cells;
    }
    if (grow_rows) {
        g.drop(g.k, size_t(g.rows) * g.row_k_bytes, free_fn);
        g.drop(g.v, size_t(g.rows) * g.row_v_bytes, free_fn);
        g.drop(g.pos, size_t(g.rows) * sizeof(int32_t), free_fn);
        g.drop(g.list, g.scan ? 0 : size_t(g.rows) * sizeof(int), free_fn);
        g.k = nk; g.v = nv; g.pos = np; g.list = nl;
        g.rows = max_rows;
        g.row_k_bytes = k_rb;
        g.row_v_bytes = v_rb;
    }
}

// Shrinks shared scratch rows to max_rows. When max_rows == 0, frees every non-null buffer and retired allocation even
// when rows == 0 (e.g. after a partial failure or full gather teardown). Returns bytes freed.
template <class SyncAllFn, class FreeFn, class NeedRowsFn>
inline size_t qsa_scratch_shrink(QsaScratchState & g, int max_rows, SyncAllFn && sync_all, FreeFn && free_fn,
                                 NeedRowsFn && need_rows) {
    max_rows = std::max(0, max_rows);
    const bool has_retired = !g.retired.empty();
    if (max_rows == 0) {
        if (!g.has_any_buffer()) return 0;
        const size_t freed = size_t(g.rows) * g.row_stride() + g.retired_bytes + g.cell_bytes();
        sync_all();
        g.release_all(free_fn);
        return freed;
    }
    if (g.rows <= max_rows) {
        if (!has_retired) return 0;
        const size_t freed = g.retired_bytes;
        sync_all();
        for (void * p : g.retired) free_fn(p);
        g.retired.clear();
        g.retired_bytes = 0;
        return freed;
    }
    if (!g.row_k_bytes) return 0;
    const size_t freed = size_t(g.rows - max_rows) * g.row_stride() + g.retired_bytes;
    sync_all();
    for (void * p : {g.k, g.v, g.pos, g.list}) if (p) free_fn(p);
    for (void * p : g.retired) free_fn(p);
    const int keep_cells = g.cells;
    const size_t k_rb = g.row_k_bytes, v_rb = g.row_v_bytes;
    g.retired.clear(); g.retired_bytes = 0;
    g.k = g.v = g.pos = g.list = nullptr;
    g.rows = 0;
    g.row_k_bytes = g.row_v_bytes = 0;
    need_rows(keep_cells, max_rows, k_rb, v_rb);
    return freed;
}

}  // namespace tqllm_cuda
