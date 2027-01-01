#include <memory>
// QsaGather: the selected K/V rows of a decode step copied into one compact buffer (TQFN_KV_HOST decode).
// Contract checked here against a CPU model:
//   - a cell is copied when some token t selects it with valid != 0 and 0 <= pos < first_cells + t
//   - copied cells keep their order (compact index = number of copied cells below it), each copied once
//   - positions() holds the compact index per selection, -1 where the attention skips the row
//   - attention over the compact rows gives the same bits as attention over the rows in place
#include "qwen4exp_kernels.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(cudaError_t rc) { if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }
static void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }

template <class T> struct Device {
    T * p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T> & x) {
        ck(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
        ck(cudaStreamSynchronize(cudaStreamPerThread));  // the copy is on this stream, some kernels are on others
    }
    std::vector<T> get(size_t n) const { std::vector<T> x(n); ck(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return x; }
};

struct Selection {
    int tokens, width, first;
    std::vector<int32_t> positions; std::vector<uint8_t> valid;
    Selection(int t, int w, int f) : tokens(t), width(w), first(f), positions(size_t(t) * w), valid(size_t(t) * w) {}
    int cells() const { return first + tokens - 1; }
};

struct Model { std::vector<int> map; int rows = 0; std::vector<int32_t> positions; };

static Model reference(const Selection & s) {
    Model m; m.map.assign(size_t(s.cells()), -1); std::vector<uint8_t> used(size_t(s.cells()));
    auto seen = [&](int t, int w) { const size_t i = size_t(t) * s.width + w; const int p = s.positions[i];
                                    return s.valid[i] && p >= 0 && p < s.first + t ? p : -1; };
    for (int t = 0; t < s.tokens; ++t) for (int w = 0; w < s.width; ++w) if (const int p = seen(t, w); p >= 0) used[size_t(p)] = 1;
    for (int c = 0; c < s.cells(); ++c) if (used[size_t(c)]) m.map[size_t(c)] = m.rows++;
    m.positions.resize(s.positions.size());
    for (int t = 0; t < s.tokens; ++t) for (int w = 0; w < s.width; ++w) {
        const int p = seen(t, w); m.positions[size_t(t) * s.width + w] = p >= 0 ? m.map[size_t(p)] : -1;
    }
    return m;
}

// one bf16 K/V row per cell, every row different
struct Rows {
    int cells; size_t row;  // row in elements
    std::vector<__nv_bfloat16> keys, values;
    Rows(int c, size_t r) : cells(c), row(r), keys(size_t(c) * r), values(size_t(c) * r) {
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = __float2bfloat16(float(int(i * 13 % 197) - 98) / 43.f);
            values[i] = __float2bfloat16(float(int(i * 31 % 181) - 90) / 47.f);
        }
    }
    size_t row_bytes() const { return row * sizeof(__nv_bfloat16); }
};

static void verify_gather(const tqllm_cuda::QsaGather & g, const Selection & s, const Rows & r);
// gather on the device and compare positions and every copied row with the CPU model
static void expect_gather(tqllm_cuda::QsaGather & g, const Selection & s, const Rows & r, const void * keys, const void * values,
                          cudaStream_t stream = nullptr, int host_cells = 0) {
    Device<int32_t> dp(s.positions.size()); Device<uint8_t> dm(s.valid.size()); dp.put(s.positions); dm.put(s.valid);
    g.run(dp.p, dm.p, s.tokens, s.width, s.first, keys, values, stream, host_cells);
    ck(cudaStreamSynchronize(stream)); ck(cudaDeviceSynchronize());
    verify_gather(g, s, r);
}
static void verify_gather(const tqllm_cuda::QsaGather & g, const Selection & s, const Rows & r) {
    const Model m = reference(s);
    std::vector<int32_t> got(s.positions.size());
    ck(cudaMemcpy(got.data(), g.positions(), got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<__nv_bfloat16> k(size_t(m.rows) * r.row), v(k.size());
    if (m.rows) {
        ck(cudaMemcpy(k.data(), g.keys(), k.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(v.data(), g.values(), v.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    }
    // what the attention reads: every pick the reference keeps has a compact row holding its cell's K / V row, the others
    // -1; one row per distinct cell (the rows' order is free)
    std::vector<int> row_of(size_t(s.cells()), -1), cell_of(size_t(m.rows), -1);
    for (size_t i = 0; i < got.size(); ++i) {
        const std::string at = "position " + std::to_string(i) + ": got " + std::to_string(got[i]) + " want " + std::to_string(m.positions[i]);
        require((got[i] >= 0) == (m.positions[i] >= 0) && got[i] < m.rows, at);
        if (got[i] < 0) continue;
        const int c = s.positions[i];
        require(row_of[size_t(c)] < 0 || row_of[size_t(c)] == got[i], at + " (cell in two rows)");
        require(cell_of[size_t(got[i])] < 0 || cell_of[size_t(got[i])] == c, at + " (row of two cells)");
        if (row_of[size_t(c)] >= 0) continue;
        row_of[size_t(c)] = got[i]; cell_of[size_t(got[i])] = c;
        require(!std::memcmp(&k[size_t(got[i]) * r.row], &r.keys[size_t(c) * r.row], r.row_bytes()), "key row of cell " + std::to_string(c));
        require(!std::memcmp(&v[size_t(got[i]) * r.row], &r.values[size_t(c) * r.row], r.row_bytes()), "value row of cell " + std::to_string(c));
    }
}

static Selection mixed(int tokens, int width, int first) {  // overlapping picks, some invalid, some past each token's cut
    Selection s(tokens, width, first);
    for (int t = 0; t < tokens; ++t) for (int w = 0; w < width; ++w) {
        const size_t i = size_t(t) * width + w;
        s.valid[i] = (w + t) % 9 != 0;
        s.positions[i] = w < width - 3 ? (w * 2 + t * 5) % (first + t) : first + t + w % 3;
    }
    return s;
}

static void matches_reference() {
    const Selection s = mixed(6, 2048, 4995); const Rows r(s.cells(), 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    tqllm_cuda::QsaGather g(s.cells(), r.row_bytes());
    expect_gather(g, s, r, k.p, v.p);
}

static void duplicates_copied_once() {
    Selection s(4, 64, 100);  // every token picks the same 8 cells, 8 times each
    for (size_t i = 0; i < s.positions.size(); ++i) { s.positions[i] = int(i % 8) * 11; s.valid[i] = 1; }
    const Rows r(s.cells(), 256);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    tqllm_cuda::QsaGather g(s.cells(), r.row_bytes());
    expect_gather(g, s, r, k.p, v.p);
    require(reference(s).rows == 8, "8 distinct cells");
}

static void skips_invalid_negative_and_future() {
    Selection s(3, 16, 50);
    for (int t = 0; t < 3; ++t) for (int w = 0; w < 16; ++w) {
        const size_t i = size_t(t) * 16 + w;
        s.valid[i] = w != 3;
        s.positions[i] = w == 5 ? -1 : w == 7 ? 50 + t : w == 9 ? 49 + t : w * 3;  // 50 + t is past token t's cut, 49 + t its last cell
    }
    const Rows r(s.cells(), 256);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    tqllm_cuda::QsaGather g(s.cells(), r.row_bytes());
    expect_gather(g, s, r, k.p, v.p);
}

static void empty_selection() {
    Selection s(2, 32, 40);
    for (size_t i = 0; i < s.positions.size(); ++i) { s.positions[i] = int(i); s.valid[i] = 0; }
    const Rows r(s.cells(), 256);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    tqllm_cuda::QsaGather g(s.cells(), r.row_bytes());
    expect_gather(g, s, r, k.p, v.p);
    require(reference(s).rows == 0, "no rows");
}

static void grows_past_first_shape() {
    const Rows r(70000, 256);  // one long request after a short one: more cells and more selections than at construction
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    tqllm_cuda::QsaGather g(1000, r.row_bytes());
    expect_gather(g, mixed(2, 256, 999), r, k.p, v.p);
    expect_gather(g, mixed(6, 2048, 69995), r, k.p, v.p);
    expect_gather(g, mixed(1, 128, 500), r, k.p, v.p);  // and back to a short one
}

// a call whose compact buffers do not fit (out of memory) throws and leaves the gather usable at its old size: the sizes
// were recorded before the allocations, so the next request ran on freed buffers ("invalid dimensions", illegal address)
static void failed_growth_keeps_working() {
    {   // asking for more than the device on unified memory (GB10) takes the host's memory with it: the kernel OOM killer
        // ran on a GB10 (11-18, ctest -j 4: user session services killed), so the case is skipped there
        int dev = 0, integrated = 0; ck(cudaGetDevice(&dev));
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess && integrated) {
            std::printf("SKIP failed_growth_keeps_working: unified memory\n"); return; } }
    const Rows r(5000, 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    tqllm_cuda::QsaGather g(5000, r.row_bytes());
    expect_gather(g, mixed(2, 256, 4000), r, k.p, v.p);
    size_t fr = 0, tot = 0; ck(cudaMemGetInfo(&fr, &tot));
    const int width = int(std::min<size_t>(size_t(INT32_MAX) / 2, tot / r.row_bytes() + 1));  // K alone is past the device
    bool threw = false;
    try { g.run(nullptr, nullptr, 1, width, 4000, k.p, v.p, nullptr); } catch (const std::exception &) { threw = true; }
    cudaGetLastError();
    require(threw, "a gather larger than the device must fail");
    expect_gather(g, mixed(2, 256, 4000), r, k.p, v.p);
    expect_gather(g, mixed(3, 512, 4990), r, k.p, v.p);
}

static void reads_host_memory() {
    const Selection s = mixed(6, 2048, 8000); const Rows r(s.cells(), 512);
    void * hk = nullptr, * hv = nullptr;  // mapped pinned host pages, as K/V moved to host by TQFN_KV_HOST
    ck(cudaHostAlloc(&hk, r.keys.size() * sizeof(__nv_bfloat16), cudaHostAllocMapped));
    ck(cudaHostAlloc(&hv, r.values.size() * sizeof(__nv_bfloat16), cudaHostAllocMapped));
    std::memcpy(hk, r.keys.data(), r.keys.size() * sizeof(__nv_bfloat16)); std::memcpy(hv, r.values.data(), r.values.size() * sizeof(__nv_bfloat16));
    void * dk = nullptr, * dv = nullptr; ck(cudaHostGetDevicePointer(&dk, hk, 0)); ck(cudaHostGetDevicePointer(&dv, hv, 0));
    try { tqllm_cuda::QsaGather g(s.cells(), r.row_bytes()); expect_gather(g, s, r, dk, dv); }
    catch (...) { cudaFreeHost(hk); cudaFreeHost(hv); throw; }
    ck(cudaFreeHost(hk)); ck(cudaFreeHost(hv));
}

static void ordered_on_its_stream() {
    const Selection s = mixed(5, 1024, 3000); const Rows r(s.cells(), 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    cudaStream_t stream; ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try { tqllm_cuda::QsaGather g(s.cells(), r.row_bytes()); expect_gather(g, s, r, k.p, v.p, stream); }
    catch (...) { cudaStreamDestroy(stream); throw; }
    ck(cudaStreamDestroy(stream));
}


// Row cache (cache_rows > 0): rows of cells below host_cells (K/V in host memory) are kept in a direct-mapped device cache
// between calls. Expectations: R1 every call's compact rows equal the uncached gather's (checked against the CPU model);
// R2 a repeated selection reads every host row from the cache; R3 two cells of one call on the same slot stay correct in
// later calls (one claims the slot, no torn row / tag); R4 rows of device cells (>= host_cells) are never cached.
struct HostRows {
    void * hk = nullptr, * hv = nullptr, * dk = nullptr, * dv = nullptr;
    explicit HostRows(const Rows & r) {
        ck(cudaHostAlloc(&hk, r.keys.size() * sizeof(__nv_bfloat16), cudaHostAllocMapped));
        ck(cudaHostAlloc(&hv, r.values.size() * sizeof(__nv_bfloat16), cudaHostAllocMapped));
        std::memcpy(hk, r.keys.data(), r.keys.size() * sizeof(__nv_bfloat16)); std::memcpy(hv, r.values.data(), r.values.size() * sizeof(__nv_bfloat16));
        ck(cudaHostGetDevicePointer(&dk, hk, 0)); ck(cudaHostGetDevicePointer(&dv, hv, 0));
    }
    ~HostRows() { cudaFreeHost(hk); cudaFreeHost(hv); }
};

static Selection shifted(int tokens, int width, int first, int shift) {  // the next step's selection: mostly the same cells
    Selection s(tokens, width, first);
    for (int t = 0; t < tokens; ++t) for (int w = 0; w < width; ++w) {
        const size_t i = size_t(t) * width + w;
        s.valid[i] = (w + t) % 11 != 0;
        s.positions[i] = (w * 7 + t * 3 + (w % 5 == 0 ? shift * 13 : 0)) % (first + t);
    }
    return s;
}

static void cache_matches_uncached_over_steps() {
    const Rows r(20100, 512); HostRows h(r);
    tqllm_cuda::QsaGather g(20100, r.row_bytes(), 4096);
    for (int step = 0; step < 6; ++step) expect_gather(g, shifted(4, 2048, 20000 + step * 3, step), r, h.dk, h.dv, nullptr, 15000);
}

// shared per-call buffers: two gathers (other K/V, own caches) called in turn, the second over a longer context (the set
// grows), each still matching the uncached copy
static void shared_buffers_match() {
    const Rows a(20100, 512); Rows b(26100, 512);
    for (auto & x : b.keys) x = __float2bfloat16(-__bfloat162float(x) * 0.5f);  // other values than a's at the same cells
    HostRows ha(a), hb(b);
    tqllm_cuda::QsaGather ga(20100, a.row_bytes(), 4096, 4 * 2048, true), gb(20100, b.row_bytes(), 4096, 4 * 2048, true);
    for (int step = 0; step < 4; ++step) {
        expect_gather(ga, shifted(4, 2048, 20000 + step * 3, step), a, ha.dk, ha.dv, nullptr, 15000);
        expect_gather(gb, shifted(4, 2048, 26000 + step * 3, step + 1), b, hb.dk, hb.dv, nullptr, 21000);
    }
}

static void repeat_selection_hits_cache() {
    const Rows r(20100, 512); HostRows h(r);
    tqllm_cuda::QsaGather g(20100, r.row_bytes(), 32768);  // more slots than cells: no conflicts
    const Selection s = shifted(4, 2048, 20000, 0);
    expect_gather(g, s, r, h.dk, h.dv, nullptr, 15000);
    const auto first = g.stats();
    expect_gather(g, s, r, h.dk, h.dv, nullptr, 15000);
    const auto second = g.stats();
    const uint64_t host_rows = second.host_rows - first.host_rows, hits = second.cache_hits - first.cache_hits;
    require(host_rows > 0 && hits == host_rows, "repeat: " + std::to_string(hits) + " of " + std::to_string(host_rows) + " host rows from the cache");
}

static void same_slot_conflict_is_safe() {
    const Rows r(5000, 512); HostRows h(r);
    tqllm_cuda::QsaGather g(5000, r.row_bytes(), 64);
    Selection both(1, 8, 4000);  // cells 10 and 74 (and 138, 202) share slot 10 of 64
    const int cells[8] = {10, 74, 138, 202, 11, 75, 300, 364};
    for (int w = 0; w < 8; ++w) { both.positions[size_t(w)] = cells[w]; both.valid[size_t(w)] = 1; }
    expect_gather(g, both, r, h.dk, h.dv, nullptr, 4000);
    for (int w = 0; w < 8; ++w) {
        Selection one(1, 1, 4000); one.positions[0] = cells[w]; one.valid[0] = 1;
        expect_gather(g, one, r, h.dk, h.dv, nullptr, 4000);
    }
}

static void device_cells_not_cached() {
    const Rows r(5000, 512); HostRows h(r);
    tqllm_cuda::QsaGather g(5000, r.row_bytes(), 8192);
    Selection s(2, 256, 4000);
    for (size_t i = 0; i < s.positions.size(); ++i) { s.positions[i] = 1000 + int(i % 2900); s.valid[i] = 1; }
    expect_gather(g, s, r, h.dk, h.dv, nullptr, 1000);
    const auto a = g.stats();
    expect_gather(g, s, r, h.dk, h.dv, nullptr, 1000);
    const auto b = g.stats();
    require(b.host_rows == a.host_rows && b.cache_hits == a.cache_hits, "device cells read or cached as host rows");
}


// R5: K/V rows rewritten at or below the cached cells (a new prompt that shares only part of the old one) are never
// served stale: run() with written_from at or below a cached cell, or with other K/V buffers, empties the cache
static void rewrite_invalidates_cache() {
    Rows r(5000, 512); HostRows h(r);
    tqllm_cuda::QsaGather g(5000, r.row_bytes(), 8192);
    Selection s(1, 64, 4000);
    for (int w = 0; w < 64; ++w) { s.positions[size_t(w)] = 100 + w; s.valid[size_t(w)] = 1; }
    expect_gather(g, s, r, h.dk, h.dv, nullptr, 4000);  // cells 100..163 cached
    for (size_t i = size_t(120) * r.row; i < size_t(121) * r.row; ++i) {  // the new prompt's row 120 differs
        r.keys[i] = __float2bfloat16(7.f); r.values[i] = __float2bfloat16(-7.f);
    }
    std::memcpy(h.hk, r.keys.data(), r.keys.size() * sizeof(__nv_bfloat16)); std::memcpy(h.hv, r.values.data(), r.values.size() * sizeof(__nv_bfloat16));
    Device<int32_t> dp(s.positions.size()); Device<uint8_t> dm(s.valid.size()); dp.put(s.positions); dm.put(s.valid);
    g.run(dp.p, dm.p, s.tokens, s.width, s.first, h.dk, h.dv, nullptr, 4000, 120);  // this call wrote from position 120 on
    ck(cudaDeviceSynchronize());
    // the compact row of cell 120 is the one its pick (token 0, w 20) was remapped to: in the O(selected) marking the rows
    // are in claim order (atomics across warps), not the reference's cell order, so reference(s).map[120] can name another
    // cell's row
    int32_t j = -1; ck(cudaMemcpy(&j, g.positions() + 20, sizeof(j), cudaMemcpyDeviceToHost));
    require(j >= 0, "cell 120's pick has no compact row");
    std::vector<__nv_bfloat16> k(r.row);
    ck(cudaMemcpy(k.data(), static_cast<const char *>(g.keys()) + size_t(j) * r.row_bytes(), r.row_bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(k.data(), &r.keys[size_t(120) * r.row], r.row_bytes()), "a rewritten row came from the cache (stale)");
}


// R6: the gather runs inside CUDA graph capture (decode layers are captured): a call with more cells and tokens than an
// earlier one must not allocate or sync during capture when the gather was built for that size (max_rows)
static void runs_inside_graph_capture() {
    const Rows r(4200, 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    tqllm_cuda::QsaGather g(4200, r.row_bytes(), 0, 6 * 2048);
    expect_gather(g, mixed(1, 256, 1000), r, k.p, v.p);  // small first call
    const Selection s = mixed(6, 2048, 4100);
    Device<int32_t> dp(s.positions.size()); Device<uint8_t> dm(s.valid.size()); dp.put(s.positions); dm.put(s.valid);
    cudaStream_t st; ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    std::string failed;
    try { g.run(dp.p, dm.p, s.tokens, s.width, s.first, k.p, v.p, st); } catch (const std::exception & e) { failed = e.what(); }
    const cudaError_t end = cudaStreamEndCapture(st, &graph); cudaGetLastError();
    require(failed.empty() && end == cudaSuccess && graph, "capture of a larger call failed: " + (failed.empty() ? std::string(cudaGetErrorString(end)) : failed));
    ck(cudaGraphInstantiate(&exec, graph, 0)); ck(cudaGraphLaunch(exec, st)); ck(cudaStreamSynchronize(st));
    verify_gather(g, s, r);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
}

static void runs_inside_graph_capture_dpos() {
    const Rows r(4200, 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    Device<int> d_pos(1);
    tqllm_cuda::QsaGather g(4200 + 8, r.row_bytes(), 1024, 6 * 2048);
    g.reset_cache(k.p, nullptr);
    const Selection s1 = mixed(1, 256, 1500);
    Device<int32_t> dp(6 * 2048); Device<uint8_t> dm(6 * 2048);
    cudaMemcpy(dp.p, s1.positions.data(), s1.positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dm.p, s1.valid.data(), s1.valid.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);
    const int p1 = s1.first - 1;
    d_pos.put({p1});
    cudaStream_t st; ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    g.run(dp.p, dm.p, s1.tokens, s1.width, 4096, k.p, v.p, st, 1024, 1500, d_pos.p, 1);
    ck(cudaStreamEndCapture(st, &graph));
    ck(cudaGraphInstantiate(&exec, graph, 0));
    ck(cudaGraphLaunch(exec, st)); ck(cudaStreamSynchronize(st));
    verify_gather(g, s1, r);

    // Replay the SAME captured graph at a larger runtime *d_pos without re-capturing,
    // including a future position >= *d_pos + 1 (< 4096 bucket) to verify live causal masking.
    Selection s2 = mixed(1, 256, 3900);
    s2.positions[1] = 3950;
    s2.valid[1] = 1;
    cudaMemcpy(dp.p, s2.positions.data(), s2.positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dm.p, s2.valid.data(), s2.valid.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);
    const int p2 = s2.first - 1;
    d_pos.put({p2});
    ck(cudaGraphLaunch(exec, st)); ck(cudaStreamSynchronize(st));
    verify_gather(g, s2, r);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
}

// R7: a kept graph fills the cache on replay without run() on the host. After a reset, a replay and a rewrite of a row it
// cached, an eager call (with or without d_pos) must not serve the old row (found in review by @fdematos).
static void rewrite_after_replay_is_not_stale() {
    Rows r(512, 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    Device<int> d_pos(1); d_pos.put({255});
    tqllm_cuda::QsaGather g(512, r.row_bytes(), 1024, 2048);
    g.reset_cache(k.p, nullptr);
    Selection s(1, 1, 256); s.positions[0] = 17; s.valid[0] = 1;
    Device<int32_t> dp(1); Device<uint8_t> dm(1); dp.put(s.positions); dm.put(s.valid);
    cudaStream_t st; ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    g.run(dp.p, dm.p, 1, 1, 256, k.p, v.p, st, 64, 255, d_pos.p, 1);
    ck(cudaStreamEndCapture(st, &graph)); ck(cudaGraphInstantiate(&exec, graph, 0));
    for (const bool eager_dpos : {false, true}) {
        g.reset_cache(k.p, st);
        ck(cudaGraphLaunch(exec, st)); ck(cudaStreamSynchronize(st));  // row 17 is cached now
        const float val = eager_dpos ? 11.f : 7.f;
        for (size_t i = 17 * r.row; i < 18 * r.row; ++i) { r.keys[i] = __float2bfloat16(val); r.values[i] = __float2bfloat16(-val); }
        k.put(r.keys); v.put(r.values);
        g.run(dp.p, dm.p, 1, 1, 256, k.p, v.p, st, 64, 17, eager_dpos ? d_pos.p : nullptr, 1);
        ck(cudaStreamSynchronize(st));
        verify_gather(g, s, r);
    }
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
}

// Same replay-after-reset transition when a d_pos graph was captured at first_cells < host_cells and later replayed at
// a higher *d_pos: replay_below_ must track host_cells, not just capture-time min(host_cells, cells).
static void rewrite_after_dpos_advance_replay_is_not_stale() {
    Rows r(512, 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    Device<int> d_pos(1); d_pos.put({10});
    tqllm_cuda::QsaGather g(512, r.row_bytes(), 1024, 2048);
    g.reset_cache(k.p, nullptr);
    Selection s(1, 1, 256); s.positions[0] = 17; s.valid[0] = 1;
    Device<int32_t> dp(1); Device<uint8_t> dm(1); dp.put(s.positions); dm.put(s.valid);
    cudaStream_t st; ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    g.run(dp.p, dm.p, 1, 1, 11, k.p, v.p, st, 64, 10, d_pos.p, 1);
    ck(cudaStreamEndCapture(st, &graph)); ck(cudaGraphInstantiate(&exec, graph, 0));
    g.reset_cache(k.p, st);
    d_pos.put({255});
    ck(cudaGraphLaunch(exec, st)); ck(cudaStreamSynchronize(st));
    for (size_t i = 17 * r.row; i < 18 * r.row; ++i) { r.keys[i] = __float2bfloat16(-9.f); r.values[i] = __float2bfloat16(9.f); }
    k.put(r.keys); v.put(r.values);
    g.run(dp.p, dm.p, 1, 1, 256, k.p, v.p, st, 64, 17, d_pos.p, 1);
    ck(cudaStreamSynchronize(st));
    verify_gather(g, s, r);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
}

// The same without a reset between the capture and the replay: run() itself must count what the graph can cache.
static void rewrite_after_dpos_advance_without_reset_is_not_stale() {
    Rows r(512, 512);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size()); k.put(r.keys); v.put(r.values);
    Device<int> d_pos(1); d_pos.put({10});
    tqllm_cuda::QsaGather g(512, r.row_bytes(), 1024, 2048);
    g.reset_cache(k.p, nullptr);
    Selection s(1, 1, 256); s.positions[0] = 17; s.valid[0] = 1;
    Device<int32_t> dp(1); Device<uint8_t> dm(1); dp.put(s.positions); dm.put(s.valid);
    cudaStream_t st; ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    g.run(dp.p, dm.p, 1, 1, 11, k.p, v.p, st, 64, 10, d_pos.p, 1);
    ck(cudaStreamEndCapture(st, &graph)); ck(cudaGraphInstantiate(&exec, graph, 0));
    d_pos.put({255});
    ck(cudaGraphLaunch(exec, st)); ck(cudaStreamSynchronize(st));
    for (size_t i = 17 * r.row; i < 18 * r.row; ++i) { r.keys[i] = __float2bfloat16(-9.f); r.values[i] = __float2bfloat16(9.f); }
    k.put(r.keys); v.put(r.values);
    g.run(dp.p, dm.p, 1, 1, 256, k.p, v.p, st, 64, 17, d_pos.p, 1);
    ck(cudaStreamSynchronize(st));
    verify_gather(g, s, r);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
}

// A gather whose row cache does not fit throws "out of memory" and frees what it had allocated (no destructor runs on a
// throwing constructor): the caller then attends in place (3.3 gate, 16 GB card). The K cache takes ~60 % of free memory
// so the V cache fails; the old code kept the K cache.
static void oom_frees_partial() {
    {   // fills device memory: skipped on unified memory (GB10), as failed_growth_keeps_working
        int dev = 0, integrated = 0; ck(cudaGetDevice(&dev));
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess && integrated) {
            std::printf("SKIP oom_frees_partial: unified memory\n"); return; } }
    size_t free0 = 0, total = 0; ck(cudaMemGetInfo(&free0, &total));
    const int rows = 1 << 16;
    const size_t row = (free0 * 6 / 10 / size_t(rows)) / 16 * 16;
    bool oom = false;
    try { tqllm_cuda::QsaGather g(10, row, row, rows, 0, false); }
    catch (const std::runtime_error & e) { oom = std::strstr(e.what(), "out of memory") != nullptr; }
    require(oom, "a row cache larger than free memory throws out of memory");
    (void)cudaGetLastError();  // the failed cudaMalloc's error, read once (make_host_gather does the same)
    require(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "no sticky error after the failed allocation");
    size_t free1 = 0; ck(cudaMemGetInfo(&free1, &total));
    require(free1 + (size_t(64) << 20) >= free0, "the partly made gather freed its K cache");
}
static void rejects_bad_shapes() {
    auto throws = [](const std::function<void()> & f) { try { f(); } catch (const std::invalid_argument &) { return true; } return false; };
    require(throws([] { tqllm_cuda::QsaGather g(0, 512); }), "zero cells");
    require(throws([] { tqllm_cuda::QsaGather g(10, 0); }), "zero row bytes");
    require(throws([] { tqllm_cuda::QsaGather g(10, 520); }), "row bytes not a multiple of 16");
    tqllm_cuda::QsaGather g(10, 512);
    require(throws([&] { g.run(nullptr, nullptr, 0, 4, 5, nullptr, nullptr, nullptr); }), "zero tokens");
    require(throws([&] { g.run(nullptr, nullptr, 1, 0, 5, nullptr, nullptr, nullptr); }), "zero width");
    require(throws([&] { g.run(nullptr, nullptr, 1, 4, 0, nullptr, nullptr, nullptr); }), "zero cells");
}

static void attention_bits_unchanged() {
    constexpr int kvh = 2, heads = 24, dim = 256;
    const Selection s = mixed(6, 2048, 4995); const Rows r(s.cells(), size_t(kvh) * dim);
    std::vector<float> query(size_t(s.tokens) * heads * dim);
    for (size_t i = 0; i < query.size(); ++i) query[i] = float(int(i * 7 % 113) - 56) / 29.f;
    Device<__nv_bfloat16> dk(r.keys.size()), dv(r.values.size()); Device<float> dq(query.size()), o1(query.size()), o2(query.size());
    Device<int32_t> dp(s.positions.size()); Device<uint8_t> dm(s.valid.size());
    dk.put(r.keys); dv.put(r.values); dq.put(query); dp.put(s.positions); dm.put(s.valid);
    tqllm_cuda::qsa_attention_direct(dq.p, dk.p, dv.p, {dp.p, dm.p, s.width}, o1.p, s.tokens, s.first, heads, kvh, dim, nullptr);
    tqllm_cuda::QsaGather g(s.cells(), r.row_bytes());
    g.run(dp.p, dm.p, s.tokens, s.width, s.first, dk.p, dv.p, nullptr);
    tqllm_cuda::qsa_attention_direct(dq.p, static_cast<const __nv_bfloat16 *>(g.keys()), static_cast<const __nv_bfloat16 *>(g.values()),
                                     {g.positions(), dm.p, s.width}, o2.p, s.tokens, s.tokens * s.width + 1, heads, kvh, dim, nullptr);
    ck(cudaDeviceSynchronize());
    const auto a = o1.get(query.size()), b = o2.get(query.size());
    for (size_t i = 0; i < a.size(); ++i) require(!std::memcmp(&a[i], &b[i], sizeof(float)), "attention output differs at " + std::to_string(i));
}

// bench: one decode layer's gather at a long context (6-row verify block, top-2048 blocks of 4 cells, the host rows below
// cells - 32K through a 16K-row cache, the picks moving a little each step): the scan marking vs the O(selected) one
static void bench(int cells) {
    const int tokens = 6, width = 2048 + 3; const size_t row = 512;  // 2 kv heads x 256 bf16
    Device<__nv_bfloat16> k(size_t(cells) * row), v(size_t(cells) * row);
    std::vector<Selection> steps;
    for (int st = 0; st < 8; ++st) {
        Selection s(tokens, width, cells - tokens);
        for (int t = 0; t < tokens; ++t) for (int w = 0; w < width; ++w) {
            const size_t i = size_t(t) * width + w; s.valid[i] = 1;
            const int block = w < 2048 ? int((uint64_t(w) * 2654435761u + uint64_t(t % 2) * 97 + uint64_t(w % 16 == 0 ? st : 0) * 7919) % uint64_t((cells - 8) / 4)) : -1;
            s.positions[i] = block >= 0 ? block * 4 + (w % 4) : cells - tokens - 3 + (w - 2048) + t;
        }
        steps.push_back(s);
    }
    std::vector<std::unique_ptr<Device<int32_t>>> dps; std::vector<std::unique_ptr<Device<uint8_t>>> dms;
    for (auto & s : steps) { dps.push_back(std::make_unique<Device<int32_t>>(s.positions.size())); dps.back()->put(s.positions);
                             dms.push_back(std::make_unique<Device<uint8_t>>(s.valid.size())); dms.back()->put(s.valid); }
    auto dp = [&](int i) { return dps[size_t(i)]->p; }; auto dm = [&](int i) { return dms[size_t(i)]->p; };
    for (bool scan : {true, false, true, false}) {
        tqllm_cuda::qsa_gather_set_scan(scan);
        tqllm_cuda::QsaGather g(cells, row * 2, 16384, tokens * width);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        for (int w = 0; w < 4; ++w) g.run(dp(w % 8), dm(w % 8), tokens, width, cells - tokens, k.p, v.p, nullptr, cells - 32768);
        const int reps = 200; cudaEventRecord(a);
        for (int r = 0; r < reps; ++r) g.run(dp(r % 8), dm(r % 8), tokens, width, cells - tokens, k.p, v.p, nullptr, cells - 32768);
        cudaEventRecord(b); cudaEventSynchronize(b); float ms = 0; cudaEventElapsedTime(&ms, a, b);
        std::printf("bench cells %d %s: %.1f us per gather\n", cells, scan ? "scan" : "list", 1000.f * ms / reps);
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    tqllm_cuda::qsa_gather_set_scan(false);
}

static void scan_mode_matches() {  // the first version (pass over every cell) still meets the same contract
    tqllm_cuda::qsa_gather_set_scan(true);
    try { matches_reference(); duplicates_copied_once(); cache_matches_uncached_over_steps(); } catch (...) { tqllm_cuda::qsa_gather_set_scan(false); throw; }
    tqllm_cuda::qsa_gather_set_scan(false);
}

static void scan_mode_boundaries_and_growth() {
    struct ScanGuard {
        ScanGuard() { tqllm_cuda::qsa_gather_set_scan(true); }
        ~ScanGuard() { tqllm_cuda::qsa_gather_set_scan(false); }
    } guard;
    const Rows r(65537, 256);
    Device<__nv_bfloat16> k(r.keys.size()), v(r.values.size());
    k.put(r.keys);
    v.put(r.values);
    // Exact 1-level (<=256), 2-level (257..65536), and 3-level (>=65537) recursive exclusive-sum boundaries.
    for (int cells : {256, 257, 65536, 65537}) {
        const Selection s = mixed(2, std::min(256, cells), cells - 1);
        tqllm_cuda::QsaGather g(cells, r.row_bytes());
        expect_gather(g, s, r, k.p, v.p);
    }
    // Single QsaGather constructed with cells <= 256 (temp == nullptr) grown through 2-level and 3-level scan sizes.
    tqllm_cuda::QsaGather g(128, r.row_bytes());
    for (int cells : {128, 256, 257, 65537, 128}) {
        const Selection s = mixed(2, std::min(256, cells), cells - 1);
        expect_gather(g, s, r, k.p, v.p);
    }
}

// Failing-first 1: four 4-token QSA blocks separated by stride 16384 (16 cells total in a 16384-row cache, host_cells=115000).
// Direct-mapped c % 16384 + atomicMin ping-pong evicted 12 of the 16 rows on every single step (25% hit rate forever).
// 4-way hashed set-associative LRU keeps all 16 rows resident with 100% cache hits from step 2 onward.
static void aliased_blocks_do_not_ping_pong() {
    const Rows r(80000, 256);
    HostRows h(r);
    tqllm_cuda::QsaGather g(80000, r.row_bytes(), 16384, 16);
    Selection s(1, 16, 79000);
    const int bases[4] = {40, 40 + 16384, 40 + 32768, 40 + 49152};
    for (int b = 0; b < 4; ++b)
        for (int j = 0; j < 4; ++j) {
            s.positions[size_t(4 * b + j)] = bases[b] + j;
            s.valid[size_t(4 * b + j)] = 1;
        }
    expect_gather(g, s, r, h.dk, h.dv, nullptr, 75000);
    for (int step = 2; step <= 4; ++step) {
        s.first = 79000 + step;
        const auto before = g.stats();
        expect_gather(g, s, r, h.dk, h.dv, nullptr, 75000);
        const auto after = g.stats();
        const uint64_t hr = after.host_rows - before.host_rows, hits = after.cache_hits - before.cache_hits;
        require(hr == 16 && hits == 16,
                "aliased stride-16384 blocks ping-ponged: " + std::to_string(hits) + " of " + std::to_string(hr) + " hits");
    }
}

// Failing-first 2: 131K host-KV decode working set (1024 active 4-token blocks = 4096 host rows, 25% of a 16384-row cache,
// drawn across 115000 host cells, matching real 131K decode's 3753-5565 host rows/layer/step). Direct-mapped c % 16384
// suffered ~22% eternal ping-pong misses even with zero block churn; 4-way hashed LRU retains >= 99% in list and scan modes.
static void working_set_131k_retains_hits() {
    const int total_cells = 120000, host_cells = 115000, active_blocks = 1024;
    const Rows r(total_cells, 128);  // 256 B/row so 120K pinned host rows stay ~61 MiB
    HostRows h(r);
    Selection s(2, active_blocks * 4 / 2, 118000);
    std::vector<uint8_t> used_b(size_t(host_cells / 4), 0);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, host_cells / 4 - 1);
    int placed = 0;
    while (placed < active_blocks) {
        const int b = dist(rng);
        if (used_b[size_t(b)]) continue;
        used_b[size_t(b)] = 1;
        for (int j = 0; j < 4; ++j) {
            s.positions[size_t(placed * 4 + j)] = 4 * b + j;
            s.valid[size_t(placed * 4 + j)] = 1;
        }
        ++placed;
    }
    for (bool scan : {false, true}) {
        tqllm_cuda::qsa_gather_set_scan(scan);
        try {
            tqllm_cuda::QsaGather g(total_cells, r.row_bytes(), 16384, s.tokens * s.width);
            expect_gather(g, s, r, h.dk, h.dv, nullptr, host_cells);
            const auto s1 = g.stats();
            Selection s_next = s;
            s_next.first += 4;
            expect_gather(g, s_next, r, h.dk, h.dv, nullptr, host_cells);
            const auto s2 = g.stats();
            const uint64_t hr = s2.host_rows - s1.host_rows, hits = s2.cache_hits - s1.cache_hits;
            const double hit_pct = hr ? (100.0 * double(hits) / double(hr)) : 0.0;
            require(hr == uint64_t(active_blocks * 4) && hit_pct >= 99.0,
                    std::string(scan ? "scan" : "list") + " 131K working set hit rate " + std::to_string(hit_pct) + "% < 99%");
        } catch (...) {
            tqllm_cuda::qsa_gather_set_scan(false);
            throw;
        }
    }
    tqllm_cuda::qsa_gather_set_scan(false);
}

// Failing-first 3: single 4-way set (cache_rows = 4) evicts the true Least Recently Used way rather than the highest cell id.
static void lru_evicts_least_recently_used_way() {
    const Rows r(2000, 128);
    HostRows h(r);
    tqllm_cuda::QsaGather g(2000, r.row_bytes(), 4, 8);
    auto run_cells = [&](std::initializer_list<int> cs) {
        Selection s(1, int(cs.size()), 1900);
        int idx = 0;
        for (int c : cs) { s.positions[size_t(idx)] = c; s.valid[size_t(idx)] = 1; ++idx; }
        const auto a = g.stats();
        expect_gather(g, s, r, h.dk, h.dv, nullptr, 1800);
        const auto b = g.stats();
        return std::pair<uint64_t, uint64_t>{b.host_rows - a.host_rows, b.cache_hits - a.cache_hits};
    };
    // Fill all 4 ways in one call, verify 4/4 hit on repeat.
    run_cells({400, 300, 200, 100});
    auto rep4 = run_cells({400, 300, 200, 100});
    require(rep4.first == 4 && rep4.second == 4, "4 ways filled in one call: got " + std::to_string(rep4.second) + "/4 hits");
    // Touch 400, 200, 100 in order across calls so 300 becomes the oldest (LRU) way.
    run_cells({400});
    run_cells({200});
    run_cells({100});
    // Insert 500 -> must evict 300 (oldest), keeping {400, 200, 100, 500}.
    run_cells({500});
    auto kept = run_cells({400, 200, 100, 500});
    require(kept.first == 4 && kept.second == 4,
            "LRU should keep {400,200,100,500} after evicting 300: got " + std::to_string(kept.second) + "/4 hits");
}

// Boundary test (SDLC step 7: below / at / above 4-way set sizes + asymmetric qsa-q8q4 544/288 B rows + eager d_pos reset).
static void boundary_cache_sizes_and_q8q4_rows() {
    for (int cache_rows : {0, 1, 3, 4, 5, 16, 65}) {
        const size_t k_bytes = 544, v_bytes = 288;  // real qsa-q8q4 row bytes (both 16-byte aligned)
        const int cells = 600;
        std::vector<uint8_t> kh(size_t(cells) * k_bytes), vh(size_t(cells) * v_bytes);
        for (size_t i = 0; i < kh.size(); ++i) kh[i] = uint8_t((i * 37 + 11) & 0xff);
        for (size_t i = 0; i < vh.size(); ++i) vh[i] = uint8_t((i * 53 + 7) & 0xff);
        void * pk = nullptr, * pv = nullptr, * dk = nullptr, * dv = nullptr;
        ck(cudaHostAlloc(&pk, kh.size(), cudaHostAllocMapped));
        ck(cudaHostAlloc(&pv, vh.size(), cudaHostAllocMapped));
        std::memcpy(pk, kh.data(), kh.size());
        std::memcpy(pv, vh.data(), vh.size());
        ck(cudaHostGetDevicePointer(&dk, pk, 0));
        ck(cudaHostGetDevicePointer(&dv, pv, 0));
        try {
            tqllm_cuda::QsaGather g(cells, k_bytes, v_bytes, cache_rows, 2 * 32);
            Selection s(2, 32, 550);
            for (int t = 0; t < 2; ++t)
                for (int w = 0; w < 32; ++w) {
                    s.positions[size_t(t * 32 + w)] = (w * 17 + t * 5) % 500;
                    s.valid[size_t(t * 32 + w)] = (w % 7) != 0;
                }
            Device<int32_t> dp(s.positions.size());
            Device<uint8_t> dm(s.valid.size());
            dp.put(s.positions); dm.put(s.valid);
            Device<int> d_pos(1); d_pos.put({549});
            for (int rep = 0; rep < 3; ++rep) {
                g.run(dp.p, dm.p, s.tokens, s.width, 550, dk, dv, nullptr, 450, 550, d_pos.p, 1);
                ck(cudaDeviceSynchronize());
                const Model m = reference(s);
                std::vector<int32_t> got(s.positions.size());
                ck(cudaMemcpy(got.data(), g.positions(), got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                std::vector<uint8_t> gk(size_t(m.rows) * k_bytes), gv(size_t(m.rows) * v_bytes);
                if (m.rows) {
                    ck(cudaMemcpy(gk.data(), g.keys(), gk.size(), cudaMemcpyDeviceToHost));
                    ck(cudaMemcpy(gv.data(), g.values(), gv.size(), cudaMemcpyDeviceToHost));
                }
                for (size_t i = 0; i < got.size(); ++i) {
                    require((got[i] >= 0) == (m.positions[i] >= 0) && got[i] < m.rows, "q8q4 pos");
                    if (got[i] < 0) continue;
                    const int c = s.positions[i];
                    require(!std::memcmp(&gk[size_t(got[i]) * k_bytes], &kh[size_t(c) * k_bytes], k_bytes), "q8q4 k");
                    require(!std::memcmp(&gv[size_t(got[i]) * v_bytes], &vh[size_t(c) * v_bytes], v_bytes), "q8q4 v");
                }
            }
            // Verify eager d_pos call with rewritten row invalidates cache rather than serving stale cached row.
            kh[size_t(17) * k_bytes] ^= 0xff;
            std::memcpy(pk, kh.data(), kh.size());
            g.run(dp.p, dm.p, s.tokens, s.width, 550, dk, dv, nullptr, 450, 17, d_pos.p, 1);
            ck(cudaDeviceSynchronize());
            std::vector<int32_t> got(s.positions.size());
            ck(cudaMemcpy(got.data(), g.positions(), got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            const int32_t row17 = got[1];  // t=0, w=1 -> pos=17, valid=1
            require(row17 >= 0, "cell 17 mapped");
            uint8_t byte0 = 0;
            ck(cudaMemcpy(&byte0, static_cast<const uint8_t *>(g.keys()) + size_t(row17) * k_bytes, 1, cudaMemcpyDeviceToHost));
            require(byte0 == kh[size_t(17) * k_bytes], "eager d_pos rewrite served stale cache row");
        } catch (...) {
            cudaFreeHost(pk); cudaFreeHost(pv);
            throw;
        }
        ck(cudaFreeHost(pk)); ck(cudaFreeHost(pv));
    }
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "bench") { for (int c : {32768, 65536, 122880}) bench(c); return 0; }
    const struct { const char * name; void (*run)(); } cases[] = {
        {"scan_mode_matches", scan_mode_matches},
        {"scan_mode_boundaries_and_growth", scan_mode_boundaries_and_growth},
        {"matches_reference", matches_reference},
        {"duplicates_copied_once", duplicates_copied_once},
        {"skips_invalid_negative_and_future", skips_invalid_negative_and_future},
        {"empty_selection", empty_selection},
        {"grows_past_first_shape", grows_past_first_shape},
        {"reads_host_memory", reads_host_memory},
        {"ordered_on_its_stream", ordered_on_its_stream},
        {"rejects_bad_shapes", rejects_bad_shapes},
        {"attention_bits_unchanged", attention_bits_unchanged},
        {"cache_matches_uncached_over_steps", cache_matches_uncached_over_steps},
        {"shared_buffers_match", shared_buffers_match},
        {"repeat_selection_hits_cache", repeat_selection_hits_cache},
        {"same_slot_conflict_is_safe", same_slot_conflict_is_safe},
        {"device_cells_not_cached", device_cells_not_cached},
        {"rewrite_invalidates_cache", rewrite_invalidates_cache},
        {"runs_inside_graph_capture", runs_inside_graph_capture},
        {"runs_inside_graph_capture_dpos", runs_inside_graph_capture_dpos},
        {"rewrite_after_replay_is_not_stale", rewrite_after_replay_is_not_stale},
        {"rewrite_after_dpos_advance_replay_is_not_stale", rewrite_after_dpos_advance_replay_is_not_stale},
        {"rewrite_after_dpos_advance_without_reset_is_not_stale", rewrite_after_dpos_advance_without_reset_is_not_stale},
        {"aliased_blocks_do_not_ping_pong", aliased_blocks_do_not_ping_pong},
        {"working_set_131k_retains_hits", working_set_131k_retains_hits},
        {"lru_evicts_least_recently_used_way", lru_evicts_least_recently_used_way},
        {"boundary_cache_sizes_and_q8q4_rows", boundary_cache_sizes_and_q8q4_rows},
        {"failed_growth_keeps_working", failed_growth_keeps_working},
        {"oom_frees_partial", oom_frees_partial},
    };
    int failed = 0;
    for (const auto & c : cases) {
        try { c.run(); std::printf("PASS %s\n", c.name); }
        catch (const std::exception & e) { ++failed; std::printf("FAIL %s: %s\n", c.name, e.what()); cudaGetLastError(); }
    }
    std::printf("%d of %zu cases failed\n", failed, sizeof(cases) / sizeof(cases[0]));
    return failed ? 1 : 0;
}
