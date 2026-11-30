#pragma once
// Inkling-2 routed-expert stacks and their device residency (inkling2_model.cpp): the whole stack on the device, or `slots`
// experts on the device and the rest in mapped host memory, reached through per-expert pointer tables (wp / ap) that the
// kernels (and graphs captured over them) read at run time. Kept here so the slot bookkeeping is unit-tested
// (tests/inkling2_experts.cpp) apart from the model.
#include "inkling2_kernels.cuh"

#include <algorithm>
#include <cstdlib>
#if defined(__linux__)
#include <execinfo.h>
#endif
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm::inkling2_experts {

inline void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2: ") + what + ": " + cudaGetErrorString(e));
}

struct Dev {
    void * p = nullptr;
    Dev() = default;
    explicit Dev(size_t n) {
        if (!n) return;
        if (const cudaError_t e = cudaMalloc(&p, n); e != cudaSuccess) {  // the size asked and what was free: which buffer did not fit
            cudaGetLastError();
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            std::string at;  // the callers: which buffer it was
#if defined(__linux__)
            void * fr_[6];
            const int nf = backtrace(fr_, 6);
            if (char ** sy = backtrace_symbols(fr_, nf)) {
                for (int i = 1; i < nf; ++i) { at += " <- "; at += sy[i]; }
                std::free(sy);
            }
#endif
            throw std::runtime_error("inkling2: malloc: " + std::string(cudaGetErrorString(e)) + " (" + std::to_string(n >> 20) + " MiB asked, " +
                                     std::to_string(fr >> 20) + " MiB free)" + at);
        }
    }
    ~Dev() { if (p) cudaFree(p); }
    Dev(Dev && o) noexcept : p(std::exchange(o.p, nullptr)) {}
    Dev & operator=(Dev && o) noexcept { if (this != &o) { if (p) cudaFree(p); p = std::exchange(o.p, nullptr); } return *this; }
    template <class T> T * as() const { return static_cast<T *>(p); }
};
// page-locked host memory mapped into the device address space (experts that do not fit the device stream from it)
struct Pinned {
    void * p = nullptr;
    Pinned() = default;
    explicit Pinned(size_t n) { if (n) ck(cudaHostAlloc(&p, n, cudaHostAllocMapped), "host alloc"); }
    ~Pinned() { if (p) cudaFreeHost(p); }
    Pinned(Pinned && o) noexcept : p(std::exchange(o.p, nullptr)) {}
    Pinned & operator=(Pinned && o) noexcept { if (this != &o) { if (p) cudaFreeHost(p); p = std::exchange(o.p, nullptr); } return *this; }
    template <class T> T * as() const { return static_cast<T *>(p); }
};
// routed-expert stack: MXFP8 rows as stored, or NVFP4 repacked into NVF4 planes (codes / scales + global), or TQT. Loaded
// to pinned host memory; place() moves the whole stack to the device, or `slots` experts of it (the rest stream from the
// host through the pointer tables wp / ap)
struct Experts {
    Dev d, aux, wp, ap; Pinned hw, ha;
    Dev d2, aux2;  // slots added after the load (grow) live here, so growing never copies or frees the first block
    int rows = 0, cols = 0, E = 0, slots = 0, slots1 = 0;  // slots1: slots in d / aux (the rest in d2 / aux2)
    std::vector<int> slot_of, expert_of;  // partial residency: expert -> slot (-1: host), slot -> expert
    tqllm_cuda::inkling2::ExpertMat m;
    // BF16 prompt copies (big cards only): eg.bgu holds gate + up [E][2 rows][cols], ed.bdn the down [E][rows][cols]
    Dev bgu, bdn;
    size_t bytes() const { return (m.stride + m.aux_stride) * size_t(E); }
    size_t bf16_bytes() const { return size_t(rows) * cols * 2 * size_t(E); }
};

inline const uint8_t * host_dev(const Pinned & h) {  // the device address of mapped host memory
    void * d = nullptr;
    ck(cudaHostGetDevicePointer(&d, h.p, 0), "host map");
    return static_cast<const uint8_t *>(d);
}
inline uint8_t * slot_w(Experts & x, int sl) {
    return sl < x.slots1 ? x.d.as<uint8_t>() + x.m.stride * sl : x.d2.as<uint8_t>() + x.m.stride * (sl - x.slots1);
}
inline uint8_t * slot_a(Experts & x, int sl) {
    return sl < x.slots1 ? x.aux.as<uint8_t>() + x.m.aux_stride * sl : x.aux2.as<uint8_t>() + x.m.aux_stride * (sl - x.slots1);
}
inline void upload_slot(Experts & x, int slot, int e, cudaStream_t s) {
    const size_t A = x.m.aux_stride, W = x.m.stride;
    ck(cudaMemcpyAsync(slot_w(x, slot), x.hw.as<uint8_t>() + W * e, W, cudaMemcpyHostToDevice, s), "slot");
    if (A) ck(cudaMemcpyAsync(slot_a(x, slot), x.ha.as<uint8_t>() + A * e, A, cudaMemcpyHostToDevice, s), "slot");
}
inline void write_tables(Experts & x, cudaStream_t s) {
    const size_t A = x.m.aux_stride, W = x.m.stride;
    const uint8_t * hw = host_dev(x.hw), * ha = A ? host_dev(x.ha) : nullptr;
    std::vector<const uint8_t *> w(size_t(x.E)), a(size_t(x.E));
    for (int e = 0; e < x.E; ++e) {
        const int sl = x.slot_of[size_t(e)];
        w[size_t(e)] = sl >= 0 ? slot_w(x, sl) : hw + W * e;
        a[size_t(e)] = A ? (sl >= 0 ? slot_a(x, sl) : ha + A * e) : nullptr;
    }
    ck(cudaMemcpyAsync(x.wp.p, w.data(), w.size() * sizeof(void *), cudaMemcpyHostToDevice, s), "tables");
    ck(cudaMemcpyAsync(x.ap.p, a.data(), a.size() * sizeof(void *), cudaMemcpyHostToDevice, s), "tables");
    ck(cudaStreamSynchronize(s), "tables");
}
// the whole stack to the device (no tables), or `slots` experts (the first `slots`, until replan() picks by use)
inline void place(Experts & x, int slots, cudaStream_t s) {
    x.slots = std::min(slots, x.E);
    const size_t A = x.m.aux_stride, W = x.m.stride;
    if (x.slots == x.E) {
        x.d = Dev(W * size_t(x.E)); ck(cudaMemcpy(x.d.p, x.hw.p, W * size_t(x.E), cudaMemcpyHostToDevice), "upload");
        if (A) { x.aux = Dev(A * size_t(x.E)); ck(cudaMemcpy(x.aux.p, x.ha.p, A * size_t(x.E), cudaMemcpyHostToDevice), "upload"); }
        x.hw = Pinned(); x.ha = Pinned();
        x.m.w = x.d.as<uint8_t>(); x.m.aux = x.aux.as<uint8_t>(); x.m.wp = x.m.ap = nullptr;
        return;
    }
    x.d = Dev(W * size_t(std::max(1, x.slots))); if (A) x.aux = Dev(A * size_t(std::max(1, x.slots)));
    x.slots1 = x.slots;
    x.wp = Dev(size_t(x.E) * sizeof(void *)); x.ap = Dev(size_t(x.E) * sizeof(void *));
    x.slot_of.assign(size_t(x.E), -1); x.expert_of.assign(size_t(x.slots), -1);
    for (int e = 0; e < x.slots; ++e) { x.slot_of[size_t(e)] = e; x.expert_of[size_t(e)] = e; }
    x.m.w = x.m.aux = nullptr;
    x.m.wp = x.wp.as<const uint8_t *>(); x.m.ap = A ? x.ap.as<const uint8_t *>() : nullptr;
    for (int e = 0; e < x.slots; ++e) upload_slot(x, e, e, s);
    write_tables(x, s);
}
// experts per layer that `free_bytes` beyond `margin` adds to `share` resident (of E), one expert in every layer costing
// `per_expert` bytes; an explicit expert budget (SIZE_MAX: none) stays the cap
inline int grow_count(size_t free_bytes, size_t margin, size_t per_expert, int share, int E, size_t budget) {
    if (share >= E || per_expert == 0) return 0;
    size_t room = free_bytes > margin ? free_bytes - margin : 0;
    if (budget != SIZE_MAX) {
        const size_t used = per_expert * size_t(share);
        room = std::min(room, budget > used ? budget - used : 0);
    }
    return int(std::min<size_t>(size_t(E - share), room / per_expert));
}
// --np K / V pool pages: every sequence's pages at its full context come before resident experts (experts keep at least
// `expert_floor` bytes, the rest of the experts read from host memory), so a request never runs out of pages for an
// answer within its context; less than all only when even that does not fit, never under `floor_pages`
inline size_t pool_pages(size_t free_bytes, size_t later, size_t expert_floor, size_t all_pages, size_t floor_pages, size_t page_bytes) {
    const size_t keep = later + expert_floor;
    const size_t room = free_bytes > keep ? free_bytes - keep : 0;
    return std::max(floor_pages, std::min(all_pages, page_bytes ? room / page_bytes : 0));
}
// grow a partially resident stack to `share` slots: the new slots in their own block (d2), filled with experts not yet on
// the device, and the tables rewritten. The stack stays behind the tables even at share == E: graphs captured over the
// tables keep reading them, and the first block (which they may point into) is never freed or moved. Once per stack.
inline void grow(Experts & x, int share, cudaStream_t s) {
    if (!x.wp.p) throw std::runtime_error("inkling2: grow needs a partially resident stack");
    if (x.d2.p) throw std::runtime_error("inkling2: grow runs once");
    share = std::min(share, x.E);
    if (share <= x.slots) return;
    const size_t A = x.m.aux_stride, W = x.m.stride;
    x.d2 = Dev(W * size_t(share - x.slots)); if (A) x.aux2 = Dev(A * size_t(share - x.slots));
    x.expert_of.resize(size_t(share), -1);
    int sl = x.slots;
    for (int e = 0; e < x.E && sl < share; ++e)
        if (x.slot_of[size_t(e)] < 0) { x.slot_of[size_t(e)] = sl; x.expert_of[size_t(sl)] = e; upload_slot(x, sl, e, s); ++sl; }
    x.slots = share;
    write_tables(x, s);
}
// re-plan one stack: the experts with want[e] (at most `slots` of them) on the device, moving the fewest; returns the
// experts moved
inline int replan(Experts & x, const std::vector<char> & want, cudaStream_t s) {
    std::vector<int> free_slots;
    for (int sl = 0; sl < x.slots; ++sl)
        if (!want[size_t(x.expert_of[size_t(sl)])]) { x.slot_of[size_t(x.expert_of[size_t(sl)])] = -1; free_slots.push_back(sl); }
    int moved = 0;
    for (int e = 0; e < x.E; ++e)
        if (want[size_t(e)] && x.slot_of[size_t(e)] < 0) {
            if (free_slots.empty()) throw std::runtime_error("inkling2: replan wants more experts than slots");
            const int sl = free_slots.back(); free_slots.pop_back();
            x.slot_of[size_t(e)] = sl; x.expert_of[size_t(sl)] = e;
            upload_slot(x, sl, e, s);
            ++moved;
        }
    write_tables(x, s);
    return moved;
}

}  // namespace tqllm::inkling2_experts
