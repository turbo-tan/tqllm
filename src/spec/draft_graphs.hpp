#pragma once
// Recorded CUDA step graphs of a drafter. A graph only saves launch time: a card without room for one more runs the same work
// unrecorded, and the answer goes on. Every new shape costs device memory, so recording stops while less than kMinFree is left
// (the engines' own limit) and, after a graph did not fit, until the drafter drops its graphs.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include "device_free_cuda.hpp"
#include "graph_capture.hpp"

namespace tqllm {
// The driver loads a kernel's code at its first launch. Without memory for it that launch fails as "unknown error", and so does
// every later one; so the engines leave this much free and give something back when it is gone.
constexpr size_t kLaunchRoom = size_t(64) << 20;
inline size_t (*card_room)() = [] { return device_free_bytes(); };  // replaced by tests

// True when this failure is the full card's, not a fault of the program: the driver says so, or it cannot say what is wrong
// while next to nothing is free and the card still works
inline bool card_is_full(const char * what) {
    if (std::strstr(what, "out of memory")) return true;
    return std::strstr(what, "unknown error") && card_room() < kLaunchRoom && cudaDeviceSynchronize() == cudaSuccess;
}

// A launch that fails says so only in the runtime's last error
inline void check_launches(const char * where) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

// Drafts are optional: false when `body` found no room on the card (its work so far is dropped), any other failure is thrown
template <class Body>
bool fits_on_card(Body && body) {
    // An error from before is not this body's: a refused allocation handled elsewhere is dropped, any other one stays for its owner
    const cudaError_t before = cudaPeekAtLastError();
    if (before == cudaErrorMemoryAllocation) (void) cudaGetLastError();
    const bool mine = before == cudaSuccess || before == cudaErrorMemoryAllocation;
    int dev = -1;
    const bool have = cudaGetDevice(&dev) == cudaSuccess;
    try {
        body();
        if (mine) check_launches("GPU launch");
        return true;
    } catch (const std::exception & e) {
        if (!(mine ? card_is_full(e.what()) : std::strstr(e.what(), "out of memory") != nullptr)) throw;
    }
    (void) cudaGetLastError();  // handled here: the next launch check must not take it for its own error
    if (have) (void) cudaSetDevice(dev);
    return false;
}

class DraftGraphs {
  public:
    static constexpr size_t kMinFree = size_t(256) << 20;
    size_t (*free_bytes)() = [] { return driver_free_bytes(); };  // both replaced by tests
    cudaError_t (*instantiate)(cudaGraphExec_t *, cudaGraph_t, unsigned long long) = cudaGraphInstantiate;

    GraphAuxStream peer;  // second GPU of a drafter split over two cards: it needs the room too, and its capture ends with ours

    void dropped() { full_ = false; }  // the drafter destroyed its graphs: their memory is free again
    bool full() const { return full_; }

    // The graph for `key`, recorded now if it is new; nullptr: no room for it
    template <class Map, class Body>
    cudaGraphExec_t get(Map & graphs, const typename Map::key_type & key, cudaStream_t s, Body && body) {
        if (const auto it = graphs.find(key); it != graphs.end()) return it->second;
        if (full_ || room() < kMinFree) return nullptr;
        cudaGraph_t cg = nullptr;
        try {
            cg = capture_graph(s, body, &peer, peer.stream ? 1 : 0);
        } catch (const GraphCaptureError & e) {
            if (!e.is_oom()) throw;
            full_ = true;
            return nullptr;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t e = instantiate(&exec, cg, 0);
        (void) cudaGraphDestroy(cg);
        if (e == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            full_ = true;
            return nullptr;
        }
        ck(e);
        graphs.emplace(key, exec);
        return exec;
    }

    template <class Map, class Body>
    void run(Map & graphs, const typename Map::key_type & key, cudaStream_t s, Body && body) {
        if (cudaGraphExec_t exec = get(graphs, key, s, body)) ck(cudaGraphLaunch(exec, s));
        else body();
    }

  private:
    size_t room() const {
        const size_t here = free_bytes();
        int dev = 0;
        if (peer.device < 0 || cudaGetDevice(&dev) != cudaSuccess || cudaSetDevice(peer.device) != cudaSuccess) return here;
        const size_t there = free_bytes();
        ck(cudaSetDevice(dev));
        return here < there ? here : there;
    }
    static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("drafter graph: ") + cudaGetErrorString(e)); }
    bool full_ = false;
};
}  // namespace tqllm
