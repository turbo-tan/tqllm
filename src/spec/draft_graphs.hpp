#pragma once
// Recorded CUDA step graphs of a drafter. A graph only saves launch time: a card without room for one more runs the same work
// unrecorded, and the answer goes on. Every new shape costs device memory, so recording stops while less than kMinFree is left
// (the engines' own limit) and, after a graph did not fit, until the drafter drops its graphs.
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include "device_free_cuda.hpp"
#include "graph_capture.hpp"

namespace tqllm {
class DraftGraphs {
  public:
    static constexpr size_t kMinFree = size_t(256) << 20;
    size_t (*free_bytes)() = [] { return driver_free_bytes(); };  // both replaced by tests
    cudaError_t (*instantiate)(cudaGraphExec_t *, cudaGraph_t, unsigned long long) = cudaGraphInstantiate;

    void dropped() { full_ = false; }  // the drafter destroyed its graphs: their memory is free again
    bool full() const { return full_; }

    // The graph for `key`, recorded now if it is new; nullptr: no room for it
    template <class Map, class Body>
    cudaGraphExec_t get(Map & graphs, const typename Map::key_type & key, cudaStream_t s, Body && body) {
        if (const auto it = graphs.find(key); it != graphs.end()) return it->second;
        if (full_ || free_bytes() < kMinFree) return nullptr;
        cudaGraph_t cg = capture_graph(s, body);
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
    static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(std::string("drafter graph: ") + cudaGetErrorString(e)); }
    bool full_ = false;
};
}  // namespace tqllm
