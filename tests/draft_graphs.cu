// A drafter graph that does not fit must not end the answer (a 16 GB card, Muse with a drafter: "DFlash2 drafter: out of memory").
#include "spec/draft_graphs.hpp"

#include <cstdio>
#include <map>

static int failures = 0;
static void check(bool ok, const char * what) {
    std::printf("%-78s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}
static int g_built = 0, g_fail_from = 1 << 30;
static size_t g_free = size_t(4) << 30;
static cudaError_t build(cudaGraphExec_t * x, cudaGraph_t g, unsigned long long f) {
    return ++g_built >= g_fail_from ? cudaErrorMemoryAllocation : cudaGraphInstantiate(x, g, f);
}

int main() {
    int * d = nullptr;
    if (cudaMalloc(&d, 1024) != cudaSuccess) { std::printf("no CUDA device\n"); return 1; }
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    std::map<int, cudaGraphExec_t> graphs;
    tqllm::DraftGraphs room;
    room.free_bytes = [] { return g_free; };
    room.instantiate = build;
    // every step writes its own byte value, so a step that did not run shows
    auto step = [&](int key) {
        cudaMemsetAsync(d, 0, 1024, s);
        try { room.run(graphs, key, s, [&] { cudaMemsetAsync(d, key, 1024, s); }); }
        catch (const std::exception & e) { std::printf("threw: %s\n", e.what()); return false; }
        unsigned char h[1024];
        return cudaMemcpyAsync(h, d, 1024, cudaMemcpyDeviceToHost, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess &&
               h[0] == key && h[1023] == key;
    };
    check(step(1) && graphs.size() == 1 && g_built == 1, "a new shape is recorded and runs");
    check(step(1) && g_built == 1, "a known shape is not recorded again");
    g_fail_from = 2;
    check(step(2) && graphs.size() == 1 && room.full(), "a graph that does not fit: the step still runs, unrecorded");
    check(step(3) && g_built == 2, "after that no further shape is recorded");
    check(step(1), "the recorded shape still replays");
    g_fail_from = 1 << 30;
    for (auto & kv : graphs) cudaGraphExecDestroy(kv.second);
    graphs.clear();
    room.dropped();
    check(step(3) && graphs.size() == 1, "recording goes on once the graphs were dropped");
    g_free = size_t(200) << 20;
    const int before = g_built;
    check(step(4) && g_built == before && !room.full(), "with less than 256 MiB free nothing is recorded, the step runs");
    g_free = size_t(4) << 30;
    check(step(4) && g_built == before + 1, "with room again the shape is recorded");
    // out of memory while the step is being recorded, not when the graph is made
    int calls = 0;
    const bool ran = [&] {
        try {
            room.run(graphs, 5, s, [&] {
                if (!calls++) throw tqllm::GraphCaptureError(cudaErrorMemoryAllocation, "record");
                cudaMemsetAsync(d, 5, 1024, s);
            });
        } catch (const std::exception & e) { std::printf("threw: %s\n", e.what()); return false; }
        return cudaStreamSynchronize(s) == cudaSuccess;
    }();
    check(ran && calls == 2 && room.full(), "no room while recording: the step runs directly");
    for (auto & kv : graphs) cudaGraphExecDestroy(kv.second);
    cudaFree(d);
    return failures != 0;
}
