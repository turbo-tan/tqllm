// Flash-Next decode graphs (fn_graphs.hpp) under request churn: many owners (DecodeModels) each warm up, capture and
// launch a step graph, then end. Released owners leave no execs, no warm-up entries and no device memory behind; a new
// owner's first calls run plain and its captures update a released owner's execs of the same shape; an owner that is never released keeps its execs (what every finished request did when
// graphs were keyed by the model's address: G2). The launched graphs ran (a counter).
#include "fn_graphs.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>

using tqllm::flashnext::DecodeGraphs;
using tqllm::flashnext::next_graph_owner;
static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static int failures = 0;
static void expect(bool ok, const std::string & what) { std::printf("%s: %s\n", what.c_str(), ok ? "ok" : "FAIL"); failures += !ok; }
__global__ void bump(int * c, int k) { atomicAdd(c, k); }

// one decode step of a layer for `owner` (rows n): plain unless the warm-up says capture, as layer_forward_step does
static bool step(DecodeGraphs & g, uint64_t owner, int layer, int n, int * counter) {
    const bool cap = g.capture(owner, layer, n, false);
    if (cap) check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < 4; ++k) bump<<<1, 1, 0, cudaStreamPerThread>>>(counter, 1);
    if (cap) { cudaGraph_t cg = nullptr; check(cudaStreamEndCapture(cudaStreamPerThread, &cg)); g.launch(owner, layer, n, cg, cudaStreamPerThread); }
    return cap;
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    int * counter = nullptr; check(cudaMalloc(&counter, sizeof(int))); check(cudaMemset(counter, 0, sizeof(int)));
    DecodeGraphs g;
    const int owners = 300, layers = 6, steps = 5;
    // Where the CPU and the GPU share one memory (GB10) other programs move the free figure by more than 8 MiB in a run. So: up to
    // three rounds, and one within the limit is enough. What a released owner leaves behind shows in every round.
    long long used = 0;
    long launched = 0;
    bool plain = true;
    for (int round = 0; round < 3 && plain; ++round) {
        size_t free0 = 0, free1 = 0, total = 0;
        for (int o = 0; o < owners; ++o) {
            const uint64_t owner = next_graph_owner();
            for (int s = 0; s < steps; ++s)
                for (int l = 0; l < layers; ++l) { const bool cap = step(g, owner, l, 1 + (o % 4), counter); if (s == 0 && cap) plain = false; ++launched; }
            if (!plain) { expect(false, "owner " + std::to_string(o) + ": first step runs plain"); break; }
            check(cudaStreamSynchronize(cudaStreamPerThread));
            g.release(owner);  // the request ended
            if (o == 9) check(cudaMemGetInfo(&free0, &total));  // after the CUDA graph runtime warmed up
        }
        check(cudaStreamSynchronize(cudaStreamPerThread));
        check(cudaMemGetInfo(&free1, &total));
        used = (long long)free0 - (long long)free1;
        if (used <= (8ll << 20)) break;
        std::printf("round %d: %lld KiB used, measured again\n", round + 1, used >> 10);
    }
    int ran = 0; check(cudaMemcpy(&ran, counter, sizeof(int), cudaMemcpyDeviceToHost));
    expect(ran == int(launched * 4), "every step ran its kernels, captured or plain (" + std::to_string(ran) + ")");
    expect(g.execs() == 0 && g.warm_entries() == 0, "released owners leave no execs and no warm-up entries");
    expect(used <= (8ll << 20), "device memory after " + std::to_string(owners) + " owners within 8 MiB of after 10 (" + std::to_string(used >> 10) + " KiB used)");
    // a new owner after a released one with the same shapes updates the released owner's execs: no instantiation
    // (each step is waited for: a shape takes one exec per launch in flight, so without it a GPU that falls behind during b
    // rightly needs one more than a left behind)
    {
        const uint64_t a = next_graph_owner(), b = next_graph_owner();
        const auto all_steps = [&](uint64_t owner) {
            for (int s = 0; s < steps; ++s) {
                for (int l = 0; l < layers; ++l) step(g, owner, l, 3, counter);
                check(cudaStreamSynchronize(cudaStreamPerThread));
            }
            g.release(owner);
        };
        all_steps(a);
        const size_t before = g.instantiated();
        all_steps(b);
        expect(g.instantiated() == before, "a new owner reuses a released owner's execs (" + std::to_string(g.instantiated() - before) + " instantiated)");
        expect(g.execs() == 0, "released owners leave no live execs");
    }
    // not released (the address-keyed tables of 56e34552 kept every finished request's execs)
    for (int o = 0; o < 20; ++o) { const uint64_t owner = next_graph_owner(); for (int s = 0; s < steps; ++s) for (int l = 0; l < layers; ++l) step(g, owner, l, 2, counter); }
    check(cudaStreamSynchronize(cudaStreamPerThread));
    expect(g.execs() >= size_t(20) * layers && g.execs() <= size_t(20) * layers * DecodeGraphs::kExecsPerShape,
           "owners never released keep their execs (" + std::to_string(g.execs()) + ", one or more per shape: one per launch in flight)");
    cudaFree(counter);
    std::puts(failures ? "decode_graphs FAIL" : "decode_graphs PASS");
    return failures ? 1 : 0;
}
