#include "graph_capture.hpp"
#include <iostream>
#include <cstdint>
#include <stdexcept>

int main() {
    int failures = 0, destroyed = 0;
    auto check = [&](bool ok, const char * name) { if (!ok) { std::cerr << "FAIL: " << name << "\n"; ++failures; } };
    auto graph = reinterpret_cast<cudaGraph_t>(uintptr_t(1));
    auto expected = reinterpret_cast<cudaGraphExec_t>(uintptr_t(2));
    auto destroy = [&](cudaGraph_t g) { check(g == graph, "destroy correct graph"); ++destroyed; return cudaSuccess; };
    auto fail = [](cudaGraphExec_t *, cudaGraph_t) { return cudaErrorMemoryAllocation; };
    bool threw = false, is_oom = false;
    try { tqllm::instantiate_graph(graph, fail, destroy); } catch (const tqllm::GraphCaptureError & e) { threw = true; is_oom = e.is_oom(); }
    check(threw && is_oom && destroyed == 1, "failed instantiate releases captured graph and tags OOM");
    auto raise = [](cudaGraphExec_t *, cudaGraph_t) -> cudaError_t { throw std::runtime_error("injected failure"); };
    try { tqllm::instantiate_graph(graph, raise, destroy); } catch (const std::runtime_error &) {}
    check(destroyed == 2, "exception releases captured graph");
    auto null_ok = [](cudaGraphExec_t * out, cudaGraph_t) { *out = nullptr; return cudaSuccess; };
    bool threw_null = false, null_oom = true;
    try { tqllm::instantiate_graph(graph, null_ok, destroy); } catch (const tqllm::GraphCaptureError & e) { threw_null = true; null_oom = e.is_oom(); }
    check(threw_null && !null_oom && destroyed == 3, "null executable with cudaSuccess throws non-OOM and releases graph");
    auto success = [&](cudaGraphExec_t * out, cudaGraph_t g) { check(g == graph, "instantiate correct graph"); *out = expected; return cudaSuccess; };
    const auto exec = tqllm::instantiate_graph(graph, success, destroy);
    check(exec == expected && destroyed == 4, "next instantiate succeeds and releases graph once");
    if (failures) return 1;
    std::cout << "graph_ownership: 4 paths passed (host-only fault injection)\n";
}
