#pragma once
// Host-side hooks for scratch buffers captured into a CUDA/HIP graph: the pool owning those buffers can associate
// them with the resulting executable and release them when that executable is destroyed. No-ops when unused.
#include <cuda_runtime.h>

#include <atomic>

namespace tqllm {

using GraphExecLifetimeHook = void (*)(cudaGraphExec_t);
using GraphExecDestroyHook = void (*)(cudaGraphExec_t);

inline std::atomic<GraphExecLifetimeHook> & graph_exec_lifetime_hook() {
    static std::atomic<GraphExecLifetimeHook> hook{nullptr};
    return hook;
}
inline std::atomic<GraphExecDestroyHook> & graph_exec_destroy_hook() {
    static std::atomic<GraphExecDestroyHook> hook{nullptr};
    return hook;
}

inline void register_graph_exec_hooks(GraphExecLifetimeHook attached, GraphExecDestroyHook destroyed) noexcept {
    graph_exec_destroy_hook().store(destroyed, std::memory_order_release);
    graph_exec_lifetime_hook().store(attached, std::memory_order_release);
}

inline void notify_graph_exec_lifetime(cudaGraphExec_t exec) noexcept {
    if (const auto hook = graph_exec_lifetime_hook().load(std::memory_order_acquire); hook && exec) hook(exec);
}
inline void notify_graph_exec_destroy(cudaGraphExec_t exec) noexcept {
    if (const auto hook = graph_exec_destroy_hook().load(std::memory_order_acquire); hook && exec) hook(exec);
}

inline cudaError_t graph_exec_instantiate(cudaGraphExec_t * out, cudaGraph_t graph,
                                          unsigned long long flags = 0) {
    const cudaError_t e = cudaGraphInstantiate(out, graph, flags);
    if (e == cudaSuccess && out && *out) notify_graph_exec_lifetime(*out);
    return e;
}

inline cudaError_t graph_exec_update(cudaGraphExec_t exec, cudaGraph_t graph,
                                     cudaGraphExecUpdateResultInfo * result_info) {
    const cudaError_t e = cudaGraphExecUpdate(exec, graph, result_info);
    if (e == cudaSuccess && (!result_info || result_info->result == cudaGraphExecUpdateSuccess))
        notify_graph_exec_lifetime(exec);
    return e;
}

inline cudaError_t graph_exec_destroy(cudaGraphExec_t exec) {
    const cudaError_t e = cudaGraphExecDestroy(exec);
    if (exec) notify_graph_exec_destroy(exec);
    return e;
}

}  // namespace tqllm
