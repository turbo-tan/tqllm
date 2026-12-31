#pragma once
// Host-side hooks for scratch buffers captured into a CUDA/HIP graph: the pool owning those buffers can associate
// them with the resulting executable and release them when that executable is destroyed. No-ops when unused.
#include <cuda_runtime.h>

#include <atomic>

namespace tqllm {

enum class GraphExecEvent { Created, Updated, BeforeDestroy, AfterDestroy };
using GraphExecHook = void (*)(cudaGraphExec_t, GraphExecEvent);

inline std::atomic<GraphExecHook> & graph_exec_hook() {
    static std::atomic<GraphExecHook> hook{nullptr};
    return hook;
}

inline void register_graph_exec_hook(GraphExecHook hook) noexcept {
    graph_exec_hook().store(hook, std::memory_order_release);
}

inline void notify_graph_exec(cudaGraphExec_t exec, GraphExecEvent event) noexcept {
    if (const auto hook = graph_exec_hook().load(std::memory_order_acquire); hook && exec) hook(exec, event);
}

inline cudaError_t graph_exec_instantiate(cudaGraphExec_t * out, cudaGraph_t graph,
                                          unsigned long long flags = 0) {
    const cudaError_t e = cudaGraphInstantiate(out, graph, flags);
    if (e == cudaSuccess && out && *out) notify_graph_exec(*out, GraphExecEvent::Created);
    return e;
}

inline cudaError_t graph_exec_update(cudaGraphExec_t exec, cudaGraph_t graph,
                                     cudaGraphExecUpdateResultInfo * result_info) {
    const cudaError_t e = cudaGraphExecUpdate(exec, graph, result_info);
    if (e == cudaSuccess && (!result_info || result_info->result == cudaGraphExecUpdateSuccess))
        notify_graph_exec(exec, GraphExecEvent::Updated);
    return e;
}

inline cudaError_t graph_exec_destroy(cudaGraphExec_t exec) {
    if (exec) notify_graph_exec(exec, GraphExecEvent::BeforeDestroy);
    const cudaError_t e = cudaGraphExecDestroy(exec);
    if (exec) notify_graph_exec(exec, GraphExecEvent::AfterDestroy);
    return e;
}

}  // namespace tqllm
