#pragma once
#include <cuda_runtime.h>
#include "graph_lifetime_hooks.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tqllm {
struct GraphCaptureError : std::runtime_error {
    cudaError_t code = cudaSuccess;
    GraphCaptureError(cudaError_t c, const std::string & msg) : std::runtime_error(msg), code(c) {}
    bool is_oom() const noexcept { return code == cudaErrorMemoryAllocation; }
};

struct GraphExecFree {
    void operator()(cudaGraphExec_t e) const noexcept {
        if (e) (void) tqllm::graph_exec_destroy(e);
    }
};
using GraphExec = std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, GraphExecFree>;

// Auxiliary stream forked from a capture origin; `device >= 0` selects the CUDA device before querying/ending capture.
struct GraphAuxStream {
    cudaStream_t stream = nullptr;
    int device = -1;
};

// Ends an active or invalidated capture on `s` (including stream 0 / per-thread default stream) and discards the
// orphan graph so the stream stays usable. Restores the active CUDA device when `dev >= 0`.
inline void abort_stream_capture(cudaStream_t s, int dev = -1) noexcept {
    int prev_dev = -1;
    bool switched = false;
    if (dev >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) return;
        switched = true;
    }
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t q = cudaStreamIsCapturing(s, &st);
    if ((q == cudaSuccess && st != cudaStreamCaptureStatusNone) || q == cudaErrorStreamCaptureInvalidated) {
        cudaGraph_t orphan = nullptr;
        (void) cudaStreamEndCapture(s, &orphan);
        if (orphan) (void) cudaGraphDestroy(orphan);
    }
    if (switched) (void) cudaSetDevice(prev_dev);
}

// Takes ownership of the captured graph, including when instantiation fails.
template <class Create, class Destroy>
cudaGraphExec_t instantiate_graph(cudaGraph_t g, Create create, Destroy destroy) {
    struct Owner {
        cudaGraph_t graph;
        Destroy & destroy;
        ~Owner() { destroy(graph); }
    } owner{g, destroy};
    cudaGraphExec_t exec = nullptr;
    if (const cudaError_t e = create(&exec, g); e != cudaSuccess)
        throw GraphCaptureError(e, std::string("graph instantiate: ") + cudaGetErrorString(e));
    if (!exec) throw GraphCaptureError(cudaErrorUnknown, "graph instantiate: null executable");
    return exec;
}
inline cudaGraphExec_t instantiate_graph(cudaGraph_t g) {
    return instantiate_graph(g, [](cudaGraphExec_t * out, cudaGraph_t graph) {
        return tqllm::graph_exec_instantiate(out, graph, 0);
    }, [](cudaGraph_t graph) { return cudaGraphDestroy(graph); });
}

namespace detail {
// Joins an actively capturing auxiliary stream back into `origin` so cudaStreamEndCapture(origin) cleanly resets every
// forked stream before discarding the orphan graph (required by runtimes that reject unjoined child streams on end).
inline void join_capturing_aux(cudaStream_t origin, int origin_dev, const GraphAuxStream & a) noexcept {
    if (a.stream == origin && (a.device < 0 || origin_dev < 0 || a.device == origin_dev)) return;
    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    int cur_dev = have_prev ? prev_dev : -1;
    const int ev_dev = (a.device >= 0) ? a.device : cur_dev;
    const int tgt_dev = (origin_dev >= 0) ? origin_dev : cur_dev;
    auto set_dev = [&](int d) noexcept {
        if (d < 0 || d == cur_dev) return true;
        if (cudaSetDevice(d) != cudaSuccess) return false;
        cur_dev = d;
        return true;
    };
    struct DevGuard {
        int prev;
        int & cur;
        ~DevGuard() noexcept {
            if (prev >= 0 && cur != prev) (void) cudaSetDevice(prev);
        }
    } dev_guard{have_prev ? prev_dev : -1, cur_dev};

    if (!set_dev(ev_dev)) return;
    cudaStreamCaptureStatus st_a = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(a.stream, &st_a) != cudaSuccess || st_a != cudaStreamCaptureStatusActive) return;
    cudaEvent_t join_ev = nullptr;
    if (cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming) != cudaSuccess) return;
    if (cudaEventRecord(join_ev, a.stream) == cudaSuccess && set_dev(tgt_dev))
        (void) cudaStreamWaitEvent(origin, join_ev, 0);
    (void) set_dev(ev_dev);
    (void) cudaEventDestroy(join_ev);
}
}  // namespace detail

// Records fn() into a CUDA graph on stream s. If fn throws or leaves an unchecked launch error, capture is ended on s
// and every forked aux[i] and its orphan graph discarded before propagating: a stream left capturing fails every
// later call ("operation not permitted when stream is capturing"), turning one failed request into a dead server.
// Also rejects empty (0-node) graphs so a silent no-op capture never becomes a live cached executable.
template <class F>
cudaGraph_t capture_graph(cudaStream_t s, F && fn, const GraphAuxStream * aux = nullptr, size_t n_aux = 0) {
    int orig_dev = -1;
    const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
    const int s_dev = have_orig ? orig_dev : -1;
    auto abort_all = [&]() noexcept {
        if (aux && n_aux > 0) {
            if (s_dev >= 0) (void) cudaSetDevice(s_dev);
            cudaStreamCaptureStatus st_s = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &st_s) == cudaSuccess && st_s == cudaStreamCaptureStatusActive) {
                for (size_t i = 0; i < n_aux; ++i) detail::join_capturing_aux(s, s_dev, aux[i]);
            }
        }
        abort_stream_capture(s, s_dev);
        if (aux) {
            for (size_t i = 0; i < n_aux; ++i) abort_stream_capture(aux[i].stream, aux[i].device);
        }
        if (have_orig) (void) cudaSetDevice(orig_dev);
        (void) cudaGetLastError();
    };
    if (const cudaError_t pre_err = cudaGetLastError(); pre_err != cudaSuccess) {
        throw GraphCaptureError(pre_err, std::string("graph capture (pre-existing error): ") +
                                             cudaGetErrorString(pre_err));
    }
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal); e != cudaSuccess) {
        (void) cudaGetLastError();
        throw GraphCaptureError(e, std::string("graph capture: ") + cudaGetErrorString(e));
    }
    try {
        fn();
    } catch (...) {
        abort_all();
        throw;
    }
    if (have_orig) (void) cudaSetDevice(orig_dev);
    if (const cudaError_t launch_err = cudaGetLastError(); launch_err != cudaSuccess) {
        abort_all();
        throw GraphCaptureError(launch_err, std::string("graph capture body: ") + cudaGetErrorString(launch_err));
    }
    cudaGraph_t g = nullptr;
    if (const cudaError_t e = cudaStreamEndCapture(s, &g); e != cudaSuccess || !g) {
        if (g) (void) cudaGraphDestroy(g);
        abort_all();
        throw GraphCaptureError(e != cudaSuccess ? e : cudaErrorUnknown,
                                std::string("graph capture: ") +
                                    (e != cudaSuccess ? cudaGetErrorString(e) : "null graph"));
    }
    size_t num_nodes = 0;
    if (const cudaError_t e = cudaGraphGetNodes(g, nullptr, &num_nodes); e != cudaSuccess || num_nodes == 0) {
        (void) cudaGraphDestroy(g);
        (void) cudaGetLastError();
        throw GraphCaptureError(e != cudaSuccess ? e : cudaErrorInvalidValue,
                                e != cudaSuccess ? (std::string("graph capture nodes: ") + cudaGetErrorString(e))
                                                 : std::string("graph capture: empty graph (0 nodes)"));
    }
    return g;
}

// Records an event on `s`, automatically using cudaEventRecordExternal when `s` is actively capturing a CUDA graph
// so host-side synchronization (e.g. cudaEventSynchronize on router / CPU-lane D2H handoffs) observes the event on
// every replay. Do NOT use for intra-graph fork/join events (e.g. mhc_ready / mhc_done), which must remain regular
// graph-internal dependencies via cudaEventRecord().
inline cudaError_t record_stream_event(cudaEvent_t ev, cudaStream_t s) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t q = cudaStreamIsCapturing(s, &st);
    if (q != cudaSuccess) return q;
    return (st == cudaStreamCaptureStatusActive)
        ? cudaEventRecordWithFlags(ev, s, cudaEventRecordExternal)
        : cudaEventRecord(ev, s);
}
}  // namespace tqllm
