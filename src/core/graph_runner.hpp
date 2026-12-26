#pragma once
// Shared CUDA graph capture / cache / fallback lifecycle built on graph_capture.hpp and graph_plan.hpp.
// Supports FullStep (single- and multi-segment) and PerLayer strategies with multi-stream capture abort,
// safe stream draining before destruction/fallback, OOM retry, and epoch invalidation.

#include "device_free_cuda.hpp"
#include "graph_capture.hpp"
#include "graph_plan.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

struct GraphRunnerHooks {
    std::vector<GraphAuxStream> aux_streams;
    std::function<bool()> drain_streams;      // returns false on sticky CUDA fault; default syncs main + aux
    std::function<void()> on_fatal_drain;     // invoked before rethrowing on fatal drain or pre-existing CUDA fault
    std::function<void()> on_disable;         // invoked when disable_on_failure trips (e.g. clear all layer slots)
    std::function<size_t()> free_vram_bytes;  // optional VRAM probe when policy.min_free_bytes > 0
    const char * tag = "graph";
    bool drain_before_capture = true;
    bool log_fallback = true;
};

namespace graph_runner_detail {

inline const char * tag_or_default(const GraphRunnerHooks & hooks) noexcept {
    return hooks.tag ? hooks.tag : "graph";
}

inline bool default_drain_streams(cudaStream_t main, const std::vector<GraphAuxStream> & aux) noexcept {
    // Sync `main` unconditionally: stream 0 is the per-thread default stream under CUDA_API_PER_THREAD_DEFAULT_STREAM.
    bool ok = (cudaStreamSynchronize(main) == cudaSuccess);
    int prev_dev = -1;
    bool have_prev = false;
    bool switched = false;
    for (const GraphAuxStream & a : aux) {
        if (a.device >= 0) {
            if (!have_prev) have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            if (cudaSetDevice(a.device) != cudaSuccess) {
                ok = false;
                continue;
            }
            switched = true;
        }
        if (cudaStreamSynchronize(a.stream) != cudaSuccess) ok = false;
    }
    if (switched && have_prev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    return ok;
}

inline bool drain_quiet(cudaStream_t stream, const GraphRunnerHooks & hooks) noexcept {
    const bool ok = hooks.drain_streams ? hooks.drain_streams()
                                        : default_drain_streams(stream, hooks.aux_streams);
    if (!ok && hooks.on_fatal_drain) {
        try {
            hooks.on_fatal_drain();
        } catch (...) {
        }
    }
    return ok;
}

inline void drain_or_throw(cudaStream_t stream, const GraphRunnerHooks & hooks, const char * where) {
    const bool ok = hooks.drain_streams ? hooks.drain_streams()
                                        : default_drain_streams(stream, hooks.aux_streams);
    if (!ok) {
        if (hooks.on_fatal_drain) hooks.on_fatal_drain();
        throw std::runtime_error(std::string(tag_or_default(hooks)) + ": CUDA stream drain failed " + where);
    }
}

// Surfaces pre-existing unchecked synchronous launch errors outside capture fallback so they are never swallowed.
inline void check_preexisting_cuda_error(const GraphRunnerHooks & hooks, const char * where) {
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        if (hooks.on_fatal_drain) hooks.on_fatal_drain();
        throw std::runtime_error(std::string(tag_or_default(hooks)) + ": pre-existing CUDA error " + where + ": " +
                                 cudaGetErrorString(err));
    }
}

inline size_t query_free_vram(const GraphRunnerHooks & hooks) {
    if (hooks.free_vram_bytes) return hooks.free_vram_bytes();
    size_t total_b = 0;
    const size_t free_b = driver_free_bytes(&total_b);
    if (!total_b) {
        if (hooks.on_fatal_drain) hooks.on_fatal_drain();
        throw std::runtime_error(std::string(tag_or_default(hooks)) + ": the device's free memory cannot be read");
    }
    return free_b;
}

template <class Fn>
GraphExec capture_exec(cudaStream_t stream, const GraphRunnerHooks & hooks, Fn && fn) {
    const GraphAuxStream * aux = hooks.aux_streams.empty() ? nullptr : hooks.aux_streams.data();
    cudaGraph_t raw = capture_graph(stream, std::forward<Fn>(fn), aux, hooks.aux_streams.size());
    return GraphExec(instantiate_graph(raw));
}

inline void log_capture_fallback(const GraphRunnerHooks & hooks, bool disable_all, const char * err_msg) noexcept {
    if (!hooks.log_fallback) return;
    std::fprintf(stderr, "%s: %s after capture error: %s\n", tag_or_default(hooks),
                 disable_all ? "CUDA graph disabled" : "CUDA graph fallback for key", err_msg);
}

inline void launch_exec_checked(cudaGraphExec_t exec, cudaStream_t stream, const char * tag) {
    if (const cudaError_t e = cudaGraphLaunch(exec, stream); e != cudaSuccess) {
        throw std::runtime_error(std::string(tag ? tag : "graph") + ": cudaGraphLaunch: " +
                                 cudaGetErrorString(e));
    }
}

}  // namespace graph_runner_detail

// FullStep strategy: owns an LRU-bounded cache of single- or multi-segment GraphExec slots keyed by Key & Epoch.
template <class Key, class Epoch = uint64_t>
class FullStepGraphRunner {
  public:
    FullStepGraphRunner() = default;
    explicit FullStepGraphRunner(GraphCachePolicy policy, GraphRunnerHooks hooks = {})
        : plan_(policy), hooks_(std::move(hooks)) {}

    FullStepGraphRunner(const FullStepGraphRunner &) = delete;
    FullStepGraphRunner & operator=(const FullStepGraphRunner &) = delete;
    FullStepGraphRunner(FullStepGraphRunner && o) noexcept
        : plan_(std::move(o.plan_)), hooks_(std::move(o.hooks_)), execs_(std::move(o.execs_)) {
        o.plan_.invalidate();
        o.execs_.clear();
    }
    FullStepGraphRunner & operator=(FullStepGraphRunner && o) noexcept {
        if (this != &o) {
            plan_ = std::move(o.plan_);
            hooks_ = std::move(o.hooks_);
            execs_ = std::move(o.execs_);
            o.plan_.invalidate();
            o.execs_.clear();
        }
        return *this;
    }

    void configure(GraphCachePolicy policy, GraphRunnerHooks hooks = {}) {
        plan_.set_policy(policy);
        hooks_ = std::move(hooks);
    }

    // Updates max_slots dynamically (e.g. VRAM-dependent cap) and drains + evicts LRU excess immediately.
    void set_max_slots(cudaStream_t stream, size_t max_slots) {
        const bool need_trim = max_slots > 0 && plan_.live_count() > max_slots;
        if (need_trim) graph_runner_detail::drain_or_throw(stream, hooks_, "before graph cache trim");
        GraphCachePolicy p = plan_.policy();
        p.max_slots = max_slots;
        plan_.set_policy(p);
        if (!need_trim) return;
        while (plan_.live_count() > max_slots) {
            const int victim = plan_.evict_lru_one();
            if (victim < 0) break;
            if (size_t(victim) < execs_.size()) execs_[size_t(victim)].reset();
        }
    }

    const GraphCachePlan<Key, Epoch> & plan() const noexcept { return plan_; }
    const GraphStats & stats() const noexcept { return plan_.stats(); }
    bool disabled() const noexcept { return plan_.disabled(); }

    // Callers must drain active stream work before disabling when executables are live.
    void set_disabled(bool v) noexcept {
        if (v) execs_.clear();
        plan_.set_disabled(v);
    }

    void clear(bool reenable = false) noexcept {
        execs_.clear();
        plan_.invalidate(reenable);
    }

    // Replay-only fast path: launches an already-cached graph matching (key, epoch) via `launch_fn(go)` without
    // capturing or invalidating. Returns false on miss, epoch mismatch, or when disabled.
    template <class LaunchFn>
    bool try_replay(cudaStream_t stream, const Key & key, const Epoch & epoch, LaunchFn && launch_fn,
                    uint32_t expected_segs = 1u) {
        const int slot = plan_.find_live_slot(key, epoch);
        if (slot < 0) return false;
        const auto & ex = checked_replay_exec(slot, expected_segs);
        plan_.record_replay(slot);
        launch_fn([&] { ex.launch(stream, graph_runner_detail::tag_or_default(hooks_)); });
        return true;
    }

    template <class CaptureFn, class EagerFn>
    bool run(cudaStream_t stream, const Key & key, const Epoch & epoch,
             CaptureFn && capture_fn, EagerFn && eager_fn, bool allow_capture = true) {
        return run_segments(
            stream, key, epoch, 1u,
            [&](uint32_t) { capture_fn(); },
            std::forward<EagerFn>(eager_fn), allow_capture);
    }

    template <class CaptureSegFn, class EagerFn>
    bool run_segments(cudaStream_t stream, const Key & key, const Epoch & epoch, uint32_t n_segs,
                      CaptureSegFn && capture_seg_fn, EagerFn && eager_fn, bool allow_capture = true) {
        return run_custom(
            stream, key, epoch, n_segs,
            [] {},
            std::forward<CaptureSegFn>(capture_seg_fn),
            [&](auto && go, bool) { go(); },
            std::forward<EagerFn>(eager_fn), allow_capture);
    }

    // Extended lifecycle for callers that allocate persistent capture buffers outside stream capture
    // (`prepare_capture_fn`) or wrap graph launch with input staging / split send-recv (`launch_fn(go, was_captured)`).
    template <class PrepareCaptureFn, class CaptureSegFn, class LaunchFn, class EagerFn>
    bool run_custom(cudaStream_t stream, const Key & key, const Epoch & epoch, uint32_t n_segs,
                    PrepareCaptureFn && prepare_capture_fn, CaptureSegFn && capture_seg_fn,
                    LaunchFn && launch_fn, EagerFn && eager_fn, bool allow_capture = true) {
        bool drained = false;
        // Drain and release old-epoch executables before advancing the plan or querying free VRAM.
        if (plan_.would_invalidate(epoch) && has_any_exec()) {
            graph_runner_detail::drain_or_throw(stream, hooks_, "before graph invalidation");
            drained = true;
            execs_.clear();
        }

        const GraphDecision d = plan_.pick_with_vram(
            key, epoch, allow_capture && n_segs != 0u, [&] { return graph_runner_detail::query_free_vram(hooks_); });
        if (d.invalidated) {
            execs_.clear();
        } else if (d.evicted && d.slot >= 0 && size_t(d.slot) < execs_.size() && execs_[size_t(d.slot)].first) {
            graph_runner_detail::drain_or_throw(stream, hooks_, "before graph eviction");
            drained = true;
            execs_[size_t(d.slot)].reset();
        }

        switch (d.action) {
            case GraphAction::Replay: {
                const auto & ex = checked_replay_exec(d.slot, n_segs);
                launch_fn([&] { ex.launch(stream, graph_runner_detail::tag_or_default(hooks_)); }, false);
                return true;
            }
            case GraphAction::Warmup:
                eager_fn();
                plan_.record_warmup(key);
                return false;
            case GraphAction::Eager:
                eager_fn();
                return false;
            case GraphAction::Capture:
                break;
        }

        int slot = d.slot;
        if (size_t(slot) < execs_.size() && execs_[size_t(slot)].first) {
            if (!drained) {
                graph_runner_detail::drain_or_throw(stream, hooks_, "before graph replacement");
                drained = true;
            }
            execs_[size_t(slot)].reset();
        }
        if (hooks_.drain_before_capture && !drained) {
            graph_runner_detail::drain_or_throw(stream, hooks_, "before CUDA graph capture");
            drained = true;
        }
        graph_runner_detail::check_preexisting_cuda_error(hooks_, "before CUDA graph capture");

        SlotExecs built;
        auto handle_capture_error = [&](const std::exception & e, int attempt) -> bool {
            built.reset();
            const auto * gce = dynamic_cast<const GraphCaptureError *>(&e);
            const bool is_oom = gce && gce->is_oom();
            (void) cudaGetLastError();
            if (attempt == 0 && is_oom && plan_.should_retry_oom()) {
                graph_runner_detail::drain_or_throw(stream, hooks_, "before OOM graph cache clear");
                execs_.clear();
                slot = plan_.clear_for_oom_retry();
                return true;
            }
            graph_runner_detail::log_capture_fallback(hooks_, plan_.policy().disable_on_failure, e.what());
            plan_.record_failure(key);
            graph_runner_detail::drain_or_throw(stream, hooks_, "during CUDA graph fallback");
            if (plan_.policy().disable_on_failure) {
                execs_.clear();
                if (hooks_.on_disable) hooks_.on_disable();
            }
            eager_fn();
            return false;
        };
        // prepare_capture_fn must order any async GPU work with `stream`; explicit throws (e.g. OOM) fall back
        // cleanly, while unchecked synchronous CUDA errors left on return propagate outside the fallback boundary.
        for (int attempt = 0; ; ++attempt) {
            built.reset();
            try {
                prepare_capture_fn();
            } catch (const std::exception & e) {
                if (handle_capture_error(e, attempt)) continue;
                return false;
            }
            graph_runner_detail::check_preexisting_cuda_error(hooks_, "after prepare_capture");
            try {
                for (uint32_t seg = 0; seg < n_segs; ++seg) {
                    GraphExec ge = graph_runner_detail::capture_exec(stream, hooks_, [&] { capture_seg_fn(seg); });
                    if (seg == 0u) built.first = std::move(ge);
                    else built.rest.push_back(std::move(ge));
                }
                break;
            } catch (const std::exception & e) {
                if (handle_capture_error(e, attempt)) continue;
                return false;
            }
        }

        if (size_t(slot) >= execs_.size()) execs_.resize(size_t(slot) + 1u);
        execs_[size_t(slot)] = std::move(built);
        plan_.commit_capture(slot, key);
        launch_fn([&] { execs_[size_t(slot)].launch(stream, graph_runner_detail::tag_or_default(hooks_)); }, true);
        return true;
    }

  private:
    struct SlotExecs {
        GraphExec first;
        std::vector<GraphExec> rest;  // empty for 1-segment graphs (0 heap allocations on hot path)
        uint32_t segment_count() const noexcept { return first ? uint32_t(1u + rest.size()) : 0u; }
        void reset() noexcept {
            first.reset();
            rest.clear();
        }
        void launch(cudaStream_t s, const char * tag) const {
            graph_runner_detail::launch_exec_checked(first.get(), s, tag);
            for (const auto & e : rest) graph_runner_detail::launch_exec_checked(e.get(), s, tag);
        }
    };

    const SlotExecs & checked_replay_exec(int slot, uint32_t expected_segs) const {
        const auto & ex = execs_[size_t(slot)];
        if (ex.segment_count() != expected_segs) {
            throw std::logic_error(std::string(graph_runner_detail::tag_or_default(hooks_)) +
                                   ": cached segment count mismatch on replay");
        }
        return ex;
    }

    bool has_any_exec() const noexcept {
        for (const auto & e : execs_)
            if (e.first) return true;
        return false;
    }

    GraphCachePlan<Key, Epoch> plan_;
    GraphRunnerHooks hooks_;
    std::vector<SlotExecs> execs_;
};

class PerLayerGraphRunner;

// Owns one captured CUDA sub-graph and its SingleSlotPlan state (used by PerLayerGraphRunner).
template <class Key = uint64_t, class Epoch = uint64_t>
class GraphSlot {
  public:
    using key_type = Key;
    using epoch_type = Epoch;

    GraphSlot() = default;
    GraphSlot(const GraphSlot &) = delete;
    GraphSlot & operator=(const GraphSlot &) = delete;
    GraphSlot(GraphSlot && o) noexcept : exec_(std::move(o.exec_)), plan_(std::move(o.plan_)) {
        o.plan_.invalidate();
    }
    GraphSlot & operator=(GraphSlot && o) noexcept {
        if (this != &o) {
            exec_ = std::move(o.exec_);
            plan_ = std::move(o.plan_);
            o.plan_.invalidate();
        }
        return *this;
    }

    bool live() const noexcept { return plan_.live() && exec_ != nullptr; }
    explicit operator bool() const noexcept { return live(); }
    const Key & key() const noexcept { return plan_.key(); }
    const Epoch & epoch() const noexcept { return plan_.epoch(); }

    void clear() noexcept {
        exec_.reset();
        plan_.invalidate();
    }

  private:
    friend class PerLayerGraphRunner;
    GraphExec exec_;
    SingleSlotPlan<Key, Epoch> plan_;
};

// PerLayer strategy: runs static sub-graphs (GraphSlot) around dynamic MoE / CPU-lane dispatch.
class PerLayerGraphRunner {
  public:
    PerLayerGraphRunner() = default;
    explicit PerLayerGraphRunner(GraphCachePolicy policy, GraphRunnerHooks hooks = {})
        : policy_(policy), hooks_(std::move(hooks)) {}

    void configure(GraphCachePolicy policy, GraphRunnerHooks hooks = {}) {
        policy_ = policy;
        hooks_ = std::move(hooks);
    }

    bool disabled() const noexcept { return disabled_; }
    void set_disabled(bool v) noexcept { disabled_ = v; }

    // Drains active work via hooks_ iff at least one visited slot is live (or `force_drain` is true), then clears
    // every visited slot and returns the number of live slots cleared. Set `rethrow_on_fatal = false` for noexcept
    // teardown / stale callbacks (still invokes on_fatal_drain on drain failure).
    template <class VisitSlots>
    size_t invalidate_slots(cudaStream_t stream, VisitSlots && visit,
                            const char * where = "before per-layer graph invalidation",
                            bool force_drain = false, bool rethrow_on_fatal = true) {
        size_t live = 0;
        visit([&](const auto & sl) noexcept { live += size_t(sl.live()); });
        if (live > 0u || force_drain) {
            if (rethrow_on_fatal) {
                graph_runner_detail::drain_or_throw(stream, hooks_, where);
            } else {
                (void) graph_runner_detail::drain_quiet(stream, hooks_);
            }
        }
        visit([&](auto & sl) noexcept { sl.clear(); });
        return live;
    }

    template <class Key, class Epoch, class CaptureFn, class EagerFn>
    bool run(cudaStream_t stream, GraphSlot<Key, Epoch> & slot,
             const typename GraphSlot<Key, Epoch>::key_type & key,
             const typename GraphSlot<Key, Epoch>::epoch_type & epoch,
             CaptureFn && capture_fn, EagerFn && eager_fn, bool allow_capture = true) {
        const bool effective_allow = !disabled_ && allow_capture;
        bool drained = false;
        // Drain and release stale executable before advancing the plan or querying free VRAM.
        if (slot.exec_ && (slot.plan_.would_invalidate(epoch) || (effective_allow && !(slot.plan_.key() == key)))) {
            graph_runner_detail::drain_or_throw(stream, hooks_, "before per-layer graph replacement");
            drained = true;
            slot.exec_.reset();
        }

        const GraphDecision d = slot.plan_.pick_with_vram(
            key, epoch, policy_, effective_allow, [&] { return graph_runner_detail::query_free_vram(hooks_); });
        if ((d.invalidated || d.evicted) && slot.exec_) {
            if (!drained) {
                graph_runner_detail::drain_or_throw(stream, hooks_, "before per-layer graph replacement");
                drained = true;
            }
            slot.exec_.reset();
        }

        const char * tag = graph_runner_detail::tag_or_default(hooks_);
        switch (d.action) {
            case GraphAction::Replay:
                graph_runner_detail::launch_exec_checked(slot.exec_.get(), stream, tag);
                return true;
            case GraphAction::Warmup:
                eager_fn();
                slot.plan_.record_warmup();
                return false;
            case GraphAction::Eager:
                eager_fn();
                return false;
            case GraphAction::Capture:
                break;
        }

        if (slot.exec_) {
            if (!drained) {
                graph_runner_detail::drain_or_throw(stream, hooks_, "before per-layer graph replacement");
                drained = true;
            }
            slot.exec_.reset();
        }
        if (hooks_.drain_before_capture && !drained) {
            graph_runner_detail::drain_or_throw(stream, hooks_, "before CUDA graph capture");
            drained = true;
        }
        graph_runner_detail::check_preexisting_cuda_error(hooks_, "before CUDA graph capture");

        GraphExec built;
        try {
            built = graph_runner_detail::capture_exec(stream, hooks_, capture_fn);
        } catch (const std::exception & e) {
            built.reset();
            (void) cudaGetLastError();
            graph_runner_detail::log_capture_fallback(hooks_, policy_.disable_on_failure, e.what());
            slot.plan_.record_failure();
            if (policy_.disable_on_failure) disabled_ = true;
            graph_runner_detail::drain_or_throw(stream, hooks_, "during CUDA graph fallback");
            if (policy_.disable_on_failure && hooks_.on_disable) hooks_.on_disable();
            eager_fn();
            return false;
        }

        slot.exec_ = std::move(built);
        slot.plan_.commit_capture(key);
        graph_runner_detail::launch_exec_checked(slot.exec_.get(), stream, tag);
        return true;
    }

  private:
    GraphCachePolicy policy_{};
    GraphRunnerHooks hooks_{};
    bool disabled_ = false;
};

}  // namespace tqllm
