// GPU lifecycle tests for src/core/graph_capture.hpp and src/core/graph_runner.hpp (runs under ctest -L gpu).
// Covers multi-stream & stream-0 capture abort, empty/launch-error rejection, pre-existing launch error propagation,
// FullStep (1-segment, multi-segment atomic rollback, 0-segment epoch invalidation, replay mismatch), PerLayer (incl.
// moved-from GraphSlot), VRAM floor, OOM retry + double-OOM, fatal drain, and 2-GPU cross-device aux stream abort.
#include "graph_runner.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

int g_case_failures = 0;

void expect(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "    assertion failed: %s\n", msg);
        ++g_case_failures;
    }
}

struct InjectedBodyError : std::runtime_error {
    explicit InjectedBodyError(const char * msg) : std::runtime_error(msg) {}
};

__global__ void k_scale_add(const int * in, const int * bias, int * out, int scale, int n) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = in[i] * scale + *bias;
}

__global__ void k_add_inplace(int * out, int delta, int n) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] += delta;
}

bool stream_is_idle(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusActive;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone;
}

struct DeviceFixture {
    static constexpr int kN = 16;
    int * d_in = nullptr;
    int * d_bias = nullptr;
    int * d_out = nullptr;
    cudaStream_t main_s = nullptr;
    cudaStream_t aux_s = nullptr;
    cudaEvent_t fork_ev = nullptr;
    cudaEvent_t join_ev = nullptr;

    DeviceFixture() {
        auto init_ok = [&]() {
            if (cudaMalloc(&d_in, kN * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&d_bias, sizeof(int)) != cudaSuccess ||
                cudaMalloc(&d_out, kN * sizeof(int)) != cudaSuccess ||
                cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaStreamCreateWithFlags(&aux_s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming) != cudaSuccess) {
                return false;
            }
            std::vector<int> h_in(kN);
            for (int i = 0; i < kN; ++i) h_in[size_t(i)] = i + 1;
            return cudaMemcpyAsync(d_in, h_in.data(), kN * sizeof(int), cudaMemcpyHostToDevice, main_s) == cudaSuccess &&
                   cudaStreamSynchronize(main_s) == cudaSuccess;
        };
        if (!init_ok()) {
            cleanup();
            throw std::runtime_error("DeviceFixture CUDA init failed");
        }
    }

    ~DeviceFixture() { cleanup(); }

    void cleanup() noexcept {
        if (main_s) (void) cudaStreamSynchronize(main_s);
        if (aux_s) (void) cudaStreamSynchronize(aux_s);
        if (join_ev) { (void) cudaEventDestroy(join_ev); join_ev = nullptr; }
        if (fork_ev) { (void) cudaEventDestroy(fork_ev); fork_ev = nullptr; }
        if (aux_s) { (void) cudaStreamDestroy(aux_s); aux_s = nullptr; }
        if (main_s) { (void) cudaStreamDestroy(main_s); main_s = nullptr; }
        if (d_out) { (void) cudaFree(d_out); d_out = nullptr; }
        if (d_bias) { (void) cudaFree(d_bias); d_bias = nullptr; }
        if (d_in) { (void) cudaFree(d_in); d_in = nullptr; }
    }

    void set_bias(int b, cudaStream_t s = nullptr) {
        cudaStream_t target = s ? s : main_s;
        if (cudaMemcpyAsync(d_bias, &b, sizeof(int), cudaMemcpyHostToDevice, target) != cudaSuccess) {
            throw std::runtime_error("set_bias failed");
        }
    }

    void run_scale(int scale, cudaStream_t s = nullptr) const {
        k_scale_add<<<1, 16, 0, s ? s : main_s>>>(d_in, d_bias, d_out, scale, kN);
    }

    std::vector<int> read_out(cudaStream_t s = nullptr) {
        cudaStream_t target = s ? s : main_s;
        std::vector<int> h(kN, -1);
        if (cudaStreamSynchronize(target) != cudaSuccess ||
            cudaMemcpy(h.data(), d_out, kN * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("read_out failed");
        }
        return h;
    }

    bool matches(const std::vector<int> & got, int scale, int bias, int extra = 0) const {
        if (int(got.size()) != kN) return false;
        for (int i = 0; i < kN; ++i) {
            if (got[size_t(i)] != (i + 1) * scale + bias + extra) return false;
        }
        return true;
    }
};

void capture_graph_empty_launch_error_aux_and_stream0_abort() {
    DeviceFixture f;
    const tqllm::GraphAuxStream aux{f.aux_s, -1};

    // 1. Empty (0-node) capture is rejected with GraphCaptureError and leaves stream idle.
    bool threw_empty = false;
    try {
        (void) tqllm::capture_graph(f.main_s, [] {});
    } catch (const tqllm::GraphCaptureError & e) {
        threw_empty = (std::strstr(e.what(), "empty graph") != nullptr);
    }
    expect(threw_empty && stream_is_idle(f.main_s), "empty capture throws GraphCaptureError and leaves stream idle");

    // 2. Pre-existing CUDA error before capture_graph() is reported as pre-existing without running body.
    {
        int body_ran = 0;
        k_add_inplace<<<1, 0, 0, f.main_s>>>(f.d_out, 1, DeviceFixture::kN);
        bool threw_pre = false;
        try {
            (void) tqllm::capture_graph(f.main_s, [&] { ++body_ran; f.run_scale(1); });
        } catch (const tqllm::GraphCaptureError & e) {
            threw_pre = (std::strstr(e.what(), "pre-existing error") != nullptr);
        }
        expect(threw_pre && body_ran == 0 && stream_is_idle(f.main_s),
               "capture_graph reports pre-existing error without blaming capture body");
    }

    // 3. Unchecked invalid kernel launch on main stream ONLY (no unjoined aux) is caught by capture-body error check.
    bool threw_launch = false;
    try {
        (void) tqllm::capture_graph(f.main_s, [&] {
            f.run_scale(1);
            k_add_inplace<<<1, 0, 0, f.main_s>>>(f.d_out, 1, DeviceFixture::kN);
        });
    } catch (const tqllm::GraphCaptureError & e) {
        threw_launch = ((e.code == cudaErrorInvalidConfiguration || e.code == cudaErrorInvalidValue) &&
                        std::strstr(e.what(), "graph capture body") != nullptr);
    }
    expect(threw_launch && stream_is_idle(f.main_s), "unchecked launch error caught by capture body check");

    // 3. Body exception (distinct type) after forking aux_s without join aborts both main_s and aux_s cleanly.
    bool threw_body = false;
    try {
        (void) tqllm::capture_graph(
            f.main_s,
            [&] {
                cudaEventRecord(f.fork_ev, f.main_s);
                cudaStreamWaitEvent(f.aux_s, f.fork_ev, 0);
                k_add_inplace<<<1, 16, 0, f.aux_s>>>(f.d_out, 2, DeviceFixture::kN);
                throw InjectedBodyError("injected throw with forked aux stream");
            },
            &aux, 1u);
    } catch (const InjectedBodyError &) {
        threw_body = true;
    }
    expect(threw_body && stream_is_idle(f.main_s) && stream_is_idle(f.aux_s),
           "body exception aborts forked aux stream and main stream");

    // 4. Per-thread default stream (nullptr / stream 0): body throw aborts capture cleanly and stream 0 stays usable.
    bool threw_s0 = false;
    try {
        (void) tqllm::capture_graph(nullptr, [&] {
            k_add_inplace<<<1, 16, 0, nullptr>>>(f.d_out, 1, DeviceFixture::kN);
            throw InjectedBodyError("injected throw on per-thread default stream");
        });
    } catch (const InjectedBodyError &) {
        threw_s0 = true;
    }
    expect(threw_s0 && stream_is_idle(nullptr), "stream 0 (nullptr) capture aborted cleanly after throw");
    int b0 = 4;
    expect(cudaMemcpyAsync(f.d_bias, &b0, sizeof(int), cudaMemcpyHostToDevice, nullptr) == cudaSuccess,
           "stream 0 H2D works after abort");
    k_scale_add<<<1, 16, 0, nullptr>>>(f.d_in, f.d_bias, f.d_out, 2, DeviceFixture::kN);
    expect(cudaStreamSynchronize(nullptr) == cudaSuccess, "stream 0 sync works after abort");
    std::vector<int> h0(DeviceFixture::kN, -1);
    expect(cudaMemcpy(h0.data(), f.d_out, DeviceFixture::kN * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
               f.matches(h0, 2, 4),
           "stream 0 executes real work after aborted capture");

    // 5. Verify both main_s and aux_s execute real work afterward.
    f.set_bias(5);
    f.run_scale(3);
    expect(cudaEventRecord(f.fork_ev, f.main_s) == cudaSuccess, "post-abort record on main");
    expect(cudaStreamWaitEvent(f.aux_s, f.fork_ev, 0) == cudaSuccess, "post-abort wait on aux");
    k_add_inplace<<<1, 16, 0, f.aux_s>>>(f.d_out, 7, DeviceFixture::kN);
    expect(cudaEventRecord(f.join_ev, f.aux_s) == cudaSuccess, "post-abort record on aux");
    expect(cudaStreamWaitEvent(f.main_s, f.join_ev, 0) == cudaSuccess, "post-abort join on main");
    expect(f.matches(f.read_out(), 3, 5, 7), "both streams run cleanly after aborted captures");
}

void preexisting_launch_error_propagates_outside_fallback() {
    DeviceFixture f;
    int fatal_calls = 0, capture_calls = 0, eager_calls = 0;

    tqllm::GraphCachePolicy pol{};
    pol.warmup_hits = 0;
    tqllm::GraphRunnerHooks hooks{};
    hooks.tag = "test_preerr";
    hooks.log_fallback = false;
    hooks.on_fatal_drain = [&] { ++fatal_calls; };
    tqllm::FullStepGraphRunner<int, uint64_t> runner(pol, hooks);

    // Issue an unchecked invalid launch immediately BEFORE capture; must propagate instead of falling back to eager.
    k_add_inplace<<<1, 0, 0, f.main_s>>>(f.d_out, 1, DeviceFixture::kN);
    bool threw = false;
    try {
        (void) runner.run(
            f.main_s, 1, 0u,
            [&] { ++capture_calls; f.run_scale(1); },
            [&] { ++eager_calls; f.run_scale(1); });
    } catch (const std::runtime_error & e) {
        threw = (std::strstr(e.what(), "pre-existing CUDA error") != nullptr);
    }
    expect(threw && fatal_calls == 1 && capture_calls == 0 && eager_calls == 0 && runner.plan().live_count() == 0,
           "pre-existing synchronous launch error propagates outside fallback without running capture or eager");

    // 2. Unchecked invalid launch inside prepare_capture_fn() returning normally must also propagate outside fallback.
    {
        int prep_fatal = 0, prep_cap = 0, prep_eager = 0;
        tqllm::GraphRunnerHooks phooks{};
        phooks.tag = "test_prep_err";
        phooks.log_fallback = false;
        phooks.on_fatal_drain = [&] { ++prep_fatal; };
        tqllm::FullStepGraphRunner<int, uint64_t> prunner(pol, phooks);
        bool threw_prep = false;
        try {
            (void) prunner.run_custom(
                f.main_s, 1, 0u, 1u,
                [&] { k_add_inplace<<<1, 0, 0, f.main_s>>>(f.d_out, 1, DeviceFixture::kN); },
                [&](uint32_t) { ++prep_cap; f.run_scale(1); },
                [&](auto && go, bool) { go(); },
                [&] { ++prep_eager; f.run_scale(1); });
        } catch (const std::runtime_error & e) {
            threw_prep = (std::strstr(e.what(), "after prepare_capture") != nullptr);
        }
        expect(threw_prep && prep_fatal == 1 && prep_cap == 0 && prep_eager == 0 && prunner.plan().live_count() == 0,
               "unchecked launch error inside prepare_capture_fn propagates outside fallback");
    }
}

void full_step_warmup_capture_replay_and_epoch_invalidation() {
    DeviceFixture f;
    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 2;
    pol.warmup_hits = 1;
    tqllm::GraphRunnerHooks hooks{};
    hooks.tag = "test_fullstep";
    hooks.log_fallback = false;
    tqllm::FullStepGraphRunner<int, uint64_t> runner(pol, hooks);

    f.set_bias(10);
    bool graphed = runner.run(f.main_s, 2, 1u, [&] { f.run_scale(2); }, [&] { f.run_scale(2); });
    expect(!graphed && runner.plan().live_count() == 0 && runner.plan().warm_count(2) == 1, "call 1 runs warmup");
    expect(f.matches(f.read_out(), 2, 10), "call 1 warmup output exact");

    f.set_bias(20);
    graphed = runner.run(f.main_s, 2, 1u, [&] { f.run_scale(2); }, [&] { f.run_scale(2); });
    expect(graphed && runner.plan().live_count() == 1 && runner.stats().captures == 1, "call 2 captures and launches");
    expect(f.matches(f.read_out(), 2, 20), "call 2 captured output exact");

    f.set_bias(30);
    graphed = runner.run(f.main_s, 2, 1u, [&] { f.run_scale(999); }, [&] { f.run_scale(999); });
    expect(graphed && runner.stats().replays == 1, "call 3 replays cached graph without re-running body");
    expect(f.matches(f.read_out(), 2, 30), "call 3 replay reads updated device bias");

    // 0-segment call with a new epoch MUST still invalidate live execs and warmups.
    f.set_bias(35);
    graphed = runner.run_segments(f.main_s, 2, 2u, 0u, [&](uint32_t) { f.run_scale(999); }, [&] { f.run_scale(3); });
    expect(!graphed && runner.plan().live_count() == 0 && runner.plan().warm_count(2) == 0 &&
               runner.stats().invalidations == 1,
           "n_segs=0 with changed epoch invalidates live execs and warm-up state");
    expect(f.matches(f.read_out(), 3, 35), "0-segment eager output exact");

    // Now at epoch 2, key 2 must warm up then recapture with new scale=4.
    f.set_bias(40);
    graphed = runner.run(f.main_s, 2, 2u, [&] { f.run_scale(4); }, [&] { f.run_scale(4); });
    expect(!graphed && runner.plan().live_count() == 0 && runner.plan().warm_count(2) == 1,
           "epoch 2 requires fresh warmup");
    expect(f.matches(f.read_out(), 4, 40), "epoch 2 warmup output exact");

    f.set_bias(50);
    graphed = runner.run(f.main_s, 2, 2u, [&] { f.run_scale(4); }, [&] { f.run_scale(4); });
    expect(graphed && runner.plan().live_count() == 1 && runner.stats().captures == 2,
           "recaptures cleanly under new epoch");
    expect(f.matches(f.read_out(), 4, 50), "recaptured output exact");
}

void full_step_multi_segment_rollback_and_mismatch() {
    DeviceFixture f;
    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 4;
    pol.warmup_hits = 1;
    pol.disable_on_failure = false;
    tqllm::GraphRunnerHooks hooks{};
    hooks.aux_streams = {{f.aux_s, -1}};
    hooks.tag = "test_multiseg";
    hooks.log_fallback = false;
    tqllm::FullStepGraphRunner<int, uint64_t> runner(pol, hooks);

    auto run_seg = [&](uint32_t seg, int scale, bool fail_seg1) {
        if (seg == 0u) {
            f.run_scale(scale);
            cudaEventRecord(f.fork_ev, f.main_s);
            cudaStreamWaitEvent(f.aux_s, f.fork_ev, 0);
            k_add_inplace<<<1, 16, 0, f.aux_s>>>(f.d_out, 3, DeviceFixture::kN);
            cudaEventRecord(f.join_ev, f.aux_s);
            cudaStreamWaitEvent(f.main_s, f.join_ev, 0);
        } else {
            cudaEventRecord(f.fork_ev, f.main_s);
            cudaStreamWaitEvent(f.aux_s, f.fork_ev, 0);
            if (fail_seg1) throw InjectedBodyError("injected seg1 capture failure");
            k_add_inplace<<<1, 16, 0, f.aux_s>>>(f.d_out, 5, DeviceFixture::kN);
            cudaEventRecord(f.join_ev, f.aux_s);
            cudaStreamWaitEvent(f.main_s, f.join_ev, 0);
        }
    };
    auto run_eager = [&](int scale) {
        run_seg(0u, scale, false);
        run_seg(1u, scale, false);
    };

    f.set_bias(1);
    expect(!runner.run_segments(f.main_s, 1, 0u, 2u, [&](uint32_t s) { run_seg(s, 2, false); }, [&] { run_eager(2); }),
           "multi-seg warmup");
    expect(f.matches(f.read_out(), 2, 1, 8), "multi-seg warmup output exact");

    f.set_bias(2);
    expect(runner.run_segments(f.main_s, 1, 0u, 2u, [&](uint32_t s) { run_seg(s, 2, false); }, [&] { run_eager(2); }),
           "multi-seg capture");
    expect(f.matches(f.read_out(), 2, 2, 8), "multi-seg capture output exact");

    f.set_bias(9);
    expect(runner.run_segments(f.main_s, 1, 0u, 2u, [&](uint32_t) { throw std::runtime_error("unexpected"); },
                               [&] { run_eager(999); }),
           "multi-seg replay");
    expect(f.matches(f.read_out(), 2, 9, 8), "multi-seg replay output exact");

    // Replaying key 1 with a mismatched segment count (1 != 2) must reject with std::logic_error.
    bool threw_mismatch = false;
    try {
        (void) runner.run(f.main_s, 1, 0u, [&] { f.run_scale(1); }, [&] { f.run_scale(1); });
    } catch (const std::logic_error &) {
        threw_mismatch = true;
    }
    expect(threw_mismatch, "replay rejects mismatched segment count with std::logic_error");

    // Key 2: warmup succeeds, then capture fails on seg 1 after seg 0 succeeded and aux_s forked.
    f.set_bias(4);
    expect(!runner.run_segments(f.main_s, 2, 0u, 2u, [&](uint32_t s) { run_seg(s, 3, true); }, [&] { run_eager(3); }),
           "key 2 warmup");
    expect(f.matches(f.read_out(), 3, 4, 8), "key 2 warmup output exact");

    f.set_bias(6);
    const bool ok2 = runner.run_segments(f.main_s, 2, 0u, 2u, [&](uint32_t s) { run_seg(s, 3, true); },
                                         [&] { run_eager(3); });
    expect(!ok2 && stream_is_idle(f.main_s) && stream_is_idle(f.aux_s),
           "seg1 failure aborts main and aux streams and falls back to eager");
    expect(runner.plan().live_count() == 1 && runner.plan().is_failed(2),
           "failed multi-segment capture rolls back segment 0 and never marks slot live");
    expect(f.matches(f.read_out(), 3, 6, 8), "eager fallback after seg1 failure produces exact output");

    f.set_bias(11);
    expect(runner.run_segments(f.main_s, 1, 0u, 2u, [&](uint32_t) { throw std::runtime_error("unexpected"); },
                               [&] { run_eager(999); }),
           "key 1 still replays after key 2 rollback");
    expect(f.matches(f.read_out(), 2, 11, 8), "key 1 replay output exact after rollback");
}

void full_step_oom_retry_double_oom_and_vram_floor() {
    DeviceFixture f;
    constexpr size_t kFloor = size_t(256) << 20;
    size_t mock_free = kFloor / 2u;

    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 2;
    pol.warmup_hits = 0;
    pol.retry_clear_on_oom = true;
    pol.min_free_bytes = kFloor;
    tqllm::GraphRunnerHooks hooks{};
    hooks.tag = "test_oom";
    hooks.log_fallback = false;
    hooks.free_vram_bytes = [&] { return mock_free; };
    tqllm::FullStepGraphRunner<int, uint64_t> runner(pol, hooks);

    // Under VRAM floor: stays eager, does not mark failed.
    f.set_bias(1);
    expect(!runner.run(f.main_s, 1, 0u, [&] { f.run_scale(1); }, [&] { f.run_scale(1); }), "low VRAM skips capture");
    expect(runner.plan().live_count() == 0 && !runner.plan().is_failed(1), "low VRAM skip not failed");
    expect(f.matches(f.read_out(), 1, 1), "low VRAM eager output exact");

    // Fill slots 0 & 1 (keys 1 & 2), then touch key 1 so slot 1 (non-zero!) is LRU victim.
    mock_free = kFloor * 2u;
    f.set_bias(2);
    expect(runner.run(f.main_s, 1, 0u, [&] { f.run_scale(1); }, [&] { f.run_scale(1); }), "key 1 captures slot 0");
    f.set_bias(3);
    expect(runner.run(f.main_s, 2, 0u, [&] { f.run_scale(2); }, [&] { f.run_scale(2); }), "key 2 captures slot 1");
    expect(runner.run(f.main_s, 1, 0u, [&] { f.run_scale(999); }, [&] { f.run_scale(999); }),
           "replay touches key 1 so slot 1 is LRU victim");

    // Key 3: victim is slot 1, first capture throws OOM -> clear_for_oom_retry remaps to slot 0 -> retry succeeds!
    int attempts = 0;
    f.set_bias(4);
    const bool ok3 = runner.run(
        f.main_s, 3, 0u,
        [&] {
            ++attempts;
            if (attempts == 1) throw tqllm::GraphCaptureError(cudaErrorMemoryAllocation, "simulated OOM");
            f.run_scale(3);
        },
        [&] { f.run_scale(999); });
    expect(ok3 && attempts == 2 && runner.plan().live_count() == 1 && runner.plan().slot_key(0) == 3,
           "OOM clears cache, remaps victim slot 1 -> slot 0, and succeeds on single retry");
    expect(f.matches(f.read_out(), 3, 4), "OOM retry captured output exact");
    f.set_bias(5);
    expect(runner.run(f.main_s, 3, 0u, [&] { f.run_scale(999); }, [&] { f.run_scale(999); }) &&
               f.matches(f.read_out(), 3, 5),
           "remapped slot 0 replays cleanly");

    // Key 4: BOTH initial attempt and post-clear retry throw OOM -> 2 attempts, 1 eager fallback, 0 live slots.
    int attempts4 = 0, eager4 = 0;
    f.set_bias(6);
    const bool ok4 = runner.run(
        f.main_s, 4, 0u,
        [&] {
            ++attempts4;
            throw tqllm::GraphCaptureError(cudaErrorMemoryAllocation, "persistent OOM");
        },
        [&] { ++eager4; f.run_scale(4); });
    expect(!ok4 && attempts4 == 2 && eager4 == 1 && runner.plan().live_count() == 0 && runner.plan().is_failed(4),
           "double OOM stops after 2 attempts, runs eager once, and leaves 0 live slots");
    expect(f.matches(f.read_out(), 4, 6), "double OOM eager fallback output exact");

    // Another key (5) still captures cleanly afterward.
    f.set_bias(7);
    expect(runner.run(f.main_s, 5, 0u, [&] { f.run_scale(5); }, [&] { f.run_scale(999); }) &&
               runner.plan().live_count() == 1 && f.matches(f.read_out(), 5, 7),
           "subsequent key captures cleanly after double-OOM fallback");
}

void per_layer_runner_move_aux_abort_disable_and_epoch() {
    DeviceFixture f;
    tqllm::GraphSlot<uint64_t, uint64_t> slot_a, slot_b;
    int disable_calls = 0;

    tqllm::GraphCachePolicy pol{};
    pol.disable_on_failure = true;
    tqllm::GraphRunnerHooks hooks{};
    hooks.aux_streams = {{f.aux_s, -1}};
    hooks.tag = "test_perlayer";
    hooks.log_fallback = false;
    hooks.on_disable = [&] {
        ++disable_calls;
        slot_a.clear();
        slot_b.clear();
    };
    tqllm::PerLayerGraphRunner runner(pol, hooks);

    f.set_bias(5);
    expect(runner.run(f.main_s, slot_a, 1u, 1u, [&] { f.run_scale(1); }, [&] { f.run_scale(1); }),
           "per-layer capture key 1");
    expect(slot_a.live() && slot_a.key() == 1u && f.matches(f.read_out(), 1, 5), "slot_a key 1 live & exact");

    // Move live slot_a -> slot_moved: destination replays; moved-from slot_a recaptures cleanly (never null-exec!).
    tqllm::GraphSlot<uint64_t, uint64_t> slot_moved(std::move(slot_a));
    expect(slot_moved.live() && !slot_a.live(), "move transfers liveness and invalidates source slot");
    f.set_bias(6);
    expect(runner.run(f.main_s, slot_moved, 1u, 1u, [&] { f.run_scale(999); }, [&] { f.run_scale(999); }) &&
               f.matches(f.read_out(), 1, 6),
           "moved-to slot replays cached graph");
    f.set_bias(7);
    expect(runner.run(f.main_s, slot_a, 1u, 1u, [&] { f.run_scale(2); }, [&] { f.run_scale(2); }) &&
               slot_a.live() && f.matches(f.read_out(), 2, 7),
           "moved-from slot recaptures cleanly instead of replaying null exec");
    slot_moved.clear();

    // Key change and epoch change on slot_a.
    f.set_bias(8);
    expect(runner.run(f.main_s, slot_a, 2u, 1u, [&] { f.run_scale(2); }, [&] { f.run_scale(2); }) &&
               slot_a.live() && slot_a.key() == 2u && f.matches(f.read_out(), 2, 8),
           "per-layer key change recaptures");
    f.set_bias(9);
    expect(runner.run(f.main_s, slot_a, 2u, 2u, [&] { f.run_scale(3); }, [&] { f.run_scale(3); }) &&
               slot_a.live() && slot_a.epoch() == 2u && f.matches(f.read_out(), 3, 9),
           "per-layer epoch change recaptures");

    // Capture slot_b with a forked aux stream that throws before join -> disables runner, clears slots, falls back.
    f.set_bias(10);
    const bool ok_b = runner.run(
        f.main_s, slot_b, 1u, 1u,
        [&] {
            cudaEventRecord(f.fork_ev, f.main_s);
            cudaStreamWaitEvent(f.aux_s, f.fork_ev, 0);
            k_add_inplace<<<1, 16, 0, f.aux_s>>>(f.d_out, 1, DeviceFixture::kN);
            throw InjectedBodyError("injected per-layer capture failure");
        },
        [&] { f.run_scale(4); });
    expect(!ok_b && disable_calls == 1 && runner.disabled() && !slot_a.live() && !slot_b.live(),
           "per-layer capture error trips on_disable and clears all slots");
    expect(stream_is_idle(f.main_s) && stream_is_idle(f.aux_s), "both main and aux streams idle after per-layer abort");
    expect(f.matches(f.read_out(), 4, 10), "per-layer eager fallback output exact");
}

void fatal_drain_invokes_hook_and_rethrows() {
    DeviceFixture f;
    int fatal_calls = 0;

    tqllm::GraphCachePolicy pol{};
    pol.warmup_hits = 0;
    tqllm::GraphRunnerHooks hooks{};
    hooks.tag = "test_fatal";
    hooks.log_fallback = false;
    hooks.drain_streams = []() noexcept { return false; };
    hooks.on_fatal_drain = [&] { ++fatal_calls; };

    tqllm::FullStepGraphRunner<int, uint64_t> runner(pol, hooks);
    bool threw = false;
    try {
        (void) runner.run(f.main_s, 1, 0u, [&] {
            k_add_inplace<<<1, 16, 0, f.main_s>>>(f.d_out, 1, DeviceFixture::kN);
        }, [&] {});
    } catch (const std::runtime_error &) {
        threw = true;
    }
    expect(threw && fatal_calls == 1 && runner.plan().live_count() == 0,
           "fatal stream drain invokes on_fatal_drain, rethrows, and leaves no slot live");
}

void multi_gpu_cross_device_aux_abort_and_drain() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) return;

    cudaSetDevice(0);
    DeviceFixture f0;
    cudaSetDevice(1);
    int * d1_out = nullptr;
    cudaStream_t s1 = nullptr;
    cudaEvent_t ev1 = nullptr;
    const bool init1 = cudaMalloc(&d1_out, DeviceFixture::kN * sizeof(int)) == cudaSuccess &&
                       cudaMemset(d1_out, 0, DeviceFixture::kN * sizeof(int)) == cudaSuccess &&
                       cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming) == cudaSuccess;
    cudaSetDevice(0);
    expect(init1, "GPU 1 fixture initialized");
    if (init1) {
        tqllm::GraphCachePolicy pol{};
        pol.warmup_hits = 0;
        tqllm::GraphRunnerHooks hooks{};
        hooks.aux_streams = {{s1, 1}};
        hooks.tag = "test_2gpu";
        hooks.log_fallback = false;
        tqllm::FullStepGraphRunner<int, uint64_t> runner(pol, hooks);

        f0.set_bias(3);
        const bool ok = runner.run(
            f0.main_s, 1, 0u,
            [&] {
                f0.run_scale(2);
                cudaEventRecord(f0.fork_ev, f0.main_s);
                cudaSetDevice(1);
                cudaStreamWaitEvent(s1, f0.fork_ev, 0);
                k_add_inplace<<<1, 16, 0, s1>>>(d1_out, 5, DeviceFixture::kN);
                throw InjectedBodyError("injected 2-GPU unjoined aux failure");
            },
            [&] { f0.run_scale(2); });

        int cur_dev = -1;
        expect(!ok && cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == 0,
               "2-GPU abort restores active device to GPU 0 and falls back to eager");
        expect(stream_is_idle(f0.main_s), "GPU 0 stream idle after 2-GPU abort");
        cudaSetDevice(1);
        expect(stream_is_idle(s1), "GPU 1 aux stream idle after 2-GPU abort");
        k_add_inplace<<<1, 16, 0, s1>>>(d1_out, 1, DeviceFixture::kN);
        expect(cudaStreamSynchronize(s1) == cudaSuccess, "GPU 1 aux stream runs real work after abort");
        cudaSetDevice(0);
        expect(f0.matches(f0.read_out(), 2, 3), "GPU 0 fallback output exact after 2-GPU abort");
    }

    cudaSetDevice(1);
    if (s1) (void) cudaStreamSynchronize(s1);
    if (ev1) (void) cudaEventDestroy(ev1);
    if (s1) (void) cudaStreamDestroy(s1);
    if (d1_out) (void) cudaFree(d1_out);
    cudaSetDevice(0);
}

void full_step_try_replay_dynamic_cap_and_run_custom() {
    DeviceFixture f;
    tqllm::GraphCachePolicy pol{};
    pol.max_slots = 4;
    pol.warmup_hits = 0;
    pol.disable_on_failure = true;
    int disable_calls = 0;
    tqllm::GraphRunnerHooks hooks{};
    hooks.tag = "test_custom";
    hooks.log_fallback = false;
    hooks.on_disable = [&] { ++disable_calls; };
    tqllm::FullStepGraphRunner<int, uint64_t> runner(pol, hooks);

    // 1. run_custom runs prepare_capture_fn outside capture and passes was_captured=true on capture, false on replay.
    int prep_calls = 0, cap_launches = 0, rep_launches = 0;
    auto do_key = [&](int k, int bias) {
        return runner.run_custom(
            f.main_s, k, 1u, 1u,
            [&] {
                ++prep_calls;
                expect(stream_is_idle(f.main_s), "prepare_capture_fn runs outside stream capture");
            },
            [&](uint32_t) { f.run_scale(k); },
            [&](auto && go, bool was_captured) {
                f.set_bias(bias);
                if (was_captured) ++cap_launches;
                else ++rep_launches;
                go();
            },
            [&] { f.run_scale(999); });
    };

    for (int k = 1; k <= 4; ++k) {
        expect(do_key(k, k * 10) && f.matches(f.read_out(), k, k * 10), "run_custom captures key");
    }
    expect(prep_calls == 4 && cap_launches == 4 && rep_launches == 0 && runner.plan().live_count() == 4,
           "run_custom captured 4 keys");

    // 2. try_replay fast path hits key 1 (making it MRU) and misses unknown key / wrong epoch without mutating cache.
    int try_launches = 0;
    const bool hit1 = runner.try_replay(f.main_s, 1, 1u, [&](auto && go) {
        ++try_launches;
        f.set_bias(77);
        go();
    });
    expect(hit1 && try_launches == 1 && f.matches(f.read_out(), 1, 77), "try_replay launches cached key 1");
    expect(!runner.try_replay(f.main_s, 1, 2u, [&](auto && go) { go(); }), "try_replay misses on epoch mismatch");
    expect(runner.plan().live_count() == 4, "try_replay epoch mismatch leaves cache untouched");

    const uint64_t replays_before_seg = runner.stats().replays;
    bool threw_seg = false;
    try {
        (void) runner.try_replay(f.main_s, 1, 1u, [&](auto && go) { go(); }, /*expected_segs=*/2u);
    } catch (const std::logic_error &) {
        threw_seg = true;
    }
    expect(threw_seg && runner.stats().replays == replays_before_seg,
           "try_replay rejects mismatched segment count without mutating replay stats");

    // Replay key 4 via run_custom -> launch_fn receives was_captured=false, prepare_capture_fn not called.
    expect(do_key(4, 88) && f.matches(f.read_out(), 4, 88) && prep_calls == 4 && rep_launches == 1,
           "run_custom replay skips prepare_capture_fn and passes was_captured=false");

    // 3. Dynamic set_max_slots(2) drains and evicts LRU keys 2 & 3, keeping MRU keys 1 & 4.
    runner.set_max_slots(f.main_s, 2u);
    expect(runner.plan().live_count() == 2, "set_max_slots(2) trimmed live slots to 2");
    expect(!runner.try_replay(f.main_s, 2, 1u, [&](auto && go) { go(); }) &&
               !runner.try_replay(f.main_s, 3, 1u, [&](auto && go) { go(); }),
           "set_max_slots evicted LRU keys 2 and 3");
    expect(runner.try_replay(f.main_s, 1, 1u, [&](auto && go) { f.set_bias(5); go(); }) &&
               f.matches(f.read_out(), 1, 5),
           "MRU key 1 survived set_max_slots trim");
    expect(runner.try_replay(f.main_s, 4, 1u, [&](auto && go) { f.set_bias(6); go(); }) &&
               f.matches(f.read_out(), 4, 6),
           "MRU key 4 survived set_max_slots trim");

    // 4. Exception inside prepare_capture_fn triggers disable_on_failure, on_disable, and eager fallback without capture.
    int cap_body_calls = 0, eager_calls = 0;
    f.set_bias(9);
    const bool ok5 = runner.run_custom(
        f.main_s, 5, 1u, 1u,
        [&] { throw tqllm::GraphCaptureError(cudaErrorMemoryAllocation, "prepare_capture OOM"); },
        [&](uint32_t) { ++cap_body_calls; f.run_scale(5); },
        [&](auto && go, bool) { go(); },
        [&] { ++eager_calls; f.run_scale(5); });
    expect(!ok5 && cap_body_calls == 0 && eager_calls == 1 && disable_calls == 1 &&
               runner.disabled() && runner.plan().live_count() == 0 && stream_is_idle(f.main_s),
           "prepare_capture_fn failure disables runner, clears slots, and runs eager fallback");
    expect(f.matches(f.read_out(), 5, 9), "prepare_capture_fn eager fallback output exact");
}

void per_layer_invalidate_slots_selective_and_fatal() {
    DeviceFixture f;
    int drain_calls = 0, fatal_calls = 0;
    bool drain_ok = true;

    tqllm::GraphCachePolicy pol{};
    pol.warmup_hits = 0;
    tqllm::GraphRunnerHooks hooks{};
    hooks.tag = "test_pl_inv";
    hooks.log_fallback = false;
    hooks.drain_streams = [&]() noexcept {
        ++drain_calls;
        if (!drain_ok) return false;
        return cudaStreamSynchronize(f.main_s) == cudaSuccess;
    };
    hooks.on_fatal_drain = [&] { ++fatal_calls; };
    tqllm::PerLayerGraphRunner runner(pol, hooks);

    tqllm::GraphSlot<uint64_t, uint64_t> sa, sb, sc;
    f.set_bias(2);
    expect(runner.run(f.main_s, sa, 1u, 1u, [&] { f.run_scale(1); }, [&] { f.run_scale(1); }) &&
               runner.run(f.main_s, sb, 2u, 1u, [&] { f.run_scale(2); }, [&] { f.run_scale(2); }),
           "capture sa and sb");
    const int d0 = drain_calls;

    // 1. Visiting only non-live slot `sc` does NOT drain.
    const size_t c0 = runner.invalidate_slots(f.main_s, [&](auto && fn) { fn(sc); });
    expect(c0 == 0u && drain_calls == d0 && sa.live() && sb.live(), "invalidate_slots skips drain when no live match");

    // 2. Selectively clearing `sa` drains once, clears `sa`, and leaves `sb` live and replayable.
    const size_t c1 = runner.invalidate_slots(f.main_s, [&](auto && fn) { fn(sa); });
    expect(c1 == 1u && drain_calls == d0 + 1 && !sa.live() && sb.live(), "invalidate_slots drains once and clears only match");
    f.set_bias(5);
    expect(runner.run(f.main_s, sb, 2u, 1u, [&] { f.run_scale(99); }, [&] { f.run_scale(99); }) &&
               f.matches(f.read_out(), 2, 5),
           "unmatched slot sb still replays after selective invalidation");

    // 3. `force_drain = true` drains even with 0 live visited slots.
    const int d1 = drain_calls;
    const size_t c2 = runner.invalidate_slots(f.main_s, [&](auto && fn) { fn(sc); }, "force drain", /*force_drain=*/true);
    expect(c2 == 0u && drain_calls == d1 + 1, "invalidate_slots honors force_drain");

    // 4. Fatal drain with `rethrow_on_fatal = true` invokes on_fatal_drain, throws, and keeps slot intact until caller handles.
    drain_ok = false;
    bool threw = false;
    try {
        (void) runner.invalidate_slots(f.main_s, [&](auto && fn) { fn(sb); }, "fatal throw", false, /*rethrow_on_fatal=*/true);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    expect(threw && fatal_calls == 1 && sb.live(), "rethrow_on_fatal=true invokes hook and throws before clearing");

    // 5. Fatal drain with `rethrow_on_fatal = false` invokes on_fatal_drain without throwing and still clears slot.
    const size_t c3 = runner.invalidate_slots(f.main_s, [&](auto && fn) { fn(sb); }, "fatal quiet", false, /*rethrow_on_fatal=*/false);
    expect(c3 == 1u && fatal_calls == 2 && !sb.live(), "rethrow_on_fatal=false invokes hook without throwing and clears slot");
}

}  // namespace

int main() {
    const struct {
        const char * name;
        void (*run)();
    } cases[] = {
        {"capture_graph_empty_launch_error_aux_and_stream0_abort", capture_graph_empty_launch_error_aux_and_stream0_abort},
        {"preexisting_launch_error_propagates_outside_fallback", preexisting_launch_error_propagates_outside_fallback},
        {"full_step_warmup_capture_replay_and_epoch_invalidation", full_step_warmup_capture_replay_and_epoch_invalidation},
        {"full_step_multi_segment_rollback_and_mismatch", full_step_multi_segment_rollback_and_mismatch},
        {"full_step_oom_retry_double_oom_and_vram_floor", full_step_oom_retry_double_oom_and_vram_floor},
        {"per_layer_runner_move_aux_abort_disable_and_epoch", per_layer_runner_move_aux_abort_disable_and_epoch},
        {"fatal_drain_invokes_hook_and_rethrows", fatal_drain_invokes_hook_and_rethrows},
        {"multi_gpu_cross_device_aux_abort_and_drain", multi_gpu_cross_device_aux_abort_and_drain},
        {"full_step_try_replay_dynamic_cap_and_run_custom", full_step_try_replay_dynamic_cap_and_run_custom},
        {"per_layer_invalidate_slots_selective_and_fatal", per_layer_invalidate_slots_selective_and_fatal},
    };
    int failed = 0;
    for (const auto & c : cases) {
        g_case_failures = 0;
        try {
            c.run();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "    exception: %s\n", e.what());
            ++g_case_failures;
        }
        if (g_case_failures == 0) {
            std::printf("PASS %s\n", c.name);
        } else {
            std::printf("FAIL %s: %d check(s) failed\n", c.name, g_case_failures);
            ++failed;
        }
    }
    if (failed) return 1;
    std::puts("graph_runner: ok");
    return 0;
}
