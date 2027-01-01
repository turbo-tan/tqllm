#pragma once
// Multi-GPU and memory-fit launch helpers shared by the per-model registrations (builtin_<model>.cpp): one process per rank
// or all ranks in this process, and the loop that lowers the context until a model fits.
#include "split_fit.hpp"
#include "fit_context.hpp"
#include "../../engine/lockstep.hpp"
#include "../../engine/registry.hpp"
#include "../../core/tp_comm.hpp"
#include "../../core/split_bounds.hpp"
#include "../../core/device_free_cuda.hpp"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace tqllm {
struct TpChannel final : ByteChannel {
    explicit TpChannel(std::shared_ptr<TpComm> t) : tp(std::move(t)) {}
    void send(const void * p, size_t n) override { tp->ctl_send(p, n); }
    void recv(void * p, size_t n) override { tp->ctl_recv(p, n); }
    bool alive() const noexcept override { return tp->alive(); }
    void shutdown() noexcept override { tp->shutdown(); }
    void mark_clean_stop() noexcept override { tp->mark_clean_stop(); }
    std::shared_ptr<TpComm> tp;
};

inline void one_slot(int slots, const char * what) {
    if (slots != 1) throw std::invalid_argument(std::string(what) + " runs one slot (--np 1)");
}

// This rank's channel to the others of a --split layer run started with --tp-rank / --tp-world / --tp-peer
std::shared_ptr<TpComm> split_comm(const EngineOptions & o, const char * protocol);

std::unique_ptr<Engine> run_split_fit(TpComm & comm, uint32_t req_ctx, uint64_t margin, int slots,
                                      const EngineOptions & opt, const std::function<std::unique_ptr<Engine>(uint32_t)> & load,
                                      const size_t & exp_bytes, const std::function<void(Engine &)> & after_keep,
                                      const SplitFitHint * fit_hint = nullptr);
std::unique_ptr<Engine> run_single_fit(const char * label, uint32_t req_ctx, uint64_t margin,
                                       const EngineOptions & opt,
                                       const std::function<std::unique_ptr<Engine>(uint32_t, size_t *)> & load,
                                       const std::function<void(Engine &)> & after_keep,
                                       const SplitFitHint * fit_hint = nullptr);

struct InProcSplitState {
    std::shared_ptr<TpComm> root_comm;
    std::vector<std::thread> followers;
    std::mutex mu;
    bool joined = false;

    void stop_and_join() noexcept {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (joined) return;
            joined = true;
            to_join.swap(followers);
        }
        for (auto & th : to_join) {
            if (th.joinable()) th.join();
        }
    }
    ~InProcSplitState() {
        if (root_comm) root_comm->shutdown();
        stop_and_join();
    }
};

template <class MakeRank>
std::unique_ptr<Engine> run_inproc_split(const char * label, const std::vector<int> & devices, MakeRank && make_rank) {
    const int world = int(devices.size());
    std::fprintf(stderr, "tqllm: --split layer: in-process across %d local GPUs (no NCCL)\n", world);
    auto comms = TpComm::make_inproc(devices);

    // Declared BEFORE `state` so if spawning follower r >= 2 throws, `~InProcSplitState` joins earlier followers
    // before these stack locals are destroyed.
    std::mutex init_mu;
    std::condition_variable init_cv;
    int init_done = 0;
    std::vector<std::exception_ptr> errs{static_cast<size_t>(world)};
    std::exception_ptr first_err;
    auto record_err = [&](int r, std::exception_ptr ep) {
        std::lock_guard<std::mutex> lk(init_mu);
        errs[size_t(r)] = ep;
        if (!first_err) first_err = ep;
    };

    auto state = std::make_shared<InProcSplitState>();
    state->root_comm = comms[0];

    for (int r = 1; r < world; ++r) {
        auto comm_r = comms[size_t(r)];
        const int dev_r = devices[size_t(r)];
        state->followers.emplace_back([&, r, dev_r, comm_r] {
            std::unique_ptr<LockstepEngine> rank_engine;
            try {
                if (cudaSetDevice(dev_r) != cudaSuccess) {
                    (void) cudaGetLastError();
                    throw std::runtime_error(std::string(label) + ": cudaSetDevice failed for GPU " + std::to_string(dev_r));
                }
                rank_engine = make_rank(r, world, comm_r);
            } catch (...) {
                record_err(r, std::current_exception());
                if (comm_r) comm_r->shutdown();
                {
                    std::lock_guard<std::mutex> lk(init_mu);
                    ++init_done;
                    init_cv.notify_all();
                }
                return;
            }
            {
                std::lock_guard<std::mutex> lk(init_mu);
                ++init_done;
                init_cv.notify_all();
            }
            try {
                rank_engine->follow();
            } catch (const std::exception & ex) {
                if (comm_r && comm_r->alive()) {
                    std::fprintf(stderr, "tqllm: --split layer rank %d stopped: %s\n", r, ex.what());
                    comm_r->shutdown();
                }
            } catch (...) {
                if (comm_r) comm_r->shutdown();
            }
            rank_engine.reset();
        });
    }

    int saved_dev = -1;
    const bool restore_dev = (cudaGetDevice(&saved_dev) == cudaSuccess && saved_dev != devices[0]);
    if (cudaSetDevice(devices[0]) != cudaSuccess) {
        (void) cudaGetLastError();
        comms[0]->shutdown();
        state->stop_and_join();
        throw std::runtime_error(std::string(label) + ": cudaSetDevice failed for GPU " + std::to_string(devices[0]));
    }
    std::unique_ptr<LockstepEngine> e0;
    try {
        e0 = make_rank(0, world, comms[0]);
    } catch (...) {
        record_err(0, std::current_exception());
        if (comms[0]) comms[0]->shutdown();
    }
    {
        std::unique_lock<std::mutex> lk(init_mu);
        init_cv.wait(lk, [&] { return init_done == world - 1; });
    }
    if (first_err) {
        comms[0]->shutdown();
        state->stop_and_join();
        e0.reset();
        if (restore_dev && saved_dev >= 0) (void) cudaSetDevice(saved_dev);
        auto is_peer_abort = [](const std::exception_ptr & ep) {
            if (!ep) return false;
            try { std::rethrow_exception(ep); }
            catch (const std::exception & ex) { return std::string_view(ex.what()).find("another rank went away") != std::string_view::npos; }
            catch (...) { return false; }
        };
        std::exception_ptr root_err;
        if (!is_peer_abort(first_err)) root_err = first_err;
        if (!root_err) {
            for (const auto & ep : errs) {
                if (ep && !is_peer_abort(ep)) { root_err = ep; break; }
            }
        }
        std::rethrow_exception(root_err ? root_err : first_err);
    }
    e0->attach_cleanup([state] { state->stop_and_join(); });
    return e0;
}

template <class RunMultiProc, class RunInProc>
std::unique_ptr<Engine> launch_layer_split(const EngineOptions & o, RunMultiProc && run_mp, RunInProc && run_ip) {
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess) {
        (void) cudaGetLastError();
        visible = 0;
    }
    const SplitLaunchMode mode = select_split_launch_mode(o.split_layers, o.tp_explicit, o.tp_world, visible);
    if (mode == SplitLaunchMode::MultiProcess) return run_mp();
    const int world = inproc_split_world(visible, o.split_at.size());
    std::vector<int> devices;
    devices.reserve(size_t(world));
    for (int r = 0; r < world; ++r) devices.push_back(r);
    return run_ip(devices);
}
}  // namespace tqllm
