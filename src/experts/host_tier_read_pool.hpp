#pragma once
// Persistent worker pool for HostExpertTier background storage reads.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#endif

namespace tqllm {

struct HostTierReadPool {
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::vector<std::thread> workers;
    bool stop = false;
    uint64_t gen = 0;
    size_t active = 0;
    size_t total_jobs = 0;
    std::atomic<size_t> next{0};
    std::atomic<size_t> remaining_workers{0};
    const std::function<void(size_t)> * job = nullptr;
    std::function<void()> on_all_done;
    std::mutex err_mu;
    std::exception_ptr error;
    std::vector<uint8_t> failed;

    HostTierReadPool(int n_bg
#if defined(__linux__)
                     , bool low_prio, bool restore_aff, const cpu_set_t & init_aff
#endif
    ) {
        workers.reserve(size_t(n_bg));
        try {
            for (int w = 0; w < n_bg; ++w) {
#if defined(__linux__)
                workers.emplace_back([this, restore_aff, init_aff, low_prio] {
                    if (low_prio) {
                        errno = 0;
                        const int cur = getpriority(PRIO_PROCESS, 0);
                        const int target = (cur == -1 && errno != 0) ? 10 : std::min(19, cur + 10);
                        (void) setpriority(PRIO_PROCESS, 0, target);
                    }
                    if (restore_aff) {
                        (void) pthread_setaffinity_np(pthread_self(), sizeof(init_aff), &init_aff);
                    }
#else
                workers.emplace_back([this] {
#endif
                    uint64_t seen = 0;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&] { return stop || gen != seen; });
                            if (stop) return;
                            seen = gen;
                        }
                        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < total_jobs;) {
                            try { (*job)(i); } catch (...) {
                                std::lock_guard<std::mutex> g(err_mu);
                                if (!error) error = std::current_exception();
                                failed[i] = 1u;
                            }
                        }
                        if (remaining_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            if (on_all_done) on_all_done();
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (--active == 0) cv_done.notify_one();
                        }
                    }
                });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~HostTierReadPool() noexcept { shutdown(); }
    HostTierReadPool(const HostTierReadPool &) = delete;
    HostTierReadPool & operator=(const HostTierReadPool &) = delete;

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) if (t.joinable()) t.join();
    }

    // Precondition: caller must pre-size `failed` to at least `n_jobs` before calling `publish()`
    // so worker failure recording (`failed[i] = 1u`) stays in-bounds and `publish()` remains noexcept.
    void publish(size_t n_jobs, const std::function<void(size_t)> * fn,
                 std::function<void()> on_done) noexcept {
        on_all_done = std::move(on_done);
        total_jobs = n_jobs;
        next.store(0, std::memory_order_relaxed);
        remaining_workers.store(workers.size(), std::memory_order_relaxed);
        job = fn;
        error = nullptr;
        {
            std::lock_guard<std::mutex> plk(mu);
            active = workers.size();
            ++gen;
        }
        cv_work.notify_all();
    }

    void abort() noexcept {
        next.store(total_jobs, std::memory_order_relaxed);
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return active == 0; });
        }
        job = nullptr;
        on_all_done = nullptr;
    }

    void join_with_help(const std::function<void(size_t)> & fn, std::exception_ptr & out_error,
                        std::vector<uint8_t> & out_failed, bool & main_helped) {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < total_jobs;) {
            main_helped = true;
            try { fn(i); } catch (...) {
                std::lock_guard<std::mutex> g(err_mu);
                if (!error) error = std::current_exception();
                failed[i] = 1u;
            }
        }
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return active == 0; });
        }
        job = nullptr;
        on_all_done = nullptr;
        out_error = error;
        out_failed = std::move(failed);
    }
};

}  // namespace tqllm
