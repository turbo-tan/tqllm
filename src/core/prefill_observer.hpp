#pragma once
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>

namespace tqllm {
using PrefillObserver = std::function<void(uint32_t, uint32_t, uint32_t)>;
inline thread_local PrefillObserver prefill_observer;
// Scoped to the thread performing prefill, including the scheduler's engine thread.
class PrefillObservation {
    PrefillObserver previous_;
public:
    explicit PrefillObservation(PrefillObserver value) : previous_(std::move(prefill_observer)) { prefill_observer=std::move(value); }
    ~PrefillObservation() { prefill_observer=std::move(previous_); }
    PrefillObservation(const PrefillObservation &)=delete;
    PrefillObservation & operator=(const PrefillObservation &)=delete;
};

struct PrefillCancelled : std::runtime_error {
    PrefillCancelled() : std::runtime_error("prefill cancelled") {}
};
using PrefillCancelCheck = std::function<bool()>;
inline thread_local PrefillCancelCheck prefill_cancel_check;
inline bool prefill_cancelled() { return prefill_cancel_check && prefill_cancel_check(); }
inline void throw_if_prefill_cancelled() { if (prefill_cancelled()) throw PrefillCancelled(); }
// Scoped to the thread performing prefill, including the scheduler's engine thread.
class PrefillCancellation {
    PrefillCancelCheck previous_;
public:
    explicit PrefillCancellation(PrefillCancelCheck value) : previous_(std::move(prefill_cancel_check)) {
        prefill_cancel_check = std::move(value);
    }
    ~PrefillCancellation() { prefill_cancel_check = std::move(previous_); }
    PrefillCancellation(const PrefillCancellation &) = delete;
    PrefillCancellation & operator=(const PrefillCancellation &) = delete;
};
}
