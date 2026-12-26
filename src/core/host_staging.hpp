#pragma once
// Pinned host memory the card copies from and to, and the fences that say when it may be touched again. Each engine kept a
// pointer, a size, an event and a "pending" flag per block and freed them by hand; here the block knows all four.
#include <cuda_runtime.h>
#include "pinned_host_cuda.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

namespace tqllm {

inline void staging_check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// The host waits for ev and calls poll() in between. An empty std::function waits without polling.
template <class Poll>
void wait_event(cudaEvent_t ev, const char * what, Poll && poll) {
    if constexpr (std::is_constructible_v<bool, Poll &>) {
        if (!bool(poll)) { staging_check(cudaEventSynchronize(ev), what); return; }
    }
    for (;;) {
        const cudaError_t e = cudaEventQuery(ev);
        if (e == cudaSuccess) return;
        if (e != cudaErrorNotReady) staging_check(e, what);
        poll();
        std::this_thread::sleep_for(std::chrono::microseconds(25));
    }
}

// An event that knows whether what was recorded in it may still be running. A wait with nothing recorded costs nothing.
// Destroying or moving over a fence waits first, so the memory it guards can be freed right after.
class CopyFence {
  public:
    CopyFence() = default;
    explicit CopyFence(unsigned flags) : flags_(flags) {}
    CopyFence(CopyFence && o) noexcept : ev_(std::exchange(o.ev_, nullptr)), flags_(o.flags_), busy_(std::exchange(o.busy_, false)) {}
    CopyFence & operator=(CopyFence && o) noexcept {
        if (this != &o) {
            release();
            ev_ = std::exchange(o.ev_, nullptr); flags_ = o.flags_; busy_ = std::exchange(o.busy_, false);
        }
        return *this;
    }
    ~CopyFence() { release(); }

    bool busy() const noexcept { return busy_; }
    bool created() const noexcept { return ev_ != nullptr; }
    void reset() noexcept { release(); }  // waits and destroys the event (on the device that is current); the flags stay
    bool try_create() noexcept {
        if (!ev_ && cudaEventCreateWithFlags(&ev_, flags_) != cudaSuccess) { ev_ = nullptr; (void)cudaGetLastError(); }
        return ev_ != nullptr;
    }
    void record(cudaStream_t s, const char * what) {  // everything queued on s so far
        if (!ev_) staging_check(cudaEventCreateWithFlags(&ev_, flags_), what);
        staging_check(cudaEventRecord(ev_, s), what);
        busy_ = true;
    }
    void wait(const char * what) {  // the host waits
        if (!busy_) return;
        staging_check(cudaEventSynchronize(ev_), what);
        busy_ = false;
    }
    template <class Poll>
    void wait(const char * what, Poll && poll) {  // the same, with other work in between
        if (!busy_) return;
        wait_event(ev_, what, std::forward<Poll>(poll));
        busy_ = false;
    }
    void settle() noexcept {  // for clean-up: waits, and an error is not reported
        if (busy_) (void)cudaEventSynchronize(ev_);
        busy_ = false;
    }
    bool done(const char * what) {
        if (!busy_) return true;
        const cudaError_t e = cudaEventQuery(ev_);
        if (e == cudaErrorNotReady) return false;
        staging_check(e, what);
        busy_ = false;
        return true;
    }
    void before(cudaStream_t s, const char * what) const {  // what s runs next waits; the host does not
        if (busy_) staging_check(cudaStreamWaitEvent(s, ev_, 0), what);
    }

  private:
    void release() noexcept {
        settle();
        if (ev_) (void)cudaEventDestroy(ev_);
        ev_ = nullptr;
    }
    cudaEvent_t ev_ = nullptr;
    unsigned flags_ = cudaEventDisableTiming;
    bool busy_ = false;
};

// Pinned host memory that only grows. Growing drops the old contents; no copy may be using them.
template <class T>
class PinnedArray {
  public:
    PinnedArray() = default;
    PinnedArray(PinnedArray && o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    PinnedArray & operator=(PinnedArray && o) noexcept {
        if (this != &o) { reset(); p_ = std::exchange(o.p_, nullptr); n_ = std::exchange(o.n_, 0); }
        return *this;
    }
    ~PinnedArray() { reset(); }

    T * data() const noexcept { return p_; }
    size_t size() const noexcept { return n_; }
    size_t bytes() const noexcept { return n_ * sizeof(T); }
    explicit operator bool() const noexcept { return p_ != nullptr; }
    void reset() noexcept {
        if (p_) (void)cudaFreeHost(p_);
        p_ = nullptr; n_ = 0;
    }
    bool try_reserve(size_t n) noexcept { return grow(n, true) == cudaSuccess; }
    T * reserve(size_t n, const char * what) { staging_check(grow(n, false), what); return p_; }

  private:
    cudaError_t grow(size_t n, bool quiet) noexcept {
        if (n <= n_) return cudaSuccess;
        reset();
        void * p = nullptr;
        const cudaError_t e = pin_host(&p, n * sizeof(T), quiet);
        if (e != cudaSuccess) return e;
        p_ = static_cast<T *>(p); n_ = n;
        return cudaSuccess;
    }
    T * p_ = nullptr;
    size_t n_ = 0;
};

// The host sleeps in a wait instead of spinning: for waits of milliseconds beside a busy CPU lane.
inline constexpr unsigned kSleepingWait = cudaEventBlockingSync | cudaEventDisableTiming;

// A pinned block and the fence of the last copy that used it.
template <class T, unsigned Flags = cudaEventDisableTiming>
struct StagedBlock {
    PinnedArray<T> host;
    CopyFence copied{Flags};  // destroyed first: waits for the copy before the memory goes

    StagedBlock() = default;
    StagedBlock(StagedBlock &&) noexcept = default;
    StagedBlock & operator=(StagedBlock && o) noexcept {
        copied.settle();
        host = std::move(o.host); copied = std::move(o.copied);
        return *this;
    }

    // The block for new contents: the last copy is done, and it holds at least n elements.
    T * take(size_t n, const char * what) { copied.wait(what); return host.reserve(n, what); }
    bool try_take(size_t n) noexcept { copied.settle(); return host.try_reserve(n) && copied.try_create(); }
    // For contents that stream s writes and the host has finished with: a block that is large enough is used again at once,
    // and s waits for the last copy instead of the host.
    T * take_on(size_t n, cudaStream_t s, const char * what) {
        if (host.size() < n) return take(n, what);
        copied.before(s, what);
        return host.data();
    }
    void reset() noexcept { copied.reset(); host.reset(); }
};

// Every block holds at least n elements, or all of them keep what they had.
template <class T, unsigned Flags, size_t N>
bool try_take_all(std::array<StagedBlock<T, Flags>, N> & blocks, size_t n) noexcept {
    std::array<StagedBlock<T, Flags>, N> larger;
    for (size_t i = 0; i < N; ++i)
        if (blocks[i].host.size() < n && !larger[i].try_take(n)) return false;
    for (size_t i = 0; i < N; ++i)
        if (larger[i].host) blocks[i] = std::move(larger[i]);
    for (auto & b : blocks)
        if (!b.try_take(n)) return false;  // the event, where a block has none yet
    return true;
}

// Copies between pageable host memory and the card through two pinned slots used in turn: while one slot is on the bus the
// host fills or empties the other.
class StripedCopy {
  public:
    bool try_init(size_t slot_bytes) noexcept {
        for (auto & s : slot_)
            if (!s.try_take(slot_bytes)) { reset(); return false; }
        return true;
    }
    void init(size_t slot_bytes, const char * what) { for (auto & s : slot_) (void)s.take(slot_bytes, what); }
    void reset() noexcept { for (auto & s : slot_) s.reset(); cur_ = 0; }
    explicit operator bool() const noexcept { return slot_[0].host && slot_[1].host; }
    size_t slot_bytes() const noexcept { return std::min(slot_[0].host.bytes(), slot_[1].host.bytes()); }

    // src may change when this returns; the copies run on s
    void upload(void * dst, const void * src, size_t bytes, cudaStream_t s, const char * what) {
        const size_t step = slot_bytes();
        for (size_t at = 0; at < bytes; at += step) {
            auto & b = next(what);
            const size_t n = std::min(step, bytes - at);
            std::memcpy(b.host.data(), static_cast<const char *>(src) + at, n);
            staging_check(cudaMemcpyAsync(static_cast<char *>(dst) + at, b.host.data(), n, cudaMemcpyHostToDevice, s), what);
            b.copied.record(s, what);
        }
    }
    // dst is complete when this returns. copy(to, from, n) moves a slot's bytes to dst.
    template <class Copy>
    void download(void * dst, const void * src, size_t bytes, cudaStream_t s, const char * what, Copy && copy) {
        const size_t step = slot_bytes();
        StagedBlock<char> * last = nullptr;
        size_t last_at = 0, last_n = 0;
        auto empty_last = [&] {
            if (!last) return;
            last->copied.wait(what);
            copy(static_cast<char *>(dst) + last_at, last->host.data(), last_n);
        };
        for (size_t at = 0; at < bytes; at += step) {
            auto & b = next(what);
            const size_t n = std::min(step, bytes - at);
            staging_check(cudaMemcpyAsync(b.host.data(), static_cast<const char *>(src) + at, n, cudaMemcpyDeviceToHost, s), what);
            b.copied.record(s, what);
            empty_last();
            last = &b; last_at = at; last_n = n;
        }
        empty_last();
    }
    void download(void * dst, const void * src, size_t bytes, cudaStream_t s, const char * what) {
        download(dst, src, bytes, s, what, [](char * to, const char * from, size_t n) { std::memcpy(to, from, n); });
    }

  private:
    StagedBlock<char> & next(const char * what) {
        auto & b = slot_[cur_];
        cur_ ^= 1u;
        b.copied.wait(what);
        return b;
    }
    std::array<StagedBlock<char>, 2> slot_;
    unsigned cur_ = 0;
};

// The host side of an input that every pass over a stream fills and copies. A pass returns while its copy is still queued behind
// the passes before it, so the next pass must not write over that memory. Two blocks are used in turn: the host fills one while
// the copy from the other is queued, and waits only when it gets two passes ahead of the card.
template <class T>
class StagePair {
  public:
    void reserve(size_t n, const char * what) { for (auto & b : slot_) (void)b.take(n, what); }
    void reset() noexcept { for (auto & b : slot_) b.reset(); }
    // Room for n elements of the next pass; valid until sent().
    T * next(size_t n, const char * what) { cur_ ^= 1u; return slot_[cur_].take(n, what); }
    // The copies out of the block from next() are queued on s.
    void sent(cudaStream_t s, const char * what) { slot_[cur_].copied.record(s, what); }

  private:
    std::array<StagedBlock<T>, 2> slot_;
    unsigned cur_ = 0;
};

// Token ids and first position of successive prompt chunks or decode steps, for engines whose kernels read both from the card.
class PassInputs {
  public:
    void reserve(size_t rows, const char * what) { stage_.reserve(rows + 1, what); }
    void reset() noexcept { stage_.reset(); }
    // ids may change when this returns; the copies run on s. d_pos: one 32-bit integer.
    void send(const uint32_t * ids, size_t n, uint32_t pos, void * d_ids, void * d_pos, cudaStream_t s, const char * what) {
        uint32_t * h = stage_.next(n + 1, what);
        h[0] = pos;
        std::memcpy(h + 1, ids, n * sizeof(uint32_t));
        staging_check(cudaMemcpyAsync(d_pos, h, sizeof(uint32_t), cudaMemcpyHostToDevice, s), what);
        staging_check(cudaMemcpyAsync(d_ids, h + 1, n * sizeof(uint32_t), cudaMemcpyHostToDevice, s), what);
        stage_.sent(s, what);
    }

  private:
    StagePair<uint32_t> stage_;
};

}  // namespace tqllm
