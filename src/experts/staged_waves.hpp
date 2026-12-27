#pragma once
// Experts that are not in a bank reach the GPU in waves, through the two halves ("groups") of the bank's transient
// scratch: the next wave uploads while the current one computes (#332). No CUDA here; tests/staged_waves.cpp uses a mock.
#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace tqllm {

// Bank: wait_transient_scratch(group), release_transient_scratch(group).
template <class Bank, class Wave>
class StagedWaves {
public:
    // Uploads the next wave into `group`; none when no wave is left.
    using Stage = std::function<std::optional<Wave>(int group)>;

    StagedWaves(Bank & bank, Stage stage, int first_group = 0) : bank_(bank), stage_(std::move(stage)), group_(first_group & 1) {}
    StagedWaves(const StagedWaves &) = delete;
    StagedWaves & operator=(const StagedWaves &) = delete;
    // A wave that was uploaded and never computed gives its half back.
    ~StagedWaves() {
        try { drop(); } catch (...) {}
    }

    // Gives up the waves that are left.
    void drop() {
        begun_ = true;
        current_.reset();
        for (int g = 0; g < 2; ++g) {
            if (!std::exchange(staged_[g], false)) continue;
            bank_.wait_transient_scratch(g);
            bank_.release_transient_scratch(g);
        }
    }

    // Uploads the first wave, so that it travels while the caller computes something else.
    void begin() {
        if (begun_) return;
        begun_ = true;
        current_ = stage_into(group_);
    }
    // compute(wave, group) puts wait_transient_scratch(group) before its first read of the wave. between() runs after a
    // wave's half is free again. When `stage_ready()` is false (e.g. next wave would block on background NVMe I/O),
    // compute + release + between run FIRST so GPU compute and resident work overlap the blocking stage wait.
    template <class Compute, class Between, class StageReady>
    void run(Compute && compute, Between && between, StageReady && stage_ready) {
        begin();
        while (current_) {
            std::optional<Wave> next;
            const bool prefetched = stage_ready();
            if (prefetched) next = stage_into(group_ ^ 1);
            compute(*current_, group_);
            bank_.release_transient_scratch(group_);
            staged_[group_] = false;
            between();
            if (!prefetched) next = stage_into(group_ ^ 1);
            current_ = std::move(next);
            group_ ^= 1;
        }
    }
    template <class Compute, class Between>
    void run(Compute && compute, Between && between) {
        run(std::forward<Compute>(compute), std::forward<Between>(between), [] { return true; });
    }
    template <class Compute> void run(Compute && compute) { run(std::forward<Compute>(compute), [] {}); }
    // The half that was used longest ago: where a following set of waves starts.
    int next_group() const noexcept { return group_; }

private:
    std::optional<Wave> stage_into(int group) {
        auto wave = stage_(group);
        if (wave) staged_[group] = true;
        return wave;
    }
    Bank & bank_;
    Stage stage_;
    std::optional<Wave> current_;
    int group_ = 0;
    bool staged_[2] = {false, false}, begun_ = false;
};

// A wave of whole experts: slots[i] of the scratch holds ids[i].
template <class Bank>
struct ExpertWave {
    typename Bank::TransientScratchBatch batch{};
    std::vector<int> ids, slots;
    void place() {
        slots.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) slots[i] = batch.slot_base + int(i);
    }
};

// Uploads up to `limit` experts of the list from position `at` on and moves `at` behind them.
template <class Bank, class Wave>
bool stage_expert_wave(Bank & bank, int layer, const std::vector<int> & ids, const std::vector<const char *> & blocks,
                       int limit, int group, size_t & at, Wave & out) {
    if (at >= ids.size() || limit <= 0) return false;
    const auto from = std::ptrdiff_t(at), to = std::ptrdiff_t(std::min(ids.size(), at + size_t(limit)));
    out.ids.assign(ids.begin() + from, ids.begin() + to);
    out.batch = bank.stage_transient_scratch(layer, out.ids, std::vector<const char *>(blocks.begin() + from, blocks.begin() + to), group);
    out.place();
    at = size_t(to);
    return true;
}

// Minimum available host RAM required to pin double-buffered NVMe staging of `buf_bytes` per buffer
// without encroaching on `reserve_bytes`. Scales the safety cushion with min(buf_bytes, reserve_bytes / 16)
// so tight-RAM hosts with a multi-GiB reserve still accept smaller fallback rings (e.g. scr_half).
inline size_t nvme_stage_ring_min_avail_ram(size_t buf_bytes, size_t reserve_bytes) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    const size_t slack = reserve_bytes > 0 ? std::min(buf_bytes, reserve_bytes / 16u) : (buf_bytes / 2u);
    if (buf_bytes > kMax / 2u) return kMax;
    const size_t two_buf = 2u * buf_bytes;
    if (reserve_bytes > kMax - two_buf) return kMax;
    const size_t sum = reserve_bytes + two_buf;
    return slack > kMax - sum ? kMax : (sum + slack);
}

struct BalancedWave {
    size_t begin = 0;
    size_t count = 0;
    int slot = 0;  // alternating 0 / 1 ring buffer slot
};

// Partition `count` NVMe-cold experts into alternating ring slots [0, 1] of size <= `max_wave`.
// When `prime_first > 0 && prime_first < max_wave && count > prime_first`, emits a smaller Wave 0
// of `prime_first` experts so the GPU starts computing sooner when no RAM-resident waves are ready
// to overlap a full first NVMe wave. When `tail_last > 0 && tail_last < max_wave && rem > max_wave`,
// reserves a smaller final wave of `tail_last` experts so less H2D+GPU work stays exposed after the
// last NVMe read completes. Interior experts are split evenly (diff <= 1) to avoid 1-expert stragglers.
inline std::vector<BalancedWave> plan_balanced_nvme_waves(size_t count, size_t max_wave,
                                                          size_t prime_first = 0,
                                                          size_t tail_last = 0) {
    std::vector<BalancedWave> out;
    if (count == 0 || max_wave == 0) return out;
    const size_t est = (count - 1u) / max_wave + 1u;
    if (est < std::numeric_limits<size_t>::max() - 2u) out.reserve(est + 2u);
    int slot = 0;
    size_t off = 0;
    if (prime_first > 0 && prime_first < max_wave && count > prime_first) {
        out.push_back({0u, prime_first, slot});
        slot ^= 1;
        off = prime_first;
    }
    const size_t rem = count - off;
    if (rem > 0) {
        const size_t tail = (tail_last > 0 && tail_last < max_wave && rem > max_wave) ? tail_last : 0u;
        const size_t body = rem - tail;
        const size_t n_w = (body - 1u) / max_wave + 1u;
        const size_t q = body / n_w;
        const size_t r = body % n_w;
        for (size_t wi = 0; wi < n_w; ++wi) {
            const size_t cnt = q + (wi < r ? 1u : 0u);
            out.push_back({off, cnt, slot});
            slot ^= 1;
            off += cnt;
        }
        if (tail > 0) out.push_back({off, tail, slot});
    }
    return out;
}

}  // namespace tqllm
