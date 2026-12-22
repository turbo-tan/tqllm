#pragma once
// Experts that are not in a bank reach the GPU in waves, through the two halves ("groups") of the bank's transient
// scratch: the next wave uploads while the current one computes (#332). No CUDA here; tests/staged_waves.cpp uses a mock.
#include <algorithm>
#include <cstddef>
#include <functional>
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
    // wave's half is free again.
    template <class Compute, class Between>
    void run(Compute && compute, Between && between) {
        begin();
        while (current_) {
            std::optional<Wave> next = stage_into(group_ ^ 1);
            compute(*current_, group_);
            bank_.release_transient_scratch(group_);
            staged_[group_] = false;
            between();
            current_ = std::move(next);
            group_ ^= 1;
        }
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

}  // namespace tqllm
