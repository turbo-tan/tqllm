#pragma once
// Conversations the Qwen4 Metal engine keeps between requests (rules: qwen4_turns.hpp). The live one's K/V rows stay in the
// model; its kept positions hold the recurrent, table and drafter state there. A request of another conversation parks the
// live one: its buffers move out of the model without a copy, as long as the memory plan has room, and move back later.
#include "qwen4.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_turns.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace tqllm::mlx_backend {
class Qwen4TurnStore {
public:
    // parked: conversations kept beside the live one at most (0: none)
    Qwen4TurnStore(Qwen4& model, Qwen4DFlash2* drafter, uint32_t im_start, size_t parked, int chunk)
        : model_(model), drafter_(drafter), im_start_(im_start), max_parked_(parked), chunk_(chunk) {}

    uint32_t im_start() const { return im_start_; }
    bool live() const { return !live_.at.empty(); }
    size_t parked() const { return parked_.size(); }
    // prompt tokens a request with this prompt would reuse
    uint32_t reuse(const std::vector<uint32_t>& prompt) const { return find(prompt).at; }
    uint32_t reuse_live(const std::vector<uint32_t>& prompt) const { return live_.reach(prompt).second; }

    // Puts the model and the drafter at the deepest kept position of `prompt` and returns it. 0: nothing to resume, and the
    // caller resets the model (its K/V buffers are free to use). rows: K/V rows the request may need.
    uint32_t resume(const std::vector<uint32_t>& prompt, int rows) {
        const Hit hit = find(prompt);
        if (hit.at && hit.chat < 0 && (max_parked_ == 0 || live_.at.back() - hit.at < kQwen4ForkRows)) {
            rewind(hit.point);
            return hit.at;
        }
        Chat next;
        if (hit.at && hit.chat >= 0) {
            next = std::move(parked_[size_t(hit.chat)]);
            parked_.erase(parked_.begin() + hit.chat);
        }
        if (live()) {
            // a request that leaves the live conversation early works on a copy of it (rows are copied at the first write)
            if (hit.at && hit.chat < 0) next = live_;
            park_live();
            if (hit.at && hit.chat < 0) next.rows = parked_.back().rows;
        }
        make_room(rows);
        if (hit.at) adopt(std::move(next), hit.point);
        return hit.at;
    }
    // keeps the state at position `at` == the model's position, a boundary of `prompt`
    void keep(const std::vector<uint32_t>& prompt, uint32_t at) {
        if (!model_.index_ready(int(at))) return;
        live_.tokens.assign(prompt.begin(), prompt.begin() + std::min<size_t>(prompt.size(), size_t(at) + 2));
        live_.at.push_back(at);
        live_.points.push_back({model_.turn_point(), drafter_ ? drafter_->keep() : Qwen4DFlash2::Kept{}});
        const auto stay = qwen4_kept_positions(live_.at);
        for (size_t i = live_.at.size(); i-- > 0;)
            if (std::find(stay.begin(), stay.end(), live_.at[i]) == stay.end()) live_.points.erase(live_.points.begin() + long(i));
        live_.at = stay;
    }
    void drop_live() { live_ = {}; }
    void drop_all() { live_ = {}; parked_.clear(); }

private:
    struct Point { Qwen4::Snapshot target; Qwen4DFlash2::Kept drafter; };
    struct Chat {
        std::vector<uint32_t> tokens, at;
        std::vector<Point> points;  // one per position in `at`
        Qwen4::Parked rows;         // empty for the live conversation
        std::pair<int, uint32_t> reach(const std::vector<uint32_t>& prompt) const {
            const size_t n = std::min(tokens.size(), prompt.size());
            const size_t common = size_t(std::mismatch(tokens.begin(), tokens.begin() + long(n), prompt.begin()).first - tokens.begin());
            const int i = qwen4_resume_point(at, tokens.size(), common);
            return {i, i < 0 ? 0 : at[size_t(i)]};
        }
    };
    struct Hit { int chat = -1, point = -1; uint32_t at = 0; };  // chat -1: the live one
    Hit find(const std::vector<uint32_t>& prompt) const {
        auto [point, at] = live_.reach(prompt);
        Hit best{-1, point, at};
        for (size_t c = 0; c < parked_.size(); ++c) {
            const auto [p, a] = parked_[c].reach(prompt);
            if (a > best.at) best = {int(c), p, a};
        }
        return best;
    }
    void park_live() {
        if (max_parked_ > 0) {
            live_.rows = model_.park();
            parked_.push_back(std::move(live_));
        }
        live_ = {};
    }
    // oldest first, until the request's rows fit beside what stays
    void make_room(int rows) {
        bool freed = false;
        while (!parked_.empty() && (parked_.size() > max_parked_ || model_.choose_kv_format(rows, chunk_) != KvTier::Bf16)) {
            parked_.erase(parked_.begin());
            mlx::core::clear_cache();
            freed = true;
        }
        if (freed) std::fprintf(stderr, "tqserve: turn reuse: %zu parked conversations stay beside a request of %d rows\n", parked_.size(), rows);
    }
    void adopt(Chat chat, int point) {
        model_.unpark(std::move(chat.rows));
        chat.rows = {};
        live_ = std::move(chat);
        rewind(point);
    }
    void rewind(int point) {
        const size_t n = size_t(point) + 1;
        live_.at.resize(n);
        live_.points.erase(live_.points.begin() + long(n), live_.points.end());
        live_.tokens.resize(std::min<size_t>(live_.tokens.size(), size_t(live_.at.back()) + 2));
        model_.restore(live_.points.back().target);
        if (drafter_) drafter_->restore(live_.points.back().drafter);
    }

    Qwen4& model_;
    Qwen4DFlash2* drafter_;
    uint32_t im_start_;
    size_t max_parked_;
    int chunk_;
    Chat live_;
    std::vector<Chat> parked_;  // oldest first
};
}  // namespace tqllm::mlx_backend
