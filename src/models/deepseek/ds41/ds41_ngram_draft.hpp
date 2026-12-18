#pragma once
// Session-aware n-gram drafter option (TQLLM_DS41_DRAFT) beside PR #233's SuffixCopy:
// combines per-request SuffixCopy(2) with a bounded 32K-token session SuffixCopy(3) and Inkling2SpecPolicy.
#include "spec_depth_policy.hpp"
#include "suffix_copy.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tqllm {

class Ds41NgramDrafter {
public:
    static constexpr size_t kMaxSessionTokens = 32768;

    void begin(const std::vector<uint32_t> & prompt, bool enabled) {
        local_.reset();
        if (session_.size() > kMaxSessionTokens) {
            const size_t keep = kMaxSessionTokens / 2;
            std::vector<uint32_t> tail(session_hist_.end() - long(keep), session_hist_.end());
            session_.reset();
            session_hist_.swap(tail);
            session_.append(session_hist_.data(), session_hist_.size());
        }
        if (enabled && !prompt.empty()) local_.append(prompt.data(), prompt.size());
        policy_.next_request(0);
    }

    void observe_token(uint32_t tok) {
        local_.append(tok);
        append_session(&tok, 1);
    }

    void observe_committed(const uint32_t * toks, size_t n) {
        if (!n) return;
        local_.append(toks, n);
        append_session(toks, n);
    }

    std::vector<uint32_t> propose(int room) {
        if (room <= 0) return {};
        auto dr = local_.propose(room);
        const int lm = local_.last_match();
        if (!dr.empty()) {
            const int cap = (lm >= 5) ? room : (lm >= 3 ? std::min(room, lm + 3) : std::min(room, 3));
            if (int(dr.size()) > cap) dr.resize(size_t(cap));
            if (lm >= 3 || policy_.next(room + 1) > 0) return dr;
            return {};
        }
        if (policy_.next(room + 1) <= 0) return {};
        return session_.propose(std::min(room, 8));
    }

    void record_step(bool speculative, int drafted, int accepted, double secs) {
        const double t = secs > 0.4 ? -1.0 : secs;
        if (speculative) policy_.spec_done(accepted, drafted, t);
        else policy_.plain_done(t);
    }

private:
    void append_session(const uint32_t * toks, size_t n) {
        session_.append(toks, n);
        session_hist_.insert(session_hist_.end(), toks, toks + n);
    }

    SuffixCopy local_{SuffixCopyOptions{2, 2, 64, 64}};
    SuffixCopy session_{SuffixCopyOptions{3, 3, 64, 64}};
    std::vector<uint32_t> session_hist_;
    Inkling2SpecPolicy policy_{0};
};

}  // namespace tqllm
