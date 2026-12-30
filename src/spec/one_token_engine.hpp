#pragma once
// The request loop of an engine that serves one request at a time and writes one token per step, without drafts: spec_begin
// reads the prompt and picks the first token, spec_advance adds it to the answer and runs it. The engine gives the five
// functions below; nothing here knows about a device. Pure C++: tests/one_token_engine.cpp.
#include "../engine/engine.hpp"
#include "token_sampling.hpp"

#include <chrono>
#include <random>
#include <stdexcept>
#include <utility>

namespace tqllm {

struct OneTokenEngine : Engine {
    bool incremental() const override { return true; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = t; sp_.top_p = top_p; sp_.top_k = top_k; sp_.presence = presence; sp_.seed = seed;
        rng_.seed(seed ? seed : std::random_device{}());
    }
    void set_penalties(float repeat, float frequency) override { sp_.repeat = repeat; sp_.frequency = frequency; }

    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        gen_ = Gen{};  // a request that fails here leaves nothing behind
        check_prompt(prompt);
        const auto t0 = Clock::now();
        read_prompt(prompt);
        Gen g;
        g.count = count; g.pos = prompt_base_pos() + uint32_t(prompt.size());
        g.tok = checked_pick({});
        g.done = count == 0;
        g.t1 = Clock::now();
        g.prefill_us = us(g.t1 - t0);
        gen_ = std::move(g);
    }
    bool spec_advance() override {
        if (gen_.done) return false;
        try {
            if (is_end(gen_.tok) && !ignore_eos_) { gen_.done = true; return false; }
            gen_.out.push_back(gen_.tok);
            if (gen_.out.size() >= gen_.count || gen_.pos + 1 >= context()) { gen_.done = true; return false; }
            run_token(gen_.tok, gen_.pos);
            ++gen_.pos;
            gen_.tok = checked_pick(gen_.out);
            ++gen_.steps;
            return true;
        } catch (...) {
            gen_ = Gen{};
            throw;
        }
    }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) {  // steps, drafted, accepted, decode microseconds, prefill microseconds
            stats[0] = gen_.steps; stats[1] = 0; stats[2] = 0;
            stats[3] = gen_.t1 == Clock::time_point{} ? 0 : us(Clock::now() - gen_.t1);
            stats[4] = gen_.prefill_us;
        }
        auto out = std::move(gen_.out);
        gen_ = Gen{};
        return out;
    }
    void spec_abort(int s) override { if (s == 0) gen_ = Gen{}; }
    const std::vector<uint32_t> & spec_tokens(int) const override { return gen_.out; }

protected:
    virtual uint32_t prompt_base_pos() const { return 0; }
    virtual void check_prompt(const std::vector<uint32_t> & prompt) const = 0;  // throws when the engine cannot take it
    virtual void read_prompt(const std::vector<uint32_t> & prompt) = 0;  // afterwards the logits are those of its last token
    virtual void run_token(uint32_t token, uint32_t pos) = 0;            // and here those of this token
    virtual uint32_t pick(const std::vector<uint32_t> & recent) = 0;     // from these logits, with sp_ and rng_
    virtual bool is_end(uint32_t token) const = 0;

    SamplingParams sp_;
    std::mt19937_64 rng_{0};

private:
    uint32_t checked_pick(const std::vector<uint32_t> & recent) {
        const uint32_t tok = pick(recent);
        if (tok >= vocab()) throw std::runtime_error("non-finite logits (argmax returned no valid token)");
        return tok;
    }
    using Clock = std::chrono::steady_clock;
    static uint64_t us(Clock::duration d) { return uint64_t(std::chrono::duration<double, std::micro>(d).count()); }
    struct Gen {
        uint32_t tok = 0, pos = 0, count = 0;
        std::vector<uint32_t> out;
        bool done = true;
        Clock::time_point t1;
        uint64_t prefill_us = 0, steps = 0;
    } gen_;
    bool ignore_eos_ = false;
};

}  // namespace tqllm
