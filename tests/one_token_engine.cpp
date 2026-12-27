// The request loop of the engines that write one token per step (gemma4, nanbeige4, nemotron_h), no GPU: a fake model runs
// whole requests and the test says what comes out at a limit, a stop token, with penalties, after a cancel and in the
// request after it. SharedLoop is src/spec/one_token_engine.hpp; OldLoop is a copy of what gemma4_engine.cpp had before it
// (the other two were the same but for the kept prompt, which nemotron_h does not have). Both must do the same.
#include "../src/spec/one_token_engine.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tqllm;
using Ids = std::vector<uint32_t>;

namespace {
int failures = 0;
void expect(bool ok, const std::string & what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; }
}

constexpr uint32_t kEos = 15, kVocab = 16, kContext = 64;

// The model: the 16 logits follow from the last token and its position; position 40 wants the stop token.
struct FakeModel {
    std::vector<std::pair<uint32_t, uint32_t>> ran;  // token, position of every row
    float logits[kVocab] = {};
    void forward(const uint32_t * ids, int n, uint32_t pos) {
        for (int i = 0; i < n; ++i) ran.push_back({ids[i], pos + uint32_t(i)});
        const uint32_t last = ids[n - 1], at = pos + uint32_t(n) - 1;
        for (uint32_t t = 0; t < kVocab; ++t) logits[t] = float((t * 7 + last * 3 + at) % 15) * 0.5f;
        logits[kEos] = at >= 40 ? 100.f : -100.f;
    }
    uint32_t pick(const SamplingParams & sp, const Ids & recent, std::mt19937_64 & rng) const {
        uint32_t ids[kVocab];
        for (uint32_t t = 0; t < kVocab; ++t) ids[t] = t;
        SamplingParams s = sp;
        if (s.temperature <= 0.f) { s.temperature = 1.f; s.top_k = 1; }  // greedy: the best one after the penalties
        return draw(top_dist(logits, ids, s, recent), rng);
    }
};

struct OldLoop final : Engine {
    FakeModel model;
    uint32_t context_ = kContext;
    Ids cached_;
    struct GenState {
        uint32_t tok = 0;
        uint32_t pos = 0;
        uint32_t count = 0;
        std::vector<uint32_t> out;
        bool done = true;
        std::chrono::steady_clock::time_point t1;
        uint64_t prefill_us = 0;
        uint64_t steps = 0;
    } gen_;
    SamplingParams sp_;
    bool ignore_eos_ = false;
    std::mt19937_64 rng_{0};

    void run_chunks(const uint32_t * ids, int n, uint32_t pos, bool) { model.forward(ids, n, pos); }
    void forward(const uint32_t * ids, int n, uint32_t pos, bool) { model.forward(ids, n, pos); }
    uint32_t pick_token(const Ids & recent) { return model.pick(sp_, recent, rng_); }

    bool incremental() const override { return true; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void set_sampling(float t, float top_p, int top_k, uint64_t seed, float presence) override {
        sp_.temperature = t;
        sp_.top_p = top_p;
        sp_.top_k = top_k;
        sp_.presence = presence;
        sp_.seed = seed;
        rng_.seed(seed ? seed : std::random_device{}());
    }
    void set_penalties(float repeat, float frequency) override {
        sp_.repeat = repeat;
        sp_.frequency = frequency;
    }
    uint32_t prefix_reuse(int, const std::vector<uint32_t> & p) const override {
        size_t i = 0;
        while (i < cached_.size() && i + 1 < p.size() && cached_[i] == p[i]) {
            ++i;
        }
        return static_cast<uint32_t>(i);
    }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty()) {
            throw std::runtime_error("empty prompt");
        }
        if (prompt.size() + 1 >= context_) {
            throw std::runtime_error("prompt exceeds context capacity");
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t keep = prefix_reuse(0, prompt);
        cached_.resize(keep);
        run_chunks(prompt.data() + keep, static_cast<int>(prompt.size() - keep), keep, true);
        cached_.insert(cached_.end(), prompt.begin() + keep, prompt.end());

        gen_ = GenState{};
        gen_.count = count;
        gen_.pos = static_cast<uint32_t>(prompt.size());
        gen_.done = (count == 0);
        gen_.tok = pick_token({});
        gen_.t1 = std::chrono::steady_clock::now();
        gen_.prefill_us = static_cast<uint64_t>(
            std::chrono::duration<double, std::micro>(gen_.t1 - t0).count());
    }
    bool spec_advance() override {
        if (gen_.done) {
            return false;
        }
        if (gen_.tok == kEos && !ignore_eos_) {
            gen_.done = true;
            return false;
        }
        gen_.out.push_back(gen_.tok);
        if (gen_.out.size() >= gen_.count || gen_.pos + 1 >= context_) {
            gen_.done = true;
            return false;
        }
        forward(&gen_.tok, 1, gen_.pos, true);
        cached_.push_back(gen_.tok);
        ++gen_.pos;
        gen_.tok = pick_token(gen_.out);
        ++gen_.steps;
        return true;
    }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) {
            stats[0] = gen_.steps;
            stats[1] = 0;
            stats[2] = 0;
            stats[3] = static_cast<uint64_t>(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - gen_.t1).count());
            stats[4] = gen_.prefill_us;
        }
        auto out = std::move(gen_.out);
        gen_ = GenState{};
        return out;
    }
    const std::vector<uint32_t> & spec_tokens(int) const override { return gen_.out; }

    void synchronize() override {}
    uint32_t layers() const override { return 1; }
    uint32_t hidden() const override { return 1; }
    uint32_t vocab() const override { return kVocab; }
    uint32_t eos() const override { return kEos; }
    uint32_t context() const override { return context_; }
};

struct SharedLoop final : OneTokenEngine {
    FakeModel model;
    Ids cached_;
    bool fail_read = false, fail_run = false, fail_pick = false;
    uint32_t prefix_reuse(int, const Ids & p) const override {
        size_t i = 0;
        while (i < cached_.size() && i + 1 < p.size() && cached_[i] == p[i]) ++i;
        return uint32_t(i);
    }
    void check_prompt(const Ids & prompt) const override {
        if (prompt.empty()) throw std::runtime_error("empty prompt");
        if (prompt.size() + 1 >= kContext) throw std::runtime_error("prompt exceeds context capacity");
    }
    void read_prompt(const Ids & prompt) override {
        const uint32_t keep = prefix_reuse(0, prompt);
        cached_.resize(keep);
        if (fail_read) throw std::runtime_error("read failed");
        cached_ = prompt;
        model.forward(prompt.data() + keep, int(prompt.size() - keep), keep);
    }
    void run_token(uint32_t token, uint32_t pos) override {
        if (fail_run) throw std::runtime_error("run failed");
        model.forward(&token, 1, pos);
        cached_.push_back(token);
    }
    uint32_t pick(const Ids & recent) override {
        if (fail_pick) throw std::runtime_error("pick failed");
        return model.pick(sp_, recent, rng_);
    }
    bool is_end(uint32_t token) const override { return token == kEos; }

    void synchronize() override {}
    uint32_t layers() const override { return 1; }
    uint32_t hidden() const override { return 1; }
    uint32_t vocab() const override { return kVocab; }
    uint32_t eos() const override { return kEos; }
    uint32_t context() const override { return kContext; }
};

struct Answer {
    Ids out;
    uint64_t steps = 0;
    bool operator==(const Answer & o) const { return out == o.out && steps == o.steps; }
};
Answer finish(Engine & e) {
    uint64_t st[5] = {9, 9, 9, 9, 9};
    Answer a;
    a.out = e.spec_finish(st);
    a.steps = st[0];
    expect(st[1] == 0 && st[2] == 0, "no drafts are reported");
    return a;
}
Answer ask(Engine & e, const Ids & prompt, uint32_t count) {
    e.spec_begin(prompt, count, 0);
    expect(e.spec_tokens(0).empty(), "the first token is not shown before the first step");
    while (e.spec_advance()) {}
    expect(!e.spec_advance(), "a finished request stays finished");
    return finish(e);
}

const Ids kPrompt{3, 1, 4, 1, 5};

template <class E> void behaviour(const std::string & name) {
    const auto say = [&](const char * what) { return name + ": " + what; };
    Answer plain;
    {  // the limit: exactly count tokens, one forward fewer, and rows at the right positions
        E e;
        plain = ask(e, kPrompt, 8);
        expect(plain.out.size() == 8 && plain.steps == 7, say("stops at the limit"));
        bool rows = e.model.ran.size() == kPrompt.size() + 7;
        for (size_t i = 0; rows && i < e.model.ran.size(); ++i)
            rows = e.model.ran[i] == std::pair<uint32_t, uint32_t>(i < 5 ? kPrompt[i] : plain.out[i - 5], uint32_t(i));
        expect(rows, say("every token is run once, at its own position"));
        expect(finish(e).out.empty(), say("a second finish has nothing"));
        expect(ask(e, kPrompt, 0) == Answer{}, say("a limit of 0 gives nothing"));
        expect(e.generate_spec(kPrompt, 8, 0, nullptr) == plain.out, say("generate_spec is begin, all steps, finish"));
        expect(ask(e, kPrompt, 1).out == Ids{plain.out[0]}, say("a limit of 1 gives the first token"));
    }
    {  // the stop token is not part of the answer; with ignore_eos the answer goes on to the limit or the context
        E e;
        const Answer a = ask(e, kPrompt, 60);
        expect(a.out.size() == 36 && a.out.back() != kEos && a.steps == 36, say("ends before the stop token"));
        e.set_ignore_eos(true);
        const Answer b = ask(e, kPrompt, 50), c = ask(e, kPrompt, 1000);
        expect(b.out.size() == 50 && b.out[36] == kEos && Ids(b.out.begin(), b.out.begin() + 36) == a.out, say("ignore_eos writes on"));
        expect(c.out.size() == kContext - kPrompt.size(), say("ends when the context is full"));
        e.set_ignore_eos(false);
        expect(ask(e, kPrompt, 60) == a, say("ignore_eos off again"));
    }
    {  // penalties count the output only, and stay until they are changed
        E e;
        e.set_penalties(1.f, 50.f);
        const Answer a = ask(e, kPrompt, 8);
        Ids sorted = a.out;
        std::sort(sorted.begin(), sorted.end());
        expect(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), say("a strong frequency penalty allows no repeat"));
        expect(a.out[0] == plain.out[0] && a.out != plain.out, say("the prompt is not penalised, the output is"));
        e.set_penalties(1.f, 0.f);
        expect(ask(e, kPrompt, 8) == plain, say("penalties off again"));
        e.set_sampling(0.f, 1.f, 0, 0, 50.f);
        expect(ask(e, kPrompt, 8).out == a.out, say("presence works the same way"));
        e.set_sampling(0.f, 1.f, 0, 0, 0.f);
        e.set_penalties(1.7f, 0.f);
        expect(ask(e, kPrompt, 8).out != plain.out, say("the repeat penalty changes the answer"));
    }
    {  // sampling: the seed decides, and the draws go on from request to request until it is set again
        E e, f;
        e.set_sampling(0.9f, 0.95f, 8, 7, 0.f);
        f.set_sampling(0.9f, 0.95f, 8, 7, 0.f);
        const Answer a = ask(e, kPrompt, 20);
        expect(a == ask(f, kPrompt, 20) && a.out != plain.out, say("one seed, one answer"));
        expect(ask(e, kPrompt, 20) == ask(f, kPrompt, 20), say("the next request goes on with the same draws"));
        e.set_sampling(0.9f, 0.95f, 8, 7, 0.f);
        expect(ask(e, kPrompt, 20) == a, say("setting the seed again repeats the answer"));
        e.set_sampling(0.9f, 0.95f, 8, 8, 0.f);
        expect(ask(e, kPrompt, 20).out != a.out, say("another seed, another answer"));
    }
    for (const bool abort : {false, true}) {  // a cancel in the middle, then the next request; the server calls either one
        E e;
        e.spec_begin(kPrompt, 8, 0);
        for (int i = 0; i < 3; ++i) expect(e.spec_advance(), say("three steps"));
        expect(e.spec_tokens(0) == Ids(plain.out.begin(), plain.out.begin() + 3), say("the tokens so far can be read"));
        if (abort) e.spec_abort(0);
        else expect(finish(e).out == Ids(plain.out.begin(), plain.out.begin() + 3), say("finish in the middle gives the tokens so far"));
        const size_t before = e.model.ran.size();
        Ids next = kPrompt;
        next.insert(next.end(), {plain.out[0], plain.out[1], 9, 2});
        E fresh;
        expect(ask(e, next, 8) == ask(fresh, next, 8), say("the request after a cancel is as on a fresh engine"));
        expect(e.model.ran[before] == std::pair<uint32_t, uint32_t>(9, 7), say("it reads on after the shared beginning"));
    }
    {  // a refused prompt leaves the engine usable
        E e;
        int refused = 0;
        for (const Ids & p : {Ids{}, Ids(kContext - 1, 1)}) {
            try { e.spec_begin(p, 4, 0); } catch (const std::runtime_error &) { ++refused; }
        }
        expect(refused == 2 && e.model.ran.empty(), say("an empty and a too long prompt are refused before any work"));
        expect(ask(e, kPrompt, 8) == plain, say("the request after a refused one"));
    }
}

// An aborted request, and one whose spec_begin or spec_advance fails, leave nothing of themselves or of the request before them.
void nothing_left() {
    const auto empty = [](SharedLoop & e, const std::string & what) {
        expect(e.spec_tokens(0).empty(), what + ": no tokens");
        const size_t rows = e.model.ran.size();
        expect(!e.spec_advance() && e.model.ran.size() == rows, what + ": nothing goes on");
        uint64_t st[5] = {9, 9, 9, 9, 9};
        expect(e.spec_finish(st).empty() && st[0] == 0 && st[1] == 0 && st[2] == 0 && st[3] == 0 && st[4] == 0,
               what + ": finish has nothing");
    };
    const auto begun = [](SharedLoop & e) {
        e.spec_begin(kPrompt, 8, 0);
        for (int i = 0; i < 3; ++i) e.spec_advance();
    };
    SharedLoop fresh;
    empty(fresh, "before any request");
    const Answer plain = ask(fresh, kPrompt, 8);
    empty(fresh, "after a finished request");
    {
        SharedLoop e;
        begun(e);
        e.spec_abort(0);
        empty(e, "after spec_abort");
        expect(ask(e, kPrompt, 8) == plain, "the request after spec_abort");
    }
    for (const int bad : {-1, 1}) {
        SharedLoop e;
        begun(e);
        e.spec_abort(bad);
        expect(e.spec_tokens(0) == Ids(plain.out.begin(), plain.out.begin() + 3),
               "spec_abort(" + std::to_string(bad) + "): slot 0 keeps its tokens");
        while (e.spec_advance()) {}
        expect(finish(e) == plain, "spec_abort(" + std::to_string(bad) + "): slot 0 finishes normally");
    }
    for (bool SharedLoop::*fail : {&SharedLoop::fail_read, &SharedLoop::fail_pick}) {
        const std::string what = fail == &SharedLoop::fail_read ? "after a failed read" : "after a failed pick";
        SharedLoop e;
        begun(e);
        e.*fail = true;
        bool threw = false;
        try { e.spec_begin(kPrompt, 8, 0); } catch (const std::runtime_error &) { threw = true; }
        expect(threw, what + ": the error is passed on");
        e.*fail = false;
        empty(e, what);
        expect(ask(e, kPrompt, 8) == plain, what + ": the next request");
    }
    for (bool SharedLoop::*fail : {&SharedLoop::fail_run, &SharedLoop::fail_pick}) {
        const std::string what = fail == &SharedLoop::fail_run ? "after a failed run_token" : "after a failed advance pick";
        SharedLoop e;
        begun(e);
        e.*fail = true;
        bool threw = false;
        try { e.spec_advance(); } catch (const std::runtime_error &) { threw = true; }
        expect(threw, what + ": the error is passed on");
        e.*fail = false;
        empty(e, what);
        expect(ask(e, kPrompt, 8) == plain, what + ": the next request");
    }
}

// The default Engine::generate_spec on an engine that counts its slot as busy from spec_begin to spec_finish / spec_abort.
struct BusyEngine final : Engine {
    enum Fail { none, begin, advance, finish } fail = none;
    int slots_ = 1, left = 0;
    bool busy = false, abort_throws = false;
    std::vector<int> aborted;
    int slots() const override { return slots_; }
    void spec_begin(const Ids & prompt, uint32_t count, int) override {
        busy = true;
        if (fail == begin || prompt.empty()) throw std::runtime_error("begin failed");
        left = int(count);
    }
    bool spec_advance() override {
        if (fail == advance) throw std::runtime_error("advance failed");
        return --left > 0;
    }
    void spec_abort(int s) override {
        aborted.push_back(s);
        busy = false;
        if (abort_throws) throw std::runtime_error("abort failed");
    }
    Ids spec_finish(uint64_t *) override {
        if (fail == finish) throw std::runtime_error("finish failed");
        busy = false;
        return {7};
    }

    void synchronize() override {}
    uint32_t layers() const override { return 1; }
    uint32_t hidden() const override { return 1; }
    uint32_t vocab() const override { return kVocab; }
    uint32_t eos() const override { return kEos; }
    uint32_t context() const override { return kContext; }
};
void default_generate_spec() {
    const auto error = [](BusyEngine & e) -> std::string {
        try { e.generate_spec(kPrompt, 4, 0, nullptr); } catch (const std::runtime_error & x) { return x.what(); }
        return "";
    };
    {
        BusyEngine e;
        expect(e.generate_spec(kPrompt, 4, 0, nullptr) == Ids{7} && e.aborted.empty() && !e.busy, "generate_spec: a good request is not aborted");
    }
    for (const auto fail : {BusyEngine::begin, BusyEngine::advance, BusyEngine::finish}) for (const bool abort_throws : {false, true}) {
        const std::string name = fail == BusyEngine::begin   ? "begin failed"
                               : fail == BusyEngine::advance ? "advance failed"
                                                             : "finish failed";
        BusyEngine e;
        e.fail = fail;
        e.abort_throws = abort_throws;
        expect(error(e) == name, "generate_spec: the caller sees \"" + name + "\"");
        expect(!e.busy && e.aborted == std::vector<int>{0}, "generate_spec: " + name + ": the slot is free again");
    }
    for (const auto fail : {BusyEngine::begin, BusyEngine::finish}) {
        BusyEngine e;
        e.slots_ = 2;
        e.fail = fail;
        const std::string name = fail == BusyEngine::begin ? "begin failed" : "finish failed";
        expect(error(e) == name && e.aborted.empty(), "generate_spec: with several slots no other request is aborted");
    }
}

// Both loops over many settings, three requests each on one engine: the same tokens, steps and rows.
void same_answers() {
    std::mt19937_64 rng(5);
    for (int n = 0; n < 500; ++n) {
        OldLoop a;
        SharedLoop b;
        const float t = rng() % 3 ? 0.8f : 0.f, repeat = rng() % 2 ? 1.f : 1.3f, freq = rng() % 2 ? 0.f : 0.7f;
        const uint64_t seed = 1 + rng() % 1000;
        for (Engine * e : {static_cast<Engine *>(&a), static_cast<Engine *>(&b)}) {
            e->set_sampling(t, 0.9f, 8, seed, 0.f);
            e->set_penalties(repeat, freq);
            e->set_ignore_eos(n % 2 != 0);
        }
        Ids prompt;
        for (int turn = 0; turn < 3; ++turn) {
            for (int i = 1 + int(rng() % 12); i > 0; --i) prompt.push_back(uint32_t(rng() % kEos));
            const uint32_t count = uint32_t(rng() % 40);
            const Answer x = ask(a, prompt, count), y = ask(b, prompt, count);
            expect(x == y && a.model.ran == b.model.ran,
                   "run " + std::to_string(n) + " turn " + std::to_string(turn) + ": both loops do the same");
        }
    }
}

void checked_argmax_guard() {
    struct BadArgmaxEngine final : OneTokenEngine {
        uint32_t first_pick = 0;
        uint32_t next_pick = 0;
        int pick_calls = 0;
        int run_calls = 0;
        uint32_t vocab_ = kVocab;
        void check_prompt(const Ids &) const override {}
        void read_prompt(const Ids &) override {}
        void run_token(uint32_t, uint32_t) override { ++run_calls; }
        uint32_t pick(const Ids &) override { return ++pick_calls == 1 ? first_pick : next_pick; }
        bool is_end(uint32_t token) const override { return token == kEos; }
        void synchronize() override {}
        uint32_t layers() const override { return 1; }
        uint32_t hidden() const override { return 1; }
        uint32_t vocab() const override { return vocab_; }
        uint32_t eos() const override { return kEos; }
        uint32_t context() const override { return kContext; }
    };

    // Valid boundary tokens (0 and vocab - 1) pass through OneTokenEngine::spec_begin / spec_advance.
    for (uint32_t good : {0u, kVocab - 1u}) {
        BadArgmaxEngine e;
        e.set_ignore_eos(true);
        e.first_pick = good;
        e.spec_begin({1u, 2u}, 1, 0);
        expect(!e.spec_advance() && e.spec_tokens(0) == Ids{good},
               "OneTokenEngine accepts valid boundary token " + std::to_string(good));
    }

    // Out-of-range tokens (vocab, Qwen2 0xffffffffu, Nanbeige INT_MAX) and zero vocab are rejected by
    // OneTokenEngine itself, leaving gen_.done == true so spec_advance() emits nothing.
    struct BadCase { uint32_t tok; uint32_t vocab; const char * what; };
    for (const BadCase c : {
             BadCase{kVocab, kVocab, "id == vocab"},
             BadCase{0xffffffffu, kVocab, "0xffffffffu empty marker"},
             BadCase{uint32_t(INT_MAX), kVocab, "INT_MAX empty marker"},
             BadCase{0u, 0u, "zero vocab"},
         }) {
        BadArgmaxEngine e;
        e.first_pick = c.tok;
        e.vocab_ = c.vocab;
        bool threw = false;
        try {
            e.spec_begin({1u, 2u}, 4, 0);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        expect(threw, std::string("OneTokenEngine::spec_begin rejects ") + c.what);
        expect(!e.spec_advance(), std::string("OneTokenEngine::spec_advance emits nothing after spec_begin throws (") + c.what + ")");
        expect(e.spec_tokens(0).empty() && e.run_calls == 0,
               std::string("OneTokenEngine leaves no tokens or run_token calls after ") + c.what);
    }

    // Out-of-range token on a later decode step in spec_advance() also throws and resets state.
    for (uint32_t bad : {kVocab, 0xffffffffu, uint32_t(INT_MAX)}) {
        BadArgmaxEngine e;
        e.first_pick = 1u;
        e.next_pick = bad;
        e.spec_begin({1u, 2u}, 4, 0);
        bool threw = false;
        try {
            (void) e.spec_advance();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        expect(threw && !e.spec_advance() && e.spec_tokens(0).empty(),
               "OneTokenEngine::spec_advance rejects out-of-range token and clears state");
    }
}
}  // namespace

int main() {
    behaviour<OldLoop>("old loop");
    behaviour<SharedLoop>("shared loop");
    same_answers();
    nothing_left();
    default_generate_spec();
    checked_argmax_guard();
    std::printf("one_token_engine: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
