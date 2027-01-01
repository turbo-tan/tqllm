// The layer split's call forwarding (src/engine/lockstep.hpp): rank 1 makes the calls rank 0 makes, with the same arguments.
#include "lockstep.hpp"
#include "prefill_observer.hpp"

#include <cstdio>
#include <deque>
#include <sstream>

static int failures = 0;
static void check(bool ok, const char * what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; } }

struct Pipe : tqllm::ByteChannel {
    std::deque<char> q;
    bool closed = false;
    bool clean_stop = false;
    void send(const void * p, size_t n) override { const auto * c = static_cast<const char *>(p); q.insert(q.end(), c, c + n); }
    void recv(void * p, size_t n) override {
        if (q.size() < n) throw std::runtime_error("pipe empty");
        auto * c = static_cast<char *>(p);
        for (size_t i = 0; i < n; ++i) c[i] = q.front(), q.pop_front();
    }
    bool alive() const noexcept override { return !closed; }
    void shutdown() noexcept override { closed = true; }
    void mark_clean_stop() noexcept override { clean_stop = true; }
};

struct Log : tqllm::Engine, tqllm::MemoryLoans, tqllm::LoraAdapters, tqllm::ChunkedPrefill {  // writes each call and its arguments as one line
    std::ostringstream o;
    size_t image_pointers = 0;
    size_t loan_bytes = 0;
    int returned_loans = 0;
    bool reject_images = false, images_pending = false, lora_upload_fails = false;
    uint32_t step(uint32_t id, uint32_t pos, bool s, float *) override { o << "step " << id << ' ' << pos << ' ' << s << '\n'; return id + 1; }
    void verify(const uint32_t * t, int n, uint32_t pos, uint32_t * next) override {
        o << "verify " << pos;
        for (int i = 0; i < n; ++i) o << ' ' << t[i], next[i] = t[i] * 2;
        o << '\n';
    }
    void commit(int k) override { o << "commit " << k << '\n'; }
    void set_sampling(float t, float tp, int tk, uint64_t seed, float pr) override { o << "sampling " << t << ' ' << tp << ' ' << tk << ' ' << seed << ' ' << pr << '\n'; }
    void set_penalties(float r, float f) override { o << "penalties " << r << ' ' << f << '\n'; }
    void set_ignore_eos(bool b) override { o << "ignore_eos " << b << '\n'; }
    void set_continuation(int c) override { o << "continuation " << c << '\n'; }
    int slots() const override { return 4; }
    tqllm::LoraAdapters * lora() override { return has_lora ? this : nullptr; }
    bool has_lora = true;
    int lora_count() const override { return 2; }
    void set_lora(const std::vector<float> & s) override {
        if (s.size() != 2) throw std::invalid_argument("LoRA: wrong number of scales");
        if (lora_upload_fails) throw std::runtime_error("CUDA error: out of memory");
        o << "lora " << s[0] << ' ' << s[1] << '\n';
    }
    std::string kernels() const override { return "test-kernels"; }
    tqllm::EngineMemory memory_report() const override {
        tqllm::EngineMemory m;
        m.kv_token = 1, m.kv_host = 2, m.kv_device = 3, m.kv_round = 4;
        m.placed_head = 5, m.placed_embed = 6, m.placeable_head = 7, m.placeable_embed = 8;
        return m;
    }
    void select_slot(int s) override { o << "slot " << s << '\n'; }
    tqllm::MemoryLoans * memory_loans() override { return this; }
    int lend_device_memory(size_t bytes) override { loan_bytes = bytes; return 2; }
    void return_device_memory() noexcept override { ++returned_loans; }
    void set_prompt_images(const std::vector<PromptImage> & ims) override {  // geometry only: the rows stay on rank 0
        if (reject_images && !ims.empty()) throw std::runtime_error("image attachment failed");
        images_pending = !ims.empty();
        o << "images";
        for (const auto & im : ims) {
            o << ' ' << im.at << ':' << im.nx << 'x' << im.ny << ':' << im.key;
            image_pointers += (im.emb != nullptr);
        }
        o << '\n';
    }
    void spec_begin(const std::vector<uint32_t> & p, uint32_t c, int d) override {
        o << "begin " << c << ' ' << d;
        for (auto t : p) o << ' ' << t;
        o << '\n';
        if (p.empty()) throw std::runtime_error("empty prompt");
    }
    bool spec_advance() override { o << "advance\n"; return true; }
    tqllm::ChunkedPrefill * chunked_prefill() override { return this; }
    void spec_prefill_begin(const std::vector<uint32_t> &, uint32_t, int) override {}
    bool spec_prefill_step() override { return false; }
    void spec_abort(int s) override {
        o << "abort " << s << '\n';
        if (throw_on_spec_abort) throw std::runtime_error("spec_abort failed");
    }
    void spec_step(const int * s, int n, bool * done) override {
        o << "spec_step";
        for (int i = 0; i < n; ++i) o << ' ' << s[i], done[i] = false;
        o << '\n';
    }
    std::vector<uint32_t> spec_finish(uint64_t *) override {
        o << "finish\n";
        if (throw_on_spec_finish) throw std::runtime_error("spec_finish failed");
        return {7};
    }
    void spec_stop() override { o << "stop\n"; }
    bool prefill_state(const std::vector<uint32_t> & t, uint32_t pos) override {
        o << "prefill " << t.size() << ' ' << pos << '\n';
        if (t.empty()) throw tqllm::PrefillCancelled();
        return true;
    }
    void set_full_logits(bool b) override { o << "full_logits " << b << '\n'; }
    bool idle_pending() const override { return idle_left > 0; }
    bool drain_idle_collective() const noexcept override { return collective_drain_idle; }
    void drain_idle() override {
        o << "drain_idle\n";
        if (throw_on_drain_idle) throw std::runtime_error("drain_idle failed");
        if (idle_left > 0) --idle_left;
    }
    int idle_left = 2;
    bool throw_on_drain_idle = false;
    bool throw_on_spec_abort = false;
    bool throw_on_spec_finish = false;
    bool collective_drain_idle = false;
    void synchronize() override {}
    uint32_t layers() const override { return 64; }
    uint32_t hidden() const override { return 8; }
    uint32_t vocab() const override { return 100; }
    uint32_t eos() const override { return 0; }
    uint32_t context() const override { return 1024; }
};

static void check_local_vision_loan() {
    auto pipe = std::make_shared<Pipe>();
    auto * serving = new Log, * follower = new Log;
    tqllm::LockstepEngine rank0(std::unique_ptr<tqllm::Engine>(serving), pipe, 0);
    tqllm::LockstepEngine rank1(std::unique_ptr<tqllm::Engine>(follower), pipe, 1);
    const size_t bytes = size_t(1) << 30;
    check(rank0.memory_loans()->lend_device_memory(bytes) == 2 && serving->loan_bytes == bytes, "vision gets a loan from the serving rank");
    rank0.memory_loans()->return_device_memory();
    check(serving->returned_loans == 1, "the serving rank returns the vision loan");
    check(pipe->q.empty(), "vision loans send no lockstep messages");
    check(!rank1.memory_loans(), "the follower does not lend memory to vision");
    check(follower->loan_bytes == 0 && follower->returned_loans == 0, "the follower's engine is untouched");
}

int main() {
    check_local_vision_loan();
    auto pipe = std::make_shared<Pipe>();
    auto * l0 = new Log, * l1 = new Log;
    tqllm::LockstepEngine r0(std::unique_ptr<tqllm::Engine>(l0), pipe, 0), r1(std::unique_ptr<tqllm::Engine>(l1), pipe, 1);
    r0.set_sampling(0.7f, 0.9f, 16, 42, 0.5f);
    r0.set_penalties(1.1f, 0.2f);
    r0.set_ignore_eos(true);
    r0.set_continuation(2);
    static_assert(!std::is_convertible_v<tqllm::LockstepEngine *, tqllm::LoraAdapters *>, "adapters only through lora()");
    l0->has_lora = false;
    check(!r0.lora(), "a split engine without adapters says so");
    l0->has_lora = true;
    check(r0.lora() && r0.lora()->lora_count() == 2, "adapters of a split engine are counted");
    r0.lora()->set_lora({0.5f, 0.f});
    bool lora_threw = false;
    try { r0.lora()->set_lora({1.f}); } catch (const std::invalid_argument &) { lora_threw = true; }
    check(lora_threw, "a wrong number of LoRA scales is refused, the link stays up");
    check(r0.kernels() == "test-kernels", "kernel names of a split engine");
    const tqllm::EngineMemory mem = r0.memory_report();
    check(mem.kv_token == 1 && mem.kv_host == 2 && mem.kv_device == 3 && mem.kv_round == 4 && mem.placed_head == 5 &&
          mem.placed_embed == 6 && mem.placeable_head == 7 && mem.placeable_embed == 8, "memory report of a split engine");
    r0.select_slot(3);
    const float rows[4] = {};
    r0.set_prompt_images({{2, 3, 2, rows, 123}, {40, 1, 4, rows, 456}});
    r0.spec_begin({1, 2, 3, 70000}, 50, 7);
    bool threw = false;
    try { r0.spec_begin({}, 5, 1); } catch (const std::exception &) { threw = true; }
    check(threw, "rank 0 still raises the engine's error");
    check(r0.spec_advance(), "spec_advance result from rank 0's engine");
    const int ss[3] = {0, 2, 3};
    bool done[3];
    r0.spec_step(ss, 3, done);
    uint32_t vt[3] = {5, 6, 7}, nx[3] = {};
    r0.verify(vt, 3, 99, nx);
    check(nx[0] == 10 && nx[2] == 14, "verify results reach rank 0's caller");
    r0.commit(2);
    check(r0.step(9, 4, true, nullptr) == 10, "step result");
    r0.prefill_state(std::vector<uint32_t>(5000, 1), 12);
    threw = false;
    try { r0.prefill_state({}, 0); } catch (const tqllm::PrefillCancelled &) { threw = true; }
    check(threw, "rank 0 propagates PrefillCancelled from prefill_state");
    r0.set_full_logits(true);
    check(r0.idle_pending(), "idle_pending reflects rank 0 engine state (slice 1)");
    r0.drain_idle();
    check(r0.idle_pending(), "idle_pending stays true while slices remain");
    r0.drain_idle();
    check(!r0.idle_pending(), "idle_pending becomes false once drained");
    r0.spec_abort(1);
    r0.spec_stop();
    check(r0.spec_finish(nullptr) == std::vector<uint32_t>{7}, "spec_finish result");
    check(r0.slots() == 4 && r0.layers() == 64, "queries are local");
    check(!r0.chunked_prefill() && !r1.chunked_prefill(), "lockstep keeps chunked prefill disabled");
    r0.stop_followers();
    r1.follow();  // replays everything, then returns at stop
    check(pipe->q.empty(), "rank 1 read every call");
    check(l0->o.str() == l1->o.str(), "rank 1 made the same calls with the same arguments");
    check(l1->o.str().find("begin 50 7 1 2 3 70000\n") != std::string::npos, "prompt tokens carried");
    check(l1->o.str().find("abort 1\nstop\nfinish\n") != std::string::npos, "a cancelled answer's stop reaches rank 1 before its finish");
    check(l1->o.str().find("images 2:3x2:123 40:1x4:456\n") != std::string::npos, "image placeholders, grids and cache keys carried");
    check(l0->image_pointers == 2 && l1->image_pointers == 0, "embedding pointers stay on their original rank");
    check(l1->o.str().find("begin 5 1\n") != std::string::npos, "rank 1 also made the failing call and kept following");
    threw = false;
    try { r1.commit(1); } catch (const std::exception &) { threw = true; }
    check(threw, "rank 1 refuses calls of its own");
    threw = false;
    try { r0.commit(1); } catch (const std::exception &) { threw = true; }
    check(threw, "no calls after stop");

    auto image_pipe = std::make_shared<Pipe>();
    auto * rejecting = new Log, * image_follower = new Log;
    rejecting->reject_images = true;
    tqllm::LockstepEngine source(std::unique_ptr<tqllm::Engine>(rejecting), image_pipe, 0);
    tqllm::LockstepEngine follower(std::unique_ptr<tqllm::Engine>(image_follower), image_pipe, 1);
    threw = false;
    try { source.set_prompt_images({{2, 1, 1, rows, 123}}); }
    catch (const std::exception & e) { threw = std::string(e.what()) == "image attachment failed"; }
    source.stop_followers();
    follower.follow();
    check(threw && !image_follower->images_pending &&
          image_follower->o.str() == "images 2:1x1:123\nimages\n",
          "a failed attachment clears the follower's pending images without aborting its slot");

    auto bad_pipe = std::make_shared<Pipe>();
    tqllm::LockstepEngine bad_rank(std::make_unique<Log>(), bad_pipe, 1);
    tqllm::lockstep::Writer(tqllm::lockstep::Op::prompt_images).put(uint64_t(1)).send(*bad_pipe);
    tqllm::lockstep::Writer(tqllm::lockstep::Op::stop).send(*bad_pipe);
    threw = false;
    try { bad_rank.follow(); } catch (const std::exception &) { threw = true; }
    check(threw && !bad_rank.available(), "unreadable image metadata closes the link and makes the engine unavailable");

    // Malformed prefill_state, generate_spec and lora frames must close the link (not be treated as recoverable)
    for (const auto bad_op : {tqllm::lockstep::Op::prefill_state, tqllm::lockstep::Op::generate_spec, tqllm::lockstep::Op::lora}) {
        auto p = std::make_shared<Pipe>();
        tqllm::LockstepEngine r(std::make_unique<Log>(), p, 1);
        tqllm::lockstep::Writer(bad_op).put(uint64_t(0)).put(uint32_t(0)).put(uint32_t(0)).put(uint32_t(0)).send(*p);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::stop).send(*p);
        threw = false;
        try { r.follow(); } catch (const std::exception &) { threw = true; }
        check(threw && !r.available(), "malformed prefill_state / generate_spec / lora frame closes the link");
    }

    // Adapter scales: a wrong count fails on both ranks (the link stays), an upload that fails on the follower alone closes it
    for (const bool upload_fails : {false, true}) {
        auto p = std::make_shared<Pipe>();
        auto * fl = new Log;
        fl->lora_upload_fails = upload_fails;
        tqllm::LockstepEngine r(std::unique_ptr<tqllm::Engine>(fl), p, 1);
        const std::vector<float> scales(upload_fails ? 2 : 1, 1.f);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::lora).vec(scales.data(), scales.size()).send(*p);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::stop).send(*p);
        threw = false;
        try { r.follow(); } catch (const std::exception &) { threw = true; }
        check(threw == upload_fails && r.available() == !upload_fails, "lora: only a failure of both ranks keeps the link up");
    }

    {  // scales for an engine without adapters: the ranks disagree about the model, so the link closes
        auto p = std::make_shared<Pipe>();
        auto * fl = new Log;
        fl->has_lora = false;
        tqllm::LockstepEngine r(std::unique_ptr<tqllm::Engine>(fl), p, 1);
        const float scale = 0.f;
        tqllm::lockstep::Writer(tqllm::lockstep::Op::lora).vec(&scale, 1).send(*p);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::stop).send(*p);
        threw = false;
        try { r.follow(); } catch (const std::exception &) { threw = true; }
        check(threw && !r.available() && fl->o.str().empty(), "lora: a frame for an engine without adapters closes the link");
    }

    // A follower exception in Op::drain_idle / Op::spec_abort / Op::spec_finish is recoverable only for engines
    // without a collective idle sync, and closes the link when drain_idle_collective() == true (NemoChonk, DS41).
    {
        auto p = std::make_shared<Pipe>();
        auto * fl = new Log;
        fl->throw_on_drain_idle = true;
        fl->collective_drain_idle = false;
        tqllm::LockstepEngine r(std::unique_ptr<tqllm::Engine>(fl), p, 1);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::drain_idle).send(*p);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::stop).send(*p);
        threw = false;
        try { r.follow(); } catch (const std::exception &) { threw = true; }
        check(!threw && r.available() && p->q.empty(),
              "non-collective follower drain_idle exception stays recoverable and keeps the link alive");
    }
    {
        auto p = std::make_shared<Pipe>();
        auto * fl = new Log;
        fl->throw_on_drain_idle = true;
        fl->collective_drain_idle = true;
        tqllm::LockstepEngine r(std::unique_ptr<tqllm::Engine>(fl), p, 1);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::drain_idle).send(*p);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::stop).send(*p);
        threw = false;
        try { r.follow(); } catch (const std::exception &) { threw = true; }
        check(threw && !r.available() && !r.idle_pending(),
              "collective follower drain_idle exception closes the link and clears availability/idle_pending");
    }
    for (const auto op : {tqllm::lockstep::Op::spec_abort, tqllm::lockstep::Op::spec_finish}) {
        auto p = std::make_shared<Pipe>();
        auto * fl = new Log;
        fl->collective_drain_idle = true;
        fl->throw_on_spec_abort = (op == tqllm::lockstep::Op::spec_abort);
        fl->throw_on_spec_finish = (op == tqllm::lockstep::Op::spec_finish);
        tqllm::LockstepEngine r(std::unique_ptr<tqllm::Engine>(fl), p, 1);
        if (op == tqllm::lockstep::Op::spec_abort)
            tqllm::lockstep::Writer(op).put(int32_t(0)).send(*p);
        else
            tqllm::lockstep::Writer(op).send(*p);
        tqllm::lockstep::Writer(tqllm::lockstep::Op::stop).send(*p);
        threw = false;
        try { r.follow(); } catch (const std::exception &) { threw = true; }
        check(threw && !r.available() && !r.idle_pending(),
              "collective follower spec_abort / spec_finish exception closes the link");
    }

    // Pure-CPU PrefillCancellation scope checks (runs in CPU CI too)
    {
        check(!tqllm::prefill_cancelled(), "prefill_cancelled false by default");
        bool trip = false;
        tqllm::PrefillCancellation outer([&] { return trip; });
        check(!tqllm::prefill_cancelled(), "outer cancel scope false");
        {
            tqllm::PrefillCancellation inner([] { return true; });
            check(tqllm::prefill_cancelled(), "inner cancel scope overrides outer");
            bool threw_cancel = false;
            try { tqllm::throw_if_prefill_cancelled(); } catch (const tqllm::PrefillCancelled &) { threw_cancel = true; }
            check(threw_cancel, "throw_if_prefill_cancelled throws PrefillCancelled");
        }
        check(!tqllm::prefill_cancelled(), "outer cancel scope restored");
        trip = true;
        check(tqllm::prefill_cancelled(), "outer cancel scope observes trip");
    }
    check(!tqllm::prefill_cancelled(), "prefill_cancelled cleared after scope exit");

    // Request cancellation during active background preload (idle_pending == true):
    // both prefill/post-begin abort (spec_begin -> spec_abort) and mid-decode stop (spec_begin -> spec_advance ->
    // spec_stop -> spec_finish) must keep rank 1 in lockstep and allow subsequent drain_idle() to complete.
    {
        auto p = std::make_shared<Pipe>();
        auto * s0 = new Log, * s1 = new Log;
        s0->idle_left = 3;
        s1->idle_left = 3;
        s0->collective_drain_idle = true;
        s1->collective_drain_idle = true;
        tqllm::LockstepEngine rank0(std::unique_ptr<tqllm::Engine>(s0), p, 0);
        tqllm::LockstepEngine rank1(std::unique_ptr<tqllm::Engine>(s1), p, 1);

        check(rank0.idle_pending(), "split cancel: idle_pending true initially");
        rank0.drain_idle();  // slice 1 of 3
        check(rank0.idle_pending(), "split cancel: idle_pending remains true after partial drain");

        // Case 1: prefill / post-spec_begin cancellation (PrefillCancellation active -> spec_abort).
        {
            tqllm::PrefillCancellation cancel([] { return true; });
            rank0.spec_begin({10, 11, 12}, 20, 3);
            rank0.spec_abort(0);
        }
        check(rank0.available() && rank0.idle_pending(),
              "split cancel: prefill abort preserves availability and idle_pending");

        // Case 2: mid-decode cancellation (spec_begin -> spec_advance -> spec_stop -> spec_finish).
        rank0.spec_begin({20, 21}, 20, 3);
        check(rank0.spec_advance(), "split cancel: spec_advance runs");
        rank0.spec_stop();
        check(rank0.spec_finish(nullptr) == std::vector<uint32_t>{7}, "split cancel: spec_finish returns");
        check(rank0.available() && rank0.idle_pending(),
              "split cancel: mid-decode stop preserves availability and idle_pending");

        // Drain remaining preload slices after cancellations.
        while (rank0.idle_pending()) rank0.drain_idle();
        check(!rank0.idle_pending(), "split cancel: idle_pending becomes false once drained");

        rank0.stop_followers();
        rank1.follow();
        check(p->q.empty() && rank0.available() && rank1.available(),
              "split cancel: follower consumed all frames cleanly");
        check(s0->o.str() == s1->o.str(), "split cancel: rank 1 replayed exact calls in lockstep");
        check(s1->o.str().find("drain_idle\nbegin 20 3 10 11 12\nabort 0\nbegin 20 3 20 21\nadvance\nstop\nfinish\ndrain_idle\ndrain_idle\n") != std::string::npos,
              "split cancel: follower trace shows partial drain -> abort -> mid-decode stop -> finish drain");
    }

    // Teardown: clean stop marks clean_stop on both ranks; exception unwind shuts down without mark_clean_stop.
    {
        auto p_clean = std::make_shared<Pipe>();
        auto * c0 = new Log;
        auto * c1 = new Log;
        {
            tqllm::LockstepEngine r0(std::unique_ptr<tqllm::Engine>(c0), p_clean, 0);
            tqllm::LockstepEngine r1(std::unique_ptr<tqllm::Engine>(c1), p_clean, 1);
            r0.stop_followers();
            check(p_clean->clean_stop && !p_clean->closed, "clean stop marks channel clean without closing");
            p_clean->clean_stop = false;
            r1.follow();
            check(p_clean->clean_stop && !p_clean->closed, "follower clean exit marks channel clean without closing");
        }
        auto p_err = std::make_shared<Pipe>();
        std::string unwind_order;
        struct OrderLog : Log {
            std::string * out = nullptr;
            explicit OrderLog(std::string * o) : out(o) {}
            ~OrderLog() override { if (out) *out += "engine_dtor;"; }
        };
        try {
            tqllm::LockstepEngine r0(std::make_unique<OrderLog>(&unwind_order), p_err, 0);
            r0.attach_cleanup([&] {
                unwind_order += p_err->closed ? "cleanup_after_shutdown;" : "cleanup_before_shutdown;";
            });
            throw std::runtime_error("load failed");
        } catch (const std::exception &) {}
        check(p_err->closed && !p_err->clean_stop && p_err->q.empty(),
              "exception unwind shuts down channel without clean stop or Op::stop frame");
        check(unwind_order == "cleanup_after_shutdown;engine_dtor;",
              "exception unwind runs cleanup_ after ch_->shutdown() and before inner engine destruction");
    }

    if (failures) { std::fprintf(stderr, "rank 0:\n%s\nrank 1:\n%s", l0->o.str().c_str(), l1->o.str().c_str()); return 1; }
    std::puts("lockstep: ok");
    return 0;
}
