#pragma once
// Multi-slot request scheduler (tqserve --np N): connection threads enqueue requests and wait; one engine thread
// owns every model call, admits queued requests into free slots and round-robins one draft + verify step per slot.
#include "admission.hpp"
#include "debug.hpp"
#include "cuda_health.hpp"
#include "router.hpp"
#include "session.hpp"
#include "tqllm/model.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace tqserve {

class Scheduler {
public:
    Scheduler(const tqllm::Tokenizer & tokenizer, tqllm::Model & model, uint32_t slot_context)
        : tokenizer_(tokenizer), model_(model), context_(slot_context), active_(size_t(model.slots())),
          phase_(size_t(model.slots()), SlotPhase::Idle), held_(size_t(model.slots())), used_(size_t(model.slots()), 0), limit_(model.slots()) {
        slot_text_.resize(active_.size()); slot_tokens_.resize(active_.size());
        slot_salt_.resize(active_.size()); slot_mk_active_.assign(active_.size(), 0u);
        thread_ = std::thread([this] { run(); });
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    ~Scheduler() { shutdown(); }

    struct PreparingGuard {
        Scheduler & s;
        bool active;
        PreparingGuard(Scheduler & sched, bool on) : s(sched), active(on) {
            if (active) {
                std::lock_guard<std::mutex> lock(s.mutex_);
                ++s.preparing_;
            }
        }
        void done_locked() noexcept {
            if (!active) return;
            --s.preparing_;
            active = false;
        }
        ~PreparingGuard() {
            if (!active) return;
            {
                std::lock_guard<std::mutex> lock(s.mutex_);
                --s.preparing_;
            }
            s.wake_.notify_all();
        }
    };

    // Blocks the calling (connection) thread until the request has been generated.
    // `alive` (optional, connection thread): checked every 500 ms while the request runs; false (the client hung up)
    // cancels it as a stream whose write failed is (a slot otherwise kept decoding to max_tokens for nobody)
    DecodeResult submit(const ChatRequest & req, const std::function<bool()> & alive = {}) {
        auto job = std::make_shared<Job>();
        job->req = req;
        job->start = std::chrono::steady_clock::now();
        PreparingGuard prep_guard(*this, !req.images.empty());
        prepare_job(*job);
        if (!job->result.error.empty()) return job->result;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            prep_guard.done_locked();
            if (stop_) {
                job->result.error = "server shutting down";
                return job->result;
            }
            job->queued_at = std::chrono::steady_clock::now();
            job->in_queue_timing = true;
            queue_.push_back(job);
        }
        wake_.notify_all();
        std::unique_lock<std::mutex> lock(mutex_);
        while (!done_.wait_for(lock, std::chrono::milliseconds(500), [&] { return job->done; })) {
            if (!alive || job->cancel) continue;
            lock.unlock();
            const bool ok = alive();
            lock.lock();
            if (!ok && !job->done) {
                job->cancel = true;
                if (job->req.observation) job->req.observation->finish("cancelled");
            }
        }
        return job->result;
    }

    // Live parallelism: at most `n` (1 .. allocated) requests run at once; running ones finish, new ones queue.
    int set_limit(int n) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            limit_ = std::clamp(n, 1, int(active_.size()));
        }
        wake_.notify_all();
        return limit_;
    }
    // What the front door's router needs from this box (tqserve --peer, POST /admin/route): slots, load, measured rates and
    // the prompt tokens a free slot already holds for this rendered prompt (its last conversation's prefix).
    BoxStatus route_status(const std::string & prompt_text) {
        std::lock_guard<std::mutex> lock(mutex_);
        BoxStatus b;
        b.ok = true;
        for (size_t s = 0; s < active_.size(); ++s) {
            if (taken(s)) { ++b.busy; continue; }
            b.reuse = std::max(b.reuse, reuse_tokens(slot_text_[s], prompt_text, cpt_.set ? cpt_.v : 4.0));
        }
        // conversations a slot handed over to the engine's prompt park resume in any free slot (an estimate: the park may
        // have evicted one; the engine's own prefix_reuse decides at admission)
        // reported with every slot busy too: the cost model counts reuse only for a box with a slot, and the router needs
        // to know the holder (to fetch from it) whatever its load
        for (const auto & t : parked_text_) b.reuse = std::max(b.reuse, reuse_tokens(t.first, prompt_text, cpt_.set ? cpt_.v : 4.0));
        b.free = std::max(0, limit_ - b.busy);
        b.queued = int(queue_.size());
        b.prefill_tps = prefill_tps_.v; b.decode_tps = decode_tps_.v; b.hold_s = hold_s_.v;
        return b;
    }
    // Runs fn on the engine thread between steps (every engine call belongs to that thread) and returns its result
    // (conversation state fetches: tqserve --state-listen / --state-peer)
    template <class F> auto on_engine(F fn) -> decltype(fn(std::declval<tqllm::Model &>())) {
        using R = decltype(fn(std::declval<tqllm::Model &>()));
        auto task = std::make_shared<std::packaged_task<R()>>([this, fn = std::move(fn)]() mutable { return fn(model_); });
        auto result = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_) throw std::runtime_error("server shutting down");
            tasks_.push_back([task = std::move(task)] { (*task)(); });  // the queue owns it: dropped at shutdown, its caller wakes
        }
        wake_.notify_all();
        try { return result.get(); }
        catch (const std::future_error &) { throw std::runtime_error("server shutting down"); }
    }
    // Runs fn on the engine thread ONLY when every slot is idle (neither active nor held for
    // a thinking-budget continuation); returns false without invoking fn when any slot is busy.
    // Because the idle check and fn(model_) execute back-to-back on the engine thread with no
    // intervening admission, there is zero TOCTOU race with active prefill/decode steps.
    template <class F> bool try_on_engine_idle(F fn) {
        auto task = std::make_shared<std::packaged_task<bool()>>([this, fn = std::move(fn)]() mutable {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (size_t s = 0; s < active_.size(); ++s) {
                    if (taken(s)) return false;
                }
            }
            struct ScrubSlot0 {
                Scheduler * self;
                ~ScrubSlot0() noexcept {
                    std::lock_guard<std::mutex> lock(self->mutex_);
                    if (!self->slot_text_.empty()) self->slot_text_[0].clear();
                    if (!self->slot_tokens_.empty()) self->slot_tokens_[0].clear();
                    if (!self->slot_salt_.empty()) self->slot_salt_[0].clear();
                    if (!self->slot_mk_active_.empty()) self->slot_mk_active_[0] = 0u;
                }
            } scrub{this};
            fn(model_);
            return true;
        });
        auto result = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_) throw std::runtime_error("server shutting down");
            tasks_.push_back([task = std::move(task)] { (*task)(); });
        }
        wake_.notify_all();
        try { return result.get(); }
        catch (const std::future_error &) { throw std::runtime_error("server shutting down"); }
    }
    double prefill_tps() { std::lock_guard<std::mutex> lock(mutex_); return prefill_tps_.v; }
    // a kept conversation this box lent to another (state fetch): the routing estimate no longer counts it here
    // matched by tokens (the lent state's tokens are a prefix of the conversation's prompt): a decoded text does not
    // reproduce the rendered prompt (special tokens), so a text match kept the lender reporting it (GB10 11-15)
    void forget_held(const std::vector<uint32_t> & tokens) {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t need = std::min<size_t>(tokens.size(), 256);
        if (!need) return;
        for (size_t s = 0; s < slot_text_.size(); ++s)
            if (!active_[s] && shared_prefix(slot_tokens_[s], tokens) >= need) { slot_text_[s].clear(); slot_tokens_[s].clear(); }
        parked_text_.erase(std::remove_if(parked_text_.begin(), parked_text_.end(), [&](const auto & t) { return shared_prefix(t.second, tokens) >= need; }),
                           parked_text_.end());
    }
    double chars_per_token() {
        std::lock_guard<std::mutex> lock(mutex_);
        return cpt_.set ? cpt_.v : 4.0;
    }
    void begin_budget() noexcept { budget_inflight_.fetch_add(1, std::memory_order_relaxed); }
    void end_budget() {
        if (budget_inflight_.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
        try {
            on_engine([](tqllm::Model & m) {
                if (m.available() && !context_lost()) m.set_continuation(0);
            });
        } catch (...) {}
    }
    // One chat with a thinking budget: its thinking and its answer are two requests to the engine, but one for the queue.
    // The slot stays the chat's between them (held_), until the answer has it or the scope ends.
    struct BudgetScope {
        Scheduler * s = nullptr;
        std::shared_ptr<const int> hold;
        BudgetScope(Scheduler * p, ChatRequest & req) : s(p) {
            if (!s) return;
            req.budget_hold = hold = std::make_shared<const int>(0);
            s->begin_budget();
        }
        ~BudgetScope() {
            if (!s) return;
            s->release_hold(hold);
            if (!context_lost()) s->end_budget();
        }
    };
    std::string status_json() {
        std::lock_guard<std::mutex> lock(mutex_);
        int busy = 0;
        for (size_t s = 0; s < active_.size(); ++s) busy += taken(s);
        return "{\"allocated\":" + std::to_string(active_.size()) + ",\"slots\":" + std::to_string(limit_) +
               ",\"busy\":" + std::to_string(busy) + ",\"queued\":" + std::to_string(queue_.size()) + "}";
    }

    // Streaming submit: `on_tokens` (connection thread) gets the slot's ids after each engine step; returning false
    // cancels the request (the slot is finished at the next step).
    DecodeResult submit_stream(const ChatRequest & req, const std::function<bool(const std::vector<uint32_t> &)> & on_tokens) {
        auto job = std::make_shared<Job>();
        job->req = req;
        job->start = std::chrono::steady_clock::now();
        job->stream = true;
        PreparingGuard prep_guard(*this, !req.images.empty());
        prepare_job(*job);
        if (!job->result.error.empty()) return job->result;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            prep_guard.done_locked();
            if (stop_) {
                job->result.error = "server shutting down";
                return job->result;
            }
            job->queued_at = std::chrono::steady_clock::now();
            job->in_queue_timing = true;
            queue_.push_back(job);
        }
        wake_.notify_all();
        uint64_t seen = 0;
        for (;;) {
            std::vector<uint32_t> ids;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                done_.wait(lock, [&] { return job->done || job->version != seen; });
                if (job->done) return job->result;
                seen = job->version;
                ids = job->partial;
            }
            bool keep = false;
            try {
                keep = on_tokens(ids);
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    job->cancel.store(true, std::memory_order_relaxed);
                    if (job->req.observation) job->req.observation->finish("cancelled");
                }
                std::unique_lock<std::mutex> lock(mutex_);
                done_.wait(lock, [&] { return job->done; });
                throw;
            }
            if (!keep) {
                std::lock_guard<std::mutex> lock(mutex_);
                job->cancel.store(true, std::memory_order_relaxed);
                if (job->req.observation) job->req.observation->finish("cancelled");
            }
        }
    }

private:
    enum class SlotPhase { Idle, PendingPrefill, Prefilling, Decoding };

    struct Job {
        ChatRequest req;
        std::vector<uint32_t> prompt;
        PreparedImages images;
        uint32_t count = 0, reused = 0;  // reused: prefix_reuse at admission, then what the engine took
        DecodeResult result;
        bool done = false;
        bool stream = false;  // stream: partial / version updated after every step
        bool refused = false;  // no memory for it beside the running requests, once at least
        bool images_released = false;  // set once job->images was freed before prefill; disables OOM requeue
        std::atomic<bool> cancel{false};
        std::chrono::steady_clock::time_point start;
        std::chrono::steady_clock::time_point queued_at;
        double queue_ms_accum = 0.0;
        bool in_queue_timing = false;
        std::vector<uint32_t> partial;
        uint64_t version = 0;
        RepeatGuard repeat;
        ThinkingBudgetGuard budget_guard;
    };

    void release_job_images(Job & job) noexcept {
        if (job.images.spans.empty() && !job.images.mem) return;
        job.images = {};
        job.images_released = true;
        model_.return_device_memory();
    }

    void prepare_job(Job & job) {
        job.budget_guard = ThinkingBudgetGuard(job.req, serve_options().muse_channels);
        auto prepare_prompt = [&](tqllm::Model & model) {
            job.prompt = prepare(tokenizer_, job.req, context_, job.result, job.count, &job.images, model.vocab_size(), &model);
        };
        if (job.req.images.empty()) {
            prepare_prompt(model_);
            return;
        }
        const auto t_img_wait0 = std::chrono::steady_clock::now();
        double img_exec_ms = 0.0;
        on_engine([&](tqllm::Model & model) {
            const auto t_exec0 = std::chrono::steady_clock::now();
            auto recover = [&] {
                release_job_images(job);
                if (const std::string lost = check_cuda_context(); !lost.empty()) fail_everything(lost);
            };
            try { prepare_prompt(model); }
            catch (...) { recover(); throw; }
            if (!job.result.error.empty()) recover();
            img_exec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_exec0).count();
        });
        const double img_total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_img_wait0).count();
        job.queue_ms_accum += std::max(0.0, img_total_ms - img_exec_ms);
    }

    // after a step: the slot's ids go to the stream and through the repeat / thinking-budget guards
    bool check_guards(Job & job, int slot, bool do_publish) {
        const auto & ids = model_.spec_tokens(slot);  // read now; publish() copies for the stream thread
        observe_spec_tokens(job.req.observation, model_, slot, ids.size());
        const bool cut = check_thinking_budget(job.budget_guard, tokenizer_, job.req, serve_options(), ids);
        const bool tripped = job.repeat.check(ids) || cut;
        if (do_publish && job.stream) {
            if (cut && ids.size() > size_t(job.budget_guard.cut_at)) {
                publish(job, std::vector<uint32_t>(ids.begin(), ids.begin() + std::ptrdiff_t(job.budget_guard.cut_at)));
            } else {
                publish(job, ids);
            }
        }
        return tripped;
    }
    bool step_done(Job & job, int slot) { return check_guards(job, slot, true); }

    void publish(Job & job, std::vector<uint32_t> ids) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job.partial = std::move(ids);
            ++job.version;
        }
        done_.notify_all();
    }

    void finish_slot(int s) {  // spec_finish + result for the job in slot s
        auto & job = active_[size_t(s)];
        model_.select_slot(s);
        uint64_t st[5] = {};
        const auto ids = model_.spec_finish(st);
        const bool cut = model_.spec_cut(s);  // the engine ended this answer early (out of K / V pages): not a natural stop
        finish(tokenizer_, job->req, ids, job->result, job->budget_guard.tripped ? job->budget_guard.cut_at : 0u, cut);
        if (cut) {
            std::fprintf(stderr, "tqserve: WARN slot %d: the answer was cut at %u tokens (out of K/V memory beside the other requests): finish_reason %s\n", s, job->result.completion_tokens, job->result.finish_reason.c_str());
        }
        if (job->cancel.load(std::memory_order_relaxed)) job->result.finish_reason = "cancelled";
        set_timings(job->result, st);
        job->result.queue_ms = std::max(0.0, job->queue_ms_accum);
        job->result.load_ms = 0.0;
        job->result.cached_tokens = std::min<uint32_t>(job->reused, job->result.prompt_tokens);
        {  // what the router reads: this slot now holds the conversation; measured rates for the cost model
            std::lock_guard<std::mutex> lock(mutex_);
            const auto & r = job->result;
            if (job->req.mongrel_kv.has_value()) {
                // MongrelKV requests are strictly isolated: never publish slot text/tokens to standard prefix reuse.
                slot_text_[size_t(s)].clear();
                slot_tokens_[size_t(s)].clear();
            } else {
                slot_text_[size_t(s)] = job->req.prompt_text + r.reasoning + r.text;
                slot_tokens_[size_t(s)] = job->prompt;
            }
            if (r.prompt_tokens > 0 && !job->req.prompt_text.empty()) cpt_.add(double(job->req.prompt_text.size()) / r.prompt_tokens);
            // the rate of the tokens this prefill computed: reused ones cost nothing (counting them read a box ~2.5x faster
            // than it is, and the router then priced a state fetch above a re-prefill, GB10 11-15)
            const double fresh = double(r.prompt_tokens) - double(std::min<uint32_t>(job->reused, r.prompt_tokens));
            if (fresh >= 512 && r.prefill_ms > 0) prefill_tps_.add(fresh * 1000.0 / r.prefill_ms);
            int running = 0;
            for (const auto & j : active_) running += j != nullptr;
            if (r.completion_tokens >= 32 && r.decode_ms > 0)  // back to one sequence alone (router.hpp kBatchSlowdown)
                decode_tps_.add(r.completion_tokens * 1000.0 / r.decode_ms * (1.0 + kBatchSlowdown * (running - 1)));
            hold_s_.add(std::chrono::duration<double>(std::chrono::steady_clock::now() - job->start).count());
        }
        clear_mongrel_kv_if_active(s, *job);
        phase_[size_t(s)] = SlotPhase::Idle;
        // the thinking ended at its budget: the answer follows in this slot
        const bool hold = job->req.budget_hold && job->req.continuation == 1 && job->result.error.empty() && job->result.finish_reason == "length";
        complete(job, hold ? s : -1);
    }

    void clear_mongrel_kv_if_active(int s, const Job & job) noexcept {
        if (job.req.mongrel_kv.has_value() || slot_mk_active_[size_t(s)] != 0u) {
            model_.clear_mongrel_kv(s);
            slot_salt_[size_t(s)].clear();
            slot_mk_active_[size_t(s)] = 0u;
        }
    }

    // a slot that runs a request, or waits for the answer of the chat whose thinking it just ended
    bool taken(size_t s) const { return active_[s] != nullptr || held_[s].owner != nullptr; }
    bool any_held() const {
        for (const auto & h : held_) if (h.owner) return true;
        return false;
    }
    // The slots taken beside slot s, and the finish count at that moment. Read under one lock and before the engine's step:
    // a chat can give up its held slot at any time, and that finish must let a prompt refused in this step in again.
    struct Neighbours { int count = 0; unsigned long long finished = 0; };
    Neighbours beside(int s) {
        std::lock_guard<std::mutex> lock(mutex_);
        Neighbours n{0, finished_};
        for (size_t o = 0; o < active_.size(); ++o) n.count += int(o) != s && taken(o);
        return n;
    }
    // the slot held for this request's thinking phase, -1: none
    int held_slot(const Job & job) const {
        for (size_t s = 0; s < held_.size(); ++s)
            if (job.req.budget_hold && held_[s].owner == job.req.budget_hold) return int(s);
        return -1;
    }
    // The admitted request to start next, -1: none may. An answer goes first, and nothing else starts while a slot is held:
    // each other start drops the state the answer continues from (Engine::set_continuation).
    int next_start() {
        std::lock_guard<std::mutex> lock(mutex_);
        int first = -1;
        for (size_t s = 0; s < active_.size(); ++s) {
            if (!active_[s] || phase_[s] != SlotPhase::PendingPrefill) continue;
            if (active_[s]->req.continuation == 2) return int(s);
            if (first < 0) first = int(s);
        }
        return any_held() ? -1 : first;
    }
    // The next request to admit: an answer whose thinking holds a slot goes first; while a slot is held nothing else is
    // admitted (next_start).
    std::deque<std::shared_ptr<Job>>::iterator next_admission() {
        for (auto it = queue_.begin(); it != queue_.end(); ++it) if (held_slot(**it) >= 0) return it;
        return any_held() ? queue_.end() : queue_.begin();
    }
    void drop_hold(size_t s) { held_[s] = {}; ++finished_; }  // mutex_ held: the chat is over for the queue
    void release_hold(const std::shared_ptr<const int> & owner) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (size_t s = 0; s < held_.size(); ++s) if (owner && held_[s].owner == owner) drop_hold(s);
        }
        wake_.notify_all();
    }

    // the engine forgets a failed request's slot (Engine::spec_abort): otherwise it still counts it as running, refuses
    // the next request for memory while the scheduler sees nothing to wait for, and that refusal becomes another 500
    void abort_slot(int s) {
        if (slot_mk_active_[size_t(s)] != 0u) {
            model_.clear_mongrel_kv(s);
            slot_mk_active_[size_t(s)] = 0u;
            slot_salt_[size_t(s)].clear();
        }
        try { model_.spec_abort(s); }
        catch (const std::exception & e) { std::fprintf(stderr, "tqserve: spec_abort(slot %d) failed: %s\n", s, e.what()); }
        catch (...) { std::fprintf(stderr, "tqserve: spec_abort(slot %d) failed\n", s); }
    }
    bool is_cancelled(int s) const {
        const auto & job = active_[size_t(s)];
        return job->cancel.load(std::memory_order_relaxed) ||
               (job->req.is_cancelled && job->req.is_cancelled());
    }
    void fail_slot(int s, const std::exception & e) {  // the request is lost, not the server: this runs on the engine thread
        auto & job = active_[size_t(s)];
        job->result.error = std::string("generation failed: ") + e.what();
        abort_slot(s);
        clear_mongrel_kv_if_active(s, *job);
        phase_[size_t(s)] = SlotPhase::Idle;
        complete(job);
        if (const std::string lost = check_cuda_context(); !lost.empty()) fail_everything(lost);
    }
    void cancel_slot(int s) {
        auto & job = active_[size_t(s)];
        if (job->req.observation) job->req.observation->finish("cancelled");
        if (phase_[size_t(s)] == SlotPhase::Decoding) {  // the answer ends here: spec_finish would decode on to max_tokens
            job->cancel.store(true, std::memory_order_relaxed);
            try {
                model_.select_slot(s);
                model_.spec_stop();
                finish_slot(s);
            } catch (const std::exception & e) { fail_slot(s, e); }
            return;
        }
        job->result.finish_reason = "cancelled";
        if (phase_[size_t(s)] == SlotPhase::Prefilling) abort_slot(s);
        release_job_images(*job);
        clear_mongrel_kv_if_active(s, *job);
        phase_[size_t(s)] = SlotPhase::Idle;
        complete(job);
    }
    void prepare_slot_prefill(int s) {
        auto & job = active_[size_t(s)];
        if (job->in_queue_timing) {
            job->queue_ms_accum += std::max(
                0.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->queued_at).count());
            job->in_queue_timing = false;
        }
        const auto admitted_at = std::chrono::steady_clock::now();
        const std::string & req_salt = job->req.cache_salt;
        const bool mk_or_salt = job->req.mongrel_kv.has_value() || !req_salt.empty() ||
                                !slot_salt_[size_t(s)].empty() || slot_mk_active_[size_t(s)] != 0u;
        if (mk_or_salt) {
            const bool same_slot_salt = !job->req.mongrel_kv.has_value() && (slot_salt_[size_t(s)] == req_salt);
            if (!same_slot_salt) {
                if (model_.supports_mongrel_kv()) {
                    model_.clear_mongrel_kv(s);
                } else if (model_.prompt_cache_enabled()) {
                    throw std::runtime_error("cache_salt isolation requires prompt-cache reset support or --prompt-cache off");
                }
                slot_salt_[size_t(s)] = req_salt;
                slot_mk_active_[size_t(s)] = 0u;
            }
            if (model_.supports_mongrel_kv()) {
                model_.set_cache_salt(s, req_salt);
            }
        }
        if (job->req.mongrel_kv.has_value()) {
            // Isolated MongrelKV request: never share or reuse standard prefix-cache slots.
            job->reused = 0;
        } else {
            job->reused = reuse_after_share(int(active_.size()), s, job->prompt.size(),
                [&](int o) -> uint32_t {
                    if (slot_salt_[size_t(o)] != req_salt) return 0u;
                    return model_.prefix_reuse(o, job->prompt, job->images.spans);
                },
                [&](int from) -> bool {
                    if (slot_salt_[size_t(from)] != req_salt) return false;
                    const bool lent = model_.share_kept(from, job->prompt, job->images.spans);
                    if (lent && tqllm::debug_on("park")) std::fprintf(stderr, "tqserve: slot %d lends its kept state to slot %d's request\n", from, s);
                    return lent;
                });  // not the larger of this and the admission's: a request started in between can have taken the kept state
        }
        static const bool req_log = tqllm::debug_cstr("profile_req") != nullptr;  // the engine's "req +" lines follow
        if (req_log) {
            const auto ms = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
            std::fprintf(stderr, "tqserve: req: %zu tokens, prompt encoded in %.2f ms, waited %.2f ms for a slot, kept prefix of %u found in %.2f ms\n",
                         job->prompt.size(), ms(job->start, job->queued_at), ms(job->queued_at, admitted_at), job->reused,
                         ms(admitted_at, std::chrono::steady_clock::now()));
        }
        model_.select_slot(s);
        if (job->req.mongrel_kv.has_value()) {
            const std::string inj_err = model_.inject_mongrel_kv(s, *job->req.mongrel_kv);
            if (!inj_err.empty()) {
                throw std::runtime_error(inj_err);
            }
            slot_mk_active_[size_t(s)] = 1u;
        }
        model_.set_sampling(job->req.temperature, job->req.top_p, job->req.top_k, job->req.seed, job->req.presence_penalty);
        if (!job->req.lora.empty()) model_.set_lora(job->req.lora);
        model_.set_penalties(job->req.repeat_penalty, job->req.frequency_penalty);
        model_.set_ignore_eos(job->req.ignore_eos);
        model_.set_constraint(job->req.grammar.constraint);
        model_.set_continuation(job->req.continuation);
        if (job->req.observation) job->req.observation->prefill(job->result.prompt_tokens);
        begin_readouts(model_, job->req);
        if (!job->images.spans.empty()) {
            if (beside(s).count == 0) {
                job->images_released = true;
                attach_and_release_prompt_images(model_, job->images);
            } else {
                model_.set_prompt_images(job->images.spans);
            }
        }
    }
    void complete_slot_prefill(int s, bool first_published) {
        auto & job = active_[size_t(s)];
        if (!job->images.spans.empty() || job->images.mem) {
            job->images = {};
            job->images_released = true;
        }
        read_readouts(model_, job->req, job->result);
        if (job->req.observation) job->req.observation->decoding();
        if (job->req.top_logprobs >= 0) {
            const auto & first = model_.spec_tokens(s);
            const uint32_t chosen = !first.empty() ? first[0] : (tokenizer_.eos_id() != ~0u ? tokenizer_.eos_id() : 0u);
            read_first_logprobs(tokenizer_, model_, job->req, chosen, job->result);
        }
        // the prefill picked the first token: stream it now (once), and finish immediately if already complete
        const bool tripped = check_guards(*job, s, !first_published);
        const auto & first = model_.spec_tokens(s);
        const bool hit_limit = job->count == 0 || first.size() >= job->count;
        const bool hit_eog = !job->req.ignore_eos && !first.empty() && tokenizer_.is_eog(first.back());
        if (hit_limit || hit_eog || model_.spec_cut(s) || tripped) {
            if (!hit_limit && hit_eog) {
                model_.select_slot(s);
                model_.spec_stop();
            }
            finish_slot(s);
            return;
        }
        phase_[size_t(s)] = SlotPhase::Decoding;
    }
    // before: the neighbours before the step that failed
    void handle_prefill_exception(int s, const std::exception & e, const Neighbours & before) {
        auto & job = active_[size_t(s)];
        if (!job->images_released && on_prefill_error(e.what(), before.count) == OnOom::Requeue) {  // queue, not stop: retried after one finishes
            std::fprintf(stderr, "tqserve: not enough memory for a %zu-token prompt beside %d running: queued until one finishes (%s)\n",
                         job->prompt.size(), before.count, e.what());
            abort_slot(s);  // the retry starts on a clean slot, not on this prefill's leftovers
            clear_mongrel_kv_if_active(s, *job);
            phase_[size_t(s)] = SlotPhase::Idle;
            std::lock_guard<std::mutex> lock(mutex_);
            wait_until_ = before.finished + 1;  // passed already when a held slot was given up since
            job->refused = true;
            job->queued_at = std::chrono::steady_clock::now();
            job->in_queue_timing = true;
            queue_.push_front(job);
            job.reset();
            return;
        }
        job->result.error = std::string("generation failed: ") + e.what();  // tqserve kFailed: HTTP 500
        abort_slot(s);
        release_job_images(*job);
        clear_mongrel_kv_if_active(s, *job);
        phase_[size_t(s)] = SlotPhase::Idle;
        complete(job);
        if (const std::string lost = check_cuda_context(); !lost.empty()) fail_everything(lost);
    }
    void run_monolithic_prefill(int s) {
        auto & job = active_[size_t(s)];
        if (is_cancelled(s)) { cancel_slot(s); return; }
        phase_[size_t(s)] = SlotPhase::Prefilling;
        const Neighbours before = beside(s);
        try {
            prepare_slot_prefill(s);
            bool first_published = false;
            struct HookReset { tqllm::Model & m; ~HookReset() { m.set_first_token_hook(nullptr); } } hook_reset{model_};  // also on a throw
            if (job->stream) model_.set_first_token_hook([&] { first_published = true; publish(*job, model_.spec_tokens(s)); });
            {
                tqllm::PrefillObservation progress(observe_prefill(job->req.observation));
                tqllm::PrefillCancellation cancel([&] { return is_cancelled(s); });
                model_.spec_begin(job->prompt, job->count, draft_length());
                job->reused = model_.prompt_reused(job->reused);
            }
            if (is_cancelled(s)) throw tqllm::PrefillCancelled();
            complete_slot_prefill(s, first_published);
        } catch (const tqllm::PrefillCancelled &) {
            cancel_slot(s);
        } catch (const std::exception & e) {
            handle_prefill_exception(s, e, before);
        }
    }
    void run_chunked_prefill_tick() {
        static constexpr size_t kShortPromptLimit = 2048;
        static constexpr size_t kDecodeTickPrefillBudget = 2048;
        size_t prefill_tokens_this_tick = 0;
        for (int pass = 0; pass < int(active_.size()); ++pass) {
            int decoding_count = 0, prefilling_slot = -1;
            for (size_t s = 0; s < active_.size(); ++s) {
                if (!active_[s]) continue;
                if (phase_[s] == SlotPhase::Decoding) ++decoding_count;
                else if (phase_[s] == SlotPhase::Prefilling) prefilling_slot = int(s);
            }
            const int pending_slot = prefilling_slot >= 0 ? -1 : next_start();
            const int target = prefilling_slot >= 0 ? prefilling_slot : pending_slot;
            if (target < 0) return;
            const auto & next_job = active_[size_t(target)];
            const size_t reused = std::min<size_t>(next_job->reused, next_job->prompt.size());
            const size_t next_est = std::max<size_t>(1, std::min<size_t>(next_job->prompt.size() - reused, kShortPromptLimit));
            if (decoding_count > 0 && prefill_tokens_this_tick > 0 &&
                prefill_tokens_this_tick + next_est > kDecodeTickPrefillBudget) {
                return;
            }
            if (prefilling_slot < 0 && pending_slot >= 0) {
                auto & job = active_[size_t(pending_slot)];
                if (is_cancelled(pending_slot)) { cancel_slot(pending_slot); continue; }
                phase_[size_t(pending_slot)] = SlotPhase::Prefilling;
                const Neighbours before = beside(pending_slot);
                try {
                    prepare_slot_prefill(pending_slot);
                    tqllm::PrefillObservation progress(observe_prefill(job->req.observation));
                    tqllm::PrefillCancellation cancel([&] { return is_cancelled(pending_slot); });
                    model_.spec_prefill_begin(job->prompt, job->count, draft_length());
                    job->reused = model_.prompt_reused(job->reused);
                    prefilling_slot = pending_slot;
                } catch (const tqllm::PrefillCancelled &) {
                    cancel_slot(pending_slot);
                    continue;
                } catch (const std::exception & e) {
                    handle_prefill_exception(pending_slot, e, before);
                    return;
                }
            }
            if (prefilling_slot < 0) return;
            const int s = prefilling_slot;
            auto & job = active_[size_t(s)];
            const bool short_prompt = job->prompt.size() <= kShortPromptLimit;
            Neighbours before = beside(s);
            try {
                model_.select_slot(s);
                bool first_published = false;
                struct HookReset { tqllm::Model & m; ~HookReset() { m.set_first_token_hook(nullptr); } } hook_reset{model_};
                if (job->stream) model_.set_first_token_hook([&] { first_published = true; publish(*job, model_.spec_tokens(s)); });
                for (;;) {
                    if (is_cancelled(s)) { cancel_slot(s); break; }
                    before = beside(s);
                    bool more = false;
                    {
                        tqllm::PrefillObservation progress(observe_prefill(job->req.observation));
                        tqllm::PrefillCancellation cancel([&] { return is_cancelled(s); });
                        more = model_.spec_prefill_step();
                    }
                    if (is_cancelled(s)) { cancel_slot(s); break; }
                    if (!more) {
                        complete_slot_prefill(s, first_published);
                        break;
                    }
                    if (job->stream) publish(*job, {});
                    if (decoding_count > 0) return;  // interleave one chunk with one decode tick
                }
            } catch (const tqllm::PrefillCancelled &) {
                cancel_slot(s);
            } catch (const std::exception & e) {
                handle_prefill_exception(s, e, before);
                return;
            }
            prefill_tokens_this_tick += next_est;
            // Drain short PendingPrefill slots within the tick budget so simultaneous chats enter batched decode together.
            if (!short_prompt && decoding_count > 0) return;
        }
    }
    // The CUDA context is lost (cuda_health.hpp: tqserve exits shortly): every running and queued request gets its error
    // now, none waits for the exit
    void fail_everything(const std::string & why) {
        std::deque<std::shared_ptr<Job>> queued;
        { std::lock_guard<std::mutex> lock(mutex_); queued.swap(queue_); }
        const std::string error = "generation failed: the CUDA context is lost (" + why + "); tqserve is restarting";
        for (auto & job : queued) { job->result.error = error; complete(job); }
        for (size_t s = 0; s < active_.size(); ++s)
            if (active_[s]) { active_[s]->result.error = error; abort_slot(int(s)); phase_[s] = SlotPhase::Idle; complete(active_[s]); }
    }
    void complete(std::shared_ptr<Job> & job, int hold = -1) {
        job->images = {};
        if (!job->result.error.empty()) std::fprintf(stderr, "tqserve: request failed (HTTP 500): %s\n", job->result.error.c_str());
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job->done = true;
            if (hold >= 0) held_[size_t(hold)] = {job->req.budget_hold, std::chrono::steady_clock::now() + kAnswerWait};
            else ++finished_;
            job.reset();  // under the lock: status_json / route_status read active_ from connection threads
        }
        done_.notify_all();
    }

    void run() {
        bool idle_failed = false;
        for (;;) {
            std::vector<std::shared_ptr<Job>> admitted;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                auto idle = [&] {  // a request that may not start before a held slot's answer (next_start) is no work yet
                    const bool held = any_held();
                    for (size_t s = 0; s < active_.size(); ++s)
                        if (active_[s] && !(held && phase_[s] == SlotPhase::PendingPrefill && active_[s]->req.continuation != 2)) return false;
                    return true;
                };
                // a held slot's answer comes at once; one that does not (a client that stopped reading) loses the slot. One that
                // is in the queue came in time, however long the engine's last step took
                const auto answered = [&](size_t s) {
                    return std::any_of(queue_.begin(), queue_.end(), [&](const auto & j) { return held_slot(*j) == int(s); });
                };
                for (size_t s = 0; s < held_.size(); ++s)
                    if (held_[s].owner && std::chrono::steady_clock::now() >= held_[s].until && !answered(s)) drop_hold(s);
                auto has_work = [&] { return stop_ || next_admission() != queue_.end() || !idle() || !tasks_.empty(); };
                if (!has_work() && any_held()) {
                    auto until = std::chrono::steady_clock::time_point::max();
                    for (const auto & h : held_) if (h.owner) until = std::min(until, h.until);
                    wake_.wait_until(lock, until, [&] { return has_work() || !any_held(); });
                    continue;
                }
                if (!has_work() && preparing_ == 0 && !idle_failed &&
                    !context_lost() && model_.available() && model_.idle_pending()) {
                    lock.unlock();
                    bool drained = false;
                    try {
                        model_.select_slot(0);
                        model_.drain_idle();
                        drained = true;
                    } catch (const std::exception & e) {
                        idle_failed = true;
                        std::fprintf(stderr, "tqserve: idle drain failed: %s\n", e.what());
                        if (const std::string lost = check_cuda_context(); !lost.empty()) fail_everything(lost);
                    }
                    if (drained && model_.idle_pending()) continue;
                    lock.lock();
                }
                wake_.wait(lock, [&] {
                    return has_work() ||
                           (preparing_ == 0 && !idle_failed && !context_lost() && model_.available() && model_.idle_pending());
                });
                if (has_work()) idle_failed = false;
                if (!has_work()) continue;
                if (!tasks_.empty() && !stop_) {  // engine-thread work between steps (state fetches)
                    auto tasks = std::move(tasks_); tasks_.clear();
                    lock.unlock();
                    for (auto & t : tasks) t();
                    lock.lock();
                }
                if (stop_) {
                    for (auto & j : queue_) {
                        j->result.error = "server shutting down";
                        j->done = true;
                    }
                    for (auto & j : active_)
                        if (j) {
                            j->result.error = "server shutting down";
                            j->done = true;
                        }
                    done_.notify_all();
                    tasks_.clear();
                    return;
                }
                int busy = 0;
                for (size_t s = 0; s < active_.size(); ++s) busy += taken(s);
                // an answer takes the slot its thinking holds, before all others. Then first come first served; each request
                // takes the free slot that reuses most of its prompt (an agent's next turn goes back to the slot holding its
                // conversation), else the free slot reused least recently. A prompt refused before is read to its end before
                // anything behind it is let in: refused again, it would find a new neighbour each time
                const auto refused_reading = [&] {
                    for (size_t s = 0; s < active_.size(); ++s)
                        if (active_[s] && active_[s]->refused && phase_[s] != SlotPhase::Decoding) return true;
                    return false;
                };
                for (auto next = next_admission(); next != queue_.end(); next = next_admission()) {
                    const std::shared_ptr<Job> job = *next;
                    const int own = held_slot(*job);
                    if (own < 0 && (busy >= limit_ || !admission_open(finished_, wait_until_) || refused_reading())) break;
                    int best = -1; uint32_t reuse = 0;
                    for (size_t s = 0; s < active_.size(); ++s) {
                        if (own >= 0 ? int(s) != own : active_[s] != nullptr) continue;
                        const bool salt_ok = !job->req.mongrel_kv.has_value() && (slot_salt_[s] == job->req.cache_salt);
                        const uint32_t r = salt_ok ? model_.prefix_reuse(int(s), job->prompt, job->images.spans) : 0u;
                        if (best < 0 || r > reuse || (r == reuse && used_[s] < used_[size_t(best)])) { best = int(s); reuse = r; }
                    }
                    if (best < 0) break;
                    if (own >= 0) held_[size_t(own)] = {};  // counted in busy already
                    else ++busy;
                    used_[size_t(best)] = ++clock_;
                    if (!slot_text_[size_t(best)].empty()) {  // its kept state goes to the engine's park (if it has one)
                        parked_text_.push_front({std::move(slot_text_[size_t(best)]), std::move(slot_tokens_[size_t(best)])});
                        if (parked_text_.size() > 4 * active_.size()) parked_text_.pop_back();
                    }
                    slot_text_[size_t(best)].clear(); slot_tokens_[size_t(best)].clear();  // its K/V is about to be overwritten
                    job->reused = reuse;
                    if (tqllm::debug_on("park"))  // the conversation key the router logs too (router.hpp HolderMemory::key)
                        std::fprintf(stderr, "tqserve: admit key %zx -> slot %d, reuse %u of %zu\n", HolderMemory::key(job->req.prompt_text) & 0xffffff,
                                     best, reuse, job->prompt.size());
                    active_[size_t(best)] = job;
                    phase_[size_t(best)] = SlotPhase::PendingPrefill;
                    queue_.erase(next);
                    admitted.push_back(active_[size_t(best)]);
                }
            }
            if (!admitted.empty()) {  // this thread runs the engine: clear a pending CUDA error; a lost context fails them all
                if (const std::string lost = check_cuda_context(); !lost.empty()) fail_everything(lost);
#if TQLLM_WITH_CUDA
                {   // TQLLM_DEBUG=cuda_fault:N: the N-th admitted request faults the GPU (the lost-context test)
                    static const int fault_at = tqllm::debug_int("cuda_fault");
                    static int admits = 0;
                    if (fault_at > 0 && admits < fault_at && (admits += int(admitted.size())) >= fault_at) tqllm_cuda::debug_device_fault();
                }
#endif
            }
            for (size_t s = 0; s < active_.size(); ++s) {  // cancelled streams before prefill/decode
                if (active_[s] && is_cancelled(int(s))) cancel_slot(int(s));
            }
            if (model_.has_chunked_prefill()) {
                run_chunked_prefill_tick();
            } else {
                for (int s; (s = next_start()) >= 0;) run_monolithic_prefill(s);  // prefill newly admitted requests
            }
            for (size_t s = 0; s < active_.size(); ++s) {  // cancelled streams (client gone)
                if (active_[s] && is_cancelled(int(s))) cancel_slot(int(s));
            }
            std::vector<int> ids;  // one decode step for actively-decoding slots only
            for (size_t s = 0; s < active_.size(); ++s)
                if (active_[s] && phase_[s] == SlotPhase::Decoding) ids.push_back(int(s));
            if (ids.size() == 1) {  // single sequence: the unbatched step (identical to --np 1)
                auto & job = active_[size_t(ids[0])];
                try {
                    model_.select_slot(ids[0]);
                    if (!model_.spec_advance() || step_done(*job, ids[0])) finish_slot(ids[0]);
                } catch (const std::exception & e) {
                    job->result.error = std::string("generation failed: ") + e.what();  // tqserve kFailed: HTTP 500
                    abort_slot(ids[0]);
                    phase_[size_t(ids[0])] = SlotPhase::Idle;
                    complete(job);
                    if (const std::string lost = check_cuda_context(); !lost.empty()) fail_everything(lost);
                }
            } else if (!ids.empty()) {  // batched: one verify pass over all slots
                std::vector<char> done;
                try {
                    model_.spec_step(ids, done);
                    for (size_t i = 0; i < ids.size(); ++i) {
                        auto & job = active_[size_t(ids[i])];
                        try { if (done[i] || step_done(*job, ids[i])) finish_slot(ids[i]); }
                        catch (const tqllm::ConstraintError & e) { fail_slot(ids[i], e); }  // its grammar, not the batch
                    }
                } catch (const std::exception & e) {
                    for (int id : ids) {
                        auto & job = active_[size_t(id)];
                        if (!job) continue;
                        job->result.error = std::string("generation failed: ") + e.what();  // tqserve kFailed: HTTP 500
                        abort_slot(id);
                        phase_[size_t(id)] = SlotPhase::Idle;
                        complete(job);
                    }
                    if (const std::string lost = check_cuda_context(); !lost.empty()) fail_everything(lost);
                }
            }
        }
    }

    const tqllm::Tokenizer & tokenizer_;
    tqllm::Model & model_;
    uint32_t context_;
    std::vector<std::shared_ptr<Job>> active_;  // engine thread only
    std::vector<SlotPhase> phase_;              // engine thread only
    struct SlotHold { std::shared_ptr<const int> owner; std::chrono::steady_clock::time_point until{}; };
    static constexpr std::chrono::seconds kAnswerWait{2};  // from the end of the thinking to the answer's request
    std::vector<SlotHold> held_;  // per slot: the chat whose answer it waits for
    std::vector<uint64_t> used_;  // admission clock per slot (least recently used free slot first)
    uint64_t clock_ = 0;
    unsigned long long finished_ = 0, wait_until_ = 0;  // after an out-of-memory requeue, admission waits for one finish
    std::deque<std::shared_ptr<Job>> queue_;
    std::vector<std::string> slot_text_;  // per slot: the conversation its K/V holds (rendered prompt + answer), for routing
    std::vector<std::vector<uint32_t>> slot_tokens_;  // per slot: the prompt tokens its kept state starts with (forget_held)
    std::vector<std::string> slot_salt_;  // per slot: active cache_salt (empty, escaped standard, or "mongrelkv:<sha256>")
    std::vector<uint8_t> slot_mk_active_;  // per slot: 1 when MongrelKV page state is resident and must be scrubbed on abort/finish
    std::deque<std::pair<std::string, std::vector<uint32_t>>> parked_text_;  // conversations slots handed to the park, newest first
    std::deque<std::function<void()>> tasks_;  // on_engine work
    Ema cpt_, prefill_tps_, decode_tps_, hold_s_;  // chars per token, prompt tok/s, one-sequence decode tok/s, request seconds
    int limit_ = 1;  // admitted at once (POST /admin/slots)
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    bool stop_ = false;
    int preparing_ = 0;  // vision prepare_job() holding image VRAM before queue admission
    std::atomic<int> budget_inflight_{0};
    std::thread thread_;
};

} // namespace tqserve
