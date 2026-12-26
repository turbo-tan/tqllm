// Inkling-2-Mini behind the serving Engine interface (tqserve, tqllm::Model): one slot, chunked prefill, greedy decode
// with the MTP drafter (--mtp: mtp.safetensors in the folder) (spec == plain, src/models/inkling2/loop/inkling2_model.hpp),
// sampled decode (temperature / top-k / top-p on the host from the full logits) without the drafter.
#include "inkling2_model.hpp"
#include "inkling2_turn_reuse.hpp"
#include "spec_depth_policy.hpp"
#include "spec_runner.hpp"
#include "suffix_copy.hpp"
#include "prefill_observer.hpp"
#include "debug.hpp"

#include "../../../engine/engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>

namespace tqllm {
namespace {
// prompt chunk: 8192 tokens where memory allows (GB10 +12-16 % prefill: fuller grouped-expert tiles), else 2048
int prompt_chunk() { return inkling2_prompt_chunk(); }
constexpr uint32_t kEos = 200006;  // generation_config eos_token_id

class Inkling2Engine final : public Engine, public ChunkedPrefill {
public:
    // drafter: -md FOLDER (a DFlash2 drafter folder), else --mtp (the DSpark head in the checkpoint's mtp.safetensors)
    // slots > 1 (--np): batched plain decoding over the slots (Inkling2Model::step_batch); a greedy request running alone
    // keeps the model's single-sequence state (the workspace it was prefilled in) and decodes there with the drafter
    Inkling2Engine(const std::string & dir, uint32_t context, bool mtp, bool exact, const std::string & draft_model,
                   int expert_kernels, int slots, bool turn_fast, bool self_spec = false, const std::string & self_draft_adapter = {})
        : m_(dir, int(context), prompt_chunk(), false, SIZE_MAX, exact,
             !draft_model.empty() ? Inkling2Model::drafter_bytes(draft_model)
                 : mtp ? Inkling2Model::drafter_bytes(dir)
                 : (self_spec || !self_draft_adapter.empty()) ? Inkling2Model::self_spec_bytes(self_draft_adapter) : 0,
             expert_kernels, slots),
          context_(context), np_(std::max(1, slots)), gen_(size_t(std::max(1, slots))), turn_fast_(turn_fast) {
        const bool want_self = self_spec || !self_draft_adapter.empty();
        if (want_self && (mtp || !draft_model.empty()))
            throw std::runtime_error("inkling2: --self-spec cannot be combined with --mtp or -md");
        if (!draft_model.empty()) {
            m_.enable_mtp(draft_model);
            mtp_ = true;
        } else if (mtp) {
            if (!std::filesystem::exists(std::filesystem::path(dir) / "mtp.safetensors")) throw std::runtime_error("inkling2: --mtp needs mtp.safetensors in " + dir);
            m_.enable_mtp(dir);
            mtp_ = true;
        } else if (want_self) {
            m_.enable_self_spec(self_draft_adapter);
            self_spec_ = true;
        }
        m_.grow_residency(kRuntimeMargin);
        m_.grow_pool(kPoolMargin);
    }
    // device memory left free after the load for what a request still allocates (RTX 5060 Ti 16 GB, 13.06 GB TQT + DFlash2,
    // 32K: 64 MB ran out mid-request, 256 MB peaked at 15.69 of 16.3 GB; 768 MB kept 6 experts a layer off the card, -10-30 %)
    static constexpr size_t kRuntimeMargin = size_t(256) << 20;
    // what --np steps still allocate after the pool grows (batched-step graphs, cuBLAS; RTX 3090, np 32: 0.26 GB measured)
    static constexpr size_t kPoolMargin = size_t(640) << 20;
    uint32_t step(uint32_t token, uint32_t pos, bool sample, float * capture) override {
        if (capture) throw std::runtime_error("inkling2: hidden-state capture is not supported");
        if (pos == 0) { m_.reset(); reuse_.clear(); }
        if (int(pos) != m_.length()) throw std::runtime_error("inkling2: step position does not follow the sequence");
        const int t = int(token);
        reuse_.ctx.push_back(token);
        return uint32_t(m_.forward_greedy(t));
    }
    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override {
        if (int(pos) != m_.length()) throw std::runtime_error("inkling2: verify position does not follow the sequence");
        std::vector<int> t(tokens, tokens + n);
        m_.verify(t.data(), n, lg_);
        pend_.assign(tokens, tokens + n);
        for (int i = 0; i < n; ++i) next[i] = argmax(i);
    }
    void commit(int k) override {
        m_.commit(k);
        reuse_.ctx.insert(reuse_.ctx.end(), pend_.begin(), pend_.begin() + std::min<size_t>(size_t(k), pend_.size()));
        pend_.clear();
    }
    // ---- --np N: per-slot generation state, prompts prefilled in the model's workspace, decode steps batched ----
    struct Gen {
        std::vector<uint32_t> out;
        uint32_t tok = 0, count = 0;
        bool done = true, ignore_eos = false, cut = false, paused = false;
        uint64_t paused_at = 0;
        float temp = 0.f, top_p = 1.f;
        int top_k = 0;
        std::mt19937_64 rng{0};
        uint64_t steps = 0, prefill_us = 0, drafted = 0, accepted = 0;
        std::chrono::steady_clock::time_point t1;
    };
    int slots() const override { return np_; }
    void select_slot(int s) override {
        if (s < 0 || s >= np_) throw std::runtime_error("inkling2: no slot " + std::to_string(s));
        cur_ = s;
    }
    void spec_abort(int s) override {
        if (pf_.active && pf_.slot == s) {
            pf_ = PrefillState{};
            m_.reset();
            reuse_.clear();
        }
        if (np_ > 1 && s >= 0 && s < np_) {
            if (owner_ == s) owner_ = -1;
            gen_[size_t(s)] = Gen{};
            m_.release_seq(s);
        } else if (np_ == 1 && s == 0) {
            done_ = true;
            out_.clear();
            reuse_.clear();
            m_.reset();
        }
    }
    int64_t prompt_reused() const override { return int64_t(reuse_.reused); }  // 0 when the snapshot could not be restored
    uint32_t prefix_reuse(int s, const std::vector<uint32_t> & prompt) const override {
        if (np_ > 1) return 0;
        return s == 0 ? reuse_.prefix_reuse(prompt) : 0;
    }
    // --np: the greedy request decoding alone in the workspace with the drafter (-1: none). Its state moves to its slot's
    // pages (evict) as soon as another request needs the workspace or a batched step; it is exactly the state the
    // batched rows would have reached (drafted decoding == plain decoding), so the request's text does not change.
    int owner_ = -1;
    double st_in_ = 0, st_gap_ = 0, st_rows_ = 0;
    uint64_t st_n_ = 0;
    std::chrono::steady_clock::time_point st_last_;
    static constexpr uint32_t kGrowAhead = 256;
    static constexpr uint32_t kResumeRoom = 512;  // positions a resumed answer and every running row can grow before a pause
    uint64_t pause_clock_ = 0;
    void take_owner() {
        Gen & g = gen_[size_t(cur_)];
        out_.swap(g.out); g.out.clear();
        tok_ = g.tok; count_ = g.count; done_ = g.done; ignore_eos_ = g.ignore_eos; temp_ = 0.f; fixed_d_ = 0;
        n_ = {};
        pol_.next_request(0);
        owner_ = cur_;
    }
    void give_back(Gen & g) {  // the single-sequence decode state back into the slot's generation state
        g.out.swap(out_); out_.clear();
        g.tok = tok_; g.done = done_; g.steps += n_.steps; g.drafted += n_.drafted; g.accepted += n_.accepted;
        owner_ = -1;
    }
    void evict() {
        if (owner_ < 0) return;
        const int q = owner_;
        Gen & g = gen_[size_t(q)];
        if (!g.done || !done_) {
            if (!m_.reserve_seq(q, m_.length() + 2)) throw std::runtime_error("inkling2: out of memory: no K/V pages to move the running request");
            m_.save_seq(q);
        }
        give_back(g);
    }
    void step_slots(const int * ids_in, int n_in, bool * done) {
        evict();
        // every running row takes its next step: when the pool is short, the longest running answer pauses (its K / V to host
        // memory, Inkling2Model::pause_seq) until the rest fit, and resumes unchanged later. A paused answer comes back,
        // oldest pause first, only when it and every running row can grow kResumeRoom positions: resuming as soon as its
        // pages fit took the room the running rows grow into and paused it (or another) again a few steps later (1.9.1, RTX
        // 3090, 32 long answers: 240 pauses). Only a single row that cannot grow ends here (finish "length")
        const auto want = [&](int q) { return m_.seq_length(q) + 2 + int(kGrowAhead / 8); };
        std::vector<int> run, wait;
        for (int i = 0; i < n_in; ++i) {
            if (done) done[i] = false;
            if (gen_[size_t(ids_in[i])].done) { if (done) done[i] = true; continue; }
            (gen_[size_t(ids_in[i])].paused ? wait : run).push_back(i);
        }
        const auto run_need = [&](int room) {  // pages the running rows need for their next step (room 0) or room more positions
            int need = 0;
            for (const int i : run) need += m_.pages_needed(ids_in[i], room ? m_.seq_length(ids_in[i]) + room : want(ids_in[i]));
            return need;
        };
        while (run.size() > 1 && run_need(0) > m_.pages_free()) {
            size_t w = 0;
            for (size_t k = 1; k < run.size(); ++k)
                if (m_.seq_length(ids_in[run[k]]) > m_.seq_length(ids_in[run[w]])) w = k;
            const int q = ids_in[run[w]];
            Gen & g = gen_[size_t(q)];
            m_.pause_seq(q);
            g.paused = true; g.paused_at = ++pause_clock_;
            std::fprintf(stderr, "inkling2: K/V pool full: slot %d pauses at %zu tokens (K/V to host memory) so the others can run\n", q, g.out.size());
            run.erase(run.begin() + std::ptrdiff_t(w));
        }
        if (run.size() == 1 && run_need(0) > m_.pages_free()) {
            const int w = run[0];
            Gen & g = gen_[size_t(ids_in[w])];
            std::fprintf(stderr, "inkling2: K/V pool full: slot %d's answer ends at %zu tokens (no other answer to pause)\n", ids_in[w], g.out.size());
            g.done = true;
            g.cut = true;
            if (done) done[w] = true;
            return;
        }
        std::sort(wait.begin(), wait.end(), [&](int x, int y) { return gen_[size_t(ids_in[x])].paused_at < gen_[size_t(ids_in[y])].paused_at; });
        for (const int i : wait) {
            const int q = ids_in[i];
            const int room = run.empty() ? 0 : int(kResumeRoom);
            const int need = m_.pages_needed(q, room ? m_.seq_length(q) + room : want(q)) + run_need(room);
            if (need > m_.pages_free()) break;  // oldest first: a later pause does not jump the queue
            if (!m_.resume_seq(q, want(q))) break;
            gen_[size_t(q)].paused = false;
            if (tqllm::debug_on("npstat")) std::fprintf(stderr, "inkling2: slot %d resumes at %zu tokens\n", q, gen_[size_t(q)].out.size());
            run.push_back(i);
        }
        if (run.empty()) return;
        std::sort(run.begin(), run.end());
        std::vector<int> ids, at;
        for (const int i : run) {
            if (!m_.reserve_seq(ids_in[i], want(ids_in[i]))) throw std::runtime_error("inkling2: K/V pages counted free but not taken");
            ids.push_back(ids_in[i]); at.push_back(i);
        }
        const int n = int(ids.size());
        std::vector<int> tok(static_cast<size_t>(n)), next(static_cast<size_t>(n));
        bool sampled = false;
        for (int i = 0; i < n; ++i) {
            const Gen & g = gen_.at(size_t(ids[i]));
            if (g.done) throw std::runtime_error("inkling2: a batched step on a finished slot");
            if (m_.seq_length(ids[i]) + 2 >= int(context_)) throw std::runtime_error("inkling2: context full");
            tok[size_t(i)] = int(g.tok);
            sampled = sampled || g.temp > 0.f;
        }
        const bool fast = sampled && m_.fast_sampling();
        std::vector<float> temps(static_cast<size_t>(n), 0.f);
        std::vector<int> topk(static_cast<size_t>(n), 1024);
        for (int i = 0; i < n; ++i) {
            const Gen & g = gen_[size_t(ids[size_t(i)])];
            temps[size_t(i)] = g.temp; topk[size_t(i)] = g.top_k > 0 ? g.top_k : 1024;
        }
        if (sampled && !fast) blg_.resize(size_t(n) * m_.vocab());
        const auto t0 = std::chrono::steady_clock::now();
        m_.step_batch(tok.data(), ids.data(), n, next.data(), sampled && !fast ? blg_.data() : nullptr, fast ? temps.data() : nullptr, topk.data());
        if (tqllm::debug_on("npstat")) {  // TQLLM_DEBUG=npstat: every 64 batched steps, rows, step ms and ms between steps
            const auto t1 = std::chrono::steady_clock::now();
            st_in_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (st_n_) st_gap_ += std::chrono::duration<double, std::milli>(t0 - st_last_).count();
            st_rows_ += n; st_last_ = t1;
            if (++st_n_ % 64 == 0) {
                std::fprintf(stderr, "inkling2: 64 steps: %.1f rows, step %.2f ms, between steps %.2f ms\n", st_rows_ / 64.0, st_in_ / 64.0, st_gap_ / 64.0);
                st_in_ = st_gap_ = st_rows_ = 0;
            }
        }
        for (int i = 0; i < n; ++i) {
            Gen & g = gen_[size_t(ids[i])];
            g.tok = g.temp <= 0.f ? uint32_t(next[size_t(i)]) : fast ? pick_sampled(i, i, g) : pick_full(blg_.data() + size_t(i) * m_.vocab(), g);
            ++g.steps;
            emit_slot(g, g.tok);
            if (m_.seq_length(ids[i]) + 2 >= int(context_)) g.done = true;
            if (done) done[at[size_t(i)]] = g.done;
        }
    }
    void spec_step(const int * ids, int n, bool * done) override {
        if (np_ < 2) throw std::runtime_error("inkling2: batched steps need --np > 1");
        step_slots(ids, n, done);
    }
    // --np sampling: temperature / top-k / top-p over the tokens within Kn::kSampleWindow x temperature of the best
    // softcapped logit (tokens further down have probability < exp(-30) of the best's; the --np 1 sampler keeps them in
    // its top-1024 window), ties by token id. The same window from the device candidates (pick_sampled) or a full logits
    // row (pick_full), so a seeded request draws the same tokens alone and beside others.
    uint32_t pick_window(std::vector<std::pair<float, int>> & c, Gen & g) const {
        float x0 = -INFINITY;
        for (const auto & e : c) x0 = std::max(x0, e.first);
        const float floor_ = x0 - kSampleWindowHost * g.temp;
        c.erase(std::remove_if(c.begin(), c.end(), [&](const std::pair<float, int> & e) { return e.first < floor_; }), c.end());
        std::sort(c.begin(), c.end(), [](const std::pair<float, int> & a, const std::pair<float, int> & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        const int k = std::min<int>(int(c.size()), g.top_k > 0 ? g.top_k : 1024);
        std::vector<double> p(static_cast<size_t>(k));
        double z = 0;
        for (int i = 0; i < k; ++i) { p[size_t(i)] = std::exp(double(c[size_t(i)].first - c[0].first) / g.temp); z += p[size_t(i)]; }
        int keep = k;
        double cum = 0;
        for (int i = 0; i < k; ++i) { cum += p[size_t(i)] / z; if (cum >= g.top_p) { keep = i + 1; break; } }
        std::discrete_distribution<int> dist(p.begin(), p.begin() + keep);
        return uint32_t(c[size_t(dist(g.rng))].second);
    }
    static constexpr float kSampleWindowHost = 16.0f;  // == tqllm_cuda::inkling2::kSampleWindow
    uint32_t pick_full(const float * x, Gen & g) const {
        const size_t V = size_t(m_.vocab());
        if (g.temp <= 0.f) return uint32_t(std::max_element(x, x + V) - x);
        std::vector<std::pair<float, int>> c;
        const float x0 = *std::max_element(x, x + V), floor_ = x0 - kSampleWindowHost * g.temp;
        for (size_t v = 0; v < V; ++v) if (x[v] >= floor_) c.emplace_back(x[v], int(v));
        return pick_window(c, g);
    }
    // row: the candidates' row; fin_row: the hidden row for the full-logits fallback (more candidates than the buffer)
    uint32_t pick_sampled(int row, int fin_row, Gen & g) {
        std::vector<std::pair<float, int>> c;
        const bool fits = m_.sample_list(row, c);
        if (tqllm::debug_on("npstat")) {  // candidates a sampled token had (-1: more than the buffer)
            static std::vector<int> seen;
            seen.push_back(fits ? int(c.size()) : -1);
            if (seen.size() == 256) {
                std::sort(seen.begin(), seen.end());
                std::fprintf(stderr, "inkling2: sampled candidates over 256 tokens: min %d median %d p90 %d max %d, %d over the buffer\n", seen.front(),
                             seen[128], seen[230], seen.back(), int(std::count(seen.begin(), seen.end(), -1)));
                seen.clear();
            }
        }
        if (!fits) {
            std::vector<float> lg;
            m_.row_logits(fin_row, lg);
            return pick_full(lg.data(), g);
        }
        return pick_window(c, g);
    }
    void emit_slot(Gen & g, uint32_t t) {
        g.out.push_back(t);
        if ((t == kEos && !g.ignore_eos) || g.out.size() >= g.count) g.done = true;
    }
    bool spec_cut(int s) const override { return np_ > 1 && s >= 0 && s < np_ && gen_[size_t(s)].cut; }
    bool has_drafter() const override { return mtp_ || self_spec_; }
    bool native_mtp() const override { return mtp_; }
    std::string kernels() const override { return m_.kernels(); }
    // the engine picks each step's drafts (Inkling2SpecPolicy): tqserve then passes depth 0, not the MTP default of 4
    bool adaptive_depth() const override { return mtp_ || self_spec_; }
    void set_ignore_eos(bool on) override { if (np_ > 1) gen_[size_t(cur_)].ignore_eos = on; else ignore_eos_ = on; }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float) override {
        temp_ = temperature > 0.f ? temperature : 0.f;
        top_p_ = top_p > 0.f && top_p <= 1.f ? top_p : 1.f;
        top_k_ = top_k;
        rng_.seed(seed);
        if (np_ > 1) { Gen & g = gen_[size_t(cur_)]; g.temp = temp_; g.top_p = top_p_; g.top_k = top_k_; g.rng.seed(seed); }
    }
    bool incremental() const override { return true; }
    ChunkedPrefill * chunked_prefill() override { return this; }
    void spec_prefill_begin(const std::vector<uint32_t> & prompt, uint32_t count, int d) override {
        if (prompt.empty()) throw std::runtime_error("inkling2: empty prompt");
        if (prompt.size() + 8 >= context_) throw std::runtime_error("inkling2: prompt fills the context");
        pf_ = PrefillState{};
        pf_.slot = cur_;
        pf_.prompt = prompt;
        pf_.p.assign(prompt.begin(), prompt.end());
        pf_.count = count;
        pf_.t0 = std::chrono::steady_clock::now();
        if (np_ > 1) {
            Gen & g = gen_[size_t(cur_)];
            if (owner_ == cur_) owner_ = -1;
            evict();  // the workspace is about to hold this prompt
            g.out.clear(); g.steps = g.drafted = g.accepted = 0; g.count = count; g.done = true; g.cut = false; g.paused = false;
            m_.release_seq(cur_);
            // K / V pages for the prompt and the first kGrowAhead answer tokens; steps add pages as the answer grows
            if (!m_.reserve_seq(cur_, int(prompt.size()) + int(std::min<uint32_t>(count, kGrowAhead)) + 2))
                throw std::runtime_error("inkling2: out of memory: no K/V pages for " + std::to_string(prompt.size() + count) + " positions beside the running requests");
            m_.reset();  // the workspace, in the aligned chunks of a single-slot prefill from 0
            reuse_.clear();
            pf_.done = 0;
            pf_.offset = 0;
            pf_.active = true;
            return;
        }
        out_.clear(); n_ = {}; count_ = count;
        fixed_d_ = d > 0 ? std::min(d, 7) : 0;
        pf_.fixed_d = fixed_d_;
        pf_.done = reuse_.begin_prefill(m_, prompt);
        pf_.offset = pf_.done;
        if (tqllm::debug_on("reuse"))
            std::fprintf(stderr, "inkling2: prompt %zu tokens, %zu reused (%s)\n", prompt.size(), pf_.done, pf_.done ? "snapshot" : "prefill from 0");
        pf_.active = true;
    }
    bool spec_prefill_step() override {
        if (!pf_.active) return false;
        const size_t chunk = size_t(m_.chunk());
        const int n = int(std::min<size_t>(chunk, pf_.p.size() - pf_.offset));
        const bool is_last = pf_.offset + chunk >= pf_.p.size();
        if (np_ > 1) {
            Gen & g = gen_[size_t(pf_.slot)];
            pf_.last_n = n;
            if (is_last && g.temp <= 0.f) pf_.first = m_.forward_prompt_greedy(pf_.p.data() + pf_.offset, n);  // greedy: no logits row
            else if (is_last && m_.fast_sampling()) { m_.forward_prompt_sample(pf_.p.data() + pf_.offset, n, g.temp, g.top_k > 0 ? g.top_k : 1024); pf_.cands = true; }
            else m_.forward(pf_.p.data() + pf_.offset, n, 1, lg_);
            pf_.offset += size_t(n);
            if (tqllm::prefill_observer) tqllm::prefill_observer(uint32_t(pf_.offset), uint32_t(pf_.prompt.size()), 0);
            if (!is_last) return true;
            const auto tf = std::chrono::steady_clock::now();
            bool alone = (mtp_ || self_spec_) && g.temp <= 0.f;
            for (int o = 0; o < np_ && alone; ++o) alone = o == pf_.slot || gen_[size_t(o)].done;
            if (!alone) m_.save_seq(pf_.slot);
            g.t1 = std::chrono::steady_clock::now();
            if (tqllm::debug_on("npstat"))
                std::fprintf(stderr, "inkling2: slot %d prompt %zu: prefill %.1f ms, save %.1f ms\n", pf_.slot, pf_.prompt.size(),
                             std::chrono::duration<double, std::milli>(tf - pf_.t0).count(), std::chrono::duration<double, std::milli>(g.t1 - tf).count());
            g.prefill_us = uint64_t(std::chrono::duration<double, std::micro>(g.t1 - pf_.t0).count());
            if (pf_.first >= 0) g.tok = uint32_t(pf_.first);
            else if (pf_.cands) g.tok = pick_sampled(0, pf_.last_n - 1, g);
            else g.tok = pick_full(lg_.data(), g);
            g.done = pf_.count == 0;
            if (!g.done) emit_slot(g, g.tok);
            if (alone && !g.done) { cur_ = pf_.slot; take_owner(); }
            else if (alone) m_.save_seq(pf_.slot);
            pf_ = PrefillState{};
            return false;
        }
        reuse_.maybe_snapshot_before_chunk(m_, pf_.prompt, pf_.offset, pf_.done, chunk, turn_fast_);
        m_.forward(pf_.p.data() + pf_.offset, n, 1, lg_);
        pf_.offset += size_t(n);
        if (tqllm::prefill_observer) tqllm::prefill_observer(uint32_t(pf_.offset), uint32_t(pf_.prompt.size()), uint32_t(pf_.done));
        if (!is_last) return true;
        reuse_.ctx = std::move(pf_.prompt);
        m_.replan_experts();  // partial residency (16 GB cards): the prompt's most-routed experts onto the device
        t1_ = std::chrono::steady_clock::now();
        prefill_us_ = uint64_t(std::chrono::duration<double, std::micro>(t1_ - pf_.t0).count());
        tok_ = pick(0);
        if (self_spec_) sync_copy(true);
        pol_.next_request(pf_.fixed_d);
        done_ = pf_.count == 0;
        if (!done_) emit(tok_);
        pf_ = PrefillState{};
        return false;
    }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int d) override {
        spec_prefill_begin(prompt, count, d);
        while (spec_prefill_step()) {}
    }
    bool spec_advance() override {
        if (np_ > 1) {
            if (owner_ == cur_) {  // alone in the workspace: the --np 1 step with the drafter
                if (done_) return false;
                if (!m_.reserve_seq(cur_, m_.length() + 2 + Inkling2SpecPolicy::kMaxL + 1)) { evict(); }
                else return advance1();
            }
            Gen & g = gen_[size_t(cur_)];  // one slot running: the batched step with one row (the same arithmetic)
            if (g.done) return false;
            bool d = false;
            step_slots(&cur_, 1, &d);
            return !d;
        }
        return advance1();
    }
    // The reply holds the anchor and ends with its end-of-sequence token, which may be a kept draft; two positions stay free.
    struct StepRule : tqllm::spec::SpecRule { static constexpr bool eos_in_output = true; static constexpr size_t spare_context = 2; };
    // One step for the shared runner (spec_runner.hpp): the policy picks drafts or a plain step by measured speed
    struct StepOps {
        Inkling2Engine & e;
        int want = 0, offered = 0;  // the policy's window; tokens the drafter gave
        bool drafts = false, tried = false, from_copy = false;
        std::array<int, Inkling2SpecPolicy::kMaxL + 1> next{};
        std::vector<float> conf = {};
        std::chrono::steady_clock::time_point ts{};
        double secs() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count(); }

        bool ends(uint32_t t) const { return t == kEos && !e.ignore_eos_; }
        void begin() { ts = std::chrono::steady_clock::now(); drafts = (e.mtp_ || e.self_spec_) && e.temp_ <= 0.f; }  // sampled requests: no drafter
        int room() const { return int(e.context_) - e.m_.length() - 1; }
        int depth() { want = drafts ? e.pol_.next(room()) : 0; return want > 0 ? Inkling2SpecPolicy::kMaxL : 0; }
        // DFlash2 (one pass drafts the whole block), MTP drafter (one pass a draft), or 1-loop self-speculation + copy router
        bool draft(int budget, tqllm::spec::SpecBlock<> & b) {
            tried = true;
            std::vector<int> d;
            const int tok = int(b.tok[0]), some = std::min(want, budget);
            int L = some;
            if (e.self_spec_) {
                if (e.np_ == 1) {
                    e.sync_copy(false);
                    const auto c = e.copy_idx_.propose(budget);
                    d.assign(c.begin(), c.end());
                    from_copy = !d.empty();
                    L = int(d.size());
                }
                if (!from_copy) { L = some; e.m_.self_draft(tok, d, L); }
            } else if (e.fixed_d_ == 0 && e.m_.dflash_drafter()) {
                e.m_.draft(tok, d, budget, conf);
                L = e.pol_.window(conf.data(), int(d.size()));
            } else e.m_.draft(tok, d, L);
            offered = int(d.size());
            b.append(d.begin(), d.begin() + std::min(L, offered));
            e.draft_s_ = secs();
            return b.drafts() > 0;
        }
        uint32_t plain(uint32_t anchor) {
            const int t = int(anchor);
            uint32_t tok;
            if (e.temp_ > 0.f) { e.m_.forward(&t, 1, 1, e.lg_); tok = e.pick(0); }
            else tok = uint32_t(e.m_.forward_greedy(t));
            const bool own = !e.m_.take_replanned();
            if (tried) e.pol_.spec_done(0, 0, own ? secs() : -1.0, conf.empty() ? nullptr : conf.data());  // no draft came
            else if (drafts) e.pol_.plain_done(own && want == 0 ? secs() : -1.0);
            if (e.np_ == 1) e.reuse_.ctx.push_back(anchor);
            e.trace(offered, 0, 0, secs(), own);
            return tok;
        }
        void verify(tqllm::spec::SpecBlock<> & b) {
            const std::vector<int> blk(b.tok.begin(), b.tok.end());
            e.m_.verify_greedy(blk.data(), b.rows(), next.data());  // greedy: the verify rows' tokens without their logits
        }
        uint32_t target(const tqllm::spec::SpecBlock<> &, int row, int) const { return uint32_t(next[size_t(row)]); }
        void commit(const tqllm::spec::SpecBlock<> & b, const tqllm::spec::SpecWalk<> & w) {
            const int a = w.accepted(), L = b.drafts();
            e.m_.commit(w.rows());
            const double s = (e.m_.take_replanned() || from_copy) ? -1.0 : secs();
            e.pol_.spec_done(a, L, s, conf.empty() ? nullptr : conf.data());
            if (e.np_ == 1) e.reuse_.ctx.insert(e.reuse_.ctx.end(), b.tok.begin(), b.tok.begin() + w.rows());
            e.trace(offered, L, a, secs(), s > 0);
        }
        void emitted(const uint32_t *, size_t) {}
    };
    bool advance1() {
        if (done_) return false;
        uint32_t pos = uint32_t(m_.length());
        done_ = !runner_.advance({out_, tok_, pos, count_, context_}, n_, StepOps{*this});
        return !done_;
    }
    // TQLLM_DEBUG=steptrace: one line per decode step: drafted, verified window, accepted, step ms, own timing (no expert move)
    void trace(int drafted, int L, int a, double secs, bool own) const {
        static const bool on = tqllm::debug_on("steptrace");
        if (on) std::fprintf(stderr, "INKSTEP %llu drafted %d window %d accepted %d ms %.3f draft_ms %.3f own %d\n", (unsigned long long) n_.steps + 1, drafted, L, a,
                             secs * 1e3, drafted ? draft_s_ * 1e3 : 0.0, int(own));
    }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (np_ > 1) {
            if (pf_.active && pf_.slot == cur_) pf_ = PrefillState{};
            Gen & g = gen_[size_t(cur_)];
            if (owner_ == cur_) give_back(g);
            if (stats) {
                stats[0] = g.steps; stats[1] = g.drafted; stats[2] = g.accepted;
                stats[3] = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g.t1).count());
                stats[4] = g.prefill_us;
            }
            g.done = true;
            m_.release_seq(cur_);
            return std::move(g.out);
        }
        if (stats) {
            stats[0] = n_.steps; stats[1] = n_.drafted; stats[2] = n_.accepted;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1_).count());
            stats[4] = prefill_us_;
        }
        reuse_.finish_turn(m_, out_, kEos, ignore_eos_, context_, turn_fast_);
        done_ = true;
        return std::move(out_);
    }
    const std::vector<uint32_t> & spec_tokens(int s) const override { return np_ > 1 && s != owner_ ? gen_.at(size_t(s)).out : out_; }
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t> & prompt, uint32_t count, int d, uint64_t * stats) override {
        if (np_ > 1) select_slot(0);
        spec_begin(prompt, count, d);
        while (spec_advance()) {}
        return spec_finish(stats);
    }
    void synchronize() override { cudaDeviceSynchronize(); }
    uint32_t layers() const override { return 48; }  // visits
    uint32_t hidden() const override { return 2304; }
    uint32_t vocab() const override { return uint32_t(m_.vocab()); }
    uint32_t eos() const override { return kEos; }
    uint32_t context() const override { return context_; }

private:
    uint32_t argmax(int row) const {
        const size_t V = size_t(m_.vocab());
        return uint32_t(std::max_element(lg_.begin() + row * V, lg_.begin() + (row + 1) * V) - (lg_.begin() + row * V));
    }
    // greedy, or temperature / top-k / top-p over the row's softcapped logits
    uint32_t pick(int row) {
        if (temp_ <= 0.f) return argmax(row);
        const size_t V = size_t(m_.vocab());
        const float * x = lg_.data() + row * V;
        const int k = top_k_ > 0 ? std::min<int>(top_k_, int(V)) : int(std::min<size_t>(V, 1024));
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return x[a] > x[b]; });
        std::vector<double> p(static_cast<size_t>(k));
        double z = 0;
        for (int i = 0; i < k; ++i) { p[size_t(i)] = std::exp(double(x[idx[size_t(i)]] - x[idx[0]]) / temp_); z += p[size_t(i)]; }
        int keep = k;
        double c = 0;
        for (int i = 0; i < k; ++i) { c += p[size_t(i)] / z; if (c >= top_p_) { keep = i + 1; break; } }
        std::discrete_distribution<int> dist(p.begin(), p.begin() + keep);
        return uint32_t(idx[size_t(dist(rng_))]);
    }
    void emit(uint32_t t) {
        out_.push_back(t);
        if ((t == kEos && !ignore_eos_) || out_.size() >= count_) done_ = true;
    }
    struct PrefillState {
        bool active = false;
        int slot = 0;
        std::vector<int> p;
        std::vector<uint32_t> prompt;
        size_t offset = 0, done = 0;
        uint32_t count = 0;
        int fixed_d = 0, first = -1, last_n = 0;
        bool cands = false;
        std::chrono::steady_clock::time_point t0;
    };
    Inkling2Model m_;
    uint32_t context_;
    int np_ = 1, cur_ = 0;
    std::vector<Gen> gen_;
    std::vector<float> blg_;  // batched step logits (sampled rows)
    bool mtp_ = false, self_spec_ = false, ignore_eos_ = false, done_ = true, turn_fast_ = false;
    void sync_copy(bool force_reset) {
        // copy_idx_ mirrors reuse_.ctx plus the current anchor tok_, so propose() predicts tokens after tok_.
        const size_t want_ctx = reuse_.ctx.size();
        if (force_reset || copy_idx_.size() > want_ctx + 1) {
            copy_idx_.reset();
            if (want_ctx) copy_idx_.append(reuse_.ctx.data(), want_ctx);
            copy_idx_.append(tok_);
            return;
        }
        if (copy_idx_.size() <= want_ctx) {
            if (copy_idx_.size() < want_ctx)
                copy_idx_.append(reuse_.ctx.data() + copy_idx_.size(), want_ctx - copy_idx_.size());
            copy_idx_.append(tok_);
        }
    }
    SuffixCopy copy_idx_{SuffixCopyOptions{4, 4, 32, 64}};
    float temp_ = 0.f, top_p_ = 1.f;
    int top_k_ = 0, fixed_d_ = 0;
    std::mt19937_64 rng_{0};
    std::vector<float> lg_;
    std::vector<uint32_t> out_;
    // conversation reuse: the tokens the model holds (prompt + forwarded tokens), the kept snapshot prefix, and
    // pending verify tokens before commit
    Inkling2TurnReuse reuse_;
    std::vector<uint32_t> pend_;
    PrefillState pf_;
    uint32_t tok_ = 0, count_ = 0;
    tqllm::spec::SpecCounters n_;
    tqllm::spec::SpecRunner<StepRule> runner_;  // the --np 1 decode step
    uint64_t prefill_us_ = 0;
    double draft_s_ = 0;  // the last spec step's draft time (TQLLM_DEBUG=steptrace)
    Inkling2SpecPolicy pol_;
    std::chrono::steady_clock::time_point t1_;
};
}  // namespace

std::unique_ptr<Engine> make_inkling2_engine(const std::string & dir, uint32_t context, bool mtp, bool exact, const std::string & draft_model,
                                            int expert_kernels, int slots, bool turn_fast,
                                            bool self_spec, const std::string & self_draft_adapter) {
    if (mtp && draft_model.empty() && !std::filesystem::is_directory(dir))  // before the load: a GGUF has no mtp.safetensors
        throw std::runtime_error("inkling2: --mtp reads mtp.safetensors of the checkpoint folder; with a GGUF use -md DIR (a DFlash2 drafter folder)");
    return std::make_unique<Inkling2Engine>(dir, context, mtp, exact, draft_model, expert_kernels, slots, turn_fast, self_spec, self_draft_adapter);
}

}  // namespace tqllm
